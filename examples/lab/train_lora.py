#!/usr/bin/env python3
"""T4-safe QLoRA training for the router. Written, not run locally.

The dependency pins in requirements.txt are not verified against Kaggle's
current CUDA and Python image. Check the image versions before installing; do
not assume the pins need a different CUDA or Python release.
"""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Hugging Face instruct checkpoint. The fast model id is empty in the active config, so no safe default exists.")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=1, help="per-device batch size; batch-size * grad-accum must be 16")
    ap.add_argument("--grad-accum", type=int, default=16, help="gradient accumulation steps; batch-size * grad-accum must be 16")
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--adapter-out", default="router_lora")
    ap.add_argument("--smoke", action="store_true", help="run 10 optimizer steps and print peak GPU memory")
    args = ap.parse_args()
    if args.batch_size < 1 or args.grad_accum < 1 or args.batch_size * args.grad_accum != 16:
        ap.error("batch-size times grad-accum must be exactly 16")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, DataCollatorForSeq2Seq, FineGrainedFP8Config, Mistral3ForConditionalGeneration
    from trl import SFTConfig, SFTTrainer

    # T4 has no bf16. Force fp16 compute and disable TF32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(42)
    torch.manual_seed(42)

    stats = json.loads((ROOT / "data_stats.json").read_text(encoding="utf-8"))
    max_seq = args.max_seq_len or stats["suggested_max_seq_len"]
    try:
        from huggingface_hub import ModelCard
        print("base_model_license:", ModelCard.load(args.base).data.get("license", "unverified"))
    except Exception as exc:
        print("base_model_license: unverified (" + str(exc) + ")")

    tokenizer = AutoTokenizer.from_pretrained(args.base, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def load_split(path):
        out = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line)["messages"])
        return out

    def encode(messages):
        prompt_ids = tokenizer.apply_chat_template(messages[:2], tokenize=True, add_generation_prompt=True)
        if not isinstance(prompt_ids, list):
            prompt_ids = prompt_ids["input_ids"]
        if prompt_ids and isinstance(prompt_ids[0], list):
            prompt_ids = prompt_ids[0]
        prompt_ids = list(prompt_ids)
        answer_ids = tokenizer(messages[2]["content"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        ids = (prompt_ids + answer_ids)[:max_seq]
        labels = ([-100] * len(prompt_ids) + answer_ids)[:max_seq]
        return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}

    train_ds = Dataset.from_list([encode(m) for m in load_split(ROOT / "train.jsonl")])
    val_ds = Dataset.from_list([encode(m) for m in load_split(ROOT / "val.jsonl")])

    # Eager attention avoids any flash-attention requirement on T4.
    model = Mistral3ForConditionalGeneration.from_pretrained(
        args.base,
        quantization_config=FineGrainedFP8Config(dequantize=True),
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="eager",
        use_kernels=False,
    )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none", task_type="CAUSAL_LM", target_modules="all-linear")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)
    use_mlflow = bool(os.environ.get("MLFLOW_TRACKING_URI"))
    if use_mlflow:
        import mlflow
        mlflow.set_experiment("konsolai-router")
        mlflow.start_run()
        mlflow.log_params(vars(args))
        mlflow.log_param("train_sha256", sha256_file(ROOT / "train.jsonl"))
        mlflow.log_param("val_sha256", sha256_file(ROOT / "val.jsonl"))
        mlflow.log_param("eval_sha256", sha256_file(ROOT / "eval.jsonl"))

    common = dict(
        output_dir=args.adapter_out,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=args.batch_size,
        logging_steps=10,
        seed=42,
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=[],
        remove_unused_columns=False,
    )
    if args.smoke:
        common.update(max_steps=10, num_train_epochs=3, eval_strategy="no", save_strategy="no")
    else:
        common.update(num_train_epochs=args.epochs, eval_strategy="epoch", save_strategy="epoch")
    training_args = SFTConfig(**common)
    trainer = SFTTrainer(model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collator, processing_class=tokenizer)
    if args.smoke:
        if not torch.cuda.is_available():
            print("peak_gpu_memory_gb: unverified, CUDA is not available")
        else:
            torch.cuda.reset_peak_memory_stats()
        trainer.train()
        if torch.cuda.is_available():
            print("peak_gpu_memory_gb: %.3f" % (torch.cuda.max_memory_allocated() / (1024 ** 3)))
        if use_mlflow:
            import mlflow
            mlflow.end_run()
        return
    trainer.train()
    result = trainer.evaluate()
    print("val_loss:", result.get("eval_loss"))
    trainer.save_model(args.adapter_out)
    tokenizer.save_pretrained(args.adapter_out)
    if use_mlflow:
        import mlflow
        for entry in trainer.state.log_history:
            if "eval_loss" in entry:
                mlflow.log_metric("val_loss", entry["eval_loss"], step=int(entry.get("epoch", 0)))
        mlflow.end_run()


if __name__ == "__main__":
    main()
