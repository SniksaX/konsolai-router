#!/usr/bin/env python3
"""Evaluate a local 4-bit model on eval.jsonl with no server and no network.

This uses the same metric and bootstrap functions as eval_router.py.
"""
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
import eval_router  # noqa: E402
from build_dataset import SYSTEM_PROMPT  # noqa: E402


def parse_model_json(text):
    text = (text or "").strip()
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
                return obj if isinstance(obj, dict) else None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--results", default="results.json")
    ap.add_argument("--summary", default="results.md")
    ap.add_argument("--fields", default="intent,effort,language")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--eval", default="eval_v2.jsonl", help="eval JSONL, default lab/eval_v2.jsonl")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, FineGrainedFP8Config, Mistral3ForConditionalGeneration

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = Mistral3ForConditionalGeneration.from_pretrained(
        args.base,
        quantization_config=FineGrainedFP8Config(dequantize=True),
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="eager",
        use_kernels=False,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    model.config.use_cache = True
    tokenizer = AutoTokenizer.from_pretrained(args.base, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    fields = eval_router.parse_fields(args.fields)
    eval_path = Path(args.eval)
    if not eval_path.is_absolute():
        eval_path = ROOT / eval_path
    rows = eval_router.load_rows(eval_path)
    v1 = eval_router.v1_ids()
    predictions = []
    for row in rows:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT + "\nThere is no previous conversation."},
            {"role": "user", "content": row["prompt"]},
        ]
        prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(prompt_ids):
            prompt_ids = prompt_ids["input_ids"]
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(prompt_ids.to(model.device), do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id)
        latency = (time.perf_counter() - started) * 1000
        generated = output[0][prompt_ids.shape[1] :]
        text = tokenizer.decode(generated, skip_special_tokens=True)
        parsed = parse_model_json(text)
        label = {k: row.get(k) for k in eval_router.ROUTER_ORDER}
        label["slice"] = row.get("slice", "")
        label["tags"] = row.get("tags", [])
        label["prompt_author"] = eval_router.prompt_author(row)
        label["eval_v1"] = row["id"] in v1
        predictions.append({"id": row["id"], "prompt": row["prompt"], "label": label, "raw": text, "parsed": parsed, "latency_ms": latency})
    result = eval_router.evaluate(rows, predictions, fields)
    result["predictions"] = predictions
    result["model"] = args.base
    result["adapter"] = args.adapter or None
    Path(args.results).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    eval_router.markdown(result, args.summary)
    print("base:", args.base)
    print("adapter:", args.adapter or "none")
    eval_router.print_metrics(result)


if __name__ == "__main__":
    main()
