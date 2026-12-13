#!/usr/bin/env python3
"""Merge a router LoRA adapter into the base weights."""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", default="router_merged")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map="auto")
    merged = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print("wrote", args.out)

    # llama.cpp conversion and quantization, comments only:
    # python convert_hf_to_gguf.py router_merged --outfile router-f16.gguf --outtype f16
    # ./llama-quantize router-f16.gguf router-q4_k_m.gguf Q4_K_M


if __name__ == "__main__":
    main()
