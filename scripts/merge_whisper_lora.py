#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LoRA 병합 스크립트
- Whisper + LoRA(PEFT)를 merge해서 순수 Hugging Face 모델로 저장합니다.

Usage:
  python scripts/merge_whisper_lora.py \
    --base_model openai/whisper-large-v3-turbo \
    --lora_path runs/whisper_lora_textmix/checkpoint-xxxx \
    --out_dir out/whisper-large-v3-turbo-merged \
    --dtype float16 \
    --device cuda
"""

import argparse
import os
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", type=str, required=True, help="HF model id or local path")
    p.add_argument("--lora_path", type=str, required=True, help="PEFT adapter dir (checkpoint)")
    p.add_argument("--out_dir", type=str, required=True, help="Where to save merged HF model")
    p.add_argument("--dtype", type=str, default="float16", choices=["float16","bfloat16","float32"])
    p.add_argument("--device", type=str, default="cuda", choices=["cuda","cpu"])
    p.add_argument("--language", type=str, default=None, help="Optional: processor default language")
    p.add_argument("--task", type=str, default="transcribe", help="processor default task")
    return p.parse_args()

def to_torch_dtype(name: str):
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    dtype = to_torch_dtype(args.dtype)
    device = torch.device(args.device if torch.cuda.is_available() and args.device=="cuda" else "cpu")

    print(f"[load] base: {args.base_model}")
    base = WhisperForConditionalGeneration.from_pretrained(
        args.base_model, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)

    print(f"[attach] lora: {args.lora_path}")
    peft_model = PeftModel.from_pretrained(base, args.lora_path, is_trainable=False)

    print("[merge] merge_and_unload() ...")
    merged = peft_model.merge_and_unload()   # now a plain WhisperForConditionalGeneration
    merged.to("cpu")                         # 저장 안정성을 위해 CPU에 올려 저장 권장

    print(f"[save] model → {args.out_dir}")
    merged.save_pretrained(args.out_dir, safe_serialization=True)

    # processor도 함께 복사/저장
    print("[save] processor ...")
    proc = WhisperProcessor.from_pretrained(
        args.base_model,
        language=args.language,
        task=args.task
    )
    proc.save_pretrained(args.out_dir)

    print("[OK] merged model saved:", args.out_dir)

if __name__ == "__main__":
    main()
