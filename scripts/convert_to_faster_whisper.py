#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
HF Whisper → CTranslate2(faster-whisper) 변환 스크립트

Usage:
  python scripts/convert_to_faster_whisper.py \
    --hf_model_dir out/whisper-large-v3-turbo-merged \
    --ct2_out_dir out/whisper-large-v3-turbo-ct2 \
    --quantization float16 --force
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hf_model_dir", type=str, required=True, help="Merged HF model dir")
    p.add_argument("--ct2_out_dir", type=str, required=True, help="Output CT2 dir")
    p.add_argument("--quantization", type=str, default="float16",
                   choices=["float32","float16","int8","int8_float16","int16"])
    p.add_argument("--force", action="store_true", help="Overwrite if exists")
    return p.parse_args()

COPY_LIST = [
    "tokenizer.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    # "generation_config.json",
    "preprocessor_config.json",
    # "config.json",
]

def main():
    args = parse_args()

    cli = shutil.which("ct2-transformers-converter")
    if cli is None:
        print("[ERR] ct2-transformers-converter not found. pip install ctranslate2", file=sys.stderr)
        sys.exit(1)

    hf_dir = Path(args.hf_model_dir)
    out_dir = Path(args.ct2_out_dir)

    if out_dir.exists():
        if args.force:
            shutil.rmtree(out_dir)
        else:
            print(f"[ERR] Output dir exists: {out_dir} (use --force to overwrite)", file=sys.stderr)
            sys.exit(1)

    # 1) 변환 실행 (copy_files 옵션 없이 — 버전 상관없이 안전)
    cmd = [
        cli,
        "--model", str(hf_dir),
        "--output_dir", str(out_dir),
        "--quantization", args.quantization,
    ]
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # 2) 필요한 파일 수동 복사 (있을 때만)
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in COPY_LIST:
        src = hf_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)
            copied.append(name)
    print("[copy]", " ".join(copied) if copied else "(no extra files to copy)")

    print("[OK] converted:", out_dir)

if __name__ == "__main__":
    main()
