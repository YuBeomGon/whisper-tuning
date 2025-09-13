#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Zeroth-Korean -> (faster-whisper large-v3-turbo) 전사+타임토큰 라벨 -> CER(evaluate) 필터 -> HF Dataset 저장
- labels: faster-whisper segment.tokens 그대로 이어붙임(타임토큰 포함)
- 필터: evaluate.load("cer") 로 CER 계산

사용법:
python scripts/build_zeroth_timestamped.py \
  --fw_model_id deepdml/faster-whisper-large-v3-turbo-ct2 \
  --device cuda --compute_type int8 \
  --cer_threshold 0.30 \
  --train_stride 10 \
  --save_dir data/zeroth_korean_timestamped

"""

import os
os.environ["HF_DATASETS_AUDIO_BACKENDS"] = "soundfile"  # torchcodec 회피

import torch

import argparse
from typing import Dict, Any
from tqdm import tqdm

from datasets import load_dataset, Dataset, DatasetDict, Features, Value, Sequence, Audio
from faster_whisper import WhisperModel
import evaluate
import soundfile as sf
import numpy as np

# -----------------------------
# Args
# -----------------------------
import argparse
from typing import List
import numpy as np
from tqdm import tqdm

from datasets import load_dataset, Dataset, DatasetDict, Features, Value, Sequence
from faster_whisper import WhisperModel
import evaluate

def parse_args():
    p = argparse.ArgumentParser()
    # faster-whisper (CT2)
    p.add_argument("--fw_model_id", type=str, default="deepdml/faster-whisper-large-v3-turbo-ct2")
    p.add_argument("--device", type=str, default="cuda")          # "cuda" or "cpu"
    p.add_argument("--compute_type", type=str, default="int8")    # "int8", "float16", "float32", ...
    p.add_argument("--beam_size", type=int, default=5)

    # Zeroth
    p.add_argument("--dataset_name", type=str, default="Bingsu/zeroth-korean")
    p.add_argument("--split_train", type=str, default="train")
    p.add_argument("--split_test", type=str, default="test")

    # 저장/필터
    p.add_argument("--save_dir", type=str, default="data/zeroth_korean_timestamped")
    p.add_argument("--cer_threshold", type=float, default=0.30)   # CER <= threshold 만 저장
    p.add_argument("--train_stride", type=int, default=10, help="훈련용 원천 데이터에서 매 N개마다 1개 샘플링")

    return p.parse_args()


def transcribe_one(model: WhisperModel, audio: np.ndarray, sr: int, beam_size: int) -> Dict[str, Any]:
    """
    faster-whisper로 전사하고,
    - pred_text : 타임토큰 없는 텍스트 (세그먼트 텍스트 join)
    - timed_text: <|start|>문장<|end|> 패턴으로 생성 (float 초를 소수점 2자리)
    """
    seg_gen, _ = model.transcribe(
        audio=audio,
        language="ko",
        task="transcribe",
        beam_size=beam_size,
        vad_filter=True,
        word_timestamps=True,
    )

    pred_text_parts: List[str] = []
    timed_parts: List[str] = []
    for seg in seg_gen:
        txt = (seg.text or "").strip()
        if not txt:
            continue
        s = 0.0 if seg.start is None else float(seg.start)
        e = s if seg.end   is None else float(seg.end)
        pred_text_parts.append(txt)
        timed_parts.append(f"<|{s:.2f}|>{txt}<|{e:.2f}|>")

    return {
        "pred_text": " ".join(pred_text_parts).strip(),
        "timed_text": "".join(timed_parts),
    }


def process_split(raw_ds, model: WhisperModel, cer_metric, cer_thr: float, beam_size: int) -> Dataset:
    """
    배치=1로 순차 처리. 저장 스키마는 Zeroth 원본과 동일한 audio dict를 유지:
      {"audio": {"path", "array", "sampling_rate"}, "text", "timed_text", "cer"}
    """
    rows = []
    N = len(raw_ds)

    for i in tqdm(range(N), desc=f"faster-whisper [{raw_ds.split}]"):
        ex = raw_ds[i]  # Zeroth는 이미 array가 들어 있음
        audio_dict = ex["audio"]
        audio = audio_dict["array"]
        sr = audio_dict["sampling_rate"]

        # numpy 형태 보정(모노 float32 보장)
        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio, dtype=np.float32)
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=-1).astype(np.float32)

        gold = (ex["text"] or "").strip()

        # 1) 전사
        out = transcribe_one(model, audio, sr, beam_size)
        pred_text = out["pred_text"]
        timed_text = out["timed_text"]

        # pred_text가 너무 비어있으면 스킵
        if not pred_text:
            continue

        # 2) CER 필터
        cer_val = cer_metric.compute(references=[gold], predictions=[pred_text])
        if cer_val > cer_thr:
            continue

        # 3) 저장: audio dict 구조 유지 (path/array/sampling_rate)
        #    - array는 그대로 numpy여도 되고(list로 자동 직렬화됨)
        rows.append({
            "audio": {
                "path": audio_dict.get("path", None),
                "array": audio.tolist() if isinstance(audio, np.ndarray) else audio,  # ensure JSON-serializable
                "sampling_rate": int(sr),
            },
            "text": gold,
            "timed_text": timed_text,
            "cer": float(cer_val),
        })

    # features를 명시하지 않고 infer하게 두면 None(path)도 자연스럽게 저장됨
    return Dataset.from_list(rows)


def main():
    args = parse_args()

    # 모델/메트릭
    model = WhisperModel(args.fw_model_id, device=args.device, compute_type=args.compute_type)
    cer_metric = evaluate.load("cer")

    # Zeroth 로드
    raw = load_dataset(args.dataset_name)
    train_raw = raw[args.split_train]
    test_raw  = raw[args.split_test]
    
    # ★ 매 N개마다 1개 서브샘플링 (시간 단축)
    if args.train_stride and args.train_stride > 1:
        idxs = list(range(0, len(train_raw), args.train_stride))
        train_raw = train_raw.select(idxs)
        print(f"[subsample] train: using {len(train_raw)} samples (every {args.train_stride}th)")
    

    # 처리
    train_ds = process_split(train_raw, model, cer_metric, args.cer_threshold, args.beam_size)
    test_ds  = process_split(test_raw,  model, cer_metric, args.cer_threshold, args.beam_size)

    # 저장 (train/test만)
    # dsd = DatasetDict({"test": test_ds})
    dsd = DatasetDict({"train": train_ds, "test": test_ds})
    dsd.save_to_disk(args.save_dir)
    print(dsd)
    print(f"[OK] Saved to: {args.save_dir}")


if __name__ == "__main__":
    main()