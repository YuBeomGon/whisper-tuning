# src/data_loading.py
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Zeroth-Korean -> (Whisper 공식 멜 파이프라인) 멜 생성 + 라벨 토크나이즈 → 학습용 Dataset 빌드

- 입력:
  - zeroth_disk_dir: 앞 단계에서 만든 HF Dataset (컬럼: audio{array,sampling_rate}, text, timed_text, cer, ...)
  - text_corpus_path: 한 줄당 한 문장 텍스트
- 출력:
  - build_datasets() -> (train_mix, eval_ds, processor)
    * train_mix: text-only 샘플(제로 멜 + <|notimestamps|> 프롬프트)과
                 zeroth 타임스탬프 샘플(오디오 멜 + 타임토큰 포함 라벨)을 비율에 맞춰 interleave
    * eval_ds: zeroth 기반 (오디오 멜 + 타임토큰 라벨)만

- 라벨:
  - 오디오가 있는 샘플: timed_text 문자열에서 <|t|> 토큰을 시간 토큰 id로 변환 + 프롬프트(언어/작업, no_timestamps=False)
  - 텍스트-only 샘플: 제로 멜 + 프롬프트(no_timestamps=True) + 텍스트 토큰

- 멜:
  - Whisper 공식 pad_or_trim + log_mel_spectrogram 사용
  - large-v3(-turbo) 기준 (128, 3000)으로 정규화

샘플 검증 (이 파일을 직접 실행):
    python -m src.data_loading \
    --whisper_model_id openai/whisper-large-v3-turbo \
    --lang ko \
    --zeroth_disk_dir data/zeroth_korean_timestamped \
    --text_corpus_path data/corpus.txt \
    --num_samples 3

출력에서 각 샘플의 input_features shape/dtype, 레이블 길이, 타임스탬프 포함 여부와
tokenizer.decode 결과 일부를 확인할 수 있습니다.
"""

import os
import re
import argparse
import numpy as np
import torch
from typing import Dict, Any, List, Optional, Tuple

from datasets import load_from_disk, Dataset, interleave_datasets, concatenate_datasets
from transformers import WhisperProcessor

# ★ 네가 넣어둔 공식 구현 임포트 (파일 경로/모듈명은 프로젝트에 맞게)
#   아래 이름들이 존재해야 함: pad_or_trim, log_mel_spectrogram, N_SAMPLES, N_FRAMES
from src.audio import pad_or_trim, log_mel_spectrogram, N_SAMPLES, N_FRAMES

# ---------- Timestamp helpers (검증했던 로직 그대로) ----------
def get_ts_bounds(tokenizer) -> Tuple[int, int]:
    if hasattr(tokenizer, "timestamp_begin") and hasattr(tokenizer, "timestamp_end"):
        return tokenizer.timestamp_begin, tokenizer.timestamp_end
    ts_attr = getattr(tokenizer, "timestamp_ids", None)
    if ts_attr is not None:
        ts_ids = ts_attr() if callable(ts_attr) else ts_attr
        return min(ts_ids), max(ts_ids)
    ts_begin = 50365
    ts_end   = ts_begin + 1500  # 30s / 20ms
    return ts_begin, ts_end

def time_to_token_id(t_sec: float, ts_begin: int, ts_end: int) -> int:
    t = max(0.0, min(30.0, float(t_sec)))
    steps = int(round(t / 0.02))
    return max(ts_begin, min(ts_end, ts_begin + steps))

_TS_RE = re.compile(r"<\|([\d]+(?:\.\d+)?)\|>")

def timed_text_to_label_ids(
    timed_text: str,
    tokenizer,
    processor: WhisperProcessor,
    add_prompt: bool,
    no_timestamps_prompt: bool,
) -> List[int]:
    label_ids: List[int] = []
    if add_prompt:
        pairs = processor.get_decoder_prompt_ids(
            language=processor.tokenizer.language if hasattr(processor.tokenizer, "language") else None,
            task="transcribe",
            no_timestamps=no_timestamps_prompt,
        )
        label_ids.extend([tid for _, tid in pairs])

    ts_begin, ts_end = get_ts_bounds(processor.tokenizer)
    pos = 0
    s = timed_text
    while True:
        m = _TS_RE.search(s, pos)
        if not m:
            tail = s[pos:].strip()
            if tail:
                label_ids.extend(processor.tokenizer(tail, add_special_tokens=False).input_ids)
            break
        pre = s[pos:m.start()]
        if pre.strip():
            label_ids.extend(processor.tokenizer(pre.strip(), add_special_tokens=False).input_ids)
        t_val = float(m.group(1))
        label_ids.append(time_to_token_id(t_val, ts_begin, ts_end))
        pos = m.end()
    return label_ids

# ---------- Mel builders (공식 경로 사용) ----------
@torch.no_grad()
def _audio_to_mel_official(audio_array: np.ndarray, sr: int, n_mels: int = 128, device: Optional[torch.device] = None) -> np.ndarray:
    """
    - audio_array: float32 mono, sr=16000 가정(Zeroth는 16k)
    - 공식 pad_or_trim + log_mel_spectrogram 사용
    - 반환: (n_mels, N_FRAMES) float32
    """
    x = torch.as_tensor(audio_array, dtype=torch.float32, device=device if device is not None else "cpu")
    if x.ndim > 1:
        x = x.mean(dim=-1)
    x = pad_or_trim(x, length=N_SAMPLES)               # 30s 길이로 패딩/트림
    mel = log_mel_spectrogram(x, n_mels=n_mels, device=x.device)
    return mel.cpu().to(torch.float32).numpy()

@torch.no_grad()
def _zero_mel_official(n_mels: int = 128, device: Optional[torch.device] = None) -> np.ndarray:
    """
    - 제로 오디오(정확히 30s) → 공식 log_mel_spectrogram
    - Whisper 기본 스케일에 맞는 '제로 입력' 멜 (상수값 분포)
    """
    x = torch.zeros(N_SAMPLES, dtype=torch.float32, device=device if device is not None else "cpu")
    mel = log_mel_spectrogram(x, n_mels=n_mels, device=x.device)
    return mel.cpu().to(torch.float32).numpy()

# ---------- Map functions ----------
def _prep_zeroth(example: Dict[str, Any], processor: WhisperProcessor, device: Optional[torch.device] = None) -> Dict[str, Any]:
    arr = example["audio"]["array"]
    sr  = example["audio"]["sampling_rate"]
    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr, dtype=np.float32)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1).astype(np.float32)

    input_features = _audio_to_mel_official(arr, sr, n_mels=128, device=device)
    labels = timed_text_to_label_ids(
        example["timed_text"], processor.tokenizer, processor,
        add_prompt=True, no_timestamps_prompt=False
    )
    return {"input_features": input_features, "labels": labels}

def _prep_text(example: Dict[str, Any], processor: WhisperProcessor, device: Optional[torch.device] = None, max_chars: Optional[int] = None) -> Dict[str, Any]:
    input_features = _zero_mel_official(n_mels=128, device=device)
    txt = example["text"].strip()
    if max_chars is not None and len(txt) > max_chars:
        txt = txt[:max_chars]
    prompt_ids = [tid for _, tid in processor.get_decoder_prompt_ids(language=processor.tokenizer.language if hasattr(processor.tokenizer, "language") else None, task="transcribe", no_timestamps=True)]
    text_ids = processor.tokenizer(txt, add_special_tokens=False).input_ids
    labels = prompt_ids + text_ids
    return {"input_features": input_features, "labels": labels}

# ---------- Public builder ----------
def build_datasets(
    whisper_model_id: str,
    lang: str,
    zeroth_disk_dir: str,
    text_corpus_path: str,
    text_max_chars: Optional[int] = 256,
    mix_ratio_text_to_audio: Tuple[int, int] = (3, 7),
    device_for_mel: Optional[str] = "cpu",   # 멜 추출은 CPU로도 충분; 원하면 "cuda"
):
    """
    zeroth_disk_dir: 앞 단계 결과 (train/test, 각 샘플에 audio/text/timed_text/cer)
    text_corpus_path: 한 줄당 한 문장 텍스트 파일
    """
    processor = WhisperProcessor.from_pretrained(whisper_model_id, language=lang, task="transcribe")
    dev = torch.device(device_for_mel) if device_for_mel is not None else None

    dsd = load_from_disk(zeroth_disk_dir)
    train_audio = dsd["train"]
    test_audio  = dsd["test"]

    # 텍스트 코퍼스 로드
    text_lines = []
    with open(text_corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                text_lines.append({"text": s})
    train_text = Dataset.from_list(text_lines)
    test_text  = train_text.select(range(min(1000, len(train_text)))) if len(train_text) > 0 else train_text


    # 전처리
    train_audio = train_audio.map(lambda ex: _prep_zeroth(ex, processor, dev),
                                  remove_columns=train_audio.column_names, num_proc=1)
    test_audio  = test_audio.map(lambda ex: _prep_zeroth(ex, processor, dev),
                                  remove_columns=test_audio.column_names,  num_proc=1)

    train_text  = train_text.map(lambda ex: _prep_text(ex, processor, dev, text_max_chars),
                                  remove_columns=train_text.column_names, num_proc=1)
    test_text   = test_text.map(lambda ex: _prep_text(ex, processor, dev, text_max_chars),
                                  remove_columns=test_text.column_names,  num_proc=1)

    # mix (train만): 반복 비율 기반
    t, a = mix_ratio_text_to_audio
    # train_mix = interleave_datasets([train_text] * t + [train_audio] * a, seed=42)
    train_mix = concatenate_datasets([train_audio, train_text]).shuffle(seed=42)

    # test는 음성 위주 유지
    eval_ds = test_audio
    return train_mix, eval_ds, processor


# ---------------------- 샘플 검증 CLI ----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--whisper_model_id", type=str, default="openai/whisper-large-v3-turbo")
    parser.add_argument("--lang", type=str, default="ko")
    parser.add_argument("--zeroth_disk_dir", type=str, default="data/zeroth_korean_timestamped")
    parser.add_argument("--text_corpus_path", type=str, default="data/corpus.txt")
    parser.add_argument("--text_max_chars", type=int, default=256)
    parser.add_argument("--mix_text", type=int, default=3)
    parser.add_argument("--mix_audio", type=int, default=7)
    parser.add_argument("--device_for_mel", type=str, default="cpu")
    parser.add_argument("--num_samples", type=int, default=3)
    args = parser.parse_args()

    train_ds, eval_ds, processor = build_datasets(
        whisper_model_id=args.whisper_model_id,
        lang=args.lang,
        zeroth_disk_dir=args.zeroth_disk_dir,
        text_corpus_path=args.text_corpus_path,
        text_max_chars=args.text_max_chars,
        mix_ratio_text_to_audio=(args.mix_text, args.mix_audio),
        device_for_mel=args.device_for_mel,
    )

    tok = processor.tokenizer
    ts_begin, ts_end = get_ts_bounds(tok)

    def has_ts(ids: List[int]) -> bool:
        return any(ts_begin <= t <= ts_end for t in ids)

    def preview(ds, name: str, k: int):
        print(f"\n=== {name} (len={len(ds)}) ===")
        for i in range(min(k, len(ds))):
            ex = ds[i]
            feats = ex["input_features"]
            ids = ex["labels"]
            timed = has_ts(ids)
            text = tok.decode(ids, skip_special_tokens=False, decode_with_timestamps=True)
            print(f"[{i}] features: shape={np.array(feats).shape}, dtype={np.array(feats).dtype}, "
                  f"labels_len={len(ids)}, has_ts={timed}")
            # 너무 길면 앞부분만
            print(" decode:", (text[:160] + "…") if len(text) > 160 else text)

    preview(train_ds, "TRAIN_MIX", 20)
    preview(eval_ds, "EVAL_AUDIO", args.num_samples)
