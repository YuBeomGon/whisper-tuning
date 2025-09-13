#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
faster-whisper로 긴 오디오 전사 스크립트

사전요구:
  pip install faster-whisper ffmpeg-python (ffmpeg 바이너리 필요)

예시:
  python scripts/transcribe_long_audio.py \
    --model_dir out/whisper-large-v3-turbo-ct2 \
    --audio /path/to/audio.wav \
    --device cuda --compute_type float16 \
    --language ko --beam_size 5 --temperature 0.0 --vad \
    --txt out/transcript.txt --srt out/transcript.srt
"""

import argparse
import os
import math
from datetime import datetime
from typing import Iterable

from faster_whisper import WhisperModel


def format_timestamp(t: float) -> str:
    """SRT 형식 'HH:MM:SS,mmm' 로 포맷"""
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000.0))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments: Iterable, srt_path: str):
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            f.write(f"{i}\n")
            f.write(f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n")
            f.write(seg.text.strip() + "\n\n")


def add_timestamp_to_filename(path: str, ts: str) -> str:
    """out/transcript.txt -> out/transcript_YYYYMMDD_HHMMSS.txt"""
    abs_path = os.path.abspath(path)
    base_dir = os.path.dirname(abs_path)
    stem, ext = os.path.splitext(os.path.basename(abs_path))
    stamped = f"{stem}_{ts}{ext}" if ext else f"{stem}_{ts}"
    return os.path.join(base_dir, stamped)


def parse_args():
    p = argparse.ArgumentParser()
    # 필수
    p.add_argument("--model_dir", type=str, required=True, help="CT2 model directory (converter 결과)")
    p.add_argument("--audio", type=str, required=True, help="오디오 파일 경로")
    # 런타임
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--compute_type", type=str, default="float16",
                   choices=["default", "int8", "int8_float16", "int16", "float16", "float32"])
    # ASR 옵션 (기본값은 상담사 최적화 프리셋)
    p.add_argument("--language", type=str, default="ko")
    p.add_argument("--task", type=str, default="transcribe", choices=["transcribe", "translate"])
    p.add_argument("--initial_prompt", type=str,
                   default="이 내용은 보험 상담 전화 통화입니다. 주요 보험 용어는 AIG 손해보험, 보험료, 보험금, 보장개시일, 면책기간, 약관, 특약 등입니다.")
    p.add_argument("--beam_size", type=int, default=10)
    p.add_argument("--best_of", type=int, default=10)
    p.add_argument("--patience", type=float, default=1.0)
    p.add_argument("--length_penalty", type=float, default=1.0)
    p.add_argument("--repetition_penalty", type=float, default=1.05)
    p.add_argument("--no_repeat_ngram_size", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--suppress_blank", dest="suppress_blank", action="store_true")
    p.add_argument("--no_suppress_blank", dest="suppress_blank", action="store_false")
    p.set_defaults(suppress_blank=True)
    p.add_argument("--compression_ratio_threshold", type=float, default=2.2)
    p.add_argument("--log_prob_threshold", type=float, default=-1.0)
    p.add_argument("--no_speech_threshold", type=float, default=0.6)
    p.add_argument("--condition_on_previous_text", dest="condition_on_previous_text", action="store_true")
    p.add_argument("--no_condition_on_previous_text", dest="condition_on_previous_text", action="store_false")
    p.set_defaults(condition_on_previous_text=True)
    p.add_argument("--word_timestamps", dest="word_timestamps", action="store_true")
    p.add_argument("--no_word_timestamps", dest="word_timestamps", action="store_false")
    p.set_defaults(word_timestamps=True)
    p.add_argument("--chunk_length", type=int, default=30)
    p.add_argument("--prepend_punctuations", type=str, default="\"'?¿([{-")
    p.add_argument("--append_punctuations", type=str, default="\"'.。,，!！?？:：\")]}、")
    # VAD
    p.add_argument("--vad", dest="vad", action="store_true")
    p.add_argument("--no_vad", dest="vad", action="store_false")
    p.set_defaults(vad=True)
    p.add_argument("--vad_threshold", type=float, default=0.5)
    p.add_argument("--min_speech_ms", type=int, default=400)
    p.add_argument("--max_speech_s", type=float, default=float("inf"))
    p.add_argument("--min_silence_ms", type=int, default=1000)
    p.add_argument("--speech_pad_ms", type=int, default=400)
    # 출력 경로(타임스탬프가 자동 부착됨)
    p.add_argument("--txt", type=str, default=None)
    p.add_argument("--srt", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"[load] CT2 model: {args.model_dir}")
    model = WhisperModel(args.model_dir, device=args.device, compute_type=args.compute_type)

    # VAD 파라미터 구성 (faster-whisper VadOptions와 키 일치)
    vad_params = None
    if args.vad:
        vad_params = dict(
            threshold=float(args.vad_threshold),
            min_speech_duration_ms=int(args.min_speech_ms),
            min_silence_duration_ms=int(args.min_silence_ms),
            speech_pad_ms=int(args.speech_pad_ms),
        )
        
        # 무제한이면 키 자체를 추가하지 않음
        if not math.isinf(args.max_speech_s):
            vad_params["max_speech_duration_s"] = float(args.max_speech_s)        

    print(f"[transcribe] {args.audio}")
    segments, info = model.transcribe(
        args.audio,
        task=str(args.task),
        language=None if args.language in (None, "", "auto") else str(args.language),
        initial_prompt=str(args.initial_prompt),
        beam_size=int(args.beam_size) if args.beam_size else None,
        best_of=int(args.best_of),
        patience=float(args.patience),
        length_penalty=float(args.length_penalty),
        repetition_penalty=float(args.repetition_penalty),
        no_repeat_ngram_size=int(args.no_repeat_ngram_size),
        temperature=float(args.temperature),                 # 빔서치에서는 0.0 유지 권장
        suppress_blank=bool(args.suppress_blank),
        compression_ratio_threshold=float(args.compression_ratio_threshold),
        log_prob_threshold=float(args.log_prob_threshold),
        no_speech_threshold=float(args.no_speech_threshold),
        condition_on_previous_text=bool(args.condition_on_previous_text),
        word_timestamps=bool(args.word_timestamps),
        chunk_length=int(args.chunk_length),
        prepend_punctuations=args.prepend_punctuations,
        append_punctuations=args.append_punctuations,
        vad_filter=bool(args.vad),
        vad_parameters=vad_params,
    )

    # 결과 수집
    segs_list = list(segments)
    print(f"[info] language={info.language}, prob={info.language_probability:.3f}, segments={len(segs_list)}")

    # TXT 저장 (파일명에 타임스탬프 부착)
    if args.txt:
        out_txt = add_timestamp_to_filename(args.txt, ts)
        os.makedirs(os.path.dirname(out_txt), exist_ok=True)
        full_text = "".join(s.text for s in segs_list).strip()
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(full_text + "\n")
        print("[save] txt:", out_txt)

    # SRT 저장 (파일명에 타임스탬프 부착)
    if args.srt:
        out_srt = add_timestamp_to_filename(args.srt, ts)
        os.makedirs(os.path.dirname(out_srt), exist_ok=True)
        write_srt(segs_list, out_srt)
        print("[save] srt:", out_srt)

    # 콘솔 요약
    preview = "".join(s.text for s in segs_list[:5]).strip()
    print("[preview]", preview[:200])


if __name__ == "__main__":
    main()
