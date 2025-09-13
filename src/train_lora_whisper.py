# src/train_lora_whisper.py
import os
import torch
import torch.nn as nn
from typing import List
from transformers import (
    WhisperForConditionalGeneration,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model

from src.utils import DataCollatorSpeechSeq2SeqWithPadding
from src.data_loading import build_datasets

# ---------- 입력 키 정리 래퍼 (PEFT가 input_ids를 섞어 넣는 경우 방지) ----------
ALLOWED_INPUT_KEYS = {"input_features", "labels", "decoder_input_ids", "decoder_attention_mask"}

class WhisperForwardSanitizer(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, **kwargs):
        clean = {k: v for k, v in kwargs.items() if k in ALLOWED_INPUT_KEYS}
        return self.base(**clean)


# ---------- Freezing helpers ----------
def freeze_whisper_for_text_only_lora(
    model: WhisperForConditionalGeneration,
    ln_policy: str = "final+cross",   # "final" | "final+cross" | "all"
):
    """
    반드시 LoRA 주입(get_peft_model) 이후 호출!
    1) base model 파라미터 전부 동결
    2) LoRA 파라미터(lora_A/lora_B)만 다시 활성화
    3) 디코더 LayerNorm 일부만 추가 활성화 (ln_policy로 선택)
       - "final": final_layer_norm만 학습
       - "final+cross": final_layer_norm + encoder_attn_layer_norm (권장)
       - "all": self_attn_layer_norm까지 3개 모두 학습
    """
    # PEFT 래퍼를 고려해 base model을 안전하게 획득
    base = model.get_base_model() if hasattr(model, "get_base_model") else model

    # 1) base model 전체 동결
    for p in base.parameters():
        p.requires_grad_(False)

    # 출력 projection이 base에 있으면 명시적으로 동결(안전)
    if hasattr(base, "proj_out"):
        for p in base.proj_out.parameters():
            p.requires_grad_(False)

    # 2) PEFT 래퍼 쪽의 LoRA 가중치만 활성화
    for name, p in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            p.requires_grad_(True)

    # 3) 선택한 LayerNorm만 활성화 (base 경로로 접근)
    if not (hasattr(base, "model") and hasattr(base.model, "decoder") and hasattr(base.model.decoder, "layers")):
        raise RuntimeError("Decoder layers not found on base model (PEFT 래퍼 하위 구조 확인 필요).")

    for layer in base.model.decoder.layers:
        # 항상 final_layer_norm은 옵션에 따라
        if ln_policy in ("final", "final+cross", "all") and hasattr(layer, "final_layer_norm"):
            for p in layer.final_layer_norm.parameters():
                p.requires_grad_(True)
        # cross-attn 뒤 LN
        if ln_policy in ("final+cross", "all") and hasattr(layer, "encoder_attn_layer_norm"):
            for p in layer.encoder_attn_layer_norm.parameters():
                p.requires_grad_(True)
        # self-attn 앞 LN (확장 옵션)
        if ln_policy == "all" and hasattr(layer, "self_attn_layer_norm"):
            for p in layer.self_attn_layer_norm.parameters():
                p.requires_grad_(True)


# ---------- LoRA attach (decoder self-attn only) ----------
def add_lora_to_decoder_self_attn(
    model,
    # layer_idx: int = 3,   # ← 0-based: 3면 "4번째 레이어"
    r=8,
    alpha=16,
    dropout=0.05,
):
    target_modules: List[str] = []
    for i, _ in enumerate(model.model.decoder.layers):
        base = f"model.decoder.layers.{i}.self_attn"
        target_modules += [
            f"{base}.q_proj",
            f"{base}.k_proj",
            f"{base}.v_proj",
            f"{base}.out_proj",
        ]
    # base = f"model.decoder.layers.{layer_idx}.self_attn"
    # target_modules = [
    #     f"{base}.q_proj",
    #     f"{base}.k_proj",
    #     f"{base}.v_proj",
    #     f"{base}.out_proj",
    # ]    
    peft_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        task_type="SEQ_2_SEQ_LM",
        inference_mode=False,
        # 필요 시 추후 병합 후 proj_out 보존:
        # modules_to_save=["proj_out"],
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()
    return model


def main():
    # ---------------- you can tweak here ----------------
    model_id = "openai/whisper-large-v3-turbo"
    lang = "ko"
    zeroth_disk_dir = "data/zeroth_korean_timestamped"   # 앞 단계 결과
    text_corpus_path = "data/corpus.txt"                 # 한 줄당 문장
    mix_ratio = (3, 7)                                   # text:audio = 3:7

    output_dir = "runs/whisper_lora_textmix"
    per_device_train_batch_size = 8
    per_device_eval_batch_size = 8
    lr = 2e-4
    num_train_epochs = 2
    logging_steps = 50
    eval_steps = 200
    save_steps = 200
    # ----------------------------------------------------

    # 1) 데이터셋 & 프로세서
    train_ds, eval_ds, processor = build_datasets(
        whisper_model_id=model_id,
        lang=lang,
        zeroth_disk_dir=zeroth_disk_dir,
        text_corpus_path=text_corpus_path,
        text_max_chars=256,
        mix_ratio_text_to_audio=mix_ratio,
    )

    # 2) 모델 로드
    torch_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        else torch.float16
    )
    model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=torch_dtype)

    # 3) LoRA 주입 → 동결 정책 적용(LoRA+선택 LN만 학습)
    model = add_lora_to_decoder_self_attn(model, r=4, alpha=8, dropout=0.1)
    freeze_whisper_for_text_only_lora(model, ln_policy="final+cross")

    # ============ Whisper가 안전하게 받을 수 있는 허용 키만 통과시키기 ============
    ALLOWED = {
        "input_features",               # encoder 입력 (필수)
        "labels",                       # teacher forcing용 레이블
        # 디코더/생성 관련 (훈련 중 내부에서 쓸 수 있으니 허용)
        "decoder_input_ids",
        "decoder_attention_mask",
        "past_key_values",
        "use_cache",
        # 로깅/옵션 플래그들
        "output_attentions",
        "output_hidden_states",
        "return_dict",
        # (드물지만 일부 경로에서 전달될 수 있어 무해한 것들)
        "head_mask",
        "decoder_head_mask",
        "cross_attn_head_mask",
        "encoder_outputs",
    }

    def _sanitize_kwargs(kwargs: dict) -> dict:
        # 허용 키만 남기고 모두 제거 (inputs_embeds, input_ids, attention_mask 등은 자동 제거)
        return {k: v for k, v in kwargs.items() if k in ALLOWED}

    # (a) peft 래퍼 자체 forward 패치
    _peft_forward_orig = model.forward
    def _peft_forward_patched(*args, **kwargs):
        kwargs = _sanitize_kwargs(kwargs)
        return _peft_forward_orig(*args, **kwargs)
    model.forward = _peft_forward_patched

    # (b) 내부 base_model.forward 패치 (peft가 내부에서 직접 호출하는 경로까지 차단)
    base = model.get_base_model() if hasattr(model, "get_base_model") else getattr(model, "base_model", None)
    if base is not None and hasattr(base, "forward"):
        _base_forward_orig = base.forward
        def _base_forward_patched(*args, **kwargs):
            kwargs = _sanitize_kwargs(kwargs)
            return _base_forward_orig(*args, **kwargs)
        base.forward = _base_forward_patched


    # 3) 콜레이터
    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        model_dtype=(torch.bfloat16 if torch_dtype == torch.bfloat16 else torch.float16),
    )

    # 4) 트레이너
    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        learning_rate=lr,
        num_train_epochs=num_train_epochs,
        logging_steps=logging_steps,
        eval_strategy="steps",   # ← 오탈자 수정 (eval_strategy -> evaluation_strategy)
        eval_steps=eval_steps,
        save_steps=save_steps,
        save_total_limit=2,
        fp16=(torch_dtype == torch.float16),
        bf16=(torch_dtype == torch.bfloat16),
        gradient_accumulation_steps=1,
        report_to="none",
        remove_unused_columns=False,  # 우리가 만든 'input_features/labels'만 사용
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        # tokenizer나 processing_class를 넘기지 않음 (Whisper는 input_features 경로)
    )

    trainer.train()


if __name__ == "__main__":
    main()
