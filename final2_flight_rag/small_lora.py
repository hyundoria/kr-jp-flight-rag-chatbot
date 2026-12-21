"""Qwen3.5 소형 모델(0.8B/2B)용 실행 래퍼.

기존 train_lora.py / curate_and_eval_qa.py 를 고치지 않고 그대로 실행하되, 두 가지만 바꾼다.
1. Qwen3.5 체크포인트는 멀티모달(Qwen3_5ForConditionalGeneration)로 저장돼 있어 AutoModelForCausalLM 이
   인식하지 못한다 → 텍스트 전용 Qwen3_5ForCausalLM 으로 로드한다 (학습·평가 모두 같은 클래스라 어댑터 키가 맞음).
2. Qwen3.5 는 24층 중 18층이 linear attention(gated delta)이라 q/k/v/o 이름이 6층에만 있다.
   4B LoRA 와 같은 범위(attention + MLP 전체)가 되도록 linear attention 의 in_proj_qkv, in_proj_z, out_proj 도 대상에 넣는다.

사용 예:
    python -m final2_flight_rag.small_lora final2_flight_rag.train_lora train --model Qwen/Qwen3.5-2B ...
    python -m final2_flight_rag.small_lora final2_flight_rag.curate_and_eval_qa eval --base Qwen/Qwen3.5-2B ...
"""
import runpy
import sys

import peft
import transformers

EXTRA_TARGETS = ["in_proj_qkv", "in_proj_z", "out_proj"]

_orig_from_pretrained = transformers.AutoModelForCausalLM.from_pretrained


def _from_pretrained(name, *args, **kwargs):
    if "Qwen3.5" in str(name):
        kwargs.pop("trust_remote_code", None)
        return transformers.Qwen3_5ForCausalLM.from_pretrained(name, *args, **kwargs)
    return _orig_from_pretrained(name, *args, **kwargs)


transformers.AutoModelForCausalLM.from_pretrained = _from_pretrained

_OrigLoraConfig = peft.LoraConfig


class _LoraConfig(_OrigLoraConfig):
    def __init__(self, *args, target_modules=None, **kwargs):
        if target_modules is not None:
            target_modules = list(target_modules) + [m for m in EXTRA_TARGETS if m not in target_modules]
        super().__init__(*args, target_modules=target_modules, **kwargs)


peft.LoraConfig = _LoraConfig

if __name__ == "__main__":
    target = sys.argv[1]
    sys.argv = [target] + sys.argv[2:]
    runpy.run_module(target, run_name="__main__", alter_sys=True)
