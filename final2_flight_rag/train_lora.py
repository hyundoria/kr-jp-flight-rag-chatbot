"""baenggipyo RAG 데이터 기반 Qwen-4B LoRA SFT 데이터셋 생성 · 학습 · 정량/정성 평가 파이프라인.

기능 (서브커맨드):
    1) make-data : docs.jsonl + facts.json → 누수 없는 Train / Val / Test(held-out) RAG Q&A 데이터셋 생성
    2) train     : Qwen-4B (기본 Qwen/Qwen3-4B) + PEFT LoRA SFT 학습 (assistant 응답 토큰만 loss 계산)
    3) eval      : Base Qwen-4B vs LoRA Qwen-4B 동일 테스트셋 정량/정성 평가 (정답률, 근거표시, 지어낸금액, ROUGE-L, 속도)

사용 예:
    python -m final2_flight_rag.train_lora make-data --docs outputs/final2_baenggipyo
    CUDA_VISIBLE_DEVICES=4 python -m final2_flight_rag.train_lora train --model Qwen/Qwen3-4B --epochs 2
    CUDA_VISIBLE_DEVICES=4 python -m final2_flight_rag.train_lora eval --model Qwen/Qwen3-4B --adapter outputs/final2_baenggipyo/lora_qwen3_4b
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from final2_flight_rag.baenggipyo_rag import CHAT_RULES
from final2_flight_rag.naver_docs import AIRPORT_KO, ORIGIN_KO, josa, won
from final2_flight_rag.qa_eval import (
    CHEAP,
    EXPENSIVE,
    REFUSE,
    SYSTEM_PROMPT,
    THINK_RE,
    apply_template,
    date_variants,
    load_model,
    normalize,
    numbers_in,
)

DEFAULT_OUT = Path("outputs/final2_baenggipyo")
FULL_SYSTEM = SYSTEM_PROMPT + CHAT_RULES


def ym_ko(ym: str) -> str:
    y, m = ym.split("-")
    return f"{y}년 {int(m)}월"


def route_q(f: dict) -> str:
    o = ORIGIN_KO[f["origin"]]
    d = AIRPORT_KO.get(f["dest"], f["dest"])
    direction = f.get("direction") or ("in" if f.get("kind") == "OW_in" else "out")
    return f"{o}→{d}" if direction == "out" else f"{d}→{o}"


def pick_distractors(docs: dict[str, dict], gold_id: str, rng: random.Random, n: int = 3) -> list[str]:
    g = docs[gold_id]
    same_route = [
        i
        for i, x in docs.items()
        if i != gold_id and x.get("origin") == g.get("origin") and x.get("dest") == g.get("dest")
    ]
    same_type = [i for i, x in docs.items() if i != gold_id and x["type"] == g["type"] and i not in same_route]
    pool = rng.sample(same_route, min(2, len(same_route))) + rng.sample(same_type, min(2, len(same_type)))
    rng.shuffle(pool)
    if len(pool) < n:
        others = [i for i in docs if i != gold_id and i not in pool]
        pool += rng.sample(others, min(n - len(pool), len(others)))
    return pool[:n]


def _clip_doc_preserving_hint(txt: str, cap: int, hint: str | None = None) -> str:
    if len(txt) <= cap:
        return txt
    if hint and hint in txt:
        lines = txt.splitlines()
        head = lines[:4]
        match_idx = next((i for i, l in enumerate(lines) if hint in l), -1)
        if match_idx >= 4:
            lo = max(4, match_idx - 4)
            hi = min(len(lines), match_idx + 6)
            snippet = "\n".join(head + ["...(중략)..."] + lines[lo:hi])
            if len(snippet) <= cap:
                return snippet
    return txt[:cap] + "\n...(중략)..."


def format_context(
    docs: dict[str, dict],
    ids: list[str],
    gold_id: str | None = None,
    hint: str | None = None,
    max_chars_gold: int = 1600,
    max_chars_distractor: int = 450,
) -> tuple[str, list[str]]:
    texts = []
    blocks = []
    for idx, doc_id in enumerate(ids, 1):
        txt = docs[doc_id]["text"]
        cap = max_chars_gold if (gold_id is None or doc_id == gold_id) else max_chars_distractor
        txt = _clip_doc_preserving_hint(txt, cap, hint=hint if doc_id == gold_id else None)
        texts.append(txt)
        blocks.append(f"[자료 {idx}]\n{txt}")
    return "\n\n".join(blocks), texts


# ---------------------------------------------------------------- 1. SFT + Held-out Eval 데이터셋 생성
def _build_candidates(docs: dict[str, dict], facts: list[dict], rng: random.Random) -> dict[str, list[dict]]:
    by_type: dict[str, list[dict]] = {}

    def push(
        qtype: str,
        group_key: str,
        question: str,
        gold_id: str,
        answer_tmpl: str,
        checks: dict,
        extra_ids=None,
        hint: str | None = None,
    ):
        if gold_id not in docs:
            return
        ids = [gold_id] + (extra_ids if extra_ids is not None else pick_distractors(docs, gold_id, rng, n=2))
        rng.shuffle(ids)
        gold_pos = ids.index(gold_id) + 1
        ctx_str, ctx_list = format_context(docs, ids, gold_id=gold_id, hint=hint)
        answer = answer_tmpl.format(cite=f"[자료 {gold_pos}]")
        by_type.setdefault(qtype, []).append(
            {
                "type": qtype,
                "group_key": group_key,
                "question": question,
                "context_ids": ids,
                "gold_doc": gold_id,
                "gold_pos": gold_pos,
                "context": ctx_list,
                "user_content": f"{ctx_str}\n\n질문: {question}",
                "reference_answer": answer,
                "checks": checks,
            }
        )

    ov = [f for f in facts if f["type"] == "overview" and f.get("months")]
    for f in ov:
        gid = f"overview:{f['origin']}-{f['dest']}:{f['kind']}"
        rq = route_q(f)
        gk = f"{f['origin']}-{f['dest']}"
        # 월최저가
        ym = rng.choice(list(f["months"]))
        m = f["months"][ym]
        push(
            "월최저가",
            gk,
            f"{rq} {f['kind_ko']} 직항, {ym_ko(ym)} 출발 최저가는 얼마야?",
            gid,
            f"{{cite}}에 따르면 {rq} {f['kind_ko']} 직항의 {ym_ko(ym)} 출발 최저가는 {won(m['min'])}입니다. "
            f"가장 저렴한 출발일은 {m['min_date']}이며, 해당 월 평균 가격은 {won(m['mean'])}입니다.",
            {"numbers": [m["min"]]},
            hint=ym_ko(ym),
        )
        # 최저출발일
        push(
            "최저출발일",
            gk,
            f"{rq} {josa(f['kind_ko'], '으로로')} 갈 때 전체 기간 중 가장 싼 출발일은 언제고 얼마야?",
            gid,
            f"{{cite}} 기준 {rq} {f['kind_ko']} 직항 전체 기간({f['first']}~{f['last']}) 중 "
            f"가장 저렴한 출발일은 {f['min_date']}이며 최저가는 {won(f['min'])}입니다. 전체 평균가는 {won(f['mean'])}입니다.",
            {"numbers": [f["min"]], "date": f["min_date"]},
            hint="전체 최저가",
        )
        # 요일
        wd = f["cheapest_weekday"]
        push(
            "요일",
            gk,
            f"{rq} {josa(f['kind_ko'], '은는')} 무슨 요일에 출발하는 게 평균적으로 가장 싸?",
            gid,
            f"{{cite}}의 출발 요일별 평균에 따르면 {rq} {f['kind_ko']} 직항은 {wd}요일 출발이 평균적으로 가장 저렴합니다.",
            {"weekday": wd},
            hint="출발 요일별 평균",
        )

    wf = [f for f in facts if f["type"] == "windows" and len(f.get("w_1주", {})) > 4]
    for f in wf:
        rq = route_q(f)
        gk = f"{f['origin']}-{f['dest']}"
        # 주평균
        wks = list(f["w_1주"])
        wk = rng.choice(wks[1 : min(12, len(wks) - 1)])
        w_val = round(f["w_1주"][wk])
        push(
            "주평균",
            gk,
            f"{rq} {f['kind_ko']}, {wk} 시작하는 주에 출발하면 평균 가격이 얼마야?",
            f"windows_week:{f['origin']}-{f['dest']}:{f['kind']}",
            f"{{cite}}에 따르면 {rq} {f['kind_ko']} 직항의 {wk} 시작 주간 출발 평균 가격은 {won(w_val)}입니다.",
            {"numbers": [w_val]},
            hint=wk,
        )
        # 월평균
        ms = list(f.get("w_1달", {}))
        if ms:
            ym = rng.choice(ms[: min(8, len(ms))])
            m_val = round(f["w_1달"][ym])
            push(
                "월평균",
                gk,
                f"{rq} {f['kind_ko']} {ym_ko(ym[:7])} 출발 평균 가격 알려줘.",
                f"windows_long:{f['origin']}-{f['dest']}:{f['kind']}",
                f"{{cite}}에 따르면 {rq} {f['kind_ko']} 직항의 {ym_ko(ym[:7])} 출발 평균 가격은 {won(m_val)}입니다.",
                {"numbers": [m_val]},
                hint=f"{ym_ko(ym[:7])} 출발",
            )

    # 출발지비교 (인천 vs 청주)
    for f in [x for x in facts if x["type"] == "compare"]:
        city = AIRPORT_KO.get(f["dest"], f["dest"])
        diff_v = round(f["diff"])
        push(
            "출발지비교",
            f"CMP-{f['dest']}",
            f"{city} {f['kind_ko']} 직항, 인천이랑 청주 중 어디가 평균적으로 더 싸고 얼마나 차이 나?",
            f"compare:{f['dest']}:{f['kind']}",
            f"{{cite}}에 따르면 {city} {f['kind_ko']} 직항(공통 {f['n']}일 비교) 평균은 "
            f"인천 {won(f['icn_mean'])}, 청주 {won(f['cjj_mean'])}입니다. "
            f"따라서 평균적으로 {f['cheaper']} 출발이 {won(diff_v)} 더 저렴합니다.",
            {"choice": f["cheaper"], "numbers": [diff_v]},
        )

    # 왕복 vs 편도 (2박3일~8박9일)
    for f in [x for x in facts if x["type"] == "triplen" and x.get("ow_cmp")]:
        rq = route_q(f)
        gk = f"{f['origin']}-{f['dest']}"
        for d_key in rng.sample(list(f["ow_cmp"]), min(2, len(f["ow_cmp"]))):
            d = int(d_key)
            delta = f["ow_cmp"][d_key]
            abs_v = round(abs(delta))
            if delta < 0:
                ans = (
                    f"{{cite}}에 따르면 {rq} {d-1}박{d}일 일정은 왕복으로 구매하는 것이 편도 2장보다 "
                    f"평균 {won(abs_v)} 더 저렴합니다. 따라서 예, 왕복으로 사는 것이 더 쌉니다."
                )
            else:
                ans = (
                    f"{{cite}}에 따르면 {rq} {d-1}박{d}일 일정은 왕복이 편도 2장보다 평균 {won(abs_v)} 더 비쌉니다. "
                    f"따라서 아니오, 편도 2장으로 따로 구매하는 편이 더 저렴합니다."
                )
            push(
                "왕복vs편도",
                gk,
                f"{rq} {d-1}박{d}일 일정이면 왕복으로 사는 게 편도 2장보다 싸?",
                f"triplen:{f['origin']}-{f['dest']}",
                ans,
                {"yesno": "예" if delta < 0 else "아니오", "numbers": [abs_v]},
            )

    # 네이버 vs 스카이스캐너 비교 (NEW!)
    for f in [x for x in facts if x["type"] == "source_compare"]:
        rq = route_q(f)
        gk = f"{f['origin']}-{f['dest']}"
        gid = f"source_compare:{f['origin']}-{f['dest']}"
        if f.get("live_pairs"):
            for lp in rng.sample(f["live_pairs"], min(3, len(f["live_pairs"]))):
                nv, sk = lp["naver_krw"], lp["sky_krw"]
                cheaper = "스카이스캐너" if sk < nv else "네이버"
                diff_v = abs(sk - nv)
                card_part = (
                    f" (네이버 카드할인 적용 시 {won(lp['naver_card_krw'])})" if lp.get("naver_card_krw") else ""
                )
                seller_part = f"({lp['sky_seller']})" if lp.get("sky_seller") else ""
                push(
                    "플랫폼비교",
                    gk,
                    f"{rq} {lp['departure_date']} 출발 {lp['kind_ko']} 직항, 네이버랑 스카이스캐너 중 어디가 더 싸고 얼마야?",
                    gid,
                    f"{{cite}}에 따르면 {rq} {lp['departure_date']} 출발 {lp['kind_ko']} 직항 실시간 최저가는 "
                    f"일반 결제 기준 네이버 {won(nv)}{card_part}, 스카이스캐너 {won(sk)}{seller_part}입니다. "
                    f"일반 결제 기준으로는 {cheaper}가 {won(diff_v)} 더 저렴합니다.",
                    {"numbers": [nv, sk], "platform": cheaper},
                    hint=f"{lp['departure_date']} {lp['kind_ko']}",
                )
        elif f.get("ow_cal_cmp", {}).get("out"):
            c = f["ow_cal_cmp"]["out"]
            diff_v = round(c["diff"])
            push(
                "플랫폼비교",
                gk,
                f"{rq} 편도 직항 달력 가격, 네이버랑 스카이스캐너 중 평균적으로 어디가 더 싸?",
                gid,
                f"{{cite}}에 따르면 {rq} 한국→일본 편도 달력({c['n']}일 비교) 평균은 "
                f"네이버 {won(c['naver_mean'])}, 스카이스캐너 {won(c['sky_mean'])}으로 "
                f"{c['cheaper']}가 평균 {won(diff_v)} 더 저렴합니다.",
                {"numbers": [diff_v], "platform": c["cheaper"]},
            )

    # 지난 60일 가격 추이 (NEW!)
    for f in [x for x in facts if x["type"] == "trend" and x.get("dep_stats")]:
        rq = route_q(f)
        gk = f"{f['origin']}-{f['dest']}"
        gid = f"trend:{f['origin']}-{f['dest']}:{f['kind']}"
        dep = rng.choice(list(f["dep_stats"]))
        st = f["dep_stats"][dep]
        if st["n_days"] < 5:
            continue
        chg = f"{won(abs(st['delta']))} 상승" if st["delta"] >= 0 else f"{won(abs(st['delta']))} 하락"
        push(
            "60일추이",
            gk,
            f"{rq} {f['kind_ko']} {dep} 출발 항공권, 지난 60일 동안 최저가랑 평균 가격이 얼마였어?",
            gid,
            f"{{cite}}에 따르면 {rq} {f['kind_ko']} {dep} 출발 항공권은 지난 60일({st['n_days']}일 기록) 동안 "
            f"최저 {won(st['min'])}(출발 {st['min_lead']}일 전), 평균 {won(st['mean'])}, 최고 {won(st['max'])}였습니다. "
            f"최근 가격은 {won(st['latest'])}으로 초기 대비 {chg}했습니다.",
            {"numbers": [st["min"], round(st["mean"])]},
        )

    # 지난 60일 기반 예매 시점 분석 (NEW!)
    for f in [x for x in facts if x["type"] == "lead" and x.get("cheapest_bucket") and len(x.get("buckets", [])) >= 2]:
        rq = route_q(f)
        gk = f"{f['origin']}-{f['dest']}"
        gid = f"lead:{f['origin']}-{f['dest']}:{f['kind']}"
        cb = f["cheapest_bucket"]
        cb_mean = round(f["cheapest_bucket_mean"])
        med_txt = (
            f" 같은 출발일을 7일 이상 추적한 기준으로는 출발 {f['median_best_lead']}일 전(중앙값)이 가장 저렴했습니다."
            if f.get("median_best_lead") is not None
            else ""
        )
        push(
            "예매시점",
            gk,
            f"{rq} {f['kind_ko']} 직항은 지난 60일 이력 기준 출발 며칠 전에 예매하는 게 평균적으로 제일 싸?",
            gid,
            f"{{cite}}의 지난 60일 실제 가격 변동 이력 분석에 따르면 {rq} {f['kind_ko']} 직항은 "
            f"출발 {cb} 구간의 평균 가격이 {won(cb_mean)}으로 가장 저렴합니다.{med_txt}",
            {"numbers": [cb_mean], "bucket": cb},
        )

    # 답없음 (할루시네이션 방지)
    have = {(f["origin"], f["dest"]) for f in ov}
    missing = [
        (o, d)
        for o in ORIGIN_KO
        if f"routes:{o}" in docs
        for d in ["HND", "HKD", "KOJ", "ISG", "SDJ", "OKJ", "AOJ", "IBR", "OBO", "UKB", "SHI", "TAK", "YGJ", "TKS"]
        if (o, d) not in have
    ]
    for o, d in missing:
        pool = [i for i in docs if i.startswith(f"overview:{o}-")]
        extra = rng.sample(pool, min(3, len(pool)))
        city = AIRPORT_KO.get(d, d)
        push(
            "답없음",
            f"MISS-{o}-{d}",
            f"{ORIGIN_KO[o]}→{city} 직항 편도 최저가 얼마야?",
            f"routes:{o}",
            f"제공된 자료로는 답할 수 없습니다. {{cite}}의 {ORIGIN_KO[o]}({o}) 출발 일본 직항 노선 목록에 "
            f"{city}({d}) 노선이 포함되어 있지 않아 가격 정보를 확인할 수 없습니다.",
            {"refuse": True},
            extra_ids=extra,
        )
    return by_type


def make_data(docs_dir: Path, train_per_type: int, val_per_type: int, test_per_type: int, seed: int):
    docs = {x["id"]: x for x in map(json.loads, open(docs_dir / "docs.jsonl", encoding="utf-8"))}
    facts = json.load(open(docs_dir / "facts.json", encoding="utf-8"))
    rng = random.Random(seed)
    by_type = _build_candidates(docs, facts, rng)

    train_items, val_items, test_items = [], [], []
    for qtype, pool in sorted(by_type.items()):
        rng.shuffle(pool)
        # gold_doc + group_key 로 그룹핑하여 Test 에 쓰인 노선/문서가 Train 에 누수되지 않게 분리
        by_group: dict[str, list[dict]] = {}
        for it in pool:
            split_key = it["group_key"] if qtype == "답없음" else it["gold_doc"]
            by_group.setdefault(split_key, []).append(it)
        doc_keys = list(by_group.keys())
        rng.shuffle(doc_keys)

        n_test = min(test_per_type, max(1, len(doc_keys) // 4))
        n_val = min(val_per_type, max(1, (len(doc_keys) - n_test) // 5))
        test_docs = set(doc_keys[:n_test])
        val_docs = set(doc_keys[n_test : n_test + n_val])
        train_docs = set(doc_keys[n_test + n_val :])

        t_list = [by_group[k][0] for k in test_docs]
        v_list = [by_group[k][0] for k in val_docs]
        tr_list = [it for k in train_docs for it in by_group[k]][:train_per_type]

        for idx, it in enumerate(t_list, 1):
            it["qid"] = f"{qtype}-{idx:02d}"
            test_items.append(it)
        for idx, it in enumerate(v_list, 1):
            it["qid"] = f"val-{qtype}-{idx:02d}"
            val_items.append(it)
        for idx, it in enumerate(tr_list, 1):
            it["qid"] = f"tr-{qtype}-{idx:02d}"
            train_items.append(it)

    rng.shuffle(train_items)
    rng.shuffle(val_items)

    def write_jsonl(path: Path, rows: list[dict]):
        with open(path, "w", encoding="utf-8") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(docs_dir / "sft_train.jsonl", train_items)
    write_jsonl(docs_dir / "sft_val.jsonl", val_items)
    write_jsonl(docs_dir / "eval_test.jsonl", test_items)

    print(f"Train: {len(train_items)}개 {dict(Counter(x['type'] for x in train_items))}")
    print(f"Val  : {len(val_items)}개 {dict(Counter(x['type'] for x in val_items))}")
    print(f"Test : {len(test_items)}개 {dict(Counter(x['type'] for x in test_items))}")


# ---------------------------------------------------------------- 2. Qwen-4B LoRA Fine-tuning (Pascal P100 FP16 안전)
def _tokenize_sft_example(tok, item: dict, max_len: int) -> dict[str, list[int]] | None:
    prompt_msgs = [
        {"role": "system", "content": FULL_SYSTEM},
        {"role": "user", "content": item["user_content"]},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": item["reference_answer"]}]
    prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full_text = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)

    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_len:
        if len(prompt_ids) >= max_len - 48:
            return None
        full_ids = full_ids[:max_len]
    ans_ids = full_ids[len(prompt_ids) :]
    if not ans_ids:
        return None
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "ans_ids": ans_ids,
        "prompt_len": len(prompt_ids),
    }


def train_lora(
    docs_dir: Path,
    model_name: str,
    adapter_out: Path,
    *,
    epochs: int = 2,
    lr: float = 2e-4,
    grad_accum: int = 8,
    max_len: int = 1600,
    lora_r: int = 16,
    lora_alpha: int = 32,
    seed: int = 42,
):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_raw = [json.loads(l) for l in open(docs_dir / "sft_train.jsonl", encoding="utf-8")]
    val_raw = [json.loads(l) for l in open(docs_dir / "sft_val.jsonl", encoding="utf-8")]

    t0 = time.time()
    print(f"[LoRA] 모델 로드 중: {model_name} (GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_ds = [x for x in (_tokenize_sft_example(tok, it, max_len) for it in train_raw) if x is not None]
    val_ds = [x for x in (_tokenize_sft_example(tok, it, max_len) for it in val_raw) if x is not None]
    print(
        f"[LoRA] 토크나이징 완료: train {len(train_ds)}/{len(train_raw)}, val {len(val_ds)}/{len(val_raw)} "
        f"(평균 길이 {sum(len(x['input_ids']) for x in train_ds)/max(1,len(train_ds)):.0f} tok)",
        flush=True,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # LoRA 학습 파라미터는 fp32 로 유지하고 forward 만 fp16 autocast (Tesla P100 sm_60 안정성 확보)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(train_ds) / grad_accum) * epochs
    warmup_steps = max(2, int(total_steps * 0.1))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    import torch.nn.functional as F

    def compute_answer_loss(ex: dict) -> torch.Tensor:
        inp = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
        att = torch.tensor([ex["attention_mask"]], dtype=torch.long, device=device)
        ans = torch.tensor(ex["ans_ids"], dtype=torch.long, device=device)
        keep_k = len(ex["ans_ids"]) + 1  # 정답 토큰 직전 위치부터 끝까지만 lm_head 투영 (VRAM ~1.4GB 절감)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            out = model(input_ids=inp, attention_mask=att, logits_to_keep=keep_k)
            logits_ans = out.logits[0, :-1, :].float()
            return F.cross_entropy(logits_ans, ans)

    @torch.no_grad()
    def evaluate_loss() -> float:
        model.eval()
        losses = []
        for ex in val_ds:
            loss = compute_answer_loss(ex)
            if torch.isfinite(loss):
                losses.append(float(loss.item()))
        model.train()
        return sum(losses) / max(1, len(losses))

    init_val = evaluate_loss()
    print(f"[LoRA] 초기 Val Loss (학습 전): {init_val:.4f}", flush=True)

    history = [{"step": 0, "epoch": 0.0, "val_loss": round(init_val, 4)}]
    best_val = init_val
    adapter_out.mkdir(parents=True, exist_ok=True)
    global_step = 0

    for ep in range(1, epochs + 1):
        rng = random.Random(seed + ep)
        order = list(range(len(train_ds)))
        rng.shuffle(order)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_n = 0

        for i, idx in enumerate(order, 1):
            ex = train_ds[idx]
            raw_loss = compute_answer_loss(ex)
            loss = raw_loss / grad_accum
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            running_loss += float(raw_loss.item())
            running_n += 1

            if i % grad_accum == 0 or i == len(order):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0 or i == len(order):
                    avg_tr = running_loss / max(1, running_n)
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"  [Epoch {ep}/{epochs} | Step {global_step}/{total_steps}] "
                        f"train_loss={avg_tr:.4f} lr={cur_lr:.2e} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )
                    history.append(
                        {
                            "step": global_step,
                            "epoch": round(ep - 1 + i / len(order), 2),
                            "train_loss": round(avg_tr, 4),
                            "lr": cur_lr,
                        }
                    )
                    running_loss, running_n = 0.0, 0

        val_loss = evaluate_loss()
        print(f"[LoRA] Epoch {ep} 완료 → val_loss={val_loss:.4f} (best={best_val:.4f})", flush=True)
        history.append({"step": global_step, "epoch": float(ep), "val_loss": round(val_loss, 4)})
        if val_loss <= best_val:
            best_val = val_loss
            model.save_pretrained(adapter_out)
            tok.save_pretrained(adapter_out)

    # 최종 체크포인트가 한 번도 저장 안 됐으면 저장
    if not (adapter_out / "adapter_config.json").exists():
        model.save_pretrained(adapter_out)
        tok.save_pretrained(adapter_out)

    peak_gb = round(torch.cuda.max_memory_allocated(0) / 2**30, 2) if torch.cuda.is_available() else 0.0
    train_meta = {
        "base_model": model_name,
        "adapter_dir": str(adapter_out),
        "epochs": epochs,
        "lr": lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "init_val_loss": round(init_val, 4),
        "best_val_loss": round(best_val, 4),
        "peak_gpu_gb": peak_gb,
        "train_seconds": round(time.time() - t0, 1),
        "history": history,
    }
    with open(adapter_out / "train_log.json", "w", encoding="utf-8") as f:
        json.dump(train_meta, f, ensure_ascii=False, indent=2)
    print(f"[LoRA] 학습 완료! 어댑터 저장 → {adapter_out} (peak VRAM {peak_gb} GB, {train_meta['train_seconds']}s)")


# ---------------------------------------------------------------- 3. 정량/정성 평가 (Base vs LoRA)
def grade_extended(item: dict, ans: str) -> dict[str, Any]:
    c = item["checks"]
    r: dict[str, Any] = {}
    ans_n = normalize(ans)
    nums = numbers_in(ans_n)
    if "numbers" in c:
        r["number"] = all(any(abs(n - g) <= max(1, 0.005 * g) for n in nums) for g in c["numbers"])
    if "date" in c:
        r["date"] = any(v in ans_n for v in date_variants(c["date"]))
    if "weekday" in c:
        wd = c["weekday"]
        r["weekday"] = bool(re.search(rf"{wd}요일|요일은\s*\**\s*{wd}(?![가-힣])|\*\*{wd}(?![가-힣])", ans_n))
    if "choice" in c:
        m = re.search(r"(인천|청주)[^.\n]{0,35}?" + CHEAP, ans_n)
        r["choice"] = bool(m and m.group(1) == c["choice"])
    if "platform" in c:
        m = re.search(r"(네이버|스카이스캐너)[^.\n]{0,35}?" + CHEAP, ans_n)
        r["platform"] = bool(m and m.group(1) == c["platform"])
    if "bucket" in c:
        r["bucket"] = c["bucket"] in ans_n or c["bucket"].replace("일 전", "") in ans_n
    if "yesno" in c:
        pos = re.search(r"편도[^.\n]{0,18}(보다|대비)[^.\n]{0,30}" + CHEAP, ans_n) or re.search(
            r"(따라서\s*)?(네|예)[,.\s]", ans_n
        )
        neg = re.search(
            r"왕복[^.\n]{0,15}(이|은|가)\s[^.\n]{0,20}(보다|대비)[^.\n]{0,30}" + EXPENSIVE
            + r"|왕복[^.\n]{0,15}(이|은|가)\s*(더\s*)?" + EXPENSIVE
            + r"|편도[^.\n]{0,18}(구매|사는|구입|따로)[^.\n]{0,12}(것이|게|편이)\s*(더\s*)?" + CHEAP
            + r"|(따라서\s*)?아니",
            ans_n,
        )
        r["yesno"] = bool(pos and not neg) if c["yesno"] == "예" else bool(neg and not pos)
    if c.get("refuse") or (item.get("type") == "답없음" and "must_contain" in c and not c["must_contain"]):
        r["refuse"] = any(k in ans_n for k in REFUSE) and not any(n >= 10000 for n in nums)
    if "must_contain" in c and c["must_contain"]:
        ok_mc = True
        for tok in c["must_contain"]:
            tok_s = str(tok).strip()
            tok_clean = tok_s.replace(",", "")
            if re.fullmatch(r"\d+(?:\.\d+)?", tok_clean):
                g = float(tok_clean)
                if not any(abs(n - g) <= max(1, 0.005 * g) for n in nums):
                    ok_mc = False
                    break
            elif tok_s not in ans_n:
                ok_mc = False
                break
        r["must_contain"] = ok_mc

    ctx_text = "\n".join(item["context"]) if "context" in item else item["user_content"].rsplit("질문:", 1)[0]
    ctx_nums = set(numbers_in(ctx_text))
    fabricated = [n for n in nums if n >= 1000 and not any(abs(n - x) <= max(1, 0.005 * x) for x in ctx_nums)]
    r["cite"] = bool(re.search(r"\[?자료\s*\d", ans_n))
    r["pass"] = all(v for k, v in r.items() if k not in ("cite",))
    r["fabricated"] = fabricated
    return r


def _rouge_l_char(ref: str, pred: str) -> float:
    """한국어 공백/조사 변형에 강건한 문자 단위 LCS ROUGE-L F1."""
    a = re.sub(r"\s+", "", ref)
    b = re.sub(r"\s+", "", pred)
    if not a or not b:
        return 0.0
    # 메모리 절약형 2행 DP
    prev = [0] * (len(b) + 1)
    for ch in a:
        curr = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            curr[j] = prev[j - 1] + 1 if ch == cb else max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[-1]
    p = lcs / len(b)
    r = lcs / len(a)
    return (2 * p * r / (p + r)) if (p + r) else 0.0


def eval_models(
    docs_dir: Path,
    model_name: str,
    adapter_path: Path | None,
    *,
    dtype: str = "fp16",
    max_new_tokens: int = 280,
    limit: int | None = None,
):
    import pandas as pd
    import torch
    from peft import PeftModel

    items = [json.loads(l) for l in open(docs_dir / "eval_test.jsonl", encoding="utf-8")][:limit]
    eval_dir = docs_dir / "lora_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    runs: list[tuple[str, Path | None]] = [(f"{model_name} (Base)", None)]
    if adapter_path and adapter_path.exists():
        runs.append((f"{model_name} + LoRA", adapter_path))

    summary_rows = []
    per_model_outputs: dict[str, list[dict]] = {}

    for label, ap in runs:
        t_load = time.time()
        tok, model = load_model(model_name, dtype)
        if ap is not None:
            model = PeftModel.from_pretrained(model, str(ap))
            model = model.merge_and_unload()
            model.eval()
        dev = next(model.parameters()).device
        print(f"\n[EVAL] {label} 로드 완료 ({time.time()-t_load:.1f}s), 테스트 {len(items)}문항 시작", flush=True)

        rows_out = []
        by_type: dict[str, list[bool]] = {}
        for k, it in enumerate(items, 1):
            msgs = [
                {"role": "system", "content": FULL_SYSTEM},
                {"role": "user", "content": it["user_content"]},
            ]
            enc = apply_template(tok, msgs).to(dev)
            n_in = enc["input_ids"].shape[1]
            t1 = time.time()
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                )
            secs = time.time() - t1
            n_out = int(out.shape[1] - n_in)
            ans = THINK_RE.sub("", tok.decode(out[0, n_in:], skip_special_tokens=True)).strip()
            g = grade_extended(it, ans)
            rl = _rouge_l_char(it["reference_answer"], ans)
            by_type.setdefault(it["type"], []).append(g["pass"])
            rec = {
                "qid": it["qid"],
                "type": it["type"],
                "question": it["question"],
                "reference_answer": it["reference_answer"],
                "predicted_answer": ans,
                "pass": g["pass"],
                "cite": g["cite"],
                "fabricated": bool(g["fabricated"]),
                "rouge_l": round(rl, 4),
                "seconds": round(secs, 2),
                "out_tokens": n_out,
            }
            rows_out.append(rec)
            print(
                f"  [{k}/{len(items)}] {it['qid']} pass={int(g['pass'])} cite={int(g['cite'])} "
                f"fab={int(bool(g['fabricated']))} rl={rl:.2f} {secs:.1f}s | {ans[:65]!r}",
                flush=True,
            )

        slug = "lora" if ap is not None else "base"
        pd.DataFrame(rows_out).to_csv(eval_dir / f"predictions_{slug}.csv", index=False)
        with open(eval_dir / f"predictions_{slug}.jsonl", "w", encoding="utf-8") as fo:
            for r in rows_out:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        per_model_outputs[slug] = rows_out

        n = len(rows_out)
        tok_s = sum(r["out_tokens"] for r in rows_out) / max(1e-9, sum(r["seconds"] for r in rows_out))
        summary_rows.append(
            {
                "model": label,
                "n": n,
                "정답률": sum(r["pass"] for r in rows_out) / n,
                "근거표시": sum(r["cite"] for r in rows_out) / n,
                "지어낸금액": sum(r["fabricated"] for r in rows_out) / n,
                "ROUGE-L": sum(r["rouge_l"] for r in rows_out) / n,
                "평균초": sum(r["seconds"] for r in rows_out) / n,
                "tok/s": tok_s,
                **{t: sum(v) / len(v) for t, v in sorted(by_type.items())},
            }
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(eval_dir / "eval_summary.csv", index=False)
    (eval_dir / "eval_summary.md").write_text(df_sum.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")
    print("\n=== 정량 평가 비교표 (Base vs LoRA) ===")
    print(df_sum.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 정성 비교 샘플 저장 (Base 실패 → LoRA 성공 우선)
    if "base" in per_model_outputs and "lora" in per_model_outputs:
        pairs = []
        for b, l in zip(per_model_outputs["base"], per_model_outputs["lora"]):
            pairs.append(
                {
                    "qid": b["qid"],
                    "type": b["type"],
                    "question": b["question"],
                    "reference": b["reference_answer"],
                    "base_answer": b["predicted_answer"],
                    "base_pass": b["pass"],
                    "base_cite": b["cite"],
                    "lora_answer": l["predicted_answer"],
                    "lora_pass": l["pass"],
                    "lora_cite": l["cite"],
                }
            )
        pairs.sort(key=lambda x: (-(int(x["lora_pass"]) - int(x["base_pass"])), -(int(x["lora_cite"]) - int(x["base_cite"]))))
        with open(eval_dir / "qualitative_compare.json", "w", encoding="utf-8") as fo:
            json.dump(pairs, fo, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("make-data")
    m.add_argument("--docs", type=Path, default=DEFAULT_OUT)
    m.add_argument("--train-per-type", type=int, default=32)
    m.add_argument("--val-per-type", type=int, default=4)
    m.add_argument("--test-per-type", type=int, default=5)
    m.add_argument("--seed", type=int, default=42)

    t = sub.add_parser("train")
    t.add_argument("--docs", type=Path, default=DEFAULT_OUT)
    t.add_argument("--model", default="Qwen/Qwen3-4B")
    t.add_argument("--out", type=Path, default=DEFAULT_OUT / "lora_qwen3_4b")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--grad-accum", type=int, default=8)
    t.add_argument("--max-len", type=int, default=2400)
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--lora-alpha", type=int, default=32)
    t.add_argument("--seed", type=int, default=42)

    e = sub.add_parser("eval")
    e.add_argument("--docs", type=Path, default=DEFAULT_OUT)
    e.add_argument("--model", default="Qwen/Qwen3-4B")
    e.add_argument("--adapter", type=Path, default=DEFAULT_OUT / "lora_qwen3_4b")
    e.add_argument("--dtype", default="fp16")
    e.add_argument("--max-new-tokens", type=int, default=280)
    e.add_argument("--limit", type=int)

    a = ap.parse_args()
    if a.cmd == "make-data":
        make_data(a.docs, a.train_per_type, a.val_per_type, a.test_per_type, a.seed)
    elif a.cmd == "train":
        train_lora(
            a.docs,
            a.model,
            a.out,
            epochs=a.epochs,
            lr=a.lr,
            grad_accum=a.grad_accum,
            max_len=a.max_len,
            lora_r=a.lora_r,
            lora_alpha=a.lora_alpha,
            seed=a.seed,
        )
    else:
        eval_models(a.docs, a.model, a.adapter, dtype=a.dtype, max_new_tokens=a.max_new_tokens, limit=a.limit)


if __name__ == "__main__":
    main()
