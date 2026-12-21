#!/usr/bin/env python3
"""실전 End-to-End RAG 평가 스크립트 (검색기 FAISS+SQL도구 → Qwen3.5-2B LoRA v3 → 사후 검증).

오프라인 QA 평가(골드 문서 고정)와 달리, 실제 사용자 질문만 입력해
1) BaenggipyoRetriever(FAISS + 규칙 파서 + SQL 도구)가 3,700+ 청크 중 정확한 근거를 찾아오는지(Retrieval Hit)
2) Qwen3.5-2B + LoRA v3가 검색된 문서만으로 환각 0% · 산술 오류 0% · 출처 인용 100% 답변을 생성하는지
를 30개 실전 시나리오(월평균·예매시점·특정날짜·계산기·예산추천·월간비교·인원비교·시간대조건·조건부거절 등)로 측정한다.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from final2_flight_rag.baenggipyo_rag import Retriever, parse_query
from final2_flight_rag.flight_tools import run_flight_tools, verify_arithmetic
from final2_flight_rag.train_lora import REFUSE, SYSTEM_PROMPT, normalize, numbers_in

DOCS_DIR = Path("outputs/final2_baenggipyo")
DB_PATH = Path("data/baenggipyo/baenggipyo.db")
MODEL_NAME = "Qwen/Qwen3.5-2B"
ADAPTER_DIR = Path("outputs/final2_baenggipyo/q35_2b_v3_resplit/lora")
OUT_DIR = Path("outputs/final2_baenggipyo/e2e_eval")

# (qid, category, question, expected_doc_types, expected_dest, is_refusal)
E2E_QUERIES = [
    # 1. 월평균 & 예매시점 (신규 코드 사전 요약 검증, 미야코지마 포함)
    ("e2e-01", "월평균", "2027년 2월 출발 인천→미야코지마 왕복 2박3일 월평균 가격과 가장 싼 달은?", {"overview", "windows_long"}, "SHI", False),
    ("e2e-02", "월평균", "2027년 1월 출발 인천→오사카 간사이 왕복 3박4일 월평균과 최저 월 알려줘", {"overview", "windows_long"}, "KIX", False),
    ("e2e-03", "월평균", "2027년 3월 출발 청주→후쿠오카 왕복 3박4일 월평균 얼마야?", {"overview", "windows_long"}, "FUK", False),
    ("e2e-04", "월평균", "인천→삿포로 왕복 4박5일 월평균이 가장 싼 달은 언제야?", {"overview", "windows_long"}, "CTS", False),
    ("e2e-05", "예매시점", "인천→도쿄 나리타 왕복 3박4일 며칠 전에 예매하는 게 제일 싸?", {"lead", "trend"}, "NRT", False),
    ("e2e-06", "예매시점", "인천→오사카 간사이 편도 가는 편 언제 예매하면 가장 저렴해?", {"lead", "trend"}, "KIX", False),
    ("e2e-07", "예매시점", "청주→후쿠오카 왕복 3박4일 출발 며칠 전에 사는 게 제일 저렴해?", {"lead", "trend"}, "FUK", False),
    ("e2e-08", "예매시점", "인천→나고야 왕복 4박5일 예매 시점별로 언제 제일 싸?", {"lead", "trend"}, "NGO", False),
    # 2. 특정날짜 · 계산기 · 예산추천 · 월간비교 · 인원비교 (SQL 도구 + AST 계산기)
    ("e2e-09", "특정날짜", "2.10~2.16 인천→나고야 6박7일 왕복 최저가 알려줘", {"exact_date"}, "NGO", False),
    ("e2e-10", "특정날짜", "1.1~1.5 인천→도쿄 나리타 4박5일 왕복 최저가 얼마야?", {"exact_date"}, "NRT", False),
    ("e2e-11", "계산기", "2.10~2.16 인천→나고야 2명이서 가면 단순 합계 얼마야?", {"exact_date", "group_split"}, "NGO", False),
    ("e2e-12", "계산기", "1.1~1.5 인천→후쿠오카 3명이서 가고 호텔비 50만원 더하면 총 얼마야?", {"exact_date"}, "FUK", False),
    ("e2e-13", "예산추천", "2월에 인천 출발 3박4일 30만원 이하 일본 소도시 추천해줘", {"tool_calc"}, None, False),
    ("e2e-14", "예산추천", "3월 청주 출발 3박4일 35만원 이하로 갈 수 있는 일본 노선 추천해줘", {"tool_calc"}, None, False),
    ("e2e-15", "월간비교", "인천→도쿄 나리타 3박4일 1월이랑 3월 평균 가격 차이 얼마야?", {"month_compare", "overview", "windows_long"}, "NRT", False),
    ("e2e-16", "월간비교", "인천→삿포로 4박5일 2월이랑 4월 평균 가격 차이 알려줘", {"month_compare", "overview", "windows_long"}, "CTS", False),
    ("e2e-17", "인원비교", "인천→나고야 2명이서 갈 때 한 번에 예매하는 게 1인씩 분할하는 것보다 싸?", {"group_split"}, "NGO", False),
    ("e2e-18", "인원비교", "인천→오사카 간사이 2인 동시 예매랑 1인 분할 예매 가격 비교해줘", {"group_split"}, "KIX", False),
    # 3. 시간대조건 (신규 시간대 필터)
    ("e2e-19", "시간대조건", "인천 오전 출국, 나고야 오후 출국, 2.10~2.16 비행기 가격 알려줘", {"exact_date"}, "NGO", False),
    ("e2e-20", "시간대조건", "청주 오전 출국, 오사카 간사이 오후 귀국, 2/10~2/12 비행기 최저가 얼마야?", {"exact_date"}, "KIX", False),
    ("e2e-21", "시간대조건", "2/10~2/13 인천→후쿠오카 오전 출국 오후 귀국 최저가 알려줘", {"exact_date"}, "FUK", False),
    ("e2e-22", "시간대조건", "2/10~2/14 인천→도쿄 나리타 오전 출국 항공권 최저가 알려줘", {"exact_date"}, "NRT", False),
    # 4. 요일 · 출발지비교 · 플랫폼비교 · 60일추이
    ("e2e-23", "요일", "인천→오사카 간사이 왕복 3박4일 무슨 요일에 출발하는 게 제일 싸?", {"overview"}, "KIX", False),
    ("e2e-24", "출발지비교", "오사카 간사이 왕복 3박4일 인천 출발이랑 청주 출발 중 어디가 더 저렴해?", {"compare"}, "KIX", False),
    ("e2e-25", "플랫폼비교", "인천→도쿄 나리타 편도 가격, 네이버랑 스카이스캐너 중 어디가 더 싸?", {"source_compare"}, "NRT", False),
    ("e2e-26", "60일추이", "인천→도쿄 나리타 왕복 3박4일 지난 60일 가격 변동 추이 알려줘", {"trend"}, "NRT", False),
    # 5. 조건부 거절 (답없음)
    ("e2e-27", "답없음", "인천→오사카 간사이 비즈니스석 왕복 최저가 얼마야?", {"overview", "live_flights"}, "KIX", True),
    ("e2e-28", "답없음", "인천→도쿄 나리타 위탁수하물 20kg 포함 최저가 알려줘", {"overview", "live_flights"}, "NRT", True),
    ("e2e-29", "답없음", "청주→니가타 직항 왕복 최저가 얼마야?", {"route_list", "overview", "static"}, None, True),
    ("e2e-30", "답없음", "인천→후쿠오카 마일리지 좌석 가격 얼마야?", {"overview", "live_flights"}, "FUK", True),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ret = Retriever(DOCS_DIR)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float16, device_map="auto", local_files_only=True
    )
    model = PeftModel.from_pretrained(base, str(ADAPTER_DIR)).eval()

    results = []
    by_cat = defaultdict(list)

    for idx, (qid, cat, q_txt, exp_types, exp_dest, is_refuse) in enumerate(E2E_QUERIES, 1):
        t0 = time.monotonic()
        parsed = parse_query(q_txt)
        tool_docs = run_flight_tools(DB_PATH, parsed, allow_live=False)
        hits = ret.search(parsed, 4)
        if tool_docs:
            hits = tool_docs + hits[: max(2, 4 - len(tool_docs))]
        ret_ms = round((time.monotonic() - t0) * 1000, 1)

        # Retrieval Hit 판정
        hit_types = {h.get("type") for h in hits}
        hit_dests = {h.get("dest") for h in hits if h.get("dest")}
        type_ok = bool(hit_types & exp_types) or is_refuse
        dest_ok = (exp_dest is None) or (exp_dest in hit_dests) or is_refuse
        ret_hit = type_ok and dest_ok

        ctx = "\n\n".join(f"[자료 {i}]\n{h['text']}" for i, h in enumerate(hits, 1))
        user_content = f"{ctx}\n\n질문: {q_txt}"
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        t1 = time.monotonic()
        inp = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=260, do_sample=False)
        gen_s = round(time.monotonic() - t1, 2)
        ans = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        ans_n = normalize(ans)
        nums = numbers_in(ans_n)
        ctx_nums = set(numbers_in(ctx))
        fab = [n for n in nums if n >= 1000 and not any(abs(n - x) <= max(1, 0.005 * x) for x in ctx_nums)]
        cite_ok = bool(re.search(r"\[?자료\s*\d", ans_n))
        arith_warn = verify_arithmetic(ans, hits)
        if is_refuse:
            refuse_ok = any(k in ans_n for k in REFUSE) and not any(n >= 10000 for n in nums)
            e2e_pass = refuse_ok and not fab and not arith_warn
        else:
            e2e_pass = ret_hit and cite_ok and not fab and not arith_warn and len(ans) >= 15

        rec = {
            "qid": qid,
            "category": cat,
            "question": q_txt,
            "ret_hit": ret_hit,
            "hit_types": sorted(t for t in hit_types if t),
            "hit_ids": [h.get("id") for h in hits],
            "cite": cite_ok,
            "fabricated": fab,
            "arith_warn": arith_warn,
            "e2e_pass": e2e_pass,
            "ret_ms": ret_ms,
            "gen_s": gen_s,
            "answer": ans,
        }
        results.append(rec)
        by_cat[cat].append(rec)
        print(
            f"[{idx:02d}/{len(E2E_QUERIES)}] {qid} ({cat}) ret={int(ret_hit)} pass={int(e2e_pass)} "
            f"cite={int(cite_ok)} fab={len(fab)} warn={len(arith_warn)} {ret_ms:.0f}ms/{gen_s:.1f}s | {ans[:70]}"
        )

    n = len(results)
    summary = {
        "n": n,
        "retrieval_hit_rate": round(sum(r["ret_hit"] for r in results) / n, 4),
        "e2e_pass_rate": round(sum(r["e2e_pass"] for r in results) / n, 4),
        "cite_rate": round(sum(r["cite"] for r in results) / n, 4),
        "hallucination_rate": round(sum(bool(r["fabricated"]) for r in results) / n, 4),
        "arith_warn_rate": round(sum(bool(r["arith_warn"]) for r in results) / n, 4),
        "avg_ret_ms": round(sum(r["ret_ms"] for r in results) / n, 1),
        "avg_gen_s": round(sum(r["gen_s"] for r in results) / n, 2),
        "by_category": {
            cat: {
                "n": len(rs),
                "ret_hit": round(sum(x["ret_hit"] for x in rs) / len(rs), 3),
                "e2e_pass": round(sum(x["e2e_pass"] for x in rs) / len(rs), 3),
            }
            for cat, rs in by_cat.items()
        },
    }
    with open(OUT_DIR / "e2e_results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT_DIR / "e2e_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== E2E SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
