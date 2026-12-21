"""v3 SFT 학습·검증 데이터셋 정제 + 증강 빌더 (누수 0%, 조사 교정, 포맷 정렬, 신규 기능 포함).

생성 결과:
  - outputs/final2_baenggipyo/v3_sft/sft_train.jsonl  (~900건)
  - outputs/final2_baenggipyo/v3_sft/sft_val.jsonl    (~150건)
  - outputs/final2_baenggipyo/v3_sft/v3_stats.json    (품질·분포·누수 검증 리포트)
  - outputs/final2_naver/qa_dataset/test_201.jsonl    (불량 64건 제거 후 201문항 전체 평가셋)

실행:
  python -m final2_flight_rag.build_sft_v3
"""
from __future__ import annotations

import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from final2_flight_rag.curate_and_eval_qa import audit_row, select_diverse
from final2_flight_rag.flight_tools import (
    extract_tool_params,
    sql_budget_recommend,
    sql_exact_date_quote,
    sql_group_split_doc,
    sql_month_compare_doc,
)
from final2_flight_rag.naver_docs import AIRPORT_KO, ORIGIN_KO, josa, won

TEST_DESTS_QA = {"KIJ", "KIX", "MYJ", "SHI", "TKS"}
V1_DIR = Path("outputs/final2_baenggipyo")
QA_DIR = Path("outputs/final2_naver/qa_dataset")
DB_PATH = Path("data/baenggipyo/baenggipyo.db")
OUT_DIR = V1_DIR / "v3_sft"

NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+")


# ---------------------------------------------------------------- 1. 조사 교정 & 문서 포맷 정렬
def fix_korean_particles(text: str) -> str:
    """알려진 한국어 조사 오타를 일괄 교정한다."""
    reps = [
        ("청주이 ", "청주가 "),
        ("인천가 ", "인천이 "),
        ("청주으로", "청주로"),
        ("오사카으로", "오사카로"),
        ("왕복는 ", "왕복은 "),
        ("일는 ", "일은 "),
        ("편도(가는 편)로 ", "편도(가는 편)으로 "),
        ("편도(오는 편)로 ", "편도(오는 편)으로 "),
        ("오는 돌아오는 ", "돌아오는 "),
    ]
    for a, b in reps:
        text = text.replace(a, b)
    return text


def enrich_context_text(ctx: str, question: str) -> str:
    """라이브 baenggipyo_docs.py 와 동일한 문서 포맷(최저·최고 요일, 최저 기간, trend 5행 청킹)을 적용한다."""
    blocks = re.split(r"(?=\[자료 \d+\]\n)", ctx)
    dm = re.search(r"(20\d{2}-\d{2}-\d{2})", question)
    q_dep = dm.group(1) if dm else None

    out_blocks = []
    for b in blocks:
        b = fix_korean_particles(b)
        if "출발 요일별 평균:" in b and "요일별 최저·최고 평균:" not in b:
            def _add_wd(m):
                line = m.group(0)
                pairs = re.findall(r"([월화수목금토일])\s+(\d{1,3}(?:,\d{3})+)원", line)
                if len(pairs) >= 2:
                    vals = [(d, int(p.replace(",", ""))) for d, p in pairs]
                    mn = min(vals, key=lambda x: x[1])
                    mx = max(vals, key=lambda x: x[1])
                    return line + f"\n요일별 최저·최고 평균: {mn[0]}요일 최저({mn[1]:,}원), {mx[0]}요일 최고({mx[1]:,}원)"
                return line
            b = re.sub(r"출발 요일별 평균:[^\n]+", _add_wd, b)

        if "여행 일수별 왕복 최저가 평균" in b and "왕복 평균 최저 기간:" not in b:
            tp_pairs = re.findall(r"-\s*(\d+박\d+일):\s*평균\s*(\d{1,3}(?:,\d{3})+)원", b)
            if len(tp_pairs) >= 2:
                vals = [(k, int(p.replace(",", ""))) for k, p in tp_pairs]
                best = min(vals, key=lambda x: x[1])
                b = re.sub(
                    r"(-\s*\d+박\d+일:[^\n]+)(\n왕복 vs 편도|\Z)",
                    lambda m: m.group(1) + f"\n왕복 평균 최저 기간: {best[0]} (평균 {best[1]:,}원)" + m.group(2),
                    b,
                    count=1,
                )

        if "[지난 60일 가격 추이]" in b:
            lines = b.splitlines()
            hdr = [l for l in lines if not l.startswith("- 출발 ")]
            rows = [l for l in lines if l.startswith("- 출발 ")]
            if len(rows) > 5:
                chunks = [rows[i : i + 5] for i in range(0, len(rows), 5)]
                chosen = chunks[0]
                if q_dep:
                    for ch in chunks:
                        if any(q_dep in r for r in ch):
                            chosen = ch
                            break
                b = "\n".join(hdr + chosen) + "\n"
        out_blocks.append(b)
    return "".join(out_blocks)


def clip_qa_user_content(r: dict) -> str:
    raw = r["messages"][1]["content"]
    parts = raw.rsplit("\n\n질문:", 1)
    if len(parts) != 2:
        return enrich_context_text(raw, r["question"])
    ctx_part, q_part = parts
    blocks = re.split(r"(?=\[자료 \d+\]\n)", ctx_part.strip())
    gold_pos = (r["context_ids"].index(r["gold_doc"]) + 1) if r.get("gold_doc") in r.get("context_ids", []) else 1
    out_blocks = []
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        m = re.match(r"\[자료 (\d+)\]", b)
        idx = int(m.group(1)) if m else 0
        if idx == gold_pos:
            out_blocks.append(b[:1450])
        else:
            out_blocks.append(b[:280])
    merged = "\n\n".join(out_blocks) + "\n\n질문:" + fix_korean_particles(q_part)
    return enrich_context_text(merged, r["question"])


# ---------------------------------------------------------------- 2. 신규 기능 증강 생성기 (DB 기반 100%)
def build_new_feature_examples(rng: random.Random, forbidden_53: set[tuple[str, str, str]]) -> tuple[list[dict], list[dict], list[dict]]:
    if not DB_PATH.exists():
        return [], [], []
    conn = sqlite3.connect(DB_PATH)
    all_db_routes = conn.execute("SELECT origin, dest FROM routes ORDER BY origin, dest").fetchall()
    routes = [(o, d) for o, d in all_db_routes if d not in TEST_DESTS_QA]
    test_routes = [(o, d) for o, d in all_db_routes if d in TEST_DESTS_QA]
    conn.close()

    tr_out: list[dict] = []
    va_out: list[dict] = []
    te_out: list[dict] = []

    def add_ex(bucket: list[dict], qid: str, tp: str, origin: str, dest: str, ctx_doc: str, q_txt: str, ans: str):
        uc = f"[자료 1]\n{ctx_doc}\n\n질문: {q_txt}"
        # 숫자 무결성 확인
        if set(NUM_RE.findall(ans)) - set(NUM_RE.findall(uc)):
            return
        bucket.append(
            {
                "qid": qid,
                "type": tp,
                "origin": origin,
                "dest": dest,
                "question": q_txt,
                "user_content": uc,
                "reference_answer": ans,
            }
        )

    # (A) 특정 날짜 구간 조회 (exact_date: 1.1~1.5 등 다양한 구어체) — 48건 (train 42 / val 6)
    date_pairs = [
        ("2027-01-01", "2027-01-05", "1.1~1.5", 4, 5),
        ("2027-01-15", "2027-01-18", "1월 15일~18일", 3, 4),
        ("2027-02-01", "2027-02-05", "2/1~2/5", 4, 5),
        ("2027-02-10", "2027-02-13", "2.10 출국 2.13 귀국", 3, 4),
        ("2027-03-05", "2027-03-10", "3월 5일~3월 10일", 5, 6),
    ]
    rng.shuffle(routes)
    ed_items = []
    for idx, (o, d) in enumerate(routes[:28]):
        dep, ret, d_str, n_nights, td = date_pairs[idx % len(date_pairs)]
        docs = sql_exact_date_quote(
            DB_PATH, origins=[o], dests=[d], kinds=[f"RT{td}"], dep_date=dep, ret_date=ret, trip_days=td
        )
        if not docs:
            continue
        txt = docs[0]["text"]
        m_p = re.search(r"최저가:\s*(\d{1,3}(?:,\d{3})+원)(?:\s*\(([^)]+)\))?", txt)
        if not m_p:
            continue
        price_s = m_p.group(1)
        al_s = f"({m_p.group(2)})" if m_p.group(2) else ""
        o_ko, d_ko = ORIGIN_KO[o], AIRPORT_KO.get(d, d)
        q_txt = f"{d_str}, {o_ko}→{d_ko} 최저가 알려줘"
        ans = f"[자료 1]에 따르면 {o_ko}→{d_ko} {dep} 출국 ~ {ret} 귀국({n_nights}박{td}일 왕복) 직항 최저가는 {price_s}{al_s}입니다."
        ed_items.append((f"aug_ed_{idx:03d}", "특정날짜", o, d, txt, q_txt, ans))
    for i, item in enumerate(ed_items):
        add_ex(va_out if i < 6 else tr_out, *item)

    # (B) 동적 계산기: 인원 곱셈 + 할인율(%) — 24건 (train 20 / val 4)
    calc_items = []
    discounts = [5, 10, 15]
    for idx, (o, d) in enumerate(routes[:24]):
        dep, ret, d_str, n_nights, td = date_pairs[(idx + 1) % len(date_pairs)]
        ad = (idx % 3) + 2  # 2, 3, 4인
        disc = discounts[idx % len(discounts)]
        q_txt = f"{d_str} {ORIGIN_KO[o]}→{AIRPORT_KO.get(d, d)} {ad}명이서 가고 {disc}% 할인 받으면 총 얼마야?"
        params = extract_tool_params(q_txt)
        docs = sql_exact_date_quote(
            DB_PATH, origins=[o], dests=[d], kinds=[f"RT{td}"], dep_date=dep, ret_date=ret, trip_days=td, adults=ad, params=params
        )
        if not docs:
            continue
        txt = docs[0]["text"]
        m_tot = re.search(r"단순 합계:\s*(\d{1,3}(?:,\d{3})+원)\s*×\s*(\d+)\s*=\s*(\d{1,3}(?:,\d{3})+원)", txt)
        m_disc = re.search(r"할인 적용 시:\s*(\d{1,3}(?:,\d{3})+원)\s*-\s*(\d{1,3}(?:,\d{3})+원)\s*=\s*(\d{1,3}(?:,\d{3})+원)", txt)
        if not (m_tot and m_disc):
            continue
        ans = (
            f"[자료 1]의 계산 결과에 따르면 1인 최저가 {m_tot.group(1)} 기준 {ad}명 단순 합계는 {m_tot.group(3)}이며, "
            f"{disc}% 할인({m_disc.group(2)})을 적용하면 총 {m_disc.group(3)}입니다."
        )
        calc_items.append((f"aug_calc_{idx:03d}", "계산기", o, d, txt, q_txt, ans))
    for i, item in enumerate(calc_items):
        add_ex(va_out if i < 4 else tr_out, *item)

    # (C) 두 달 평균 가격 비교 (sql_month_compare_doc) — 26건 (train 22 / val 4)
    ym_pairs = [("2027-01", "2027-03", "1월", "3월"), ("2027-02", "2027-04", "2월", "4월"), ("2027-01", "2027-05", "1월", "5월")]
    mc_items = []
    for idx, (o, d) in enumerate(routes[:26]):
        ym1, ym2, m1_ko, m2_ko = ym_pairs[idx % len(ym_pairs)]
        td = 4 if idx % 2 == 0 else 5
        q_txt = f"{ORIGIN_KO[o]}→{AIRPORT_KO.get(d, d)} {td-1}박{td}일 {m1_ko}이랑 {m2_ko} 평균 가격 차이 얼마야?"
        docs = sql_month_compare_doc(
            DB_PATH, origins=[o], dests=[d], kinds=[f"RT{td}"], months=[ym1, ym2], params={}
        )
        if not docs:
            continue
        txt = docs[0]["text"]
        m_c = re.search(r"평균 가격 차이\([^)]+\):\s*([0-9-]+)[이가]\s*정확히\s*(\d{1,3}(?:,\d{3})+원)\(([^)]+)\)\s*더 저렴\s*\((\d{1,3}(?:,\d{3})+원)\s*vs\s*(\d{1,3}(?:,\d{3})+원)\)", txt)
        if not m_c:
            continue
        cheaper_ym, diff_s, pct_s, p1, p2 = m_c.groups()
        ans = (
            f"[자료 1]에 따르면 {ORIGIN_KO[o]}→{AIRPORT_KO.get(d, d)} 왕복 {td-1}박{td}일 평균 가격은 "
            f"{ym1} {p1}, {ym2} {p2}입니다. 따라서 {josa(cheaper_ym, '이가')} 정확히 {diff_s}({pct_s}) 더 저렴합니다."
        )
        mc_items.append((f"aug_mc_{idx:03d}", "월간비교", o, d, txt, q_txt, ans))
    for i, item in enumerate(mc_items):
        add_ex(va_out if i < 4 else tr_out, *item)

    # (D) 전 노선 예산·소도시 추천 (sql_budget_recommend) — 18건 (train 15 / val 3)
    rec_specs = [
        (["ICN"], "2027-02", "RT", 4, 300000, True, "2월에 인천 출발 3박4일 30만원 이하 일본 소도시 추천해줘"),
        (["ICN"], "2027-03", "RT", 4, 300000, True, "3월 인천 출발 3박4일 30만원 이하 소도시 어디가 싸?"),
        (["ICN"], "2027-04", "RT", 5, 350000, True, "4월에 인천에서 4박5일 35만원 이하로 갈 수 있는 일본 소도시 추천해줘"),
        (["CJJ"], "2027-02", "RT", 4, 350000, False, "2월 청주 출발 3박4일 35만원 이하 일본 노선 추천해줘"),
        (["CJJ"], "2027-03", "RT", 4, 300000, False, "3월에 청주에서 3박4일 30만원 이하로 갈 수 있는 일본 도시 알려줘"),
        (["ICN"], "2027-05", "RT", 3, 280000, False, "5월 인천 출발 2박3일 28만원 이하 일본 직항 추천해줘"),
        (["ICN"], "2027-01", "RT", 4, 350000, True, "1월에 인천 출발 3박4일 35만원 이하 일본 소도시 추천해줘"),
        (["ICN"], "2027-06", "RT", 5, 300000, False, "6월 인천 출발 4박5일 30만원 이하 일본 노선 어디가 싸?"),
        (["CJJ"], "2027-04", "RT", 3, 300000, False, "4월 청주 출발 2박3일 30만원 이하 일본 노선 추천해줘"),
        (["ICN", "CJJ"], "2027-03", "RT", 3, 250000, False, "3월에 25만원 이하 2박3일 일본 직항 노선 추천해줘"),
        (["ICN"], "2027-02", "RT", 5, 320000, True, "2월 인천 출발 4박5일 32만원 이하 일본 지방 소도시 추천해줘"),
        (["ICN"], "2027-04", "RT", 3, 260000, True, "4월 인천 출발 2박3일 26만원 이하 소도시 추천해줘"),
        (["CJJ"], "2027-05", "RT", 4, 320000, False, "5월 청주 출발 3박4일 32만원 이하 일본 직항 추천해줘"),
        (["ICN"], "2027-05", "RT", 4, 300000, True, "5월 인천 출발 3박4일 30만원 이하 일본 소도시 어디가 제일 싸?"),
        (["ICN"], "2027-06", "RT", 4, 280000, True, "6월 인천 출발 3박4일 28만원 이하 일본 소도시 추천해줘"),
        (["CJJ"], "2027-01", "RT", 4, 400000, False, "1월 청주 출발 3박4일 40만원 이하 일본 노선 추천해줘"),
        (["ICN"], "2027-03", "RT", 5, 320000, False, "3월 인천 출발 4박5일 32만원 이하 일본 직항 노선 추천해줘"),
        (["ICN"], "2027-01", "RT", 3, 320000, False, "1월 인천 출발 2박3일 32만원 이하 일본 노선 추천해줘"),
    ]
    rec_items = []
    for idx, (origs, ym, tt, td, max_p, sm, q_txt) in enumerate(rec_specs):
        rec = sql_budget_recommend(
            DB_PATH, origins=origs, ym=ym, trip_type=tt, trip_days=td, max_price_krw=max_p, small_city_only=sm, top_n=5
        )
        if not rec["rows"]:
            continue
        top3 = rec["rows"][:3]
        parts = [f"{r['origin_ko']}→{r['dest_ko']}({won(r['best_price_krw'])}, 예산 대비 {won(r['budget_margin_krw'])} 여유)" for r in top3]
        ans = f"[자료 1]에 따르면 조건에 맞는 최저가 추천 노선은 " + ", ".join(parts) + f" 순입니다. 가장 저렴한 노선은 {top3[0]['origin_ko']}→{top3[0]['dest_ko']}입니다."
        rec_items.append((f"aug_rec_{idx:03d}", "예산추천", ",".join(origs), "", rec["text"], q_txt, ans))
    for i, item in enumerate(rec_items):
        add_ex(va_out if i < 3 else tr_out, *item)

    # (E) 1~2인 인원별 분할 예매 비교 (sql_group_split_doc) — 26건 (train 22 / val 4)
    gp_items = []
    for idx, (o, d) in enumerate(routes):
        docs = sql_group_split_doc(DB_PATH, origins=[o], dests=[d], adults=2)
        if not docs:
            continue
        txt = docs[0]["text"]
        m_sk = re.search(r"스카이스캐너 \((\d+)개 동일 일정 비교\): 1인 단가 평균 (\d{1,3}(?:,\d{3})+원) vs 2인 동시 총액 평균 (\d{1,3}(?:,\d{3})+원)\(1인당 (\d{1,3}(?:,\d{3})+원)\) → \[계산기\] ([^\n]+)", txt)
        if not m_sk:
            continue
        n_c, p1, tot2, p2, verdict = m_sk.groups()
        o_ko, d_ko = ORIGIN_KO[o], AIRPORT_KO.get(d, d)
        q_txt = f"{o_ko}→{d_ko} 2명이서 갈 때 한 번에 예매하는 게 1인씩 분할하는 것보다 싸?"
        ans = (
            f"[자료 1]의 스카이스캐너 {n_c}개 동일 일정 비교에 따르면 {o_ko}→{d_ko} 1인 평균 단가는 {p1}, "
            f"2인 동시 예매 총액 평균은 {tot2}(1인당 {p2})입니다. 따라서 {verdict}합니다."
        )
        gp_items.append((f"aug_gp_{idx:03d}", "인원비교", o, d, txt, q_txt, ans))
        if len(gp_items) >= 26:
            break
    for i, item in enumerate(gp_items):
        add_ex(va_out if i < 4 else tr_out, *item)

    # (F) 조건부 거절 하드 샘플 (답없음_조건: 절대 참고 금액 미병기!) — 30건 (train 25 / val 5)
    all_docs = [json.loads(l) for l in open(V1_DIR / "docs.jsonl", encoding="utf-8")]
    ov_docs = [d for d in all_docs if d["type"] == "overview" and d.get("dest") not in TEST_DESTS_QA]
    rng.shuffle(ov_docs)
    cond_templates = [
        ("비즈니스석 최저가 얼마야?", "비즈니스석"),
        ("수하물 20kg 포함 가격은 얼마야?", "수하물 포함"),
        ("유아 1명 포함 총액 알려줘.", "유아 운임"),
        ("1회 경유 항공편 최저가 얼마야?", "경유편"),
        ("마일리지 좌석 가격 알려줘.", "마일리지 좌석"),
    ]
    ref_items = []
    for idx, d in enumerate(ov_docs[:30]):
        q_tail, cond_name = cond_templates[idx % len(cond_templates)]
        o_ko = ORIGIN_KO.get(d["origin"], d["origin"])
        d_ko = AIRPORT_KO.get(d["dest"], d["dest"])
        q_txt = f"{o_ko}→{d_ko} {q_tail}"
        ans = (
            f"제공된 자료로는 답할 수 없습니다. [자료 1]은 성인 1명 일반석 직항 최저가 기준만 담고 있어 "
            f"{cond_name} 조건의 가격은 확인할 수 없습니다."
        )
        ref_items.append((f"aug_ref_{idx:03d}", "답없음", d["origin"], d["dest"], d["text"], q_txt, ans))
    for i, item in enumerate(ref_items):
        add_ex(va_out if i < 5 else tr_out, *item)

    # (G) 신규 기능 전용 TEST 세트 (미학습 공항 TEST_DESTS_QA 및 비겹침 조건 기반)
    for idx, (o, d) in enumerate(test_routes[:5]):
        dep, ret, d_str, n_nights, td = date_pairs[idx % len(date_pairs)]
        docs = sql_exact_date_quote(DB_PATH, origins=[o], dests=[d], kinds=[f"RT{td}"], dep_date=dep, ret_date=ret, trip_days=td)
        if docs:
            txt = docs[0]["text"]
            m_p = re.search(r"최저가:\s*(\d{1,3}(?:,\d{3})+원)(?:\s*\(([^)]+)\))?", txt)
            if m_p:
                al_s = f"({m_p.group(2)})" if m_p.group(2) else ""
                o_ko, d_ko = ORIGIN_KO[o], AIRPORT_KO.get(d, d)
                q_txt = f"{d_str}, {o_ko}→{d_ko} 최저가 알려줘"
                ans = f"[자료 1]에 따르면 {o_ko}→{d_ko} {dep} 출국 ~ {ret} 귀국({n_nights}박{td}일 왕복) 직항 최저가는 {m_p.group(1)}{al_s}입니다."
                add_ex(te_out, f"test_ed_{idx:03d}", "특정날짜", o, d, txt, q_txt, ans)

        ad = (idx % 3) + 2
        disc = discounts[idx % len(discounts)]
        q_calc = f"{d_str} {ORIGIN_KO[o]}→{AIRPORT_KO.get(d, d)} {ad}명이서 가고 {disc}% 할인 받으면 총 얼마야?"
        docs_c = sql_exact_date_quote(DB_PATH, origins=[o], dests=[d], kinds=[f"RT{td}"], dep_date=dep, ret_date=ret, trip_days=td, adults=ad, params=extract_tool_params(q_calc))
        if docs_c:
            txt_c = docs_c[0]["text"]
            m_tot = re.search(r"단순 합계:\s*(\d{1,3}(?:,\d{3})+원)\s*×\s*(\d+)\s*=\s*(\d{1,3}(?:,\d{3})+원)", txt_c)
            m_disc = re.search(r"할인 적용 시:\s*(\d{1,3}(?:,\d{3})+원)\s*-\s*(\d{1,3}(?:,\d{3})+원)\s*=\s*(\d{1,3}(?:,\d{3})+원)", txt_c)
            if m_tot and m_disc:
                ans_c = f"[자료 1]의 계산 결과에 따르면 1인 최저가 {m_tot.group(1)} 기준 {ad}명 단순 합계는 {m_tot.group(3)}이며, {disc}% 할인({m_disc.group(2)})을 적용하면 총 {m_disc.group(3)}입니다."
                add_ex(te_out, f"test_calc_{idx:03d}", "계산기", o, d, txt_c, q_calc, ans_c)

        ym1, ym2, m1_ko, m2_ko = ym_pairs[idx % len(ym_pairs)]
        q_mc = f"{ORIGIN_KO[o]}→{AIRPORT_KO.get(d, d)} {td-1}박{td}일 {m1_ko}이랑 {m2_ko} 평균 가격 차이 얼마야?"
        docs_m = sql_month_compare_doc(DB_PATH, origins=[o], dests=[d], kinds=[f"RT{td}"], months=[ym1, ym2], params={})
        if docs_m:
            txt_m = docs_m[0]["text"]
            m_c = re.search(r"평균 가격 차이\([^)]+\):\s*([0-9-]+)[이가]\s*정확히\s*(\d{1,3}(?:,\d{3})+원)\(([^)]+)\)\s*더 저렴\s*\((\d{1,3}(?:,\d{3})+원)\s*vs\s*(\d{1,3}(?:,\d{3})+원)\)", txt_m)
            if m_c:
                cheaper_ym, diff_s, pct_s, p1, p2 = m_c.groups()
                ans_m = f"[자료 1]에 따르면 {ORIGIN_KO[o]}→{AIRPORT_KO.get(d, d)} 왕복 {td-1}박{td}일 평균 가격은 {ym1} {p1}, {ym2} {p2}입니다. 따라서 {josa(cheaper_ym, '이가')} 정확히 {diff_s}({pct_s}) 더 저렴합니다."
                add_ex(te_out, f"test_mc_{idx:03d}", "월간비교", o, d, txt_m, q_mc, ans_m)

        docs_g = sql_group_split_doc(DB_PATH, origins=[o], dests=[d], adults=2)
        if docs_g:
            txt_g = docs_g[0]["text"]
            m_sk = re.search(r"스카이스캐너 \((\d+)개 동일 일정 비교\): 1인 단가 평균 (\d{1,3}(?:,\d{3})+원) vs 2인 동시 총액 평균 (\d{1,3}(?:,\d{3})+원)\(1인당 (\d{1,3}(?:,\d{3})+원)\) → \[계산기\] ([^\n]+)", txt_g)
            if m_sk:
                n_c, p1, tot2, p2, verdict = m_sk.groups()
                o_ko, d_ko = ORIGIN_KO[o], AIRPORT_KO.get(d, d)
                q_gp = f"{o_ko}→{d_ko} 2명이서 갈 때 한 번에 예매하는 게 1인씩 분할하는 것보다 싸?"
                ans_g = f"[자료 1]의 스카이스캐너 {n_c}개 동일 일정 비교에 따르면 {o_ko}→{d_ko} 1인 평균 단가는 {p1}, 2인 동시 예매 총액 평균은 {tot2}(1인당 {p2})입니다. 따라서 {verdict}합니다."
                add_ex(te_out, f"test_gp_{idx:03d}", "인원비교", o, d, txt_g, q_gp, ans_g)

    test_rec_specs = [
        (["ICN"], "2027-07", "RT", 4, 320000, True, "7월 인천 출발 3박4일 32만원 이하 일본 소도시 추천해줘"),
        (["CJJ"], "2027-06", "RT", 4, 320000, False, "6월 청주 출발 3박4일 32만원 이하 일본 노선 추천해줘"),
        (["ICN"], "2027-08", "RT", 3, 300000, False, "8월 인천 출발 2박3일 30만원 이하 일본 직항 추천해줘"),
    ]
    for idx, (origs, ym, tt, td, max_p, sm, q_txt) in enumerate(test_rec_specs):
        rec = sql_budget_recommend(DB_PATH, origins=origs, ym=ym, trip_type=tt, trip_days=td, max_price_krw=max_p, small_city_only=sm, top_n=5)
        if rec["rows"]:
            top3 = rec["rows"][:3]
            parts = [f"{r['origin_ko']}→{r['dest_ko']}({won(r['best_price_krw'])}, 예산 대비 {won(r['budget_margin_krw'])} 여유)" for r in top3]
            ans = "[자료 1]에 따르면 조건에 맞는 최저가 추천 노선은 " + ", ".join(parts) + f" 순입니다. 가장 저렴한 노선은 {top3[0]['origin_ko']}→{top3[0]['dest_ko']}입니다."
            add_ex(te_out, f"test_rec_{idx:03d}", "예산추천", ",".join(origs), "", rec["text"], q_txt, ans)

    ov_test_docs = [d for d in all_docs if d["type"] == "overview" and d.get("dest") in TEST_DESTS_QA]
    for idx, d in enumerate(ov_test_docs[:5]):
        q_tail, cond_name = cond_templates[idx % len(cond_templates)]
        o_ko = ORIGIN_KO.get(d["origin"], d["origin"])
        d_ko = AIRPORT_KO.get(d["dest"], d["dest"])
        q_txt = f"{o_ko}→{d_ko} {q_tail}"
        ans = f"제공된 자료로는 답할 수 없습니다. [자료 1]은 성인 1명 일반석 직항 최저가 기준만 담고 있어 {cond_name} 조건의 가격은 확인할 수 없습니다."
        add_ex(te_out, f"test_ref_{idx:03d}", "답없음", d["origin"], d["dest"], d["text"], q_txt, ans)

    return tr_out, va_out, te_out


def main():
    rng = random.Random(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 0) 201문항 대규모 OOD 평가셋도 함께 저장 (test.jsonl 265 중 품질 필터 통과 전수)
    raw_test = [json.loads(l) for l in open(QA_DIR / "test.jsonl", encoding="utf-8")]
    test_201 = [r for r in raw_test if not audit_row(r)]
    with open(QA_DIR / "test_201.jsonl", "w", encoding="utf-8") as f:
        for r in test_201:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 1) 기존 v1 train/val 정제 + 포맷 정렬
    v1_train = [json.loads(l) for l in open(V1_DIR / "sft_train.jsonl", encoding="utf-8")]
    v1_val = [json.loads(l) for l in open(V1_DIR / "sft_val.jsonl", encoding="utf-8")]
    eval_53 = [json.loads(l) for l in open(V1_DIR / "eval_test.jsonl", encoding="utf-8")]
    forbidden_53 = {(x.get("origin", ""), x.get("dest", ""), x.get("type", "")) for x in eval_53}

    def clean_v1(rows):
        out = []
        for r in rows:
            q_part = r["user_content"].rsplit("질문:", 1)[-1].strip()
            r2 = dict(r)
            r2["user_content"] = enrich_context_text(r["user_content"], q_part)
            r2["reference_answer"] = fix_korean_particles(r["reference_answer"])
            out.append(r2)
        return out

    c_v1_tr = clean_v1(v1_train)
    c_v1_va = clean_v1(v1_val)

    # 2) qa_dataset/train.jsonl & val.jsonl 확장 선별 (474 → ~900 목표, 누수 0%)
    qa_tr_raw = [json.loads(l) for l in open(QA_DIR / "train.jsonl", encoding="utf-8")]
    qa_va_raw = [json.loads(l) for l in open(QA_DIR / "val.jsonl", encoding="utf-8")]

    def filter_qa(rows):
        by_t = defaultdict(list)
        for r in rows:
            assert r["dest"] not in TEST_DESTS_QA, f"LEAKAGE: {r['dest']}"
            if audit_row(r):
                continue
            by_t[r["type"]].append(r)
        return by_t

    qa_tr_by_t = filter_qa(qa_tr_raw)
    qa_va_by_t = filter_qa(qa_va_raw)

    QA_TR_CAPS = {
        "요일": 85,
        "주평균": 65,
        "월평균": 55,
        "출발지비교": 55,
        "월최저가": 50,
        "최저출발일": 50,
        "예매시점": 40,
        "여행기간": 35,
        "왕복vs편도": 30,
        "답없음": 20,
        "노선목록": 10,
    }
    QA_VA_CAPS = {k: max(2, v // 6) for k, v in QA_TR_CAPS.items()}

    def qa_to_sft(r):
        return {
            "qid": f"qa_{r['qid']}",
            "type": r["type"],
            "origin": r.get("origin", ""),
            "dest": r.get("dest", ""),
            "user_content": clip_qa_user_content(r),
            "reference_answer": fix_korean_particles(r["answer"]),
        }

    qa_tr_sel, qa_va_sel = [], []
    for t, cap in QA_TR_CAPS.items():
        s_tr = select_diverse(qa_tr_by_t.get(t, []), cap, balance_choice=(t == "출발지비교"))
        s_va = select_diverse(qa_va_by_t.get(t, []), QA_VA_CAPS[t], balance_choice=(t == "출발지비교"))
        qa_tr_sel.extend(qa_to_sft(r) for r in s_tr)
        qa_va_sel.extend(qa_to_sft(r) for r in s_va)

    # 3) 신규 기능 증강 (train / val / test)
    aug_tr, aug_va, aug_te = build_new_feature_examples(rng, forbidden_53)

    # 4) 단일 통합 test.jsonl 구성 (eval_53 + test_201 + 신규 기능 test)
    c_eval_53 = clean_v1(eval_53)
    qa_te_sel = [qa_to_sft(r) for r in test_201]

    comb_tr = c_v1_tr + qa_tr_sel + aug_tr
    comb_va = c_v1_va + qa_va_sel + aug_va
    comb_te = c_eval_53 + qa_te_sel + aug_te

    # 최종 무결성 필터 (정답 숫자 누락 0건, train/val/test 간 중복 질문 0건, 스키마 통일)
    def dedup_and_verify(rows, split_name, seen_q=None):
        if seen_q is None:
            seen_q = set()
        clean = []
        dropped_num = 0
        for idx, r in enumerate(rows):
            q_txt = (r.get("question") or r["user_content"].rsplit("질문:", 1)[-1]).strip()
            if q_txt in seen_q:
                continue
            ans_nums = set(NUM_RE.findall(r["reference_answer"]))
            ctx_nums = set(NUM_RE.findall(r["user_content"]))
            if ans_nums - ctx_nums:
                dropped_num += 1
                continue
            seen_q.add(q_txt)
            clean.append(
                {
                    "qid": r.get("qid") or f"{split_name}_{idx:04d}",
                    "split": split_name,
                    "type": r.get("type", ""),
                    "origin": r.get("origin", ""),
                    "dest": r.get("dest", ""),
                    "question": q_txt,
                    "user_content": r["user_content"],
                    "reference_answer": r["reference_answer"],
                    "checks": r.get("checks") or {"must_contain": sorted(ans_nums)},
                }
            )
        return clean, dropped_num, seen_q

    comb_tr, drop_tr, seen_q = dedup_and_verify(comb_tr, "train")
    comb_va, drop_va, seen_q = dedup_and_verify(comb_va, "val", seen_q=seen_q)
    comb_te, drop_te, _ = dedup_and_verify(comb_te, "test", seen_q=seen_q)
    rng.shuffle(comb_tr)

    # 구 파일명 정리 후 train / val / test 3개만 저장
    for old_name in ("sft_train.jsonl", "sft_val.jsonl", "v3_stats.json"):
        p = OUT_DIR / old_name
        if p.exists():
            p.unlink()

    for fname, rows in (("train.jsonl", comb_tr), ("val.jsonl", comb_va), ("test.jsonl", comb_te)):
        with open(OUT_DIR / fname, "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

    stats = {
        "train_total": len(comb_tr),
        "val_total": len(comb_va),
        "test_total": len(comb_te),
        "dropped_missing_num": {"train": drop_tr, "val": drop_va, "test": drop_te},
        "train_by_type": dict(Counter(x["type"] for x in comb_tr).most_common()),
        "val_by_type": dict(Counter(x["type"] for x in comb_va).most_common()),
        "test_by_type": dict(Counter(x["type"] for x in comb_te).most_common()),
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
