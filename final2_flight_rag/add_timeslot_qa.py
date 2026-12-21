#!/usr/bin/env python3
"""flight_itineraries(출국·귀국 시각) 기반 '시간대조건' QA 유형을 공항 분리 규칙에 맞춰 v3_sft_resplit에 추가한다.

- 일치형: 요청한 출국/귀국 시간대 조합이 있을 때 최저가·항공사·편명·시각을 정확히 답변
- 미일치·대안안내형: 수집된 실시간 상위 최저가 중 해당 시간대 조합이 없을 때 정직하게 안내 + 가장 저렴한 대안 시간대 제시
- 공항 분리 엄수:
  - test_airports = {KIJ, KIX, MYJ, SHI, TKS}
  - val_airports  = {HIJ, HKD, KMQ, OIT}
  - train         = 나머지 공항
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path

from final2_flight_rag.baenggipyo_docs import AIRPORT_KO, ORIGIN_KO, won
from final2_flight_rag.flight_tools import (
    _TIME_SLOT_LABELS,
    extract_tool_params,
    sql_exact_date_quote,
)

DB_PATH = Path("data/baenggipyo/baenggipyo.db")
RESPLIT_DIR = Path("outputs/final2_baenggipyo/v3_sft_resplit")
VAL_AIRPORTS = {"HIJ", "HKD", "KMQ", "OIT"}
TEST_AIRPORTS = {"KIJ", "KIX", "MYJ", "SHI", "TKS"}
NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+")

SLOT_COMBOS = [
    ("morning", "afternoon", "오전 출국, 오후 귀국"),
    ("morning", "morning", "오전 출국, 오전 귀국"),
    ("afternoon", "morning", "오후 출국, 오전 귀국"),
    ("afternoon", "afternoon", "오후 출국, 오후 귀국"),
    ("morning", None, "오전 출국"),
    (None, "afternoon", "오후 귀국"),
]


def _fmt_short_date(iso_d: str) -> str:
    _, m, d = iso_d.split("-")
    return f"{int(m)}/{int(d)}"


def _split_of(dest: str) -> str:
    if dest in TEST_AIRPORTS:
        return "test"
    if dest in VAL_AIRPORTS:
        return "val"
    return "train"


def build_timeslot_examples(rng: random.Random) -> dict[str, list[dict]]:
    conn = sqlite3.connect(DB_PATH)
    # 2단계 실시간 왕복(adults=1) 검색이 존재하는 (origin, dest, trip_days, departure_date, return_date) 목록
    cand = conn.execute(
        """
        SELECT DISTINCT s.origin, s.dest, s.trip_days, s.departure_date, s.return_date
        FROM flight_searches s
        JOIN flight_itineraries i ON s.id = i.search_id
        WHERE s.trip_type='RT' AND s.adults=1 AND s.status='ok'
          AND i.out_dep_at IS NOT NULL AND i.in_dep_at IS NOT NULL
        ORDER BY s.origin, s.dest, s.departure_date, s.trip_days
        """
    ).fetchall()
    conn.close()

    rng.shuffle(cand)
    # split별 최대 80개 후보만 샘플링해 초고속 처리
    by_sp_cand: dict[str, list] = {"train": [], "val": [], "test": []}
    for row in cand:
        sp = _split_of(row[1])
        if len(by_sp_cand[sp]) < 80:
            by_sp_cand[sp].append(row)
    cand_sampled = by_sp_cand["train"] + by_sp_cand["val"] + by_sp_cand["test"]

    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    caps = {"train": 36, "val": 8, "test": 10}
    seen_q: set[str] = set()
    seq = Counter()

    # 일치형 / 미일치형 균형 유지 (약 65% 일치, 35% 미일치)
    match_counts = {"train": [0, 0], "val": [0, 0], "test": [0, 0]}  # [matched, unmatched]

    for o, d, td, dep, ret in cand_sampled:
        sp = _split_of(d)
        if len(out[sp]) >= caps[sp]:
            continue
        o_ko = ORIGIN_KO.get(o, o)
        d_ko = AIRPORT_KO.get(d, d)
        d_str = f"{_fmt_short_date(dep)}~{_fmt_short_date(ret)}"
        n_nights = td - 1

        combos = list(SLOT_COMBOS)
        rng.shuffle(combos)
        for out_s, in_s, cond_ko in combos:
            if len(out[sp]) >= caps[sp]:
                break
            if out_s and in_s:
                out_w = "오전" if out_s == "morning" else "오후"
                in_w = "오전" if in_s == "morning" else "오후"
                q_txt = f"{o_ko} {out_w} 출국, {d_ko} {in_w} 귀국, {d_str}({n_nights}박{td}일) 비행기 최저가 알려줘"
            else:
                q_txt = f"{d_str} {o_ko}→{d_ko} {n_nights}박{td}일 {cond_ko} 항공권 최저가 얼마야?"

            if q_txt in seen_q:
                continue

            params = extract_tool_params(q_txt)
            # 강제 일치 확인
            params["out_time_slot"] = out_s
            params["in_time_slot"] = in_s
            docs = sql_exact_date_quote(
                DB_PATH,
                origins=[o],
                dests=[d],
                kinds=[f"RT{td}"],
                dep_date=dep,
                ret_date=ret,
                trip_days=td,
                adults=1,
                params=params,
            )
            if not docs:
                continue
            txt = docs[0]["text"]

            m_hit = re.search(
                r"\[시간대 필터 일치 [^\n]+\]\n  · (\d{1,3}(?:,\d{3})+원) \(([^,]+), 수집 [^)]+\): 출국 ([^\n/]+) / 귀국 ([^\n]+)",
                txt,
            )
            m_miss = re.search(
                r"\[시간대 필터 결과 [^\n]+\]: 수집된 실시간 최저가 상위 (\d+)건 중 해당 시간대 조합이 없습니다\. 참고 가능한 가장 저렴한 시간대:\n  · (\d{1,3}(?:,\d{3})+원) \(([^)]+)\): 출국 ([^\n/]+) / 귀국 ([^\n]+)",
                txt,
            )

            if m_hit:
                # 일치형 상한 (전체의 약 70%)
                if match_counts[sp][0] >= int(caps[sp] * 0.7) + 1:
                    continue
                price_s, src_ko, out_info, in_info = m_hit.groups()
                ans = (
                    f"[자료 1]의 시간대 필터 결과에 따르면 {o_ko}→{d_ko} {dep}~{ret}({n_nights}박{td}일) "
                    f"{cond_ko} 조건 최저가는 {price_s}({src_ko})입니다. "
                    f"일정은 출국 {out_info.strip()} / 귀국 {in_info.strip()}입니다."
                )
                kind_flag = 0
                must = sorted(set(NUM_RE.findall(ans)))
            elif m_miss:
                # 미일치형 상한 (전체의 약 30%)
                if match_counts[sp][1] >= max(2, caps[sp] - int(caps[sp] * 0.7)):
                    continue
                top_n, alt_p, alt_src, alt_out, alt_in = m_miss.groups()
                ans = (
                    f"[자료 1]에 따르면 {o_ko}→{d_ko} {dep}~{ret}({n_nights}박{td}일) 수집된 실시간 최저가 상위 {top_n}건 중 "
                    f"{cond_ko} 조건에 맞는 항공편 조합은 없습니다. "
                    f"대신 참고 가능한 가장 저렴한 시간대는 {alt_p}({alt_src}, 출국 {alt_out.strip()} / 귀국 {alt_in.strip()})입니다."
                )
                kind_flag = 1
                must = sorted(set(NUM_RE.findall(ans)))
            else:
                continue

            uc = f"[자료 1]\n{txt}\n\n질문: {q_txt}"
            # 숫자 무결성 검증
            if set(NUM_RE.findall(ans)) - set(NUM_RE.findall(uc)):
                continue

            seq[sp] += 1
            seen_q.add(q_txt)
            match_counts[sp][kind_flag] += 1
            out[sp].append(
                {
                    "qid": f"{sp}_ts_{seq[sp]:03d}",
                    "split": sp,
                    "type": "시간대조건",
                    "origin": o,
                    "dest": d,
                    "question": q_txt,
                    "user_content": uc,
                    "reference_answer": ans,
                    "checks": {"must_contain": must},
                }
            )
            break

    return out


def main():
    rng = random.Random(20261218)
    new_by_sp = build_timeslot_examples(rng)

    summary = {}
    for sp in ("train", "val", "test"):
        p = RESPLIT_DIR / f"{sp}.jsonl"
        existing = [json.loads(l) for l in open(p, encoding="utf-8")]
        # 기존 시간대조건 행이 있으면 교체(멱등성 보장)
        existing = [r for r in existing if r.get("type") != "시간대조건"]
        seen_q = {r["question"].strip() for r in existing}
        added = [r for r in new_by_sp[sp] if r["question"].strip() not in seen_q]
        merged = existing + added
        with open(p, "w", encoding="utf-8") as f:
            for r in merged:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[sp] = {"before": len(existing), "added_timeslot": len(added), "after": len(merged)}

    # stats.json 업데이트
    st_path = RESPLIT_DIR / "stats.json"
    st = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else {}
    total = sum(v["after"] for v in summary.values())
    st["counts"] = {sp: summary[sp]["after"] for sp in ("train", "val", "test")}
    st["ratio"] = {sp: round(summary[sp]["after"] / total, 3) for sp in ("train", "val", "test")}
    st["by_type"] = {}
    for sp in ("train", "val", "test"):
        rows = [json.loads(l) for l in open(RESPLIT_DIR / f"{sp}.jsonl", encoding="utf-8")]
        st["by_type"][sp] = dict(Counter(r["type"] for r in rows).most_common())
    st_path.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "total": total}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
