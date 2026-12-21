"""baenggipyo 통합 RAG 엔진: 질문 해석 → 메타데이터 필터 + FAISS 벡터 검색 → Qwen-4B(+LoRA) 답변 생성.

사용 예:
    python -m final2_flight_rag.baenggipyo_rag build
    python -m final2_flight_rag.baenggipyo_rag ask "청주→도쿄 4박5일 네이버랑 스카이스캐너 어디가 싸?"

환경 변수:
    FINAL2_DOCS     문서/인덱스 폴더 (기본 outputs/final2_baenggipyo)
    FINAL2_LLM      베이스 LLM (기본 Qwen/Qwen3.5-4B)
    FINAL2_ADAPTER  LoRA 어댑터 경로 (설정 시 PeftModel 로드 후 merge_and_unload)
    FINAL2_EMBED    임베딩 모델 (기본 intfloat/multilingual-e5-small)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
import sqlite3

import numpy as np
import torch  # noqa: F401  macOS OpenMP 충돌 방지

from final2_flight_rag.flight_tools import run_flight_tools, verify_arithmetic
from final2_flight_rag.naver_docs import AIRPORT_KO, ORIGIN_KO, WEEKDAY_KO, airlines_ko, kind_of, won
from final2_flight_rag.qa_eval import SYSTEM_PROMPT, THINK_RE, apply_template, load_model

DB_PATH = Path(os.environ.get("FINAL2_DB", "data/baenggipyo/baenggipyo.db"))
DOCS_DIR = Path(os.environ.get("FINAL2_DOCS", "outputs/final2_baenggipyo"))
EMBED_MODEL = os.environ.get("FINAL2_EMBED", "intfloat/multilingual-e5-small")
LLM_MODEL = os.environ.get("FINAL2_LLM", "Qwen/Qwen3.5-4B")
ADAPTER_PATH = os.environ.get("FINAL2_ADAPTER", "")
TOP_K = 4

CHAT_RULES = """
7. 질문이 도시 이름(예: 오사카, 도쿄)으로 물으면 그 도시의 공항 자료(예: 오사카=간사이 KIX·고베 UKB, 도쿄=나리타 NRT·하네다 HND)가 곧 답할 자료입니다. 공항이 여러 개면 공항별로 나눠 답합니다.
8. 네이버와 스카이스캐너 비교 질문에는 일반 결제수단 기준 가격과 네이버 카드할인가가 있으면 구분해서 명확히 답합니다.
9. 질문이 특정 날짜(예: 1.1~1.5, 2027-01-01)의 가격을 물으면 [특정 날짜 조회] 자료의 해당 날짜·일정 가격(왕복 최저가, 항공사, 편도 2장 합산 비교 등)을 최우선으로 정확히 답하고, 다른 여행 기간이나 다른 날짜의 최저가로 혼동하지 마세요.
10. [계산기], [DB 전 노선 조건 추천], [DB 월간 비교·계산], [DB 인원별 분할 예매 계산] 자료에 이미 계산된 금액·차액·할인가·추천 목록이 있으면 직접 암산하지 말고 그 숫자를 그대로 인용해 간결하게 답하세요."""

DEST_ALIASES: dict[str, list[str]] = {
    "도쿄": ["NRT", "HND"],
    "동경": ["NRT", "HND"],
    "나리타": ["NRT"],
    "하네다": ["HND"],
    "오사카": ["KIX", "UKB"],
    "간사이": ["KIX"],
    "고베": ["UKB"],
    "나고야": ["NGO"],
    "주부": ["NGO"],
    "삿포로": ["CTS"],
    "신치토세": ["CTS"],
    "홋카이도": ["CTS", "HKD", "OBO"],
    "오키나와": ["OKA"],
    "나하": ["OKA"],
    "니이가타": ["KIJ"],
    "고마츠": ["KMQ"],
}
for code, name in AIRPORT_KO.items():
    for w in name.split():
        DEST_ALIASES.setdefault(w, [])
        if code not in DEST_ALIASES[w]:
            DEST_ALIASES[w].append(code)

ORIGIN_ALIASES = {"인천": "ICN", "ICN": "ICN", "청주": "CJJ", "CJJ": "CJJ"}

TYPE_HINTS = [
    (r"[2-4]\s*(?:인|명)|인원|가족|단체|분할\s*예매", ["group_price", "live_flights", "source_compare"]),
    (r"스카이스캐너|skyscanner|네이버.*스카이|스카이.*네이버|플랫폼|판매처|여행사|카드\s*할인", ["source_compare", "live_flights"]),
    (r"실시간|항공편|편명|시간표|몇\s*시|비행기표\s*추천", ["live_flights", "source_compare"]),
    (r"인천.*청주|청주.*인천|어디(서|가|로)\s*출발|어느\s*공항", ["compare"]),
    (r"몇\s*(주|달|개월|일)\s*전|언제\s*(사|예매|구매)|예매\s*시점|미리|리드\s*타임", ["lead", "trend"]),
    (r"60일|오르|내리|추이|변화|변동|요즘|최근|과거", ["trend", "lead"]),
    (r"편도.*왕복|왕복.*편도|편도\s*(2|두)\s*장|몇\s*박", ["triplen"]),
    (r"요일", ["overview"]),
    (r"(?<!청)주\s*(평균|단위|별)|(?<!청)주에|일주일|\d+\s*주\s*(평균|단위|차|$)|첫\s*주|둘째\s*주|셋째\s*주", ["windows_week"]),
    (r"월\s*(평균|별)|달\s*(평균|별)|월\s*출발\s*평균|평균", ["windows_long", "overview"]),
    (r"최저|가장\s*싼|제일\s*싼|언제\s*가|얼마", ["overview"]),
    (r"수집|데이터|출처|어떻게\s*모|baenggipyo|뱅기표", ["method"]),
    (r"노선|취항|직항.*(있|어디)", ["routes"]),
]


@dataclass
class Query:
    text: str
    origins: list[str] = field(default_factory=list)
    dests: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)
    dep_date: str | None = None
    ret_date: str | None = None
    trip_days: int | None = None
    adults: int | None = None

    def summary(self) -> dict:
        d = {"origins": self.origins, "dests": self.dests, "kinds": self.kinds, "types": self.types}
        if self.dep_date:
            d["dep_date"] = self.dep_date
        if self.ret_date:
            d["ret_date"] = self.ret_date
        if self.trip_days:
            d["trip_days"] = self.trip_days
        if self.adults:
            d["adults"] = self.adults
        return d


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _resolve_md(m: int, d: int, ref: date) -> date | None:
    cand = _safe_date(ref.year, m, d)
    if cand is None:
        return None
    if cand < ref:
        cand = _safe_date(ref.year + 1, m, d)
    return cand


def _parse_dates(q: str, ref: date | None = None) -> tuple[str | None, str | None, int | None]:
    """질문에서 특정 날짜(단일) 또는 출국~귀국 날짜 구간을 파싱한다.

    지원 예:
      - 1.1~1.5, 1/1~1/5, 1.1-1.5, 12.30~1.3
      - 1월 1일~1월 5일, 1월 1일~5일, 1월1일부터 5일까지
      - 1.1 출국 1.5 귀국, 1월 1일 출발 1월 5일 귀국
      - 2027-01-01~2027-01-05, 2027-01-14 출발 4박5일
      - 단일 날짜: 2027-01-14, 1월 1일, 1.1 출발
    """
    ref = ref or date.today()
    dates: list[date] = []
    used_spans: list[tuple[int, int]] = []

    def overlaps(s: int, e: int) -> bool:
        return any(not (e <= us or s >= ue) for us, ue in used_spans)

    # 1) YYYY-MM-DD / YYYY.MM.DD / YYYY/MM/DD
    for m in re.finditer(r"(?<!\d)(20\d{2})[-./](\d{1,2})[-./](\d{1,2})(?!\d)", q):
        dt = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if dt:
            dates.append(dt)
            used_spans.append(m.span())

    # 2) M월 D일 ~ D일 (같은 달 단축 범위)
    for m in re.finditer(r"(\d{1,2})\s*월\s*(\d{1,2})\s*일\s*(?:~|〜|-|부터)\s*(\d{1,2})\s*일", q):
        if overlaps(*m.span()):
            continue
        mm, d1, d2 = int(m.group(1)), int(m.group(2)), int(m.group(3))
        dt1 = _resolve_md(mm, d1, ref)
        dt2 = _safe_date(dt1.year, mm, d2) if dt1 else None
        if dt1 and dt2:
            if dt2 < dt1:
                dt2 = _safe_date(dt1.year + 1, mm, d2)
            if dt2:
                dates.extend([dt1, dt2])
                used_spans.append(m.span())

    # 3) M월 D일 (단일 또는 복수)
    for m in re.finditer(r"(?<!\d)(\d{1,2})\s*월\s*(\d{1,2})\s*일", q):
        if overlaps(*m.span()):
            continue
        dt = _resolve_md(int(m.group(1)), int(m.group(2)), ref)
        if dt:
            dates.append(dt)
            used_spans.append(m.span())

    # 4) M.D ~ M.D / M/D ~ M/D / M.D - M.D 구간
    for m in re.finditer(
        r"(?<![0-9A-Za-z.])(\d{1,2})\s*([./])\s*(\d{1,2})\s*(?:~|〜|-|부터)\s*(\d{1,2})\s*\2\s*(\d{1,2})(?!\s*[만천원초%시분박]|[\d.])",
        q,
    ):
        if overlaps(*m.span()):
            continue
        dt1 = _resolve_md(int(m.group(1)), int(m.group(3)), ref)
        if dt1:
            m2, d2 = int(m.group(4)), int(m.group(5))
            dt2 = _safe_date(dt1.year, m2, d2)
            if dt2 and dt2 < dt1:
                dt2 = _safe_date(dt1.year + 1, m2, d2)
            if dt2:
                dates.extend([dt1, dt2])
                used_spans.append(m.span())

    # 5) 개별 M.D 또는 M/D (예: "1.1 출국 1.5 귀국", "1/15 출발") — 소수점 단위(만원/시간/버전 등) 배제
    for m in re.finditer(
        r"(?<![0-9A-Za-z.])(\d{1,2})[./](\d{1,2})(?=\s*(?:출국|출발|귀국|오는|가는|직항|편도|왕복|인천|청주|도쿄|오사카|후쿠오카|삿포로|나리타|하네다|최저|,|$))",
        q,
    ):
        if overlaps(*m.span()):
            continue
        mm, dd = int(m.group(1)), int(m.group(2))
        if not (1 <= mm <= 12 and 1 <= dd <= 31):
            continue
        dt = _resolve_md(mm, dd, ref)
        if dt:
            dates.append(dt)
            used_spans.append(m.span())

    if not dates:
        return None, None, None

    if len(dates) >= 2:
        d1, d2 = dates[0], dates[1]
        if d2 < d1:
            d2_next = _safe_date(d1.year + 1, d2.month, d2.day)
            if d2_next and (d2_next - d1).days <= 60:
                d2 = d2_next
        nights = (d2 - d1).days
        if 1 <= nights <= 60:
            return d1.isoformat(), d2.isoformat(), nights + 1
        return d1.isoformat(), None, None

    return dates[0].isoformat(), None, None


def parse_query(q: str, ref_date: date | None = None) -> Query:
    out = Query(q)
    for k, v in ORIGIN_ALIASES.items():
        if k in q and v not in out.origins:
            out.origins.append(v)
    for k in sorted(DEST_ALIASES, key=len, reverse=True):
        if k in q:
            out.dests += [c for c in DEST_ALIASES[k] if c not in out.dests]

    dep_date, ret_date, range_days = _parse_dates(q, ref_date)
    out.dep_date, out.ret_date, out.trip_days = dep_date, ret_date, range_days
    ma = re.search(r"(?:성인\s*)?([1-4])\s*(?:인|명)(?!당)", q)
    if ma:
        out.adults = int(ma.group(1))

    m = re.search(r"(\d)\s*박\s*(\d)\s*일", q)
    has_out_hint = bool(re.search(r"출국|출발|가는\s*편", q))
    inbound = bool(re.search(r"오는\s*편|귀국|돌아오|일본\s*(발|출발)|에서\s*(인천|청주)", q)) and not (
        ret_date or has_out_hint
    )
    if m:
        td = int(m.group(2))
        out.kinds = [f"RT{td}"]
        out.trip_days = td
        if out.dep_date and not out.ret_date:
            d1 = date.fromisoformat(out.dep_date)
            out.ret_date = (d1 + timedelta(days=td - 1)).isoformat()
    elif "편도" in q:
        out.kinds = ["OW_in"] if inbound else ["OW_out"]
    elif out.dep_date and out.ret_date and out.trip_days:
        if 3 <= out.trip_days <= 9:
            out.kinds = [f"RT{out.trip_days}"]
        else:
            out.kinds = [f"RT{d}" for d in range(3, 10)]
    elif "왕복" in q:
        out.kinds = [f"RT{d}" for d in range(3, 10)]  # 2박3일(3) ~ 8박9일(9)
    elif inbound:
        out.kinds = ["OW_in"]
    for pat, types in TYPE_HINTS:
        if re.search(pat, q):
            out.types += [t for t in types if t not in out.types]
    if len(out.origins) == 2 and "compare" not in out.types:
        out.types.insert(0, "compare")
    return out


def _fmt_d(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{iso}({WEEKDAY_KO[d.weekday()]})"


def lookup_exact_date_docs(db_path: Path, q: Query) -> list[dict]:
    """질문에 특정 날짜/구간이 있을 때 SQLite DB에서 해당 날짜의 정확한 가격을 동적 문서로 생성한다."""
    if not q.dep_date or not db_path.exists() or not q.dests:
        return []

    conn = sqlite3.connect(db_path)
    try:
        last_row = conn.execute("SELECT MAX(observed_date) FROM calendar_prices").fetchone()
        if not last_row or not last_row[0]:
            return []
        last_obs = last_row[0]

        valid_routes = set(conn.execute("SELECT origin, dest FROM routes").fetchall())
        origins = q.origins if q.origins else ["ICN", "CJJ"]
        pairs = [(o, d) for o in origins for d in q.dests if (o, d) in valid_routes][:2]
        if not pairs:
            return []

        docs: list[dict] = []
        dep = date.fromisoformat(q.dep_date)
        ret = date.fromisoformat(q.ret_date) if q.ret_date else None
        nights = (ret - dep).days if ret else None
        td = (nights + 1) if nights is not None else (q.trip_days if q.trip_days else None)
        is_ow = len(q.kinds) == 1 and q.kinds[0].startswith("OW_")

        for origin, dest in pairs:
            o_ko = ORIGIN_KO.get(origin, origin)
            d_ko = AIRPORT_KO.get(dest, dest)
            lines: list[str] = []

            if ret and not is_ow:
                kind_tag = f"RT{td}" if td and 3 <= td <= 9 else "RT"
                title = (
                    f"[특정 날짜 조회] {o_ko}({origin})→{d_ko}({dest}) · "
                    f"{_fmt_d(q.dep_date)} 출국 ~ {_fmt_d(q.ret_date)} 귀국 ({nights}박{td}일 왕복) · "
                    f"수집일 {last_obs}"
                )
                lines.append(title)

                if td and 3 <= td <= 9:
                    row = conn.execute(
                        "SELECT min_price, airlines FROM calendar_prices "
                        "WHERE observed_date=? AND source='naver' AND origin=? AND dest=? "
                        "AND direction='out' AND trip_type='RT' AND trip_days=? AND departure_date=?",
                        (last_obs, origin, dest, td, q.dep_date),
                    ).fetchone()
                    if row and row[0] is not None:
                        al = f" ({airlines_ko(row[1])})" if row[1] else ""
                        lines.append(
                            f"- 네이버 달력 직항 왕복({nights}박{td}일, {q.dep_date} 출국 ~ {q.ret_date} 귀국) 최저가: "
                            f"{won(row[0])}{al}"
                        )
                    else:
                        lines.append(
                            f"- 네이버 달력 직항 왕복({nights}박{td}일, {q.dep_date} 출국 ~ {q.ret_date} 귀국): "
                            "해당 날짜 직항 가격 없음"
                        )

                    # 전후 ±2일 참고
                    d_lo = (dep - timedelta(days=2)).isoformat()
                    d_hi = (dep + timedelta(days=2)).isoformat()
                    near = conn.execute(
                        "SELECT departure_date, return_date, min_price, airlines FROM calendar_prices "
                        "WHERE observed_date=? AND source='naver' AND origin=? AND dest=? "
                        "AND direction='out' AND trip_type='RT' AND trip_days=? "
                        "AND departure_date BETWEEN ? AND ? ORDER BY departure_date",
                        (last_obs, origin, dest, td, d_lo, d_hi),
                    ).fetchall()
                    if near:
                        parts = [
                            f"{r[0]}~{r[1]} {won(r[2])}" + (f"({airlines_ko(r[3])})" if r[3] else "")
                            for r in near
                            if r[2] is not None
                        ]
                        if parts:
                            lines.append(f"- 인접 출발일({nights}박{td}일 네이버 왕복): " + " / ".join(parts))
                else:
                    lines.append(
                        f"- 안내: 왕복 달력 데이터는 2박3일~8박9일만 수집되어 {nights}박{td}일 왕복 달력 가격은 없으며, "
                        "아래 편도 2장 합산 가격을 참고할 수 있습니다."
                    )

                # 가는 편(dep_date) + 오는 편(ret_date) 편도 2장 합산 (네이버 / 스카이스캐너)
                for src, src_ko in (("naver", "네이버"), ("skyscanner", "스카이스캐너")):
                    ow_out = conn.execute(
                        "SELECT min_price, airlines FROM calendar_prices "
                        "WHERE observed_date=? AND source=? AND origin=? AND dest=? "
                        "AND direction='out' AND trip_type='OW' AND departure_date=?",
                        (last_obs, src, origin, dest, q.dep_date),
                    ).fetchone()
                    ow_in = conn.execute(
                        "SELECT min_price, airlines FROM calendar_prices "
                        "WHERE observed_date=? AND source=? AND origin=? AND dest=? "
                        "AND direction='in' AND trip_type='OW' AND departure_date=?",
                        (last_obs, src, origin, dest, q.ret_date),
                    ).fetchone()
                    if ow_out and ow_out[0] and ow_in and ow_in[0]:
                        total = int(ow_out[0]) + int(ow_in[0])
                        lines.append(
                            f"- {src_ko} 편도 2장 따로 구매 합산({q.dep_date} 가는 편 {won(ow_out[0])} + "
                            f"{q.ret_date} 오는 편 {won(ow_in[0])}): 총 {won(total)}"
                        )

                # 실시간 검색(flight_searches)이 정확히 일치하는 경우 추가 (최신 수집일 기준, 인원별)
                if td and 3 <= td <= 9:
                    fcols = {r[1] for r in conn.execute("PRAGMA table_info(flight_searches)").fetchall()}
                    has_adults = "adults" in fcols
                    if has_adults:
                        a_filter = (q.adults,) if q.adults else (1, 2, 3, 4)
                        ph = ",".join("?" * len(a_filter))
                        fs_rows = conn.execute(
                            f"SELECT source, adults, lowest_price_krw, lowest_price_per_adult_krw, "
                            f"lowest_card_krw, lowest_card_name, cheapest_seller, cheapest_airlines, observed_date "
                            f"FROM flight_searches WHERE origin=? AND dest=? "
                            f"AND direction='out' AND trip_type='RT' AND trip_days=? AND departure_date=? "
                            f"AND adults IN ({ph}) AND status='ok' "
                            f"ORDER BY adults, source, observed_date DESC",
                            (origin, dest, td, q.dep_date, *a_filter),
                        ).fetchall()
                        seen_sa: set[tuple[str, int]] = set()
                        for fr in fs_rows:
                            key_sa = (fr[0], int(fr[1]))
                            if key_sa in seen_sa:
                                continue
                            seen_sa.add(key_sa)
                            src_ko = "네이버" if fr[0] == "naver" else "스카이스캐너"
                            ad = int(fr[1])
                            per_s = f" (1인당 {won(fr[3])})" if (ad > 1 and fr[3]) else ""
                            extra = f", 1인 카드할인가 {won(fr[4])}({fr[5]})" if fr[4] else ""
                            seller = f", 최저 판매처 {fr[6]}" if fr[6] else ""
                            al = f", 항공사 {fr[7]}" if fr[7] else ""
                            lines.append(
                                f"- {src_ko} 실시간 검색({ad}인, {q.dep_date}~{q.ret_date} {nights}박{td}일, 수집 {fr[8]}): "
                                f"총액 {won(fr[2])}{per_s}{extra}{seller}{al}"
                            )
                    else:
                        fs_rows = conn.execute(
                            "SELECT source, lowest_price_krw, lowest_card_krw, lowest_card_name, cheapest_seller, cheapest_airlines "
                            "FROM flight_searches WHERE observed_date=? AND origin=? AND dest=? "
                            "AND direction='out' AND trip_type='RT' AND trip_days=? AND departure_date=? AND status='ok'",
                            (last_obs, origin, dest, td, q.dep_date),
                        ).fetchall()
                        for fr in fs_rows:
                            src_ko = "네이버" if fr[0] == "naver" else "스카이스캐너"
                            extra = f", 카드할인가 {won(fr[2])}({fr[3]})" if fr[2] else ""
                            seller = f", 최저 판매처 {fr[4]}" if fr[4] else ""
                            al = f", 항공사 {fr[5]}" if fr[5] else ""
                            lines.append(
                                f"- {src_ko} 실시간 검색({q.dep_date}~{q.ret_date} {nights}박{td}일): "
                                f"일반가 {won(fr[1])}{extra}{seller}{al}"
                            )

                    # 지난 60일 가격 변동(price_history_points)이 있는 경우 추가
                    h_rows = conn.execute(
                        "SELECT observed_date, lead_days, lowest_krw FROM price_history_points "
                        "WHERE origin=? AND dest=? AND direction='out' AND trip_type='RT' "
                        "AND trip_days=? AND departure_date=? ORDER BY observed_date",
                        (origin, dest, td, q.dep_date),
                    ).fetchall()
                    if h_rows:
                        prices = [r[2] for r in h_rows]
                        min_r = min(h_rows, key=lambda x: x[2])
                        lines.append(
                            f"- 지난 60일 가격 변동({len(h_rows)}일 기록): 최저 {won(min_r[2])}(출발 {min_r[1]}일 전), "
                            f"평균 {won(sum(prices) / len(prices))}, 최고 {won(max(prices))}, 최근 {won(h_rows[-1][2])}"
                        )
            else:
                # 단일 날짜 조회
                direction = "in" if q.kinds == ["OW_in"] else "out"
                kind_tag = q.kinds[0] if len(q.kinds) == 1 else "OW_out"
                title = (
                    f"[특정 날짜 조회] {o_ko}({origin})↔{d_ko}({dest}) · "
                    f"{_fmt_d(q.dep_date)} 출발 · 수집일 {last_obs}"
                )
                lines.append(title)
                if is_ow or not q.kinds:
                    for src, src_ko in (("naver", "네이버"), ("skyscanner", "스카이스캐너")):
                        row = conn.execute(
                            "SELECT min_price, airlines FROM calendar_prices "
                            "WHERE observed_date=? AND source=? AND origin=? AND dest=? "
                            "AND direction=? AND trip_type='OW' AND departure_date=?",
                            (last_obs, src, origin, dest, direction, q.dep_date),
                        ).fetchone()
                        if row and row[0] is not None:
                            al = f" ({airlines_ko(row[1])})" if row[1] else ""
                            dir_ko = "편도(오는 편)" if direction == "in" else "편도(가는 편)"
                            lines.append(f"- {src_ko} 달력 {dir_ko} {q.dep_date} 최저가: {won(row[0])}{al}")
                if not is_ow:
                    rt_rows = conn.execute(
                        "SELECT trip_days, return_date, min_price, airlines FROM calendar_prices "
                        "WHERE observed_date=? AND source='naver' AND origin=? AND dest=? "
                        "AND direction='out' AND trip_type='RT' AND departure_date=? ORDER BY trip_days",
                        (last_obs, origin, dest, q.dep_date),
                    ).fetchall()
                    if rt_rows:
                        parts = [
                            f"{r[0]-1}박{r[0]}일(~{r[1]}) {won(r[2])}" + (f"({airlines_ko(r[3])})" if r[3] else "")
                            for r in rt_rows
                            if r[2] is not None
                        ]
                        if parts:
                            lines.append(f"- 네이버 달력 {q.dep_date} 출발 왕복 최저가: " + " / ".join(parts))

            if len(lines) > 1:
                docs.append(
                    {
                        "id": f"exact_date:{origin}-{dest}:{kind_tag}:{q.dep_date}",
                        "type": "exact_date",
                        "origin": origin,
                        "dest": dest,
                        "kind": kind_tag,
                        "score": 2.0,
                        "text": "\n".join(lines),
                    }
                )
        return docs
    finally:
        conn.close()


class Retriever:
    def __init__(self, docs_dir: Path = DOCS_DIR, embed_model: str = EMBED_MODEL):
        self.docs_dir, self.embed_name = Path(docs_dir), embed_model
        self._embedder = None
        self.docs: list[dict] = []
        self.index = None
        self.mtime = 0.0
        self.vecs = None
        if (self.docs_dir / "docs.jsonl").exists():
            self.load()

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embed_name, device="cpu")
        return self._embedder

    def encode(self, texts: list[str], prefix: str) -> np.ndarray:
        return self.embedder.encode(
            [prefix + t for t in texts],
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

    def build(self) -> int:
        import faiss

        docs = [json.loads(line) for line in open(self.docs_dir / "docs.jsonl", encoding="utf-8")]
        vecs = self.encode([d["text"][:650] for d in docs], "passage: ")
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        faiss.write_index(index, str(self.docs_dir / "index.faiss"))
        with open(self.docs_dir / "index_meta.json", "w", encoding="utf-8") as f:
            json.dump(
                {"embed_model": self.embed_name, "n": len(docs), "built_at": time.strftime("%F %T")},
                f,
                ensure_ascii=False,
            )
        self.load()
        return len(docs)

    def load(self):
        import faiss

        p = self.docs_dir / "index.faiss"
        self.docs = [json.loads(line) for line in open(self.docs_dir / "docs.jsonl", encoding="utf-8")]
        self.index = faiss.read_index(str(p)) if p.exists() else None
        self.mtime = p.stat().st_mtime if p.exists() else 0.0
        self.vecs = self.index.reconstruct_n(0, self.index.ntotal) if self.index is not None else None

    def maybe_reload(self) -> bool:
        p = self.docs_dir / "index.faiss"
        if p.exists() and p.stat().st_mtime > self.mtime:
            self.load()
            return True
        return False

    def candidates(self, q: Query) -> list[int]:
        def ok(d: dict) -> bool:
            if q.dests and d.get("dest") not in q.dests:
                return False
            if q.origins and d["type"] != "compare" and d.get("origin") not in q.origins:
                return False
            # source_compare / live_flights / triplen 은 kind='ALL' 또는 'RT' 로 전 일정을 포함
            if q.kinds:
                dk = d.get("kind")
                if d["type"] in ("source_compare", "live_flights", "group_price"):
                    return True
                if d["type"] == "compare":
                    return dk in q.kinds
                if dk not in q.kinds + ["RT", "ALL"]:
                    return False
            return True

        return [i for i, d in enumerate(self.docs) if d.get("dest") and ok(d)]

    def search(self, q: Query, k: int = TOP_K) -> list[dict]:
        cand = self.candidates(q) if (q.dests or q.origins) else list(range(len(self.docs)))
        if not cand:
            cand = [i for i, d in enumerate(self.docs) if d["type"] in ("routes", "method")]
        qv = self.encode([q.text], "query: ")[0]
        sims = self.vecs[cand] @ qv
        # 질문의 월/출발일 힌트를 계층 분할 청크 메타데이터(months, dep_date, sub)와 매칭해 정확도 향상
        q_months: set[str] = set()
        if q.dep_date:
            q_months.add(q.dep_date[:7])
        for m in re.finditer(r"(?:(20\d{2})\s*년\s*)?(\d{1,2})\s*월", q.text):
            mo = int(m.group(2))
            if 1 <= mo <= 12:
                if m.group(1):
                    q_months.add(f"{int(m.group(1)):04d}-{mo:02d}")
                else:
                    q_months.add(f"-{mo:02d}")
        want_monthly = bool(re.search(r"월\s*(평균|별)|달\s*(평균|별)|한\s*달", q.text))
        want_biweek = bool(re.search(r"2주|이주", q.text))

        def _doc_bonus(d: dict) -> float:
            b = max([0.35 - 0.05 * j for j, t in enumerate(q.types) if t == d["type"]] or [0.0])
            if q.dep_date and d.get("dep_date") == q.dep_date:
                b += 0.30
            if q_months and d.get("months"):
                dm = d["months"]
                if any((qm in dm) if len(qm) == 7 else any(x.endswith(qm) for x in dm) for qm in q_months):
                    b += 0.20
            if d["type"] == "windows_long":
                if want_monthly and d.get("sub") == "monthly":
                    b += 0.15
                elif want_biweek and d.get("sub") == "biweek":
                    b += 0.15
            if d["type"] == "source_compare" and not q.dep_date and d.get("chunk_level") == "parent":
                b += 0.12
            return b

        bonus = np.array([_doc_bonus(self.docs[i]) for i in cand])
        order = np.argsort(-(sims + bonus))[:k]
        hits = [dict(self.docs[cand[i]], score=float(sims[i] + bonus[i])) for i in order]

        if q.origins and q.dests:
            have = {(d.get("origin"), d.get("dest")) for d in self.docs}
            if any((o, d) not in have for o in q.origins for d in q.dests) and len(q.dests) == 1:
                for o in q.origins:
                    rd = next((x for x in self.docs if x["id"] == f"routes:{o}"), None)
                    if rd and rd["id"] not in [h["id"] for h in hits]:
                        hits = hits[: k - 1] + [dict(rd, score=0.0)]
        return hits


def load_model_with_optional_lora(
    model_name: str,
    adapter_path: str | None = None,
    dtype: str = "fp16",
    max_mem_gb: float | None = None,
):
    tok, model = load_model(model_name, dtype, max_mem_gb)
    if adapter_path:
        from peft import PeftModel

        ap = Path(adapter_path)
        if not ap.exists():
            raise FileNotFoundError(f"LoRA 어댑터 경로가 없습니다: {ap}")
        model = PeftModel.from_pretrained(model, str(ap))
        model = model.merge_and_unload()
        model.eval()
    return tok, model


class Generator:
    def __init__(
        self,
        model_name: str = LLM_MODEL,
        adapter_path: str | None = ADAPTER_PATH or None,
        dtype: str = "fp16",
        max_mem_gb: float | None = None,
    ):
        self.base_name = model_name
        self.adapter_path = adapter_path
        self.name = f"{model_name} + LoRA({Path(adapter_path).name})" if adapter_path else model_name
        self.tok, self.model = load_model_with_optional_lora(model_name, adapter_path, dtype, max_mem_gb)
        self.lock = threading.Lock()

    def messages(self, question: str, hits: list[dict]) -> list[dict]:
        ctx = "\n\n".join(f"[자료 {i}]\n{h['text']}" for i, h in enumerate(hits, 1))
        return [
            {"role": "system", "content": SYSTEM_PROMPT + CHAT_RULES},
            {"role": "user", "content": f"{ctx}\n\n질문: {question}"},
        ]

    def stream(self, question: str, hits: list[dict], max_new_tokens: int = 400):
        from transformers import TextIteratorStreamer

        enc = apply_template(self.tok, self.messages(question, hits)).to(next(self.model.parameters()).device)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=600)
        kw = dict(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            streamer=streamer,
        )
        with self.lock:
            th = threading.Thread(target=self.model.generate, kwargs=kw, daemon=True)
            th.start()
            in_think = False
            for piece in streamer:
                if "<think>" in piece:
                    in_think = True
                if not in_think:
                    yield piece
                if "</think>" in piece:
                    in_think = False
            th.join()

    def answer(self, question: str, hits: list[dict], max_new_tokens: int = 400) -> str:
        return THINK_RE.sub("", "".join(self.stream(question, hits, max_new_tokens=max_new_tokens))).strip()


NUM_IN_TEXT = re.compile(r"\d{1,3}(?:,\d{3})+")


def unsupported_numbers(answer: str, hits: list[dict]) -> list[str]:
    ctx = set(NUM_IN_TEXT.findall("\n".join(h["text"] for h in hits)))
    return [n for n in NUM_IN_TEXT.findall(answer) if n not in ctx]


def resolve_multiturn_query(question: str, history: list[dict] | None = None) -> tuple[Query, str]:
    """이전 대화(history)의 노선·날짜·기간·인원 슬롯을 현재 후속 질문에 자동 계승한다.

    예)
      Turn 1: "2.10~2.16 인천→나고야 최저가 알려줘"
      Turn 2: "그럼 2명이면 얼마야?" -> ICN→NGO, 2027-02-10~02-16(6박7일) 계승 + adults=2
      Turn 3: "청주 출발은?"        -> NGO, 2027-02-10~02-16(6박7일), adults=2 계승 + origins=['CJJ']
    """
    q = parse_query(question)
    if not history:
        return q, question

    # 전 노선 추천 질문("어디가 싸", "소도시 추천")은 이전 특정 목적지를 계승하지 않음
    is_broad_rec = bool(
        re.search(r"추천|어디\s*가|갈\s*수\s*있|소도시|제일\s*싼\s*(곳|도시|노선)", question)
    ) and not q.dests
    if is_broad_rec:
        return q, question

    prev_users = [
        str(m.get("content", "")).strip()
        for m in history
        if isinstance(m, dict) and m.get("role") == "user" and str(m.get("content", "")).strip()
    ][-4:]
    if not prev_users:
        return q, question

    inherited_parts: list[str] = []
    # 최근 질문부터 거슬러 올라가며 비어 있는 슬롯만 계승
    for prev_text in reversed(prev_users):
        pq = parse_query(prev_text)
        if not q.dests and pq.dests:
            q.dests = list(pq.dests)
            inherited_parts.append("목적지 " + "/".join(AIRPORT_KO.get(d, d) for d in q.dests))
        if not q.origins and pq.origins:
            q.origins = list(pq.origins)
            inherited_parts.append("출발지 " + "/".join(ORIGIN_KO.get(o, o) for o in q.origins))
        if not q.dep_date and pq.dep_date:
            q.dep_date = pq.dep_date
            q.ret_date = pq.ret_date
            if not q.trip_days and pq.trip_days:
                q.trip_days = pq.trip_days
            inherited_parts.append(f"일정 {q.dep_date}" + (f"~{q.ret_date}" if q.ret_date else ""))
        if not q.kinds and pq.kinds:
            q.kinds = list(pq.kinds)
            if not q.trip_days and pq.trip_days:
                q.trip_days = pq.trip_days
        if not q.adults and pq.adults:
            q.adults = pq.adults
            inherited_parts.append(f"성인 {q.adults}명")
        if q.dests and q.origins and (q.dep_date or q.kinds):
            break

    if not inherited_parts:
        return q, question

    resolved_q = f"[이전 대화 맥락: {', '.join(inherited_parts)}] {question}"
    q.text = resolved_q
    return q, resolved_q


class BaenggipyoRAG:
    def __init__(
        self,
        docs_dir: Path = DOCS_DIR,
        model_name: str = LLM_MODEL,
        adapter_path: str | None = ADAPTER_PATH or None,
        load_llm: bool = True,
    ):
        self.retriever = Retriever(docs_dir=docs_dir)
        self.generator = Generator(model_name=model_name, adapter_path=adapter_path) if load_llm else None

    def retrieve(self, question: str, k: int = TOP_K, history: list[dict] | None = None):
        self.retriever.maybe_reload()
        q, resolved_q = resolve_multiturn_query(question, history)
        tool_docs = run_flight_tools(DB_PATH, q)
        hits = self.retriever.search(q, max(k, 3))
        if tool_docs:
            hits = tool_docs + hits[: max(2, k - len(tool_docs))]
        return q, hits, resolved_q

    def ask(self, question: str, k: int = TOP_K, history: list[dict] | None = None) -> dict:
        t0 = time.time()
        q, hits, resolved_q = self.retrieve(question, k, history=history)
        ans = self.generator.answer(resolved_q, hits)
        return {
            "answer": ans,
            "query": q.summary(),
            "resolved_question": resolved_q,
            "sources": hits,
            "unsupported_numbers": unsupported_numbers(ans, hits),
            "seconds": round(time.time() - t0, 1),
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--docs", type=Path, default=DOCS_DIR)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--docs", type=Path, default=DOCS_DIR)
    a.add_argument("--model", default=LLM_MODEL)
    a.add_argument("--adapter", default=ADAPTER_PATH or None)
    a.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    if args.cmd == "build":
        n = Retriever(docs_dir=args.docs).build()
        print(f"인덱스 생성: 문서 {n}개 ({EMBED_MODEL}) → {args.docs / 'index.faiss'}")
        return

    rag = BaenggipyoRAG(
        docs_dir=args.docs,
        model_name=args.model,
        adapter_path=args.adapter,
        load_llm=not args.no_llm,
    )
    if args.no_llm:
        q, hits, _ = rag.retrieve(args.question)
        print("쿼리 해석:", q.summary())
        for h in hits:
            print(f"  {h['score']:.3f} | {h['id']}")
        return
    r = rag.ask(args.question)
    print(r["answer"])
    print("\n근거:", [h["id"] for h in r["sources"]], "| 쿼리:", r["query"], "|", r["seconds"], "초")


if __name__ == "__main__":
    main()
