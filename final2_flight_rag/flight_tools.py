"""baenggipyo 읽기 전용 SQL 조회 도구 + 안전 AST 계산기 + 사후 산술 검증기.

설계 원칙:
1. LLM 에게 raw SQL 생성이나 직접 암산을 맡기지 않는다.
2. 반복되는 항공권 핵심 비교 산술(플랫폼 차액·카드할인액·편도2장 합산·왕복vs편도·1~4인 분할예매·예산 대비 여유/초과)은
   읽기 전용 파라미터화 SQL 조회 직후 Python 으로 결정적 사전 계산한다.
3. 사전에 예상할 수 없는 임의 산술(할인율 %, 추가 경비 합산, 두 달 평균 비교, 인원 곱셈, 수식 직접 입력 등)은
   화이트리스트 AST 계산기(`safe_eval_math`)와 동적 질문 산술 파서(`dynamic_calc_lines`)로 처리한다.
4. 생성된 답변의 숫자·뺄셈 일관성은 사후 검증기(`verify_arithmetic`)로 한 번 더 확인한다.
"""
from __future__ import annotations

import ast
import json
import operator
import os
import re
import sqlite3
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from final2_flight_rag.naver_docs import AIRPORT_KO, ORIGIN_KO, WEEKDAY_KO, airlines_ko, josa, kind_of, won

MAJOR_DESTS = {"NRT", "HND", "KIX", "FUK", "CTS", "NGO", "OKA"}

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


# ---------------------------------------------------------------- 1. 안전 AST 수식 계산기
def safe_eval_math(expr: str) -> float:
    """사칙연산·괄호만 허용하는 안전한 AST 수식 평가기 (eval/exec 미사용)."""
    cleaned = expr.replace(",", "").replace("×", "*").replace("÷", "/").strip()
    if not cleaned or len(cleaned) > 120:
        raise ValueError("수식이 비어 있거나 너무 깁니다.")
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            lv, rv = _eval(node.left), _eval(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and rv == 0:
                raise ZeroDivisionError("0으로 나눌 수 없습니다.")
            return float(_BIN_OPS[type(node.op)](lv, rv))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        raise ValueError(f"허용되지 않은 연산입니다: {type(node).__name__}")

    return _eval(tree)


def _pct(diff: float, base: float) -> str:
    if not base:
        return "0.0%"
    return f"{abs(diff) / abs(base) * 100:.1f}%"


def _fmt_d(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{iso}({WEEKDAY_KO[d.weekday()]})"


def _resolve_ym(year: int | None, month: int, ref_date: date) -> str:
    if year is not None:
        return f"{year:04d}-{month:02d}"
    y = ref_date.year if month >= ref_date.month else ref_date.year + 1
    return f"{y:04d}-{month:02d}"


_TIME_SLOT_LABELS = {
    "early": "이른 아침(09:00 이전)",
    "morning": "오전(12:00 이전)",
    "afternoon": "오후(12:00 이후)",
    "evening": "저녁(17:00 이후)",
}


def _match_time_slot(iso_ts: str | None, slot: str | None) -> bool:
    if not slot:
        return True
    if not iso_ts or len(iso_ts) < 16:
        return False
    hhmm = iso_ts[11:16]
    if slot == "early":
        return hhmm < "09:00"
    if slot == "morning":
        return hhmm < "12:00"
    if slot == "afternoon":
        return hhmm >= "12:00"
    if slot == "evening":
        return hhmm >= "17:00"
    return True


def _parse_time_slot_word(word: str) -> str | None:
    if not word:
        return None
    if any(k in word for k in ("새벽", "이른 아침")):
        return "early"
    if any(k in word for k in ("오전", "아침")):
        return "morning"
    if any(k in word for k in ("저녁", "밤", "야간")):
        return "evening"
    if any(k in word for k in ("오후", "낮")):
        return "afternoon"
    return None


def extract_tool_params(q_text: str, ref_date: date | None = None) -> dict[str, Any]:
    """질문에서 예산·월 목록·소도시 필터·출국/귀국 시간대·임의 할인율/추가비용·수식을 추출한다."""
    ref = ref_date or date.today()
    params: dict[str, Any] = {
        "budget_krw": None,
        "months": [],
        "small_city_only": bool(re.search(r"소도시|지방\s*도시|소규모\s*도시", q_text)),
        "recommend": bool(re.search(r"추천|어디\s*가|갈\s*수\s*있|갈만한|제일\s*싼\s*(곳|도시|노선|일본)|가장\s*싼\s*(곳|도시|노선|일본)|TOP\s*\d|상위\s*\d", q_text, re.I)),
        "discount_pct": None,
        "extra_cost_krw": None,
        "math_expr": None,
        "out_time_slot": None,
        "in_time_slot": None,
        "want_live": bool(re.search(r"실시간|지금\s*(?:가격|얼마|최저|조회)|현재\s*(?:가격|얼마|최저|시세)|라이브|방금", q_text)),
    }

    # 출국/귀국 시간대 추출 (예: "인천 오전 출국, 나고야 오후 출국", "오전 출발 오후 귀국", "저녁 귀국")
    slot_pat = r"(이른\s*아침|새벽|오전|아침|오후|낮|저녁|밤|야간)"
    m_pair = re.findall(slot_pat + r"\s*(?:출국|출발|귀국|복귀|도착|비행기|항공편)?", q_text)
    m_out = re.search(slot_pat + r"\s*(?:에\s*)?(?:출국|출발|가는)", q_text)
    m_in = re.search(slot_pat + r"\s*(?:에\s*)?(?:귀국|복귀|오는|돌아오)", q_text)
    if m_out:
        params["out_time_slot"] = _parse_time_slot_word(m_out.group(1))
    if m_in:
        params["in_time_slot"] = _parse_time_slot_word(m_in.group(1))
    # "인천 오전 출국, 나고야 오후 출국" 처럼 '출국'이 두 번 쓰인 경우 두 번째를 귀국(현지 출국)으로 해석
    out_all = list(re.finditer(slot_pat + r"\s*(?:에\s*)?(?:출국|출발)", q_text))
    if len(out_all) >= 2 and not params["in_time_slot"]:
        params["out_time_slot"] = _parse_time_slot_word(out_all[0].group(1))
        params["in_time_slot"] = _parse_time_slot_word(out_all[1].group(1))
    elif not params["out_time_slot"] and not params["in_time_slot"] and m_pair:
        params["out_time_slot"] = _parse_time_slot_word(m_pair[0])
        if len(m_pair) >= 2:
            params["in_time_slot"] = _parse_time_slot_word(m_pair[1])

    # 예산 (예: 30만원 이하, 35만 원 이내, 예산 40만원, 250,000원 이하)
    mb = re.search(r"(\d+(?:\.\d+)?)\s*만\s*원?\s*(?:이하|이내|미만|안쪽| budget)?|예산\s*(\d+(?:\.\d+)?)\s*만", q_text)
    if mb:
        val = float(mb.group(1) or mb.group(2))
        if 5 <= val <= 500:
            params["budget_krw"] = int(round(val * 10000))
    else:
        mb2 = re.search(r"(\d{2,3},\d{3})\s*원\s*(?:이하|이내|미만)", q_text)
        if mb2:
            params["budget_krw"] = int(mb2.group(1).replace(",", ""))

    # 월 목록 추출 (예: "1월이랑 3월", "2027년 2월", "2월에") — "1월 5일" 같은 특정 일자는 제외
    seen_ym: list[str] = []
    for m in re.finditer(r"(?:(20\d{2})\s*년\s*)?(\d{1,2})\s*월(?!\s*\d{1,2}\s*일)", q_text):
        y = int(m.group(1)) if m.group(1) else None
        mo = int(m.group(2))
        if 1 <= mo <= 12:
            ym = _resolve_ym(y, mo, ref)
            if ym not in seen_ym:
                seen_ym.append(ym)
    params["months"] = seen_ym

    # 임의 할인율 (예: "10% 할인", "15% 쿠폰")
    md = re.search(r"(\d{1,2}(?:\.\d+)?)\s*%\s*(?:할인|쿠폰|세일|깎)", q_text)
    if md:
        params["discount_pct"] = float(md.group(1))

    # 임의 추가 비용 (예: "호텔 60만원 더하면", "숙박비 50만 원 포함", "수수료 2만원 추가")
    me = re.search(r"(?:호텔|숙소|숙박|수수료|수하물|경비|추가)[^\d]{0,8}(\d+(?:\.\d+)?)\s*만\s*원?", q_text)
    if me:
        params["extra_cost_krw"] = int(round(float(me.group(1)) * 10000))
    else:
        me2 = re.search(r"(\d+(?:\.\d+)?)\s*만\s*원?\s*(?:더하|추가|포함|보태)", q_text)
        if me2:
            params["extra_cost_krw"] = int(round(float(me2.group(1)) * 10000))

    # 명시적 수식 (예: "527500 - 517300")
    mx = re.search(r"(?<![-\d])(\d[\d,]*(?:\.\d+)?\s*[+\-*/×÷]\s*\d[\d,]*(?:\.\d+)?(?:\s*[+\-*/×÷]\s*\d[\d,]*(?:\.\d+)?)*)", q_text)
    if mx and not re.search(r"20\d{2}-\d{2}-\d{2}", mx.group(1)):
        # "1.1-1.5" 날짜 범위 오탐 제외
        raw_expr = mx.group(1).strip()
        if not re.fullmatch(r"\d{1,2}\.\d{1,2}\s*-\s*\d{1,2}\.\d{1,2}", raw_expr):
            params["math_expr"] = raw_expr

    return params


def _apply_dynamic_calc_lines(base_price: int, label: str, adults: int | None, params: dict[str, Any]) -> list[str]:
    """질문에 인원수 곱셈·할인율(%)·추가경비·예산 비교가 있으면 Python 계산기로 즉시 산출한다."""
    lines: list[str] = []
    cur = base_price
    if adults and adults > 1:
        tot = int(round(safe_eval_math(f"{base_price} * {adults}")))
        lines.append(f"- [계산기] {label} × {adults}명 단순 합계: {won(base_price)} × {adults} = {won(tot)} (실제 다인 좌석 단가는 잔여좌석에 따라 달라질 수 있음)")
        cur = tot
    if params.get("discount_pct"):
        pct = params["discount_pct"]
        disc = int(round(safe_eval_math(f"{cur} * {pct} / 100")))
        after = int(round(safe_eval_math(f"{cur} - {disc}")))
        lines.append(f"- [계산기] {pct:g}% 할인 적용 시: {won(cur)} - {won(disc)} = {won(after)}")
        cur = after
    if params.get("extra_cost_krw"):
        ex = params["extra_cost_krw"]
        after = int(round(safe_eval_math(f"{cur} + {ex}")))
        lines.append(f"- [계산기] 추가 비용 {won(ex)} 합산 총액: {won(cur)} + {won(ex)} = {won(after)}")
        cur = after
    if params.get("budget_krw"):
        b = params["budget_krw"]
        diff = int(round(safe_eval_math(f"{b} - {cur}")))
        if diff >= 0:
            lines.append(f"- [계산기] 예산 {won(b)} 대비: {won(diff)} 여유 ({_pct(diff, b)} 남음)")
        else:
            lines.append(f"- [계산기] 예산 {won(b)} 대비: {won(abs(diff))} 초과 ({_pct(diff, b)} 초과)")
    return lines


# ---------------------------------------------------------------- 2. SQL 도구 1: 전 노선 예산·조건 추천
def sql_budget_recommend(
    db_path: Path,
    *,
    origins: list[str] | None = None,
    ym: str | None = None,
    trip_type: str = "RT",
    trip_days: int = 4,
    direction: str = "out",
    max_price_krw: int | None = None,
    small_city_only: bool = False,
    top_n: int = 8,
) -> dict[str, Any]:
    """42개 전 노선을 횡단 조회하여 조건에 맞는 최저가 노선 TOP N 을 반환한다."""
    conn = sqlite3.connect(db_path)
    try:
        last_obs = conn.execute("SELECT MAX(observed_date) FROM calendar_prices WHERE source='naver'").fetchone()[0]
        if not last_obs:
            return {"observed_date": None, "rows": [], "text": ""}

        origs = origins if origins else ["ICN", "CJJ"]
        ph = ",".join("?" * len(origs))
        where = [
            "observed_date = ?",
            "source = 'naver'",
            f"origin IN ({ph})",
            "direction = ?",
            "trip_type = ?",
            "trip_days = ?",
        ]
        args: list[Any] = [last_obs, *origs, direction, trip_type, trip_days if trip_type == "RT" else 0]
        if ym:
            where.append("substr(departure_date, 1, 7) = ?")
            args.append(ym)
        if small_city_only:
            mph = ",".join("?" * len(MAJOR_DESTS))
            where.append(f"dest NOT IN ({mph})")
            args.extend(sorted(MAJOR_DESTS))

        sql = (
            "SELECT origin, dest, MIN(min_price) AS best_price, "
            "CAST(ROUND(AVG(min_price)) AS INTEGER) AS avg_price, COUNT(*) AS n_days "
            f"FROM calendar_prices WHERE {' AND '.join(where)} "
            "GROUP BY origin, dest "
            + ("HAVING MIN(min_price) <= ? " if max_price_krw else "")
            + "ORDER BY best_price ASC LIMIT ?"
        )
        if max_price_krw:
            args.append(max_price_krw)
        args.append(top_n)
        rows_raw = conn.execute(sql, args).fetchall()

        results = []
        for o, d, bp, ap, nd in rows_raw:
            best_row = conn.execute(
                "SELECT departure_date, return_date, airlines FROM calendar_prices "
                "WHERE observed_date=? AND source='naver' AND origin=? AND dest=? AND direction=? "
                "AND trip_type=? AND trip_days=? AND min_price=? "
                + ("AND substr(departure_date,1,7)=? " if ym else "")
                + "ORDER BY departure_date LIMIT 1",
                (last_obs, o, d, direction, trip_type, trip_days if trip_type == "RT" else 0, bp, *([ym] if ym else [])),
            ).fetchone()
            dep_d = best_row[0] if best_row else None
            ret_d = best_row[1] if best_row else None
            al = airlines_ko(best_row[2]) if (best_row and best_row[2]) else None
            margin = (max_price_krw - bp) if max_price_krw else None
            results.append(
                {
                    "origin": o,
                    "origin_ko": ORIGIN_KO.get(o, o),
                    "dest": d,
                    "dest_ko": AIRPORT_KO.get(d, d),
                    "best_price_krw": int(bp),
                    "avg_price_krw": int(ap),
                    "n_days": int(nd),
                    "best_departure_date": dep_d,
                    "best_return_date": ret_d,
                    "airlines": al,
                    "budget_margin_krw": int(margin) if margin is not None else None,
                }
            )

        kko = kind_of(direction, trip_type, trip_days if trip_type == "RT" else 0)
        scope = "일본 지방 소도시 직항" if small_city_only else "일본 전 직항(42개 노선)"
        o_str = "/".join(ORIGIN_KO.get(o, o) for o in origs)
        ym_str = f"{ym} 출발" if ym else "향후 1년 전체"
        b_str = f" · 예산 {won(max_price_krw)} 이하" if max_price_krw else ""
        lines = [f"[DB 전 노선 조건 추천] {o_str} 출발 · {scope} · {kko} · {ym_str}{b_str} · 수집일 {last_obs}"]
        if not results:
            lines.append("- 해당 조건에 맞는 직항 노선 가격이 없습니다. 예산을 높이거나 다른 출발 월·기간을 확인해 주세요.")
        else:
            for idx, r in enumerate(results, 1):
                ret_s = f"~{r['best_return_date']}" if r["best_return_date"] else ""
                al_s = f", {r['airlines']}" if r["airlines"] else ""
                m_s = f" (예산 대비 {won(r['budget_margin_krw'])} 여유)" if r["budget_margin_krw"] is not None else ""
                lines.append(
                    f"{idx}. {r['origin_ko']}({r['origin']})→{r['dest_ko']}({r['dest']}): "
                    f"최저 {won(r['best_price_krw'])} ({r['best_departure_date']}{ret_s}{al_s}) / "
                    f"평균 {won(r['avg_price_krw'])} ({r['n_days']}일){m_s}"
                )
        return {"observed_date": last_obs, "kind_ko": kko, "rows": results, "text": "\n".join(lines)}
    finally:
        conn.close()


# ---------------------------------------------------------------- 3. SQL 도구 2: 두 달 간 가격 비교 (+계산기)
def sql_month_compare_doc(
    db_path: Path,
    *,
    origins: list[str],
    dests: list[str],
    kinds: list[str],
    months: list[str],
    params: dict[str, Any],
) -> list[dict]:
    """질문이 2개 이상의 월(예: '1월이랑 3월 평균 차이')을 비교할 때 SQL + Python 계산기로 정확한 차액을 산출한다."""
    if len(months) < 2 or not dests or not db_path.exists():
        return []
    conn = sqlite3.connect(db_path)
    try:
        last_obs = conn.execute("SELECT MAX(observed_date) FROM calendar_prices WHERE source='naver'").fetchone()[0]
        if not last_obs:
            return []
        valid_routes = set(conn.execute("SELECT origin, dest FROM routes").fetchall())
        origs = origins if origins else ["ICN", "CJJ"]
        pairs = [(o, d) for o in origs for d in dests if (o, d) in valid_routes][:2]
        if not pairs:
            return []

        if len(kinds) == 1 and kinds[0].startswith("OW_"):
            direction, trip_type, trip_days = kinds[0][3:], "OW", 0
            kind_tag = kinds[0]
        elif len(kinds) == 1 and kinds[0].startswith("RT") and kinds[0][2:].isdigit():
            direction, trip_type, trip_days = "out", "RT", int(kinds[0][2:])
            kind_tag = kinds[0]
        else:
            direction, trip_type, trip_days = "out", "RT", 4
            kind_tag = "RT4"

        kko = kind_of(direction, trip_type, trip_days)
        docs: list[dict] = []
        for origin, dest in pairs:
            stats = []
            for ym in months[:3]:
                row = conn.execute(
                    "SELECT COUNT(*), MIN(min_price), CAST(ROUND(AVG(min_price)) AS INTEGER), MAX(min_price) "
                    "FROM calendar_prices WHERE observed_date=? AND source='naver' AND origin=? AND dest=? "
                    "AND direction=? AND trip_type=? AND trip_days=? AND substr(departure_date,1,7)=?",
                    (last_obs, origin, dest, direction, trip_type, trip_days, ym),
                ).fetchone()
                if row and row[0] > 0:
                    stats.append({"ym": ym, "n": int(row[0]), "min": int(row[1]), "avg": int(row[2]), "max": int(row[3])})
            if len(stats) < 2:
                continue
            lines = [
                f"[DB 월간 비교·계산] {ORIGIN_KO.get(origin, origin)}({origin})→{AIRPORT_KO.get(dest, dest)}({dest}) · "
                f"{kko} · 직항 · 수집일 {last_obs}"
            ]
            for s in stats:
                lines.append(f"- {s['ym']} ({s['n']}일): 평균 {won(s['avg'])}, 최저 {won(s['min'])}, 최고 {won(s['max'])}")
            a, b = stats[0], stats[1]
            diff_avg = int(round(safe_eval_math(f"{b['avg']} - {a['avg']}")))
            cheaper_avg = a["ym"] if diff_avg > 0 else b["ym"]
            lines.append(
                f"- [계산기] 평균 가격 차이({a['ym']} vs {b['ym']}): "
                f"{josa(cheaper_avg, '이가')} 정확히 {won(abs(diff_avg))}({_pct(diff_avg, max(a['avg'], b['avg']))}) 더 저렴 "
                f"({won(a['avg'])} vs {won(b['avg'])})"
            )
            diff_min = int(round(safe_eval_math(f"{b['min']} - {a['min']}")))
            cheaper_min = a["ym"] if diff_min > 0 else b["ym"]
            lines.append(
                f"- [계산기] 최저가 차이({a['ym']} vs {b['ym']}): "
                f"{josa(cheaper_min, '이가')} 정확히 {won(abs(diff_min))}({_pct(diff_min, max(a['min'], b['min']))}) 더 저렴 "
                f"({won(a['min'])} vs {won(b['min'])})"
            )
            docs.append(
                {
                    "id": f"sql_month_cmp:{origin}-{dest}:{kind_tag}:{'_'.join(months[:2])}",
                    "type": "tool_calc",
                    "origin": origin,
                    "dest": dest,
                    "kind": kind_tag,
                    "score": 2.1,
                    "text": "\n".join(lines),
                }
            )
        return docs
    finally:
        conn.close()


# ---------------------------------------------------------------- 4. SQL 도구 3: 특정 날짜·인원 정밀 견적 (+사전 계산기)
def sql_exact_date_quote(
    db_path: Path,
    *,
    origins: list[str],
    dests: list[str],
    kinds: list[str],
    dep_date: str,
    ret_date: str | None = None,
    trip_days: int | None = None,
    adults: int | None = None,
    params: dict[str, Any] | None = None,
) -> list[dict]:
    """특정 날짜/구간의 정확한 가격 + 모든 핵심 차액·할인율·편도합산·임의 계산을 사전 산출한 동적 문서를 생성한다."""
    if not dep_date or not db_path.exists() or not dests:
        return []
    params = params or {}
    conn = sqlite3.connect(db_path)
    try:
        nv_row = conn.execute("SELECT MAX(observed_date) FROM calendar_prices WHERE source='naver'").fetchone()
        sk_row = conn.execute("SELECT MAX(observed_date) FROM calendar_prices WHERE source='skyscanner'").fetchone()
        last_obs = (nv_row[0] if nv_row and nv_row[0] else None) or (sk_row[0] if sk_row and sk_row[0] else None)
        if not last_obs:
            return []
        obs_by_src = {"naver": nv_row[0] if nv_row and nv_row[0] else last_obs, "skyscanner": sk_row[0] if sk_row and sk_row[0] else last_obs}

        valid_routes = set(conn.execute("SELECT origin, dest FROM routes").fetchall())
        origs = origins if origins else ["ICN", "CJJ"]
        pairs = [(o, d) for o in origs for d in dests if (o, d) in valid_routes][:2]
        if not pairs:
            return []

        docs: list[dict] = []
        dep = date.fromisoformat(dep_date)
        ret = date.fromisoformat(ret_date) if ret_date else None
        nights = (ret - dep).days if ret else None
        td = (nights + 1) if nights is not None else (trip_days if trip_days else None)
        is_ow = len(kinds) == 1 and kinds[0].startswith("OW_")

        fcols = {r[1] for r in conn.execute("PRAGMA table_info(flight_searches)").fetchall()}
        has_adults = "adults" in fcols

        for origin, dest in pairs:
            o_ko = ORIGIN_KO.get(origin, origin)
            d_ko = AIRPORT_KO.get(dest, dest)
            lines: list[str] = []
            primary_price: int | None = None
            primary_label = ""

            if ret and not is_ow:
                kind_tag = f"RT{td}" if td and 3 <= td <= 9 else "RT"
                lines.append(
                    f"[특정 날짜 조회·계산] {o_ko}({origin})→{d_ko}({dest}) · "
                    f"{_fmt_d(dep_date)} 출국 ~ {_fmt_d(ret_date)} 귀국 ({nights}박{td}일 왕복) · 수집일 {last_obs}"
                )
                rt_cal_price: int | None = None
                if td and 3 <= td <= 9:
                    row = conn.execute(
                        "SELECT min_price, airlines FROM calendar_prices "
                        "WHERE observed_date=? AND source='naver' AND origin=? AND dest=? "
                        "AND direction='out' AND trip_type='RT' AND trip_days=? AND departure_date=?",
                        (last_obs, origin, dest, td, dep_date),
                    ).fetchone()
                    if row and row[0] is not None:
                        rt_cal_price = int(row[0])
                        primary_price = rt_cal_price
                        primary_label = f"네이버 달력 왕복({nights}박{td}일, 1인)"
                        al = f" ({airlines_ko(row[1])})" if row[1] else ""
                        lines.append(
                            f"- 네이버 달력 직항 왕복({nights}박{td}일, {dep_date} 출국 ~ {ret_date} 귀국, 성인 1인) 최저가: "
                            f"{won(rt_cal_price)}{al}"
                        )
                    else:
                        lines.append(
                            f"- 네이버 달력 직항 왕복({nights}박{td}일, {dep_date}~{ret_date}): 해당 날짜 직항 가격 없음"
                        )

                    # ±2일 인접 날짜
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
                        f"- 안내: 왕복 달력은 2박3일~8박9일만 수집되어 {nights}박{td}일 왕복 달력 가격은 없으며, "
                        "아래 편도 2장 합산 가격을 참고할 수 있습니다."
                    )

                # 편도 2장 합산 & 왕복 vs 편도 차액 사전 계산
                ow_totals: dict[str, int] = {}
                for src, src_ko in (("naver", "네이버"), ("skyscanner", "스카이스캐너")):
                    src_obs = obs_by_src[src]
                    ow_out = conn.execute(
                        "SELECT min_price FROM calendar_prices "
                        "WHERE observed_date=? AND source=? AND origin=? AND dest=? "
                        "AND direction='out' AND trip_type='OW' AND departure_date=?",
                        (src_obs, src, origin, dest, dep_date),
                    ).fetchone()
                    ow_in = conn.execute(
                        "SELECT min_price FROM calendar_prices "
                        "WHERE observed_date=? AND source=? AND origin=? AND dest=? "
                        "AND direction='in' AND trip_type='OW' AND departure_date=?",
                        (src_obs, src, origin, dest, ret_date),
                    ).fetchone()
                    if ow_out and ow_out[0] and ow_in and ow_in[0]:
                        tot = int(round(safe_eval_math(f"{int(ow_out[0])} + {int(ow_in[0])}")))
                        ow_totals[src] = tot
                        cmp_s = ""
                        if src == "naver" and rt_cal_price is not None:
                            d_rt = int(round(safe_eval_math(f"{rt_cal_price} - {tot}")))
                            if d_rt < 0:
                                cmp_s = f" → [계산기] 왕복이 편도 2장보다 {won(abs(d_rt))} 더 저렴"
                            elif d_rt > 0:
                                cmp_s = f" → [계산기] 편도 2장이 왕복보다 {won(d_rt)} 더 저렴"
                        lines.append(
                            f"- {src_ko} 편도 2장 합산({dep_date} {won(ow_out[0])} + {ret_date} {won(ow_in[0])}): "
                            f"총 {won(tot)}{cmp_s}"
                        )

                # 실시간 검색(최신 수집일 기준, 1~4인) + 플랫폼 차액 사전 계산
                if td and 3 <= td <= 9:
                    a_filter = (adults,) if adults else (1, 2, 3, 4)
                    if has_adults:
                        ph = ",".join("?" * len(a_filter))
                        fs_rows = conn.execute(
                            f"SELECT source, adults, lowest_price_krw, lowest_price_per_adult_krw, "
                            f"lowest_card_krw, lowest_card_name, cheapest_seller, cheapest_airlines, observed_date "
                            f"FROM flight_searches WHERE origin=? AND dest=? AND direction='out' "
                            f"AND trip_type='RT' AND trip_days=? AND departure_date=? "
                            f"AND adults IN ({ph}) AND status='ok' "
                            f"ORDER BY adults, source, observed_date DESC",
                            (origin, dest, td, dep_date, *a_filter),
                        ).fetchall()
                    else:
                        fs_rows = [
                            (r[0], 1, r[1], r[1], r[2], r[3], r[4], r[5], r[6])
                            for r in conn.execute(
                                "SELECT source, lowest_price_krw, lowest_card_krw, lowest_card_name, "
                                "cheapest_seller, cheapest_airlines, observed_date "
                                "FROM flight_searches WHERE origin=? AND dest=? AND direction='out' "
                                "AND trip_type='RT' AND trip_days=? AND departure_date=? AND status='ok' "
                                "ORDER BY source, observed_date DESC",
                                (origin, dest, td, dep_date),
                            ).fetchall()
                        ]

                    by_ad: dict[int, dict[str, tuple]] = {}
                    for fr in fs_rows:
                        ad = int(fr[1])
                        by_ad.setdefault(ad, {})
                        if fr[0] not in by_ad[ad]:
                            by_ad[ad][fr[0]] = fr

                    for ad, srcs in sorted(by_ad.items()):
                        for src in ("naver", "skyscanner"):
                            if src not in srcs:
                                continue
                            fr = srcs[src]
                            src_ko = "네이버" if src == "naver" else "스카이스캐너"
                            per_s = f" (1인당 {won(fr[3])})" if (ad > 1 and fr[3]) else ""
                            card_s = f", 1인 카드할인가 {won(fr[4])}({fr[5]})" if fr[4] else ""
                            seller_s = f", 최저 판매처 {fr[6]}" if fr[6] else ""
                            al_s = f", 항공사 {fr[7]}" if fr[7] else ""
                            lines.append(
                                f"- {src_ko} 실시간 검색({ad}인, {dep_date}~{ret_date} {nights}박{td}일, 수집 {fr[8]}): "
                                f"일반가 총액 {won(fr[2])}{per_s}{card_s}{seller_s}{al_s}"
                            )
                        # 플랫폼 정밀 차액 사전 계산 (네이버 일반가 / 카드가 vs 스카이스캐너)
                        if "naver" in srcs and "skyscanner" in srcs:
                            nv, sk = srcs["naver"], srcs["skyscanner"]
                            if nv[2] and sk[2]:
                                d_gen = int(round(safe_eval_math(f"{sk[2]} - {nv[2]}")))
                                who_g = "네이버(일반가)" if d_gen > 0 else "스카이스캐너"
                                lines.append(
                                    f"- [계산기] 실시간 {ad}인 일반가 비교: {who_g}가 정확히 {won(abs(d_gen))}({_pct(d_gen, max(nv[2], sk[2]))}) 더 저렴 "
                                    f"(네이버 {won(nv[2])} vs 스카이스캐너 {won(sk[2])})"
                                )
                            if nv[4] and sk[3]:
                                d_card = int(round(safe_eval_math(f"{sk[3]} - {nv[4]}")))
                                who_c = "네이버(카드할인가)" if d_card > 0 else "스카이스캐너"
                                lines.append(
                                    f"- [계산기] 실시간 1인당 카드할인가 비교: {who_c}가 정확히 {won(abs(d_card))}({_pct(d_card, max(nv[4], sk[3]))}) 더 저렴 "
                                    f"(네이버 카드가 {won(nv[4])} vs 스카이스캐너 {won(sk[3])})"
                                )
                        if adults and ad == adults and "naver" in srcs and srcs["naver"][2]:
                            primary_price = int(srcs["naver"][2])
                            primary_label = f"네이버 실시간 {ad}인 총액"

                    # 출국/귀국 시간대 필터 (flight_itineraries 조회)
                    out_slot = params.get("out_time_slot")
                    in_slot = params.get("in_time_slot")
                    if out_slot or in_slot:
                        ad_q = adults if adults else 1
                        it_rows = conn.execute(
                            "SELECT s.source, s.observed_date, i.total_price_krw, i.out_airlines, i.out_flights, "
                            "i.out_dep_at, i.out_arr_at, i.in_airlines, i.in_flights, i.in_dep_at, i.in_arr_at "
                            "FROM flight_searches s JOIN flight_itineraries i ON s.id = i.search_id "
                            "WHERE s.origin=? AND s.dest=? AND s.trip_type='RT' AND s.trip_days=? "
                            "AND s.departure_date=? AND s.adults=? AND s.status='ok' "
                            "AND s.observed_date = ("
                            "  SELECT MAX(s2.observed_date) FROM flight_searches s2 "
                            "  WHERE s2.origin=s.origin AND s2.dest=s.dest AND s2.source=s.source "
                            "  AND s2.trip_type=s.trip_type AND s2.trip_days=s.trip_days "
                            "  AND s2.departure_date=s.departure_date AND s2.adults=s.adults AND s2.status='ok'"
                            ") ORDER BY i.total_price_krw ASC",
                            (origin, dest, td, dep_date, ad_q),
                        ).fetchall()
                        cond_parts = []
                        if out_slot:
                            cond_parts.append(f"출국 {_TIME_SLOT_LABELS[out_slot]}")
                        if in_slot:
                            cond_parts.append(f"귀국 {_TIME_SLOT_LABELS[in_slot]}")
                        cond_str = " · ".join(cond_parts)
                        matched_it = [
                            r for r in it_rows
                            if _match_time_slot(r[5], out_slot) and _match_time_slot(r[9], in_slot)
                        ]
                        if matched_it:
                            lines.append(f"- [시간대 필터 일치 ({cond_str}, {ad_q}인, 총 {len(matched_it)}건)]")
                            for mr in matched_it[:3]:
                                src_ko = "네이버" if mr[0] == "naver" else "스카이스캐너"
                                ot = f"{mr[5][11:16]}→{mr[6][11:16]}" if (mr[5] and mr[6]) else "-"
                                it = f"{mr[9][11:16]}→{mr[10][11:16]}" if (mr[9] and mr[10]) else "-"
                                lines.append(
                                    f"  · {won(mr[2])} ({src_ko}, 수집 {mr[1]}): "
                                    f"출국 {mr[3]} {mr[4] or ''} {ot} / 귀국 {mr[7]} {mr[8] or ''} {it}"
                                )
                            primary_price = int(matched_it[0][2])
                            primary_label = f"시간대 일치 최저가({cond_str}, {ad_q}인)"
                        elif it_rows:
                            lines.append(
                                f"- [시간대 필터 결과 ({cond_str}, {ad_q}인)]: 수집된 실시간 최저가 상위 {len(it_rows)}건 중 "
                                "해당 시간대 조합이 없습니다. 참고 가능한 가장 저렴한 시간대:"
                            )
                            for ar in it_rows[:3]:
                                src_ko = "네이버" if ar[0] == "naver" else "스카이스캐너"
                                ot = f"{ar[5][11:16]}→{ar[6][11:16]}" if (ar[5] and ar[6]) else "-"
                                it = f"{ar[9][11:16]}→{ar[10][11:16]}" if (ar[9] and ar[10]) else "-"
                                lines.append(
                                    f"  · {won(ar[2])} ({src_ko}): 출국 {ar[3]} {ot} / 귀국 {ar[7]} {it}"
                                )

                    # 지난 60일 가격 변동
                    h_rows = conn.execute(
                        "SELECT observed_date, lead_days, lowest_krw FROM price_history_points "
                        "WHERE origin=? AND dest=? AND direction='out' AND trip_type='RT' "
                        "AND trip_days=? AND departure_date=? ORDER BY observed_date",
                        (origin, dest, td, dep_date),
                    ).fetchall()
                    if h_rows:
                        prices = [r[2] for r in h_rows]
                        min_r = min(h_rows, key=lambda x: x[2])
                        delta_60 = int(h_rows[-1][2] - h_rows[0][2])
                        lines.append(
                            f"- 지난 60일 가격 변동({len(h_rows)}일 기록): 최저 {won(min_r[2])}(출발 {min_r[1]}일 전), "
                            f"평균 {won(sum(prices) / len(prices))}, 최고 {won(max(prices))}, 최근 {won(h_rows[-1][2])} "
                            f"(초기 대비 {'+' if delta_60 >= 0 else '-'}{won(abs(delta_60))})"
                        )

                # 질문 속 동적 계산(인원수 곱셈, 할인 %, 추가 비용, 예산 비교)
                if primary_price is not None:
                    # 이미 실제 N인 실시간 가격이 primary_price로 잡힌 경우 중복 곱셈 방지
                    calc_adults = None if ("실시간" in primary_label and adults and adults > 1) else adults
                    lines.extend(_apply_dynamic_calc_lines(primary_price, primary_label, calc_adults, params))
            else:
                direction = "in" if kinds == ["OW_in"] else "out"
                kind_tag = kinds[0] if len(kinds) == 1 else "OW_out"
                lines.append(
                    f"[특정 날짜 조회·계산] {o_ko}({origin})↔{d_ko}({dest}) · {_fmt_d(dep_date)} 출발 · 수집일 {last_obs}"
                )
                ow_p: dict[str, int] = {}
                if is_ow or not kinds:
                    for src, src_ko in (("naver", "네이버"), ("skyscanner", "스카이스캐너")):
                        row = conn.execute(
                            "SELECT min_price, airlines FROM calendar_prices "
                            "WHERE observed_date=? AND source=? AND origin=? AND dest=? "
                            "AND direction=? AND trip_type='OW' AND departure_date=?",
                            (obs_by_src[src], src, origin, dest, direction, dep_date),
                        ).fetchone()
                        if row and row[0] is not None:
                            ow_p[src] = int(row[0])
                            al = f" ({airlines_ko(row[1])})" if row[1] else ""
                            dir_ko = "편도(오는 편)" if direction == "in" else "편도(가는 편)"
                            lines.append(f"- {src_ko} 달력 {dir_ko} {dep_date} 최저가: {won(row[0])}{al}")
                    if "naver" in ow_p and "skyscanner" in ow_p:
                        d_ow = int(round(safe_eval_math(f"{ow_p['skyscanner']} - {ow_p['naver']}")))
                        who = "네이버" if d_ow > 0 else "스카이스캐너"
                        lines.append(f"- [계산기] 편도 달력 차이: {who}가 정확히 {won(abs(d_ow))}({_pct(d_ow, max(ow_p.values()))}) 더 저렴")
                    if "naver" in ow_p:
                        primary_price = ow_p["naver"]
                        primary_label = "네이버 편도(1인)"
                if not is_ow:
                    rt_rows = conn.execute(
                        "SELECT trip_days, return_date, min_price, airlines FROM calendar_prices "
                        "WHERE observed_date=? AND source='naver' AND origin=? AND dest=? "
                        "AND direction='out' AND trip_type='RT' AND departure_date=? ORDER BY trip_days",
                        (last_obs, origin, dest, dep_date),
                    ).fetchall()
                    if rt_rows:
                        parts = [
                            f"{r[0]-1}박{r[0]}일(~{r[1]}) {won(r[2])}" + (f"({airlines_ko(r[3])})" if r[3] else "")
                            for r in rt_rows
                            if r[2] is not None
                        ]
                        if parts:
                            lines.append(f"- 네이버 달력 {dep_date} 출발 왕복 최저가: " + " / ".join(parts))
                if primary_price is not None:
                    lines.extend(_apply_dynamic_calc_lines(primary_price, primary_label, adults, params))

            if len(lines) > 1:
                docs.append(
                    {
                        "id": f"exact_date:{origin}-{dest}:{kind_tag}:{dep_date}",
                        "type": "exact_date",
                        "origin": origin,
                        "dest": dest,
                        "kind": kind_tag,
                        "score": 2.2,
                        "text": "\n".join(lines),
                    }
                )
        return docs
    finally:
        conn.close()


# ---------------------------------------------------------------- 5. SQL 도구 4: 1~4인 분할 예매 비교
def sql_group_split_doc(
    db_path: Path,
    *,
    origins: list[str],
    dests: list[str],
    adults: int,
) -> list[dict]:
    """성인 2~4인 동시 검색 vs 1인 분할 예매 단가 차이를 DB 에서 직접 집계한다."""
    if adults < 2 or not dests or not db_path.exists():
        return []
    conn = sqlite3.connect(db_path)
    try:
        fcols = {r[1] for r in conn.execute("PRAGMA table_info(flight_searches)").fetchall()}
        if "adults" not in fcols:
            return []
        valid_routes = set(conn.execute("SELECT origin, dest FROM routes").fetchall())
        origs = origins if origins else ["ICN", "CJJ"]
        pairs = [(o, d) for o in origs for d in dests if (o, d) in valid_routes][:2]
        docs: list[dict] = []
        for origin, dest in pairs:
            lines = [
                f"[DB 인원별(1인 vs {adults}인) 분할 예매 계산] "
                f"{ORIGIN_KO.get(origin, origin)}({origin})→{AIRPORT_KO.get(dest, dest)}({dest}) · 직항"
            ]
            for src, src_ko in (("naver", "네이버"), ("skyscanner", "스카이스캐너")):
                rows = conn.execute(
                    """
                    SELECT a1.trip_type, a1.trip_days, a1.departure_date,
                           a1.lowest_price_per_adult_krw AS p1,
                           an.lowest_price_krw AS tot_n,
                           an.lowest_price_per_adult_krw AS pn
                    FROM flight_searches a1
                    JOIN flight_searches an
                      ON an.source = a1.source AND an.origin = a1.origin AND an.dest = a1.dest
                     AND an.direction = a1.direction AND an.trip_type = a1.trip_type
                     AND an.trip_days = a1.trip_days AND an.departure_date = a1.departure_date
                    WHERE a1.source=? AND a1.origin=? AND a1.dest=? AND a1.adults=1 AND an.adults=?
                      AND a1.status='ok' AND an.status='ok'
                    ORDER BY a1.departure_date, a1.trip_days
                    """,
                    (src, origin, dest, adults),
                ).fetchall()
                if not rows:
                    continue
                p1_avg = sum(r[3] for r in rows) / len(rows)
                pn_avg = sum(r[5] for r in rows) / len(rows)
                tot_avg = sum(r[4] for r in rows) / len(rows)
                split_tot = p1_avg * adults
                diff_tot = int(round(tot_avg - split_tot))
                diff_per = int(round(pn_avg - p1_avg))
                verdict = (
                    f"1인씩 분할 시 총 {won(abs(diff_tot))}({won(abs(diff_per))}/인) 절약 가능"
                    if diff_tot > 0
                    else f"{adults}인 동시 예매가 총 {won(abs(diff_tot))}({won(abs(diff_per))}/인) 더 저렴"
                )
                lines.append(
                    f"- {src_ko} ({len(rows)}개 동일 일정 비교): 1인 단가 평균 {won(p1_avg)} vs "
                    f"{adults}인 동시 총액 평균 {won(tot_avg)}(1인당 {won(pn_avg)}) → [계산기] {verdict}"
                )
            if len(lines) > 1:
                docs.append(
                    {
                        "id": f"sql_group_split:{origin}-{dest}:a{adults}",
                        "type": "group_price",
                        "origin": origin,
                        "dest": dest,
                        "kind": "ALL",
                        "score": 2.0,
                        "text": "\n".join(lines),
                    }
                )
        return docs
    finally:
        conn.close()


# ---------------------------------------------------------------- 5.5 실시간 baenggipyo Tool Call (15분 캐시 + 호출제한 + DB 시세 비교)
LIVE_FLIGHT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "live_search_flights",
        "description": "baenggipyo를 호출해 특정 날짜·노선·인원·시간대의 실시간 항공권 가격과 출국/귀국 시각을 즉시 조회합니다.",
        "parameters": {
            "type": "object",
            "properties": {
                "origin": {"type": "string", "enum": ["ICN", "CJJ"]},
                "dest": {"type": "string", "description": "일본 도착 공항 3자리 IATA 코드 (예: NGO, NRT, KIX, CTS)"},
                "dep_date": {"type": "string", "description": "출국일 YYYY-MM-DD"},
                "ret_date": {"type": "string", "description": "귀국일 YYYY-MM-DD (편도면 생략)"},
                "adults": {"type": "integer", "default": 1},
                "out_time_slot": {"type": "string", "enum": ["early", "morning", "afternoon", "evening"]},
                "in_time_slot": {"type": "string", "enum": ["early", "morning", "afternoon", "evening"]},
            },
            "required": ["origin", "dest", "dep_date"],
        },
    },
}

_LIVE_RATE_TIMESTAMPS: list[float] = []
_LIVE_TTL_SECONDS = 900  # 15분 TTL 캐시
_LIVE_MAX_PER_MIN = 5


def _baenggipyo_python() -> str:
    env_py = os.environ.get("BAENGGIPYO_PYTHON")
    if env_py and Path(env_py).exists():
        return env_py
    uv_py = Path("/root/.local/share/uv/tools/baenggipyo/bin/python")
    if uv_py.exists():
        return str(uv_py)
    return "python3"


def live_search_flights_tool(
    db_path: Path,
    *,
    origin: str,
    dest: str,
    dep_date: str,
    ret_date: str | None = None,
    adults: int = 1,
    out_time_slot: str | None = None,
    in_time_slot: str | None = None,
    limit: int = 40,
    timeout_s: int = 35,
) -> dict[str, Any] | None:
    """baenggipyo 실시간 검색 Tool (15분 캐시 + 분당 5회 제한 + 시간대 필터 + DB 월평균 비교)."""
    cache_path = db_path.parent / "live_cache.json"
    cache_key = f"{origin}|{dest}|{dep_date}|{ret_date or ''}|{adults}"
    now_ts = time.time()

    cache: dict[str, Any] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    payload: dict[str, Any] | None = None
    from_cache = False
    entry = cache.get(cache_key)
    if entry and (now_ts - entry.get("cached_ts", 0)) <= _LIVE_TTL_SECONDS and entry.get("payload", {}).get("ok"):
        payload = entry["payload"]
        from_cache = True
    else:
        # Rate limit: 최근 60초 내 5회 초과 시 실시간 호출 생략(DB 폴백)
        cutoff = now_ts - 60.0
        _LIVE_RATE_TIMESTAMPS[:] = [t for t in _LIVE_RATE_TIMESTAMPS if t >= cutoff]
        if len(_LIVE_RATE_TIMESTAMPS) >= _LIVE_MAX_PER_MIN:
            return None
        _LIVE_RATE_TIMESTAMPS.append(now_ts)

        # 1순위: 상주(Warm) 브라우저 워커 HTTP 호출 (Chromium 재기동 생략 -> ~4~6초)
        worker_url = os.environ.get("BAENGGIPYO_WORKER_URL", "http://127.0.0.1:8765")
        q_params: dict[str, Any] = {
            "origin": origin,
            "dest": dest,
            "dep": dep_date,
            "adults": adults,
            "limit": limit,
        }
        if ret_date:
            q_params["ret"] = ret_date
        try:
            url = f"{worker_url.rstrip('/')}/search?{urllib.parse.urlencode(q_params)}"
            with urllib.request.urlopen(url, timeout=min(timeout_s, 25)) as resp:
                cand = json.loads(resp.read().decode("utf-8"))
                if cand.get("ok"):
                    payload = cand
        except Exception:
            payload = None

        # 2순위 폴백: 워커 미실행 시 기존 서브프로세스 CLI 호출
        if payload is None:
            py_bin = _baenggipyo_python()
            cmd = [
                py_bin,
                "-m",
                "final2_flight_rag.live_flight_tool",
                "--db",
                str(db_path),
                "--origin",
                origin,
                "--dest",
                dest,
                "--dep",
                dep_date,
                "--adults",
                str(adults),
                "--limit",
                str(limit),
                "--source",
                "auto",
            ]
            if ret_date:
                cmd.extend(["--ret", ret_date])
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
                if proc.returncode != 0 or not proc.stdout.strip():
                    return None
                json_line = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
                cand = json.loads(json_line)
                if not cand.get("ok"):
                    return None
                payload = cand
            except Exception:
                return None

        cache[cache_key] = {"cached_ts": now_ts, "payload": payload}
        cache = {k: v for k, v in cache.items() if (now_ts - v.get("cached_ts", 0)) <= _LIVE_TTL_SECONDS * 2}
        try:
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    itins = payload.get("itineraries") or []
    src_ko = "스카이스캐너" if payload.get("source") == "skyscanner" else "네이버"
    fetched_at = payload.get("fetched_at", "")
    cache_tag = "15분 캐시" if from_cache else f"실시간 조회 {payload.get('seconds', '')}초"
    o_ko, d_ko = ORIGIN_KO.get(origin, origin), AIRPORT_KO.get(dest, dest)

    td = (date.fromisoformat(ret_date) - date.fromisoformat(dep_date)).days + 1 if ret_date else 0
    trip_s = f"{td-1}박{td}일 왕복" if ret_date else "편도(가는 편)"

    lines = [
        f"[실시간 baenggipyo Tool Call 결과] {o_ko}({origin})→{d_ko}({dest}) · "
        f"{dep_date}" + (f"~{ret_date} ({trip_s})" if ret_date else f" ({trip_s})") +
        f" · 성인 {adults}명 · 출처 {src_ko} ({fetched_at}, {cache_tag}, 조회 {len(itins)}편)"
    ]

    # 시간대 필터 적용
    filtered = itins
    cond_str = ""
    if out_time_slot or in_time_slot:
        cparts = []
        if out_time_slot:
            cparts.append(f"출국 {_TIME_SLOT_LABELS[out_time_slot]}")
        if in_time_slot:
            cparts.append(f"귀국 {_TIME_SLOT_LABELS[in_time_slot]}")
        cond_str = " · ".join(cparts)
        filtered = [
            x for x in itins
            if _match_time_slot(x.get("out_dep_at"), out_time_slot)
            and _match_time_slot(x.get("in_dep_at"), in_time_slot)
        ]

    best_price: int | None = None
    if cond_str:
        if filtered:
            lines.append(f"- [실시간 시간대 일치 ({cond_str}, 총 {len(filtered)}편)]")
            for x in filtered[:5]:
                ot = f"{x['out_dep_at'][11:16]}→{x['out_arr_at'][11:16]}" if (x.get("out_dep_at") and x.get("out_arr_at")) else "-"
                it = f"{x['in_dep_at'][11:16]}→{x['in_arr_at'][11:16]}" if (x.get("in_dep_at") and x.get("in_arr_at")) else "-"
                sell = f", 판매처 {x['cheapest_seller']}" if x.get("cheapest_seller") else ""
                lines.append(
                    f"  · {won(x['total_price_krw'])}{sell}: "
                    f"출국 {x.get('out_airlines') or ''} {x.get('out_flights') or ''} {ot}"
                    + (f" / 귀국 {x.get('in_airlines') or ''} {x.get('in_flights') or ''} {it}" if ret_date else "")
                )
            best_price = int(filtered[0]["total_price_krw"])
        else:
            lines.append(
                f"- [실시간 시간대 조회 ({cond_str})]: 실시간 상위 {len(itins)}편 중 해당 시간대 조합이 없습니다. "
                "실시간 전체 최저가 상위 3편:"
            )
            for x in itins[:3]:
                ot = f"{x['out_dep_at'][11:16]}→{x['out_arr_at'][11:16]}" if (x.get("out_dep_at") and x.get("out_arr_at")) else "-"
                it = f"{x['in_dep_at'][11:16]}→{x['in_arr_at'][11:16]}" if (x.get("in_dep_at") and x.get("in_arr_at")) else "-"
                lines.append(
                    f"  · {won(x['total_price_krw'])}: 출국 {x.get('out_airlines') or ''} {ot}"
                    + (f" / 귀국 {x.get('in_airlines') or ''} {it}" if ret_date else "")
                )
            if itins:
                best_price = int(itins[0]["total_price_krw"])
    else:
        for x in itins[:5]:
            ot = f"{x['out_dep_at'][11:16]}→{x['out_arr_at'][11:16]}" if (x.get("out_dep_at") and x.get("out_arr_at")) else "-"
            it = f"{x['in_dep_at'][11:16]}→{x['in_arr_at'][11:16]}" if (x.get("in_dep_at") and x.get("in_arr_at")) else "-"
            sell = f", 판매처 {x['cheapest_seller']}" if x.get("cheapest_seller") else ""
            lines.append(
                f"  · {won(x['total_price_krw'])}{sell}: 출국 {x.get('out_airlines') or ''} {x.get('out_flights') or ''} {ot}"
                + (f" / 귀국 {x.get('in_airlines') or ''} {x.get('in_flights') or ''} {it}" if ret_date else "")
            )
        if itins:
            best_price = int(itins[0]["total_price_krw"])

    # DB 시세(해당 월 평균)와 자동 비교
    if best_price is not None and db_path.exists():
        conn = sqlite3.connect(db_path)
        try:
            ym = dep_date[:7]
            tt = "RT" if ret_date else "OW"
            row = conn.execute(
                "SELECT CAST(ROUND(AVG(min_price)) AS INTEGER), MIN(min_price), MAX(observed_date) "
                "FROM calendar_prices WHERE source='naver' AND origin=? AND dest=? AND direction='out' "
                "AND trip_type=? AND trip_days=? AND substr(departure_date,1,7)=? "
                "AND observed_date=(SELECT MAX(observed_date) FROM calendar_prices WHERE source='naver')",
                (origin, dest, tt, td if ret_date else 0, ym),
            ).fetchone()
            if row and row[0]:
                db_avg, db_min, db_obs = int(row[0]) * adults, int(row[1]) * adults, row[2]
                diff = best_price - db_avg
                rel = f"{won(abs(diff))} 저렴" if diff < 0 else f"{won(diff)} 높음"
                lines.append(
                    f"- [DB 시세 대비 ({ym}, 수집 {db_obs})]: 해당 월 평균 {won(db_avg)}(월최저 {won(db_min)}) 대비 "
                    f"실시간 최저가는 {rel} ({_pct(diff, db_avg)})"
                )
        finally:
            conn.close()

    return {
        "id": f"live_tool:{origin}-{dest}:{dep_date}:{ret_date or 'OW'}",
        "type": "live_tool",
        "origin": origin,
        "dest": dest,
        "kind": f"RT{td}" if ret_date else "OW_out",
        "score": 2.5,
        "text": "\n".join(lines),
        "raw_count": len(itins),
        "matched_count": len(filtered),
    }


# ---------------------------------------------------------------- 6. 통합 라우터 (RAG 파이프라인 호출용)
def run_flight_tools(db_path: Path, q: Any, *, allow_live: bool = True) -> list[dict]:
    """파싱된 Query 에 맞춰 필요한 SQL 도구 + Python 계산기 동적 문서를 생성한다."""
    if not db_path.exists():
        return []
    params = extract_tool_params(q.text)
    docs: list[dict] = []

    # A) 명시적 수식 계산 요청
    if params["math_expr"]:
        try:
            val = safe_eval_math(params["math_expr"])
            val_s = f"{int(round(val)):,}" if abs(val - round(val)) < 1e-6 else f"{val:,.2f}"
            docs.append(
                {
                    "id": "tool_calc:expr",
                    "type": "tool_calc",
                    "origin": None,
                    "dest": None,
                    "kind": "ALL",
                    "score": 2.3,
                    "text": f"[계산기 결과]\n- {params['math_expr']} = {val_s}",
                }
            )
        except Exception:
            pass

    # B) 특정 날짜/구간 정밀 견적 (+ 인원/할인/추가비용/플랫폼 차액 사전 계산)
    if q.dep_date and q.dests:
        db_date_docs = sql_exact_date_quote(
            db_path,
            origins=q.origins,
            dests=q.dests,
            kinds=q.kinds,
            dep_date=q.dep_date,
            ret_date=q.ret_date,
            trip_days=q.trip_days,
            adults=q.adults,
            params=params,
        )
        # B-2) 실시간 Tool Call 자동 트리거:
        #   ① 질문에 '실시간/지금/현재' 명시 OR
        #   ② 출국/귀국 시간대 필터 요청인데 DB 상위 10건에 일치 항목이 없을 때
        need_live = allow_live and (
            params.get("want_live")
            or (
                (params.get("out_time_slot") or params.get("in_time_slot"))
                and any("해당 시간대 조합이 없습니다" in d["text"] for d in db_date_docs)
            )
        )
        if need_live:
            orig = q.origins[0] if q.origins else "ICN"
            dst = q.dests[0]
            live_doc = live_search_flights_tool(
                db_path,
                origin=orig,
                dest=dst,
                dep_date=q.dep_date,
                ret_date=q.ret_date,
                adults=q.adults or 1,
                out_time_slot=params.get("out_time_slot"),
                in_time_slot=params.get("in_time_slot"),
                limit=40,
            )
            if live_doc:
                docs.append(live_doc)
        docs.extend(db_date_docs)

    # C) 전 노선 예산·소도시·최저가 추천 (목적지가 특정되지 않았고 추천/예산/소도시 의도가 있을 때)
    if not q.dests and (params["recommend"] or params["budget_krw"] or params["small_city_only"]):
        if len(q.kinds) == 1 and q.kinds[0].startswith("OW_"):
            direction, ttype, tdays = q.kinds[0][3:], "OW", 0
            ktag = q.kinds[0]
        elif len(q.kinds) == 1 and q.kinds[0].startswith("RT") and q.kinds[0][2:].isdigit():
            direction, ttype, tdays = "out", "RT", int(q.kinds[0][2:])
            ktag = q.kinds[0]
        else:
            direction, ttype, tdays = "out", "RT", 4
            ktag = "RT4"
        ym = params["months"][0] if params["months"] else None
        rec = sql_budget_recommend(
            db_path,
            origins=q.origins or None,
            ym=ym,
            trip_type=ttype,
            trip_days=tdays,
            direction=direction,
            max_price_krw=params["budget_krw"],
            small_city_only=params["small_city_only"],
            top_n=8,
        )
        if rec["text"]:
            docs.append(
                {
                    "id": f"sql_recommend:{ym or 'all'}:{ktag}",
                    "type": "tool_calc",
                    "origin": ",".join(q.origins) if q.origins else "ICN,CJJ",
                    "dest": None,
                    "kind": ktag,
                    "score": 2.2,
                    "text": rec["text"],
                }
            )

    # D) 2개 이상 월간 비교 (예: "1월이랑 3월 평균 차이")
    if q.dests and len(params["months"]) >= 2:
        docs.extend(
            sql_month_compare_doc(
                db_path,
                origins=q.origins,
                dests=q.dests,
                kinds=q.kinds,
                months=params["months"],
                params=params,
            )
        )

    # E) 2~4인 분할 예매 비교 (특정 노선 + 2~4인)
    if q.dests and q.adults and q.adults >= 2:
        docs.extend(
            sql_group_split_doc(
                db_path,
                origins=q.origins,
                dests=q.dests,
                adults=q.adults,
            )
        )

    return docs[:2]


# ---------------------------------------------------------------- 7. 사후 산술 검증기
def verify_arithmetic(answer: str, hits: list[dict]) -> list[str]:
    """답변 내 뺄셈 비교('A원 ... B원 ... C원 차이/저렴/비쌈')의 산술 정합성을 사후 검증한다."""
    warnings: list[str] = []
    # 문장/절 단위로 3개의 금액(A, B, C)이 등장하고 C 뒤에 차이/저렴/비쌈이 오는 패턴 검사
    pat = re.compile(
        r"(\d{1,3}(?:,\d{3})+)\s*원[^.\n]{0,40}?(\d{1,3}(?:,\d{3})+)\s*원[^.\n]{0,40}?"
        r"(\d{1,3}(?:,\d{3})+)\s*원\s*(?:더\s*)?(?:저렴|싸|쌉|비싸|비쌉|차이)"
    )
    ctx_text = "\n".join(h["text"] for h in hits)
    ctx_nums = {int(x.replace(",", "")) for x in re.findall(r"\d{1,3}(?:,\d{3})+", ctx_text)}

    for m in pat.finditer(answer):
        a = int(m.group(1).replace(",", ""))
        b = int(m.group(2).replace(",", ""))
        c = int(m.group(3).replace(",", ""))
        expected = abs(a - b)
        # c가 컨텍스트에 이미 명시된 숫자가 아니고 |a-b|와 2원 이상 다르면 산술 오차 경고
        if c not in ctx_nums and abs(c - expected) >= 2 and expected > 0:
            warnings.append(f"산술 오차 의심: |{a:,} - {b:,}| = {expected:,}원 (답변 표기: {c:,}원)")
    return warnings
