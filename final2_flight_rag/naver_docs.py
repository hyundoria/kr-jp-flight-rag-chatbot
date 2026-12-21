"""네이버 가격 달력 데이터(naver.db) → 통계 → RAG 문서.

숫자는 모두 여기서 계산하고, LLM 은 문서에 적힌 숫자를 읽어서 설명만 한다.

문서 종류 (doc["type"])
- method        : 수집 방법·한계
- routes        : 출발지별 직항 노선 목록
- overview      : 노선 × 종류. 출발 월별 최저·평균, 가장 싼 출발일, 요일 효과
- windows_week  : 노선 × 종류. 출발일 기준 1주 단위 평균
- windows_long  : 노선 × 종류. 출발일 기준 2주·1달 단위 평균
- trend         : 노선 × 종류. 같은 출발일 가격이 수집일에 따라 어떻게 변했나 (수집 2일차부터)
- lead          : 노선 × 종류. 출발 n일 전 구간별 평균 (예매 시점, 수집이 쌓여야 의미 있음)
- compare       : 목적지 × 종류. 인천 vs 청주 같은 출발일 가격 비교
- triplen       : 노선. 왕복 여행 일수별 비교, 왕복 vs 편도 2장

`facts` 는 평가 질문의 정답을 만들 때 쓰는 구조화된 값이다 (문서 숫자와 같은 계산).

    python -m final2_flight_rag.naver_docs --db data/naver/naver.db --out outputs/final2_naver
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ORIGIN_KO = {"ICN": "인천", "CJJ": "청주"}
AIRPORT_KO = {
    "NRT": "도쿄 나리타", "HND": "도쿄 하네다", "KIX": "오사카 간사이", "UKB": "고베", "NGO": "나고야 주부",
    "CTS": "삿포로 신치토세", "FUK": "후쿠오카", "OKA": "오키나와 나하", "HKD": "하코다테", "AOJ": "아오모리",
    "SDJ": "센다이", "KIJ": "니가타", "KMQ": "고마쓰", "FSZ": "시즈오카", "HIJ": "히로시마", "OKJ": "오카야마",
    "YGJ": "요나고", "TAK": "다카마쓰", "TKS": "도쿠시마", "MYJ": "마쓰야마", "KKJ": "기타큐슈", "HSG": "사가",
    "NGS": "나가사키", "KMJ": "구마모토", "OIT": "오이타", "KMI": "미야자키", "KOJ": "가고시마", "ISG": "이시가키",
    "SHI": "미야코지마", "IBR": "이바라키", "OBO": "오비히로",
}
AIRLINE_KO = {
    "KE": "대한항공", "OZ": "아시아나", "7C": "제주항공", "LJ": "진에어", "TW": "티웨이", "BX": "에어부산",
    "ZE": "이스타항공", "RS": "에어서울", "RF": "에어로케이", "YP": "에어프레미아", "ZG": "집에어", "MM": "피치항공",
    "JL": "일본항공", "NH": "전일본공수", "GK": "제트스타재팬", "BC": "스카이마크", "IJ": "스프링재팬",
}
WEEKDAY_KO = ["월", "화", "수", "목", "금", "토", "일"]
LEAD_BUCKETS = [(1, 7), (8, 14), (15, 30), (31, 60), (61, 90), (91, 180), (181, 400)]


def kind_of(direction: str, trip_type: str, trip_days: int) -> str:
    if trip_type == "OW":
        return "편도(가는 편)" if direction == "out" else "편도(오는 편)"
    return f"왕복 {trip_days - 1}박{trip_days}일"


def kind_key(direction: str, trip_type: str, trip_days: int) -> str:
    return f"OW_{direction}" if trip_type == "OW" else f"RT{trip_days}"


def route_label(origin: str, dest: str, direction: str = "out") -> str:
    a, b = f"{ORIGIN_KO[origin]}({origin})", f"{AIRPORT_KO.get(dest, dest)}({dest})"
    return f"{a}→{b}" if direction == "out" else f"{b}→{a}"


def won(x) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{int(round(x)):,}원"


def _has_batchim(word: str) -> tuple[bool, bool]:
    """한국어 끝 글자의 받침 여부와 ㄹ 받침 여부를 반환한다. (has_batchim, is_rieul)"""
    s = re.sub(r"[\s)\]}'\".,!?~]+$", "", str(word))
    if not s:
        return False, False
    ch = s[-1]
    if "가" <= ch <= "힣":
        jong = (ord(ch) - 0xAC00) % 28
        return jong != 0, jong == 8
    if ch.isdigit():
        # 0(영),1(일),3(삼),6(육),7(칠),8(팔) 받침 있음; 1,7,8은 ㄹ 받침
        return ch in "013678", ch in "178"
    return False, False


def josa(word: str, pair: str) -> str:
    """받침에 맞는 한국어 조사를 붙여 반환한다. pair: '이가'|'은는'|'을를'|'와과'|'으로로'."""
    has_b, is_r = _has_batchim(word)
    if pair in ("으로로", "으로/로", "로"):
        return f"{word}{'로' if (not has_b or is_r) else '으로'}"
    mapping = {
        "이가": ("이", "가"),
        "은는": ("은", "는"),
        "을를": ("을", "를"),
        "와과": ("과", "와"),
    }
    a, b = mapping[pair]
    return f"{word}{a if has_b else b}"


def airlines_ko(codes: str) -> str:
    return ",".join(AIRLINE_KO.get(c, c) for c in str(codes).split(",") if c)


def md(d: pd.Timestamp) -> str:
    return f"{d.month}월 {d.day}일({WEEKDAY_KO[d.weekday()]})"


# ---------------------------------------------------------------- 데이터
def load(db: Path) -> pd.DataFrame:
    conn = sqlite3.connect(db)
    df = pd.read_sql("SELECT * FROM calendar_prices", conn, parse_dates=["observed_date", "departure_date",
                                                                          "return_date"])
    conn.close()
    df["kind"] = [kind_key(a, b, c) for a, b, c in zip(df.direction, df.trip_type, df.trip_days)]
    df["kind_ko"] = [kind_of(a, b, c) for a, b, c in zip(df.direction, df.trip_type, df.trip_days)]
    df["lead"] = (df.departure_date - df.observed_date).dt.days
    return df


# ---------------------------------------------------------------- 문서 생성
def doc(doc_id, dtype, text, **meta):
    return {"id": doc_id, "type": dtype, "text": text, **meta}


def overview_doc(g: pd.DataFrame, origin, dest, kind, kind_ko, obs, facts) -> dict:
    direction = g.direction.iloc[0]
    g = g.sort_values("departure_date")
    best = g.loc[g.min_price.idxmin()]
    lines = [f"[노선 개요] {route_label(origin, dest, direction)} · {kind_ko} · 직항 · 성인 1명 · 수집일 {obs:%Y-%m-%d}",
             f"출발일 범위: {g.departure_date.min():%Y-%m-%d} ~ {g.departure_date.max():%Y-%m-%d} "
             f"(가격이 있는 출발일 {len(g)}일)",
             f"전체 최저가: {won(best.min_price)} (출발 {best.departure_date:%Y-%m-%d}"
             + (f", 귀국 {best.return_date:%Y-%m-%d}" if pd.notna(best.return_date) else "")
             + f", {airlines_ko(best.airlines)}), 평균 {won(g.min_price.mean())}, 중앙값 {won(g.min_price.median())}",
             "출발 월별 (최저가 / 평균 / 가격 있는 날 수):"]
    months = {}
    for m, gm in g.groupby(g.departure_date.dt.to_period("M")):
        b = gm.loc[gm.min_price.idxmin()]
        lines.append(f"- {m.year}년 {m.month}월: 최저 {won(b.min_price)} ({md(b.departure_date)} 출발, "
                     f"{airlines_ko(b.airlines)}) / 평균 {won(gm.min_price.mean())} / {len(gm)}일")
        months[str(m)] = {"min": int(b.min_price), "min_date": f"{b.departure_date:%Y-%m-%d}",
                          "mean": float(gm.min_price.mean()), "n": len(gm)}
    cheap = g.nsmallest(5, "min_price")
    lines.append("가장 싼 출발일 5개: " + ", ".join(
        f"{d:%Y-%m-%d}({WEEKDAY_KO[d.weekday()]}) {won(p)}" for d, p in zip(cheap.departure_date, cheap.min_price)))
    wd = g.groupby(g.departure_date.dt.dayofweek).min_price.mean()
    lines.append("출발 요일별 평균: " + ", ".join(f"{WEEKDAY_KO[i]} {won(v)}" for i, v in wd.items()))
    if len(wd) >= 2:
        w_min_i, w_max_i = int(wd.idxmin()), int(wd.idxmax())
        lines.append(
            f"요일별 최저·최고 평균: {WEEKDAY_KO[w_min_i]}요일 최저({won(wd.loc[w_min_i])}), "
            f"{WEEKDAY_KO[w_max_i]}요일 최고({won(wd.loc[w_max_i])})"
        )
    al = g.airlines.str.split(",").explode().value_counts()
    lines.append("최저가를 낸 항공사 (출발일 수): " + ", ".join(f"{AIRLINE_KO.get(a, a)} {n}일" for a, n in al.items()))
    facts.append({"type": "overview", "origin": origin, "dest": dest, "kind": kind, "kind_ko": kind_ko,
                  "direction": direction, "min": int(best.min_price), "min_date": f"{best.departure_date:%Y-%m-%d}",
                  "mean": float(g.min_price.mean()), "months": months,
                  "cheapest_weekday": WEEKDAY_KO[int(wd.idxmin())], "first": f"{g.departure_date.min():%Y-%m-%d}",
                  "last": f"{g.departure_date.max():%Y-%m-%d}"})
    return doc(f"overview:{origin}-{dest}:{kind}", "overview", "\n".join(lines),
               origin=origin, dest=dest, kind=kind)


def windows_docs(g: pd.DataFrame, origin, dest, kind, kind_ko, obs, facts) -> list[dict]:
    """출발일 기준 1주 단위 문서 1개 + 2주·1달 단위 문서 1개."""
    direction = g.direction.iloc[0]
    s = g.set_index("departure_date").min_price.sort_index()
    head = f"{route_label(origin, dest, direction)} · {kind_ko} · 직항 · 수집일 {obs:%Y-%m-%d}"
    out, parts = {}, {"week": [], "long": []}
    for name, rule, part in [("1주", "W-MON", "week"), ("2주", "2W-MON", "long"), ("1달", "MS", "long")]:
        r = s.resample(rule, label="left", closed="left").agg(["mean", "min", "max", "count"])
        r = r[r["count"] > 0]
        out[name] = {f"{i:%Y-%m-%d}": float(v) for i, v in r["mean"].items()}
        parts[part].append(f"{name} 단위:")
        for i, row in r.iterrows():
            if name == "1달":  # 월 단위는 "2027년 6월" 로 적어야 모델이 질문의 '6월'과 잘 연결한다 (평가에서 확인)
                label = f"{i.year}년 {i.month}월 출발"
            else:
                end = i + pd.Timedelta(days=6 if name == "1주" else 13)
                label = f"{i:%Y-%m-%d}({WEEKDAY_KO[i.weekday()]})~{end:%m-%d} 출발"
            parts[part].append(f"- {label}: 평균 {won(row['mean'])} (최저 {won(row['min'])}, "
                               f"최고 {won(row['max'])}, {int(row['count'])}일)")
    facts.append({"type": "windows", "origin": origin, "dest": dest, "kind": kind, "kind_ko": kind_ko,
                  "direction": direction, **{f"w_{k}": v for k, v in out.items()}})
    return [doc(f"windows_week:{origin}-{dest}:{kind}", "windows_week",
                f"[1주 단위 평균] {head}\n출발일을 1주(월요일 시작)로 묶은 평균 가격입니다. (가격 있는 날 수)\n"
                + "\n".join(parts["week"]), origin=origin, dest=dest, kind=kind),
            doc(f"windows_long:{origin}-{dest}:{kind}", "windows_long",
                f"[2주·1달 단위 평균] {head}\n출발일을 2주(월요일 시작)·1달로 묶은 평균 가격입니다. (가격 있는 날 수)\n"
                + "\n".join(parts["long"]), origin=origin, dest=dest, kind=kind)]


def trend_doc(g: pd.DataFrame, origin, dest, kind, kind_ko, facts) -> dict:
    direction = g.direction.iloc[0]
    days = sorted(g.observed_date.unique())
    head = f"[가격 추이] {route_label(origin, dest, direction)} · {kind_ko} · 직항"
    if len(days) < 2:
        text = (f"{head}\n수집 {len(days)}일차라 같은 출발일의 가격 변화를 아직 계산할 수 없습니다. "
                f"최소 2일, 의미 있게 보려면 1~2주 이상 수집이 필요합니다.")
        return doc(f"trend:{origin}-{dest}:{kind}", "trend", text, origin=origin, dest=dest, kind=kind)
    last = pd.Timestamp(days[-1])
    lines = [head, f"수집 기간 {pd.Timestamp(days[0]):%Y-%m-%d} ~ {last:%Y-%m-%d} ({len(days)}일)"]
    p = g.pivot_table(index="departure_date", columns="observed_date", values="min_price")
    trend = {}
    for w in (7, 14, 30):
        base = last - pd.Timedelta(days=w)
        cols = [c for c in p.columns if c <= base]
        if not cols:
            continue
        b = cols[-1]
        both = p[[b, last]].dropna()
        both = both[both.index > last]
        if both.empty:
            continue
        ch = both[last] - both[b]
        trend[w] = float(ch.mean())
        lines.append(f"- 최근 {w}일 ({pd.Timestamp(b):%m-%d} 대비): 같은 출발일 평균 {'+' if ch.mean() >= 0 else ''}"
                     f"{won(ch.mean())} ({(ch > 0).mean():.0%} 출발일 상승, {(ch < 0).mean():.0%} 하락, "
                     f"{len(both)}개 출발일 비교)")
    facts.append({"type": "trend", "origin": origin, "dest": dest, "kind": kind, "trend": trend})
    return doc(f"trend:{origin}-{dest}:{kind}", "trend", "\n".join(lines), origin=origin, dest=dest, kind=kind)


def lead_doc(g: pd.DataFrame, origin, dest, kind, kind_ko, facts) -> dict:
    direction = g.direction.iloc[0]
    n_obs = g.observed_date.nunique()
    lines = [f"[예매 시점] {route_label(origin, dest, direction)} · {kind_ko} · 직항",
             "출발까지 남은 날(리드타임) 구간별 평균 가격입니다."]
    rows = []
    for lo, hi in LEAD_BUCKETS:
        b = g[(g.lead >= lo) & (g.lead <= hi)]
        if len(b):
            rows.append((lo, hi, float(b.min_price.mean()), len(b), b.departure_date.nunique()))
            lines.append(f"- 출발 {lo}~{hi}일 전: 평균 {won(b.min_price.mean())} ({len(b)}건, 출발일 {b.departure_date.nunique()}개)")
    if n_obs < 14:
        lines.append(f"주의: 수집 {n_obs}일차입니다. 지금 값은 '서로 다른 출발일'을 섞은 것이라 계절 효과가 섞여 있고, "
                     "같은 항공편이 출발 전 언제 가장 싼지는 2주 이상 수집한 뒤에 판단할 수 있습니다.")
    else:
        # 같은 출발일을 여러 번 관찰한 경우: 출발일마다 가장 쌌던 리드타임
        multi = g.groupby("departure_date").filter(lambda x: x.observed_date.nunique() >= 7)
        if len(multi):
            best_lead = multi.loc[multi.groupby("departure_date").min_price.idxmin(), "lead"]
            lines.append(f"같은 출발일을 7번 이상 관찰한 {multi.departure_date.nunique()}개 출발일 기준, "
                         f"가장 쌌던 시점의 중앙값은 출발 {int(best_lead.median())}일 전입니다.")
    facts.append({"type": "lead", "origin": origin, "dest": dest, "kind": kind, "n_obs": n_obs, "buckets": rows})
    return doc(f"lead:{origin}-{dest}:{kind}", "lead", "\n".join(lines), origin=origin, dest=dest, kind=kind)


def compare_doc(snap: pd.DataFrame, dest, kind, kind_ko, obs, facts) -> dict | None:
    a = snap[(snap.origin == "ICN") & (snap.dest == dest) & (snap.kind == kind)].set_index("departure_date").min_price
    b = snap[(snap.origin == "CJJ") & (snap.dest == dest) & (snap.kind == kind)].set_index("departure_date").min_price
    both = pd.concat([a.rename("ICN"), b.rename("CJJ")], axis=1).dropna()
    if both.empty:
        return None
    direction = "in" if kind == "OW_in" else "out"
    diff = both.CJJ - both.ICN
    cheaper = "청주" if diff.mean() < 0 else "인천"
    lines = [f"[출발지 비교] 인천(ICN) vs 청주(CJJ) — {AIRPORT_KO.get(dest, dest)}({dest}) · {kind_ko} · 직항 · 수집일 {obs:%Y-%m-%d}",
             f"두 공항 모두 가격이 있는 출발일 {len(both)}일 기준 "
             + ("(일본 → 한국 방향, 도착 공항 비교)" if direction == "in" else ""),
             f"평균: 인천 {won(both.ICN.mean())}, 청주 {won(both.CJJ.mean())} → 평균적으로 {josa(cheaper, '이가')} "
             f"{won(abs(diff.mean()))} 더 쌈",
             f"청주가 더 싼 날 {(diff < 0).sum()}일, 인천이 더 싼 날 {(diff > 0).sum()}일, 같은 날 {(diff == 0).sum()}일",
             f"최저가: 인천 {won(a.min())} ({a.idxmin():%Y-%m-%d}), 청주 {won(b.min())} ({b.idxmin():%Y-%m-%d})",
             "출발 월별 평균 (인천 / 청주 / 차이=청주-인천):"]
    months = {}
    for m, gm in both.groupby(both.index.to_period("M")):
        d = (gm.CJJ - gm.ICN).mean()
        lines.append(f"- {m.year}년 {m.month}월: {won(gm.ICN.mean())} / {won(gm.CJJ.mean())} / "
                     f"{'+' if d >= 0 else '-'}{won(abs(d))} ({len(gm)}일)")
        months[str(m)] = {"icn": float(gm.ICN.mean()), "cjj": float(gm.CJJ.mean()), "n": len(gm)}
    facts.append({"type": "compare", "dest": dest, "kind": kind, "kind_ko": kind_ko, "cheaper": cheaper,
                  "diff": float(abs(diff.mean())), "icn_mean": float(both.ICN.mean()),
                  "cjj_mean": float(both.CJJ.mean()), "n": len(both), "months": months})
    return doc(f"compare:{dest}:{kind}", "compare", "\n".join(lines), origin="ICN,CJJ", dest=dest, kind=kind)


def triplen_doc(snap: pd.DataFrame, origin, dest, obs, facts) -> dict | None:
    r = snap[(snap.origin == origin) & (snap.dest == dest)]
    rt = r[r.trip_type == "RT"]
    if rt.empty:
        return None
    lines = [f"[여행 기간 비교] {route_label(origin, dest)} 왕복 · 직항 · 수집일 {obs:%Y-%m-%d}",
             "여행 일수별 왕복 최저가 평균 (1일당 가격, 가격 있는 출발일 수):"]
    per = {}
    for d, gd in rt.groupby("trip_days"):
        per[int(d)] = float(gd.min_price.mean())
        lines.append(f"- {d - 1}박{d}일: 평균 {won(gd.min_price.mean())} (1일당 {won(gd.min_price.mean() / d)}, "
                     f"최저 {won(gd.min_price.min())}, {len(gd)}일)")
    out = r[r.kind == "OW_out"].set_index("departure_date").min_price
    inn = r[r.kind == "OW_in"].set_index("departure_date").min_price
    ow_cmp = {}
    if len(out) and len(inn):
        lines.append("왕복 vs 편도 2장(가는 편 + 같은 귀국일의 오는 편) 같은 일정 비교:")
        for d, gd in rt.groupby("trip_days"):
            gd = gd.set_index("departure_date")
            ret = gd.index + pd.Timedelta(days=int(d) - 1)
            two = out.reindex(gd.index).values + inn.reindex(ret).values
            m = ~np.isnan(two)
            if m.sum() == 0:
                continue
            delta = float((gd.min_price.values[m] - two[m]).mean())
            ow_cmp[int(d)] = delta
            lines.append(f"- {d - 1}박{d}일: 왕복이 편도 2장보다 평균 {won(abs(delta))} "
                         f"{'비쌈' if delta > 0 else '쌈'} ({int(m.sum())}개 일정 비교)")
    facts.append({"type": "triplen", "origin": origin, "dest": dest, "per": per, "ow_cmp": ow_cmp})
    return doc(f"triplen:{origin}-{dest}", "triplen", "\n".join(lines), origin=origin, dest=dest, kind="RT")


def static_docs(snap: pd.DataFrame, obs: pd.Timestamp, n_obs: int) -> list[dict]:
    method = (
        "[수집 방법] 데이터는 네이버 항공권의 출발일별 최저가 달력을 매일 09:00(KST)에 수집한 것입니다. "
        "인천(ICN)·청주(CJJ)에서 일본으로 가는 직항 노선만 대상으로 하며, 노선마다 편도(한국→일본), "
        "편도(일본→한국), 왕복 2박3일~6박7일 5종을 수집합니다. 가격은 성인 1명, 일반석, 원화이며, "
        "실시간 예매 가격이 아니라 네이버가 최근 검색에서 모은 출발일별 최저가입니다. 그래서 검색이 없던 "
        f"날짜는 비어 있을 수 있습니다. 현재 수집 {n_obs}일차 (마지막 수집일 {obs:%Y-%m-%d})입니다. "
        "예매 시점(출발 며칠 전이 싼지) 분석은 같은 출발일을 여러 날 관찰해야 하므로 수집이 쌓일수록 정확해집니다.")
    docs = [doc("method", "method", method)]
    for o in ORIGIN_KO:
        ds = sorted(snap[snap.origin == o].dest.unique())
        docs.append(doc(f"routes:{o}", "routes",
                        f"[노선 목록] {ORIGIN_KO[o]}({o}) 출발 일본 직항 노선 {len(ds)}개: "
                        + ", ".join(f"{AIRPORT_KO.get(d, d)}({d})" for d in ds)
                        + ". 이 목록에 없는 노선은 직항이 없거나 수집하지 않았습니다.", origin=o))
    return docs


def build(df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    obs = df.observed_date.max()
    snap = df[df.observed_date == obs]
    docs, facts = static_docs(snap, obs, df.observed_date.nunique()), []
    for (o, d, k), g in snap.groupby(["origin", "dest", "kind"]):
        kk = g.kind_ko.iloc[0]
        docs.append(overview_doc(g, o, d, k, kk, obs, facts))
        docs.extend(windows_docs(g, o, d, k, kk, obs, facts))
        full = df[(df.origin == o) & (df.dest == d) & (df.kind == k)]
        docs.append(trend_doc(full, o, d, k, kk, facts))
        docs.append(lead_doc(full, o, d, k, kk, facts))
    for (d, k), g in snap.groupby(["dest", "kind"]):
        if g.origin.nunique() == 2:
            x = compare_doc(snap, d, k, g.kind_ko.iloc[0], obs, facts)
            if x:
                docs.append(x)
    for o, d in snap[["origin", "dest"]].drop_duplicates().itertuples(index=False):
        x = triplen_doc(snap, o, d, obs, facts)
        if x:
            docs.append(x)
    return docs, facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("data/naver/naver.db"))
    ap.add_argument("--out", type=Path, default=Path("outputs/final2_naver"))
    a = ap.parse_args()
    df = load(a.db)
    docs, facts = build(df)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "docs.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    json.dump(facts, open(a.out / "facts.json", "w"), ensure_ascii=False, indent=1, default=str)
    by = pd.Series([d["type"] for d in docs]).value_counts().to_dict()
    print(f"문서 {len(docs)}개 {by}, facts {len(facts)}개 → {a.out}")


if __name__ == "__main__":
    main()
