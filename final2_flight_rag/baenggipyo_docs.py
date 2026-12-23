"""baenggipyo 통합 DB(baenggipyo.db) → 통계·비교·60일 추이 분석 → RAG 문서 + 평가용 facts 생성.

기존 naver_docs.py 대비 확장된 데이터 범위:
1. 1년치 가격 달력 (calendar_prices): 네이버 편도 2종 + 왕복 2박3일~8박9일(RT3~RT9) + 스카이스캐너 편도 2종
2. 지난 60일 가격 변동 이력 (price_history_points): 실제 과거 60일 일별 최저가 기반 추이(trend) & 리드타임(lead)
3. 네이버 vs 스카이스캐너 비교 (source_compare): 실시간 검색(v_flight_search_compare) + 편도 달력(v_calendar_ow_compare)
4. 실시간 직항 항공편 요약 (live_flights): 주요 노선·출발일별 실제 예매 가능 항공편·항공사·판매처·카드할인가

사용 예:
    python -m final2_flight_rag.baenggipyo_docs --db data/baenggipyo/baenggipyo.db --out outputs/final2_baenggipyo
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from final2_flight_rag.naver_docs import (
    AIRLINE_KO,
    AIRPORT_KO,
    LEAD_BUCKETS,
    ORIGIN_KO,
    WEEKDAY_KO,
    airlines_ko,
    doc,
    josa,
    kind_key,
    kind_of,
    md,
    route_label,
    won,
)


def load_tables(db: Path) -> dict[str, pd.DataFrame]:
    conn = sqlite3.connect(db)
    cal = pd.read_sql(
        "SELECT * FROM calendar_prices",
        conn,
        parse_dates=["observed_date", "departure_date", "return_date"],
    )
    hist = pd.read_sql(
        "SELECT * FROM price_history_points",
        conn,
        parse_dates=["departure_date", "return_date", "observed_date", "fetched_date"],
    )
    searches = pd.read_sql(
        "SELECT * FROM flight_searches WHERE status='ok'",
        conn,
        parse_dates=["observed_date", "departure_date", "return_date"],
    )
    itins = pd.read_sql(
        """
        SELECT fs.observed_date, fs.source, fs.origin, fs.dest, fs.direction, fs.trip_type,
               fs.trip_days, fs.departure_date, fs.return_date, fs.adults,
               fi.rank, fi.total_price_krw, fi.price_per_adult_krw, fi.card_price_krw, fi.card_name,
               fi.cheapest_seller, fi.out_dep_at, fi.out_arr_at, fi.out_airlines, fi.out_flights,
               fi.in_dep_at, fi.in_arr_at, fi.in_airlines, fi.in_flights
        FROM flight_itineraries fi
        JOIN flight_searches fs ON fs.id = fi.search_id
        WHERE fs.status = 'ok' AND (
            fi.rank <= 3
            OR (substr(fi.out_dep_at, 12, 5) < '12:00' AND substr(fi.in_dep_at, 12, 5) >= '18:00')
        )
        """,
        conn,
    )
    routes = pd.read_sql("SELECT * FROM routes ORDER BY origin, dest", conn)
    conn.close()

    if len(searches) and "adults" not in searches.columns:
        searches["adults"] = 1
    if len(searches) and "lowest_price_per_adult_krw" not in searches.columns:
        searches["lowest_price_per_adult_krw"] = searches["lowest_price_krw"]

    for df in (cal, hist, searches):
        if len(df):
            df["kind"] = [kind_key(a, b, c) for a, b, c in zip(df.direction, df.trip_type, df.trip_days)]
            df["kind_ko"] = [kind_of(a, b, c) for a, b, c in zip(df.direction, df.trip_type, df.trip_days)]
    if len(cal):
        cal["lead"] = (cal.departure_date - cal.observed_date).dt.days
    return {"cal": cal, "hist": hist, "searches": searches, "itins": itins, "routes": routes}


# ---------------------------------------------------------------- 1. 달력 기반 문서 (네이버 9종: OW 2 + RT3~RT9)
def overview_doc(g: pd.DataFrame, origin, dest, kind, kind_ko, obs, facts) -> dict:
    direction = g.direction.iloc[0]
    g = g.sort_values("departure_date")
    best = g.loc[g.min_price.idxmin()]
    lines = [
        f"[노선 개요] {route_label(origin, dest, direction)} · {kind_ko} · 직항 · 성인 1명 · 네이버 달력 · 수집일 {obs:%Y-%m-%d}",
        f"출발일 범위: {g.departure_date.min():%Y-%m-%d} ~ {g.departure_date.max():%Y-%m-%d} (가격 있는 출발일 {len(g)}일)",
        f"전체 최저가: {won(best.min_price)} (출발 {best.departure_date:%Y-%m-%d}"
        + (f", 귀국 {best.return_date:%Y-%m-%d}" if pd.notna(best.return_date) else "")
        + (f", {airlines_ko(best.airlines)}" if pd.notna(best.airlines) and best.airlines else "")
        + f"), 평균 {won(g.min_price.mean())}, 중앙값 {won(g.min_price.median())}",
        "출발 월별 (최저가 / 평균 / 가격 있는 날 수):",
    ]
    months = {}
    for m, gm in g.groupby(g.departure_date.dt.to_period("M")):
        b = gm.loc[gm.min_price.idxmin()]
        al_str = f", {airlines_ko(b.airlines)}" if pd.notna(b.airlines) and b.airlines else ""
        lines.append(
            f"- {m.year}년 {m.month}월: 최저 {won(b.min_price)} ({md(b.departure_date)} 출발{al_str}) / "
            f"평균 {won(gm.min_price.mean())} / {len(gm)}일"
        )
        months[str(m)] = {
            "min": int(b.min_price),
            "min_date": f"{b.departure_date:%Y-%m-%d}",
            "mean": float(gm.min_price.mean()),
            "n": len(gm),
        }
    if len(months) >= 2:
        m_min_k = min(months, key=lambda k: months[k]["mean"])
        m_max_k = max(months, key=lambda k: months[k]["mean"])
        lines.append(
            f"월평균 최저·최고: {m_min_k[:4]}년 {int(m_min_k[5:])}월 최저(평균 {won(months[m_min_k]['mean'])}), "
            f"{m_max_k[:4]}년 {int(m_max_k[5:])}월 최고(평균 {won(months[m_max_k]['mean'])})"
        )
    cheap = g.nsmallest(5, "min_price")
    lines.append(
        "가장 싼 출발일 5개: "
        + ", ".join(
            f"{d:%Y-%m-%d}({WEEKDAY_KO[d.weekday()]}) {won(p)}"
            for d, p in zip(cheap.departure_date, cheap.min_price)
        )
    )
    wd = g.groupby(g.departure_date.dt.dayofweek).min_price.mean()
    lines.append("출발 요일별 평균: " + ", ".join(f"{WEEKDAY_KO[i]} {won(v)}" for i, v in wd.items()))
    if len(wd) >= 2:
        w_min_i, w_max_i = int(wd.idxmin()), int(wd.idxmax())
        lines.append(
            f"요일별 최저·최고 평균: {WEEKDAY_KO[w_min_i]}요일 최저({won(wd.loc[w_min_i])}), "
            f"{WEEKDAY_KO[w_max_i]}요일 최고({won(wd.loc[w_max_i])})"
        )
    al_series = g.airlines.dropna()
    if len(al_series):
        al = al_series.str.split(",").explode().value_counts()
        al = al[al.index != ""]
        if len(al):
            lines.append(
                "최저가를 낸 항공사 (출발일 수): "
                + ", ".join(f"{AIRLINE_KO.get(a, a)} {n}일" for a, n in al.items())
            )
    facts.append(
        {
            "type": "overview",
            "origin": origin,
            "dest": dest,
            "kind": kind,
            "kind_ko": kind_ko,
            "direction": direction,
            "min": int(best.min_price),
            "min_date": f"{best.departure_date:%Y-%m-%d}",
            "mean": float(g.min_price.mean()),
            "months": months,
            "cheapest_weekday": WEEKDAY_KO[int(wd.idxmin())],
            "first": f"{g.departure_date.min():%Y-%m-%d}",
            "last": f"{g.departure_date.max():%Y-%m-%d}",
        }
    )
    return doc(
        f"overview:{origin}-{dest}:{kind}",
        "overview",
        "\n".join(lines),
        origin=origin,
        dest=dest,
        kind=kind,
    )


def windows_docs(g: pd.DataFrame, origin, dest, kind, kind_ko, obs, facts) -> list[dict]:
    """문맥 보존형 계층 분할: 1주 단위는 최대 10주(약 2~3개월) 청크, 2주·1달 단위는 월별/반기 청크로 분할한다."""
    direction = g.direction.iloc[0]
    s = g.set_index("departure_date").min_price.sort_index()
    head = f"{route_label(origin, dest, direction)} · {kind_ko} · 직항 · 수집일 {obs:%Y-%m-%d}"
    out: dict[str, dict[str, float]] = {}
    docs_out: list[dict] = []

    # 1) 1주 단위: 최대 10주씩 문맥 헤더를 붙여 분할 (긴 표 Lost-in-the-Middle 방지)
    r_wk = s.resample("W-MON", label="left", closed="left").agg(["mean", "min", "max", "count"])
    r_wk = r_wk[r_wk["count"] > 0]
    out["1주"] = {f"{i:%Y-%m-%d}": float(v) for i, v in r_wk["mean"].items()}
    wk_items = list(r_wk.iterrows())
    chunk_size = 10
    for ci in range(0, len(wk_items), chunk_size):
        chunk = wk_items[ci : ci + chunk_size]
        months = sorted({f"{i:%Y-%m}" for i, _ in chunk} | {f"{(i + pd.Timedelta(days=6)):%Y-%m}" for i, _ in chunk})
        period_s = f"{months[0]}~{months[-1]}" if len(months) > 1 else months[0]
        lines = [
            f"[1주 단위 평균] {head} · 기간 {period_s}",
            f"출발일을 1주(월요일 시작)로 묶은 평균 가격입니다 ({period_s} 구간):",
        ]
        for i, row in chunk:
            end = i + pd.Timedelta(days=6)
            label = f"{i:%Y-%m-%d}({WEEKDAY_KO[i.weekday()]})~{end:%m-%d} 출발"
            lines.append(
                f"- {label}: 평균 {won(row['mean'])} (최저 {won(row['min'])}, 최고 {won(row['max'])}, {int(row['count'])}일)"
            )
        suffix = f":{period_s}" if len(wk_items) > chunk_size else ""
        docs_out.append(
            doc(
                f"windows_week:{origin}-{dest}:{kind}{suffix}",
                "windows_week",
                "\n".join(lines),
                origin=origin,
                dest=dest,
                kind=kind,
                months=months,
                chunk_level="child" if suffix else "single",
                parent_id=f"windows_week:{origin}-{dest}:{kind}",
            )
        )

    # 2) 1달 단위: 월별 평균 전용 청크 (짧고 선명)
    r_mo = s.resample("MS", label="left", closed="left").agg(["mean", "min", "max", "count"])
    r_mo = r_mo[r_mo["count"] > 0]
    out["1달"] = {f"{i:%Y-%m-%d}": float(v) for i, v in r_mo["mean"].items()}
    if len(r_mo):
        mo_months = [f"{i:%Y-%m}" for i in r_mo.index]
        lines = [
            f"[1달 단위 평균] {head}",
            "출발일을 1달 단위로 묶은 월별 평균 가격입니다:",
        ]
        for i, row in r_mo.iterrows():
            lines.append(
                f"- {i.year}년 {i.month}월 출발: 평균 {won(row['mean'])} (최저 {won(row['min'])}, 최고 {won(row['max'])}, {int(row['count'])}일)"
            )
        if len(r_mo) >= 2:
            mo_min_i, mo_max_i = r_mo["mean"].idxmin(), r_mo["mean"].idxmax()
            lines.append(
                f"월평균 최저·최고: {mo_min_i.year}년 {mo_min_i.month}월 최저(평균 {won(r_mo.loc[mo_min_i, 'mean'])}), "
                f"{mo_max_i.year}년 {mo_max_i.month}월 최고(평균 {won(r_mo.loc[mo_max_i, 'mean'])})"
            )
        docs_out.append(
            doc(
                f"windows_long:{origin}-{dest}:{kind}:monthly",
                "windows_long",
                "\n".join(lines),
                origin=origin,
                dest=dest,
                kind=kind,
                sub="monthly",
                months=mo_months,
                chunk_level="child",
                parent_id=f"windows_long:{origin}-{dest}:{kind}",
            )
        )

    # 3) 2주 단위: 최대 10구간씩 분할
    r_2w = s.resample("2W-MON", label="left", closed="left").agg(["mean", "min", "max", "count"])
    r_2w = r_2w[r_2w["count"] > 0]
    out["2주"] = {f"{i:%Y-%m-%d}": float(v) for i, v in r_2w["mean"].items()}
    bw_items = list(r_2w.iterrows())
    for ci in range(0, len(bw_items), 10):
        chunk = bw_items[ci : ci + 10]
        months = sorted({f"{i:%Y-%m}" for i, _ in chunk} | {f"{(i + pd.Timedelta(days=13)):%Y-%m}" for i, _ in chunk})
        period_s = f"{months[0]}~{months[-1]}" if len(months) > 1 else months[0]
        lines = [
            f"[2주 단위 평균] {head} · 기간 {period_s}",
            f"출발일을 2주(월요일 시작)로 묶은 평균 가격입니다 ({period_s} 구간):",
        ]
        for i, row in chunk:
            end = i + pd.Timedelta(days=13)
            label = f"{i:%Y-%m-%d}({WEEKDAY_KO[i.weekday()]})~{end:%m-%d} 출발"
            lines.append(
                f"- {label}: 평균 {won(row['mean'])} (최저 {won(row['min'])}, 최고 {won(row['max'])}, {int(row['count'])}일)"
            )
        docs_out.append(
            doc(
                f"windows_long:{origin}-{dest}:{kind}:biweek_{ci // 10 + 1}",
                "windows_long",
                "\n".join(lines),
                origin=origin,
                dest=dest,
                kind=kind,
                sub="biweek",
                months=months,
                chunk_level="child",
                parent_id=f"windows_long:{origin}-{dest}:{kind}",
            )
        )

    facts.append(
        {
            "type": "windows",
            "origin": origin,
            "dest": dest,
            "kind": kind,
            "kind_ko": kind_ko,
            "direction": direction,
            **{f"w_{k}": v for k, v in out.items()},
        }
    )
    return docs_out


def compare_doc(snap: pd.DataFrame, dest, kind, kind_ko, obs, facts) -> dict | None:
    a = snap[(snap.origin == "ICN") & (snap.dest == dest) & (snap.kind == kind)].set_index("departure_date").min_price
    b = snap[(snap.origin == "CJJ") & (snap.dest == dest) & (snap.kind == kind)].set_index("departure_date").min_price
    both = pd.concat([a.rename("ICN"), b.rename("CJJ")], axis=1).dropna()
    if both.empty:
        return None
    direction = "in" if kind == "OW_in" else "out"
    diff = both.CJJ - both.ICN
    cheaper = "청주" if diff.mean() < 0 else "인천"
    lines = [
        f"[출발지 비교] 인천(ICN) vs 청주(CJJ) — {AIRPORT_KO.get(dest, dest)}({dest}) · {kind_ko} · 직항 · 수집일 {obs:%Y-%m-%d}",
        f"두 공항 모두 가격이 있는 출발일 {len(both)}일 기준"
        + (" (일본 → 한국 방향 도착 공항 비교)" if direction == "in" else ""),
        f"평균: 인천 {won(both.ICN.mean())}, 청주 {won(both.CJJ.mean())} → 평균적으로 {josa(cheaper, '이가')} {won(abs(diff.mean()))} 더 쌈",
        f"청주가 더 싼 날 {(diff < 0).sum()}일, 인천이 더 싼 날 {(diff > 0).sum()}일, 같은 날 {(diff == 0).sum()}일",
        f"최저가: 인천 {won(a.min())} ({a.idxmin():%Y-%m-%d}), 청주 {won(b.min())} ({b.idxmin():%Y-%m-%d})",
        "출발 월별 평균 (인천 / 청주 / 차이=청주-인천):",
    ]
    months = {}
    for m, gm in both.groupby(both.index.to_period("M")):
        d = (gm.CJJ - gm.ICN).mean()
        lines.append(
            f"- {m.year}년 {m.month}월: {won(gm.ICN.mean())} / {won(gm.CJJ.mean())} / "
            f"{'+' if d >= 0 else '-'}{won(abs(d))} ({len(gm)}일)"
        )
        months[str(m)] = {"icn": float(gm.ICN.mean()), "cjj": float(gm.CJJ.mean()), "n": len(gm)}
    facts.append(
        {
            "type": "compare",
            "dest": dest,
            "kind": kind,
            "kind_ko": kind_ko,
            "cheaper": cheaper,
            "diff": float(abs(diff.mean())),
            "icn_mean": float(both.ICN.mean()),
            "cjj_mean": float(both.CJJ.mean()),
            "n": len(both),
            "months": months,
        }
    )
    return doc(
        f"compare:{dest}:{kind}",
        "compare",
        "\n".join(lines),
        origin="ICN,CJJ",
        dest=dest,
        kind=kind,
    )


def triplen_doc(snap: pd.DataFrame, origin, dest, obs, facts) -> dict | None:
    r = snap[(snap.origin == origin) & (snap.dest == dest)]
    rt = r[r.trip_type == "RT"]
    if rt.empty:
        return None
    lines = [
        f"[여행 기간 비교] {route_label(origin, dest)} 왕복(2박3일~8박9일) · 직항 · 수집일 {obs:%Y-%m-%d}",
        "여행 일수별 왕복 최저가 평균 (1일당 가격, 최저가, 가격 있는 출발일 수):",
    ]
    per = {}
    for d, gd in rt.groupby("trip_days"):
        per[int(d)] = float(gd.min_price.mean())
        lines.append(
            f"- {d - 1}박{d}일: 평균 {won(gd.min_price.mean())} (1일당 {won(gd.min_price.mean() / d)}, "
            f"최저 {won(gd.min_price.min())}, {len(gd)}일)"
        )
    if len(per) >= 2:
        best_d = min(per, key=per.get)
        lines.append(f"왕복 평균 최저 기간: {best_d - 1}박{best_d}일 (평균 {won(per[best_d])})")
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
            lines.append(
                f"- {d - 1}박{d}일: 왕복이 편도 2장보다 평균 {won(abs(delta))} "
                f"{'비쌈' if delta > 0 else '쌈'} ({int(m.sum())}개 일정 비교)"
            )
    facts.append({"type": "triplen", "origin": origin, "dest": dest, "per": per, "ow_cmp": ow_cmp})
    return doc(f"triplen:{origin}-{dest}", "triplen", "\n".join(lines), origin=origin, dest=dest, kind="RT")


# ---------------------------------------------------------------- 2. 지난 60일 가격 변동 & 예매 시점 (price_history_points)
def history_trend_and_lead_docs(
    hist_g: pd.DataFrame, origin, dest, kind, kind_ko, facts
) -> list[dict]:
    direction = hist_g.direction.iloc[0]
    n_obs = int(hist_g.observed_date.nunique())
    dep_dates = sorted(hist_g.departure_date.unique())
    o_min, o_max = hist_g.observed_date.min(), hist_g.observed_date.max()

    # 1) 가격 추이 문서 (최근 60일간 출발일별 가격 변화 — 5개 출발일 초과 시 계층 분할)
    t_header = [
        f"[지난 60일 가격 추이] {route_label(origin, dest, direction)} · {kind_ko} · 직항 (네이버 60일 가격 변동 그래프)",
        f"관찰 기간: {o_min:%Y-%m-%d} ~ {o_max:%Y-%m-%d} ({n_obs}일치 기록, 추적 출발일 {len(dep_dates)}개)",
        "출발일별 지난 60일간 최저가·평균가·최고가 및 최근 가격 변화:",
    ]
    t_rows: list[tuple[str, str]] = []
    dep_stats = {}
    for dep, gd in hist_g.groupby("departure_date"):
        gd = gd.sort_values("observed_date")
        if len(gd) < 2:
            continue
        first_row, last_row = gd.iloc[0], gd.iloc[-1]
        best_row = gd.loc[gd.lowest_krw.idxmin()]
        delta = int(last_row.lowest_krw - first_row.lowest_krw)
        sign = "+" if delta >= 0 else "-"
        t_rows.append(
            (
                f"{dep:%Y-%m}",
                f"- 출발 {dep:%Y-%m-%d}: 최저 {won(best_row.lowest_krw)} ({best_row.observed_date:%m-%d}, 출발 {int(best_row.lead_days)}일 전) / "
                f"평균 {won(gd.lowest_krw.mean())} / 최고 {won(gd.lowest_krw.max())} / "
                f"최근({last_row.observed_date:%m-%d}) {won(last_row.lowest_krw)} (초기 대비 {sign}{won(abs(delta))}, {len(gd)}일 기록)",
            )
        )
        dep_stats[f"{dep:%Y-%m-%d}"] = {
            "min": int(best_row.lowest_krw),
            "min_obs": f"{best_row.observed_date:%Y-%m-%d}",
            "min_lead": int(best_row.lead_days),
            "mean": float(gd.lowest_krw.mean()),
            "max": int(gd.lowest_krw.max()),
            "latest": int(last_row.lowest_krw),
            "delta": delta,
            "n_days": len(gd),
        }
    facts.append(
        {
            "type": "trend",
            "origin": origin,
            "dest": dest,
            "kind": kind,
            "kind_ko": kind_ko,
            "direction": direction,
            "n_obs": n_obs,
            "dep_stats": dep_stats,
        }
    )
    trend_docs: list[dict] = []
    t_chunk = 5
    if len(t_rows) <= t_chunk:
        months = sorted({m for m, _ in t_rows})
        trend_docs.append(
            doc(
                f"trend:{origin}-{dest}:{kind}",
                "trend",
                "\n".join(t_header + [line for _, line in t_rows]),
                origin=origin,
                dest=dest,
                kind=kind,
                months=months,
            )
        )
    else:
        for ci in range(0, len(t_rows), t_chunk):
            part = t_rows[ci : ci + t_chunk]
            months = sorted({m for m, _ in part})
            period_s = f"{months[0]}~{months[-1]}" if len(months) > 1 else months[0]
            hdr = [
                f"[지난 60일 가격 추이] {route_label(origin, dest, direction)} · {kind_ko} · 직항 · 출발 {period_s}",
                t_header[1],
                t_header[2],
            ]
            trend_docs.append(
                doc(
                    f"trend:{origin}-{dest}:{kind}:p{ci // t_chunk + 1}",
                    "trend",
                    "\n".join(hdr + [line for _, line in part]),
                    origin=origin,
                    dest=dest,
                    kind=kind,
                    months=months,
                    chunk_level="child",
                    parent_id=f"trend:{origin}-{dest}:{kind}",
                )
            )

    # 2) 예매 시점(리드타임) 문서 — 실제 지난 60일 기록 기반!
    l_lines = [
        f"[예매 시점 분석] {route_label(origin, dest, direction)} · {kind_ko} · 직항 (지난 60일 실제 가격 변동 이력 기반)",
        f"관찰 기간 {o_min:%Y-%m-%d} ~ {o_max:%Y-%m-%d} ({n_obs}일치, 리드타임 출발 {int(hist_g.lead_days.min())}일 전 ~ {int(hist_g.lead_days.max())}일 전)",
        "출발까지 남은 날(리드타임) 구간별 평균 가격:",
    ]
    buckets = []
    for lo, hi in LEAD_BUCKETS:
        b = hist_g[(hist_g.lead_days >= lo) & (hist_g.lead_days <= hi)]
        if len(b):
            mean_v = float(b.lowest_krw.mean())
            buckets.append((lo, hi, mean_v, len(b), int(b.departure_date.nunique())))
            l_lines.append(
                f"- 출발 {lo}~{hi}일 전: 평균 {won(mean_v)} (최저 {won(b.lowest_krw.min())}, {len(b)}건, 출발일 {b.departure_date.nunique()}개)"
            )
    cheapest_bucket = None
    if buckets:
        cb = min(buckets, key=lambda x: x[2])
        hb = max(buckets, key=lambda x: x[2])
        cheapest_bucket = f"{cb[0]}~{cb[1]}일 전"
        l_lines.append(
            f"구간 중 평균 가격이 가장 낮은 시점: 출발 {cheapest_bucket} (평균 {won(cb[2])}) / "
            f"가장 높은 시점: 출발 {hb[0]}~{hb[1]}일 전 (평균 {won(hb[2])})"
        )

    multi = hist_g.groupby("departure_date").filter(lambda x: len(x) >= 7)
    median_best_lead = None
    if len(multi):
        best_leads = multi.loc[multi.groupby("departure_date").lowest_krw.idxmin(), "lead_days"]
        median_best_lead = int(round(best_leads.median()))
        l_lines.append(
            f"같은 출발일을 7일 이상 추적한 {multi.departure_date.nunique()}개 일정 기준, "
            f"가장 쌌던 시점의 중앙값은 출발 {median_best_lead}일 전입니다."
        )
    facts.append(
        {
            "type": "lead",
            "origin": origin,
            "dest": dest,
            "kind": kind,
            "kind_ko": kind_ko,
            "direction": direction,
            "n_obs": n_obs,
            "cheapest_bucket": cheapest_bucket,
            "cheapest_bucket_mean": min(buckets, key=lambda x: x[2])[2] if buckets else None,
            "median_best_lead": median_best_lead,
            "buckets": buckets,
        }
    )
    lead_d = doc(
        f"lead:{origin}-{dest}:{kind}",
        "lead",
        "\n".join(l_lines),
        origin=origin,
        dest=dest,
        kind=kind,
    )
    return trend_docs + [lead_d]


# ---------------------------------------------------------------- 3. 네이버 vs 스카이스캐너 비교 & 실시간 항공편
def source_compare_docs(
    cal_snap: pd.DataFrame,
    searches: pd.DataFrame,
    origin: str,
    dest: str,
    obs: pd.Timestamp,
    facts: list[dict],
) -> list[dict]:
    """문맥 보존형 계층 분할: 부모 요약(달력 + 전체 평균) + 출발일별 자식 청크로 분리한다."""
    parent_lines = [
        f"[네이버 vs 스카이스캐너 비교 요약] {route_label(origin, dest)} · 직항 · 성인 1명 · 수집일 {obs:%Y-%m-%d}"
    ]
    has_any = False
    rt_diffs = []
    ow_cal_cmp = {}

    # (A) 1년치 편도 달력 비교 (out/OW, in/OW)
    for direction, dir_ko in [("out", "한국→일본 편도"), ("in", "일본→한국 편도")]:
        nv = cal_snap[
            (cal_snap.source == "naver")
            & (cal_snap.origin == origin)
            & (cal_snap.dest == dest)
            & (cal_snap.direction == direction)
            & (cal_snap.trip_type == "OW")
        ].set_index("departure_date").min_price
        sk = cal_snap[
            (cal_snap.source == "skyscanner")
            & (cal_snap.origin == origin)
            & (cal_snap.dest == dest)
            & (cal_snap.direction == direction)
            & (cal_snap.trip_type == "OW")
        ].set_index("departure_date").min_price
        both = pd.concat([nv.rename("naver"), sk.rename("sky")], axis=1).dropna()
        if len(both):
            has_any = True
            diff = both.sky - both.naver
            cheaper = "스카이스캐너" if diff.mean() < 0 else "네이버"
            parent_lines.append(
                f"- 달력 {dir_ko} ({len(both)}일 비교): 네이버 평균 {won(both.naver.mean())} vs "
                f"스카이스캐너 평균 {won(both.sky.mean())} → {josa(cheaper, '이가')} 평균 {won(abs(diff.mean()))} 더 쌈"
            )
            ow_cal_cmp[direction] = {
                "naver_mean": float(both.naver.mean()),
                "sky_mean": float(both.sky.mean()),
                "cheaper": cheaper,
                "diff": float(abs(diff.mean())),
                "n": len(both),
            }

    # (B) 실시간 검색 비교 (편도 + 2박3일~8박9일 왕복, 성인 1인 기준)
    rs = searches[(searches.origin == origin) & (searches.dest == dest) & (searches.adults == 1)]
    nv_s = rs[rs.source == "naver"].sort_values("observed_date").drop_duplicates(
        subset=["direction", "trip_type", "trip_days", "departure_date"], keep="last"
    ).set_index(["direction", "trip_type", "trip_days", "departure_date"])
    sk_s = rs[rs.source == "skyscanner"].sort_values("observed_date").drop_duplicates(
        subset=["direction", "trip_type", "trip_days", "departure_date"], keep="last"
    ).set_index(["direction", "trip_type", "trip_days", "departure_date"])
    common_idx = nv_s.index.intersection(sk_s.index)
    live_pairs = []
    by_dep: dict[str, list[str]] = {}

    if len(common_idx):
        has_any = True
        for idx in sorted(common_idx):
            direction, ttype, tdays, dep = idx
            nrow = nv_s.loc[idx]
            srow = sk_s.loc[idx]
            if isinstance(nrow, pd.DataFrame):
                nrow = nrow.iloc[0]
            if isinstance(srow, pd.DataFrame):
                srow = srow.iloc[0]
            np_gen = nrow["lowest_price_krw"]
            np_card = nrow["lowest_card_krw"]
            sp = srow["lowest_price_krw"]
            if pd.isna(np_gen) or pd.isna(sp):
                continue
            np_gen, sp = int(np_gen), int(sp)
            diff_gen = sp - np_gen
            rt_diffs.append(diff_gen)
            kko = kind_of(direction, ttype, int(tdays))
            card_s = f" (카드할인 {won(np_card)})" if pd.notna(np_card) else ""
            seller_s = f", {srow['cheapest_seller']}" if pd.notna(srow["cheapest_seller"]) else ""
            dep_str = f"{dep:%Y-%m-%d}"
            by_dep.setdefault(dep_str, []).append(
                f"- {kko}: 네이버 {won(np_gen)}{card_s} vs 스카이스캐너 {won(sp)}{seller_s} "
                f"(차이 {'+' if diff_gen >= 0 else '-'}{won(abs(diff_gen))})"
            )
            live_pairs.append(
                {
                    "departure_date": dep_str,
                    "kind": kind_key(direction, ttype, int(tdays)),
                    "kind_ko": kko,
                    "naver_krw": np_gen,
                    "naver_card_krw": int(np_card) if pd.notna(np_card) else None,
                    "sky_krw": sp,
                    "diff_sky_minus_naver": diff_gen,
                    "sky_seller": srow["cheapest_seller"] if pd.notna(srow["cheapest_seller"]) else None,
                }
            )
        summary_line = ""
        if rt_diffs:
            avg_d = float(np.mean(rt_diffs))
            cheaper_live = "스카이스캐너" if avg_d < 0 else "네이버"
            summary_line = (
                f"실시간 직항 검색 비교({len(rt_diffs)}개 일정, 출발일 {len(by_dep)}개) 평균 차이: "
                f"일반 결제 기준 {josa(cheaper_live, '이가')} 평균 {won(abs(avg_d))} 저렴 "
                "(단, 네이버 카드할인 적용 시 네이버가 더 저렴한 경우가 많음)"
            )
            parent_lines.append(summary_line)

    if not has_any:
        return []
    facts.append(
        {
            "type": "source_compare",
            "origin": origin,
            "dest": dest,
            "ow_cal_cmp": ow_cal_cmp,
            "live_pairs": live_pairs,
            "live_avg_diff": float(np.mean(rt_diffs)) if rt_diffs else None,
            "live_cheaper": ("스카이스캐너" if float(np.mean(rt_diffs)) < 0 else "네이버") if rt_diffs else None,
        }
    )
    out_docs = [
        doc(
            f"source_compare:{origin}-{dest}",
            "source_compare",
            "\n".join(parent_lines),
            origin=origin,
            dest=dest,
            kind="ALL",
            chunk_level="parent",
        )
    ]
    for dep_str, d_lines in sorted(by_dep.items()):
        c_lines = [
            f"[네이버 vs 스카이스캐너 비교] {route_label(origin, dest)} · 출발일 {dep_str} · 직항 · 성인 1명 · 수집일 {obs:%Y-%m-%d}",
            *d_lines,
        ]
        out_docs.append(
            doc(
                f"source_compare:{origin}-{dest}:{dep_str}",
                "source_compare",
                "\n".join(c_lines),
                origin=origin,
                dest=dest,
                kind="ALL",
                dep_date=dep_str,
                months=[dep_str[:7]],
                chunk_level="child",
                parent_id=f"source_compare:{origin}-{dest}",
            )
        )
    return out_docs


def live_flights_docs(
    searches: pd.DataFrame,
    itins: pd.DataFrame,
    origin: str,
    dest: str,
    obs: pd.Timestamp,
    facts: list[dict],
) -> list[dict]:
    """문맥 보존형 계층 분할: 실시간 최저가 직항편을 출발일별 청크로 분리해 잘림 없이 1,300자 이내로 유지한다."""
    sub = itins[(itins.origin == origin) & (itins.dest == dest) & (itins["rank"] == 1) & (itins.adults == 1)]
    if sub.empty:
        return []
    sub = sub.sort_values(["observed_date", "departure_date", "trip_type", "trip_days", "source"]).drop_duplicates(
        subset=["source", "direction", "trip_type", "trip_days", "departure_date"], keep="last"
    )
    entries = []
    by_dep: dict[str, list[str]] = {}
    for _, row in sub.sort_values(["departure_date", "trip_type", "trip_days", "source"]).iterrows():
        kko = kind_of(row.direction, row.trip_type, int(row.trip_days))
        src_ko = "네이버" if row.source == "naver" else "스카이스캐너"
        price = row.total_price_krw
        if pd.isna(price):
            continue
        card_s = f" / 카드 {won(row.card_price_krw)}" if pd.notna(row.card_price_krw) else ""
        seller_s = f" ({row.cheapest_seller})" if pd.notna(row.cheapest_seller) else ""
        flight_s = f"{row.out_airlines or ''} {row.out_flights or ''}".strip()
        dep_t = str(row.out_dep_at or "")[-5:]
        ret_s = ""
        if row.trip_type == "RT" and pd.notna(row.in_flights):
            ret_t = str(row.in_dep_at or "")[-5:]
            ret_s = f" / 귀국 {row.in_airlines or ''} {row.in_flights or ''} {ret_t}"
        dep_str = str(row.departure_date)[:10]
        leg_label = "오는편" if (row.trip_type == "OW" and row.direction == "in") else "가는편"
        by_dep.setdefault(dep_str, []).append(
            f"- {kko} [{src_ko}]: {won(price)}{card_s}{seller_s} · {leg_label} {flight_s} {dep_t}{ret_s}"
        )
        entries.append(
            {
                "departure_date": dep_str,
                "kind_ko": kko,
                "source": src_ko,
                "price": int(price),
                "airlines": row.out_airlines,
                "seller": row.cheapest_seller if pd.notna(row.cheapest_seller) else None,
            }
        )
    if not entries:
        return []
    facts.append({"type": "live_flights", "origin": origin, "dest": dest, "entries": entries})
    out_docs = []
    for dep_str, d_lines in sorted(by_dep.items()):
        c_lines = [
            f"[실시간 최저가 항공편] {route_label(origin, dest)} · 출발일 {dep_str} · 직항 · 성인 1명 · 수집일 {obs:%Y-%m-%d}",
            "일정별 네이버/스카이스캐너 실시간 최저가 직항편 (항공사·편명·출발시각·판매처):",
            *d_lines,
        ]
        out_docs.append(
            doc(
                f"live_flights:{origin}-{dest}:{dep_str}",
                "live_flights",
                "\n".join(c_lines),
                origin=origin,
                dest=dest,
                kind="ALL",
                dep_date=dep_str,
                months=[dep_str[:7]],
                chunk_level="child",
                parent_id=f"live_flights:{origin}-{dest}",
            )
        )
    return out_docs


def group_price_doc(
    searches: pd.DataFrame,
    origin: str,
    dest: str,
    obs: pd.Timestamp,
    facts: list[dict],
) -> dict | None:
    """성인 1~4인 동시 검색 시 총액 및 1인당 단가 변화 문서 (분할 예매 효과 분석)."""
    rs = searches[(searches.origin == origin) & (searches.dest == dest)]
    if rs.empty or rs["adults"].nunique() < 2:
        return None
    # 동일 (source, direction, trip_type, trip_days, departure_date, adults) 중 최신 수집일만 사용
    rs = rs.sort_values("observed_date").drop_duplicates(
        subset=["source", "direction", "trip_type", "trip_days", "departure_date", "adults"],
        keep="last",
    )
    adults_present = sorted(int(a) for a in rs["adults"].unique())
    lines = [
        f"[인원별(1~4인) 가격 비교] {route_label(origin, dest)} · 직항 · 성인 {min(adults_present)}~{max(adults_present)}명 · 기준일 {obs:%Y-%m-%d}",
        "실시간 직항 검색 기준 인원별 평균 총액 / 성인 1인당 단가 (좌석 잔여 버킷에 따른 단가 상승 여부):",
    ]
    by_source = {}
    for src, src_ko in (("naver", "네이버"), ("skyscanner", "스카이스캐너")):
        sub = rs[rs.source == src]
        if sub.empty or sub["adults"].nunique() < 2:
            continue
        piv = sub.pivot_table(
            index=["direction", "trip_type", "trip_days", "departure_date"],
            columns="adults",
            values="lowest_price_per_adult_krw",
            aggfunc="min",
        )
        piv_tot = sub.pivot_table(
            index=["direction", "trip_type", "trip_days", "departure_date"],
            columns="adults",
            values="lowest_price_krw",
            aggfunc="min",
        )
        stat_src = {}
        parts = []
        base_col = 1 if 1 in piv.columns else min(piv.columns)
        for a in sorted(piv.columns):
            valid = piv[[base_col, a]].dropna() if a != base_col else piv[[a]].dropna()
            if valid.empty:
                continue
            avg_per = float(valid[a].mean())
            avg_tot = float(piv_tot.loc[valid.index, a].mean())
            if a == base_col:
                parts.append(f"{a}인: 총액 평균 {won(avg_tot)} (1인당 {won(avg_per)}, {len(valid)}개 일정)")
                delta_per = 0.0
            else:
                delta_per = float((valid[a] - valid[base_col]).mean())
                sign = "+" if delta_per >= 0 else "-"
                parts.append(
                    f"{a}인: 총액 평균 {won(avg_tot)} (1인당 {won(avg_per)}, {base_col}인 대비 {sign}{won(abs(delta_per))}/인, {len(valid)}개 일정)"
                )
            stat_src[int(a)] = {"avg_total": avg_tot, "avg_per_adult": avg_per, "delta_per_adult": delta_per, "n": len(valid)}
        if parts:
            lines.append(f"- {src_ko}: " + " / ".join(parts))
            by_source[src] = stat_src

    if not by_source:
        return None
    facts.append({"type": "group_price", "origin": origin, "dest": dest, "adults": adults_present, "by_source": by_source})
    return doc(
        f"group_price:{origin}-{dest}",
        "group_price",
        "\n".join(lines),
        origin=origin,
        dest=dest,
        kind="ALL",
    )


def static_docs(tables: dict[str, pd.DataFrame], obs: pd.Timestamp) -> list[dict]:
    cal, hist, searches, routes = tables["cal"], tables["hist"], tables["searches"], tables["routes"]
    n_cal_days = int(cal.observed_date.nunique()) if len(cal) else 0
    n_hist_days = int(hist.observed_date.nunique()) if len(hist) else 0
    n_nv_s = int((searches.source == "naver").sum()) if len(searches) else 0
    n_sk_s = int((searches.source == "skyscanner").sum()) if len(searches) else 0

    max_adults = int(searches["adults"].max()) if len(searches) and "adults" in searches.columns else 1
    adults_note = f"성인 1~{max_adults}명(달력·60일이력은 1인, 실시간 검색은 1~{max_adults}인)" if max_adults > 1 else "성인 1명"
    method = (
        "[수집 방법] 데이터는 baenggipyo(Chromium 브라우저 세션)를 통해 네이버 항공권과 스카이스캐너에서 직접 수집했습니다. "
        "인천(ICN)·청주(CJJ) 출발 일본 직항 42개 노선을 대상으로 하며, "
        "① 1년치 날짜별 최저가 달력(네이버: 편도 2종 + 왕복 2박3일~8박9일 7종 / 스카이스캐너: 양방향 편도 366일치), "
        f"② 네이버 지난 60일 가격 변동 그래프({len(hist):,}개 과거 가격 포인트, {n_hist_days}일치 과거 기록으로 실제 리드타임 분석 가능), "
        f"③ 네이버({n_nv_s}회)·스카이스캐너({n_sk_s}회) 실시간 직항 항공편 검색(편도 2종 + 왕복 2박3일~8박9일, 성인 1~{max_adults}인)으로 구성됩니다. "
        f"가격은 {adults_note}, 일반석, 원화(KRW) 기준이며 마지막 수집일은 {obs:%Y-%m-%d}(수집 {n_cal_days}일차)입니다. "
        "스카이스캐너 URL 은 봇 차단 방지를 위해 직접 HTML 을 조회하지 않고 브라우저 확인용 링크로만 보관합니다."
    )
    docs = [doc("method", "method", method)]
    for o in ORIGIN_KO:
        ds = sorted(routes[routes.origin == o].dest.unique())
        docs.append(
            doc(
                f"routes:{o}",
                "routes",
                f"[노선 목록] {ORIGIN_KO[o]}({o}) 출발 일본 직항 노선 {len(ds)}개: "
                + ", ".join(f"{AIRPORT_KO.get(d, d)}({d})" for d in ds)
                + ". 이 목록에 없는 노선은 직항이 없거나 수집 대상이 아닙니다.",
                origin=o,
            )
        )
    return docs


def build(tables: dict[str, pd.DataFrame]) -> tuple[list[dict], list[dict]]:
    cal, hist, searches, itins = tables["cal"], tables["hist"], tables["searches"], tables["itins"]
    obs = cal.observed_date.max()
    # (출처, 노선, 종류)별 최신 유효 수집일 각각 사용 (5개 주요 도시만 집중 수집해도 나머지 31개 소도시 기존 최신 문서를 보존)
    if len(cal):
        latest_obs_per_key = cal.groupby(["source", "origin", "dest", "kind"])["observed_date"].transform("max")
        cal_snap = cal[cal["observed_date"] == latest_obs_per_key].copy()
    else:
        cal_snap = cal.iloc[0:0]
    naver_snap = cal_snap[cal_snap.source == "naver"]
    naver_obs = naver_snap.observed_date.max() if len(naver_snap) else obs

    docs: list[dict] = static_docs(tables, obs)
    facts: list[dict] = []

    # 1) 네이버 1년 달력 기반 overview / windows (9종: OW_out, OW_in, RT3~RT9)
    for (o, d, k), g in naver_snap.groupby(["origin", "dest", "kind"]):
        kk = g.kind_ko.iloc[0]
        docs.append(overview_doc(g, o, d, k, kk, naver_obs, facts))
        docs.extend(windows_docs(g, o, d, k, kk, naver_obs, facts))

    # 2) 지난 60일 가격 변동 이력 기반 trend / lead 문서
    if len(hist):
        for (o, d, k), hg in hist.groupby(["origin", "dest", "kind"]):
            kk = hg.kind_ko.iloc[0]
            docs.extend(history_trend_and_lead_docs(hg, o, d, k, kk, facts))

    # 3) 인천 vs 청주 출발지 비교 (9종)
    for (d, k), g in naver_snap.groupby(["dest", "kind"]):
        if g.origin.nunique() == 2:
            x = compare_doc(naver_snap, d, k, g.kind_ko.iloc[0], obs, facts)
            if x:
                docs.append(x)

    # 4) 여행 기간 비교 (2박3일~8박9일 + 왕복 vs 편도 2장)
    for o, d in naver_snap[["origin", "dest"]].drop_duplicates().itertuples(index=False):
        x = triplen_doc(naver_snap, o, d, obs, facts)
        if x:
            docs.append(x)

    # 5) 네이버 vs 스카이스캐너 비교 + 실시간 항공편 문서 (문맥 보존형 계층 분할)
    all_pairs = sorted(
        set(zip(cal_snap.origin, cal_snap.dest)) | (set(zip(searches.origin, searches.dest)) if len(searches) else set())
    )
    for o, d in all_pairs:
        docs.extend(source_compare_docs(cal_snap, searches, o, d, obs, facts))
        docs.extend(live_flights_docs(searches, itins, o, d, obs, facts))
        gp = group_price_doc(searches, o, d, obs, facts)
        if gp:
            docs.append(gp)

    return docs, facts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=Path("data/baenggipyo/baenggipyo.db"))
    ap.add_argument("--out", type=Path, default=Path("outputs/final2_baenggipyo"))
    a = ap.parse_args()

    tables = load_tables(a.db)
    docs, facts = build(tables)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "docs.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(a.out / "facts.json", "w", encoding="utf-8") as f:
        json.dump(facts, f, ensure_ascii=False, indent=1, default=str)
    by = pd.Series([d["type"] for d in docs]).value_counts().to_dict()
    print(f"문서 {len(docs)}개 {by}, facts {len(facts)}개 → {a.out}")


if __name__ == "__main__":
    main()
