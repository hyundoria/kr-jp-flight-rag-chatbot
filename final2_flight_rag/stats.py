"""수집한 가격으로 통계를 낸다.

1) 기간 통계 : 최근 1주 / 2주 / 1달 이동 창의 평균, 표준편차, 최저, 최고, 중앙값
              + 달력 기준 주별 / 2주별 / 월별 평균
2) 예매 시점 : 출발까지 남은 기간(구간)별 평균 가격 -> 가장 싼 구간과 가장 싼 날
3) 출발 공항 : 같은 날 같은 목적지에서 청주 - 인천 가격 차이
4) 현재 판단 : 오늘 가격이 지금까지 관측값 중 몇 % 위치인지, 최근 추세(원/일)

가격 = 그날 조회한 왕복 총액 최저가 (lowest_price). 직항만 보려면 metric="nonstop_price".
price_history 테이블에 이력이 있으면 수집 전 날짜를 채운다 (source 열로 구분). 스카이스캐너 엔진은 이력을 주지 않으므로 보통 비어 있다.

실행:
    uv run python -m final2_flight_rag.stats --synthetic   # 합성 데이터로 리포트
    uv run python -m final2_flight_rag.stats               # 실제 데이터로 리포트
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import OUTPUT_DIR, ensure_dir
from final2_flight_rag import db
from final2_flight_rag.config import DESTINATIONS, ORIGINS, ROUTES, Route, paths_for

LEAD_BINS = [0, 7, 14, 30, 60, 90, 10_000]
LEAD_LABELS = ["출발 1주 이내", "출발 1~2주 전", "출발 2주~1달 전", "출발 1~2달 전", "출발 2~3달 전", "출발 3달 이상 전"]
WINDOWS = {"1주": 7, "2주": 14, "1달": 30}


# ---------------------------------------------------------------------------
# 데이터 읽기
# ---------------------------------------------------------------------------
def load_observations(conn) -> pd.DataFrame:
    """노선별 하루 1행: date, origin, dest, outbound_date, days_before, price, nonstop_price, source."""
    q = pd.read_sql_query(
        "SELECT collected_date AS date, origin, dest, outbound_date, return_date, lowest_price AS price, nonstop_price,"
        " currency, synthetic FROM searches WHERE status='ok'",
        conn,
    )
    q["source"] = "collected"
    h = pd.read_sql_query("SELECT observed_date AS date, origin, dest, outbound_date, return_date, price FROM price_history", conn)
    h["source"] = "history"
    # 직접 수집한 날짜가 우선. 이력은 직접 수집한 날짜와 겹치지 않는 날만 쓴다.
    key = ["date", "origin", "dest", "outbound_date", "return_date"]
    h = h.merge(q[key], on=key, how="left", indicator=True).query("_merge == 'left_only'").drop(columns="_merge")
    df = pd.concat([q, h] if not h.empty else [q], ignore_index=True)
    if df.empty:
        return df
    df["price"] = df["price"].astype(float)
    df["nonstop_price"] = df["nonstop_price"].astype(float)
    df["date"] = pd.to_datetime(df["date"])
    df["outbound_date"] = pd.to_datetime(df["outbound_date"])
    df["days_before"] = (df["outbound_date"] - df["date"]).dt.days
    df = df[df["days_before"] > 0]
    return df.sort_values(["origin", "dest", "date"]).reset_index(drop=True)


def route_series(df: pd.DataFrame, route: Route, metric: str = "price") -> pd.Series:
    s = df[(df.origin == route.origin) & (df.dest == route.dest)].set_index("date")[metric].dropna()
    return s[~s.index.duplicated(keep="first")].sort_index()


# ---------------------------------------------------------------------------
# 1) 기간 통계
# ---------------------------------------------------------------------------
def describe(s: pd.Series) -> dict:
    if s.empty:
        return {"n": 0}
    return {
        "n": int(s.size),
        "mean": round(float(s.mean())),
        "std": round(float(s.std(ddof=1))) if s.size > 1 else 0,
        "min": int(s.min()),
        "max": int(s.max()),
        "median": round(float(s.median())),
        "min_date": s.idxmin().date().isoformat(),
    }


def window_stats(s: pd.Series) -> dict:
    """마지막 관측일 기준 최근 1주/2주/1달 창 통계와, 바로 앞 같은 길이 창 대비 평균 변화율."""
    if s.empty:
        return {}
    end = s.index.max()
    out = {}
    for name, days in WINDOWS.items():
        cur = s[s.index > end - pd.Timedelta(days=days)]
        prev = s[(s.index <= end - pd.Timedelta(days=days)) & (s.index > end - pd.Timedelta(days=2 * days))]
        d = describe(cur)
        d["prev_mean"] = round(float(prev.mean())) if not prev.empty else None
        d["change_pct"] = round((d["mean"] / d["prev_mean"] - 1) * 100, 1) if d.get("prev_mean") else None
        out[name] = d
    return out


def period_means(s: pd.Series) -> dict:
    """달력 기준 주(월요일 시작) / 2주 / 월 단위 평균."""
    if s.empty:
        return {}
    res = {}
    for name, rule in {"주별": "W-MON", "2주별": "2W-MON", "월별": "MS"}.items():
        # W-MON + label/closed="left": 월요일 00시에 시작하는 구간, 라벨은 그 월요일
        g = s.resample(rule, label="left", closed="left").agg(["mean", "min", "count"]).dropna()
        res[name] = [
            {"start": idx.date().isoformat(), "mean": round(float(r["mean"])), "min": int(r["min"]), "n": int(r["count"])}
            for idx, r in g.iterrows()
        ]
    return res


# ---------------------------------------------------------------------------
# 2) 예매 시점
# ---------------------------------------------------------------------------
def lead_time_stats(df_route: pd.DataFrame, metric: str = "price") -> dict:
    d = df_route.dropna(subset=[metric])
    if d.empty:
        return {}
    overall = d[metric].mean()
    d = d.assign(bucket=pd.cut(d["days_before"], LEAD_BINS, labels=LEAD_LABELS, right=False))
    rows = []
    for label, g in d.groupby("bucket", observed=True):
        rows.append({
            "bucket": str(label),
            "n": int(len(g)),
            "mean": round(float(g[metric].mean())),
            "min": int(g[metric].min()),
            "vs_overall_pct": round((g[metric].mean() / overall - 1) * 100, 1),
        })
    cheapest_bucket = min(rows, key=lambda r: r["mean"]) if rows else None
    best = d.loc[d[metric].idxmin()]
    return {
        "buckets": rows,
        "cheapest_bucket": cheapest_bucket,
        "cheapest_day": {"date": best["date"].date().isoformat(), "days_before": int(best["days_before"]), "price": int(best[metric])},
        "observed_days_before_range": [int(d["days_before"].min()), int(d["days_before"].max())],
    }


# ---------------------------------------------------------------------------
# 3) 인천 vs 청주
# ---------------------------------------------------------------------------
def origin_compare(df: pd.DataFrame, dest: str, metric: str = "price") -> dict:
    a = route_series(df, Route("ICN", dest), metric)
    b = route_series(df, Route("CJJ", dest), metric)
    both = pd.concat({"ICN": a, "CJJ": b}, axis=1).dropna()
    nonstop_days = {o: int(route_series(df, Route(o, dest), "nonstop_price").size) for o in ORIGINS}
    if both.empty:
        return {"n_days": 0, "nonstop_days": nonstop_days}
    diff = both["CJJ"] - both["ICN"]
    return {
        "n_days": int(len(both)),
        "icn_mean": round(float(both["ICN"].mean())),
        "cjj_mean": round(float(both["CJJ"].mean())),
        "mean_diff_cjj_minus_icn": round(float(diff.mean())),
        "mean_diff_pct": round(float((both["CJJ"] / both["ICN"] - 1).mean() * 100), 1),
        "cjj_cheaper_days": int((diff < 0).sum()),
        "nonstop_days": nonstop_days,  # 직항 결과가 있었던 날 수 (0이면 직항 없음)
    }


# ---------------------------------------------------------------------------
# 4) 현재 판단
# ---------------------------------------------------------------------------
def current_status(s: pd.Series, lead: dict) -> dict:
    if s.empty:
        return {}
    latest_date, latest = s.index.max(), int(s.iloc[-1])
    pct = round(float((s < latest).mean() * 100), 1)  # 관측값 중 오늘보다 싼 날의 비율
    recent = s[s.index > latest_date - pd.Timedelta(days=14)]
    slope = float(np.polyfit((recent.index - recent.index[0]).days, recent.values, 1)[0]) if recent.size >= 3 else None
    if pct <= 25:
        verdict = "지금까지 관측한 가격 중 하위 25% 이내로 싼 편입니다."
    elif pct >= 75:
        verdict = "지금까지 관측한 가격 중 상위 25% 이내로 비싼 편입니다."
    else:
        verdict = "지금까지 관측한 가격의 중간 수준입니다."
    return {
        "date": latest_date.date().isoformat(),
        "price": latest,
        "percentile": pct,
        "trend_won_per_day_14d": round(slope) if slope is not None else None,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# 리포트
# ---------------------------------------------------------------------------
def build_report(conn, metric: str = "price") -> dict:
    df = load_observations(conn)
    report = {"metric": metric, "synthetic": bool(df["synthetic"].fillna(0).max()) if not df.empty else False, "routes": {}, "compare": {}}
    if df.empty:
        return report
    report["date_range"] = [df["date"].min().date().isoformat(), df["date"].max().date().isoformat()]
    report["outbound_date"] = df["outbound_date"].iloc[0].date().isoformat()
    report["return_date"] = df["return_date"].iloc[0]
    for route in ROUTES:
        s = route_series(df, route, metric)
        dr = df[(df.origin == route.origin) & (df.dest == route.dest)]
        lead = lead_time_stats(dr, metric)
        report["routes"][f"{route.origin}-{route.dest}"] = {
            "label": route.label,
            "overall": describe(s),
            "windows": window_stats(s),
            "periods": period_means(s),
            "lead_time": lead,
            "current": current_status(s, lead),
            "n_collected": int((dr.source == "collected").sum()),
            "n_history": int((dr.source == "history").sum()),
        }
    for dest in DESTINATIONS:
        report["compare"][dest] = origin_compare(df, dest, metric)
    return report


def won(x) -> str:
    return "-" if x is None else f"{int(x):,}원"


def report_markdown(rep: dict) -> str:
    lines = [f"# 인천 vs 청주 출발 일본 왕복 항공권 가격 리포트"]
    if rep.get("synthetic"):
        lines.append("\n> ⚠️ 합성(가짜) 데이터로 만든 리포트입니다. 실제 가격이 아닙니다.")
    if not rep["routes"]:
        return "\n".join(lines + ["\n데이터가 없습니다."])
    lines.append(f"\n- 일정: {rep['outbound_date']} 출발 / {rep['return_date']} 귀국 (왕복, 성인 1명, 일반석)")
    lines.append(f"- 관측 기간: {rep['date_range'][0]} ~ {rep['date_range'][1]}")
    lines.append("\n## 노선별 요약\n")
    lines.append("| 노선 | 오늘 가격 | 1주 평균 | 2주 평균 | 1달 평균 | 가장 싼 예매 구간 | 최저가(날짜, 출발 n일 전) |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in rep["routes"].values():
        w, lt, cur = r["windows"], r["lead_time"], r["current"]
        if not cur:
            lines.append(f"| {r['label']} | 데이터 없음 | | | | | |")
            continue
        cb, cd = lt["cheapest_bucket"], lt["cheapest_day"]
        lines.append(
            f"| {r['label']} | {won(cur['price'])} | {won(w['1주']['mean'])} | {won(w['2주']['mean'])} | {won(w['1달']['mean'])}"
            f" | {cb['bucket']} (평균 {won(cb['mean'])}) | {won(cd['price'])} ({cd['date']}, {cd['days_before']}일 전) |"
        )
    lines.append("\n## 인천 vs 청주\n")
    lines.append("| 목적지 | 인천 평균 | 청주 평균 | 차이(청주-인천) | 청주가 더 싼 날 | 직항 관측일(인천/청주) |")
    lines.append("|---|---|---|---|---|---|")
    for dest, c in rep["compare"].items():
        name = DESTINATIONS[dest][0]
        ns = c["nonstop_days"]
        if not c["n_days"]:
            lines.append(f"| {name} | | | 비교 불가 | | {ns['ICN']}/{ns['CJJ']} |")
            continue
        lines.append(
            f"| {name} | {won(c['icn_mean'])} | {won(c['cjj_mean'])} | {c['mean_diff_cjj_minus_icn']:+,}원 ({c['mean_diff_pct']:+.1f}%)"
            f" | {c['cjj_cheaper_days']}/{c['n_days']}일 | {ns['ICN']}/{ns['CJJ']} |"
        )
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--metric", choices=["price", "nonstop_price"], default="price")
    args = p.parse_args()
    db_path, _, _ = paths_for(args.synthetic)
    rep = build_report(db.connect(db_path), args.metric)
    out = ensure_dir(OUTPUT_DIR / ("final2_synthetic" if args.synthetic else "final2"))
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    md = report_markdown(rep)
    (out / "report.md").write_text(md)
    print(md)
    print(f"저장: {out / 'report.md'}, {out / 'report.json'}")


if __name__ == "__main__":
    main()
