"""통계 리포트 -> RAG 검색용 문서(짧은 한국어 텍스트) 목록.

문서 하나가 "질문 하나에 답할 수 있는 근거 단위"가 되도록 나눈다.
- method     : 데이터를 어떻게 모았는지, 한계 (합성 데이터 여부 포함)
- summary    : 노선별 현재 가격, 1주/2주/1달 통계
- lead_time  : 노선별 출발까지 남은 기간 구간별 평균 -> "언제 사야 싸?"
- weekly     : 노선별 주 단위 평균/최저 (+ 2주, 월 단위)
- daily      : 노선별 월마다 일별 가격 목록 -> "1월 3일 가격은?"
- compare    : 목적지별 인천 vs 청주 비교
"""
import pandas as pd

from final2_flight_rag.config import DESTINATIONS, ORIGINS, Route
from final2_flight_rag.stats import won


def _doc(doc_id: str, title: str, text: str, **meta) -> dict:
    return {"id": doc_id, "title": title, "text": f"[{title}]\n{text}", "meta": meta}


def build_documents(rep: dict, obs: pd.DataFrame) -> list[dict]:
    docs = []
    synth = "※ 이 데이터는 개발용 합성(가짜) 데이터이며 실제 가격이 아닙니다.\n" if rep.get("synthetic") else ""
    if not rep.get("routes"):
        return [_doc("method", "데이터 안내", synth + "아직 수집된 가격 데이터가 없습니다.", type="method")]

    trip = f"{rep['outbound_date']} 출발 / {rep['return_date']} 귀국 왕복 (성인 1명, 일반석)"
    docs.append(_doc(
        "method", "데이터 수집 방법과 한계",
        synth
        + f"스카이스캐너 검색 결과를 SerpApi로 매일 오전 9시(한국 시간)에 한 번 조회해 저장했다. 일정은 {trip}으로 고정이다. "
        f"출발 공항은 인천(ICN)과 청주(CJJ), 목적지는 도쿄(나리타·하네다), 나고야, 삿포로, 오사카(간사이)다. "
        f"가격은 그날 검색된 왕복 총액 중 최저가(원)이고, 직항 가격은 가는 편과 오는 편이 모두 직항인 일정의 최저가다. 관측 기간은 {rep['date_range'][0]}부터 {rep['date_range'][1]}까지다. "
        "출발일이 하나뿐이라 다른 날짜나 성수기에는 결과가 다를 수 있고, 관측 범위를 넘는 기간(예: 6개월 전)에 대해서는 말할 수 없다.",
        type="method",
    ))

    for key, r in rep["routes"].items():
        origin, dest = key.split("-")
        label = r["label"]
        cur, w, lt = r["current"], r["windows"], r["lead_time"]
        if not cur:
            docs.append(_doc(f"summary-{key}", f"{label} 요약", synth + f"{label} 노선은 수집된 가격이 없다.", type="summary", origin=origin, dest=dest))
            continue
        lines = [f"{label} {trip} 최근 가격({cur['date']} 기준): {won(cur['price'])}. {cur['verdict']} (관측값 중 {cur['percentile']}%가 이보다 쌌음)"]
        if cur["trend_won_per_day_14d"] is not None:
            lines.append(f"최근 2주 추세: 하루 평균 {cur['trend_won_per_day_14d']:+,}원 변화.")
        for name, d in w.items():
            chg = f", 직전 {name} 대비 평균 {d['change_pct']:+.1f}%" if d.get("change_pct") is not None else ""
            lines.append(f"최근 {name}({d['n']}일) 평균 {won(d['mean'])}, 표준편차 {won(d['std'])}, 최저 {won(d['min'])}({d['min_date']}), 최고 {won(d['max'])}, 중앙값 {won(d['median'])}{chg}.")
        o = r["overall"]
        lines.append(f"전체 관측 {o['n']}일 평균 {won(o['mean'])}, 최저 {won(o['min'])}({o['min_date']}), 최고 {won(o['max'])}.")
        docs.append(_doc(f"summary-{key}", f"{label} 가격 요약 (1주/2주/1달 통계)", synth + "\n".join(lines), type="summary", origin=origin, dest=dest))

        b_lines = [f"{label} {trip}을 출발까지 남은 기간별로 나눈 평균 가격 (관측한 범위: 출발 {lt['observed_days_before_range'][0]}~{lt['observed_days_before_range'][1]}일 전):"]
        for b in lt["buckets"]:
            b_lines.append(f"- {b['bucket']}: 평균 {won(b['mean'])}, 최저 {won(b['min'])}, 전체 평균 대비 {b['vs_overall_pct']:+.1f}% ({b['n']}일)")
        cb, cd = lt["cheapest_bucket"], lt["cheapest_day"]
        b_lines.append(f"가장 싸게 살 수 있었던 시기: {cb['bucket']} (평균 {won(cb['mean'])}). 가장 싼 날은 {cd['date']}(출발 {cd['days_before']}일 전) {won(cd['price'])}.")
        docs.append(_doc(f"lead-{key}", f"{label} 예매 시점별 가격 (몇 주/몇 달 전에 사야 싼가)", synth + "\n".join(b_lines), type="lead_time", origin=origin, dest=dest))

        for unit, periods in r["periods"].items():
            p_lines = [f"{label} {unit} 평균 가격:"] + [f"- {p['start']}부터: 평균 {won(p['mean'])}, 최저 {won(p['min'])} ({p['n']}일)" for p in periods]
            docs.append(_doc(f"period-{key}-{unit}", f"{label} {unit} 평균 가격", synth + "\n".join(p_lines), type="period", origin=origin, dest=dest))

        s = obs[(obs.origin == origin) & (obs.dest == dest)].set_index("date")
        for month, g in s.groupby(s.index.to_period("M")):
            d_lines = [f"{label} {month.year}년 {month.month}월 일별 최저가 (출발까지 남은 일수):"]
            for dt, row in g.iterrows():
                ns = f", 직항 {won(row['nonstop_price'])}" if pd.notna(row.get("nonstop_price")) else ""
                src = "" if row["source"] == "collected" else ", 과거 가격 이력"
                d_lines.append(f"- {dt.date()} ({int(row['days_before'])}일 전): {won(row['price'])}{ns}{src}")
            docs.append(_doc(f"daily-{key}-{month}", f"{label} {month.year}년 {month.month}월 일별 가격", synth + "\n".join(d_lines), type="daily", origin=origin, dest=dest))

    for dest, c in rep["compare"].items():
        name = DESTINATIONS[dest][0]
        ns = c["nonstop_days"]
        ns_txt = f"직항 결과가 있었던 날: 인천 {ns['ICN']}일, 청주 {ns['CJJ']}일" + (" (청주발 직항 없음, 경유편만 검색됨)" if ns["CJJ"] == 0 else "")
        if not c["n_days"]:
            text = f"인천과 청주 출발 {name} 노선을 같은 날 비교할 데이터가 없다. {ns_txt}."
        else:
            cheaper = "청주" if c["mean_diff_cjj_minus_icn"] < 0 else "인천"
            text = (
                f"{name} 왕복({trip})을 같은 날 기준으로 비교하면 인천 출발 평균 {won(c['icn_mean'])}, 청주 출발 평균 {won(c['cjj_mean'])}이다. "
                f"청주가 인천보다 평균 {c['mean_diff_cjj_minus_icn']:+,}원({c['mean_diff_pct']:+.1f}%) 차이로, 평균적으로 {cheaper} 출발이 더 싸다. "
                f"비교한 {c['n_days']}일 중 청주가 더 싼 날은 {c['cjj_cheaper_days']}일이다. {ns_txt}."
            )
        docs.append(_doc(f"compare-{dest}", f"{name}: 인천 출발 vs 청주 출발 가격 비교", synth + text, type="compare", dest=dest))
    return docs


# 질문에서 출발지/목적지 찾기 (검색 결과를 해당 노선 문서로 좁히는 데 쓴다)
ORIGIN_ALIASES = {"ICN": ["인천", "icn"], "CJJ": ["청주", "cjj"]}
DEST_ALIASES = {
    "TYO": ["도쿄", "동경", "나리타", "하네다", "tokyo", "nrt", "hnd", "tyo"],
    "NGO": ["나고야", "주부", "nagoya", "ngo"],
    "CTS": ["삿포로", "치토세", "홋카이도", "sapporo", "cts"],
    "KIX": ["오사카", "간사이", "osaka", "kix"],
}


def detect_route(question: str) -> tuple[list[str], list[str]]:
    q = question.lower()
    origins = [k for k, al in ORIGIN_ALIASES.items() if any(a in q for a in al)]
    dests = [k for k, al in DEST_ALIASES.items() if any(a in q for a in al)]
    return origins, dests


assert set(ORIGIN_ALIASES) == set(ORIGINS) and set(DEST_ALIASES) == set(DESTINATIONS)
_ = Route  # 문서 meta의 origin/dest 값은 Route와 같은 코드 체계를 쓴다
