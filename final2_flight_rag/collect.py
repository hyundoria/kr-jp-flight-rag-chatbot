"""매일 1회 실행하는 수집기 (SerpApi Skyscanner Flights 엔진).

실행:
    # 0) API 키: 저장소 루트 .env 에 SERPAPI_API_KEY=...
    uv run python -m final2_flight_rag.collect --check            # 남은 검색 수 확인 (검색 횟수 차감 없음)
    uv run python -m final2_flight_rag.collect --resolve-places   # 처음 한 번: 공항/도시의 스카이스캐너 장소 ID 찾기 (최대 6회 차감)
    uv run python -m final2_flight_rag.collect                    # 매일: 8개 노선 조회 (8회 차감)

    # 개발용 합성 데이터 (API 호출 없음, data/final2_synthetic/ 에 따로 저장)
    uv run python -m final2_flight_rag.collect --synthetic --start 2026-12-16 --end 2027-02-09

예산 규칙
- 같은 날 같은 노선은 한 번만 조회한다 (이미 있으면 건너뜀).
- 하루 DAILY_CALL_CAP, 월 MONTHLY_CALL_CAP, SerpApi가 알려주는 남은 검색 수 중 하나라도 다 쓰면 멈춘다.
- 실패해도 재시도하지 않는다 (재시도하면 월 한도를 넘을 수 있음). 실패는 status=error로 기록된다.
"""
import argparse
import json
import math
import os
import sys
from datetime import date, datetime, timedelta

import requests

from common import ROOT
from final2_flight_rag import db
from final2_flight_rag.config import (
    DAILY_CALL_CAP, KST, MARKET, MONTHLY_CALL_CAP, OUTBOUND_DATE, PLACE_QUERIES, PLACES_PATH, RETURN_DATE, ROUTES, Route, paths_for,
)
from final2_flight_rag.parse import parse_history, parse_offers, summarize

SERPAPI_URL = "https://serpapi.com/search.json"
ACCOUNT_URL = "https://serpapi.com/account.json"  # 조회해도 검색 횟수가 차감되지 않는다


def load_api_key() -> str:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    key = os.environ.get("SERPAPI_API_KEY")
    if not key:
        sys.exit(f"SERPAPI_API_KEY가 없습니다. {ROOT / '.env'} 에 SERPAPI_API_KEY=... 를 넣어 주세요.")
    return key


def account_info(key: str) -> dict:
    r = requests.get(ACCOUNT_URL, params={"api_key": key}, timeout=30)
    r.raise_for_status()
    return r.json()


def serpapi_get(params: dict, key: str) -> dict:
    try:
        r = requests.get(SERPAPI_URL, params=params | {"api_key": key}, timeout=120)
        data = r.json()
        if r.status_code != 200 and "error" not in data:
            data["error"] = f"HTTP {r.status_code}"
        return data
    except (requests.RequestException, ValueError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------
# 장소 ID (처음 한 번)
# ---------------------------------------------------------------------------
def resolve_places(key: str) -> dict:
    places = json.loads(PLACES_PATH.read_text()) if PLACES_PATH.exists() else {}
    for k, (query, want_type, code_field, code) in PLACE_QUERIES.items():
        if k in places:
            print(f"[skip] {k}: 이미 있음 ({places[k]['name']}, id={places[k]['id']})")
            continue
        resp = serpapi_get({"engine": "skyscanner_autocomplete", "q": query, "type": "flights", **{m: MARKET[m] for m in ("gl", "hl")}}, key)
        sugg = resp.get("suggestions") or []
        match = next((s for s in sugg if s.get("type") == want_type and s.get(code_field) == code), None)
        if match is None:
            cands = [(s.get("type"), s.get("code"), s.get("iata_code"), s.get("name"), s.get("id")) for s in sugg[:8]]
            print(f"[fail] {k}: '{query}'에서 {want_type} {code}를 찾지 못함. error={resp.get('error')} 후보={cands}")
            continue
        places[k] = {"id": match["id"], "name": match.get("name"), "type": match.get("type"), "code": match.get(code_field)}
        print(f"[ok] {k}: {match.get('name')} ({match.get('type')}) id={match['id']}")
    PLACES_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLACES_PATH.write_text(json.dumps(places, ensure_ascii=False, indent=1))
    return places


def load_places() -> dict:
    if not PLACES_PATH.exists():
        sys.exit("장소 ID가 없습니다. 먼저 실행: python -m final2_flight_rag.collect --resolve-places")
    places = json.loads(PLACES_PATH.read_text())
    missing = [k for k in PLACE_QUERIES if k not in places]
    if missing:
        sys.exit(f"장소 ID가 없는 항목: {missing}. --resolve-places를 다시 실행하거나 {PLACES_PATH}를 직접 채워 주세요.")
    return places


# ---------------------------------------------------------------------------
# 항공권 조회
# ---------------------------------------------------------------------------
def search_params(route: Route, outbound: date, ret: date, places: dict) -> dict:
    return {
        "engine": "skyscanner_flights",
        "departure_id": places[route.origin]["id"],
        "arrival_id": places[route.dest]["id"],
        "outbound_date": outbound.isoformat(),
        "return_date": ret.isoformat(),  # 있으면 왕복
        "adults": 1,
        "travel_class": 1,  # 일반석
        "sort_by": "cheapest",  # 최저가가 응답에 반드시 들어오도록
        **MARKET,
    }


def save_and_store(conn, raw_dir, route: Route, outbound: date, ret: date, resp: dict, collected_at: datetime, synthetic: bool) -> dict:
    cdate = collected_at.date().isoformat()
    raw_path = raw_dir / cdate / f"{route.origin}-{route.dest}_{outbound:%Y%m%d}-{ret:%Y%m%d}.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps(resp, ensure_ascii=False, indent=1))  # 원본 보관: 나중에 다시 파싱할 수 있게

    offers = parse_offers(resp)
    row = {
        "collected_date": cdate,
        "collected_at": collected_at.isoformat(timespec="seconds"),
        "origin": route.origin,
        "dest": route.dest,
        "outbound_date": outbound.isoformat(),
        "return_date": ret.isoformat(),
        **summarize(resp, offers),
        "raw_path": str(raw_path),
        "synthetic": int(synthetic),
    }
    db.insert_search(conn, row, offers, parse_history(resp))
    return row


def collect_today(outbound: date = OUTBOUND_DATE, ret: date = RETURN_DATE) -> int:
    key = load_api_key()
    places = load_places()
    db_path, raw_dir, _ = paths_for(synthetic=False)
    conn = db.connect(db_path)
    now = datetime.now(KST)
    cdate = now.date().isoformat()
    if now.date() >= outbound:
        print(f"출발일({outbound}) 이후라 수집할 것이 없습니다.")
        return 0

    try:
        acc = account_info(key)
        left = acc.get("total_searches_left", acc.get("plan_searches_left"))
        print(f"SerpApi 남은 검색 수: {left} (이번 달 사용: {acc.get('this_month_usage')})")
    except requests.RequestException as e:
        left = None
        print(f"계정 정보 조회 실패(계속 진행): {e}")

    n_ok = n_fail = 0
    for route in ROUTES:
        if db.already_collected(conn, cdate, route.origin, route.dest, outbound.isoformat(), ret.isoformat()):
            print(f"[skip] {route.label}: 오늘 이미 수집함")
            continue
        day_used, month_used = db.calls_used(conn, cdate)
        if day_used >= DAILY_CALL_CAP or month_used >= MONTHLY_CALL_CAP or (left is not None and left <= 0):
            print(f"[stop] 호출 한도 도달 (오늘 {day_used}/{DAILY_CALL_CAP}, 이번 달 {month_used}/{MONTHLY_CALL_CAP}, 남은 검색 {left})")
            break
        resp = serpapi_get(search_params(route, outbound, ret, places), key)
        if left is not None:
            left -= 1
        row = save_and_store(conn, raw_dir, route, outbound, ret, resp, datetime.now(KST), synthetic=False)
        ok = row["status"] == "ok"
        n_ok += ok
        n_fail += not ok
        if ok and row["currency"] != "KRW":
            print(f"  ⚠️ 응답 통화가 {row['currency']}입니다 (KRW 아님). 가격 비교 전에 확인이 필요합니다.")
        msg = f"최저 {row['lowest_price']:,} / 왕복 직항 최저 {row['nonstop_price'] or '-'} / 일정 {row['n_offers']}개" if ok else row["error"]
        print(f"[{row['status']}] {route.label}: {msg}")
    print(f"완료: 성공 {n_ok}, 실패/결과없음 {n_fail}")
    return 0 if n_fail == 0 else 1


# ---------------------------------------------------------------------------
# 합성 데이터: API 키 없이 파이프라인 전체(파싱 -> DB -> 통계 -> RAG)를 검증하기 위한 가짜 응답 생성기.
# 실제 데이터와 경로가 다르고(searches.synthetic=1), 챗봇 문서에도 "합성 데이터"라고 표시된다.
# ---------------------------------------------------------------------------
SYNTH_BASE = {"TYO": 330_000, "NGO": 300_000, "CTS": 420_000, "KIX": 280_000}
SYNTH_ARRIVAL = {"TYO": ["NRT", "HND"], "NGO": ["NGO"], "CTS": ["CTS"], "KIX": ["KIX"]}
SYNTH_AIRLINES = {
    "ICN": [("대한항공", "KE", 1.45), ("아시아나항공", "OZ", 1.35), ("제주항공", "7C", 1.0), ("티웨이항공", "TW", 0.97), ("진에어", "LJ", 1.02)],
    "CJJ": [("에어로케이", "RF", 0.95), ("제주항공", "7C", 1.05), ("대한항공", "KE", 1.5)],
}
SYNTH_AGENTS = ["항공사 직접", "트립닷컴", "마이리얼트립", "인터파크 투어"]


def synthetic_response(route: Route, outbound: date, ret: date, collected: date, rng) -> dict:
    lead = (outbound - collected).days
    # 출발 약 45일 전 이후로 출발이 가까워질수록 오르는 곡선 + 주간 변동 + 잡음
    curve = 1.0 + 0.0004 * max(0, 45 - lead) ** 1.6 + 0.0015 * max(0, lead - 60)
    weekly = 1.0 + 0.03 * math.sin(2 * math.pi * collected.toordinal() / 7)
    origin_factor = 1.0 if route.origin == "ICN" else 1.06
    base = SYNTH_BASE[route.dest] * curve * weekly * origin_factor
    connecting = route.origin == "CJJ" and route.dest in ("NGO", "CTS")  # 청주발 나고야/삿포로는 경유만 있다고 가정
    its = []
    for i, (name, code, mult) in enumerate(SYNTH_AIRLINES[route.origin]):
        stops = 1 if connecting or (code == "KE" and route.origin == "CJJ") else 0
        price = float(round(base * mult * (1 + rng.normal(0, 0.03)) * (1.2 if stops else 1), -2))
        arr = SYNTH_ARRIVAL[route.dest][i % len(SYNTH_ARRIVAL[route.dest])]

        def leg(dep_id, arr_id, day, n):
            segs = [{"flight_number": f"{code} {n + k}"} for k in range(stops + 1)]
            return {"departure_airport": {"id": dep_id, "time": f"{day} {7 + i:02d}:30"}, "arrival_airport": {"id": arr_id, "time": f"{day} {11 + i:02d}:50"},
                    "duration": 140 + 200 * stops, "stops": stops, "airlines": [{"name": name, "code": code}], "flights": segs}

        agents = rng.choice(SYNTH_AGENTS, size=2, replace=False)
        its.append({
            "price": price,
            "legs": [leg(route.origin, arr, outbound, 100 + 2 * i), leg(arr, route.origin, ret, 101 + 2 * i)],
            "total_duration": 2 * (140 + 200 * stops),
            "booking_options": [{"agent": str(agents[0]), "price": price}, {"agent": str(agents[1]), "price": price * 1.03}],
        })
    its.sort(key=lambda x: x["price"])
    return {
        "search_metadata": {"id": f"synthetic-{route.origin}-{route.dest}-{collected}", "status": "Success"},
        "search_parameters": {"engine": "skyscanner_flights", "currency": "KRW"},
        "search_information": {"total_results": len(its)},
        "itineraries": its,
    }


def collect_synthetic(start: date, end: date, seed: int = 42):
    import numpy as np

    rng = np.random.default_rng(seed)
    db_path, raw_dir, _ = paths_for(synthetic=True)
    if db_path.exists():
        db_path.unlink()  # 매번 새로 만든다 (재현 가능)
    conn = db.connect(db_path)
    d, n = start, 0
    while d <= end and d < OUTBOUND_DATE:
        at = datetime.combine(d, datetime.min.time(), KST).replace(hour=9)
        for route in ROUTES:
            resp = synthetic_response(route, OUTBOUND_DATE, RETURN_DATE, d, rng)
            save_and_store(conn, raw_dir, route, OUTBOUND_DATE, RETURN_DATE, resp, at, synthetic=True)
            n += 1
        d += timedelta(days=1)
    print(f"합성 데이터 {n}건 생성 -> {db_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="SerpApi 남은 검색 수와 DB 사용량만 출력 (검색 횟수 차감 없음)")
    p.add_argument("--resolve-places", action="store_true", help="스카이스캐너 장소 ID 찾기 (처음 한 번, 최대 6회 차감)")
    p.add_argument("--synthetic", action="store_true", help="개발용 합성 데이터 생성 (API 호출 없음)")
    p.add_argument("--start", type=date.fromisoformat, default=date(2026, 12, 16))
    p.add_argument("--end", type=date.fromisoformat, default=OUTBOUND_DATE - timedelta(days=1))
    args = p.parse_args()

    if args.synthetic:
        collect_synthetic(args.start, args.end)
        return 0
    if args.check:
        acc = account_info(load_api_key())
        conn = db.connect(paths_for(False)[0])
        day, month = db.calls_used(conn, datetime.now(KST).date().isoformat())
        keys = ("plan_name", "searches_per_month", "plan_searches_left", "total_searches_left", "this_month_usage")
        print(json.dumps({k: acc.get(k) for k in keys}, ensure_ascii=False))
        print(f"DB 기준 사용: 오늘 {day}/{DAILY_CALL_CAP}, 이번 달 {month}/{MONTHLY_CALL_CAP}")
        print(f"장소 ID: {'있음' if PLACES_PATH.exists() else '없음 (--resolve-places 필요)'}")
        return 0
    if args.resolve_places:
        places = resolve_places(load_api_key())
        return 0 if all(k in places for k in PLACE_QUERIES) else 1
    return collect_today()


if __name__ == "__main__":
    sys.exit(main())
