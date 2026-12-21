"""SerpApi Skyscanner Flights 응답(JSON) -> DB 행으로 변환.

응답 구조(필요한 부분만):
{
  "search_metadata":    {"id": "...", "status": "Success" | "Error"},
  "search_parameters":  {"currency": "KRW", ...},
  "search_information": {"total_results": 732},
  "itineraries": [
    {"price": 312000.0,                         # 승객 전체, 왕복 총액
     "legs": [                                   # [가는 편, 오는 편]
        {"departure_airport": {"id": "ICN", "time": "2027-02-10 08:00"},
         "arrival_airport":   {"id": "NRT", "time": "2027-02-10 10:20"},
         "duration": 140, "stops": 0,
         "airlines": [{"name": "Korean Air", "code": "KE"}],
         "flights":  [{"flight_number": "KE 703", ...}]},
        {...}],
     "total_duration": 290,
     "booking_options": [{"agent": "대한항공", "price": 312000.0, ...}]},
    ...],
  "error": "..."   # 실패 시
}
"""


def _leg_airlines(leg: dict) -> list[str]:
    return [a.get("name", "") for a in leg.get("airlines") or []]


def parse_offers(resp: dict) -> list[dict]:
    offers = []
    for rank, it in enumerate(resp.get("itineraries") or []):
        legs = it.get("legs") or []
        if not legs or it.get("price") is None:
            continue
        priced = [b for b in it.get("booking_options") or [] if b.get("price") is not None]
        best_agent = min(priced, key=lambda b: b["price"])["agent"] if priced else None
        out_leg = legs[0]
        offers.append(
            {
                "rank": rank,
                "price": int(round(float(it["price"]))),
                "agent": best_agent,
                "airlines": ", ".join(dict.fromkeys(n for leg in legs for n in _leg_airlines(leg))),
                "flight_numbers": " / ".join(", ".join(f.get("flight_number", "") for f in leg.get("flights") or []) for leg in legs),
                "stops": max(int(leg.get("stops") or 0) for leg in legs),
                "total_duration": it.get("total_duration"),
                "depart_time": out_leg.get("departure_airport", {}).get("time"),
                "arrive_time": out_leg.get("arrival_airport", {}).get("time"),
                "arrival_airport": out_leg.get("arrival_airport", {}).get("id"),
            }
        )
    return offers


def parse_history(resp: dict) -> list[tuple[str, int]]:
    """스카이스캐너 엔진 응답에는 가격 이력이 없다. (다른 소스를 붙일 때를 위해 자리만 둔다)"""
    return []


def summarize(resp: dict, offers: list[dict]) -> dict:
    """searches 테이블에 들어갈 요약 값."""
    prices = [o["price"] for o in offers]
    nonstop = [o["price"] for o in offers if o["stops"] == 0]
    meta = resp.get("search_metadata") or {}
    if offers:
        status = "ok"
    elif resp.get("error") or meta.get("status") == "Error":
        status = "error"
    else:
        status = "empty"
    return {
        "status": status,
        "error": resp.get("error"),
        "serpapi_id": meta.get("id"),
        "lowest_price": min(prices) if prices else None,
        "nonstop_price": min(nonstop) if nonstop else None,
        "currency": (resp.get("search_parameters") or {}).get("currency"),
        "total_results": (resp.get("search_information") or {}).get("total_results"),
        "n_offers": len(offers),
    }
