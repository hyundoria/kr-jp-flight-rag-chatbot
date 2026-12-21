#!/usr/bin/env python3
"""baenggipyo 실시간 항공권 조회 CLI 도구 (Qwen Tool Call 백엔드).

- `.venv-llm`(Qwen/RAG/FastAPI)에서 서브프로세스 JSON IPC로 호출해
  baenggipyo 전용 uv 환경(`/root/.local/share/uv/tools/baenggipyo/bin/python`)과
  의존성 충돌 없이 실시간 항공편(최대 40편, 출발·도착 시각/편명/수하물/판매처)을 반환한다.
- skyscanner.md 규약 준수: browser_url 의 HTML 을 직접 HTTP 요청하지 않으며
  baenggipyo 의 공식 BrowserTransport API 만 사용한다.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

from baenggipyo.providers.naver.api.client import NaverClient
from baenggipyo.providers.naver.service.common import (
    NaverFlightConditions,
    NaverLeg,
    NaverLocation,
)
from baenggipyo.providers.naver.service.flight import search_flights as naver_search_flights
from baenggipyo.providers.skyscanner.api.client import SkyscannerClient
from baenggipyo.providers.skyscanner.service.common import SkyscannerLeg, SkyscannerPlace
from baenggipyo.providers.skyscanner.service.flight import (
    SkyscannerFlightConditions,
    search_flights as skyscanner_search_flights,
)

KST = dt.timezone(dt.timedelta(hours=9))


def _load_place(db_path: Path, source: str, code: str) -> str | None:
    conn = sqlite3.connect(db_path, timeout=15)
    try:
        row = conn.execute(
            "SELECT place_json FROM places_cache WHERE source=? AND code=? AND status='ok'",
            (source, code),
        ).fetchone()
        return row[0] if row and row[0] else None
    finally:
        conn.close()


def _extract_journey(journeys: list[Any], idx: int) -> dict[str, Any]:
    if not journeys or idx >= len(journeys):
        return {
            "airlines": None,
            "flights": None,
            "dep_at": None,
            "arr_at": None,
            "duration_min": None,
            "stops": None,
        }
    j = journeys[idx]
    airlines: list[str] = []
    flights: list[str] = []
    for seg in getattr(j, "segments", []) or []:
        al = getattr(seg, "airline", None)
        if al and al not in airlines:
            airlines.append(al)
        fn = getattr(seg, "flight_number", None)
        if fn and fn not in flights:
            flights.append(fn)
    return {
        "airlines": ", ".join(airlines) if airlines else None,
        "flights": ", ".join(flights) if flights else None,
        "dep_at": getattr(j, "departure_at", None),
        "arr_at": getattr(j, "arrival_at", None),
        "duration_min": getattr(j, "duration_minutes", None),
        "stops": getattr(j, "stops", None),
    }


def _normalize_itineraries(itins: list[Any], adults: int) -> list[dict[str, Any]]:
    rows = []
    for it in itins:
        if getattr(it, "total_price_krw", None) is None:
            continue
        out_j = _extract_journey(getattr(it, "journeys", []), 0)
        in_j = _extract_journey(getattr(it, "journeys", []), 1)
        per_ad = getattr(it, "price_per_adult_krw", None)
        if per_ad is None:
            per_ad = int(round(it.total_price_krw / max(1, adults)))
        rows.append(
            {
                "total_price_krw": int(it.total_price_krw),
                "price_per_adult_krw": int(per_ad),
                "card_price_krw": getattr(it, "card_discount_price_per_adult_krw", None),
                "card_name": getattr(it, "card_discount_name", None),
                "cheapest_seller": getattr(it, "cheapest_seller", None),
                "baggage_included": getattr(it, "baggage_included", None),
                "out_airlines": out_j["airlines"],
                "out_flights": out_j["flights"],
                "out_dep_at": out_j["dep_at"],
                "out_arr_at": out_j["arr_at"],
                "in_airlines": in_j["airlines"],
                "in_flights": in_j["flights"],
                "in_dep_at": in_j["dep_at"],
                "in_arr_at": in_j["arr_at"],
            }
        )
    rows.sort(key=lambda x: x["total_price_krw"])
    return rows


def search_live(
    *,
    db_path: Path,
    origin: str,
    dest: str,
    dep_date: str,
    ret_date: str | None,
    adults: int = 1,
    limit: int = 40,
    source: str = "auto",
) -> dict[str, Any]:
    order = ["skyscanner", "naver"] if source == "auto" else [source]
    errors: list[str] = []

    for src in order:
        t0 = time.monotonic()
        try:
            if src == "skyscanner":
                p_o = _load_place(db_path, "skyscanner", origin)
                p_d = _load_place(db_path, "skyscanner", dest)
                if not p_o or not p_d:
                    errors.append(f"skyscanner: places_cache missing ({origin}/{dest})")
                    continue
                orig_p = SkyscannerPlace.model_validate_json(p_o)
                dest_p = SkyscannerPlace.model_validate_json(p_d)
                legs = [SkyscannerLeg(origin=orig_p, destination=dest_p, date=dep_date)]
                if ret_date:
                    legs.append(SkyscannerLeg(origin=dest_p, destination=orig_p, date=ret_date))
                sc = SkyscannerClient()
                try:
                    res = skyscanner_search_flights(
                        sc,
                        legs,
                        conditions=SkyscannerFlightConditions(adults=adults, direct=True),
                        limit=limit,
                    )
                finally:
                    try:
                        sc.close()
                    except Exception:
                        pass
                itins = _normalize_itineraries(res.itineraries, adults)
                return {
                    "ok": True,
                    "source": "skyscanner",
                    "fetched_at": dt.datetime.now(KST).isoformat(timespec="seconds"),
                    "seconds": round(time.monotonic() - t0, 2),
                    "total_count": res.search.total_count,
                    "browser_url": res.search.url,
                    "itineraries": itins,
                }
            else:
                p_o = _load_place(db_path, "naver", origin)
                p_d = _load_place(db_path, "naver", dest)
                if not p_o or not p_d:
                    errors.append(f"naver: places_cache missing ({origin}/{dest})")
                    continue
                orig_l = NaverLocation.model_validate_json(p_o)
                dest_l = NaverLocation.model_validate_json(p_d)
                legs = [NaverLeg(origin=orig_l, destination=dest_l, date=dep_date)]
                if ret_date:
                    legs.append(NaverLeg(origin=dest_l, destination=orig_l, date=ret_date))
                nc = NaverClient()
                try:
                    res = naver_search_flights(
                        nc,
                        legs,
                        conditions=NaverFlightConditions(adults=adults, direct=True, card_benefit=True),
                        limit=limit,
                    )
                finally:
                    try:
                        nc.close()
                    except Exception:
                        pass
                itins = _normalize_itineraries(res.itineraries, adults)
                return {
                    "ok": True,
                    "source": "naver",
                    "fetched_at": dt.datetime.now(KST).isoformat(timespec="seconds"),
                    "seconds": round(time.monotonic() - t0, 2),
                    "total_count": res.search.total_count,
                    "browser_url": res.search.url,
                    "itineraries": itins,
                }
        except Exception as e:
            errors.append(f"{src}: {type(e).__name__}: {str(e)[:180]}")

    return {
        "ok": False,
        "source": None,
        "fetched_at": dt.datetime.now(KST).isoformat(timespec="seconds"),
        "errors": errors,
        "itineraries": [],
    }


def main():
    ap = argparse.ArgumentParser(description="baenggipyo live flight search JSON tool")
    ap.add_argument("--db", type=Path, default=Path("data/baenggipyo/baenggipyo.db"))
    ap.add_argument("--origin", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--dep", required=True)
    ap.add_argument("--ret", default=None)
    ap.add_argument("--adults", type=int, default=1)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--source", default="auto", choices=["auto", "skyscanner", "naver"])
    a = ap.parse_args()

    out = search_live(
        db_path=a.db,
        origin=a.origin.upper(),
        dest=a.dest.upper(),
        dep_date=a.dep,
        ret_date=a.ret,
        adults=a.adults,
        limit=a.limit,
        source=a.source,
    )
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
