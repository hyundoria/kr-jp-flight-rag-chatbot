#!/usr/bin/env python3
"""상주(Warm) baenggipyo 브라우저 워커 HTTP 서버 (127.0.0.1:8765).

- 매 실시간 Tool Call 마다 Chromium 세션을 새로 띄우면 ~25~30초가 걸리는 문제를 해결하기 위해,
  단일 `SkyscannerClient()`(BrowserTransport) 세션을 메모리에 상주시켜 두고 로컬 HTTP로 요청을 처리한다.
- skyscanner.md 규약 준수: browser_url HTML 직접 요청 금지, baenggipyo 공식 API만 사용.
- 실행:
    /root/.local/share/uv/tools/baenggipyo/bin/python -m final2_flight_rag.live_flight_worker --port 8765
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from baenggipyo.providers.skyscanner.api.client import SkyscannerClient
from baenggipyo.providers.skyscanner.service.common import SkyscannerLeg, SkyscannerPlace
from baenggipyo.providers.skyscanner.service.flight import (
    SkyscannerFlightConditions,
    search_flights as skyscanner_search_flights,
)

from final2_flight_rag.live_flight_tool import KST, _load_place, _normalize_itineraries

LOCK = threading.Lock()
STATE: dict[str, Any] = {
    "db_path": Path("data/baenggipyo/baenggipyo.db"),
    "sc": None,
    "started_at": dt.datetime.now(KST).isoformat(timespec="seconds"),
    "requests": 0,
}


def _get_skyscanner() -> SkyscannerClient:
    if STATE["sc"] is None:
        STATE["sc"] = SkyscannerClient()
    return STATE["sc"]


def _reset_skyscanner() -> None:
    sc = STATE.get("sc")
    STATE["sc"] = None
    if sc is not None:
        try:
            sc.close()
        except Exception:
            pass


def _run_search(origin: str, dest: str, dep: str, ret: str | None, adults: int, limit: int) -> dict[str, Any]:
    db_path: Path = STATE["db_path"]
    p_o = _load_place(db_path, "skyscanner", origin)
    p_d = _load_place(db_path, "skyscanner", dest)
    if not p_o or not p_d:
        return {"ok": False, "source": None, "errors": [f"places_cache missing ({origin}/{dest})"], "itineraries": []}

    orig_p = SkyscannerPlace.model_validate_json(p_o)
    dest_p = SkyscannerPlace.model_validate_json(p_d)
    legs = [SkyscannerLeg(origin=orig_p, destination=dest_p, date=dep)]
    if ret:
        legs.append(SkyscannerLeg(origin=dest_p, destination=orig_p, date=ret))

    t0 = time.monotonic()
    with LOCK:
        STATE["requests"] += 1
        last_err = None
        for attempt in range(2):
            try:
                sc = _get_skyscanner()
                res = skyscanner_search_flights(
                    sc,
                    legs,
                    conditions=SkyscannerFlightConditions(adults=adults, direct=True),
                    limit=limit,
                )
                itins = _normalize_itineraries(res.itineraries, adults)
                return {
                    "ok": True,
                    "source": "skyscanner",
                    "warm_worker": True,
                    "fetched_at": dt.datetime.now(KST).isoformat(timespec="seconds"),
                    "seconds": round(time.monotonic() - t0, 2),
                    "total_count": res.search.total_count,
                    "browser_url": res.search.url,
                    "itineraries": itins,
                }
            except Exception as e:
                last_err = f"{type(e).__name__}: {str(e)[:180]}"
                _reset_skyscanner()
                if attempt == 1:
                    break
        return {
            "ok": False,
            "source": None,
            "warm_worker": True,
            "fetched_at": dt.datetime.now(KST).isoformat(timespec="seconds"),
            "errors": [last_err or "unknown error"],
            "itineraries": [],
        }


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "warm": STATE["sc"] is not None,
                    "started_at": STATE["started_at"],
                    "requests": STATE["requests"],
                },
            )
            return
        if parsed.path == "/search":
            qs = parse_qs(parsed.query)
            origin = (qs.get("origin") or [""])[0].upper()
            dest = (qs.get("dest") or [""])[0].upper()
            dep = (qs.get("dep") or [""])[0]
            ret = (qs.get("ret") or [None])[0] or None
            adults = int((qs.get("adults") or ["1"])[0])
            limit = int((qs.get("limit") or ["40"])[0])
            if not (origin and dest and dep):
                self._send_json(400, {"ok": False, "errors": ["origin, dest, dep required"]})
                return
            out = _run_search(origin, dest, dep, ret, adults, limit)
            self._send_json(200 if out.get("ok") else 502, out)
            return
        self._send_json(404, {"ok": False, "errors": ["not found"]})

    def log_message(self, fmt: str, *args: Any) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Warm baenggipyo browser worker")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--db", type=Path, default=Path("data/baenggipyo/baenggipyo.db"))
    ap.add_argument("--warmup", action="store_true", help="시작 시 스카이스캐너 브라우저 세션 미리 기동")
    a = ap.parse_args()

    STATE["db_path"] = a.db
    if a.warmup:
        t0 = time.monotonic()
        with LOCK:
            _get_skyscanner()
        print(f"[live_flight_worker] Skyscanner warm session ready ({time.monotonic() - t0:.1f}s)", flush=True)

    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"[live_flight_worker] listening on http://{a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _reset_skyscanner()
        srv.server_close()


if __name__ == "__main__":
    main()
