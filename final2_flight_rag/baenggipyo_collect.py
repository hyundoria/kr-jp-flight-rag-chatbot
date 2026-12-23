"""baenggipyo 기반 네이버 항공권 + 스카이스캐너 통합 데이터 수집기 (cnucomai 서버용).

수집 범위 (인천 ICN, 청주 CJJ ↔ 일본 JP 직항 노선)
- out/OW      : 인천·청주발 → 일본행 편도
- in/OW       : 일본발 → 인천·청주행 편도
- out/RT{3..9}: 인천·청주발 ↔ 일본행 왕복, 2박3일(3) ~ 8박9일(9)

스카이스캐너 주의사항 (docs/development/providers/skyscanner.md 준수)
1. 모든 요청은 baenggipyo 의 BrowserTransport(Chromium + StealthySession)로만 보낸다.
   스카이스캐너는 홈 화면(https://www.skyscanner.co.kr/)을 띄워 둔 채(`browser_stay_on_entry_page`)
   `_px3` 봇 검사 쿠키와 영구 브라우저 기록 폴더(`skyscanner-profile`)를 이어 써야 통과한다.
2. **사이트 HTML 을 직접 HTTP(requests/curl 등)로 절대 받지 않는다.**
   결과 확인용 `search.url` / `itinerary.url` 은 번들 규칙으로 생성된 문자열 그대로 DB 에만 저장하고,
   URL 확인이 필요할 때는 사람이 실제 브라우저로만 연다.
3. 스카이스캐너 가격 달력(`/g/search-intent/v1/pricecalendar`)은 **편도(366일치)만 지원**하므로:
   - 1단계(달력 수집): 네이버는 9종 전체(`out/OW`, `in/OW`, `out/RT3..RT9`) 약 1년치 수집,
     스카이스캐너는 양방향 편도(`out/OW`, `in/OW`) 366일치 수집.
   - 2단계(실시간 항공편 검색 `search_flights`): 네이버와 스카이스캐너 모두 9종 전체
     (`out/OW`, `in/OW`, `out/RT3..RT9` = 2박3일~8박9일) 실제 예매 가능 직항 항공편·가격 수집.
4. 스카이스캐너가 403 차단(`RateLimitedError(reason='blocked'|'cooldown')`)을 반환하면
   baenggipyo 가 건 15분 쿨다운 동안 스카이스캐너 요청을 일절 보내지 않고 네이버만 수집하며,
   CAPTCHA 우회나 강제 재시도는 절대 수행하지 않는다.

실행 환경: baenggipyo 가 설치된 uv tool Python (`/root/.local/share/uv/tools/baenggipyo/bin/python`)

사용 예:
    /root/.local/share/uv/tools/baenggipyo/bin/python -m final2_flight_rag.baenggipyo_collect --smoke
    /root/.local/share/uv/tools/baenggipyo/bin/python -m final2_flight_rag.baenggipyo_collect --once
    /root/.local/share/uv/tools/baenggipyo/bin/python -m final2_flight_rag.baenggipyo_collect --daemon --at 04:00 --now
    /root/.local/share/uv/tools/baenggipyo/bin/python -m final2_flight_rag.baenggipyo_collect --status
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import logging
import math
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from baenggipyo.core.browser import BrowserUnavailableError, EntryStatusError
from baenggipyo.core.errors import (
    AirportAmbiguousError,
    AirportNotFoundError,
    BaenggipyoError,
    RouteNotSupportedError,
)
from baenggipyo.core.ratelimit import RateLimitedError
from baenggipyo.core.schema import built_from_response
from baenggipyo.providers.naver.api.client import NaverClient
from baenggipyo.providers.naver.service.airport import resolve_locations
from baenggipyo.providers.naver.service.calendar import get_calendar as naver_get_calendar
from baenggipyo.providers.naver.service.common import (
    NaverFlightConditions,
    NaverLeg,
    NaverLocation,
)
from baenggipyo.providers.naver.service.explore import explore as naver_explore
from baenggipyo.providers.naver.service.flight import search_flights as naver_search_flights
from baenggipyo.providers.naver.service.price_graph import get_price_history as naver_get_price_history
from baenggipyo.providers.skyscanner.api.client import SkyscannerClient
from baenggipyo.providers.skyscanner.api.request.calendar import (
    SkyscannerSearchIntentPricecalendarV1RequestPayloadModel,
)
from baenggipyo.providers.skyscanner.service.airport import resolve_places
from baenggipyo.providers.skyscanner.service.calendar import PRICE_LEVEL_BY_GROUP
from baenggipyo.providers.skyscanner.service.common import SkyscannerLeg, SkyscannerPlace
from baenggipyo.providers.skyscanner.service.flight import (
    SkyscannerFlightConditions,
    search_flights as skyscanner_search_flights,
)

KST = dt.timezone(dt.timedelta(hours=9), "KST")
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "data" / "baenggipyo"
NAVER_LEGACY_DB = ROOT / "data" / "naver" / "naver.db"

ORIGINS: dict[str, str] = {"ICN": "인천", "CJJ": "청주"}
COUNTRY = "JP"
# 2박3일(3일) ~ 8박9일(9일): 가는 날과 오는 날을 모두 포함한 여행 일수
RT_TRIP_DAYS: list[int] = [3, 4, 5, 6, 7, 8, 9]
PRIORITY_DESTS: tuple[str, ...] = ("NRT", "HND", "KIX", "FUK", "CTS", "NGO", "OKA")
DEFAULT_LEAD_DAYS: tuple[int, ...] = (14, 30, 60)
DEFAULT_HISTORY_LEAD_DAYS: tuple[int, ...] = (7, 14, 30, 45, 60, 90)
DEFAULT_EXTRA_DATES: tuple[str, ...] = ("2027-02-10",)

DISCOVERY_EVERY_DAYS = 7
ROUTE_STALE_DAYS = 14
CLIENT_RECYCLE_CALLS = 35  # 큰 폴링 응답 누적 후 Chromium 메모리를 비우기 위해 주기적으로 세션을 닫고 새로 연다

SCHEMA = """
CREATE TABLE IF NOT EXISTS routes (
    origin     TEXT NOT NULL,
    dest       TEXT NOT NULL,
    city       TEXT,
    first_seen TEXT NOT NULL,
    last_seen  TEXT NOT NULL,
    PRIMARY KEY (origin, dest)
);

CREATE TABLE IF NOT EXISTS places_cache (
    source     TEXT NOT NULL,   -- naver / skyscanner
    code       TEXT NOT NULL,   -- IATA 공항 코드 (ICN, CJJ, NRT ...)
    status     TEXT NOT NULL,   -- ok / not_found
    place_json TEXT,            -- NaverLocation 또는 SkyscannerPlace JSON
    updated_at TEXT NOT NULL,
    PRIMARY KEY (source, code)
);

CREATE TABLE IF NOT EXISTS calendar_prices (
    observed_date  TEXT NOT NULL,   -- 수집일 (KST, YYYY-MM-DD)
    source         TEXT NOT NULL,   -- naver / skyscanner
    origin         TEXT NOT NULL,   -- 한국 공항 (ICN / CJJ)
    dest           TEXT NOT NULL,   -- 일본 공항 (NRT / KIX / FUK ...)
    direction      TEXT NOT NULL,   -- out: 한국→일본, in: 일본→한국
    trip_type      TEXT NOT NULL,   -- OW / RT
    trip_days      INTEGER NOT NULL,-- 편도 0, 왕복 3~9 (2박3일~8박9일)
    departure_date TEXT NOT NULL,   -- 출발일 (YYYY-MM-DD)
    return_date    TEXT,            -- 왕복 귀국일 (YYYY-MM-DD, 편도는 NULL)
    min_price      INTEGER NOT NULL,-- 성인 1인 추정 최저가 (KRW, 원 정수)
    airlines       TEXT,            -- 최저가 항공사 코드 (네이버만, 스카이스캐너는 NULL)
    stops          INTEGER,         -- 경유 수 (네이버 직항=0, 스카이스캐너 달력은 NULL)
    price_level    TEXT,            -- 가격 등급 낮음/보통/높음 (스카이스캐너만, 네이버는 NULL)
    PRIMARY KEY (observed_date, source, origin, dest, direction, trip_type, trip_days, departure_date)
);

CREATE TABLE IF NOT EXISTS flight_searches (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    observed_date            TEXT NOT NULL,   -- 수집일 (KST, YYYY-MM-DD)
    fetched_at               TEXT NOT NULL,   -- KST ISO 시각
    source                   TEXT NOT NULL,   -- naver / skyscanner
    origin                   TEXT NOT NULL,   -- 한국 공항 (ICN / CJJ)
    dest                     TEXT NOT NULL,   -- 일본 공항
    direction                TEXT NOT NULL,   -- out / in
    trip_type                TEXT NOT NULL,   -- OW / RT
    trip_days                INTEGER NOT NULL,-- 편도 0, 왕복 3~9 (2박3일~8박9일)
    departure_date           TEXT NOT NULL,   -- 가는 날 (in/OW 면 일본 출발일)
    return_date              TEXT,            -- 왕복 오는 날 (편도는 NULL)
    direct_only              INTEGER NOT NULL DEFAULT 1,
    adults                   INTEGER NOT NULL DEFAULT 1, -- 성인 탑승 인원 (1~4)
    status                   TEXT NOT NULL,   -- ok / empty / error / blocked
    error_code               TEXT,
    error_message            TEXT,
    lowest_price_krw         INTEGER,         -- 일반 결제수단 기준 최저 총액 (성인 adults명 합계, KRW)
    lowest_price_per_adult_krw INTEGER,       -- 일반 결제수단 기준 성인 1인당 최저가 (KRW)
    lowest_card_krw          INTEGER,         -- 카드 할인가 최저가 (성인 1인당, 네이버 --card 시 있을 때만)
    lowest_card_name         TEXT,
    cheapest_seller          TEXT,
    cheapest_airlines        TEXT,
    total_count              INTEGER,         -- 스카이스캐너 전체 검색 건수 (네이버는 NULL)
    returned_count           INTEGER,
    browser_url              TEXT,            -- 브라우저 확인 전용 URL (절대 직접 HTTP GET 하지 말 것!)
    notes_json               TEXT,
    raw_path                 TEXT,
    seconds                  REAL,
    UNIQUE (observed_date, source, origin, dest, direction, trip_type, trip_days, departure_date, adults)
);

CREATE TABLE IF NOT EXISTS flight_itineraries (
    search_id          INTEGER NOT NULL REFERENCES flight_searches(id) ON DELETE CASCADE,
    rank               INTEGER NOT NULL,
    itinerary_id       TEXT,
    total_price_krw    INTEGER,
    price_per_adult_krw INTEGER,
    card_price_krw     INTEGER,
    card_name          TEXT,
    seller_count       INTEGER,
    cheapest_seller    TEXT,
    baggage_included   INTEGER,         -- 1 / 0 / NULL
    self_transfer      INTEGER,         -- 스카이스캐너 셀프 환승 1 / 0 / NULL
    out_dep_airport    TEXT,
    out_arr_airport    TEXT,
    out_dep_at         TEXT,
    out_arr_at         TEXT,
    out_duration_min   INTEGER,
    out_stops          INTEGER,
    out_airlines       TEXT,
    out_flights        TEXT,
    in_dep_airport     TEXT,
    in_arr_airport     TEXT,
    in_dep_at          TEXT,
    in_arr_at          TEXT,
    in_duration_min    INTEGER,
    in_stops           INTEGER,
    in_airlines        TEXT,
    in_flights         TEXT,
    PRIMARY KEY (search_id, rank)
);

CREATE TABLE IF NOT EXISTS fetch_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    fetched_at     TEXT NOT NULL,
    observed_date  TEXT NOT NULL,
    phase          TEXT NOT NULL,   -- discover / place / calendar / history / search
    source         TEXT NOT NULL,   -- naver / skyscanner
    origin         TEXT,
    dest           TEXT,
    direction      TEXT,
    trip_type      TEXT,
    trip_days      INTEGER,
    departure_date TEXT,
    adults         INTEGER NOT NULL DEFAULT 1,
    ok             INTEGER NOT NULL,
    n_rows         INTEGER,
    seconds        REAL,
    error_code     TEXT,
    error          TEXT
);

CREATE TABLE IF NOT EXISTS price_history_queries (
    fetched_date   TEXT NOT NULL,   -- 백필 조회 수행일 (KST, YYYY-MM-DD)
    source         TEXT NOT NULL,   -- naver
    origin         TEXT NOT NULL,   -- 한국 공항 (ICN / CJJ)
    dest           TEXT NOT NULL,   -- 일본 공항
    direction      TEXT NOT NULL,   -- out / in
    trip_type      TEXT NOT NULL,   -- OW / RT
    trip_days      INTEGER NOT NULL,-- 편도 0, 왕복 3~9 (2박3일~8박9일)
    departure_date TEXT NOT NULL,   -- 여행 출발일 (YYYY-MM-DD)
    return_date    TEXT,            -- 왕복 귀국일 (편도는 NULL)
    period_days    INTEGER NOT NULL,-- 60 (지난 60일)
    server_avg_krw INTEGER,         -- 네이버 제공 60일 평균 최저가
    n_days         INTEGER NOT NULL,-- 가격이 기록된 과거 일수 (0~60)
    raw_path       TEXT,
    PRIMARY KEY (fetched_date, source, origin, dest, direction, trip_type, trip_days, departure_date)
);

CREATE TABLE IF NOT EXISTS price_history_points (
    source         TEXT NOT NULL,   -- naver
    origin         TEXT NOT NULL,   -- 한국 공항 (ICN / CJJ)
    dest           TEXT NOT NULL,   -- 일본 공항
    direction      TEXT NOT NULL,   -- out / in
    trip_type      TEXT NOT NULL,   -- OW / RT
    trip_days      INTEGER NOT NULL,-- 편도 0, 왕복 3~9 (2박3일~8박9일)
    departure_date TEXT NOT NULL,   -- 여행 출발일 (YYYY-MM-DD)
    return_date    TEXT,            -- 왕복 귀국일 (편도는 NULL)
    observed_date  TEXT NOT NULL,   -- 과거 실제 검색일 (YYYY-MM-DD, 지난 60일 중 하루)
    lead_days      INTEGER NOT NULL,-- 출발 며칠 전 가격인지 (departure_date - observed_date)
    lowest_krw     INTEGER NOT NULL,-- 당시 기록된 성인 1인 직항 최저가 (KRW)
    fetched_date   TEXT NOT NULL,   -- 백필 수행일 (YYYY-MM-DD)
    PRIMARY KEY (source, origin, dest, direction, trip_type, trip_days, departure_date, observed_date)
);

CREATE INDEX IF NOT EXISTS idx_cal_lookup
    ON calendar_prices (observed_date, source, origin, dest, direction, trip_type, trip_days);
CREATE INDEX IF NOT EXISTS idx_hist_points
    ON price_history_points (origin, dest, direction, trip_type, trip_days, departure_date, observed_date);
CREATE INDEX IF NOT EXISTS idx_search_lookup
    ON flight_searches (observed_date, source, origin, dest, direction, trip_type, trip_days, departure_date, adults);
CREATE INDEX IF NOT EXISTS idx_search_recent
    ON flight_searches (source, origin, dest, direction, trip_type, trip_days, adults, observed_date);
CREATE INDEX IF NOT EXISTS idx_fetch_date
    ON fetch_log (observed_date, source, phase, ok);

-- 네이버 vs 스카이스캐너 편도 달력 및 스카이스캐너 편도 2장 합산 vs 네이버 왕복(2박3일~8박9일) 비교 뷰
CREATE VIEW IF NOT EXISTS v_calendar_ow_compare AS
SELECT
    n.observed_date,
    n.origin,
    n.dest,
    n.direction,
    n.departure_date,
    n.min_price AS naver_ow_krw,
    s.min_price AS skyscanner_ow_krw,
    (s.min_price - n.min_price) AS diff_sky_minus_naver_krw,
    n.airlines AS naver_airlines,
    s.price_level AS skyscanner_price_level
FROM calendar_prices n
JOIN calendar_prices s
  ON s.observed_date = n.observed_date
 AND s.source = 'skyscanner'
 AND s.origin = n.origin
 AND s.dest = n.dest
 AND s.direction = n.direction
 AND s.trip_type = 'OW'
 AND s.trip_days = 0
 AND s.departure_date = n.departure_date
WHERE n.source = 'naver'
  AND n.trip_type = 'OW'
  AND n.trip_days = 0;

CREATE VIEW IF NOT EXISTS v_flight_search_compare AS
SELECT
    n.observed_date,
    n.origin,
    n.dest,
    n.direction,
    n.trip_type,
    n.trip_days,
    n.departure_date,
    n.return_date,
    n.adults,
    n.lowest_price_krw AS naver_general_krw,
    n.lowest_price_per_adult_krw AS naver_per_adult_krw,
    n.lowest_card_krw AS naver_card_krw,
    n.lowest_card_name AS naver_card_name,
    s.lowest_price_krw AS skyscanner_krw,
    s.lowest_price_per_adult_krw AS skyscanner_per_adult_krw,
    (s.lowest_price_krw - n.lowest_price_krw) AS diff_sky_minus_naver_general_krw,
    (s.lowest_price_per_adult_krw - n.lowest_price_per_adult_krw) AS diff_sky_minus_naver_per_adult_krw,
    (s.lowest_price_per_adult_krw - COALESCE(n.lowest_card_krw, n.lowest_price_per_adult_krw)) AS diff_sky_minus_naver_best_krw,
    s.cheapest_seller AS skyscanner_cheapest_seller,
    n.browser_url AS naver_browser_url,
    s.browser_url AS skyscanner_browser_url
FROM flight_searches n
JOIN flight_searches s
  ON s.observed_date = n.observed_date
 AND s.source = 'skyscanner'
 AND s.origin = n.origin
 AND s.dest = n.dest
 AND s.direction = n.direction
 AND s.trip_type = n.trip_type
 AND s.trip_days = n.trip_days
 AND s.departure_date = n.departure_date
 AND s.adults = n.adults
WHERE n.source = 'naver'
  AND n.status = 'ok'
  AND s.status = 'ok';
"""

log = logging.getLogger("baenggipyo_collect")
DB_LOCK = threading.RLock()


def now_kst() -> dt.datetime:
    return dt.datetime.now(KST)


def today_kst() -> dt.date:
    return now_kst().date()


def _migrate_adults_schema(conn: sqlite3.Connection) -> None:
    """기존 adults 컬럼이 없는 flight_searches / fetch_log 테이블을 무손실 마이그레이션한다."""
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "flight_searches" in tables:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(flight_searches)").fetchall()}
        if "adults" not in cols:
            log.info("DB 마이그레이션 시작: flight_searches 에 adults / lowest_price_per_adult_krw 추가")
            conn.execute("PRAGMA foreign_keys=OFF")
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DROP VIEW IF EXISTS v_flight_search_compare")
                conn.execute("DROP INDEX IF EXISTS idx_search_lookup")
                conn.execute(
                    """
                    CREATE TABLE flight_searches_new (
                        id                         INTEGER PRIMARY KEY AUTOINCREMENT,
                        observed_date              TEXT NOT NULL,
                        fetched_at                 TEXT NOT NULL,
                        source                     TEXT NOT NULL,
                        origin                     TEXT NOT NULL,
                        dest                       TEXT NOT NULL,
                        direction                  TEXT NOT NULL,
                        trip_type                  TEXT NOT NULL,
                        trip_days                  INTEGER NOT NULL,
                        departure_date             TEXT NOT NULL,
                        return_date                TEXT,
                        direct_only                INTEGER NOT NULL DEFAULT 1,
                        adults                     INTEGER NOT NULL DEFAULT 1,
                        status                     TEXT NOT NULL,
                        error_code                 TEXT,
                        error_message              TEXT,
                        lowest_price_krw           INTEGER,
                        lowest_price_per_adult_krw INTEGER,
                        lowest_card_krw            INTEGER,
                        lowest_card_name           TEXT,
                        cheapest_seller            TEXT,
                        cheapest_airlines          TEXT,
                        total_count                INTEGER,
                        returned_count             INTEGER,
                        browser_url                TEXT,
                        notes_json                 TEXT,
                        raw_path                   TEXT,
                        seconds                    REAL,
                        UNIQUE (observed_date, source, origin, dest, direction, trip_type, trip_days, departure_date, adults)
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO flight_searches_new (
                        id, observed_date, fetched_at, source, origin, dest, direction, trip_type, trip_days,
                        departure_date, return_date, direct_only, adults, status, error_code, error_message,
                        lowest_price_krw, lowest_price_per_adult_krw, lowest_card_krw, lowest_card_name,
                        cheapest_seller, cheapest_airlines, total_count, returned_count,
                        browser_url, notes_json, raw_path, seconds
                    )
                    SELECT
                        id, observed_date, fetched_at, source, origin, dest, direction, trip_type, trip_days,
                        departure_date, return_date, direct_only, 1, status, error_code, error_message,
                        lowest_price_krw, lowest_price_krw, lowest_card_krw, lowest_card_name,
                        cheapest_seller, cheapest_airlines, total_count, returned_count,
                        browser_url, notes_json, raw_path, seconds
                    FROM flight_searches
                    """
                )
                conn.execute("DROP TABLE flight_searches")
                conn.execute("ALTER TABLE flight_searches_new RENAME TO flight_searches")
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.execute("PRAGMA foreign_keys=ON")
            fk_errs = conn.execute("PRAGMA foreign_key_check").fetchall()
            if fk_errs:
                raise RuntimeError(f"마이그레이션 후 FK 무결성 오류: {fk_errs[:5]}")
            log.info("DB 마이그레이션 완료: flight_searches 기존 데이터 100% 보존 (adults=1)")

    if "fetch_log" in tables:
        fcols = {r[1] for r in conn.execute("PRAGMA table_info(fetch_log)").fetchall()}
        if "adults" not in fcols:
            conn.execute("ALTER TABLE fetch_log ADD COLUMN adults INTEGER NOT NULL DEFAULT 1")
            conn.commit()


def connect(data_dir: Path, *, init_schema: bool = True) -> sqlite3.Connection:
    data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(data_dir / "baenggipyo.db", timeout=60)
    with DB_LOCK:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=60000")
        conn.execute("PRAGMA foreign_keys=ON")
        if init_schema:
            _migrate_adults_schema(conn)
            conn.executescript(SCHEMA)
    return conn


def log_fetch(
    conn: sqlite3.Connection,
    *,
    observed: str,
    phase: str,
    source: str,
    ok: bool,
    seconds: float,
    n_rows: int | None = None,
    origin: str | None = None,
    dest: str | None = None,
    direction: str | None = None,
    trip_type: str | None = None,
    trip_days: int | None = None,
    departure_date: str | None = None,
    adults: int = 1,
    error_code: str | None = None,
    error: str | None = None,
) -> None:
    with DB_LOCK:
        conn.execute(
            "INSERT INTO fetch_log (fetched_at, observed_date, phase, source, origin, dest, direction, "
            "trip_type, trip_days, departure_date, adults, ok, n_rows, seconds, error_code, error) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                now_kst().isoformat(timespec="seconds"),
                observed,
                phase,
                source,
                origin,
                dest,
                direction,
                trip_type,
                trip_days,
                departure_date,
                int(adults),
                int(ok),
                n_rows,
                round(seconds, 2),
                error_code,
                error[:500] if error else None,
            ),
        )
        conn.commit()


def save_raw(data_dir: Path, observed: str, rel_name: str, payload: Any) -> str:
    path = data_dir / "raw" / observed.replace("-", "") / f"{rel_name}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.write_bytes(gzip.compress(raw_bytes))
    return str(path.relative_to(data_dir))


def trip_jobs_for(origin: str, dest: str, *, skyscanner_calendar_only: bool = False) -> list[dict[str, Any]]:
    """(origin, dest) 노선의 수집 작업 목록 생성.

    - out/OW      : 한국(ICN/CJJ) -> 일본 편도
    - in/OW       : 일본 -> 한국(ICN/CJJ) 편도
    - out/RT{3..9}: 한국 출발 왕복 2박3일(3) ~ 8박9일(9)
    스카이스캐너 가격 달력은 편도만 지원하므로 skyscanner_calendar_only=True 이면 편도 2종만 돌려준다.
    """
    jobs: list[dict[str, Any]] = [
        {"origin": origin, "dest": dest, "direction": "out", "trip_type": "OW", "trip_days": 0},
        {"origin": origin, "dest": dest, "direction": "in", "trip_type": "OW", "trip_days": 0},
    ]
    if not skyscanner_calendar_only:
        for days in RT_TRIP_DAYS:
            jobs.append(
                {"origin": origin, "dest": dest, "direction": "out", "trip_type": "RT", "trip_days": days}
            )
    return jobs


def job_tag(job: dict[str, Any]) -> str:
    kind = f"{job['direction']}_OW" if job["trip_type"] == "OW" else f"out_RT{job['trip_days']}"
    return f"{job['origin']}-{job['dest']}_{kind}"


# ---------------------------------------------------------------- 세션 관리
class SessionPool:
    """baenggipyo NaverClient / SkyscannerClient 수명과 차단 쿨다운을 관리한다."""

    def __init__(self, max_sky_blocks: int = 2, max_naver_timeouts: int = 4):
        self.naver_client: NaverClient | None = None
        self.sky_client: SkyscannerClient | None = None
        self.naver_calls = 0
        self.sky_calls = 0
        self.naver_consec_fails = 0
        self.naver_cooldowns = 0
        self.max_naver_timeouts = max_naver_timeouts
        self.naver_cooldown_until = 0.0
        self.naver_disabled_reason: str | None = None
        self.sky_cooldown_until = 0.0
        self.sky_blocks = 0
        self.max_sky_blocks = max_sky_blocks
        self.sky_disabled_reason: str | None = None

    def naver_available(self) -> bool:
        if self.naver_disabled_reason:
            return False
        return time.monotonic() >= self.naver_cooldown_until

    def on_naver_success(self) -> None:
        self.naver_consec_fails = 0

    def on_naver_failure(self, err: Exception) -> None:
        self.naver_consec_fails += 1
        if self.naver_consec_fails >= 5:
            self.close_naver()
            self.naver_consec_fails = 0
            self.naver_cooldowns += 1
            if self.naver_cooldowns > self.max_naver_timeouts:
                self.naver_disabled_reason = f"연속 타임아웃/오류 {self.naver_cooldowns}회 ({type(err).__name__})"
                log.warning("이번 회차 네이버 추가 수집 중단 (다음 정기 수집에 자동 재개): %s", self.naver_disabled_reason)
            else:
                wait_s = 900.0
                self.naver_cooldown_until = time.monotonic() + wait_s
                log.warning(
                    "네이버 연속 실패 감지 (%d/%d): %.0f초 쿨다운 대기 후 재시도 (%s)",
                    self.naver_cooldowns,
                    self.max_naver_timeouts,
                    wait_s,
                    err,
                )

    def get_naver(self) -> NaverClient:
        if self.naver_client is not None and self.naver_calls >= CLIENT_RECYCLE_CALLS:
            self.close_naver()
        if self.naver_client is None:
            self.naver_client = NaverClient()
            self.naver_client.__enter__()
            self.naver_calls = 0
        self.naver_calls += 1
        return self.naver_client

    def skyscanner_available(self) -> bool:
        if self.sky_disabled_reason:
            return False
        if time.monotonic() < self.sky_cooldown_until:
            return False
        return True

    def get_skyscanner(self) -> SkyscannerClient:
        if self.sky_client is not None and self.sky_calls >= CLIENT_RECYCLE_CALLS:
            self.close_skyscanner()
        if self.sky_client is None:
            self.sky_client = SkyscannerClient()
            self.sky_client.__enter__()
            self.sky_calls = 0
        self.sky_calls += 1
        return self.sky_client

    def on_skyscanner_rate_limited(self, err: RateLimitedError) -> None:
        # skyscanner.md: 403 차단이나 첫 화면 막힘이면 세션을 닫아 기록 폴더 정리가 일어나게 하고 쿨다운 동안 재요청하지 않는다.
        self.close_skyscanner()
        wait_s = max(float(getattr(err, "retry_after", 60.0) or 60.0), 10.0)
        reason = getattr(err, "reason", "unknown")
        if reason == "budget" and wait_s <= 70.0:
            log.info("스카이스캐너 분당 요청 예산 대기 %.1f초", wait_s)
            self.sky_cooldown_until = time.monotonic() + wait_s + 2.0
            return
        self.sky_blocks += 1
        cooldown = max(wait_s, 900.0)
        self.sky_cooldown_until = time.monotonic() + cooldown
        log.warning(
            "스카이스캐너 봇 차단/쿨다운 감지 (%d/%d, reason=%s): %.0f초 동안 스카이스캐너 요청 중단",
            self.sky_blocks,
            self.max_sky_blocks,
            reason,
            cooldown,
        )
        if self.sky_blocks >= self.max_sky_blocks:
            self.sky_disabled_reason = f"연속 차단 {self.sky_blocks}회 (reason={reason})"
            log.warning("오늘 스카이스캐너 추가 수집 중단: %s", self.sky_disabled_reason)

    def close_naver(self) -> None:
        if self.naver_client is not None:
            try:
                self.naver_client.__exit__(None, None, None)
            except Exception:
                log.debug("NaverClient 종료 중 예외 무시", exc_info=True)
            self.naver_client = None
            self.naver_calls = 0

    def close_skyscanner(self) -> None:
        if self.sky_client is not None:
            try:
                self.sky_client.__exit__(None, None, None)
            except Exception:
                log.debug("SkyscannerClient 종료 중 예외 무시", exc_info=True)
            self.sky_client = None
            self.sky_calls = 0

    def close_all(self) -> None:
        self.close_naver()
        self.close_skyscanner()


# ---------------------------------------------------------------- 노선 탐색 및 공항 ID 캐시
def seed_routes_from_legacy_naver_db(conn: sqlite3.Connection, observed: str) -> int:
    if not NAVER_LEGACY_DB.exists():
        return 0
    seeded = 0
    try:
        src = sqlite3.connect(NAVER_LEGACY_DB)
        rows = src.execute("SELECT origin, dest, city FROM routes").fetchall()
        src.close()
        for origin, dest, city in rows:
            if origin in ORIGINS and dest:
                conn.execute(
                    "INSERT INTO routes (origin, dest, city, first_seen, last_seen) VALUES (?,?,?,?,?) "
                    "ON CONFLICT(origin, dest) DO UPDATE SET city=COALESCE(excluded.city, routes.city)",
                    (origin, dest, city, observed, observed),
                )
                seeded += 1
        conn.commit()
    except sqlite3.Error as e:
        log.warning("기존 naver.db 노선 시드 읽기 실패: %s", e)
    return seeded


def discover_routes(conn: sqlite3.Connection, pool: SessionPool, observed: dt.date) -> int:
    today_s = observed.isoformat()
    found = 0
    # 1) baenggipyo naver explore 로 향후 몇 달간의 직항 일본 목적지 탐색
    months = []
    y, m = observed.year, observed.month
    for offset in (0, 1, 2, 4):
        mm = m + offset
        yy = y + (mm - 1) // 12
        mm = (mm - 1) % 12 + 1
        months.append(f"{yy:04d}-{mm:02d}")

    for origin in ORIGINS:
        seen_dests: dict[str, str | None] = {}
        for month in months:
            t0 = time.monotonic()
            try:
                nc = pool.get_naver()
                res = naver_explore(nc, origin, month=month, direct=True, countries=[COUNTRY], limit=100)
                secs = time.monotonic() - t0
                for d in res.destinations:
                    if d.code and len(d.code) == 3 and (d.direct is not False):
                        seen_dests[d.code] = d.city
                log_fetch(
                    conn,
                    observed=today_s,
                    phase="discover",
                    source="naver",
                    origin=origin,
                    ok=True,
                    n_rows=len(res.destinations),
                    seconds=secs,
                )
                time.sleep(2.0)
            except Exception as e:
                secs = time.monotonic() - t0
                code = getattr(e, "code", type(e).__name__)
                log_fetch(
                    conn,
                    observed=today_s,
                    phase="discover",
                    source="naver",
                    origin=origin,
                    ok=False,
                    seconds=secs,
                    error_code=str(code),
                    error=str(e),
                )
                log.warning("노선 탐색 실패 (%s, %s): %s", origin, month, e)
        for dest, city in sorted(seen_dests.items()):
            conn.execute(
                "INSERT INTO routes (origin, dest, city, first_seen, last_seen) VALUES (?,?,?,?,?) "
                "ON CONFLICT(origin, dest) DO UPDATE SET city=COALESCE(excluded.city, routes.city), "
                "last_seen=excluded.last_seen",
                (origin, dest, city, today_s, today_s),
            )
            found += 1
        conn.commit()
        log.info("baenggipyo 노선 탐색 %s: 일본 직항 %d곳 확인", origin, len(seen_dests))

    # 2) 기존 naver.db 의 직항 일본 노선도 누락 없이 병합
    seeded = seed_routes_from_legacy_naver_db(conn, today_s)
    if seeded:
        log.info("기존 naver.db 직항 노선 %d개 병합 확인", seeded)
    return found


def needs_discovery(conn: sqlite3.Connection, observed: dt.date) -> bool:
    row = conn.execute("SELECT MAX(last_seen), COUNT(*) FROM routes").fetchone()
    if not row or not row[0] or row[1] == 0:
        return True
    return (observed - dt.date.fromisoformat(row[0])).days >= DISCOVERY_EVERY_DAYS


def active_routes(conn: sqlite3.Connection, observed: dt.date) -> list[tuple[str, str]]:
    since = (observed - dt.timedelta(days=ROUTE_STALE_DAYS)).isoformat()
    rows = conn.execute(
        "SELECT origin, dest FROM routes WHERE last_seen >= ? ORDER BY origin, dest",
        (since,),
    ).fetchall()
    # 우선순위 목적지(NRT, HND, KIX, FUK, CTS, NGO, OKA)가 앞쪽에 오도록 정렬
    prio = {code: idx for idx, code in enumerate(PRIORITY_DESTS)}
    return sorted(rows, key=lambda r: (prio.get(r[1], 999), r[0], r[1]))


def get_naver_location(
    conn: sqlite3.Connection, pool: SessionPool, observed: str, code: str
) -> NaverLocation | None:
    with DB_LOCK:
        row = conn.execute(
            "SELECT status, place_json FROM places_cache WHERE source='naver' AND code=?", (code,)
        ).fetchone()
    if row:
        return NaverLocation.model_validate_json(row[1]) if row[0] == "ok" and row[1] else None

    t0 = time.monotonic()
    try:
        nc = pool.get_naver()
        loc = resolve_locations(nc, code)[0]
        secs = time.monotonic() - t0
        with DB_LOCK:
            conn.execute(
                "INSERT OR REPLACE INTO places_cache VALUES ('naver', ?, 'ok', ?, ?)",
                (code, loc.model_dump_json(), now_kst().isoformat(timespec="seconds")),
            )
            log_fetch(conn, observed=observed, phase="place", source="naver", origin=code, ok=True, n_rows=1, seconds=secs)
        return loc
    except (AirportNotFoundError, AirportAmbiguousError) as e:
        secs = time.monotonic() - t0
        with DB_LOCK:
            conn.execute(
                "INSERT OR REPLACE INTO places_cache VALUES ('naver', ?, 'not_found', NULL, ?)",
                (code, now_kst().isoformat(timespec="seconds")),
            )
            log_fetch(
                conn,
                observed=observed,
                phase="place",
                source="naver",
                origin=code,
                ok=False,
                seconds=secs,
                error_code=e.code,
                error=str(e),
            )
        return None
    except Exception as e:
        secs = time.monotonic() - t0
        log_fetch(
            conn,
            observed=observed,
            phase="place",
            source="naver",
            origin=code,
            ok=False,
            seconds=secs,
            error_code=type(e).__name__,
            error=str(e),
        )
        log.warning("네이버 장소 해석 실패 (%s): %s", code, e)
        return None


def _fallback_skyscanner_autosuggest(sc: SkyscannerClient, code: str) -> SkyscannerPlace | None:
    """일부 공항(예: NGO)에서 주변 공항 항목에 PlaceId 가 빠져 baenggipyo 응답 모델 ValidationError 가 날 때
    같은 BrowserTransport(sc._client) 로 자동완성 JSON 에서 정확히 일치하는 공항 항목만 추출한다.
    """
    resp = sc._client.get(
        f"/g/autosuggest-search/api/v1/search-flight/KR/ko-KR/{code}",
        params={"isDestination": "false", "enable_general_search_v2": "true", "autosuggestExp": ""},
        headers={
            "Accept": "application/json",
            "PageType": "HOME_PAGE",
            "Platform": "Desktop",
            "Skyscanner-Client-Name": "banana",
            "Skyscanner-UTID": "",
        },
    )
    resp.raise_for_status()
    for item in resp.json():
        if isinstance(item, dict) and item.get("PlaceId") == code and item.get("GeoId"):
            is_city = item.get("PlaceId") == item.get("CityId") or item.get("GeoId") == item.get("GeoContainerId")
            return SkyscannerPlace(
                code=code,
                type="city" if is_city else "airport",
                sky_id=str(item["PlaceId"]),
                entity_id=str(item["GeoId"]),
                name=item.get("PlaceName") or code,
                domestic=(item.get("CountryId") == "KR"),
            )
    return None


def get_skyscanner_place(
    conn: sqlite3.Connection, pool: SessionPool, observed: str, code: str
) -> SkyscannerPlace | None:
    with DB_LOCK:
        row = conn.execute(
            "SELECT status, place_json FROM places_cache WHERE source='skyscanner' AND code=?", (code,)
        ).fetchone()
    if row:
        return SkyscannerPlace.model_validate_json(row[1]) if row[0] == "ok" and row[1] else None

    if not pool.skyscanner_available():
        return None

    t0 = time.monotonic()
    try:
        sc = pool.get_skyscanner()
        try:
            place = resolve_places(sc, code)[0]
        except Exception as inner_e:
            if isinstance(inner_e, (RateLimitedError, AirportNotFoundError, AirportAmbiguousError)):
                raise
            place = _fallback_skyscanner_autosuggest(sc, code)
            if place is None:
                raise inner_e
        secs = time.monotonic() - t0
        with DB_LOCK:
            conn.execute(
                "INSERT OR REPLACE INTO places_cache VALUES ('skyscanner', ?, 'ok', ?, ?)",
                (code, place.model_dump_json(), now_kst().isoformat(timespec="seconds")),
            )
            log_fetch(
                conn, observed=observed, phase="place", source="skyscanner", origin=code, ok=True, n_rows=1, seconds=secs
            )
        return place
    except (AirportNotFoundError, AirportAmbiguousError) as e:
        secs = time.monotonic() - t0
        with DB_LOCK:
            conn.execute(
                "INSERT OR REPLACE INTO places_cache VALUES ('skyscanner', ?, 'not_found', NULL, ?)",
                (code, now_kst().isoformat(timespec="seconds")),
            )
            log_fetch(
                conn,
                observed=observed,
                phase="place",
                source="skyscanner",
                origin=code,
                ok=False,
                seconds=secs,
                error_code=e.code,
                error=str(e),
            )
        return None
    except RateLimitedError as e:
        secs = time.monotonic() - t0
        log_fetch(
            conn,
            observed=observed,
            phase="place",
            source="skyscanner",
            origin=code,
            ok=False,
            seconds=secs,
            error_code="RATE_LIMITED",
            error=f"{e.reason}: {e}",
        )
        pool.on_skyscanner_rate_limited(e)
        return None
    except Exception as e:
        secs = time.monotonic() - t0
        log_fetch(
            conn,
            observed=observed,
            phase="place",
            source="skyscanner",
            origin=code,
            ok=False,
            seconds=secs,
            error_code=type(e).__name__,
            error=str(e),
        )
        log.warning("스카이스캐너 장소 해석 실패 (%s): %s", code, e)
        return None


# ---------------------------------------------------------------- 1단계: 달력 수집 (약 1년치)
def completed_calendar_jobs(conn: sqlite3.Connection, observed: str, source: str) -> set[tuple[str, str, str, str, int]]:
    with DB_LOCK:
        rows = conn.execute(
            "SELECT origin, dest, direction, trip_type, trip_days FROM fetch_log "
            "WHERE observed_date=? AND source=? AND phase='calendar' AND ok=1",
            (observed, source),
        ).fetchall()
    return {(r[0], r[1], r[2], r[3], int(r[4])) for r in rows}


def collect_naver_calendar_job(
    conn: sqlite3.Connection,
    pool: SessionPool,
    data_dir: Path,
    observed: str,
    job: dict[str, Any],
) -> int | None:
    dep_code, arr_code = (
        (job["origin"], job["dest"]) if job["direction"] == "out" else (job["dest"], job["origin"])
    )
    dep_loc = get_naver_location(conn, pool, observed, dep_code)
    arr_loc = get_naver_location(conn, pool, observed, arr_code)
    if not dep_loc or not arr_loc:
        return None

    trip_days = job["trip_days"] if job["trip_type"] == "RT" else None
    t0 = time.monotonic()
    try:
        nc = pool.get_naver()
        # anytime=True, limit=1000 으로 호출하면 1회 요청으로 네이버가 주는 약 1년치 모든 날짜를 잘림 없이 받는다.
        res = naver_get_calendar(nc, dep_loc, arr_loc, trip_days=trip_days, direct=True, anytime=True, limit=1000)
        secs = time.monotonic() - t0
        days_sorted = sorted(res.days, key=lambda d: d.date)
        save_raw(
            data_dir,
            observed,
            f"calendar/naver_{job_tag(job)}",
            [d.model_dump(exclude_none=True) for d in days_sorted],
        )
        rows_to_insert = [
            (
                observed,
                "naver",
                job["origin"],
                job["dest"],
                job["direction"],
                job["trip_type"],
                job["trip_days"],
                d.date,
                d.return_date,
                int(d.min_price_per_adult_krw),
                ",".join(d.airline_codes) if d.airline_codes else None,
                d.stops,
                None,
            )
            for d in days_sorted
            if d.min_price_per_adult_krw is not None
        ]
        with DB_LOCK:
            conn.executemany(
                "INSERT OR REPLACE INTO calendar_prices VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rows_to_insert,
            )
            log_fetch(
                conn,
                observed=observed,
                phase="calendar",
                source="naver",
                origin=job["origin"],
                dest=job["dest"],
                direction=job["direction"],
                trip_type=job["trip_type"],
                trip_days=job["trip_days"],
                ok=True,
                n_rows=len(rows_to_insert),
                seconds=secs,
            )
        return len(rows_to_insert)
    except Exception as e:
        secs = time.monotonic() - t0
        code = getattr(e, "code", type(e).__name__)
        log_fetch(
            conn,
            observed=observed,
            phase="calendar",
            source="naver",
            origin=job["origin"],
            dest=job["dest"],
            direction=job["direction"],
            trip_type=job["trip_type"],
            trip_days=job["trip_days"],
            ok=False,
            seconds=secs,
            error_code=str(code),
            error=str(e),
        )
        log.warning("네이버 달력 실패 %s: %s", job_tag(job), e)
        if isinstance(e, (BrowserUnavailableError, EntryStatusError)):
            pool.close_naver()
        return None


def collect_skyscanner_calendar_job(
    conn: sqlite3.Connection,
    pool: SessionPool,
    data_dir: Path,
    observed: str,
    job: dict[str, Any],
) -> int | None:
    if not pool.skyscanner_available():
        return None
    dep_code, arr_code = (
        (job["origin"], job["dest"]) if job["direction"] == "out" else (job["dest"], job["origin"])
    )
    dep_place = get_skyscanner_place(conn, pool, observed, dep_code)
    arr_place = get_skyscanner_place(conn, pool, observed, arr_code)
    if not dep_place or not arr_place or not pool.skyscanner_available():
        return None

    t0 = time.monotonic()
    try:
        sc = pool.get_skyscanner()
        # skyscanner.md: pricecalendar V1 은 요청 1회로 오늘부터 366일치 편도 최저가와 group(낮음/보통/높음)을 반환한다.
        with built_from_response("스카이스캐너 날짜별 최저가"):
            payload = SkyscannerSearchIntentPricecalendarV1RequestPayloadModel(
                origin_relevant_flight_sky_id=dep_place.sky_id,
                destination_relevant_flight_sky_id=arr_place.sky_id,
            )
        resp = sc.run_request_search_intent_pricecalendar_v1(payload)
        secs = time.monotonic() - t0
        raw_days = sorted(
            [d for d in (resp.flights.days if resp.flights else []) if d.price is not None],
            key=lambda d: d.day,
        )
        serializable = [
            {
                "date": d.day,
                "min_price_per_adult_krw": math.ceil(d.price),
                "price_level": PRICE_LEVEL_BY_GROUP.get(d.group or ""),
            }
            for d in raw_days
        ]
        save_raw(data_dir, observed, f"calendar/skyscanner_{job_tag(job)}", serializable)
        rows_to_insert = [
            (
                observed,
                "skyscanner",
                job["origin"],
                job["dest"],
                job["direction"],
                "OW",
                0,
                item["date"],
                None,
                item["min_price_per_adult_krw"],
                None,
                None,
                item["price_level"],
            )
            for item in serializable
        ]
        with DB_LOCK:
            conn.executemany(
                "INSERT OR REPLACE INTO calendar_prices VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rows_to_insert,
            )
            log_fetch(
                conn,
                observed=observed,
                phase="calendar",
                source="skyscanner",
                origin=job["origin"],
                dest=job["dest"],
                direction=job["direction"],
                trip_type="OW",
                trip_days=0,
                ok=True,
                n_rows=len(rows_to_insert),
                seconds=secs,
            )
        return len(rows_to_insert)
    except RateLimitedError as e:
        secs = time.monotonic() - t0
        log_fetch(
            conn,
            observed=observed,
            phase="calendar",
            source="skyscanner",
            origin=job["origin"],
            dest=job["dest"],
            direction=job["direction"],
            trip_type="OW",
            trip_days=0,
            ok=False,
            seconds=secs,
            error_code="RATE_LIMITED",
            error=f"{e.reason}: {e}",
        )
        pool.on_skyscanner_rate_limited(e)
        return None
    except Exception as e:
        secs = time.monotonic() - t0
        code = getattr(e, "code", type(e).__name__)
        log_fetch(
            conn,
            observed=observed,
            phase="calendar",
            source="skyscanner",
            origin=job["origin"],
            dest=job["dest"],
            direction=job["direction"],
            trip_type="OW",
            trip_days=0,
            ok=False,
            seconds=secs,
            error_code=str(code),
            error=str(e),
        )
        log.warning("스카이스캐너 달력 실패 %s: %s", job_tag(job), e)
        if isinstance(e, (BrowserUnavailableError, EntryStatusError)):
            pool.close_skyscanner()
        return None


# ---------------------------------------------------------------- 1.5단계: 지난 60일 가격 변동 그래프 백필 (naver price-history)
def already_fetched_history(
    conn: sqlite3.Connection,
    fetched_date: str,
    job: dict[str, Any],
    depart_date: str,
) -> bool:
    with DB_LOCK:
        row = conn.execute(
            "SELECT 1 FROM price_history_queries WHERE fetched_date=? AND source='naver' "
            "AND origin=? AND dest=? AND direction=? AND trip_type=? AND trip_days=? AND departure_date=?",
            (
                fetched_date,
                job["origin"],
                job["dest"],
                job["direction"],
                job["trip_type"],
                job["trip_days"],
                depart_date,
            ),
        ).fetchone()
    return row is not None


def collect_naver_history_job(
    conn: sqlite3.Connection,
    pool: SessionPool,
    data_dir: Path,
    fetched_date: str,
    job: dict[str, Any],
    depart_date: str,
) -> int | None:
    dep_code, arr_code = (
        (job["origin"], job["dest"]) if job["direction"] == "out" else (job["dest"], job["origin"])
    )
    dep_loc = get_naver_location(conn, pool, fetched_date, dep_code)
    arr_loc = get_naver_location(conn, pool, fetched_date, arr_code)
    if not dep_loc or not arr_loc:
        return None

    dep_dt = dt.date.fromisoformat(depart_date)
    return_date: str | None = None
    legs = [NaverLeg(origin=dep_loc, destination=arr_loc, date=depart_date)]
    if job["trip_type"] == "RT":
        return_date = (dep_dt + dt.timedelta(days=job["trip_days"] - 1)).isoformat()
        legs.append(NaverLeg(origin=arr_loc, destination=dep_loc, date=return_date))

    t0 = time.monotonic()
    try:
        nc = pool.get_naver()
        res = naver_get_price_history(nc, legs, cabin="일반석", direct=True)
        secs = time.monotonic() - t0
        raw_rel = save_raw(
            data_dir,
            fetched_date,
            f"history/naver_{job_tag(job)}_{depart_date}",
            res.model_dump(exclude_none=True),
        )
        point_rows = []
        for day in res.days:
            obs_dt = dt.date.fromisoformat(day.date)
            lead = (dep_dt - obs_dt).days
            point_rows.append(
                (
                    "naver",
                    job["origin"],
                    job["dest"],
                    job["direction"],
                    job["trip_type"],
                    job["trip_days"],
                    depart_date,
                    return_date,
                    day.date,
                    lead,
                    int(day.lowest_price_per_adult_krw),
                    fetched_date,
                )
            )
        with DB_LOCK:
            conn.execute(
                "INSERT OR REPLACE INTO price_history_queries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    fetched_date,
                    "naver",
                    job["origin"],
                    job["dest"],
                    job["direction"],
                    job["trip_type"],
                    job["trip_days"],
                    depart_date,
                    return_date,
                    int(res.period_days),
                    res.average_price_per_adult_krw,
                    len(point_rows),
                    raw_rel,
                ),
            )
            if point_rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO price_history_points VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    point_rows,
                )
            log_fetch(
                conn,
                observed=fetched_date,
                phase="history",
                source="naver",
                origin=job["origin"],
                dest=job["dest"],
                direction=job["direction"],
                trip_type=job["trip_type"],
                trip_days=job["trip_days"],
                departure_date=depart_date,
                ok=True,
                n_rows=len(point_rows),
                seconds=secs,
            )
        return len(point_rows)
    except Exception as e:
        secs = time.monotonic() - t0
        code = str(getattr(e, "code", type(e).__name__))
        log_fetch(
            conn,
            observed=fetched_date,
            phase="history",
            source="naver",
            origin=job["origin"],
            dest=job["dest"],
            direction=job["direction"],
            trip_type=job["trip_type"],
            trip_days=job["trip_days"],
            departure_date=depart_date,
            ok=False,
            seconds=secs,
            error_code=code,
            error=str(e),
        )
        log.warning("네이버 60일 가격변동 실패 %s (%s): %s", job_tag(job), depart_date, e)
        if isinstance(e, (BrowserUnavailableError, EntryStatusError)):
            pool.close_naver()
        return None


# ---------------------------------------------------------------- 2단계: 실시간 항공편 검색 (편도 + 2박3일~8박9일 왕복)
def build_target_dates(observed: dt.date, lead_days: list[int], extra_dates: list[str]) -> list[str]:
    dates: list[str] = []
    for lead in lead_days:
        d = (observed + dt.timedelta(days=lead)).isoformat()
        if d not in dates:
            dates.append(d)
    for raw in extra_dates:
        raw = raw.strip()
        if not raw:
            continue
        d_obj = dt.date.fromisoformat(raw)
        if d_obj >= observed and raw not in dates:
            dates.append(raw)
    return dates


def already_searched(
    conn: sqlite3.Connection,
    observed: str,
    source: str,
    job: dict[str, Any],
    depart_date: str,
    adults: int = 1,
    dedup_days: int = 0,
    min_dates: int = 1,
) -> bool:
    with DB_LOCK:
        row = conn.execute(
            "SELECT 1 FROM flight_searches WHERE observed_date=? AND source=? AND origin=? AND dest=? "
            "AND direction=? AND trip_type=? AND trip_days=? AND departure_date=? AND adults=? "
            "AND status IN ('ok', 'empty')",
            (
                observed,
                source,
                job["origin"],
                job["dest"],
                job["direction"],
                job["trip_type"],
                job["trip_days"],
                depart_date,
                int(adults),
            ),
        ).fetchone()
        if row is not None:
            return True
        if dedup_days > 0:
            cutoff = (dt.date.fromisoformat(observed) - dt.timedelta(days=dedup_days - 1)).isoformat()
            cnt = conn.execute(
                "SELECT COUNT(DISTINCT departure_date) FROM flight_searches "
                "WHERE observed_date >= ? AND source=? AND origin=? AND dest=? "
                "AND direction=? AND trip_type=? AND trip_days=? AND adults=? "
                "AND status IN ('ok', 'empty')",
                (
                    cutoff,
                    source,
                    job["origin"],
                    job["dest"],
                    job["direction"],
                    job["trip_type"],
                    job["trip_days"],
                    int(adults),
                ),
            ).fetchone()[0]
            if cnt >= min_dates:
                return True
    return False


def _extract_journey_cols(journeys: list[Any], idx: int) -> tuple[Any, ...]:
    if idx >= len(journeys):
        return (None, None, None, None, None, None, None, None)
    j = journeys[idx]
    airlines: list[str] = []
    flights: list[str] = []
    for seg in j.segments:
        if seg.airline and seg.airline not in airlines:
            airlines.append(seg.airline)
        if seg.flight_number:
            flights.append(seg.flight_number)
    return (
        j.departure_airport,
        j.arrival_airport,
        j.departure_at,
        j.arrival_at,
        j.duration_minutes,
        j.stops,
        ",".join(airlines) if airlines else None,
        ",".join(flights) if flights else None,
    )


def _store_search_result(
    conn: sqlite3.Connection,
    *,
    observed: str,
    source: str,
    job: dict[str, Any],
    depart_date: str,
    return_date: str | None,
    status: str,
    seconds: float,
    adults: int = 1,
    error_code: str | None = None,
    error_message: str | None = None,
    itineraries: list[Any] | None = None,
    total_count: int | None = None,
    browser_url: str | None = None,
    notes: list[str] | None = None,
    raw_path: str | None = None,
) -> None:
    itins = itineraries or []
    priced = [it for it in itins if it.total_price_krw is not None]
    cheapest = min(priced, key=lambda it: it.total_price_krw) if priced else None
    per_adult_krw = None
    if cheapest is not None:
        if getattr(cheapest, "price_per_adult_krw", None) is not None:
            per_adult_krw = int(cheapest.price_per_adult_krw)
        elif cheapest.total_price_krw is not None:
            per_adult_krw = int(round(cheapest.total_price_krw / max(1, adults)))

    card_candidates = [
        it
        for it in itins
        if getattr(it, "card_discount_price_per_adult_krw", None) is not None
    ]
    cheapest_card = (
        min(card_candidates, key=lambda it: it.card_discount_price_per_adult_krw)
        if card_candidates
        else None
    )

    cheapest_airlines = None
    if cheapest and cheapest.journeys:
        names: list[str] = []
        for j in cheapest.journeys:
            for s in j.segments:
                if s.airline and s.airline not in names:
                    names.append(s.airline)
        cheapest_airlines = ",".join(names) if names else None

    with DB_LOCK:
        conn.execute(
            "DELETE FROM flight_searches WHERE observed_date=? AND source=? AND origin=? AND dest=? "
            "AND direction=? AND trip_type=? AND trip_days=? AND departure_date=? AND adults=?",
            (
                observed,
                source,
                job["origin"],
                job["dest"],
                job["direction"],
                job["trip_type"],
                job["trip_days"],
                depart_date,
                int(adults),
            ),
        )
        cur = conn.execute(
            "INSERT INTO flight_searches ("
            "observed_date, fetched_at, source, origin, dest, direction, trip_type, trip_days, "
            "departure_date, return_date, direct_only, adults, status, error_code, error_message, "
            "lowest_price_krw, lowest_price_per_adult_krw, lowest_card_krw, lowest_card_name, "
            "cheapest_seller, cheapest_airlines, "
            "total_count, returned_count, browser_url, notes_json, raw_path, seconds"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,1,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                observed,
                now_kst().isoformat(timespec="seconds"),
                source,
                job["origin"],
                job["dest"],
                job["direction"],
                job["trip_type"],
                job["trip_days"],
                depart_date,
                return_date,
                int(adults),
                status,
                error_code,
                error_message[:500] if error_message else None,
                cheapest.total_price_krw if cheapest else None,
                per_adult_krw,
                cheapest_card.card_discount_price_per_adult_krw if cheapest_card else None,
                cheapest_card.card_discount_name if cheapest_card else None,
                cheapest.cheapest_seller if cheapest else None,
                cheapest_airlines,
                total_count,
                len(itins),
                browser_url,  # 주의: 이 URL 은 브라우저 확인용으로만 저장하며 절대 HTTP HTML 요청을 보내지 않는다.
                json.dumps(notes or [], ensure_ascii=False),
                raw_path,
                round(seconds, 2),
            ),
        )
        search_id = cur.lastrowid

        # 전체 최저가 상위 10개 + (왕복인 경우) 한국 오전(<12:00) 출국 & 일본 18:00 이후 귀국 최저가 상위 3개 추가 보존
        selected_itins = list(itins[:10])
        if job.get("trip_type") == "RT" and len(itins) > 10:
            seen_ids = {getattr(x, "id", None) or id(x) for x in selected_itins}
            golden: list[Any] = []
            for it in itins:
                out_c = _extract_journey_cols(it.journeys, 0)
                in_c = _extract_journey_cols(it.journeys, 1)
                out_dep = str(out_c[2] or "")
                in_dep = str(in_c[2] or "")
                if (
                    len(out_dep) >= 16
                    and len(in_dep) >= 16
                    and out_dep[11:16] < "12:00"
                    and in_dep[11:16] >= "18:00"
                    and it.total_price_krw is not None
                ):
                    golden.append(it)
            golden.sort(key=lambda x: x.total_price_krw)
            for git in golden[:3]:
                gid = getattr(git, "id", None) or id(git)
                if gid not in seen_ids:
                    selected_itins.append(git)
                    seen_ids.add(gid)

        itin_rows = []
        for rank, it in enumerate(selected_itins, 1):
            out_cols = _extract_journey_cols(it.journeys, 0)
            in_cols = _extract_journey_cols(it.journeys, 1)
            bag = None if it.baggage_included is None else int(bool(it.baggage_included))
            st_val = getattr(it, "self_transfer", None)
            self_transfer = None if st_val is None else int(bool(st_val))
            itin_rows.append(
                (
                    search_id,
                    rank,
                    it.id,
                    it.total_price_krw,
                    it.price_per_adult_krw,
                    getattr(it, "card_discount_price_per_adult_krw", None),
                    getattr(it, "card_discount_name", None),
                    it.seller_count,
                    it.cheapest_seller,
                    bag,
                    self_transfer,
                    *out_cols,
                    *in_cols,
                )
            )
        if itin_rows:
            conn.executemany(
                "INSERT INTO flight_itineraries VALUES (" + ",".join(["?"] * 27) + ")",
                itin_rows,
            )
        conn.commit()


def collect_naver_search_job(
    conn: sqlite3.Connection,
    pool: SessionPool,
    data_dir: Path,
    observed: str,
    job: dict[str, Any],
    depart_date: str,
    adults: int = 1,
    limit: int = 10,
) -> bool:
    dep_code, arr_code = (
        (job["origin"], job["dest"]) if job["direction"] == "out" else (job["dest"], job["origin"])
    )
    dep_loc = get_naver_location(conn, pool, observed, dep_code)
    arr_loc = get_naver_location(conn, pool, observed, arr_code)
    if not dep_loc or not arr_loc:
        return False

    return_date: str | None = None
    legs = [NaverLeg(origin=dep_loc, destination=arr_loc, date=depart_date)]
    if job["trip_type"] == "RT":
        ret_d = dt.date.fromisoformat(depart_date) + dt.timedelta(days=job["trip_days"] - 1)
        return_date = ret_d.isoformat()
        legs.append(NaverLeg(origin=arr_loc, destination=dep_loc, date=return_date))

    a_suffix = "" if adults == 1 else f"_a{adults}"
    t0 = time.monotonic()
    try:
        fetch_limit = max(limit, 50) if job["trip_type"] == "RT" else limit
        nc = pool.get_naver()
        res = naver_search_flights(
            nc,
            legs,
            conditions=NaverFlightConditions(adults=adults, direct=True, card_benefit=True),
            limit=fetch_limit,
        )
        secs = time.monotonic() - t0
        raw_rel = save_raw(
            data_dir,
            observed,
            f"search/naver_{job_tag(job)}_{depart_date}{a_suffix}",
            res.model_dump(exclude_none=True),
        )
        status = "ok" if res.itineraries else "empty"
        _store_search_result(
            conn,
            observed=observed,
            source="naver",
            job=job,
            depart_date=depart_date,
            return_date=return_date,
            status=status,
            seconds=secs,
            adults=adults,
            itineraries=res.itineraries,
            total_count=None,
            browser_url=res.search.url,
            notes=res.notes,
            raw_path=raw_rel,
        )
        log_fetch(
            conn,
            observed=observed,
            phase="search",
            source="naver",
            origin=job["origin"],
            dest=job["dest"],
            direction=job["direction"],
            trip_type=job["trip_type"],
            trip_days=job["trip_days"],
            departure_date=depart_date,
            adults=adults,
            ok=True,
            n_rows=len(res.itineraries),
            seconds=secs,
        )
        pool.on_naver_success()
        return True
    except Exception as e:
        secs = time.monotonic() - t0
        code = str(getattr(e, "code", type(e).__name__))
        _store_search_result(
            conn,
            observed=observed,
            source="naver",
            job=job,
            depart_date=depart_date,
            return_date=return_date,
            status="error",
            seconds=secs,
            adults=adults,
            error_code=code,
            error_message=str(e),
        )
        log_fetch(
            conn,
            observed=observed,
            phase="search",
            source="naver",
            origin=job["origin"],
            dest=job["dest"],
            direction=job["direction"],
            trip_type=job["trip_type"],
            trip_days=job["trip_days"],
            departure_date=depart_date,
            adults=adults,
            ok=False,
            seconds=secs,
            error_code=code,
            error=str(e),
        )
        log.warning("네이버 검색 실패 %s (%s, %d인): %s", job_tag(job), depart_date, adults, e)
        if isinstance(e, (BrowserUnavailableError, EntryStatusError)):
            pool.close_naver()
        pool.on_naver_failure(e)
        return False


def collect_skyscanner_search_job(
    conn: sqlite3.Connection,
    pool: SessionPool,
    data_dir: Path,
    observed: str,
    job: dict[str, Any],
    depart_date: str,
    adults: int = 1,
    limit: int = 10,
) -> bool:
    if not pool.skyscanner_available():
        return False
    dep_code, arr_code = (
        (job["origin"], job["dest"]) if job["direction"] == "out" else (job["dest"], job["origin"])
    )
    dep_place = get_skyscanner_place(conn, pool, observed, dep_code)
    arr_place = get_skyscanner_place(conn, pool, observed, arr_code)
    if not dep_place or not arr_place or not pool.skyscanner_available():
        return False

    return_date: str | None = None
    legs = [SkyscannerLeg(origin=dep_place, destination=arr_place, date=depart_date)]
    if job["trip_type"] == "RT":
        ret_d = dt.date.fromisoformat(depart_date) + dt.timedelta(days=job["trip_days"] - 1)
        return_date = ret_d.isoformat()
        legs.append(SkyscannerLeg(origin=arr_place, destination=dep_place, date=return_date))

    a_suffix = "" if adults == 1 else f"_a{adults}"
    t0 = time.monotonic()
    try:
        fetch_limit = max(limit, 50) if job["trip_type"] == "RT" else limit
        sc = pool.get_skyscanner()
        res = skyscanner_search_flights(
            sc,
            legs,
            conditions=SkyscannerFlightConditions(adults=adults, direct=True),
            limit=fetch_limit,
        )
        secs = time.monotonic() - t0
        raw_rel = save_raw(
            data_dir,
            observed,
            f"search/skyscanner_{job_tag(job)}_{depart_date}{a_suffix}",
            res.model_dump(exclude_none=True),
        )
        status = "ok" if res.itineraries else "empty"
        # 주의: res.search.url 은 번들 생성 규칙으로 만든 스카이스캐너 결과 URL 이다.
        # skyscanner.md 규약에 따라 이 URL 의 HTML 을 직접 HTTP 요청으로 받지 않고 DB 에만 기록한다.
        _store_search_result(
            conn,
            observed=observed,
            source="skyscanner",
            job=job,
            depart_date=depart_date,
            return_date=return_date,
            status=status,
            seconds=secs,
            adults=adults,
            itineraries=res.itineraries,
            total_count=res.search.total_count,
            browser_url=res.search.url,
            notes=res.notes,
            raw_path=raw_rel,
        )
        log_fetch(
            conn,
            observed=observed,
            phase="search",
            source="skyscanner",
            origin=job["origin"],
            dest=job["dest"],
            direction=job["direction"],
            trip_type=job["trip_type"],
            trip_days=job["trip_days"],
            departure_date=depart_date,
            adults=adults,
            ok=True,
            n_rows=len(res.itineraries),
            seconds=secs,
        )
        return True
    except RateLimitedError as e:
        secs = time.monotonic() - t0
        _store_search_result(
            conn,
            observed=observed,
            source="skyscanner",
            job=job,
            depart_date=depart_date,
            return_date=return_date,
            status="blocked",
            seconds=secs,
            adults=adults,
            error_code="RATE_LIMITED",
            error_message=f"{e.reason}: {e}",
        )
        log_fetch(
            conn,
            observed=observed,
            phase="search",
            source="skyscanner",
            origin=job["origin"],
            dest=job["dest"],
            direction=job["direction"],
            trip_type=job["trip_type"],
            trip_days=job["trip_days"],
            departure_date=depart_date,
            adults=adults,
            ok=False,
            seconds=secs,
            error_code="RATE_LIMITED",
            error=f"{e.reason}: {e}",
        )
        pool.on_skyscanner_rate_limited(e)
        return False
    except Exception as e:
        secs = time.monotonic() - t0
        code = str(getattr(e, "code", type(e).__name__))
        _store_search_result(
            conn,
            observed=observed,
            source="skyscanner",
            job=job,
            depart_date=depart_date,
            return_date=return_date,
            status="error",
            seconds=secs,
            adults=adults,
            error_code=code,
            error_message=str(e),
        )
        log_fetch(
            conn,
            observed=observed,
            phase="search",
            source="skyscanner",
            origin=job["origin"],
            dest=job["dest"],
            direction=job["direction"],
            trip_type=job["trip_type"],
            trip_days=job["trip_days"],
            departure_date=depart_date,
            adults=adults,
            ok=False,
            seconds=secs,
            error_code=code,
            error=str(e),
        )
        log.warning("스카이스캐너 검색 실패 %s (%s, %d인): %s", job_tag(job), depart_date, adults, e)
        if isinstance(e, (BrowserUnavailableError, EntryStatusError)):
            pool.close_skyscanner()
        return False


# ---------------------------------------------------------------- 오케스트레이션 (네이버 ∥ 스카이스캐너 소스별 2스레드 병렬)
def _run_naver_history_batch(
    conn: sqlite3.Connection,
    pool: SessionPool,
    data_dir: Path,
    observed: str,
    batch_label: str,
    batch_routes: list[tuple[str, str]],
    batch_dates: list[str],
    history_interval: float,
    summary: dict[str, Any],
) -> None:
    if not batch_routes or not batch_dates:
        return
    log.info(
        "[네이버 워커] 지난 60일 가격변동(%s) 시작: 노선 %d개 × 9종 × 출발일 %s",
        batch_label,
        len(batch_routes),
        batch_dates,
    )
    for depart_date in batch_dates:
        for origin, dest in batch_routes:
            ran_any = False
            for job in trip_jobs_for(origin, dest, skyscanner_calendar_only=False):
                if already_fetched_history(conn, observed, job, depart_date):
                    continue
                ran_any = True
                n_pts = collect_naver_history_job(conn, pool, data_dir, observed, job, depart_date)
                if n_pts is not None:
                    summary["hist_naver_ok"] += 1
                    summary["hist_naver_points"] += n_pts
                time.sleep(history_interval)
            if ran_any:
                log.info(
                    "[네이버 60일이력(%s) %s %s-%s] 누적 %d건 / %d일치 포인트",
                    batch_label,
                    depart_date,
                    origin,
                    dest,
                    summary["hist_naver_ok"],
                    summary["hist_naver_points"],
                )


def _run_naver_worker(
    data_dir: Path,
    observed: str,
    phase: str,
    routes: list[tuple[str, str]],
    search_routes: list[tuple[str, str]],
    target_dates: list[str],
    history_dates: list[str],
    adults_list: list[int],
    search_dedup_days: int,
    cal_interval: float,
    history_interval: float,
    search_interval: float,
    summary: dict[str, Any],
) -> None:
    conn = connect(data_dir, init_schema=False)
    pool = SessionPool()
    try:
        if phase in ("all", "calendar"):
            done_cal = completed_calendar_jobs(conn, observed, "naver")
            log.info("[네이버 워커] 1단계 달력 시작: 노선 %d개 × 9종 (기존 완료 %d건)", len(routes), len(done_cal))
            for r_idx, (origin, dest) in enumerate(routes, 1):
                ran_any = False
                for job in trip_jobs_for(origin, dest, skyscanner_calendar_only=False):
                    key = (job["origin"], job["dest"], job["direction"], job["trip_type"], job["trip_days"])
                    if key in done_cal:
                        continue
                    ran_any = True
                    n_rows = collect_naver_calendar_job(conn, pool, data_dir, observed, job)
                    if n_rows is not None:
                        summary["cal_naver_ok"] += 1
                        summary["cal_naver_rows"] += n_rows
                        done_cal.add(key)
                    time.sleep(cal_interval)
                if ran_any:
                    log.info(
                        "[네이버 1단계 %d/%d] %s-%s 완료 (누적 %d건/%d행)",
                        r_idx,
                        len(routes),
                        origin,
                        dest,
                        summary["cal_naver_ok"],
                        summary["cal_naver_rows"],
                    )

        # 1.5단계: 주요 노선(NRT, HND, KIX, FUK, CTS, NGO, OKA) 지난 60일 가격변동 그래프 우선 백필 (D-7 ~ D-150 커버)
        if phase in ("all", "history"):
            _run_naver_history_batch(
                conn,
                pool,
                data_dir,
                observed,
                "주요노선",
                search_routes,
                history_dates,
                history_interval,
                summary,
            )

        if phase in ("all", "search"):
            log.info(
                "[네이버 워커] 2단계 실시간 검색 시작: 노선 %d개 × 9종 × 출발일 %s × 인원 %s (중복생략 %d일)",
                len(search_routes),
                target_dates,
                adults_list,
                search_dedup_days,
            )
            for adults in adults_list:
                if pool.naver_disabled_reason:
                    break
                for depart_date in target_dates:
                    if pool.naver_disabled_reason:
                        break
                    for origin, dest in search_routes:
                        if pool.naver_disabled_reason:
                            break
                        ran_any = False
                        for job in trip_jobs_for(origin, dest, skyscanner_calendar_only=False):
                            if already_searched(
                                conn,
                                observed,
                                "naver",
                                job,
                                depart_date,
                                adults=adults,
                                dedup_days=search_dedup_days,
                                min_dates=len(target_dates),
                            ):
                                continue
                            if not pool.naver_available():
                                if pool.naver_disabled_reason:
                                    break
                                wait_left = pool.naver_cooldown_until - time.monotonic()
                                if wait_left > 0:
                                    log.info("[네이버 2단계] 쿨다운 대기 %.0f초", wait_left)
                                    time.sleep(wait_left + 1.0)
                            if not pool.naver_available():
                                break
                            ran_any = True
                            if collect_naver_search_job(
                                conn, pool, data_dir, observed, job, depart_date, adults=adults
                            ):
                                summary["search_naver_ok"] += 1
                            time.sleep(search_interval)
                        if ran_any:
                            log.info(
                                "[네이버 2단계 %d인 %s %s-%s] 누적 검색 성공: %d건",
                                adults,
                                depart_date,
                                origin,
                                dest,
                                summary["search_naver_ok"],
                            )

        # 3단계: 나머지 소도시 직항 노선의 지난 60일 가격변동 그래프 백필
        if phase in ("all", "history"):
            regional_routes = [r for r in routes if r not in set(search_routes)]
            _run_naver_history_batch(
                conn,
                pool,
                data_dir,
                observed,
                "지방노선",
                regional_routes,
                target_dates,
                history_interval,
                summary,
            )
    except Exception:
        log.exception("[네이버 워커] 예기치 않은 예외")
    finally:
        pool.close_all()
        conn.close()


def _run_skyscanner_worker(
    data_dir: Path,
    observed: str,
    phase: str,
    routes: list[tuple[str, str]],
    search_routes: list[tuple[str, str]],
    target_dates: list[str],
    adults_list: list[int],
    search_dedup_days: int,
    cal_interval: float,
    search_interval: float,
    daily_sky_search_cap: int,
    run_sky_search_cap: int,
    max_sky_blocks: int,
    summary: dict[str, Any],
) -> None:
    conn = connect(data_dir, init_schema=False)
    pool = SessionPool(max_sky_blocks=max_sky_blocks)
    try:
        if phase in ("all", "calendar"):
            done_cal = completed_calendar_jobs(conn, observed, "skyscanner")
            log.info(
                "[스카이스캐너 워커] 1단계 달력 시작: 노선 %d개 × 편도 2종 (기존 완료 %d건)",
                len(routes),
                len(done_cal),
            )
            for r_idx, (origin, dest) in enumerate(routes, 1):
                ran_any = False
                for job in trip_jobs_for(origin, dest, skyscanner_calendar_only=True):
                    key = (job["origin"], job["dest"], job["direction"], job["trip_type"], job["trip_days"])
                    if key in done_cal:
                        continue
                    if not pool.skyscanner_available():
                        if pool.sky_disabled_reason:
                            break
                        wait_left = pool.sky_cooldown_until - time.monotonic()
                        if wait_left > 0:
                            log.info("[스카이스캐너 1단계] 쿨다운 대기 %.0f초", wait_left)
                            time.sleep(wait_left + 1.0)
                    if not pool.skyscanner_available():
                        break
                    ran_any = True
                    s_rows = collect_skyscanner_calendar_job(conn, pool, data_dir, observed, job)
                    if s_rows is not None:
                        summary["cal_sky_ok"] += 1
                        summary["cal_sky_rows"] += s_rows
                        done_cal.add(key)
                    time.sleep(cal_interval)
                if pool.sky_disabled_reason:
                    break
                if ran_any:
                    log.info(
                        "[스카이스캐너 1단계 %d/%d] %s-%s 완료 (누적 %d건/%d행)",
                        r_idx,
                        len(routes),
                        origin,
                        dest,
                        summary["cal_sky_ok"],
                        summary["cal_sky_rows"],
                    )

        if phase in ("all", "search") and not pool.sky_disabled_reason:
            with DB_LOCK:
                sky_used_today = conn.execute(
                    "SELECT COUNT(*) FROM fetch_log WHERE observed_date=? AND source='skyscanner' AND phase='search'",
                    (observed,),
                ).fetchone()[0]
            sky_used_run = 0
            log.info(
                "[스카이스캐너 워커] 2단계 실시간 검색 시작: 노선 %d개 × 9종 × 출발일 %s × 인원 %s "
                "(일상한 %d / 회당상한 %d / 금일사용 %d / 중복생략 %d일)",
                len(search_routes),
                target_dates,
                adults_list,
                daily_sky_search_cap,
                run_sky_search_cap,
                sky_used_today,
                search_dedup_days,
            )
            for adults in adults_list:
                if (
                    sky_used_today >= daily_sky_search_cap
                    or sky_used_run >= run_sky_search_cap
                    or pool.sky_disabled_reason
                ):
                    break
                for depart_date in target_dates:
                    if (
                        sky_used_today >= daily_sky_search_cap
                        or sky_used_run >= run_sky_search_cap
                        or pool.sky_disabled_reason
                    ):
                        break
                    for origin, dest in search_routes:
                        if (
                            sky_used_today >= daily_sky_search_cap
                            or sky_used_run >= run_sky_search_cap
                            or pool.sky_disabled_reason
                        ):
                            break
                        ran_any = False
                        for job in trip_jobs_for(origin, dest, skyscanner_calendar_only=False):
                            if sky_used_today >= daily_sky_search_cap or sky_used_run >= run_sky_search_cap:
                                break
                            if already_searched(
                                conn,
                                observed,
                                "skyscanner",
                                job,
                                depart_date,
                                adults=adults,
                                dedup_days=search_dedup_days,
                                min_dates=len(target_dates),
                            ):
                                continue
                            if not pool.skyscanner_available():
                                if pool.sky_disabled_reason:
                                    break
                                wait_left = pool.sky_cooldown_until - time.monotonic()
                                if wait_left > 0:
                                    log.info("[스카이스캐너 2단계] 쿨다운 대기 %.0f초", wait_left)
                                    time.sleep(wait_left + 1.0)
                            if not pool.skyscanner_available():
                                break
                            ran_any = True
                            sky_used_today += 1
                            sky_used_run += 1
                            if collect_skyscanner_search_job(
                                conn, pool, data_dir, observed, job, depart_date, adults=adults
                            ):
                                summary["search_sky_ok"] += 1
                            time.sleep(search_interval)
                        if ran_any:
                            log.info(
                                "[스카이스캐너 2단계 %d인 %s %s-%s] 누적 검색 성공: %d건 (회당 %d/%d, 금일 %d/%d)",
                                adults,
                                depart_date,
                                origin,
                                dest,
                                summary["search_sky_ok"],
                                sky_used_run,
                                run_sky_search_cap,
                                sky_used_today,
                                daily_sky_search_cap,
                            )
    except Exception:
        log.exception("[스카이스캐너 워커] 예기치 않은 예외")
    finally:
        summary["sky_disabled"] = pool.sky_disabled_reason
        pool.close_all()
        conn.close()


def run_once(
    data_dir: Path,
    *,
    phase: str = "all",
    sources: set[str] = {"naver", "skyscanner"},
    naver_cal_interval: float = 2.5,
    naver_history_interval: float = 1.8,
    sky_cal_interval: float = 4.0,
    naver_search_interval: float = 3.5,
    sky_search_interval: float = 7.0,
    lead_days: list[int] | None = None,
    history_lead_days: list[int] | None = None,
    extra_dates: list[str] | None = None,
    all_search_routes: bool = False,
    limit_routes: int | None = None,
    dests: set[str] | None = None,
    adults_list: list[int] | None = None,
    search_dedup_days: int = 0,
    daily_sky_search_cap: int = 240,
    run_sky_search_cap: int | None = None,
    max_sky_blocks: int = 4,
    force_discover: bool = False,
    discover_only: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    adults_list = adults_list or [1]
    run_cap = run_sky_search_cap if run_sky_search_cap is not None else daily_sky_search_cap
    observed_dt = today_kst()
    observed = observed_dt.isoformat()
    conn = connect(data_dir, init_schema=True)
    discover_pool = SessionPool()
    t0 = time.monotonic()

    summary: dict[str, Any] = {
        "observed_date": observed,
        "parallel_sources": sorted(sources),
        "adults_list": adults_list,
        "cal_naver_ok": 0,
        "cal_naver_rows": 0,
        "cal_sky_ok": 0,
        "cal_sky_rows": 0,
        "hist_naver_ok": 0,
        "hist_naver_points": 0,
        "search_naver_ok": 0,
        "search_sky_ok": 0,
        "sky_disabled": None,
    }

    try:
        if force_discover or discover_only or needs_discovery(conn, observed_dt):
            discover_routes(conn, discover_pool, observed_dt)
        discover_pool.close_all()
        if discover_only:
            return summary

        routes = active_routes(conn, observed_dt)
        if dests:
            routes = [r for r in routes if r[1] in dests]
        if smoke:
            smoke_targets = [("ICN", "NRT"), ("CJJ", "FUK")]
            routes = [r for r in smoke_targets if r in routes] or smoke_targets
        elif limit_routes:
            routes = routes[:limit_routes]

        if not routes:
            log.error("수집할 일본 직항 노선이 없습니다.")
            return summary

        extras = extra_dates if extra_dates is not None else list(DEFAULT_EXTRA_DATES)
        target_dates = (
            [(observed_dt + dt.timedelta(days=30)).isoformat()]
            if smoke
            else build_target_dates(
                observed_dt,
                lead_days if lead_days is not None else list(DEFAULT_LEAD_DAYS),
                extras,
            )
        )
        history_dates = (
            [(observed_dt + dt.timedelta(days=30)).isoformat()]
            if smoke
            else build_target_dates(
                observed_dt,
                history_lead_days if history_lead_days is not None else list(DEFAULT_HISTORY_LEAD_DAYS),
                extras,
            )
        )
        search_routes = (
            routes
            if (smoke or all_search_routes or limit_routes)
            else [r for r in routes if r[1] in PRIORITY_DESTS]
        )
    finally:
        discover_pool.close_all()
        conn.close()

    # 소스별 독립 프로필·레이트리미터를 활용하는 2스레드 병렬 실행 (네이버 1워커 ∥ 스카이스캐너 1워커)
    threads: list[threading.Thread] = []
    if "naver" in sources:
        threads.append(
            threading.Thread(
                target=_run_naver_worker,
                name="naver-worker",
                args=(
                    data_dir,
                    observed,
                    phase,
                    routes,
                    search_routes,
                    target_dates,
                    history_dates,
                    adults_list,
                    search_dedup_days,
                    naver_cal_interval,
                    naver_history_interval,
                    naver_search_interval,
                    summary,
                ),
                daemon=True,
            )
        )
    if "skyscanner" in sources and phase != "history":
        threads.append(
            threading.Thread(
                target=_run_skyscanner_worker,
                name="skyscanner-worker",
                args=(
                    data_dir,
                    observed,
                    phase,
                    routes,
                    search_routes,
                    target_dates,
                    adults_list,
                    search_dedup_days,
                    sky_cal_interval,
                    sky_search_interval,
                    daily_sky_search_cap,
                    run_cap,
                    max_sky_blocks,
                    summary,
                ),
                daemon=True,
            )
        )

    for th in threads:
        th.start()
    for th in threads:
        th.join()

    summary["minutes"] = round((time.monotonic() - t0) / 60.0, 1)
    log.info("병렬 수집 종료 요약: %s", json.dumps(summary, ensure_ascii=False))
    return summary


def daemon(at: str, run_now: bool, post_cmd: str | None, run_kwargs: dict[str, Any]) -> None:
    hh, mm = map(int, at.split(":"))
    if run_now:
        try:
            run_once(**run_kwargs)
        except Exception:
            log.exception("초기 수집 중 예외")
        if post_cmd:
            subprocess.run(post_cmd, shell=True, check=False)

    while True:
        now = now_kst()
        nxt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if nxt <= now:
            nxt += dt.timedelta(days=1)
        log.info("다음 baenggipyo 정기 수집 시각: %s", nxt.isoformat(timespec="minutes"))
        time.sleep((nxt - now).total_seconds())
        try:
            run_once(**run_kwargs)
        except Exception:
            log.exception("정기 수집 중 예외")
        if post_cmd:
            subprocess.run(post_cmd, shell=True, check=False)


def print_status(data_dir: Path) -> None:
    db_file = data_dir / "baenggipyo.db"
    if not db_file.exists():
        print(f"DB 없음: {db_file}")
        return
    conn = connect(data_dir)
    q = lambda sql, *a: conn.execute(sql, a).fetchall()

    print("=== 1. 일본 직항 노선 수 ===")
    print(" ", q("SELECT origin, COUNT(*) FROM routes GROUP BY origin ORDER BY origin"))

    print("\n=== 2. 날짜별 가격 달력 (calendar_prices) ===")
    for row in q(
        "SELECT observed_date, source, trip_type, COUNT(DISTINCT origin||'-'||dest), COUNT(*) "
        "FROM calendar_prices GROUP BY observed_date, source, trip_type "
        "ORDER BY observed_date DESC, source, trip_type LIMIT 12"
    ):
        print(f"  {row[0]} | {row[1]:10s} | {row[2]:2s} | 노선 {row[3]:2d}개 | 가격행 {row[4]:7,d}")

    print("\n=== 2-B. 지난 60일 가격 변동 백필 (price_history_points) ===")
    hist_meta = q(
        "SELECT COUNT(*), COUNT(DISTINCT origin||'-'||dest), MIN(observed_date), MAX(observed_date), "
        "MIN(lead_days), MAX(lead_days) FROM price_history_points"
    )[0]
    print(
        f"  적재 포인트: {hist_meta[0]:,}행 | 노선: {hist_meta[1]}개 | 과거 조회일 범위: {hist_meta[2]} ~ {hist_meta[3]} "
        f"| 리드타임: 출발 {hist_meta[4]}일 전 ~ {hist_meta[5]}일 전"
    )
    for row in q(
        "SELECT origin, dest, direction, trip_type, trip_days, departure_date, COUNT(*), "
        "MIN(lowest_krw), CAST(ROUND(AVG(lowest_krw)) AS INTEGER), MAX(lowest_krw) "
        "FROM price_history_points "
        "GROUP BY origin, dest, direction, trip_type, trip_days, departure_date "
        "ORDER BY origin, dest, trip_days LIMIT 10"
    ):
        kind = f"{row[2]}/OW" if row[3] == "OW" else f"{row[4]-1}박{row[4]}일(RT{row[4]})"
        print(
            f"  {row[0]}->{row[1]} [{kind:13s}] 출발 {row[5]} | 과거 {row[6]:2d}일치 | "
            f"최저 {row[7]:,}원 / 평균 {row[8]:,}원 / 최고 {row[9]:,}원"
        )

    print("\n=== 3. 실시간 항공편 검색 (flight_searches: 편도 + 2박3일~8박9일 왕복, 성인 1~4인) ===")
    for row in q(
        "SELECT observed_date, source, adults, status, COUNT(*), COALESCE(SUM(returned_count), 0) "
        "FROM flight_searches GROUP BY observed_date, source, adults, status "
        "ORDER BY observed_date DESC, adults, source, status LIMIT 32"
    ):
        print(f"  {row[0]} | {row[1]:10s} | {row[2]}인 | {row[3]:7s} | 검색 {row[4]:4d}회 | 여정 {row[5]:5,d}건")

    print("\n=== 4. 네이버 vs 스카이스캐너 실시간 가격 비교 샘플 (v_flight_search_compare) ===")
    print("  ※ browser_url 확인은 반드시 실제 브라우저에서만 열 것 (직접 HTML 크롤링 금지)")
    for row in q(
        "SELECT origin, dest, direction, trip_type, trip_days, departure_date, return_date, "
        "naver_general_krw, naver_card_krw, skyscanner_krw, diff_sky_minus_naver_general_krw, "
        "skyscanner_cheapest_seller, skyscanner_browser_url "
        "FROM v_flight_search_compare ORDER BY observed_date DESC, origin, dest, trip_days LIMIT 12"
    ):
        kind = f"{row[2]}/OW" if row[3] == "OW" else f"{row[4]-1}박{row[4]}일(RT{row[4]})"
        card_s = f" (카드 {row[8]:,}원)" if row[8] else ""
        print(
            f"  {row[0]}->{row[1]} [{kind:13s}] {row[5]}"
            + (f"~{row[6]}" if row[6] else "")
            + f" | 네이버 {row[7]:,}원{card_s} vs 스카이스캐너 {row[9]:,}원 "
            + f"(차이 {row[10]:+,}원, {row[11]})"
        )
        print(f"    URL(브라우저 확인용): {row[12]}")

    errs = q(
        "SELECT fetched_at, source, phase, origin, dest, trip_type, trip_days, error_code, error "
        "FROM fetch_log WHERE ok=0 ORDER BY id DESC LIMIT 5"
    )
    if errs:
        print("\n=== 최근 오류 (최대 5건) ===")
        for e in errs:
            print(" ", e)
    conn.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="대표 2개 노선(ICN-NRT, CJJ-FUK) 9종 빠른 검증 수집")
    mode.add_argument("--once", action="store_true", help="오늘분 전체 1회 수집 (이미 수집된 항목은 건너뜀)")
    mode.add_argument("--discover", action="store_true", help="노선 목록만 갱신")
    mode.add_argument("--daemon", action="store_true", help="매일 --at 시각(KST)에 정기 수집")
    mode.add_argument("--status", action="store_true", help="수집 DB 현황 및 가격 비교 출력")

    ap.add_argument("--phase", choices=["all", "calendar", "history", "search"], default="all")
    ap.add_argument("--sources", default="naver,skyscanner", help="쉼표 구분: naver,skyscanner")
    ap.add_argument("--at", default="04:00", help="데몬 실행 시각 (KST, 기본 04:00)")
    ap.add_argument("--now", action="store_true", help="데몬 시작 직후 즉시 1회 수집")
    ap.add_argument("--naver-cal-interval", type=float, default=2.5)
    ap.add_argument("--naver-history-interval", type=float, default=1.8)
    ap.add_argument("--sky-cal-interval", type=float, default=4.0)
    ap.add_argument("--naver-search-interval", type=float, default=3.5)
    ap.add_argument("--sky-search-interval", type=float, default=7.0)
    ap.add_argument("--lead-days", default="14,30,60", help="실시간 검색 출발 n일 후 날짜 목록 (쉼표 구분)")
    ap.add_argument("--history-lead-days", default="7,14,30,45,60,90", help="60일 가격변동 출발 n일 후 날짜 목록")
    ap.add_argument("--extra-dates", default="2027-02-10", help="고정 추적 출발일 목록 (쉼표 구분)")
    ap.add_argument("--all-search-routes", action="store_true", help="2단계 실시간 검색을 전체 일본 노선으로 확장")
    ap.add_argument("--limit-routes", type=int, help="앞의 n개 노선만 수집")
    ap.add_argument("--dests", help="특정 목적지 공항 코드만 수집 (쉼표 구분, 예: FUK,KIX,NRT,HND,CTS,NGO)")
    ap.add_argument("--adults", default="1", help="2단계 실시간 검색 성인 인원 목록 (예: 1,2,3,4)")
    ap.add_argument("--search-dedup-days", type=int, default=0, help="최근 N일 내 이미 수집된 (노선,종류,인원) 조합 건너뛰기 (다일 분할 누적용)")
    ap.add_argument("--daily-sky-search-cap", type=int, default=240, help="하루 스카이스캐너 실시간 검색 최대 횟수")
    ap.add_argument("--run-sky-search-cap", type=int, help="1회 실행당 스카이스캐너 실시간 검색 최대 횟수 (기본: daily cap)")
    ap.add_argument("--max-sky-blocks", type=int, default=4, help="하루 스카이스캐너 쿨다운 최대 허용 횟수")
    ap.add_argument("--rediscover", action="store_true", help="노선 목록 강제 재탐색")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--post-cmd", help="데몬 수집 후 실행할 셸 명령")
    args = ap.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    (args.data_dir / "logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(threadName)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(args.data_dir / "logs" / "collector.log", encoding="utf-8"),
        ],
    )
    logging.Formatter.converter = lambda *a: now_kst().timetuple()

    if args.status:
        print_status(args.data_dir)
        return

    lead_days = [int(x) for x in args.lead_days.split(",") if x.strip()]
    history_lead_days = [int(x) for x in args.history_lead_days.split(",") if x.strip()]
    extra_dates = [x.strip() for x in args.extra_dates.split(",") if x.strip()]
    adults_list = [int(x) for x in args.adults.split(",") if x.strip()]
    sources = {x.strip() for x in args.sources.split(",") if x.strip()}
    dests = {x.strip().upper() for x in args.dests.split(",") if x.strip()} if args.dests else None

    run_kwargs = dict(
        data_dir=args.data_dir,
        phase=args.phase,
        sources=sources,
        naver_cal_interval=args.naver_cal_interval,
        naver_history_interval=args.naver_history_interval,
        sky_cal_interval=args.sky_cal_interval,
        naver_search_interval=args.naver_search_interval,
        sky_search_interval=args.sky_search_interval,
        lead_days=lead_days,
        history_lead_days=history_lead_days,
        extra_dates=extra_dates,
        all_search_routes=args.all_search_routes,
        limit_routes=args.limit_routes,
        dests=dests,
        adults_list=adults_list,
        search_dedup_days=args.search_dedup_days,
        daily_sky_search_cap=args.daily_sky_search_cap,
        run_sky_search_cap=args.run_sky_search_cap,
        max_sky_blocks=args.max_sky_blocks,
        force_discover=args.rediscover,
        discover_only=args.discover,
        smoke=args.smoke,
    )

    if args.daemon:
        daemon(args.at, args.now, args.post_cmd, run_kwargs)
    else:
        run_once(**run_kwargs)


if __name__ == "__main__":
    main()
