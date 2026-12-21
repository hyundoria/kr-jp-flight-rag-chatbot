"""네이버 항공권 가격 달력 수집기 (인천·청주 ↔ 일본 직항 노선).

수집 대상 (노선마다 하루 7번 요청)
- out/OW      : 한국 → 일본 편도, 출발일별 직항 최저가 (약 1년치)
- in/OW       : 일본 → 한국 편도, 출발일별 직항 최저가
- out/RT{3..7}: 한국 출발 왕복, 여행 일수 3~7일 (2박3일 ~ 6박7일), 출발일별 직항 최저가

노선 목록은 `minPricesByDestination`(어디든지, 직항만, 일본, 향후 12개월)으로 7일마다 갱신한다.

요청 예절: 요청 사이 `--interval`초(기본 15초) 대기, 재시도 없음.
실패하면 10분 쉬고 다음 항목으로 넘어가며, 연속 3번 실패하면 그날 수집을 중단한다.
같은 날 다시 실행하면 이미 성공한 항목은 건너뛴다.

의존성: requests 만 (서버의 시스템 python3 + venv 에서 돌리기 위해 프로젝트의 다른 모듈을 import 하지 않는다).

사용 예
    python -m final2_flight_rag.naver_collect --once              # 지금 한 번 수집
    python -m final2_flight_rag.naver_collect --discover          # 노선 목록만 갱신
    python -m final2_flight_rag.naver_collect --daemon --at 09:00 # 매일 09:00(KST) 수집
    python -m final2_flight_rag.naver_collect --status            # 수집 현황
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import logging
import sqlite3
import sys
import time
from pathlib import Path

import requests

KST = dt.timezone(dt.timedelta(hours=9), "KST")  # 서머타임 없음. 서버에 tzdata 가 없어도 동작
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "data" / "naver"

ORIGINS = {"ICN": "인천", "CJJ": "청주"}
COUNTRY = "JP"
RT_TRIP_DAYS = [3, 4, 5, 6, 7]  # 가는 날과 오는 날을 모두 센다: 3 = 2박3일, 7 = 6박7일
DISCOVERY_EVERY_DAYS = 7
ROUTE_STALE_DAYS = 14  # 이 기간 동안 노선 탐색에 안 나오면 수집 대상에서 뺀다

GRAPHQL_URL = "https://flight-api.naver.com/graphql"
HEADERS = {
    "Content-Type": "application/json",
    "Accept-Language": "ko-KR,ko;q=0.9",
    "Origin": "https://flight.naver.com",
    "Referer": "https://flight.naver.com/",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36",
}

Q_BY_DATE = """query minPricesByDate($departureLocationCode: String, $departureLocationType: String, $arrivalLocationCode: String, $arrivalLocationType: String, $departureDate: String, $groupByDepartureDate: Boolean, $isNonstop: Boolean, $tripDays: [Int!], $tripType: String) {
  minPricesByDate(departureLocationCode: $departureLocationCode, departureLocationType: $departureLocationType, arrivalLocationCode: $arrivalLocationCode, arrivalLocationType: $arrivalLocationType, departureDate: $departureDate, groupByDepartureDate: $groupByDepartureDate, isNonstop: $isNonstop, tripDays: $tripDays, tripType: $tripType) { departureDate returnDate minPrice tripType airlineCodes stops } }"""

Q_BY_DEST = """query minPricesByDestination($departureLocationCode: String, $departureMonths: [String!], $isDomestic: Boolean, $isNonstop: Boolean, $size: Int, $tripDays: [Int!], $tripType: String, $countryCodes: [String!], $duration: [Int!], $price: [Int!], $isMappable: Boolean) {
  minPricesByDestination(departureLocationCode: $departureLocationCode, departureMonths: $departureMonths, isDomestic: $isDomestic, isNonstop: $isNonstop, size: $size, tripDays: $tripDays, tripType: $tripType, countryCodes: $countryCodes, duration: $duration, price: $price, isMappable: $isMappable) {
    origin { airportCode } destination { airportCode cityName isDomestic } departureDate returnDate countryCode minPrice stops airlineCodes duration tripDays tripType } }"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS discovery (
    observed_date TEXT NOT NULL, origin TEXT NOT NULL, dest TEXT NOT NULL, city TEXT,
    min_price INTEGER, departure_date TEXT, return_date TEXT, airlines TEXT,
    PRIMARY KEY (observed_date, origin, dest)
);
CREATE TABLE IF NOT EXISTS routes (
    origin TEXT NOT NULL, dest TEXT NOT NULL, city TEXT,
    first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
    PRIMARY KEY (origin, dest)
);
CREATE TABLE IF NOT EXISTS calendar_prices (
    observed_date  TEXT NOT NULL,     -- 수집일 (KST, YYYY-MM-DD)
    origin         TEXT NOT NULL,     -- 한국 공항 (ICN/CJJ)
    dest           TEXT NOT NULL,     -- 일본 공항
    direction      TEXT NOT NULL,     -- out: 한국→일본, in: 일본→한국
    trip_type      TEXT NOT NULL,     -- OW / RT
    trip_days      INTEGER NOT NULL,  -- 편도 0, 왕복 3~7
    departure_date TEXT NOT NULL,     -- 이 방향 첫 비행 출발일 (YYYY-MM-DD)
    return_date    TEXT,              -- 왕복 귀국일
    min_price      INTEGER NOT NULL,  -- 원 (성인 1명, 직항)
    airlines       TEXT,
    stops          INTEGER,
    PRIMARY KEY (observed_date, origin, dest, direction, trip_type, trip_days, departure_date)
);
CREATE TABLE IF NOT EXISTS fetch_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fetched_at TEXT NOT NULL, observed_date TEXT NOT NULL, op TEXT NOT NULL,
    origin TEXT, dest TEXT, direction TEXT, trip_type TEXT, trip_days INTEGER,
    http_status INTEGER, ok INTEGER NOT NULL, n_rows INTEGER, bytes INTEGER, seconds REAL, error TEXT
);
CREATE INDEX IF NOT EXISTS idx_fetch_ok ON fetch_log (observed_date, ok);
CREATE INDEX IF NOT EXISTS idx_cal_route ON calendar_prices (origin, dest, direction, trip_type, trip_days, departure_date);
"""

log = logging.getLogger("naver_collect")


class Blocked(RuntimeError):
    """연속 실패로 그날 수집을 중단할 때."""


# ---------------------------------------------------------------- 저장소
def connect(data_dir: Path) -> sqlite3.Connection:
    data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(data_dir / "naver.db")
    conn.executescript(SCHEMA)
    return conn


def today_kst() -> dt.date:
    return dt.datetime.now(KST).date()


def ymd(s: str | None) -> str | None:
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if s else None


# ---------------------------------------------------------------- 요청
class Client:
    def __init__(self, conn: sqlite3.Connection, data_dir: Path, observed: dt.date,
                 interval: float, fail_pause: float, max_consecutive_fail: int = 3):
        self.conn, self.data_dir, self.observed = conn, data_dir, observed
        self.interval, self.fail_pause, self.max_fail = interval, fail_pause, max_consecutive_fail
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.last_request = 0.0
        self.consecutive_fail = 0

    def _wait(self):
        delay = self.last_request + self.interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def call(self, op: str, query: str, variables: dict, meta: dict, raw_name: str) -> list | None:
        """요청 1번. 성공하면 결과 리스트, 실패하면 None (재시도 없음)."""
        self._wait()
        t0 = time.monotonic()
        status, body, err, rows = None, b"", None, None
        try:
            r = self.session.post(GRAPHQL_URL, json={"operationName": op, "query": query, "variables": variables},
                                  timeout=60)
            status, body = r.status_code, r.content
            if status != 200:
                err = f"HTTP {status}"
            else:
                d = r.json()
                if d.get("errors"):
                    err = json.dumps(d["errors"], ensure_ascii=False)[:500]
                else:
                    rows = (d.get("data") or {}).get(op)
                    if not isinstance(rows, list):
                        err, rows = "data 형식이 리스트가 아님", None
        except (requests.RequestException, ValueError) as e:
            err = f"{type(e).__name__}: {e}"[:500]
        secs = time.monotonic() - t0
        self.last_request = time.monotonic()

        if rows is not None:
            raw = self.data_dir / "raw" / self.observed.strftime("%Y%m%d") / f"{raw_name}.json.gz"
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_bytes(gzip.compress(body))
        self.conn.execute(
            "INSERT INTO fetch_log (fetched_at, observed_date, op, origin, dest, direction, trip_type, trip_days,"
            " http_status, ok, n_rows, bytes, seconds, error) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (dt.datetime.now(KST).isoformat(timespec="seconds"), self.observed.isoformat(), op,
             meta.get("origin"), meta.get("dest"), meta.get("direction"), meta.get("trip_type"), meta.get("trip_days"),
             status, int(rows is not None), len(rows) if rows is not None else None, len(body), round(secs, 2), err))
        self.conn.commit()

        if rows is None:
            self.consecutive_fail += 1
            log.warning("실패 %s %s (%d/%d 연속): %s", op, raw_name, self.consecutive_fail, self.max_fail, err)
            if self.consecutive_fail >= self.max_fail:
                raise Blocked(f"연속 {self.consecutive_fail}번 실패, 오늘 수집 중단 (마지막 오류: {err})")
            log.info("%.0f초 쉬고 다음 항목으로 넘어감", self.fail_pause)
            time.sleep(self.fail_pause)
            return None
        self.consecutive_fail = 0
        return rows


# ---------------------------------------------------------------- 노선 탐색
def months_ahead(start: dt.date, n: int = 12) -> list[str]:
    y, m = start.year, start.month
    out = []
    for _ in range(n):
        out.append(f"{y}{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def discover(client: Client) -> int:
    conn, today = client.conn, client.observed.isoformat()
    found = 0
    for origin in ORIGINS:
        variables = {"departureLocationCode": origin, "departureMonths": months_ahead(client.observed),
                     "isDomestic": False, "isNonstop": True, "countryCodes": [COUNTRY], "size": 200,
                     "tripType": "RT", "tripDays": [3, 7]}
        rows = client.call("minPricesByDestination", Q_BY_DEST, variables,
                           {"origin": origin}, f"discover_{origin}")
        if rows is None:
            continue
        for r in rows:
            dest = r["destination"]["airportCode"]
            if r.get("stops") != 0 or r.get("countryCode") != COUNTRY:
                continue
            city = r["destination"].get("cityName")
            conn.execute("INSERT OR REPLACE INTO discovery VALUES (?,?,?,?,?,?,?,?)",
                         (today, origin, dest, city, r.get("minPrice"), ymd(r.get("departureDate")),
                          ymd(r.get("returnDate")), ",".join(r.get("airlineCodes") or [])))
            conn.execute("INSERT INTO routes VALUES (?,?,?,?,?) ON CONFLICT(origin, dest) DO UPDATE SET "
                         "city=excluded.city, last_seen=excluded.last_seen",
                         (origin, dest, city, today, today))
            found += 1
        conn.commit()
        log.info("노선 탐색 %s: 일본 직항 %d곳", origin, sum(1 for r in rows if r.get("stops") == 0))
    return found


def needs_discovery(conn: sqlite3.Connection, today: dt.date) -> bool:
    last = conn.execute("SELECT MAX(observed_date) FROM discovery").fetchone()[0]
    return last is None or (today - dt.date.fromisoformat(last)).days >= DISCOVERY_EVERY_DAYS


def active_routes(conn: sqlite3.Connection, today: dt.date) -> list[tuple[str, str]]:
    since = (today - dt.timedelta(days=ROUTE_STALE_DAYS)).isoformat()
    return conn.execute("SELECT origin, dest FROM routes WHERE last_seen >= ? ORDER BY origin, dest",
                        (since,)).fetchall()


# ---------------------------------------------------------------- 달력 수집
def jobs_for(origin: str, dest: str) -> list[dict]:
    jobs = [dict(origin=origin, dest=dest, direction="out", trip_type="OW", trip_days=0),
            dict(origin=origin, dest=dest, direction="in", trip_type="OW", trip_days=0)]
    jobs += [dict(origin=origin, dest=dest, direction="out", trip_type="RT", trip_days=d) for d in RT_TRIP_DAYS]
    return jobs


def job_variables(job: dict) -> dict:
    dep, arr = (job["origin"], job["dest"]) if job["direction"] == "out" else (job["dest"], job["origin"])
    v = {"departureLocationCode": dep, "departureLocationType": "airport",
         "arrivalLocationCode": arr, "arrivalLocationType": "airport",
         "isNonstop": True, "tripType": job["trip_type"]}
    if job["trip_type"] == "RT":
        v.update(groupByDepartureDate=True, tripDays=[job["trip_days"], job["trip_days"]])
    return v


def job_name(job: dict) -> str:
    kind = "OW" if job["trip_type"] == "OW" else f"RT{job['trip_days']}"
    return f"{job['origin']}-{job['dest']}_{job['direction']}_{kind}"


def done_jobs(conn: sqlite3.Connection, observed: dt.date) -> set[tuple]:
    return set(conn.execute(
        "SELECT origin, dest, direction, trip_type, trip_days FROM fetch_log "
        "WHERE observed_date = ? AND ok = 1 AND op = 'minPricesByDate'", (observed.isoformat(),)).fetchall())


def store_calendar(conn: sqlite3.Connection, observed: dt.date, job: dict, rows: list) -> int:
    n = 0
    for r in rows:
        if r.get("minPrice") is None or not r.get("departureDate"):
            continue
        conn.execute(
            "INSERT OR REPLACE INTO calendar_prices VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (observed.isoformat(), job["origin"], job["dest"], job["direction"], job["trip_type"], job["trip_days"],
             ymd(r["departureDate"]), ymd(r.get("returnDate")), int(r["minPrice"]),
             ",".join(r.get("airlineCodes") or []), r.get("stops")))
        n += 1
    conn.commit()
    return n


def run_once(data_dir: Path, interval: float, fail_pause: float, force_discover: bool = False,
             discover_only: bool = False, limit_routes: int | None = None) -> dict:
    observed = today_kst()
    conn = connect(data_dir)
    client = Client(conn, data_dir, observed, interval, fail_pause)
    summary = {"observed_date": observed.isoformat(), "ok": 0, "failed": 0, "skipped": 0, "rows": 0,
               "aborted": None}
    t0 = time.monotonic()
    try:
        if force_discover or discover_only or needs_discovery(conn, observed):
            discover(client)
        if discover_only:
            return summary
        routes = active_routes(conn, observed)[:limit_routes] if limit_routes else active_routes(conn, observed)
        if not routes:
            raise Blocked("수집할 노선이 없음 (노선 탐색 실패?)")
        done = done_jobs(conn, observed)
        jobs = [j for o, d in routes for j in jobs_for(o, d)]
        log.info("수집 시작 %s: 노선 %d개, 요청 %d개 (이미 완료 %d개)", observed, len(routes), len(jobs),
                 sum(1 for j in jobs if tuple(j.values()) in done))
        for i, job in enumerate(jobs, 1):
            if tuple(job.values()) in done:
                summary["skipped"] += 1
                continue
            rows = client.call("minPricesByDate", Q_BY_DATE, job_variables(job), job, job_name(job))
            if rows is None:
                summary["failed"] += 1
                continue
            n = store_calendar(conn, observed, job, rows)
            summary["ok"] += 1
            summary["rows"] += n
            if i % 20 == 0 or i == len(jobs):
                log.info("진행 %d/%d (누적 %d행)", i, len(jobs), summary["rows"])
    except Blocked as e:
        summary["aborted"] = str(e)
        log.error("%s", e)
    finally:
        summary["minutes"] = round((time.monotonic() - t0) / 60, 1)
        log.info("수집 종료: %s", json.dumps(summary, ensure_ascii=False))
        conn.close()
    return summary


# ---------------------------------------------------------------- 실행 모드
def post(cmd: str | None):
    """수집 뒤 후속 작업 (예: 통계 문서·인덱스 재생성). 실패해도 데몬은 계속 돈다."""
    if not cmd:
        return
    import subprocess
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    log.info("후속 작업 종료 (exit %d): %s %s", r.returncode, r.stdout.strip()[-300:], r.stderr.strip()[-300:])


def daemon(data_dir: Path, at: str, interval: float, fail_pause: float, run_now: bool, post_cmd: str | None = None):
    hh, mm = map(int, at.split(":"))
    if run_now:
        run_once(data_dir, interval, fail_pause)
        post(post_cmd)
    while True:
        now = dt.datetime.now(KST)
        nxt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if nxt <= now:
            nxt += dt.timedelta(days=1)
        log.info("다음 수집: %s", nxt.isoformat(timespec="minutes"))
        time.sleep((nxt - now).total_seconds())
        try:
            run_once(data_dir, interval, fail_pause)
        except Exception:  # 예상 못 한 오류로 데몬이 죽지 않게
            log.exception("수집 중 예외")
        post(post_cmd)


def status(data_dir: Path):
    conn = connect(data_dir)
    q = lambda sql, *a: conn.execute(sql, a).fetchall()
    print("노선:", q("SELECT origin, COUNT(*) FROM routes GROUP BY origin"))
    print("수집일별 (성공 요청, 실패 요청, 가격 행):")
    for od, ok, bad in q("SELECT observed_date, SUM(ok), SUM(1-ok) FROM fetch_log GROUP BY observed_date "
                         "ORDER BY observed_date DESC LIMIT 14"):
        n = q("SELECT COUNT(*) FROM calendar_prices WHERE observed_date = ?", od)[0][0]
        print(f"  {od}  성공 {ok:4d}  실패 {bad:3d}  행 {n:7,d}")
    print("최근 오류:", q("SELECT fetched_at, op, origin, dest, direction, trip_type, trip_days, error FROM fetch_log "
                         "WHERE ok = 0 ORDER BY id DESC LIMIT 5"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="지금 한 번 수집")
    mode.add_argument("--discover", action="store_true", help="노선 목록만 갱신")
    mode.add_argument("--daemon", action="store_true", help="매일 --at 시각(KST)에 수집")
    mode.add_argument("--status", action="store_true", help="수집 현황 출력")
    ap.add_argument("--at", default="09:00", help="데몬 수집 시각 (KST, HH:MM)")
    ap.add_argument("--now", action="store_true", help="데몬 시작 직후 한 번 바로 수집")
    ap.add_argument("--interval", type=float, default=15.0, help="요청 사이 대기 (초)")
    ap.add_argument("--fail-pause", type=float, default=600.0, help="실패 후 대기 (초)")
    ap.add_argument("--limit-routes", type=int, help="시험용: 앞의 n개 노선만")
    ap.add_argument("--rediscover", action="store_true", help="--once 때 노선 탐색을 강제로 다시")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--post-cmd", help="데몬: 매일 수집이 끝난 뒤 실행할 셸 명령 (예: bash final2_flight_rag/rebuild_docs.sh)")
    args = ap.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    (args.data_dir / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(args.data_dir / "logs" / "collector.log", encoding="utf-8")])
    logging.Formatter.converter = lambda *a: dt.datetime.now(KST).timetuple()

    if args.status:
        status(args.data_dir)
    elif args.daemon:
        daemon(args.data_dir, args.at, args.interval, args.fail_pause, args.now, args.post_cmd)
    else:
        s = run_once(args.data_dir, args.interval, args.fail_pause, force_discover=args.rediscover,
                     discover_only=args.discover, limit_routes=args.limit_routes)
        sys.exit(1 if s["aborted"] else 0)


if __name__ == "__main__":
    main()
