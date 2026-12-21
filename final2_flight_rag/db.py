"""SQLite 저장소.

searches      : 조회 1회 = 1행 (어느 날, 어느 노선을, 어떤 결과로 조회했는지). 호출 예산 계산에도 쓴다.
offers        : 조회 결과의 항공권 후보들 (가격, 항공사, 경유 수, 시간)
price_history : 응답에 과거 가격 이력이 있을 때 저장 (스카이스캐너 엔진은 없음, 구조는 남겨 둠)
"""
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS searches (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    collected_date TEXT NOT NULL,          -- KST 기준 수집일 (YYYY-MM-DD)
    collected_at   TEXT NOT NULL,          -- KST ISO 시각
    origin         TEXT NOT NULL,
    dest           TEXT NOT NULL,
    outbound_date  TEXT NOT NULL,
    return_date    TEXT NOT NULL,
    status         TEXT NOT NULL,          -- ok / empty / error
    error          TEXT,
    serpapi_id     TEXT,
    lowest_price   INTEGER,                -- 전체 후보 중 최저가 (KRW, 왕복 총액)
    nonstop_price  INTEGER,                -- 왕복 모두 직항인 일정 중 최저가
    currency       TEXT,                   -- 응답에 찍힌 통화 (KRW가 아니면 경고)
    total_results  INTEGER,                -- 스카이스캐너가 찾은 전체 일정 수
    n_offers       INTEGER,                -- 응답에 실린 일정 수
    raw_path       TEXT,
    synthetic      INTEGER NOT NULL DEFAULT 0,
    UNIQUE (collected_date, origin, dest, outbound_date, return_date)
);
CREATE TABLE IF NOT EXISTS offers (
    search_id       INTEGER NOT NULL REFERENCES searches(id),
    rank            INTEGER NOT NULL,      -- 응답 순서 (sort_by=cheapest)
    price           INTEGER,
    agent           TEXT,                  -- 가장 싼 예매처 (항공사 또는 여행사)
    airlines        TEXT,
    flight_numbers  TEXT,
    stops           INTEGER,               -- 가는 편/오는 편 중 많은 쪽의 경유 수 (0 = 왕복 직항)
    total_duration  INTEGER,               -- 분 (왕복 합)
    depart_time     TEXT,
    arrive_time     TEXT,
    arrival_airport TEXT
);
CREATE TABLE IF NOT EXISTS price_history (
    origin        TEXT NOT NULL,
    dest          TEXT NOT NULL,
    outbound_date TEXT NOT NULL,
    return_date   TEXT NOT NULL,
    observed_date TEXT NOT NULL,
    price         INTEGER NOT NULL,
    search_id     INTEGER REFERENCES searches(id),
    UNIQUE (origin, dest, outbound_date, return_date, observed_date)
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def already_collected(conn, collected_date: str, origin: str, dest: str, outbound: str, ret: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM searches WHERE collected_date=? AND origin=? AND dest=? AND outbound_date=? AND return_date=?",
        (collected_date, origin, dest, outbound, ret),
    ).fetchone()
    return row is not None


def calls_used(conn, collected_date: str) -> tuple[int, int]:
    """(오늘 사용 호출 수, 이번 달 사용 호출 수). 실패한 호출도 보수적으로 센다. 합성 데이터는 제외."""
    day = conn.execute("SELECT COUNT(*) FROM searches WHERE synthetic=0 AND collected_date=?", (collected_date,)).fetchone()[0]
    month = conn.execute(
        "SELECT COUNT(*) FROM searches WHERE synthetic=0 AND substr(collected_date,1,7)=?", (collected_date[:7],)
    ).fetchone()[0]
    return day, month


def insert_search(conn, row: dict, offers: list[dict], history: list[tuple[str, int]]) -> int:
    cols = ", ".join(row)
    cur = conn.execute(f"INSERT INTO searches ({cols}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))
    sid = cur.lastrowid
    conn.executemany(
        "INSERT INTO offers (search_id, rank, price, agent, airlines, flight_numbers, stops, total_duration, depart_time, arrive_time, arrival_airport)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [(sid, o["rank"], o["price"], o["agent"], o["airlines"], o["flight_numbers"], o["stops"], o["total_duration"],
          o["depart_time"], o["arrive_time"], o["arrival_airport"]) for o in offers],
    )
    # 같은 날짜의 이력은 가장 최근 응답 값으로 덮어쓴다
    conn.executemany(
        "INSERT INTO price_history (origin, dest, outbound_date, return_date, observed_date, price, search_id) VALUES (?,?,?,?,?,?,?)"
        " ON CONFLICT(origin, dest, outbound_date, return_date, observed_date) DO UPDATE SET price=excluded.price, search_id=excluded.search_id",
        [(row["origin"], row["dest"], row["outbound_date"], row["return_date"], d, p, sid) for d, p in history],
    )
    conn.commit()
    return sid
