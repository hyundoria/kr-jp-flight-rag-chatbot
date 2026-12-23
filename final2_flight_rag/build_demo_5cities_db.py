#!/usr/bin/env python3
"""시연용 주요 5개 도시(FUK, KIX, NRT, HND, CTS, NGO) 네이버+스카이스캐너 통합 DB 빌더.

- cnucomai 메인 DB(스카이스캐너) + 맥 수집 DB(네이버)에서
  5개 주요 도시(11개 노선)와 지정 기간(기본 observed_date >= 2026-12-21)만
  무손실 병합해 `outputs/demo_5cities/demo_5cities.db`를 생성한다.
- `flight_searches` -> `flight_itineraries` 외래키(search_id)를 깔끔하게 재매핑하고
  `PRAGMA foreign_key_check` 0건을 검증한다.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

DEMO_DESTS = ("FUK", "KIX", "NRT", "HND", "CTS", "NGO")
DEST_PH = ",".join("?" * len(DEMO_DESTS))


def _copy_schema(src_db: Path, dst_conn: sqlite3.Connection) -> None:
    sconn = sqlite3.connect(src_db)
    try:
        rows = sconn.execute(
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' "
            "ORDER BY CASE type WHEN 'table' THEN 0 WHEN 'index' THEN 1 WHEN 'view' THEN 2 ELSE 3 END"
        ).fetchall()
        for _, _, sql in rows:
            dst_conn.execute(sql)
        dst_conn.commit()
    finally:
        sconn.close()


def _merge_source(
    dst_conn: sqlite3.Connection,
    src_db: Path,
    *,
    source_name: str,
    since_date: str,
) -> dict[str, int]:
    if not src_db.exists():
        return {"cal": 0, "hist": 0, "searches": 0, "itins": 0}
    sconn = sqlite3.connect(src_db, timeout=30)
    stats = {"cal": 0, "hist": 0, "searches": 0, "itins": 0}
    try:
        # 1) routes (5개 주요 도시 11개 노선만)
        r_cols = [c[1] for c in sconn.execute("PRAGMA table_info(routes)")]
        r_rows = sconn.execute(
            f"SELECT * FROM routes WHERE dest IN ({DEST_PH})", DEMO_DESTS
        ).fetchall()
        if r_rows:
            dst_conn.executemany(
                f"INSERT OR REPLACE INTO routes ({','.join(r_cols)}) VALUES ({','.join('?' * len(r_cols))})",
                r_rows,
            )

        # 2) places_cache (해당 source의 ICN/CJJ + 5개 도시 공항만)
        p_codes = ("ICN", "CJJ", *DEMO_DESTS)
        p_ph = ",".join("?" * len(p_codes))
        p_cols = [c[1] for c in sconn.execute("PRAGMA table_info(places_cache)")]
        p_rows = sconn.execute(
            f"SELECT * FROM places_cache WHERE source=? AND code IN ({p_ph})",
            (source_name, *p_codes),
        ).fetchall()
        if p_rows:
            dst_conn.executemany(
                f"INSERT OR REPLACE INTO places_cache ({','.join(p_cols)}) VALUES ({','.join('?' * len(p_cols))})",
                p_rows,
            )

        # 3) calendar_prices
        c_cols = [c[1] for c in sconn.execute("PRAGMA table_info(calendar_prices)")]
        c_rows = sconn.execute(
            f"SELECT * FROM calendar_prices WHERE source=? AND observed_date >= ? AND dest IN ({DEST_PH})",
            (source_name, since_date, *DEMO_DESTS),
        ).fetchall()
        if c_rows:
            dst_conn.executemany(
                f"INSERT OR REPLACE INTO calendar_prices ({','.join(c_cols)}) VALUES ({','.join('?' * len(c_cols))})",
                c_rows,
            )
            stats["cal"] = len(c_rows)

        # 4) price_history_points (네이버 60일 가격 변동 이력 — 최신 fetched_date 기준 전체 포인트 유지)
        if source_name == "naver":
            h_cols = [c[1] for c in sconn.execute("PRAGMA table_info(price_history_points)")]
            h_rows = sconn.execute(
                f"SELECT * FROM price_history_points WHERE dest IN ({DEST_PH})",
                DEMO_DESTS,
            ).fetchall()
            if h_rows:
                dst_conn.executemany(
                    f"INSERT OR REPLACE INTO price_history_points ({','.join(h_cols)}) VALUES ({','.join('?' * len(h_cols))})",
                    h_rows,
                )
                stats["hist"] = len(h_rows)

        # 5) flight_searches + flight_itineraries (search_id FK 재매핑)
        fs_cols = [c[1] for c in sconn.execute("PRAGMA table_info(flight_searches)")]
        fs_no_id = [c for c in fs_cols if c != "id"]
        fi_cols = [c[1] for c in sconn.execute("PRAGMA table_info(flight_itineraries)")]
        fi_no_sid = [c for c in fi_cols if c != "search_id"]

        s_rows = sconn.execute(
            f"SELECT id, {','.join(fs_no_id)} FROM flight_searches "
            f"WHERE source=? AND observed_date >= ? AND dest IN ({DEST_PH}) AND adults IN (1, 2)",
            (source_name, since_date, *DEMO_DESTS),
        ).fetchall()

        ins_fs = f"INSERT INTO flight_searches ({','.join(fs_no_id)}) VALUES ({','.join('?' * len(fs_no_id))})"
        ins_fi = (
            f"INSERT INTO flight_itineraries (search_id, {','.join(fi_no_sid)}) "
            f"VALUES ({','.join('?' * (len(fi_no_sid) + 1))})"
        )
        for row in s_rows:
            old_id, vals = row[0], row[1:]
            cur = dst_conn.execute(ins_fs, vals)
            new_id = cur.lastrowid
            stats["searches"] += 1
            it_rows = sconn.execute(
                f"SELECT {','.join(fi_no_sid)} FROM flight_itineraries WHERE search_id=?",
                (old_id,),
            ).fetchall()
            if it_rows:
                dst_conn.executemany(ins_fi, [(new_id, *ir) for ir in it_rows])
                stats["itins"] += len(it_rows)

        dst_conn.commit()
    finally:
        sconn.close()
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build demo_5cities merged SQLite DB")
    ap.add_argument("--sky-db", type=Path, default=Path("data/baenggipyo/baenggipyo.db"))
    ap.add_argument("--naver-db", type=Path, default=Path("outputs/demo_5cities/mac_naver.db"))
    ap.add_argument("--out-db", type=Path, default=Path("outputs/demo_5cities/demo_5cities.db"))
    ap.add_argument("--since", default="2026-12-21", help="병합 시작 observed_date (YYYY-MM-DD)")
    a = ap.parse_args()

    a.out_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = a.out_db.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    dst = sqlite3.connect(tmp_db)
    try:
        dst.execute("PRAGMA foreign_keys = ON")
        _copy_schema(a.sky_db, dst)
        st_sky = _merge_source(dst, a.sky_db, source_name="skyscanner", since_date=a.since)
        st_nv = _merge_source(dst, a.naver_db, source_name="naver", since_date=a.since)
        fk = dst.execute("PRAGMA foreign_key_check").fetchall()
        assert not fk, f"FK violation: {fk[:3]}"
    finally:
        dst.close()

    tmp_db.replace(a.out_db)
    print(f"[demo_5cities] DB 생성 완료 -> {a.out_db}")
    print(f"  skyscanner (>= {a.since}): {st_sky}")
    print(f"  naver      (>= {a.since}): {st_nv}")


if __name__ == "__main__":
    main()
