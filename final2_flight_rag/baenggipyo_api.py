"""baenggipyo 통합 항공권 RAG API 서버 (FastAPI).

실행:
    CUDA_VISIBLE_DEVICES=4 FINAL2_LLM=Qwen/Qwen3-4B \
    FINAL2_ADAPTER=outputs/final2_baenggipyo/lora_qwen3_4b \
    uvicorn final2_flight_rag.baenggipyo_api:app --host 127.0.0.1 --port 8000

엔드포인트:
    GET  /health       모델(Base+LoRA)·문서·DB·평가 요약 상태
    POST /ask          {"question": "..."} → 답변 + 근거 자료 + 차트 힌트
    POST /ask/stream   줄 단위 NDJSON 스트리밍: {"meta":...} → {"token":...}* → {"done":...}
    GET  /routes       수집된 일본 직항 42개 노선 목록
    GET  /prices       ?origin=ICN&dest=NRT&kind=RT4 → 1년치 출발일별 최저가 (네이버 + 스카이스캐너)
    GET  /history      ?origin=ICN&dest=NRT&kind=RT4 → 지난 60일 가격 변동 시계열 (price_history_points)
    GET  /compare      ?origin=ICN&dest=NRT → 네이버 vs 스카이스캐너 실시간 가격 비교 (v_flight_search_compare)
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from final2_flight_rag import baenggipyo_rag as R
from final2_flight_rag import flight_tools as FT
from final2_flight_rag.naver_docs import AIRPORT_KO, ORIGIN_KO, kind_of

DB = Path(os.environ.get("FINAL2_DB", "data/baenggipyo/baenggipyo.db"))
app = FastAPI(title="인천·청주 ↔ 일본 항공권 가격 RAG API (Qwen-4B LoRA)")
STATE: dict = {}


@app.on_event("startup")
def _startup():
    t0 = time.time()
    STATE["retriever"] = R.Retriever(docs_dir=R.DOCS_DIR, embed_model=R.EMBED_MODEL)
    if os.environ.get("FINAL2_NO_LLM") != "1":
        mm = os.environ.get("FINAL2_MAX_MEM_GB")
        adapter = os.environ.get("FINAL2_ADAPTER", R.ADAPTER_PATH) or None
        model_name = os.environ.get("FINAL2_LLM", R.LLM_MODEL)
        STATE["generator"] = R.Generator(
            model_name=model_name,
            adapter_path=adapter,
            max_mem_gb=float(mm) if mm else None,
        )
    STATE["started"] = time.strftime("%F %T")
    STATE["load_seconds"] = round(time.time() - t0, 1)


class AskIn(BaseModel):
    question: str
    k: int = R.TOP_K
    history: list[dict] = []


def _source_view(h: dict) -> dict:
    return {
        "id": h["id"],
        "type": h["type"],
        "score": round(h["score"], 3),
        "title": h["text"].split("\n", 1)[0],
        "text": h["text"],
    }


def _retrieve(question: str, k: int, history: list[dict] | None = None):
    ret: R.Retriever = STATE["retriever"]
    ret.maybe_reload()
    q, resolved_q = R.resolve_multiturn_query(question, history)
    tool_docs = FT.run_flight_tools(DB, q)
    hits = ret.search(q, max(k, 3))
    if tool_docs:
        hits = tool_docs + hits[: max(2, k - len(tool_docs))]
    return q, resolved_q, hits


def _chart_target(q: R.Query, hits: list[dict]) -> dict | None:
    for h in hits:
        o, d, k = h.get("origin"), h.get("dest"), h.get("kind")
        if h["type"] in ("exact_date", "tool_calc") and o in ORIGIN_KO and d and k and k not in ("RT", "ALL"):
            return {"mode": "calendar", "origin": o, "dest": d, "kind": k}
        if h["type"] == "compare" and d and k:
            return {"mode": "calendar", "origin": "ICN,CJJ", "dest": d, "kind": k}
        if h["type"] in ("trend", "lead") and o in ORIGIN_KO and d and k and k not in ("RT", "ALL"):
            return {"mode": "history", "origin": o, "dest": d, "kind": k}
        if h["type"] in ("source_compare", "live_flights") and o in ORIGIN_KO and d:
            return {"mode": "compare", "origin": o, "dest": d, "kind": q.kinds[0] if q.kinds else "RT4"}
        if o in ORIGIN_KO and d and k and k not in ("RT", "ALL"):
            return {"mode": "calendar", "origin": o, "dest": d, "kind": k}
    return None


@app.get("/health")
def health():
    meta_p = R.DOCS_DIR / "index_meta.json"
    data = {}
    if DB.exists():
        c = sqlite3.connect(DB)
        cal_row = c.execute(
            "SELECT MAX(observed_date), COUNT(DISTINCT observed_date), COUNT(*) FROM calendar_prices"
        ).fetchone()
        data = {
            "last_observed": cal_row[0],
            "n_days": cal_row[1],
            "calendar_rows": cal_row[2],
            "routes": c.execute("SELECT COUNT(*) FROM routes").fetchone()[0],
            "history_points": c.execute("SELECT COUNT(*) FROM price_history_points").fetchone()[0],
            "live_searches": c.execute("SELECT COUNT(*) FROM flight_searches WHERE status='ok'").fetchone()[0],
            "live_itineraries": c.execute("SELECT COUNT(*) FROM flight_itineraries").fetchone()[0],
        }
        c.close()

    eval_summary = None
    eval_csv = R.DOCS_DIR / "lora_eval" / "eval_summary.csv"
    if eval_csv.exists():
        import pandas as pd

        eval_summary = pd.read_csv(eval_csv).to_dict(orient="records")

    gen = STATE.get("generator")
    return {
        "llm": gen.name if gen else None,
        "base_model": gen.base_name if gen else None,
        "adapter": gen.adapter_path if gen else None,
        "embed": R.EMBED_MODEL,
        "n_docs": len(STATE["retriever"].docs),
        "index": json.load(open(meta_p, encoding="utf-8")) if meta_p.exists() else None,
        "data": data,
        "eval_summary": eval_summary,
        "started": STATE.get("started"),
        "load_seconds": STATE.get("load_seconds"),
    }


@app.post("/ask")
def ask(inp: AskIn):
    gen = STATE.get("generator")
    if gen is None:
        raise HTTPException(503, "LLM 이 로드되지 않았습니다 (FINAL2_NO_LLM=1)")
    t0 = time.time()
    q, resolved_q, hits = _retrieve(inp.question, inp.k, inp.history)
    ans = gen.answer(resolved_q, hits)
    return {
        "answer": ans,
        "query": q.summary(),
        "resolved_question": resolved_q,
        "sources": [_source_view(h) for h in hits],
        "chart": _chart_target(q, hits),
        "unsupported_numbers": R.unsupported_numbers(ans, hits),
        "arithmetic_warnings": FT.verify_arithmetic(ans, hits),
        "seconds": round(time.time() - t0, 1),
    }


@app.post("/ask/stream")
def ask_stream(inp: AskIn):
    q, resolved_q, hits = _retrieve(inp.question, inp.k, inp.history)
    gen = STATE.get("generator")

    def events():
        t0 = time.time()
        yield json.dumps(
            {
                "meta": {
                    "query": q.summary(),
                    "resolved_question": resolved_q,
                    "sources": [_source_view(h) for h in hits],
                    "chart": _chart_target(q, hits),
                }
            },
            ensure_ascii=False,
        ) + "\n"
        if gen is None:
            text = "(검색 전용 모드: LLM 이 로드되지 않았습니다. 위 근거 자료를 확인하세요.)"
            yield json.dumps({"token": text}, ensure_ascii=False) + "\n"
        else:
            text = ""
            for piece in gen.stream(resolved_q, hits):
                text += piece
                yield json.dumps({"token": piece}, ensure_ascii=False) + "\n"
        yield json.dumps(
            {
                "done": {
                    "seconds": round(time.time() - t0, 1),
                    "unsupported_numbers": R.unsupported_numbers(text, hits),
                    "arithmetic_warnings": FT.verify_arithmetic(text, hits),
                }
            },
            ensure_ascii=False,
        ) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/routes")
def routes():
    c = sqlite3.connect(DB)
    rows = c.execute("SELECT origin, dest FROM routes ORDER BY origin, dest").fetchall()
    c.close()
    return [
        {"origin": o, "origin_ko": ORIGIN_KO.get(o, o), "dest": d, "dest_ko": AIRPORT_KO.get(d, d)}
        for o, d in rows
    ]


def _parse_kind(kind: str) -> tuple[str, str, int]:
    if kind.startswith("OW_"):
        return kind[3:], "OW", 0
    if kind.startswith("RT") and kind[2:].isdigit() and 3 <= int(kind[2:]) <= 9:
        return "out", "RT", int(kind[2:])
    raise HTTPException(400, "kind 는 OW_out, OW_in, RT3~RT9 중 하나여야 합니다")


@app.get("/prices")
def prices(origin: str, dest: str, kind: str):
    direction, trip_type, days = _parse_kind(kind)
    c = sqlite3.connect(DB)
    src_obs = dict(c.execute("SELECT source, MAX(observed_date) FROM calendar_prices GROUP BY source").fetchall())
    last = src_obs.get("naver") or (max(src_obs.values()) if src_obs else None)
    out = []
    for o in origin.split(","):
        for src, obs_d in src_obs.items():
            rows = c.execute(
                "SELECT source, departure_date, min_price, airlines, price_level FROM calendar_prices "
                "WHERE observed_date=? AND source=? AND origin=? AND dest=? AND direction=? AND trip_type=? AND trip_days=? "
                "ORDER BY departure_date",
                (obs_d, src, o, dest, direction, trip_type, days),
            ).fetchall()
            out += [
                {
                    "origin": o,
                    "source": r[0],
                    "departure_date": r[1],
                    "price": r[2],
                    "airlines": r[3],
                    "price_level": r[4],
                }
                for r in rows
            ]
    c.close()
    return {
        "observed_date": last,
        "kind_ko": kind_of(direction, trip_type, days),
        "dest_ko": AIRPORT_KO.get(dest, dest),
        "rows": out,
    }


@app.get("/history")
def history(origin: str, dest: str, kind: str):
    direction, trip_type, days = _parse_kind(kind)
    c = sqlite3.connect(DB)
    rows = c.execute(
        "SELECT departure_date, observed_date, lead_days, lowest_krw FROM price_history_points "
        "WHERE origin=? AND dest=? AND direction=? AND trip_type=? AND trip_days=? "
        "ORDER BY departure_date, observed_date",
        (origin, dest, direction, trip_type, days),
    ).fetchall()
    c.close()
    return {
        "origin": origin,
        "origin_ko": ORIGIN_KO.get(origin, origin),
        "dest": dest,
        "dest_ko": AIRPORT_KO.get(dest, dest),
        "kind_ko": kind_of(direction, trip_type, days),
        "rows": [
            {"departure_date": r[0], "observed_date": r[1], "lead_days": r[2], "lowest_krw": r[3]}
            for r in rows
        ],
    }


@app.get("/compare")
def compare(origin: str, dest: str, adults: int = 1):
    c = sqlite3.connect(DB)
    cols = {r[1] for r in c.execute("PRAGMA table_info(flight_searches)").fetchall()}
    if "adults" in cols:
        rows = c.execute(
            "SELECT observed_date, direction, trip_type, trip_days, departure_date, return_date, "
            "naver_general_krw, naver_card_krw, naver_card_name, skyscanner_krw, "
            "diff_sky_minus_naver_general_krw, skyscanner_cheapest_seller, naver_browser_url, skyscanner_browser_url, "
            "adults, naver_per_adult_krw, skyscanner_per_adult_krw "
            "FROM v_flight_search_compare WHERE origin=? AND dest=? AND adults=? "
            "ORDER BY departure_date, trip_type, trip_days",
            (origin, dest, adults),
        ).fetchall()
    else:
        rows = [
            (*r, 1, r[6], r[9])
            for r in c.execute(
                "SELECT observed_date, direction, trip_type, trip_days, departure_date, return_date, "
                "naver_general_krw, naver_card_krw, naver_card_name, skyscanner_krw, "
                "diff_sky_minus_naver_general_krw, skyscanner_cheapest_seller, naver_browser_url, skyscanner_browser_url "
                "FROM v_flight_search_compare WHERE origin=? AND dest=? ORDER BY departure_date, trip_type, trip_days",
                (origin, dest),
            ).fetchall()
        ]
    c.close()
    return {
        "origin": origin,
        "dest": dest,
        "dest_ko": AIRPORT_KO.get(dest, dest),
        "adults": adults,
        "rows": [
            {
                "observed_date": r[0],
                "kind_ko": kind_of(r[1], r[2], int(r[3])),
                "departure_date": r[4],
                "return_date": r[5],
                "naver_general_krw": r[6],
                "naver_card_krw": r[7],
                "naver_card_name": r[8],
                "skyscanner_krw": r[9],
                "diff_krw": r[10],
                "sky_seller": r[11],
                "naver_url": r[12],
                "skyscanner_url": r[13],
                "adults": r[14],
                "naver_per_adult_krw": r[15],
                "skyscanner_per_adult_krw": r[16],
            }
            for r in rows
        ],
    }


@app.get("/recommend")
def recommend(
    origin: str | None = None,
    ym: str | None = None,
    kind: str = "RT4",
    max_price: int | None = None,
    small_city: bool = False,
    top_n: int = 8,
):
    direction, trip_type, trip_days = _parse_kind(kind)
    origs = [o.strip().upper() for o in origin.split(",") if o.strip()] if origin else None
    return FT.sql_budget_recommend(
        DB,
        origins=origs,
        ym=ym,
        trip_type=trip_type,
        trip_days=trip_days,
        direction=direction,
        max_price_krw=max_price,
        small_city_only=small_city,
        top_n=max(1, min(top_n, 20)),
    )


@app.get("/quote")
def quote(
    origin: str,
    dest: str,
    dep_date: str,
    ret_date: str | None = None,
    adults: int = 1,
):
    docs = FT.sql_exact_date_quote(
        DB,
        origins=[origin.upper()],
        dests=[dest.upper()],
        kinds=[],
        dep_date=dep_date,
        ret_date=ret_date,
        adults=max(1, min(adults, 4)),
    )
    return {"origin": origin.upper(), "dest": dest.upper(), "dep_date": dep_date, "ret_date": ret_date, "adults": adults, "docs": docs}


class CalcIn(BaseModel):
    expr: str


@app.post("/calc")
def calc(inp: CalcIn):
    try:
        val = FT.safe_eval_math(inp.expr)
        return {"expr": inp.expr, "value": val, "formatted": f"{int(round(val)):,}" if abs(val - round(val)) < 1e-6 else f"{val:,.2f}"}
    except Exception as e:
        raise HTTPException(400, f"계산 오류: {e}")
