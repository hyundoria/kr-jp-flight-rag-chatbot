"""항공권 가격 RAG API (FastAPI).

    uvicorn final2_flight_rag.api:app --host 0.0.0.0 --port 8000

엔드포인트
    GET  /health              모델·문서·데이터 상태
    POST /ask                 {"question": "..."} → 답변 + 근거 자료 (한 번에)
    POST /ask/stream          같은 요청, 줄 단위 JSON 스트림: {"meta": …} → {"token": …}* → {"done": …}
    GET  /routes              수집 노선 목록
    GET  /prices              ?origin=ICN&dest=KIX&kind=RT4 → 최근 수집일의 출발일별 최저가 (그래프용)

환경 변수: FINAL2_LLM, FINAL2_EMBED, FINAL2_DOCS, FINAL2_DB (기본 data/naver/naver.db),
          FINAL2_MAX_MEM_GB (GPU 당 상한, 큰 모델용), FINAL2_NO_LLM=1 (검색만, 화면 개발용)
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

from final2_flight_rag import naver_rag as R
from final2_flight_rag.naver_docs import AIRPORT_KO, ORIGIN_KO, kind_of

DB = Path(os.environ.get("FINAL2_DB", "data/naver/naver.db"))
app = FastAPI(title="인천·청주 → 일본 직항 항공권 가격 RAG")
STATE: dict = {}


@app.on_event("startup")
def _startup():
    t0 = time.time()
    STATE["retriever"] = R.Retriever()
    if os.environ.get("FINAL2_NO_LLM") != "1":
        mm = os.environ.get("FINAL2_MAX_MEM_GB")
        STATE["generator"] = R.Generator(R.LLM_MODEL, max_mem_gb=float(mm) if mm else None)
    STATE["started"] = time.strftime("%F %T")
    STATE["load_seconds"] = round(time.time() - t0, 1)


class AskIn(BaseModel):
    question: str
    k: int = R.TOP_K


def _source_view(h: dict) -> dict:
    return {"id": h["id"], "type": h["type"], "score": round(h["score"], 3),
            "title": h["text"].split("\n", 1)[0], "text": h["text"]}


def _retrieve(question: str, k: int):
    ret: R.Retriever = STATE["retriever"]
    ret.maybe_reload()
    q = R.parse_query(question)
    return q, ret.search(q, k)


def _chart_target(q: R.Query, hits: list[dict]) -> dict | None:
    """그래프로 보여줄 노선 1개: 질문에서 찾은 노선, 없으면 1순위 근거 문서의 노선."""
    for h in hits:
        o, d, k = h.get("origin"), h.get("dest"), h.get("kind")
        if o in ORIGIN_KO and d and k and k != "RT":
            return {"origin": o, "dest": d, "kind": k}
        if h["type"] == "compare" and d and k:
            return {"origin": "ICN,CJJ", "dest": d, "kind": k}
    return None


@app.get("/health")
def health():
    meta_p = R.DOCS_DIR / "index_meta.json"
    data = {}
    if DB.exists():
        c = sqlite3.connect(DB)
        data = dict(zip(["last_observed", "n_days", "rows"], c.execute(
            "SELECT MAX(observed_date), COUNT(DISTINCT observed_date), COUNT(*) FROM calendar_prices").fetchone()))
        data["routes"] = c.execute("SELECT COUNT(*) FROM routes").fetchone()[0]
        c.close()
    gen = STATE.get("generator")
    return {"llm": gen.name if gen else None, "embed": R.EMBED_MODEL, "n_docs": len(STATE["retriever"].docs),
            "index": json.load(open(meta_p)) if meta_p.exists() else None, "data": data,
            "started": STATE.get("started"), "load_seconds": STATE.get("load_seconds")}


@app.post("/ask")
def ask(inp: AskIn):
    gen = STATE.get("generator")
    if gen is None:
        raise HTTPException(503, "LLM 이 로드되지 않았습니다 (FINAL2_NO_LLM=1)")
    t0 = time.time()
    q, hits = _retrieve(inp.question, inp.k)
    ans = gen.answer(inp.question, hits)
    return {"answer": ans, "query": q.summary(), "sources": [_source_view(h) for h in hits],
            "chart": _chart_target(q, hits), "unsupported_numbers": R.unsupported_numbers(ans, hits),
            "seconds": round(time.time() - t0, 1)}


@app.post("/ask/stream")
def ask_stream(inp: AskIn):
    q, hits = _retrieve(inp.question, inp.k)
    gen = STATE.get("generator")

    def events():
        t0 = time.time()
        yield json.dumps({"meta": {"query": q.summary(), "sources": [_source_view(h) for h in hits],
                                   "chart": _chart_target(q, hits)}}, ensure_ascii=False) + "\n"
        if gen is None:
            text = "(검색 전용 모드: LLM 이 로드되지 않았습니다. 위 근거 자료를 확인하세요.)"
            yield json.dumps({"token": text}, ensure_ascii=False) + "\n"
        else:
            text = ""
            for piece in gen.stream(inp.question, hits):
                text += piece
                yield json.dumps({"token": piece}, ensure_ascii=False) + "\n"
        yield json.dumps({"done": {"seconds": round(time.time() - t0, 1),
                                   "unsupported_numbers": R.unsupported_numbers(text, hits)}},
                         ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/routes")
def routes():
    c = sqlite3.connect(DB)
    rows = c.execute("SELECT origin, dest FROM routes ORDER BY origin, dest").fetchall()
    c.close()
    return [{"origin": o, "origin_ko": ORIGIN_KO[o], "dest": d, "dest_ko": AIRPORT_KO.get(d, d)} for o, d in rows]


@app.get("/prices")
def prices(origin: str, dest: str, kind: str):
    """최근 수집일의 출발일별 직항 최저가. origin 은 'ICN', 'CJJ' 또는 'ICN,CJJ'(비교)."""
    if kind.startswith("OW_"):
        direction, trip_type, days = kind[3:], "OW", 0
    elif kind.startswith("RT") and kind[2:].isdigit():
        direction, trip_type, days = "out", "RT", int(kind[2:])
    else:
        raise HTTPException(400, "kind 는 OW_out, OW_in, RT3~RT7")
    c = sqlite3.connect(DB)
    last = c.execute("SELECT MAX(observed_date) FROM calendar_prices").fetchone()[0]
    out = []
    for o in origin.split(","):
        rows = c.execute("SELECT departure_date, min_price, airlines FROM calendar_prices WHERE observed_date=? AND "
                         "origin=? AND dest=? AND direction=? AND trip_type=? AND trip_days=? ORDER BY departure_date",
                         (last, o, dest, direction, trip_type, days)).fetchall()
        out += [{"origin": o, "departure_date": r[0], "price": r[1], "airlines": r[2]} for r in rows]
    c.close()
    return {"observed_date": last, "kind_ko": kind_of(direction, trip_type, days), "dest_ko": AIRPORT_KO.get(dest, dest),
            "rows": out}
