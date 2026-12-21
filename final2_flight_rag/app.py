"""항공권 가격 RAG 챗봇 화면 (Streamlit). API 서버(api.py)를 부른다.

    streamlit run final2_flight_rag/app.py --server.port 8501
    (API 주소: 환경 변수 FINAL2_API, 기본 http://localhost:8000)
"""
from __future__ import annotations

import json
import os

import pandas as pd
import requests
import streamlit as st

API = os.environ.get("FINAL2_API", "http://localhost:8000")
EXAMPLES = [
    "오사카 3박4일 왕복, 인천이랑 청주 중 어디서 출발하는 게 싸?",
    "청주에서 삿포로 가는 편도, 2027년 2월에 제일 싼 날은 언제야?",
    "인천→후쿠오카 왕복 2박3일, 2027년 3월 출발 평균 가격 알려줘",
    "인천→도쿄 나리타 왕복 4박5일은 무슨 요일에 출발하는 게 싸?",
    "청주→오키나와 3박4일이면 왕복이 편도 2장보다 싸?",
    "나고야 왕복 몇 주 전에 예매하는 게 제일 싸?",
    "청주에서 하네다 가는 직항 있어?",
]
TYPE_KO = {"overview": "노선 개요", "windows_week": "1주 단위 평균", "windows_long": "2주·1달 평균", "trend": "가격 추이",
           "lead": "예매 시점", "compare": "인천 vs 청주", "triplen": "여행 기간 비교", "routes": "노선 목록",
           "method": "수집 방법"}

st.set_page_config(page_title="일본 직항 항공권 가격 챗봇", page_icon="✈️", layout="wide")


@st.cache_data(ttl=300)
def health():
    try:
        return requests.get(f"{API}/health", timeout=5).json()
    except requests.RequestException as e:
        return {"error": str(e)}


@st.cache_data(ttl=600)
def prices(origin, dest, kind):
    return requests.get(f"{API}/prices", params={"origin": origin, "dest": dest, "kind": kind}, timeout=30).json()


def stream_answer(question: str, box):
    """API 스트림을 받아 답을 한 글자씩 보여준다. (meta, 최종 답, done) 반환."""
    meta, text, done = {}, "", {}
    with requests.post(f"{API}/ask/stream", json={"question": question}, stream=True, timeout=900) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            ev = json.loads(line)
            if "meta" in ev:
                meta = ev["meta"]
                box.markdown("_근거 자료를 찾았습니다. 답변을 생성하는 중…_")
            elif "token" in ev:
                text += ev["token"]
                box.markdown(text + "▌")
            elif "done" in ev:
                done = ev["done"]
    box.markdown(text)
    return meta, text, done


def render_extras(meta: dict, done: dict, key: str):
    if done.get("unsupported_numbers"):
        st.warning("근거 자료에서 찾을 수 없는 금액이 있습니다: " + ", ".join(done["unsupported_numbers"])
                   + " — 아래 근거 자료와 비교해 주세요.")
    ch = meta.get("chart")
    if ch:
        try:
            p = prices(ch["origin"], ch["dest"], ch["kind"])
            df = pd.DataFrame(p["rows"])
            if len(df):
                df["departure_date"] = pd.to_datetime(df["departure_date"])
                df["출발"] = df["origin"].map({"ICN": "인천", "CJJ": "청주"})
                wide = df.pivot_table(index="departure_date", columns="출발", values="price")
                st.caption(f"📈 {p['dest_ko']} · {p['kind_ko']} · 출발일별 직항 최저가 (수집일 {p['observed_date']})")
                st.line_chart(wide, height=220)
        except requests.RequestException:
            pass
    srcs = meta.get("sources", [])
    if srcs:
        with st.expander(f"근거 자료 {len(srcs)}개 · 질문 해석 {meta.get('query')}"):
            for i, s in enumerate(srcs, 1):
                st.markdown(f"**[자료 {i}] {TYPE_KO.get(s['type'], s['type'])}** · 유사도 {s['score']}")
                st.code(s["text"], language=None)
    if done.get("seconds"):
        st.caption(f"⏱ {done['seconds']}초")


# ---------------------------------------------------------------- 화면
h = health()
with st.sidebar:
    st.header("✈️ 데이터 · 모델")
    if "error" in h:
        st.error(f"API 연결 실패: {API}\n\n{h['error']}")
    else:
        d = h.get("data", {})
        st.metric("마지막 수집일", d.get("last_observed", "-"))
        c1, c2 = st.columns(2)
        c1.metric("수집 일수", d.get("n_days", 0))
        c2.metric("직항 노선", d.get("routes", 0))
        st.caption(f"가격 {d.get('rows', 0):,}행 · 문서 {h.get('n_docs')}개")
        st.caption(f"답변 모델: `{h.get('llm') or '없음 (검색 전용)'}`")
        st.caption(f"임베딩: `{h.get('embed')}`")
    st.divider()
    st.subheader("예시 질문")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["pending"] = ex
    if st.button("대화 지우기", type="secondary"):
        st.session_state["history"] = []

st.title("인천·청주 → 일본 직항 항공권 가격 챗봇")
st.caption("네이버 항공권 출발일별 직항 최저가를 매일 수집해 통계를 내고, 그 자료만 근거로 오픈 LLM 이 답합니다. "
           "가격은 성인 1명 기준이며 실시간 예매가와 다를 수 있습니다.")

st.session_state.setdefault("history", [])
for i, m in enumerate(st.session_state["history"]):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_extras(m.get("meta", {}), m.get("done", {}), key=f"h{i}")

question = st.chat_input("예: 오사카 3박4일 왕복, 인천이랑 청주 중 어디가 싸?") or st.session_state.pop("pending", None)
if question:
    st.session_state["history"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        box = st.empty()
        try:
            meta, text, done = stream_answer(question, box)
        except requests.RequestException as e:
            meta, text, done = {}, f"API 오류: {e}", {}
            box.error(text)
        render_extras(meta, done, key="new")
    st.session_state["history"].append({"role": "assistant", "content": text, "meta": meta, "done": done})
