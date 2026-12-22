"""인천·청주 ↔ 일본 항공권 RAG 챗봇 웹 앱 (Streamlit, Qwen-4B LoRA + FAISS + Plotly).

실행:
    streamlit run final2_flight_rag/baenggipyo_app.py --server.port 8501
    (API 주소: 환경 변수 FINAL2_API, 기본 http://127.0.0.1:8000)
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API = os.environ.get("FINAL2_API", "http://127.0.0.1:8000")
DOCS_DIR = Path(os.environ.get("FINAL2_DOCS", "outputs/final2_baenggipyo"))

EXAMPLES = [
    "청주→도쿄 나리타 2027-01-14 출발 4박5일 직항, 네이버랑 스카이스캐너 중 어디가 더 싸?",
    "오사카 3박4일 왕복, 인천이랑 청주 중 어디서 출발하는 게 평균적으로 싸?",
    "인천→도쿄 나리타 왕복 7박8일, 지난 60일 이력 기준 출발 며칠 전에 예매하는 게 제일 싸?",
    "청주→후쿠오카 2027-01-14 출발 3박4일, 지난 60일간 최저가랑 평균 가격은 얼마였어?",
    "인천→삿포로 8박9일 왕복으로 사는 게 편도 2장보다 싸?",
    "청주에서 하네다 가는 직항 편도 최저가 얼마야?",
]

TYPE_KO = {
    "tool_calc": "DB 조회·계산 결과",
    "exact_date": "특정 날짜 조회",
    "overview": "노선 개요",
    "windows_week": "1주 단위 평균",
    "windows_long": "2주·1달 평균",
    "trend": "60일 가격 추이",
    "lead": "예매 시점 분석",
    "compare": "인천 vs 청주",
    "triplen": "2~8박 기간 비교",
    "source_compare": "네이버 vs 스카이스캐너",
    "live_flights": "실시간 직항 항공편",
    "group_price": "인원별(1~4인) 가격 비교",
    "routes": "노선 목록",
    "method": "수집 방법",
}

KIND_OPTIONS = {
    "OW_out": "편도 (한국→일본)",
    "OW_in": "편도 (일본→한국)",
    "RT3": "왕복 2박3일",
    "RT4": "왕복 3박4일",
    "RT5": "왕복 4박5일",
    "RT6": "왕복 5박6일",
    "RT7": "왕복 6박7일",
    "RT8": "왕복 7박8일",
    "RT9": "왕복 8박9일",
}

st.set_page_config(page_title="일본 항공권 RAG 챗봇 (Qwen-4B LoRA)", page_icon="✈️", layout="wide")


@st.cache_data(ttl=120)
def fetch_health():
    try:
        return requests.get(f"{API}/health", timeout=5).json()
    except requests.RequestException as e:
        return {"error": str(e)}


@st.cache_data(ttl=300)
def fetch_routes():
    try:
        return requests.get(f"{API}/routes", timeout=10).json()
    except requests.RequestException:
        return []


@st.cache_data(ttl=300)
def fetch_prices(origin, dest, kind):
    return requests.get(f"{API}/prices", params={"origin": origin, "dest": dest, "kind": kind}, timeout=20).json()


@st.cache_data(ttl=300)
def fetch_history(origin, dest, kind):
    return requests.get(f"{API}/history", params={"origin": origin, "dest": dest, "kind": kind}, timeout=20).json()


@st.cache_data(ttl=300)
def fetch_compare(origin, dest):
    return requests.get(f"{API}/compare", params={"origin": origin, "dest": dest}, timeout=20).json()


_USER_SOURCE_LABELS = {
    "live_tool": "실시간 항공권 조회",
    "exact_date": "특정 날짜 시세·실시간 조회",
    "overview": "네이버 1년 달력 요약",
    "windows_week": "1주 단위 평균 시세",
    "windows_long": "월별 평균 시세",
    "trend": "지난 60일 가격 변동 이력",
    "lead": "예매 시점별 가격 분석",
    "compare": "인천·청주 출발지 비교",
    "source_compare": "네이버·스카이스캐너 비교",
    "triplen": "여행 기간별 비교",
    "live_flights": "실시간 항공편 목록",
    "group_price": "인원별 분할 예매 비교",
    "group_split": "인원별 분할 예매 비교",
    "tool_calc": "DB 조건 추천·계산 결과",
    "month_compare": "월간 평균 가격 비교",
    "routes": "수집 노선 목록",
}


def _friendly_source_label(src: dict) -> str:
    tp = src.get("type", "")
    title = src.get("title", "") or ""
    base = _USER_SOURCE_LABELS.get(tp, TYPE_KO.get(tp, tp or "항공권 수집 자료"))
    if tp == "live_tool":
        if "스카이스캐너" in title:
            base = "실시간 스카이스캐너 조회"
        elif "네이버" in title:
            base = "실시간 네이버 조회"
    m_date = re.search(r"수집일\s*20\d{2}-(\d{2})-(\d{2})", title)
    if m_date:
        return f"{base}({int(m_date.group(1))}/{int(m_date.group(2))} 기준)"
    return base


def format_citations_for_user(text: str, sources: list[dict]) -> str:
    """모델 내부 검증 태그 '[자료 n]'을 사용자가 직관적으로 이해할 수 있는 실제 출처명으로 치환한다."""
    if not text or not sources:
        return text

    def _repl_range(m: re.Match) -> str:
        a, b = int(m.group(1)), int(m.group(2))
        labels = []
        for idx in range(a, b + 1):
            if 1 <= idx <= len(sources):
                lb = _friendly_source_label(sources[idx - 1])
                if lb not in labels:
                    labels.append(lb)
        return " · ".join(labels) if labels else m.group(0)

    def _repl_single(m: re.Match) -> str:
        nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
        labels = []
        for idx in nums:
            if 1 <= idx <= len(sources):
                lb = _friendly_source_label(sources[idx - 1])
                if lb not in labels:
                    labels.append(lb)
        return " · ".join(labels) if labels else m.group(0)

    out = re.sub(r"\[자료\s*(\d+)\s*[~-]\s*(\d+)\]", _repl_range, text)
    out = re.sub(r"\[자료\s*([\d,\s]+)\]", _repl_single, out)
    return out


def stream_answer(question: str, box, history: list[dict] | None = None):
    meta, text, done = {}, "", {}
    payload = {"question": question, "history": history or []}
    with requests.post(f"{API}/ask/stream", json=payload, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            ev = json.loads(line)
            if "meta" in ev:
                meta = ev["meta"]
                box.markdown("_근거 자료를 검색했습니다. Qwen3.5-0.8B LoRA 모델이 답변을 생성 중입니다…_")
            elif "token" in ev:
                text += ev["token"]
                box.markdown(format_citations_for_user(text, meta.get("sources", [])) + "▌")
            elif "done" in ev:
                done = ev["done"]
    display_text = format_citations_for_user(text, meta.get("sources", []))
    box.markdown(display_text)
    return meta, display_text, done


def render_extras(meta: dict, done: dict):
    if done.get("unsupported_numbers"):
        st.warning(
            "근거 자료에서 찾을 수 없는 금액이 포함되어 있습니다: "
            + ", ".join(done["unsupported_numbers"])
            + " — 아래 근거 자료를 확인해 주세요."
        )
    if done.get("arithmetic_warnings"):
        st.warning("산술 검증 경고: " + " / ".join(done["arithmetic_warnings"]))
    ch = meta.get("chart")
    if ch:
        try:
            mode = ch.get("mode", "calendar")
            if mode == "history":
                h = fetch_history(ch["origin"], ch["dest"], ch["kind"])
                df = pd.DataFrame(h["rows"])
                if len(df):
                    fig = px.line(
                        df,
                        x="observed_date",
                        y="lowest_krw",
                        color="departure_date",
                        title=f"지난 60일 가격 추이 ({h['origin_ko']}→{h['dest_ko']} · {h['kind_ko']})",
                        labels={"observed_date": "조회일", "lowest_krw": "최저가(원)", "departure_date": "출발일"},
                    )
                    fig.update_layout(height=280, margin=dict(l=10, r=10, t=35, b=10))
                    st.plotly_chart(fig, use_container_width=True)
            elif mode == "compare":
                cp = fetch_compare(ch["origin"], ch["dest"])
                df = pd.DataFrame(cp["rows"])
                if len(df):
                    st.caption(f"⚖️ 네이버 vs 스카이스캐너 실시간 가격 비교 ({ch['origin']}→{cp['dest_ko']})")
                    st.dataframe(
                        df[["departure_date", "kind_ko", "naver_general_krw", "naver_card_krw", "skyscanner_krw", "diff_krw", "sky_seller"]],
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                p = fetch_prices(ch["origin"], ch["dest"], ch["kind"])
                df = pd.DataFrame(p["rows"])
                if len(df):
                    df["시리즈"] = df["origin"].map({"ICN": "인천", "CJJ": "청주"}) + " · " + df["source"].map(
                        {"naver": "네이버", "skyscanner": "스카이스캐너"}
                    )
                    fig = px.line(
                        df,
                        x="departure_date",
                        y="price",
                        color="시리즈",
                        title=f"1년치 출발일별 직항 최저가 ({p['dest_ko']} · {p['kind_ko']})",
                        labels={"departure_date": "출발일", "price": "최저가(원)"},
                    )
                    fig.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10))
                    st.plotly_chart(fig, use_container_width=True)
        except requests.RequestException:
            pass

    srcs = meta.get("sources", [])
    if srcs:
        with st.expander(f"🔎 근거 자료 {len(srcs)}개 · 질문 해석 {meta.get('query')}"):
            for i, s in enumerate(srcs, 1):
                st.markdown(f"**{i}. {_friendly_source_label(s)}** · 유사도 `{s['score']}`")
                st.code(s["text"], language=None)
    if done.get("seconds"):
        st.caption(f"⏱ 응답 시간 {done['seconds']}초")


# ---------------------------------------------------------------- 사이드바
h = fetch_health()
with st.sidebar:
    st.header("✈️ 시스템 상태")
    if "error" in h:
        st.error(f"API 연결 실패: {API}\n\n{h['error']}")
    else:
        d = h.get("data", {})
        st.metric("마지막 수집일", d.get("last_observed", "-"))
        c1, c2 = st.columns(2)
        c1.metric("직항 노선", f"{d.get('routes', 0)}개")
        c2.metric("RAG 문서", f"{h.get('n_docs', 0):,}개")
        st.caption(
            f"달력 {d.get('calendar_rows', 0):,}행 · 60일이력 {d.get('history_points', 0):,}행 · "
            f"실시간 {d.get('live_itineraries', 0):,}여정"
        )
        st.markdown(f"**LLM**: `{h.get('llm') or '검색 전용'}`")
        st.markdown(f"**Vector DB**: `FAISS ({h.get('embed')})`")

    st.divider()
    st.subheader("예시 질문")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["pending"] = ex
    if st.button("대화 초기화", type="secondary", use_container_width=True):
        st.session_state["history"] = []


# ---------------------------------------------------------------- 메인 탭
st.title("✈️ 인천·청주 ↔ 일본 항공권 RAG 챗봇")
st.caption(
    "baenggipyo로 직접 수집한 네이버 항공권 + 스카이스캐너 데이터(1년 달력 · 지난 60일 가격 변동 · 실시간 직항)를 "
    "FAISS 벡터 검색과 Qwen-4B LoRA 튜닝 모델로 분석합니다."
)

tab_chat, tab_explore, tab_eval = st.tabs(["💬 챗봇 Q&A", "📊 가격·60일 추이 탐색", "🧪 LoRA 정량·정성 평가"])

with tab_chat:
    st.session_state.setdefault("history", [])
    for m in st.session_state["history"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_extras(m.get("meta", {}), m.get("done", {}))

    question = st.chat_input("질문을 입력하세요 (예: 청주→도쿄 4박5일 네이버랑 스카이스캐너 어디가 싸?)") or st.session_state.pop(
        "pending", None
    )
    if question:
        st.session_state["history"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        prev_hist = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["history"][:-1][-6:]
            if m.get("role") in ("user", "assistant")
        ]
        with st.chat_message("assistant"):
            box = st.empty()
            try:
                meta, text, done = stream_answer(question, box, history=prev_hist)
            except requests.RequestException as e:
                meta, text, done = {}, f"API 오류: {e}", {}
                box.error(text)
            render_extras(meta, done)
        st.session_state["history"].append({"role": "assistant", "content": text, "meta": meta, "done": done})

with tab_explore:
    rts = fetch_routes()
    if not rts:
        st.info("API 서버 연결 후 노선 데이터를 탐색할 수 있습니다.")
    else:
        c1, c2, c3 = st.columns(3)
        sel_origin = c1.selectbox("출발 공항", ["ICN", "CJJ", "ICN,CJJ"], format_func=lambda x: {"ICN": "인천 (ICN)", "CJJ": "청주 (CJJ)", "ICN,CJJ": "인천 vs 청주 비교"}[x])
        dest_map = {r["dest"]: f"{r['dest_ko']} ({r['dest']})" for r in rts if sel_origin == "ICN,CJJ" or r["origin"] == sel_origin}
        sel_dest = c2.selectbox("일본 도착 공항", sorted(dest_map.keys()), format_func=lambda d: dest_map[d])
        sel_kind = c3.selectbox("일정 종류", list(KIND_OPTIONS.keys()), index=3, format_func=lambda k: KIND_OPTIONS[k])

        p_data = fetch_prices(sel_origin, sel_dest, sel_kind)
        df_p = pd.DataFrame(p_data.get("rows", []))
        if len(df_p):
            df_p["시리즈"] = df_p["origin"].map({"ICN": "인천", "CJJ": "청주"}) + " · " + df_p["source"].map(
                {"naver": "네이버", "skyscanner": "스카이스캐너"}
            )
            fig1 = px.line(
                df_p,
                x="departure_date",
                y="price",
                color="시리즈",
                title=f"향후 1년 출발일별 최저가 ({p_data['dest_ko']} · {p_data['kind_ko']})",
                labels={"departure_date": "출발일", "price": "최저가(원)"},
            )
            st.plotly_chart(fig1, use_container_width=True)

        if sel_origin != "ICN,CJJ":
            h_data = fetch_history(sel_origin, sel_dest, sel_kind)
            df_h = pd.DataFrame(h_data.get("rows", []))
            if len(df_h):
                fig2 = px.line(
                    df_h,
                    x="observed_date",
                    y="lowest_krw",
                    color="departure_date",
                    title=f"지난 60일 가격 변동 그래프 ({h_data['origin_ko']}→{h_data['dest_ko']} · {h_data['kind_ko']})",
                    labels={"observed_date": "과거 조회일", "lowest_krw": "당시 최저가(원)", "departure_date": "출발일"},
                )
                st.plotly_chart(fig2, use_container_width=True)

            cp_data = fetch_compare(sel_origin, sel_dest)
            df_cp = pd.DataFrame(cp_data.get("rows", []))
            if len(df_cp):
                st.subheader("네이버 vs 스카이스캐너 실시간 검색 비교")
                st.caption("※ URL 클릭은 사용자 브라우저에서 직접 확인하는 용도입니다.")
                st.dataframe(df_cp, use_container_width=True, hide_index=True)

with tab_eval:
    st.subheader("Qwen-4B Base vs LoRA 파인튜닝 정량·정성 평가")
    eval_csv = DOCS_DIR / "lora_eval" / "eval_summary.csv"
    qual_json = DOCS_DIR / "lora_eval" / "qualitative_compare.json"
    train_log = DOCS_DIR / "lora_qwen3_4b" / "train_log.json"

    if eval_csv.exists():
        df_eval = pd.read_csv(eval_csv)
        st.markdown("#### 1. 정량 평가 비교표 (Held-out Test Set)")
        st.dataframe(df_eval, use_container_width=True, hide_index=True)
    else:
        st.info("평가 결과 파일(`eval_summary.csv`)이 아직 생성되지 않았습니다.")

    if train_log.exists():
        tl = json.load(open(train_log, encoding="utf-8"))
        st.markdown("#### 2. LoRA 학습 손실 곡선 (Train / Validation Loss)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("초기 Val Loss", tl.get("init_val_loss"))
        c2.metric("최종 Best Val Loss", tl.get("best_val_loss"))
        c3.metric("Peak GPU VRAM", f"{tl.get('peak_gpu_gb')} GB")
        c4.metric("학습 시간", f"{tl.get('train_seconds')}초")
        hist_df = pd.DataFrame(tl.get("history", []))
        if len(hist_df):
            tr_df = hist_df.dropna(subset=["train_loss"])
            if len(tr_df):
                fig_l = px.line(tr_df, x="step", y="train_loss", markers=True, title="LoRA SFT Train Loss")
                st.plotly_chart(fig_l, use_container_width=True)

    if qual_json.exists():
        q_rows = json.load(open(qual_json, encoding="utf-8"))
        st.markdown("#### 3. 정성 평가 샘플 (Base vs LoRA 비교)")
        show_df = pd.DataFrame(q_rows[:12])[
            ["qid", "type", "question", "reference", "base_answer", "base_pass", "lora_answer", "lora_pass"]
        ]
        st.dataframe(show_df, use_container_width=True, hide_index=True)
