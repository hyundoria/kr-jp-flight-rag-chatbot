"""네이버 항공권 가격 RAG: 질문 해석 → 메타데이터 필터 + 벡터 검색(FAISS) → 오픈 LLM 답변.

    python -m final2_flight_rag.naver_rag build                 # docs.jsonl → FAISS 인덱스
    python -m final2_flight_rag.naver_rag ask "오사카 3박4일 인천이랑 청주 중 어디가 싸?"

환경 변수
    FINAL2_LLM      답변 모델 (기본 Qwen/Qwen3.5-9B, 평가 1위)
    FINAL2_EMBED    임베딩 모델 (기본 intfloat/multilingual-e5-small)
    FINAL2_DOCS     docs.jsonl 이 있는 폴더 (기본 outputs/final2_naver)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch  # noqa: F401  macOS 에서 faiss 보다 torch 를 먼저 불러와야 OpenMP 충돌(segfault)이 나지 않는다

from final2_flight_rag.naver_docs import AIRPORT_KO, ORIGIN_KO
from final2_flight_rag.qa_eval import SYSTEM_PROMPT, THINK_RE, apply_template, load_model

DOCS_DIR = Path(os.environ.get("FINAL2_DOCS", "outputs/final2_naver"))
EMBED_MODEL = os.environ.get("FINAL2_EMBED", "intfloat/multilingual-e5-small")
LLM_MODEL = os.environ.get("FINAL2_LLM", "Qwen/Qwen3.5-9B")
TOP_K = 4

# ---------------------------------------------------------------- 질문 해석
DEST_ALIASES: dict[str, list[str]] = {
    "도쿄": ["NRT", "HND"], "동경": ["NRT", "HND"], "나리타": ["NRT"], "하네다": ["HND"],
    "오사카": ["KIX", "UKB"], "간사이": ["KIX"], "고베": ["UKB"], "나고야": ["NGO"], "주부": ["NGO"],
    "삿포로": ["CTS"], "신치토세": ["CTS"], "홋카이도": ["CTS", "HKD", "OBO"], "오키나와": ["OKA"], "나하": ["OKA"],
    "니이가타": ["KIJ"], "고마츠": ["KMQ"],
}
for code, name in AIRPORT_KO.items():  # "후쿠오카", "도쿄 나리타" → 각 단어
    for w in name.split():
        DEST_ALIASES.setdefault(w, [])
        if code not in DEST_ALIASES[w]:
            DEST_ALIASES[w].append(code)
ORIGIN_ALIASES = {"인천": "ICN", "ICN": "ICN", "청주": "CJJ", "CJJ": "CJJ"}

TYPE_HINTS = [  # (정규식, 우선할 문서 종류)
    (r"어디(서|가|로)|어느 공항|인천.*청주|청주.*인천|비교", ["compare"]),
    (r"몇\s*(주|달|개월|일)\s*전|언제\s*(사|예매|구매)|예매\s*시점|미리", ["lead", "trend"]),
    (r"오르|내리|추이|변화|요즘|최근", ["trend"]),
    (r"편도.*왕복|왕복.*편도|편도\s*(2|두)\s*장|몇\s*박|며칠|여행\s*기간|기간별", ["triplen"]),
    (r"요일", ["overview"]),
    (r"(?<!청)주\s*(평균|단위|별)|(?<!청)주에|일주일|\d+\s*주\s*(평균|단위|차|$)|첫\s*주|둘째\s*주|셋째\s*주", ["windows_week"]),
    (r"월\s*(평균|별)|달\s*(평균|별)|월\s*출발\s*평균|평균", ["windows_long", "overview"]),
    (r"최저|(가장|제일)\s*(싼|싸|저렴)|언제\s*(가|출발)|날짜|얼마", ["overview"]),
    (r"수집|데이터|출처|어떻게\s*모", ["method"]),
    (r"노선|취항|직항.*(있|어디)", ["routes"]),
]


@dataclass
class Query:
    text: str
    origins: list[str] = field(default_factory=list)
    dests: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {"origins": self.origins, "dests": self.dests, "kinds": self.kinds, "types": self.types}


def parse_query(q: str) -> Query:
    out = Query(q)
    for k, v in ORIGIN_ALIASES.items():
        if k in q and v not in out.origins:
            out.origins.append(v)
    # 긴 별칭부터 (예: '신치토세'가 '치토세'보다 먼저)
    for k in sorted(DEST_ALIASES, key=len, reverse=True):
        if k in q:
            out.dests += [c for c in DEST_ALIASES[k] if c not in out.dests]
    m = re.search(r"(\d)\s*박\s*(\d)\s*일", q)
    inbound = bool(re.search(r"오는\s*편|귀국|돌아오|일본\s*(발|출발)|에서\s*(인천|청주)", q))
    if m:
        out.kinds = [f"RT{int(m.group(2))}"]
    elif "편도" in q:
        out.kinds = ["OW_in"] if inbound else ["OW_out"]
    elif "왕복" in q:
        out.kinds = [f"RT{d}" for d in range(3, 8)]
    elif inbound:
        out.kinds = ["OW_in"]
    for pat, types in TYPE_HINTS:
        if re.search(pat, q):
            out.types += [t for t in types if t not in out.types]
    if len(out.origins) == 2 and "compare" not in out.types:
        out.types.insert(0, "compare")
    return out


# ---------------------------------------------------------------- 검색
class Retriever:
    def __init__(self, docs_dir: Path = DOCS_DIR, embed_model: str = EMBED_MODEL):
        self.docs_dir, self.embed_name = docs_dir, embed_model
        self._embedder = None
        self.load()

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.embed_name, device="cpu")
        return self._embedder

    def encode(self, texts: list[str], prefix: str) -> np.ndarray:
        return self.embedder.encode([prefix + t for t in texts], batch_size=32, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False).astype("float32")

    def build(self):
        import faiss
        docs = [json.loads(l) for l in open(self.docs_dir / "docs.jsonl")]
        # 문서 앞부분(제목·요약)만 임베딩: 숫자 목록이 길어 의미가 흐려지는 것을 막는다
        vecs = self.encode([d["text"][:600] for d in docs], "passage: ")
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        faiss.write_index(index, str(self.docs_dir / "index.faiss"))
        json.dump({"embed_model": self.embed_name, "n": len(docs), "built_at": time.strftime("%F %T")},
                  open(self.docs_dir / "index_meta.json", "w"))
        self.load()
        return len(docs)

    def load(self):
        import faiss
        p = self.docs_dir / "index.faiss"
        self.docs = [json.loads(l) for l in open(self.docs_dir / "docs.jsonl")]
        self.index = faiss.read_index(str(p)) if p.exists() else None
        self.mtime = p.stat().st_mtime if p.exists() else 0
        self.vecs = self.index.reconstruct_n(0, self.index.ntotal) if self.index is not None else None

    def maybe_reload(self):
        p = self.docs_dir / "index.faiss"
        if p.exists() and p.stat().st_mtime > self.mtime:
            self.load()
            return True
        return False

    def candidates(self, q: Query) -> list[int]:
        def ok(d):
            if q.dests and d.get("dest") not in q.dests:
                return False
            if q.origins and d["type"] != "compare" and d.get("origin") not in q.origins:
                return False
            if q.kinds and d.get("kind") not in q.kinds + ["RT"] and d["type"] not in ("compare",):
                return False
            if q.kinds and d["type"] == "compare" and d.get("kind") not in q.kinds:
                return False
            return True
        idx = [i for i, d in enumerate(self.docs) if d.get("dest") and ok(d)]
        if not q.dests:  # 목적지 없이 출발지만 물으면("청주에서 직항 어디 있어?") 노선 목록 문서도 후보에 넣는다
            idx += [i for i, d in enumerate(self.docs) if d["type"] == "routes" and d.get("origin") in q.origins]
        return idx

    def search(self, q: Query, k: int = TOP_K) -> list[dict]:
        cand = self.candidates(q) if (q.dests or q.origins) else list(range(len(self.docs)))
        if not cand:  # 노선이 없을 때: 노선 목록·방법 문서로 "자료 없음"을 답하게 한다
            cand = [i for i, d in enumerate(self.docs) if d["type"] in ("routes", "method")]
        qv = self.encode([q.text], "query: ")[0]
        sims = self.vecs[cand] @ qv
        # 질문 유형과 맞는 문서 종류에 가산점 (앞에 나온 힌트일수록 크게)
        bonus = np.array([max([0.3 - 0.05 * j for j, t in enumerate(q.types) if t == self.docs[i]["type"]] or [0])
                          for i in cand])
        order = np.argsort(-(sims + bonus))[:k]
        hits = [dict(self.docs[cand[i]], score=float(sims[i] + bonus[i])) for i in order]
        if q.origins and q.dests:  # 요청한 노선 중 수집하지 않은 노선이 있으면 노선 목록을 함께 준다
            have = {(d.get("origin"), d.get("dest")) for d in self.docs}
            if any((o, d) not in have for o in q.origins for d in q.dests) and len(q.dests) == 1:
                for o in q.origins:
                    rd = next((x for x in self.docs if x["id"] == f"routes:{o}"), None)
                    if rd and rd["id"] not in [h["id"] for h in hits]:
                        hits = hits[:k - 1] + [dict(rd, score=0.0)]
        return hits


# ---------------------------------------------------------------- 생성
# 챗봇 전용 추가 규칙 (벤치마크 프롬프트는 그대로 둔다).
# 도시 이름(오사카)으로 물었는데 자료가 공항 이름(오사카 간사이, 고베)으로 나뉘어 있으면
# 모델이 "정확히 일치하는 자료가 없다"며 거절하는 일이 있어 넣었다.
CHAT_RULES = """
7. 질문이 도시 이름(예: 오사카, 도쿄)으로 물으면 그 도시의 공항 자료(예: 오사카=간사이 KIX·고베 UKB, 도쿄=나리타 NRT·하네다 HND)가 곧 답할 자료입니다. 공항이 여러 개면 공항별로 나눠 답합니다."""

class Generator:
    def __init__(self, model_name: str = LLM_MODEL, dtype: str = "fp16", max_mem_gb: float | None = None):
        self.name = model_name
        self.tok, self.model = load_model(model_name, dtype, max_mem_gb)
        self.lock = threading.Lock()

    def messages(self, question: str, hits: list[dict]) -> list[dict]:
        ctx = "\n\n".join(f"[자료 {i}]\n{h['text']}" for i, h in enumerate(hits, 1))
        return [{"role": "system", "content": SYSTEM_PROMPT + CHAT_RULES},
                {"role": "user", "content": f"{ctx}\n\n질문: {question}"}]

    def stream(self, question: str, hits: list[dict], max_new_tokens: int = 400):
        """토큰을 나오는 대로 yield 한다 (Streamlit 에서 바로 보여주기 위해)."""
        from transformers import TextIteratorStreamer
        enc = apply_template(self.tok, self.messages(question, hits)).to(next(self.model.parameters()).device)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=600)
        kw = dict(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                  streamer=streamer)
        with self.lock:  # GPU 하나를 여러 요청이 동시에 쓰지 않게
            th = threading.Thread(target=self.model.generate, kwargs=kw, daemon=True)
            th.start()
            in_think = False
            for piece in streamer:
                if "<think>" in piece:
                    in_think = True
                if not in_think:
                    yield piece
                if "</think>" in piece:
                    in_think = False
            th.join()

    def answer(self, question: str, hits: list[dict]) -> str:
        return THINK_RE.sub("", "".join(self.stream(question, hits))).strip()


NUM_IN_TEXT = re.compile(r"\d{1,3}(?:,\d{3})+")


def unsupported_numbers(answer: str, hits: list[dict]) -> list[str]:
    """답에 나온 금액(쉼표 숫자) 중 근거 자료에 없는 것. 화면에 경고로 보여준다."""
    ctx = set(NUM_IN_TEXT.findall("\n".join(h["text"] for h in hits)))
    return [n for n in NUM_IN_TEXT.findall(answer) if n not in ctx]


class NaverRAG:
    def __init__(self, load_llm: bool = True):
        self.retriever = Retriever()
        self.generator = Generator() if load_llm else None

    def retrieve(self, question: str, k: int = TOP_K):
        self.retriever.maybe_reload()
        q = parse_query(question)
        return q, self.retriever.search(q, k)

    def ask(self, question: str, k: int = TOP_K) -> dict:
        t0 = time.time()
        q, hits = self.retrieve(question, k)
        ans = self.generator.answer(question, hits)
        return {"answer": ans, "query": q.summary(), "sources": hits,
                "unsupported_numbers": unsupported_numbers(ans, hits), "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--no-llm", action="store_true", help="검색 결과만 보기")
    args = ap.parse_args()
    if args.cmd == "build":
        n = Retriever().build()
        print(f"인덱스 생성: 문서 {n}개 ({EMBED_MODEL}) → {DOCS_DIR / 'index.faiss'}")
        return
    rag = NaverRAG(load_llm=not args.no_llm)
    if args.no_llm:
        q, hits = rag.retrieve(args.question)
        print(q.summary())
        for h in hits:
            print(f"{h['score']:.3f} {h['id']}")
        return
    r = rag.ask(args.question)
    print(r["answer"])
    print("\n근거:", [h["id"] for h in r["sources"]], "| 쿼리:", r["query"], "|", r["seconds"], "초")
    if r["unsupported_numbers"]:
        print("⚠ 자료에 없는 금액:", r["unsupported_numbers"])


if __name__ == "__main__":
    main()
