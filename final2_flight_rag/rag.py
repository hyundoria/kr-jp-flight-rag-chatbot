"""RAG: 통계 문서 검색(FAISS) + 오픈 LLM 답변 생성.

Final Project 2 조건: GPT/Claude 같은 closed 모델 사용 금지 -> 임베딩과 LLM 모두 오픈 모델.
- 임베딩: intfloat/multilingual-e5-small (한국어 지원, 약 470MB). e5는 "query: " / "passage: " 접두어를 붙여야 한다.
- LLM  : 기본값 Qwen/Qwen3-0.6B (맥북 개발용). 연구실 GPU 서버에서는 FINAL2_LLM 환경변수로 큰 모델을 지정한다.
         예) FINAL2_LLM=Qwen/Qwen3-8B  또는  FINAL2_LLM=LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct

실행:
    uv run python -m final2_flight_rag.rag build --synthetic          # 통계 -> 문서 -> 인덱스
    uv run python -m final2_flight_rag.rag ask --synthetic "청주에서 오사카 가려면 언제 사는 게 싸?"
"""
import argparse
import json
import os
from functools import lru_cache

import numpy as np

from final2_flight_rag import db, stats
from final2_flight_rag.config import paths_for
from final2_flight_rag.documents import build_documents, detect_route

EMBED_MODEL = os.environ.get("FINAL2_EMBED", "intfloat/multilingual-e5-small")
LLM_MODEL = os.environ.get("FINAL2_LLM", "Qwen/Qwen3-0.6B")

SYSTEM_PROMPT = """너는 인천·청주 출발 일본행 왕복 항공권 가격 데이터를 분석해 주는 도우미다.
규칙:
1. 반드시 아래 [자료]에 있는 숫자와 사실만 근거로 답한다. 자료에 없는 내용은 "수집한 데이터로는 알 수 없습니다"라고 답한다.
2. 가격은 원 단위 그대로 쓰고, 어느 자료에서 왔는지 [자료 번호]로 표시한다.
3. 예매 시점 추천은 자료의 관측 범위 안에서만 말하고, 출발일이 하나뿐이라는 한계를 짧게 덧붙인다.
4. 자료에 합성(가짜) 데이터라는 표시가 있으면 답변 첫 줄에 그 사실을 알린다.
5. 한국어로 간결하게 답한다."""


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


def embed(texts: list[str], kind: str) -> np.ndarray:
    prefix = "query: " if kind == "query" else "passage: "
    vecs = get_embedder().encode([prefix + t for t in texts], normalize_embeddings=True, batch_size=32)
    return np.asarray(vecs, dtype="float32")


# ---------------------------------------------------------------------------
# 인덱스 만들기 / 불러오기
# ---------------------------------------------------------------------------
def build_index(synthetic: bool) -> int:
    import faiss

    db_path, _, index_dir = paths_for(synthetic)
    conn = db.connect(db_path)
    rep = stats.build_report(conn)
    docs = build_documents(rep, stats.load_observations(conn))
    vecs = embed([d["text"] for d in docs], "passage")
    index = faiss.IndexFlatIP(vecs.shape[1])  # 정규화한 벡터의 내적 = 코사인 유사도
    index.add(vecs)
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "docs.faiss"))
    with open(index_dir / "docs.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    (index_dir / "meta.json").write_text(json.dumps({"embed_model": EMBED_MODEL, "n_docs": len(docs), "synthetic": rep.get("synthetic", False)}))
    print(f"문서 {len(docs)}개 인덱싱 완료 -> {index_dir}")
    return len(docs)


class Retriever:
    def __init__(self, synthetic: bool):
        import faiss

        _, _, index_dir = paths_for(synthetic)
        if not (index_dir / "docs.faiss").exists():
            raise FileNotFoundError(f"인덱스가 없습니다. 먼저 실행: python -m final2_flight_rag.rag build{' --synthetic' if synthetic else ''}")
        self.index = faiss.read_index(str(index_dir / "docs.faiss"))
        self.docs = [json.loads(line) for line in open(index_dir / "docs.jsonl")]

    def search(self, question: str, k: int = 5) -> list[dict]:
        """벡터 유사도로 찾되, 질문에 출발지/목적지가 있으면 그 노선 문서(+공통 문서)만 남긴다."""
        origins, dests = detect_route(question)
        scores, ids = self.index.search(embed([question], "query"), len(self.docs))
        hits = []
        for score, i in zip(scores[0], ids[0]):
            d = self.docs[i]
            m = d["meta"]
            if origins and m.get("origin") and m["origin"] not in origins:
                continue
            if dests and m.get("dest") and m["dest"] not in dests:
                continue
            hits.append(d | {"score": float(score)})
            if len(hits) == k:
                break
        return hits


# ---------------------------------------------------------------------------
# 답변 생성
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_llm():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from common import get_device

    device = get_device()
    tok = AutoTokenizer.from_pretrained(LLM_MODEL)
    dtype = torch.bfloat16 if device.type == "cuda" else (torch.float16 if device.type == "mps" else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, dtype=dtype).to(device).eval()
    return tok, model


def build_prompt(question: str, hits: list[dict]) -> list[dict]:
    context = "\n\n".join(f"[자료 {i + 1}] {h['text']}" for i, h in enumerate(hits))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"[자료]\n{context}\n\n[질문]\n{question}"},
    ]


def generate_answer(messages: list[dict], max_new_tokens: int = 512) -> str:
    import torch

    tok, model = get_llm()
    # Qwen3는 기본적으로 <think> 추론을 길게 출력하므로 끈다 (다른 모델의 템플릿은 이 인자를 무시한다)
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class FlightRAG:
    def __init__(self, synthetic: bool = False, k: int = 5):
        self.retriever = Retriever(synthetic)
        self.k = k

    def ask(self, question: str) -> dict:
        hits = self.retriever.search(question, self.k)
        answer = generate_answer(build_prompt(question, hits))
        return {"question": question, "answer": answer, "sources": [{"id": h["id"], "title": h["title"], "score": round(h["score"], 3)} for h in hits]}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--synthetic", action="store_true")
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--synthetic", action="store_true")
    a.add_argument("-k", type=int, default=5)
    args = p.parse_args()
    if args.cmd == "build":
        build_index(args.synthetic)
    else:
        res = FlightRAG(args.synthetic, args.k).ask(args.question)
        print("근거 문서:")
        for i, s in enumerate(res["sources"], 1):
            print(f"  [자료 {i}] {s['title']} (유사도 {s['score']})")
        print("\n답변:\n" + res["answer"])


if __name__ == "__main__":
    main()
