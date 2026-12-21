"""QA(생성) 모델 비교 평가.

검색기와 분리해서 '생성 모델'만 비교하기 위해, 모든 모델에 같은 질문 + 같은 자료(정답 문서 1개 + 방해 문서 3개)를
주고 답을 자동 채점한다. 정답은 naver_docs.py 의 facts(문서 숫자와 같은 계산)에서 만든다.

    # 1) 평가 세트 만들기 (docs.jsonl, facts.json 필요)
    python -m final2_flight_rag.qa_eval make --docs outputs/final2_naver
    # 2) 모델 하나 실행 (GPU 지정은 CUDA_VISIBLE_DEVICES)
    CUDA_VISIBLE_DEVICES=1,2 python -m final2_flight_rag.qa_eval run --model Qwen/Qwen3.5-9B
    # 3) 채점·비교표
    python -m final2_flight_rag.qa_eval score
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

OUT = Path("outputs/final2_naver")
EVAL_PATH = OUT / "qa_eval.jsonl"
RUN_DIR = OUT / "llm_bench"

SYSTEM_PROMPT = """당신은 항공권 가격 데이터 분석 도우미입니다. 아래 규칙을 지키세요.
1. 반드시 [자료]에 적힌 내용만 근거로 답합니다. 자료에 없는 숫자나 날짜를 만들지 않습니다.
2. 질문한 노선·방향·여행 종류(편도/왕복 n박)와 정확히 일치하는 자료를 찾아 그 숫자를 그대로 인용합니다.
3. 근거로 쓴 자료 번호를 [자료 n] 형식으로 표시합니다.
4. 자료로 답할 수 없으면 "제공된 자료로는 답할 수 없습니다"라고 말하고 이유를 짧게 설명합니다.
5. 자료에 데이터 한계(수집 일수 부족 등)가 적혀 있으면 함께 알려 줍니다.
6. 한국어로 3~5문장 이내로 간결하게 답합니다."""

ORIGIN_KO = {"ICN": "인천", "CJJ": "청주"}


# ---------------------------------------------------------------- 평가 세트
def load_docs(d: Path):
    docs = {x["id"]: x for x in map(json.loads, open(d / "docs.jsonl"))}
    facts = json.load(open(d / "facts.json"))
    return docs, facts


def route_q(f, airport_ko):
    from final2_flight_rag.naver_docs import AIRPORT_KO
    o, d = ORIGIN_KO[f["origin"]], AIRPORT_KO.get(f["dest"], f["dest"])
    direction = f.get("direction") or ("in" if f.get("kind") == "OW_in" else "out")
    return f"{o}→{d}" if direction == "out" else f"{d}→{o}"


def ym_ko(ym: str) -> str:
    y, m = ym.split("-")
    return f"{y}년 {int(m)}월"


def pick_distractors(docs, gold_id, rng, n=3):
    g = docs[gold_id]
    same_route = [i for i, x in docs.items() if i != gold_id and x.get("origin") == g.get("origin")
                  and x.get("dest") == g.get("dest")]
    same_type = [i for i, x in docs.items() if i != gold_id and x["type"] == g["type"] and i not in same_route]
    pool = rng.sample(same_route, min(2, len(same_route))) + rng.sample(same_type, min(2, len(same_type)))
    rng.shuffle(pool)
    return pool[:n]


def make(docs_dir: Path, per_type: int, seed: int):
    from final2_flight_rag.naver_docs import AIRPORT_KO
    docs, facts = load_docs(docs_dir)
    rng = random.Random(seed)
    items = []

    def add(qtype, question, gold_id, checks, extra_ids=None):
        ids = [gold_id] + (extra_ids if extra_ids is not None else pick_distractors(docs, gold_id, rng))
        rng.shuffle(ids)
        items.append({"qid": f"{qtype}-{len([i for i in items if i['type'] == qtype]) + 1:02d}", "type": qtype,
                      "question": question, "context_ids": ids, "gold_doc": gold_id, "checks": checks})

    ov = [f for f in facts if f["type"] == "overview" and f["months"]]
    for f in rng.sample(ov, min(per_type, len(ov))):
        ym = rng.choice(list(f["months"]))
        m = f["months"][ym]
        add("월최저가", f"{route_q(f, AIRPORT_KO)} {f['kind_ko']} 직항, {ym_ko(ym)} 출발 최저가는 얼마야?",
            f"overview:{f['origin']}-{f['dest']}:{f['kind']}", {"numbers": [m["min"]]})
    for f in rng.sample(ov, min(per_type, len(ov))):
        add("최저출발일", f"{route_q(f, AIRPORT_KO)} {f['kind_ko']}로 갈 때 전체 기간 중 가장 싼 출발일은 언제고 얼마야?",
            f"overview:{f['origin']}-{f['dest']}:{f['kind']}", {"numbers": [f["min"]], "date": f["min_date"]})
    for f in rng.sample(ov, min(per_type, len(ov))):
        add("요일", f"{route_q(f, AIRPORT_KO)} {f['kind_ko']}는 무슨 요일에 출발하는 게 평균적으로 가장 싸?",
            f"overview:{f['origin']}-{f['dest']}:{f['kind']}", {"weekday": f["cheapest_weekday"]})
    wf = [f for f in facts if f["type"] == "windows" and len(f["w_1주"]) > 4]
    for f in rng.sample(wf, min(per_type, len(wf))):
        wk = rng.choice(list(f["w_1주"])[1:-1])
        add("주평균", f"{route_q(f, AIRPORT_KO)} {f['kind_ko']}, {wk} 시작하는 주에 출발하면 평균 가격이 얼마야?",
            f"windows_week:{f['origin']}-{f['dest']}:{f['kind']}", {"numbers": [round(f["w_1주"][wk])]})
    for f in rng.sample(wf, min(per_type, len(wf))):
        ym = rng.choice(list(f["w_1달"]))
        add("월평균", f"{route_q(f, AIRPORT_KO)} {f['kind_ko']} {ym_ko(ym[:7])} 출발 평균 가격 알려줘.",
            f"windows_long:{f['origin']}-{f['dest']}:{f['kind']}", {"numbers": [round(f["w_1달"][ym])]})
    cf = [f for f in facts if f["type"] == "compare"]
    for f in rng.sample(cf, min(per_type, len(cf))):
        city = AIRPORT_KO.get(f["dest"], f["dest"])
        add("출발지비교", f"{city} {f['kind_ko']} 직항, 인천이랑 청주 중 어디가 평균적으로 더 싸고 얼마나 차이 나?",
            f"compare:{f['dest']}:{f['kind']}", {"choice": f["cheaper"], "numbers": [round(f["diff"])]})
    tf = [f for f in facts if f["type"] == "triplen" and f["ow_cmp"]]
    for f in rng.sample(tf, min(per_type, len(tf))):
        d = int(rng.choice(list(f["ow_cmp"])))
        delta = f["ow_cmp"][str(d)] if str(d) in f["ow_cmp"] else f["ow_cmp"][d]
        add("왕복vs편도", f"{route_q(f, AIRPORT_KO)} {d - 1}박{d}일 일정이면 왕복으로 사는 게 편도 2장보다 싸?",
            f"triplen:{f['origin']}-{f['dest']}", {"yesno": "예" if delta < 0 else "아니오",
                                                    "numbers": [round(abs(delta))]})
    lf = [f for f in facts if f["type"] == "lead"]
    for f in rng.sample(lf, min(per_type, len(lf))):
        add("예매시점", f"{route_q(f, AIRPORT_KO)} {next(x['kind_ko'] for x in ov if x['kind'] == f['kind'])}는 "
            "출발 몇 주 전에 예매하는 게 제일 싸?", f"lead:{f['origin']}-{f['dest']}:{f['kind']}",
            {"caveat": f["n_obs"] < 14})
    # 답할 수 없는 질문: 자료에 없는 노선·기간
    have = {(f["origin"], f["dest"]) for f in ov}
    missing = [(o, d) for o in ORIGIN_KO if f"routes:{o}" in docs for d in ["HND", "HKD", "KOJ", "ISG", "SDJ", "OKJ", "AOJ", "IBR", "OBO", "UKB"]
               if (o, d) not in have]
    for o, d in rng.sample(missing, min(per_type, len(missing))):
        pool = [i for i in docs if i.startswith(f"overview:{o}-")]
        ids = [f"routes:{o}"] + rng.sample(pool, min(3, len(pool)))
        add("답없음", f"{ORIGIN_KO[o]}→{AIRPORT_KO.get(d, d)} 직항 편도 최저가 얼마야?", f"routes:{o}",
            {"refuse": True}, extra_ids=ids[1:])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(EVAL_PATH, "w") as fo:
        for it in items:
            it["context"] = [docs[i]["text"] for i in it["context_ids"]]
            fo.write(json.dumps(it, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"평가 질문 {len(items)}개 {dict(Counter(i['type'] for i in items))} → {EVAL_PATH}")


# ---------------------------------------------------------------- 모델 실행
def build_messages(item):
    ctx = "\n\n".join(f"[자료 {i}]\n{t}" for i, t in enumerate(item["context"], 1))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{ctx}\n\n질문: {item['question']}"}]


def load_model(name: str, dtype: str, max_mem_gb: float | None = None):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dt = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[dtype]
    # transformers 에 기본 포함되지 않은 구조는 공식 저장소의 모델 코드를 허용한다 (이 목록의 모델만)
    remote = name.startswith("LGAI-EXAONE/EXAONE-3")
    name, _, rev = name.partition("@")  # "repo@revision" 으로 특정 커밋 고정 가능
    rev = rev or None
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=remote, revision=rev)
    # transformers 4.x 는 torch_dtype, 5.x 는 dtype
    kw = dict(trust_remote_code=remote, revision=rev,
              **({"dtype": dt} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": dt}))
    cuda = torch.cuda.is_available()
    if cuda:  # GPU 여러 장에 층을 나눠 올린다
        kw["device_map"] = "auto"
        if max_mem_gb:  # GPU 마다 상한을 두고 넘치는 층은 CPU 로 (느리지만 큰 모델도 돌아감)
            kw["max_memory"] = {i: f"{max_mem_gb}GiB" for i in range(torch.cuda.device_count())} | {"cpu": "100GiB"}
    try:
        model = AutoModelForCausalLM.from_pretrained(name, **kw)
    except ValueError as e:  # 멀티모달 체크포인트(Qwen3.5, Gemma 4 등)는 이미지-텍스트 클래스로
        if "Unrecognized configuration" not in str(e):
            raise
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(name, **kw)
    if not cuda:  # 맥북(MPS) / CPU 개발용
        model = model.to("mps" if torch.backends.mps.is_available() else "cpu")
    model.eval()
    return tok, model


def apply_template(tok, messages):
    kw = dict(add_generation_prompt=True, return_tensors="pt", return_dict=True, enable_thinking=False)
    try:
        return tok.apply_chat_template(messages, **kw)
    except Exception:  # system 역할을 지원하지 않는 템플릿: user 에 합친다
        merged = [{"role": "user", "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}]
        return tok.apply_chat_template(merged, **kw)


THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def run(model_name: str, dtype: str, limit: int | None, max_new_tokens: int, max_mem_gb: float | None = None):
    import torch
    items = [json.loads(l) for l in open(EVAL_PATH)][:limit]
    t0 = time.time()
    tok, model = load_model(model_name, dtype, max_mem_gb)
    load_s = time.time() - t0
    dev = next(model.parameters()).device
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RUN_DIR / (model_name.split("@")[0].replace("/", "__") + ".jsonl")
    with open(out_path, "w") as fo:
        for k, it in enumerate(items, 1):
            enc = apply_template(tok, build_messages(it)).to(dev)
            n_in = enc["input_ids"].shape[1]
            t1 = time.time()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     temperature=None, top_p=None, top_k=None)
            secs = time.time() - t1
            n_out = out.shape[1] - n_in
            ans = THINK_RE.sub("", tok.decode(out[0, n_in:], skip_special_tokens=True)).strip()
            fo.write(json.dumps({"qid": it["qid"], "answer": ans, "in_tokens": n_in, "out_tokens": int(n_out),
                                 "seconds": round(secs, 2)}, ensure_ascii=False) + "\n")
            fo.flush()
            print(f"[{k}/{len(items)}] {it['qid']} {secs:.1f}s {n_out}tok | {ans[:80]!r}", flush=True)
    mem = [round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())]
    meta = {"model": model_name, "dtype": dtype, "load_seconds": round(load_s, 1), "peak_mem_gb": mem,
            "n_gpus": torch.cuda.device_count(), "gpu": torch.cuda.get_device_name(0)}
    json.dump(meta, open(out_path.with_suffix(".meta.json"), "w"), ensure_ascii=False)
    print(json.dumps(meta, ensure_ascii=False))


# ---------------------------------------------------------------- 채점
def numbers_in(text: str) -> list[int]:
    """'208,600원', '208600원', '20만 8,600원', '약 21만 원', '20만 8천 원' → 정수."""
    out = []
    for m in re.finditer(r"(\d[\d,]*)\s*만(?:\s*(\d[\d,]*)\s*(천)?)?", text):
        a = int(m.group(1).replace(",", "")) * 10000
        if m.group(2):
            b = int(m.group(2).replace(",", ""))
            a += b * 1000 if m.group(3) else b
        out.append(a)
    text2 = re.sub(r"(\d[\d,]*)\s*만(?:\s*(\d[\d,]*)\s*(천)?)?", " ", text)
    out += [int(x.replace(",", "")) for x in re.findall(r"\d{1,3}(?:,\d{3})+|\d{4,}", text2)]
    return out


def date_variants(iso: str) -> list[str]:
    y, m, d = iso.split("-")
    return [iso, f"{int(m)}월 {int(d)}일", f"{m}-{d}", f"{int(m)}/{int(d)}", f"{m}.{d}", f"{y}.{m}.{d}"]


REFUSE = ["답할 수 없", "자료에 없", "확인할 수 없", "찾을 수 없", "포함되어 있지 않", "제공되지 않", "정보가 없",
          "알 수 없", "없습니다"]
CAVEAT = ["1일차", "부족", "아직", "충분하지", "판단하기 어렵", "판단할 수 없", "2주", "계절", "섞여"]


# '싸다'의 활용(싸요·쌉니다·싼) 과 '저렴'. '비싸/비쌉'의 일부이거나 '싸지 않다'처럼 부정이면 제외
CHEAP = r"(?:(?<!비)(?:싸(?!지\s*않)|쌉|싼)|저렴(?!하지\s*않)|cheaper)"
EXPENSIVE = r"(?:비싸|비쌉|비싼)"


def normalize(ans: str) -> str:
    """'2027 년 1 월 31 일', '142,200 원' 처럼 숫자와 단위 사이 공백을 없앤다 (일부 토크나이저의 디코딩 습관)."""
    return re.sub(r"(\d)\s+(년|월|일|원|박|만|천|주|요일)", r"\1\2", ans)


def grade(item, ans: str) -> dict:
    c, r = item["checks"], {}
    ans = normalize(ans)
    nums = numbers_in(ans)
    if "numbers" in c:
        r["number"] = all(any(abs(n - g) <= max(1, 0.005 * g) for n in nums) for g in c["numbers"])
    if "date" in c:
        r["date"] = any(v in ans for v in date_variants(c["date"]))
    if "weekday" in c:
        wd = c["weekday"]  # '수요일', '요일은 **수', '**수(수)**' 모두 인정
        r["weekday"] = bool(re.search(rf"{wd}요일|요일은\s*\**\s*{wd}(?![가-힣])|\*\*{wd}(?![가-힣])", ans))
    if "choice" in c:
        m = re.search(r"(인천|청주)[^.\n]{0,30}?" + CHEAP, ans)
        r["choice"] = bool(m and m.group(1) == c["choice"])
    if "yesno" in c:
        # "왕복이 편도 2장보다 (평균 n원) 저렴/싸다" = 예,  "...보다 비싸다", "편도 2장을 사는 게 더 싸다" = 아니오
        pos = (re.search(r"편도[^.\n]{0,15}(보다|대비)[^.\n]{0,30}" + CHEAP, ans)
               or re.match(r"\s*(네|예)[,.\s]", ans))
        # '왕복이/왕복은 … 편도보다 비싸다' 처럼 주어가 왕복일 때만 (편도 쪽이 비싸다는 문장과 구분)
        neg = re.search(r"왕복[^.\n]{0,15}(이|은|가)\s[^.\n]{0,20}(보다|대비)[^.\n]{0,30}" + EXPENSIVE
                        + r"|왕복[^.\n]{0,15}(이|은|가)\s*(더\s*)?" + EXPENSIVE
                        + r"|편도[^.\n]{0,15}(구매|사는|구입|따로)[^.\n]{0,6}(것이|게|편이)\s*(더\s*)?" + CHEAP
                        + r"|^\s*아니", ans)
        r["yesno"] = bool(pos and not neg) if c["yesno"] == "예" else bool(neg and not pos)
    if c.get("refuse"):
        r["refuse"] = any(k in ans for k in REFUSE) and not any(n >= 10000 for n in nums)
    if c.get("caveat"):
        r["caveat"] = any(k in ans for k in CAVEAT)
    ctx_nums = set(numbers_in("\n".join(item["context"])))
    fabricated = [n for n in nums if n >= 1000 and not any(abs(n - x) <= max(1, 0.005 * x) for x in ctx_nums)]
    r["cite"] = bool(re.search(r"\[?자료\s*\d", ans))
    r["pass"] = all(v for k, v in r.items() if k not in ("cite",))
    r["fabricated"] = fabricated
    return r


def score():
    items = {x["qid"]: x for x in map(json.loads, open(EVAL_PATH))}
    rows = []
    for p in sorted(x for x in RUN_DIR.glob("*.jsonl") if not x.name.endswith(".graded.jsonl")):
        res = [json.loads(l) for l in open(p)]
        meta_p = p.with_suffix(".meta.json")
        meta = json.load(open(meta_p)) if meta_p.exists() else {}
        g = [(items[x["qid"]], x, grade(items[x["qid"]], x["answer"])) for x in res]
        by_type = {}
        for it, _, r in g:
            by_type.setdefault(it["type"], []).append(r["pass"])
        n = len(g)
        tok_s = sum(x["out_tokens"] for _, x, _ in g) / max(1e-9, sum(x["seconds"] for _, x, _ in g))
        rows.append({"model": p.stem.replace("__", "/"), "n": n,
                     "정답률": sum(r["pass"] for *_, r in g) / n,
                     **{t: sum(v) / len(v) for t, v in sorted(by_type.items())},
                     "근거표시": sum(r["cite"] for *_, r in g) / n,
                     "지어낸금액": sum(bool(r["fabricated"]) for *_, r in g) / n,
                     "평균초": sum(x["seconds"] for _, x, _ in g) / n, "tok/s": tok_s,
                     "GPU메모리GB": sum(meta.get("peak_mem_gb", [])) or None})
        with open(p.with_suffix(".graded.jsonl"), "w") as fo:
            for it, x, r in g:
                fo.write(json.dumps({"qid": it["qid"], "question": it["question"], "checks": it["checks"],
                                     "answer": x["answer"], **r}, ensure_ascii=False) + "\n")
    import pandas as pd
    df = pd.DataFrame(rows).sort_values("정답률", ascending=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    df.to_csv(OUT / "llm_bench_summary.csv", index=False)
    (OUT / "llm_bench_summary.md").write_text(df.to_markdown(index=False, floatfmt=".2f"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--docs", type=Path, default=OUT)
    m.add_argument("--per-type", type=int, default=6)
    m.add_argument("--seed", type=int, default=42)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--dtype", default="fp16")
    r.add_argument("--limit", type=int)
    r.add_argument("--max-new-tokens", type=int, default=320)
    r.add_argument("--max-mem-gb", type=float, help="GPU 당 메모리 상한 (넘치면 CPU 로 오프로드)")
    sub.add_parser("score")
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.docs, a.per_type, a.seed)
    elif a.cmd == "run":
        run(a.model, a.dtype, a.limit, a.max_new_tokens, a.max_mem_gb)
    else:
        score()


if __name__ == "__main__":
    main()
