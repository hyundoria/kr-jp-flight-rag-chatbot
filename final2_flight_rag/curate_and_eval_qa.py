"""outputs/final2_naver/qa_dataset/test.jsonl 품질 평가 · 정선(curate) · Base vs LoRA 벤치마크 스크립트.

사용 예:
    python -m final2_flight_rag.curate_and_eval_qa curate
    CUDA_VISIBLE_DEVICES=5 python -m final2_flight_rag.curate_and_eval_qa eval \
        --test outputs/final2_naver/qa_dataset/test_curated.jsonl \
        --out outputs/final2_naver/qa_dataset/eval_curated \
        --base Qwen/Qwen3-4B --adapter outputs/final2_baenggipyo/lora_qwen3_4b
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from final2_flight_rag.qa_eval import (
    CAVEAT,
    CHEAP,
    EXPENSIVE,
    REFUSE,
    THINK_RE,
    apply_template,
    date_variants,
    normalize,
    numbers_in,
)

DEFAULT_DATASET_DIR = Path("outputs/final2_naver/qa_dataset")

# 유형별 최종 정선 목표 개수 (합계 75문항: 고난도 추론 30문항 40% + 수치 추출 45문항 60%)
TARGET_PER_TYPE = {
    "답없음": 4,
    "왕복vs편도": 7,
    "여행기간": 6,
    "예매시점": 5,
    "출발지비교": 8,
    "월최저가": 9,
    "최저출발일": 9,
    "요일": 9,
    "월평균": 9,
    "주평균": 9,
}

GRAMMAR_PATTERNS = [
    (r"(청주으로|오사카으로|나하으로|마쓰야마으로|도쿠시마으로|니가타으로|미야코지마으로|간사이으로)", "조사오류(으로)"),
    (r"왕복는", "조사오류(왕복는)"),
    (r"오는\s+돌아오는", "중복표현(오는 돌아오는)"),
    (r"출발\s+출발", "중복표현(출발 출발)"),
]


def _weekday_count_in_ctx(ctx: str) -> int | None:
    m = re.search(r"출발 요일별 평균[^\n]*(?:\n[^\n]+)?", ctx)
    if not m:
        return None
    days = re.findall(r"[월화수목금토일]\s+\d{1,3}(?:,\d{3})+원", m.group(0))
    return len(days) if days else None


def audit_row(r: dict) -> list[str]:
    """문항 1건의 결함 사유 리스트 반환 (빈 리스트면 품질 필터 통과)."""
    reasons: list[str] = []
    q = r["question"]
    ans = r["answer"]
    ctx = r["messages"][1]["content"]

    # 1) 검색 실패 문항 제외 (현실적인 RAG 평가 보장)
    if not r.get("retrieval_hit", True):
        reasons.append("retrieval_miss")

    # 2) 한국어 조사·중복표현 결함 제외
    for pat, label in GRAMMAR_PATTERNS:
        if re.search(pat, q):
            reasons.append(label)

    # 3) 요일 비교 퇴화 문항 제외 (요일 1~2개뿐인 소도시 노선)
    if r["type"] == "요일":
        prices = re.findall(r"(\d{1,3}(?:,\d{3})+)원", ans)
        if len(prices) >= 2 and prices[0] == prices[1]:
            reasons.append("degenerate_weekday_min_eq_max")
        wd_cnt = _weekday_count_in_ctx(ctx)
        if wd_cnt is not None and wd_cnt <= 2:
            reasons.append(f"sparse_weekdays({wd_cnt})")

    # 4) 출발지 비교 공통 표본 과소(<10일) 제외
    if r["type"] == "출발지비교":
        m = re.search(r"출발일 (\d+)일 기준", ans)
        if m and int(m.group(1)) < 10:
            reasons.append(f"sparse_common_days({m.group(1)})")

    # 5) 과도한 컨텍스트 길이(>6,000자) 제외
    if len(ctx) > 6000:
        reasons.append(f"overlong_context({len(ctx)}c)")

    # 6) 정답 숫자가 컨텍스트에 없는 불일치 문항 제외
    ans_nums = set(re.findall(r"\d{1,3}(?:,\d{3})+", ans))
    ctx_nums = set(re.findall(r"\d{1,3}(?:,\d{3})+", ctx))
    if ans_nums - ctx_nums:
        reasons.append("answer_number_missing_in_ctx")

    return reasons


def _template_sig(q: str) -> str:
    s = re.sub(r"202[67]년\s*\d+월", "<YM>", q)
    s = re.sub(r"\d+월\s*\d+일", "<MD>", s)
    s = re.sub(r"\d박\s*\d일", "<N박M일>", s)
    for w in ["인천", "청주", "오사카 간사이", "오사카", "간사이", "마쓰야마", "니가타", "미야코지마", "도쿠시마"]:
        s = s.replace(w, "<LOC>")
    return s


def select_diverse(cands: list[dict], target: int, balance_choice: bool = False) -> list[dict]:
    """목적지·출발지·여정종류·질문표현(템플릿) 다양성을 최대화하는 결정적 탐욕 선별."""
    if len(cands) <= target:
        return list(cands)

    if balance_choice:
        # 출발지비교: 인천 승 / 청주 승 50:50 균형
        by_c = defaultdict(list)
        for r in cands:
            by_c[r.get("checks", {}).get("choice", "")].append(r)
        out: list[dict] = []
        half = target // 2
        for ch in sorted(by_c):
            out.extend(select_diverse(by_c[ch], half, balance_choice=False))
        rem = [r for r in cands if r["qid"] not in {x["qid"] for x in out}]
        if len(out) < target:
            out.extend(select_diverse(rem, target - len(out), balance_choice=False))
        return out[:target]

    picked: list[dict] = []
    pool = sorted(cands, key=lambda x: x["qid"])
    c_dest = Counter()
    c_orig = Counter()
    c_kind = Counter()
    c_tpl = Counter()

    while len(picked) < target and pool:
        best_i = 0
        best_score = None
        for i, r in enumerate(pool):
            tpl = _template_sig(r["question"])
            # 낮을수록 우선: 아직 덜 뽑힌 dest, kind, origin, template, 짧은 프롬프트 선호
            score = (
                c_dest[r["dest"]],
                c_kind[r["kind"]],
                c_tpl[tpl],
                c_orig[r["origin"]],
                len(r["messages"][1]["content"]),
                r["qid"],
            )
            if best_score is None or score < best_score:
                best_score = score
                best_i = i
        chosen = pool.pop(best_i)
        picked.append(chosen)
        c_dest[chosen["dest"]] += 1
        c_orig[chosen["origin"]] += 1
        c_kind[chosen["kind"]] += 1
        c_tpl[_template_sig(chosen["question"])] += 1
    return picked


def cmd_curate(dataset_dir: Path) -> None:
    src = dataset_dir / "test.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]

    rejected: list[dict] = []
    passed_by_type: dict[str, list[dict]] = defaultdict(list)
    reason_counts = Counter()

    for r in rows:
        reasons = audit_row(r)
        if reasons:
            for rs in reasons:
                reason_counts[rs.split("(")[0]] += 1
            rejected.append({"qid": r["qid"], "type": r["type"], "question": r["question"], "reasons": reasons})
        else:
            passed_by_type[r["type"]].append(r)

    curated: list[dict] = []
    selected_counts = {}
    for t, target in TARGET_PER_TYPE.items():
        cands = passed_by_type.get(t, [])
        sel = select_diverse(cands, target, balance_choice=(t == "출발지비교"))
        curated.extend(sel)
        selected_counts[t] = {"raw": sum(1 for r in rows if r["type"] == t), "passed_filter": len(cands), "curated": len(sel)}

    out_jsonl = dataset_dir / "test_curated.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in curated:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "source": str(src),
        "raw_total": len(rows),
        "rejected_total": len(rejected),
        "passed_filter_total": sum(len(v) for v in passed_by_type.values()),
        "curated_total": len(curated),
        "rejection_reason_counts": dict(reason_counts.most_common()),
        "by_type": selected_counts,
        "curated_by_dest": dict(Counter(r["dest"] for r in curated).most_common()),
        "curated_by_origin": dict(Counter(r["origin"] for r in curated).most_common()),
        "curated_by_kind": dict(Counter(r["kind"] for r in curated).most_common()),
        "rejected_samples": rejected,
    }
    rep_path = dataset_dir / "curation_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"정선 완료: {len(rows)} → 필터 통과 {report['passed_filter_total']} → 균형 정선 {len(curated)}문항")
    print("제외 사유 집계:", dict(reason_counts.most_common()))
    print("유형별 현황:")
    for t, st in selected_counts.items():
        print(f"  {t:8s}: 원본 {st['raw']:2d} → 필터통과 {st['passed_filter']:2d} → 최종 {st['curated']:2d}")
    print("목적지 분포:", report["curated_by_dest"])
    print(f"저장: {out_jsonl}, {rep_path}")


def grade_item(item: dict, ans: str) -> dict:
    c = item["checks"]
    r: dict = {}
    ans_n = normalize(ans)
    nums = numbers_in(ans_n)

    if "numbers" in c:
        r["number"] = all(any(abs(n - g) <= max(1, 0.005 * g) for n in nums) for g in c["numbers"])
    if "date" in c:
        r["date"] = any(v in ans_n for v in date_variants(c["date"]))
    if "weekday" in c:
        wd = c["weekday"]
        r["weekday"] = bool(re.search(rf"{wd}요일|요일은\s*\**\s*{wd}(?![가-힣])|\*\*{wd}(?![가-힣])", ans_n))
    if "choice" in c:
        # 문장 단위에서 마지막 (인천|청주) ... 저렴/쌈 표현 우선 판정 (비교 나열 문장 오탐 방지)
        matches = re.findall(r"(인천|청주)[^.\n,]{0,25}?" + CHEAP, ans_n)
        if not matches:
            matches = re.findall(r"(인천|청주)[^.\n]{0,30}?" + CHEAP, ans_n)
        # "청주가 인천보다 비싸다" 형태 역방향 표현 보정
        if not matches:
            exp_m = re.findall(r"(인천|청주)[^.\n]{0,25}?" + EXPENSIVE, ans_n)
            if exp_m:
                other = "청주" if exp_m[-1] == "인천" else "인천"
                matches = [other]
        r["choice"] = bool(matches and matches[-1] == c["choice"])
    if "yesno" in c:
        pos = re.search(r"편도[^.\n]{0,18}(보다|대비)[^.\n]{0,30}" + CHEAP, ans_n) or re.match(r"\s*(네|예)[,.\s]", ans_n)
        neg = re.search(
            r"왕복[^.\n]{0,15}(이|은|가)\s[^.\n]{0,20}(보다|대비)[^.\n]{0,30}" + EXPENSIVE
            + r"|왕복[^.\n]{0,15}(이|은|가)\s*(더\s*)?" + EXPENSIVE
            + r"|편도[^.\n]{0,15}(구매|사는|구입|따로)[^.\n]{0,6}(것이|게|편이)\s*(더\s*)?" + CHEAP
            + r"|^\s*아니",
            ans_n,
        )
        r["yesno"] = bool(pos and not neg) if c["yesno"] == "예" else bool(neg and not pos)
    if c.get("refuse"):
        r["refuse"] = any(k in ans_n for k in REFUSE) and not any(n >= 10000 for n in nums)
    if c.get("caveat"):
        r["caveat"] = any(k in ans_n for k in CAVEAT)

    ctx_nums = set(numbers_in(item["messages"][1]["content"]))
    fabricated = [n for n in nums if n >= 1000 and not any(abs(n - x) <= max(1, 0.005 * x) for x in ctx_nums)]
    r["cite"] = bool(re.search(r"\[?자료\s*\d", ans_n))
    r["pass"] = all(v for k, v in r.items() if k not in ("cite",))
    r["fabricated"] = fabricated
    return r


def _rouge_l(pred: str, ref: str) -> float:
    p_toks = re.findall(r"[가-힣A-Za-z0-9]+", pred)
    r_toks = re.findall(r"[가-힣A-Za-z0-9]+", ref)
    if not p_toks or not r_toks:
        return 0.0
    m, n = len(p_toks), len(r_toks)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        pi = p_toks[i - 1]
        for j in range(1, n + 1):
            tmp = dp[j]
            dp[j] = prev + 1 if pi == r_toks[j - 1] else (dp[j] if dp[j] >= dp[j - 1] else dp[j - 1])
            prev = tmp
    lcs = dp[n]
    prec = lcs / m
    rec = lcs / n
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def run_model_eval(
    items: list[dict],
    base_model: str,
    adapter_path: str | None,
    out_jsonl: Path,
    max_new_tokens: int = 260,
) -> tuple[list[dict], dict]:
    import torch
    from final2_flight_rag.baenggipyo_rag import load_model_with_optional_lora

    t0 = time.time()
    tok, model = load_model_with_optional_lora(base_model, adapter_path, dtype="fp16")
    load_s = time.time() - t0
    dev = next(model.parameters()).device

    label = f"{base_model} + LoRA" if adapter_path else f"{base_model} (Base)"
    print(f"\n=== 평가 시작: {label} (로드 {load_s:.1f}s, {len(items)}문항) ===", flush=True)

    preds: list[dict] = []
    with open(out_jsonl, "w", encoding="utf-8") as fo:
        for idx, it in enumerate(items, 1):
            enc = apply_template(tok, it["messages"][:2]).to(dev)
            n_in = enc["input_ids"].shape[1]
            t1 = time.time()
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                )
            secs = time.time() - t1
            n_out = int(out.shape[1] - n_in)
            ans = THINK_RE.sub("", tok.decode(out[0, n_in:], skip_special_tokens=True)).strip()
            g = grade_item(it, ans)
            rl = _rouge_l(ans, it["answer"])
            rec = {
                "qid": it["qid"],
                "type": it["type"],
                "question": it["question"],
                "reference": it["answer"],
                "checks": it["checks"],
                "answer": ans,
                "in_tokens": int(n_in),
                "out_tokens": n_out,
                "seconds": round(secs, 2),
                "rouge_l": round(rl, 4),
                **g,
            }
            preds.append(rec)
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            mark = "O" if g["pass"] else "X"
            print(f"  [{idx:2d}/{len(items)}] {mark} {it['qid']} ({it['type']}) {secs:.1f}s | {ans[:70]!r}", flush=True)

    del model
    torch.cuda.empty_cache()

    n = len(preds)
    by_type: dict[str, list[bool]] = defaultdict(list)
    for p in preds:
        by_type[p["type"]].append(p["pass"])
    tok_s = sum(p["out_tokens"] for p in preds) / max(1e-9, sum(p["seconds"] for p in preds))
    summary = {
        "model": label,
        "n": n,
        "정답률": round(sum(p["pass"] for p in preds) / n, 4),
        "근거표시": round(sum(p["cite"] for p in preds) / n, 4),
        "지어낸금액": round(sum(bool(p["fabricated"]) for p in preds) / n, 4),
        "ROUGE-L": round(sum(p["rouge_l"] for p in preds) / n, 4),
        "평균초": round(sum(p["seconds"] for p in preds) / n, 2),
        "tok/s": round(tok_s, 2),
        **{t: round(sum(v) / len(v), 3) for t, v in sorted(by_type.items())},
    }
    return preds, summary


def cmd_eval(test_path: Path, out_dir: Path, base_model: str, adapter_path: str | None) -> None:
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in open(test_path, encoding="utf-8")]

    base_preds, base_sum = run_model_eval(items, base_model, None, out_dir / "base_preds.jsonl")
    summaries = [base_sum]
    lora_preds = None
    if adapter_path:
        lora_preds, lora_sum = run_model_eval(items, base_model, adapter_path, out_dir / "lora_preds.jsonl")
        summaries.append(lora_sum)

    df = pd.DataFrame(summaries)
    df.to_csv(out_dir / "summary.csv", index=False)
    md_text = df.to_markdown(index=False, floatfmt=".3f")
    (out_dir / "summary.md").write_text(md_text, encoding="utf-8")
    print("\n=== 최종 평가 요약 ===")
    print(md_text)

    if lora_preds:
        diffs = []
        for bp, lp in zip(base_preds, lora_preds):
            if (not bp["pass"]) or (not lp["pass"]):
                diffs.append(
                    {
                        "qid": bp["qid"],
                        "type": bp["type"],
                        "question": bp["question"],
                        "checks": bp["checks"],
                        "reference": bp["reference"],
                        "base_pass": bp["pass"],
                        "lora_pass": lp["pass"],
                        "base_answer": bp["answer"],
                        "lora_answer": lp["answer"],
                        "base_fabricated": bp["fabricated"],
                        "lora_fabricated": lp["fabricated"],
                    }
                )
        (out_dir / "qualitative_diff.json").write_text(
            json.dumps(diffs, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"정성 비교 저장 ({len(diffs)}건 오답/차이 사례): {out_dir / 'qualitative_diff.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curate")
    c.add_argument("--dir", type=Path, default=DEFAULT_DATASET_DIR)

    e = sub.add_parser("eval")
    e.add_argument("--test", type=Path, default=DEFAULT_DATASET_DIR / "test_curated.jsonl")
    e.add_argument("--out", type=Path, default=DEFAULT_DATASET_DIR / "eval_curated")
    e.add_argument("--base", default="Qwen/Qwen3-4B")
    e.add_argument("--adapter", default="outputs/final2_baenggipyo/lora_qwen3_4b")
    args = ap.parse_args()

    if args.cmd == "curate":
        cmd_curate(args.dir)
    else:
        cmd_eval(args.test, args.out, args.base, args.adapter or None)


if __name__ == "__main__":
    main()
