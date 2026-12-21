"""챗봇용 질문-답(QA) 데이터셋 생성기.

`naver_docs.py` 가 만든 통계 문서(docs.jsonl)와 정답 수치(facts.json)로
(질문, 검색된 자료 4개, 모범 답) 쌍을 만든다. 숫자는 모두 pandas 로 계산한 값이라 LLM 이 만든 것이 없다.

용도
- 평가: 노선을 나눈 test 세트로 RAG 챗봇(검색+생성)을 채점한다 (qa_eval.grade 와 같은 checks 형식).
- 미세조정(LoRA): messages 필드가 system/user/assistant 대화 형식이라 그대로 SFT 데이터로 쓸 수 있다.

설계
- 자료(context)는 실제 챗봇과 같은 검색기(naver_rag.Retriever)로 고른다. 정답 문서가 검색되지 않았으면
  가장 낮은 순위 문서와 바꿔 넣고 retrieval_hit=False 로 표시한다 (검색 성능 평가에도 쓸 수 있다).
- 모범 답은 [자료 n] 근거 표시를 포함하고, 답에 나온 모든 금액이 자료 안에 있는지 검사한다.
- train/val/test 는 일본 쪽 공항 기준으로 나눈다. 같은 노선이 학습과 평가에 함께 들어가 외워서 맞히는 것을 막는다.

실행: uv run python -m final2_flight_rag.qa_dataset [--per-fact 1] [--seed 0]
출력: outputs/final2_naver/qa_dataset/{train,val,test}.jsonl, stats.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from final2_flight_rag.naver_docs import AIRPORT_KO, WEEKDAY_KO, won
from final2_flight_rag.qa_eval import ORIGIN_KO, SYSTEM_PROMPT

DOCS_DIR = Path("outputs/final2_naver")
OUT_DIR = DOCS_DIR / "qa_dataset"
KIND_Q = {  # 질문에 쓰는 여행 종류 표현 (여러 말투)
    "OW_out": ["편도", "가는 편도", "편도 항공권"],
    "OW_in": ["편도", "돌아오는 편도", "귀국 편도"],
    **{f"RT{d}": [f"{d - 1}박{d}일 왕복", f"왕복 {d - 1}박{d}일", f"{d - 1}박 {d}일 왕복"] for d in range(3, 8)},
}


def city(code: str, rng: random.Random) -> str:
    """공항 이름 또는 짧은 도시 이름 (예: '오사카 간사이' / '간사이')."""
    name = AIRPORT_KO.get(code, code)
    parts = name.split()
    return rng.choice([name, parts[-1]]) if len(parts) > 1 else name


def route_text(o: str, d: str, direction: str, rng: random.Random) -> str:
    oc, dc = ORIGIN_KO[o], city(d, rng)
    if direction == "out":
        return rng.choice([f"{oc}→{dc}", f"{oc}에서 {dc}", f"{oc} 출발 {dc}"])
    return rng.choice([f"{dc}→{oc}", f"{dc}에서 {oc}", f"{dc}에서 {oc}으로 오는"])


def ym_ko(ym: str) -> str:
    y, m = ym.split("-")[:2]
    return f"{y}년 {int(m)}월"


def md_ko(iso: str) -> str:
    y, m, d = iso.split("-")
    import datetime as dt
    wd = WEEKDAY_KO[dt.date(int(y), int(m), int(d)).weekday()]
    return f"{y}년 {int(m)}월 {int(d)}일({wd})"


class Builder:
    def __init__(self, seed: int):
        from final2_flight_rag.naver_rag import Retriever, parse_query, unsupported_numbers
        self.rng = random.Random(seed)
        self.retriever = Retriever(DOCS_DIR)
        self.parse_query, self.unsupported = parse_query, unsupported_numbers
        self.docs = {d["id"]: d for d in self.retriever.docs}
        self.facts = json.load(open(DOCS_DIR / "facts.json"))
        self.items: list[dict] = []
        self.rejected = Counter()

    # ---------------------------------------------------------------- 공통
    def context(self, question: str, gold: str) -> tuple[list[dict], bool]:
        hits = self.retriever.search(self.parse_query(question))
        ids = [h["id"] for h in hits]
        hit = gold in ids
        if not hit:
            hits = hits[:3] + [self.docs[gold]]
            # 정답 위치가 늘 마지막이면 모델이 위치를 외우므로 섞는다
            self.rng.shuffle(hits)
        return hits, hit

    def add(self, qtype: str, question: str, gold: str, answer_fn, checks: dict, meta: dict):
        hits, hit = self.context(question, gold)
        n = [h["id"] for h in hits].index(gold) + 1
        answer = answer_fn(n)
        bad = self.unsupported(answer, hits)
        if bad:  # 모범 답의 금액이 자료에 없으면 버린다 (생성기 버그 검출용)
            self.rejected[qtype] += 1
            return
        ctx = "\n\n".join(f"[자료 {i}]\n{h['text']}" for i, h in enumerate(hits, 1))
        self.items.append({
            "type": qtype, "question": question, "answer": answer,
            "context_ids": [h["id"] for h in hits], "gold_doc": gold, "retrieval_hit": hit,
            "checks": checks, **meta,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": f"{ctx}\n\n질문: {question}"},
                         {"role": "assistant", "content": answer}],
        })

    def pick(self, options: list[str]) -> str:
        return self.rng.choice(options)

    # ---------------------------------------------------------------- 유형별
    def overview(self, f: dict):
        o, d, k, direc = f["origin"], f["dest"], f["kind"], f["direction"]
        gold = f"overview:{o}-{d}:{k}"
        meta = {"origin": o, "dest": d, "kind": k}
        kind_ko = f["kind_ko"]
        # 월 최저가
        ym = self.rng.choice(list(f["months"]))
        m = f["months"][ym]
        q = self.pick([f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} {ym_ko(ym)} 최저가 얼마야?",
                       f"{ym_ko(ym)}에 {route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} 제일 싼 게 얼마예요?",
                       f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])}, {int(ym[5:])}월 출발 기준 최저 가격 알려줘"])
        self.add("월최저가", q, gold, lambda n: (
            f"{ym_ko(ym)} 출발 {f_route(o, d, direc)} {kind_ko} 직항 최저가는 {won(m['min'])}이며, "
            f"{md_ko(m['min_date'])} 출발편입니다 [자료 {n}]. 같은 달 평균은 {won(m['mean'])}입니다 [자료 {n}]."),
            {"numbers": [m["min"]]}, meta)
        # 전체 최저 출발일
        q = self.pick([f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} 언제 출발하는 게 제일 싸?",
                       f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} 가장 싼 날짜랑 가격 알려줘",
                       f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} 최저가 출발일이 언제야?"])
        self.add("최저출발일", q, gold, lambda n: (
            f"수집된 출발일({f['first']}~{f['last']}) 중 {f_route(o, d, direc)} {kind_ko} 직항이 가장 싼 날은 "
            f"{md_ko(f['min_date'])} 출발로 {won(f['min'])}입니다 [자료 {n}]. 전체 평균은 {won(f['mean'])}입니다 [자료 {n}]. "
            f"이 값은 {DOC_DATE} 수집 기준이라 이후 바뀔 수 있습니다."),
            {"numbers": [f["min"]], "date": f["min_date"]}, meta)
        # 요일
        wd_line = re.search(r"출발 요일별 평균: (.+)", self.docs[gold]["text"])
        if wd_line:
            vals = dict(re.findall(r"([월화수목금토일]) ([\d,]+원)", wd_line.group(1)))
            best = f["cheapest_weekday"]
            worst = max(vals, key=lambda w: int(vals[w][:-1].replace(",", "")))
            q = self.pick([f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} 무슨 요일에 타는 게 싸?",
                           f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} 요일별로 가격 차이 있어?",
                           f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])}는 어느 요일 출발이 저렴해?"])
            self.add("요일", q, gold, lambda n: (
                f"출발 요일별 평균으로 보면 {best}요일 출발이 {vals[best]}으로 가장 싸고, "
                f"{worst}요일 출발이 {vals[worst]}으로 가장 비쌉니다 [자료 {n}]. "
                "서로 다른 날짜의 평균이라 특정 날짜에는 다를 수 있습니다."),
                {"weekday": best}, meta)

    def windows(self, f: dict):
        o, d, k, direc = f["origin"], f["dest"], f["kind"], f["direction"]
        meta = {"origin": o, "dest": d, "kind": k}
        kind_ko = f["kind_ko"]
        weeks = list(f["w_1주"])
        if len(weeks) > 3:
            wk = self.rng.choice(weeks[1:-1])
            mm, dd = int(wk[5:7]), int(wk[8:10])
            q = self.pick([f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])}, {mm}월 {dd}일부터 1주일 동안 출발하면 평균 얼마야?",
                           f"{mm}월 {dd}일 시작하는 주에 {route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} 평균 가격은?",
                           f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} {wk} 주간 평균 가격 알려줘"])
            self.add("주평균", q, f"windows_week:{o}-{d}:{k}", lambda n: (
                f"{md_ko(wk)}부터 1주일 동안 출발하는 {f_route(o, d, direc)} {kind_ko} 직항의 평균 가격은 "
                f"{won(f['w_1주'][wk])}입니다 [자료 {n}]."),
                {"numbers": [round(f["w_1주"][wk])]}, meta)
        months = list(f["w_1달"])
        if months:
            ym = self.rng.choice(months)[:7]
            val = f["w_1달"][ym + "-01"]
            cheapest = min(months, key=lambda x: f["w_1달"][x])[:7]
            q = self.pick([f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} {ym_ko(ym)} 평균 가격 얼마야?",
                           f"{ym_ko(ym)} 출발 {route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} 한 달 평균은?",
                           f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])}, {int(ym[5:])}월에 가면 보통 얼마 정도야?"])
            tail = (f" 수집된 기간 중 월평균이 가장 낮은 달은 {ym_ko(cheapest)}({won(f['w_1달'][cheapest + '-01'])})입니다 [자료 {{n}}]."
                    if cheapest != ym else " 수집된 기간 중 월평균이 가장 낮은 달입니다.")
            self.add("월평균", q, f"windows_long:{o}-{d}:{k}", lambda n: (
                f"{ym_ko(ym)} 출발 {f_route(o, d, direc)} {kind_ko} 직항의 월평균 가격은 {won(val)}입니다 [자료 {n}]."
                + tail.format(n=n)),
                {"numbers": [round(val)]}, meta)

    def compare(self, f: dict):
        d, k = f["dest"], f["kind"]
        direc = "in" if k == "OW_in" else "out"
        c = city(d, self.rng)
        kq = self.pick(KIND_Q[k])
        q = self.pick([f"{c} {kq}, 인천이랑 청주 중 어디가 더 싸?",
                       f"{c} 가는데 청주 출발이 인천보다 싸? {kq} 기준으로" if direc == "out"
                       else f"{c}에서 돌아올 때 청주행이랑 인천행 중 어디가 싸? {kq} 기준",
                       f"{kq} {c} 노선 인천 출발 vs 청주 출발 가격 비교해줘" if direc == "out"
                       else f"{kq} {c} 노선 인천 도착 vs 청주 도착 가격 비교해줘"])
        other = "청주" if f["cheaper"] == "인천" else "인천"
        self.add("출발지비교", q, f"compare:{d}:{k}", lambda n: (
            f"두 공항 모두 가격이 있는 출발일 {f['n']}일 기준으로 {AIRPORT_KO.get(d, d)} {f['kind_ko']} 직항 평균은 "
            f"인천 {won(f['icn_mean'])}, 청주 {won(f['cjj_mean'])}입니다 [자료 {n}]. "
            f"평균적으로 {f['cheaper']}이 {other}보다 {won(f['diff'])} 더 쌉니다 [자료 {n}]. "
            "다만 날짜마다 차이가 달라서, 실제 일정의 가격을 함께 확인하는 것이 좋습니다."),
            {"choice": f["cheaper"], "numbers": [round(f["diff"])]}, {"origin": "ICN,CJJ", "dest": d, "kind": k})

    def triplen(self, f: dict):
        o, d = f["origin"], f["dest"]
        gold, meta = f"triplen:{o}-{d}", {"origin": o, "dest": d, "kind": "RT"}
        rt = route_text(o, d, "out", self.rng)
        if f["ow_cmp"]:
            days = self.rng.choice(list(f["ow_cmp"]))
            dn, delta = int(days), f["ow_cmp"][days]
            q = self.pick([f"{rt} {dn - 1}박{dn}일이면 왕복으로 사는 게 편도 2장보다 싸?",
                           f"{rt} {dn - 1}박{dn}일 여행, 왕복이랑 편도 두 장 중 뭐가 나아?",
                           f"{rt} 왕복 {dn - 1}박{dn}일 끊는 게 편도 따로 사는 것보다 저렴해?"])
            verdict = "네, 왕복이 편도 2장보다" if delta < 0 else "아니요, 편도 2장이 왕복보다"
            self.add("왕복vs편도", q, gold, lambda n: (
                f"{verdict} 평균 {won(abs(delta))} 쌉니다 [자료 {n}]. 같은 출발일·귀국일의 왕복 최저가와 "
                "가는 편+오는 편 편도 최저가 합계를 비교한 평균이라, 일정에 따라 결과가 다를 수 있습니다."),
                {"yesno": "예" if delta < 0 else "아니오", "numbers": [round(abs(delta))]}, meta)
        if f["per"]:
            per = {int(k): v for k, v in f["per"].items()}
            best = min(per, key=per.get)
            q = self.pick([f"{rt} 왕복은 며칠 일정이 제일 싸?",
                           f"{rt} 왕복 여행 기간별로 가격이 어떻게 달라?",
                           f"{rt} 2박3일부터 6박7일 중 왕복 평균이 가장 낮은 건?"])
            lo, hi = min(per), max(per)
            self.add("여행기간", q, gold, lambda n: (
                f"{f_route(o, d, 'out')} 왕복 직항 평균은 {best - 1}박{best}일이 {won(per[best])}으로 가장 낮습니다 [자료 {n}]. "
                f"{lo - 1}박{lo}일은 {won(per[lo])}, {hi - 1}박{hi}일은 {won(per[hi])}입니다 [자료 {n}]."),
                {"numbers": [round(per[best])]}, meta)

    def lead(self, f: dict):
        o, d, k = f["origin"], f["dest"], f["kind"]
        direc = "in" if k == "OW_in" else "out"
        q = self.pick([f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} 몇 주 전에 예매하는 게 제일 싸?",
                       f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} 미리 사면 더 싸?",
                       f"{route_text(o, d, direc, self.rng)} {self.pick(KIND_Q[k])} 언제 예매해야 저렴해? 몇 달 전?"])
        caveat = f["n_obs"] < 14
        b = sorted(f["buckets"], key=lambda x: x[2])[0]
        self.add("예매시점", q, f"lead:{o}-{d}:{k}", lambda n: (
            (f"아직 수집 {f['n_obs']}일차라 같은 항공편의 가격이 출발 전에 어떻게 변하는지는 판단할 수 없습니다 [자료 {n}]. "
             f"지금 자료에서는 출발 {b[0]}~{b[1]}일 전 구간 평균이 {won(b[2])}으로 가장 낮지만, "
             f"서로 다른 출발일을 섞은 값이라 계절 효과가 섞여 있습니다 [자료 {n}]. 2주 이상 수집한 뒤 다시 확인해 주세요.")
            if caveat else
            f"출발 {b[0]}~{b[1]}일 전 구간의 평균이 {won(b[2])}으로 가장 낮았습니다 [자료 {n}]."),
            {"caveat": caveat}, {"origin": o, "dest": d, "kind": k})

    def routes(self, origin: str):
        doc = self.docs[f"routes:{origin}"]
        names = re.search(r"노선 \d+개: (.+?)\. 이 목록", doc["text"]).group(1)
        cnt = re.search(r"노선 (\d+)개", doc["text"]).group(1)
        oc = ORIGIN_KO[origin]
        for q in [f"{oc}에서 일본 가는 직항 어디어디 있어?", f"{oc}공항 출발 일본 직항 노선 알려줘"]:
            self.add("노선목록", q, f"routes:{origin}", lambda n: (
                f"{oc}({origin}) 출발 일본 직항 노선은 {cnt}개입니다: {names} [자료 {n}]."),
                {"numbers": []}, {"origin": origin, "dest": "", "kind": ""})

    def refuse(self):
        have = {(d.get("origin"), d.get("dest")) for d in self.docs.values()}
        for o in ORIGIN_KO:
            listed = re.search(r"노선 \d+개: (.+?)\. 이 목록", self.docs[f"routes:{o}"]["text"]).group(1)
            for d in sorted(AIRPORT_KO):
                if (o, d) in have:
                    continue
                c = AIRPORT_KO[d]
                q = self.pick([f"{ORIGIN_KO[o]}→{c} 직항 편도 얼마야?", f"{ORIGIN_KO[o]}에서 {c} 가는 직항 있어? 가격은?",
                               f"{ORIGIN_KO[o]} 출발 {c} 왕복 3박4일 최저가 알려줘"])
                self.add("답없음", q, f"routes:{o}", lambda n, o=o, c=c, listed=listed: (
                    f"제공된 자료로는 답할 수 없습니다. {ORIGIN_KO[o]} 출발 일본 직항 노선 목록에 {c}가 없어 "
                    f"직항이 없거나 수집하지 않은 노선입니다 [자료 {n}]. 수집된 {ORIGIN_KO[o]} 출발 노선은 {listed}입니다 [자료 {n}]."),
                    {"refuse": True}, {"origin": o, "dest": d, "kind": ""})
        # 자료 밖 질문 (가격 데이터가 없는 항목)
        for q in ["인천→오사카 간사이 편도 수하물 포함 가격은 얼마야?", "청주→도쿄 나리타 비즈니스석 가격 알려줘",
                  "인천→후쿠오카 편도 어른 2명 아이 1명이면 총 얼마야?"]:
            o = "ICN" if q.startswith("인천") else "CJJ"
            d = next(k for k, v in AIRPORT_KO.items() if v in q)
            k = "OW_out" if "편도" in q else "OW_out"
            self.add("답없음", q, f"overview:{o}-{d}:{k}", lambda n: (
                "제공된 자료로는 답할 수 없습니다. 자료는 성인 1명 일반석 직항 최저가만 담고 있어 "
                f"질문하신 조건의 가격은 알 수 없습니다 [자료 {n}]."),
                {"refuse": True}, {"origin": o, "dest": d, "kind": k})


DOC_DATE = ""


def f_route(o: str, d: str, direc: str) -> str:
    return f"{ORIGIN_KO[o]}→{AIRPORT_KO.get(d, d)}" if direc == "out" else f"{AIRPORT_KO.get(d, d)}→{ORIGIN_KO[o]}"


def split_of(dest: str, test: set, val: set) -> str:
    return "test" if dest in test else "val" if dest in val else "train"


def main():
    global DOC_DATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lead-sample", type=int, default=80, help="예매시점 질문 수 (답 형식이 비슷해 일부만)")
    a = ap.parse_args()
    b = Builder(a.seed)
    DOC_DATE = next(m.group(1) for d in b.docs.values()
                    if (m := re.search(r"수집일 (\d{4}-\d\d-\d\d)", d["text"])))
    F = b.facts
    for f in F:
        if f["type"] == "overview" and f["months"]:
            b.overview(f)
        elif f["type"] == "windows":
            b.windows(f)
        elif f["type"] == "compare":
            b.compare(f)
        elif f["type"] == "triplen":
            b.triplen(f)
    for f in b.rng.sample([f for f in F if f["type"] == "lead"], a.lead_sample):
        b.lead(f)
    for o in ORIGIN_KO:
        b.routes(o)
    b.refuse()

    # 일본 쪽 공항 기준 분할 (test 약 15%, val 약 10%)
    dests = sorted({it["dest"] for it in b.items if it["dest"]})
    r = random.Random(a.seed + 1)
    r.shuffle(dests)
    nt, nv = max(1, round(len(dests) * 0.15)), max(1, round(len(dests) * 0.10))
    test, val = set(dests[:nt]), set(dests[nt:nt + nv])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    files = {s: open(OUT_DIR / f"{s}.jsonl", "w") for s in ("train", "val", "test")}
    for i, it in enumerate(b.items):
        s = split_of(it["dest"], test, val) if it["dest"] else "train"
        it = {"qid": f"{s}-{i:05d}", "split": s, **it}
        files[s].write(json.dumps(it, ensure_ascii=False) + "\n")
        counts[(s, it["type"])] += 1
    for fo in files.values():
        fo.close()
    stats = {
        "data_observed": DOC_DATE, "seed": a.seed, "n": len(b.items),
        "split_dests": {"test": sorted(test), "val": sorted(val)},
        "by_split": {s: sum(v for (ss, _), v in counts.items() if ss == s) for s in ("train", "val", "test")},
        "by_type": dict(Counter(it["type"] for it in b.items)),
        "retrieval_hit_rate": round(sum(it["retrieval_hit"] for it in b.items) / len(b.items), 3),
        "retrieval_hit_by_type": {t: round(sum(i["retrieval_hit"] for i in b.items if i["type"] == t)
                                           / max(1, sum(1 for i in b.items if i["type"] == t)), 3)
                                  for t in sorted({i["type"] for i in b.items})},
        "rejected_unsupported_numbers": dict(b.rejected),
    }
    json.dump(stats, open(OUT_DIR / "stats.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
