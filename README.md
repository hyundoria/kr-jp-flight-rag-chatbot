# 인천·청주 ↔ 일본 항공권 가격 RAG 챗봇 (`kr-jp-flight-rag-chatbot`)

인천(`ICN`)·청주(`CJJ`) ↔ 일본 직항 **42개 노선**의 항공권 가격(네이버 항공권 · 스카이스캐너)을 매일 수집해, **시계열 통계 RAG + 파라미터화 SQL 도구 · 안전 AST 계산기 + 상주 실시간 `baenggipyo` Tool Call + 멀티턴 대화 + `Qwen3.5-2B LoRA v3`**로 정확한 근거(`[자료 n]`)와 함께 답변하는 한국어 항공권 가격 분석 챗봇입니다.

---

## 주요 성과 요약

### 1. 공항 완전 분리 248문항 평가 (`v3_sft_resplit`, 미학습 공항 5곳 `KIJ·KIX·MYJ·SHI·TKS`)
| 모델 | 정답률 (자동) | **실질 정답률** | 향상폭 | 근거 인용률 | **실질 환각률** | ROUGE-L | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-0.8B` (Base) | 30.6% | 30.6% | — | 73.4% | 8.5% | 0.268 | ~2.1 GB |
| **`Qwen/Qwen3.5-0.8B + LoRA v3`** | **96.4%** | **96.8%** | **`+65.8%p`** | **100.0%** | **0.0%** | **0.983** | **~2.4 GB** |
| `Qwen/Qwen3.5-2B` (Base) | 37.5% | 37.5% | — | 88.3% | 6.0% | 0.378 | ~4.3 GB |
| **`Qwen/Qwen3.5-2B + LoRA v3`** | **97.6%** | **98.0%** | **`+60.1%p`** | **100.0%** | **0.0%** | **0.993** | **4.73 GB** |

- 16개 질문 유형 중 **14개 유형 100.0% 만점** (요일 · 월최저가 · 최저출발일 · 주평균 · 출발지비교 · 왕복vs편도 · 여행기간 · 60일추이 · 답없음 · 특정날짜 · 계산기 · 인원비교 · 월간비교 · 플랫폼비교*)
- **실전 End-to-End 30문항 평가** (`FAISS 3,878청크 + SQL 도구 + Qwen3.5-2B LoRA v3`): **검색 적중률 100.0%**, **E2E 통과율 96.7%**, **근거 인용 100.0%**, **환각 0.0%**, **사후 산술 경고 0.0%**

---

## 시스템 아키텍처

```mermaid
flowchart LR
    U["사용자 질문 (멀티턴)"] --> M["질문 해석 · 멀티턴 맥락 계승\n(노선·날짜·기간·인원·시간대)"]
    M --> R1["FAISS 검색 (e5-small)\n3,878개 문맥 보존형 계층 청크"]
    M --> R2["읽기 전용 SQL 도구 +\n안전 AST 계산기"]
    M --> R3["상주 baenggipyo 워커\n실시간 40편 조회 + 15분 캐시"]
    R1 --> G["Qwen/Qwen3.5-2B + LoRA v3\n[자료 n] 출처 인용 답변"]
    R2 --> G
    R3 --> G
    G --> V["미근거 금액 · 사후 산술 검증"]
```

### 핵심 구성 요소
1. **데이터 수집기 (`final2_flight_rag/baenggipyo_collect.py`)**
   - `Rukkakka/baenggipyo` 기반 인천·청주 ↔ 일본 42개 직항 노선(편도 2종 + 왕복 2박3일~8박9일 7종) 1년 가격 달력, 지난 60일 가격 변동 이력, 성인 1~4인 실시간 항공편·시각·판매처 수집
2. **문맥 보존형 계층 RAG 문서 (`baenggipyo_docs.py`, `naver_docs.py`)**
   - 4천 자 이상 장문 제거(최대 ~1,690자), 한국어 조사 자동 교정(`josa()`), `요일·월평균·리드타임 최저·최고` 코드 사전 요약 삽입 → 총 3,878개 청크
3. **SQL 조회 도구 · AST 계산기 · 실시간 Tool Call (`flight_tools.py`, `live_flight_tool.py`, `live_flight_worker.py`)**
   - 특정 날짜 견적, 전 노선 예산·소도시 추천, 두 달 평균 비교, 1~4인 분할 예매 비교, 출국·귀국 시간대 필터(`오전/오후/이른 아침/저녁`)
   - 상주 Chromium 워커(`127.0.0.1:8765`, Cold `31.6s` → Warm `19.3s`, 15분 TTL 캐시 `0.055s`) + 분당 5회 호출 제한 + DB 시세 자동 폴백
4. **멀티턴 대화 · FastAPI · Streamlit 3-Tab 챗봇 (`baenggipyo_rag.py`, `baenggipyo_api.py`, `baenggipyo_app.py`)**
   - 연속 질문 시 이전 턴의 출발지·목적지·일정·인원 슬롯 자동 계승

---

## 디렉터리 구조

```text
kr-jp-flight-rag-chatbot/
├── final2_flight_rag/
│   ├── baenggipyo_collect.py     # 네이버·스카이스캐너 통합 수집기 (1~4인, 42개 노선)
│   ├── baenggipyo_docs.py        # 문맥 보존형 계층 RAG 문서 + 코드 사전 요약 생성기
│   ├── baenggipyo_rag.py         # FAISS 검색 + 멀티턴 맥락 계승 + LLM 답변 파이프라인
│   ├── flight_tools.py           # SQL 조회 도구 · AST 계산기 · 시간대 필터 · 실시간 연동
│   ├── live_flight_tool.py       # baenggipyo 실시간 검색 CLI 도구
│   ├── live_flight_worker.py     # 상주(Warm) 브라우저 워커 HTTP 서버 (127.0.0.1:8765)
│   ├── train_lora.py             # Qwen LoRA SFT 학습 · Base vs LoRA 정량/정성 평가
│   ├── build_sft_v3.py           # v3 데이터 정제·증강 빌더
│   ├── add_timeslot_qa.py        # 공항 분리 '시간대조건' QA 생성기
│   ├── eval_e2e_rag.py           # 검색기 포함 30문항 실전 End-to-End 평가
│   ├── baenggipyo_api.py         # FastAPI 서버 (/ask, /ask/stream, /recommend, /quote, /calc)
│   ├── baenggipyo_app.py         # Streamlit 3-Tab 챗봇 UI
│   └── serve_baenggipyo.sh       # 워커 + API + Streamlit 통합 실행 스크립트
├── data/v3_sft_resplit/          # 공항 완전 분리 QA 데이터셋 (train 813 / val 145 / test 258)
├── results/
│   ├── q35_2b_v3_resplit/        # Qwen3.5-2B LoRA v3 학습 로그 및 248문항 평가 요약
│   ├── q35_0p8b_v3_resplit/      # Qwen3.5-0.8B LoRA v3 학습 로그 및 248문항 평가 요약
│   └── e2e_eval/                 # 30문항 실전 End-to-End 평가 결과
├── docs/
│   └── 인천·청주_일본_항공권_가격_RAG_챗봇_발표_v3.pptx
└── requirements.txt
```

---

## 빠른 실행

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. RAG 문서 및 FAISS 인덱스 생성 (수집된 SQLite DB 필요)
python -m final2_flight_rag.baenggipyo_docs --db data/baenggipyo/baenggipyo.db --out outputs/final2_baenggipyo
python -m final2_flight_rag.baenggipyo_rag build --docs outputs/final2_baenggipyo

# 3. Qwen3.5-2B LoRA v3 학습 및 평가
CUDA_VISIBLE_DEVICES=0 python -m final2_flight_rag.train_lora train \
  --docs outputs/final2_baenggipyo/q35_2b_v3_resplit \
  --model Qwen/Qwen3.5-2B --epochs 2 --lr 1.5e-4 --grad-accum 8 --max-len 2400

# 4. 상주 워커 + FastAPI + Streamlit 챗봇 통합 실행
GPUS=0 bash final2_flight_rag/serve_baenggipyo.sh
```

> **주의**: 대용량 SQLite DB(`*.db`), FAISS 바이너리(`*.faiss`), 모델 가중치(`*.safetensors`)는 용량 관리 및 저작권·약관 준수를 위해 저장소에 포함하지 않았습니다.
