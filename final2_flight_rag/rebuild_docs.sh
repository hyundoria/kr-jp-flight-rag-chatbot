#!/usr/bin/env bash
# 수집 DB → 통계 문서 → FAISS 인덱스 재생성. API 는 인덱스 파일이 바뀌면 다음 질문 때 자동으로 다시 읽는다.
# 수집 데몬이 매일 수집을 끝낸 뒤 이 스크립트를 부른다 (naver_collect --post-cmd).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-llm/bin/python}
cp data/naver/naver.db data/naver/naver_docs_snapshot.db   # 수집 중인 DB 를 직접 읽지 않도록 복사본 사용
$PY -m final2_flight_rag.naver_docs --db data/naver/naver_docs_snapshot.db --out outputs/final2_naver 2>/dev/null
$PY -m final2_flight_rag.naver_rag build 2>/dev/null | grep 인덱스
