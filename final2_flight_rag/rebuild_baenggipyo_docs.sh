#!/usr/bin/env bash
# baenggipyo DB → 통합 RAG 문서 → FAISS 인덱스 재생성 (수집 데몬 --post-cmd 연동용)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-llm/bin/python}
cp data/baenggipyo/baenggipyo.db data/baenggipyo/baenggipyo_snapshot.db
$PY -m final2_flight_rag.baenggipyo_docs --db data/baenggipyo/baenggipyo_snapshot.db --out outputs/final2_baenggipyo
HF_HUB_OFFLINE=1 $PY -m final2_flight_rag.baenggipyo_rag build --docs outputs/final2_baenggipyo
