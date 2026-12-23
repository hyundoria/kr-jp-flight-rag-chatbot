#!/usr/bin/env bash
# 로컬 맥 네이버 DB -> cnucomai 업로드 + 스카이스캐너 DB와 주요 5개 도시 병합 + 시연용 RAG 문서/FAISS 인덱스 갱신
# 사용법: bash final2_flight_rag/sync_demo_5cities.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MAC_DB="data/baenggipyo_mac_naver/baenggipyo.db"
TMP_SNAP="/tmp/mac_naver_snap.db"
REMOTE_DIR="/root/spiderfish/outputs/demo_5cities"

echo "=== [1/3] 맥 네이버 DB 안전 스냅샷 생성 및 cnucomai 업로드 ==="
python3 - "$MAC_DB" "$TMP_SNAP" << 'EOF'
import sqlite3, sys
src = sqlite3.connect(sys.argv[1], timeout=30)
dst = sqlite3.connect(sys.argv[2])
src.backup(dst)
dst.close()
src.close()
EOF

ssh cnucomai "mkdir -p $REMOTE_DIR"
scp "$TMP_SNAP" "cnucomai:$REMOTE_DIR/mac_naver.db"
scp final2_flight_rag/build_demo_5cities_db.py "cnucomai:/root/spiderfish/final2_flight_rag/build_demo_5cities_db.py"
rm -f "$TMP_SNAP"

echo "=== [2/3] cnucomai: 5개 주요 도시 네이버+스카이스캐너 DB 병합 ==="
ssh cnucomai "cd /root/spiderfish && .venv-llm/bin/python -m final2_flight_rag.build_demo_5cities_db --since 2026-12-21"

echo "=== [3/3] cnucomai: outputs/demo_5cities RAG 문서 및 FAISS 인덱스 생성 ==="
ssh cnucomai "cd /root/spiderfish && HF_HUB_OFFLINE=1 .venv-llm/bin/python -m final2_flight_rag.baenggipyo_docs --db outputs/demo_5cities/demo_5cities.db --out outputs/demo_5cities && HF_HUB_OFFLINE=1 .venv-llm/bin/python -m final2_flight_rag.baenggipyo_rag build --docs outputs/demo_5cities && ls -lh outputs/demo_5cities/"
