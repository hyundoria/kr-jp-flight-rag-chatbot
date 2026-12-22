#!/usr/bin/env bash
# baenggipyo 통합 RAG API(8000) + Streamlit 챗봇(8501) 실행 스크립트 (cnucomai).
# 배포 직전 로컬 테스트 또는 외부 포트(8501) 배포 시 한 줄로 실행한다.
#   GPUS=4 bash final2_flight_rag/serve_baenggipyo.sh          # 내부 127.0.0.1 바인딩 (SSH 터널링용)
#   HOST=0.0.0.0 GPUS=4 bash final2_flight_rag/serve_baenggipyo.sh  # 외부 포트 직접 배포용 (튜토리얼 p.48)
#   bash final2_flight_rag/serve_baenggipyo.sh stop            # 서버 중지
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/baenggipyo/logs

if [ "${1:-}" = "stop" ]; then
  pkill -f "[u]vicorn final2_flight_rag.baenggipyo_api" || true
  pkill -f "[s]treamlit run final2_flight_rag/baenggipyo_app.py" || true
  pkill -f "[f]inal2_flight_rag.live_flight_worker" || true
  echo "baenggipyo API / Streamlit / Live Worker 중지 완료"
  exit 0
fi

export FINAL2_DB=${FINAL2_DB:-outputs/demo_5cities/demo_5cities.db}
export FINAL2_DOCS=${FINAL2_DOCS:-outputs/demo_5cities}
export FINAL2_LLM=${FINAL2_LLM:-Qwen/Qwen3.5-0.8B}
export FINAL2_ADAPTER=${FINAL2_ADAPTER:-outputs/final2_baenggipyo/q35_0p8b_v3_resplit/lora}
export BAENGGIPYO_WORKER_URL=${BAENGGIPYO_WORKER_URL:-http://127.0.0.1:8765}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

HOST=${HOST:-127.0.0.1}
API_PORT=${API_PORT:-8000}
UI_PORT=${UI_PORT:-8501}

pgrep -f "[f]inal2_flight_rag.live_flight_worker" >/dev/null || \
  nohup setsid /root/.local/share/uv/tools/baenggipyo/bin/python -m final2_flight_rag.live_flight_worker \
    --port 8765 --warmup \
    > data/baenggipyo/logs/live_worker.log 2>&1 < /dev/null &

pgrep -f "[u]vicorn final2_flight_rag.baenggipyo_api" >/dev/null || \
  CUDA_VISIBLE_DEVICES=${GPUS:-4} nohup setsid .venv-llm/bin/uvicorn final2_flight_rag.baenggipyo_api:app \
    --host 127.0.0.1 --port "$API_PORT" \
    > data/baenggipyo/logs/api.log 2>&1 < /dev/null &

pgrep -f "[s]treamlit run final2_flight_rag/baenggipyo_app.py" >/dev/null || \
  FINAL2_API="http://127.0.0.1:${API_PORT}" nohup setsid .venv-llm/bin/streamlit run final2_flight_rag/baenggipyo_app.py \
    --server.port "$UI_PORT" --server.address "$HOST" --server.headless true --browser.gatherUsageStats false \
    > data/baenggipyo/logs/streamlit.log 2>&1 < /dev/null &

for i in $(seq 1 90); do
  curl -s "http://127.0.0.1:${API_PORT}/health" >/dev/null && break
  sleep 2
done
curl -s "http://127.0.0.1:${API_PORT}/health"; echo
echo "UI 접속: ssh -N -L ${UI_PORT}:127.0.0.1:${UI_PORT} cnucomai 실행 후 http://localhost:${UI_PORT}"
