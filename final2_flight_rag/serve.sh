#!/usr/bin/env bash
# RAG API(8000) + Streamlit(8501) 을 백그라운드로 띄운다 (cnucomai). 컨테이너가 재시작되면 다시 실행.
#   GPUS=1,2 FINAL2_LLM=Qwen/Qwen3.5-9B bash final2_flight_rag/serve.sh
#   bash final2_flight_rag/serve.sh stop
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/logs
if [ "${1:-}" = stop ]; then pkill -f "uvicorn final2_flight_rag.api" || true; pkill -f "streamlit run final2_flight_rag/app.py" || true; exit 0; fi
export FINAL2_LLM=${FINAL2_LLM:-Qwen/Qwen3.5-9B} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
pgrep -f "uvicorn final2_flight_rag.api" >/dev/null || \
  CUDA_VISIBLE_DEVICES=${GPUS:-1,2} nohup setsid .venv-llm/bin/uvicorn final2_flight_rag.api:app --host 127.0.0.1 --port 8000 \
    > data/logs/api.log 2>&1 < /dev/null &
pgrep -f "streamlit run final2_flight_rag/app.py" >/dev/null || \
  FINAL2_API=http://127.0.0.1:8000 nohup setsid .venv-llm/bin/streamlit run final2_flight_rag/app.py --server.port 8501 \
    --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false > data/logs/streamlit.log 2>&1 < /dev/null &
for i in $(seq 1 120); do curl -s 127.0.0.1:8000/health >/dev/null && break; sleep 5; done
curl -s 127.0.0.1:8000/health; echo
echo "접속: 내 컴퓨터에서  ssh -N -L 8501:127.0.0.1:8501 cnucomai  실행 후 브라우저로 http://localhost:8501"
