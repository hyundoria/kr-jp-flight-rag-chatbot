#!/usr/bin/env bash
# 네이버 항공권 수집 데몬 시작 (cnucomai 서버용). 컨테이너가 재시작되면 다시 실행해야 한다.
#   bash final2_flight_rag/start_naver_collector.sh        # 매일 09:00 KST 수집
#   bash final2_flight_rag/start_naver_collector.sh --now  # 시작하자마자 한 번 수집 후 매일 09:00
set -euo pipefail
cd "$(dirname "$0")/.."
if pgrep -f "final2_flight_rag.naver_collect --daemon" >/dev/null; then
  echo "이미 실행 중:"; pgrep -af "final2_flight_rag.naver_collect --daemon"; exit 0
fi
[ -x .venv-collector/bin/python ] || { python3 -m venv .venv-collector && .venv-collector/bin/pip install -q requests; }
mkdir -p data/naver/logs
nohup setsid .venv-collector/bin/python -m final2_flight_rag.naver_collect --daemon --at 09:00 \
  --post-cmd "bash final2_flight_rag/rebuild_docs.sh" "$@" \
  >> data/naver/logs/daemon.out 2>&1 < /dev/null &
sleep 2; pgrep -af "final2_flight_rag.naver_collect --daemon" && echo "로그: $(pwd)/data/naver/logs/collector.log"
