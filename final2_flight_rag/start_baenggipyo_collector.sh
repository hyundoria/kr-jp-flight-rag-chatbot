#!/usr/bin/env bash
# baenggipyo 기반 네이버 항공권 + 스카이스캐너 통합 수집 데몬 시작 (cnucomai 서버용).
# 기본값: 일본 직항 42개 전 노선(주요 13 + 지방 소도시 29) 1년 달력 + 지난 60일 이력 + 실시간 편도/2~8박 왕복 수집
#   bash final2_flight_rag/start_baenggipyo_collector.sh        # 매일 04:00 KST 정기 수집
#   bash final2_flight_rag/start_baenggipyo_collector.sh --now  # 시작 직후 즉시 1회 수집 후 매일 04:00 KST 수집
set -euo pipefail
cd "$(dirname "$0")/.."

export PATH="$HOME/.local/bin:$PATH"
export BAENGGIPYO_PLAIN=1

BAENGGIPYO_PY="${BAENGGIPYO_PY:-$HOME/.local/share/uv/tools/baenggipyo/bin/python}"
if [ ! -x "$BAENGGIPYO_PY" ]; then
  echo "baenggipyo 가 설치되어 있지 않습니다. 먼저 uv tool install git+https://github.com/Rukkakka/baenggipyo 및 baenggipyo install-browser 를 실행하세요." >&2
  exit 1
fi

if pgrep -f "[f]inal2_flight_rag.baenggipyo_collect --daemon" >/dev/null; then
  echo "이미 실행 중:"
  pgrep -af "[f]inal2_flight_rag.baenggipyo_collect --daemon"
  exit 0
fi

mkdir -p data/baenggipyo/logs
nohup setsid "$BAENGGIPYO_PY" -m final2_flight_rag.baenggipyo_collect \
  --daemon --at 04:00 \
  --all-search-routes \
  --adults 1,2,3,4 \
  --search-dedup-days 3 \
  --daily-sky-search-cap 3200 \
  --run-sky-search-cap 1600 \
  --max-sky-blocks 6 \
  --sky-search-interval 8.0 \
  --post-cmd "bash final2_flight_rag/rebuild_baenggipyo_docs.sh" \
  "$@" \
  >> data/baenggipyo/logs/daemon.out 2>&1 < /dev/null &

sleep 2
pgrep -af "[f]inal2_flight_rag.baenggipyo_collect --daemon"
echo "로그: $(pwd)/data/baenggipyo/logs/collector.log"
