#!/bin/sh
# 4 つの合成フェーズと採点を順に（それぞれ GPU ロックを取って、終わったら放す）。
#   sh eval/run_all.sh  （work/rust_engine から）
cd "$(dirname "$0")/.." || exit 1
PY=../../.local/venv/Scripts/python.exe
HAAS=../haas_asr/.venv/Scripts/python.exe
lock() { "$PY" -I tools/gpu_lock.py run --who eval --minutes 60 -- "$@"; }
for phase in "python main" "rust main" "python look" "rust look"; do
  set -- $phase
  echo "=== phase $1 $2 $(date +%H:%M:%S)"
  lock "$PY" -I -X utf8 eval/phase.py --engine "$1" --mode "$2" || echo "phase $1 $2 failed: $?"
done
echo "=== judge $(date +%H:%M:%S)"
lock "$HAAS" -I -X utf8 eval/judge.py || echo "judge failed: $?"
echo "=== done $(date +%H:%M:%S)"
