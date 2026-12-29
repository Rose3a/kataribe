#!/usr/bin/env bash
# kataribe の tts_cli.py の入口（Windows の bat/tts_cli.bat に相当）。引数はそのまま渡す。
#   ./tts_cli.sh --list-speakers
#   ./tts_cli.sh --speaker tsukuyomi --text-file lines.txt
set -eu
BOX="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$BOX/.local/venv/bin/python"
[ -x "$PY" ] || { echo "環境がまだありません。先に ./setup.sh を実行してください" >&2; exit 2; }
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export IRODORI_RUNTIME_DIR="$BOX/runtime" IRODORI_TRT_LAB_DIR="$BOX/runtime/trt-lab"
export IRODORI_CHECKPOINT="${IRODORI_CHECKPOINT:-$BOX/models/model.safetensors}"
export IRODORI_HF_HOME="$BOX/.cache/huggingface" IRODORI_EMBED_DIR="$BOX/speakers" IRODORI_OUT_DIR="$BOX/outputs"
[ $# -gt 0 ] || set -- --help
exec "$PY" "$BOX/irodori-tts/wrapper/tts_cli.py" "$@"
