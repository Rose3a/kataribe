#!/usr/bin/env bash
# ブラウザ版のエンジン（Windows の bat/serve_editor_engine.bat に相当。Linux は Python 版だけ）。
set -eu
BOX="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
mkdir -p "$BOX/logs"
exec "$BOX/.local/venv/bin/python" -u "$BOX/irodori-tts/wrapper/editor_engine.py" \
  --host 127.0.0.1 --port "${1:-50125}" >>"$BOX/logs/browser-engine.log" 2>&1
