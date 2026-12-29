#!/usr/bin/env bash
# ブラウザ版のエディタとエンジンを起動する（Windows の open_browser.bat に相当）。止めるときは Ctrl+C。
set -eu
BOX="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$BOX/.local/venv/bin/python"
[ -x "$PY" ] || { echo "環境がまだありません。先に ./setup.sh を実行してください" >&2; exit 1; }
export PYTHONUTF8=1 IRODORI_DEBUG=1
exec "$PY" -u "$BOX/tools/browser_session.py" --launcher "$BOX/open_browser.sh" --debug "$@"
