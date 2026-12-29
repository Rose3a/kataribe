#!/usr/bin/env bash
# ブラウザ版の画面（Windows の bat/serve_browser.bat に相当）。
set -eu
BOX="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NODE="$BOX/.local/node/24.11.1/bin/node"
[ -x "$NODE" ] || NODE="$(command -v node)" || { echo "Node.js がありません。./setup.sh を実行してください" >&2; exit 1; }
mkdir -p "$BOX/logs"
cd "$BOX/voicevox-editor"
[ -f .env ] || cp .env.example .env
grep -q '^VITE_APP_NAME=' .env || echo 'VITE_APP_NAME=voicevox-irodori' >>.env
# vite.config.ts は、pnpm から起動したときに入る名前と版を読む。直接起動するのでここで渡す。
npm_package_version="$("$NODE" -p "require('./package.json').version")"
export npm_package_version npm_package_name=voicevox-irodori VITE_TARGET=browser
# vite.config.ts は electron の場所だけを読む。未導入だと本体（約 100MB）を取りに行くので、場所を渡して止める（ブラウザ版では使わない）。
export ELECTRON_OVERRIDE_DIST_PATH="${ELECTRON_OVERRIDE_DIST_PATH:-/usr/bin}"
exec "$NODE" node_modules/vite/bin/vite.js --host 127.0.0.1 --port "${KATARIBE_UI_PORT:-5173}" --strictPort \
  >"$BOX/logs/browser-ui.log" 2>&1
