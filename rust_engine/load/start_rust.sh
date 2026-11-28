#!/bin/bash
# start_rust.sh TAG : kataribe-rs serve on 50133 under tools/measure.py (RAM/VRAM timeline), own settings + dictionary.
# Blocks until the server exits (run it in the background; stop it with stop_server.sh 50133).
cd "$(dirname "$0")/.." || exit 1
export KATARIBE_SETTINGS="$(cygpath -w "$PWD/load/rust-settings.json")"
export KATARIBE_USER_DICT="$(cygpath -w "$PWD/load/user_dictionary.json")"
export KATARIBE_PRELOAD=${PRELOAD:-1}
[ "$KATARIBE_PRELOAD" = "0" ] && unset KATARIBE_PRELOAD
${PY:-../../.local/venv/Scripts/python.exe} -I tools/measure.py "load/logs/$1_measure.json" -- ${EXE:-./target_bench/release/kataribe-rs.exe} serve plans 50133 > "load/logs/$1_server.log" 2>&1
echo "server exited"
