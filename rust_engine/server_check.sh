#!/usr/bin/env bash
# Server checks for the merged build on 50133 (load/ settings + dictionary copies): robustness cases, validation,
# API answers vs the recorded Python ones, streaming, idle VRAM. Run under the GPU lock from work/rust_engine:
#   python -I tools/gpu_lock.py run --who merge --minutes 60 -- bash server_check.sh
cd "$(dirname "$0")" || exit 1
PY=${PY:-../../.local/venv/Scripts/python.exe}
O=merge_check
mkdir -p $O
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader; }
echo "VRAM before start: $(vram)"
EXE=./target_merged/release/kataribe-rs.exe PRELOAD=1 bash load/start_rust.sh merged > $O/server_wrapper.log 2>&1 &
for i in $(seq 1 60); do
  curl -s -m 2 http://127.0.0.1:50133/version > /dev/null && break
  sleep 1
done
echo "server up after ${i}s: $(curl -s -m 2 http://127.0.0.1:50133/version)  VRAM $(vram)"
echo "== validation"; $PY -I -X utf8 load/validation_merged.py $O/validation.json
echo "== robustness"; $PY -I -X utf8 load/robust.py --port 50133 --out load/rs/robust_merged.json > $O/robust.log 2>&1
$PY -I - <<'PYEOF'
import json
r = json.load(open("load/rs/robust_merged.json", encoding="utf-8"))
bad = [x for x in r if x.get("pass") is False or not x.get("health", {}).get("version_ok", True) or x.get("health", {}).get("synth_ok") is False]
print(f"robust: {len(r)} cases, pass {sum(1 for x in r if x.get('pass'))}, fail {sum(1 for x in r if x.get('pass') is False)}, fatal/none {sum(1 for x in r if x.get('pass') is None)}")
for x in r:
    if x.get("pass") is not True or x in bad:
        print(" ", x.get("name"), "| expect", x.get("expect"), "| status", x.get("status"), "| ms", x.get("ms"), "| health", json.dumps(x.get("health"))[:120], "|", str(x.get("detail") or x.get("exception") or "")[:140])
PYEOF
echo "server alive after robust: $(curl -s -m 5 http://127.0.0.1:50133/version)"
echo "== API vs Python"; rm -rf results/api_merged; $PY -I -X utf8 tools/compare_api.py http://127.0.0.1:50133 results/api_merged --synth 2 > $O/api_record.log 2>&1
$PY -I -X utf8 tools/compare_api.py --diff results/api_py results/api_merged
echo "== stream"; $PY -I -X utf8 tools/stream_test.py http://127.0.0.1:50133 $O/stream
echo "== idle VRAM"; echo "right after the last request: $(vram)"; sleep 10; echo "10 s later (idle release at 5 s): $(vram)"
bash load/stop_server.sh 50133
sleep 2; echo "after stop: $(vram)"
