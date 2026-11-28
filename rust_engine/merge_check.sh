#!/usr/bin/env bash
# Checks for the merged sources (target_merged): bit identity with the optimisation build, CPU/DirectML smoke test.
# Run under the GPU lock from work/rust_engine:  python -I tools/gpu_lock.py run --who merge --minutes 40 -- bash merge_check.sh
cd "$(dirname "$0")" || exit 1
PY=${PY:-../../.local/venv/Scripts/python.exe}
E=./target_merged/release/kataribe-rs.exe
F=../rust_engine_opt/bench/final.exe
O=merge_check
mkdir -p $O
echo "== replay (merged)"; KATARIBE_OUT_DIR=$O/replay $E replay capture 6 | grep -E "^line|identical|differ|audio:"
for cap in capture cap_full cap_caption cap_ref cap_voice capture_chain cap_look; do
  for x in opt merged; do
    X=$F; [ $x = merged ] && X=$E
    mkdir -p $O/${x}_$cap
    KATARIBE_OUT_DIR=$O/${x}_$cap $X synth $cap plans 3 > $O/${x}_$cap.log 2>&1
  done
  echo "== $cap"; grep -E "^line|length check" $O/merged_$cap.log | head -12; $PY -I tools/compare_raw.py $O/opt_$cap $O/merged_$cap | tail -1
done
echo "== ORT backends (capture, 1 run each)"
for b in dml cpu; do
  M=../rust_engine_ort/onnx_$b
  mkdir -p $O/ort_$b
  KATARIBE_OUT_DIR=$O/ort_$b $E synth capture $M 1 --backend $b > $O/ort_$b.log 2>&1; echo "exit $?"
  grep -E "^line|time" $O/ort_$b.log | head -8
done
