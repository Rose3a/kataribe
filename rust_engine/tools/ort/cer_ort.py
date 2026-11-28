"""Reading accuracy (Haas-ASR with the TRT encoder + jacer) of several synthesis runs of the same lines.
Run with the haas_asr .venv (GPU: take the GPU lock around it):

    ..\\haas_asr\\.venv\\Scripts\\python.exe tools\\cer_ort.py OUT_DIR LINES_JSON name=DIR/PATTERN ...

PATTERN contains {} for the line index, e.g. python=../rust_engine/cer_capture/line{}.wav cpu=runs/cer_cpu/line{}.rs.wav
Writes OUT_DIR/cer.json and OUT_DIR/asr.csv.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
HAAS = HERE.parent / "haas_asr"
out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
lines = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
conds = dict(a.split("=", 1) for a in sys.argv[3:])

sys.path.insert(0, str(HAAS))
import kda_torch  # noqa: E402

kda_torch.install()
import haas_asr  # noqa: E402
import trt_encoder  # noqa: E402
import jacer  # noqa: E402

model = haas_asr.load_model("third-intelligence/Haas-ja-v1.0")
trt_encoder.install(model)
hyps = {}
for cond, pattern in conds.items():
    paths = [Path(pattern.format(i)) for i in range(len(lines))]
    out = []
    for i in range(0, len(paths), 16):
        audio = [haas_asr.load_audio(str(p)) for p in paths[i:i + 16]]
        out += [h.text.strip() for h in model.transcribe(audio, verbose=False)]
    hyps[cond] = out
    print(cond, "done", flush=True)

result = {}
for cond, hyp in hyps.items():
    result[cond] = {k: round(v * 100, 3) for k, v in jacer.cer(lines, hyp, jacer.METRICS).items()}
    per = [jacer.cer([a], [b], ["cer_kana"])["cer_kana"] or 0.0 for a, b in zip(lines, hyp)]
    result[cond]["lines_with_kana_errors"] = sum(1 for x in per if x > 0)
print(json.dumps(result, ensure_ascii=False, indent=1))
with open(out_dir / "asr.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["i", "text", *conds])
    for i, text in enumerate(lines):
        w.writerow([i, text, *(hyps[c][i] for c in conds)])
(out_dir / "cer.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
