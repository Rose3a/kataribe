"""Reading accuracy of the Python and Rust outputs (Haas-ASR with the TRT encoder + jacer).
Run with the haas_asr .venv:

    ..\\haas_asr\\.venv\\Scripts\\python.exe tools\\cer.py cer_capture

Conditions: line{i}.wav (Python TRT path), line{i}.rs2.wav (Rust, same initial noise),
line{i}.rs2.own.wav (Rust, its own noise generator).
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
HAAS = HERE.parent / "haas_asr"
d = Path(sys.argv[1])
if not d.is_absolute():
    d = HERE / d
lines = json.loads((d / "lines.json").read_text(encoding="utf-8"))
conds = {"python": "line{}.wav", "rust": "line{}.rs2.wav", "rust_own_noise": "line{}.rs2.own.wav"}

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
    paths = [d / pattern.format(i) for i in range(len(lines))]
    out = []
    for i in range(0, len(paths), 16):
        audio = [haas_asr.load_audio(str(p)) for p in paths[i:i + 16]]
        out += [h.text.strip() for h in model.transcribe(audio, verbose=False)]
    hyps[cond] = out

result = {}
for cond, hyp in hyps.items():
    result[cond] = {k: round(v * 100, 3) for k, v in jacer.cer(lines, hyp, jacer.METRICS).items()}
    per = [jacer.cer([a], [b], ["cer_kana"])["cer_kana"] or 0.0 for a, b in zip(lines, hyp)]
    result[cond]["lines_with_kana_errors"] = sum(1 for x in per if x > 0)
print(json.dumps(result, ensure_ascii=False, indent=1))
with open(d / "asr.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["i", "text", *conds])
    for i, text in enumerate(lines):
        w.writerow([i, text, *(hyps[c][i] for c in conds)])
(d / "cer.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
