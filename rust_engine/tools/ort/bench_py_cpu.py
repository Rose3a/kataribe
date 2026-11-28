"""Python baseline on the CPU: tts_cli.IrodoriTTS(backend="cpu") (TorchBackend, fp32, same W8A8 checkpoint as
the TRT path) on the comparison lines. Copy of work/rust_engine/tools/bench_py.py without CUDA.

    python -I bench_py.py [--repeat 6] [--wav-dir DIR]

Prints MARK lines for measure.py and per-line timings. Besides the runtime's own stage log it times
(with a CUDA sync) the parts of sample_rf that the Rust replay gets precomputed: the context K/V
build and the adaLN table, so the "DiT loop only" time is comparable to the Rust replay.
"""
import argparse
import io
import json
import re
import statistics
import sys
import time
from pathlib import Path

T_PROC = time.perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rust_engine" / "tools"))
import common  # noqa: E402

common.setup_env()

ap = argparse.ArgumentParser()
ap.add_argument("--repeat", type=int, default=6)
ap.add_argument("--wav-dir", type=Path)
ap.add_argument("--length-check", default="off")
args = ap.parse_args()


def mark(name):
    print(f"MARK {name}", flush=True)
    time.sleep(3.0)


t0 = time.perf_counter()
import torch  # noqa: E402
import tts_cli  # noqa: E402
t_import = time.perf_counter() - t0
t0 = time.perf_counter()
tts = tts_cli.IrodoriTTS(backend="cpu", allow_no_speaker=True)
t_load = time.perf_counter() - t0
print(f"startup: import {t_import:.2f}s, load {t_load:.2f}s, process start->ready {time.perf_counter() - T_PROC:.2f}s",
      flush=True)
mark("loaded")

runtime = tts.backend.runtime
model = runtime.model
extra = {"kv": 0.0, "adaln": 0.0}


def timed(name, fn):
    def wrapper(*a, **kw):
        t = time.perf_counter()
        out = fn(*a, **kw)
        extra[name] += time.perf_counter() - t
        return out
    return wrapper


model.build_context_kv_cache = timed("kv", model.build_context_kv_cache)
if getattr(tts.backend, "adaln", None) is not None:
    tts.backend.adaln.begin = timed("adaln", tts.backend.adaln.begin)

texts = [common.engine_text(line) for line in common.LINES]
first_line_ms = None
for warm in range(1):
    for i, text in enumerate(texts):
        t = time.perf_counter()
        tts.synthesize(text=text, speaker=common.SPEAKER, out_wav=io.BytesIO(), seed=11,
                       length_check=args.length_check, **common.SAMPLING)
        if first_line_ms is None:
            first_line_ms = (time.perf_counter() - t) * 1e3
print(f"first line after load: {first_line_ms:.0f} ms", flush=True)
mark("warm")

results = []
for i, text in enumerate(texts):
    rows = []
    for r in range(args.repeat):
        logs = []
        extra["kv"] = extra["adaln"] = 0.0
        wav = io.BytesIO()
        t = time.perf_counter()
        info = tts.synthesize(text=text, speaker=common.SPEAKER, out_wav=wav, seed=11, log_fn=logs.append,
                              length_check=args.length_check, **common.SAMPLING)
        wall = (time.perf_counter() - t) * 1e3
        stages = {}
        for msg in logs:
            if m := re.match(r"\[runtime\] ([a-z_]+)(?: \(batch\))?: ([\d.]+) ms", msg):
                stages[m.group(1)] = float(m.group(2))
            if m := re.match(r"\[runtime\] edge_trim: .*\(([\d.]+) ms\)", msg):
                stages["edge_trim"] = float(m.group(1))
        rows.append(dict(wall=wall, kv=extra["kv"] * 1e3, adaln=extra["adaln"] * 1e3, **stages))
        if r == 0 and args.wav_dir:
            args.wav_dir.mkdir(parents=True, exist_ok=True)
            (args.wav_dir / f"line{i}.py.wav").write_bytes(wav.getvalue())
    med = {k: statistics.median(row.get(k, 0.0) for row in rows) for k in rows[0]}
    med["dit_loop"] = med.get("sample_rf", 0.0) - med["kv"] - med["adaln"]
    med["audio_s"] = info["audio_s"]
    results.append(med)
    print(f"line{i} ({info['audio_s']:.2f}s audio): " + ", ".join(f"{k}={v:.1f}" for k, v in med.items()), flush=True)
mark("done")
tts.backend.idle_release.touch() if getattr(tts.backend, "idle_release", None) else None
time.sleep(6.5)  # IdleRelease returns cached VRAM after 5 s
mark("idle")
print("RESULT " + json.dumps(results), flush=True)
