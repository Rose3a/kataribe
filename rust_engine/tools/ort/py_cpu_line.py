"""Python CPU backend (TorchBackend fp32, same checkpoint) on one or more comparison lines, with the runtime's
stage log (the full bench_py_cpu.py round did not finish in 20 min).

    python -I -X utf8 py_cpu_line.py INDEX [INDEX ...]
"""
import io
import sys
import time
from pathlib import Path

T0 = time.perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rust_engine" / "tools"))
import common  # noqa: E402

common.setup_env()
import tts_cli  # noqa: E402

tts = tts_cli.IrodoriTTS(backend="cpu", allow_no_speaker=True)
print(f"ready {time.perf_counter() - T0:.1f}s", flush=True)
for i in map(int, sys.argv[1:]):
    text = common.engine_text(common.LINES[i])
    logs = []
    t = time.perf_counter()
    info = tts.synthesize(text=text, speaker=common.SPEAKER, out_wav=io.BytesIO(), seed=11, log_fn=logs.append,
                          length_check="off", **common.SAMPLING)
    wall = time.perf_counter() - t
    stages = [m for m in logs if "ms" in m and m.startswith("[runtime]")]
    print(f"line{i}: {info['audio_s']:.2f}s audio, wall {wall:.1f}s; " + " | ".join(stages), flush=True)
