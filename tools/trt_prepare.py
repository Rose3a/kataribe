"""Build the Python engine's TensorRT plans (codec, and the selected model's DiT) right after TensorRT is installed,
so the first synthesis with TensorRT does not wait for them. Prints `PROGRESS <0-100> <text>` and `LOG <text>`.
Run with the venv's Python:  python -I -X utf8 tools/trt_prepare.py <checkpoint or ''>"""
import os
import sys
from pathlib import Path

BOX = Path(os.environ["KATARIBE_HOME"]) if os.environ.get("KATARIBE_HOME") else Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(BOX / ".cache" / "huggingface"))
for p in (BOX / "irodori-tts" / "wrapper", BOX / "runtime" / "trt-lab" / "repo"):
    sys.path.insert(0, str(p))


def progress(text, percent):
    print(f"PROGRESS {int(percent)} {text}", flush=True)


def log(text):
    print("LOG " + str(text).replace("\n", " ")[:300], flush=True)


import tts_cli  # noqa: E402,F401  (sets up the runtime paths)
import trt_codec  # noqa: E402

trt_codec.ensure_codec_plan(progress, log)
checkpoint = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] else None
if checkpoint and checkpoint.is_file():
    try:
        import trt_adaln
        import trt_cache
        trt_adaln.ensure_plan_or_fallback(checkpoint, progress, log, trt_cache.ensure_plan)
    except Exception as exc:  # the engine builds it on first use anyway
        log(f"DiT plan not built now: {exc}")
progress("done", 100)
