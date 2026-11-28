"""The Python editor_engine for comparisons, with the kataribe folder it READS (models, Hugging Face cache, speakers)
apart from the folder it WRITES (TensorRT plans in <checkout>/.cache). Nothing is ever written to the user's folder.

    python -I -X utf8 tools/py_engine.py --port 50136 --model MODEL_SETTING --kataribe C:\\...\\kataribe --speakers-copy DIR

- code (wrapper/, bf16-fallback/) comes from this checkout; plans are built under <checkout>/.cache/trt on first use
  (copy a plan folder there from the user's .cache to skip a build);
- --speakers-copy: a copy of the user's speakers folder (the engine may write thumbnails / metadata there);
- settings are the user's editor-settings.json with `model` replaced; the file it would save to is a dummy.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CHECKOUT = HERE.parent
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--kataribe", type=Path, required=True)
ap.add_argument("--speakers-copy", type=Path, required=True)
ap.add_argument("--backend", default="trt")
args = ap.parse_args()

box = args.kataribe
os.environ.update(IRODORI_HF_HOME=str(box / ".cache" / "huggingface"), HF_HOME=str(box / ".cache" / "huggingface"),
                  HF_HUB_OFFLINE="1", IRODORI_MODEL_DIR=str(box / "models"), IRODORI_EMBED_DIR=str(args.speakers_copy),
                  PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(CHECKOUT / "irodori-tts" / "wrapper"))
import editor_engine as ee  # noqa: E402

ee.tie_children_to_this_process()
for key, folder in dict(IRODORI_RUNTIME_DIR="runtime", IRODORI_CACHE_DIR=".cache/irodori-tts-cache").items():
    os.environ.setdefault(key, str(ee.REPO_ROOT / folder))
os.environ.pop("IRODORI_BACKEND", None)
adapter = ee.EditorAdapter()
adapter.config_path = HERE / "bench_out" / "py-settings.unused.json"
saved = json.loads((box / "irodori-tts" / "editor-settings.json").read_text(encoding="utf-8"))
adapter.settings.update(saved)
adapter.settings.update(backend=args.backend, model=args.model)
print("[py_engine] settings:", adapter.settings, flush=True)
ee.EditorHandler.adapter = adapter
server = ee.ThreadingHTTPServer(("127.0.0.1", args.port), ee.EditorHandler)
adapter.schedule_prewarm()
try:
    server.serve_forever()
finally:
    server.server_close()
    adapter.close(timeout=5)
