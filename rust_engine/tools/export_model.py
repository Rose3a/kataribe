"""Developer step: make the plans of one v4.1 Small family checkpoint (plain or Blockwise, bf16 / FP32 or W8A8) as
a model folder the Rust engine finds by itself (plans/models/<id>/model.json).

    python -I -X utf8 tools/export_model.py --checkpoint CKPT --id ID --label LABEL --source SOURCE [--source ...]
        [--plans plans] [--onnx onnx_models] [--steps encoders,dit,build,json]

  encoders : tools/export_encoders.py -> text / dur / kv / adaln / caption / speaker (/ prefix) plans + assets
  dit      : tools/export_main_onnx.py --dit-only -> <onnx>/<id>/dit.onnx (the adaLN-precomputed DiT with the
             length-check pointer output; W8A8 gets its Q/DQ layers)
  build    : kataribe-rs build-plans <onnx>/<id> <plans>/models/<id> dit -> dit.plan (what a user's PC does)
  json     : model.json (id, label, the `model` strings of the editor it answers to, precision, blockwise ...)

Needs the kataribe folder's venv (torch, TensorRT) and one free GPU. The checkpoint's own metadata decides
precision / blockwise / flow; --source is what the editor puts in its `model` setting for this checkpoint
(a Hugging Face repo id with subfolder, or a path under models/).
"""
import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", type=Path, required=True)
ap.add_argument("--id", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--source", action="append", default=[], help="the editor `model` string(s) this model answers to")
ap.add_argument("--plans", type=Path, default=HERE / "plans")
ap.add_argument("--onnx", type=Path, default=HERE / "onnx_models")
ap.add_argument("--steps", default="encoders,dit,build,json")
ap.add_argument("--precision", choices=["auto", "bf16", "w8a8", "fp8"], default="auto",
                help="fp8 forces FP8 E4M3FN DiT export (SM 8.9+); auto uses checkpoint metadata")
ap.add_argument("--with-fp8", action="store_true",
                help="also export dit_fp8.onnx alongside dit.onnx so build-plans picks FP8 on SM 8.9+")
ap.add_argument("--license", default="MIT")
ap.add_argument("--license-url", default=None)
args = ap.parse_args()
steps = set(args.steps.split(","))
out = args.plans / "models" / args.id
onnx = args.onnx / args.id
env = dict(os.environ, KATARIBE_CKPT=str(args.checkpoint), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    meta = h.get("__metadata__", {})
    cfg = json.loads(meta.get("config_json", "{}"))
    quant = json.loads(meta["irodori_quantization_json"]) if meta.get("irodori_quantization_json") else {}
    dtypes = {v["dtype"] for k, v in h.items() if k != "__metadata__"}
    return meta, cfg, quant, dtypes


def run(cmd):
    print("run:", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], env=env, cwd=HERE, check=True)


meta, cfg, quant, dtypes = header(args.checkpoint)
flow = cfg.get("flow_parameterization") or "rf_velocity"
if flow != "rf_velocity":
    sys.exit(f"flow_parameterization {flow}: only rectified-flow (v4.1 Small family) checkpoints are supported")
quantization = quant.get("quantization_type")
if quantization and not quant.get("trt_activation_amax"):
    sys.exit(f"quantization {quantization} without TensorRT activation scales is not supported")
blockwise = bool(cfg.get("use_latent_prefix"))
if args.precision == "fp8":
    precision = "fp8"
    quantization = "fp8_e4m3fn"
elif args.precision == "auto":
    precision = "w8a8" if quantization else "bf16"
else:
    precision = args.precision
print(f"{args.checkpoint.name}: flow {flow}, blockwise {blockwise}, precision {precision}, dtypes {sorted(dtypes)}", flush=True)

if "encoders" in steps:
    run([sys.executable, "-I", "-X", "utf8", HERE / "tools/export_encoders.py", out, "--voice-latents", args.plans / "voice_latents"])
if "dit" in steps:
    dit_cmd = [sys.executable, "-I", "-X", "utf8", HERE / "tools/export_main_onnx.py", onnx, "--dit-only"]
    if args.precision == "fp8":
        dit_cmd.append("--fp8")
    elif args.with_fp8:
        dit_cmd.append("--with-fp8")
    run(dit_cmd)
if "build" in steps:
    exe = HERE / "target/release/kataribe-rs.exe"
    run([exe, "build-plans", onnx, out, "dit"])
if "json" in steps:
    prefix_seconds = float(meta["blockwise_prefix_seconds"]) if meta.get("blockwise_prefix_seconds") else None
    record = {
        "format": 1, "id": args.id, "label": args.label, "sources": args.source, "precision": precision,
        "quantization": quantization, "blockwise": blockwise,
        "prefix_seconds": (prefix_seconds or 15.0) if blockwise else 0.0,
        "flow_parameterization": flow, "speaker_dim": cfg.get("speaker_dim"),
        "speaker_patch_size": cfg.get("speaker_patch_size"), "text_tokenizer_repo": cfg.get("text_tokenizer_repo"),
        "license": args.license, "license_url": args.license_url,
        "checkpoint": args.checkpoint.name,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out / "model.json", flush=True)
