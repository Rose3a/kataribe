"""Export distilled 48 kHz DACVAE codec decoders to ONNX for Rust `kataribe-rs build-plans`.

Uses the Python wrapper's `codec_decoder.py` so `w768-48k` is exported with the 2D Conv + FP16 Snake
layout (which builds with TensorRT optimization_level=5 in `kataribe-rs build-plans`) and
`w384-48k` uses the 1D FP32 Snake layout.

Usage:
    python -I -X utf8 tools/export_codec_decoder.py <out_dir> [--variant w768-48k|w384-48k|all]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE_DIR = HERE.parent
KATARIBE_ROOT = Path(os.environ.get("KATARIBE_HOME") or ENGINE_DIR.parent)
WRAPPER_DIR = KATARIBE_ROOT / "irodori-tts" / "wrapper"


def _find_wrapper() -> Path:
    for candidate in (
        WRAPPER_DIR,
        ENGINE_DIR.parent.parent / "kataribe" / "irodori-tts" / "wrapper",
    ):
        if (candidate / "codec_decoder.py").is_file():
            return candidate
    raise FileNotFoundError(
        "irodori-tts/wrapper/codec_decoder.py not found; set KATARIBE_HOME to the kataribe checkout"
    )


def export_one(variant: str, out_dir: Path) -> Path:
    import torch

    wrapper = _find_wrapper()
    if str(wrapper) not in sys.path:
        sys.path.insert(0, str(wrapper))
    import codec_decoder

    variant = codec_decoder.normalize_codec_decoder(variant)
    if variant == "full":
        raise ValueError("Use tools/export_encoders.py for the full 1536ch codec decoder")
    weights = codec_decoder.distilled_decoder_weights(variant)
    layout = codec_decoder.export_layout(weights)
    mod, cfg = codec_decoder.build_fp16_export_module(weights, layout)
    stem = f"codec_decoder_{variant.replace('-', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{stem}.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            mod,
            torch.zeros(1, 64, 32, device="cuda", dtype=torch.float16),
            str(onnx_path),
            dynamo=False,
            input_names=["latent"],
            output_names=["audio"],
            opset_version=18,
            do_constant_folding=True,
            dynamic_axes={"latent": {1: "frames"}, "audio": {2: "samples"}},
        )
    print(f"[export_codec_decoder] {variant} ({layout}, width={cfg.get('width')}) -> {onnx_path}", flush=True)
    return onnx_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--variant", default="w768-48k", choices=["w768-48k", "w384-48k", "all"])
    args = ap.parse_args()
    variants = ["w768-48k", "w384-48k"] if args.variant == "all" else [args.variant]
    for v in variants:
        export_one(v, args.out_dir)


if __name__ == "__main__":
    main()
