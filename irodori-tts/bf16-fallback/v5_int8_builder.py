"""Irodori-TTS v5 W8A8 混合精度モデル（torchao int8_dynamic_activation_int8_weight）用の TensorRT 変換。

v5_builder.py・int8_builder.py をそのまま再利用し、既存の v4 / v5 BF16 TensorRT キャッシュを
一切無効化せずに v5 向けの W8A8 + adaLN 事前計算 plan を構築する。

- DiT ブロックの 96 層（attention.{wq,wk,wv,gate,wo} と mlp.{w1,w2,w3}）を INT8 重み化
- 入力を共有する wq/wk/wv/gate および w1/w3 は 1 回の活性 Q/DQ + 1 回の INT8 MatMul + Split に統合
- 外れ値の大きい mlp.w2（trt_bf16_activation）は活性 BF16・重み INT8 の混合精度を維持
- RF モデルでは adaLN 事前計算（mod: (B, L, 2, 3, D)）も併用

    v5_int8_builder.py capture [--adaln]
    v5_int8_builder.py export --label v5_w8a8 [--adaln]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BOX = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import int8_builder as i8  # noqa: E402
import v5_builder as v5b  # noqa: E402

log = logging.getLogger("v5_int8_builder")


def _load_w8a8_v5_runtime():
    """W8A8 チェックポイントを読み込み、DiT 96 層を BF16 に展開しつつ INT8 置換表を返す。"""
    v5b._ensure_paths()
    import torch

    with torch.inference_mode(False):
        rt = v5b._load_v5_runtime()
        amax, bf16_activation = i8.trt_settings(i8._checkpoint_payload())
        layers = i8.dequantize_blocks(rt.model, amax, bf16_activation)
    return rt, layers


def capture(use_adaln: bool = True) -> None:
    v5b._ensure_paths()
    import torch
    from irodori_tts_v5.request import SamplingRequest
    from trt_v5 import V5AdalnPrecompute

    rt, _ = _load_w8a8_v5_runtime()
    has_delta_t = rt.model.delta_cond_module is not None
    if use_adaln and has_delta_t:
        raise RuntimeError("MeanFlow v5 モデルでは adaLN 事前計算を使えません")

    captured: dict[int, tuple] = {}
    reference: dict[int, torch.Tensor] = {}
    original = rt.model.velocity

    def tap(x_t, t, conditions, latent_mask, delta_t=None, context_kv=None):
        b = int(x_t.shape[0])
        if b not in captured:
            kv = context_kv if context_kv is not None else rt.model.project_context(conditions)
            xs = v5b.v5_inputs_from(
                rt.model, x_t, t, conditions, latent_mask, kv, delta_t=delta_t, compact=True
            )
            out = original(x_t, t, conditions, latent_mask, delta_t=delta_t, context_kv=kv)
            captured[b] = tuple(v.detach().clone() for v in xs)
            reference[b] = out.detach().clone()
            return out
        return original(x_t, t, conditions, latent_mask, delta_t=delta_t, context_kv=context_kv)

    rt.model.velocity = tap
    ref_embed = os.environ.get("IRODORI_EXPORT_REF_EMBED") or None
    req = SamplingRequest(
        text=v5b.CAPTURE_TEXT,
        voice_caption=None if (ref_embed or has_delta_t) else "落ち着いた自然な女性の声",
        style_caption=v5b.CAPTURE_STYLE,
        ref_embed=ref_embed,
        num_candidates=1,
        seconds=None,
        duration_scale=1.0,
        num_steps=4 if has_delta_t else 8,
        t_schedule_mode="sway",
        sway_coeff=-1.0,
        cfg_min_t=0.5,
        seed=1001,
        watermark=False,
    )
    with torch.inference_mode():
        rt.synthesize(req, log_fn=None)
    rt.model.velocity = original

    if not captured:
        raise RuntimeError("v5 W8A8 capture: model.velocity が一度も呼ばれませんでした")

    if use_adaln:
        pre = V5AdalnPrecompute(rt.model)
        for b in list(captured.keys()):
            xs = list(captured[b])
            xs[1] = pre.table(xs[1])
            captured[b] = tuple(xs)
        v5b.patch_v5_adaln_blocks(rt.model.blocks)

    v5b.WORK.mkdir(parents=True, exist_ok=True)
    for b, xs in sorted(captured.items()):
        torch.save(xs, v5b.WORK / f"inputs_b{b}.pt")

    max_b = max(captured)
    xs_max = captured[max_b]
    wrapper = v5b.V5CachedDiT(rt.model, use_adaln=use_adaln).eval()
    with torch.inference_mode():
        out = wrapper(*xs_max)
    comparison = v5b._compare_tensors(reference[max_b], out)
    log.info("W8A8 EXPORT_COMPARISON %s", json.dumps(comparison))
    if (
        not comparison["finite"]
        or comparison["relative_rmse"] > 2e-2
        or comparison["cosine"] < 0.999
    ):
        raise RuntimeError(f"v5 W8A8 wrapper output mismatch: {comparison}")

    torch.save(reference[max_b], v5b.WORK / "export_expected.pt")
    names = v5b._input_names(has_delta_t)
    shapes = {n: list(x.shape) for n, x in zip(names, xs_max)}
    (v5b.WORK / "shapes.json").write_text(json.dumps(shapes, indent=2), encoding="utf-8")
    (v5b.WORK / "export_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    meta = {
        "use_adaln": bool(use_adaln),
        "has_delta_t": bool(has_delta_t),
        "num_layers": len(rt.model.blocks),
        "head_dim": int(rt.model.blocks[0].attention.head_dim),
        "num_heads": int(rt.model.blocks[0].attention.heads),
        "latent_dim": int(rt.model.cfg.latent_dim),
        "max_clip_frames": int(getattr(rt.defaults, "max_clip_frames", v5b.MAX_FRAMES)),
        "w8a8": True,
    }
    (v5b.WORK / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("V5_W8A8_INPUTS_CAPTURED", json.dumps({"batches": sorted(captured), "shapes": shapes}), flush=True)


def export(label: str, use_adaln: bool = True) -> Path:
    v5b._ensure_paths()
    import onnx
    import torch

    out = v5b.artifact_path(label, ".onnx")
    manifest_path = v5b.artifact_path(label, ".export.json")
    meta = json.loads((v5b.WORK / "meta.json").read_text(encoding="utf-8"))
    if bool(meta["use_adaln"]) != bool(use_adaln):
        raise RuntimeError(f"capture の use_adaln={meta['use_adaln']} と --adaln={use_adaln} が一致しません")

    inputs = sorted(v5b.WORK.glob("inputs_b*.pt"), key=lambda p: int(p.stem.split("_b")[-1]))
    if not inputs:
        raise FileNotFoundError("capture 済みの入力が見つかりません")

    torch.zeros(1, device="cuda")
    rt, layers = _load_w8a8_v5_runtime()
    has_delta_t = rt.model.delta_cond_module is not None
    head_dim = int(rt.model.blocks[0].attention.head_dim)

    if use_adaln:
        v5b.patch_v5_adaln_blocks(rt.model.blocks)

    xs = torch.load(inputs[-1], weights_only=True, map_location="cuda")
    wrapper = v5b.V5CachedDiT(rt.model, use_adaln=use_adaln).eval()
    tmp_onnx = out.with_name(out.stem + "_bf16.onnx")
    v5b._export_onnx_raw(wrapper, xs, tmp_onnx, has_delta_t, head_dim, opset=18)

    model = onnx.load(str(tmp_onnx))
    done, missing = i8.rewrite_graph(model, layers)
    if missing:
        raise RuntimeError(f"ONNX で見つからなかった v5 W8A8 層 {len(missing)} 個: {missing[:4]}")
    onnx.save(model, str(out))
    tmp_onnx.unlink(missing_ok=True)

    record = v5b.inspect_export(out, len(rt.model.blocks))
    record.update({
        "onnx": str(out),
        "sha256": v5b.sha256(out),
        "mode": "w8a8" if use_adaln else "w8a8_bf16",
        "use_adaln": bool(use_adaln),
        "int8_layers": len(done),
        "bf16_activation": sum(1 for v in layers.values() if v[3] is None),
    })
    manifest_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    log.info("v5 W8A8 export complete: %s", json.dumps(record, sort_keys=True))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("capture", "export"))
    parser.add_argument("--label", default="v5_w8a8")
    parser.add_argument("--adaln", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.action == "capture":
        capture(use_adaln=args.adaln)
    else:
        export(args.label, use_adaln=args.adaln)


if __name__ == "__main__":
    main()
