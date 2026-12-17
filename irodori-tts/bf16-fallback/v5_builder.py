"""Irodori-TTS v5 DiT の TensorRT 用 ONNX 変換・plan 構築（BF16 / adaLN 事前計算 / FP8 / INT4）。

v5 の JointAttention は text / speaker / voice / style / prefix の 5 系統の文脈 K/V を
すべて連結して 1 回の注意計算に渡す構造になっている。そこで plan の入力は 5 系統を連結・
圧縮した 1 組の (ctx_mask, ctx_k, ctx_v) にまとめ、全 5 系統の合計長を 1 本の動的軸
（1..1536）で扱う。target_start（continuation 用）を反映した RoPE の (rope_cos, rope_sin)
もバッチ行ごとに事前計算して渡す。

既存の v4 系 builder（fallback_bf16.py / adaln_builder.py / runtime/trt-lab/*）には一切
触れないため、既存の v4 TensorRT plan キャッシュはすべてそのまま有効に保たれる。

    v5_builder.py capture [--adaln]
    v5_builder.py export --label v5_adaln --mode adaln   # bf16 / adaln / fp8 / int4
    v5_builder.py build  --label v5_adaln
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
import types
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BOX = SCRIPT_DIR.parents[1]
V5_RUNTIME_DIR = BOX / "runtime" / "irodori-v5"
WORK = Path(os.environ.get("IRODORI_TRT_WORK_DIR", str(SCRIPT_DIR)))

NAMES_BASE = [
    "x",
    "t",
    "latent_mask",
    "ctx_mask",
    "rope_cos",
    "rope_sin",
    "ctx_k",
    "ctx_v",
]
CONTEXT_PROJECTIONS = ("_text", "_speaker", "_caption", "_voice", "_style", "_latent")
CAPTURE_TEXT = "こんにちは、[laughing] これは v5 モデルの音声合成テストです。<whisper>聞こえる？</whisper>"
CAPTURE_STYLE = "明るく自然に話す"
MAX_FRAMES = 1500
OPT_FRAMES = 200
MAX_CTX = 1536
OPT_CTX = 96

_CAPTURED_SDPA = None
_ACTIVE_HEAD_DIM = 64
log = logging.getLogger("v5_builder")


def _ensure_paths() -> None:
    os.environ.setdefault("HF_HOME", str(BOX / ".cache" / "huggingface"))
    for p in (str(V5_RUNTIME_DIR), str(SCRIPT_DIR), str(BOX / "irodori-tts" / "wrapper")):
        if p not in sys.path:
            sys.path.insert(0, p)


def artifact_path(label: str, suffix: str) -> Path:
    return Path(os.environ.get("IRODORI_TRT_OUTPUT_DIR", str(WORK))) / f"{label}{suffix}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _constant(g, value, dtype):
    import torch

    return g.op("Constant", value_t=torch.tensor(value, dtype=dtype))


class PrimitiveSDPA(__import__("torch").autograd.Function):
    """Eager は元の SDPA を呼び、ONNX 変換時だけ TensorRT Myelin FMHA が融合できる加算マスク付き注意グラフを出す。"""

    @staticmethod
    def forward(ctx, q, k, v, attn_bias):
        return _CAPTURED_SDPA(q, k, v, attn_mask=attn_bias, is_causal=False)

    @staticmethod
    def symbolic(g, q, k, v, attn_bias):
        import torch

        q_bf16 = g.op("Cast", q, to_i=16)
        k_bf16 = g.op("Cast", k, to_i=16)
        v_bf16 = g.op("Cast", v, to_i=16)
        bias_bf16 = g.op("Cast", attn_bias, to_i=16)
        scale = _constant(g, 1.0 / (float(_ACTIVE_HEAD_DIM) ** 0.5), torch.bfloat16)
        q_scaled = g.op("Mul", q_bf16, scale)
        kt = g.op("Transpose", k_bf16, perm_i=[0, 1, 3, 2])
        qk_bf16 = g.op("MatMul", q_scaled, kt)
        masked = g.op("Add", qk_bf16, bias_bf16)
        probs_bf16 = g.op("Softmax", masked, axis_i=-1)
        pv_bf16 = g.op("MatMul", probs_bf16, v_bf16)
        return pv_bf16.setType(q.type())


def primitive_sdpa(
    q,
    k,
    v,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    if attn_mask is None or is_causal or dropout_p != 0 or scale is not None or enable_gqa:
        raise AssertionError("unexpected SDPA form")
    return PrimitiveSDPA.apply(q, k, v, attn_mask)


def compute_rope_cos_sin(target_start, seq_len: int, head_dim: int):
    """v5 layers.rotary と完全一致する (rope_cos, rope_sin): (B, S, head_dim // 2) float32。"""
    import torch

    device = target_start.device
    positions = target_start[:, None] + torch.arange(seq_len, device=device)[None]
    inv = 10000.0 ** (-torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    angle = positions.float()[:, :, None] * inv
    return angle.cos().contiguous(), angle.sin().contiguous()


def pack_v5_context(conditions, context_kv, compact: bool = True):
    """5 系統の文脈 mask・K/V を連結し、全行 False の列を除いて 1 組にまとめる。"""
    import torch

    ctx_mask = torch.cat(
        (
            conditions.text_mask,
            conditions.speaker_mask,
            conditions.voice_mask,
            conditions.style_mask,
            conditions.prefix_mask,
        ),
        dim=1,
    )
    ctx_k = torch.stack([torch.cat(layer[0::2], dim=1) for layer in context_kv], dim=0)
    ctx_v = torch.stack([torch.cat(layer[1::2], dim=1) for layer in context_kv], dim=0)

    if compact:
        valid = ctx_mask.any(dim=0)
        idx = valid.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            ctx_mask = ctx_mask[:, :1]
            ctx_k = ctx_k[:, :, :1]
            ctx_v = ctx_v[:, :, :1]
        elif idx.numel() < ctx_mask.shape[1]:
            ctx_mask = ctx_mask.index_select(1, idx)
            ctx_k = ctx_k.index_select(2, idx)
            ctx_v = ctx_v.index_select(2, idx)

    return ctx_mask.contiguous(), ctx_k.contiguous(), ctx_v.contiguous()


def v5_inputs_from(model, x_t, t, conditions, latent_mask, context_kv, delta_t=None, compact: bool = True):
    """model.velocity の引数群から TensorRT / ONNX 入力タプルを組み立てる。"""
    head_dim = model.blocks[0].attention.head_dim
    rope_cos, rope_sin = compute_rope_cos_sin(conditions.target_start, x_t.shape[1], head_dim)
    ctx_mask, ctx_k, ctx_v = pack_v5_context(conditions, context_kv, compact=compact)
    xs = [
        x_t.contiguous(),
        t.contiguous(),
        latent_mask.bool().contiguous(),
        ctx_mask,
        rope_cos,
        rope_sin,
        ctx_k,
        ctx_v,
    ]
    if model.delta_cond_module is not None:
        if delta_t is None:
            raise ValueError("MeanFlow v5 model requires delta_t")
        xs.append(delta_t.contiguous())
    return tuple(xs)


def apply_precomputed_half_rope(x, cos2, sin2):
    """前半のヘッドだけに事前展開済み (cos2, sin2): (B, S, 1, head_dim) を適用する（v5 half_rotary と一致）。"""
    import torch

    a, b_part = x.chunk(2, dim=-2)
    a_f = a.float()
    a_sw = a_f.reshape(*a_f.shape[:3], -1, 2).flip(-1).reshape_as(a_f)
    rot = (a_f * cos2 + a_sw * sin2).to(a.dtype)
    return torch.cat((rot, b_part), dim=-2)


def patch_v5_adaln_blocks(blocks) -> None:
    """adaLN 事前計算用: block.{attention,mlp}_adaln が (B, 2, 3, D) を受け取るように差し替える。"""
    import torch

    def make(idx: int):
        def forward(self, x, cond_embed):
            shift = cond_embed[:, idx, 0][:, None, :]
            scale = cond_embed[:, idx, 1][:, None, :]
            gate = cond_embed[:, idx, 2][:, None, :]
            x_dtype = x.dtype
            x = x.float()
            x = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
            x = x * (1.0 + scale) + shift
            gate = torch.tanh(gate)
            return x.to(x_dtype), gate

        return forward

    for block in blocks:
        block.attention_adaln.forward = types.MethodType(make(0), block.attention_adaln)
        block.mlp_adaln.forward = types.MethodType(make(1), block.mlp_adaln)


class V5CachedDiT(__import__("torch").nn.Module):
    """ONNX 変換用の v5 DiT ラッパ。文脈 K/V と RoPE を外部から受け取る。"""

    def __init__(self, model, *, use_adaln: bool = False):
        super().__init__()
        self.in_proj = model.in_proj
        self.cond_module = None if use_adaln else model.cond_module
        self.delta_cond_module = None if use_adaln else model.delta_cond_module
        self.blocks = model.blocks
        self.out_norm = model.out_norm
        self.out_proj = model.out_proj
        self.time_dim = model.cfg.timestep_embed_dim
        self.use_adaln = bool(use_adaln)

    def forward(self, x, t, latent_mask, ctx_mask, rope_cos, rope_sin, ctx_k, ctx_v, *extra):
        import torch
        import torch.nn.functional as F
        from irodori_tts_v5.layers import get_timestep_embedding

        if not self.use_adaln:
            cond = self.cond_module(get_timestep_embedding(t, self.time_dim).to(x.dtype))[:, None, :]
            if self.delta_cond_module is not None:
                delta_t = extra[0]
                cond = cond + self.delta_cond_module(
                    get_timestep_embedding(delta_t, self.time_dim).to(x.dtype)
                )[:, None, :]
        else:
            cond = None

        b, s, _ = x.shape
        h = self.in_proj(x)
        d = h.shape[-1]
        allowed = torch.cat((latent_mask, ctx_mask), dim=1)[:, None, None, :]
        zero_bias = torch.zeros((), device=x.device, dtype=x.dtype)
        neg_bias = torch.full((), -1.0e9, device=x.device, dtype=x.dtype)
        attn_bias = torch.where(allowed, zero_bias, neg_bias)
        # 12 層すべてで共通の RoPE 係数をループ外で 1 回だけ (B, S, 1, head_dim) に展開する
        cos2 = torch.stack((rope_cos, rope_cos), dim=-1).flatten(-2)[:, :, None, :]
        sin2 = torch.stack((-rope_sin, rope_sin), dim=-1).flatten(-2)[:, :, None, :]

        for i, block in enumerate(self.blocks):
            c_i = t[:, i] if self.use_adaln else cond
            h_in, attn_gate = block.attention_adaln(h, c_i)
            attn = block.attention
            q = apply_precomputed_half_rope(
                attn.q_norm(attn.wq(h_in).reshape(b, s, attn.heads, attn.head_dim)), cos2, sin2
            )
            k = apply_precomputed_half_rope(
                attn.k_norm(attn.wk(h_in).reshape(b, s, attn.heads, attn.head_dim)), cos2, sin2
            )
            v = attn.wv(h_in).reshape(b, s, attn.heads, attn.head_dim)
            k_all = torch.cat((k, ctx_k[i]), dim=1)
            v_all = torch.cat((v, ctx_v[i]), dim=1)
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k_all.transpose(1, 2),
                v_all.transpose(1, 2),
                attn_mask=attn_bias,
            )
            y = y.transpose(1, 2).reshape(b, s, d) * torch.sigmoid(attn.gate(h_in))
            h = h + attn_gate * attn.wo(y)

            h_mlp, mlp_gate = block.mlp_adaln(h, c_i)
            h = h + mlp_gate * block.mlp(h_mlp)

        out = self.out_proj(self.out_norm(h)).to(x.dtype)
        zero = torch.zeros((), device=out.device, dtype=out.dtype)
        return torch.where(latent_mask[:, :, None], out, zero)


def _load_v5_runtime():
    _ensure_paths()
    import torch
    from irodori_tts_v5.inference_runtime import InferenceRuntime, RuntimeKey

    # v4 の trt_experiment.py と同様に TF32 を有効化（Ampere 以降の FP32 演算を高速化）
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # cuDNN attention は一部環境で不安定・遅い場合があるため無効化
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    return InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=os.environ["IRODORI_CHECKPOINT"],
            model_device="cuda",
            model_precision="bf16",
            codec_device="cuda",
            codec_precision="bf16",
            codec_deterministic_encode=True,
            codec_deterministic_decode=True,
            split_rare_tokens=False,
        )
    )


def _compare_tensors(expected, actual) -> dict:
    import torch

    a = expected.float().flatten()
    b = actual.float().flatten()
    diff = a - b
    denom = a.square().mean().sqrt().clamp_min(1e-6)
    rel_rmse = (diff.square().mean().sqrt() / denom).item()
    return {
        "finite": bool(torch.isfinite(b).all()),
        "max_abs": diff.abs().max().item(),
        "rmse": diff.square().mean().sqrt().item(),
        "relative_rmse": rel_rmse,
        "cosine": torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
    }


def _input_names(has_delta_t: bool) -> list[str]:
    return [*NAMES_BASE, "delta_t"] if has_delta_t else list(NAMES_BASE)


def _dynamic_axes(has_delta_t: bool) -> dict:
    axes = {
        "x": {0: "batch", 1: "latent"},
        "t": {0: "batch"},
        "latent_mask": {0: "batch", 1: "latent"},
        "ctx_mask": {0: "batch", 1: "ctx"},
        "rope_cos": {0: "batch", 1: "latent"},
        "rope_sin": {0: "batch", 1: "latent"},
        "ctx_k": {1: "batch", 2: "ctx"},
        "ctx_v": {1: "batch", 2: "ctx"},
        "v": {0: "batch", 1: "latent"},
    }
    if has_delta_t:
        axes["delta_t"] = {0: "batch"}
    return axes


def inspect_export(path: Path, expected_layers: int, allow_int4: bool = False) -> dict:
    import onnx

    onnx.checker.check_model(str(path))
    graph = onnx.load(str(path), load_external_data=False)
    nodes = list(graph.graph.node)
    counts: dict[str, int] = {}
    for node in nodes:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    attention = counts.get("Attention", 0)
    softmax = counts.get("Softmax", 0)
    casts = counts.get("Cast", 0)
    matmul = counts.get("MatMul", 0)
    if attention != 0 or softmax != expected_layers:
        raise RuntimeError(
            {"Attention": attention, "Softmax": softmax, "layers": expected_layers, "counts": counts}
        )
    if casts < 3 * expected_layers or matmul < 2 * expected_layers:
        raise RuntimeError({"Cast": casts, "MatMul": matmul, "counts": counts})
    return {
        "bytes": path.stat().st_size,
        "nodes": len(nodes),
        "counts": counts,
        "attention_nodes": attention,
        "softmax_nodes": softmax,
        "layers": expected_layers,
        "int4": allow_int4,
    }


def _load_v5_runtime_maybe_dequant_w8a8(allow_w8a8_dequant: bool = False):
    """v5 ランタイムを読み込む。W8A8 チェックポイントから FP8 ONNX を書き出す場合は DiT 層を BF16 に展開し amax を返す。"""
    _ensure_paths()
    import torch

    if allow_w8a8_dequant:
        import int8_builder as i8

        payload = i8._checkpoint_payload()
        if payload.get("quantization_type") == i8.QUANTIZATION_TYPE and payload.get("trt_activation_amax"):
            with torch.inference_mode(False):
                rt = _load_v5_runtime()
                amax, bf16_act = i8.trt_settings(payload)
                i8.dequantize_blocks(rt.model, amax, bf16_act)
            return rt, amax
    return _load_v5_runtime(), None


def capture(use_adaln: bool = False) -> None:
    _ensure_paths()
    import torch
    from irodori_tts_v5.request import SamplingRequest
    from trt_v5 import V5AdalnPrecompute

    rt, _ = _load_v5_runtime_maybe_dequant_w8a8(allow_w8a8_dequant=True)
    has_delta_t = rt.model.delta_cond_module is not None
    pdd_steps = getattr(rt.model, "pdd_steps", None)
    if use_adaln and has_delta_t:
        raise RuntimeError("MeanFlow v5 モデルでは adaLN 事前計算を使えません")

    captured: dict[int, tuple] = {}
    reference: dict[int, torch.Tensor] = {}
    original = rt.model.velocity

    def tap(x_t, t, conditions, latent_mask, delta_t=None, context_kv=None):
        b = int(x_t.shape[0])
        if b not in captured:
            kv = context_kv if context_kv is not None else rt.model.project_context(conditions)
            xs = v5_inputs_from(rt.model, x_t, t, conditions, latent_mask, kv, delta_t=delta_t, compact=True)
            out = original(x_t, t, conditions, latent_mask, delta_t=delta_t, context_kv=kv)
            captured[b] = tuple(v.detach().clone() for v in xs)
            reference[b] = out.detach().clone()
            return out
        return original(x_t, t, conditions, latent_mask, delta_t=delta_t, context_kv=context_kv)

    rt.model.velocity = tap
    ref_embed = os.environ.get("IRODORI_EXPORT_REF_EMBED") or None
    req = SamplingRequest(
        text=CAPTURE_TEXT,
        voice_caption=None if (ref_embed or has_delta_t) else "落ち着いた自然な女性の声",
        style_caption=CAPTURE_STYLE,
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
        raise RuntimeError("v5 capture: model.velocity が一度も呼ばれませんでした")

    if use_adaln:
        pre = V5AdalnPrecompute(rt.model)
        for b in list(captured.keys()):
            xs = list(captured[b])
            xs[1] = pre.table(xs[1])
            captured[b] = tuple(xs)
        patch_v5_adaln_blocks(rt.model.blocks)

    WORK.mkdir(parents=True, exist_ok=True)
    for b, xs in sorted(captured.items()):
        torch.save(xs, WORK / f"inputs_b{b}.pt")

    max_b = max(captured)
    xs_max = captured[max_b]
    wrapper = V5CachedDiT(rt.model, use_adaln=use_adaln).eval()
    with torch.inference_mode():
        out = wrapper(*xs_max)
    comparison = _compare_tensors(reference[max_b], out)
    log.info("EXPORT_COMPARISON %s", json.dumps(comparison))
    # PDD 蒸留モデルは adaLN ラッパの BF16 丸めで 0.021 程度ずれることがある（cosine > 0.9997）
    max_rmse = 3e-2 if (use_adaln and pdd_steps) else 2e-2
    if (
        not comparison["finite"]
        or comparison["relative_rmse"] > max_rmse
        or comparison["cosine"] < 0.999
    ):
        raise RuntimeError(f"v5 wrapper output mismatch: {comparison}")

    torch.save(reference[max_b], WORK / "export_expected.pt")
    names = _input_names(has_delta_t)
    shapes = {n: list(x.shape) for n, x in zip(names, xs_max)}
    (WORK / "shapes.json").write_text(json.dumps(shapes, indent=2), encoding="utf-8")
    (WORK / "export_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    meta = {
        "use_adaln": bool(use_adaln),
        "has_delta_t": bool(has_delta_t),
        "pdd_steps": int(pdd_steps) if pdd_steps else None,
        "num_layers": len(rt.model.blocks),
        "head_dim": int(rt.model.blocks[0].attention.head_dim),
        "num_heads": int(rt.model.blocks[0].attention.heads),
        "latent_dim": int(rt.model.cfg.latent_dim),
        "max_clip_frames": int(getattr(rt.defaults, "max_clip_frames", MAX_FRAMES)),
    }
    (WORK / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("V5_INPUTS_CAPTURED", json.dumps({"batches": sorted(captured), "shapes": shapes}), flush=True)


def _export_onnx_raw(wrapper, xs, out: Path, has_delta_t: bool, head_dim: int, opset: int = 18) -> None:
    import torch
    import torch.nn.functional as F

    global _CAPTURED_SDPA, _ACTIVE_HEAD_DIM
    old_sdpa = F.scaled_dot_product_attention
    _ACTIVE_HEAD_DIM = int(head_dim)
    try:
        with torch.inference_mode():
            expected = wrapper(*xs)
            _CAPTURED_SDPA = old_sdpa
            F.scaled_dot_product_attention = primitive_sdpa
            candidate = wrapper(*xs)
            if not torch.equal(expected, candidate):
                raise RuntimeError("eager primitive SDPA wrapper changed output")
            log.info("exporting %s (opset=%d)", out, opset)
            torch.onnx.export(
                wrapper,
                xs,
                str(out),
                input_names=_input_names(has_delta_t),
                output_names=["v"],
                opset_version=opset,
                dynamo=False,
                dynamic_axes=_dynamic_axes(has_delta_t),
                do_constant_folding=True,
            )
    finally:
        F.scaled_dot_product_attention = old_sdpa
        _CAPTURED_SDPA = None


def _export_int4(rt, xs_cpu, out: Path, has_delta_t: bool, head_dim: int) -> dict:
    import onnx
    import torch
    import torch.nn.functional as F
    from torch.onnx import symbolic_helper
    import int4_builder as i4
    from torchao.quantization import Int4TilePackedTo4dTensor

    global _CAPTURED_SDPA, _ACTIVE_HEAD_DIM
    wrapper = V5CachedDiT(rt.model, use_adaln=False).eval()
    old_sdpa = F.scaled_dot_product_attention
    _ACTIVE_HEAD_DIM = int(head_dim)
    try:
        with torch.no_grad():
            xs_gpu = tuple(x.cuda() for x in xs_cpu)
            expected = wrapper(*xs_gpu)
            _CAPTURED_SDPA = old_sdpa
            F.scaled_dot_product_attention = primitive_sdpa
            if not torch.equal(expected, wrapper(*xs_gpu)):
                raise RuntimeError("eager primitive SDPA wrapper changed output")
            del xs_gpu, expected

        @torch.library.custom_op("irodori::qmm", mutates_args=(), schema="(Tensor x, int lid, int n_out) -> Tensor")
        def qmm(x, lid, n_out):
            return x.new_zeros(*x.shape[:-1], n_out)

        @qmm.register_fake
        def _(x, lid, n_out):
            return x.new_empty(*x.shape[:-1], n_out)

        def symbolic(g, x, lid, n_out):
            n = symbolic_helper._maybe_get_const(n_out, "i")
            scalar = x.type().scalarType()
            node = g.op(
                "irodori::QMM",
                x,
                lid_i=symbolic_helper._maybe_get_const(lid, "i"),
                n_out_i=n,
                in_dt_i=i4.SCALAR_TYPE_TO_DT.get(scalar, i4.DT_BFLOAT16),
            )
            node.setType(x.type().with_sizes([None, None, n]))
            return node

        torch.onnx.register_custom_op_symbolic("irodori::qmm", symbolic, i4.OPSET)

        class QLinear(torch.nn.Module):
            def __init__(self, lid, n_out):
                super().__init__()
                self.lid, self.n_out = lid, n_out

            def forward(self, x):
                return torch.ops.irodori.qmm(x, self.lid, self.n_out)

        layers: list[str] = []
        data: dict[int, tuple] = {}
        with torch.no_grad():
            for name, module in list(wrapper.named_modules()):
                if not isinstance(module, torch.nn.Linear):
                    continue
                if not type(module.weight).__module__.startswith("torchao."):
                    continue
                parent_name, _, child = name.rpartition(".")
                parent = wrapper.get_submodule(parent_name) if parent_name else wrapper
                if any(tag in name.rsplit(".", 1)[-1] for tag in CONTEXT_PROJECTIONS):
                    setattr(parent, child, torch.nn.Linear(1, 1, bias=False))
                    continue
                if module.bias is not None:
                    raise RuntimeError(f"bias のある INT4 Linear は未対応です: {name}")
                data[len(layers)] = i4.extract_linear(module.weight, Int4TilePackedTo4dTensor)
                setattr(parent, child, QLinear(len(layers), module.weight.shape[0]))
                layers.append(name)

        if not layers:
            raise RuntimeError("v5 INT4 チェックポイントから量子化 Linear 層が見つかりませんでした")

        num_layers = len(rt.model.blocks)
        wrapper = wrapper.cpu()
        torch.cuda.empty_cache()
        qmm_path = out.with_name(out.stem + ".qmm.onnx")
        with torch.no_grad():
            _CAPTURED_SDPA = old_sdpa
            F.scaled_dot_product_attention = primitive_sdpa
            torch.onnx.export(
                wrapper,
                tuple(xs_cpu),
                str(qmm_path),
                input_names=_input_names(has_delta_t),
                output_names=["v"],
                opset_version=i4.OPSET,
                dynamo=False,
                dynamic_axes=_dynamic_axes(has_delta_t),
                do_constant_folding=True,
                custom_opsets={"irodori": 1},
            )
    finally:
        F.scaled_dot_product_attention = old_sdpa
        _CAPTURED_SDPA = None

    model = onnx.load(str(qmm_path))
    model, group_count = i4.rewrite_graph(model, data, layers)
    onnx.save(
        model,
        str(out),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=out.name + ".data",
        size_threshold=1024,
    )
    qmm_path.unlink(missing_ok=True)
    record = inspect_export(out, num_layers, allow_int4=True)
    record["int4_linears"] = len(layers)
    record["int4_groups"] = group_count
    record["opset"] = i4.OPSET
    return record


def export(label: str, mode: str) -> Path:
    _ensure_paths()
    import onnx
    import torch

    out = artifact_path(label, ".onnx")
    manifest_path = artifact_path(label, ".export.json")
    meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    use_adaln = mode in ("adaln", "fp8")
    if bool(meta["use_adaln"]) != use_adaln:
        raise RuntimeError(f"capture の use_adaln={meta['use_adaln']} と mode={mode!r} が一致しません")

    inputs = sorted(WORK.glob("inputs_b*.pt"), key=lambda p: int(p.stem.split("_b")[-1]))
    if not inputs:
        raise FileNotFoundError("capture 済みの入力が見つかりません")

    torch.zeros(1, device="cuda")
    rt, w8a8_amax = _load_v5_runtime_maybe_dequant_w8a8(
        allow_w8a8_dequant=(mode in ("fp8", "fp8_bf16"))
    )
    has_delta_t = rt.model.delta_cond_module is not None
    head_dim = int(rt.model.blocks[0].attention.head_dim)

    if use_adaln:
        patch_v5_adaln_blocks(rt.model.blocks)

    if mode == "int4":
        xs_cpu = torch.load(inputs[-1], weights_only=True, map_location="cpu")
        record = _export_int4(rt, xs_cpu, out, has_delta_t, head_dim)
    elif mode in ("fp8", "fp8_bf16"):
        import fp8_builder as fp8b

        xs = torch.load(inputs[-1], weights_only=True, map_location="cuda")
        wrapper = V5CachedDiT(rt.model, use_adaln=use_adaln).eval()
        if w8a8_amax is not None:
            amax = w8a8_amax
        else:
            inputs_list = [torch.load(p, weights_only=True, map_location="cuda") for p in inputs]
            amax = fp8b.calibrate_amax(wrapper, inputs_list, rt.model)
        fp8_layers = fp8b.collect_layers_from_blocks(rt.model, amax)
        tmp_onnx = out.with_name(out.stem + "_bf16.onnx")
        _export_onnx_raw(wrapper, xs, tmp_onnx, has_delta_t, head_dim, opset=18)
        model = onnx.load(str(tmp_onnx))
        done, missing = fp8b.rewrite_graph(model, fp8_layers)
        if missing:
            raise RuntimeError(f"ONNX で見つからなかった FP8 層 {len(missing)} 個: {missing[:4]}")
        onnx.save(model, str(out))
        tmp_onnx.unlink(missing_ok=True)
        record = inspect_export(out, len(rt.model.blocks))
        record["fp8_layers"] = len(done)
    else:
        xs = torch.load(inputs[-1], weights_only=True, map_location="cuda")
        wrapper = V5CachedDiT(rt.model, use_adaln=use_adaln).eval()
        _export_onnx_raw(wrapper, xs, out, has_delta_t, head_dim, opset=18)
        record = inspect_export(out, len(rt.model.blocks))

    record.update({"onnx": str(out), "sha256": sha256(out), "mode": mode, "use_adaln": use_adaln})
    manifest_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    log.info("v5 export complete: %s", json.dumps(record, sort_keys=True))
    return out


def build(label: str) -> Path:
    import tensorrt as trt

    onnx_path = artifact_path(label, ".onnx")
    out = artifact_path(label, ".plan")
    manifest_path = artifact_path(label, ".build.json")
    if not onnx_path.exists():
        raise FileNotFoundError(f"run export first: {onnx_path}")

    shapes = json.loads((WORK / "shapes.json").read_text(encoding="utf-8"))
    meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    has_delta_t = bool(meta.get("has_delta_t", False))
    single_batch = has_delta_t or bool(meta.get("pdd_steps"))
    max_frames = max(MAX_FRAMES, int(meta.get("max_clip_frames", MAX_FRAMES)))

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        artifact_path(label, ".parse_failure.txt").write_text(errors, encoding="utf-8")
        raise RuntimeError(errors)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.builder_optimization_level = 3
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    timing_cache_path = BOX / ".cache" / "trt" / "v5_timing.cache"
    timing_cache = None
    try:
        timing_bytes = timing_cache_path.read_bytes() if timing_cache_path.is_file() else b""
        timing_cache = config.create_timing_cache(timing_bytes)
        if timing_cache is not None:
            config.set_timing_cache(timing_cache, ignore_mismatch=True)
    except Exception:  # noqa: BLE001
        timing_cache = None

    opt_batch = 1 if single_batch else 3
    max_batch = 2 if single_batch else 5
    profile = builder.create_optimization_profile()

    profile_summary = {}
    for i in range(network.num_inputs):
        name = network.get_input(i).name
        opt = list(shapes[name])
        low, high = opt.copy(), opt.copy()
        if name in ("x", "t", "latent_mask", "ctx_mask", "rope_cos", "rope_sin", "delta_t"):
            low[0], opt[0], high[0] = 1, opt_batch, max_batch
        if name in ("ctx_k", "ctx_v"):
            low[1], opt[1], high[1] = 1, opt_batch, max_batch
        if name in ("x", "latent_mask", "rope_cos", "rope_sin"):
            low[1], opt[1], high[1] = 1, OPT_FRAMES, max_frames
        if name == "ctx_mask":
            low[1], opt[1], high[1] = 1, OPT_CTX, MAX_CTX
        if name in ("ctx_k", "ctx_v"):
            low[2], opt[2], high[2] = 1, OPT_CTX, MAX_CTX
        profile.set_shape(name, tuple(low), tuple(opt), tuple(high))
        profile_summary[name] = {"min": low, "opt": opt, "max": high}
        log.info("profile %s min=%s opt=%s max=%s", name, low, opt, high)

    config.add_optimization_profile(profile)
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT returned no serialized network")
    elapsed = time.perf_counter() - t0
    out.write_bytes(bytes(serialized))
    if timing_cache is not None:
        try:
            timing_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_tc = timing_cache_path.with_suffix(f".{os.getpid()}.tmp")
            tmp_tc.write_bytes(bytes(timing_cache.serialize()))
            tmp_tc.replace(timing_cache_path)
        except Exception:  # noqa: BLE001
            pass
    record = {
        "plan": str(out),
        "bytes": out.stat().st_size,
        "sha256": sha256(out),
        "build_seconds": round(elapsed, 2),
        "trt_version": trt.__version__,
        "profiles": profile_summary,
    }
    manifest_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("V5_ENGINE_BUILT", json.dumps({"bytes": record["bytes"], "seconds": record["build_seconds"]}), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("capture", "export", "build"))
    parser.add_argument("--label", default="v5_adaln")
    parser.add_argument("--mode", choices=("bf16", "adaln", "fp8", "fp8_bf16", "int4"), default="adaln")
    parser.add_argument("--adaln", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.action == "capture":
        capture(use_adaln=args.adaln or args.mode in ("adaln", "fp8"))
    elif args.action == "export":
        export(args.label, mode=args.mode)
    else:
        build(args.label)


if __name__ == "__main__":
    main()
