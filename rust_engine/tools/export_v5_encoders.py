"""Export Irodori-TTS v5 (PDD 4-step W8A8 / BF16) encoders, duration predictor, KV projections,
prefix encoder, and precomputed PDD adaLN + RoPE assets for the Rust TensorRT engine.

Usage:
    python -I -X utf8 tools/export_v5_encoders.py \
        --checkpoint <model.safetensors> \
        --dit-plan <v5_w8a8.plan> \
        --out plans/models/v5-pdd4-w8a8
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE_DIR = HERE.parent
KATARIBE_HOME = Path(os.environ.get("KATARIBE_HOME") or ENGINE_DIR.parent.parent / "kataribe")
V5_RUNTIME_DIR = KATARIBE_HOME / "runtime" / "irodori-v5"
WRAPPER_DIR = KATARIBE_HOME / "irodori-tts" / "wrapper"
BUILDER_DIR = KATARIBE_HOME / "irodori-tts" / "bf16-fallback"


def _setup_paths() -> None:
    os.environ.setdefault("HF_HOME", str(KATARIBE_HOME / ".cache" / "huggingface"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    for p in (str(V5_RUNTIME_DIR), str(WRAPPER_DIR), str(BUILDER_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _export_onnx(mod, example_inputs, path: Path, input_names, output_names, dynamic_axes) -> None:
    import torch

    with torch.inference_mode():
        torch.onnx.export(
            mod,
            example_inputs,
            str(path),
            dynamo=False,
            input_names=input_names,
            output_names=output_names,
            opset_version=18,
            do_constant_folding=True,
            dynamic_axes=dynamic_axes,
        )


def _build_plan(onnx_path: Path, plan_path: Path, profiles: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]], workspace_gb: int = 2) -> None:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed for {onnx_path.name}: {errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    config.builder_optimization_level = 3
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        name = inp.name
        if name in profiles:
            mn, opt, mx = profiles[name]
            profile.set_shape(name, mn, opt, mx)
    config.add_optimization_profile(profile)
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TRT build failed for {onnx_path.name}")
    plan_path.write_bytes(bytes(serialized))
    dt = time.perf_counter() - t0
    mb = plan_path.stat().st_size / (1024 * 1024)
    print(f"[build] {plan_path.name}: {dt:.1f}s, {mb:.1f} MB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=KATARIBE_HOME / "work/pdd_eval/w8a8/Irodori-TTS-v5-Small-PDD-4step-W8A8/model.safetensors",
    )
    ap.add_argument(
        "--dit-plan",
        type=Path,
        default=KATARIBE_HOME / "work/pdd_eval/plans/Irodori-TTS-v5-Small-PDD-4step-W8A8/v5_w8a8.plan",
    )
    ap.add_argument("--out", type=Path, default=ENGINE_DIR / "plans/models/v5-pdd4-w8a8")
    ap.add_argument("--only", default="text,dur,kv_text,kv_speaker,prefix,assets,dit")
    args = ap.parse_args()
    only = set(args.only.split(","))

    _setup_paths()
    import torch
    from safetensors.torch import save_file
    from irodori_tts_v5.layers import half_rotary, patch_sequence_with_mask
    from irodori_tts_v5.pdd import pdd_schedule
    import trt_v5
    import v5_builder as vb

    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["IRODORI_CHECKPOINT"] = str(args.checkpoint)

    t0 = time.perf_counter()
    rt, _ = vb._load_v5_runtime_maybe_dequant_w8a8(allow_w8a8_dequant=True)
    model = rt.model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if getattr(model, "pretrained_text_backbone", None) is not None:
        bb = model.pretrained_text_backbone.backbone
        if hasattr(bb, "config"):
            bb.config.reference_compile = False
    pdd_steps = int(getattr(model, "pdd_steps", 0) or 0)
    print(f"[load] v5 model loaded in {time.perf_counter() - t0:.1f}s (pdd_steps={pdd_steps})", flush=True)

    # 1. Text encoder: ids (1, L) i64, mask (1, L) bool -> text_state (1, L, 512) bf16
    if "text" in only:
        class V5TextEnc(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.backbone = m.pretrained_text_backbone
                self.enc = m.text_encoder
                self.norm = m.text_norm

            def forward(self, ids, mask):
                return self.norm(self.enc(self.backbone, ids, mask)).to(torch.bfloat16)

        onnx_p = args.out / "v5_text.onnx"
        if not onnx_p.is_file():
            mod = V5TextEnc(model).eval()
            ids = torch.ones((1, 32), dtype=torch.long, device="cuda")
            mask = torch.ones((1, 32), dtype=torch.bool, device="cuda")
            seq_dim = torch.export.Dim("seq", min=2, max=512)
            with torch.inference_mode():
                prog = torch.onnx.export(
                    mod,
                    (ids, mask),
                    input_names=["input_ids", "attention_mask"],
                    output_names=["text_state"],
                    dynamic_shapes={"ids": {1: seq_dim}, "mask": {1: seq_dim}},
                    opset_version=18,
                    dynamo=True,
                    external_data=False,
                )
                prog.save(str(onnx_p))
            del mod
            torch.cuda.empty_cache()
        _build_plan(
            onnx_p, args.out / "v5_text.plan",
            {"input_ids": ((1, 2), (1, 32), (1, 512)), "attention_mask": ((1, 2), (1, 32), (1, 512))},
        )

    # 2. Duration predictor: (text_state, speaker_vec, voice_vec, style_vec) -> (token_logits, scope_alpha, h)
    if "dur" in only:
        dp = model.duration_predictor

        class V5Dur(torch.nn.Module):
            def __init__(self, pred):
                super().__init__()
                self.pred = pred

            def forward(self, text_state, speaker_vec, voice_vec, style_vec):
                h = self.pred._encode_duration_tokens(text_state, speaker_vec, voice_vec, style_vec)
                token_logits = self.pred.token_out_proj(self.pred.token_out_norm(h)).squeeze(-1).float()
                scope_alpha = self.pred.scope_rate_out_proj(self.pred.scope_rate_norm(h)).squeeze(-1).float()
                return token_logits, scope_alpha, h.to(torch.bfloat16)

        mod = V5Dur(dp).eval()
        ts = torch.zeros((1, 32, model.cfg.text_dim), dtype=torch.bfloat16, device="cuda")
        sv = torch.zeros((1, model.cfg.speaker_dim), dtype=torch.bfloat16, device="cuda")
        vv = torch.zeros((1, model.cfg.caption_dim), dtype=torch.bfloat16, device="cuda")
        stv = torch.zeros((1, model.cfg.caption_dim), dtype=torch.bfloat16, device="cuda")
        onnx_p = args.out / "v5_dur.onnx"
        _export_onnx(
            mod, (ts, sv, vv, stv), onnx_p,
            ["text_state", "speaker_vec", "voice_vec", "style_vec"],
            ["token_logits", "scope_alpha", "h"],
            {"text_state": {1: "seq"}, "token_logits": {1: "seq"}, "scope_alpha": {1: "seq"}, "h": {1: "seq"}},
        )
        _build_plan(
            onnx_p, args.out / "v5_dur.plan",
            {"text_state": ((1, 1, 512), (1, 32, 512), (1, 512, 512))},
        )
        del mod
        torch.cuda.empty_cache()

    # 3. Context K/V for text: (1, L, 512) -> k, v (12, 1, L, 20, 64)
    if "kv_text" in only:
        class V5KvText(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.blocks = m.blocks
                self.heads = m.cfg.num_heads
                self.head_dim = m.cfg.model_dim // m.cfg.num_heads

            def forward(self, text_state):
                ks, vs = [], []
                for blk in self.blocks:
                    a = blk.attention
                    k = a.k_norm(a.wk_text(text_state).unflatten(-1, (self.heads, self.head_dim)))
                    v = a.wv_text(text_state).unflatten(-1, (self.heads, self.head_dim))
                    ks.append(k)
                    vs.append(v)
                return torch.stack(ks, dim=0).to(torch.bfloat16), torch.stack(vs, dim=0).to(torch.bfloat16)

        mod = V5KvText(model).eval()
        ts = torch.zeros((1, 32, model.cfg.text_dim), dtype=torch.bfloat16, device="cuda")
        onnx_p = args.out / "v5_kv_text.onnx"
        _export_onnx(
            mod, (ts,), onnx_p,
            ["text_state"], ["k", "v"],
            {"text_state": {1: "seq"}, "k": {2: "seq"}, "v": {2: "seq"}},
        )
        _build_plan(
            onnx_p, args.out / "v5_kv_text.plan",
            {"text_state": ((1, 1, 512), (1, 32, 512), (1, 512, 512))},
        )
        del mod
        torch.cuda.empty_cache()

    # 4. Context K/V for speaker: (1, Ls, 768) -> k, v (12, 1, Ls, 20, 64) (supports 16-token and 64-token speakers!)
    if "kv_speaker" in only:
        class V5KvSpeaker(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.blocks = m.blocks
                self.heads = m.cfg.num_heads
                self.head_dim = m.cfg.model_dim // m.cfg.num_heads

            def forward(self, speaker_state):
                ks, vs = [], []
                for blk in self.blocks:
                    a = blk.attention
                    k = a.k_norm(a.wk_speaker(speaker_state).unflatten(-1, (self.heads, self.head_dim)))
                    v = a.wv_speaker(speaker_state).unflatten(-1, (self.heads, self.head_dim))
                    ks.append(k)
                    vs.append(v)
                return torch.stack(ks, dim=0).to(torch.bfloat16), torch.stack(vs, dim=0).to(torch.bfloat16)

        mod = V5KvSpeaker(model).eval()
        ss = torch.zeros((1, 64, model.cfg.speaker_dim), dtype=torch.bfloat16, device="cuda")
        onnx_p = args.out / "v5_kv_speaker.onnx"
        _export_onnx(
            mod, (ss,), onnx_p,
            ["speaker_state"], ["k", "v"],
            {"speaker_state": {1: "spk_seq"}, "k": {2: "spk_seq"}, "v": {2: "spk_seq"}},
        )
        _build_plan(
            onnx_p, args.out / "v5_kv_speaker.plan",
            {"speaker_state": ((1, 1, 768), (1, 64, 768), (1, 256, 768))},
        )
        del mod
        torch.cuda.empty_cache()

    # 5. Fused prefix encoder + 12-layer prefix K/V + half_rotary:
    #    prefix_latent (1, F, 32) bf16, prefix_mask (1, F) bool -> k, v (12, 1, P, 20, 64), patch_mask (1, P)
    #    Note: F must be a multiple of prefix_patch_size (4); Rust pads F up to a multiple of 4 with mask=False.
    if "prefix" in only:
        import irodori_tts_v5.encoders as v5_enc_mod
        patch = int(model.cfg.prefix_patch_size)

        def _real_rope(x, freqs):
            cos, sin = freqs[..., 0][None, :, None, :], freqs[..., 1][None, :, None, :]
            pairs = x.float().reshape(*x.shape[:3], -1, 2)
            a, b_p = pairs[..., 0], pairs[..., 1]
            return torch.stack((a * cos - b_p * sin, a * sin + b_p * cos), dim=-1).reshape_as(x).to(x.dtype)

        def _real_freqs(seq_len, device):
            pos = torch.arange(seq_len, device=device, dtype=torch.float32)
            inv = 10000.0 ** (-torch.arange(0, model.prefix_encoder.head_dim, 2, device=device, dtype=torch.float32) / float(model.prefix_encoder.head_dim))
            ang = pos[:, None] * inv[None, :]
            return torch.stack((ang.cos(), ang.sin()), dim=-1)

        orig_apply = v5_enc_mod.apply_rotary_emb
        orig_freqs = model.prefix_encoder._rope_freqs
        v5_enc_mod.apply_rotary_emb = _real_rope
        model.prefix_encoder._rope_freqs = _real_freqs

        class V5Prefix(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.prefix_encoder = m.prefix_encoder
                self.prefix_norm = m.prefix_norm
                self.blocks = m.blocks
                self.heads = m.cfg.num_heads
                self.head_dim = m.cfg.model_dim // m.cfg.num_heads
                self.patch = int(m.cfg.prefix_patch_size)

            def forward(self, latent, mask):
                b, s, d = latent.shape
                p = s // self.patch
                patched = latent.reshape(b, p, self.patch * d)
                patch_mask = mask.reshape(b, p, self.patch).any(dim=-1)
                state = self.prefix_norm(self.prefix_encoder(patched, patch_mask))
                positions = (torch.arange(p, device=latent.device, dtype=torch.float32) * float(self.patch))[None, :]
                inv = 10000.0 ** (-torch.arange(0, self.head_dim, 2, device=latent.device, dtype=torch.float32) / float(self.head_dim))
                angle = positions[:, :, None] * inv[None, None, :]
                cos = angle.cos()[:, :, None, :]
                sin = angle.sin()[:, :, None, :]
                ks, vs = [], []
                for blk in self.blocks:
                    a = blk.attention
                    k = a.k_norm(a.wk_latent(state).unflatten(-1, (self.heads, self.head_dim)))
                    # real-valued half_rotary (first half of heads rotated, second half untouched)
                    ka, kb = k.chunk(2, dim=-2)
                    pairs = ka.float().reshape(b, p, self.heads // 2, self.head_dim // 2, 2)
                    x0, x1 = pairs[..., 0], pairs[..., 1]
                    k_rot = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).reshape_as(ka).to(k.dtype)
                    k = torch.cat((k_rot, kb), dim=-2)
                    v = a.wv_latent(state).unflatten(-1, (self.heads, self.head_dim))
                    ks.append(k)
                    vs.append(v)
                return (
                    torch.stack(ks, dim=0).to(torch.bfloat16),
                    torch.stack(vs, dim=0).to(torch.bfloat16),
                    patch_mask,
                )

        mod = V5Prefix(model).eval()
        lat = torch.zeros((1, 200, 32), dtype=torch.bfloat16, device="cuda")
        msk = torch.ones((1, 200), dtype=torch.bool, device="cuda")
        onnx_p = args.out / "v5_prefix.onnx"
        patches_dim = torch.export.Dim("patches", min=1, max=375)
        frames_dim = patch * patches_dim
        with torch.inference_mode():
            prog = torch.onnx.export(
                mod,
                (lat, msk),
                input_names=["prefix_latent", "prefix_mask"],
                output_names=["k", "v", "patch_mask"],
                dynamic_shapes={"latent": {1: frames_dim}, "mask": {1: frames_dim}},
                opset_version=18,
                dynamo=True,
                external_data=False,
            )
            prog.save(str(onnx_p))
        _build_plan(
            onnx_p, args.out / "v5_prefix.plan",
            {
                "prefix_latent": ((1, patch, 32), (1, 200, 32), (1, 1500, 32)),
                "prefix_mask": ((1, patch), (1, 200), (1, 1500)),
            },
        )
        del mod
        torch.cuda.empty_cache()

    # 6. Precomputed assets (PDD adaLN table, RoPE table, DurationPredictor CPU tail weights)
    if "assets" in only:
        steps = pdd_steps if pdd_steps > 0 else 4
        times = pdd_schedule(steps, device="cuda")
        t_all = times[:-1].to(torch.bfloat16)
        adaln_pre = trt_v5.V5AdalnPrecompute(model)
        adaln_table = adaln_pre.table(t_all).to(torch.bfloat16).cpu().contiguous()

        # RoPE table for positions 0..3000 (max_prefix 1500 + max_clip 1500)
        head_dim = model.cfg.model_dim // model.cfg.num_heads
        max_pos = 3000
        pos = torch.arange(max_pos, dtype=torch.float32)
        inv = 10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angle = pos[:, None] * inv[None, :]
        rope_cos = angle.cos().contiguous()
        rope_sin = angle.sin().contiguous()

        dp = model.duration_predictor
        assets = {
            "pdd_adaln_table": adaln_table,
            "pdd_times": times.float().cpu().contiguous(),
            "rope_cos": rope_cos,
            "rope_sin": rope_sin,
            "null_speaker": dp.null_speaker.detach().to(torch.bfloat16).cpu().contiguous(),
            "bracket_codes": dp.bracket_codes.detach().to(torch.int8).cpu().contiguous(),
            "scope_open_ids": dp.scope_open_ids.detach().to(torch.int64).cpu().contiguous(),
            "scope_close_ids": dp.scope_close_ids.detach().to(torch.int64).cpu().contiguous(),
            "unit_out_norm_weight": dp.unit_out_norm.weight.detach().float().cpu().contiguous(),
            "unit_out_proj_weight": dp.unit_out_proj.weight.detach().float().cpu().contiguous(),
            "unit_out_proj_bias": dp.unit_out_proj.bias.detach().float().cpu().contiguous(),
        }
        save_file(assets, str(args.out / "v5_assets.safetensors"))
        print(f"[assets] wrote v5_assets.safetensors (adaln {tuple(adaln_table.shape)})", flush=True)

    # 7. Link/copy DiT plan and write model.json
    if "dit" in only:
        dst_dit = args.out / "dit.plan"
        if args.dit_plan.is_file() and not dst_dit.exists():
            try:
                os.link(args.dit_plan, dst_dit)
                print(f"[dit] hardlinked {args.dit_plan} -> {dst_dit}", flush=True)
            except OSError:
                shutil.copy2(args.dit_plan, dst_dit)
                print(f"[dit] copied {args.dit_plan} -> {dst_dit}", flush=True)

    meta = {
        "id": args.out.name,
        "label": "Irodori-TTS v5 Small PDD 4step W8A8",
        "generation": "v5",
        "pdd_steps": pdd_steps if pdd_steps > 0 else 4,
        "precision": "w8a8",
        "max_clip_frames": int(getattr(rt.defaults, "max_clip_frames", 1500)),
        "max_prefix_frames": int(getattr(rt.defaults, "max_prefix_frames", 1500)),
        "min_frames": int(getattr(rt.defaults, "min_frames", 25)),
        "prefix_patch_size": int(model.cfg.prefix_patch_size),
        "norm_eps": float(model.cfg.norm_eps),
        "tokenizer_repo": str(model.cfg.text_tokenizer_repo),
        "sources": [str(args.checkpoint), "dena-ai/Irodori-TTS-v5-Small-PDD-4step"],
        "plan_format": 2,
    }
    (args.out / "model.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] v5 plans ready in {args.out}", flush=True)


if __name__ == "__main__":
    main()
