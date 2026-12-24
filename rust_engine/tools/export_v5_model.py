"""Make an Irodori-TTS v5 checkpoint (the same file the Python engine loads) runnable by the Rust engine:
a model folder `plans/models/<id>/` the Rust engine finds by itself.

    python -X utf8 tools/export_v5_model.py --model dena-ai/Irodori-TTS-v5-Small-PDD-4step [--plans PLANS]

Steps (``--steps``, all by default):
  onnx    the parts around the DiT, as ONNX (in <onnx>/<id>/, deleted after the build unless --keep-onnx):
            v5_text      transcript encoder (pretrained backbone + projector + mask + text_norm)
            v5_caption   caption backbone + voice and style projectors/norms (two outputs)
            v5_dur       Duration Predictor token blocks (+ token / scope heads, hidden states for bracket units)
            v5_kv_{text,speaker,voice,style}  the 12 blocks' context keys/values
            v5_prefix    preceding-audio encoder + its 12 keys (half rotary) / values
            v5_speaker   reference-latent speaker encoder (+ summary token)
            v5_adaln     adaLN table for any t (the fallback of the exact rows in v5_assets)
  assets  v5_assets.safetensors: exact adaLN rows (torch) for the schedules the editor can ask for, RoPE tables,
          Duration Predictor constants; tokenizer.json with the model's control tokens
  dit     the DiT plan the Python engine uses (trt_v5.ensure_plan: built once, shared), hard-linked as dit.plan
  build   kataribe-rs build-plans <onnx> <model folder> (TensorRT plans of the ONNX parts, on this PC)
  json    model.json

A model exported before the DiT plans went to FP16 keeps running as it is; to move it to the FP16 plan, export
``--steps onnx,assets,dit,build,json --only v5_adaln --onnx <empty folder>`` again (the other parts do not change).

Needs kataribe's venv (torch, tensorrt) and a free GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE_DIR = HERE.parent
BOX = Path(os.environ.get("KATARIBE_HOME") or ENGINE_DIR.parent.parent / "kataribe").resolve()
V5_RUNTIME = BOX / "runtime" / "irodori-v5"
WRAPPER = BOX / "irodori-tts" / "wrapper"
BUILDER = BOX / "irodori-tts" / "bf16-fallback"
PLAN_FORMAT = 1  # the engine's plan_format (main.rs PLAN_FORMAT)
# Steps of the editor (1..80 allowed; the exact adaLN rows cover 1..64 for linear and sway(-1)).
# adaLN tables computed the way the Python engine does per synthesis (V5AdalnPrecompute.table on the schedule's
# t values in one call): bit-exact rows for these step counts; others use the v5_adaln plan.
RF_TABLE_STEPS = {"sway": (4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64), "linear": (8, 16, 32, 40)}
PDD_TABLE_STEPS = (1, 2, 3, 4, 6, 8)
MAX_POS = 3072  # RoPE rows: target_start (<= 1500 history frames) + 1500 target frames

KNOWN = {
    "dena-ai/irodori-tts-v5-small-pdd-2step": ("Irodori-TTS v5 Small PDD（2ステップ蒸留）", "MIT"),
    "dena-ai/irodori-tts-v5-small-pdd-4step": ("Irodori-TTS v5 Small PDD（4ステップ蒸留）", "MIT"),
    "aratako/irodori-tts-v5-small": ("Irodori-TTS v5 Small（フル）", "MIT"),
    "aratako/irodori-tts-v5-small-quantized": ("Irodori-TTS v5 Small 量子化版", "MIT"),
    "aratako/irodori-tts-v5-small-mf": ("Irodori-TTS v5 Small MF（MeanFlow）", "MIT"),
}


def log(msg: str) -> None:
    print(f"[export-v5] {msg}", flush=True)


def setup_paths() -> None:
    os.environ.setdefault("HF_HOME", str(BOX / ".cache" / "huggingface"))
    os.environ.setdefault("IRODORI_HF_HOME", str(BOX / ".cache" / "huggingface"))
    for p in (str(V5_RUNTIME), str(WRAPPER), str(BUILDER)):
        if p not in sys.path:
            sys.path.insert(0, p)


def resolve_checkpoint(model: str) -> Path:
    p = Path(model)
    if p.is_file():
        return p.resolve()
    if (BOX / "models" / model).is_file():
        return (BOX / "models" / model).resolve()
    if (BOX / "models" / model / "model.safetensors").is_file():
        return (BOX / "models" / model / "model.safetensors").resolve()
    from huggingface_hub import try_to_load_from_cache

    parts = model.strip("/").split("/")
    repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
    found = try_to_load_from_cache(repo, f"{sub}/model.safetensors" if sub else "model.safetensors")
    if isinstance(found, str) and Path(found).is_file():
        return Path(found)
    raise SystemExit(f"model not downloaded yet (let the Python engine fetch it once): {model}")


def model_id(model: str) -> str:
    base = model.replace("\\", "/").strip("/")
    if base.endswith("/model.safetensors"):
        base = base[: -len("/model.safetensors")]
    base = re.sub(r"\.safetensors$", "", base)
    return re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")


def safetensors_meta(path: Path) -> tuple[dict, dict]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    meta = header.get("__metadata__") or {}
    return header, meta


# ------------------------------------------------------------------------------------------- export
def export_onnx(mod, args, path: Path, inputs, outputs, dynamic_axes=None, dynamic_shapes=None) -> None:
    import torch

    t0 = time.perf_counter()
    with torch.inference_mode():
        if dynamic_shapes is not None:
            prog = torch.onnx.export(mod, args, input_names=inputs, output_names=outputs,
                                     dynamic_shapes=dynamic_shapes, opset_version=18, dynamo=True,
                                     external_data=False)
            prog.save(str(path))
        else:
            torch.onnx.export(mod, args, str(path), input_names=inputs, output_names=outputs,
                              dynamic_axes=dynamic_axes, opset_version=18, do_constant_folding=True,
                              dynamo=False)
    log(f"{path.name}: {path.stat().st_size / 2**20:.0f} MB ({time.perf_counter() - t0:.1f}s)")


def real_rope_patches(model):
    """The encoders rotate with complex numbers (view_as_complex), which ONNX does not have: the same
    arithmetic on real pairs, with the factors computed the way precompute_freqs_cis does."""
    import torch
    import irodori_tts_v5.encoders as enc

    def apply_real(x, freqs):  # freqs: (S, Dh/2, 2) cos/sin
        cos, sin = freqs[..., 0][None, :, None, :], freqs[..., 1][None, :, None, :]
        pairs = x.float().reshape(*x.shape[:3], -1, 2)
        a, b = pairs[..., 0], pairs[..., 1]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).reshape_as(x).type_as(x)

    def freqs_for(head_dim):
        def f(seq_len, device):
            base = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
            t = torch.arange(seq_len, dtype=torch.float32, device=device)
            ang = t[:, None] * base[None, :]
            return torch.stack((ang.cos(), ang.sin()), dim=-1)
        return f

    saved = (enc.apply_rotary_emb, model.prefix_encoder._rope_freqs, model.speaker_encoder._rope_freqs)
    enc.apply_rotary_emb = apply_real
    model.prefix_encoder._rope_freqs = freqs_for(model.prefix_encoder.head_dim)
    model.speaker_encoder._rope_freqs = freqs_for(model.speaker_encoder.head_dim)

    def restore():
        enc.apply_rotary_emb = saved[0]
        model.prefix_encoder._rope_freqs = saved[1]
        model.speaker_encoder._rope_freqs = saved[2]
    return restore


def export_all(model, cfg, onnx_dir: Path, only: set[str], fp16_from: Path | None = None) -> None:
    import torch
    import torch.nn.functional as F
    from irodori_tts_v5.layers import half_rotary

    dev = "cuda"
    bf = torch.bfloat16
    heads, hd = cfg.num_heads, cfg.model_dim // cfg.num_heads

    if "v5_text" in only:
        class Text(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.backbone, self.enc, self.norm = m.pretrained_text_backbone, m.text_encoder, m.text_norm

            def forward(self, ids, mask):
                safe = mask.clone()
                safe[:, 0] = safe[:, 0] | ~safe.any(1)
                state = self.enc(self.backbone, ids, safe) * mask[:, :, None]
                return self.norm(state)

        seq = torch.export.Dim("seq", min=2, max=1024)
        export_onnx(Text(model).eval(), (torch.ones(1, 32, dtype=torch.long, device=dev),
                                         torch.ones(1, 32, dtype=torch.bool, device=dev)),
                    onnx_dir / "v5_text.onnx", ["ids", "mask"], ["text_state"],
                    dynamic_shapes={"ids": {1: seq}, "mask": {1: seq}})

    if "v5_caption" in only:
        class Caption(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.backbone = m.pretrained_caption_backbone
                self.voice, self.voice_norm = m.caption_encoder, m.caption_norm
                self.style, self.style_norm = m.style_encoder, m.style_norm

            def forward(self, ids, mask):
                safe = mask.clone()
                safe[:, 0] = safe[:, 0] | ~safe.any(1)
                # one backbone pass, then both projectors (each zeroed at masked positions)
                state = self.backbone(ids, safe)
                m = mask[:, :, None]
                return (self.voice_norm(self._proj(self.voice, state, mask) * m),
                        self.style_norm(self._proj(self.style, state, mask) * m))

            @staticmethod
            def _proj(p, state, mask):
                projected = p.projector(state)
                residual = F.silu(p.residual_up(p.residual_norm(state)))
                projected = projected + p.residual_down(residual)
                return projected * mask[:, :, None].to(projected.dtype)

        seq = torch.export.Dim("seq", min=2, max=512)
        export_onnx(Caption(model).eval(), (torch.ones(1, 16, dtype=torch.long, device=dev),
                                            torch.ones(1, 16, dtype=torch.bool, device=dev)),
                    onnx_dir / "v5_caption.onnx", ["ids", "mask"], ["voice_state", "style_state"],
                    dynamic_shapes={"ids": {1: seq}, "mask": {1: seq}})

    if "v5_dur" in only and model.duration_predictor is not None:
        dp = model.duration_predictor

        class Dur(torch.nn.Module):
            def __init__(self, p):
                super().__init__()
                self.p = p

            def forward(self, text_state, speaker_vec, voice_vec, style_vec):
                h = self.p._encode_duration_tokens(text_state, speaker_vec, voice_vec, style_vec)
                logits = self.p.token_out_proj(self.p.token_out_norm(h)).squeeze(-1).float()
                alpha = self.p.scope_rate_out_proj(self.p.scope_rate_norm(h)).squeeze(-1).float()
                return logits, alpha, h

        export_onnx(Dur(dp).eval(), (torch.zeros(1, 32, cfg.text_dim, dtype=bf, device=dev),
                                     torch.zeros(1, cfg.speaker_dim, dtype=bf, device=dev),
                                     torch.zeros(1, cfg.caption_dim, dtype=bf, device=dev),
                                     torch.zeros(1, cfg.caption_dim, dtype=bf, device=dev)),
                    onnx_dir / "v5_dur.onnx", ["text_state", "speaker_vec", "voice_vec", "style_vec"],
                    ["token_logits", "scope_alpha", "h"],
                    dynamic_axes={"text_state": {1: "seq"}, "token_logits": {1: "seq"}, "scope_alpha": {1: "seq"},
                                  "h": {1: "seq"}})

    class KV(torch.nn.Module):
        def __init__(self, m, name):
            super().__init__()
            self.blocks, self.name = m.blocks, name

        def forward(self, state):
            ks, vs = [], []
            for blk in self.blocks:
                a = blk.attention
                wk, wv = getattr(a, "wk_" + self.name), getattr(a, "wv_" + self.name)
                ks.append(a.k_norm(wk(state).unflatten(-1, (heads, hd))))
                vs.append(wv(state).unflatten(-1, (heads, hd)))
            return torch.stack(ks, 0), torch.stack(vs, 0)

    for name, dim in (("text", cfg.text_dim), ("speaker", cfg.speaker_dim), ("voice", cfg.caption_dim),
                      ("style", cfg.caption_dim)):
        stem = f"v5_kv_{name}"
        if stem in only:
            export_onnx(KV(model, name).eval(), (torch.zeros(1, 16, dim, dtype=bf, device=dev),),
                        onnx_dir / f"{stem}.onnx", ["state"], ["k", "v"],
                        dynamic_axes={"state": {0: "batch", 1: "seq"}, "k": {1: "batch", 2: "seq"},
                                      "v": {1: "batch", 2: "seq"}})

    restore = real_rope_patches(model)
    try:
        if "v5_prefix" in only:
            class Prefix(torch.nn.Module):
                """patched prefix (1, P, patch*32) + patch mask (1, P) -> 12 layers of k (half rotary at the
                patches' first frames) and v."""

                def __init__(self, m):
                    super().__init__()
                    self.m = m
                    self.patch = int(m.cfg.prefix_patch_size)

                def forward(self, patched, patch_mask):
                    m = self.m
                    state = m.prefix_norm(m.prefix_encoder(patched, patch_mask))
                    p = patched.shape[1]
                    positions = (torch.arange(p, device=patched.device) * self.patch)[None]
                    ks, vs = [], []
                    for blk in m.blocks:
                        a = blk.attention
                        k = a.k_norm(a.wk_latent(state).unflatten(-1, (heads, hd)))
                        ks.append(half_rotary(k, positions))
                        vs.append(a.wv_latent(state).unflatten(-1, (heads, hd)))
                    return torch.stack(ks, 0), torch.stack(vs, 0)

            patch = int(cfg.prefix_patch_size)
            pdim = torch.export.Dim("patches", min=1, max=512)
            export_onnx(Prefix(model).eval(), (torch.zeros(1, 50, patch * cfg.latent_dim, dtype=bf, device=dev),
                                               torch.ones(1, 50, dtype=torch.bool, device=dev)),
                        onnx_dir / "v5_prefix.onnx", ["patched", "patch_mask"], ["k", "v"],
                        dynamic_shapes={"patched": {1: pdim}, "patch_mask": {1: pdim}})

        if "v5_speaker" in only:
            class Speaker(torch.nn.Module):
                """patched reference latent (1, P, patch*32) + mask -> speaker state (1, 1+P, 768) with the
                masked-mean summary token first (model._encode_speaker)."""

                def __init__(self, m):
                    super().__init__()
                    self.m = m

                def forward(self, patched, patch_mask):
                    m = self.m
                    s = m.speaker_norm(m.speaker_encoder(patched, patch_mask))
                    mask_f = patch_mask.unsqueeze(-1).to(s.dtype)
                    denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
                    mean = (s * mask_f).sum(dim=1, keepdim=True) / denom
                    return torch.cat([mean, s], dim=1)

            sp = int(cfg.speaker_patch_size)
            pdim = torch.export.Dim("patches", min=1, max=512)
            export_onnx(Speaker(model).eval(), (torch.zeros(1, 50, sp * cfg.latent_dim, dtype=bf, device=dev),
                                                torch.ones(1, 50, dtype=torch.bool, device=dev)),
                        onnx_dir / "v5_speaker.onnx", ["patched", "patch_mask"], ["speaker_state"],
                        dynamic_shapes={"patched": {1: pdim}, "patch_mask": {1: pdim}})
    finally:
        restore()

    if "v5_adaln" in only and getattr(model, "delta_cond_module", None) is None:
        cond, wd, wu, bu = adaln_parts(model, fp16_from)
        time_dim = int(cfg.timestep_embed_dim)

        class Adaln(torch.nn.Module):
            def __init__(self, cond, wd, wu, bu):
                super().__init__()
                self.cond = cond
                self.register_buffer("wd", wd)  # (L, 2, 3, R, D)
                self.register_buffer("wu", wu)  # (L, 2, 3, D, R)
                self.register_buffer("bu", bu)  # (L, 2, 3, D)

            def forward(self, t):  # t: (S,) bf16
                half = time_dim // 2
                freqs = 1000.0 * torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device,
                                                                               dtype=torch.float32) / half)
                args = t[:, None].float() * freqs[None, :]
                emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(t.dtype).to(self.wd.dtype)
                c = torch.stack(self.cond(emb).chunk(3, dim=-1), dim=1)  # (S, 3, D)
                sc = F.silu(c)
                h = torch.einsum("spd,lapkd->slapk", sc, self.wd)
                return torch.einsum("slapk,lapdk->slapd", h, self.wu) + self.bu + c[:, None, None]

        export_onnx(Adaln(cond, wd, wu, bu).eval(), (torch.full((8,), 0.5, dtype=bf, device=dev),),
                    onnx_dir / "v5_adaln.onnx", ["t"], ["mod"],
                    dynamic_axes={"t": {0: "steps"}, "mod": {0: "steps"}})


def adaln_parts(model, fp16_from: Path | None):
    """(cond_module, down, up, up bias) the adaLN rows are computed with: the loaded bf16 weights, or for a DiT plan in
    FP16 the ones V5AdalnPrecompute makes from the checkpoint's FP32 weights."""
    import trt_v5

    pre = trt_v5.V5AdalnPrecompute(model, **({"checkpoint": fp16_from} if fp16_from else {}))
    return pre._cond, *pre._weights


def write_assets(rt, model, cfg, out: Path, pdd_steps: int | None, fp16_from: Path | None = None) -> dict:
    import torch
    from safetensors.torch import save_file
    import trt_v5

    assets = {}
    info = {}
    # exact adaLN tables, one per schedule: the torch computation the Python engine does per synthesis
    if getattr(model, "delta_cond_module", None) is None:
        pre = trt_v5.V5AdalnPrecompute(model, **({"checkpoint": fp16_from} if fp16_from else {}))
        tables = []
        for mode, counts in RF_TABLE_STEPS.items():
            for n in counts:
                skip = trt_v5.v5_cfg_zero_skip_steps(n, mode=mode, sway_coeff=-1.0)
                tables.append((f"{mode}{n}", trt_v5.v5_t_schedule(n, mode, -1.0, "cuda")[skip:-1].to(torch.bfloat16)))
        if pdd_steps:
            from irodori_tts_v5.pdd import pdd_schedule
            for n in sorted(set(PDD_TABLE_STEPS) | {pdd_steps}):
                tables.append((f"pdd{n}", pdd_schedule(n, device="cuda")[:-1].to(torch.bfloat16)))
        rows = 0
        for name, tv in tables:
            assets[f"adaln.{name}.t"] = tv.cpu().contiguous()
            assets[f"adaln.{name}.rows"] = pre.table(tv).to(torch.float16 if fp16_from else torch.bfloat16).cpu().contiguous()
            rows += int(tv.shape[0])
        info["adaln_rows"] = rows
        info["adaln_tables"] = [name for name, _ in tables]
        pre.close()
    # RoPE of the DiT (trt_v5._compute_rope): positions 0..MAX_POS-1, float32 on the GPU
    inv = 10000.0 ** (-torch.arange(0, cfg.model_dim // cfg.num_heads, 2, device="cuda", dtype=torch.float32)
                      / (cfg.model_dim // cfg.num_heads))
    angle = torch.arange(MAX_POS, device="cuda").float()[:, None] * inv
    assets["rope_cos"] = angle.cos().cpu().contiguous()
    assets["rope_sin"] = angle.sin().cpu().contiguous()
    dp = model.duration_predictor
    if dp is not None:
        assets["dur.null_speaker"] = dp.null_speaker.detach().to(torch.bfloat16).cpu().contiguous()
        assets["dur.bracket_codes"] = dp.bracket_codes.detach().to(torch.int8).cpu().contiguous()
        assets["dur.scope_open_ids"] = dp.scope_open_ids.detach().to(torch.int64).cpu().contiguous()
        assets["dur.scope_close_ids"] = dp.scope_close_ids.detach().to(torch.int64).cpu().contiguous()
        assets["dur.unit_norm_weight"] = dp.unit_out_norm.weight.detach().to(torch.bfloat16).cpu().contiguous()
        assets["dur.unit_proj_weight"] = dp.unit_out_proj.weight.detach().to(torch.bfloat16).cpu().reshape(-1).contiguous()
        assets["dur.unit_proj_bias"] = dp.unit_out_proj.bias.detach().to(torch.bfloat16).cpu().contiguous()
        info["duration_eps"] = float(dp.unit_out_norm.eps)
    save_file(assets, str(out / "v5_assets.safetensors"))
    log(f"v5_assets.safetensors: {(out / 'v5_assets.safetensors').stat().st_size / 2**20:.0f} MB "
        f"({info.get('adaln_rows', 0)} exact adaLN rows)")
    return info


def write_tokenizer(rt, out: Path) -> None:
    tok = rt.tokenizer.tokenizer
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    meta = {"bos_token_id": tok.bos_token_id, "pad_token_id": rt.tokenizer.pad_token_id,
            "add_bos": bool(rt.tokenizer.add_bos), "vocab_size": len(tok)}
    (out / "tokenizer_meta.json").write_text(json.dumps(meta), encoding="utf-8")


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        log(f"{dst.name}: hard link to {src}")
    except OSError:
        shutil.copy2(src, dst)
        log(f"{dst.name}: copied from {src}")


def fresh(*paths: Path) -> None:
    """Remove outputs before writing them again: an installed engine may hold the same files as hard links, and writing
    in place would change them under it."""
    for p in paths:
        p.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the editor's `model` string (HF repo id or path under models/)")
    ap.add_argument("--plans", type=Path, default=Path(os.environ.get("KATARIBE_RS_PLANS") or
                                                       BOX / ".local" / "rust-engine" / "plans"))
    ap.add_argument("--onnx", type=Path, default=None)
    ap.add_argument("--id", default=None)
    ap.add_argument("--steps", default="onnx,assets,dit,build,json")
    ap.add_argument("--only", default="", help="onnx stems (comma-separated) to export")
    ap.add_argument("--exe", type=Path, default=ENGINE_DIR / "target" / "release" / "kataribe-rs.exe")
    ap.add_argument("--keep-onnx", action="store_true")
    args = ap.parse_args()
    steps = set(args.steps.split(","))

    setup_paths()
    checkpoint = resolve_checkpoint(args.model)
    mid = args.id or model_id(args.model)
    out = args.plans / "models" / mid
    onnx_dir = args.onnx or (ENGINE_DIR / "onnx_models" / mid)
    out.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    os.environ["IRODORI_CHECKPOINT"] = str(checkpoint)
    header, meta = safetensors_meta(checkpoint)
    cfg_json = json.loads(meta.get("config_json") or "{}")
    if "prefix_dim" not in cfg_json:
        raise SystemExit("not an Irodori-TTS v5 checkpoint")
    log(f"{args.model} -> {out}")

    info: dict = {}
    dit_mode = None
    # a DiT plan in FP16 takes FP16 adaLN rows; older kataribe versions only have bf16 plans
    import trt_v5
    fp16_from = checkpoint if trt_v5.plan_mode(checkpoint) in getattr(trt_v5, "FP16_BASE", {}) else None
    if steps & {"onnx", "assets", "dit"}:
        import torch
        import v5_builder as vb
        rt, _ = vb._load_v5_runtime_maybe_dequant_w8a8(allow_w8a8_dequant=True)
        model = rt.model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        bb = getattr(model.pretrained_text_backbone, "backbone", None)
        if bb is not None and hasattr(bb, "config"):
            bb.config.reference_compile = False
        cbb = getattr(model.pretrained_caption_backbone, "backbone", None)
        if cbb is not None and hasattr(cbb, "config"):
            cbb.config.reference_compile = False
        cfg = model.cfg
        pdd_steps = int(getattr(model, "pdd_steps", 0) or 0) or None
        info.update(pdd_steps=pdd_steps, flow=str(cfg.flow_parameterization),
                    max_clip_frames=int(rt.defaults.max_clip_frames),
                    max_prefix_frames=int(rt.defaults.max_prefix_frames),
                    min_frames=int(getattr(rt.defaults, "min_frames", 0) or 0),
                    max_text_len=int(rt.defaults.max_text_len), max_voice_len=int(rt.defaults.max_voice_len),
                    max_style_len=int(rt.defaults.max_style_len),
                    max_ref_seconds=float(rt.defaults.max_ref_seconds or 0.0),
                    prefix_patch_size=int(cfg.prefix_patch_size), speaker_patch_size=int(cfg.speaker_patch_size),
                    speaker_dim=int(cfg.speaker_dim), text_dim=int(cfg.text_dim), caption_dim=int(cfg.caption_dim),
                    model_dim=int(cfg.model_dim), num_heads=int(cfg.num_heads), num_layers=int(cfg.num_layers),
                    latent_dim=int(cfg.latent_dim), duration_hidden_dim=int(cfg.duration_hidden_dim),
                    norm_eps=float(cfg.norm_eps), text_tokenizer_repo=str(cfg.text_tokenizer_repo),
                    has_duration_predictor=model.duration_predictor is not None,
                    sample_rate=int(rt.codec.sample_rate), hop_length=int(rt._hop_length))
        if "onnx" in steps:
            stems = {"v5_text", "v5_caption", "v5_dur", "v5_kv_text", "v5_kv_speaker", "v5_kv_voice", "v5_kv_style",
                     "v5_prefix", "v5_speaker", "v5_adaln"}
            if args.only:
                stems &= set(args.only.split(","))
            export_all(model, cfg, onnx_dir, stems, fp16_from)
        if "assets" in steps:
            fresh(*(out / n for n in ("v5_assets.safetensors", "tokenizer.json", "tokenizer_meta.json")))
            info.update(write_assets(rt, model, cfg, out, pdd_steps, fp16_from))
            write_tokenizer(rt, out)
        del model, rt
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    if "dit" in steps:
        mode = trt_v5.plan_mode(checkpoint)
        plan = trt_v5.ensure_plan(checkpoint, lambda msg, pct=None: log(f"{msg} ({pct}%)"), log)
        dit_mode = Path(plan).stem.replace("v5_", "")
        link_or_copy(Path(plan), out / "dit.plan")
        info["dit_mode"] = dit_mode
        info["dit_source"] = str(plan)
        log(f"DiT plan mode {dit_mode} (requested {mode})")

    if "build" in steps:
        fresh(*(out / f"{p.stem}.plan" for p in onnx_dir.glob("*.onnx")))
        cmd = [str(args.exe), "build-plans", str(onnx_dir), str(out)]
        log("run: " + " ".join(cmd))
        subprocess.run(cmd, check=True, env=dict(os.environ, KATARIBE_HOME=str(BOX)))
        if not args.keep_onnx:
            shutil.rmtree(onnx_dir, ignore_errors=True)

    if "json" in steps:
        old = {}
        if (out / "model.json").exists():
            old = json.loads((out / "model.json").read_text(encoding="utf-8"))
        label, lic = KNOWN.get(args.model.lower(), (None, None))
        is_quant = bool(meta.get("irodori_quantization_json"))
        doc = {**old, **{k: v for k, v in info.items() if v is not None},
               "id": mid, "generation": "v5", "plan_format": PLAN_FORMAT,
               "label": label or old.get("label") or args.model,
               "sources": sorted({args.model, *old.get("sources", [])}),
               "checkpoint_sha": None,
               "precision": "w8a8" if is_quant else "bf16",
               "flow_parameterization": (f"pdd_{info['pdd_steps']}step" if info.get("pdd_steps")
                                         else info.get("flow", old.get("flow_parameterization", "rf_velocity"))),
               "blockwise": True,
               "license": lic or old.get("license"),
               "license_url": (f"https://huggingface.co/{args.model}" if "/" in args.model and not Path(args.model).exists()
                               else old.get("license_url"))}
        if dit_mode:
            doc["dit_mode"] = dit_mode
        doc.pop("checkpoint_sha", None)
        fresh(out / "model.json")
        (out / "model.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"model.json written ({mid})")


if __name__ == "__main__":
    main()
