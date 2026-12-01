"""Rust engine: export the ONNX files that `kataribe-rs build-plans` turns into TensorRT plans on THIS PC.

Run by tools/components.ps1 (install rust) with the kataribe folder's venv (PyTorch), one stage per process:

    python -I -X utf8 tools/rust/export_onnx.py STAGE OUT_DIR [--checkpoint CKPT]

STAGE
  json           model.json of the model (id, label, the editor `model` strings it answers to, precision ...)
  encoders       text / dur / kv / adaln / caption / speaker / prefix ONNX + assets.safetensors (one model)
  dit            the adaLN-precomputed DiT (dit.onnx), by the Python TensorRT setup's own exporter
  codec_decoder  codec_decoder.onnx   (shared by all models)
  codec_encoder  codec_encoder.onnx + codec_encoder.json   (shared; reference audio)
  watermark      watermark.onnx + watermark.json           (shared; SilentCipher)
  voice_latents  voice-design latents as safetensors       (shared)

Derived from the developer tools of the Rust engine (export_encoders.py, export_main_onnx.py,
export_codec_encoder.py, export_watermark.py). Differences: example inputs are made up (no captured
runs), nothing is compared with a captured run, and no TensorRT Python package is needed (build-plans builds).
Prints "STEP <text>" lines the installer shows as progress.
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

# Increase when the export changes (components.ps1 rebuilds the plans when this differs from the installed one).
EXPORT_VERSION = 1

if len(sys.argv) > 1 and sys.argv[1] == "--export-version":
    print(EXPORT_VERSION)
    sys.exit(0)

BOX = Path(os.environ["KATARIBE_HOME"]) if os.environ.get("KATARIBE_HOME") else Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser()
ap.add_argument("stage")
ap.add_argument("out", type=Path)
ap.add_argument("--checkpoint", type=Path)
ap.add_argument("--id")
ap.add_argument("--label")
ap.add_argument("--source", action="append", default=[])
ap.add_argument("--plan-format", default=None)
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)


def step(text):
    print("STEP " + text, flush=True)


def setup_env(checkpoint):
    env = {
        "IRODORI_RUNTIME_DIR": str(BOX / "runtime"),
        "IRODORI_TRT_LAB_DIR": str(BOX / "runtime" / "trt-lab"),
        "IRODORI_HF_HOME": str(BOX / ".cache" / "huggingface"),
        "HF_HOME": str(BOX / ".cache" / "huggingface"),
        "IRODORI_EMBED_DIR": str(BOX / "speakers"),
        "IRODORI_SHOW_TOKENS": "0",
    }
    if checkpoint:
        env["IRODORI_CHECKPOINT"] = str(checkpoint)
    for k, v in env.items():
        os.environ.setdefault(k, v)
    for p in (BOX / "irodori-tts" / "wrapper", BOX / "runtime" / "trt-lab" / "repo"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    meta = h.get("__metadata__", {})
    cfg = json.loads(meta.get("config_json", "{}"))
    quant = json.loads(meta["irodori_quantization_json"]) if meta.get("irodori_quantization_json") else {}
    return meta, cfg, quant


# ---------------------------------------------------------------------------------------------------------------
if args.stage == "json":
    meta, cfg, quant = header(args.checkpoint)
    flow = cfg.get("flow_parameterization") or "rf_velocity"
    if flow != "rf_velocity":
        sys.exit(f"unsupported: flow_parameterization {flow} (only the v4.1 Small family works with the Rust engine)")
    quantization = quant.get("quantization_type")
    if quantization and not quant.get("trt_activation_amax"):
        sys.exit(f"unsupported: quantization {quantization} without TensorRT activation scales")
    blockwise = bool(cfg.get("use_latent_prefix"))
    prefix_seconds = float(meta["blockwise_prefix_seconds"]) if meta.get("blockwise_prefix_seconds") else None
    record = {
        "format": 1, "id": args.id, "label": args.label, "sources": args.source,
        "precision": "w8a8" if quantization else "bf16", "quantization": quantization, "blockwise": blockwise,
        "prefix_seconds": (prefix_seconds or 15.0) if blockwise else 0.0, "flow_parameterization": flow,
        "speaker_dim": cfg.get("speaker_dim"), "speaker_patch_size": cfg.get("speaker_patch_size"),
        "text_tokenizer_repo": cfg.get("text_tokenizer_repo"), "license": "MIT", "license_url": None,
        "checkpoint": args.checkpoint.name,
    }
    if args.plan_format:
        record["plan_format"] = int(args.plan_format)
    record["export_version"] = EXPORT_VERSION
    (args.out / "model.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"precision": record["precision"], "blockwise": blockwise}))
    sys.exit(0)

# ---------------------------------------------------------------------------------------------------------------
if args.stage == "voice_latents":
    import torch
    from safetensors.torch import save_file
    # voice-design latents are torch pickles; the Rust engine reads safetensors copies kept OUTSIDE speakers/
    for pt in (BOX / "speakers").rglob("*.latent.pt"):
        out = args.out / (pt.name[: -len(".pt")] + ".safetensors")
        if not out.exists():
            raw = torch.load(str(pt), map_location="cpu", weights_only=True)
            save_file({"latent": raw.float().contiguous()}, str(out))
            print("converted", out.name, flush=True)
    sys.exit(0)

setup_env(args.checkpoint)

# ---------------------------------------------------------------------------------------------------------------
if args.stage == "dit":
    step("DiT（音声生成モデル本体）をエクスポートしています")
    work = args.out / "dit_work"
    work.mkdir(exist_ok=True)
    label = "fallback_adaln"
    env = os.environ.copy()
    env.update(IRODORI_TRT_WORK_DIR=str(work), IRODORI_TRT_OUTPUT_DIR=str(work), PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    folder = BOX / "irodori-tts" / "bf16-fallback"
    for a in ([str(folder / "adaln_builder.py"), "capture"], [str(folder / "adaln_builder.py"), "export", "--label", label]):
        subprocess.run([sys.executable, *a], env=env, cwd=BOX, check=True)
    shutil.copy2(work / f"{label}.onnx", args.out / "dit.onnx")
    for extra in work.glob(f"{label}.onnx.*"):
        shutil.copy2(extra, args.out / extra.name)
    for data in work.glob("*.data"):
        shutil.copy2(data, args.out / data.name)
    shutil.rmtree(work, ignore_errors=True)
    sys.exit(0)

import torch  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# ---------------------------------------------------------------------------------------------------------------
if args.stage == "codec_decoder":
    step("音声デコーダをエクスポートしています")
    import trt_codec
    weights = trt_codec.codec_weights()
    codec = trt_codec._load_codec(weights, None)
    for module in codec.model.modules():
        if hasattr(module, "weight_g"):
            torch.nn.utils.remove_weight_norm(module)
    model = codec.model.half()
    with torch.inference_mode():
        torch.onnx.export(trt_codec._decoder_module(model),
                          torch.zeros(1, 64, codec.latent_dim, device="cuda", dtype=torch.float16),
                          str(args.out / "codec_decoder.onnx"), dynamo=False, input_names=["latent"],
                          output_names=["audio"], opset_version=18, do_constant_folding=True,
                          dynamic_axes={"latent": {1: "frames"}, "audio": {2: "samples"}})
    sys.exit(0)

# ---------------------------------------------------------------------------------------------------------------
if args.stage == "codec_encoder":
    step("参照音声エンコーダをエクスポートしています")
    import copy
    import trt_codec
    from irodori_tts.codec import DACVAECodec
    from irodori_tts.inference_runtime import RuntimeKey
    weights = trt_codec.codec_weights(RuntimeKey.__dataclass_fields__["codec_repo"].default)
    codec = DACVAECodec.load(repo_id=str(weights), device="cuda", dtype=torch.bfloat16,
                             deterministic_encode=True, deterministic_decode=True)
    model = codec.model
    hop = int(model.hop_length)

    class Enc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = model.encoder
            self.in_proj = model.quantizer.in_proj

        def forward(self, wav):
            mean, _ = self.in_proj(self.encoder(wav)).chunk(2, dim=1)
            return mean.transpose(1, 2)

    enc = Enc().eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    enc32 = copy.deepcopy(enc).float().eval()
    example = model._pad(torch.randn(1, 1, hop * 100, device="cuda", dtype=torch.bfloat16) * 0.1).float()
    with torch.inference_mode():
        torch.onnx.export(enc32, (example,), str(args.out / "codec_encoder.onnx"), input_names=["wav"],
                          output_names=["latent"], opset_version=18, dynamo=False, do_constant_folding=True,
                          dynamic_axes={"wav": {2: "n"}, "latent": {1: "t"}})
    meta_out = {"input_rate": 44100, "hop": hop, "filters": ["high_shelf", "high_pass"]}
    if args.plan_format:
        meta_out["plan_format"] = int(args.plan_format)
    (args.out / "codec_encoder.json").write_text(json.dumps(meta_out), encoding="utf-8")
    sys.exit(0)

# ---------------------------------------------------------------------------------------------------------------
if args.stage == "watermark":
    step("電子透かし（SilentCipher）をエクスポートしています")
    import torchaudio
    from irodori_tts.watermark import IRODORI_WATERMARK_PAYLOAD, SilentCipherWatermarker
    wm = SilentCipherWatermarker(device="cuda")
    assert wm.ready, "SilentCipher is not available"
    m = wm.model
    cfg = m.config
    assert cfg.ensure_negative_message and cfg.utterance_level_normalization and not cfg.frame_level_normalization

    class WmCore(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = m.enc_c.eval()
            self.dec = m.dec_c.eval()
            self.band = int(cfg.message_band_size)
            self.scale = 10 ** (float(cfg.message_sdr) / 20)

        def forward(self, carrier, msg):
            carrier_enc = self.enc(carrier)
            msg_enc = self.enc.transform_message(msg)
            merged = torch.cat((carrier_enc, carrier.repeat(1, 32, 1, 1), msg_enc.repeat(1, 32, 1, 1)), dim=1)
            h = torch.abs(self.dec.main(merged))
            h = torch.cat([h[:, :, :self.band], torch.zeros_like(h[:, :, self.band:])], dim=2)
            h = h / torch.mean(h ** 2, dim=2, keepdim=True) ** 0.5 / self.scale
            h = h * (torch.mean(carrier ** 2, dim=(2, 3), keepdim=True) ** 0.5)
            return torch.nn.functional.relu(carrier - h)

    core = WmCore()
    gen = torch.Generator().manual_seed(1)
    audio = (torch.randn(48000 * 3, generator=gen) * 0.05).to("cuda")  # made-up input: only the shapes matter
    with torch.no_grad():
        y = torchaudio.functional.resample(audio.view(1, -1), orig_freq=48000, new_freq=m.sr).squeeze()
        power = torch.mean(y ** 2)
        yn = y * torch.sqrt(torch.tensor(m.average_energy_VCTK, device="cuda") / power)
        carrier, phase = m.stft.transform(yn.unsqueeze(0).unsqueeze(0).squeeze(1))
        carrier = carrier[:, None]

        def binary_encode(mes):
            bits = "".join("{0:08b}".format(x) for x in mes)
            return [int(bits[i * 2:i * 2 + 2], 2) for i in range(len(bits) // 2)]

        msgs, _ = m.letters_encoding(carrier.shape[3], [binary_encode(IRODORI_WATERMARK_PAYLOAD)])
        msg = torch.tensor(msgs, device="cuda", dtype=torch.float32).unsqueeze(0)
        torch.onnx.export(core, (carrier, msg), str(args.out / "watermark.onnx"), input_names=["carrier", "msg"],
                          output_names=["reconst"], opset_version=18, dynamo=False, do_constant_folding=True,
                          dynamic_axes={"carrier": {3: "t"}, "msg": {3: "t"}, "reconst": {3: "t"}})
    wm_meta = {
        "sr": int(m.sr), "n_fft": int(cfg.N_FFT), "hop": int(cfg.HOP_LENGTH), "average_energy": float(m.average_energy_VCTK),
        "message_dim": int(m.message_dim), "message_len": int(m.message_len), "payload": list(IRODORI_WATERMARK_PAYLOAD),
    }
    if args.plan_format:
        wm_meta["plan_format"] = int(args.plan_format)
    (args.out / "watermark.json").write_text(json.dumps(wm_meta), encoding="utf-8")
    sys.exit(0)

# ---------------------------------------------------------------------------------------------------------------
if args.stage != "encoders":
    sys.exit(f"unknown stage {args.stage}")

import time  # noqa: E402
import types  # noqa: E402

from safetensors.torch import save_file  # noqa: E402

import adaln_pre  # noqa: E402
import tts_cli  # noqa: E402
from irodori_tts import model as model_module  # noqa: E402

step("モデルを読み込んでいます")
_, InferenceRuntime, RuntimeKey, _, _ = tts_cli._import_runtime()
rt = InferenceRuntime.from_key(RuntimeKey(
    checkpoint=str(args.checkpoint), model_device="cuda", model_precision="bf16",
    codec_device="cuda", codec_precision="bf16", codec_deterministic_encode=True,
    codec_deterministic_decode=True, compile_model=False, compile_dynamic=False))
model = rt.model.eval()
for p in model.parameters():
    p.requires_grad_(False)
backbone = model.pretrained_text_backbone
if backbone is not None and hasattr(backbone.backbone, "config"):
    backbone.backbone.config.reference_compile = False
cfg = model.cfg
dev = "cuda"
bf = torch.bfloat16
PREFIX_MAX = 512  # caption slot of the DiT plan


def export(name, module, inputs, input_names, output_names, dynamic, dynamo=False):
    path = args.out / f"{name}.onnx"
    t = time.perf_counter()
    if dynamo:
        # torch.export based exporter (the TorchScript one trips over the HF ModernBERT graph); static shapes
        prog = torch.onnx.export(module, inputs, input_names=input_names, output_names=output_names,
                                 opset_version=18, dynamo=True, external_data=False)
        prog.save(str(path))
    else:
        with torch.inference_mode():
            torch.onnx.export(module, inputs, str(path), input_names=input_names, output_names=output_names,
                              opset_version=18, dynamo=False, dynamic_axes=dynamic, do_constant_folding=True)
    print(f"{name}.onnx: {time.perf_counter() - t:.1f}s", flush=True)


class TextEnc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = model.text_encoder
        self.backbone = model.pretrained_text_backbone
        self.norm = model.text_norm

    def forward(self, ids, mask):
        state = self.enc(ids, mask) if self.backbone is None else self.enc(self.backbone, ids, mask)
        return self.norm(state)


def caption_vec_fp32(self, *, batch_size, device, dtype, caption_state, caption_mask, has_caption):
    """DurationPredictor._caption_vec with the masked mean in fp32 (the bf16 ONNX graph returned NaN with a caption)."""
    null_vec = self.null_caption.to(device=device, dtype=dtype)[None, :].expand(batch_size, -1)
    mask = caption_mask.to(device=device, dtype=torch.bool) & has_caption[:, None]
    mask_f = mask.unsqueeze(-1).float()
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    vec = ((caption_state.float() * mask_f).sum(dim=1) / denom).to(dtype)
    return torch.where(mask.any(dim=1, keepdim=True), vec, null_vec)


class Dur(torch.nn.Module):
    def forward(self, text_state, text_mask, speaker_state, speaker_mask, caption_state, caption_mask,
                duration_features, has_speaker, has_caption, edge_mask, edge_cap_frames):
        return model.predict_duration_log_frames(
            text_state=text_state, text_mask=text_mask, speaker_state=speaker_state, speaker_mask=speaker_mask,
            caption_state=caption_state, caption_mask=caption_mask, duration_features=duration_features,
            has_speaker=has_speaker, has_caption=has_caption, edge_mask=edge_mask, edge_cap_frames=edge_cap_frames,
            return_token_frames=True)


class KV(torch.nn.Module):
    def forward(self, text_state, speaker_state, caption_state):
        cache = model.build_context_kv_cache(text_state=text_state, speaker_state=speaker_state,
                                             caption_state=caption_state)
        return tuple(torch.stack([layer[i] for layer in cache]) for i in range(6))


weights = adaln_pre.stack_weights(model)


class Adaln(torch.nn.Module):
    def forward(self, t):
        return adaln_pre.compute_table(model.cond_module, *weights, model.cfg.timestep_embed_dim, t)


def use_fp32_attention():
    from irodori_tts import attention as attention_module
    import torch.nn.functional as F

    def sdpa_fp32(q, k, v, attn_mask):
        y = F.scaled_dot_product_attention(q.float().transpose(1, 2), k.float().transpose(1, 2),
                                           v.float().transpose(1, 2), attn_mask=attn_mask, is_causal=False)
        return y.transpose(1, 2).to(q.dtype)

    attention_module._sdpa = sdpa_fp32


def real_rope(x, freqs):
    cos, sin = freqs[..., 0][None, :, None, :], freqs[..., 1][None, :, None, :]
    pairs = x.float().reshape(*x.shape[:3], -1, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).reshape_as(x).to(x.dtype)


class PrefixKV(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = model.latent_prefix_encoder
        self.norm = model.prefix_norm
        object.__setattr__(self, "attn", [blk.attention for blk in model.blocks])

    def forward(self, latent, enc_rope, prefix_rope):
        patch = int(model.cfg.speaker_patch_size)
        mask = torch.ones(latent.shape[:2], dtype=torch.bool, device=latent.device)
        seq, mask = model_module.patch_sequence_with_mask(latent, mask, patch)
        self.enc._rope_freqs = lambda n, device: enc_rope
        state = self.norm(self.enc(seq, mask))
        ks, vs = [], []
        for attn in self.attn:
            k, v = attn.project_prefix_kv(state, prefix_rope)
            ks.append(k)
            vs.append(v)
        return torch.stack(ks), torch.stack(vs)


class CaptionEnc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = model.caption_encoder
        self.backbone = model.pretrained_text_backbone
        self.norm = model.caption_norm

    def forward(self, ids, mask):
        state = self.enc(ids, mask) if self.backbone is None else self.enc(self.backbone, ids, mask)
        return self.norm(state)


class SpeakerEnc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = model.speaker_encoder
        self.norm = model.speaker_norm

    def forward(self, latent, enc_rope):
        patch = int(model.cfg.speaker_patch_size)
        mask = torch.ones(latent.shape[:2], dtype=torch.bool, device=latent.device)
        seq, mask = model_module.patch_sequence_with_mask(latent, mask, patch)
        self.enc._rope_freqs = lambda n, device: enc_rope
        state = self.norm(self.enc(seq, mask))
        mean = state.mean(dim=1, keepdim=True)
        return torch.cat([mean, state], dim=1)


def rnd(*shape, dtype=bf):
    return (torch.randn(*shape, device=dev) * 0.1).to(dtype)


def mask_of(length, valid):
    m = torch.zeros(1, length, dtype=torch.bool, device=dev)
    m[:, :valid] = True
    return m


with torch.inference_mode():
    # ---- RoPE tables (constants)
    step("RoPE テーブルを生成しています")
    freq = model._rope_freqs(750, torch.device(dev))
    short = model._rope_freqs(96, torch.device(dev))
    assert torch.equal(short.real, freq.real[:96]) and torch.equal(short.imag, freq.imag[:96]), "RoPE table is not prefix-consistent"
    assets = {"rope_cos": freq.real.float().contiguous().cpu(), "rope_sin": freq.imag.float().contiguous().cpu()}
    patch = int(cfg.speaker_patch_size)
    if model.latent_prefix_encoder is None and model.speaker_encoder is not None:
        enc = model.speaker_encoder._rope_freqs(PREFIX_MAX, torch.device(dev))
        assets["enc_rope"] = torch.stack((enc.real, enc.imag), -1).float().contiguous().cpu()
    if model.latent_prefix_encoder is not None:
        enc = model.latent_prefix_encoder._rope_freqs(PREFIX_MAX, torch.device(dev))
        n = PREFIX_MAX
        positions = (torch.arange(n, device=dev, dtype=torch.float32) - n) * patch + (patch - 1) / 2.0
        pf = model_module.freqs_cis_at(positions, model.head_dim)
        assets.update(enc_rope=torch.stack((enc.real, enc.imag), -1).float().contiguous().cpu(),
                      prefix_rope=torch.stack((pf.real, pf.imag), -1).float().contiguous().cpu())
    save_file(assets, str(args.out / "assets.safetensors"))

    text_dim, speaker_dim = int(cfg.text_dim), int(cfg.speaker_dim)
    caption_dim = int(cfg.caption_dim or cfg.text_dim)
    latent_dim = int(cfg.latent_dim)

    step("テキストエンコーダをエクスポートしています")
    ids = torch.randint(5, 2000, (1, 256), device=dev, dtype=torch.int64)
    export("text", TextEnc(), (ids, mask_of(256, 24)), ["ids", "mask"], ["text_state"], None, dynamo=True)

    step("発話長予測モデルをエクスポートしています")
    dp = model.duration_predictor
    dp._caption_vec = types.MethodType(caption_vec_fp32, dp)
    lc = 512
    f = {
        "text_state": rnd(1, 256, text_dim), "text_mask": mask_of(256, 24),
        "speaker_state": rnd(1, 16, speaker_dim), "speaker_mask": mask_of(16, 16),
        "caption_state": rnd(1, lc, caption_dim), "caption_mask": mask_of(lc, 8),
        "duration_features": torch.zeros(1, int(cfg.duration_aux_dim), device=dev),
        "has_speaker": torch.ones(1, dtype=torch.bool, device=dev), "has_caption": torch.ones(1, dtype=torch.bool, device=dev),
        "edge_mask": torch.zeros(1, 256, dtype=torch.bool, device=dev), "edge_cap_frames": torch.full((1,), 30.0, device=dev),
    }
    f["edge_mask"][:, 0] = True
    f["edge_mask"][:, 23] = True
    names = list(f)
    export("dur", Dur(), tuple(f[n] for n in names), names, ["log_frames", "token_frames"], None)

    step("コンテキスト K/V をエクスポートしています")
    b3 = (rnd(3, 48, text_dim), rnd(3, 16, speaker_dim), rnd(3, 1, caption_dim))
    export("kv", KV(), b3, ["text_state", "speaker_state", "caption_state"], [f"kv_{i}" for i in range(6)],
           {"text_state": {0: "b", 1: "lt"}, "speaker_state": {0: "b", 1: "ls"}, "caption_state": {0: "b", 1: "lc"},
            **{f"kv_{i}": {1: "b", 2: "l"} for i in range(6)}})

    step("タイムステップ調整値（AdaLN）をエクスポートしています")
    steps_t = torch.linspace(1.0, 0.0, 17, device=dev)[:-1].to(bf)
    export("adaln", Adaln(), (steps_t,), ["t"], ["table"], {"t": {0: "s"}, "table": {0: "s"}})

    if model.latent_prefix_encoder is not None or model.speaker_encoder is not None:
        model_module.apply_rotary_emb = real_rope
        use_fp32_attention()
        from irodori_tts import attention as attention_module

        def export_key_mask_attention(q, k, v, key_mask):
            if key_mask is None:
                return attention_module._sdpa(q, k, v, None)
            first = key_mask[:, :1] | ~key_mask.any(dim=1, keepdim=True)
            safe = torch.cat([first, key_mask[:, 1:]], dim=1)
            return attention_module._sdpa(q, k, v, safe[:, None, None, :])

        model_module.prefix_key_mask_attention = export_key_mask_attention
        enc_tab = assets["enc_rope"].to(dev)

    if model.latent_prefix_encoder is not None:
        step("前発話コンテキスト（prefix）をエクスポートしています")
        pre_tab = assets["prefix_rope"].to(dev)
        frames = (375 // patch) * patch
        n = frames // patch
        lat, er, pr = rnd(1, frames, latent_dim), enc_tab[:n], pre_tab[PREFIX_MAX - n:]
        export("prefix", PrefixKV(), (lat, er, pr), ["latent", "enc_rope", "prefix_rope"], ["k", "v"],
               {"latent": {1: "p"}, "enc_rope": {0: "n"}, "prefix_rope": {0: "n"}, "k": {2: "n"}, "v": {2: "n"}})

    if model.caption_encoder is not None:
        step("キャプションエンコーダをエクスポートしています")
        cids = torch.randint(5, 2000, (1, 512), device=dev, dtype=torch.int64)
        export("caption", CaptionEnc(), (cids, mask_of(512, 12)), ["ids", "mask"], ["caption_state"], None, dynamo=True)

    if model.speaker_encoder is not None:
        step("参照音声の話者エンコーダをエクスポートしています")
        n = 94
        lat = rnd(1, n * patch, latent_dim)
        export("speaker", SpeakerEnc(), (lat, enc_tab[:n]), ["latent", "enc_rope"], ["speaker_state"],
               {"latent": {1: "p"}, "enc_rope": {0: "n"}, "speaker_state": {1: "s"}})
print("done", flush=True)
