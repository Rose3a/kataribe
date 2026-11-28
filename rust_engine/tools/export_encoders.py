"""Stage 2: export what still runs in PyTorch on the TRT path to TensorRT plans, so the Rust engine
needs no PyTorch at all. One-time build step (like trt_setup); the runtime only loads the plans.

    [KATARIBE_CKPT=<model.safetensors>] python -I export_encoders.py OUT_DIR [--capture CAPTURE_DIR] [--only text,dur,kv,adaln]
      (KATARIBE_CKPT: make the plans of another v4.1 Small family checkpoint; the capture folders only give example
       inputs, so their "vs_capture" comparisons are meaningful just for the checkpoint they were captured with)

Plans (STRONGLY_TYPED, ONNX opset 18, like bf16-fallback/fallback_bf16.py):
  text.plan  : ids (1,256) i64, mask (1,256) bool -> text_state (1,256,512) bf16
               (text_norm(text_encoder(pretrained backbone)) as in encode_conditions)
  dur.plan   : duration predictor (token_sum) -> log_frames (1,) f32, token_frames (1,256) f32
  kv.plan    : text/speaker/caption states (B, L, D) -> kv_0..kv_5 (12, B, L, 20, 64) bf16
  adaln.plan : t (S,) bf16 -> mod table (S, 12, 2, 3, 1280) bf16
assets.safetensors: rope_cos/rope_sin (750, 32) f32 (the DiT's RoPE table, a constant).
Each plan is checked against PyTorch on the captured lines.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.setup_env()

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--capture", type=Path, default=common.HERE / "capture")
ap.add_argument("--only", default="text,dur,kv,adaln,prefix,caption,speaker")
ap.add_argument("--caption-capture", type=Path, default=common.HERE / "cap_caption")
ap.add_argument("--voice-capture", type=Path, default=common.HERE / "cap_voice")
ap.add_argument("--chain-capture", type=Path, default=common.HERE / "capture_chain")
ap.add_argument("--voice-latents", type=Path, default=None, help="where the voice-design latents are converted to (default OUT/voice_latents)")
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
only = set(args.only.split(","))

import torch  # noqa: E402
import tensorrt as trt  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

import tts_cli  # noqa: E402

_, InferenceRuntime, RuntimeKey, _, _ = tts_cli._import_runtime()
import adaln_pre  # noqa: E402

t0 = time.perf_counter()
rt = InferenceRuntime.from_key(RuntimeKey(
    checkpoint=str(common.CKPT), model_device="cuda", model_precision="bf16",
    codec_device="cuda", codec_precision="bf16", codec_deterministic_encode=True,
    codec_deterministic_decode=True, compile_model=False, compile_dynamic=False))
model = rt.model.eval()
for p in model.parameters():
    p.requires_grad_(False)  # PretrainedTextBackbone turns grads on for training
print(f"model loaded in {time.perf_counter() - t0:.1f}s", flush=True)
backbone = model.pretrained_text_backbone
if backbone is not None and hasattr(backbone.backbone, "config"):
    backbone.backbone.config.reference_compile = False  # no torch.compile inside the traced graph
print("text encoder:", type(model.text_encoder).__name__, type(backbone).__name__ if backbone is not None else None,
      getattr(getattr(backbone, "backbone", None), "config", None).__class__.__name__,
      "attn:", getattr(getattr(getattr(backbone, "backbone", None), "config", None), "_attn_implementation", None),
      flush=True)
print("duration architecture:", getattr(model.duration_predictor, "duration_architecture", None), flush=True)
caps = sorted(args.capture.glob("line*.safetensors"))
captured = [load_file(str(p), device="cuda") for p in caps]
LOGGER = trt.Logger(trt.Logger.WARNING)
report = {}


def as_bool(t):
    return t.to(torch.bool)


class TextEnc(torch.nn.Module):
    # The pieces are registered as submodules so their weights become ONNX initializers.
    def __init__(self):
        super().__init__()
        self.enc = model.text_encoder
        self.backbone = model.pretrained_text_backbone
        self.norm = model.text_norm

    def forward(self, ids, mask):
        if self.backbone is None:
            state = self.enc(ids, mask)
        else:
            state = self.enc(self.backbone, ids, mask)
        return self.norm(state)


def caption_vec_fp32(self, *, batch_size, device, dtype, caption_state, caption_mask, has_caption):
    """DurationPredictor._caption_vec with the masked mean in fp32 (PyTorch accumulates bf16 sums in fp32;
    the bf16 ONNX graph returned NaN with a caption)."""
    null_vec = self.null_caption.to(device=device, dtype=dtype)[None, :].expand(batch_size, -1)
    mask = caption_mask.to(device=device, dtype=torch.bool) & has_caption[:, None]
    mask_f = mask.unsqueeze(-1).float()
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    vec = ((caption_state.float() * mask_f).sum(dim=1) / denom).to(dtype)
    return torch.where(mask.any(dim=1, keepdim=True), vec, null_vec)


class Dur(torch.nn.Module):
    def forward(self, text_state, text_mask, speaker_state, speaker_mask, caption_state, caption_mask,
                duration_features, has_speaker, has_caption, edge_mask, edge_cap_frames):
        log_frames, token_frames = model.predict_duration_log_frames(
            text_state=text_state, text_mask=text_mask, speaker_state=speaker_state, speaker_mask=speaker_mask,
            caption_state=caption_state, caption_mask=caption_mask, duration_features=duration_features,
            has_speaker=has_speaker, has_caption=has_caption, edge_mask=edge_mask, edge_cap_frames=edge_cap_frames,
            return_token_frames=True)
        return log_frames, token_frames


class KV(torch.nn.Module):
    def forward(self, text_state, speaker_state, caption_state):
        cache = model.build_context_kv_cache(text_state=text_state, speaker_state=speaker_state,
                                             caption_state=caption_state)
        return tuple(torch.stack([layer[i] for layer in cache]) for i in range(6))


weights = adaln_pre.stack_weights(model)


from irodori_tts import model as model_module  # noqa: E402
PREFIX_MAX = 512  # caption slot of the DiT plan


def use_fp32_attention():
    """PyTorch's SDPA kernels accumulate the scores and softmax in fp32; a bf16 ONNX graph would not
    (the speaker encoder drifted 2-12% with 25-94 tokens). Compute attention in fp32 in the exported graph."""
    from irodori_tts import attention as attention_module
    import torch.nn.functional as F

    def sdpa_fp32(q, k, v, attn_mask):
        y = F.scaled_dot_product_attention(q.float().transpose(1, 2), k.float().transpose(1, 2),
                                           v.float().transpose(1, 2), attn_mask=attn_mask, is_causal=False)
        return y.transpose(1, 2).to(q.dtype)

    attention_module._sdpa = sdpa_fp32


def real_rope(x, freqs):
    """apply_rotary_emb without complex numbers; freqs is (S, D/2, 2) = (cos, sin)."""
    cos, sin = freqs[..., 0][None, :, None, :], freqs[..., 1][None, :, None, :]
    pairs = x.float().reshape(*x.shape[:3], -1, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).reshape_as(x).to(x.dtype)


class PrefixKV(torch.nn.Module):
    """blockwise prefix: latent (1, P, 32) -> encode_prefix -> every layer's project_prefix_kv.
    RoPE tables come in as inputs (assets.safetensors) so the graph has no complex numbers."""

    def __init__(self):
        super().__init__()
        self.enc = model.latent_prefix_encoder
        self.norm = model.prefix_norm
        # referenced, not registered: the DiT layers hold torchao W8A8 weights that tracing cannot walk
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
    """caption_norm(caption_encoder(shared backbone, ids, mask)) as in encode_conditions (strength is applied outside)."""

    def __init__(self):
        super().__init__()
        self.enc = model.caption_encoder
        self.backbone = model.pretrained_text_backbone
        self.norm = model.caption_norm

    def forward(self, ids, mask):
        if self.backbone is None:
            state = self.enc(ids, mask)
        else:
            state = self.enc(self.backbone, ids, mask)
        return self.norm(state)


class SpeakerEnc(torch.nn.Module):
    """Reference latent (1, L, 32) -> speaker state (1, 1 + L/patch, D): speaker_encoder, speaker_norm and the
    prepended masked-mean token (encode_conditions with ref_latent; the mask is all ones)."""

    def __init__(self):
        super().__init__()
        # bf16 with fp32 attention: 1.4% from PyTorch at 94 tokens. A full fp32 copy was no closer (1.3%:
        # that is the bf16 rounding of PyTorch itself) and doubles the plan, so it is not used.
        self.enc = model.speaker_encoder
        self.norm = model.speaker_norm

    def forward(self, latent, enc_rope):
        patch = int(model.cfg.speaker_patch_size)
        mask = torch.ones(latent.shape[:2], dtype=torch.bool, device=latent.device)
        seq, mask = model_module.patch_sequence_with_mask(latent, mask, patch)
        self.enc._rope_freqs = lambda n, device: enc_rope
        state = self.norm(self.enc(seq, mask))
        mean = state.mean(dim=1, keepdim=True)  # every position is valid
        return torch.cat([mean, state], dim=1)


class Adaln(torch.nn.Module):
    def forward(self, t):
        return adaln_pre.compute_table(model.cond_module, *weights, model.cfg.timestep_embed_dim, t)


def build(name, module, inputs, input_names, output_names, dynamic, profile, dynamo=False):
    onnx_path = args.out / f"{name}.onnx"
    plan_path = args.out / f"{name}.plan"
    t = time.perf_counter()
    if dynamo:
        # torch.export based exporter (the TorchScript one trips over the HF ModernBERT graph);
        # static shapes only, which is what the text encoder uses (ids/mask padded to 256)
        prog = torch.onnx.export(module, inputs, input_names=input_names, output_names=output_names,
                                 opset_version=18, dynamo=True, external_data=False)
        prog.save(str(onnx_path))
    else:
        with torch.inference_mode():
            torch.onnx.export(module, inputs, str(onnx_path), input_names=input_names, output_names=output_names,
                              opset_version=18, dynamo=False, dynamic_axes=dynamic, do_constant_folding=True)
    t_export = time.perf_counter() - t
    builder = trt.Builder(LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.builder_optimization_level = 3
    prof = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        n = network.get_input(i).name
        prof.set_shape(n, *profile[n])
    config.add_optimization_profile(prof)
    t = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"{name}: TensorRT returned no engine")
    plan_path.write_bytes(bytes(plan))
    print(f"{name}: export {t_export:.1f}s, build {time.perf_counter() - t:.1f}s, "
          f"plan {plan_path.stat().st_size / 2**20:.0f} MB", flush=True)
    return plan_path


def run_plan(plan_path, feeds, out_names):
    rt_ = trt.Runtime(LOGGER)
    eng = rt_.deserialize_cuda_engine(plan_path.read_bytes())
    ctx = eng.create_execution_context()
    keep = []
    for n, x in feeds.items():
        x = x.contiguous()
        keep.append(x)
        ctx.set_input_shape(n, tuple(x.shape))
        ctx.set_tensor_address(n, x.data_ptr())
    dmap = {trt.bfloat16: torch.bfloat16, trt.float32: torch.float32, trt.float16: torch.float16}
    outs = {}
    for n in out_names:
        o = torch.empty(tuple(ctx.get_tensor_shape(n)), device="cuda", dtype=dmap[eng.get_tensor_dtype(n)])
        ctx.set_tensor_address(n, o.data_ptr())
        outs[n] = o
    stream = torch.cuda.current_stream()
    assert ctx.execute_async_v3(stream.cuda_stream)
    torch.cuda.synchronize()
    return outs


def compare(ref, got):
    ref, got = ref.float().flatten(), got.float().flatten()
    err = (ref - got)
    rel = (err.norm() / ref.norm().clamp_min(1e-12)).item()
    return {"rel_rmse": round(rel, 6), "max_abs": round(err.abs().max().item(), 6),
            "identical": bool(torch.equal(ref, got))}


with torch.inference_mode():
    # ---- RoPE table (constant)
    freq = model._rope_freqs(750, torch.device("cuda"))
    short = model._rope_freqs(96, torch.device("cuda"))
    assert torch.equal(short.real, freq.real[:96]) and torch.equal(short.imag, freq.imag[:96]), \
        "RoPE table is not prefix-consistent"
    assets = {"rope_cos": freq.real.float().contiguous().cpu(), "rope_sin": freq.imag.float().contiguous().cpu()}
    if model.latent_prefix_encoder is None and model.speaker_encoder is not None:
        # no blockwise prefix: only the speaker encoder's RoPE table (reference audio / voice-design latents)
        enc = model.speaker_encoder._rope_freqs(PREFIX_MAX, torch.device("cuda"))
        assets["enc_rope"] = torch.stack((enc.real, enc.imag), -1).float().contiguous().cpu()
        print("no prefix encoder: enc rope", tuple(assets["enc_rope"].shape), flush=True)
    if model.latent_prefix_encoder is not None:
        # encoder RoPE for positions 0.. and the prefix positions of encode_prefix for the longest prefix
        # (a shorter prefix uses the last n rows: positions (k - n) * patch + (patch - 1) / 2)
        patch = int(model.cfg.speaker_patch_size)
        enc = model.latent_prefix_encoder._rope_freqs(PREFIX_MAX, torch.device("cuda"))
        n = PREFIX_MAX
        positions = (torch.arange(n, device="cuda", dtype=torch.float32) - n) * patch + (patch - 1) / 2.0
        pf = model_module.freqs_cis_at(positions, model.head_dim)
        check = model_module.freqs_cis_at((torch.arange(29, device="cuda", dtype=torch.float32) - 29) * patch
                                          + (patch - 1) / 2.0, model.head_dim)
        assert torch.equal(check, pf[-29:]), "prefix RoPE is not suffix-consistent"
        assets.update(enc_rope=torch.stack((enc.real, enc.imag), -1).float().contiguous().cpu(),
                      prefix_rope=torch.stack((pf.real, pf.imag), -1).float().contiguous().cpu())
        print("prefix: speaker_patch_size", patch, "enc rope", tuple(assets["enc_rope"].shape),
              "prefix rope", tuple(assets["prefix_rope"].shape), flush=True)
    save_file(assets, str(args.out / "assets.safetensors"))

    if "text" in only:
        c = captured[0]
        ids, mask = c["text_ids"], as_bool(c["text_mask_ids"])
        build("text", TextEnc(), (ids, mask), ["ids", "mask"], ["text_state"], None,
              {"ids": [(1, 256)] * 3, "mask": [(1, 256)] * 3}, dynamo=True)
        rows = []
        for c in captured:
            ref = TextEnc()(c["text_ids"], as_bool(c["text_mask_ids"]))
            got = run_plan(args.out / "text.plan", {"ids": c["text_ids"], "mask": as_bool(c["text_mask_ids"])},
                           ["text_state"])["text_state"]
            rows.append({"vs_torch_now": compare(ref, got), "vs_capture": compare(c["enc.text_state"], got),
                         "torch_now_vs_capture": compare(c["enc.text_state"], ref)})
        report["text"] = rows
        print("text", json.dumps(rows), flush=True)

    if "dur" in only:
        c = captured[0]
        names = ["text_state", "text_mask", "speaker_state", "speaker_mask", "caption_state", "caption_mask",
                 "duration_features", "has_speaker", "has_caption", "edge_mask", "edge_cap_frames"]

        def feeds(c):
            out = {}
            for n in names:
                x = c[f"dur.in.{n}"]
                out[n] = as_bool(x) if f"dur.in.{n}" in BOOLS else x
            return out

        BOOLS = {f"dur.in.{n}" for n in ("text_mask", "speaker_mask", "caption_mask", "has_speaker", "has_caption",
                                         "edge_mask")}
        import types
        dp = model.duration_predictor
        dp._caption_vec = types.MethodType(caption_vec_fp32, dp)
        # trace with a caption so the caption branch is exercised; check with and without one
        cap_dir = args.caption_capture
        cap_lines = ([load_file(str(p), device="cuda") for p in sorted(cap_dir.glob("line*.safetensors"))]
                     if cap_dir.exists() else [])
        f0 = feeds(cap_lines[0] if cap_lines else c)
        build("dur", Dur(), tuple(f0[n] for n in names), names, ["log_frames", "token_frames"], None,
              {n: [tuple(f0[n].shape)] * 3 for n in names})
        with torch.inference_mode():
            ref = Dur()(*(f0[n] for n in names))
        got = run_plan(args.out / "dur.plan", f0, ["log_frames", "token_frames"])
        print("dur traced example: torch", ref[0].tolist(), "plan", got["log_frames"].tolist(), flush=True)
        rows = []
        for c in captured + cap_lines:
            f = feeds(c)
            got = run_plan(args.out / "dur.plan", f, ["log_frames", "token_frames"])
            frames_ref = torch.expm1(c["dur.out"]).mean().item()
            frames_got = torch.expm1(got["log_frames"]).mean().item()
            rows.append({"log_frames": compare(c["dur.out"], got["log_frames"]),
                         "token_frames": compare(c["dur.token_frames"], got["token_frames"]),
                         "frames_capture": frames_ref, "frames_plan": frames_got,
                         "latent_steps_capture": round(frames_ref), "latent_steps_plan": round(frames_got)})
        report["dur"] = rows
        print("dur", json.dumps(rows), flush=True)

    if "kv" in only:
        c = captured[1]
        b3 = (c["enc.text_state"].repeat(3, 1, 1), c["enc.speaker_state"].repeat(3, 1, 1),
              c["enc.caption_state"][:, :1].repeat(3, 1, 1))
        build("kv", KV(), b3, ["text_state", "speaker_state", "caption_state"], [f"kv_{i}" for i in range(6)],
              {"text_state": {0: "b", 1: "lt"}, "speaker_state": {0: "b", 1: "ls"}, "caption_state": {0: "b", 1: "lc"},
               **{f"kv_{i}": {1: "b", 2: "l"} for i in range(6)}},
              {"text_state": [(1, 1, 512), (3, 48, 512), (3, 256, 512)],
               "speaker_state": [(1, 1, 768), (3, 16, 768), (3, 192, 768)],
               "caption_state": [(1, 1, 512), (3, 1, 512), (3, 512, 512)]})
        rows = []
        for c in captured:
            # compact lengths as run_engine.inputs_from(compact=True): text up to the last valid token
            lt = int(as_bool(c["enc.text_mask"]).any(0).nonzero()[-1].item()) + 1
            ts, ss = c["enc.text_state"][:, :lt], c["enc.speaker_state"]
            zt, zs = torch.zeros_like(ts), torch.zeros_like(ss)
            cap = torch.zeros((1, 1, 512), device="cuda", dtype=ts.dtype)
            for b, (tt, st) in {1: (ts, ss), 3: (torch.cat([ts, zt, ts]), torch.cat([ss, ss, zs]))}.items():
                got = run_plan(args.out / "kv.plan", {"text_state": tt, "speaker_state": st,
                                                       "caption_state": cap.repeat(b, 1, 1)},
                               [f"kv_{i}" for i in range(6)])
                rows.append({"batch": b, **{f"kv_{i}": compare(c[f"b{b}.kv_{i}"], got[f"kv_{i}"])
                                            for i in range(6)}})
        report["kv"] = rows
        print("kv", json.dumps(rows), flush=True)

    if "adaln" in only:
        c = captured[0]
        steps = c["t_schedule"][:-1].to(torch.bfloat16)
        build("adaln", Adaln(), (steps,), ["t"], ["table"], {"t": {0: "s"}, "table": {0: "s"}},
              {"t": [(1,), (16,), (64,)]})
        got = run_plan(args.out / "adaln.plan", {"t": steps}, ["table"])["table"]
        report["adaln"] = compare(c["adaln_table"], got)
        print("adaln", json.dumps(report["adaln"]), flush=True)

    if "prefix" in only and model.latent_prefix_encoder is not None:
        model_module.apply_rotary_emb = real_rope
        use_fp32_attention()
        from irodori_tts import attention as attention_module

        def export_key_mask_attention(q, k, v, key_mask):
            # attention.prefix_key_mask_attention's SDPA path without the in-place |= (not exportable)
            if key_mask is None:
                return attention_module._sdpa(q, k, v, None)
            first = key_mask[:, :1] | ~key_mask.any(dim=1, keepdim=True)
            safe = torch.cat([first, key_mask[:, 1:]], dim=1)
            return attention_module._sdpa(q, k, v, safe[:, None, None, :])

        model_module.prefix_key_mask_attention = export_key_mask_attention
        patch = int(model.cfg.speaker_patch_size)
        enc_tab = assets["enc_rope"].cuda()
        pre_tab = assets["prefix_rope"].cuda()
        chained = [load_file(str(p), device="cuda") for p in sorted(args.chain_capture.glob("line*.safetensors"))]
        chained = [c for c in chained if "prefix_latent" in c]
        prefix_seconds = 15.0
        limit = int(prefix_seconds * 25)

        def prefix_inputs(latent):
            frames = (min(latent.shape[0], limit) // patch) * patch
            lat = latent[-frames:][None].to(torch.bfloat16)
            n = frames // patch
            return lat, enc_tab[:n], pre_tab[PREFIX_MAX - n:]

        lat, er, pr = prefix_inputs(chained[-1]["prefix_latent"])
        build("prefix", PrefixKV(), (lat, er, pr), ["latent", "enc_rope", "prefix_rope"], ["k", "v"],
              {"latent": {1: "p"}, "enc_rope": {0: "n"}, "prefix_rope": {0: "n"}, "k": {2: "n"}, "v": {2: "n"}},
              {"latent": [(1, patch, 32), (1, 200, 32), (1, PREFIX_MAX * patch, 32)],
               "enc_rope": [(1,) + tuple(er.shape[1:]), (50,) + tuple(er.shape[1:]), (PREFIX_MAX,) + tuple(er.shape[1:])],
               "prefix_rope": [(1,) + tuple(pr.shape[1:]), (50,) + tuple(pr.shape[1:]), (PREFIX_MAX,) + tuple(pr.shape[1:])]})
        rows = []
        for c in chained:
            lat, er, pr = prefix_inputs(c["prefix_latent"])
            got = run_plan(args.out / "prefix.plan", {"latent": lat, "enc_rope": er, "prefix_rope": pr}, ["k", "v"])
            # the capture's caption slot is [caption (1), prefix (n)] after _PrefixToCaption
            rows.append({"n": int(er.shape[0]), "k": compare(c["b1.kv_4"][:, :, 1:], got["k"]),
                         "v": compare(c["b1.kv_5"][:, :, 1:], got["v"]),
                         "caption_part_zero": bool((c["b1.kv_4"][:, :, :1] == 0).all())})
        report["prefix"] = rows
        print("prefix", json.dumps(rows), flush=True)

    if "caption" in only and model.caption_encoder is not None and args.caption_capture.exists():
        c = load_file(str(sorted(args.caption_capture.glob("line*.safetensors"))[0]), device="cuda")
        ids, mask = c["caption_ids"], as_bool(c["caption_mask_ids"])
        build("caption", CaptionEnc(), (ids, mask), ["ids", "mask"], ["caption_state"], None,
              {"ids": [tuple(ids.shape)] * 3, "mask": [tuple(mask.shape)] * 3}, dynamo=True)
        got = run_plan(args.out / "caption.plan", {"ids": ids, "mask": mask}, ["caption_state"])["caption_state"]
        report["caption"] = compare(c["enc.caption_state"], got)
        print("caption", json.dumps(report["caption"]), flush=True)

    if "speaker" in only and model.speaker_encoder is not None and args.voice_capture.exists():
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
        patch = int(model.cfg.speaker_patch_size)
        enc_tab = assets["enc_rope"].cuda()
        c = load_file(str(sorted(args.voice_capture.glob("line*.safetensors"))[0]), device="cuda")
        lat = c["ref_latent"].to(torch.bfloat16)
        n = lat.shape[1] // patch
        build("speaker", SpeakerEnc(), (lat, enc_tab[:n]), ["latent", "enc_rope"], ["speaker_state"],
              {"latent": {1: "p"}, "enc_rope": {0: "n"}, "speaker_state": {1: "s"}},
              {"latent": [(1, patch, 32), (1, 200, 32), (1, PREFIX_MAX * patch, 32)],
               "enc_rope": [(1,) + tuple(enc_tab.shape[1:]), (50,) + tuple(enc_tab.shape[1:]),
                            (PREFIX_MAX,) + tuple(enc_tab.shape[1:])]})
        got = run_plan(args.out / "speaker.plan", {"latent": lat, "enc_rope": enc_tab[:n]}, ["speaker_state"])["speaker_state"]
        report["speaker"] = compare(c["enc.speaker_state"], got)
        print("speaker", json.dumps(report["speaker"]), flush=True)

    # voice-design latents are torch pickles; the Rust build reads safetensors copies kept OUTSIDE speakers/
    # (SpeakerCassette lists every *.safetensors there as a speaker, which would shift the style ids)
    latent_dir = args.voice_latents or args.out / "voice_latents"
    latent_dir.mkdir(exist_ok=True)
    for pt in (common.BOX / "speakers").rglob("*.latent.pt"):
        out = latent_dir / (pt.name[: -len(".pt")] + ".safetensors")
        if not out.exists():
            raw = torch.load(str(pt), map_location="cpu", weights_only=True)
            save_file({"latent": raw.float().contiguous()}, str(out))
            print("converted", out.name, tuple(raw.shape), flush=True)

(args.out / "export_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
print("done", flush=True)
