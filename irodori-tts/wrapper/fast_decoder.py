"""Aratako's fast decoder (``fast-24k``): a small iSTFT decoder for the same DACVAE latents.

``Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder`` (MIT, 9.2M parameters) reads the latents the
full codec reads and has content up to 12 kHz.  The rest of the app works at 48 kHz with 1920 samples per
latent frame, so the inverse STFT here is written at 48 kHz directly: the spectrum is zero-padded, which
interpolates the 24 kHz output exactly (every other sample is the 24 kHz one) without a separate resampler.

- PyTorch / CPU: ``install_torch`` routes ``codec.decode_latent`` through ``FastDecoder``.
- TensorRT: ``ensure_plan`` builds the layers up to the spectrum in FP32 (about 30 s, once);
  ``install_trt`` runs it and does the inverse STFT in PyTorch.

This lives outside trt_codec.py on purpose: that file's digest is part of the other codec plans' cache key,
so editing it would make every user rebuild them.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F
from torch import nn

BOX = Path(__file__).resolve().parents[2]
VARIANT = "fast-24k"
REPO = "Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder"
FORMAT = "semantic-dacvae-fast-decoder"
PRECISION = "fp32_spectrum"
SAMPLE_RATE = 48000
HOP = 1920
# The decoder has no limiter and passes 1.0 on loud lines; above the knee the waveform is bent smoothly to 1.0.
LIMIT_KNEE = 0.9
# FP32 TensorRT against FP32 PyTorch.
MIN_SNR_DB = 40.0
# The plan's scratch is sized for its longest input whatever the line's length (the attention matrices: 320 MB for
# 750 frames), and after an idle release the next line allocates it again (about 10 ms). 320 frames is the longest
# window the v5 runtime asks for (300 + 2 * 10); longer latents are decoded in windows, see _in_windows.
MAX_FRAMES = 320


def weights_path(*, download: bool = True) -> Path:
    os.environ.setdefault("HF_HOME", str(BOX / ".cache" / "huggingface"))
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo_id=REPO, filename="weights.pth", local_files_only=True))
    except Exception:  # noqa: BLE001 - not cached yet
        if not download:
            raise
        return Path(hf_hub_download(repo_id=REPO, filename="weights.pth"))


def soft_limit(audio: torch.Tensor, knee: float = LIMIT_KNEE) -> torch.Tensor:
    """Identity up to ``knee``, then a tanh bend that never passes 1.0 (per sample, so windows still line up)."""
    size = audio.abs()
    bent = knee + (1.0 - knee) * torch.tanh((size - knee) / (1.0 - knee))
    return torch.where(size > knee, torch.copysign(bent, audio), audio)


class FastDecoder(nn.Module):
    """(B, 32, T) latents -> (B, 1, T * 1920) audio at 48 kHz, FP32."""

    def __init__(self, lfm: nn.Module):
        super().__init__()
        ratio, rest = divmod(SAMPLE_RATE, lfm.sample_rate)
        if rest or lfm.samples_per_frame * ratio != HOP:
            raise ValueError(f"fast decoder: unsupported rate {lfm.sample_rate} / {lfm.samples_per_frame}")
        self.lfm, self.ratio = lfm, ratio
        self.n_fft, self.hop = lfm.n_fft * ratio, lfm.hop_length * ratio
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)

    def head(self, latent: torch.Tensor) -> torch.Tensor:
        """(B, T, 32) latents -> (B, 3T, n_fft + 2) log-magnitude and phase. Written to export with a free T."""
        m = self.lfm
        x = m.in_proj(latent)
        x = _repeat(x, m.upsample, 1)
        pos = torch.arange(x.shape[1], device=x.device)
        freqs = pos[:, None].float() * m.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        mask = (pos[:, None] - pos[None, :]).abs() <= m.window
        for layer in m.layers:
            x = layer(x, cos, sin, mask)
        return m.head(m.norm(x))

    def _envelope(self, count: int, size: int, device: torch.device) -> torch.Tensor:
        trim = (self.n_fft - self.hop) // 2
        length = size - 2 * trim
        cache = getattr(self, "_env_cache", None)
        if cache is None:
            cache = self._env_cache = {}
        key = (device, count)
        env = cache.get(key)
        if env is not None:
            return env
        # For n_fft == 4 * hop, the interior Hann-squared overlap-add sum is a constant 1.5.
        if self.n_fft == 4 * self.hop and length > 2 * self.n_fft:
            fold = dict(output_size=(1, size), kernel_size=(1, self.n_fft), stride=(1, self.hop))
            edge_key = (device, "edge")
            edge = cache.get(edge_key)
            if edge is None:
                e_count = max(8, 2 * (self.n_fft // self.hop))
                e_size = (e_count - 1) * self.hop + self.n_fft
                e_fold = dict(output_size=(1, e_size), kernel_size=(1, self.n_fft), stride=(1, self.hop))
                full_e = F.fold(self.window.square().expand(1, e_count, -1).transpose(1, 2), **e_fold)[0, 0, 0]
                full_e = full_e[trim:e_size - trim]
                edge = (full_e[:self.n_fft].contiguous(), full_e[-self.n_fft:].contiguous())
                cache[edge_key] = edge
            env = torch.full((length,), float(edge[0][-1].item()), device=device, dtype=self.window.dtype)
            env[:self.n_fft] = edge[0]
            env[-self.n_fft:] = edge[1]
        else:
            fold = dict(output_size=(1, size), kernel_size=(1, self.n_fft), stride=(1, self.hop))
            env = F.fold(self.window.square().expand(1, count, -1).transpose(1, 2), **fold)[0, 0, 0]
            env = env[trim:size - trim].contiguous()
        if len(cache) > 16:
            cache.clear()
        cache[key] = env
        return env

    def synthesize(self, head: torch.Tensor) -> torch.Tensor:
        """Inverse STFT of ``head`` at 48 kHz, with the framing of ``LFMDecoder._istft``."""
        m = self.lfm
        log_mag, phase = head.float().chunk(2, dim=-1)
        spec = torch.polar(log_mag.clamp(max=m.max_log_magnitude).exp(), phase)
        # irfft reads only the real part of the last bin and counts it once; inside a longer
        # spectrum it stands for a pair, hence the half.
        spec = torch.cat((spec[..., :-1], (spec[..., -1:].real * 0.5).to(spec.dtype)), dim=-1)
        batch, count, bins = spec.shape
        # Pad count to a multiple of 64 and run irfft on contiguous dim=-1 to reuse cuFFT plans.
        fft_rows = 64
        padded = ((count + fft_rows - 1) // fft_rows) * fft_rows if spec.is_cuda else count
        if padded > count:
            spec = F.pad(spec, (0, 0, 0, padded - count))
        frames = torch.fft.irfft(spec, self.n_fft, dim=-1)
        if padded > count:
            frames = frames[:, :count]
        frames = (frames * (self.ratio * self.window)).transpose(1, 2).contiguous()
        size = (count - 1) * self.hop + self.n_fft
        fold = dict(output_size=(1, size), kernel_size=(1, self.n_fft), stride=(1, self.hop))
        audio = F.fold(frames, **fold)[:, 0, 0]
        trim = (self.n_fft - self.hop) // 2
        envelope = self._envelope(count, size, audio.device)
        audio = audio[:, trim:size - trim] / envelope
        return soft_limit(audio.unsqueeze(1) * m.output_gain)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.synthesize(self.head(z.transpose(1, 2).to(self.window.dtype)))


def _repeat(x: torch.Tensor, count: int, dim: int) -> torch.Tensor:
    """``repeat_interleave`` in a form the ONNX exporter keeps dynamic."""
    shape = list(x.shape)
    expand = [-1] * (x.ndim + 1)
    expand[dim + 1] = count
    shape[dim] = shape[dim] * count
    return x.unsqueeze(dim + 1).expand(*expand).reshape(*shape)


def _in_windows(run, latent: torch.Tensor, margin: int, limit: int = MAX_FRAMES) -> torch.Tensor:
    """``run`` (latent -> audio) over windows of at most ``limit`` frames. With ``margin`` at least the decoder's
    receptive field, the result is the one of a single pass."""
    total = latent.shape[1]
    if total <= limit:
        return run(latent)
    step, pieces = limit - 2 * margin, []
    for start in range(0, total, step):
        stop = min(total, start + step)
        low, high = max(0, start - margin), min(total, stop + margin)
        pieces.append(run(latent[:, low:high])[..., (start - low) * HOP:(stop - low) * HOP])
    return torch.cat(pieces, dim=-1)


def load(weights: Path | None = None, device="cpu") -> FastDecoder:
    from vendor.lfm_decoder import LFMDecoder

    payload = torch.load(weights or weights_path(), map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError("fast decoder: 重みファイルの形式が違います")
    if payload.get("version") != 1 or payload["decoder"].get("type") != "lfm":
        raise ValueError("fast decoder: 対応していない版の重みです")
    lfm = LFMDecoder(**payload["decoder"]["config"])
    lfm.load_state_dict(payload["decoder"]["state_dict"])
    return FastDecoder(lfm).float().to(device).eval().requires_grad_(False)


def _check_codec(codec) -> None:
    rate, hop, dim = int(codec.sample_rate), int(codec.model.hop_length), int(codec.latent_dim)
    if (rate, hop, dim) != (SAMPLE_RATE, HOP, 32):
        raise ValueError(f"fast decoder: この codec には使えません（{rate} Hz / {hop} / {dim} 次元）")


def install_torch(runtime) -> None:
    """Route ``codec.decode_latent`` through the fast decoder. It stays in FP32 in a BF16 codec."""
    codec = runtime.codec
    _check_codec(codec)
    decoder = load(device=codec.device)
    codec.model.quantizer.out_proj = nn.Identity()
    codec.model.decoder = decoder  # frees the full decoder

    @torch.inference_mode()
    def decode_latent(latent):
        return decoder(latent.transpose(1, 2).to(codec.device))

    codec.decode_latent = decode_latent
    codec.decoder_variant = VARIANT


# ------------------------------------------------------------------ TensorRT
def cache_identity(weights: Path) -> dict:
    import tensorrt as trt
    import trt_codec

    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    sources = [Path(__file__), Path(__file__).parent / "vendor" / "lfm_decoder.py"]
    return dict(codec=trt_codec._weights_digest(weights, tag=VARIANT), variant=VARIANT, gpu=gpu.name,
                capability=[gpu.major, gpu.minor], device=str(getattr(gpu, "uuid", "")), trt=trt.__version__,
                torch=torch.__version__, cuda=torch.version.cuda, precision=PRECISION,
                max_frames=MAX_FRAMES,
                sources={p.relative_to(BOX).as_posix(): trt_codec.digest(p) for p in sources})


def ensure_plan(progress, log) -> Path:
    """Return a verified plan, building it once per GPU / weights / toolchain (same cache folder as trt_codec)."""
    import trt_codec

    progress(f"TensorRT: codec ({VARIANT}) を確認中", 76)
    weights = weights_path()
    identity = cache_identity(weights)
    cache = BOX / ".cache" / "trt-codec" / trt_codec.cache_key(identity)
    if trt_codec.valid_cache(cache, identity):
        log(f"TensorRT: 対応する codec plan ({VARIANT}) を再利用")
        return cache / trt_codec.PLAN_NAME
    cache.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="build-", dir=cache.parent))
    logfile = work / "build.log"
    log(f"TensorRT codec ({VARIANT}) build log: {logfile}")
    progress(f"TensorRT: codec plan ({VARIANT}) 構築（初回のみ）", 78)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    with logfile.open("w", encoding="utf-8") as output:
        result = subprocess.run([sys.executable, str(Path(__file__)), "--build", str(work), str(weights)],
                                env=env, cwd=BOX, stdout=output, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        lines = [x.strip() for x in logfile.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
        raise RuntimeError(f"TensorRT codec ({VARIANT}) の構築に失敗しました: "
                           f"{lines[-1][:500] if lines else result.returncode}\nログ: {logfile}")
    cache.mkdir(exist_ok=True)
    plan = work / trt_codec.PLAN_NAME
    record = dict(identity=identity, plan_sha256=trt_codec.digest(plan),
                  verification=json.loads((work / "verify.json").read_text(encoding="utf-8")))
    plan.replace(cache / trt_codec.PLAN_NAME)
    marker = work / "ready.json"
    marker.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    marker.replace(cache / "ready.json")
    return cache / trt_codec.PLAN_NAME


def _engine(plan: Path, decoder: FastDecoder):
    import trt_codec

    class FastCodecEngine(trt_codec.CodecEngine):
        """The FP32 plan gives the spectrum ('audio' tensor); PyTorch does the inverse STFT.

        The scratch (about 70 MB) is kept between lines, so a line after a pause does not wait for a new
        allocation; low-VRAM mode allocates it per call like the other codecs.
        """

        scratch = None

        def drop_buffers(self):  # vram_trim calls this when it unloads the plan
            self.scratch = None

        def close(self):
            self.drop_buffers()
            super().close()

        def _scratch(self, shape):
            if self.scratch is None:
                keep = os.environ.get("IRODORI_LOW_VRAM") != "1"
                self.context.set_input_shape("latent", (1, MAX_FRAMES, 32) if keep else shape)
                size = max(1, self.context.update_device_memory_size_for_shapes())
                scratch = torch.empty(size, device="cuda", dtype=torch.uint8)
                if not keep:
                    return scratch
                self.scratch = scratch
            return self.scratch

        def accepts(self, latent):
            return latent.ndim == 3 and latent.shape[0] == 1 and latent.shape[1] >= 1 and latent.shape[2] == 32

        def __call__(self, latent):
            return _in_windows(self._run, latent.to(device="cuda", dtype=torch.float32), decoder.lfm.receptive_field)

        def _run(self, latent):
            latent = latent.contiguous()
            context = self.context
            scratch = self._scratch(tuple(latent.shape))
            if not context.set_input_shape("latent", tuple(latent.shape)):
                raise ValueError(f"latent shape {tuple(latent.shape)} outside codec profile")
            head = torch.empty(tuple(context.get_tensor_shape("audio")), device="cuda", dtype=torch.float32)
            if context.update_device_memory_size_for_shapes() > scratch.numel():
                raise RuntimeError("TensorRT codec needs more scratch than its longest input")
            context.set_device_memory(scratch.data_ptr(), scratch.numel())
            context.set_tensor_address("latent", latent.data_ptr())
            context.set_tensor_address("audio", head.data_ptr())
            if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
                raise RuntimeError("TensorRT codec execution failed")
            return decoder.synthesize(head)

    return FastCodecEngine(plan)


def install_trt(runtime, plan: Path, log=None):
    """Like ``trt_codec.install``. The fallback is the same decoder in PyTorch, so the sound does not change."""
    import trt_codec

    codec = runtime.codec
    _check_codec(codec)
    engine = _engine(plan, load(device="cuda"))
    probe = engine(torch.zeros((1, 2, 32), device="cuda"))
    if tuple(probe.shape) != (1, 1, 2 * HOP):
        raise RuntimeError(f"codec plan output {tuple(probe.shape)} does not match hop {HOP}")
    install_torch(runtime)
    decoder = trt_codec.TrtCodecDecoder(engine, codec.decode_latent, log)
    codec.decode_latent = decoder
    return decoder


def build(work: Path, weights: Path) -> None:
    import tensorrt as trt
    import trt_codec

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    decoder = load(weights, "cuda")

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = decoder

        def forward(self, latent):
            return self.decoder.head(latent)

    onnx_path = work / "fast_decoder.onnx"
    # The attention repeats its key/value heads with repeat_interleave, which the exporter would freeze to one length.
    original = torch.Tensor.repeat_interleave
    torch.Tensor.repeat_interleave = lambda self, count, dim: _repeat(self, count, dim % self.ndim)
    try:
        with torch.inference_mode():
            torch.onnx.export(Head().eval(), torch.zeros(1, 64, 32, device="cuda"), str(onnx_path), dynamo=False,
                              input_names=["latent"], output_names=["audio"], opset_version=18,
                              do_constant_folding=True,
                              dynamic_axes={"latent": {1: "frames"}, "audio": {1: "stft_frames"}})
    finally:
        torch.Tensor.repeat_interleave = original
    print("ONNX_EXPORTED", flush=True)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.builder_optimization_level = 3
    # TensorRT multiplies FP32 matrices in TF32 unless told not to; this decoder is sensitive to precision.
    config.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    profile.set_shape("latent", (1, 1, 32), (1, trt_codec.OPT_FRAMES, 32), (1, MAX_FRAMES, 32))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT returned no codec engine")
    (work / trt_codec.PLAN_NAME).write_bytes(bytes(plan))
    onnx_path.unlink()
    print("PLAN_BUILT", flush=True)

    engine = _engine(work / trt_codec.PLAN_NAME, decoder)
    generator = torch.Generator(device="cuda").manual_seed(1234)
    rows = []
    with torch.inference_mode():
        for frames in (1, 25, 200, MAX_FRAMES, MAX_FRAMES + 1, 750):
            latent = torch.randn((1, frames, 32), device="cuda", generator=generator)
            expected, actual = decoder(latent.transpose(1, 2)), engine(latent)
            if tuple(actual.shape) != (1, 1, frames * HOP) or not torch.isfinite(actual).all():
                raise RuntimeError(f"bad codec output at {frames} frames: {tuple(actual.shape)}")
            rows.append(dict(frames=frames, snr_trt_db=trt_codec._snr(expected, actual)))
            print("VERIFY", json.dumps(rows[-1]), flush=True)
            if rows[-1]["snr_trt_db"] < MIN_SNR_DB:
                raise RuntimeError(f"TensorRT codec differs from PyTorch: {rows[-1]}")
    (work / "verify.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("VERIFIED", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--build":
        raise SystemExit("usage: fast_decoder.py --build WORK_DIR WEIGHTS")
    build(Path(sys.argv[2]), Path(sys.argv[3]))
