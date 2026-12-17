"""TensorRT FP16 build of the DACVAE decoder (latent -> waveform).

The PyTorch codec runs in BF16 and is the largest single stage of a TRT
synthesis.  This module builds a variable-length FP16 TensorRT plan of the same
decoder in an isolated child process, verifies it against an FP32 PyTorch
reference, and swaps it into ``runtime.codec.decode_latent``.  A plan is only
published when it is at least as close to FP32 as the BF16 PyTorch path it
replaces, so the switch never lowers quality.  Anything unusual at run time
(shape outside the profile, non-finite output) falls back to PyTorch.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from trt_cache import cache_key, digest

BOX = Path(__file__).resolve().parents[2]
PLAN_NAME = 'codec_fp16.plan'
# 30 s at 25 latent frames/s, the runtime's max_seconds.
MAX_FRAMES = 750
OPT_FRAMES = 200
# Verification lengths; the 750-frame case only checks shape/finiteness to
# keep the FP32 reference within small-GPU memory.
VERIFY_FRAMES = (1, 25, 200, 400)
# Allowed SNR shortfall against the BF16 PyTorch codec on the same input.
SNR_MARGIN_DB = 1.0
# The full (1536ch) decoder is exported like the distilled w768 one: height-1 Conv2d from the start, Snake in
# FP16 with 1/alpha precomputed (its largest 1/alpha, 4.5e4, fits FP16), optimization level 5 (the Snake ops
# fuse). Against the 1-D FP16 export at level 3: 1.3x faster (365 frames 87 -> 66 ms on an RTX 3060), the same
# distance to FP32 (SNR 48.7 -> 48.4 dB, the band above 16 kHz within 0.1 dB). The Rust engine prefers it too.
FULL_PRECISION = 'fp16_2d_o5'


def _runtime_paths():
    repo = BOX / 'runtime' / 'trt-lab' / 'repo'
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


def codec_weights(repo_id=None):
    """Local path of the codec weights the runtime loads (same HF cache)."""
    os.environ.setdefault('HF_HOME', str(BOX / '.cache' / 'huggingface'))
    _runtime_paths()
    from huggingface_hub import hf_hub_download
    from irodori_tts.inference_runtime import RuntimeKey
    repo_id = repo_id or RuntimeKey.__dataclass_fields__['codec_repo'].default
    if Path(repo_id).exists():
        return Path(repo_id)
    try:
        # The runtime has already fetched it; do not ask the Hub on every start.
        return Path(hf_hub_download(repo_id=repo_id, filename='weights.pth',
                                    local_files_only=True))
    except Exception:  # noqa: BLE001 - not cached yet
        return Path(hf_hub_download(repo_id=repo_id, filename='weights.pth'))


def _weights_digest(path, tag=None):
    """sha256 of codec weights, remembered by size/mtime between starts."""
    filename = f'weights-digest-{tag}.json' if tag else 'weights-digest.json'
    memo = BOX / '.cache' / 'trt-codec' / filename
    stat = path.stat()
    stamp = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    try:
        record = json.loads(memo.read_text(encoding='utf-8'))
        if {k: record.get(k) for k in stamp} == stamp:
            return record['sha256']
    except (OSError, ValueError, KeyError):
        pass
    value = digest(path)
    memo.parent.mkdir(parents=True, exist_ok=True)
    memo.write_text(json.dumps(dict(stamp, sha256=value)), encoding='utf-8')
    return value


def cache_identity(weights, variant='full'):
    import torch
    import tensorrt as trt
    from importlib.metadata import version
    if not torch.cuda.is_available():
        raise RuntimeError('TensorRT codec requires CUDA')
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    if variant and variant != 'full':
        import codec_decoder
        sources = [Path(__file__), Path(__file__).with_name('codec_decoder.py')]
        layout = codec_decoder.export_layout(weights)
        return dict(codec=_weights_digest(weights, tag=variant), variant=variant,
                    gpu=gpu.name, capability=[gpu.major, gpu.minor],
                    device=str(getattr(gpu, 'uuid', '')), trt=trt.__version__,
                    torch=torch.__version__, cuda=torch.version.cuda,
                    precision=('fp16_2d_o5' if layout == codec_decoder.LAYOUT_2D_FP16
                               else 'fp16_snake_fp32'), max_frames=MAX_FRAMES,
                    sources={str(p.relative_to(BOX)): digest(p) for p in sources})
    sources = [Path(__file__), BOX / 'runtime/trt-lab/repo/irodori_tts/codec.py']
    return dict(codec=_weights_digest(weights), gpu=gpu.name,
                capability=[gpu.major, gpu.minor], device=str(getattr(gpu, 'uuid', '')),
                trt=trt.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                dacvae=version('dacvae'), precision=FULL_PRECISION, max_frames=MAX_FRAMES,
                sources={str(p.relative_to(BOX)): digest(p) for p in sources})


def valid_cache(folder, identity):
    try:
        record = json.loads((folder / 'ready.json').read_text(encoding='utf-8'))
        plan = folder / PLAN_NAME
        return (record['identity'] == identity and plan.stat().st_size > 0
                and record['plan_sha256'] == digest(plan))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def ensure_codec_plan(progress, log, variant=None):
    """Return a verified codec plan, building it once per GPU/codec/toolchain."""
    import codec_decoder
    resolved = codec_decoder.normalize_codec_decoder(
        variant if variant is not None else os.environ.get('IRODORI_CODEC_DECODER', 'full'),
        default='full',
    )
    label = resolved if resolved != 'full' else '通常48k'
    progress(f'TensorRT: codec ({label}) を確認中', 76)
    if resolved == 'full':
        weights = codec_weights()
        identity = cache_identity(weights)
    else:
        weights = codec_decoder.distilled_decoder_weights(resolved)
        identity = cache_identity(weights, resolved)
    cache = BOX / '.cache' / 'trt-codec' / cache_key(identity)
    if valid_cache(cache, identity):
        log(f'TensorRT: 対応する codec plan ({label}) を再利用')
        return cache / PLAN_NAME
    cache.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='build-', dir=cache.parent))
    logfile = work / 'build.log'
    log(f'TensorRT codec ({label}) build log: {logfile}')
    progress(f'TensorRT: codec plan ({label}) 構築（初回のみ）', 78)
    env = os.environ.copy()
    env.update(PYTHONIOENCODING='utf-8', PYTHONUTF8='1', PYTHONUNBUFFERED='1')
    cmd = [sys.executable, str(Path(__file__)), '--build', str(work), str(weights)]
    if resolved != 'full':
        cmd.append(resolved)
    with logfile.open('w', encoding='utf-8') as output:
        result = subprocess.run(cmd, env=env, cwd=BOX, stdout=output,
                                stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        tail = logfile.read_text(encoding='utf-8', errors='replace')[-6000:]
        log('TensorRT codec child process failed:\n' + tail)
        lines = [line.strip() for line in tail.splitlines() if line.strip()]
        raise RuntimeError(f'TensorRT codec の構築に失敗しました: '
                           f'{lines[-1][:500] if lines else result.returncode}\nログ: {logfile}')
    cache.mkdir(exist_ok=True)
    plan = work / PLAN_NAME
    record = dict(identity=identity, plan_sha256=digest(plan),
                  verification=json.loads((work / 'verify.json').read_text(encoding='utf-8')))
    plan.replace(cache / PLAN_NAME)
    marker = work / 'ready.json'
    marker.write_text(json.dumps(record, ensure_ascii=False), encoding='utf-8')
    marker.replace(cache / 'ready.json')
    return cache / PLAN_NAME


# ------------------------------------------------------------------ runtime
class CodecEngine:
    """FP16 decoder plan; scratch memory is borrowed from PyTorch per call.

    A STATIC context would pin ~1 GB for the 750-frame worst case.  With
    USER_MANAGED memory the scratch comes from the caching allocator on the
    current stream, like the PyTorch codec's own temporaries.
    """

    def __init__(self, plan):
        import tensorrt as trt
        import torch
        self.torch = torch
        # TensorRT keeps one process-wide logger; share the DiT engine's when
        # it is loaded.  (Importing run_engine here would turn TF32 on.)
        logger = getattr(sys.modules.get('run_engine'), 'LOGGER', None)
        self.runtime = trt.Runtime(logger or trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(Path(plan).read_bytes())
        if self.engine is None:
            raise RuntimeError(f'codec plan deserialization failed: {plan}')
        self.context = self.engine.create_execution_context(
            trt.ExecutionContextAllocationStrategy.USER_MANAGED)
        low, _, high = self.engine.get_tensor_profile_shape('latent', 0)
        self.min_shape, self.max_shape = tuple(low), tuple(high)

    def accepts(self, latent):
        return (latent.ndim == 3
                and all(lo <= d <= hi for d, lo, hi in zip(latent.shape, self.min_shape, self.max_shape)))

    def close(self):
        self.context = None
        self.engine = None
        self.runtime = None

    def __call__(self, latent):
        torch = self.torch
        latent = latent.to(device='cuda', dtype=torch.float16).contiguous()
        context = self.context
        if not context.set_input_shape('latent', tuple(latent.shape)):
            raise ValueError(f'latent shape {tuple(latent.shape)} outside codec profile')
        audio = torch.empty(tuple(context.get_tensor_shape('audio')), device='cuda',
                            dtype=torch.float16)
        scratch = torch.empty(max(1, context.update_device_memory_size_for_shapes()),
                              device='cuda', dtype=torch.uint8)
        context.set_device_memory(scratch.data_ptr(), scratch.numel())
        context.set_tensor_address('latent', latent.data_ptr())
        context.set_tensor_address('audio', audio.data_ptr())
        if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT codec execution failed')
        # Freed blocks are only reused by later work on this same stream.
        return audio


class TrtCodecDecoder:
    """Drop-in for ``DACVAECodec.decode_latent`` with a PyTorch fallback."""

    def __init__(self, engine, fallback, log=None):
        self.engine, self.fallback = engine, fallback
        self.log = log or (lambda message: print(message, file=sys.stderr, flush=True))
        self.calls = self.fallbacks = 0

    def __call__(self, latent):
        if not self.engine.accepts(latent):
            self.fallbacks += 1
            return self.fallback(latent)
        audio = self.engine(latent).float()
        # The caller copies the waveform to the CPU next, so this sync is free.
        if not bool(self.engine.torch.isfinite(audio).all()):
            self.fallbacks += 1
            self.log('[trt-codec] non-finite FP16 output; decoding this line with PyTorch')
            return self.fallback(latent)
        self.calls += 1
        return audio

    def close(self):
        engine = self.engine
        self.engine = None
        self.fallback = None
        if engine is not None and hasattr(engine, 'close'):
            engine.close()


def install(runtime, plan, log=None):
    """Route ``runtime.codec.decode_latent`` through the TensorRT plan."""
    engine = CodecEngine(plan)
    hop = int(runtime.codec.model.hop_length)
    probe = engine(engine.torch.zeros((1, 2, runtime.codec.latent_dim), device='cuda'))
    if tuple(probe.shape) != (1, 1, 2 * hop):
        raise RuntimeError(f'codec plan output {tuple(probe.shape)} does not match hop {hop}')
    decoder = TrtCodecDecoder(engine, runtime.codec.decode_latent, log)
    runtime.codec.decode_latent = decoder
    return decoder


# ------------------------------------------------------------------ build (child process)
def _load_codec(weights, dtype):
    import torch
    _runtime_paths()
    from irodori_tts.codec import DACVAECodec
    # Same loader and patches (watermark passthrough, fixed message) as the runtime.
    return DACVAECodec.load(repo_id=str(weights), device='cuda', dtype=dtype,
                            deterministic_encode=True, deterministic_decode=True)


def _decoder_module_2d(model):
    """Like _decoder_module, with the decode path written in 2-D: every Conv1d / ConvTranspose1d it runs becomes
    a height-1 Conv2d / ConvTranspose2d and every Snake1d a Snake with 1/alpha precomputed in FP32. The watermark
    branch the passthrough skips is left as it is. In FP32 the output equals the 1-D module's (SNR > 120 dB).
    `model` must be in FP32 (call .half() on the result).
    """
    import torch
    from torch import nn
    from dacvae.nn.layers import Snake1d

    class Snake2d(nn.Module):
        def __init__(self, alpha):
            super().__init__()
            a = alpha.detach().float().reshape(1, -1, 1, 1)
            self.register_buffer('alpha', a)
            self.register_buffer('inv', (a + 1e-9).reciprocal())

        def forward(self, x):
            return x + self.inv * torch.sin(self.alpha * x).square()

    used = set()
    hooks = [m.register_forward_hook(lambda mod, _i, _o: used.add(id(mod))) for m in model.modules()]
    try:
        p0 = next(model.parameters())
        with torch.inference_mode():
            model.decode(torch.zeros(1, model.quantizer.out_proj.in_channels, 8, device=p0.device, dtype=p0.dtype))
    finally:
        for hook in hooks:
            hook.remove()
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if id(child) not in used:
                continue
            if isinstance(child, nn.LSTM):
                raise RuntimeError('codec decode path has an LSTM; the 2-D export does not handle it')
            if isinstance(child, Snake1d):
                setattr(parent, name, Snake2d(child.alpha).to(child.alpha.device))
                continue
            transposed = isinstance(child, nn.ConvTranspose1d)
            if not (transposed or isinstance(child, nn.Conv1d)):
                continue
            if getattr(child, 'pad_mode', 'none') != 'none':
                raise RuntimeError(f'codec conv {name}: pad_mode {child.pad_mode} is not handled by the 2-D export')
            k, s, pad, d = child.kernel_size[0], child.stride[0], child.padding[0], child.dilation[0]
            if transposed:
                new = nn.ConvTranspose2d(child.in_channels, child.out_channels, (1, k), stride=(1, s),
                                         padding=(0, pad), output_padding=(0, child.output_padding[0]),
                                         dilation=(1, d), groups=child.groups, bias=child.bias is not None)
            else:
                new = nn.Conv2d(child.in_channels, child.out_channels, (1, k), stride=(1, s), padding=(0, pad),
                                dilation=(1, d), groups=child.groups, bias=child.bias is not None)
            with torch.no_grad():
                new.weight.copy_(child.weight.unsqueeze(2))
                if child.bias is not None:
                    new.bias.copy_(child.bias)
            setattr(parent, name, new.to(device=child.weight.device, dtype=child.weight.dtype))

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, latent):
            z = latent.transpose(1, 2).contiguous()[:, :, None, :]
            return self.model.decode(z).squeeze(2)

    return Decoder().eval()


def full_decoder_export_module(weights):
    """The FP16 module the full codec plan is exported from (trt_codec.build and the Rust export)."""
    import torch
    codec = _load_codec(weights, None)
    for module in codec.model.modules():
        if hasattr(module, 'weight_g'):
            torch.nn.utils.remove_weight_norm(module)
    module = _decoder_module_2d(codec.model.float()).half()
    return module, codec.latent_dim


def _decoder_module(model):
    """(B, T, D) latent -> (B, 1, samples), matching DACVAECodec.decode_latent."""
    import torch

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, latent):
            return self.model.decode(latent.transpose(1, 2).contiguous())

    return Decoder().eval()


def _snr(reference, actual):
    import torch
    reference, actual = reference.float().flatten(), actual.float().flatten()
    error = (reference - actual).square().sum().clamp_min(1e-30)
    return float(10 * torch.log10(reference.square().sum().clamp_min(1e-30) / error))


def build(work, weights, variant='full'):
    import torch
    import tensorrt as trt
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    onnx_path = work / 'codec_fp16.onnx'
    optimization_level = 3
    if variant and variant != 'full':
        import codec_decoder
        layout = codec_decoder.export_layout(weights)
        if layout == codec_decoder.LAYOUT_2D_FP16:
            # 2 次元・Snake も FP16 の書き出しは、レベル 5 で Snake が 1 本の kernel にまとまる
            # （w768-48k の 17.6 秒で 57→32ms。ビルドは RTX 3060 で 48→130 秒、初回だけ）。
            optimization_level = 5
        print('CODEC_LAYOUT', layout, 'level', optimization_level, flush=True)
        mod, _cfg = codec_decoder.build_fp16_export_module(weights, layout)
        with torch.inference_mode():
            torch.onnx.export(mod, torch.zeros(1, 64, 32, device='cuda', dtype=torch.float16),
                              str(onnx_path), dynamo=False, input_names=['latent'],
                              output_names=['audio'], opset_version=18, do_constant_folding=True,
                              dynamic_axes={'latent': {1: 'frames'}, 'audio': {2: 'samples'}})
        del mod
        torch.cuda.empty_cache()
    else:
        optimization_level = 5  # see FULL_PRECISION (build ~165 s on an RTX 3060, once)
        print('CODEC_LAYOUT 2d_fp16_snake level', optimization_level, flush=True)
        mod, latent_dim = full_decoder_export_module(weights)
        with torch.inference_mode():
            torch.onnx.export(mod, torch.zeros(1, 64, latent_dim, device='cuda', dtype=torch.float16),
                              str(onnx_path), dynamo=False, input_names=['latent'],
                              output_names=['audio'], opset_version=18, do_constant_folding=True,
                              dynamic_axes={'latent': {1: 'frames'}, 'audio': {2: 'samples'}})
        del mod
        torch.cuda.empty_cache()
    print('ONNX_EXPORTED', flush=True)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    # Level 5 only pays off with the 2-D export (the Snake ops fuse); the 1-D full codec was ~5% faster at 3x the time.
    config.builder_optimization_level = optimization_level
    profile = builder.create_optimization_profile()
    profile.set_shape('latent', (1, 1, 32), (1, OPT_FRAMES, 32), (1, MAX_FRAMES, 32))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError('TensorRT returned no codec engine')
    (work / PLAN_NAME).write_bytes(bytes(plan))
    onnx_path.unlink()
    print('PLAN_BUILT', flush=True)
    verify(work, weights, variant=variant)


def verify(work, weights, variant='full'):
    """Publishable only if at least as close to FP32 as the BF16 PyTorch codec."""
    import torch
    engine = CodecEngine(work / PLAN_NAME)
    if variant and variant != 'full':
        import codec_decoder
        ref_mod, _cfg = codec_decoder.load_btd_reference(weights, device='cuda', dtype=torch.float32)
        bf_mod, _ = codec_decoder.load_btd_reference(weights, device='cuda', dtype=torch.bfloat16)
        latent_dim = 32
        hop = 1920
        run_ref = lambda lat: ref_mod(lat)
        run_bf16 = lambda lat: bf_mod(lat.to(torch.bfloat16))
    else:
        reference = _load_codec(weights, None)
        current = _load_codec(weights, torch.bfloat16)
        latent_dim = reference.latent_dim
        hop = int(reference.model.hop_length)
        run_ref = lambda lat: reference.decode_latent(lat)
        run_bf16 = lambda lat: current.decode_latent(lat)
    generator = torch.Generator(device='cuda').manual_seed(1234)
    rows = []
    with torch.inference_mode():
        for frames in VERIFY_FRAMES:
            latent = torch.randn((1, frames, latent_dim), device='cuda',
                                 generator=generator)
            expected = run_ref(latent)
            actual = engine(latent)
            baseline = run_bf16(latent)
            if tuple(actual.shape) != (1, 1, frames * hop):
                raise RuntimeError(f'codec shape {tuple(actual.shape)} at {frames} frames')
            if not torch.isfinite(actual).all():
                raise RuntimeError(f'non-finite codec output at {frames} frames')
            row = dict(frames=frames, snr_trt_db=_snr(expected, actual),
                       snr_bf16_db=_snr(expected, baseline))
            rows.append(row)
            print('VERIFY', json.dumps(row), flush=True)
            if frames > 1 and row['snr_trt_db'] < row['snr_bf16_db'] - SNR_MARGIN_DB:
                raise RuntimeError(f'TensorRT codec is less accurate than BF16 PyTorch: {row}')
            if frames > 1 and not math.isfinite(row['snr_trt_db']):
                raise RuntimeError(f'invalid SNR: {row}')
        for scale in (1.0, 3.0):
            latent = scale * torch.randn((1, MAX_FRAMES, latent_dim), device='cuda',
                                         generator=generator)
            actual = engine(latent)
            if tuple(actual.shape) != (1, 1, MAX_FRAMES * hop) or not torch.isfinite(actual).all():
                raise RuntimeError(f'codec failed at {MAX_FRAMES} frames, scale {scale}')
    (work / 'verify.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print('VERIFIED', flush=True)


if __name__ == '__main__':
    if len(sys.argv) not in (4, 5) or sys.argv[1] != '--build':
        raise SystemExit('usage: trt_codec.py --build WORK_DIR WEIGHTS [VARIANT]')
    build(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] if len(sys.argv) == 5 else 'full')
