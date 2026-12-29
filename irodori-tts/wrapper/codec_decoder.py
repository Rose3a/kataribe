"""Selectable DACVAE vocoder / decoder support (full, DeNA distilled 768 / 384, Aratako fast).

Supports:
- ``w768-48k``: ``dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder`` (768ch, 48 kHz, MIT)
- ``w384-48k``: ``dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder`` (384ch, 48 kHz, MIT)
- ``full`` (default): original 1536ch 48 kHz decoder bundled in ``Aratako/Semantic-DACVAE-Japanese-32dim``
  (the distilled ones lose the top band on high voices, moans and the like, so they are opt-in)
- ``fast-24k``: ``Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder`` (content up to 12 kHz, MIT; fast_decoder.py)

All of them produce 48 kHz waveforms with the same hop length (1920 samples / 25 fps latent),
so they drop cleanly into both v4 and v5 PyTorch / TensorRT runtimes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

BOX = Path(__file__).resolve().parents[2]
DISTILLED_DECODER_REPO = "dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder"
DEFAULT_CODEC_DECODER = "full"
DISTILLED_DECODER_VARIANTS = ("w768-48k", "w384-48k")
FAST_DECODER = "fast-24k"
CODEC_DECODER_CHOICES = ("w768-48k", "w384-48k", "full", FAST_DECODER)
CODEC_DECODER_LABELS = {
    "w768-48k": "蒸留 48kHz 768ch（高速）",
    "w384-48k": "蒸留 48kHz 384ch（最速・省VRAM）",
    "full": "通常版 48kHz フル（既定・1536ch・元 DACVAE）",
    FAST_DECODER: "Fast Decoder 24kHz（読み上げ向け・最速）",
}
_STRIDES = {48000: (12, 10, 8, 2), 24000: (12, 10, 4, 2)}


def normalize_codec_decoder(value: str | None, *, default: str = DEFAULT_CODEC_DECODER) -> str:
    """Validate and normalize a codec decoder choice."""
    if value is None or not str(value).strip():
        return default
    raw = str(value).strip().lower()
    if raw == "orig":
        raw = "full"
    if raw not in CODEC_DECODER_CHOICES:
        raise ValueError(
            f"codec_decoder は {', '.join(CODEC_DECODER_CHOICES)} のいずれかを指定してください（受け取った値: {value!r}）"
        )
    return raw


def is_distilled_decoder(variant: str | None) -> bool:
    return normalize_codec_decoder(variant, default="full") in DISTILLED_DECODER_VARIANTS


def resolve_distilled_decoder_dir(variant: str) -> Path:
    """Return local directory holding ``config.json`` and ``model.safetensors`` for ``variant``."""
    variant = normalize_codec_decoder(variant)
    if variant not in DISTILLED_DECODER_VARIANTS:
        raise ValueError(f"{variant!r} is not a distilled decoder variant")
    os.environ.setdefault("HF_HOME", str(BOX / ".cache" / "huggingface"))
    from huggingface_hub import hf_hub_download

    files = (f"{variant}/config.json", f"{variant}/model.safetensors")
    paths = []
    for filename in files:
        try:
            path = hf_hub_download(
                repo_id=DISTILLED_DECODER_REPO,
                filename=filename,
                local_files_only=True,
            )
        except Exception:  # noqa: BLE001 - not cached yet
            path = hf_hub_download(
                repo_id=DISTILLED_DECODER_REPO,
                filename=filename,
            )
        paths.append(Path(path))
    return paths[1].parent


def distilled_decoder_weights(variant: str) -> Path:
    """Local path to ``model.safetensors`` for a distilled decoder variant."""
    return resolve_distilled_decoder_dir(variant) / "model.safetensors"


_CLASSES = None
_EXTRA_CLASSES: dict = {}
# FP16 の最大値は 65504。Snake の 1/alpha がこれより小さければ Snake も FP16 で回せる。
FP16_SNAKE_LIMIT = 60000.0
LAYOUT_2D_FP16 = "2d_fp16_snake"
LAYOUT_1D_FP32_SNAKE = "1d_fp32_snake"


def _make_classes():
    global _CLASSES
    if _CLASSES is not None:
        return _CLASSES
    import torch
    from torch import nn

    class Snake(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.alpha = nn.Parameter(torch.ones(1, channels, 1))

        def forward(self, x):
            return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).square()

    class SnakeF32(nn.Module):
        """FP32 Snake activation for FP16 TensorRT export (1/alpha can exceed FP16 max)."""

        def __init__(self, snake: Snake):
            super().__init__()
            alpha = snake.alpha.detach().float()
            self.register_buffer("alpha", alpha)
            self.register_buffer("inv", (alpha + 1e-9).reciprocal())

        def forward(self, x):
            xf = x.float()
            return (xf + self.inv * torch.sin(self.alpha * xf).square()).to(x.dtype)

    class SnakeF16(nn.Module):
        """Snake with precomputed 1/alpha, run in FP16 (only when every 1/alpha fits FP16)."""

        def __init__(self, snake: Snake):
            super().__init__()
            alpha = snake.alpha.detach().float()
            self.register_buffer("alpha", alpha)
            self.register_buffer("inv", (alpha + 1e-9).reciprocal())

        def forward(self, x):
            return x + self.inv * torch.sin(self.alpha * x).square()

    class Residual(nn.Module):
        def __init__(self, channels: int, dilation: int):
            super().__init__()
            self.layers = nn.Sequential(
                Snake(channels),
                nn.Conv1d(channels, channels, 7, padding=3 * dilation, dilation=dilation),
                Snake(channels),
                nn.Conv1d(channels, channels, 1),
            )

        def forward(self, x):
            return x + self.layers(x)

    class DistilledDecoder(nn.Module):
        """Decode (B, 32, T) continuous latents into (B, 1, T * hop) audio."""

        def __init__(self, width: int, sample_rate: int):
            super().__init__()
            self.projection = nn.Conv1d(32, 1024, 1)
            self.intro = nn.Conv1d(1024, width, 7, padding=3)
            self.blocks = nn.ModuleList()
            for i, stride in enumerate(_STRIDES[sample_rate]):
                before, after = width // (2**i), width // (2 ** (i + 1))
                self.blocks.append(
                    nn.Sequential(
                        Snake(before),
                        nn.ConvTranspose1d(before, after, 2 * stride, stride=stride, padding=stride // 2),
                        *(Residual(after, d) for d in (1, 3, 9)),
                    )
                )
            last = width // 16
            self.post = nn.Sequential(Snake(last), nn.Conv1d(last, 1, 7, padding=3), nn.Tanh())

        def forward(self, latent):
            x = self.intro(self.projection(latent))
            for block in self.blocks:
                x = block(x)
            return self.post(x)

        @classmethod
        def from_pretrained(cls, directory: str | Path):
            from safetensors.torch import load_file

            directory = Path(directory)
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            decoder = cls(**config)
            decoder.load_state_dict(load_file(str(directory / "model.safetensors")))
            return decoder.eval().requires_grad_(False), config

    class BTD(nn.Module):
        """(B, T, 32) -> (B, 1, samples) wrapper matching DACVAECodec.decode_latent."""

        def __init__(self, decoder):
            super().__init__()
            self.decoder = decoder

        def forward(self, latent):
            return self.decoder(latent.transpose(1, 2).contiguous())

    _CLASSES = (Snake, SnakeF32, Residual, DistilledDecoder, BTD)
    _EXTRA_CLASSES["SnakeF16"] = SnakeF16
    return _CLASSES


def load_distilled_decoder(variant_or_dir: str | Path):
    """Load ``(decoder, config)`` from either a variant name or a local directory/weights path."""
    _, _, _, DistilledDecoder, _ = _make_classes()
    candidate = Path(variant_or_dir)
    if candidate.is_file():
        directory = candidate.parent
    elif candidate.is_dir():
        directory = candidate
    else:
        directory = resolve_distilled_decoder_dir(str(variant_or_dir))
    return DistilledDecoder.from_pretrained(directory)


def _weights_file(variant_or_dir: str | Path) -> Path:
    candidate = Path(variant_or_dir)
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        return candidate / "model.safetensors"
    return distilled_decoder_weights(str(variant_or_dir))


def snake_inverse_max(variant_or_dir: str | Path) -> float:
    """重みの Snake の |1/(alpha + 1e-9)| の最大（safetensors の alpha だけを読む）。"""
    from safetensors import safe_open

    largest = 0.0
    with safe_open(str(_weights_file(variant_or_dir)), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if key.endswith(".alpha"):
                inv = (handle.get_tensor(key).float() + 1e-9).reciprocal().abs().max()
                largest = max(largest, float(inv))
    return largest


def export_layout(variant_or_dir: str | Path) -> str:
    """TensorRT 用の書き出し方。

    1/alpha が FP16 に収まる重み（w768-48k は最大 4.0e4）は、Snake も FP16 にし、最初から高さ 1 の
    Conv2d / ConvTranspose2d で書く（LAYOUT_2D_FP16）。1 次元の畳み込みを TensorRT が 2 次元に直すときの
    並べ替えと、Snake を FP32 で挟むための変換が消え、最適化レベル 5 で Snake が 1 本の kernel にまとまる
    （17.6 秒で 76→32ms、FP32 との SNR は同じ 51dB）。収まらない重み（w384-48k は 1.04e5）は従来どおり。
    """
    return LAYOUT_2D_FP16 if snake_inverse_max(variant_or_dir) < FP16_SNAKE_LIMIT else LAYOUT_1D_FP32_SNAKE


def _to_conv2d(dec):
    """Conv1d / ConvTranspose1d を高さ 1 の 2 次元版に、(1, C, 1) の buffer を (1, C, 1, 1) にする（出力は同じ）。"""
    import torch
    from torch import nn

    for parent in list(dec.modules()):
        for name, conv in list(parent.named_children()):
            if isinstance(conv, nn.Conv1d):
                new = nn.Conv2d(conv.in_channels, conv.out_channels, (1, conv.kernel_size[0]),
                                stride=(1, conv.stride[0]), padding=(0, conv.padding[0]),
                                dilation=(1, conv.dilation[0]), groups=conv.groups, bias=conv.bias is not None)
            elif isinstance(conv, nn.ConvTranspose1d):
                new = nn.ConvTranspose2d(conv.in_channels, conv.out_channels, (1, conv.kernel_size[0]),
                                         stride=(1, conv.stride[0]), padding=(0, conv.padding[0]),
                                         output_padding=(0, conv.output_padding[0]),
                                         dilation=(1, conv.dilation[0]), groups=conv.groups,
                                         bias=conv.bias is not None)
            else:
                continue
            with torch.no_grad():
                new.weight.copy_(conv.weight.unsqueeze(2))
                if conv.bias is not None:
                    new.bias.copy_(conv.bias)
            setattr(parent, name, new.to(device=conv.weight.device, dtype=conv.weight.dtype))
    for module in dec.modules():
        for name, value in list(module.named_buffers(recurse=False)):
            if value.ndim == 3:
                setattr(module, name, value.unsqueeze(2))
        for name, value in list(module.named_parameters(recurse=False)):
            if value.ndim == 3:  # 置き換え前の Snake の alpha
                setattr(module, name, nn.Parameter(value.detach().unsqueeze(2), requires_grad=False))
    return dec


def build_fp16_export_module(variant_or_dir: str | Path, layout: str | None = None):
    """Build an FP16 module accepting (B, T, 32) fp16 latents for TensorRT export.

    layout は export_layout() の値（省略時は重みから決める）。LAYOUT_2D_FP16 は Snake も FP16 の 2 次元版、
    LAYOUT_1D_FP32_SNAKE は Snake だけ FP32 の 1 次元版。どちらも出力は (B, 1, samples)。
    """
    import torch

    Snake, SnakeF32, _, _, _ = _make_classes()
    SnakeF16 = _EXTRA_CLASSES["SnakeF16"]
    layout = layout or export_layout(variant_or_dir)
    dec, cfg = load_distilled_decoder(variant_or_dir)
    if int(cfg.get("sample_rate", 0)) != 48000:
        raise ValueError(f"Only 48 kHz distilled decoders are supported, got {cfg.get('sample_rate')!r}")
    two_d = layout == LAYOUT_2D_FP16
    dec = dec.cuda()
    for parent in list(dec.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, Snake):
                setattr(parent, child_name, (SnakeF16 if two_d else SnakeF32)(child))
    keep = {id(m): (m.alpha.clone(), m.inv.clone()) for m in dec.modules() if isinstance(m, SnakeF32)}
    dec = dec.half()
    for m in dec.modules():
        if isinstance(m, SnakeF32):
            m.alpha, m.inv = keep[id(m)]
    if two_d:
        dec = _to_conv2d(dec)

    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dec = dec

        def forward(self, latent):
            z = latent.transpose(1, 2).to(torch.float16).contiguous()
            if two_d:
                return self.dec(z[:, :, None, :]).squeeze(2).to(torch.float16)
            return self.dec(z).to(torch.float16)

    return Wrap().eval(), cfg


def load_btd_reference(variant_or_dir: str | Path, *, device: str = "cuda", dtype=None):
    """Load a ``(B, T, 32) -> (B, 1, samples)`` distilled decoder reference for verification."""
    _, _, _, _, BTD = _make_classes()
    dec, cfg = load_distilled_decoder(variant_or_dir)
    dec = dec.to(device=device)
    if dtype is not None:
        dec = dec.to(dtype=dtype)
    return BTD(dec).eval(), cfg


def ensure_selected_plan(progress, log):
    """The TensorRT codec plan of the decoder chosen in ``IRODORI_CODEC_DECODER``."""
    if normalize_codec_decoder(os.environ.get("IRODORI_CODEC_DECODER"), default="full") == FAST_DECODER:
        import fast_decoder
        return fast_decoder.ensure_plan(progress, log)
    from trt_codec import ensure_codec_plan
    return ensure_codec_plan(progress, log)


def install_selected_plan(runtime, plan):
    """Route ``runtime.codec.decode_latent`` through the plan ``ensure_selected_plan`` returned."""
    if normalize_codec_decoder(os.environ.get("IRODORI_CODEC_DECODER"), default="full") == FAST_DECODER:
        import fast_decoder
        return fast_decoder.install_trt(runtime, plan)
    import trt_codec
    return trt_codec.install(runtime, plan)


def _install_triton_fast(runtime) -> bool:
    if not str(runtime.codec.device).startswith("cuda"):
        return False
    import triton_v5
    if not triton_v5.supported():  # Triton が無い環境では、カーネルのファイルを読み込めない
        return False
    import triton_fast_decoder
    return triton_fast_decoder.install(runtime)


def install_torch_decoder(runtime, variant: str | None, *, triton: bool = False) -> bool:
    """Swap ``runtime.codec.model.decoder`` to the selected small decoder in PyTorch.

    ``triton`` tries the Triton version of ``fast-24k`` first (win-triton).
    """
    resolved = normalize_codec_decoder(variant, default="full")
    if resolved == "full":
        return False
    if resolved == FAST_DECODER:
        import fast_decoder
        if triton and _install_triton_fast(runtime):
            return True
        fast_decoder.install_torch(runtime)
        return True
    from torch import nn

    dec, cfg = load_distilled_decoder(resolved)
    if int(cfg.get("sample_rate", 0)) != 48000:
        raise ValueError("ランタイムの出力は 48 kHz のため 48 kHz 版デコーダのみ使用できます")
    codec = runtime.codec
    codec.model.quantizer.out_proj = nn.Identity()
    codec.model.decoder = dec.to(device=codec.device, dtype=codec.dtype)
    codec.decoder_variant = resolved
    return True
