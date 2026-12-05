from __future__ import annotations

import gc
import hashlib
import json
import math
import secrets
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torchaudio
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors_file

from .codec import DACVAECodec, patchify_latent, unpatchify_latent
from .config import ModelConfig, merge_dataclass_overrides
from .duration import build_duration_features
from .lora import checkpoint_state_uses_lora, is_lora_adapter_dir, load_lora_adapter
from .meanflow import EncodedConditions, sample_euler_meanflow
from .model import TextToLatentRFDiT
from .quantization import (
    is_torchao_quantized_state_dict,
    parse_quantization_metadata,
    unflatten_quantized_state_dict,
)
from .rf import sample_euler_rf_cfg
from .speaker_inversion import (
    load_speaker_inversion_payload,
    speaker_inversion_batch_tensors,
)
from .text_normalization import normalize_text
from .tokenizer import PretrainedTextTokenizer
from .watermark import SilentCipherWatermarker


def _is_mps_available() -> bool:
    backends = getattr(torch, "backends", None)
    if backends is None or not hasattr(backends, "mps"):
        return False
    return bool(torch.backends.mps.is_available())


def _is_xpu_available() -> bool:
    try:
        return bool(torch.xpu.is_available())
    except AttributeError:
        return False


def resolve_runtime_device(device: str | torch.device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cpu":
        return resolved
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA device requested but torch.cuda.is_available() is False.")
        return resolved
    if resolved.type == "mps":
        if resolved.index is not None:
            raise ValueError("MPS device index is not supported. Use 'mps'.")
        if not _is_mps_available():
            raise ValueError("MPS device requested but torch.backends.mps.is_available() is False.")
        return torch.device("mps")
    if resolved.type == "xpu":
        if resolved.index is not None:
            raise ValueError("XPU device index is not supported. Use 'xpu'.")
        if not _is_xpu_available():
            raise ValueError("XPU device requested but torch.xpu.is_available() is False.")
        return torch.device("xpu")
    raise ValueError(
        f"Unsupported inference device={resolved!s}. Expected one of: cpu, cuda, mps, xpu."
    )


def list_available_runtime_devices() -> list[str]:
    devices: list[str] = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if _is_mps_available():
        devices.append("mps")
    if _is_xpu_available():
        devices.append("xpu")
    devices.append("cpu")
    return devices


def default_runtime_device() -> str:
    return list_available_runtime_devices()[0]


def list_available_runtime_precisions(device: str | torch.device) -> list[str]:
    resolved = resolve_runtime_device(device)
    if resolved.type in ("cuda", "xpu"):
        return ["fp32", "bf16"]
    return ["fp32"]


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "synchronize"):
            mps.synchronize()
    elif device.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and hasattr(xpu, "synchronize"):
            xpu.synchronize()


def _sync_devices(*devices: torch.device) -> None:
    seen: set[tuple[str, int | None]] = set()
    for device in devices:
        key = (device.type, device.index)
        if key in seen:
            continue
        _sync_device(device)
        seen.add(key)


def _measure_start(device: torch.device, *extra_devices: torch.device) -> float:
    _sync_devices(device, *extra_devices)
    return time.perf_counter()


def _measure_end(device: torch.device, t0: float, *extra_devices: torch.device) -> float:
    _sync_devices(device, *extra_devices)
    return time.perf_counter() - t0


def _coerce_latent_shape(latent: torch.Tensor, latent_dim: int) -> torch.Tensor:
    if latent.ndim == 3 and latent.shape[0] == 1:
        latent = latent[0]
    if latent.ndim != 2:
        raise ValueError(f"Unsupported latent shape: {tuple(latent.shape)}")
    if latent.shape[1] == latent_dim:
        return latent
    if latent.shape[0] == latent_dim:
        return latent.transpose(0, 1).contiguous()
    raise ValueError(
        f"Could not infer latent layout for shape={tuple(latent.shape)} and latent_dim={latent_dim}"
    )


def find_flattening_point(
    latent: torch.Tensor,
    target_value: float = 0.0,
    window_size: int = 20,
    std_threshold: float = 0.05,
    mean_threshold: float = 0.1,
) -> int:
    """
    Echo-style heuristic: find first index where a trailing window becomes near-flat and near-zero.

    Args:
      latent: (T, D) latent sequence.
    Returns:
      Flattening index in [0, T].
    """
    if latent.ndim != 2:
        raise ValueError(f"Expected latent shape (T, D), got {tuple(latent.shape)}")
    total_steps = int(latent.shape[0])
    if total_steps <= 0 or window_size <= 0:
        return total_steps

    pad = torch.zeros(
        (window_size, latent.shape[1]),
        device=latent.device,
        dtype=latent.dtype,
    )
    padded = torch.cat([latent, pad], dim=0)
    # All T trailing windows at once. This used to be a Python loop with two
    # host syncs per frame (~30 ms for 8 s of audio). Statistics accumulate in
    # FP32 and round to the latent dtype, then compare exactly as the loop did.
    windows = padded.unfold(0, window_size, 1)[:total_steps].reshape(total_steps, -1).float()
    window_mean = windows.mean(dim=1)
    window_std = (windows - window_mean[:, None]).square().mean(dim=1).sqrt()
    window_mean = window_mean.to(latent.dtype)
    window_std = window_std.to(latent.dtype)
    flat = (window_std < std_threshold) & (torch.abs(window_mean - target_value) < mean_threshold)
    hits = flat.nonzero()
    return int(hits[0, 0]) if hits.numel() else total_steps


def leading_silence_seconds(audio: torch.Tensor, sample_rate: int, floor_db: float = -40.0) -> float:
    """先頭の無音の長さ（秒）。10ms ごとの RMS が、その音声の最大より floor_db 下回る間を無音とみなす。"""
    samples = audio.detach().float().reshape(-1)
    window = max(1, int(sample_rate * 0.01))
    count = samples.numel() // window
    if count == 0:
        return 0.0
    rms = samples[: count * window].view(count, window).square().mean(dim=1).sqrt()
    loud = (rms > rms.max() * (10.0 ** (floor_db / 20.0))).nonzero()
    return (int(loud[0, 0]) if loud.numel() else count) * window / float(sample_rate)


def _shortens_gap(req: "SamplingRequest") -> bool:
    """続きの行の先頭の無音を切る指定があるか（倍率 1 未満か、上限あり）。"""
    return float(req.prefix_gap_scale) < 1.0 or req.prefix_gap_max is not None


LOOKAHEAD_SEPARATOR = "　"
# 先読みで境目を探す幅（見積もりの前後、秒）と、境目とみなす無音の最短（秒）
LOOKAHEAD_SEARCH_SECONDS = 0.8
# 笑い声の「ハ」と「ハ」の間などの短い無音（0.1 秒前後）を境目と取り違えないよう、0.15 秒以上だけを境目にする
LOOKAHEAD_MIN_GAP_SECONDS = 0.15
# 話し終わりで切るときに残す、声の減衰ぶん（秒）
LOOKAHEAD_DECAY_SECONDS = 0.04
# 長さの上限（duration_edge_cap_frames）で文末の記号とみなす文字。文中の記号（読点など）には上限を掛けない
DURATION_EDGE_PUNCT = frozenset("。．.！!？?…、,〜~‥")


class LookaheadNoGap(RuntimeError):
    """先読みで作った音声に、この行と次の行の境目（はっきりした無音）が見つからなかった。
    呼び出し側は先読みをやめて、この行だけで作り直す。"""

    lookahead_no_gap = True


def lookahead_cut_frame(audio: torch.Tensor, sample_rate: int, hop: int, ratio: float,
                        total_frames: int) -> int | None:
    """先読みで作った音声の、この行の終わり（フレーム）。

    声のある範囲（10ms ごとの RMS が最大の 1% 以上の最初から最後まで）を ratio で分けた位置を見積もりとし、
    その前後 LOOKAHEAD_SEARCH_SECONDS 秒でいちばん長い無音を境目とする。その頭から減衰ぶんだけ残して切る。
    はっきりした無音が無ければ（間を置かずに続く場合）None。音の小さいところで切ると、笑い声の頭など
    次の行の声が入ってしまった。
    ratio は長さ予測の「この行だけ ÷ まとめて」（文字数の比だと行の中の「！」の後などを選び外した）。"""
    samples = audio.detach().float().reshape(-1)
    window = max(1, int(sample_rate * 0.01))
    count = samples.numel() // window
    fps = sample_rate / float(hop)
    if count == 0 or total_frames <= 1:
        return None
    rms = samples[: count * window].view(count, window).square().mean(dim=1).sqrt()
    loud = (rms >= rms.max() * 0.01).nonzero()
    if loud.numel() == 0:
        return None
    first, last = int(loud[0, 0]) * 0.01, int(loud[-1, 0]) * 0.01
    quiet = (rms < rms.max() * 0.01).tolist()
    center = first + ratio * (last - first)
    lo = max(0, int((center - LOOKAHEAD_SEARCH_SECONDS) * 100))
    hi = min(count, int((center + LOOKAHEAD_SEARCH_SECONDS) * 100) + 1)
    if hi <= lo:
        return None
    best, start = None, None
    for i in range(lo, hi):
        if quiet[i]:
            start = i if start is None else start
            if best is None or i + 1 - start > best[1] - best[0]:
                best = (start, i + 1)
        else:
            start = None
    if best is None or best[1] - best[0] < LOOKAHEAD_MIN_GAP_SECONDS * 100:
        return None
    gap_start, gap_end = best[0] * 0.01, best[1] * 0.01
    frame = min(int(gap_end * fps), math.ceil((gap_start + LOOKAHEAD_DECAY_SECONDS) * fps))
    return max(1, min(int(frame), total_frames - 1))


@dataclass(frozen=True)
class RuntimeKey:
    checkpoint: str
    model_device: str
    codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim"
    model_precision: str = "fp32"
    codec_device: str = "cpu"
    codec_precision: str = "fp32"
    codec_deterministic_encode: bool = True
    codec_deterministic_decode: bool = True
    compile_model: bool = False
    compile_dynamic: bool = False


@dataclass
class SamplingRequest:
    text: str
    caption: str | None = None
    caption_strength: float = 1.0
    ref_wav: str | None = None
    reference_strength: float = 1.0
    ref_wavs: list[str] | None = None
    ref_latent: str | None = None
    ref_latents: list[str] | None = None
    # Path to a .speaker.safetensors file, or the speaker_embedding tensor itself.
    ref_embed: str | torch.Tensor | None = None
    no_ref: bool = False
    ref_normalize_db: float | None = -16.0
    ref_ensure_max: bool = True
    num_candidates: int = 1
    decode_mode: str = "sequential"
    seconds: float | None = None
    duration_scale: float = 1.0
    min_seconds: float = 0.5
    max_seconds: float = 30.0
    # None selects the checkpoint recommendation; legacy checkpoints fall back
    # to 30 seconds. A non-positive explicit value disables the cap.
    max_ref_seconds: float | None = None
    max_text_len: int | None = None
    max_caption_len: int | None = None
    num_steps: int | None = None
    cfg_scale_text: float = 3.0
    cfg_scale_caption: float = 3.0
    cfg_scale_speaker: float = 5.0
    cfg_guidance_mode: str = "independent"
    cfg_scale: float | None = None
    cfg_min_t: float = 0.5
    cfg_max_t: float = 1.0
    truncation_factor: float | None = None
    rescale_k: float | None = None
    rescale_sigma: float | None = None
    context_kv_cache: bool = True
    speaker_kv_scale: float | None = None
    speaker_kv_min_t: float | None = None
    speaker_kv_max_layers: int | None = None
    speaker_uncond_mode: str = "mask"
    seed: int | None = None
    t_schedule_mode: str = "linear"
    sway_coeff: float = -1.0
    use_cfg_zero_star: bool = True
    cfg_zero_init_steps: int = 1
    trim_tail: bool = True
    tail_window_size: int = 20
    tail_std_threshold: float = 0.05
    tail_mean_threshold: float = 0.1
    lora_adapter: str | None = None
    # Embed the SilentCipher watermark. Callers set this for voice-cloning
    # requests (reference audio); if it cannot be applied, synthesis fails
    # instead of returning unmarked audio.
    watermark: bool = False
    # blockwise（use_latent_prefix のモデルだけ）: 直前に生成した音声の latent（フレーム数, latent_dim）。
    # 末尾の prefix_seconds 秒を prefix にして、その続きとして生成する。続きの先頭には無音が入るので
    # （学習では分け目＝無音の真ん中から始まる）、長さに prefix_lead_frames を足す。
    # 6 フレーム（0.24s）では足りず、モデルは 0.4〜0.9s の間を取ってセリフを最大 3 割詰めていた。
    # 20 フレームあればモデルが取る間はほぼ頭打ちになる（40 にしても間は変わらず、余りは末尾の無音と
    # ゆっくりしたセリフに回る）。行の間（前の行の末尾の無音＋この行の先頭の無音）はモデルの判断のまま
    # にし、prefix_gap_scale 倍に縮める・prefix_gap_max 秒で頭打ちにする、のどちらか（両方も可）で
    # 先頭の無音を切れる。prefix_tail_seconds は前の行の末尾の無音の長さ（呼び出し側が前の行の音声から測る）。
    prefix_latent: torch.Tensor | None = None
    prefix_seconds: float = 10.0
    prefix_lead_frames: int = 20
    prefix_tail_seconds: float = 0.0
    prefix_gap_scale: float = 1.0
    prefix_gap_max: float | None = None
    # 末尾の無音の上限（秒）。None なら find_flattening_point の切り方だけ。呼び出し側が
    # blockwise のときに指定する（次の行との間をそろえるため）。
    tail_silence_max: float | None = None
    # 長さの予測で、文頭 <s> と文末の記号のトークンが足すフレーム数の合計の上限（25 フレーム/秒）。None なら
    # 上限なし。token_sum の時間予測は学習データの前後の無音ぶんをここに乗せ、短い文ほど長さが余っていた
    # （model.cap_edge_frames）。中身のトークンの長さは変えない。呼び出し側が blockwise のときに指定する。
    duration_edge_cap_frames: float | None = None
    # 次の行も読む（先読み）: 「この行＋次の行」をまとめて作り、この行の話し終わりで切って返す。
    # 行末が「ここで終わるボイス」の言い切りにならないよう、続きがあることをモデルに見せる。
    # 境目は長さ予測（この行だけ／まとめて）の比で見積もり、その近くのいちばん長い無音で探す。
    lookahead_text: str | None = None


def prefix_lead_within(latent_steps: int, lead_frames: int, max_frames: int) -> int:
    """続きの行の先頭に足す余白（フレーム）を、足したあとの長さが max_frames を超えない分だけにする。

    余白は長さの上限（max_seconds）で切ったあとに足すので、そのままだと 30 秒近い行で上限を超え、
    TensorRT のプロファイル（750 フレーム）の外になって合成が 400 で落ちる。超える分は余白を削り、
    セリフの長さ（予測）はそのままにする。"""
    return max(0, min(int(lead_frames), int(max_frames) - int(latent_steps)))


@dataclass
class SamplingResult:
    audio: torch.Tensor
    audios: list[torch.Tensor]
    sample_rate: int
    stage_timings: list[tuple[str, float]]
    total_to_decode: float
    used_seed: int
    messages: list[str]
    # 返した音声ぶんの latent（候補ごと、(フレーム数, latent_dim)、CPU の float32）。次の文の prefix に使う。
    latents: list[torch.Tensor] | None = None


def _maybe_compile_inference_model(
    model: TextToLatentRFDiT,
    *,
    enabled: bool,
    dynamic: bool,
) -> TextToLatentRFDiT:
    if not enabled:
        return model
    if not hasattr(torch, "compile"):
        raise RuntimeError("compile_model=True requires torch.compile (PyTorch 2+).")
    compile_kwargs = {"dynamic": bool(dynamic)}
    model.encode_conditions = torch.compile(model.encode_conditions, **compile_kwargs)
    model.build_context_kv_cache = torch.compile(model.build_context_kv_cache, **compile_kwargs)
    model.forward_with_encoded_conditions = torch.compile(
        model.forward_with_encoded_conditions,
        **compile_kwargs,
    )
    return model


def _move_inference_module(
    module: torch.nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.nn.Module:
    with torch.no_grad():
        # Cast before moving so large fp32 checkpoints never occupy device
        # memory at full precision (v4-Large is ~13 GB in fp32).
        for param in module.parameters():
            if param.is_floating_point() and param.dtype != dtype:
                param.data = param.data.to(dtype=dtype)
    module.to(device=device)
    with torch.no_grad():
        for param in module.parameters():
            if param.is_floating_point() and param.dtype != dtype:
                param.data = param.data.to(device=device, dtype=dtype)
                if param.grad is not None:
                    param.grad.data = param.grad.data.to(device=device, dtype=dtype)
        for child in module.modules():
            for name, buffer in child._buffers.items():
                if buffer is None:
                    continue
                if buffer.is_floating_point() and buffer.dtype != dtype:
                    child._buffers[name] = buffer.to(device=device, dtype=dtype)
                elif buffer.device != device:
                    child._buffers[name] = buffer.to(device=device)
    return module


def resolve_runtime_dtype(*, precision: str, device: torch.device) -> torch.dtype:
    mode = str(precision).strip().lower()
    if mode == "fp32":
        return torch.float32
    if mode == "bf16":
        if device.type not in ("cuda", "xpu"):
            raise ValueError("precision='bf16' currently requires CUDA or XPU device.")
        return torch.bfloat16
    raise ValueError(f"Unsupported precision={precision!r}. Expected one of: fp32, bf16.")


def resolve_cfg_scales(
    *,
    cfg_guidance_mode: str,
    cfg_scale_text: float,
    cfg_scale_caption: float,
    cfg_scale_speaker: float,
    cfg_scale: float | None,
    use_caption_condition: bool = True,
    use_speaker_condition: bool = True,
) -> tuple[float, float, float, list[str]]:
    """Normalize/validate CFG scales for guidance mode."""
    messages: list[str] = []
    text_val = float(cfg_scale_text)
    caption_val = float(cfg_scale_caption)
    speaker_val = float(cfg_scale_speaker)

    if cfg_scale is not None:
        text_val = float(cfg_scale)
        caption_val = float(cfg_scale)
        speaker_val = float(cfg_scale)
    if not use_speaker_condition:
        if speaker_val > 0.0:
            messages.append(
                "info: speaker conditioning is disabled for this checkpoint or request; "
                "ignoring cfg_scale_speaker."
            )
        speaker_val = 0.0

    mode = str(cfg_guidance_mode).strip().lower()
    enabled_vals = [value for value in (text_val, speaker_val) if value > 0.0]
    if use_caption_condition and caption_val > 0.0:
        enabled_vals.append(caption_val)
    if mode == "joint" and enabled_vals and (max(enabled_vals) - min(enabled_vals) > 1e-6):
        raise ValueError(
            "cfg_guidance_mode='joint' requires equal enabled cfg_scale_text/cfg_scale_caption/cfg_scale_speaker, "
            "or set cfg_scale."
        )

    return text_val, caption_val, speaker_val, messages


def _load_torch_checkpoint_payload(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload)!r}")
    return payload


_CONFIG_META_KEY = "config_json"
_TEXT_ENCODER_CONFIG_META_KEY = "text_encoder_config_json"
_INFERENCE_INT_CONFIG_KEYS = {
    "max_text_len",
    "max_caption_len",
    "fixed_target_latent_steps",
}
_INFERENCE_FLOAT_CONFIG_KEYS = {"ref_max_seconds"}
_INFERENCE_CONFIG_KEYS = _INFERENCE_INT_CONFIG_KEYS | _INFERENCE_FLOAT_CONFIG_KEYS
_LEGACY_MAX_REF_SECONDS = 30.0


def _load_checkpoint_from_pt(
    path: Path,
) -> tuple[dict[str, torch.Tensor], dict, dict | None, dict | None]:
    ckpt = _load_torch_checkpoint_payload(path)
    model_state = ckpt.get("model")
    model_cfg = ckpt.get("model_config")
    train_cfg = ckpt.get("train_config")
    text_encoder_config = ckpt.get("text_encoder_config")

    if not isinstance(model_state, dict):
        raise ValueError(f"Checkpoint missing model weights dictionary: {path}")
    if not isinstance(model_cfg, dict):
        raise ValueError(f"Checkpoint missing model_config dictionary: {path}")
    if train_cfg is not None and not isinstance(train_cfg, dict):
        raise ValueError(f"Checkpoint train_config must be a dictionary when present: {path}")
    if text_encoder_config is not None and not isinstance(text_encoder_config, dict):
        raise ValueError(
            f"Checkpoint text_encoder_config must be a dictionary when present: {path}"
        )

    if checkpoint_state_uses_lora(model_state):
        raise ValueError(
            f"LoRA checkpoints must be loaded from adapter directories or merged safetensors: {path}"
        )
    return (
        model_state,
        model_cfg,
        _extract_inference_train_config(train_cfg),
        text_encoder_config,
    )


def _parse_json_mapping(
    raw: str | None,
    *,
    field: str,
    path: Path,
    required: bool = False,
) -> dict | None:
    if raw is None:
        if required:
            raise ValueError(f"Missing required metadata field '{field}' in checkpoint: {path}")
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in '{field}' metadata for checkpoint: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Metadata field '{field}' must decode to an object: {path}")
    return payload


def _extract_inference_train_config(raw: dict | None) -> dict | None:
    if raw is None:
        return None

    inference_cfg: dict[str, int | float] = {}
    for key in _INFERENCE_INT_CONFIG_KEYS:
        value = raw.get(key)
        if value is None:
            continue
        if not isinstance(value, int):
            raise ValueError(f"Inference config key '{key}' must be int, got {type(value)!r}.")
        inference_cfg[key] = int(value)

    for key in _INFERENCE_FLOAT_CONFIG_KEYS:
        value = raw.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Inference config key '{key}' must be numeric, got {type(value)!r}.")
        value_float = float(value)
        if not math.isfinite(value_float):
            raise ValueError(f"Inference config key '{key}' must be finite, got {value!r}.")
        if value_float > 0.0:
            inference_cfg[key] = value_float

    return inference_cfg or None


def _split_flat_checkpoint_config(path: Path, flat_config: dict) -> tuple[dict, dict | None]:
    model_cfg: dict[str, object] = {}
    inference_cfg: dict[str, int | float] = {}
    for key, value in flat_config.items():
        if key in _INFERENCE_INT_CONFIG_KEYS:
            if not isinstance(value, int):
                raise ValueError(
                    f"Inference config key '{key}' must be int in checkpoint metadata: {path}"
                )
            inference_cfg[key] = int(value)
            continue
        if key in _INFERENCE_FLOAT_CONFIG_KEYS:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Inference config key '{key}' must be numeric in checkpoint metadata: {path}"
                )
            value_float = float(value)
            if not math.isfinite(value_float):
                raise ValueError(
                    f"Inference config key '{key}' must be finite in checkpoint metadata: {path}"
                )
            if value_float > 0.0:
                inference_cfg[key] = value_float
            continue
        model_cfg[key] = value
    return model_cfg, (inference_cfg or None)


def _default_max_ref_seconds(train_cfg: dict | None) -> float:
    if isinstance(train_cfg, dict):
        value = train_cfg.get("ref_max_seconds")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value_float = float(value)
            if math.isfinite(value_float) and value_float > 0.0:
                return value_float
    return _LEGACY_MAX_REF_SECONDS


@contextmanager
def _meta_parameters():
    """Create module parameters on the meta device; buffers stay real.

    Non-persistent buffers (rotary frequencies, embedding scales) are not in
    the checkpoint, so only parameters may be left for ``assign`` loading.
    """
    register = torch.nn.Module.register_parameter

    def register_meta(module, name, param):
        register(module, name, param)
        if param is not None:
            created = module._parameters[name]
            module._parameters[name] = type(created)(
                created.to("meta"), requires_grad=created.requires_grad
            )

    torch.nn.Module.register_parameter = register_meta
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = register


_SAFETENSORS_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16,
    "BF16": torch.bfloat16, "I64": torch.int64, "I32": torch.int32,
    "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool,
}


def _read_safetensors_as(path: Path, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Read tensors one at a time with plain file reads, casting floats to ``dtype``.

    safetensors memory-maps the whole file, so a large fp32 checkpoint
    (v4-Large is ~13 GB) would otherwise sit in RAM next to the cast copy.
    """
    state: dict[str, torch.Tensor] = {}
    with open(path, "rb") as handle:
        header_len = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(header_len))
        base = 8 + header_len
        entries = sorted(
            ((name, info) for name, info in header.items() if name != "__metadata__"),
            key=lambda item: item[1]["data_offsets"][0],
        )
        for name, info in entries:
            begin, end = info["data_offsets"]
            source_dtype = _SAFETENSORS_DTYPES.get(info["dtype"])
            if source_dtype is None:
                raise ValueError(f"Unsupported safetensors dtype {info['dtype']!r}: {path}")
            handle.seek(base + begin)
            raw = bytearray(handle.read(end - begin))
            tensor = (torch.frombuffer(raw, dtype=source_dtype) if raw
                      else torch.empty(0, dtype=source_dtype))
            tensor = tensor.reshape(info["shape"])
            if tensor.is_floating_point() and source_dtype != dtype:
                tensor = tensor.to(dtype=dtype)
            state[name] = tensor
    return state


def _load_checkpoint_from_safetensors(
    path: Path,
    load_dtype: torch.dtype | None = None,
) -> tuple[dict[str, torch.Tensor], dict, dict | None, dict | None]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    quantized = parse_quantization_metadata(metadata) is not None
    if load_dtype is not None and not quantized:
        model_state = _read_safetensors_as(path, load_dtype)
    else:
        model_state = load_safetensors_file(str(path), device="cpu")
    if not isinstance(model_state, dict) or not model_state:
        raise ValueError(f"Safetensors checkpoint has no model weights: {path}")

    if quantized:
        model_state, _ = unflatten_quantized_state_dict(
            model_state,
            metadata=metadata,
        )

    flat_config = _parse_json_mapping(
        metadata.get(_CONFIG_META_KEY),
        field=_CONFIG_META_KEY,
        path=path,
        required=True,
    )
    text_encoder_config = _parse_json_mapping(
        metadata.get(_TEXT_ENCODER_CONFIG_META_KEY),
        field=_TEXT_ENCODER_CONFIG_META_KEY,
        path=path,
    )
    model_cfg, inference_cfg = _split_flat_checkpoint_config(path=path, flat_config=flat_config)
    return model_state, model_cfg, inference_cfg, text_encoder_config


def _load_checkpoint_for_inference(
    path: Path,
    load_dtype: torch.dtype | None = None,
) -> tuple[dict[str, torch.Tensor], dict, dict | None, dict | None]:
    if path.suffix.lower() == ".safetensors":
        return _load_checkpoint_from_safetensors(path, load_dtype)
    return _load_checkpoint_from_pt(path)


def _split_hf_checkpoint_source(source: str) -> tuple[str, str | None]:
    raw = str(source).strip().strip("/")
    if not raw:
        raise ValueError("Hugging Face checkpoint source must be non-empty.")
    parts = raw.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Invalid Hugging Face checkpoint source: {source!r}")
    if len(parts) <= 2:
        return raw, None
    if len(parts) != 3:
        raise ValueError(
            f"Hugging Face checkpoint subfolders must use owner/repo/subfolder format: {source!r}"
        )
    return "/".join(parts[:2]), "/".join(parts[2:])


def download_hf_checkpoint(source: str) -> str:
    """Download an Irodori checkpoint and any bundled tokenizer assets.

    ``source`` accepts either a Hugging Face repo id or ``repo_id/subfolder``.
    """
    from huggingface_hub import snapshot_download

    repo_id, subfolder = _split_hf_checkpoint_source(source)
    if subfolder is None:
        checkpoint_relative = Path("model.safetensors")
        allow_patterns = ["model.safetensors", "tokenizer/*"]
    else:
        checkpoint_relative = Path(subfolder) / "model.safetensors"
        allow_patterns = [
            checkpoint_relative.as_posix(),
            f"{subfolder}/tokenizer/*",
            "tokenizer/*",
        ]
    snapshot_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=allow_patterns,
        )
    )
    checkpoint_path = snapshot_dir / checkpoint_relative
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Hugging Face checkpoint source has no model.safetensors: {source}"
        )
    return str(checkpoint_path)


def _resolve_tokenizer_source(checkpoint_path: Path, fallback_repo: str) -> tuple[str, bool]:
    bundled_candidates = (
        checkpoint_path.parent / "tokenizer",
        checkpoint_path.parent.parent / "tokenizer",
    )
    for bundled in bundled_candidates:
        if (bundled / "tokenizer_config.json").is_file():
            return str(bundled), True
    return fallback_repo, False


class InferenceRuntime:
    def __init__(
        self,
        *,
        key: RuntimeKey,
        model_cfg: ModelConfig,
        train_cfg: dict | None,
        model: TextToLatentRFDiT,
        tokenizer: PretrainedTextTokenizer,
        caption_tokenizer: PretrainedTextTokenizer | None,
        codec: DACVAECodec,
        default_text_max_len: int,
        default_caption_max_len: int,
        default_max_ref_seconds: float = _LEGACY_MAX_REF_SECONDS,
    ) -> None:
        self.key = key
        self.model_device = resolve_runtime_device(key.model_device)
        self.codec_device = resolve_runtime_device(key.codec_device)
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.model = model
        self.tokenizer = tokenizer
        self.caption_tokenizer = caption_tokenizer
        self.codec = codec
        self.default_text_max_len = default_text_max_len
        self.default_caption_max_len = default_caption_max_len
        self.default_max_ref_seconds = float(default_max_ref_seconds)
        # SilentCipher adds latency and resamples audio to 44.1 kHz, so it is
        # loaded on the first request that asks for a watermark (see
        # SamplingRequest.watermark) and only applied to those requests.
        self.watermarker: SilentCipherWatermarker | None = None
        self._watermarker_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._model_dtype = next(self.model.parameters()).dtype
        self._lora_adapter_names: dict[str, str] = {}

    def _ensure_watermarker(self) -> SilentCipherWatermarker:
        with self._watermarker_lock:
            if self.watermarker is None or not self.watermarker.ready:
                self.watermarker = SilentCipherWatermarker(device=str(self.codec_device))
            return self.watermarker

    @classmethod
    def from_key(cls, key: RuntimeKey) -> InferenceRuntime:
        model_device = resolve_runtime_device(key.model_device)
        codec_device = resolve_runtime_device(key.codec_device)
        model_dtype = resolve_runtime_dtype(
            precision=key.model_precision,
            device=model_device,
        )
        codec_dtype = resolve_runtime_dtype(
            precision=key.codec_precision,
            device=codec_device,
        )

        checkpoint_path = Path(key.checkpoint)
        model_state, model_cfg_dict, train_cfg, text_encoder_config = (
            _load_checkpoint_for_inference(checkpoint_path, load_dtype=model_dtype)
        )
        model_cfg = merge_dataclass_overrides(
            ModelConfig(),
            model_cfg_dict,
            section="checkpoint model_config",
        )

        # Every parameter comes from the strict load below, so build them on the
        # meta device and assign the loaded tensors (an fp32 v4-Large would
        # otherwise allocate ~13 GB just to be overwritten).
        with _meta_parameters():
            model = TextToLatentRFDiT(
                model_cfg,
                pretrained_backbone_config=text_encoder_config,
                load_pretrained_backbone_weights=not model_cfg.use_pretrained_text_encoder,
            )
        model.load_state_dict(model_state, assign=True)
        del model_state
        model = _move_inference_module(model, device=model_device, dtype=model_dtype)
        model.eval()
        model = _maybe_compile_inference_model(
            model,
            enabled=bool(key.compile_model),
            dynamic=bool(key.compile_dynamic),
        )

        text_tokenizer_source, text_tokenizer_is_local = _resolve_tokenizer_source(
            checkpoint_path,
            model_cfg.text_tokenizer_repo,
        )
        tokenizer = PretrainedTextTokenizer.from_pretrained(
            repo_id=text_tokenizer_source,
            add_bos=bool(model_cfg.text_add_bos),
            local_files_only=text_tokenizer_is_local,
            revision=None if text_tokenizer_is_local else model_cfg.text_encoder_revision,
        )
        if (
            not model_cfg.use_pretrained_text_encoder
            and tokenizer.vocab_size != model_cfg.text_vocab_size
        ):
            raise ValueError(
                f"text_vocab_size mismatch: checkpoint text_vocab_size={model_cfg.text_vocab_size} but tokenizer "
                f"({model_cfg.text_tokenizer_repo}) vocab_size={tokenizer.vocab_size}."
            )
        caption_tokenizer = None
        if model_cfg.use_caption_condition:
            caption_tokenizer_source, caption_tokenizer_is_local = _resolve_tokenizer_source(
                checkpoint_path,
                model_cfg.caption_tokenizer_repo_resolved,
            )
            caption_tokenizer = PretrainedTextTokenizer.from_pretrained(
                repo_id=caption_tokenizer_source,
                add_bos=model_cfg.caption_add_bos_resolved,
                local_files_only=caption_tokenizer_is_local,
                revision=(None if caption_tokenizer_is_local else model_cfg.text_encoder_revision),
            )
            if (
                not model_cfg.use_pretrained_text_encoder
                and caption_tokenizer.vocab_size != model_cfg.caption_vocab_size_resolved
            ):
                raise ValueError(
                    f"caption_vocab_size mismatch: checkpoint caption_vocab_size={model_cfg.caption_vocab_size_resolved} but tokenizer ({model_cfg.caption_tokenizer_repo_resolved}) "
                    f"vocab_size={caption_tokenizer.vocab_size}."
                )

        default_text_max_len = 256
        default_caption_max_len = default_text_max_len
        default_max_ref_seconds = _default_max_ref_seconds(train_cfg)
        if isinstance(train_cfg, dict):
            ckpt_text_max_len = train_cfg.get("max_text_len")
            if isinstance(ckpt_text_max_len, int) and ckpt_text_max_len > 0:
                default_text_max_len = int(ckpt_text_max_len)
            ckpt_caption_max_len = train_cfg.get("max_caption_len")
            if isinstance(ckpt_caption_max_len, int) and ckpt_caption_max_len > 0:
                default_caption_max_len = int(ckpt_caption_max_len)
            else:
                default_caption_max_len = default_text_max_len

        codec = DACVAECodec.load(
            repo_id=key.codec_repo,
            device=str(codec_device),
            dtype=codec_dtype,
            deterministic_encode=bool(key.codec_deterministic_encode),
            deterministic_decode=bool(key.codec_deterministic_decode),
        )
        if model_cfg.latent_dim != codec.latent_dim:
            raise ValueError(
                f"Latent dimension mismatch: checkpoint latent_dim={model_cfg.latent_dim} but codec latent_dim={codec.latent_dim}. "
                "Use a compatible codec/checkpoint pair."
            )

        return cls(
            key=key,
            model_cfg=model_cfg,
            train_cfg=train_cfg if isinstance(train_cfg, dict) else None,
            model=model,
            tokenizer=tokenizer,
            caption_tokenizer=caption_tokenizer,
            codec=codec,
            default_text_max_len=default_text_max_len,
            default_caption_max_len=default_caption_max_len,
            default_max_ref_seconds=default_max_ref_seconds,
        )

    def _resolve_lora_adapter_path(self, adapter_path: str | None) -> str | None:
        if adapter_path is None:
            return None
        raw = str(adapter_path).strip()
        if raw.lower() in {"", "none", "null", "off", "disable", "disabled", "base"}:
            return None

        path = Path(raw).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"LoRA adapter directory not found: {path}")
        if not is_lora_adapter_dir(path):
            raise ValueError(
                f"LoRA adapter directory must contain adapter_config.json and adapter weights: {path}"
            )
        return str(path.resolve())

    @staticmethod
    def _adapter_name_for_path(path: str) -> str:
        digest = hashlib.sha1(path.encode("utf-8")).hexdigest()[:16]
        return f"runtime_{digest}"

    def _prepare_lora_for_request(
        self,
        adapter_path: str | None,
        *,
        messages: list[str],
        stage_timings: list[tuple[str, float]],
        log_fn: Callable[[str], None],
    ) -> Any:
        should_time = adapter_path is not None and str(adapter_path).strip() != ""
        t0 = _measure_start(self.model_device) if should_time else None
        try:
            return self._prepare_lora_for_request_inner(
                adapter_path,
                messages=messages,
                log_fn=log_fn,
            )
        finally:
            if t0 is not None:
                stage_sec = _measure_end(self.model_device, t0)
                stage_timings.append(("prepare_lora", stage_sec))
                log_fn(f"[runtime] prepare_lora: {stage_sec * 1000.0:.1f} ms")

    def _prepare_lora_for_request_inner(
        self,
        adapter_path: str | None,
        *,
        messages: list[str],
        log_fn: Callable[[str], None],
    ) -> Any:
        resolved_path = self._resolve_lora_adapter_path(adapter_path)
        if resolved_path is None:
            disable_adapter = getattr(self.model, "disable_adapter", None)
            if callable(disable_adapter):
                msg = "info: dynamic LoRA disabled for this request; using base model."
                messages.append(msg)
                log_fn(msg)
                return disable_adapter()
            return nullcontext()

        if self.key.compile_model:
            raise RuntimeError("Dynamic LoRA loading is not compatible with compile_model=True.")

        adapter_name = self._lora_adapter_names.get(resolved_path)
        if adapter_name is None:
            adapter_name = self._adapter_name_for_path(resolved_path)
            msg = f"info: loading LoRA adapter: {resolved_path}"
            messages.append(msg)
            log_fn(msg)
        else:
            msg = f"info: using cached LoRA adapter: {resolved_path}"
            messages.append(msg)
            log_fn(msg)

        self.model = load_lora_adapter(
            self.model,
            resolved_path,
            is_trainable=False,
            adapter_name=adapter_name,
            torch_device=str(self.model_device),
        )
        self._lora_adapter_names[resolved_path] = adapter_name
        self.model = _move_inference_module(
            self.model,
            device=self.model_device,
            dtype=self._model_dtype,
        )
        self.model.eval()
        return nullcontext()

    def _load_reference_latent(
        self,
        *,
        req: SamplingRequest,
        batch_size: int,
        messages: list[str],
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        runtime_dtype = next(self.model.parameters()).dtype
        max_ref_seconds = (
            self.default_max_ref_seconds
            if req.max_ref_seconds is None
            else float(req.max_ref_seconds)
        )
        wav_paths = ([req.ref_wav] if req.ref_wav is not None else []) + list(req.ref_wavs or [])
        latent_paths = ([req.ref_latent] if req.ref_latent is not None else []) + list(
            req.ref_latents or []
        )
        if req.ref_wav is not None and req.ref_wavs:
            raise ValueError("ref_wav and ref_wavs cannot be used together.")
        if req.ref_latent is not None and req.ref_latents:
            raise ValueError("ref_latent and ref_latents cannot be used together.")
        if wav_paths and latent_paths:
            raise ValueError("Waveform and latent reference inputs cannot be mixed.")
        if any(not isinstance(path, str) or not path.strip() for path in wav_paths):
            raise ValueError("Reference waveform paths must be non-empty strings.")
        if any(not isinstance(path, str) or not path.strip() for path in latent_paths):
            raise ValueError("Reference latent paths must be non-empty strings.")
        if not self.model_cfg.use_speaker_condition_resolved:
            if wav_paths or latent_paths:
                messages.append(
                    "info: speaker conditioning is disabled for this checkpoint; ignoring reference input."
                )
            return None, None
        if req.no_ref:
            ref_len = max(1, int(self.model_cfg.speaker_patch_size))
            ref_latent_patched = torch.zeros(
                (
                    batch_size,
                    ref_len,
                    self.model_cfg.latent_dim * self.model_cfg.latent_patch_size,
                ),
                device=self.model_device,
                dtype=runtime_dtype,
            )
            ref_mask = torch.zeros(
                (batch_size, ref_len), dtype=torch.bool, device=self.model_device
            )
            return ref_latent_patched, ref_mask

        if not wav_paths and not latent_paths:
            raise ValueError("Specify ref_wav/ref_wavs/ref_latent/ref_latents, or set no_ref=True.")

        max_ref_latent_steps = None
        if max_ref_seconds > 0:
            max_ref_latent_steps = max(
                1,
                math.ceil(
                    max_ref_seconds
                    * float(self.codec.sample_rate)
                    / float(int(self.codec.model.hop_length))
                ),
            )

        if latent_paths:
            latent_pieces: list[torch.Tensor] = []
            for path in latent_paths:
                latent_raw = torch.load(path, map_location="cpu", weights_only=True)
                piece = _coerce_latent_shape(
                    latent_raw, latent_dim=self.model_cfg.latent_dim
                ).unsqueeze(0)
                if piece.shape[1] == 0:
                    raise ValueError(f"Reference latent is empty: {path}")
                latent_pieces.append(piece.to(dtype=runtime_dtype))
                if (
                    max_ref_latent_steps is not None
                    and sum(int(item.shape[1]) for item in latent_pieces) >= max_ref_latent_steps
                ):
                    break
            ref_latent = torch.cat(latent_pieces, dim=1)
            if len(latent_paths) > 1:
                messages.append(
                    f"info: concatenated {len(latent_pieces)}/{len(latent_paths)} reference latents "
                    f"in input order ({ref_latent.shape[1]} steps before max-length trimming)."
                )
        else:
            if req.ref_normalize_db is not None:
                messages.append(
                    f"info: reference loudness normalize enabled per clip (target_db={float(req.ref_normalize_db):.2f}, includes peak safety scaling)."
                )
            elif req.ref_ensure_max:
                messages.append(
                    "info: reference peak safety scaling enabled per clip (ensure_max=True)."
                )
            latent_pieces = []
            for path in wav_paths:
                wav, sr = _load_audio(path)
                if len(wav_paths) == 1 and max_ref_seconds > 0:
                    max_ref_samples = max(1, int(max_ref_seconds * float(sr)))
                    if wav.shape[1] > max_ref_samples:
                        messages.append(
                            f"warning: reference audio exceeds max_ref_seconds ({max_ref_seconds}s). "
                            f"Trimming from {float(wav.shape[1]) / float(sr):.2f}s to {float(max_ref_samples) / float(sr):.2f}s."
                        )
                        wav = wav[:, :max_ref_samples]
                piece = self.codec.encode_waveform(
                    wav.unsqueeze(0),
                    sample_rate=int(sr),
                    normalize_db=req.ref_normalize_db,
                    ensure_max=bool(req.ref_ensure_max),
                ).cpu()
                if piece.shape[1] == 0:
                    raise ValueError(f"Reference waveform produced an empty latent: {path}")
                latent_pieces.append(piece)
                if (
                    max_ref_latent_steps is not None
                    and sum(int(item.shape[1]) for item in latent_pieces) >= max_ref_latent_steps
                ):
                    break
            ref_latent = torch.cat(latent_pieces, dim=1)
            if len(wav_paths) > 1:
                messages.append(
                    f"info: encoded and concatenated {len(latent_pieces)}/{len(wav_paths)} "
                    "reference waveforms in input order "
                    f"({ref_latent.shape[1]} latent steps before max-length trimming)."
                )

        if max_ref_latent_steps is not None and ref_latent.shape[1] > max_ref_latent_steps:
            messages.append(
                f"warning: combined reference latent steps ({ref_latent.shape[1]}) exceed "
                f"max_ref_seconds bound ({max_ref_latent_steps} steps). "
                "Trimming the concatenated reference latent."
            )
            ref_latent = ref_latent[:, :max_ref_latent_steps]

        ref_latent_patched = patchify_latent(ref_latent, self.model_cfg.latent_patch_size).to(
            device=self.model_device,
            dtype=runtime_dtype,
        )
        if ref_latent_patched.shape[1] == 0:
            raise ValueError(
                "Reference latent length became zero after patchify. Use longer reference audio."
            )
        if batch_size > 1:
            ref_latent_patched = ref_latent_patched.repeat(batch_size, 1, 1)
        ref_mask = torch.ones(
            (batch_size, ref_latent_patched.shape[1]),
            dtype=torch.bool,
            device=self.model_device,
        )
        return ref_latent_patched, ref_mask

    def _load_speaker_embedding_condition(
        self,
        *,
        req: SamplingRequest,
        batch_size: int,
        messages: list[str],
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if req.ref_embed is None:
            return None, None
        if not self.model_cfg.use_speaker_condition_resolved:
            messages.append(
                "info: speaker conditioning is disabled for this checkpoint; ignoring speaker embedding."
            )
            return None, None
        if (
            req.ref_wav is not None
            or req.ref_wavs
            or req.ref_latent is not None
            or req.ref_latents
            or req.no_ref
        ):
            raise ValueError(
                "ref_embed/--ref-embed cannot be combined with reference inputs or no_ref. "
                "Use exactly one speaker conditioning source."
            )

        runtime_dtype = next(self.model.parameters()).dtype
        if isinstance(req.ref_embed, torch.Tensor):
            # In-memory embedding from a resident caller: same tensor the
            # .speaker.safetensors round trip would have produced.
            speaker_embedding = req.ref_embed
        else:
            speaker_embedding = load_speaker_inversion_payload(req.ref_embed)["speaker_embedding"]
        state, mask = speaker_inversion_batch_tensors(
            speaker_embedding,
            batch_size=batch_size,
            device=self.model_device,
            dtype=runtime_dtype,
        )
        messages.append(
            "info: using speaker inversion embedding "
            f"tokens={state.shape[1]} uncond_mode={req.speaker_uncond_mode}."
        )
        return state, mask

    @property
    def supports_prefix(self) -> bool:
        """blockwise（前の文の続きとして生成）に対応したモデルか。"""
        return bool(getattr(self.model_cfg, "use_latent_prefix", False))

    def _prepare_prefix(
        self,
        req: SamplingRequest,
        *,
        batch_size: int,
        messages: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """req.prefix_latent の末尾を encode_prefix に通す。使えなければ None。"""
        latent = req.prefix_latent
        if latent is None:
            return None
        if not self.supports_prefix:
            messages.append("info: this checkpoint has no latent prefix branch; ignoring prefix_latent.")
            return None
        if latent.ndim == 3 and latent.shape[0] == 1:
            latent = latent[0]
        if latent.ndim != 2 or int(latent.shape[1]) != int(self.model_cfg.latent_dim):
            raise ValueError(
                f"prefix_latent must have shape (frames, {self.model_cfg.latent_dim}), "
                f"got {tuple(latent.shape)}"
            )
        hop = int(self.codec.model.hop_length)
        limit = max(0, int(float(req.prefix_seconds) * self.codec.sample_rate / hop))
        unit = max(1, int(self.model_cfg.speaker_patch_size)) * max(
            1, int(self.model_cfg.latent_patch_size)
        )
        frames = (min(int(latent.shape[0]), limit) // unit) * unit
        if frames <= 0:
            return None
        prefix = patchify_latent(latent[-frames:][None], self.model_cfg.latent_patch_size).to(
            device=self.model_device, dtype=self._model_dtype
        )
        mask = torch.ones(prefix.shape[:2], dtype=torch.bool, device=self.model_device)
        state, mask, freqs = self.model.encode_prefix(prefix, mask)
        if batch_size > 1:
            state = state.expand(batch_size, -1, -1)
            mask = mask.expand(batch_size, -1)
        messages.append(
            f"info: continuing from the previous audio "
            f"({frames * hop / float(self.codec.sample_rate):.2f}s prefix)."
        )
        return state, mask, freqs

    def _keep_duration_tokens(self, ids: torch.Tensor, mask: torch.Tensor, token_frames: torch.Tensor) -> None:
        """1 行目（候補 0）の、時間予測のトークンごとのフレーム数を last_duration_tokens に残す。
        frames: 詰め物を除いたトークンごとの値（BOS 込み、文頭・文末の上限を掛けた後）。
        content_frames: 文頭の BOS と文末に続く記号（_duration_edge_mask）を除いた中身の合計。
        last_token: 最後のトークンの文字列（整えた後の文の。外側のかぎかっこは外れている）。
        長さの測り直し（wrapper/length_check.py）が、最後の語の長さと、縮めすぎない下限と、
        文末が記号かどうかに使う。"""
        n = int(mask[0].sum())
        frames = [float(x) for x in token_frames[0, :n].detach().float().cpu()]
        edge = self._duration_edge_mask(ids[:1], mask[:1])[0, :n].cpu().tolist()
        self.last_duration_tokens = {
            "frames": frames,
            "content_frames": float(sum(f for f, e in zip(frames, edge) if not e)),
            "last_token": self.tokenizer.tokenizer.convert_ids_to_tokens(int(ids[0, n - 1])) if n else None,
        }

    def _duration_edge_mask(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """長さの上限（duration_edge_cap_frames）を掛けるトークンの位置: 文頭の BOS と、文末に続く記号だけの
        トークン（。！？…、 など）。ids, mask: (B, S)。戻りは同じ形の bool（ids と同じデバイス）。"""
        punct_ids = getattr(self, "_edge_punct_ids", None)
        if punct_ids is None:
            vocab = self.tokenizer.tokenizer.get_vocab()
            punct_ids = {i for tok, i in vocab.items()
                         if tok.replace("▁", "") and all(ch in DURATION_EDGE_PUNCT for ch in tok.replace("▁", ""))}
            self._edge_punct_ids = punct_ids
        ids_cpu, mask_cpu = ids.detach().cpu(), mask.detach().cpu().bool()
        edge = torch.zeros_like(mask_cpu)
        for b in range(ids_cpu.shape[0]):
            n = int(mask_cpu[b].sum())
            if n <= 0:
                continue
            if self.tokenizer.add_bos:
                edge[b, 0] = True
            j = n - 1
            while j > 0 and int(ids_cpu[b, j]) in punct_ids:
                edge[b, j] = True
                j -= 1
        return edge.to(ids.device)

    def _edge_silence_seconds(self, latent: torch.Tensor, at_end: bool) -> float:
        """latent (T, D) の先頭（at_end なら末尾）の無音の秒数。その側の 2 秒だけを先にデコードして測る
        （ストリーミング再生の窓より前に切れるよう、デコード前の latent で切るため）。"""
        hop = int(self.codec.model.hop_length)
        rate = int(self.codec.sample_rate)
        frames = min(int(latent.shape[0]), 2 * rate // hop)
        if frames <= 0:
            return 0.0
        part = latent[-frames:] if at_end else latent[:frames]
        # ストリーミング用の包み（stream_decode.StreamingDecode）を通すと、この試し読みが流れてしまう
        decode = getattr(self.codec.decode_latent, "inner", self.codec.decode_latent)
        audio = decode(part[None])
        return leading_silence_seconds(audio.flip(-1) if at_end else audio, rate)

    def _edge_trim_frames(self, latent: torch.Tensor, req: SamplingRequest, *, prefixed: bool) -> tuple[int, int]:
        """(先頭から切るフレーム数, 末尾から切るフレーム数)。

        - 続きの行（prefixed）: 前の行の末尾の無音と合わせた間（モデルが取った間）を
          prefix_gap_scale 倍にし、prefix_gap_max 秒までにする。伸ばすことはしない。
        - 末尾: 無音を tail_silence_max 秒までにする（find_flattening_point で切れずに 1 秒近く
          残る行があり、次の行との間が開いていた）。"""
        fps = int(self.codec.sample_rate) / int(self.codec.model.hop_length)
        total = int(latent.shape[0])
        head_cut = tail_cut = 0
        if prefixed and _shortens_gap(req):
            head = self._edge_silence_seconds(latent, at_end=False)
            tail_before = max(0.0, float(req.prefix_tail_seconds))
            gap = (tail_before + head) * min(1.0, max(0.0, float(req.prefix_gap_scale)))
            if req.prefix_gap_max is not None:
                gap = min(gap, float(req.prefix_gap_max))
            # 話し始めの直前は少し残す（子音の立ち上がりを削らない）
            keep = max(0.05, gap - tail_before)
            head_cut = max(0, min(int((head - keep) * fps), total - 1))
        if req.tail_silence_max is not None and total - head_cut > 1:
            tail = self._edge_silence_seconds(latent[head_cut:], at_end=True)
            keep = max(0.05, float(req.tail_silence_max))
            tail_cut = max(0, min(int((tail - keep) * fps), total - head_cut - 1))
        return head_cut, tail_cut

    def synthesize(
        self,
        req: SamplingRequest,
        *,
        log_fn: Callable[[str], None] | None = None,
    ) -> SamplingResult:
        def _log(msg: str) -> None:
            if log_fn is not None:
                log_fn(msg)

        messages: list[str] = []
        # 前の合成の値を残さない（長さを指定した合成では時間予測を通らない）
        self.last_duration_tokens = None
        is_meanflow = self.model_cfg.flow_parameterization == "meanflow"
        num_steps = (4 if is_meanflow else 40) if req.num_steps is None else int(req.num_steps)
        if num_steps <= 0:
            raise ValueError(f"num_steps must be > 0, got {req.num_steps}")
        _log(
            (
                "[runtime] start synthesize "
                "model_device={} model_precision={} codec_device={} codec_precision={} "
                "silentcipher_watermark={} mode={} seconds={} steps={} seed={} candidates={} decode_mode={}"
            ).format(
                self.key.model_device,
                self.key.model_precision,
                self.key.codec_device,
                self.key.codec_precision,
                bool(req.watermark),
                req.cfg_guidance_mode,
                req.seconds,
                num_steps,
                "random" if req.seed is None else int(req.seed),
                req.num_candidates,
                req.decode_mode,
            )
        )

        manual_seconds = None if req.seconds is None else float(req.seconds)
        if manual_seconds is not None and manual_seconds <= 0:
            raise ValueError(f"seconds must be > 0 when provided, got {req.seconds}")
        duration_scale = float(req.duration_scale)
        if duration_scale <= 0:
            raise ValueError(f"duration_scale must be > 0, got {duration_scale}")
        min_seconds = float(req.min_seconds)
        max_seconds = float(req.max_seconds)
        if min_seconds <= 0:
            raise ValueError(f"min_seconds must be > 0, got {min_seconds}")
        if max_seconds < min_seconds:
            raise ValueError(
                f"max_seconds must be >= min_seconds, got min={min_seconds} max={max_seconds}"
            )
        num_candidates = int(req.num_candidates)
        if num_candidates <= 0:
            raise ValueError(f"num_candidates must be > 0, got {num_candidates}")
        decode_mode = str(req.decode_mode).strip().lower()
        if decode_mode not in {"sequential", "batch"}:
            raise ValueError(
                f"Unsupported decode_mode={req.decode_mode!r}. Expected one of: sequential, batch."
            )

        raw_text = str(req.text)
        normalized_text = normalize_text(raw_text).strip()
        if normalized_text == "":
            raise ValueError("text became empty after normalization.")
        # 先読み: この行だけの文（長さの比を出すのに使う）を残し、生成は次の行とつないだ文で行う
        lookahead_line_text = None
        lookahead_raw = "" if req.lookahead_text is None else str(req.lookahead_text).strip()
        if lookahead_raw:
            if manual_seconds is not None or int(req.num_candidates) != 1:
                msg = "info: lookahead is ignored with a manual duration or several candidates."
                messages.append(msg)
                _log(msg)
            else:
                next_text = normalize_text(lookahead_raw).strip()
                if next_text:
                    lookahead_line_text = normalized_text
                    normalized_text = f"{normalized_text}{LOOKAHEAD_SEPARATOR}{next_text}"

        text_max_len = (
            self.default_text_max_len if req.max_text_len is None else int(req.max_text_len)
        )
        if text_max_len <= 0:
            raise ValueError(f"max_text_len must be > 0, got {text_max_len}")
        caption_max_len = (
            self.default_caption_max_len
            if req.max_caption_len is None
            else int(req.max_caption_len)
        )
        if self.model_cfg.use_caption_condition and caption_max_len <= 0:
            raise ValueError(f"max_caption_len must be > 0, got {caption_max_len}")
        has_caption_text = bool(
            self.model_cfg.use_caption_condition
            and req.caption is not None
            and str(req.caption).strip() != ""
        )
        caption_strength = float(req.caption_strength)
        reference_strength = float(req.reference_strength)
        if not math.isfinite(caption_strength) or not 0.0 <= caption_strength <= 1.0:
            raise ValueError("caption_strength must be between 0 and 1")
        if not math.isfinite(reference_strength) or not 0.0 <= reference_strength <= 1.0:
            raise ValueError("reference_strength must be between 0 and 1")
        # Encode conditions once and share them between duration prediction and RF sampling.
        # Re-encode in RF only when caption or reference input requires it.
        has_reference_input = bool(
            req.ref_wav is not None
            or req.ref_wavs
            or req.ref_latent is not None
            or req.ref_latents
            or req.ref_embed is not None
        )
        reuse_encoded_conditions = not has_caption_text and not has_reference_input

        truncation_factor = None if req.truncation_factor is None else float(req.truncation_factor)
        rescale_k = None if req.rescale_k is None else float(req.rescale_k)
        rescale_sigma = None if req.rescale_sigma is None else float(req.rescale_sigma)
        if truncation_factor is not None and truncation_factor <= 0:
            raise ValueError(f"truncation_factor must be > 0, got {truncation_factor}")
        if (rescale_k is None) != (rescale_sigma is None):
            raise ValueError("rescale_k and rescale_sigma must be set together.")
        if rescale_k is not None and rescale_k <= 0:
            raise ValueError(f"rescale_k must be > 0, got {rescale_k}")
        if rescale_sigma is not None and rescale_sigma <= 0:
            raise ValueError(f"rescale_sigma must be > 0, got {rescale_sigma}")

        speaker_kv_scale = None if req.speaker_kv_scale is None else float(req.speaker_kv_scale)
        speaker_kv_min_t = None
        speaker_kv_max_layers = (
            None if req.speaker_kv_max_layers is None else int(req.speaker_kv_max_layers)
        )
        use_speaker_for_request = bool(
            self.model_cfg.use_speaker_condition_resolved and not req.no_ref
        )
        if speaker_kv_scale is not None:
            if not use_speaker_for_request:
                messages.append(
                    "info: speaker conditioning is disabled for this request; ignoring speaker_kv_scale."
                )
                speaker_kv_scale = None
            else:
                if speaker_kv_scale <= 0:
                    raise ValueError(f"speaker_kv_scale must be > 0, got {speaker_kv_scale}")
                speaker_kv_min_t = (
                    0.9 if req.speaker_kv_min_t is None else float(req.speaker_kv_min_t)
                )
                if not (0.0 <= speaker_kv_min_t <= 1.0):
                    raise ValueError(f"speaker_kv_min_t must be in [0, 1], got {speaker_kv_min_t}")
                if speaker_kv_max_layers is not None and speaker_kv_max_layers < 0:
                    raise ValueError(
                        f"speaker_kv_max_layers must be >= 0 when specified, got {speaker_kv_max_layers}"
                    )

        if is_meanflow:
            cfg_mode = "independent"
            cfg_scale_text = 0.0
            cfg_scale_caption = 0.0
            cfg_scale_speaker = 0.0
            scale_messages = [
                f"info: MeanFlow checkpoint uses fused training-time CFG with "
                f"{num_steps} NFE; runtime CFG and RF sampler controls are ignored."
            ]
            speaker_kv_scale = None
            speaker_kv_min_t = None
            speaker_kv_max_layers = None
        else:
            cfg_mode = str(req.cfg_guidance_mode).strip().lower()
            if cfg_mode not in {"independent", "joint", "alternating"}:
                raise ValueError(
                    f"Unsupported cfg_guidance_mode={req.cfg_guidance_mode!r}. "
                    "Expected one of: independent, joint, alternating."
                )

            cfg_scale_text, cfg_scale_caption, cfg_scale_speaker, scale_messages = (
                resolve_cfg_scales(
                    cfg_guidance_mode=cfg_mode,
                    cfg_scale_text=req.cfg_scale_text,
                    cfg_scale_caption=req.cfg_scale_caption,
                    cfg_scale_speaker=req.cfg_scale_speaker,
                    cfg_scale=req.cfg_scale,
                    use_caption_condition=has_caption_text,
                    use_speaker_condition=use_speaker_for_request,
                )
            )
        messages.extend(scale_messages)
        for msg in scale_messages:
            _log(msg)

        stage_timings: list[tuple[str, float]] = []
        if req.seed is None:
            used_seed = int(secrets.randbits(63))
            msg = f"info: seed not specified; using random seed {used_seed}."
            messages.append(msg)
            _log(msg)
        else:
            used_seed = int(req.seed)
            _log(f"[runtime] using seed: {used_seed}")
        post_load_t0 = _measure_start(self.model_device, self.codec_device)

        with (
            self._infer_lock,
            self._prepare_lora_for_request(
                req.lora_adapter,
                messages=messages,
                stage_timings=stage_timings,
                log_fn=_log,
            ),
            torch.inference_mode(),
        ):
            t0 = _measure_start(self.model_device)
            text_ids, text_mask = self.tokenizer.batch_encode(
                [normalized_text] * num_candidates,
                max_length=text_max_len,
            )
            stage_sec = _measure_end(self.model_device, t0)
            stage_timings.append(("tokenize_text", stage_sec))
            _log(f"[runtime] tokenize_text: {stage_sec * 1000.0:.1f} ms")
            text_ids = text_ids.to(self.model_device)
            text_mask = text_mask.to(self.model_device)
            caption_ids = None
            caption_mask = None
            if self.model_cfg.use_caption_condition:
                if self.caption_tokenizer is None:
                    raise RuntimeError(
                        "Caption conditioning is enabled but caption tokenizer is not loaded."
                    )
                caption_text = "" if req.caption is None else str(req.caption).strip()
                caption_ids, caption_mask = self.caption_tokenizer.batch_encode(
                    [caption_text] * num_candidates,
                    max_length=caption_max_len,
                )
                if caption_text == "":
                    caption_mask.zero_()
                caption_ids = caption_ids.to(self.model_device)
                caption_mask = caption_mask.to(self.model_device)

            t0 = _measure_start(self.model_device, self.codec_device)
            msg_count_before_ref = len(messages)
            (
                speaker_state_override,
                speaker_mask_override,
            ) = self._load_speaker_embedding_condition(
                req=req,
                batch_size=num_candidates,
                messages=messages,
            )
            if speaker_state_override is None:
                ref_latent, ref_mask = self._load_reference_latent(
                    req=req,
                    batch_size=num_candidates,
                    messages=messages,
                )
            else:
                ref_latent, ref_mask = None, None
            stage_sec = _measure_end(self.model_device, t0, self.codec_device)
            stage_timings.append(("prepare_reference", stage_sec))
            for msg in messages[msg_count_before_ref:]:
                _log(msg)
            _log(f"[runtime] prepare_reference: {stage_sec * 1000.0:.1f} ms")

            hop_length = int(self.codec.model.hop_length)
            # Hold shared condition encodings. When manual_seconds bypasses duration
            # prediction, leave this unset and build the encoding in the RF stage.
            encoded_conditions = None
            lookahead_ratio = None
            if manual_seconds is not None:
                clamped_seconds = min(max_seconds, max(min_seconds, manual_seconds))
                if clamped_seconds != manual_seconds:
                    duration_msg = (
                        f"warning: manual duration {manual_seconds:.3f}s was clamped to "
                        f"{clamped_seconds:.3f}s."
                    )
                    messages.append(duration_msg)
                    _log(duration_msg)
                target_samples = max(1, int(clamped_seconds * self.codec.sample_rate))
                latent_steps = math.ceil(target_samples / hop_length)
                duration_msg = f"info: using manual duration {clamped_seconds:.3f}s."
                messages.append(duration_msg)
                _log(duration_msg)
            elif self.model_cfg.use_duration_predictor:
                t0 = _measure_start(self.model_device)
                has_speaker_duration = torch.zeros(
                    (num_candidates,), dtype=torch.bool, device=self.model_device
                )
                if speaker_mask_override is not None:
                    has_speaker_duration = speaker_mask_override.any(dim=1)
                elif self.model_cfg.use_speaker_condition_resolved and ref_mask is not None:
                    has_speaker_duration = ref_mask.any(dim=1)
                has_speaker_duration &= reference_strength > 0.0
                def predict_frames(text, ids, mask, keep_tokens=False):
                    """(条件のエンコード結果, 予測フレーム数)。keep_tokens なら、トークンごとの予測を
                    last_duration_tokens に残す（token_sum の時間予測だけ）。"""
                    duration_features = build_duration_features(
                        [text] * num_candidates,
                        token_counts=mask.sum(dim=1),
                        max_text_len=text_max_len,
                        has_speaker=has_speaker_duration,
                    ).to(self.model_device)
                    (
                        duration_text_state,
                        duration_text_mask,
                        duration_speaker_state,
                        _duration_speaker_mask,
                        _duration_caption_state,
                        _duration_caption_mask,
                    ) = self.model.encode_conditions(
                        text_input_ids=ids,
                        text_mask=mask,
                        ref_latent=ref_latent,
                        ref_mask=ref_mask,
                        caption_input_ids=caption_ids,
                        caption_mask=caption_mask,
                        speaker_state_override=speaker_state_override,
                        speaker_mask_override=speaker_mask_override,
                        speaker_uncond_mode=req.speaker_uncond_mode,
                        skip_caption_encoding=not has_caption_text,
                        speaker_strength=reference_strength,
                        caption_strength=caption_strength,
                    )
                    conditions = (
                        duration_text_state,
                        duration_text_mask,
                        duration_speaker_state,
                        _duration_speaker_mask,
                        _duration_caption_state,
                        _duration_caption_mask,
                    )
                    edge = {}
                    if (req.duration_edge_cap_frames is not None
                            and getattr(self.model.duration_predictor, "token_out_proj", None) is not None
                            and duration_text_state.shape[1] == ids.shape[1]):
                        edge = {
                            "edge_mask": self._duration_edge_mask(ids, mask),
                            "edge_cap_frames": torch.full((num_candidates,), float(req.duration_edge_cap_frames),
                                                          dtype=torch.float32, device=self.model_device),
                        }
                    tokens = (keep_tokens
                              and getattr(self.model.duration_predictor, "token_out_proj", None) is not None
                              and duration_text_state.shape[1] == ids.shape[1])
                    if tokens:
                        edge["return_token_frames"] = True
                    pred_log_frames = self.model.predict_duration_log_frames(
                        text_state=duration_text_state,
                        text_mask=duration_text_mask,
                        speaker_state=duration_speaker_state,
                        speaker_mask=_duration_speaker_mask,
                        caption_state=_duration_caption_state,
                        caption_mask=_duration_caption_mask,
                        duration_features=duration_features,
                        has_speaker=has_speaker_duration,
                        has_caption=torch.full(
                            (num_candidates,),
                            has_caption_text and caption_strength > 0.0,
                            dtype=torch.bool,
                            device=self.model_device,
                        )
                        if self.model_cfg.use_caption_condition
                        else None,
                        **edge,
                    )
                    if tokens:
                        pred_log_frames, token_frames = pred_log_frames
                        self._keep_duration_tokens(ids, mask, token_frames)
                    return conditions, torch.expm1(pred_log_frames).float().mean().item()

                # Reuse the condition encodings during RF sampling.
                encoded_conditions, pred_frames = predict_frames(normalized_text, text_ids, text_mask,
                                                                 keep_tokens=True)
                lookahead_ratio = None
                if lookahead_line_text is not None:
                    line_ids, line_mask = self.tokenizer.batch_encode(
                        [lookahead_line_text] * num_candidates, max_length=text_max_len)
                    _, line_frames = predict_frames(
                        lookahead_line_text, line_ids.to(self.model_device), line_mask.to(self.model_device))
                    lookahead_ratio = min(0.95, max(0.05, line_frames / max(pred_frames, 1.0)))
                    msg = f"info: lookahead: this line {line_frames:.1f} / joined {pred_frames:.1f} frames."
                    messages.append(msg)
                    _log(msg)

                scaled_frames = pred_frames * duration_scale
                min_frames = max(1, math.ceil(min_seconds * self.codec.sample_rate / hop_length))
                max_frames = max(1, math.floor(max_seconds * self.codec.sample_rate / hop_length))
                latent_steps = int(round(scaled_frames))
                latent_steps = max(min_frames, min(max_frames, latent_steps))
                target_samples = int(latent_steps * hop_length)
                stage_sec = _measure_end(self.model_device, t0)
                stage_timings.append(("predict_duration", stage_sec))
                msg = (
                    f"info: predicted duration frames={pred_frames:.1f}, "
                    f"scale={duration_scale:.3f}, using_frames={latent_steps} "
                    f"({target_samples / float(self.codec.sample_rate):.3f}s)."
                )
                messages.append(msg)
                _log(msg)
                _log(f"[runtime] predict_duration: {stage_sec * 1000.0:.1f} ms")
            else:
                fallback_seconds = 30.0
                if lookahead_line_text is not None:
                    lookahead_ratio = len(lookahead_line_text) / max(1, len(normalized_text))
                target_samples = int(fallback_seconds * self.codec.sample_rate)
                latent_steps = math.ceil(target_samples / hop_length)
                msg = "info: checkpoint has no duration predictor; falling back to 30.000s."
                messages.append(msg)
                _log(msg)

            prefix = None
            if req.prefix_latent is not None:
                msg_count_before_prefix = len(messages)
                if self.model_cfg.flow_parameterization == "meanflow":
                    messages.append("info: MeanFlow sampling has no prefix support; ignoring prefix_latent.")
                else:
                    t0 = _measure_start(self.model_device)
                    prefix = self._prepare_prefix(req, batch_size=num_candidates, messages=messages)
                    stage_sec = _measure_end(self.model_device, t0)
                    stage_timings.append(("encode_prefix", stage_sec))
                    _log(f"[runtime] encode_prefix: {stage_sec * 1000.0:.1f} ms")
                for msg in messages[msg_count_before_prefix:]:
                    _log(msg)
                if prefix is not None:
                    # 続きの先頭の無音ぶん（その文だけの長さ予測には入っていない）。足しても max_seconds は超えない
                    limit_frames = max(1, math.floor(max_seconds * self.codec.sample_rate / hop_length))
                    wanted_lead = max(0, int(req.prefix_lead_frames))
                    lead = prefix_lead_within(latent_steps, wanted_lead, limit_frames)
                    if lead < wanted_lead:
                        msg = (
                            f"info: lead frames {wanted_lead} -> {lead} to stay within "
                            f"{limit_frames} frames ({max_seconds:.1f}s)."
                        )
                        messages.append(msg)
                        _log(msg)
                    latent_steps += lead
                    target_samples = int(latent_steps * hop_length)
            patched_steps = math.ceil(latent_steps / self.model_cfg.latent_patch_size)

            if isinstance(self.train_cfg, dict):
                fixed_steps = self.train_cfg.get("fixed_target_latent_steps")
                if isinstance(fixed_steps, int) and fixed_steps > 0 and latent_steps > fixed_steps:
                    msg = (
                        f"warning: requested latent length ({latent_steps}) exceeds fixed_target_latent_steps ({fixed_steps}) "
                        "used in training. Long-tail stability may degrade."
                    )
                    messages.append(msg)
                    _log(msg)

            t0 = _measure_start(self.model_device)
            if self.model_cfg.flow_parameterization == "meanflow":
                z_patched = sample_euler_meanflow(
                    model=self.model,
                    text_input_ids=text_ids,
                    text_mask=text_mask,
                    ref_latent=ref_latent,
                    ref_mask=ref_mask,
                    sequence_length=patched_steps,
                    caption_input_ids=caption_ids,
                    caption_mask=caption_mask,
                    speaker_state_override=speaker_state_override,
                    speaker_mask_override=speaker_mask_override,
                    speaker_uncond_mode=req.speaker_uncond_mode,
                    speaker_strength=reference_strength,
                    caption_strength=caption_strength,
                    num_steps=num_steps,
                    seed=used_seed,
                    # Duration prediction has already encoded the exact same
                    # request conditions. Reuse them instead of encoding twice.
                    encoded_conditions=(
                        EncodedConditions(*encoded_conditions)
                        if encoded_conditions is not None else None
                    ),
                )
            else:
                z_patched = sample_euler_rf_cfg(
                    model=self.model,
                    text_input_ids=text_ids,
                    text_mask=text_mask,
                    ref_latent=ref_latent,
                    ref_mask=ref_mask,
                    sequence_length=patched_steps,
                    caption_input_ids=caption_ids,
                    caption_mask=caption_mask,
                    speaker_state_override=speaker_state_override,
                    speaker_mask_override=speaker_mask_override,
                    speaker_uncond_mode=req.speaker_uncond_mode,
                    speaker_strength=reference_strength,
                    caption_strength=caption_strength,
                    num_steps=num_steps,
                    cfg_scale_text=cfg_scale_text,
                    cfg_scale_caption=cfg_scale_caption,
                    cfg_scale_speaker=cfg_scale_speaker,
                    cfg_guidance_mode=cfg_mode,
                    cfg_min_t=float(req.cfg_min_t),
                    cfg_max_t=float(req.cfg_max_t),
                    seed=used_seed,
                    truncation_factor=truncation_factor,
                    rescale_k=rescale_k,
                    rescale_sigma=rescale_sigma,
                    use_context_kv_cache=bool(req.context_kv_cache),
                    speaker_kv_scale=speaker_kv_scale,
                    speaker_kv_max_layers=speaker_kv_max_layers,
                    speaker_kv_min_t=speaker_kv_min_t,
                    t_schedule_mode=str(req.t_schedule_mode),
                    sway_coeff=float(req.sway_coeff),
                    use_cfg_zero_star=bool(req.use_cfg_zero_star),
                    cfg_zero_init_steps=int(req.cfg_zero_init_steps),
                    # Reuse the condition encodings shared with duration prediction.
                    # Re-encode only when caption or reference input requires it.
                    encoded_conditions=encoded_conditions if reuse_encoded_conditions else None,
                    skip_caption_encoding=not has_caption_text,
                    **(
                        dict(prefix_state=prefix[0], prefix_mask=prefix[1], prefix_freqs=prefix[2])
                        if prefix is not None
                        else {}
                    ),
                )
            stage_sec = _measure_end(self.model_device, t0)
            sample_stage = (
                "sample_meanflow"
                if self.model_cfg.flow_parameterization == "meanflow"
                else "sample_rf"
            )
            stage_timings.append((sample_stage, stage_sec))
            _log(f"[runtime] {sample_stage}: {stage_sec * 1000.0:.1f} ms")

            t0 = _measure_start(self.model_device)
            z = unpatchify_latent(
                z_patched,
                patch_size=self.model_cfg.latent_patch_size,
                latent_dim=self.model_cfg.latent_dim,
            )
            stage_sec = _measure_end(self.model_device, t0)
            stage_timings.append(("unpatchify_latent", stage_sec))
            _log(f"[runtime] unpatchify_latent: {stage_sec * 1000.0:.1f} ms")
            z = z[:, :latent_steps]

            if lookahead_ratio is not None and num_candidates == 1:
                t0 = _measure_start(self.model_device, self.codec_device)
                # ストリーミング用の包みを通すと、次の行の分まで流れてしまうので素のデコーダで試し読みする
                decode = getattr(self.codec.decode_latent, "inner", self.codec.decode_latent)
                cut = lookahead_cut_frame(decode(z[:1]), int(self.codec.sample_rate), hop_length,
                                          lookahead_ratio, int(z.shape[1]))
                if cut is None:
                    # デコード（ストリーミング）の前なので、まだ何も渡していない
                    _log("[runtime] lookahead_cut: no clear gap before the next line")
                    raise LookaheadNoGap("no clear gap between this line and the next")
                z = z[:, :cut]
                latent_steps = cut
                target_samples = int(latent_steps * hop_length)
                stage_sec = _measure_end(self.model_device, t0, self.codec_device)
                stage_timings.append(("lookahead_cut", stage_sec))
                _log(f"[runtime] lookahead_cut: keep {cut} frames ({stage_sec * 1000.0:.1f} ms)")

            if num_candidates == 1 and (req.tail_silence_max is not None
                                        or (prefix is not None and _shortens_gap(req))):
                t0 = _measure_start(self.model_device, self.codec_device)
                head_cut, tail_cut = self._edge_trim_frames(z[0], req, prefixed=prefix is not None)
                if head_cut or tail_cut:
                    z = z[:, head_cut:z.shape[1] - tail_cut]
                    latent_steps = int(z.shape[1])
                    target_samples = int(latent_steps * hop_length)
                stage_sec = _measure_end(self.model_device, t0, self.codec_device)
                stage_timings.append(("edge_trim", stage_sec))
                _log(f"[runtime] edge_trim: head {head_cut} / tail {tail_cut} frames "
                     f"({stage_sec * 1000.0:.1f} ms)")

            t0 = _measure_start(self.model_device, self.codec_device)
            trimmed_audios: list[torch.Tensor] = []
            if decode_mode == "batch":
                audio_batch = self.codec.decode_latent(z).cpu()
                for i in range(num_candidates):
                    audio_i = audio_batch[i]
                    max_samples = target_samples
                    if bool(req.trim_tail):
                        flattening_point = find_flattening_point(
                            z[i],
                            window_size=max(1, int(req.tail_window_size)),
                            std_threshold=float(req.tail_std_threshold),
                            mean_threshold=float(req.tail_mean_threshold),
                        )
                        flattening_samples = int(
                            flattening_point * int(self.codec.model.hop_length)
                        )
                        if flattening_samples > 0:
                            max_samples = min(max_samples, flattening_samples)
                    trimmed_audios.append(audio_i[:, :max_samples])
            else:
                for i in range(num_candidates):
                    audio_i = self.codec.decode_latent(z[i : i + 1]).cpu()[0]
                    max_samples = target_samples
                    if bool(req.trim_tail):
                        flattening_point = find_flattening_point(
                            z[i],
                            window_size=max(1, int(req.tail_window_size)),
                            std_threshold=float(req.tail_std_threshold),
                            mean_threshold=float(req.tail_mean_threshold),
                        )
                        flattening_samples = int(
                            flattening_point * int(self.codec.model.hop_length)
                        )
                        if flattening_samples > 0:
                            max_samples = min(max_samples, flattening_samples)
                    trimmed_audios.append(audio_i[:, :max_samples])
            stage_sec = _measure_end(self.model_device, t0, self.codec_device)
            stage_timings.append(("decode_latent", stage_sec))
            _log(f"[runtime] decode_latent ({decode_mode}): {stage_sec * 1000.0:.1f} ms")
            # 返す音声（末尾を切った後）に対応する latent。次の文の prefix に使う。
            kept_latents = [
                z[i, : math.ceil(trimmed_audios[i].shape[-1] / hop_length)].float().cpu()
                for i in range(num_candidates)
            ]

            if req.watermark:
                watermarker = self._ensure_watermarker()
                if not watermarker.ready:
                    raise RuntimeError(
                        "SilentCipher watermark is unavailable, so audio generated from "
                        "reference audio cannot be returned. Run setup again to install it."
                    )
                t0 = _measure_start(self.codec_device)
                trimmed_audios = watermarker.encode_batch(
                    trimmed_audios,
                    sample_rate=int(self.codec.sample_rate),
                )
                stage_sec = _measure_end(self.codec_device, t0)
                stage_timings.append(("silentcipher_watermark", stage_sec))
                _log(f"[runtime] silentcipher_watermark: {stage_sec * 1000.0:.1f} ms")

            total_to_decode = _measure_end(self.model_device, post_load_t0, self.codec_device)
            _log(f"[runtime] total_to_decode: {total_to_decode:.3f} s")

        _log("[runtime] done synthesize")
        return SamplingResult(
            audio=trimmed_audios[0],
            audios=trimmed_audios,
            sample_rate=int(self.codec.sample_rate),
            stage_timings=stage_timings,
            total_to_decode=total_to_decode,
            used_seed=used_seed,
            messages=messages,
            latents=kept_latents,
        )

    def unload(self) -> None:
        del self.model
        del self.tokenizer
        del self.codec
        gc.collect()
        for device in (self.model_device, self.codec_device):
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                mps = getattr(torch, "mps", None)
                if mps is not None and hasattr(mps, "empty_cache"):
                    mps.empty_cache()
            elif device.type == "xpu":
                xpu = getattr(torch, "xpu", None)
                if xpu is not None and hasattr(xpu, "empty_cache"):
                    xpu.empty_cache()


_RUNTIME_CACHE_LOCK = threading.Lock()
_RUNTIME_CACHE_KEY: RuntimeKey | None = None
_RUNTIME_CACHE_VALUE: InferenceRuntime | None = None


def get_cached_runtime(key: RuntimeKey) -> tuple[InferenceRuntime, bool]:
    global _RUNTIME_CACHE_KEY, _RUNTIME_CACHE_VALUE
    with _RUNTIME_CACHE_LOCK:
        if _RUNTIME_CACHE_VALUE is not None and _RUNTIME_CACHE_KEY == key:
            return _RUNTIME_CACHE_VALUE, False

        old_runtime = _RUNTIME_CACHE_VALUE
        runtime = InferenceRuntime.from_key(key)
        _RUNTIME_CACHE_KEY = key
        _RUNTIME_CACHE_VALUE = runtime

    if old_runtime is not None:
        old_runtime.unload()

    return runtime, True


def clear_cached_runtime() -> None:
    global _RUNTIME_CACHE_KEY, _RUNTIME_CACHE_VALUE
    with _RUNTIME_CACHE_LOCK:
        runtime = _RUNTIME_CACHE_VALUE
        _RUNTIME_CACHE_KEY = None
        _RUNTIME_CACHE_VALUE = None

    if runtime is not None:
        runtime.unload()


def _load_audio(path: str | Path) -> tuple[torch.Tensor, int]:
    try:
        return torchaudio.load(str(path))
    except (RuntimeError, ImportError):
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32")
        wav = torch.from_numpy(data)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        else:
            wav = wav.T
        return wav, sr


def save_wav(path: str | Path, audio: torch.Tensor, sample_rate: int) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audio_cpu = audio.detach().to(device="cpu", dtype=torch.float32)
    try:
        torchaudio.save(str(out_path), audio_cpu, sample_rate)
    except (RuntimeError, ImportError):
        import soundfile as sf

        audio_np = audio_cpu.squeeze(0).numpy() if audio_cpu.shape[0] == 1 else audio_cpu.T.numpy()
        sf.write(str(out_path), audio_np, sample_rate)
    return out_path
