"""Progressive Distribution Distillation (PDD) helpers for Irodori-TTS v5.

DeNA's distilled 2-step / 4-step v5 checkpoints (``dena-ai/Irodori-TTS-v5-Small-PDD-{2,4}step``)
keep the standard v5 architecture except that ``out_proj`` has ``steps * latent_dim`` output
channels (one velocity head per cosine timestep) and CFG is distilled into the weights.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch

from .conditions import Conditions
from .model import TextToLatentRFDiT
from .rf import draw_initial_noise


def pdd_steps_from_state(state: Mapping[str, torch.Tensor], latent_dim: int) -> int | None:
    """Return PDD step count if ``out_proj.weight`` holds multiple velocity heads, else None."""
    weight = state.get("out_proj.weight")
    if weight is None or getattr(weight, "ndim", 0) < 1 or latent_dim <= 0:
        return None
    out_features = int(weight.shape[0])
    if out_features > latent_dim and out_features % latent_dim == 0:
        return out_features // latent_dim
    return None


def pdd_steps_from_safetensors_header(header: Mapping[str, Any], latent_dim: int | None = None) -> int | None:
    """Inspect a parsed safetensors header dict and return PDD step count or None."""
    if latent_dim is None:
        meta = header.get("__metadata__") or {}
        try:
            cfg = json.loads(meta.get("config_json") or "{}")
        except (ValueError, TypeError):
            cfg = {}
        latent_dim = int(cfg.get("latent_dim") or 32)
    entry = header.get("out_proj.weight")
    if not isinstance(entry, Mapping):
        return None
    shape = entry.get("shape")
    if not shape or latent_dim <= 0:
        return None
    out_features = int(shape[0])
    if out_features > latent_dim and out_features % latent_dim == 0:
        return out_features // latent_dim
    return None


def pdd_steps_from_file(path: str | Path) -> int | None:
    """Read only the safetensors header of ``path`` and return PDD step count or None."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                return None
            header_len = struct.unpack("<Q", raw)[0]
            if not 0 < header_len <= 64 * 1024 * 1024:
                return None
            header = json.loads(handle.read(header_len).decode("utf-8", "replace"))
    except (OSError, ValueError, TypeError, struct.error):
        return None
    return pdd_steps_from_safetensors_header(header)


def pdd_schedule(steps: int, device: torch.device | str | None = None) -> torch.Tensor:
    """Cosine timestep grid from t=1 to t=0 used during PDD distillation.

    Matches the exact 128-subdivision grid for powers of two (1, 2, 4, 8, ...)
    and smoothly generalizes to any positive integer step count.
    """
    steps = int(steps)
    if steps <= 0:
        raise ValueError(f"Unsupported PDD step count: {steps}")
    grid = torch.cos(torch.linspace(0.0, math.pi / 2.0, steps + 1, dtype=torch.float64))
    grid[0], grid[-1] = 1.0, 0.0
    times = grid.float()
    return times.to(device=device) if device is not None else times


@torch.inference_mode()
def sample_pdd(
    model: TextToLatentRFDiT,
    conditions: Conditions,
    latent_mask: torch.Tensor,
    *,
    steps: int,
    initial_noise: torch.Tensor | None = None,
    seed: int = 0,
    use_context_kv_cache: bool = True,
    step_callback: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """Sample latents with a PDD multi-head distilled checkpoint (no CFG).

    When ``steps`` matches the checkpoint's head count (``model.pdd_steps``),
    each step reads its exact distilled head. For any other ``steps >= 1``,
    each step maps monotonically to the corresponding velocity head on the
    cosine schedule.
    """
    steps = int(steps)
    if steps <= 0:
        raise ValueError(f"steps must be >= 1, got {steps}")
    bsz, seq_len = int(latent_mask.shape[0]), int(latent_mask.shape[1])
    latent_dim = int(model.cfg.latent_dim)
    num_heads = int(getattr(model, "pdd_steps", 0) or 0)
    if initial_noise is None:
        initial_noise = draw_initial_noise(
            seed, (bsz, seq_len, latent_dim), device=model.device, dtype=model.dtype
        )[0]
    x = initial_noise.float()
    context = model.project_context(conditions) if use_context_kv_cache else None
    times = pdd_schedule(steps, device=x.device)
    t_all = times[:-1].to(model.dtype)
    vel_input_dtype = getattr(model.velocity, "velocity_input_dtype", None) or model.dtype
    for i in range(steps):
        t = t_all[i].expand(bsz)
        out = model.velocity(x.to(vel_input_dtype), t, conditions, latent_mask, context_kv=context)
        heads_dim = num_heads if num_heads > 0 else max(1, int(out.shape[-1]) // latent_dim)
        head_idx = i if steps == heads_dim else min(heads_dim - 1, (i * heads_dim) // steps)
        v = out.reshape(bsz, seq_len, heads_dim, latent_dim)[:, :, head_idx].float()
        x = x + (times[i + 1] - times[i]) * v
        if step_callback is not None:
            step_callback(i + 1, steps)
    return x.to(model.dtype)
