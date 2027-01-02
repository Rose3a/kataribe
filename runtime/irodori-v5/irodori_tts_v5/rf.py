"""Rectified flow: training-time interpolation and timesteps, and the Euler sampler with
classifier-free guidance.

Flow time t runs from 1 (noise) to 0 (data): ``x_t = (1 - t) * x0 + t * noise`` and the
model predicts the velocity ``noise - x0``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import replace
from typing import NamedTuple

import torch

from .conditions import CONDITION_NAMES, Conditions
from .guidance import CfgGuidance
from .model import ContextKV, TextToLatentRFDiT
from .speaker_inversion import SPEAKER_INVERSION_UNCOND_MODES

# Sampling starts just below t=1.
_INITIAL_T = 0.999
RF_SOLVERS = frozenset({"euler", "heun", "ab2", "tail_reuse"})


def _make_rng(seed: int, device: torch.device) -> tuple[torch.Generator, torch.device]:
    # MPS generators are not available on some PyTorch builds; use CPU generator as fallback.
    try:
        return torch.Generator(device=device).manual_seed(seed), device
    except RuntimeError:
        return torch.Generator(device="cpu").manual_seed(seed), torch.device("cpu")


def draw_initial_noise(
    seed: int,
    shape: tuple[int, int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Generator, torch.device]:
    """Standard normal noise of ``shape`` from a generator seeded with ``seed``. Also
    returns the generator and the device it draws on, for further draws of the same
    stream."""
    rng, rng_device = _make_rng(seed=seed, device=device)
    noise = torch.randn(shape, device=rng_device, dtype=dtype, generator=rng)
    if rng_device != device:
        noise = noise.to(device=device)
    return noise, rng, rng_device


def sample_stratified_logit_normal_t(
    batch_size: int,
    device: torch.device,
    mean: float = 0.0,
    std: float = 1.0,
    t_min: float = 1e-3,
    t_max: float = 0.999,
) -> torch.Tensor:
    """
    Stratified sampling for logit-normal timesteps.

    u ~ stratified U(0, 1), z = mean + std * Phi^{-1}(u), t = sigmoid(z)
    """
    if batch_size <= 0:
        return torch.empty((0,), device=device)
    u = (
        torch.arange(batch_size, device=device, dtype=torch.float32)
        + torch.rand(batch_size, device=device)
    ) / float(batch_size)
    u = u.clamp(1e-6, 1.0 - 1e-6)
    # Phi^{-1}(u) = sqrt(2) * erfinv(2u - 1)
    z = torch.erfinv(2.0 * u - 1.0) * (2.0**0.5)
    z = z * std + mean
    t = torch.sigmoid(z)
    # Randomize assignment order so dataset ordering does not correlate with t bins.
    t = t[torch.randperm(batch_size, device=device)]
    return t.clamp(min=t_min, max=t_max)


def rf_interpolate(x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Straight line interpolation x_t = (1-t) x0 + t z for x0, z (B, S, D) and t (B,)."""
    return (1.0 - t[:, None, None]) * x0 + t[:, None, None] * noise


CFG_ZERO_INIT_MAX_DT: float = 0.05


def cfg_zero_skip_steps(
    t_schedule: torch.Tensor,
    use_cfg_zero_star: bool = True,
    cfg_zero_init_steps: int = 1,
    max_dt: float = CFG_ZERO_INIT_MAX_DT,
) -> int:
    """Number of leading Zero-Init steps to skip for CFG-Zero*.

    Skips up to ``cfg_zero_init_steps`` initial steps only while each skipped
    step covers less than ``max_dt`` (default 5%) of the schedule and at least
    one step remains, so linear or very-low-step (e.g. 4-step) schedules safely
    fall back to s* scaling without skipping a large initial jump.
    """
    if not use_cfg_zero_star:
        return 0
    num_steps = int(t_schedule.numel()) - 1
    want = max(0, int(cfg_zero_init_steps))
    if want <= 0 or num_steps <= want:
        return 0
    skip = 0
    for i in range(want):
        dt = float((t_schedule[i] - t_schedule[i + 1]).item())
        if dt < max_dt:
            skip += 1
        else:
            break
    return skip


def _cfg_zero_scale(
    v_cond: torch.Tensor,
    v_uncond: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    vc = v_cond.float().reshape(v_cond.shape[0], -1)
    vu = v_uncond.float().reshape(v_uncond.shape[0], -1)
    dot = (vc * vu).sum(dim=-1, keepdim=True)
    denom = (vu * vu).sum(dim=-1, keepdim=True).clamp_min(eps)
    return (dot / denom).view(-1, 1, 1).to(v_cond.dtype)


def rf_velocity_target(x0: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """For x_t = (1-t) x0 + t z, the velocity is d/dt x_t = z - x0."""
    return noise - x0


def temporal_score_rescale(
    v_pred: torch.Tensor,
    x_t: torch.Tensor,
    t: float | torch.Tensor,
    rescale_k: float,
    rescale_sigma: float,
) -> torch.Tensor:
    """
    Temporal score rescaling from https://arxiv.org/pdf/2510.01184.
    """
    t_value = float(t.item()) if isinstance(t, torch.Tensor) else float(t)
    if t_value >= 1.0:
        return v_pred
    one_minus_t = 1.0 - t_value
    snr = (one_minus_t * one_minus_t) / (t_value * t_value)
    sigma_sq = float(rescale_sigma) * float(rescale_sigma)
    ratio = (snr * sigma_sq + 1.0) / (snr * sigma_sq / float(rescale_k) + 1.0)
    return (ratio * (one_minus_t * v_pred + x_t) - x_t) / one_minus_t


def scale_speaker_kv(
    context_kv: ContextKV,
    scale: float,
    max_layers: int | None = None,
) -> None:
    """
    In-place scaling of the speaker keys/values of projected contexts
    (``model.project_context``), in the first ``max_layers`` blocks or in all of them.
    """
    if max_layers is None:
        n_layers = len(context_kv)
    else:
        n_layers = max(0, min(int(max_layers), len(context_kv)))
    for i in range(n_layers):
        layer_kv = context_kv[i]
        if len(layer_kv) < 4:
            raise ValueError(
                f"Expected at least 4 tensors in context KV cache entry, got {len(layer_kv)}"
            )
        k_speaker = layer_kv[2]
        v_speaker = layer_kv[3]
        k_speaker.mul_(scale)
        v_speaker.mul_(scale)


def _time_schedule(
    num_steps: int, mode: str, sway_coeff: float, device: torch.device
) -> torch.Tensor:
    """Flow times of the Euler steps, (num_steps + 1,), strictly decreasing to 0."""
    mode_norm = str(mode).strip().lower()
    sway_coeff_value = float(sway_coeff)
    if not math.isfinite(sway_coeff_value):
        raise ValueError(f"sway_coeff must be finite, got {sway_coeff!r}.")
    if mode_norm == "linear":
        u = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
    elif mode_norm == "sway":
        # F5-TTS-style Sway Sampling. Negative sway_coeff densifies the noise
        # side of the schedule (early steps); positive densifies the data side.
        u = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
        u = u + sway_coeff_value * (torch.cos(0.5 * math.pi * u) + u - 1.0)
        u = u.clamp(0.0, 1.0)
    else:
        raise ValueError(f"Unsupported t_schedule_mode={mode!r}. Expected 'linear' or 'sway'.")
    t_schedule = (1.0 - u) * _INITIAL_T
    if not bool(torch.all(t_schedule[:-1] > t_schedule[1:]).item()):
        raise ValueError("t_schedule must be strictly decreasing; adjust num_steps or sway_coeff.")
    return t_schedule


def _tag_coefficients(guidance: CfgGuidance, text_scale: float, times: list[float]) -> list[float]:
    """Per-step coefficient of the tag difference (full - untagged).

    text*(full-null) + (tag_t-text_t)*(full-untagged) decomposes text CFG into
    text_t*(untagged-null) + tag_t*(full-untagged), with per-step scales that are zero
    outside each interval. This is (tag_t - text_t).
    """
    tag_start = guidance.tag_start
    return [
        (guidance.scale_tag if tag_start <= t_value <= guidance.max_t else 0.0)
        - (text_scale if guidance.min_t <= t_value <= guidance.max_t else 0.0)
        for t_value in times
    ]


class _PackedBranches(NamedTuple):
    """The conditioned branch followed by the dropped branches of one set of guided
    conditions, concatenated along the batch axis for a single forward pass."""

    key: str
    conditions: Conditions
    # Row of the sampled batch behind each packed row; None when every branch has all rows.
    rows: torch.Tensor | None
    sizes: list[int]
    latent_mask: torch.Tensor


def _pack_branches(
    names: tuple[str, ...],
    cond: Conditions,
    dropped: dict[str, Conditions],
    latent_mask: torch.Tensor,
    tag_rows: torch.Tensor | None,
    device: torch.device,
) -> _PackedBranches:
    batch_size = cond.text.shape[0]
    sizes = [batch_size] * (1 + len(names))
    rows = None
    if "tag" in names and tag_rows is not None:
        # The last (tag-drop) branch contains only the tagged rows.
        base_rows = torch.arange(batch_size, device=device).repeat(len(names))
        rows = torch.cat((base_rows, tag_rows))
        sizes[-1] = tag_rows.numel()
    return _PackedBranches(
        key="packed:" + ",".join(names),
        conditions=Conditions.cat([cond] + [dropped[name] for name in names]),
        rows=rows,
        sizes=sizes,
        latent_mask=latent_mask.repeat(len(sizes), 1) if rows is None else latent_mask[rows],
    )


class _BroadcastContextKV(list):
    """Context KV list whose batch dimension is 1 and may be broadcast across CFG branches."""

    _shared_batch1 = True


@torch.inference_mode()
def sample_euler_rf_cfg(
    model: TextToLatentRFDiT,
    conditions: Conditions,
    latent_mask: torch.Tensor,
    *,
    guidance: CfgGuidance | None = None,
    cfg_guidance_mode: str = "independent",
    num_steps: int = 40,
    seed: int = 0,
    initial_noise: torch.Tensor | None = None,
    untagged_text: tuple[torch.Tensor, torch.Tensor] | None = None,
    speaker_uncond_mode: str = "mask",
    truncation_factor: float | None = None,
    rescale_k: float | None = None,
    rescale_sigma: float | None = None,
    use_context_kv_cache: bool = True,
    speaker_kv_scale: float | None = None,
    speaker_kv_max_layers: int | None = None,
    speaker_kv_min_t: float | None = None,
    t_schedule_mode: str = "linear",
    sway_coeff: float = -1.0,
    use_cfg_zero_star: bool = True,
    cfg_zero_init_steps: int = 1,
    rf_solver: str | None = None,
    step_callback: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """
    Euler sampling over the RF ODE with CFG on text, speaker, voice and style.

    ``latent_mask`` (B, S) marks the frames to generate in each row. The start is
    ``initial_noise`` (B, S, latent_dim) or, without it, noise drawn from ``seed``.

    ``guidance`` holds the scale and interval of every condition (default:
    ``CfgGuidance()``). A condition is guided only if its scale is positive and some row
    has it. ``cfg_guidance_mode`` is "independent" (every guided condition at every step,
    in one packed forward) or "alternating" (one guided condition per step, in turn).

    ``untagged_text`` are the transcript states and mask without tags, same shape as
    ``conditions.text`` / ``text_mask``, with an empty mask for rows that have no tags.
    With it, tags are guided by their own scale and interval (see ``CfgGuidance``).

    ``speaker_uncond_mode="noise"`` replaces the speaker states of the speaker-dropped
    branch with noise instead of masking them. ``speaker_kv_scale`` scales the speaker
    keys/values of the first ``speaker_kv_max_layers`` blocks (all without it) while
    ``t >= speaker_kv_min_t`` (for the whole run without it).

    step_callback, when given, is called as (completed_steps, num_steps) before each step and
    once after the last one. An exception it raises aborts sampling.

    Returns:
      latent sequence, shape (B, S, latent_dim)
    """
    guidance = CfgGuidance() if guidance is None else guidance
    device = model.device
    dtype = model.dtype
    cond = conditions
    batch_size = cond.text.shape[0]

    if initial_noise is None:
        x_t, rng, rng_device = draw_initial_noise(
            seed,
            (batch_size, latent_mask.shape[1], model.cfg.latent_dim),
            device=device,
            dtype=dtype,
        )
    else:
        x_t = initial_noise.to(device=device, dtype=dtype)
    if truncation_factor is not None:
        x_t = x_t * float(truncation_factor)

    for name in ("min_t", "max_t", "min_t_voice", "min_t_style", "min_t_tag"):
        value = getattr(guidance, name)
        if not math.isfinite(float(value)):
            raise ValueError(f"cfg_{name} must be finite, got {value!r}.")
    speaker_uncond_mode = str(speaker_uncond_mode).strip().lower()
    if speaker_uncond_mode not in SPEAKER_INVERSION_UNCOND_MODES:
        raise ValueError(
            f"speaker_uncond_mode must be one of {sorted(SPEAKER_INVERSION_UNCOND_MODES)}, "
            f"got {speaker_uncond_mode!r}"
        )
    if initial_noise is not None and speaker_uncond_mode == "noise":
        raise ValueError(
            "initial_noise cannot be combined with speaker_uncond_mode='noise', "
            "which draws from the per-call RNG."
        )
    cfg_guidance_mode = str(cfg_guidance_mode).strip().lower()
    if cfg_guidance_mode not in {"independent", "alternating"}:
        raise ValueError(
            f"Unsupported cfg_guidance_mode={cfg_guidance_mode!r}. "
            "Expected one of: independent, alternating."
        )
    independent = cfg_guidance_mode == "independent"
    solver = (
        os.environ.get("IRODORI_RF_SOLVER", "euler") if rf_solver is None else str(rf_solver)
    ).strip().lower()
    if solver not in RF_SOLVERS:
        raise ValueError(
            f"Unsupported rf_solver={rf_solver!r}. Expected one of: {sorted(RF_SOLVERS)}."
        )

    host_schedule = _time_schedule(num_steps, t_schedule_mode, sway_coeff, torch.device("cpu"))
    host_times = host_schedule.tolist()
    host_dts = host_schedule.diff().tolist()
    times = host_times[:-1]

    # Batch condition mask emptiness checks into a single device-to-host sync.
    mask_flags = torch.stack(
        [getattr(cond, name + "_mask").any() for name in CONDITION_NAMES]
    ).tolist()
    # Guided conditions with their scales, and the branch that drops each of them.
    scales = {
        name: float(getattr(guidance, "scale_" + name))
        for name, has_cond in zip(CONDITION_NAMES, mask_flags, strict=True)
        if getattr(guidance, "scale_" + name) > 0 and has_cond
    }
    has_speaker_cond = bool(mask_flags[CONDITION_NAMES.index("speaker")])
    dropped = {name: cond.drop(name) for name in CONDITION_NAMES}
    tag_coefs = _tag_coefficients(guidance, scales.get("text", 0.0), times)
    # Rows of the tag branch when only some rows have tags; None: all rows.
    tag_rows = None
    if untagged_text is not None and any(tag_coefs):
        rows = torch.nonzero(untagged_text[1].any(dim=1), as_tuple=True)[0]
        if rows.numel():
            scales["tag"] = guidance.scale_tag
            plain = replace(cond, text=untagged_text[0], text_mask=untagged_text[1])
            if rows.numel() != batch_size:
                tag_rows = rows
                plain = plain.index(rows)
            dropped["tag"] = plain
    if speaker_uncond_mode == "noise" and has_speaker_cond:
        noise = torch.randn(cond.speaker.shape, device=rng_device, dtype=dtype, generator=rng).to(
            device
        )
        # Replace only valid speaker tokens. Missing references and padding stay masked.
        dropped["speaker"] = replace(
            cond,
            speaker=noise * cond.speaker.std().clamp_min(1e-6),
            speaker_mask=cond.speaker_mask,
        )

    # Conditions guided at each step; the tag term is active where its coefficient is nonzero.
    min_t = {
        "text": float(guidance.min_t),
        "speaker": float(guidance.min_t),
        "voice": float(guidance.min_t_voice),
        "style": float(guidance.min_t_style),
    }
    active_per_step = [
        tuple(
            name
            for name in scales
            if (tag_coefs[i] != 0.0 if name == "tag" else min_t[name] <= t_value <= guidance.max_t)
        )
        for i, t_value in enumerate(times)
    ]
    # Both text differences belong to the same turn in alternating mode.
    alternating_names = [
        name for name in CONDITION_NAMES if name in scales or (name == "text" and "tag" in scales)
    ]

    # Independent CFG packs only the branches active at a step; one bundle (and KV
    # cache) per distinct active set, so inactive branches cost nothing.
    packs: dict[tuple[str, ...], _PackedBranches] = {}
    bundles = {"cond": cond}
    if independent:
        for names in dict.fromkeys(names for names in active_per_step if names):
            packs[names] = _pack_branches(names, cond, dropped, latent_mask, tag_rows, device)
        bundles.update({pack.key: pack.conditions for pack in packs.values()})
    else:
        bundles.update({name: dropped[name] for name in scales})
    use_cache = bool(use_context_kv_cache or speaker_kv_scale is not None)
    if use_cache:
        # Project unique condition states once instead of re-projecting every packed CFG bundle.
        # Drop branches (except untagged text and noise-mode speaker) share the exact same states
        # as `cond`; only their masks differ, and project_context depends on states only.
        base_idx = torch.arange(batch_size, device=device, dtype=torch.long)
        pool_parts = [cond]
        branch_indices: dict[str, torch.Tensor] = {
            "cond": base_idx,
            "text": base_idx,
            "speaker": base_idx,
            "voice": base_idx,
            "style": base_idx,
        }
        offset = batch_size
        if "tag" in scales:
            tag_cond = dropped["tag"]
            tag_n = tag_cond.text.shape[0]
            pool_parts.append(tag_cond)
            branch_indices["tag"] = torch.arange(offset, offset + tag_n, device=device, dtype=torch.long)
            offset += tag_n
        if speaker_uncond_mode == "noise" and "speaker" in scales and has_speaker_cond:
            pool_parts.append(dropped["speaker"])
            branch_indices["speaker"] = torch.arange(
                offset, offset + batch_size, device=device, dtype=torch.long
            )
            offset += batch_size

        pool_kv = model.project_context(
            pool_parts[0] if len(pool_parts) == 1 else Conditions.cat(pool_parts)
        )

        def _gather_kv(indices: torch.Tensor) -> ContextKV:
            return [tuple(tensor.index_select(0, indices) for tensor in layer) for layer in pool_kv]

        can_broadcast_b1 = (
            len(pool_parts) == 1
            and batch_size == 1
            and bool(getattr(model.velocity, "supports_broadcast_kv", False))
        )
        shared_kv = _BroadcastContextKV(pool_kv) if can_broadcast_b1 else None
        context_kv: dict[str, ContextKV | None] = {
            "cond": pool_kv if len(pool_parts) == 1 else _gather_kv(base_idx)
        }
        if independent:
            for names, pack in packs.items():
                if can_broadcast_b1 and pack.rows is None:
                    context_kv[pack.key] = shared_kv
                else:
                    idx = torch.cat([base_idx, *(branch_indices[name] for name in names)], dim=0)
                    context_kv[pack.key] = _gather_kv(idx)
        else:
            for name in scales:
                context_kv[name] = (
                    pool_kv if (can_broadcast_b1 and name != "tag") else _gather_kv(branch_indices[name])
                )
    else:
        context_kv = {name: None for name in bundles}
    if speaker_kv_scale is not None:
        seen_kv: set[int] = set()
        for kv in context_kv.values():
            if kv is None or id(kv) in seen_kv:
                continue
            seen_kv.add(id(kv))
            scale_speaker_kv(kv, float(speaker_kv_scale), speaker_kv_max_layers)
    speaker_kv_active = speaker_kv_scale is not None
    vel_input_dtype = getattr(model.velocity, "velocity_input_dtype", None) or dtype

    def evaluate(name, x, tau, mask):
        return model.velocity(
            x.to(vel_input_dtype), tau, bundles[name], mask, context_kv=context_kv[name]
        )

    def independent_velocity(i, active, x_t, tt):
        pack = packs[active]
        mult = len(pack.sizes)
        velocities = evaluate(
            pack.key,
            x_t.repeat(mult, 1, 1) if pack.rows is None else x_t[pack.rows],
            tt.repeat(mult) if pack.rows is None else tt[pack.rows],
            pack.latent_mask,
        ).split(pack.sizes, dim=0)
        v_cond = velocities[0]
        v = v_cond
        for name, dropped_velocity in zip(active, velocities[1:], strict=True):
            scale = tag_coefs[i] if name == "tag" else scales[name]
            if name == "tag" and tag_rows is not None:
                # NOTE: `dropped_velocity` on the tag branch is `v_untagged` (which still carries
                # the full spoken transcript), NOT an unconditional null branch. Applying s* here
                # would break the `text*(untagged-null) + tag*(full-untagged)` cancellation and
                # subtract spoken-word energy whenever tags add vocal events.
                correction = scale * (v_cond[tag_rows] - dropped_velocity)
                v = v.index_add(0, tag_rows, correction)
            elif name == "tag":
                v = v + scale * (v_cond - dropped_velocity)
            else:
                if use_cfg_zero_star:
                    s_star = _cfg_zero_scale(v_cond, dropped_velocity)
                    v = v + scale * (v_cond - s_star * dropped_velocity)
                else:
                    v = v + scale * (v_cond - dropped_velocity)
        return v

    def alternating_velocity(i, active, x_t, tt):
        full = v = evaluate("cond", x_t, tt, latent_mask)
        # Alternate among the conditions guided at this step, so a condition
        # outside its interval never takes the turn of an active one. The tag
        # term rides on the text turn.
        turns = [
            name
            for name in alternating_names
            if name in active or (name == "text" and "tag" in active)
        ]
        name = turns[i % len(turns)]
        if name in active:
            uncond = evaluate(name, x_t, tt, latent_mask)
            if use_cfg_zero_star:
                s_star = _cfg_zero_scale(full, uncond)
                v = v + scales[name] * (full - s_star * uncond)
            else:
                v = v + scales[name] * (full - uncond)
        if name == "text" and "tag" in active:
            if tag_rows is None:
                plain = evaluate("tag", x_t, tt, latent_mask)
                v = v + tag_coefs[i] * (full - plain)
            else:
                plain = evaluate("tag", x_t[tag_rows], tt[tag_rows], latent_mask[tag_rows])
                v = v.index_add(0, tag_rows, tag_coefs[i] * (full[tag_rows] - plain))
        return v

    def step_velocity(i_step, active_names, x_in, t_val):
        tt_in = torch.full((batch_size,), t_val, device=device, dtype=dtype)
        if not active_names:
            v_out = evaluate("cond", x_in, tt_in, latent_mask)
        elif independent:
            v_out = independent_velocity(i_step, active_names, x_in, tt_in)
        else:
            v_out = alternating_velocity(i_step, active_names, x_in, tt_in)
        if rescale_k is not None and rescale_sigma is not None:
            v_out = temporal_score_rescale(
                v_pred=v_out,
                x_t=x_in,
                t=t_val,
                rescale_k=float(rescale_k),
                rescale_sigma=float(rescale_sigma),
            )
        return v_out

    skip_steps = cfg_zero_skip_steps(
        host_schedule,
        use_cfg_zero_star=use_cfg_zero_star,
        cfg_zero_init_steps=cfg_zero_init_steps,
    )
    prev_v: torch.Tensor | None = None
    prev_dt: float | None = None
    prev_active: tuple[str, ...] | None = None
    unguided_tail_count = 0
    # Strictly opt-in (lossy speed mode): reuse CFG delta (v_guided - v_cond) on alternating
    # guided steps so only B=1 runs on odd guided steps. Default OFF for 100% lossless parity.
    cfg_delta_reuse = os.environ.get("IRODORI_RF_CFG_DELTA_REUSE", "0") == "1"
    cached_cfg_delta: torch.Tensor | None = None
    cached_cfg_active: tuple[str, ...] | None = None
    guided_step_count = 0

    for i in range(num_steps):
        if step_callback is not None:
            step_callback(i, num_steps)
        t = host_times[i]
        t_next = host_times[i + 1]
        if i < skip_steps:
            # CFG-Zero* Zero-Init: v = 0 leaves x_t unchanged, skipping the DiT call.
            if (
                speaker_kv_active
                and speaker_kv_min_t is not None
                and (t_next < speaker_kv_min_t)
                and (t >= speaker_kv_min_t)
            ):
                seen_kv = set()
                for kv in context_kv.values():
                    if kv is None or id(kv) in seen_kv:
                        continue
                    seen_kv.add(id(kv))
                    scale_speaker_kv(kv, 1.0 / float(speaker_kv_scale), speaker_kv_max_layers)
                speaker_kv_active = False
            continue

        dt = host_dts[i]
        active = active_per_step[i]

        if solver == "tail_reuse" and not active:
            unguided_tail_count += 1
            if unguided_tail_count >= 2 and (unguided_tail_count % 2 == 0) and prev_v is not None:
                x_t = x_t + prev_v * dt
                continue
        else:
            unguided_tail_count = 0

        if cfg_delta_reuse and independent and active and rescale_k is None and rescale_sigma is None:
            guided_step_count += 1
            if (
                guided_step_count >= 2
                and (guided_step_count % 2 == 0)
                and cached_cfg_delta is not None
                and cached_cfg_active == active
            ):
                tt_in = torch.full((batch_size,), t, device=device, dtype=dtype)
                v = evaluate("cond", x_t, tt_in, latent_mask) + cached_cfg_delta
            else:
                tt_in = torch.full((batch_size,), t, device=device, dtype=dtype)
                v_cond = evaluate("cond", x_t, tt_in, latent_mask)
                v = step_velocity(i, active, x_t, t)
                cached_cfg_delta = v - v_cond
                cached_cfg_active = active
        else:
            if not active:
                guided_step_count = 0
                cached_cfg_delta = None
                cached_cfg_active = None
            v = step_velocity(i, active, x_t, t)

        if solver == "heun" and t_next > 1e-4:
            x_pred = x_t + v * dt
            v_next = step_velocity(i, active, x_pred, t_next)
            v_eff = 0.5 * (v + v_next)
        elif solver == "ab2" and prev_v is not None and prev_dt is not None and active == prev_active:
            ratio = min(max(dt / prev_dt, 0.0), 1.5)
            v_eff = (1.0 + 0.5 * ratio) * v - (0.5 * ratio) * prev_v
        else:
            v_eff = v

        if (
            speaker_kv_active
            and speaker_kv_min_t is not None
            and (t_next < speaker_kv_min_t)
            and (t >= speaker_kv_min_t)
        ):
            seen_kv = set()
            for kv in context_kv.values():
                if kv is None or id(kv) in seen_kv:
                    continue
                seen_kv.add(id(kv))
                scale_speaker_kv(kv, 1.0 / float(speaker_kv_scale), speaker_kv_max_layers)
            speaker_kv_active = False

        x_t = x_t + v_eff * dt
        prev_v = v
        prev_dt = dt
        prev_active = active

    if step_callback is not None:
        step_callback(num_steps, num_steps)
    return x_t
