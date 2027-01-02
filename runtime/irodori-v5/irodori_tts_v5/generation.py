"""Latent generation for a batch of rows: encode the conditions and each row's preceding
audio, then run the sampler that fits the model (RF with guidance, or MeanFlow)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch

from .config import SamplingConfig
from .dataset import pad_latents
from .guidance import CfgGuidance
from .meanflow import sample_euler_meanflow
from .model import TextToLatentRFDiT
from .pdd import sample_pdd
from .rf import draw_initial_noise, sample_euler_rf_cfg


def _crop_histories(
    batch: Mapping[str, torch.Tensor],
    lengths: Sequence[int],
    *,
    max_prefix_frames: int,
    max_clip_frames: int,
) -> list[torch.Tensor]:
    """Each row's most recent preceding audio, (frames, latent_dim), cropped so that
    history and target together stay within the training clip length."""
    prefix_mask = batch["prefix_mask"]
    prefix_latent = batch["prefix_latent"]
    prefix_lens = prefix_mask.sum(dim=1).tolist()
    elapsed = batch["target_start"].tolist()
    prefixes: list[torch.Tensor] = []
    for i, (x, m, plen, start) in enumerate(
        zip(prefix_latent, prefix_mask, prefix_lens, elapsed, strict=False)
    ):
        if int(plen) == 0:
            p = x[:0]
        else:
            p = x[m][-max_prefix_frames:]
        if int(start) < len(p):
            raise ValueError("Original audio length is shorter than supplied prefix")
        prefixes.append(p)
    # A shorter target leaves room for more history. Crop only the encoder input.
    return [
        history[max(0, len(history) - (max_clip_frames - count)) :]
        for history, count in zip(prefixes, lengths, strict=True)
    ]


def generate_latents(
    model: TextToLatentRFDiT,
    batch: Mapping[str, torch.Tensor],
    total_frames: int | Sequence[int],
    *,
    seed: int | Sequence[int] = 0,
    num_steps: int = 40,
    max_prefix_frames: int = SamplingConfig.max_prefix_frames,
    max_clip_frames: int = SamplingConfig.max_clip_frames,
    use_context_kv_cache: bool = True,
    guidance: CfgGuidance | None = None,
    speaker_uncond_mode: str = "mask",
    rf_options: Mapping[str, Any] | None = None,
    step_callback: Callable[[int, int], None] | None = None,
    encoded_conditions: Any = None,
    preencoded_untagged: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Generate every row in one pass with the ordinary RF/MF sampler.

    ``batch`` is a collated batch (see ``model.encode_conditions``) of requests and
    candidates; every row keeps its own length (``total_frames``, in frames) and its own
    seed (``seed``; an int gives row i the seed ``seed + 100000 * i``). A row with
    continuation audio (``prefix_latent`` / ``prefix_mask``) is conditioned on its most
    recent history, cropped to ``max_prefix_frames`` and so that history and target
    together stay within ``max_clip_frames``, the training clip length.

    ``untagged_ids`` / ``untagged_mask`` in the batch are the transcripts without tags
    (empty mask for rows without tags); they are encoded when the guidance needs a tag
    branch. ``guidance``, ``speaker_uncond_mode`` and ``rf_options`` (further keyword
    arguments of ``rf.sample_euler_rf_cfg``) apply to RF models only. ``*_drop`` row masks
    in the batch remove a condition from their rows (``Conditions.drop_rows``); a row
    whose text is dropped gets no tag branch.

    Returns latents (B, max(total_frames), latent_dim), zero beyond each row's length.
    """
    bsz = batch["text_ids"].shape[0]
    lengths = (
        [int(total_frames)] * bsz
        if isinstance(total_frames, int)
        else [int(n) for n in total_frames]
    )
    seeds = [int(seed) + i * 100000 for i in range(bsz)] if isinstance(seed, int) else list(seed)
    if len(lengths) != bsz or len(seeds) != bsz or min(*lengths, max_prefix_frames, num_steps) <= 0:
        raise ValueError("Positive lengths/steps and one seed/length per row required")
    if max(lengths) > max_clip_frames:
        raise ValueError(
            f"Target of {max(lengths)} frames exceeds the one-pass limit of {max_clip_frames}"
        )
    device = model.device
    meanflow = model.cfg.flow_parameterization == "meanflow"
    pdd_steps = getattr(model, "pdd_steps", None)
    cfg_free = meanflow or bool(pdd_steps)
    guidance = CfgGuidance() if guidance is None else guidance
    with torch.inference_mode():
        untagged_mask = batch.get("untagged_mask")
        tag_rows = (
            untagged_mask.any(1)
            if (untagged_mask is not None and untagged_mask.shape[1] > 0)
            else None
        )
        if tag_rows is not None and batch.get("text_drop") is not None:
            # A row without text has no tags to guide either.
            tag_rows = tag_rows & ~batch["text_drop"].to(tag_rows.device)
        need_tag_branch = bool(
            tag_rows is not None and tag_rows.any() and not cfg_free and guidance.needs_tag_branch
        )

        untagged = None
        if encoded_conditions is not None:
            conditions = encoded_conditions.drop_rows(batch)
            if need_tag_branch:
                if (
                    preencoded_untagged is not None
                    and preencoded_untagged[0].shape[:2] == conditions.text.shape[:2]
                ):
                    text_u, mask_u = preencoded_untagged
                    if batch.get("text_drop") is not None:
                        keep = tag_rows[:, None]
                        text_u = torch.where(keep[:, :, None], text_u, torch.zeros_like(text_u))
                        mask_u = mask_u & keep
                    untagged = (text_u, mask_u)
                else:
                    conditions, state, mask = model.encode_untagged_text(
                        conditions, batch["untagged_ids"], untagged_mask, tag_rows
                    )
                    text = torch.zeros_like(conditions.text)
                    text_mask = torch.zeros_like(conditions.text_mask)
                    text[tag_rows], text_mask[tag_rows] = state, mask
                    untagged = (text, text_mask)
        else:
            if need_tag_branch:
                # Batch tagged and untagged transcripts into a single ModernBERT pass.
                t_ids, t_mask = batch["text_ids"], batch["text_mask"]
                u_ids, u_mask = batch["untagged_ids"][tag_rows], untagged_mask[tag_rows]
                t_len, u_len = int(t_ids.shape[1]), int(u_ids.shape[1])
                max_w = max(t_len, u_len)
                t_ids_p = (
                    torch.nn.functional.pad(t_ids, (0, max_w - t_len), value=0)
                    if t_len < max_w
                    else t_ids
                )
                t_mask_p = (
                    torch.nn.functional.pad(t_mask, (0, max_w - t_len), value=False)
                    if t_len < max_w
                    else t_mask
                )
                u_ids_p = (
                    torch.nn.functional.pad(u_ids, (0, max_w - u_len), value=0)
                    if u_len < max_w
                    else u_ids
                )
                u_mask_p = (
                    torch.nn.functional.pad(u_mask, (0, max_w - u_len), value=False)
                    if u_len < max_w
                    else u_mask
                )
                both = model.encode_text(
                    torch.cat((t_ids_p, u_ids_p), dim=0),
                    torch.cat((t_mask_p, u_mask_p), dim=0),
                )
                pre_text = both[:bsz, :max_w]
                batch_aligned = (
                    {**batch, "text_mask": t_mask_p} if t_len < max_w else batch
                )
                conditions = model.encode_conditions(
                    batch_aligned, include_prefix=False, preencoded_text=pre_text
                ).drop_rows(batch_aligned)
                text = torch.zeros_like(conditions.text)
                text_mask = torch.zeros_like(conditions.text_mask)
                text[tag_rows], text_mask[tag_rows] = both[bsz:, :max_w], u_mask_p
                untagged = (text, text_mask)
            else:
                conditions = model.encode_conditions(batch, include_prefix=False).drop_rows(batch)

        histories = _crop_histories(
            batch, lengths, max_prefix_frames=max_prefix_frames, max_clip_frames=max_clip_frames
        )
        history, history_mask = pad_latents(histories)
        prefix, prefix_mask, prefix_positions, target_start = model.encode_prefix(
            history.to(device), history_mask.to(device)
        )
        conditions = replace(
            conditions,
            prefix=prefix,
            prefix_mask=prefix_mask,
            prefix_positions=prefix_positions,
            target_start=target_start,
        )

        width = max(lengths)
        latent_mask = (
            torch.arange(width, device=device)[None] < torch.tensor(lengths, device=device)[:, None]
        )
        common: dict[str, Any] = {
            "num_steps": num_steps,
            "use_context_kv_cache": use_context_kv_cache,
        }
        if step_callback is not None:
            common["step_callback"] = step_callback
        if str(speaker_uncond_mode).strip().lower() == "noise" and not cfg_free:
            # The speaker noise comes from the same stream as the initial noise, so the
            # sampler draws both, from the first row's seed.
            common["seed"] = seeds[0]
        else:
            common["initial_noise"] = pad_latents(
                [
                    draw_initial_noise(
                        seeds[i], (1, n, model.cfg.latent_dim), device=device, dtype=model.dtype
                    )[0][0]
                    for i, n in enumerate(lengths)
                ]
            )[0]
        if pdd_steps:
            pdd_common = {k: v for k, v in common.items() if k != "num_steps"}
            x = sample_pdd(model, conditions, latent_mask, steps=int(pdd_steps), **pdd_common)
        elif meanflow:
            x = sample_euler_meanflow(model, conditions, latent_mask, **common)
        else:
            x = sample_euler_rf_cfg(
                model,
                conditions,
                latent_mask,
                guidance=guidance,
                speaker_uncond_mode=speaker_uncond_mode,
                untagged_text=untagged,
                **common,
                **dict(rf_options or {}),
            )
        result = x.new_zeros(bsz, width, model.cfg.latent_dim)
        for i, n in enumerate(lengths):
            result[i, :n] = x[i, :n]
        return result
