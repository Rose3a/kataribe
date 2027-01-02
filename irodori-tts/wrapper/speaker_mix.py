"""Compose a preview speaker embedding from per-token speaker contributions."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def compose_speaker_mix(tokens: list, cassette) -> torch.Tensor:
    """Return a 16x768 embedding; an unassigned token remains exactly zero.

    Contribution values determine the ratio among speakers. The largest value
    controls the token's overall gain, so adding another speaker never doubles
    the embedding magnitude by accident.
    """
    import torch
    if not isinstance(tokens, list) or len(tokens) != 16:
        raise ValueError("配合は16列で指定してください")
    output = torch.zeros((16, 768), dtype=torch.float32)
    for token_index, entries in enumerate(tokens):
        if not isinstance(entries, list) or len(entries) > 32:
            raise ValueError(f"{token_index + 1}列目の話者は32人までです")
        if not entries:
            continue
        total = 0.0
        gain = 0.0
        weighted = torch.zeros(768, dtype=torch.float32)
        seen = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"{token_index + 1}列目の配合の形式が正しくありません")
            name = entry.get("speaker")
            strength = entry.get("strength")
            if not isinstance(name, str) or not cassette.has(name) or name in seen:
                raise ValueError(f"{token_index + 1}列目の話者が見つからないか、重複しています")
            seen.add(name)
            if isinstance(strength, bool) or not isinstance(strength, (int, float)):
                raise ValueError("強度は0〜1の数で指定してください")
            strength = float(strength)
            if not math.isfinite(strength) or not 0 <= strength <= 1:
                raise ValueError("強度は0〜1の数で指定してください")
            if strength == 0:
                continue
            source = cassette.get(name).float()
            if source.ndim == 3 and source.shape[0] == 1:
                source = source[0]
            if source.shape != output.shape or not torch.isfinite(source).all():
                raise ValueError(f"「{cassette.display_name(name)}」は16トークンの話者ではないため、話者マージでは使えません")
            weighted += source[token_index] * strength
            total += strength
            gain = max(gain, strength)
        if total:
            output[token_index] = weighted * (gain / total)
    return output
