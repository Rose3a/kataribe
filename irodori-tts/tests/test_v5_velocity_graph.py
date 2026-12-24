"""PyTorch 版の v5 DiT の CUDA Graph 化（velocity_graphs.py）が、素の計算と合うか。小さい乱数のモデルで動く。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

BOX = Path(__file__).resolve().parents[2]
for p in (BOX / "irodori-tts" / "wrapper", BOX / "runtime" / "irodori-v5"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import velocity_graphs  # noqa: E402
from irodori_tts_v5.conditions import Conditions  # noqa: E402
from irodori_tts_v5.config import ModelConfig  # noqa: E402
from irodori_tts_v5 import rf  # noqa: E402
from irodori_tts_v5.layers import RMSNorm  # noqa: E402
from irodori_tts_v5.model import DiffusionBlock, TextToLatentRFDiT, _timestep_mlp  # noqa: E402


class _Tiny(torch.nn.Module):
    """TextToLatentRFDiT の DiT 部分だけ（文章のエンコーダは持たない）。"""

    velocity = TextToLatentRFDiT.velocity
    _timestep_condition = TextToLatentRFDiT._timestep_condition
    gradient_checkpointing = False
    gradient_checkpointing_store_every = 0

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.in_proj = torch.nn.Linear(cfg.latent_dim, cfg.model_dim)
        self.cond_module = _timestep_mlp(cfg)
        self.delta_cond_module = None
        self.blocks = torch.nn.ModuleList(DiffusionBlock(cfg) for _ in range(2))
        self.out_norm = RMSNorm(cfg.model_dim)
        self.out_proj = torch.nn.Linear(cfg.model_dim, cfg.latent_dim)


def _conditions(cfg, rows, text, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    def state(n, dim):
        return torch.randn(rows, n, dim, device="cuda", generator=g)
    def mask(n, on=True):
        return torch.full((rows, n), on, dtype=torch.bool, device="cuda")
    text_mask = mask(text)
    if rows > 1:
        text_mask[1] = False  # CFG の「文なし」の枝
    return Conditions(
        text=state(text, cfg.text_dim), text_mask=text_mask,
        speaker=state(4, cfg.speaker_dim), speaker_mask=mask(4),
        voice=state(1, cfg.caption_dim), voice_mask=mask(1, False),
        style=state(1, cfg.caption_dim), style_mask=mask(1, False),
        prefix=state(3, cfg.prefix_dim), prefix_mask=mask(3),
        prefix_positions=torch.arange(3, device="cuda")[None].expand(rows, -1) * 4,
        target_start=torch.full((rows,), 12, device="cuda"))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
class VelocityGraphTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = ModelConfig(model_dim=64, num_heads=4)
        self.model = _Tiny(self.cfg).cuda().eval()
        self.eager = self.model.velocity
        self.graph = velocity_graphs.VelocityGraphs(self.model, log=lambda m: self.fail(m))
        self.addCleanup(self.graph.clear)

    def _pair(self, rows, frames, text, seed, conditions=None, kv=None):
        c = conditions or _conditions(self.cfg, rows, text, seed)
        kv = kv or [b.attention.project_context(c) for b in self.model.blocks]
        g = torch.Generator("cuda").manual_seed(seed + 100)
        x = torch.randn(rows, frames, self.cfg.latent_dim, device="cuda", generator=g)
        t = torch.full((rows,), 0.6, device="cuda")
        mask = torch.ones(rows, frames, dtype=torch.bool, device="cuda")
        mask[-1, -3:] = False
        return self.eager(x, t, c, mask, None, kv), self.graph(x, t, c, mask, None, kv), c, kv

    def assertClose(self, a, b):
        self.assertEqual(a.shape, b.shape)
        self.assertLess(((a - b).norm() / a.norm()).item(), 1e-4)

    @torch.inference_mode()
    def test_same_values_and_reuse_across_lines(self):
        # 同じ区切りに入る別の行・別の文脈・CFG の枝数の違いを行き来しても、前の行の値が混ざらない
        for rows, frames, text, seed in ((3, 40, 9, 1), (1, 40, 9, 1), (3, 61, 14, 2), (1, 33, 5, 3), (3, 40, 9, 4)):
            a, b, _, _ = self._pair(rows, frames, text, seed)
            self.assertClose(a, b)
        self.assertEqual((self.graph.captures, self.graph.replays, self.graph.eager), (2, 5, 0))

    @torch.inference_mode()
    def test_speaker_kv_scale_is_picked_up(self):
        a, b, c, kv = self._pair(1, 40, 9, 1)
        rf.scale_speaker_kv(kv, 3.0)
        a2, b2, _, _ = self._pair(1, 40, 9, 1, c, kv)
        self.assertGreater((a - a2).abs().max().item(), 1e-4)
        self.assertClose(a2, b2)

    @torch.inference_mode()
    def test_release_drops_the_line_and_long_lines_run_eagerly(self):
        self._pair(1, 40, 9, 1)
        self.graph.release()
        self.assertFalse(self.graph.packed)
        a, b, _, _ = self._pair(1, 40, 9, 2)
        self.assertClose(a, b)
        a, b, _, _ = self._pair(1, velocity_graphs.MAX_FRAMES + 1, 9, 2)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual((self.graph.captures, self.graph.eager), (1, 1))


if __name__ == "__main__":
    unittest.main()
