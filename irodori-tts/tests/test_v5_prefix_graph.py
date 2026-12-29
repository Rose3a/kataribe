"""続き生成の前の行（prefix）の CUDA Graph 化が、eager と同じ値を返すか。

実物の v5 Small（HF キャッシュ）と CUDA があるときだけ動く。前の行の長さを変えて、
encode_prefix と project_context（prefix の K/V を含む）を eager と graph 版で比べる。
encode_prefix の値は、0 で埋めて行列が大きくなると cuBLAS の kernel が変わり bf16 の丸めで
1〜2 目盛り違うことがあるので、相対誤差で見る（mask・位置・開始フレーム・K/V は完全一致）。
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import torch

BOX = Path(__file__).resolve().parents[2]
for p in (BOX / "irodori-tts" / "wrapper", BOX / "runtime" / "irodori-v5"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cuda_graphs  # noqa: E402

CUDA = torch.cuda.is_available()


class BucketTests(unittest.TestCase):
    def test_bucket_and_pad(self):
        self.assertEqual(cuda_graphs._prefix_bucket(1, 4), 64)
        self.assertEqual(cuda_graphs._prefix_bucket(64, 4), 64)
        self.assertEqual(cuda_graphs._prefix_bucket(65, 4), 128)
        self.assertEqual(cuda_graphs._prefix_bucket(1500, 4), 1536)
        self.assertIsNone(cuda_graphs._prefix_bucket(1537, 4))
        x = torch.ones(2, 3, 5)
        y = cuda_graphs._pad_time(x, 7)
        self.assertEqual(tuple(y.shape), (2, 7, 5))
        self.assertTrue(bool((y[:, 3:] == 0).all()))
        m = cuda_graphs._pad_time(torch.ones(2, 3, dtype=torch.bool), 6)
        self.assertEqual(m.dtype, torch.bool)
        self.assertEqual(int(m.sum()), 6)


def _v5_checkpoint():
    hub = BOX / ".cache" / "huggingface" / "hub" / "models--Aratako--Irodori-TTS-v5-Small" / "snapshots"
    found = sorted(hub.glob("*/model.safetensors")) if hub.is_dir() else []
    return found[-1] if found else None


@unittest.skipUnless(CUDA, "CUDA is not available")
class PrefixGraphMatchesEagerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ck = _v5_checkpoint()
        if ck is None:
            raise unittest.SkipTest("Aratako/Irodori-TTS-v5-Small is not cached")
        os.environ.setdefault("HF_HOME", str(BOX / ".cache" / "huggingface"))
        from irodori_tts_v5.inference_runtime import InferenceRuntime, RuntimeKey

        cls.rt = InferenceRuntime.from_key(RuntimeKey(
            checkpoint=str(ck), model_device="cuda", model_precision="bf16",
            codec_device="cuda", codec_precision="bf16"))
        cls.model = cls.rt.model
        cls.eager_encode_prefix = cls.model.encode_prefix
        cls.eager_project_context = cls.model.project_context
        cls.wrappers = cuda_graphs.install(cls.model, log=lambda m: None)

    @classmethod
    def tearDownClass(cls):
        for wrap in getattr(cls, "wrappers", {}).values():
            wrap.clear()

    def conditions(self, frames):
        model = self.model
        gen = torch.Generator(device="cuda").manual_seed(frames)
        latent = torch.randn(1, frames, model.cfg.latent_dim, device="cuda", generator=gen).to(model.dtype)
        mask = torch.ones(1, frames, dtype=torch.bool, device="cuda")
        text_ids = torch.randint(5, 1000, (1, 20), device="cuda", generator=gen)
        batch = {
            "text_ids": text_ids, "text_mask": torch.ones_like(text_ids, dtype=torch.bool),
            "voice_ids": torch.zeros(1, 1, dtype=torch.long, device="cuda"),
            "voice_mask": torch.zeros(1, 1, dtype=torch.bool, device="cuda"),
            "style_ids": torch.zeros(1, 1, dtype=torch.long, device="cuda"),
            "style_mask": torch.zeros(1, 1, dtype=torch.bool, device="cuda"),
            "ref_latent": torch.zeros(1, 1, model.cfg.latent_dim, device="cuda", dtype=model.dtype),
            "ref_mask": torch.zeros(1, 1, dtype=torch.bool, device="cuda"),
            "prefix_latent": latent, "prefix_mask": mask,
            "target_start": torch.full((1,), frames, dtype=torch.long, device="cuda"),
        }
        return latent, mask, batch

    def test_wrappers_installed(self):
        self.assertIn("prefix_encoder", self.wrappers)
        self.assertIn("prefix_kv", self.wrappers)

    def test_encode_prefix_and_context_match_eager(self):
        with torch.inference_mode():
            for frames in (3, 37, 100, 301, 1000):
                latent, mask, batch = self.conditions(frames)
                eager = self.eager_encode_prefix(latent, mask)
                graphed = self.model.encode_prefix(latent, mask)
                for a, b in zip(eager, graphed):
                    self.assertEqual(tuple(a.shape), tuple(b.shape), frames)
                state_a, state_b = eager[0].float(), graphed[0].float()
                rel = float((state_a - state_b).norm() / state_a.norm())
                # bf16 の 1 目盛りは 2^-7 ≒ 0.8%。1 パッチだけの前の行（3 フレーム）で 0.7% だった
                self.assertLess(rel, 2e-2, f"encode_prefix differs at {frames} frames (relative {rel:.2e})")
                for a, b in zip(eager[1:], graphed[1:]):
                    self.assertTrue(torch.equal(a, b), f"encode_prefix mask/positions differ at {frames} frames")
                cond = self.model.encode_conditions(batch)
                ref = self.eager_project_context(cond)
                got = self.model.project_context(cond)
                for layer_ref, layer_got in zip(ref, got):
                    for a, b in zip(layer_ref, layer_got):
                        self.assertEqual(tuple(a.shape), tuple(b.shape), frames)
                        # RTX 3060 では全部一致。L4 では 3 フレームのときだけ bf16 の丸めで 0.03% ずれた
                        rel = float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-12))
                        self.assertLess(rel, 2e-3, f"project_context differs at {frames} frames (relative {rel:.2e})")
        self.assertGreater(self.wrappers["prefix_encoder"].replays, 0)
        self.assertGreater(self.wrappers["prefix_kv"].replays, 0)


if __name__ == "__main__":
    unittest.main()
