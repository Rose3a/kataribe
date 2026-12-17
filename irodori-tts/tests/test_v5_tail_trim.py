"""v5 の find_flattening_point（まとめて計算する版）が、元の 1 フレームずつのループと同じ位置を返すか。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

BOX = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BOX / "runtime" / "irodori-v5"))

from irodori_tts_v5.audio_io import find_flattening_point  # noqa: E402

CUDA = torch.cuda.is_available()


def loop_flattening_point(latent, target_value=0.0, window_size=20, std_threshold=0.05,
                          mean_threshold=0.1):
    """The original per-frame implementation, kept as the reference."""
    total_frames = int(latent.shape[0])
    if total_frames <= 0 or window_size <= 0:
        return total_frames
    pad = torch.zeros((window_size, latent.shape[1]), device=latent.device, dtype=latent.dtype)
    padded = torch.cat([latent, pad], dim=0)
    for i in range(padded.shape[0] - window_size):
        window = padded[i: i + window_size]
        if (window.std(unbiased=False) < std_threshold
                and torch.abs(window.mean() - target_value) < mean_threshold):
            return int(i)
    return total_frames


def cases():
    generator = torch.Generator().manual_seed(7)
    for _ in range(120):
        frames = int(torch.randint(1, 300, (1,), generator=generator))
        latent = torch.randn(frames, 32, generator=generator)
        start = int(torch.randint(0, frames + 1, (1,), generator=generator))
        # Tails whose spread sweeps across the 0.05 threshold.
        scale = float(torch.rand(1, generator=generator)) * 0.2
        offset = float(torch.randn(1, generator=generator)) * 0.1
        latent[start:] = latent[start:] * scale + offset
        yield latent
    yield torch.zeros(5, 32)
    yield torch.ones(40, 32)


class V5TailTrimTests(unittest.TestCase):
    def test_matches_loop_on_cpu_in_bf16_and_fp32(self):
        for latent in cases():
            for dtype in (torch.bfloat16, torch.float32):
                for window in (1, 5, 20):
                    x = latent.to(dtype)
                    self.assertEqual(find_flattening_point(x, window_size=window),
                                     loop_flattening_point(x, window_size=window))

    @unittest.skipUnless(CUDA, "CUDA is not available")
    def test_matches_loop_on_cuda(self):
        for latent in cases():
            for dtype in (torch.bfloat16, torch.float32):
                x = latent.to("cuda", dtype)
                self.assertEqual(find_flattening_point(x), loop_flattening_point(x))

    def test_empty_and_bad_window(self):
        self.assertEqual(find_flattening_point(torch.zeros(0, 32)), 0)
        self.assertEqual(find_flattening_point(torch.randn(10, 32), window_size=0), 10)
        with self.assertRaises(ValueError):
            find_flattening_point(torch.zeros(4))


if __name__ == "__main__":
    unittest.main()
