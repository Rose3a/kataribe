"""Fast Decoder（fast-24k）: 48kHz の書き出し・窓分け・取り付け・選択の確認。重みがなくても動く。"""
from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

BOX = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BOX / "irodori-tts" / "wrapper"))

import codec_decoder  # noqa: E402
import fast_decoder  # noqa: E402
from stream_decode import StreamingDecode  # noqa: E402
from vendor.lfm_decoder import LFMDecoder  # noqa: E402


def small(seed=0):
    torch.manual_seed(seed)
    return fast_decoder.FastDecoder(LFMDecoder(dim=64, output_gain=0.92).eval()).eval().requires_grad_(False)


def fake_runtime():
    model = types.SimpleNamespace(hop_length=1920, decoder=None, quantizer=types.SimpleNamespace(out_proj=None))
    codec = types.SimpleNamespace(model=model, sample_rate=48000, latent_dim=32, device="cpu", dtype=torch.bfloat16)
    return types.SimpleNamespace(codec=codec)


class FastDecoderTests(unittest.TestCase):
    def test_48k_output_interpolates_the_24k_output(self):
        dec = small()
        for frames in (1, 2, 40):
            z = torch.randn(1, 32, frames)
            with patch.object(fast_decoder, "soft_limit", lambda x: x):
                ours = dec(z)
            self.assertEqual(tuple(ours.shape), (1, 1, frames * 1920))
            theirs = dec.lfm(z)
            self.assertLess(float((ours[..., ::2] - theirs).abs().max()), 1e-4 * float(theirs.abs().max()))

    def test_nothing_above_12k(self):
        power = torch.fft.rfft(small()(torch.randn(1, 32, 50))[0, 0] * torch.hann_window(96000)).abs().square()
        cut = int(power.numel() * 12100 / 24000)
        self.assertLess(float(power[cut:].sum() / power.sum()), 1e-4)

    def test_limiter_keeps_quiet_samples_and_stays_below_one(self):
        x = torch.linspace(-3, 3, 6001)
        y = fast_decoder.soft_limit(x)
        self.assertLessEqual(float(y.abs().max()), 1.0)
        self.assertTrue(torch.equal(y[x.abs() <= 0.9], x[x.abs() <= 0.9]))
        self.assertTrue(bool((y.diff() >= 0).all()))

    def test_install_works_with_windowed_decoding(self):
        runtime, dec = fake_runtime(), small()
        with patch.object(fast_decoder, "load", lambda *a, **k: dec):
            self.assertTrue(codec_decoder.install_torch_decoder(runtime, "fast-24k"))
        latent = torch.randn(1, 200, 32)
        whole = runtime.codec.decode_latent(latent)
        stream = StreamingDecode.install(runtime)
        stream.chunk_frames = 60
        self.assertEqual(runtime.codec.decode_latent(latent).shape, whole.shape)
        self.assertEqual(whole.dtype, torch.float32)

    def test_long_latents_in_windows_match_one_pass(self):
        dec = small()
        margin = dec.lfm.receptive_field
        sizes = []

        def run(latent):
            sizes.append(latent.shape[1])
            return dec(latent.transpose(1, 2))

        for frames in (100, 101, 333):
            latent = torch.randn(1, frames, 32)
            whole = dec(latent.transpose(1, 2))
            parts = fast_decoder._in_windows(run, latent, margin, limit=100)
            self.assertEqual(parts.shape, whole.shape)
            self.assertLess(float((parts - whole).abs().max()), 1e-3 * float(whole.abs().max()))
        self.assertLessEqual(max(sizes), 100)

    def test_wrong_codec_is_refused(self):
        runtime = fake_runtime()
        runtime.codec.sample_rate = 44100
        with self.assertRaises(ValueError):
            fast_decoder.install_torch(runtime)

    def test_selection(self):
        import trt_codec
        self.assertEqual(codec_decoder.normalize_codec_decoder("FAST-24k"), "fast-24k")
        self.assertFalse(codec_decoder.is_distilled_decoder("fast-24k"))
        with patch.object(fast_decoder, "ensure_plan", lambda *a: "fast"), \
                patch.object(trt_codec, "ensure_codec_plan", lambda *a: "dacvae"):
            for value, expected in (("fast-24k", "fast"), ("full", "dacvae"), ("w768-48k", "dacvae")):
                with patch.dict(os.environ, {"IRODORI_CODEC_DECODER": value}):
                    self.assertEqual(codec_decoder.ensure_selected_plan(None, None), expected)


if __name__ == "__main__":
    unittest.main()
