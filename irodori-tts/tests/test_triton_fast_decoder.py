"""Triton 版の 24kHz デコーダが PyTorch 版と同じ音を出し、使えないときは PyTorch 版に戻ることを確かめる。重みは乱数。"""
from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

BOX = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BOX / "irodori-tts" / "wrapper")]

import codec_decoder  # noqa: E402
import fast_decoder  # noqa: E402
import triton_v5  # noqa: E402
from vendor.lfm_decoder import LFMDecoder  # noqa: E402


def _decoder(**config):
    torch.manual_seed(0)
    return fast_decoder.FastDecoder(LFMDecoder(output_gain=0.92, **config)).cuda().eval().requires_grad_(False)


def _runtime():
    model = types.SimpleNamespace(hop_length=1920, decoder=None, quantizer=types.SimpleNamespace(out_proj=None))
    return types.SimpleNamespace(codec=types.SimpleNamespace(
        model=model, sample_rate=48000, latent_dim=32, device="cuda", dtype=torch.bfloat16))


@unittest.skipUnless(triton_v5.supported(), "needs Triton and an RTX 30 series or newer GPU")
class TritonFastDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import triton_fast_decoder
        cls.module = triton_fast_decoder
        cls.reference = _decoder()
        cls.decoder = triton_fast_decoder.Decoder(cls.reference)
        cls.decoder(torch.zeros(1, 2, 32))

    def _snr(self, z):
        with torch.inference_mode():
            expected = self.reference(z.transpose(1, 2))
        actual = self.decoder(z)
        self.assertEqual((actual.shape, actual.dtype), (expected.shape, torch.float32))
        return float(10 * torch.log10(expected.square().sum() / (expected - actual).square().sum()))

    def test_matches_pytorch(self):
        # 短い行、アテンションの窓（前後 30 コマ）の境目、位置の表を作り直す長さ（2048 コマ = 683 フレーム）
        for shape in ((1, 1, 32), (1, 10, 32), (1, 11, 32), (2, 21, 32), (1, 22, 32), (1, 300, 32), (1, 700, 32)):
            self.assertGreater(self._snr(torch.randn(shape, device="cuda")), 80.0, shape)

    def test_loud_output_is_limited_like_pytorch(self):
        z = torch.randn(1, 40, 32, device="cuda")
        # 音量の列だけを上げる（出力層の bias は、前半が音量・後半が位相）
        louder = self.decoder.head_bias.clone()
        louder[:self.decoder.bins] += 6.0
        reference = _decoder()
        reference.lfm.head.bias.data[:self.decoder.bins] += 6.0
        with torch.inference_mode():
            expected = reference(z.transpose(1, 2))
        with mock.patch.object(self.decoder, "head_bias", louder):
            actual = self.decoder(z)
        self.assertGreater(float(expected.abs().max()), fast_decoder.LIMIT_KNEE)
        self.assertLessEqual(float(actual.abs().max()), 1.0)
        self.assertLess(float((actual - expected).abs().max()), 1e-3)

    def test_no_compile_after_the_first_line(self):
        """長さが変わっても、合成の途中でコンパイルが始まらない。"""
        from triton.runtime import jit
        with mock.patch.object(jit.JITFunction, "_do_compile", side_effect=AssertionError("compiled during synthesis")):
            for frames in (*range(1, 34), 64, 100, 300, 320):
                self.decoder(torch.zeros(1, frames, 32))
            with mock.patch.dict(self.module.TILES, {"down": (8, 8, 4, 1)}):  # 見張りが効いているか
                with self.assertRaises(AssertionError):
                    self.decoder(torch.zeros(1, 2, 32))

    def test_weights_are_repacked(self):
        import vram_trim
        z = torch.randn(1, 9, 32, device="cuda")
        before = self.decoder(z)
        found = {s.data_ptr() for s in vram_trim._cuda_storages(self.decoder)}
        self.assertIn(self.decoder.layers[0][3].untyped_storage().data_ptr(), found)
        vram_trim.repack_storages(self.decoder)
        self.assertTrue(torch.equal(self.decoder(z), before))

    def _installed(self, *, triton=True, env="1", codec_env="1", decoder=None):
        runtime = _runtime()
        with mock.patch.object(fast_decoder, "load", lambda *a, **k: decoder or self.reference), \
                mock.patch.dict(os.environ, {"IRODORI_TRITON": env, "IRODORI_TRITON_CODEC": codec_env}):
            self.assertTrue(codec_decoder.install_torch_decoder(runtime, "fast-24k", triton=triton))
        self.assertEqual(runtime.codec.decoder_variant, "fast-24k")
        return isinstance(runtime.codec.decode_latent, self.module.Decoder)

    def test_install_picks_the_decoder(self):
        self.assertTrue(self._installed())
        self.assertFalse(self._installed(env="0"))        # CUDA を選んだとき
        self.assertFalse(self._installed(codec_env="0"))
        self.assertFalse(self._installed(triton=False))   # TensorRT 版の予備

    def test_unknown_shape_falls_back_to_pytorch(self):
        self.assertFalse(self._installed(decoder=_decoder(window=40)))


if __name__ == "__main__":
    unittest.main()
