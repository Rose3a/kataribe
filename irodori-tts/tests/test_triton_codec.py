"""Triton 版のフルデコーダ（triton_codec.Decoder）が FP32 と同じ音を出し、使えないときは cuDNN の方に戻ることを確かめる。"""
from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

BOX = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BOX / "irodori-tts" / "wrapper"), str(BOX / "runtime" / "irodori-v5"), str(Path(__file__).parent)]

import codec_fp16  # noqa: E402
import triton_v5  # noqa: E402


def _codec(width=1536):
    """本物と同じ形で、重みは乱数のデコーダ。"""
    from dacvae.model.dacvae import Decoder
    torch.manual_seed(0)
    decoder = Decoder(16, width, [12, 10, 8, 2], [8, 5, 4, 2]).cuda().eval()
    decoder.alpha = 0.0
    decoder.watermark = lambda x, message=None: decoder.wm_model.encoder_block.forward_no_conv(x)
    with torch.no_grad():
        for name, p in decoder.named_parameters():
            if name.endswith("alpha"):
                p.uniform_(0.2, 3.0)
    model = torch.nn.Module()
    model.encoder = torch.nn.utils.weight_norm(torch.nn.Conv1d(1, 4, 3)).cuda()
    model.quantizer = torch.nn.Module()
    model.quantizer.out_proj = torch.nn.utils.weight_norm(torch.nn.Conv1d(32, 16, 1)).cuda()
    model.decoder, model.hop_length, model.encode, model.decode = decoder, 1920, mock.Mock(), mock.Mock()
    return types.SimpleNamespace(model=model, latent_dim=32, dtype=torch.float32, device="cuda")


def _runtime(width=1536):
    from irodori_tts_v5.inference_runtime import RuntimeKey
    return types.SimpleNamespace(codec=_codec(width), key=RuntimeKey("x", "cuda", codec_precision="fp32"))


@unittest.skipUnless(triton_v5.supported(), "needs triton-windows and an RTX 30 series or newer GPU")
class TritonCodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import triton_codec
        cls.module = triton_codec
        cls.codec = _codec()
        cls.decoder = triton_codec.build(cls.codec.model, 32, 1920)

    def _error(self, z):
        model = self.codec.model
        with torch.inference_mode():
            expected = model.decoder(model.quantizer.out_proj(z.transpose(1, 2)))
        actual = self.decoder(z)
        self.assertEqual((actual.shape, actual.dtype), (expected.shape, torch.float32))
        return ((expected - actual).norm() / expected.norm()).item()

    def test_matches_fp32(self):
        for shape in ((1, 1, 32), (1, 37, 32), (2, 20, 32), (1, 130, 32)):
            self.assertLess(self._error(torch.randn(shape, device="cuda")), 0.02, shape)
        self.assertEqual(self.decoder.fallbacks, 0)

    def test_no_compile_after_build(self):
        """長さが変わっても、合成の途中でコンパイルが始まらない。"""
        from triton.runtime import jit
        with mock.patch.object(jit.JITFunction, "_do_compile", side_effect=AssertionError("compiled during synthesis")):
            for frames in (*range(1, 34), 64, 100, 250, 260):
                self.decoder(torch.zeros(1, frames, 32))
            with mock.patch.dict(self.module.TILES, {("conv1", 96): (32, 32, 32, 4, 3)}):  # 見張りが効いているか
                with self.assertRaises(AssertionError):
                    self.decoder(torch.zeros(1, 2, 32))

    def test_non_finite_output_uses_cudnn(self):
        z = torch.randn(1, 5, 32, device="cuda")
        expected = codec_fp16.Decoder.__call__(self.decoder, z)
        bad = torch.full((5 * 1920,), float("nan"), device="cuda")
        with mock.patch.object(self.decoder, "_one", return_value=bad):
            actual = self.decoder(z)
        self.assertEqual(self.decoder.fallbacks, 1)
        self.decoder.fallbacks = 0
        self.assertTrue(torch.equal(actual, expected))

    def test_weights_are_repacked(self):
        """起動時の重みの詰め直しがデコーダの重みも見つけ、そのあとも同じ音になる。"""
        import vram_trim
        z = torch.randn(1, 9, 32, device="cuda")
        before = self.decoder(z)
        found = {s.data_ptr() for s in vram_trim._cuda_storages(self.decoder)}
        self.assertIn(self.decoder.blocks[0][1].weight.untyped_storage().data_ptr(), found)
        vram_trim.repack_storages(self.decoder)
        self.assertTrue(torch.equal(self.decoder(z), before))

    def test_install_picks_the_decoder(self):
        for env, triton, expected in (("1", True, self.module.Decoder), ("0", True, codec_fp16.Decoder),
                                      ("1", False, codec_fp16.Decoder)):  # triton=False は TensorRT 版
            runtime = _runtime()
            with mock.patch.dict(os.environ, {"IRODORI_TRITON": env}):
                self.assertTrue(codec_fp16.install(runtime, triton=triton))
            self.assertIs(type(runtime.codec.decode_latent), expected)

    def test_unknown_shape_falls_back_to_cudnn(self):
        runtime = _runtime(width=64)
        self.assertTrue(codec_fp16.install(runtime, triton=True))
        self.assertIs(type(runtime.codec.decode_latent), codec_fp16.Decoder)


if __name__ == "__main__":
    unittest.main()
