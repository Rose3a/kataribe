"""蒸留 decoder の TensorRT 用書き出し（2 次元・Snake も FP16）の確認。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

BOX = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BOX / "irodori-tts" / "wrapper"))

import codec_decoder  # noqa: E402

CUDA = torch.cuda.is_available()


def small_decoder(seed: int = 3):
    _, _, _, DistilledDecoder, _ = codec_decoder._make_classes()
    torch.manual_seed(seed)
    dec = DistilledDecoder(width=64, sample_rate=48000).eval()
    with torch.no_grad():
        for name, p in dec.named_parameters():
            if name.endswith("alpha"):
                p.copy_(torch.rand_like(p) * 2 + 0.05)
    return dec


class Conv2dLayoutTests(unittest.TestCase):
    def test_2d_matches_1d_in_fp32(self):
        dec = small_decoder()
        dec2 = codec_decoder._to_conv2d(small_decoder())
        latent = torch.randn(1, 32, 23)
        with torch.inference_mode():
            a = dec(latent)
            b = dec2(latent[:, :, None, :]).squeeze(2)
        self.assertEqual(tuple(a.shape), tuple(b.shape))
        self.assertEqual(tuple(a.shape), (1, 1, 23 * 1920))
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

    def test_layout_follows_inverse_alpha(self):
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            ok = Path(tmp) / "ok.safetensors"
            big = Path(tmp) / "big.safetensors"
            neg = Path(tmp) / "neg.safetensors"
            save_file({"blocks.0.0.alpha": torch.tensor([[[0.5], [3e-5]]])}, str(ok))      # 1/α ≈ 3.3e4
            save_file({"blocks.0.0.alpha": torch.tensor([[[0.5], [1e-5]]])}, str(big))     # 1/α ≈ 1e5
            save_file({"blocks.0.0.alpha": torch.tensor([[[0.5], [-1e-5]]])}, str(neg))    # 負でも大きさで見る
            self.assertEqual(codec_decoder.export_layout(ok), codec_decoder.LAYOUT_2D_FP16)
            self.assertEqual(codec_decoder.export_layout(big), codec_decoder.LAYOUT_1D_FP32_SNAKE)
            self.assertEqual(codec_decoder.export_layout(neg), codec_decoder.LAYOUT_1D_FP32_SNAKE)


@unittest.skipUnless(CUDA, "CUDA is not available")
class RealDecoderExportTests(unittest.TestCase):
    def setUp(self):
        try:
            self.weights = codec_decoder.distilled_decoder_weights("w768-48k")
        except Exception as exc:  # noqa: BLE001 - weights not downloaded
            self.skipTest(f"w768-48k weights unavailable: {exc}")

    def test_w768_uses_2d_and_stays_close_to_fp32(self):
        self.assertEqual(codec_decoder.export_layout(self.weights), codec_decoder.LAYOUT_2D_FP16)
        mod, _ = codec_decoder.build_fp16_export_module(self.weights)
        ref, _ = codec_decoder.load_btd_reference(self.weights, device="cuda", dtype=torch.float32)
        latent = torch.randn(1, 40, 32, device="cuda", generator=torch.Generator("cuda").manual_seed(5))
        with torch.inference_mode():
            a = ref(latent).float()
            b = mod(latent.half()).float()
        self.assertEqual(tuple(a.shape), tuple(b.shape))
        snr = 10 * torch.log10(a.square().sum() / (a - b).square().sum().clamp_min(1e-30))
        self.assertGreater(float(snr), 40.0)


if __name__ == "__main__":
    unittest.main()
