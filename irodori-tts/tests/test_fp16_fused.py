"""FP16・演算をまとめた DiT（velocity_graphs.FusedVelocityGraphs）とデコーダ（codec_fp16.Decoder）が、
素の FP32 の計算と合うか。乱数の重みで動く。RTX 30 系以降の GPU が要る。"""
from __future__ import annotations

import copy
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

BOX = Path(__file__).resolve().parents[2]
for p in (BOX / "irodori-tts" / "tests", BOX / "irodori-tts" / "wrapper", BOX / "runtime" / "irodori-v5"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codec_fp16  # noqa: E402
import gpu_kernels  # noqa: E402
import velocity_graphs  # noqa: E402
from irodori_tts_v5 import rf  # noqa: E402
from irodori_tts_v5.config import ModelConfig  # noqa: E402
from test_v5_velocity_graph import _conditions, _Tiny  # noqa: E402


@unittest.skipUnless(gpu_kernels.supported(), "needs an RTX 30 series or newer GPU")
class FusedDitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = ModelConfig()
        self.reference = _Tiny(self.cfg).cuda().eval()
        with torch.no_grad():
            for name, p in self.reference.named_parameters():
                if "_up." in name:  # 作った直後は 0 なので、adaLN の計算が見えるようにする
                    p.normal_(0, 0.02)
        self.model = copy.deepcopy(self.reference).bfloat16()
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def _checkpoint(self):
        from safetensors.torch import save_file
        path = Path(self.folder.name) / "model.safetensors"
        save_file({k: v.contiguous().cpu() for k, v in self.reference.state_dict().items()}, str(path))
        return path

    def _install(self, checkpoint=None):
        graph = velocity_graphs.install(self.model, log=lambda m: self.fail(m), checkpoint=checkpoint)
        self.addCleanup(graph.clear)
        self.assertIsInstance(graph, velocity_graphs.FusedVelocityGraphs)
        return graph

    def _error(self, graph, rows, frames, text, seed, conditions=None, kv=None):
        c = conditions or _conditions(self.cfg, rows, text, seed)
        kv = kv or [b.attention.project_context(c) for b in self.reference.blocks]
        x = torch.randn(rows, frames, self.cfg.latent_dim, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
        t = torch.full((rows,), 0.625, device="cuda")  # BF16・FP16 でもちょうどの値
        mask = torch.ones(rows, frames, dtype=torch.bool, device="cuda")
        mask[-1, -3:] = False
        a, b = self.reference.velocity(x, t, c, mask, None, kv), graph(x, t, c, mask, None, kv)
        self.assertEqual((a.shape, b.dtype), (b.shape, torch.float32))
        self.assertFalse(b[-1, -3:].any())
        return ((a - b).norm() / a.norm()).item(), c, kv

    @torch.inference_mode()
    def test_matches_fp32_across_shapes_and_long_lines(self):
        graph = self._install(self._checkpoint())
        long = velocity_graphs.MAX_FRAMES + 1
        for rows, frames, text, seed in ((3, 40, 9, 1), (1, 40, 9, 1), (3, 61, 14, 2), (3, 40, 9, 4), (2, long, 40, 5)):
            self.assertLess(self._error(graph, rows, frames, text, seed)[0], 0.01, (rows, frames))
        self.assertEqual((graph.captures, graph.replays, graph.eager), (2 + 0, 4, 1))

    @torch.inference_mode()
    def test_speaker_kv_scale_is_picked_up(self):
        graph = self._install(self._checkpoint())
        _, c, kv = self._error(graph, 1, 40, 9, 1)
        rf.scale_speaker_kv(kv, 3.0)
        self.assertLess(self._error(graph, 1, 40, 9, 1, c, kv)[0], 0.01)

    @torch.inference_mode()
    def test_uses_the_checkpoint_weights_without_extra_copies(self):
        with torch.inference_mode(False):
            rounded = copy.deepcopy(self.model)
        error_from_bf16 = self._error(velocity_graphs.FusedVelocityGraphs(rounded), 1, 40, 9, 1)[0]
        graph = self._install(self._checkpoint())
        self.assertLess(self._error(graph, 1, 40, 9, 1)[0], error_from_bf16)
        a = self.model.blocks[0].attention
        self.assertEqual(a.wk.weight.data_ptr(), graph.qkvg[0][self.cfg.model_dim:].data_ptr())
        self.assertEqual((a.wk.weight.dtype, a.k_norm.weight.dtype, a.wk_text.weight.dtype),
                         (torch.float16, torch.bfloat16, torch.bfloat16))

    def test_falls_back_to_bf16(self):
        with mock.patch.dict(os.environ, {"IRODORI_FP16": "0"}):
            self.assertIs(type(velocity_graphs.install(self.model)), velocity_graphs.VelocityGraphs)
        for target in ("gpu_kernels.build", "velocity_graphs._Weights.__call__"):
            with mock.patch(target, side_effect=RuntimeError("no")):
                self.assertIs(type(velocity_graphs.install(self.model)), velocity_graphs.VelocityGraphs)
        self.assertEqual({p.dtype for p in self.model.parameters()}, {torch.bfloat16})


@unittest.skipUnless(gpu_kernels.supported(), "needs an RTX 30 series or newer GPU")
class Fp16DecoderTests(unittest.TestCase):
    @staticmethod
    def _codec():
        """本物と同じ部品で、チャンネル数だけ小さいデコーダ。"""
        from dacvae.model.dacvae import Decoder
        torch.manual_seed(0)
        decoder = Decoder(16, 64, [12, 10, 8, 2], [8, 5, 4, 2]).cuda().eval()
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

    @torch.inference_mode()
    def test_matches_fp32(self):
        codec = self._codec()
        for shape in ((1, 1, 32), (1, 37, 32), (2, 20, 32)):
            z = torch.randn(shape, device="cuda")
            expected = codec.model.decoder(codec.model.quantizer.out_proj(z.transpose(1, 2)))
            actual = codec_fp16.Decoder(codec.model)(z)
            self.assertEqual((actual.shape, actual.dtype), (expected.shape, torch.float32))
            self.assertLess(((expected - actual).norm() / expected.norm()).item(), 0.01)

    def _runtime(self):
        from irodori_tts_v5.inference_runtime import RuntimeKey
        return types.SimpleNamespace(codec=self._codec(), key=RuntimeKey("x", "cuda", codec_precision="fp32"))

    def test_install_keeps_a_bf16_encoder(self):
        runtime = self._runtime()
        self.assertTrue(codec_fp16.install(runtime))
        self.assertIsInstance(runtime.codec.decode_latent, codec_fp16.Decoder)
        encoder = runtime.codec.model.encoder
        self.assertEqual((encoder.weight.dtype, encoder.weight_g.dtype, runtime.codec.dtype, runtime.key.codec_precision),
                         (torch.bfloat16, torch.bfloat16, torch.bfloat16, "bf16"))
        self.assertEqual(runtime.codec.model.encode.call_args.args[0].dtype, torch.bfloat16)  # JIT の 1 回目を済ませる

    def test_install_falls_back_to_the_bf16_decoder(self):
        runtime = self._runtime()
        with mock.patch("gpu_kernels.build", side_effect=RuntimeError("no")):
            self.assertFalse(codec_fp16.install(runtime))
        self.assertFalse(hasattr(runtime.codec, "decode_latent"))
        self.assertEqual({p.dtype for p in runtime.codec.model.decoder.parameters()}, {torch.bfloat16})

    def _encoder_codec(self):
        """本物と同じ部品で、チャンネル数だけ小さいエンコーダ。"""
        from dacvae.model.dacvae import DACVAE, Encoder
        from irodori_tts_v5.codec import DACVAECodec
        model = self._codec().model
        torch.manual_seed(1)
        model.encoder = Encoder(8, [2, 8, 10, 12], 16).cuda().eval()
        model.quantizer.in_proj = torch.nn.utils.weight_norm(torch.nn.Conv1d(16, 64, 1)).cuda()
        model._pad = types.MethodType(DACVAE._pad, model)
        return DACVAECodec(model=model, sample_rate=48000, latent_dim=32, device=torch.device("cuda"), dtype=torch.float32,
                           deterministic_encode=True, deterministic_decode=True, normalize_db=None)

    def test_install_makes_the_reference_encoder_fp16(self):
        import vram_trim
        from irodori_tts_v5.inference_runtime import RuntimeKey
        wav = torch.randn(1, 1, 48000, generator=torch.Generator().manual_seed(2)) * 0.3
        expected = self._encoder_codec().encode_waveform(wav, 48000)
        for decoder in (True, False):  # TensorRT を使わない CUDA / 使う CUDA
            codec = self._encoder_codec()
            runtime = types.SimpleNamespace(codec=codec, key=RuntimeKey("x", "cuda", codec_precision="fp32"))
            self.assertEqual(codec_fp16.install(runtime, decoder=decoder, encoder=True), decoder)
            parts = (codec.model.encoder, codec.model.quantizer.in_proj)
            self.assertEqual({p.dtype for m in parts for p in m.parameters()}, {torch.float16})
            self.assertEqual((codec.dtype, runtime.key.codec_precision), (torch.bfloat16, "bf16"))
            if not decoder:  # 予備のデコーダは BF16 のまま
                self.assertEqual({p.dtype for p in codec.model.decoder.parameters()}, {torch.bfloat16})
            vram_trim.repack(codec.model)  # 起動時に重みを置き直しても使える
            actual = codec.encode_waveform(wav, 48000)
            self.assertEqual(actual.dtype, torch.float16)
            self.assertLess(((expected - actual).norm() / expected.norm()).item(), 0.01)

    def test_install_leaves_a_swapped_24k_decoder_in_fp32(self):
        """TensorRT 版の 24kHz デコーダは、エンコーダを FP16 にする前に入れ替わっている。"""
        import fast_decoder
        from irodori_tts_v5.inference_runtime import RuntimeKey
        from vendor.lfm_decoder import LFMDecoder
        codec = self._encoder_codec()
        runtime = types.SimpleNamespace(codec=codec, key=RuntimeKey("x", "cuda", codec_precision="fp32"))
        small = fast_decoder.FastDecoder(LFMDecoder(dim=64, output_gain=0.92)).cuda().eval().requires_grad_(False)
        with mock.patch.object(fast_decoder, "load", return_value=small):
            fast_decoder.install_torch(runtime)
        z = torch.randn(1, 6, 32, device="cuda")
        expected = codec.decode_latent(z)
        codec_fp16.install(runtime, decoder=False, encoder=True)
        self.assertIs(codec.model.decoder, small)
        self.assertEqual({p.dtype for p in small.parameters()}, {torch.float32})
        self.assertTrue(torch.equal(codec.decode_latent(z), expected))
        self.assertEqual({p.dtype for p in codec.model.encoder.parameters()}, {torch.float16})

    def test_fp16_encoder_only_for_v5(self):
        self.assertTrue(codec_fp16.encoder_wanted("v5"))
        self.assertFalse(codec_fp16.encoder_wanted("v4"))
        with mock.patch.dict(os.environ, {"IRODORI_FP16": "0"}):
            self.assertFalse(codec_fp16.encoder_wanted("v5"))

    def test_wanted_only_for_the_full_decoder(self):
        for value, expected in (("full", True), ("", True), ("w768-48k", False), ("fast-24k", False)):
            with mock.patch.dict(os.environ, {"IRODORI_CODEC_DECODER": value}):
                self.assertEqual(codec_fp16.wanted(), expected)


if __name__ == "__main__":
    unittest.main()
