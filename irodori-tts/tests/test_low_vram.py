"""省VRAM（設定 low_vram）の契約テスト。実モデルは読まない。

- 既定はオフ（速さ優先）、真偽値以外は弾く
- TensorRT・CUDA で切り替えたときだけエンジンを読み込み直す（CUDA Graph の有無などは作るときに決まる）
（TrtBackend 側の中身は GPU が要るので、work/blockwise_quant/vram_probe.py で実機確認）
"""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wrapper"))
import editor_engine  # noqa: E402

BACKENDS = {"cpu": True, "cuda": True, "trt": True, "radeon": False}


class LowVramSettingTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(editor_engine.EditorAdapter, "available_backends", return_value=BACKENDS)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.adapter = editor_engine.EditorAdapter()
        self.adapter.config_path = Path(tempfile.mkdtemp()) / "editor-settings.json"
        self.adapter.settings = dict(self.adapter.DEFAULT_SETTINGS, backend="trt",
                                     model="Aratako/Irodori-TTS-v4.1-Small")
        self.adapter.schedule_prewarm = lambda: True

    def test_default_is_off(self):
        self.assertIs(self.adapter.DEFAULT_SETTINGS["low_vram"], False)

    def test_non_bool_is_rejected(self):
        for bad in ("true", 1, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.adapter.configure({"low_vram": bad})

    def test_toggling_on_tensorrt_reloads_the_engine(self):
        with patch.object(self.adapter, "_close_locked") as close:
            self.adapter.configure({"low_vram": True})
            close.assert_called_once()
            self.assertIs(self.adapter.settings["low_vram"], True)
            self.adapter.configure({"seed": 5})  # 変えていなければ読み込み直さない
            close.assert_called_once()

    def test_toggling_on_cuda_reloads_the_engine(self):
        self.adapter.settings["backend"] = "cuda"
        with patch.object(self.adapter, "_close_locked") as close:
            self.adapter.configure({"low_vram": True})
            close.assert_called_once()

    def test_toggling_on_cpu_does_not_reload(self):
        self.adapter.settings["backend"] = "cpu"
        with patch.object(self.adapter, "_close_locked") as close:
            self.adapter.configure({"low_vram": True})
            close.assert_not_called()


class DecodeWindowTests(unittest.TestCase):
    """TensorRT を使わない CUDA で、デコードを区切る長さ（長い行で VRAM が増えないように）。"""

    def window(self, generation, env, full=True):
        import codec_fp16
        import tts_cli
        import vram_trim
        backend = tts_cli.TorchBackend.__new__(tts_cli.TorchBackend)
        backend.generation, backend.busy = generation, None
        decoder = codec_fp16.Decoder.__new__(codec_fp16.Decoder) if full else (lambda latent: latent)
        backend.stream_decoder = SimpleNamespace(chunk_frames=None, inner=decoder)
        backend.runtime = MagicMock()
        clean = {k: v for k, v in os.environ.items() if k not in ("IRODORI_LOW_VRAM", "IRODORI_CODEC_CHUNK_FRAMES")}
        with patch.dict(os.environ, {**clean, **env}, clear=True), patch.multiple(
                vram_trim, IdleRelease=MagicMock(), park_on_demand=MagicMock(return_value=0),
                park_text_backbone=MagicMock(return_value=0), park_caption_backbone=MagicMock(return_value=0),
                park_prefix_encoder=MagicMock(return_value=0), park_caption_backbone_swapped=MagicMock(return_value=0)
                ), patch("torch.cuda.empty_cache"):
            backend._trim_vram()
        return backend.stream_decoder.chunk_frames

    def test_v5_decodes_in_windows(self):
        self.assertEqual(self.window("v5", {}), 240)
        self.assertEqual(self.window("v5", {}, full=False), 300)  # 蒸留版・24kHz

    def test_v4_still_decodes_in_one_piece(self):
        self.assertIsNone(self.window("v4", {}))

    def test_low_vram_keeps_its_shorter_window(self):
        self.assertEqual(self.window("v5", {"IRODORI_LOW_VRAM": "1"}), 150)

    def test_window_can_be_changed_or_turned_off(self):
        self.assertEqual(self.window("v5", {"IRODORI_CODEC_CHUNK_FRAMES": "200"}), 200)
        self.assertIsNone(self.window("v5", {"IRODORI_CODEC_CHUNK_FRAMES": "0"}))


class ResidentTensorRTMemoryTests(unittest.TestCase):
    """TensorRT 版の v5 が合成中に持つ VRAM を増やさないための部品（GPU は使わない）。"""

    def test_scratch_arena_is_shared_grows_and_drops(self):
        import torch
        import vram_trim
        made, empty = [], torch.empty
        with patch.object(vram_trim.torch, "empty",
                          side_effect=lambda n, device, dtype: made.append(n) or empty(n, dtype=dtype)):
            arena = vram_trim.ScratchArena()
            first = arena.take(100)
            self.assertIs(arena.take(60), first)
            self.assertEqual(arena.take(150).numel(), 150)
            arena.drop()
            self.assertIsNone(arena.buffer)
        self.assertEqual(made, [100, 150])

    def test_host_token_embedding_keeps_the_result(self):
        import torch
        import vram_trim

        embedding = torch.nn.Embedding(50, 4)
        model = SimpleNamespace(pretrained_text_backbone=SimpleNamespace(
            backbone=SimpleNamespace(get_input_embeddings=lambda: embedding)))
        model._encode_text_bucketed = lambda ids, mask: embedding(ids) * mask[..., None]
        self.assertEqual(vram_trim.host_token_embedding(model), 0)  # GPU に無ければ何もしない
        if not torch.cuda.is_available():
            self.skipTest("CUDA がない")
        embedding.cuda()
        ids, mask = torch.tensor([[3, 49, 0]]).cuda(), torch.tensor([[1, 1, 0]]).cuda()
        with torch.inference_mode():
            expected = model._encode_text_bucketed(ids, mask)
            self.assertEqual(vram_trim.host_token_embedding(model), 50 * 4 * 4)
            self.assertTrue(torch.equal(model._encode_text_bucketed(ids, mask), expected))
        self.assertEqual(embedding.weight.device.type, "cuda")  # model.device はこの重みで決まる

    def test_codec_window_fits_the_dit_scratch(self):
        import trt_codec
        import vram_trim

        def engine(cls, megabytes):
            made = cls.__new__(cls)
            made.context = MagicMock()
            made.context.update_device_memory_size_for_shapes.return_value = megabytes << 20
            return made

        class Vocoder(trt_codec.CodecEngine):
            pass

        self.assertEqual(vram_trim.codec_window(engine(trt_codec.CodecEngine, 450)), 160)
        self.assertEqual(vram_trim.codec_window(engine(trt_codec.CodecEngine, 200)), 300)
        self.assertEqual(vram_trim.codec_window(engine(Vocoder, 450)), 300)

    def test_idle_release_drops_the_arena_first(self):
        import threading
        import torch
        import vram_trim
        order = []
        with patch.object(torch.cuda, "synchronize"), \
                patch.object(torch.cuda, "empty_cache", side_effect=lambda: order.append("empty")):
            release = vram_trim.IdleRelease(threading.Lock(), on_release=lambda: order.append("drop"))
            release.last = 0.0
            release._fire()
        self.assertEqual(order, ["drop", "empty"])

    def test_trim_releases_once_but_not_when_every_line_needs_it(self):
        import threading
        import torch
        import vram_trim
        excess = [0]
        with patch.object(torch.cuda, "memory_allocated", return_value=0), \
                patch.object(torch.cuda, "memory_reserved", side_effect=lambda: excess[0]), \
                patch.object(torch.cuda, "empty_cache") as empty:
            release = vram_trim.IdleRelease(threading.Lock())
            results = []
            for size in (100, 500, 100, 500, 500, 500, 100, 500):
                excess[0] = size << 20
                results.append(release.trim())
            self.assertEqual(results, [False, True, False, True, False, False, False, True])
            self.assertEqual(empty.call_count, 3)
            release.set_delay(vram_trim.KEEP_VRAM_SECONDS)
            release._trimmed = False
            self.assertFalse(release.trim())

    def test_adaln_table_is_remembered_per_schedule(self):
        import torch
        import trt_v5
        pre = trt_v5.V5AdalnPrecompute.__new__(trt_v5.V5AdalnPrecompute)
        pre.device, pre.dtype, pre.check, pre.state = torch.device("cpu"), torch.float32, False, None
        pre._tables = trt_v5.OrderedDict()
        pre.table = MagicMock(side_effect=lambda t, loaded=None: t.clone())
        for steps in (16, 16, 8, 16):
            pre.begin(steps, mode="sway")
            self.assertEqual(pre.state["count"], steps)
        self.assertEqual(pre.table.call_count, 2)
        pre.begin(16, mode="linear")
        self.assertEqual(pre.table.call_count, 3)

    def test_streaming_decoder_drops_dit_inputs_before_decoding(self):
        import torch
        from stream_decode import StreamingDecode
        order = []
        decode = StreamingDecode(lambda x: order.append("decode") or torch.zeros(1, 1, x.shape[1] * 2), 2, 48000)
        decode.before = lambda: order.append("drop")
        decode(torch.zeros(1, 30, 32))
        self.assertEqual(order, ["drop", "decode"])


if __name__ == "__main__":
    unittest.main()


class ResidentCudaMemoryTests(unittest.TestCase):
    """TensorRT を使わない CUDA 版の v5 が持つ VRAM を増やさないための部品。"""

    def setUp(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA がない")

    def test_repack_storages_keeps_views_and_values(self):
        import torch
        import vram_trim
        joined = torch.arange(3 << 20, device="cuda", dtype=torch.float32)
        module = torch.nn.Module()
        module.a = torch.nn.Parameter(joined[: 1 << 20], requires_grad=False)
        module.b = torch.nn.Parameter(joined[1 << 20:].view(2, -1), requires_grad=False)
        module.register_buffer("c", torch.ones(5, device="cuda"))
        expected = [t.cpu().clone() for t in (module.a, module.b, module.c)]
        self.assertEqual(len(vram_trim._cuda_storages(module, [joined, None])), 2)
        vram_trim.repack_storages(module)
        for tensor, value in zip((module.a, module.b, module.c), expected):
            self.assertTrue(torch.equal(tensor.cpu(), value))
        joined[0] = 7  # 同じ場所を指したまま
        self.assertEqual(float(module.a[0]), 7.0)

    def test_reserved_block_is_reused(self):
        import torch
        import vram_trim
        torch.cuda.empty_cache()
        vram_trim.reserve_block(64 << 20)
        reserved = torch.cuda.memory_reserved()
        parts = [torch.empty(size << 20, device="cuda", dtype=torch.uint8) for size in (20, 13, 17)]
        self.assertEqual(torch.cuda.memory_reserved(), reserved)
        del parts
        vram_trim.reserve_block(64 << 20)
        self.assertEqual(torch.cuda.memory_reserved(), reserved)

    def test_in_place_snake_matches(self):
        import torch
        import codec_fp16
        import gpu_kernels
        if not gpu_kernels.supported():
            self.skipTest("カーネルを作れない")
        decoder = codec_fp16.Decoder.__new__(codec_fp16.Decoder)
        decoder.snake, = gpu_kernels.build(codec_fp16._KERNELS, "snake")
        x = torch.randn(1, 96, 1, 5000, device="cuda").half().contiguous(memory_format=torch.channels_last)
        alpha, skip = torch.rand(96, device="cuda").half() + 0.5, torch.randn_like(x)
        for options in ({"alpha": alpha}, {"bias": alpha, "skip": skip}):
            kept = decoder._mix(x, keep=True, **options)
            work = x.clone(memory_format=torch.preserve_format)
            self.assertIs(decoder._mix(work, **options), work)
            self.assertTrue(torch.equal(work, kept))
