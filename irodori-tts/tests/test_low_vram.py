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

    def window(self, generation, env):
        import tts_cli
        import vram_trim
        backend = tts_cli.TorchBackend.__new__(tts_cli.TorchBackend)
        backend.generation, backend.busy = generation, None
        backend.stream_decoder = SimpleNamespace(chunk_frames=None)
        backend.runtime = MagicMock()
        clean = {k: v for k, v in os.environ.items() if k not in ("IRODORI_LOW_VRAM", "IRODORI_CODEC_CHUNK_FRAMES")}
        with patch.dict(os.environ, {**clean, **env}, clear=True), patch.multiple(
                vram_trim, IdleRelease=MagicMock(), park_on_demand=MagicMock(return_value=0),
                park_text_backbone=MagicMock(return_value=0), park_caption_backbone=MagicMock(return_value=0),
                park_prefix_encoder=MagicMock(return_value=0), park_caption_backbone_swapped=MagicMock(return_value=0)
                ), patch("torch.cuda.empty_cache"):
            backend._trim_vram()
        return backend.stream_decoder.chunk_frames

    def test_v5_decodes_in_12_second_windows(self):
        self.assertEqual(self.window("v5", {}), 300)

    def test_v4_still_decodes_in_one_piece(self):
        self.assertIsNone(self.window("v4", {}))

    def test_low_vram_keeps_its_shorter_window(self):
        self.assertEqual(self.window("v5", {"IRODORI_LOW_VRAM": "1"}), 150)

    def test_window_can_be_changed_or_turned_off(self):
        self.assertEqual(self.window("v5", {"IRODORI_CODEC_CHUNK_FRAMES": "200"}), 200)
        self.assertIsNone(self.window("v5", {"IRODORI_CODEC_CHUNK_FRAMES": "0"}))


if __name__ == "__main__":
    unittest.main()
