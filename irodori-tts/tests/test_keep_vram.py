"""速度優先（keep_vram）の契約テスト。実モデルは読まない。

- 既定はオフ（待機 5 秒で VRAM を返す）。省VRAM が優先
- 変えてもエンジンは読み込み直さず、読み込み済みのエンジンの待ち時間だけが変わる
- 待っている途中で変えても、最後に使ったときから数え直す
"""
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wrapper"))
import editor_engine  # noqa: E402
import vram_trim  # noqa: E402

BACKENDS = {"cpu": True, "cuda": True, "trt": True, "radeon": False}


class IdleDelayTests(unittest.TestCase):
    def test_delay(self):
        self.assertEqual(vram_trim.idle_delay(False, False), 5.0)
        self.assertEqual(vram_trim.idle_delay(False, True), vram_trim.KEEP_VRAM_SECONDS)
        self.assertEqual(vram_trim.idle_delay(True, True), 1.0)
        for value, expected in (("1", vram_trim.KEEP_VRAM_SECONDS), ("0", 5.0)):
            with patch.dict(vram_trim.os.environ, {"IRODORI_KEEP_VRAM": value}):
                self.assertEqual(vram_trim.idle_delay(False), expected)

    def test_set_delay_retimes_a_waiting_release(self):
        released = threading.Event()
        with patch.object(vram_trim.torch.cuda, "synchronize"), \
                patch.object(vram_trim.torch.cuda, "empty_cache", side_effect=released.set):
            release = vram_trim.IdleRelease(threading.Lock(), delay=0.3)
            self.addCleanup(release.close)
            release.touch()
            release.set_delay(60.0)                    # 速度優先にした: もう返さない
            self.assertFalse(released.wait(0.6))
            release.set_delay(0.1)                     # 戻した: 待ち時間は過ぎているのですぐ返す
            self.assertTrue(released.wait(5.0))

    def test_set_delay_without_a_waiting_release_starts_nothing(self):
        release = vram_trim.IdleRelease(threading.Lock(), delay=5.0)
        release.set_delay(0.0)
        self.assertFalse(release.pending)
        release.close()
        release.set_delay(1.0)
        self.assertIsNone(release._idle_timer)


class KeepVramSettingTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(editor_engine.EditorAdapter, "available_backends", return_value=BACKENDS)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.adapter = editor_engine.EditorAdapter()
        self.adapter.config_path = Path(tempfile.mkdtemp()) / "editor-settings.json"
        self.adapter.settings = dict(self.adapter.DEFAULT_SETTINGS, backend="trt",
                                     model="Aratako/Irodori-TTS-v4.1-Small")
        self.adapter.schedule_prewarm = lambda: True

    def test_default_and_validation(self):
        self.assertIs(self.adapter.DEFAULT_SETTINGS["keep_vram"], False)
        with self.assertRaises(ValueError):
            self.adapter.configure({"keep_vram": 1})

    def test_applies_to_the_loaded_engine_without_reloading(self):
        release = vram_trim.IdleRelease(threading.Lock(), delay=5.0)
        self.adapter.delegate = types.SimpleNamespace(
            tts=types.SimpleNamespace(backend=types.SimpleNamespace(idle_release=release)))
        with patch.object(self.adapter, "_close_locked") as close, \
                patch.object(self.adapter, "_cancel_warmup") as cancel:
            status = self.adapter.configure({"keep_vram": True})
            self.assertEqual(release.delay, vram_trim.KEEP_VRAM_SECONDS)
            self.assertIs(status["settings"]["keep_vram"], True)
            self.adapter.configure({"keep_vram": False})
            self.assertEqual(release.delay, 5.0)
            close.assert_not_called()
            cancel.assert_not_called()


if __name__ == "__main__":
    unittest.main()
