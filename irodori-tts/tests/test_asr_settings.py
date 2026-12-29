"""口パク用 ASR の設定（asr_threads・asr_idle_minutes）の契約テスト。実モデルは読まない。

- 既定はスレッド自動（0）・10 分使わなければ手放す
- 範囲外・整数でない値は弾く
- 変えても合成のエンジンは読み込み直さず、ASR にだけ反映する
"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wrapper"))
import editor_engine  # noqa: E402

BACKENDS = {"cpu": True, "cuda": True, "trt": True, "radeon": False}


class AsrSettingTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(editor_engine.EditorAdapter, "available_backends", return_value=BACKENDS)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.adapter = editor_engine.EditorAdapter()
        self.adapter.config_path = Path(tempfile.mkdtemp()) / "editor-settings.json"
        self.adapter.settings = dict(self.adapter.DEFAULT_SETTINGS, backend="trt",
                                     model="Aratako/Irodori-TTS-v4.1-Small")
        self.adapter.schedule_prewarm = lambda: True

    def test_defaults(self):
        self.assertEqual(self.adapter.DEFAULT_SETTINGS["asr_threads"], 0)
        self.assertEqual(self.adapter.DEFAULT_SETTINGS["asr_idle_minutes"], 10)

    def test_bad_values_are_rejected(self):
        for key, bad in (("asr_threads", -1), ("asr_threads", 65), ("asr_threads", 2.5), ("asr_threads", True),
                         ("asr_idle_minutes", -1), ("asr_idle_minutes", 1441), ("asr_idle_minutes", "10")):
            with self.assertRaises(ValueError, msg=f"{key}={bad!r}"):
                self.adapter.configure({key: bad})

    def test_applied_to_the_asr_without_reloading_the_engine(self):
        reader = self.adapter.timeline_reader
        reader._model = {"fake": True}
        threads = reader.threads + 1  # 自動の値は PC のコア数で変わるので、必ず違う値にする
        with patch.object(self.adapter, "_close_locked") as close, \
                patch.object(self.adapter, "_cancel_warmup") as cancel:
            status = self.adapter.configure({"asr_threads": threads, "asr_idle_minutes": 0})
            close.assert_not_called()
            cancel.assert_not_called()
        self.assertEqual(reader.threads, threads)
        self.assertEqual(reader.idle_seconds, 0)
        self.assertIsNone(reader._model)  # スレッド数は読み込むときに決まるので、次に使うとき読み直す
        self.assertEqual(status["asr"]["threads"], threads)
        self.assertEqual(status["settings"]["asr_idle_minutes"], 0)

    def test_zero_threads_is_automatic(self):
        self.adapter.configure({"asr_threads": 0})
        self.assertEqual(self.adapter.timeline_reader.threads, self.adapter.timeline_reader.auto_threads())


if __name__ == "__main__":
    unittest.main()
