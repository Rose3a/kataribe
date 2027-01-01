"""2027-01 の見直しで直したこと：同名の話者・壊れたファイル・壊れた ZIP・軽い設定・学習の中止・Host の確認。"""
import io
import os
import sys
import tempfile
import threading
import time
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wrapper"))
import torch  # noqa: E402
import editor_engine as ee  # noqa: E402
import speaker_train_job as stj  # noqa: E402
import tachie_store  # noqa: E402
import voicevox_engine as ve  # noqa: E402
from tts_cli import SpeakerCassette, save_speaker_file  # noqa: E402

EMB = torch.ones(16, 768)


class SpeakerFileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        patches = [mock.patch.object(ee, "SPEAKER_DIR", self.dir),
                   mock.patch.object(ee, "resolve_embed_dirs", lambda: [self.dir])]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.adapter = types.SimpleNamespace(
            _mix_tensor=lambda payload: EMB, _model_generation=lambda: "v5", refresh=lambda: None)

    def save(self, name):
        return ee.EditorAdapter.mix_save(self.adapter, {"name": name, "tokens": []})

    def test_mix_save_rejects_a_name_used_in_another_folder(self):
        other = self.dir / "group" / "a"
        other.mkdir(parents=True)
        save_speaker_file(EMB, other / "声.v5.speaker.safetensors")
        with self.assertRaisesRegex(ValueError, "もうあります"):
            self.save("声")
        self.assertEqual(self.save("別の声"), {"name": "別の声"})

    def test_unfinished_file_is_not_listed_and_does_not_block_saving(self):
        folder = self.dir / "途中"
        folder.mkdir()
        (folder / "空.speaker.safetensors").write_bytes(b"")
        (folder / "切れた.speaker.safetensors").write_bytes((9999).to_bytes(8, "little") + b"{}")
        self.assertEqual(SpeakerCassette([self.dir]).speakers, [])
        with mock.patch("safetensors.torch.save_file", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.save("途中")
        self.assertEqual(SpeakerCassette([self.dir]).speakers, [])
        self.save("途中")
        self.assertTrue(SpeakerCassette([self.dir]).has("途中"))

    def test_broken_zip_is_a_readable_error(self):
        target = self.dir / "a.speaker.safetensors"
        save_speaker_file(EMB, target)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("a.psd", b"8BPS\0\1" + b"abc" * 9000)
        data = bytearray(buffer.getvalue())
        at = data.index(b"a.psd") + 5
        data[at:at + 12] = b"\xff" * 12
        upload = self.dir / "upload.zip"
        upload.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "ZIP を開けませんでした"):
            tachie_store.install(target, upload, "a.zip", None)


class LightSettingsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.adapter = a = ee.EditorAdapter.__new__(ee.EditorAdapter)
        a.operation_lock, a.state_lock = threading.RLock(), threading.RLock()
        a.config_path = Path(tmp.name) / "s.json"
        a.settings = dict(a.DEFAULT_SETTINGS)
        a.validate = lambda value: None
        a.status = lambda: dict(a.settings)
        a._cancel_warmup = lambda: None
        a._apply_asr_settings = lambda value: None
        a._apply_keep_vram = lambda value: None
        a._close_locked = lambda: None
        a.refresh = a.schedule_prewarm = lambda: None
        a._delegate = None

    def test_light_setting_is_saved_while_generating_and_not_reverted(self):
        a = self.adapter
        held, release = threading.Event(), threading.Event()

        def generate():
            with a.operation_lock:
                held.set()
                release.wait(10)

        worker = threading.Thread(target=generate)
        worker.start()
        held.wait(10)
        heavy = threading.Thread(target=a.configure, args=({"default_steps": 12},))
        try:
            heavy.start()
            time.sleep(0.1)
            done = threading.Thread(target=a.configure, args=({"audio_cache_mb": 77},))
            done.start()
            done.join(5)
            self.assertFalse(done.is_alive())
            self.assertEqual(a.settings["audio_cache_mb"], 77)
        finally:
            release.set()
            worker.join()
            heavy.join()
        self.assertEqual((a.settings["default_steps"], a.settings["audio_cache_mb"]), (12, 77))


class TrainCancelTests(unittest.TestCase):
    def start(self, job, before_start, popen):
        with tempfile.TemporaryDirectory() as data, mock.patch.object(stj.subprocess, "Popen", popen), \
                mock.patch.object(stj, "STOP_FILE", Path(data) / "stop"):
            return job.start({"name": "zz_review_test", "dataDir": data}, before_start=before_start)

    def test_cancel_while_preparing_never_starts(self):
        job, popen = stj.SpeakerTrainJob(), mock.Mock()
        status = self.start(job, lambda device: job.cancel(), popen)
        popen.assert_not_called()
        self.assertEqual(status["state"], "cancelled")

    def test_failed_preparation_can_be_retried(self):
        job = stj.SpeakerTrainJob()
        with self.assertRaises(RuntimeError):
            self.start(job, mock.Mock(side_effect=RuntimeError("busy")), mock.Mock())
        self.assertEqual(job.status()["state"], "error")


class HostTests(unittest.TestCase):
    def test_get_requires_a_loopback_host(self):
        for cls in (ve.Handler, ee.EditorHandler):
            for host, allowed in (("evil.example", False), ("127.0.0.1:50125", True), ("localhost:50125", True)):
                handler = cls.__new__(cls)
                handler.path, handler.headers = "/version", {"Host": host}
                seen = []
                handler._json = lambda status, value, **kw: seen.append(status)
                handler.do_GET()
                self.assertEqual(seen, [200 if allowed else 403], (cls.__name__, host))


if __name__ == "__main__":
    unittest.main()
