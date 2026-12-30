"""初回セットアップが書く設定・API の仕様の既定値・使えなくなったエンジンの扱いのテスト。モデルは読まない。"""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

BOX = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BOX / "irodori-tts" / "wrapper"))
sys.path.insert(0, str(BOX / "tools"))
try:
    import editor_engine
    import prepare
    import voicevox_engine
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(f"PyTorch 版のエンジンが要る: {exc}")


class SetupSettingsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "editor-settings.json"

    def write(self, backend, triton):
        check = Mock(return_value=triton)
        prepare.write_editor_settings(self.path, backend, triton_check=check)
        return json.loads(self.path.read_text(encoding="utf-8")), check

    def test_new_install_uses_the_same_seed_as_the_screen(self):
        source = (BOX / "voicevox-editor/src/domain/irodori.ts").read_text(encoding="utf-8")
        screen = int(re.search(r"IRODORI_DEFAULT_SEED = (\d+);", source).group(1))
        self.assertEqual(self.write("cuda", False)[0]["seed"], screen)
        self.assertEqual(editor_engine.EditorAdapter.DEFAULT_SETTINGS["seed"], screen)
        self.assertEqual(voicevox_engine.IRODORI_QUERY_FIELDS["irodori_seed"]["default"], screen)

    def test_new_cuda_install_uses_triton_only_when_it_works(self):
        for works, expected in ((True, "triton"), (False, "cuda")):
            self.path.unlink(missing_ok=True)
            self.assertEqual(self.write("cuda", works)[0]["backend"], expected)

    def test_other_installs_do_not_try_triton(self):
        for backend in ("cpu", "radeon"):
            self.path.unlink(missing_ok=True)
            saved, check = self.write(backend, True)
            self.assertEqual(saved["backend"], backend)
            check.assert_not_called()

    def test_existing_settings_are_not_touched(self):
        for backend in ("cuda", "triton", "trt", "cpu"):
            text = json.dumps({"backend": backend, "model": "model.safetensors", "seed": 1001, "default_steps": 16})
            self.path.write_text(text, encoding="utf-8")
            _, check = self.write("cuda", True)
            self.assertEqual(self.path.read_text(encoding="utf-8"), text)
            check.assert_not_called()

    def test_engine_of_another_setup_is_replaced_and_the_rest_is_kept(self):
        self.path.write_text(json.dumps({"backend": "cuda", "seed": 7, "default_steps": 16}), encoding="utf-8")
        self.assertEqual(self.write("radeon", True)[0], {"backend": "radeon", "seed": 7, "default_steps": 16})

    def test_triton_check_never_stops_the_setup(self):
        import subprocess
        failed = subprocess.CompletedProcess([], 3, "", "boom")
        for outcome in (dict(return_value=failed), dict(side_effect=subprocess.TimeoutExpired("x", 1)),
                        dict(side_effect=OSError("x"))):
            with patch.object(prepare.subprocess, "run", **outcome):
                self.assertFalse(prepare.triton_works())


if __name__ == "__main__":
    unittest.main()
