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


class UnavailableEngineTests(unittest.TestCase):
    """保存したエンジンが使えなくなっても、ほかの設定は残る。"""

    SAVED = {"backend": "triton", "model": "Aratako/Irodori-TTS-v5-Small", "seed": 7, "default_steps": 16,
             "low_vram": True, "codec_decoder": "fast-24k", "audio_cache_mb": 50}

    def start(self, saved, **available):
        available = {**dict(cpu=True, cuda=False, triton=False, trt=False, radeon=False), **available}
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "editor-settings.json"
        path.write_text(json.dumps(saved), encoding="utf-8")
        with patch.object(editor_engine, "ROOT", Path(folder.name)), \
             patch.object(editor_engine.EditorAdapter, "available_backends", lambda _self: available):
            adapter = editor_engine.EditorAdapter()
            status = adapter.status()["settings"]
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), saved)  # ファイルは書き換えない
        self.assertEqual(status, adapter.settings)
        return adapter.settings

    def assert_kept(self, settings, saved, **changed):
        self.assertEqual({key: settings[key] for key in saved}, {**saved, **changed})

    def test_available_engine_is_kept(self):
        self.assert_kept(self.start(self.SAVED, cuda=True, triton=True), self.SAVED)

    def test_missing_triton_falls_back_to_cuda(self):
        self.assert_kept(self.start(self.SAVED, cuda=True), self.SAVED, backend="cuda")

    def test_missing_tensorrt_falls_back_to_cuda(self):
        saved = {**self.SAVED, "backend": "trt", "codec_backend": "trt"}
        self.assert_kept(self.start(saved, cuda=True), saved, backend="cuda", codec_backend="auto")

    def test_missing_gpu_falls_back_to_cpu(self):
        self.assert_kept(self.start(self.SAVED), self.SAVED, backend="cpu")

    def test_engine_lost_while_running_falls_back_to_cuda(self):
        adapter = editor_engine.EditorAdapter()
        adapter.settings = dict(adapter.DEFAULT_SETTINGS, backend="triton", seed=7)
        adapter.available_backends = lambda: dict(cpu=True, cuda=True, triton=False, trt=False, radeon=False)
        settings = adapter.status()["settings"]
        self.assertEqual((settings["backend"], settings["seed"]), ("cuda", 7))


class OpenApiDefaultTests(unittest.TestCase):
    """仕様（/openapi.json）に書いた既定値が、省略したときの実際の値と同じか。"""

    def setUp(self):
        document = voicevox_engine._openapi_document()
        self.fields = document["components"]["schemas"]["AudioQuery"]["properties"]

    def documented(self, name, generation):
        schema = self.fields[name]
        if "x-irodori-default-by-model" in schema:
            self.assertNotIn("default", schema)  # 1 つの値に決まらないものに default を書かない
            return schema["x-irodori-default-by-model"][generation]
        return schema["default"]

    def test_defaults_match_what_omitted_fields_do(self):
        for generation in ("v4", "v5"):
            is_v5 = generation == "v5"
            sampling = voicevox_engine._sampling_settings("rf_velocity", 8, {}, is_v5=is_v5)
            options, token_split = voicevox_engine._reading_options({}, is_v5=is_v5)
            actual = {
                "irodori_cfg_text": sampling["cfg_scale_text"],
                "irodori_cfg_caption": sampling["cfg_scale_caption"],
                "irodori_cfg_speaker": sampling["cfg_scale_speaker"],
                "irodori_cfg_voice": sampling["cfg_scale_voice"],
                "irodori_cfg_style": sampling["cfg_scale_style"],
                "irodori_cfg_tag": sampling["cfg_scale_tag"],
                "irodori_cfg_range": (1.0 - sampling["cfg_min_t"]) / 0.5,
                "irodori_schedule": sampling["t_schedule_mode"],
                "irodori_english_reading": options["english"],
                "irodori_english_spacing": options["spacing"],
                "irodori_kana_style": options["kana_style"],
                "irodori_token_split": "on" if token_split else "off",
            }
            for name, value in actual.items():
                with self.subTest(model=generation, field=name):
                    self.assertEqual(self.documented(name, generation), value)

    def test_editor_engine_fills_the_same_defaults(self):
        for generation in ("v4", "v5"):
            adapter = editor_engine.EditorAdapter()
            adapter.settings = dict(adapter.DEFAULT_SETTINGS)
            adapter.model_info = lambda *args, **kwargs: {}
            adapter.id_to_name = {1: ""}
            adapter.delegate = Mock(model_generation=generation, name_to_id={"話者なし": 1})
            query = {}
            adapter._prepare_line(query, 1)
            for name in ("irodori_seed", "irodori_cfg_text", "irodori_cfg_caption", "irodori_cfg_speaker",
                         "irodori_cfg_range", "irodori_schedule"):
                with self.subTest(model=generation, field=name):
                    self.assertEqual(query[name], self.documented(name, generation))


if __name__ == "__main__":
    unittest.main()
