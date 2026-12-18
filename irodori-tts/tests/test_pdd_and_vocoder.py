"""Unit tests for DeNA PDD 2/4-step support and selectable 48 kHz distilled vocoders."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BOX = Path(__file__).resolve().parents[2]
for p in (BOX / "irodori-tts" / "wrapper", BOX / "runtime" / "irodori-v5"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codec_decoder  # noqa: E402
import editor_engine  # noqa: E402
import model_storage  # noqa: E402
import voicevox_engine  # noqa: E402
from irodori_tts_v5 import pdd as v5_pdd  # noqa: E402


def _write_fake_safetensors(path: Path, config: dict, out_proj_rows: int = 32) -> None:
    header = {
        "__metadata__": {"config_json": json.dumps(config)},
        "out_proj.weight": {"dtype": "BF16", "shape": [out_proj_rows, 1280], "data_offsets": [0, 0]},
    }
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


class PddHelperTests(unittest.TestCase):
    def test_pdd_steps_detection_and_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            p2 = Path(tmp) / "pdd2.safetensors"
            p4 = Path(tmp) / "pdd4.safetensors"
            p_base = Path(tmp) / "base.safetensors"
            cfg = {"latent_dim": 32, "prefix_dim": 32}
            _write_fake_safetensors(p2, cfg, out_proj_rows=64)
            _write_fake_safetensors(p4, cfg, out_proj_rows=128)
            _write_fake_safetensors(p_base, cfg, out_proj_rows=32)

            self.assertEqual(v5_pdd.pdd_steps_from_file(p2), 2)
            self.assertEqual(v5_pdd.pdd_steps_from_file(p4), 4)
            self.assertIsNone(v5_pdd.pdd_steps_from_file(p_base))

            self.assertEqual(voicevox_engine._resolve_flow_parameterization(p2), ("pdd_2step", "metadata"))
            self.assertEqual(voicevox_engine._resolve_flow_parameterization(p4), ("pdd_4step", "metadata"))
            self.assertEqual(voicevox_engine._resolve_flow_parameterization(p_base), ("rf_velocity", "default"))

        t2 = v5_pdd.pdd_schedule(2)
        t3 = v5_pdd.pdd_schedule(3)
        t4 = v5_pdd.pdd_schedule(4)
        t6 = v5_pdd.pdd_schedule(6)
        self.assertEqual(len(t2), 3)
        self.assertEqual(len(t3), 4)
        self.assertEqual(len(t4), 5)
        self.assertEqual(len(t6), 7)
        for grid in (t2, t3, t4, t6):
            self.assertAlmostEqual(float(grid[0]), 1.0, places=5)
            self.assertAlmostEqual(float(grid[-1]), 0.0, places=5)

    def test_sample_pdd_supports_arbitrary_step_counts(self):
        import torch

        class FakeCfg:
            latent_dim = 4

        class FakeModel:
            cfg = FakeCfg()
            pdd_steps = 4
            device = torch.device("cpu")
            dtype = torch.float32

            def __init__(self):
                self.seen_t = []

            def project_context(self, conditions):
                return None

            def velocity(self, x, t, conditions, mask, context_kv=None):
                self.seen_t.append(float(t[0]))
                bsz, seq_len, _ = x.shape
                heads = torch.arange(1, 5, dtype=torch.float32).view(1, 1, 4, 1)
                return heads.expand(bsz, seq_len, 4, 4).reshape(bsz, seq_len, 16)

        for req_steps in (1, 2, 3, 4, 6, 8):
            m = FakeModel()
            mask = torch.ones((1, 5), dtype=torch.bool)
            out = v5_pdd.sample_pdd(m, None, mask, steps=req_steps, seed=1)
            self.assertEqual(tuple(out.shape), (1, 5, 4))
            self.assertEqual(len(m.seen_t), req_steps)
            self.assertTrue(bool(torch.isfinite(out).all()))

    def test_sampling_settings_locks_pdd_steps_and_disables_cfg(self):
        s2 = voicevox_engine._sampling_settings("pdd_2step", 2, {"irodori_steps": 16}, is_v5=True)
        self.assertEqual(s2["num_steps"], 2)
        self.assertEqual(s2["cfg_scale_text"], 0.0)
        self.assertEqual(s2["cfg_scale_speaker"], 0.0)
        self.assertEqual(s2["t_schedule_mode"], "cosine")

        s4 = voicevox_engine._sampling_settings("pdd_4step", 4, {"irodori_steps": 16}, is_v5=True)
        self.assertEqual(s4["num_steps"], 4)


class VocoderAndEditorDefaultsTests(unittest.TestCase):
    def test_defaults_use_pdd2_and_full_codec(self):
        self.assertEqual(
            editor_engine.EditorAdapter.DEFAULT_SETTINGS["model"],
            "dena-ai/Irodori-TTS-v5-Small-PDD-2step",
        )
        self.assertEqual(
            editor_engine.EditorAdapter.DEFAULT_SETTINGS["codec_decoder"],
            "full",
        )
        self.assertEqual(codec_decoder.DEFAULT_CODEC_DECODER, "full")
        self.assertEqual(codec_decoder.normalize_codec_decoder("orig"), "full")
        self.assertEqual(codec_decoder.normalize_codec_decoder("full"), "full")
        self.assertEqual(codec_decoder.normalize_codec_decoder("w768-48k"), "w768-48k")
        self.assertEqual(codec_decoder.normalize_codec_decoder("w384-48k"), "w384-48k")
        with self.assertRaises(ValueError):
            codec_decoder.normalize_codec_decoder("invalid-24k")

    def test_model_storage_knows_pdd_and_distilled_decoder_repos(self):
        self.assertIn("dena-ai/Irodori-TTS-v5-Small-PDD-2step", model_storage.KNOWN_REPOS)
        self.assertIn("dena-ai/Irodori-TTS-v5-Small-PDD-4step", model_storage.KNOWN_REPOS)
        self.assertIn("Aratako/Irodori-TTS-v5-Small", model_storage.KNOWN_REPOS)
        self.assertIn(codec_decoder.DISTILLED_DECODER_REPO, model_storage.KNOWN_REPOS)

    def test_editor_model_info_and_vocoder_change_reloads_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "editor-settings.json"
            adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
            adapter.operation_lock = editor_engine.threading.RLock()
            adapter.state_lock = editor_engine.threading.RLock()
            adapter.progress_lock = editor_engine.threading.Lock()
            adapter._prewarm_lock = editor_engine.threading.Lock()
            adapter._prewarm_scheduled = False
            adapter._model_info_cache = {}
            adapter.logs = editor_engine.deque(maxlen=20)
            adapter._phase_marks = []
            adapter.progress = dict(active=False, percent=0, stage="idle")
            adapter.delegate = object()
            adapter._active_checkpoint = None
            adapter._active_plan = None
            adapter.config_path = cfg_path
            adapter.settings = dict(editor_engine.EditorAdapter.DEFAULT_SETTINGS)

            closed = []
            prewarmed = []
            adapter._close_locked = lambda: closed.append(True)
            adapter.schedule_prewarm = lambda: prewarmed.append(True)
            adapter.refresh = lambda: None
            adapter.available_backends = lambda: {"cpu": True, "cuda": True, "trt": True, "radeon": False}
            adapter.models = lambda: []
            adapter.timeline_reader = type("T", (), {"status": lambda self: {"available": False, "loaded": False}})()

            with patch.object(adapter, "_hf_checkpoint_from_cache", return_value=None), \
                    patch.object(adapter, "_read_hf_config", return_value={}):
                info2 = adapter.model_info("dena-ai/Irodori-TTS-v5-Small-PDD-2step", refresh=True)
                info4 = adapter.model_info("dena-ai/Irodori-TTS-v5-Small-PDD-4step", refresh=True)
            self.assertTrue(info2["pdd"])
            self.assertEqual(info2["pddSteps"], 2)
            self.assertEqual(info2["defaultSteps"], 2)
            self.assertEqual(info2["license"], "MIT")
            self.assertTrue(info4["pdd"])
            self.assertEqual(info4["pddSteps"], 4)
            self.assertEqual(info4["defaultSteps"], 4)

            with patch.object(adapter, "status", return_value={"ok": True}):
                adapter.configure({"codec_decoder": "w768-48k"})
            self.assertEqual(adapter.settings["codec_decoder"], "w768-48k")
            self.assertEqual(len(closed), 1)
            self.assertEqual(len(prewarmed), 1)

            with self.assertRaises(ValueError):
                adapter.configure({"codec_decoder": "bogus"})

    def test_timing_grouping_and_history_endpoint_shape(self):
        groups = editor_engine.EditorAdapter._group_phase_ms(
            [
                ("tokenize_text", 5.0),
                ("prepare_reference", 2.0),
                ("predict_duration", 15.0),
                ("sample_rf", 80.0),
                ("decode_latent", 70.0),
            ],
            total_ms=190.0,
        )
        by_key = {g["key"]: g for g in groups}
        self.assertEqual([g["key"] for g in groups], ["preprocess", "duration", "generate", "decode"])
        # preprocess gets 5 + 2 + 18ms overhead = 25ms
        self.assertAlmostEqual(by_key["preprocess"]["ms"], 25.0, places=1)
        self.assertAlmostEqual(by_key["duration"]["ms"], 15.0, places=1)
        self.assertAlmostEqual(by_key["generate"]["ms"], 80.0, places=1)
        self.assertAlmostEqual(by_key["decode"]["ms"], 70.0, places=1)
        # _vram_snapshot() must work without NameError even when torch is or isn't loaded.
        snap = editor_engine.EditorAdapter._vram_snapshot()
        self.assertTrue(snap is None or "allocMb" in snap)

        # v5 defaults english_reading to off, v4 keeps katakana; READING_DICTIONARY.convert accepts those kwargs.
        opts_v5, _ = voicevox_engine._reading_options({}, is_v5=True)
        opts_v4, _ = voicevox_engine._reading_options({}, is_v5=False)
        self.assertEqual(opts_v5["english"], "off")
        self.assertEqual(opts_v4["english"], "katakana")
        converted = voicevox_engine.READING_DICTIONARY.convert("Hello World", **opts_v5, preserve_tags=True)
        self.assertEqual(converted, "Hello World")

    def test_timing_record_tells_which_steps_replayed_a_cuda_graph(self):
        import threading
        from types import SimpleNamespace

        def wrapper(replays=0, captures=0, eager=0):
            return SimpleNamespace(replays=replays, captures=captures, eager=eager)

        text, dp, kv = wrapper(3, 1), wrapper(2, 1), wrapper(eager=4)
        backend = SimpleNamespace(graphs={"text_encoder": text, "duration_predictor": dp, "context_kv": kv})
        adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
        adapter.delegate = SimpleNamespace(tts=SimpleNamespace(backend=backend))
        adapter.settings = {"low_vram": False}
        adapter.state_lock = threading.Lock()

        before = adapter._cuda_graph_counters()
        text.replays += 1                         # 撮影済み: リプレイだけ
        dp.replays += 1; dp.captures += 1         # 新しい形: 撮影して流した
        kv.eager += 1                             # 撮れない: 普通に実行
        report = adapter._cuda_graph_report(before)
        self.assertTrue(report["enabled"])
        parts = {p["name"]: p for p in report["parts"]}
        self.assertEqual((parts["text_encoder"]["replays"], parts["text_encoder"]["captures"]), (1, 0))
        self.assertEqual(parts["text_encoder"]["label"], "テキスト")
        self.assertEqual((parts["duration_predictor"]["replays"], parts["duration_predictor"]["captures"]), (0, 1))
        self.assertEqual((parts["context_kv"]["replays"], parts["context_kv"]["eager"]), (0, 1))

        # 呼ばれなかった処理は載せない
        before = adapter._cuda_graph_counters()
        text.replays += 1
        self.assertEqual([p["name"] for p in adapter._cuda_graph_report(before)["parts"]], ["text_encoder"])

        # 省VRAM でグラフを撮らない / CUDA（PyTorch）版のように graphs を持たない / 未読み込み
        backend.graphs = {}
        adapter.settings["low_vram"] = True
        off = adapter._cuda_graph_report(adapter._cuda_graph_counters())
        self.assertEqual((off["enabled"], off["reason"]), (False, "省VRAM のため無効"))
        adapter.delegate.tts.backend = SimpleNamespace()
        self.assertFalse(adapter._cuda_graph_report(None)["enabled"])
        adapter.delegate = SimpleNamespace()
        self.assertEqual(adapter._cuda_graph_report(None)["reason"], "エンジン未読み込み")


if __name__ == "__main__":
    unittest.main()
