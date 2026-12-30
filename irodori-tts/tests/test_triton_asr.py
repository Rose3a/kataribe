"""Haas-ja-v1.5 の win-triton 経路（triton_asr.py）の精度・再コンパイル防止・フォールバック検証。"""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

BOX = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BOX / "irodori-tts" / "wrapper"))

import asr_timeline  # noqa: E402
import triton_asr  # noqa: E402

MODEL_DIR = asr_timeline.MODEL_DIR / asr_timeline.MODEL_NAME
WAV_DIR = BOX.parent / "kana_asr_bundle" / "wav2"


class FallbackAndConfigTests(unittest.TestCase):
    def test_env_disables_triton_asr(self):
        with mock.patch.dict(os.environ, {"IRODORI_TRITON_ASR": "0"}):
            self.assertFalse(triton_asr.supported())
        with mock.patch.dict(os.environ, {"IRODORI_TRITON": "0"}):
            # triton_v5.supported() caches its result when True, so check fresh behavior via patch
            with mock.patch.object(triton_asr.triton_v5, "supported", return_value=False):
                self.assertFalse(triton_asr.supported())

    def test_use_triton_false_uses_cpu(self):
        timeline = asr_timeline.AsrTimeline(folder=Path(tempfile.gettempdir()), use_triton=False)
        with mock.patch.object(timeline, "_try_ensure_triton_locked") as try_tri, \
                mock.patch.object(timeline, "_ensure_cpu_locked", return_value={"fake": True}) as ensure_cpu, \
                mock.patch.object(asr_timeline, "model_ready", return_value=True):
            timeline._ensure()
            try_tri.assert_not_called()
            ensure_cpu.assert_called_once()

    def test_low_vram_falls_back_to_cpu(self):
        timeline = asr_timeline.AsrTimeline(folder=Path(tempfile.gettempdir()), use_triton=True)
        with mock.patch.object(triton_asr, "supported", return_value=True), \
                mock.patch.object(triton_asr, "enough_vram", return_value=False), \
                mock.patch.object(timeline, "_ensure_cpu_locked", return_value={"fake": True}) as ensure_cpu, \
                mock.patch.object(asr_timeline, "model_ready", return_value=True):
            timeline._ensure()
            ensure_cpu.assert_called_once()

    def test_triton_load_error_falls_back_to_cpu(self):
        timeline = asr_timeline.AsrTimeline(folder=MODEL_DIR.parent, use_triton=True)
        with mock.patch.object(triton_asr, "supported", return_value=True), \
                mock.patch.object(triton_asr, "enough_vram", return_value=True), \
                mock.patch.object(triton_asr, "TritonHaasModel", side_effect=RuntimeError("boom")), \
                mock.patch.object(timeline, "_ensure_cpu_locked", return_value={"fake": True}) as ensure_cpu, \
                mock.patch.object(asr_timeline, "model_ready", return_value=True):
            timeline._ensure()
            ensure_cpu.assert_called_once()

    def test_runtime_oom_falls_back_to_cpu(self):
        import torch

        class _OomTriton:
            def transcribe_chunk(self, audio, offset, frame):
                raise torch.cuda.OutOfMemoryError("simulated OOM")

            def close(self):
                self.closed = True

        oom_model = _OomTriton()
        timeline = asr_timeline.AsrTimeline(folder=Path(tempfile.gettempdir()), use_triton=True)
        timeline._model = {
            "config": {"mel": {"hop": 160}, "subsampling": 8, "durations": [0, 1, 2, 3, 4], "max_symbols": 10},
            "triton": oom_model,
            "tokenizer": types.SimpleNamespace(text=lambda ids: "あ"),
            "split": None, "search": 2.0, "quiet": 0.1,
        }
        timeline._backend = "triton"

        class _FakeCpuSession:
            def __init__(self, *args, **kwargs):
                pass

            def _emit(self, token, t):
                pass

            def decode_chunk(self, projected, labels):
                self._emit(1, 10)
                labels.append(1)

        cpu_model = {
            "config": {"mel": {"hop": 160}, "subsampling": 8, "durations": [0, 1, 2, 3, 4], "max_symbols": 10},
            "frontend": lambda audio: np.zeros((128, max(1, audio.size // 160)), dtype=np.float32),
            "tokenizer": types.SimpleNamespace(text=lambda ids: "あ"),
            "session": _FakeCpuSession, "weights": None,
            "split": None, "search": 2.0, "quiet": 0.1,
        }

        def fake_cpu_ensure():
            timeline._model = cpu_model
            timeline._backend = "cpu"
            return cpu_model

        with mock.patch.object(timeline, "_ensure_cpu_locked", side_effect=fake_cpu_ensure), \
                mock.patch.object(timeline, "_encode", return_value=np.zeros((20, 4), dtype=np.float32)):
            out = timeline.transcribe(np.zeros(16000, dtype=np.float32))
        self.assertTrue(getattr(oom_model, "closed", False))
        self.assertEqual(timeline._backend, "cpu")
        self.assertEqual(out["text"], "あ")

    def test_release_and_configure_use_triton_close_model(self):
        closed = []

        class _Dummy:
            def close(self):
                closed.append(True)

        timeline = asr_timeline.AsrTimeline(folder=Path(tempfile.gettempdir()), use_triton=True)
        timeline._model = {"triton": _Dummy()}
        timeline._backend = "triton"
        timeline.configure(use_triton=False)
        self.assertEqual(closed, [True])
        self.assertIsNone(timeline._model)
        self.assertIsNone(timeline._backend)

        timeline._model = {"triton": _Dummy()}
        timeline._backend = "triton"
        self.assertTrue(timeline.release())
        self.assertEqual(closed, [True, True])
        self.assertFalse(timeline.release())


@unittest.skipUnless(triton_asr.supported() and asr_timeline.model_ready(), "needs win-triton and Haas-ja-v1.5 model")
class TritonAsrAccuracyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.asr_cpu = asr_timeline.AsrTimeline(use_triton=False)
        cls.m_cpu = cls.asr_cpu._ensure()
        cls.asr_tri = asr_timeline.AsrTimeline(use_triton=True)
        cls.m_tri = cls.asr_tri._ensure()
        if not cls.asr_tri.using_triton:
            raise unittest.SkipTest("Triton ASR fell back to CPU")
        cls.triton_model = cls.m_tri["triton"]

    @classmethod
    def tearDownClass(cls):
        cls.asr_tri.release()

    def test_gpu_log_mel_matches_cpu(self):
        rng = np.random.default_rng(0)
        for n in (160 * 10, 160 * 100, 160 * 356, 160 * 1200):
            audio = rng.standard_normal(n).astype(np.float32) * 0.1
            cpu_mel = self.m_cpu["frontend"](audio)
            gpu_mel = self.triton_model.frontend(audio).cpu().numpy()
            self.assertEqual(cpu_mel.shape, gpu_mel.shape)
            max_diff = float(np.max(np.abs(cpu_mel - gpu_mel)))
            self.assertLess(max_diff, 1e-5, f"n={n} max_diff={max_diff}")

    def test_encoder_matches_onnx_runtime(self):
        rng = np.random.default_rng(1)
        # T=1 (mel_frames=1..8), short, medium, long
        for mel_frames in (8, 128, 356, 1124):
            audio = rng.standard_normal(mel_frames * 160).astype(np.float32) * 0.05
            mel_cpu = self.m_cpu["frontend"](audio)
            ref = self.asr_cpu._encode(self.m_cpu, mel_cpu)
            got = self.triton_model.encode_mel(mel_cpu).cpu().numpy()
            self.assertEqual(ref.shape, got.shape, f"mel_frames={mel_frames}")
            cos = float(np.sum(ref * got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
            # T=1 の単一フレーム無音ノイズは SiLU の対称量子化誤差が少し出やすいので 0.997、通常長は 0.999 以上
            min_cos = 0.997 if ref.shape[0] == 1 else 0.999
            self.assertGreater(cos, min_cos, f"mel_frames={mel_frames} T={ref.shape[0]} cos={cos}")

    def test_gpu_decoder_matches_cpu_exactly(self):
        import torch

        rng = np.random.default_rng(2)
        if WAV_DIR.is_dir():
            wavs = sorted(WAV_DIR.glob("*.wav"))[:3]
            samples_list = [asr_timeline.decode_wav(w.read_bytes()) for w in wavs]
        else:
            samples_list = [rng.standard_normal(16000 * 2).astype(np.float32) * 0.05]

        tail = np.zeros(16000, dtype=np.float32)
        for samples in samples_list:
            audio = np.concatenate([samples, tail])
            mel = self.m_cpu["frontend"](audio)
            proj = self.asr_cpu._encode(self.m_cpu, mel)

            cpu_records = []
            sess = self.m_cpu["session"](
                self.m_cpu["weights"], self.m_cpu["config"]["durations"], self.m_cpu["config"]["max_symbols"], mode=0)
            emit = sess._emit

            def rec(token, t, emit=emit, cpu_records=cpu_records):
                cpu_records.append((int(token), int(t) * 0.08))
                emit(token, t)

            sess._emit = rec
            sess.decode_chunk(proj, [])

            gpu_sess = triton_asr._GpuDecoderSession(
                self.triton_model.decoder_weights,
                self.triton_model.durations,
                self.triton_model.max_symbols,
                mode=0,
            )
            gpu_records = gpu_sess.decode_records(torch.from_numpy(proj).cuda(), 0.0, 0.08)
            self.assertEqual([t for t, _ in gpu_records], [t for t, _ in cpu_records])
            for (_, gt), (_, ct) in zip(gpu_records, cpu_records):
                self.assertAlmostEqual(gt, ct, places=6)

    @unittest.skipUnless(WAV_DIR.is_dir(), "needs kana_asr_bundle/wav2")
    def test_real_wavs_match_cpu_transcription(self):
        wavs = sorted(WAV_DIR.glob("*.wav"))[:10]
        self.assertGreater(len(wavs), 0)
        for w in wavs:
            samples = asr_timeline.decode_wav(w.read_bytes())
            cpu = self.asr_cpu.transcribe(samples)
            tri = self.asr_tri.transcribe(samples)
            self.assertEqual(tri["text"], cpu["text"], w.name)
            self.assertEqual(len(tri["timestamps"]), len(cpu["timestamps"]), w.name)
            for tt, ct in zip(tri["timestamps"], cpu["timestamps"]):
                self.assertAlmostEqual(tt, ct, delta=0.16, msg=w.name)

    def test_no_recompile_across_lengths(self):
        import torch
        from triton.runtime import jit

        with mock.patch.object(jit.JITFunction, "_do_compile", side_effect=AssertionError("compiled after warmup")):
            for t_frames in (1, 2, 16, 33, 45, 100, 365):
                mel_frames = max(8, (t_frames - 1) * 8 + 1)
                mel = torch.zeros((128, mel_frames), device="cuda", dtype=torch.float32)
                out = self.triton_model.encode_mel(mel)
                self.assertEqual(out.shape[0], t_frames)

    def test_release_frees_gpu_memory(self):
        import torch

        timeline = asr_timeline.AsrTimeline(use_triton=True)
        before = torch.cuda.memory_allocated()
        timeline._ensure()
        self.assertTrue(timeline.using_triton)
        during = torch.cuda.memory_allocated()
        self.assertGreater(during - before, 400_000_000)
        self.assertTrue(timeline.release())
        self.assertIsNone(timeline._backend)
        after = torch.cuda.memory_allocated()
        self.assertLess(after - before, 50_000_000)


if __name__ == "__main__":
    unittest.main()
