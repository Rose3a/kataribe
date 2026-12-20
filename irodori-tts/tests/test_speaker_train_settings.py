import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

WRAPPER = Path(__file__).resolve().parents[1] / "wrapper"
sys.path.insert(0, str(WRAPPER))

import speaker_train as st  # noqa: E402
import speaker_train_job as job_mod  # noqa: E402


def settings(**overrides):
    base = dict(tokens=64, init_mode="kmeans", steps=80, lr=0.001, warmup=8, batch=0, dur_weight=1.0,
                val_frac=0.05, val_every=0, seed=0, lr_schedule="cosine", keep="best")
    base.update(overrides)
    return SimpleNamespace(**base)


class LrScheduleTest(unittest.TestCase):
    def test_constant_is_flat(self):
        self.assertEqual([st.lr_factor(s, 100) for s in (1, 50, 100)], [1.0, 1.0, 1.0])

    def test_warmup_rises_linearly(self):
        self.assertAlmostEqual(st.lr_factor(1, 100, "constant", 10), 0.1)
        self.assertAlmostEqual(st.lr_factor(10, 100, "constant", 10), 1.0)
        self.assertEqual(st.lr_factor(11, 100, "constant", 10), 1.0)

    def test_cosine_starts_full_and_ends_near_zero(self):
        self.assertAlmostEqual(st.lr_factor(1, 100, "cosine"), 1.0)
        self.assertLess(st.lr_factor(100, 100, "cosine"), 0.01)
        self.assertGreater(st.lr_factor(100, 100, "cosine"), 0.0)  # 最後の 1 歩も 0 にはしない
        values = [st.lr_factor(s, 100, "cosine", 10) for s in range(11, 101)]
        self.assertEqual(values, sorted(values, reverse=True))


class ValSplitTest(unittest.TestCase):
    def test_small_sets_are_not_split(self):
        self.assertEqual(st.val_count(st.VAL_MIN_TOTAL - 1, 0.05), 0)
        self.assertEqual(st.val_count(200, 0.0), 0)

    def test_count_is_clamped(self):
        self.assertEqual(st.val_count(30, 0.05), st.VAL_MIN_CLIPS)
        self.assertEqual(st.val_count(200, 0.05), 10)
        self.assertEqual(st.val_count(5000, 0.3), st.VAL_MAX_CLIPS)

    def test_split_is_stable_and_disjoint(self):
        train, val = st.split_rows(100, 0.1, seed=3)
        self.assertEqual((train, val), st.split_rows(100, 0.1, seed=3))
        self.assertEqual(len(val), 10)
        self.assertFalse(set(train) & set(val))
        self.assertEqual(sorted(train + val), list(range(100)))

    def test_auto_val_every(self):
        self.assertEqual(st.auto_val_every(500, cuda=True), 25)
        self.assertEqual(st.auto_val_every(500, cuda=False), 50)
        self.assertEqual(st.auto_val_every(50, cuda=True), 5)


class CheckSettingsTest(unittest.TestCase):
    def test_defaults_pass(self):
        st.check_settings(settings())

    def test_out_of_range(self):
        for bad in (dict(tokens=0), dict(tokens=65), dict(tokens=16.5), dict(init_mode="random"),
                    dict(lr=0.0), dict(lr=2.0), dict(steps=-1), dict(batch=65), dict(val_frac=0.5),
                    dict(warmup=80), dict(lr_schedule="step"), dict(keep="first"), dict(steps=500.5),
                    dict(lr=float("nan")), dict(seed=True)):
            with self.subTest(bad=bad), self.assertRaises(st.TrainError):
                st.check_settings(settings(**bad))

    def test_zero_steps_allowed_for_init_only(self):
        st.check_settings(settings(steps=0, warmup=8))

    def test_job_reads_payload_numbers(self):
        args = job_mod.SpeakerTrainJob._settings({
            "tokens": 16.0, "initMode": "avg", "steps": 300.0, "lr": 1, "lrSchedule": "cosine", "warmup": 20,
        })
        self.assertEqual((args.tokens, args.init_mode, args.steps, args.lr, args.lr_schedule, args.warmup),
                         (16, "avg", 300, 1.0, "cosine", 20))
        self.assertIsInstance(args.tokens, int)
        self.assertIsInstance(args.steps, int)
        self.assertIsInstance(args.lr, float)
        with self.assertRaises(ValueError):
            job_mod.SpeakerTrainJob._settings({"lr": 5})
        with self.assertRaises(ValueError):
            job_mod.SpeakerTrainJob._settings({"tokens": 128})


class NormPreservingKMeansTest(unittest.TestCase):
    def test_restores_target_l2_norm_and_is_deterministic(self):
        import torch

        gen = torch.Generator().manual_seed(0)
        raw = torch.randn((200, 32), generator=gen)
        X = raw * (29.7 / raw.norm(dim=-1, keepdim=True))
        c1 = st.norm_preserving_kmeans(X, k=15, n_iter=20, seed=7)
        c2 = st.norm_preserving_kmeans(X, k=15, n_iter=20, seed=7)
        self.assertEqual(tuple(c1.shape), (15, 32))
        self.assertTrue(torch.allclose(c1, c2))
        self.assertTrue(torch.allclose(c1.norm(dim=-1), torch.full((15,), 29.7), atol=1e-4))

    def test_handles_fewer_samples_than_k(self):
        import torch

        X = torch.randn((5, 16)) * 3.0
        target = float(X.norm(dim=-1).mean().item())
        c = st.norm_preserving_kmeans(X, k=12, n_iter=10, seed=0)
        self.assertEqual(tuple(c.shape), (12, 16))
        self.assertTrue(torch.allclose(c.norm(dim=-1), torch.full((12,), target), atol=1e-4))


class FakeProc:
    def __init__(self, lines):
        self.stdout = io.StringIO("".join(line + "\n" for line in lines))

    def wait(self):
        return 0

    def poll(self):
        return 0


class JobHistoryTest(unittest.TestCase):
    def test_metrics_events_build_history(self):
        lines = [
            json.dumps({"event": "config", "batch": 16, "val_clips": 4}),
            json.dumps({"event": "metrics", "kind": "val", "step": 0, "loss": 0.6, "dur_mae_sec": 0.3}),
            json.dumps({"event": "metrics", "kind": "train", "step": 2, "loss": 0.7, "lr": 0.01}),
            "some log line",
            json.dumps({"event": "progress", "stage": "train", "percent": 50, "message": "学習 2/4"}),
            json.dumps({"event": "done", "result": {"name": "x", "metrics": {"stopped_at": 2}}}),
        ]
        job = job_mod.SpeakerTrainJob()
        job.state.update(state="running")
        job._read(FakeProc(lines))
        status = job.status()
        self.assertEqual(status["config"], {"batch": 16, "val_clips": 4})
        self.assertEqual(status["history"]["val"], [{"step": 0, "loss": 0.6, "dur_mae_sec": 0.3}])
        self.assertEqual(status["history"]["train"], [{"step": 2, "loss": 0.7, "lr": 0.01}])
        self.assertEqual(status["state"], "done")
        self.assertIn("ステップ 2", status["message"])
        self.assertEqual(status["log"], ["some log line"])


class TranscribeTest(unittest.TestCase):
    """話者学習の書き起こし（文字ごとの表示と同じ Haas-ja-v1.5）。モデルは偽物に替える。"""

    def run_with(self, asr, read):
        items = [{"wav": name} for name in ("a.wav", "broken.wav", "b.wav")]
        with mock.patch.object(st, "asr_model", return_value=asr), \
                mock.patch.object(st, "read_asr_audio", side_effect=read), mock.patch.object(st, "progress"):
            st.transcribe(items, (2, 25))
        return [it["hyp"] for it in items]

    @staticmethod
    def read(path):
        if path == "broken.wav":
            raise OSError("broken")
        return path

    def test_each_item_gets_its_own_text_and_unreadable_is_empty(self):
        asr = SimpleNamespace(_ensure=lambda: None, transcribe=lambda audio: {"text": f"<{audio}>"})
        self.assertEqual(self.run_with(asr, self.read), ["<a.wav>", "", "<b.wav>"])

    def test_model_failure_is_reported(self):
        def fail(audio):
            raise ValueError("bad model")

        with self.assertRaises(st.TrainError):
            self.run_with(SimpleNamespace(_ensure=lambda: None, transcribe=fail), self.read)


if __name__ == "__main__":
    unittest.main()
