"""口パクの時刻測り（Haas-ja-v1.5 の ONNX 版）のうち、モデルなしで確かめられる部分。"""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wrapper"))
import asr_timeline


class PiecesWithTimesTests(unittest.TestCase):
    def test_byte_tokens_add_the_character_once_it_is_complete(self):
        # 「あ」は UTF-8 で 3 バイト。3 つ目のトークンで初めて文字になる
        pieces = {1: b"\xe3", 2: b"\x81", 3: b"\x82", 4: "い".encode()}

        def detokenize(ids):
            return b"".join(pieces[i] for i in ids).decode("utf-8", errors="ignore")

        text, tokens, stamps = asr_timeline.pieces_with_times(
            detokenize, [(1, 0.1), (2, 0.2), (3, 0.3), (4, 0.5)])
        self.assertEqual(text, "あい")
        self.assertEqual(tokens, ["あ", "い"])
        self.assertEqual(stamps, [0.3, 0.5])


    def test_incomplete_bytes_wait_for_their_character(self):
        # 本物の detokenize は、文字になりきっていないバイトを U+FFFD にする
        pieces = {1: b"\xe3", 2: b"\x81", 3: b"\x82", 4: "い".encode()}

        def detokenize(ids):
            return b"".join(pieces[i] for i in ids).decode("utf-8", errors="replace")

        text, tokens, stamps = asr_timeline.pieces_with_times(
            detokenize, [(1, 0.1), (2, 0.2), (3, 0.3), (4, 0.5)])
        self.assertEqual((text, tokens, stamps), ("あい", ["あ", "い"], [0.3, 0.5]))


class _FakeSession:
    """NativeDecoderSession の代わり: decode_chunk で決まったフレームにトークンを出す。"""

    def __init__(self, *args, **kwargs):
        pass

    def _emit(self, token, t):
        pass

    def decode_chunk(self, projected, labels):
        for token, frame in ((1, 10), (2, 12)):
            self._emit(token, frame)
            labels.append(token)


class TranscribeShiftTests(unittest.TestCase):
    def _timeline(self, shift):
        timeline = asr_timeline.AsrTimeline(folder=Path(tempfile.gettempdir()), time_shift=shift)
        timeline._model = {
            "config": {"mel": {"hop": 160}, "subsampling": 8, "durations": [0, 1, 2, 3, 4],
                       "max_symbols": 10},
            "frontend": lambda audio: np.zeros((128, max(1, audio.size // 160))),
            "tokenizer": types.SimpleNamespace(text=lambda ids: "".join({1: "水", 2: "を"}[i] for i in ids)),
            "session": _FakeSession, "weights": None,
            "split": None, "search": 2.0, "quiet": 0.1,
        }
        timeline._encode = lambda model, mel: np.zeros((mel.shape[1] // 8, 4), dtype=np.float32)
        return timeline

    def test_token_times_move_earlier_by_the_shift(self):
        out = self._timeline(0.56).transcribe(np.zeros(16000 * 2, dtype=np.float32))
        self.assertEqual(out["tokens"], ["水", "を"])
        self.assertAlmostEqual(out["timestamps"][0], 10 * 0.08 - 0.56)
        self.assertAlmostEqual(out["timestamps"][1], 12 * 0.08 - 0.56)

    def test_times_never_go_below_zero(self):
        out = self._timeline(5.0).transcribe(np.zeros(16000 * 2, dtype=np.float32))
        self.assertEqual(out["timestamps"], [0.0, 0.0])


class HaasFilesTests(unittest.TestCase):
    def test_files_are_fetched_into_the_model_subfolder(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = {f"{asr_timeline.MODEL_NAME}/config.json": 2, f"{asr_timeline.MODEL_NAME}/vocab.json": 3}

            def fake_download(repo, name, revision=None, local_dir=None):
                target = Path(local_dir, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"x" * files[name])
                return str(target)

            module = types.SimpleNamespace(hf_hub_download=fake_download)
            with patch.dict(sys.modules, {"huggingface_hub": module}):
                state = asr_timeline.ensure_asr_model(wait_seconds=10, folder=folder, files=files)
            self.assertTrue(state["ready"])
            self.assertTrue(asr_timeline.AsrTimeline(folder=folder, files=files).available)
            self.assertTrue((folder / asr_timeline.MODEL_NAME / "config.json").is_file())

    def test_pinned_files_are_the_int8_model(self):
        self.assertTrue(all(name.startswith("Haas-ja-v1.5-int8/") for name in asr_timeline.ASR_FILES))
        self.assertIn("Haas-ja-v1.5-int8/encoder_weights.bin", asr_timeline.ASR_FILES)


def _tone(seconds, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _silence(seconds, sr=16000):
    return np.zeros(int(seconds * sr), dtype=np.float32)


class UnmatchedCharsTests(unittest.TestCase):
    """驚き・息・泣きなど、ASR が聞き取れなかった文字の置き方。"""

    def _anchors(self, text, samples, tokens, stamps):
        timeline = asr_timeline.AsrTimeline(folder=Path(tempfile.gettempdir()))
        timeline.transcribe = lambda _samples: {"text": "".join(tokens), "tokens": tokens, "timestamps": stamps}
        return timeline.anchors(text, samples)["anchors"]

    def test_voiced_segments_skip_pauses(self):
        audio = np.concatenate([_silence(0.2), _tone(0.5), _silence(0.6), _tone(0.4), _silence(0.3)])
        segments = asr_timeline.voiced_segments(audio)
        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[0][0], 0.2, delta=0.03)
        self.assertAlmostEqual(segments[1][1], 1.7, delta=0.03)

    def test_nothing_heard_spreads_over_the_voice(self):
        # 「んっ……」で ASR が何も返さない: 0 秒に固めず、声のある所に並べる
        audio = np.concatenate([_silence(0.3), _tone(0.8), _silence(0.4)])
        anchors = self._anchors("んっ……", audio, [], [])
        self.assertEqual([a["char"] for a in anchors], ["ん", "っ"])
        self.assertAlmostEqual(anchors[0]["start"], 0.3, delta=0.03)
        self.assertAlmostEqual(anchors[1]["start"], 0.7, delta=0.03)

    def test_missed_tail_uses_the_later_voice_not_the_pause(self):
        # 「うぅ……ひっく……」で「ひっく」が聞き取れない: 間を飛ばして後ろの声に置く
        audio = np.concatenate([_silence(0.1), _tone(0.5), _silence(0.8), _tone(0.6), _silence(0.3)])
        anchors = self._anchors("うぅ……ひっく……", audio, ["う", "ぅ", "ひ"], [0.1, 0.3, 1.4])
        starts = [a["start"] for a in anchors]
        self.assertEqual(starts[:3], [0.1, 0.3, 1.4])
        self.assertTrue(all(1.4 < t <= 2.0 for t in starts[3:]), starts)
        self.assertEqual(starts, sorted(starts))

    def test_mostly_unheard_line_maps_groups_to_voice(self):
        # 「うぅ……ひっく……」で ASR が「うっ」だけ: 「っ」を前の声へ取り違えず、まとまりごとに声へ置く
        audio = np.concatenate([_silence(0.1), _tone(0.5), _silence(0.8), _tone(0.6), _silence(0.3)])
        anchors = self._anchors("うぅ……ひっく……", audio, ["う", "っ"], [0.1, 0.4])
        starts = [a["start"] for a in anchors]
        self.assertTrue(all(0.08 <= t <= 0.62 for t in starts[:2]), starts)
        self.assertTrue(all(1.38 <= t <= 2.0 for t in starts[2:]), starts)

    def test_extra_voice_chunks_are_joined_to_match_the_groups(self):
        # 「ひっく」が「ひっ」と「く」に切れて、声のかたまり 3 つ・まとまり 2 つ: 近い 2 つをつなぐ
        audio = np.concatenate([_silence(0.1), _tone(0.3), _silence(1.2), _tone(0.2), _silence(0.6),
                                _tone(0.2), _silence(0.3)])
        anchors = self._anchors("うぅ……ひっく……", audio, [], [])
        starts = [a["start"] for a in anchors]
        self.assertTrue(all(t < 0.45 for t in starts[:2]), starts)
        self.assertAlmostEqual(starts[2], 1.6, delta=0.03)
        self.assertGreater(starts[4], 2.3)

    def test_long_vowel_marks_are_not_pauses(self):
        self.assertEqual(asr_timeline.pause_groups("きゃーっ！"), [3])
        self.assertEqual(asr_timeline.pause_groups("はぁ……はぁ……"), [2, 2])

    def test_heard_chars_keep_their_times(self):
        audio = np.concatenate([_silence(0.1), _tone(1.0), _silence(0.2)])
        anchors = self._anchors("水を", audio, ["水", "を"], [0.12, 0.5])
        self.assertEqual([(a["start"], a["end"]) for a in anchors], [(0.12, 0.5), (0.5, 0.58)])


class ThreadsAndIdleReleaseTests(unittest.TestCase):
    def _loaded(self):
        timeline = asr_timeline.AsrTimeline(folder=Path(tempfile.gettempdir()))
        timeline._model = {"fake": True}
        timeline.last_used = 100.0
        return timeline

    def test_zero_threads_means_a_quarter_of_the_cpus(self):
        with patch.object(asr_timeline.os, "cpu_count", return_value=12):
            self.assertEqual(asr_timeline.AsrTimeline(folder=Path(tempfile.gettempdir())).threads, 3)
        with patch.object(asr_timeline.os, "cpu_count", return_value=4):
            self.assertEqual(asr_timeline.AsrTimeline(folder=Path(tempfile.gettempdir())).threads, 2)

    def test_changing_threads_drops_the_loaded_model(self):
        timeline = self._loaded()
        timeline.configure(threads=6)
        self.assertEqual(timeline.threads, 6)
        self.assertIsNone(timeline._model)

    def test_same_threads_keep_the_model(self):
        timeline = self._loaded()
        timeline.configure(threads=timeline.threads)
        self.assertIsNotNone(timeline._model)

    def test_released_after_the_idle_minutes(self):
        timeline = self._loaded()
        timeline.configure(idle_minutes=10)
        self.assertFalse(timeline.release_if_idle(now=100.0 + 599))
        self.assertTrue(timeline.release_if_idle(now=100.0 + 601))
        self.assertIsNone(timeline._model)

    def test_zero_minutes_never_releases(self):
        timeline = self._loaded()
        timeline.configure(idle_minutes=0)
        self.assertFalse(timeline.release_if_idle(now=100.0 + 10**6))
        self.assertIsNotNone(timeline._model)

    def test_not_released_while_measuring(self):
        timeline = self._loaded()
        timeline.configure(idle_minutes=1)
        timeline._busy = 1
        self.assertFalse(timeline.release_if_idle(now=100.0 + 10**6))
        self.assertIsNotNone(timeline._model)


if __name__ == "__main__":
    unittest.main()
