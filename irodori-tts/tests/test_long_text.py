"""60 秒を超える v5 の行を分けて作る処理（long_text.py）と、続き生成への受け渡し。"""
from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wrapper"))

import long_text  # noqa: E402
from context_latents import ContextLatentStore, pcm_digest  # noqa: E402
from tts_cli import write_wav  # noqa: E402


@dataclass
class Request:
    text: str = ""
    seed: int | None = 7
    duration_scale: float = 1.0
    raise_if_too_long: bool = True
    uses_speaker: bool = True
    ref_latent: object = None
    voice_caption: str | None = "低い声"
    continuation_latent: object = None
    original_text: str | None = None
    continuation_tail_seconds: float = 0.0
    continuation_gap_max: float | None = None
    continuation_retry_on_cutoff: bool = False


class TooLong(ValueError):
    text_too_long = True


SENTENCE = "これはだいたい三十文字くらいになるように書いた長めの例文です。"


class SplitTests(unittest.TestCase):
    def test_prefers_sentence_ends_and_keeps_every_character(self):
        text = SENTENCE * 12
        parts = long_text.split_long_text(text)
        self.assertEqual("".join(parts), text)
        self.assertGreater(len(parts), 2)
        self.assertTrue(all(p.endswith("。") and len(p) <= 110 for p in parts))

    def test_opening_ascii_quotes_stay_with_the_next_sentence(self):
        for quote in ('"', "'"):
            speech = f"{quote}I agree.{quote}"
            self.assertEqual(long_text.split_long_text(f"He said. {speech}", 1), ["He said.", speech])
        self.assertEqual(long_text.split_long_text('"I agree!" He said.', 1), ['"I agree!"', "He said."])

    def test_quotes_tags_and_unbroken_text(self):
        quoted = "あ" * 60 + "。「" + "い" * 20 + "。" + "う" * 40 + "」" + "え" * 40 + "。"
        self.assertEqual(long_text.split_long_text(quoted)[0], "あ" * 60 + "。")  # 括弧の中の文末より外
        tagged = "あ" * 90 + "。[laughing] " + "い" * 50 + "。"
        self.assertEqual(long_text.split_long_text(tagged), ["あ" * 90 + "。", "[laughing] " + "い" * 50 + "。"])
        scoped = "<whisper>" + SENTENCE * 5 + "</whisper>" + SENTENCE
        self.assertEqual(long_text.split_long_text(scoped)[0], "<whisper>" + SENTENCE * 5 + "</whisper>")
        self.assertEqual(long_text.split_long_text("<slow>" + SENTENCE * 9 + "</slow>"),
                         ["<slow>" + SENTENCE * 9 + "</slow>"])
        self.assertEqual([len(p) for p in long_text.split_long_text("あ" * 250)], [100, 100, 50])

    def test_slow_speech_uses_shorter_parts_and_always_progresses(self):
        self.assertTrue(all(len(p) <= 55 for p in long_text.split_long_text(SENTENCE * 6, 2.0)))
        self.assertEqual(len(long_text.split_long_text("あ" * 40)), 2)


class JoinTests(unittest.TestCase):
    RATE = 1000

    def _run(self, request, text, sent=0, limit=10_000, stream=False):
        calls, streamed = [], []

        def run(part):
            if part.raise_if_too_long and len(part.text) > limit:
                raise TooLong
            calls.append(part)
            pcm = np.full(100, len(calls), dtype=np.int16)
            if stream and sent:
                streamed.append(np.full(sent, len(calls), dtype=np.int16).tobytes())
            return pcm, self.RATE, sent, {"latent": f"latent{len(calls)}"}

        out = long_text.synthesize_parts(request, text, run,
                                         emit=(lambda data, rate: streamed.append(data)) if stream else None)
        return calls, streamed, out

    def test_pause_seed_and_speaker(self):
        calls, _, (pcm, rate, tail, _) = self._run(Request(), SENTENCE * 6)
        self.assertEqual([c.seed for c in calls], list(range(7, 7 + len(calls))))
        self.assertEqual(len(pcm), 100 * len(calls) + 300 * (len(calls) - 1))
        self.assertEqual(tail, calls[-1].text)
        self.assertTrue(all(c.ref_latent is None and c.voice_caption for c in calls))

    def test_without_a_speaker_the_first_part_sets_the_voice(self):
        calls, _, _ = self._run(Request(uses_speaker=False), SENTENCE * 6)
        self.assertIsNone(calls[0].ref_latent)
        self.assertTrue(all(c.ref_latent == "latent1" and c.voice_caption is None for c in calls[1:]))

    def test_only_the_first_part_continues_the_previous_line(self):
        calls, _, _ = self._run(Request(continuation_latent="前", original_text="前の文。"), SENTENCE * 6)
        self.assertEqual([c.continuation_latent for c in calls][:2], ["前", None])
        self.assertIsNone(calls[1].original_text)

    def test_parts_still_too_long_are_split_again_and_unsplittable_text_is_squeezed(self):
        calls, _, _ = self._run(Request(), SENTENCE * 6, limit=40)
        self.assertEqual("".join(c.text for c in calls), SENTENCE * 6)
        self.assertTrue(all(len(c.text) <= 40 for c in calls))
        calls, _, (_, _, tail, _) = self._run(Request(), "<slow>" + SENTENCE * 9 + "</slow>", limit=40)
        self.assertEqual((len(calls), calls[0].raise_if_too_long, tail), (1, False, None))

    def test_streamed_bytes_line_up_with_the_returned_audio(self):
        for sent in (0, 60, 130):  # 130: 末尾を詰める前の窓まで送ってあった
            calls, streamed, (pcm, _, _, _) = self._run(Request(), SENTENCE * 6, sent=sent, stream=True)
            data = np.frombuffer(b"".join(streamed), dtype=np.int16)
            expected = max(100, sent) * (len(calls) - 1) + 300 * (len(calls) - 1) + sent
            self.assertEqual(len(data), expected)
            self.assertEqual(len(pcm) - len(data), 100 - sent)


class TailTextTests(unittest.TestCase):
    def test_store_returns_the_text_that_matches_the_latent(self):
        import io
        def wav(value):
            out = io.BytesIO()
            write_wav(out, torch.full((1, 480), value), 48000)
            return out.getvalue()
        store = ContextLatentStore(limit=2)
        a, b = wav(0.1), wav(0.2)
        store.put(pcm_digest(a), torch.zeros(3, 2), False, tail_text="最後の塊。")
        store.put(pcm_digest(b), torch.zeros(3, 2), False)
        self.assertEqual((store.tail_text(a), store.tail_text(b)), ("最後の塊。", None))
        store.alias(pcm_digest(a), "stream")
        self.assertEqual(store._tail_texts["stream"], "最後の塊。")
        store.put("x", torch.zeros(3, 2), False)
        store.put("y", torch.zeros(3, 2), False)
        self.assertEqual(store._tail_texts, {})


if __name__ == "__main__":
    unittest.main()
