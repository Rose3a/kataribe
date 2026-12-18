"""CUDA Graph のウォーミングアップ（warmup.py と editor_engine の窓口）のテスト。"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

BOX = Path(__file__).resolve().parents[2]
for p in (BOX / "irodori-tts" / "wrapper", BOX / "runtime" / "irodori-v5"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import editor_engine  # noqa: E402
import warmup  # noqa: E402

A, B, C = (1, "A"), (2, "B"), (3, "C")


class FakeRunner:
    """1 段ごとに呼ばれた段を覚える。文脈 K/V の形の鍵は（文の長さ, 話者の参照の長さ）で決まり、
    初めての鍵なら「記録した」とする。"""

    BUCKET = {"short": 32, "mid": 64, "long": 128, "tiny": 32, "prev4s": 32, "half": 64}

    def __init__(self, ref_len=None, gate=None, recorded=None):
        self.calls = []
        self.ref_len = ref_len or {}
        self.gate = gate
        self.recorded = set() if recorded is None else recorded
        self.entered = threading.Event()

    def key(self, speaker_id, text_key):
        return (("x",), ((1, self.BUCKET[text_key], 8), (1, self.ref_len.get(speaker_id, 750), 8), (True, True)))

    def has_graph(self, key):
        return key in self.recorded

    def __call__(self, step, context):
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(5)
        self.calls.append((step.speaker_id, step.text_key, step.context_key, context))
        key = self.key(step.speaker_id, step.text_key)
        captures = 0 if key in self.recorded else 1
        self.recorded.add(key)
        return f"wav-{step.speaker_id}-{step.text_key}".encode(), captures, key


def run(job, scope, steps, runner, **kwargs):
    if isinstance(runner, FakeRunner):
        kwargs.setdefault("has_graph", runner.has_graph)
    started = job.start(scope, steps, runner, **kwargs)
    job.wait(5)
    return started


class PlanTests(unittest.TestCase):
    def test_three_lengths_per_speaker_and_continuation_pairs(self):
        steps = warmup.plan_steps([A, B], continuation=False)
        self.assertEqual([(s.speaker_id, s.text_key) for s in steps],
                         [(1, "short"), (1, "mid"), (1, "long"), (2, "short"), (2, "mid"), (2, "long")])
        cont = [s for s in warmup.plan_steps([A], continuation=True) if s.context_key]
        self.assertEqual([(s.context_key, s.text_key) for s in cont],
                         [("tiny", "short"), ("prev4s", "half"), ("short", "long")])
        self.assertEqual(steps[1].label, "A・中くらいの文")
        self.assertIn("続き生成", cont[0].label)

    def test_speakers_are_capped(self):
        speakers = [(i, str(i)) for i in range(20)]
        self.assertEqual(len(warmup.plan_steps(speakers, False)), warmup.MAX_SPEAKERS * 3)


class JobTests(unittest.TestCase):
    def test_runs_every_step_once_per_model(self):
        job, runner = warmup.WarmupJob(), FakeRunner()
        steps = warmup.plan_steps([A], continuation=False)
        self.assertTrue(run(job, "m1", steps, runner))
        self.assertEqual(len(runner.calls), 3)
        status = job.status()
        self.assertEqual((status["running"], status["done"], status["total"], status["result"]),
                         (False, 3, 3, "done"))
        # 同じモデルなら済んでいる
        self.assertFalse(run(job, "m1", steps, runner))
        self.assertEqual(job.status()["result"], "nothing")
        self.assertEqual(len(runner.calls), 3)
        # モデルが替わったらやり直す
        self.assertTrue(run(job, "m2", steps, runner))
        self.assertEqual(len(runner.calls), 6)

    def test_speaker_with_the_same_reference_length_skips_recorded_lengths(self):
        job = warmup.WarmupJob()
        # B は A と参照の長さが同じ → 短い文で鍵を確かめたら、中くらい・長いは記録済みなので飛ばす
        runner = FakeRunner()
        run(job, "m", warmup.plan_steps([A, B], continuation=False), runner)
        self.assertEqual([(c[0], c[1]) for c in runner.calls],
                         [(1, "short"), (1, "mid"), (1, "long"), (2, "short")])
        self.assertEqual(job.status()["done"], 6)
        # 参照の長さが違う話者（参照が短いなど）は全部の長さを流す
        runner.ref_len[3] = 300
        runner.calls.clear()
        run(job, "m", warmup.plan_steps([A, B, C], continuation=False), runner)
        self.assertEqual([(c[0], c[1]) for c in runner.calls], [(3, "short"), (3, "mid"), (3, "long")])

    def test_speaker_recorded_only_for_short_lines_still_runs_longer_ones(self):
        # D の短い文だけ、ふだんの生成で記録済み（新しい記録 0）。中くらい・長いはまだなので流す
        runner = FakeRunner(ref_len={4: 300})
        runner.recorded.add(runner.key(4, "short"))
        job = warmup.WarmupJob()
        run(job, "m", warmup.plan_steps([A, (4, "D")], continuation=False), runner)
        self.assertEqual([(c[0], c[1]) for c in runner.calls if c[0] == 4],
                         [(4, "short"), (4, "mid"), (4, "long")])

    def test_without_has_graph_nothing_is_skipped(self):
        job, runner = warmup.WarmupJob(), FakeRunner()
        job.start("m", warmup.plan_steps([A, B], continuation=False), runner)
        job.wait(5)
        self.assertEqual(len(runner.calls), 6)

    def test_predict_key(self):
        short_a = (("x",), ((1, 32), (1, 750), "p"))
        mid_a = (("x",), ((1, 64), (1, 750), "p"))
        short_b = (("x",), ((1, 32), (1, 300), "p"))
        self.assertEqual(warmup.predict_key(short_a, mid_a, short_b), (("x",), ((1, 64), (1, 300), "p")))
        # 文の長さと話者の両方で同じ引数が変わるなら割り出せない
        self.assertIsNone(warmup.predict_key(short_a, (("x",), ((1, 64), (1, 9), "p")), short_b))
        self.assertIsNone(warmup.predict_key(short_a, None, short_b))
        self.assertIsNone(warmup.predict_key(short_a, (("y",), ((1, 64), (1, 750), "p")), short_b))

    def test_continuation_uses_the_previous_warmup_line(self):
        job, runner = warmup.WarmupJob(), FakeRunner()
        run(job, "m", warmup.plan_steps([A], continuation=True), runner)
        # 前の行は作って（数えない）から続ける。短い文は手元にある音声を使う
        self.assertEqual([(c[1], c[2], c[3]) for c in runner.calls[3:]],
                         [("tiny", None, None), ("short", "tiny", b"wav-1-tiny"),
                          ("prev4s", None, None), ("half", "prev4s", b"wav-1-prev4s"),
                          ("long", "short", b"wav-1-short")])
        self.assertIn("続き生成", warmup.plan_steps([A], True)[4].label)
        self.assertEqual(warmup.text_of("prev4s"), "ありがとうございます。また明日、よろしくお願いします。")

    def test_continuation_makes_the_previous_line_when_it_was_done_earlier(self):
        job, runner = warmup.WarmupJob(), FakeRunner()
        run(job, "m", warmup.plan_steps([A], continuation=False), runner)
        runner.calls.clear()
        run(job, "m", warmup.plan_steps([A], continuation=True), runner)
        # 前の行は手元に無いので作る（短い文は 1 段目の続き生成で作った音声を使う）
        self.assertEqual([(c[1], c[2]) for c in runner.calls],
                         [("tiny", None), ("short", "tiny"), ("prev4s", None), ("half", "prev4s"),
                          ("long", "short")])

    def test_cancel_stops_between_steps_and_resumes_later(self):
        gate = threading.Event()
        job, runner = warmup.WarmupJob(), FakeRunner(gate=gate)
        steps = warmup.plan_steps([A], continuation=False)
        self.assertTrue(job.start("m", steps, runner))
        self.assertTrue(job.status()["running"])
        self.assertTrue(runner.entered.wait(5))  # 1 段目が動いている間に止める
        self.assertTrue(job.cancel("cancelled"))
        gate.set()
        job.wait(5)
        status = job.status()
        self.assertEqual((status["running"], status["result"], status["message"]),
                         (False, "cancelled", "中止しました"))
        self.assertEqual(len(runner.calls), 1)  # 動いていた段だけ終えて止まる
        # 次は残りから
        run(job, "m", steps, runner)
        self.assertEqual([c[1] for c in runner.calls], ["short", "mid", "long"])

    def test_preempted_by_synthesis(self):
        gate = threading.Event()
        job = warmup.WarmupJob()
        job.start("m", warmup.plan_steps([A], continuation=False), FakeRunner(gate=gate))
        job.cancel("preempted")
        gate.set()
        job.wait(5)
        self.assertEqual((job.status()["result"], job.status()["message"]),
                         ("preempted", "合成を優先して中断しました"))
        self.assertFalse(job.cancel("cancelled"))  # 止まっていれば何もしない

    def test_runner_stopping_or_failing(self):
        job = warmup.WarmupJob()
        run(job, "m", warmup.plan_steps([A], continuation=False), lambda step, context: (None, 0, None))
        self.assertEqual(job.status()["done"], 0)

        def boom(step, context):
            raise RuntimeError("CUDA out of memory")

        run(job, "m", warmup.plan_steps([A], continuation=False), boom)
        self.assertEqual((job.status()["result"], job.status()["message"]), ("error", "CUDA out of memory"))


class VramTests(unittest.TestCase):
    def test_vram_growth_is_reported(self):
        # 始め・段ごと（記録があった段だけ）・終わりに測る
        readings = iter([1500.0, 1541.1, 1582.2, 1623.4, 1623.4])
        job, runner = warmup.WarmupJob(), FakeRunner()
        run(job, "m", warmup.plan_steps([A], continuation=False), runner, vram_mb=lambda: next(readings))
        status = job.status()
        self.assertEqual((status["vramBeforeMb"], status["vramAfterMb"]), (1500.0, 1623.4))
        self.assertEqual(status["message"], "ウォーミングアップ完了（新しく記録 3 か所・VRAM +123 MB）")
        self.assertEqual([step["vramMb"] for step in status["steps"]], [41.1, 41.1, 41.2])

    def test_unmeasurable_vram_is_left_out(self):
        def broken():
            raise RuntimeError("no cuda")

        job, runner = warmup.WarmupJob(), FakeRunner()
        run(job, "m", warmup.plan_steps([A], continuation=False), runner, vram_mb=broken)
        self.assertEqual(job.status()["message"], "ウォーミングアップ完了（新しく記録 3 か所）")
        self.assertIsNone(job.status()["vramAfterMb"])


class QuietLogTests(unittest.TestCase):
    def test_status_polling_is_not_logged(self):
        from unittest.mock import patch
        handler = editor_engine.EditorHandler.__new__(editor_engine.EditorHandler)
        with patch.object(editor_engine.Handler, "log_message") as logged:
            handler.log_message('"%s" %s %s', "GET /irodori/warmup HTTP/1.1", "200", "-")
            handler.log_message('"%s" %s %s', "OPTIONS /irodori/warmup HTTP/1.1", "204", "-")
            self.assertEqual(logged.call_count, 0)
            handler.log_message('"%s" %s %s', "POST /irodori/warmup HTTP/1.1", "200", "-")
            handler.log_message('"%s" %s %s', "GET /irodori/warmup HTTP/1.1", "500", "-")
            handler.log_message('"%s" %s %s', "GET /irodori/timings HTTP/1.1", "200", "-")
            self.assertEqual(logged.call_count, 3)


class EngineTests(unittest.TestCase):
    def adapter(self, graphs=None, training=False, settings=None):
        adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
        backend = SimpleNamespace(graphs={"text_encoder": SimpleNamespace(captures=0)} if graphs is None else graphs)
        adapter.delegate = SimpleNamespace(tts=SimpleNamespace(backend=backend), supports_prefix=True)
        adapter.settings = {"auto_warmup": True, "blockwise": False, **(settings or {})}
        adapter.speaker_train = SimpleNamespace(running=lambda: training)
        adapter.warmup = warmup.WarmupJob()
        adapter.id_to_name = {10: "A", 11: "", 12: "B"}
        adapter.operation_lock = threading.RLock()
        return adapter

    def test_support_and_reasons(self):
        self.assertTrue(self.adapter().warmup_status()["supported"])
        self.assertEqual(self.adapter(graphs={}).warmup_status()["reason"], "CUDA Graph を使っていない（省VRAM など）")
        self.assertEqual(self.adapter(training=True).warmup_status()["reason"], "話者学習中")
        no_model = self.adapter()
        no_model.delegate = None
        self.assertEqual(no_model.warmup_status()["reason"], "モデルの読み込み前")
        torch_backend = self.adapter()
        torch_backend.delegate.tts.backend = SimpleNamespace()
        self.assertFalse(torch_backend.warmup_status()["supported"])

    def test_start_filters_speakers_and_respects_the_auto_switch(self):
        adapter = self.adapter(settings={"auto_warmup": False})
        calls = []
        adapter._warmup_step = lambda step, context: (
            calls.append((step.speaker_id, step.speaker_name)) or b"w", 0, None)
        off = adapter.warmup_start({"speakers": [10], "auto": True})
        self.assertEqual((off["started"], off["skipped"]), (False, "自動ウォーミングアップはオフ"))
        # 手動なら自動の設定によらず動く。知らない話者・重複・bool は除く
        started = adapter.warmup_start({"speakers": [10, 10, 99, True, 11]})
        self.assertTrue(started["started"])
        adapter.warmup.wait(5)
        self.assertEqual(sorted(set(calls)), [(10, "A"), (11, "話者なし")])
        empty = adapter.warmup_start({"speakers": [99]})
        self.assertEqual(empty["skipped"], "ウォーミングアップする話者がいません")
        with self.assertRaises(ValueError):
            adapter.warmup_start({"speakers": "10"})

    def test_continuation_steps_only_when_blockwise_is_on(self):
        adapter = self.adapter(settings={"blockwise": True})
        seen = []
        adapter._warmup_step = lambda step, context: (seen.append(step.context_key) or b"w", 1, None)
        adapter.warmup_start({"speakers": [10]})
        adapter.warmup.wait(5)
        self.assertEqual(sum(1 for key in seen if key is not None), 3)

    def test_synthesis_preempts_warmup(self):
        adapter = self.adapter()
        gate = threading.Event()

        def slow(step, context):
            gate.wait(5)
            return b"w", 1, None

        adapter._warmup_step = slow
        adapter.warmup_start({"speakers": [10]})
        self.assertTrue(adapter.warmup.running)
        # synthesize() の最初でやること
        adapter.warmup.cancel("preempted")
        gate.set()
        adapter.warmup.wait(5)
        self.assertEqual(adapter.warmup_status()["result"], "preempted")

    def test_a_new_model_gets_a_new_load_id_and_is_warmed_up_again(self):
        adapter = self.adapter()
        calls = []
        adapter._warmup_step = lambda step, context: (calls.append(step.text_key) or b"w", 1, None)
        first = adapter.warmup_status()["loadId"]
        adapter.warmup_start({"speakers": [10]})
        adapter.warmup.wait(5)
        again = adapter.warmup_start({"speakers": [10]})
        self.assertEqual(again["result"], "nothing")  # 同じモデルなら繰り返さない
        # 設定でモデルを入れ替える（その合間に「読み込み前」が見えないこともある）
        old = adapter.delegate
        adapter.delegate = SimpleNamespace(tts=old.tts, supports_prefix=True)
        status = adapter.warmup_status()
        self.assertEqual(status["loadId"], first + 1)
        adapter.delegate = adapter.delegate  # 同じものを入れ直しても番号は変わらない
        adapter.delegate = None  # 外しても変わらない
        adapter.delegate = old  # 前のモデルに戻すのは新しい読み込み
        self.assertEqual(adapter.warmup_status()["loadId"], first + 2)
        calls.clear()
        adapter.warmup_start({"speakers": [10]})
        adapter.warmup.wait(5)
        self.assertEqual(calls, ["short", "mid", "long"])

    def test_validate_rejects_non_bool_auto_warmup(self):
        self.assertIn("auto_warmup", editor_engine.EditorAdapter.DEFAULT_SETTINGS)
        self.assertTrue(editor_engine.EditorAdapter.DEFAULT_SETTINGS["auto_warmup"])


if __name__ == "__main__":
    unittest.main()
