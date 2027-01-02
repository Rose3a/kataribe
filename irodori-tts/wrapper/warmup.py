"""CUDA Graph のウォーミングアップ（使う形を先に記録しておく）。

TensorRT 版はテキスト・時間予測・文脈 K/V などを CUDA Graph で流す（cuda_graphs.py）。グラフは
入力の形ごとに初回だけ記録が要り、その回は約 0.1〜0.2 秒遅い。形は文のトークン数の区切り
（32・64・128…）と話者の参照の長さ、続き生成の前の行の長さの区切りで決まる。

ここでは、それぞれの区切りに入る文を実際に合成して記録を済ませる。合成なら形は本番と必ず同じ。

- 1 段ずつ動かし、段の合間で止められる（中止ボタン・合成が来たとき）。
- 済んだ段は覚えておき、同じモデルのうちは繰り返さない。
- 話者によって変わるのは文脈 K/V の形（参照の長さ）だけ。話者ごとに短い文は必ず流し、その形の鍵と、
  ほかの話者の短い文・その長さの文の鍵から、この話者のその長さの鍵を割り出す。それがもう記録済み
  （参照の長さが同じ話者で済んだ・ふだんの生成で記録した）なら、その段は飛ばす。
"""
from __future__ import annotations

import base64
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

# 文のトークン数の区切り（32・64・128）の真ん中あたりに入る文（modernbert-ja で 16・48・94 トークン）
_A = "駅前の新しいパン屋さん、朝七時から開いているらしいので、明日の出勤前に寄ってみようと思います。"
_B = ("先週の会議で決まった新しい企画について、来週の月曜日までに資料をまとめて共有してください。"
      "予算の見積もりと、関係する部署への説明の段取りも、あわせて確認しておいてもらえると助かります。")
_C = ("それから、去年の同じ時期に実施したアンケートの結果も参考になると思うので、担当の方に声をかけて、"
      "まとめたものを送ってもらってください。分からないことがあれば、いつでも気軽に相談してくださいね。")
_D = "週末は天気が崩れるそうなので、外での作業は金曜日のうちに済ませておきましょう。"
_E = "焼きたてのクロワッサンが人気で、昼過ぎにはもう売り切れてしまうそうです。"

TEXTS = (
    ("short", "短い文", _A),
    ("mid", "中くらいの文", _B + _E),
    ("long", "長い文", _B + _C + _D + _A),
)
# 続き生成だけで使う文（前の行と、この行）
_EXTRA_TEXTS = (
    ("tiny", "とても短い文", "はい、わかりました。"),               # 4 トークン・約 1 秒
    ("prev4s", "4 秒ほどの文", "ありがとうございます。また明日、よろしくお願いします。"),  # 9 トークン・約 3.5 秒
    ("half", "中くらいの文", _B),                                     # 35 トークン
)
_ALL_TEXTS = {key: (label, text) for key, label, text in TEXTS + _EXTRA_TEXTS}
# 続き生成（v5）の形は 2 つで決まる。
# - テキストは「この行」と「前の行＋この行」を 2 行まとめて流すので、前の行＋この行の長さの区切り
# - 前の行の部分（前の行 K/V・前の行の符号化）は、前の行の音声全体（60 秒まで）の長さの区切り
#   （64・128・256・512・1024・1536 フレーム = 約 2.5・5・10・20・41・61 秒）
# 「前の行 → この行」を、どちらの区切りも 1 つずつ通るように選ぶ:
#   前の行 約 1 秒・3.5 秒・6 秒（64・128・256 フレーム）、前の行＋この行 32・64・128 トークン。
# 10 秒を超える前の行や 256 トークンの組は VRAM を多く使い、ふだんの行ではまれなので通さない。
CONTINUATIONS = (("tiny", "short"), ("prev4s", "half"), ("short", "long"))

MAX_SPEAKERS = 8


@dataclass(frozen=True)
class Step:
    speaker_id: int
    speaker_name: str
    text_key: str
    context_key: Optional[str] = None  # 続き生成なら前の行の text_key

    @property
    def key(self):
        return (self.speaker_id, self.text_key, self.context_key)

    @property
    def shape_key(self):
        """話者によらない部分（文の長さ・前の行の長さ）。"""
        return (self.text_key, self.context_key)

    @property
    def label(self):
        text = _ALL_TEXTS[self.text_key][0]
        if self.context_key is None:
            return f"{self.speaker_name}・{text}"
        return f"{self.speaker_name}・{text}（続き生成）"


def plan_steps(speakers, continuation):
    """話者ごとに、短い・中くらい・長い文（続き生成ありならその 3 組も）の段を並べる。"""
    steps = []
    for speaker_id, speaker_name in speakers[:MAX_SPEAKERS]:
        for text_key, _, _ in TEXTS:
            steps.append(Step(speaker_id, speaker_name, text_key))
        if continuation:
            for context_key, text_key in CONTINUATIONS:
                steps.append(Step(speaker_id, speaker_name, text_key, context_key))
    return steps


def text_of(key):
    return _ALL_TEXTS[key][1]


def predict_key(ref_short, ref_target, own_short):
    """ほかの話者の「短い文 → この長さ」の形の変わり方を、この話者の短い文の鍵に当てる。

    鍵は GraphedCall の形の鍵（引数名, 引数ごとの形）。文の長さで変わる引数はほかの話者の値に、
    話者で変わる引数はこの話者の値にする。両方で変わる引数があれば割り出せない（None）。
    """
    if ref_short is None or ref_target is None or own_short is None:
        return None
    names = ref_short[0]
    if ref_target[0] != names or own_short[0] != names:
        return None
    a_vals, b_vals, c_vals = ref_short[1], ref_target[1], own_short[1]
    if not len(a_vals) == len(b_vals) == len(c_vals):
        return None
    out = []
    for a, b, c in zip(a_vals, b_vals, c_vals):
        if a == b:
            out.append(c)
        elif a == c:
            out.append(b)
        else:
            return None
    return (names, tuple(out))


def _measure(vram_mb):
    """エンジンが確保している VRAM（MB）。測れなければ None。"""
    if vram_mb is None:
        return None
    try:
        value = vram_mb()
    except Exception:  # noqa: BLE001 - 測れなくてもウォーミングアップは続ける
        return None
    return None if value is None else round(float(value), 1)


def wav_data_url(wav: bytes) -> dict:
    return {"dataUrl": "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")}


class WarmupJob:
    """ウォーミングアップを 1 本の作業スレッドで動かす。

    ``run_step(step, context_wav)`` が 1 段の合成をして ``(wav, captures, kv_key)`` を返す
    （captures はその段で新しく記録したグラフの数、kv_key はその段の文脈 K/V の形の鍵か None）。
    ``has_graph(kv_key)`` はその形の文脈 K/V がいま記録済みか。合成側のロックは run_step の中で取る。
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread = None
        self._done_scope = None
        self._done: set = set()
        # 話者によらない形で、どこかの話者で済んだもの
        self._shapes_done: set = set()
        # (話者, 文の長さ) → その段の文脈 K/V の形の鍵
        self._kv_keys: dict = {}
        self._state = dict(running=False, done=0, total=0, current=None, auto=False,
                           result=None, message=None, startedAt=None, finishedAt=None)

    def status(self):
        with self._lock:
            return dict(self._state)

    @property
    def running(self):
        with self._lock:
            return self._state["running"]

    def pending(self, scope, steps):
        """まだ済んでいない段（モデルが替わっていたら全部）。"""
        with self._lock:
            if scope != self._done_scope:
                return list(steps)
            return [s for s in steps if s.key not in self._done]

    def start(self, scope, steps, run_step: Callable, *, auto=False, log=None,
              has_graph: Optional[Callable] = None, vram_mb: Optional[Callable] = None):
        """済んでいない段があれば作業スレッドで始める。始めたら True。"""
        with self._lock:
            if self._state["running"]:
                return False
            if scope != self._done_scope:
                self._done_scope, self._done, self._shapes_done = scope, set(), set()
                self._kv_keys = {}
            todo = [s for s in steps if s.key not in self._done]
            if not todo:
                self._state.update(result="nothing", message="ウォーミングアップ済み",
                                   finishedAt=time.time(), auto=auto, current=None,
                                   done=0, total=0)
                return False
            self._cancel.clear()
            self._state.update(running=True, done=0, total=len(todo), current=None, auto=auto,
                               result=None, message=None, startedAt=time.time(), finishedAt=None,
                               cancelReason=None, vramBeforeMb=None, vramAfterMb=None)
            self._thread = threading.Thread(target=self._run,
                                            args=(scope, todo, run_step, log, has_graph, vram_mb),
                                            name="irodori-warmup", daemon=True)
            self._thread.start()
            return True

    def cancel(self, reason="cancelled"):
        """段の合間で止める。動いていなければ何もしない。止めに行ったら True。"""
        with self._lock:
            if not self._state["running"]:
                return False
            self._state["cancelReason"] = reason
        self._cancel.set()
        return True

    def cancelled(self):
        return self._cancel.is_set()

    def wait(self, timeout=None):
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _already_recorded(self, step, has_graph):
        """話者によらない形はほかの話者で済み、この話者の文脈 K/V も記録済みか。"""
        if has_graph is None or step.shape_key not in self._shapes_done:
            return False
        own_short = self._kv_keys.get((step.speaker_id, "short"))
        for (speaker_id, text_key), ref_short in list(self._kv_keys.items()):
            if speaker_id == step.speaker_id or text_key != "short":
                continue
            predicted = predict_key(ref_short, self._kv_keys.get((speaker_id, step.text_key)), own_short)
            if predicted is not None and has_graph(predicted):
                return True
        return False

    def _run(self, scope, todo, run_step, log, has_graph=None, vram_mb=None):
        log = log or (lambda message: None)
        wavs = {}
        needed_contexts = {(s.speaker_id, s.context_key) for s in todo if s.context_key is not None}
        result, message = "done", None
        captured_total = 0
        before = _measure(vram_mb)
        previous = before
        with self._lock:
            self._state["vramBeforeMb"] = before
            self._state["steps"] = []
        try:
            for index, step in enumerate(todo):
                if self._cancel.is_set():
                    break
                with self._lock:
                    if step.key in self._done:
                        self._state["done"] = index + 1
                        continue
                    self._state["current"] = step.label
                # 話者によらない形はほかの話者で済み、この話者の文脈 K/V も記録済みなら飛ばす
                if self._already_recorded(step, has_graph):
                    with self._lock:
                        self._done.add(step.key)
                        self._state["done"] = index + 1
                    continue
                context = None
                if step.context_key is not None:
                    context = wavs.get((step.speaker_id, step.context_key))
                    if context is None:
                        # 前の行がまだ無い（中止の後など）なら作る。数えずに作るだけ
                        context, _, _ = run_step(Step(step.speaker_id, step.speaker_name, step.context_key), None)
                        if context is None:
                            break
                        if (step.speaker_id, step.context_key) in needed_contexts:
                            wavs[(step.speaker_id, step.context_key)] = context
                started = time.perf_counter()
                wav, captures, kv_key = run_step(step, context)
                if wav is None:  # 止められた（合成が来た・モデルが替わった）
                    break
                captured_total += captures
                if (step.speaker_id, step.text_key) in needed_contexts:
                    wavs[(step.speaker_id, step.text_key)] = wav
                if kv_key is not None:
                    # 続き生成の段も文脈 K/V の形は同じ長さの文と同じ
                    self._kv_keys.setdefault((step.speaker_id, step.text_key), kv_key)
                elapsed_ms = (time.perf_counter() - started) * 1000
                now = _measure(vram_mb) if (captures and not self._cancel.is_set()) else previous
                grown_mb = (None if now is None or previous is None else round(now - previous, 1))
                previous = now if now is not None else previous
                log(f"[warmup] {step.label}: {captures} graphs recorded ({elapsed_ms:.0f} ms"
                    + ("" if grown_mb is None else f", VRAM {grown_mb:+.0f} MB") + ")")
                with self._lock:
                    self._state["steps"].append(dict(label=step.label, captures=captures,
                                                     ms=round(elapsed_ms), vramMb=grown_mb))
                    if scope == self._done_scope:
                        self._done.add(step.key)
                        self._shapes_done.add(step.shape_key)
                    self._state["done"] = index + 1
        except Exception as exc:  # noqa: BLE001 - ウォーミングアップは失敗しても合成に響かない
            result, message = "error", str(exc)
            log(f"[warmup] failed: {exc}")
        finally:
            after = None if self._cancel.is_set() else _measure(vram_mb)
            grown = ("" if before is None or after is None
                     else f"・VRAM {after - before:+.0f} MB")
            with self._lock:
                self._state["vramAfterMb"] = after
                if result != "error" and self._cancel.is_set():
                    reason = self._state.get("cancelReason") or "cancelled"
                    result = reason
                    message = ("合成を優先して中断しました" if reason == "preempted"
                               else "中止しました")
                elif result == "done":
                    message = f"ウォーミングアップ完了（新しく記録 {captured_total} か所{grown}）"
                self._state.update(running=False, current=None, result=result, message=message,
                                   finishedAt=time.time())
