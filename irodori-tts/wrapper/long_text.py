"""v5 で、予測した長さが 1 回の上限（60 秒）を超える行だけを分けて作り、1 本の音声につなぐ。

分け方と塊の作り方は本家 Aratako/Irodori-TTS（MIT）の長文対応にならった:

- 上限に収まる行はそのまま 1 回で作る（音は変わらない）。
- 超えた行は約 100 字ずつ、カギ括弧の外の文末 → 中の文末 → 読点 → 空白の順で切れ目を選ぶ。範囲タグの中では切らない。
- 塊の間は 0.3 秒の無音。シードは塊ごとに 1 ずつ変える。話者なしのときは最初の塊の声を参照にする。

前のセリフの続きとして作る行は、最初の塊だけを続きにする（本家は続きの行を分けない）。
"""
from __future__ import annotations

import re
import secrets
import unicodedata
from dataclasses import replace

CHUNK_CHARS = 100
PAUSE_SECONDS = 0.3
_UNIT = re.compile(r"\[[^\[\]]*\]|<[^<>]*>|[\s\S]")
_MAX_REF_LATENT_FRAMES = 375  # ~15s at 25 fps for speaker-less long text continuation


def _scoped_tag_name(unit: str) -> tuple[bool, str | None]:
    """Return (is_closing, tag_name) for real scoped annotation tags, else (False, None)."""
    if len(unit) < 3 or not unit.startswith("<") or not unit.endswith(">") or unit.endswith("/>"):
        return False, None
    is_close = unit.startswith("</")
    name = unit[2:-1] if is_close else unit[1:-1]
    name = name.strip().lower()
    if not name or not all(ch.isalpha() or ch in "-_" for ch in name):
        return False, None
    try:
        from irodori_tts_v5.text_normalization import SCOPED_ANNOTATION_TAGS
        known = name in SCOPED_ANNOTATION_TAGS
    except Exception:  # noqa: BLE001
        known = True
    return is_close, (name if known else None)


def split_long_text(text: str, duration_scale: float = 1.0) -> list[str]:
    """正規化済みの文を自然な切れ目で分ける。どこでも切れなければ [text]。"""
    # Pre-scan closing tags so a stray unclosed <tag> never disables splitting for the whole text.
    close_counts: dict[str, int] = {}
    for match in _UNIT.finditer(text):
        is_close, name = _scoped_tag_name(match.group())
        if name and is_close:
            close_counts[name] = close_counts.get(name, 0) + 1

    # 切ってよい場所: (そこまでの読む文字数, 位置, 優先度（小さいほど良い）)
    cuts = []
    spoken = brackets = 0
    scope_stack: list[str] = []
    priority = 4
    after_tag = False
    for match in _UNIT.finditer(text):
        unit, end = match.group(), match.end()
        if after_tag and unit.isspace():
            continue  # タグの後ろの空白で切ると、タグが前の塊に残ってしまう
        if len(unit) > 1:
            is_close, name = _scoped_tag_name(unit)
            if name is not None:
                if is_close:
                    if name in scope_stack:
                        idx = len(scope_stack) - 1 - scope_stack[::-1].index(name)
                        del scope_stack[idx:]
                elif close_counts.get(name, 0) > 0:
                    close_counts[name] -= 1
                    scope_stack.append(name)
                    after_tag = True
                    continue
            else:
                after_tag = True
                continue
        elif unit in "「『（(【":
            brackets += 1
            continue
        elif (unit in "\"'" and match.start() and text[match.start() - 1].isspace()
              and end < len(text) and not text[end].isspace()):
            continue  # 空白の後ろの半角の引用符は開きなので、次の文に付ける（本家 #79）
        elif unit in "」』）)】\"'":
            brackets = max(0, brackets - 1)  # 閉じ括弧は前の句に付ける
            if brackets == 0 and priority == 1:
                priority = 0  # 「こんにちは。」の閉じ括弧後は外側の文末扱い
        elif unit in "。!?！？…\n" or (unit == "." and text[end:end + 1].isspace()):
            priority = int(brackets > 0)
        elif unit in "、,;:":
            priority = 2
        elif unit.isspace():
            priority = min(priority, 3)
        elif unicodedata.category(unit)[0] not in "PC":  # 記号と見えない区切りは数えない
            spoken += 1
            priority = 4
        else:
            priority = 4
        after_tag = False
        if spoken and not scope_stack:
            cuts.append((spoken, end, priority))

    limit = max(1, int(CHUNK_CHARS / max(1.0, duration_scale)))
    if spoken <= limit:  # 短いのに収まらない（ゆっくりなど）: 半分にすれば必ず進む
        limit = max(1, spoken // 2)
    parts = []
    start = previous = i = 0
    while spoken - previous > limit:
        best = None
        while i < len(cuts) and cuts[i][0] <= previous + limit:
            if cuts[i][0] > previous and (best is None or cuts[i][2] <= best[2]):
                best = cuts[i]
            i += 1
        if best is None:  # 範囲タグが目安より長い: その終わりで切る
            if i == len(cuts) or cuts[i][0] >= spoken:
                break
            best = cuts[i]
        previous, end, _ = best
        chunk = text[start:end].strip()
        if chunk:
            parts.append(chunk)
        start = end
        while i and cuts[i - 1][1] > start:
            i -= 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts or [text]


def _fade_edges(pcm, rate: int, ms: float = 4.0):
    """Apply a short cosine fade-out on the tail (for non-streamed chunk joins)."""
    import numpy as np
    n = min(len(pcm) // 4, max(0, int(rate * ms / 1000.0)))
    if n < 2:
        return pcm
    out = pcm.copy()
    ramp = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32))))
    out[-n:] = np.rint(out[-n:].astype(np.float32) * ramp).astype(np.int16)
    return out


def too_long(exc: BaseException) -> bool:
    return bool(getattr(exc, "text_too_long", False))


def synthesize_parts(request, text: str, run, emit=None, notice=None):
    """``run(request) -> (int16 の numpy 配列, レート, 送信済みサンプル数, result)`` で塊ごとに作り、つないで返す。

    ``emit(pcm16 bytes, rate)`` があれば、作り終えた塊をすぐ送る（ストリーミング）。
    どこでも切れない文は、上限に詰めて 1 回で作る。返り値: (int16 の配列, レート, 最後の塊の文, [result])。
    """
    import numpy as np

    texts = split_long_text(text, request.duration_scale)
    if len(texts) < 2:
        pcm, rate, _, result = run(replace(request, raise_if_too_long=False))
        return pcm, rate, None, [result]
    seed = secrets.randbits(31) if request.seed is None else int(request.seed)
    pieces, results, index, base = [], [], 0, request
    while index < len(texts):
        part = replace(base, text=texts[index], seed=(seed + index) % (1 << 63))
        try:
            pcm, rate, sent, result = run(part)
        except Exception as exc:  # noqa: BLE001 - 長すぎるときだけ、その塊をさらに分ける
            if not too_long(exc):
                raise
            finer = split_long_text(texts[index], request.duration_scale)
            if len(finer) > 1:
                texts[index:index + 1] = finer
                continue
            pcm, rate, sent, result = run(replace(part, raise_if_too_long=False))
        if index == 0:
            # 2 つ目からは続きではなく、同じ話者の新しい行として作る
            base = replace(base, continuation_latent=None, original_text=None, continuation_tail_seconds=0.0,
                           continuation_gap_max=None, continuation_retry_on_cutoff=False)
            if not request.uses_speaker and result.get("latent") is not None:
                ref_lat = result["latent"]
                if len(ref_lat) > _MAX_REF_LATENT_FRAMES:
                    ref_lat = ref_lat[:_MAX_REF_LATENT_FRAMES]
                base = replace(base, ref_latent=ref_lat, voice_caption=None)
        if index + 1 < len(texts):
            if sent > len(pcm):  # 末尾の無音を詰める前の窓まで送ってある: 送った長さに合わせる
                pcm = np.concatenate([pcm, np.zeros(sent - len(pcm), dtype=np.int16)])
            elif emit is None and sent == 0:
                pcm = _fade_edges(pcm, rate)
            pcm = np.concatenate([pcm, np.zeros(round(PAUSE_SECONDS * rate), dtype=np.int16)])
            if emit is not None:
                emit(pcm[sent:].tobytes(), rate)
        pieces.append(pcm)
        results.append(result)
        index += 1
    if notice is not None:
        notice(f"60 秒に収まらないので {len(texts)} つに分けて作りました")
    return np.concatenate(pieces), rate, texts[-1], results
