"""デバッグコンソール用の計測行（docs/DEBUG_CONSOLE.md の `[timing]` と `[vram]`）。

IRODORI_DEBUG=1 のときだけ出す。nvidia-smi は使わず、エンジン自身が PyTorch / CUDA から読む。
GPU が無い・PyTorch が読み込まれていない（DirectML・CPU）ときは `[vram]` を出さない。
"""
from __future__ import annotations

import os
import sys
import threading

_MB = 1024 * 1024
_seq = 0
_idle_timer: threading.Timer | None = None
_lock = threading.Lock()
IDLE_SECONDS = 4.0


def enabled() -> bool:
    return os.environ.get("IRODORI_DEBUG", "").strip().lower() not in ("", "0", "false", "no")


def _torch():
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            return torch
    except Exception:  # noqa: BLE001
        pass
    return None


def _clean(value) -> str:
    text = str(value if value is not None else "-").strip() or "-"
    return "_".join(text.split())


def vram_begin() -> None:
    """1 行の合成の頭で、その行の最大値を数え直す。"""
    if not enabled():
        return
    torch = _torch()
    if torch is not None:
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:  # noqa: BLE001
            pass


def vram_line(event: str, with_peak: bool = False) -> str | None:
    torch = _torch()
    if torch is None:
        return None
    try:
        free, total = torch.cuda.mem_get_info()
        parts = [f"event={event}", f"used_mb={(total - free) // _MB}", f"total_mb={total // _MB}",
                 f"self_mb={torch.cuda.memory_reserved() // _MB}"]
        if with_peak:
            parts.append(f"peak_mb={torch.cuda.max_memory_allocated() // _MB}")
        parts.append(f"alloc_mb={torch.cuda.memory_allocated() // _MB}")
    except Exception:  # noqa: BLE001
        return None
    return "[vram] " + " ".join(parts)


def emit_vram(event: str, with_peak: bool = False) -> None:
    if not enabled():
        return
    line = vram_line(event, with_peak)
    if line:
        print(line, flush=True)


def emit_timing(*, total: float, audio: float | None, chars: int, steps, speaker, backend, model,
                phases: list[str]) -> None:
    """phases は従来の "名前=1.23s" の並び。"""
    global _seq
    if not enabled():
        return
    with _lock:
        _seq += 1
        seq = _seq
    rtf = f"{total / audio:.2f}" if audio else "-"
    parts = [f"seq={seq}", f"total={total:.3f}", f"audio={audio:.3f}" if audio else "audio=-", f"rtf={rtf}",
             f"chars={chars}", f"steps={_clean(steps)}", f"speaker={_clean(speaker)}",
             f"backend={_clean(backend)}", f"model={_clean(model)}"]
    for item in phases:
        name, _, value = item.partition("=")
        parts.append(f"phase.{name.strip().replace(' ', '_')}={value.rstrip('s')}")
    print("[timing] " + " ".join(parts), flush=True)
    emit_vram("synth", with_peak=True)
    schedule_idle()


def schedule_idle() -> None:
    """最後の合成から数秒たったら、アイドル時の VRAM を 1 回だけ出す。"""
    global _idle_timer
    with _lock:
        if _idle_timer is not None:
            _idle_timer.cancel()
        _idle_timer = threading.Timer(IDLE_SECONDS, emit_vram, args=("idle",))
        _idle_timer.daemon = True
        _idle_timer.start()
