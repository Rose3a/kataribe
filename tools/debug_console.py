"""デバッグコンソール: エンジンのログ（logs\engine-<pid>.log）を別の窓へ流す。

    python debug_console.py --log <engine log> [--pid <engine bootstrap pid>] [--title <窓の題>]

irodori-engine.exe（IrodoriEngineBootstrap.cs）が、設定の「デバッグコンソールを表示」がオンのときに開く。
表示は browser_session.py と同じ（wrapper/console_ui.py）。窓を閉じてもエンジンは止まらず、
エンジンが止まる（--pid のプロセスが無くなる）と「停止しました」と出して閉じる。
形式の約束は docs/DEBUG_CONSOLE.md。
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "irodori-tts" / "wrapper"))

# browser_session.py と同じ。1.5 秒ごとの設定ポーリングやプリフライトで窓が埋まらないようにする
LOG_SKIP_PATTERNS = ('/irodori/settings HTTP/1.1" 200 -', "OPTIONS /")
POLL = 0.3


def alive(pid: int | None) -> bool:
    if not pid:
        return True
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    SYNCHRONIZE = 0x00100000
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0x102  # WAIT_TIMEOUT: まだ動いている
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--pid", type=int, default=None)
    parser.add_argument("--title", default="kataribe デバッグコンソール")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    if os.name == "nt":
        ctypes.windll.kernel32.SetConsoleTitleW(args.title)
    # この窓はいつも自分専用の端末なので、起動元（エディタを開いたシェルなど）から引き継いだ
    # NO_COLOR・TERM=dumb は見ない。色を切りたいときは IRODORI_PLAIN_CONSOLE=1。
    os.environ.pop("NO_COLOR", None)
    if os.environ.get("TERM") == "dumb":
        os.environ.pop("TERM", None)
    import console_ui

    fancy = console_ui.fancy()

    def show(line: str) -> None:
        if any(pattern in line for pattern in LOG_SKIP_PATTERNS):
            return
        if fancy:
            try:
                markup = console_ui.log_line_markup("engine", line)
                if markup:
                    console_ui.print_markup(markup)
                return
            except Exception:  # noqa: BLE001 - 整形に失敗しても素の行は必ず出す
                pass
        print(line.rstrip(), flush=True)

    print(f"{args.title}: {args.log}", flush=True)
    position = 0
    pending = ""
    while True:
        try:
            size = args.log.stat().st_size
            if size < position:
                position = 0
            if size > position:
                with args.log.open("r", encoding="utf-8", errors="replace") as handle:
                    handle.seek(position)
                    chunk = handle.read()
                    position = handle.tell()
                pending += chunk
                *lines, pending = pending.split("\n")
                for line in lines:
                    show(line)
        except FileNotFoundError:
            pass
        except OSError:
            pass
        if not alive(args.pid):
            # 取りこぼしの残りを流してから終わる
            if pending.strip():
                show(pending)
            print("\nエンジンが停止しました。このウィンドウは 5 秒後に閉じます。", flush=True)
            time.sleep(5)
            return 0
        time.sleep(POLL)


if __name__ == "__main__":
    sys.exit(main())
