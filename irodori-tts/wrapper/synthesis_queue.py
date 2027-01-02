"""合成の順番待ち。

GPU では1件ずつしか合成しないので、同時に届いた要求は届いた順に待たせる。
VOICEVOX と同じく待たせるのが基本で、待ちが上限を超えたときだけ断る（429）。
待っている間に接続が切れた要求は、順番が来ても合成せずに飛ばす。
"""

from __future__ import annotations

import select
import socket
import threading
from collections import deque
from contextlib import contextmanager

# 待ち行列の上限。一括書き出しや外部ツールの並列要求を受け止めつつ、際限なく溜めない。
QUEUE_LIMIT = 32
# 順番待ち中に、接続が切れていないかを確かめる間隔（秒）
POLL_SECONDS = 0.5


class QueueFull(Exception):
    pass


class ClientGone(Exception):
    pass


def connection_closed(sock) -> bool:
    """相手が接続を閉じたか。読める状態で 0 バイトなら閉じている。判定できないときは False。"""
    if sock is None:
        return False
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        if not readable:
            return False
        return sock.recv(1, socket.MSG_PEEK) == b""
    except (ConnectionError, OSError):
        return True
    except Exception:
        return False


class SynthesisQueue:
    def __init__(self, limit: int = QUEUE_LIMIT):
        self.limit = limit
        self._lock = threading.Lock()
        self._high: deque[threading.Event] = deque()
        self._low: deque[threading.Event] = deque()
        self._running = False

    @property
    def waiting(self) -> int:
        with self._lock:
            return len(self._high) + len(self._low)

    def _wake_next_locked(self) -> None:
        if self._running:
            return
        if self._high:
            self._high[0].set()
        elif self._low:
            self._low[0].set()

    @contextmanager
    def turn(self, gone=lambda: False, *, priority: str = "high"):
        """順番が来たら合成してよい。gone() が真になったら ClientGone で抜ける。

        priority="high" (interactive) runs ahead of priority="low" (prefetch / batch export),
        preserving FIFO order within each level.
        """
        event = threading.Event()
        bucket = self._low if priority == "low" else self._high
        with self._lock:
            if len(self._high) + len(self._low) >= self.limit:
                raise QueueFull()
            bucket.append(event)
            if not self._running and bucket is self._high and len(self._high) == 1:
                event.set()
            elif not self._running and bucket is self._low and not self._high and len(self._low) == 1:
                event.set()
        try:
            while True:
                event.wait(POLL_SECONDS)
                with self._lock:
                    if gone():
                        try:
                            bucket.remove(event)
                        except ValueError:
                            pass
                        self._wake_next_locked()
                        raise ClientGone()
                    head = self._high[0] if self._high else (self._low[0] if self._low else None)
                    if not self._running and head is event:
                        bucket.popleft()
                        self._running = True
                        break
                    event.clear()
        except BaseException:
            with self._lock:
                try:
                    bucket.remove(event)
                except ValueError:
                    pass
                self._wake_next_locked()
            raise
        try:
            yield
        finally:
            with self._lock:
                self._running = False
                self._wake_next_locked()
