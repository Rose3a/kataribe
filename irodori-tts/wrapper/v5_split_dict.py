"""v5 の分け方辞書と置き換え表を、辞書専用のリポジトリから取って .cache に置く。

元は https://github.com/Rose3a/irodori-v5-split-dict の main（配布する版）。アプリには同梱しない。
分け方辞書（語 → 片）と置き換え表（GOOGLE → Google など）は別のファイルで、確かめるのも置き換えるのも別々。
片方が取れなくても、もう片方は使う。手元のファイルと控え（state.json など）は Rust 版エンジンと共用なので、形を変えるときは両方を直す。

- 辞書を使うモデル（v5 で、語彙分割がオン）を読み込むたびに、公開中の辞書が手元の版と違うかを確かめる。
  違えば受け取り、その読み込みから使う。変わっていなければ中身は送られてこない（ETag）。
- 確認はモデルの読み込みと並べて進め、始めてから WAIT_SECONDS 秒で待つのをやめる（返事の無いサーバーで
  起動を止めない）。遅れて届いた辞書は次の読み込みから使う。
- 確認できなければ手元の辞書のまま続ける。手元にも無ければ、その処理（分ける・置き換える）をせずに合成する。
- 受け取った中身は、正しい形かを確かめてから手元のファイルと置き換える。
- 置き場所は .cache（git の対象外）。HF_HUB_OFFLINE=1 なら通信しない。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import zlib
from collections.abc import Callable
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import token_split

BASE_URL = "https://raw.githubusercontent.com/Rose3a/irodori-v5-split-dict/main/"
TIMEOUT = 10  # 秒。通信の 1 段ごと（つなぐだけでも、サーバーのアドレスの数だけ順に試す）
WAIT_SECONDS = 5  # 確認全体で待つ長さ（始めてから）
MAX_BYTES = 8 << 20


@dataclass(frozen=True)
class Source:
    """取ってくるファイル 1 つ。"""

    label: str
    without: str  # 手元にも無いときの合成のしかた
    state_name: str  # 控えのファイル名
    path: Callable[[], Path]  # 手元の置き場所。公開中のファイルも同じ名前
    parse: Callable[[str, str], dict]
    reload: Callable[[], dict]
    use: Callable[[dict], None]


SPLITS = Source("v5 の分け方辞書", "語を分けずに", "state.json", lambda: token_split.V5_SPLITS_PATH,
                token_split.parse_v5_splits, token_split.reload_v5_splits, token_split.use_v5_splits)
RESPELLINGS = Source("v5 の置き換え表", "つづりを置き換えずに", "respellings_state.json",
                     lambda: token_split.V5_RESPELLINGS_PATH, token_split.parse_v5_respellings,
                     token_split.reload_v5_respellings, token_split.use_v5_respellings)
SOURCES = (SPLITS, RESPELLINGS)


class Lookup:
    """モデルを読み込むあいだに、新しい辞書と置き換え表があるかを確かめる。作ると裏で始まり、finish で使うものが決まる。

    使う辞書を替えるので、作るのも finish を呼ぶのも、合成していないときに限る。
    """

    def __init__(self, log) -> None:
        self._files = [_FileLookup(source, log) for source in SOURCES]  # 同時に確かめる

    def finish(self) -> None:
        """確認の結果を待ち（始めてから最大 WAIT_SECONDS 秒）、新しいものが届いていれば使う。"""
        for file in self._files:
            file.finish()


class _FileLookup:
    def __init__(self, source: Source, log) -> None:
        self._source, self._log = source, log
        self._copy = source.reload()  # 前の確認で遅れて届いた辞書も、ここで拾う
        self._give_up_at = time.monotonic() + WAIT_SECONDS
        self._newer: Future = Future()
        if os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in ("1", "ON", "YES", "TRUE"):
            self._newer.set_result(None)
        else:
            threading.Thread(target=lambda: self._newer.set_result(_update(source, self._copy, log)),
                             name="v5-split-dict-lookup", daemon=True).start()

    def finish(self) -> None:
        source, newer = self._source, None
        try:
            newer = self._newer.result(timeout=max(0.0, self._give_up_at - time.monotonic()))
        except FutureTimeoutError:
            self._log(f"{source.label}の確認に {WAIT_SECONDS} 秒たっても返事がないので、待たずに続けます")
        if newer and newer != self._copy:
            source.use(newer)
            self._log(f"{source.label}を{'更新' if self._copy else '取得'}しました（{len(newer):,} 語）")
        elif not self._copy:
            self._log(f"{source.label}がありません。{source.without}合成します")


def _update(source: Source, copy: dict, log) -> dict | None:
    """公開中のファイルを受け取って .cache に置き、その中身を返す。手元の版と同じか、できなかったときは None。"""
    table = None
    try:
        path = source.path()
        state_path = path.with_name(source.state_name)
        state = _read_state(state_path)
        # 受け取ったままのファイルがあるときだけ「変わったか」を尋ねる。消えた・壊れた・書き換えたなら取り直す
        raw = path.read_bytes() if (copy and path.is_file()) else None
        intact = raw is not None and hashlib.sha256(raw).hexdigest() == state.get("sha256")
        body, etag = _fetch(BASE_URL + path.name, state.get("etag") if intact else None)
        if body is not None:
            table = source.parse(body.decode("utf-8"), path.name)
            _write(path, body)
            state = {"etag": etag, "sha256": hashlib.sha256(body).hexdigest()}
            _write(state_path, json.dumps(state, indent=1).encode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - 辞書の更新に失敗しても、モデルの読み込みと合成は続ける
        log(f"{source.label}を更新できませんでした: {exc}")
    return table


def _fetch(url: str, etag: str | None) -> tuple[bytes | None, str | None]:
    """(中身, ETag)。etag の版から変わっていなければ (None, etag)。"""
    headers = {"User-Agent": "kataribe", "Accept-Encoding": "gzip"}
    if etag:
        headers["If-None-Match"] = etag
    try:
        with urlopen(Request(url, headers=headers), timeout=TIMEOUT) as response:
            body = response.read(MAX_BYTES + 1)
            length = response.headers.get("Content-Length")
            zipped = response.headers.get("Content-Encoding", "").lower() == "gzip"
            new_etag = response.headers.get("ETag")
    except HTTPError as exc:
        if exc.code == 304 and etag:
            return None, etag
        raise
    if len(body) > MAX_BYTES:
        raise ValueError("大きすぎます")
    if length is not None and len(body) < int(length):
        raise ValueError("途中で切れました")
    if zipped:
        unzip = zlib.decompressobj(wbits=31)
        body = unzip.decompress(body, MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise ValueError("大きすぎます")
        if not unzip.eof:
            raise ValueError("途中で切れました")
    return body, new_etag


def _read_state(path: Path) -> dict:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _write(path: Path, data: bytes) -> None:
    """一度に置き換える（ほかのプロセスが読んでいるかもしれず、書いている途中で終わるかもしれない）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
