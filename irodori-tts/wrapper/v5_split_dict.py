"""v5 の分け方辞書を、辞書専用のリポジトリから取って .cache に置く。

元は https://github.com/Rose3a/irodori-v5-split-dict の main（配布する版）。アプリには同梱しない
（data/v5_token_splits.tsv は、まだそれを直接読む Rust 版エンジンのために残してある。ここでは使わない）。

- 辞書を使うモデル（v5 で、語彙分割がオン）を読み込むたびに、公開中の辞書が手元の版と違うかを確かめる。
  違えば受け取り、その読み込みから使う。変わっていなければ中身は送られてこない（ETag）。
- 確認はモデルの読み込みと並べて進め、始めてから WAIT_SECONDS 秒で待つのをやめる（返事の無いサーバーで
  起動を止めない）。遅れて届いた辞書は次の読み込みから使う。
- 確認できなければ手元の辞書のまま続ける。手元にも無ければ、語を分けずに合成する。
- 受け取った中身は、語と片がそろっているかを確かめてから置き換える。
- 置き場所は .cache（git の対象外）。HF_HUB_OFFLINE=1 なら通信しない。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import zlib
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import token_split

DICT_URL = "https://raw.githubusercontent.com/Rose3a/irodori-v5-split-dict/main/v5_token_splits.tsv"
TIMEOUT = 10  # 秒。通信の 1 段ごと（つなぐだけでも、サーバーのアドレスの数だけ順に試す）
WAIT_SECONDS = 5  # 確認全体で待つ長さ（始めてから）
MAX_BYTES = 8 << 20


class Lookup:
    """モデルを読み込むあいだに、新しい辞書があるかを確かめる。作ると裏で始まり、finish で使う辞書が決まる。

    使う辞書を替えるので、作るのも finish を呼ぶのも、合成していないときに限る。
    """

    def __init__(self, log) -> None:
        self._log = log
        self._copy = token_split.reload_v5_splits()  # 前の確認で遅れて届いた辞書も、ここで拾う
        self._give_up_at = time.monotonic() + WAIT_SECONDS
        self._newer: Future = Future()
        if os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in ("1", "ON", "YES", "TRUE"):
            self._newer.set_result(None)
        else:
            threading.Thread(target=lambda: self._newer.set_result(_update(self._copy, log)),
                             name="v5-split-dict-lookup", daemon=True).start()

    def finish(self) -> None:
        """確認の結果を待ち（始めてから最大 WAIT_SECONDS 秒）、新しい辞書が届いていれば使う。"""
        newer = None
        try:
            newer = self._newer.result(timeout=max(0.0, self._give_up_at - time.monotonic()))
        except FutureTimeoutError:
            self._log(f"v5 の分け方辞書の確認に {WAIT_SECONDS} 秒たっても返事がないので、待たずに続けます")
        if newer and newer != self._copy:
            token_split.use_v5_splits(newer)
            self._log(f"v5 の分け方辞書を{'更新' if self._copy else '取得'}しました（{len(newer):,} 語）")
        elif not self._copy:
            self._log("v5 の分け方辞書がありません。語を分けずに合成します")


def _update(copy: dict, log) -> dict | None:
    """公開中の辞書を受け取って .cache に置き、その中身を返す。手元の版と同じか、できなかったときは None。"""
    splits = None
    try:
        path = token_split.V5_SPLITS_PATH
        state = _read_state()
        # 受け取ったままのファイルがあるときだけ「変わったか」を尋ねる。消えた・壊れた・書き換えたなら取り直す
        intact = copy and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == state.get("sha256")
        body, etag = _fetch(state.get("etag") if intact else None)
        if body is not None:
            splits = token_split.parse_v5_splits(body.decode("utf-8"), path.name)
            _write(path, body)
            state = {"etag": etag, "sha256": hashlib.sha256(body).hexdigest()}
            _write(_state_path(), json.dumps(state, indent=1).encode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - 辞書の更新に失敗しても、モデルの読み込みと合成は続ける
        log(f"v5 の分け方辞書を更新できませんでした: {exc}")
    return splits


def _fetch(etag: str | None) -> tuple[bytes | None, str | None]:
    """(中身, ETag)。etag の版から変わっていなければ (None, etag)。"""
    headers = {"User-Agent": "kataribe", "Accept-Encoding": "gzip"}
    if etag:
        headers["If-None-Match"] = etag
    try:
        with urlopen(Request(DICT_URL, headers=headers), timeout=TIMEOUT) as response:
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


def _state_path() -> Path:
    return token_split.V5_SPLITS_PATH.with_name("state.json")


def _read_state() -> dict:
    try:
        state = json.loads(_state_path().read_text(encoding="utf-8"))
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
