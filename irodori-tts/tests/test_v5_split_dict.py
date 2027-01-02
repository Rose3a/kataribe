"""v5 の分け方辞書と置き換え表の取得・更新（v5_split_dict.py）と、エンジンがそれを呼ぶ所の契約テスト。

取得先は手元に立てた HTTP サーバーに差し替える。外へは通信しない。
"""
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import socketserver
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wrapper"))
import token_split  # noqa: E402
import v5_split_dict  # noqa: E402

OLD = "# メモ\nキン肉マン\tキン|肉|マン\t確かめた日\n"
NEW = OLD + "対応致します\t対応|致します\t確かめた日\n"
TABLE = "# メモ\nGOOGLE\tGoogle\t確かめた日\n"
OLD_WORDS, NEW_WORDS = ["キン肉マン"], ["キン肉マン", "対応致します"]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        server = self.server
        if self.path.endswith("v5_respellings.tsv"):
            self.send_response(200 if server.table else 404)
            self.end_headers()
            self.wfile.write(server.table)
            return
        server.seen.append(self.headers.get("If-None-Match"))
        if server.status != 200:
            self.send_error(server.status)
            return
        if self.headers.get("If-None-Match") == server.etag:
            self.send_response(304)
            self.end_headers()
            return
        body = gzip.compress(server.body) if server.zipped else server.body
        self.send_response(200)
        if server.zipped:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("ETag", server.etag)
        if not server.hide_length:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[:len(body) - server.cut])

    def log_message(self, *args):
        pass


class LookupTests(unittest.TestCase):
    def setUp(self):
        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self.server.seen, self.server.table = [], b""
        self.publish(NEW, '"new"')
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "cache" / "v5_token_splits.tsv"
        self.state = self.path.with_name("state.json")
        self.addCleanup(setattr, token_split, "_V5_SPLITS", token_split._V5_SPLITS)
        self.addCleanup(setattr, token_split, "_V5_RESPELLINGS", token_split._V5_RESPELLINGS)
        for item in (
            patch.object(token_split, "V5_SPLITS_PATH", self.path),
            patch.object(token_split, "V5_RESPELLINGS_PATH", self.path.with_name("v5_respellings.tsv")),
            patch.object(v5_split_dict, "SOURCES", (v5_split_dict.SPLITS,)),
            patch.object(v5_split_dict, "BASE_URL", f"http://127.0.0.1:{self.server.server_address[1]}/"),
            patch.dict(os.environ, {"no_proxy": "127.0.0.1"}),
        ):
            item.start()
            self.addCleanup(item.stop)
        os.environ.pop("HF_HUB_OFFLINE", None)
        self.logs = []

    def publish(self, text, etag, **changes):
        """公開中の辞書を替える。"""
        self.server.body = text if isinstance(text, bytes) else text.encode("utf-8")
        self.server.etag, self.server.status = etag, 200
        self.server.zipped, self.server.cut, self.server.hide_length = True, 0, False
        for name, value in changes.items():
            setattr(self.server, name, value)

    def load(self):
        """モデルを 1 回読み込むのと同じことをして、そのあと使う語を返す。"""
        self.logs.clear()
        v5_split_dict.Lookup(self.logs.append).finish()
        return list(token_split.v5_splits())

    def test_first_load_downloads_and_every_later_load_asks_for_changes(self):
        self.assertEqual(self.load(), NEW_WORDS)
        self.assertEqual(self.logs, ["v5 の分け方辞書を取得しました（2 語）"])
        self.assertEqual(self.path.read_bytes(), NEW.encode("utf-8"))
        for _ in range(2):
            self.assertEqual(self.load(), NEW_WORDS)
            self.assertEqual(self.logs, [])
        self.assertEqual(self.server.seen, [None, '"new"', '"new"'])  # 変わっていなければ中身は受け取らない

    def test_update_is_used_from_the_same_load(self):
        self.publish(OLD, '"old"')
        self.assertEqual(self.load(), OLD_WORDS)
        self.publish(NEW, '"new"')
        self.assertEqual(self.load(), NEW_WORDS)
        self.assertEqual(self.logs, ["v5 の分け方辞書を更新しました（2 語）"])
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()), ["state.json", self.path.name])

    def test_dictionary_does_not_change_until_the_load_finishes(self):
        self.publish(OLD, '"old"')
        self.load()
        self.publish(NEW, '"new"')
        lookup = v5_split_dict.Lookup(self.logs.append)
        lookup._files[0]._newer.result(10)  # もう届いている
        self.assertEqual(list(token_split.v5_splits()), OLD_WORDS)
        lookup.finish()
        self.assertEqual(list(token_split.v5_splits()), NEW_WORDS)

    def test_failures_keep_the_local_dictionary(self):
        self.load()
        for name, text, changes in (
            ("見つからない", OLD, dict(status=404)), ("回数の制限", OLD, dict(status=429)),
            ("片がつながらない", "broken\tbro|ke\n", {}), ("語が無い", "# メモ\n", {}), ("文字でない", b"\xff\xfe", {}),
            ("途中で切れた", OLD, dict(cut=5)), ("途中で切れた・長さ不明", OLD, dict(cut=5, hide_length=True)),
            ("途中で切れた・圧縮なし", OLD, dict(cut=5, zipped=False)),
        ):
            with self.subTest(name):
                self.publish(text, '"other"', **changes)
                self.assertEqual(self.load(), NEW_WORDS)
                self.assertEqual(len(self.logs), 1)
                self.assertIn("更新できませんでした", self.logs[0])
                self.assertEqual(self.path.read_bytes(), NEW.encode("utf-8"))
        self.publish(OLD, '"old"')
        self.assertEqual(self.load(), OLD_WORDS)  # 次の読み込みで、また確かめる

    def test_too_large_is_refused(self):
        for limit in (20, len(NEW.encode("utf-8")) - 1):  # 受け取った大きさと、展開したあとの大きさ
            with self.subTest(limit), patch.object(v5_split_dict, "MAX_BYTES", limit):
                self.assertEqual(self.load(), [])
                self.assertIn("大きすぎます", self.logs[0])
                self.assertFalse(self.path.exists())

    def test_damaged_or_edited_file_is_fetched_again(self):
        damaged = "壊れた\t行\n".encode("utf-8")
        for body, digest in ((damaged, ""), (b"\xff broken", ""), (OLD.encode("utf-8"), ""),
                             (damaged, hashlib.sha256(damaged).hexdigest())):  # 最後は、受け取った記録と合う壊れたファイル
            with self.subTest(body=body, digest=digest):
                self.load()
                self.path.write_bytes(body)
                self.state.write_text(json.dumps({"etag": self.server.etag, "sha256": digest}), encoding="utf-8")
                self.server.seen.clear()
                with patch("sys.stderr"):
                    self.assertEqual(self.load(), NEW_WORDS)
                self.assertEqual(self.server.seen, [None])  # ETag を送らずに取り直す
                self.assertEqual(self.path.read_bytes(), NEW.encode("utf-8"))

    def test_without_a_dictionary_and_a_network_it_goes_on(self):
        self.server.status = 404
        self.assertEqual(self.load(), [])
        self.assertIn("語を分けずに合成します", self.logs[-1])
        self.server.status = 200
        self.assertEqual(self.load(), NEW_WORDS)

    def test_slow_server_does_not_hold_up_the_load(self):
        fetch, write = v5_split_dict._fetch, v5_split_dict._write
        for text, used_meanwhile, messages in ((OLD, [], 2), (NEW, OLD_WORDS, 1)):
            answer, stored = threading.Event(), threading.Event()
            self.addCleanup(answer.set)

            def slow_fetch(url, etag, answer=answer):
                answer.wait(10)
                return fetch(url, etag)

            def note_write(path, data, stored=stored):
                write(path, data)
                if path == self.state:
                    stored.set()

            self.publish(text, f'"{len(text)}"')
            with self.subTest(used_meanwhile=used_meanwhile), patch.object(v5_split_dict, "_fetch", slow_fetch), \
                    patch.object(v5_split_dict, "_write", note_write), patch.object(v5_split_dict, "WAIT_SECONDS", 0.01):
                self.assertEqual(self.load(), used_meanwhile)
                self.assertIn("待たずに続けます", self.logs[0])
                self.assertEqual(len(self.logs), messages)
                answer.set()
                self.assertTrue(stored.wait(10))
                self.assertEqual(list(token_split.v5_splits()), used_meanwhile)  # 遅れて届いても、途中では替えない
        self.assertEqual(self.load(), NEW_WORDS)  # 次の読み込みから使う
        self.assertEqual(self.logs, [])

    def test_dictionary_that_cannot_be_stored_is_still_used(self):
        with patch.object(v5_split_dict, "_write", side_effect=PermissionError("書けない")):
            self.assertEqual(self.load(), NEW_WORDS)
        self.assertIn("書けない", self.logs[0])

    def test_respellings_are_fetched_separately(self):
        with patch.object(v5_split_dict, "SOURCES", (v5_split_dict.SPLITS, v5_split_dict.RESPELLINGS)):
            self.assertEqual(self.load(), NEW_WORDS)  # 置き換え表が取れなくても、分け方辞書は使う
            self.assertEqual(token_split.v5_respellings(), {})
            self.assertIn("つづりを置き換えずに合成します", self.logs[-1])
            self.server.table = TABLE.encode("utf-8")
            self.assertEqual(self.load(), NEW_WORDS)
            self.assertEqual(self.logs, ["v5 の置き換え表を取得しました（1 語）"])
            self.assertEqual(token_split._respell("GOOGLEの話"), "Googleの話")
            self.server.table, self.server.status = b"GOOGLE\tGOOGLE\n", 404  # 壊れた表では手元のものを使い続ける
            self.assertEqual(self.load(), NEW_WORDS)
            self.assertEqual(token_split.v5_respellings(), {"GOOGLE": "Google"})
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()),
                         ["respellings_state.json", "state.json", "v5_respellings.tsv", self.path.name])

    def test_offline_uses_the_local_dictionary_only(self):
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
            self.assertEqual(self.load(), [])
            self.path.parent.mkdir()
            self.path.write_text(OLD, encoding="utf-8")
            self.assertEqual(self.load(), OLD_WORDS)
            self.assertEqual(self.logs, [])
        self.assertEqual(self.server.seen, [])


class EngineTests(unittest.TestCase):
    """エンジンが、いつ確かめて、いつから使うか。"""

    def setUp(self):
        self.events = events = []

        class FakeLookup:
            def __init__(self, log):
                log("確認")
                events.append("確かめ始める")

            def finish(self):
                events.append("使う辞書を決める")

        for item in (patch.object(v5_split_dict, "Lookup", FakeLookup), patch("builtins.print"),
                     patch.dict(os.environ)):
            item.start()
            self.addCleanup(item.stop)
        os.environ.pop("IRODORI_V5_TOKEN_SPLIT", None)

    def adapter(self, generation="v5", threshold="-13", repo=token_split.DEFAULT_TOKENIZER_REPO):
        import editor_engine
        adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
        adapter.state_lock, adapter.operation_lock = threading.RLock(), threading.RLock()
        adapter.settings = {**adapter.DEFAULT_SETTINGS, "backend": "cpu", "model": "model.safetensors",
                            "token_split_threshold": threshold}
        adapter.delegate = None
        adapter.model_info = lambda *args, **kwargs: {"textTokenizerRepo": repo, "generation": generation}
        adapter._resolve_local_model = lambda source: Path("C:/models/model.safetensors")
        for name in ("_set_progress", "_progress_event", "_plan_path", "_runtime_log"):
            setattr(adapter, name, Mock())
        return adapter

    def build(self, **kwargs):
        import editor_engine

        def load_model(*args, **_kwargs):
            self.events.append("モデルを読み込む")
            return "読み込んだモデル"

        self.events.clear()
        adapter = self.adapter(**kwargs)
        with patch.object(editor_engine, "VoicevoxAdapter", load_model):
            self.assertEqual(adapter._build_delegate_impl(), "読み込んだモデル")
        adapter._runtime_log.assert_not_called()  # 裏から進捗を動かさない
        return self.events

    def test_lookup_runs_alongside_the_load_and_is_settled_before_the_model_is_used(self):
        self.assertEqual(self.build(), ["確かめ始める", "モデルを読み込む", "使う辞書を決める"])

    def test_only_models_that_use_the_dictionary_check(self):
        for kwargs in (dict(threshold="none"), dict(generation="v4"), dict(repo="google/t5gemma-2-1b-1b")):
            with self.subTest(kwargs):
                self.assertEqual(self.build(**kwargs), ["モデルを読み込む"])

    def test_standalone_engine_settles_the_dictionary_before_it_answers(self):
        import voicevox_engine
        for listed, expected in ((True, ["確かめ始める", "使う辞書を決める", "受け付け始める"]), (False, ["受け付け始める"])):
            self.events.clear()
            adapter, server = Mock(), Mock()
            adapter.split_listed.return_value = listed
            server.serve_forever.side_effect = lambda: self.events.append("受け付け始める")
            with self.subTest(listed=listed), patch.object(voicevox_engine, "VoicevoxAdapter", return_value=adapter), \
                    patch.object(voicevox_engine, "ThreadingHTTPServer", return_value=server), \
                    patch.object(voicevox_engine, "tie_children_to_this_process"), \
                    patch.object(voicevox_engine.console_ui, "banner"), \
                    patch.object(voicevox_engine.Handler, "adapter", None, create=True):
                voicevox_engine.main([])
                self.assertEqual(self.events, expected)

    def configure(self, adapter, **settings):
        self.events.clear()
        with tempfile.TemporaryDirectory() as tmp:
            adapter.config_path = Path(tmp) / "settings.json"
            for name in ("validate", "refresh", "status", "schedule_prewarm", "_cancel_warmup", "_close_locked",
                         "_apply_asr_settings", "_apply_keep_vram"):
                setattr(adapter, name, Mock())
            adapter.configure(settings)
        return self.events

    def test_turning_the_splitting_on_for_a_loaded_model_checks_too(self):
        # 「使わない」のまま読み込んだモデルは辞書を確かめていない。オンにしたときに確かめて、すぐ使う
        adapter = self.adapter(threshold="none")
        adapter.delegate = Mock()
        self.assertEqual(self.configure(adapter, token_split_threshold="-13"), ["確かめ始める", "使う辞書を決める"])
        self.assertEqual(self.configure(adapter, token_split_threshold="-12"), [])  # もうオン
        self.assertEqual(self.configure(adapter, token_split_threshold="none"), [])
        self.assertEqual(self.configure(adapter, seed=5), [])
        adapter.delegate = None  # 読み込む前なら、読み込むときに確かめる
        self.assertEqual(self.configure(adapter, token_split_threshold="-13"), [])


if __name__ == "__main__":
    unittest.main()
