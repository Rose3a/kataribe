"""PSD の立ち絵の保存と受け渡し（tachie_store.py と /irodori/tachie）。"""
import base64
import io
import json
import struct
import sys
import tempfile
import threading
import unittest
import zipfile
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wrapper"))

import editor_engine  # noqa: E402
import tachie_store  # noqa: E402
from speaker_catalog import thumbnail_for  # noqa: E402

PFV = tachie_store.PFV_HEADER + "\nroot-name/x\n\n//笑顔\n!体\n"


def psd(width=600, height=1200, mode=3, filler=b"", version=1):
    return b"8BPS" + struct.pack(">H6xHIIHH", version, 4, height, width, 8, mode) + filler


def zipped(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, body in files.items():
            archive.writestr(name, body)
    return buffer.getvalue()


class StoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.speaker = self.root / "alice.v5.speaker.safetensors"
        self.speaker.write_bytes(b"")

    def install(self, body, **kwargs):
        uploaded = self.root / ".tachie-x.partial"
        uploaded.write_bytes(body)
        return tachie_store.install(self.speaker, uploaded, **kwargs)

    def names(self):
        return sorted(p.name for p in self.root.iterdir())

    def test_psd_is_kept_as_is_beside_the_speaker(self):
        body = psd(filler=b"layers")
        info = self.install(body, name="C:\\絵\\配布.psd")
        self.assertEqual((self.root / "alice.psd").read_bytes(), body)
        self.assertEqual(info["psd"]["name"], "配布.psd")
        self.assertEqual(self.names(), ["alice.psd", "alice.tachie.json", "alice.v5.speaker.safetensors"])

    def test_psd_placed_by_hand_is_found(self):
        (self.root / "alice.psd").write_bytes(psd())
        info = tachie_store.describe(self.speaker)
        self.assertEqual((info["psd"]["name"], info["config"]), ("alice.psd", None))

    def test_zip_brings_expressions_and_terms(self):
        info = self.install(zipped({"a/絵.psd": psd(), "a/絵.pfv": PFV, "a/readme.txt": "再配布禁止".encode("cp932")}))
        self.assertEqual((info["psd"]["name"], info["pfv"], info["readme"]), ("絵.psd", PFV, "再配布禁止"))

    def test_names_in_old_japanese_zips_are_readable(self):
        info = zipfile.ZipInfo("立ち絵.psd".encode("cp932").decode("cp437"))
        self.assertEqual(tachie_store._zip_name(info), "立ち絵.psd")

    def test_zip_with_two_psds_asks_and_recommends_the_smaller_enough_one(self):
        body = zipped({"原寸大.psd": psd(3000, 6000, filler=b"x" * 900), "縮小版.psd": psd(1000, 2000, filler=b"x" * 300),
                       "サムネ.psd": psd(100, 200)})
        choices = self.install(body)["choices"]
        self.assertEqual([c["name"] for c in choices], ["縮小版.psd", "原寸大.psd", "サムネ.psd"])
        self.assertEqual(self.names(), ["alice.v5.speaker.safetensors"])  # まだ何も変えない
        self.assertEqual(self.install(body, entry=choices[1]["entry"])["psd"]["name"], "原寸大.psd")

    def test_bad_files_keep_the_current_one(self):
        self.install(psd(filler=b"old"))
        tachie_store.save(self.speaker, {"pfv": PFV})
        before = {n: (self.root / n).read_bytes() for n in self.names()}
        for body in (b"\x89PNG....", psd(mode=9), zipped({"a.txt": b"x"}), b"8BPS"):
            with self.assertRaises(ValueError):
                self.install(body)
        self.assertEqual({n: (self.root / n).read_bytes() for n in self.names()}, before)

    def test_replacing_drops_everything_made_from_the_old_picture(self):
        tachie_store.save_icon(self.speaker, b"chosen before")
        self.assertTrue(self.install(psd())["hasIcon"])  # 初めて付けるときは、前からのアイコンを残す
        tachie_store.save(self.speaker, {"pfv": PFV, "config": {"state": "体"}})
        tachie_store.save_icon(self.speaker, b"png")
        info = self.install(psd(filler=b"new", version=2))
        self.assertEqual((info["pfv"], info["config"], info["hasIcon"]), (None, {}, False))
        # アイコンだけでは、立ち絵の画像があることにならない
        tachie_store.save_icon(self.speaker, b"png")
        self.assertFalse(info["hasPortrait"])
        self.speaker.with_name("alice.png").write_bytes(b"png")
        self.assertTrue(tachie_store.describe(self.speaker)["hasPortrait"])
        self.assertTrue((self.root / "alice.psb").is_file())
        self.assertFalse((self.root / "alice.psd").exists())

    def test_only_valid_settings_are_saved(self):
        with self.assertRaises(ValueError):
            tachie_store.save(self.speaker, {"config": {}})  # PSD が無い
        self.install(psd())
        for bad in ({"config": []}, {"pfv": "hello"}, {"config": {"x": "あ" * 200000}}):
            with self.assertRaises(ValueError):
                tachie_store.save(self.speaker, bad)

    def test_chosen_icon_is_used_without_cropping_again(self):
        from PIL import Image
        (self.root / "alice.png").write_bytes(b"not used")
        buffer = io.BytesIO()
        Image.new("RGBA", (64, 64), (1, 2, 3, 255)).save(buffer, format="PNG")
        tachie_store.save_icon(self.speaker, buffer.getvalue())
        self.assertEqual(base64.b64decode(thumbnail_for(self.speaker)[1]), buffer.getvalue())


class HttpTest(unittest.TestCase):
    """本物のハンドラーで、受け取り・返却・拒否を通す。話者の場所を引く所だけ差し替える。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        speaker = self.root / "alice.speaker.safetensors"
        speaker.write_bytes(b"")
        adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
        adapter.state_lock = threading.RLock()
        adapter.speaker_sources = {"uuid-1": speaker}
        adapter.speaker_lock = threading.RLock()
        adapter.speakers_json = [{"speaker_uuid": "uuid-1", "icon": "b2xk"}, {"speaker_uuid": "uuid-2", "icon": "b3RoZXI="}]
        self.adapter = adapter
        handler = type("H", (editor_engine.EditorHandler,), {"adapter": adapter, "log_message": lambda *a: None})
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = server.server_port
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def request(self, method, path, body=None, token=True):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Host": f"127.0.0.1:{self.port}", "Origin": "http://127.0.0.1:5173"}
        if token:
            headers["X-Irodori-Session"] = editor_engine.SESSION_TOKEN
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        data = response.read()
        connection.close()
        return response.status, data

    def test_upload_read_back_and_delete(self):
        body = psd(filler=bytes(range(256)) * 9000)  # 1 回で読み切れない大きさ
        status, raw = self.request("POST", f"/irodori/tachie/psd?speaker=uuid-1&name={quote('絵.psd')}", body)
        self.assertEqual((status, json.loads(raw)["psd"]["name"]), (200, "絵.psd"))
        self.assertEqual(self.request("GET", "/irodori/tachie/psd?speaker=uuid-1"), (200, body))
        status, raw = self.request("POST", "/irodori/tachie/save", {"speaker": "uuid-1", "pfv": PFV})
        self.assertEqual((status, json.loads(raw)["pfv"]), (200, PFV))
        status, raw = self.request("POST", "/irodori/tachie/delete", {"speaker": "uuid-1"})
        self.assertEqual((status, json.loads(raw)["psd"]), (200, None))
        self.assertEqual([p.name for p in self.root.iterdir()], ["alice.speaker.safetensors"])

    def test_removing_the_picture_brings_the_original_icon_back(self):
        from PIL import Image
        icon = lambda: [s["icon"] for s in self.adapter.speakers_json]
        self.request("POST", "/irodori/tachie/psd?speaker=uuid-1", psd())
        original = icon()
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), (1, 2, 3)).save(buffer, format="PNG")
        data = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        self.assertEqual(self.request("POST", "/irodori/tachie/icon", {"speaker": "uuid-1", "icon": data})[0], 200)
        self.assertNotEqual(icon()[0], original[0])
        self.assertIn(icon()[0], self.adapter.resource_digests)
        self.request("POST", "/irodori/tachie/delete", {"speaker": "uuid-1"})
        self.assertEqual(icon(), original)
        self.assertEqual(original[1], "b3RoZXI=")  # ほかの話者は変えない

    def test_refusals(self):
        self.assertEqual(self.request("POST", "/irodori/tachie/psd?speaker=uuid-1", psd(), token=False)[0], 403)
        self.assertEqual(self.request("GET", "/irodori/tachie?speaker=uuid-1", token=False)[0], 403)
        self.assertEqual(self.request("POST", "/irodori/tachie/psd?speaker=../../x", psd())[0], 404)
        self.assertEqual(self.request("POST", "/irodori/tachie/psd?speaker=uuid-1", b"hello")[0], 400)
        self.assertEqual(self.request("POST", "/irodori/tachie/save", {"speaker": "nobody"})[0], 400)
        self.assertEqual(self.request("GET", "/irodori/tachie/psd?speaker=uuid-1")[0], 404)
        self.assertEqual([p.name for p in self.root.iterdir()], ["alice.speaker.safetensors"])


if __name__ == "__main__":
    unittest.main()
