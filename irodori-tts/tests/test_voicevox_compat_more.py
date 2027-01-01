"""VOICEVOX ENGINE 0.27.0 に合わせた入口のテスト（モデルは使わない）。

音量・無音・周波数・ステレオ、ブラウザのソフトからの接続、プリセット、まとめ合成とストリーミング、
Irodori の設定を URL とスタイルで渡す方法。
"""
import io
import sys
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_voicevox_compat import _FakeAdapter, _Server, editor_engine, engine  # noqa: E402

try:
    import numpy as np
    import soundfile  # noqa: F401
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(f"音声の部品が要る: {exc}")
from output_format import wav_header  # noqa: E402
from presets import PresetStore  # noqa: E402

LOCAL = {"Origin": "http://localhost:3000"}
TONE = (np.sin(np.arange(4800) / 10) * 10000).astype("<i2")
WAV = wav_header(48000, 1, TONE.nbytes) + TONE.tobytes()
PRESET = {"id": 0, "name": "ささやき", "speaker_uuid": "uuid-a", "style_id": 7, "speedScale": 1.2, "pitchScale": 0,
          "intonationScale": 1, "volumeScale": 0.5, "prePhonemeLength": 0.1, "postPhonemeLength": 0.1}


class Adapter(_FakeAdapter):
    speakers_json = [{"name": "A", "speaker_uuid": "uuid-a", "version": "1", "icon": "", "portrait": "",
                      "styles": [{"name": "ノーマル", "id": 7, "type": "talk"}]}]

    def __init__(self, presets):
        super().__init__()
        self.presets = presets

    def synthesize(self, query, speaker):
        from stream_decode import current_sink
        self.queries.append((query, speaker))
        sink = current_sink()
        if sink is not None:
            sink(TONE[:1000].tobytes(), 48000)
        return WAV


def read(data):
    """WAV を (周波数, チャンネル数, サンプル) にする。長さの決まっていないストリーミングの WAV も読める。"""
    with wave.open(io.BytesIO(data)) as handle:
        rate, channels = handle.getframerate(), handle.getnchannels()
    return rate, channels, np.frombuffer(data[44:], "<i2").reshape(-1, channels)


class CompatTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "presets.json"
        self.adapter = Adapter(PresetStore(self.path))
        handler = type("Handler", (engine.Handler,), {"adapter": self.adapter, "log_message": lambda *_: None})
        self.srv = _Server(handler)
        self.addCleanup(self.srv.close)

    def request(self, method, path, body=None, headers=None):
        return self.srv.request(method, path, body, headers)

    def synth(self, path="/synthesis?speaker=7", **fields):
        status, data, _ = self.request("POST", path, {"irodori_text": "a", **fields})
        self.assertEqual(status, 200, data)
        return data

    # --- 出力の形 ---

    def test_defaults_return_the_same_bytes(self):
        self.assertEqual(self.synth(), WAV)
        self.assertEqual(self.synth(volumeScale=1, prePhonemeLength=0.1, postPhonemeLength=0.1,
                                    outputSamplingRate=48000, outputStereo=False), WAV)
        self.assertEqual(self.synth(volumeScale=None, prePhonemeLength=0, postPhonemeLength=0), WAV)

    def test_volume_silence_rate_and_stereo(self):
        _, _, half = read(self.synth(volumeScale=0.5))
        np.testing.assert_allclose(half[:, 0], TONE * 0.5, atol=1)
        _, _, loud = read(self.synth(volumeScale=10))
        self.assertEqual((loud.max(), loud.min()), (32767, -32768))
        _, _, padded = read(self.synth(prePhonemeLength=0.6, postPhonemeLength=0.35))
        self.assertEqual(len(padded), 24000 + 4800 + 12000)
        self.assertFalse(padded[:24000].any() or padded[-12000:].any())
        rate, _, low = read(self.synth(outputSamplingRate=24000))
        self.assertEqual((rate, len(low)), (24000, 2400))
        np.testing.assert_allclose(low[100:-100, 0], TONE[200:-200:2], atol=60)
        _, channels, both = read(self.synth(outputStereo=True))
        self.assertEqual(channels, 2)
        np.testing.assert_array_equal(both[:, 0], both[:, 1])

    def test_bad_output_values_are_422(self):
        for key, value in dict(volumeScale=-1, prePhonemeLength=-0.1, outputSamplingRate=0, outputStereo="yes").items():
            with self.subTest(key=key):
                self.assertEqual(self.request("POST", "/synthesis?speaker=7", {"irodori_text": "a", key: value})[0], 422)

    # --- 版とブラウザ ---

    def test_version_is_the_voicevox_one(self):
        self.assertEqual(self.request("GET", "/version")[1], "0.27.0")
        manifest = self.request("GET", "/engine_manifest")[1]
        self.assertEqual(manifest["irodori_engine_version"], engine.ENGINE_VERSION)
        self.assertTrue(manifest["supported_features"]["adjust_volume_scale"])

    def test_local_pages_use_compat_paths_only(self):
        status, _, response = self.request("POST", "/audio_query?text=a&speaker=7", headers=LOCAL)
        self.assertEqual((status, response.getheader("Access-Control-Allow-Origin")), (200, LOCAL["Origin"]))
        status, _, response = self.request("OPTIONS", "/synthesis", headers={
            **LOCAL, "Access-Control-Request-Headers": "content-type,x-app"})
        self.assertEqual((status, response.getheader("Access-Control-Allow-Headers")), (204, "content-type,x-app"))
        for path in ("/irodori/session", "/refresh"):
            status, _, response = self.request("GET", path, headers=LOCAL)
            self.assertEqual((path, status), (path, 403))
            self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))
        for path in ("/irodori/tokenize", "/irodori/synthesis_stream?speaker=7"):
            self.assertEqual(self.request("POST", path, {"irodori_text": "a"}, LOCAL)[0], 403)

    def test_other_sites_are_refused_unless_added(self):
        for origin in ("https://example.com", "http://localhost.evil.example", "http://127.0.0.1.evil.example", "null"):
            with self.subTest(origin=origin):
                status, _, response = self.request("POST", "/audio_query?text=a&speaker=7", headers={"Origin": origin})
                self.assertEqual(status, 403)
                self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))
        self.adapter.allow_origins = ["https://example.com"]
        self.assertEqual(self.request("POST", "/audio_query?text=a&speaker=7",
                                      headers={"Origin": "https://example.com"})[0], 200)

    # --- プリセット ---

    def test_preset_round_trip(self):
        self.assertEqual(self.request("GET", "/presets")[1], [])
        self.assertEqual(self.request("POST", "/add_preset", PRESET)[1], 0)
        self.assertEqual(self.request("POST", "/add_preset", {**PRESET, "irodori_caption": "小声で"})[1], 1)
        status, query, _ = self.request("POST", f"/audio_query_from_preset?text={quote('あ')}&preset_id=1")
        self.assertEqual((status, query["speedScale"], query["irodori_caption"], query["irodori_text"]),
                         (200, 1.2, "小声で", "あ"))
        self.assertEqual(self.request("POST", "/synthesis?speaker=7", query)[0], 200)
        self.assertEqual(self.request("POST", "/update_preset", {**PRESET, "name": "新"})[1], 0)
        self.assertEqual(PresetStore(self.path).get(0)["name"], "新")
        self.assertEqual(self.request("POST", "/delete_preset?id=0")[0], 204)
        self.assertEqual([item["id"] for item in self.request("GET", "/presets")[1]], [1])
        for path, body in (("/delete_preset?id=9", None), ("/update_preset", {**PRESET, "id": 9}),
                           ("/audio_query_from_preset?text=a&preset_id=9", None),
                           ("/add_preset", {"id": 1}), ("/add_preset", {**PRESET, "irodori_text": "a"}),
                           ("/add_preset", {**PRESET, "irodori_steps": 999})):
            with self.subTest(path=path):
                self.assertEqual(self.request("POST", path, body)[0], 422)

    # --- Irodori の設定 ---

    def test_url_fields(self):
        self.synth(f"/synthesis?speaker=7&irodori_steps=16&irodori_caption={quote('明るく')}&irodori_seed=null")
        query, _ = self.adapter.queries[-1]
        self.assertEqual((query["irodori_steps"], query["irodori_caption"], query["irodori_seed"]), (16, "明るく", None))
        self.synth("/synthesis?speaker=7&irodori_steps=16", irodori_steps=4)
        self.assertEqual(self.adapter.queries[-1][0]["irodori_steps"], 4)
        query = self.request("POST", "/audio_query?text=a&speaker=7&irodori_cfg_text=2.5")[1]
        self.assertEqual((query["irodori_cfg_text"], query["irodori_text"]), (2.5, "a"))
        for bad in ("irodori_steps=x", "irodori_steps=999", "irodori_step=1", "irodoriSteps=4"):
            with self.subTest(bad=bad):
                self.assertEqual(self.request("POST", f"/synthesis?speaker=7&{bad}", {"irodori_text": "a"})[0], 422)

    def test_style_is_listed_outside_and_applied(self):
        self.request("POST", "/add_preset", {**PRESET, "irodori_as_style": True, "irodori_steps": 12,
                                             "irodori_caption": "小声で"})
        styles = self.request("GET", "/speakers")[1][0]["styles"]
        self.assertEqual([style["name"] for style in styles], ["ノーマル", "ささやき"])
        style_id = styles[1]["id"]
        self.assertEqual(len(self.request("GET", "/speaker_info?speaker_uuid=uuid-a")[1]["style_infos"]), 2)
        # kataribe の画面には出さない
        token = {"Origin": "http://localhost:5173", "X-Irodori-Session": engine.SESSION_TOKEN}
        self.assertEqual(len(self.request("GET", "/speakers", headers=token)[1][0]["styles"]), 1)
        query = self.request("POST", f"/audio_query?text=a&speaker={style_id}")[1]
        self.assertEqual((query["speedScale"], query["volumeScale"]), (1.2, 0.5))
        # 本家の型に作り直して irodori_* を落とすソフトでも、話者の番号から当たる
        stock = {key: value for key, value in query.items() if not key.startswith("irodori")}
        self.assertEqual(self.request("POST", f"/synthesis?speaker={style_id}", stock)[0], 200)
        sent, speaker = self.adapter.queries[-1]
        self.assertEqual((speaker, sent["irodori_steps"], sent["irodori_caption"]), (7, 12, "小声で"))
        self.synth(f"/synthesis?speaker={style_id}&irodori_steps=20")
        self.assertEqual(self.adapter.queries[-1][0]["irodori_steps"], 20)
        # 名前を変えても番号は同じ
        self.request("POST", "/update_preset", {**PRESET, "name": "別名", "irodori_as_style": True})
        self.assertEqual(self.request("GET", "/speakers")[1][0]["styles"][1], {
            "name": "別名", "id": style_id, "type": "talk"})

    def test_broken_preset_file_does_not_stop_speech(self):
        self.path.write_text("{", encoding="utf-8")
        self.assertEqual(self.request("GET", "/speakers")[0], 200)
        self.assertEqual(self.synth(), WAV)
        self.assertEqual(self.request("GET", "/presets")[0], 500)
        self.assertNotEqual(self.request("POST", "/add_preset", PRESET)[0], 200)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "{")

    # --- まとめ・中止・ストリーミング ---

    def test_multi_synthesis(self):
        status, data, _ = self.request("POST", "/multi_synthesis?speaker=7", [
            {"kana": "a"}, {"kana": "b", "volumeScale": 0.5}])
        self.assertEqual(status, 200)
        with zipfile.ZipFile(io.BytesIO(data)) as files:
            self.assertEqual(files.namelist(), ["001.wav", "002.wav"])
            self.assertEqual(files.read("001.wav"), WAV)
        for body in ([], [1], [{"kana": "a"}, {"kana": "b", "outputSamplingRate": 24000}]):
            self.assertEqual(self.request("POST", "/multi_synthesis?speaker=7", body)[0], 422)

    def test_streaming_equals_the_normal_wav(self):
        for fields in ({}, {"volumeScale": 0.5, "outputStereo": True, "prePhonemeLength": 0.3, "postPhonemeLength": 0.2},
                       {"outputSamplingRate": 24000}):
            with self.subTest(fields=fields):
                streamed, whole = (read(self.synth(path, **fields)) for path in (
                    "/streaming_synthesis?speaker=7&segment_length=0.5", "/synthesis?speaker=7"))
                self.assertEqual(streamed[:2], whole[:2])
                np.testing.assert_array_equal(streamed[2], whole[2])
        later = read(self.synth("/streaming_synthesis?speaker=7&start_offset=0.05"))[2]
        np.testing.assert_array_equal(later[:, 0], TONE[2400:])
        self.assertEqual(self.request("POST", "/streaming_synthesis?speaker=7&segment_length=0", {"kana": "a"})[0], 422)

    def test_cancellable_synthesis(self):
        self.assertEqual(self.synth("/cancellable_synthesis?speaker=7"), WAV)


class EditorSettingTest(unittest.TestCase):
    def test_allow_origins_format(self):
        adapter = object.__new__(editor_engine.EditorAdapter)
        adapter.available_backends = lambda: {"cpu": True}
        adapter._validate_model_source = lambda _model: None
        settings = {**editor_engine.EditorAdapter.DEFAULT_SETTINGS, "backend": "cpu"}
        adapter.validate({**settings, "allow_origins": ["https://example.com", "http://192.168.0.2:3000"]})
        for bad in ("https://example.com", ["example.com"], ["https://*"], ["https://example.com/page"], [1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                adapter.validate({**settings, "allow_origins": bad})


if __name__ == "__main__":
    unittest.main()
