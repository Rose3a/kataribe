"""画面から作った音声と、API（/audio_query の結果をそのまま /synthesis へ）で作った音声が同じかのテスト。

画面の query は tests/data/screen_query.json。voicevox-editor の audioGenerate.spec.ts が audioGenerate.ts の
synthesisParams から書き出したもの（画面の既定値を変えたら vitest 側のテストが失敗して気づける）。
設定は、新しくセットアップした PC と同じもの（tools/prepare.py が書くもの）を使う。

- ArgumentTests: モデルを読まず、モデルに渡る引数が同じかを見る。
- WaveTests: 実際に合成して WAV を比べる。v5・v4 × CUDA・Triton。GPU とモデルが無ければ飛ばす。
  画面 → API → 画面 → API の順に作り、同じ条件で 2 回作ったときの差と、画面と API の差を分けて出す。
"""
import io
import json
import os
import sys
import tempfile
import threading
import types
import unittest
import wave
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote

BOX = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BOX / "irodori-tts" / "wrapper"))
sys.path.insert(0, str(BOX / "tools"))
try:
    import numpy as np
    import torch
    import editor_engine
    import prepare
    import triton_v5
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(f"PyTorch 版のエンジンが要る: {exc}")

SCREEN = json.loads((Path(__file__).parent / "data" / "screen_query.json").read_text(encoding="utf-8"))
MODELS = {"v5": prepare.EDITOR_DEFAULT_MODEL, "v4": "model.safetensors"}
CUDA = torch.cuda.is_available()
SPEAKER = "つくよみちゃん"


class Engine:
    """新しくセットアップした PC の設定で動く、実物のエディタ用エンジン（空いているポートで待ち受ける）。"""

    def __init__(self, backend: str, model: str, available=None):
        self.folder = tempfile.TemporaryDirectory(prefix="kataribe-match-")
        root = Path(self.folder.name)
        settings = prepare.write_editor_settings(
            root / "editor-settings.json", "cuda", triton_check=lambda: backend == "triton")
        settings["model"] = model
        (root / "editor-settings.json").write_text(json.dumps(settings), encoding="utf-8")
        with patch.object(editor_engine, "ROOT", root):
            if available is None:
                self.adapter = editor_engine.EditorAdapter()
            else:
                with patch.object(editor_engine.EditorAdapter, "available_backends", lambda _self: available):
                    self.adapter = editor_engine.EditorAdapter()
        handler = type("Handler", (editor_engine.EditorHandler,), {"adapter": self.adapter})
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        with self.adapter.operation_lock:
            self.adapter._close_locked()
        self.folder.cleanup()

    def request(self, method, path, body=None):
        port = self.server.server_port
        conn = HTTPConnection("127.0.0.1", port, timeout=300)
        try:
            data = None if body is None else json.dumps(body).encode()
            conn.request(method, path, data, {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read()
        finally:
            conn.close()
        if response.status != 200:
            raise AssertionError(f"{method} {path}: {response.status} {raw[:500].decode('utf-8', 'replace')}")
        return json.loads(raw) if "json" in response.getheader("Content-Type", "") else raw

    def speaker(self) -> int:
        speakers = self.request("GET", "/speakers")
        chosen = next((s for s in speakers if s["name"] == SPEAKER), speakers[0])
        return chosen["styles"][0]["id"]

    def synthesize(self, query, speaker):
        return self.request("POST", f"/synthesis?speaker={speaker}", query)

    def api_query(self, speaker):
        return self.request("POST", f"/audio_query?text={quote(SCREEN['text'])}&speaker={speaker}")


def pcm(wav: bytes):
    with wave.open(io.BytesIO(wav)) as f:
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.int32), f.getframerate()


def difference(a: bytes, b: bytes) -> float:
    """2 つの WAV の差（16bit の値の差の最大。ファイルがまるごと同じなら 0、長さか周波数が違えば無限大）。"""
    if a == b:
        return 0.0
    (x, rate_x), (y, rate_y) = pcm(a), pcm(b)
    if rate_x != rate_y or x.shape != y.shape:
        return float("inf")
    return float(np.abs(x - y).max())


class _RecordingTts:
    """合成のかわりに、渡された引数を覚えるだけのもの。"""

    def __init__(self):
        self.calls = []
        self.supports_prefix = False
        self.backend = types.SimpleNamespace(runtime=None)

    def synthesize(self, *, out_wav, log_fn=None, **kwargs):
        self.calls.append(kwargs)
        with wave.open(out_wav, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(48000)
            f.writeframes(b"\0\0" * 4800)
        return {}

    def close(self):
        pass


class ArgumentTests(unittest.TestCase):
    def test_screen_and_api_give_the_model_the_same_arguments(self):
        available = dict(cpu=True, cuda=True, triton=True, trt=False, radeon=False)
        for generation, model in MODELS.items():
            with self.subTest(model=generation):
                engine = Engine("triton", model, available)
                self.addCleanup(engine.close)
                adapter = engine.adapter
                adapter.available_backends = lambda: available
                adapter.model_info = lambda *args, **kwargs: {"generation": generation}
                delegate = editor_engine.VoicevoxAdapter.__new__(editor_engine.VoicevoxAdapter)
                delegate.tts = _RecordingTts()
                delegate.lock = threading.Lock()
                delegate.progress_callback = None
                delegate.model_generation = generation
                delegate.id_to_name = {i: name or "話者なし" for i, name in adapter.id_to_name.items()}
                delegate.name_to_id = {name: i for i, name in delegate.id_to_name.items()}
                adapter.delegate = delegate
                speaker = engine.speaker()
                engine.synthesize(SCREEN["queries"][generation], speaker)
                engine.synthesize(engine.api_query(speaker), speaker)
                screen, api = delegate.tts.calls
                self.assertEqual(screen, api)
                self.assertEqual(api["seed"], 4763674)


class WaveTests(unittest.TestCase):
    def check(self, generation: str, backend: str):
        if not CUDA:
            self.skipTest("CUDA が要る")
        # エンジンは読み込むときに環境変数を書き換える（IRODORI_TRITON など）。次の試験に残さない
        environ = patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        os.environ.pop("IRODORI_TRITON", None)
        if backend == "triton" and not triton_v5.supported():
            self.skipTest("Triton と RTX 30 系以降の GPU が要る")
        engine = Engine(backend, MODELS[generation])
        self.addCleanup(engine.close)
        self.assertEqual(engine.adapter.settings["backend"], backend)
        try:
            engine.adapter._resolve_model(MODELS[generation])
        except ValueError:
            self.skipTest(f"モデルが無い: {MODELS[generation]}")
        speaker = engine.speaker()
        screen, api = [], []
        for _ in range(2):
            screen.append(engine.synthesize(SCREEN["queries"][generation], speaker))
            api.append(engine.synthesize(engine.api_query(speaker), speaker))
        self.assertEqual(engine.adapter.model_generation, generation)
        self.assertEqual(engine.adapter.settings["backend"], backend)  # 途中で別のエンジンに替わっていない
        repeat = max(difference(*screen), difference(*api))
        between = max(difference(a, b) for a in screen for b in api)
        samples, rate = pcm(screen[0])
        print(f"\n[screen/api] {generation} {backend}: {len(samples) / rate:.2f} 秒  "
              f"同じ条件で 2 回の差 {repeat:g}  画面と API の差 {between:g}（16bit の値、最大）", flush=True)
        self.assertGreater(int(np.abs(samples).max()), 500, "無音に近い")
        if repeat == 0:
            self.assertEqual(between, 0, "画面と API で違う音声になった")
        else:
            # 同じ条件でも揺れるときは、その揺れを超える差だけを画面と API の違いとみなす
            self.assertLessEqual(between, repeat * 2, "画面と API の差が、同じ条件での揺れより大きい")

    def test_v5_cuda(self):
        self.check("v5", "cuda")

    def test_v5_triton(self):
        self.check("v5", "triton")

    def test_v4_cuda(self):
        self.check("v4", "cuda")

    def test_v4_triton(self):
        self.check("v4", "triton")


if __name__ == "__main__":
    unittest.main()
