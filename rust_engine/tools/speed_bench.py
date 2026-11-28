"""Speed of the Python editor engine and the Rust engine through the same HTTP API, overall and per stage.

    python -I -X utf8 tools/gpu_lock.py run --who main -- python -I -X utf8 tools/speed_bench.py both bench   # writes bench/py.json and bench/rs.json

Starts the engine itself (cold start), sends the same requests in the same order, and reads the engine's
own stage timings from its log after each request (Python: "[runtime] <stage>: X ms" lines; Rust:
"stages: ..." line). Client wall time is measured here.
"""
import base64
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parents[1]
BOX = HERE.parents[1]
PORT = 50135
BASE = f"http://127.0.0.1:{PORT}"
TSUKUYOMI, NO_SPEAKER = 1642890289, 0

SHORT = ["おはようございます。", "ありがとうございました。", "それでは始めましょう。", "少々お待ちください。"]
MEDIUM = ["明日の会議は午後三時からです。資料を忘れずに持ってきてください。",
          "駅前の新しいパン屋さんは、朝七時から開いているそうです。",
          "週末は天気が崩れるので、洗濯物は今日のうちに干しておきましょう。",
          "この機能を使うと、長い文章でも自然な読み上げができます。"]
LONG = ["吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。何でも薄暗いじめじめした所でニャーニャー泣いていた事だけは記憶している。",
        "今日の予定を確認します。午前中は資料の作成と打ち合わせ、午後は取引先への訪問があります。移動時間を考えると、昼食は早めに済ませておいたほうがよさそうです。",
        "この街には古い商店街があって、夕方になると買い物客でにぎわいます。八百屋さんの威勢のいい声や、焼き鳥の香ばしいにおいが、どこか懐かしい気持ちにさせてくれます。",
        "新しいエンジンでは、文章を受け取ってから音声を返すまでの処理をすべて見直しました。その結果、起動が速くなり、使うメモリも大きく減りました。"]
CHAIN = ["今日はいい天気ですね。散歩にでも行きましょうか。", "うん、行こう。公園の桜がそろそろ咲いているはずだよ。",
         "それは楽しみです。お弁当も持っていきましょう。", "いいね。じゃあ、おにぎりを作るよ。",
         "私は卵焼きを担当しますね。", "よし、準備ができたら出発しよう。"]
REPLIES = ["はい。", "うん、わかった。", "ありがとう!", "そうだね。", "えっ、本当?"]
CAPTION = "落ち着いた低めの声で、ゆっくり丁寧に話す。"
ROUNDS = 3


def start_engine(kind, log_path):
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    if kind == "py":
        env = dict(**__import__("os").environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        cmd = [str(BOX / ".local/venv/Scripts/python.exe"), "-u", str(BOX / "irodori-tts/wrapper/editor_engine.py"),
               "--host", "127.0.0.1", "--port", str(PORT)]
        proc = subprocess.Popen(cmd, cwd=BOX, env=env, stdout=log, stderr=subprocess.STDOUT)
    else:
        bench = HERE / "bench"
        bench.mkdir(exist_ok=True)
        if (BOX / "user_dictionary.json").exists():
            shutil.copy2(BOX / "user_dictionary.json", bench / "user_dictionary.json")
        env = dict(**__import__("os").environ, KATARIBE_SETTINGS=str(bench / "rust-settings.json"),
                   KATARIBE_USER_DICT=str(bench / "user_dictionary.json"))
        cmd = [str(HERE / "target_bench/release/kataribe-rs.exe"), "serve", "plans", str(PORT)]
        proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
    return proc, log


def stop_engine(proc):
    try:
        parent = psutil.Process(proc.pid)
        for child in parent.children(recursive=True):
            child.kill()
        parent.kill()
    except psutil.NoSuchProcess:
        pass
    proc.wait(timeout=30)


def http(method, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data is not None else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def query(text, speaker, **extra):
    q = json.loads(http("POST", "/audio_query?" + urllib.parse.urlencode({"text": text, "speaker": speaker}), {}))
    q.update(extra)
    return q


def data_url(wav):
    return {"dataUrl": "data:audio/wav;base64," + base64.b64encode(wav).decode()}


class LogTail:
    def __init__(self, path):
        self.path, self.pos = Path(path), 0

    def mark(self):
        self.pos = self.path.stat().st_size

    def new(self):
        time.sleep(0.05)
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            text = f.read().decode("utf-8", "replace")
        self.pos += len(text.encode("utf-8"))
        return text


PY_STAGE = re.compile(r"\[runtime\] (tokenize_text|prepare_reference|predict_duration|encode_prefix|sample_rf|"
                      r"unpatchify_latent|lookahead_cut|decode_latent|silentcipher_watermark)[^:]*: ([0-9.]+) ms")
PY_TRIM = re.compile(r"\[runtime\] edge_trim: .*\(([0-9.]+) ms\)")


def parse_stages(kind, text):
    stages, info = {}, {}
    if kind == "py":
        for name, ms in PY_STAGE.findall(text):
            stages[name] = stages.get(name, 0.0) + float(ms)
        for ms in PY_TRIM.findall(text):
            stages["edge_trim"] = stages.get("edge_trim", 0.0) + float(ms)
        info["passes"] = text.count("[runtime] start synthesize")
        m = re.search(r"\[length_check\] ([^\n]*)", text)
        info["length_check"] = m.group(1) if m else None
        info["lookahead"] = "lookahead:" in text
        info["prefix"] = "encode_prefix" in text
    else:
        m = re.search(r"stages: (.*)", text)
        if m:
            for k, v in re.findall(r"(\w+)=([0-9.]+)", m.group(1)):
                stages[k] = float(v)
        info["passes"] = int(stages.pop("passes", 0))
        m = re.search(r"length_check=(.*?) prefix=(.*?) lookahead=(\w+)", text)
        if m:
            info["length_check"], info["prefix"], info["lookahead"] = m.group(1), m.group(2) != "none", m.group(3) == "true"
    return stages, info


def main():
    if sys.argv[1] == "both":  # Python then Rust in one GPU-lock hold
        for kind in ("py", "rs"):
            bench(kind, Path(sys.argv[2]) / f"{kind}.json")
    else:
        bench(sys.argv[1], Path(sys.argv[2]))


def bench(kind, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".log")
    result = {"engine": kind, "requests": []}
    t0 = time.perf_counter()
    proc, log = start_engine(kind, log_path)
    tail = LogTail(log_path)
    try:
        while True:
            try:
                http("GET", "/version", timeout=2)
                break
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                if proc.poll() is not None:
                    raise RuntimeError("engine exited")
                time.sleep(0.05)
        result["ready_s"] = time.perf_counter() - t0
        q = query(MEDIUM[0], TSUKUYOMI)
        t = time.perf_counter()
        http("POST", f"/synthesis?speaker={TSUKUYOMI}", q)
        result["first_synthesis_s"] = time.perf_counter() - t
        result["start_to_first_audio_s"] = time.perf_counter() - t0
        print(f"ready {result['ready_s']:.2f}s, first synthesis {result['first_synthesis_s']:.2f}s", flush=True)
        for text in (MEDIUM[1], SHORT[0]):  # warm-up
            http("POST", f"/synthesis?speaker={TSUKUYOMI}", query(text, TSUKUYOMI))

        def run(cond, text, speaker, q, stream=False):
            tail.mark()
            t = time.perf_counter()
            first = None
            if stream:
                req = urllib.request.Request(BASE + f"/irodori/synthesis_stream?speaker={speaker}",
                                             data=json.dumps(q).encode(), method="POST",
                                             headers={"Content-Type": "application/json"})
                pcm = bytearray()
                with urllib.request.urlopen(req, timeout=600) as r:
                    header_seen = False
                    while True:
                        head = r.read(4)
                        if len(head) < 4:
                            break
                        n = int.from_bytes(head, "little")
                        err, n = n & 0x80000000, n & 0x7FFFFFFF
                        payload = r.read(n) if n else b""
                        if err:
                            raise RuntimeError(payload.decode("utf-8", "replace"))
                        if not header_seen:
                            header_seen = True
                            continue
                        if not payload:
                            break
                        if first is None:
                            first = (time.perf_counter() - t) * 1e3
                        pcm += payload
                seconds = len(pcm) / 2 / 48000
                wav = None
            else:
                wav = http("POST", f"/synthesis?speaker={speaker}", q)
                seconds = (len(wav) - 44) / 2 / 48000
            wall = (time.perf_counter() - t) * 1e3
            stages, info = parse_stages(kind, tail.new())
            rec = {"cond": cond, "text": text, "speaker": speaker, "wall_ms": round(wall, 2), "audio_s": round(seconds, 3),
                   "first_audio_ms": None if first is None else round(first, 2), "stages": stages, **info}
            result["requests"].append(rec)
            print(f"{cond:10s} {wall:8.1f} ms  {seconds:5.2f}s  {text[:16]}", flush=True)
            return wav

        for rnd in range(ROUNDS):
            for cond, texts in (("short", SHORT), ("medium", MEDIUM), ("long", LONG)):
                for text in texts:
                    run(cond, text, TSUKUYOMI, query(text, TSUKUYOMI))
            for text in MEDIUM:
                run("no_speaker", text, NO_SPEAKER, query(text, NO_SPEAKER))
            for text in REPLIES:
                run("reply", text, TSUKUYOMI, query(text, TSUKUYOMI))
            prev_wav, prev_text = None, None
            for text in CHAIN:
                extra = {} if prev_wav is None else {"irodori_context_audio": data_url(prev_wav), "irodori_prev_text": prev_text}
                prev_wav = run("chain", text, TSUKUYOMI, query(text, TSUKUYOMI, **extra))
                prev_text = text
            prev_wav, prev_text = None, None
            for i, text in enumerate(CHAIN):
                extra = {} if prev_wav is None else {"irodori_context_audio": data_url(prev_wav), "irodori_prev_text": prev_text}
                if i + 1 < len(CHAIN):
                    extra["irodori_next_text"] = CHAIN[i + 1]
                prev_wav = run("lookahead", text, TSUKUYOMI, query(text, TSUKUYOMI, **extra))
                prev_text = text
            for text in MEDIUM:
                run("caption", text, TSUKUYOMI, query(text, TSUKUYOMI, irodori_caption=CAPTION))
            ref = (HERE / "results/line1.py.wav").read_bytes()
            for text in MEDIUM[:2]:
                run("reference", text, NO_SPEAKER, query(text, NO_SPEAKER, irodori_reference_audio=data_url(ref)))
            for cond, texts in (("stream_m", MEDIUM), ("stream_l", LONG)):
                for text in texts:
                    run(cond, text, TSUKUYOMI, query(text, TSUKUYOMI), stream=True)
    finally:
        stop_engine(proc)
        log.close()
    result["total_s"] = time.perf_counter() - t0
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
