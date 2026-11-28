"""Python が 422/400 で断る問い合わせを Rust に送ってみる（Rust だけ、短時間）。"""
import json, subprocess, sys, time, urllib.request, urllib.parse, urllib.error, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
RUST = HERE.parent
env = dict(os.environ, KATARIBE_SETTINGS=str(HERE / "rust-settings.json"), KATARIBE_USER_DICT=str(HERE / "user_dictionary.json"))
log = open(HERE / "runs" / "validation_engine.log", "wb")
p = subprocess.Popen([str(RUST / "target_bench/release/kataribe-rs.exe"), "serve", "plans", "50131"], cwd=RUST, env=env, stdout=log, stderr=subprocess.STDOUT)
base = "http://127.0.0.1:50131"
def call(path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), method="POST" if body is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            out, st = r.read(), r.status
    except urllib.error.HTTPError as e:
        out, st = e.read(), e.code
    return st, out, (time.perf_counter() - t) * 1e3
try:
    for _ in range(100):
        try:
            if call("/version")[0] == 200: break
        except Exception: time.sleep(0.2)
    st, q, _ = call("/audio_query?" + urllib.parse.urlencode({"text": "今日はいい天気ですね。", "speaker": 1642890289}), {})
    q = json.loads(q)
    cases = {"speedScale=10": {"speedScale": 10}, "speedScale=0.05": {"speedScale": 0.05}, "irodori_steps=200": {"irodori_steps": 200},
             "irodori_steps=2.5": {"irodori_steps": 2.5}, "irodori_seconds=100": {"irodori_seconds": 100}, "irodori_seconds=0.01": {"irodori_seconds": 0.01},
             "irodori_foo=1 (未知の項目)": {"irodori_foo": 1}, "irodori_schedule=cosine": {"irodori_schedule": "cosine"}}
    res = {}
    for name, extra in cases.items():
        st, out, ms = call("/synthesis?speaker=1642890289", {**q, "irodori_seed": 1001, **extra})
        res[name] = {"status": st, "ms": round(ms), "audio_s": round((len(out) - 44) / 96000, 2) if st == 200 else None,
                     "detail": None if st == 200 else out.decode("utf-8", "replace")[:200]}
        print(name, res[name], flush=True)
    (HERE / "validation.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
finally:
    subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
