"""Record the engine API answers of one running engine (Python editor_engine or `kataribe-rs serve`)
so two runs can be diffed.  Native client (no Origin header), so no session token is needed.

    python -I -X utf8 compare_api.py http://127.0.0.1:50125 OUT_DIR [--synth N]
    python -I -X utf8 compare_api.py --diff DIR_A DIR_B
"""
import base64
import io
import json
import sys
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path

TEXTS = [
    "こんにちは、今日はいい天気ですね。",
    "明日の会議は午後三時からです。資料を忘れずに持ってきてください。",
    "えっ、本当に？それはすごい！",
    "Rustで書き直したエンジンの試験です。",
]


def call(base, method, path, body=None, raw=False):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            out = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        out, status = e.read(), e.code
    ms = (time.perf_counter() - t) * 1e3
    if raw:
        return status, out, ms
    try:
        return status, json.loads(out) if out else None, ms
    except ValueError:
        return status, out.decode("utf-8", "replace"), ms


def wav_seconds(data):
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() / w.getframerate(), w.getframerate()


def record(base, out, synth):
    out.mkdir(parents=True, exist_ok=True)
    got = {}
    for path in ["/version", "/core_versions", "/speakers", "/supported_devices", "/user_dict",
                 "/engine_manifest", "/is_initialized_speaker?speaker=1"]:
        got["GET " + path] = call(base, "GET", path)[:2]
    speakers = got["GET /speakers"][1] or []
    for sp in speakers[:3]:
        path = "/speaker_info?speaker_uuid=" + sp["speaker_uuid"]
        status, info, _ = call(base, "GET", path)
        if isinstance(info, dict):  # icons and samples are large: keep their digests
            info = json.loads(json.dumps(info))
            for st in info.get("style_infos", []):
                for k in ("icon", "portrait"):
                    if isinstance(st.get(k), str):
                        st[k] = f"<{len(st[k])} chars>"
                st["voice_samples"] = [f"<{len(v)} chars>" for v in st.get("voice_samples", [])]
            if isinstance(info.get("portrait"), str):
                info["portrait"] = f"<{len(info['portrait'])} chars>"
        got["GET " + path] = [status, info]
    got["POST /irodori/tokenize"] = call(base, "POST", "/irodori/tokenize", {"texts": TEXTS})[:2]
    queries = []
    for text in TEXTS:
        status, q, _ = call(base, "POST", "/audio_query?" + urllib.parse.urlencode({"text": text, "speaker": 1}))
        got["POST /audio_query " + text] = [status, q]
        queries.append(q)
    timings = []
    style_ids = [st["id"] for sp in speakers for st in sp["styles"]][:synth]
    for sid in style_ids:
        for i, q in enumerate(queries):
            status, data, ms = call(base, "POST", f"/synthesis?speaker={sid}", q, raw=True)
            name = f"s{sid}_t{i}.wav"
            if status == 200:
                (out / name).write_bytes(data)
                sec, rate = wav_seconds(data)
                timings.append({"style": sid, "text": i, "ms": round(ms, 1), "seconds": round(sec, 3), "rate": rate})
            else:
                timings.append({"style": sid, "text": i, "status": status, "error": data.decode("utf-8", "replace")[:300]})
            print(timings[-1], flush=True)
    got["synthesis"] = timings
    (out / "api.json").write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")


def diff(a, b):
    ja = json.loads((Path(a) / "api.json").read_text(encoding="utf-8"))
    jb = json.loads((Path(b) / "api.json").read_text(encoding="utf-8"))
    for key in ja.keys() | jb.keys():
        if key == "synthesis":
            continue
        if ja.get(key) != jb.get(key):
            print("DIFF", key)
            print("  A:", json.dumps(ja.get(key), ensure_ascii=False)[:600])
            print("  B:", json.dumps(jb.get(key), ensure_ascii=False)[:600])
        else:
            print("same", key)
    import numpy as np

    def pcm(path):
        with wave.open(str(path)) as w:
            return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64)

    # style ids may differ between engines: pair the runs by position
    for o, t in zip(ja.get("synthesis", []), jb.get("synthesis", [])):
        line = (f"style {o['style']}/{t['style']} text {t['text']}: seconds {o.get('seconds')} vs {t.get('seconds')}, "
                f"ms {o.get('ms')} vs {t.get('ms')}")
        wa, wb = Path(a) / f"s{o['style']}_t{o['text']}.wav", Path(b) / f"s{t['style']}_t{t['text']}.wav"
        if wa.exists() and wb.exists():
            x, y = pcm(wa), pcm(wb)
            if len(x) == len(y):
                line += f", waveform rel diff {np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-9):.3f}"
            else:
                line += f", lengths {len(x)} vs {len(y)}"
        print(line)


if __name__ == "__main__":
    if sys.argv[1] == "--diff":
        diff(sys.argv[2], sys.argv[3])
    else:
        n = int(sys.argv[sys.argv.index("--synth") + 1]) if "--synth" in sys.argv else 2
        record(sys.argv[1].rstrip("/"), Path(sys.argv[2]), n)
