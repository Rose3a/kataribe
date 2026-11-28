"""Streaming and continuation check against a running engine (Python editor_engine or `kataribe-rs serve`).

    python -I -X utf8 stream_test.py http://127.0.0.1:50125 OUT_DIR [STYLE_ID]

1. /irodori/synthesis_stream: frames arrive before the end and the PCM equals /synthesis of the same query.
2. continuation: line 2 with irodori_context_audio = line 1 (made by this engine) and irodori_next_text lookahead.
3. continuation from audio this engine did not make (line 1 resampled, so the digest is new): re-encoded.
"""
import base64
import io
import json
import struct
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

base, out = sys.argv[1].rstrip("/"), Path(sys.argv[2])
style = int(sys.argv[3]) if len(sys.argv) > 3 else 1642890289
out.mkdir(parents=True, exist_ok=True)
LINES = ["今日はいい天気ですね。散歩にでも行きましょうか。", "うん、行こう。公園の桜がそろそろ咲いているはずだよ。",
         "それは楽しみです。お弁当も持っていきましょう。"]


def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=300)


def query(text, **extra):
    with post("/audio_query?" + urllib.parse.urlencode({"text": text, "speaker": style}), {}) as r:
        q = json.loads(r.read())
    q.update(extra)
    return q


def synth(q):
    t = time.perf_counter()
    with post(f"/synthesis?speaker={style}", q) as r:
        data = r.read()
    return data, (time.perf_counter() - t) * 1e3


def pcm(data):
    with wave.open(io.BytesIO(data)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def stream(q):
    t0 = time.perf_counter()
    frames, header, first_ms = [], None, None
    with post(f"/irodori/synthesis_stream?speaker={style}", q) as r:
        while True:
            head = r.read(4)
            if len(head) < 4:
                break
            (n,) = struct.unpack("<I", head)
            err, n = n & 0x80000000, n & 0x7FFFFFFF
            payload = r.read(n) if n else b""
            if err:
                raise RuntimeError(payload.decode("utf-8", "replace"))
            if header is None:
                header = json.loads(payload)
                continue
            if not payload:
                break
            if first_ms is None:
                first_ms = (time.perf_counter() - t0) * 1e3
            frames.append(payload)
    return header, frames, first_ms, (time.perf_counter() - t0) * 1e3


import urllib.parse  # noqa: E402

report = {}
q1 = query(LINES[0], irodori_next_text=LINES[1])
header, frames, first_ms, total_ms = stream(q1)
streamed = np.frombuffer(b"".join(frames), dtype=np.int16)
wav1, ms1 = synth(q1)
whole = pcm(wav1)
(out / "line1.wav").write_bytes(wav1)
report["stream"] = {"header": header, "frames": len(frames), "first_audio_ms": round(first_ms, 1),
                    "total_ms": round(total_ms, 1), "samples": len(streamed), "synthesis_samples": len(whole),
                    "identical_to_synthesis": bool(len(streamed) == len(whole) and np.array_equal(streamed, whole)),
                    "synthesis_ms": round(ms1, 1)}
print(json.dumps(report["stream"]), flush=True)

ctx = {"dataUrl": "data:audio/wav;base64," + base64.b64encode(wav1).decode()}
q2 = query(LINES[1], irodori_context_audio=ctx, irodori_prev_text=LINES[0], irodori_next_text=LINES[2])
wav2, ms2 = synth(q2)
(out / "line2_cont.wav").write_bytes(wav2)
q2b = query(LINES[1], irodori_next_text=LINES[2])
wav2b, ms2b = synth(q2b)
(out / "line2_alone.wav").write_bytes(wav2b)
report["continuation"] = {"seconds": len(pcm(wav2)) / 48000, "ms": round(ms2, 1),
                          "alone_seconds": len(pcm(wav2b)) / 48000, "alone_ms": round(ms2b, 1)}
print(json.dumps(report["continuation"]), flush=True)

# audio the engine has not seen: same line 1, 1 sample of silence added at the end -> new digest
x = pcm(wav1)
x = np.concatenate([x, np.zeros(1, np.int16)])
buf = io.BytesIO()
with wave.open(buf, "wb") as w:
    w.setnchannels(1), w.setsampwidth(2), w.setframerate(48000), w.writeframes(x.tobytes())
ctx2 = {"dataUrl": "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()}
q3 = query(LINES[1], irodori_context_audio=ctx2, irodori_prev_text=LINES[0], irodori_next_text=LINES[2])
wav3, ms3 = synth(q3)
(out / "line2_reencoded.wav").write_bytes(wav3)
report["reencoded"] = {"seconds": len(pcm(wav3)) / 48000, "ms": round(ms3, 1)}
print(json.dumps(report["reencoded"]), flush=True)
(out / "stream_test.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
