"""Shared helpers for the load / robustness tests (stdlib + numpy only).

Every request opens its own connection (like urllib), so one broken request never poisons another.
"""
import base64
import hashlib
import http.client
import io
import json
import struct
import time
import urllib.parse
import wave

HOST = "127.0.0.1"


def conn(port, timeout=600):
    return http.client.HTTPConnection(HOST, port, timeout=timeout)


def call(port, method, path, body=None, headers=None, timeout=600, raw=False):
    """-> dict(status, body, ms, headers) ; status None on a transport error."""
    data = None
    h = dict(headers or {})
    if body is not None:
        data = body if isinstance(body, (bytes, bytearray)) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        h.setdefault("Content-Type", "application/json")
    t = time.perf_counter()
    c = conn(port, timeout)
    try:
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        out = r.read()
        res = {"status": r.status, "body": out, "headers": dict(r.getheaders())}
    except Exception as e:  # noqa: BLE001
        res = {"status": None, "body": b"", "error": f"{type(e).__name__}: {e}", "headers": {}}
    finally:
        c.close()
    res["ms"] = (time.perf_counter() - t) * 1e3
    if not raw:
        try:
            res["json"] = json.loads(res["body"]) if res["body"] else None
        except ValueError:
            res["json"] = None
    return res


def stream(port, path, body, timeout=600, stop_after_frames=None):
    """POST a streaming synthesis; -> dict(status, header, pcm(bytes), frames, first_ms, ms, error, ended)."""
    t0 = time.perf_counter()
    c = conn(port, timeout)
    out = {"status": None, "header": None, "pcm": b"", "frames": 0, "first_ms": None, "error": None, "ended": False}
    try:
        c.request("POST", path, body=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        out["status"] = r.status
        if r.status != 200:
            out["error"] = r.read().decode("utf-8", "replace")[:500]
            return out
        chunks = []
        while True:
            head = r.read(4)
            if len(head) < 4:
                out["error"] = out["error"] or "stream ended without the empty end frame"
                break
            (n,) = struct.unpack("<I", head)
            err, n = n & 0x80000000, n & 0x7FFFFFFF
            payload = r.read(n) if n else b""
            if err:
                out["error"] = "server: " + payload.decode("utf-8", "replace")[:500]
                break
            if out["header"] is None:
                out["header"] = json.loads(payload)
                continue
            if not payload:
                out["ended"] = True
                break
            if out["first_ms"] is None:
                out["first_ms"] = (time.perf_counter() - t0) * 1e3
            chunks.append(payload)
            out["frames"] += 1
            if stop_after_frames is not None and out["frames"] >= stop_after_frames:
                break
        out["pcm"] = b"".join(chunks)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        c.close()
    out["ms"] = (time.perf_counter() - t0) * 1e3
    return out


def wav_info(data):
    """-> (rate, channels, sampwidth, pcm bytes) or raises."""
    if not data.startswith(b"RIFF") or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE")
    with wave.open(io.BytesIO(data)) as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())


def make_wav(pcm, rate=48000, channels=1, width=2):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def sha(b):
    return hashlib.sha256(b).hexdigest()[:16]


def data_url(wav, mime="audio/wav"):
    return {"dataUrl": f"data:{mime};base64," + base64.b64encode(wav).decode()}


def qpath(path, **params):
    return path + "?" + urllib.parse.urlencode(params)


def base_query(text):
    """What /audio_query returns (the Rust and Python engines both put the text into irodori_text)."""
    return {"accent_phrases": [], "speedScale": 1.0, "pitchScale": 0.0, "intonationScale": 1.0, "volumeScale": 1.0,
            "prePhonemeLength": 0.1, "postPhonemeLength": 0.1, "outputSamplingRate": 48000, "outputStereo": False,
            "kana": text, "irodori_text": text}


def pct(values, p):
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)
