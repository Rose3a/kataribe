"""Robustness / hostile-input checks against the Rust engine on 50133 (own settings + dictionary only).

    python -I -X utf8 robust.py --port 50133 --out rs/robust.json [--only NAME,...] [--skip-fatal]

After every case: GET /version must answer within 5 s, and every few cases a short synthesis must still work.
The cases that can wedge the server (stalled clients, the rate-0 WAV) run last.
"""
import argparse
import base64
import json
import math
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lg_common import base_query, call, data_url, make_wav, qpath, sha, stream, wav_info  # noqa: E402
from loadgen import LONG  # noqa: E402

PORT = 50133
STYLE = 1642890289
results = []


def server_proc(port):
    for c in psutil.net_connections(kind="tcp"):
        if c.laddr and c.laddr.port == port and c.status == psutil.CONN_LISTEN:
            return psutil.Process(c.pid)
    return None


def mem(p):
    try:
        mi = p.memory_info()
        return {"commit_mb": round(mi.private / 2 ** 20), "wset_mb": round(mi.wset / 2 ** 20), "threads": p.num_threads()}
    except psutil.Error:
        return {"dead": True}


def q(text="テストです。", **kw):
    d = base_query(text)
    d["irodori_seed"] = 77
    d.update(kw)
    return d


def synth(body, speaker=STYLE, timeout=120, extra_path=""):
    path = f"/synthesis?speaker={speaker}" if speaker is not None else "/synthesis"
    return call(PORT, "POST", path + extra_path, body, raw=True, timeout=timeout)


def summary(r):
    out = {"status": r.get("status"), "ms": round(r.get("ms", 0), 1)}
    if r.get("error"):
        out["transport"] = r["error"][:160]
    b = r.get("body") or b""
    if r.get("status") == 200 and b[:4] == b"RIFF":
        try:
            rate, ch, w, pcm = wav_info(b)
            import numpy as np
            x = np.frombuffer(pcm, dtype=np.int16)
            out["wav"] = {"seconds": round(len(x) / rate, 2), "peak": int(np.abs(x).max()) if len(x) else 0}
        except Exception as e:  # noqa: BLE001
            out["wav"] = f"unreadable: {e}"
    elif b:
        try:
            out["detail"] = json.loads(b).get("detail") if b[:1] == b"{" else b[:160].decode("utf-8", "replace")
            if isinstance(out["detail"], str):
                out["detail"] = out["detail"][:200]
        except Exception:  # noqa: BLE001
            out["detail"] = b[:160].decode("utf-8", "replace")
    out["json_error"] = (r.get("status") or 0) >= 400 and b[:1] == b"{"
    return out


def healthy(full=False):
    v = call(PORT, "GET", "/version", timeout=5)
    h = {"version_ok": v["status"] == 200, "version_ms": round(v["ms"], 1)}
    if full and h["version_ok"]:
        s = synth(q("はい。"), timeout=60)
        h["synth_ok"] = s["status"] == 200
        h["synth_ms"] = round(s["ms"], 1)
    return h


def case(name, expect):
    def deco(fn):
        CASES.append((name, expect, fn))
        return fn
    return deco


CASES = []


def wav_raw(pcm_bytes, rate=48000, ch=1, bits=16, fmt=1, byte_rate=None, block=None, data_len=None, riff_len=None):
    block = block if block is not None else ch * max(bits // 8, 1)
    byte_rate = byte_rate if byte_rate is not None else rate * block
    fmtc = struct.pack("<HHIIHH", fmt, ch, rate, byte_rate, block, bits)
    data_len = len(pcm_bytes) if data_len is None else data_len
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmtc)) + fmtc + b"data" + struct.pack("<I", data_len) + pcm_bytes
    return b"RIFF" + struct.pack("<I", len(body) if riff_len is None else riff_len) + body


def sine(seconds, rate=48000, amp=0.3):
    import numpy as np
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * math.pi * 220 * t)).astype("float32")


def pcm16(x):
    import numpy as np
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


# ------------------------------------------------------------------ request / JSON level
@case("bad JSON", "4xx")
def _():
    return call(PORT, "POST", f"/synthesis?speaker={STYLE}", b"{not json", raw=True)


@case("JSON array body", "4xx")
def _():
    return synth([1, 2, 3])


@case("JSON string body", "4xx")
def _():
    return synth("hello")


@case("empty body", "4xx")
def _():
    return call(PORT, "POST", f"/synthesis?speaker={STYLE}", b"", raw=True)


@case("missing speaker", "4xx")
def _():
    return synth(q(), speaker=None)


@case("speaker=abc", "4xx")
def _():
    return call(PORT, "POST", "/synthesis?speaker=abc", q(), raw=True)


@case("unknown speaker 99999", "4xx")
def _():
    return synth(q(), speaker=99999)


@case("speaker 2^70", "4xx")
def _():
    return synth(q(), speaker=2 ** 70)


@case("text empty", "4xx")
def _():
    return synth(q("", kana=""))


@case("text whitespace only", "4xx")
def _():
    return synth(q(" 　\n\t "))


@case("text emoji only", "any")
def _():
    return synth(q("😀😀😀"))


@case("text acting tag only", "any")
def _():
    return synth(q("[laughing]"))


@case("text control chars", "any")
def _():
    return synth(q("\u0000\u0007あ\u001b[31mい‮う"))


@case("text 256 chars (limit)", "200")
def _():
    return synth(q(("あいうえおかきくけこ" * 26)[:256]))


@case("text 257 chars", "4xx")
def _():
    return synth(q(("あいうえおかきくけこ" * 26)[:257]))


@case("text 100k chars", "4xx")
def _():
    return synth(q("あ" * 100_000))


@case("irodori_text number", "4xx")
def _():
    return synth(q(irodori_text=123, kana=456))


@case("lone surrogate escape", "any")
def _():
    body = b'{"irodori_text": "\ud800abc", "kana": "x", "irodori_seed": 77}'
    return call(PORT, "POST", f"/synthesis?speaker={STYLE}", body, raw=True)


@case("steps 'abc'", "4xx")
def _():
    return synth(q(irodori_steps="abc"))


@case("steps 0", "4xx")
def _():
    return synth(q(irodori_steps=0))


@case("steps [] (wrong type)", "4xx")
def _():
    return synth(q(irodori_steps=[]))


@case("steps 1000 (max)", "200")
def _():
    return synth(q(irodori_steps=1000), timeout=300)


@case("cfg_text 21", "4xx")
def _():
    return synth(q(irodori_cfg_text=21))


@case("seed 'x'", "4xx")
def _():
    return synth(q(irodori_seed="x"))


@case("seed 2^63", "any")
def _():
    return synth(q(irodori_seed=2 ** 63))


@case("seed -1", "any")
def _():
    return synth(q(irodori_seed=-1))


@case("seconds -5", "any")
def _():
    return synth(q(irodori_seconds=-5))


@case("seconds 1e9", "any")
def _():
    return synth(q(irodori_seconds=1e9))


@case("speedScale 0", "any")
def _():
    return synth(q(speedScale=0))


@case("speedScale -1", "any")
def _():
    return synth(q(speedScale=-1))


@case("speedScale 1e300", "any")
def _():
    return synth(q(speedScale=1e300))


@case("number 1e400 (out of range)", "4xx")
def _():
    body = json.dumps(q()).replace('"irodori_seed": 77', '"irodori_seed": 77, "speedScale": 1e400').encode()
    return call(PORT, "POST", f"/synthesis?speaker={STYLE}", body, raw=True)


@case("english_reading bogus", "4xx")
def _():
    return synth(q(irodori_english_reading="bogus"))


@case("additional speakers x4", "4xx")
def _():
    return synth(q(irodori_additional_speakers=[{"style_id": 0}] * 4))


@case("additional speaker style_id 'x'", "4xx")
def _():
    return synth(q(irodori_additional_speakers=[{"style_id": "x"}]))


@case("caption 20k chars", "any")
def _():
    return synth(q(irodori_caption="明るい声で" * 4000), timeout=120)


@case("next_text 2 MB", "any")
def _():
    return synth(q(irodori_next_text="い" * 700_000), timeout=120)


@case("prev_text 2 MB (no context)", "any")
def _():
    return synth(q(irodori_prev_text="う" * 700_000), timeout=120)


@case("body 17 MB", "4xx")
def _():
    body = json.dumps(q(irodori_caption="x" * (17 * 2 ** 20))).encode()
    return call(PORT, "POST", f"/synthesis?speaker={STYLE}", body, raw=True)


# ------------------------------------------------------------------ audio inputs
@case("reference: not a data URL", "4xx")
def _():
    return synth(q(irodori_reference_audio={"dataUrl": "hello"}))


@case("reference: bad base64", "4xx")
def _():
    return synth(q(irodori_reference_audio={"dataUrl": "data:audio/wav;base64,@@@@"}))


@case("reference: base64 of text", "4xx")
def _():
    return synth(q(irodori_reference_audio=data_url(b"this is not audio at all" * 100)))


@case("reference: valid 3 s WAV", "200")
def _():
    return synth(q(irodori_reference_audio=data_url(make_wav(pcm16(sine(3.0))))))


@case("reference: 11 MB", "4xx")
def _():
    return synth(q(irodori_reference_audio=data_url(b"\0" * (11 * 2 ** 20))))


@case("context: not a data URL", "4xx")
def _():
    return synth(q(irodori_context_audio={"dataUrl": "x"}))


@case("context: dataUrl is a number", "4xx")
def _():
    return synth(q(irodori_context_audio={"dataUrl": 5}))


@case("context: garbage bytes", "4xx")
def _():
    return synth(q(irodori_context_audio=data_url(b"\x00\x01garbage" * 1000)))


@case("context: WAV with 0 samples", "4xx")
def _():
    return synth(q(irodori_context_audio=data_url(make_wav(b""))))


@case("context: WAV 1 sample", "any")
def _():
    return synth(q(irodori_context_audio=data_url(make_wav(b"\x10\x00"))))


@case("context: WAV 16-bit rate 0", "4xx")
def _():
    return synth(q(irodori_context_audio=data_url(wav_raw(pcm16(sine(1.0)), rate=0))))


@case("context: 8-bit WAV", "any")
def _():
    import numpy as np
    x = ((sine(2.0) * 127) + 128).astype(np.uint8).tobytes()
    return synth(q(irodori_context_audio=data_url(wav_raw(x, bits=8))))


@case("context: 24-bit WAV", "any")
def _():
    import numpy as np
    x = (sine(2.0) * 8388607).astype(np.int32)
    b = b"".join(int(v).to_bytes(4, "little", signed=True)[:3] for v in x[:96000])
    return synth(q(irodori_context_audio=data_url(wav_raw(b, bits=24))))


@case("context: float32 WAV", "any")
def _():
    return synth(q(irodori_context_audio=data_url(wav_raw(sine(2.0).tobytes(), bits=32, fmt=3))))


@case("context: stereo 16-bit WAV", "any")
def _():
    import numpy as np
    x = pcm16(np.repeat(sine(2.0), 2))
    return synth(q(irodori_context_audio=data_url(wav_raw(x, ch=2))))


@case("context: 8 kHz WAV", "any")
def _():
    return synth(q(irodori_context_audio=data_url(make_wav(pcm16(sine(2.0, 8000)), rate=8000))))


@case("context: WAV data length lies (2 GB)", "any")
def _():
    return synth(q(irodori_context_audio=data_url(wav_raw(pcm16(sine(1.0)), data_len=0x7FFFFFF0))))


@case("context: truncated WAV header", "4xx")
def _():
    return synth(q(irodori_context_audio=data_url(make_wav(pcm16(sine(1.0)))[:30])))


@case("context: 10 MB WAV (~109 s)", "any")
def _():
    n = (10 * 2 ** 20 - 44) // 2
    x = pcm16(sine(n / 48000))[: n * 2]
    return synth(q(irodori_context_audio=data_url(make_wav(x))), timeout=180)


@case("context: 10 MB + 1 KB", "4xx")
def _():
    n = (10 * 2 ** 20 + 1024) // 2
    return synth(q(irodori_context_audio=data_url(make_wav(b"\0\0" * n))))


@case("context: MP3-looking garbage", "4xx")
def _():
    return synth(q(irodori_context_audio=data_url(b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\xff\xfb" * 5000, "audio/mpeg")))


# ------------------------------------------------------------------ other endpoints
@case("connect_waves: []", "4xx")
def _():
    return call(PORT, "POST", "/connect_waves", [], raw=True)


@case("connect_waves: not base64", "4xx")
def _():
    return call(PORT, "POST", "/connect_waves", ["@@@"], raw=True)


@case("connect_waves: not a WAV", "4xx")
def _():
    return call(PORT, "POST", "/connect_waves", [base64.b64encode(b"hello").decode()], raw=True)


@case("connect_waves: stereo", "4xx")
def _():
    return call(PORT, "POST", "/connect_waves", [base64.b64encode(make_wav(b"\0\0\0\0" * 100, channels=2)).decode()], raw=True)


@case("connect_waves: rate mismatch", "4xx")
def _():
    a = base64.b64encode(make_wav(b"\0\0" * 100, rate=48000)).decode()
    b = base64.b64encode(make_wav(b"\0\0" * 100, rate=24000)).decode()
    return call(PORT, "POST", "/connect_waves", [a, b], raw=True)


@case("connect_waves: 8-bit", "any")
def _():
    return call(PORT, "POST", "/connect_waves", [base64.b64encode(wav_raw(b"\x80" * 1000, bits=8)).decode()], raw=True)


@case("connect_waves: 24-bit + float", "any")
def _():
    a = base64.b64encode(wav_raw(b"\0\0\x10" * 1000, bits=24)).decode()
    return call(PORT, "POST", "/connect_waves", [a], raw=True)


@case("tokenize: texts not a list", "4xx")
def _():
    return call(PORT, "POST", "/irodori/tokenize", {"texts": "abc"}, raw=True)


@case("tokenize: 21 texts", "4xx")
def _():
    return call(PORT, "POST", "/irodori/tokenize", {"texts": ["a"] * 21}, raw=True)


@case("user_dict_word: missing surface", "4xx")
def _():
    return call(PORT, "POST", "/user_dict_word?pronunciation=テスト", None, raw=True)


@case("user_dict_word: pronunciation hiragana/ascii", "4xx")
def _():
    return call(PORT, "POST", qpath("/user_dict_word", surface="試験", pronunciation="abc"), None, raw=True)


@case("user_dict_word: accent_type abc", "4xx")
def _():
    return call(PORT, "POST", qpath("/user_dict_word", surface="試験", pronunciation="シケン", accent_type="abc"), None, raw=True)


@case("PUT user_dict_word unknown uuid", "4xx")
def _():
    return call(PORT, "PUT", qpath("/user_dict_word/00000000-0000-0000-0000-000000000000", surface="試験",
                                   pronunciation="シケン", accent_type="1"), None, raw=True)


@case("DELETE user_dict_word unknown", "4xx")
def _():
    return call(PORT, "DELETE", "/user_dict_word/nope", None, raw=True)


@case("import_user_dict: invalid", "4xx")
def _():
    return call(PORT, "POST", "/import_user_dict", {"x": {"surface": 1}}, raw=True)


@case("settings: array", "4xx")
def _():
    return call(PORT, "POST", "/irodori/settings", [], raw=True)


@case("settings: backend cpu", "4xx")
def _():
    return call(PORT, "POST", "/irodori/settings", {"backend": "cpu"}, raw=True)


@case("settings: default_steps 0 then synth", "any")
def _():
    r = call(PORT, "POST", "/irodori/settings", {"default_steps": 0}, raw=True)
    s = synth(q("はい。"))
    call(PORT, "POST", "/irodori/settings", {"default_steps": 16}, raw=True)
    s["note"] = f"settings POST -> {r['status']}; synth with default_steps 0 -> {s['status']} {s['body'][:120]!r}"
    return s


@case("unknown path", "4xx")
def _():
    return call(PORT, "GET", "/nope", raw=True)


@case("resource path traversal", "4xx")
def _():
    return call(PORT, "GET", "/irodori/resource/..%2F..%2Fuser_dictionary.json", raw=True)


@case("POST with foreign Origin", "4xx")
def _():
    return call(PORT, "POST", f"/synthesis?speaker={STYLE}", q(), headers={"Origin": "http://evil.example"}, raw=True)


@case("POST with foreign Host (DNS rebinding)", "4xx")
def _():
    return call(PORT, "POST", f"/synthesis?speaker={STYLE}", q(), headers={"Host": "evil.example:50133"}, raw=True)


@case("percent-decoding: %e3 alone / %zz / trailing %", "any")
def _():
    return call(PORT, "POST", "/audio_query?text=%e3%zz%", None, raw=True)


# ------------------------------------------------------------------ raw sockets
def raw_send(data, read=True, timeout=10):
    s = socket.create_connection(("127.0.0.1", PORT), timeout=timeout)
    t = time.perf_counter()
    try:
        s.sendall(data)
        out = b""
        if read:
            try:
                while True:
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    out += chunk
                    if b"\r\n\r\n" in out and len(out) > 2000:
                        break
            except socket.timeout:
                out += b"<timeout>"
    finally:
        s.close()
    first = out.split(b"\r\n", 1)[0].decode("latin1")
    return {"status": int(first.split()[1]) if first.startswith("HTTP/") else None, "body": out[:300],
            "ms": (time.perf_counter() - t) * 1e3, "error": None if first.startswith("HTTP/") else f"raw reply {out[:80]!r}"}


@case("raw: garbage request line", "any")
def _():
    return raw_send(b"GARBAGE\r\n\r\n")


@case("raw: non-ASCII in header", "any")
def _():
    return raw_send(b"GET /version HTTP/1.1\r\nHost: 127.0.0.1\r\nX-A: \xe3\x81\x82\r\n\r\n")


@case("raw: chunked body", "200")
def _():
    body = json.dumps(q()).encode()
    chunked = b"%x\r\n" % len(body) + body + b"\r\n0\r\n\r\n"
    return raw_send(b"POST /synthesis?speaker=%d HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
                    b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n" % (STYLE, PORT) + chunked, timeout=60)


@case("raw: Expect 100-continue", "200")
def _():
    body = json.dumps(q()).encode()
    return raw_send(b"POST /synthesis?speaker=%d HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
                    b"Expect: 100-continue\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % (STYLE, PORT, len(body)) + body,
                    timeout=60)


@case("raw: 32 MB header line (server RAM)", "any")
def _():
    p = server_proc(PORT)
    before = mem(p)
    s = socket.create_connection(("127.0.0.1", PORT), timeout=30)
    s.sendall(b"GET /version HTTP/1.1\r\nX-Big: ")
    chunk = b"a" * 2 ** 20
    for _ in range(32):
        s.sendall(chunk)
    time.sleep(1.0)
    during = mem(p)
    s.close()
    time.sleep(1.0)
    return {"status": None, "body": b"", "ms": 0, "note": f"server before {before} during {during} after {mem(p)}"}


@case("raw: 300 idle connections", "any")
def _():
    p = server_proc(PORT)
    before = mem(p)
    socks = [socket.create_connection(("127.0.0.1", PORT), timeout=10) for _ in range(300)]
    time.sleep(1.5)
    during = mem(p)
    v = call(PORT, "GET", "/version", timeout=10)
    s = synth(q("はい。"), timeout=60)
    for x in socks:
        x.close()
    time.sleep(2.0)
    return {"status": s["status"], "body": b"", "ms": s["ms"],
            "note": f"threads before {before.get('threads')} with 300 idle sockets {during.get('threads')} "
                    f"after close {mem(p).get('threads')}; /version {v['status']} {v['ms']:.0f} ms"}


# ------------------------------------------------------------------ client disconnects
@case("disconnect mid-stream (after 1 frame)", "any")
def _():
    body = q(LONG[1])
    r = stream(PORT, f"/irodori/synthesis_stream?speaker={STYLE}", body, stop_after_frames=1)
    time.sleep(0.2)
    after = synth(q("はい。"), timeout=60)
    return {"status": after["status"], "body": b"", "ms": after["ms"],
            "note": f"stream closed after {r['frames']} frame(s) at {r['ms']:.0f} ms; next synth {after['status']} {after['ms']:.0f} ms"}


@case("disconnect right after sending /synthesis", "any")
def _():
    body = json.dumps(q(LONG[0])).encode()
    s = socket.create_connection(("127.0.0.1", PORT), timeout=10)
    s.sendall(b"POST /synthesis?speaker=%d HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
              b"Content-Length: %d\r\n\r\n" % (STYLE, PORT, len(body)) + body)
    s.close()
    time.sleep(0.1)
    after = synth(q("はい。"), timeout=60)
    return {"status": after["status"], "body": b"", "ms": after["ms"], "note": f"next synth waited {after['ms']:.0f} ms"}


@case("disconnect mid-upload", "any")
def _():
    s = socket.create_connection(("127.0.0.1", PORT), timeout=10)
    s.sendall(b"POST /synthesis?speaker=%d HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
              b"Content-Length: 1000000\r\n\r\n{\"kana\": \"" % (STYLE, PORT) + b"a" * 5000)
    s.close()
    time.sleep(0.3)
    return synth(q("はい。"), timeout=60)


# ------------------------------------------------------------------ concurrency on state
@case("concurrent user-dict edits (8 threads x 30 ops) + synthesis", "any")
def _():
    errors, keys, lock = [], {}, threading.Lock()
    stop = threading.Event()

    def editor(t):
        for i in range(30):
            surf = f"負荷語{t}x{i}"
            r = call(PORT, "POST", qpath("/user_dict_word", surface=surf, pronunciation="フカゴ", accent_type="1"), None)
            if r["status"] != 200:
                errors.append(("post", r["status"], r["body"][:100]))
                continue
            k = r["json"]
            r2 = call(PORT, "PUT", qpath(f"/user_dict_word/{k}", surface=surf, pronunciation="フカゴニ", accent_type="2"), None)
            if r2["status"] != 204:
                errors.append(("put", r2["status"], r2["body"][:100]))
            if i % 2:
                r3 = call(PORT, "DELETE", f"/user_dict_word/{k}", None)
                if r3["status"] != 204:
                    errors.append(("delete", r3["status"], r3["body"][:100]))
            else:
                with lock:
                    keys[k] = surf

    synth_status = []

    def synther():
        while not stop.is_set():
            r = synth(q("負荷語0x0と負荷語1x2を読みます。"), timeout=60)
            synth_status.append(r["status"])

    th = [threading.Thread(target=editor, args=(t,)) for t in range(8)]
    sy = [threading.Thread(target=synther) for _ in range(2)]
    t0 = time.perf_counter()
    for x in th + sy:
        x.start()
    for x in th:
        x.join()
    stop.set()
    for x in sy:
        x.join()
    got = call(PORT, "GET", "/user_dict")["json"] or {}
    disk = json.loads(Path(__file__).resolve().parent.joinpath("user_dictionary.json").read_text(encoding="utf-8"))
    ours = {k: v for k, v in got.items() if str(v.get("surface", "")).startswith(("負荷語", "ﾌｶｺﾞ"))}
    ok_keys = set(ours) == set(keys)
    pron_ok = all(v.get("pronunciation") == "フカゴニ" for v in ours.values())
    # clean up
    for k in list(ours):
        call(PORT, "DELETE", f"/user_dict_word/{k}", None)
    return {"status": 200 if not errors and ok_keys and pron_ok and got == disk else 500, "body": b"",
            "ms": (time.perf_counter() - t0) * 1e3,
            "note": f"errors {len(errors)} {errors[:3]}; expected keys {len(keys)} got {len(ours)} same={ok_keys}; "
                    f"all updated={pron_ok}; GET == file on disk: {got == disk}; synth during edits {len(synth_status)} "
                    f"statuses {sorted(set(synth_status))}"}


@case("concurrent settings POSTs (8 x 20) during synthesis", "any")
def _():
    errs = []

    def poster(t):
        for i in range(20):
            r = call(PORT, "POST", "/irodori/settings", {"acting_tags": bool((t + i) % 2), "audio_cache_mb": 25 + t}, raw=True)
            if r["status"] != 200:
                errs.append(r["status"])

    th = [threading.Thread(target=poster, args=(t,)) for t in range(8)]
    s_th = threading.Thread(target=lambda: errs.extend([] if synth(q("設定を変えながら読みます。"))["status"] == 200 else ["synth"]))
    for x in th + [s_th]:
        x.start()
    for x in th + [s_th]:
        x.join()
    call(PORT, "POST", "/irodori/settings", {"acting_tags": True, "audio_cache_mb": 25}, raw=True)
    path = Path(__file__).resolve().parent / "rust-settings.json"
    valid = True
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        valid = False
    return {"status": 200 if not errs and valid else 500, "body": b"", "ms": 0,
            "note": f"errors {errs[:5]}; settings file valid JSON: {valid}"}


# ------------------------------------------------------------------ resources
@case("adaLN cache: 40 distinct step counts (VRAM)", "any")
def _():
    p = server_proc(PORT)
    out = []
    for steps in range(20, 60):
        r = synth(q("はい。", irodori_steps=steps))
        out.append(r["status"])
    return {"status": 200 if set(out) == {200} else 500, "body": b"", "ms": 0,
            "note": f"statuses {sorted(set(out))}; server {mem(p)} (VRAM: see monitor CSV at this time)"}


@case("reference at 44105 Hz (resampler kernel size)", "any")
def _():
    p = server_proc(PORT)
    peak = {"commit": 0}
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            try:
                peak["commit"] = max(peak["commit"], p.memory_info().private / 2 ** 20)
            except psutil.Error:
                pass
            time.sleep(0.02)

    before = mem(p)
    th = threading.Thread(target=poll)
    th.start()
    r = synth(q(irodori_reference_audio=data_url(wav_raw(pcm16(sine(2.0, 44105)), rate=44105))), timeout=300)
    stop.set()
    th.join()
    r["note"] = f"commit before {before.get('commit_mb')} MB, peak {peak['commit']:.0f} MB during the request"
    return r


# ------------------------------------------------------------------ wedge candidates (last)
@case("stalled uploads x8 (slow body) vs /version", "any")
def _():
    socks = []
    for _ in range(8):
        s = socket.create_connection(("127.0.0.1", PORT), timeout=60)
        s.sendall(b"POST /synthesis?speaker=%d HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
                  b"Content-Length: 100000\r\n\r\n{\"kana\":" % (STYLE, PORT))
        socks.append(s)
    time.sleep(1.0)
    v = call(PORT, "GET", "/version", timeout=15)
    for s in socks:
        s.close()
    time.sleep(0.5)
    v2 = call(PORT, "GET", "/version", timeout=15)
    return {"status": v2["status"], "body": b"", "ms": v["ms"],
            "note": f"/version while 8 uploads stall: status {v['status']} after {v['ms']:.0f} ms "
                    f"({v.get('error', '')}); after closing them: {v2['status']} {v2['ms']:.0f} ms"}


@case("stream client that never reads vs. other synthesis", "any")
def _():
    s = socket.create_connection(("127.0.0.1", PORT), timeout=120)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    body = json.dumps(q(LONG[0] + LONG[1][:40], irodori_seed=9)).encode()
    s.sendall(b"POST /irodori/synthesis_stream?speaker=%d HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
              b"Content-Length: %d\r\n\r\n" % (STYLE, PORT, len(body)) + body)
    time.sleep(3.0)
    other = synth(q("はい。"), timeout=20)
    v = call(PORT, "GET", "/version", timeout=10)
    t = time.perf_counter()
    s.close()
    time.sleep(0.5)
    after = synth(q("はい。"), timeout=60)
    return {"status": after["status"], "body": b"", "ms": other["ms"],
            "note": f"other /synthesis while the stream is not read: status {other['status']} after {other['ms']:.0f} ms "
                    f"({other.get('error', '')}); /version {v['status']} {v['ms']:.0f} ms; after closing the stalled "
                    f"client: synth {after['status']} {after['ms']:.0f} ms"}


@case("FATAL reference WAV with sample rate 0", "fatal")
def _():
    r = synth(q(irodori_reference_audio=data_url(wav_raw(pcm16(sine(1.0)), rate=0))), timeout=60)
    first = summary(r)
    follow = []
    for i in range(10):
        s = synth(q("はい。"), timeout=15)
        v = call(PORT, "GET", "/version", timeout=5)
        follow.append((s["status"], round(s["ms"]), v["status"], round(v["ms"])))
    return {"status": r["status"], "body": r["body"], "ms": r["ms"],
            "note": f"rate-0 reference -> {first}; then 10x (synth status, ms, /version status, ms): {follow}"}


def main():
    global PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=50133)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-fatal", action="store_true")
    a = ap.parse_args()
    PORT = a.port
    assert PORT == 50133
    only = [x.strip() for x in a.only.split(",") if x.strip()]
    for i, (name, expect, fn) in enumerate(CASES):
        if only and not any(o in name for o in only):
            continue
        if a.skip_fatal and expect == "fatal":
            continue
        t = time.time()
        try:
            r = fn()
            res = summary(r)
            if r.get("note"):
                res["note"] = r["note"]
        except Exception as e:  # noqa: BLE001
            res = {"exception": f"{type(e).__name__}: {e}"[:300]}
        st = res.get("status")
        if expect == "4xx":
            res["pass"] = st is not None and 400 <= st < 500 and res.get("json_error", False)
        elif expect == "200":
            res["pass"] = st == 200
        else:
            res["pass"] = None
        res["health"] = healthy(full=(i % 5 == 0) or expect != "4xx")
        res.update(name=name, expect=expect, unix=round(t, 1))
        results.append(res)
        print(json.dumps(res, ensure_ascii=False)[:900], flush=True)
        Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
