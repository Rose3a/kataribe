"""Idle release / low-VRAM behaviour of the Rust engine (port 50133 only: it POSTs /irodori/settings,
which writes the test's own KATARIBE_SETTINGS file).  Prints unix timestamps to line up with monitor.py's CSV.

    python -I -X utf8 idle_test.py --port 50133 --out rs/idle.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lg_common import base_query, call, qpath, sha, wav_info  # noqa: E402
from loadgen import LONG, MEDIUM  # noqa: E402

STYLE = 1642890289
events = []


def ev(name, **kw):
    e = {"unix": round(time.time(), 1), "event": name, **kw}
    events.append(e)
    print(json.dumps(e, ensure_ascii=False), flush=True)


def synth(port, text, seed=5005):
    q = base_query(text)
    q["irodori_seed"] = seed
    r = call(port, "POST", qpath("/synthesis", speaker=STYLE), q, raw=True)
    if r["status"] != 200:
        return r["ms"], None, r["body"][:200]
    return r["ms"], sha(wav_info(r["body"])[3]), None


def status(port):
    r = call(port, "GET", "/irodori/settings")
    j = r["json"] or {}
    return {"loaded": j.get("loaded"), "low_vram": (j.get("settings") or {}).get("low_vram"),
            "last_log": (j.get("logs") or [""])[-1][:100]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=50133)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = a.port
    assert p == 50133, "settings are only changed on the test's own Rust server"
    text = MEDIUM[0]
    # 1. normal mode: warm vs. right after the 5 s idle release
    ev("normal: warm-up", ms=synth(p, text)[0])
    for i in range(4):
        warm = synth(p, text)
        ev("normal: warm", ms=round(warm[0], 1), hash=warm[1])
    for i in range(3):
        time.sleep(8)
        ev("normal: idle 8 s done", **status(p))
        first = synth(p, text)
        second = synth(p, text)
        ev("normal: after idle release", first_ms=round(first[0], 1), second_ms=round(second[0], 1),
           same=first[1] == second[1])
    long_normal = synth(p, LONG[0], seed=5010)
    ev("normal: long text", ms=round(long_normal[0], 1), hash=long_normal[1])
    time.sleep(8)
    ev("normal: idle (VRAM after release)", **status(p))
    time.sleep(3)
    # 2. low VRAM on
    r = call(p, "POST", "/irodori/settings", {"low_vram": True})
    ev("low_vram -> true", status=r["status"], **status(p))
    time.sleep(3)
    ev("low_vram: plans dropped?", **status(p))
    first = synth(p, text)
    ev("low_vram: first synth (reload)", ms=round(first[0], 1), hash=first[1])
    second = synth(p, text)
    ev("low_vram: second synth", ms=round(second[0], 1), hash=second[1])
    long_low = synth(p, LONG[0], seed=5010)
    ev("low_vram: long text (chunked decode)", ms=round(long_low[0], 1), hash=long_low[1],
       same_as_normal=long_low[1] == long_normal[1])
    time.sleep(3)
    ev("low_vram: idle 3 s (scratch released after 1 s)", **status(p))
    time.sleep(31)
    ev("low_vram: idle 34 s (plans unloaded after 30 s)", **status(p))
    time.sleep(3)
    t = synth(p, text)
    ev("low_vram: synth after unload", ms=round(t[0], 1), hash=t[1])
    t2 = synth(p, text)
    ev("low_vram: next synth", ms=round(t2[0], 1))
    # tokenize while unloaded reports "fallback" like Python
    time.sleep(34)
    r = call(p, "POST", "/irodori/tokenize", {"texts": ["テストです。"]})
    ev("low_vram: tokenize while unloaded", source=(r["json"] or {}).get("source"), **status(p))
    # 3. repeated load/unload cycles: does VRAM / RAM come back each time?
    for i in range(5):
        r1 = call(p, "POST", "/irodori/settings", {"low_vram": False})
        a1 = synth(p, text)
        r2 = call(p, "POST", "/irodori/settings", {"low_vram": True})
        a2 = synth(p, text)
        ev(f"toggle cycle {i}", ms_normal=round(a1[0], 1), ms_low=round(a2[0], 1), s1=r1["status"], s2=r2["status"])
    time.sleep(3)
    ev("after 5 toggle cycles, low_vram idle 3 s", **status(p))
    r = call(p, "POST", "/irodori/settings", {"low_vram": False})
    ev("low_vram -> false", status=r["status"])
    t = synth(p, text)
    ev("normal again: synth", ms=round(t[0], 1))
    time.sleep(8)
    ev("normal again: idle 8 s", **status(p))
    Path(a.out).write_text(json.dumps(events, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
