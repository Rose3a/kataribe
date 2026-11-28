"""Request validation of the merged engine on 50133 (own settings copy): out-of-range / unknown fields must be
refused like the Python engine (422 with a detail list), valid queries must still synthesise.

    python -I -X utf8 load/validation_merged.py OUT.json
"""
import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:50133"


def call(method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read()
            return r.status, raw, (time.time() - t) * 1e3
    except urllib.error.HTTPError as e:
        return e.code, e.read(), (time.time() - t) * 1e3


def main():
    status, raw, _ = call("POST", "/audio_query?speaker=0&text=" + urllib.parse.quote("検査の文です。"))
    assert status == 200, (status, raw[:200])
    base = json.loads(raw)
    cases = [
        ("valid", {}, 200),
        ("irodori_steps=200", {"irodori_steps": 200}, 422),
        ("irodori_steps=2.5", {"irodori_steps": 2.5}, 422),
        ("irodori_steps=70 (TensorRT adaLN max 64)", {"irodori_steps": 70}, 400),
        ("irodori_steps=64", {"irodori_steps": 64}, 200),
        ("speedScale=10", {"speedScale": 10}, 422),
        ("speedScale=0.05", {"speedScale": 0.05}, 422),
        ("speedScale=1.25", {"speedScale": 1.25}, 200),
        ("irodori_seconds=100", {"irodori_seconds": 100}, 422),
        ("irodori_seconds=0.01", {"irodori_seconds": 0.01}, 422),
        ("irodori_seconds=null", {"irodori_seconds": None}, 200),
        ("irodori_schedule=cosine", {"irodori_schedule": "cosine"}, 422),
        ("irodori_schedule=linear", {"irodori_schedule": "linear"}, 200),
        ("irodori_foo (unknown)", {"irodori_foo": 1}, 422),
        ("irodoriSeed (camelCase)", {"irodoriSeed": 1}, 422),
        ("irodori_seed=-1", {"irodori_seed": -1}, 422),
        ("irodori_caption 2001 chars", {"irodori_caption": "あ" * 2001}, 422),
        ("irodori_cfg_text=25", {"irodori_cfg_text": 25}, 422),
        ("irodori_cfg_text='3'", {"irodori_cfg_text": "3"}, 422),
    ]
    out = []
    for name, patch, expect in cases:
        q = dict(base)
        q.update(patch)
        status, raw, ms = call("POST", "/synthesis?speaker=0", q)
        detail = None
        if status != 200:
            try:
                detail = json.loads(raw).get("detail")
            except Exception:  # noqa: BLE001
                detail = raw[:200].decode("utf-8", "replace")
        ok = status == expect
        out.append({"name": name, "status": status, "expect": expect, "pass": ok, "ms": round(ms, 1), "detail": detail})
        print(f"{'OK ' if ok else 'NG '} {name}: {status} (expect {expect}) {json.dumps(detail, ensure_ascii=False)[:160] if detail else ''}")
    # streaming endpoint: a bad query is refused before the stream starts
    q = dict(base)
    q["speedScale"] = 10
    status, raw, _ = call("POST", "/irodori/synthesis_stream?speaker=0", q)
    out.append({"name": "stream speedScale=10", "status": status, "expect": 422, "pass": status == 422})
    print(f"{'OK ' if status == 422 else 'NG '} stream speedScale=10: {status}")
    # settings that would break every later request
    for name, body, expect in [("default_steps=0", {"default_steps": 0}, 400), ("default_steps=65", {"default_steps": 65}, 400),
                               ("seed=-5", {"seed": -5}, 400)]:
        status, raw, _ = call("POST", "/irodori/settings", body)
        out.append({"name": "settings " + name, "status": status, "expect": expect, "pass": status == expect,
                    "detail": raw[:200].decode("utf-8", "replace")})
        print(f"{'OK ' if status == expect else 'NG '} settings {name}: {status} {raw[:120].decode('utf-8', 'replace')}")
    status, _, _ = call("GET", "/version")
    print("version after:", status)
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("passed", sum(1 for o in out if o["pass"]), "/", len(out))


if __name__ == "__main__":
    import urllib.parse  # noqa: F401
    main()
