"""The same few hostile-input cases against the Python editor_engine on 50134, for comparison.
Only cases that write nothing: no /irodori/settings, no dictionary edits.

    python -I -X utf8 py_robust.py --out py/robust.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robust  # noqa: E402
from lg_common import base_query, call  # noqa: E402

SAFE = ["text 257 chars", "steps 1000 (max)", "context: WAV data length lies (2 GB)", "reference at 44105 Hz",
        "raw: 300 idle connections", "stalled uploads x8", "FATAL reference WAV with sample rate 0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    robust.PORT = 50134
    out = []
    for name, expect, fn in robust.CASES:
        if not any(name.startswith(s) for s in SAFE):
            continue
        t = time.time()
        try:
            r = fn()
            res = robust.summary(r)
            if r.get("note"):
                res["note"] = r["note"]
        except Exception as e:  # noqa: BLE001
            res = {"exception": f"{type(e).__name__}: {e}"[:300]}
        res["health"] = robust.healthy(full=True)
        res.update(name=name, unix=round(t, 1))
        out.append(res)
        print(json.dumps(res, ensure_ascii=False)[:900], flush=True)
    q = base_query("はい。")
    q["irodori_steps"] = 100
    r = call(50134, "POST", "/synthesis?speaker=1642890289", q, raw=True, timeout=120)
    out.append({"name": "steps 100", "status": r["status"], "ms": round(r["ms"])})
    print(out[-1])
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
