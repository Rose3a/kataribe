"""Context store (LRU 64) check on the Rust engine: a continuation whose previous line is still in the store
uses the stored latent; after 64+ newer outputs it is re-encoded (watermarked) instead.

    python -I -X utf8 lru_test.py --port 50133
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lg_common import base_query, call, data_url, qpath, sha, wav_info  # noqa: E402

STYLE = 1642890289


def synth(port, text, seed, ctx=None, prev=None):
    q = base_query(text)
    q["irodori_seed"] = seed
    if ctx is not None:
        q["irodori_context_audio"] = data_url(ctx)
        q["irodori_prev_text"] = prev
    r = call(port, "POST", qpath("/synthesis", speaker=STYLE), q, raw=True, timeout=120)
    assert r["status"] == 200, r["body"][:200]
    return r["body"], r["ms"]


def last_logs(port, n=3):
    return (call(port, "GET", "/irodori/settings")["json"] or {}).get("logs", [])[-n:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=50133)
    a = ap.parse_args()
    p = a.port
    line1, _ = synth(p, "それでは、会議を始めます。", 101)
    hit, ms_hit = synth(p, "まず最初に、報告をお願いします。", 102, line1, "それでは、会議を始めます。")
    log_hit = [l for l in last_logs(p, 6) if "encoded it again" in l]
    for i in range(70):
        synth(p, f"埋め草の行、その{i}です。", 200 + i)
    miss, ms_miss = synth(p, "まず最初に、報告をお願いします。", 102, line1, "それでは、会議を始めます。")
    log_miss = [l for l in last_logs(p, 6) if "encoded it again" in l]
    out = {"hit_ms": round(ms_hit), "hit_reencoded_log": bool(log_hit), "after_70_newer_ms": round(ms_miss),
           "after_70_reencoded_log": bool(log_miss), "same_output": sha(wav_info(hit)[3]) == sha(wav_info(miss)[3])}
    print(json.dumps(out, ensure_ascii=False))
    Path(__file__).resolve().parent.joinpath("rs", "lru.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
