"""Summarise bench/py.json and bench/rs.json (tools/speed_bench.py) into bench/summary.json and a text table.

Stages are mapped onto the same categories for both engines:
  cond     text encoder + duration (+ speaker / caption encoders)   py: tokenize_text+predict_duration   rs: text+dur
  audio_in reference / previous-line audio decode + codec encoder   py: prepare_reference               rs: audio_in
  sampling context K/V, adaLN, prefix, DiT x16 (both passes)       py: encode_prefix+sample_rf+unpatch  rs: kv+adaln+sample
  trim     lookahead cut, edge-silence checks                       py: lookahead_cut+edge_trim         rs: trim
  decode   codec decode                                             py: decode_latent                   rs: decode
  watermark SilentCipher                                            py: silentcipher_watermark          rs: watermark
  other    client wall - the above (HTTP, text cleanup / readings / split, request handling, WAV, waits)
"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BENCH = HERE / "bench"
CATS = ["cond", "audio_in", "sampling", "trim", "decode", "watermark"]
MAP = {
    "py": {"cond": ["tokenize_text", "predict_duration"], "audio_in": ["prepare_reference"],
           "sampling": ["encode_prefix", "sample_rf", "unpatchify_latent"], "trim": ["lookahead_cut", "edge_trim"],
           "decode": ["decode_latent"], "watermark": ["silentcipher_watermark"]},
    "rs": {"cond": ["text", "dur"], "audio_in": ["audio_in"], "sampling": ["kv", "adaln", "sample"],
           "trim": ["trim"], "decode": ["decode"], "watermark": ["watermark"]},
}
ORDER = ["short", "medium", "long", "no_speaker", "reply", "chain", "lookahead", "caption", "reference", "stream_m", "stream_l"]


def categorise(kind, rec):
    st = rec["stages"]
    cats = {c: sum(st.get(k, 0.0) for k in MAP[kind][c]) for c in CATS}
    cats["other"] = max(0.0, rec["wall_ms"] - sum(cats.values()))
    return cats


def summarise(kind, data):
    out = {"ready_s": data["ready_s"], "first_synthesis_s": data["first_synthesis_s"],
           "start_to_first_audio_s": data["start_to_first_audio_s"], "conds": {}}
    for cond in ORDER:
        all_recs = [r for r in data["requests"] if r["cond"] == cond]
        if not all_recs:
            continue
        # steady state: rounds 2..3 (round 1 includes one-time loads such as the caption plan or codec encoder)
        per_round = len(all_recs) // 3
        first_round, recs = all_recs[:per_round], all_recs[per_round:]
        cats = [categorise(kind, r) for r in recs]
        c = {
            "n": len(recs),
            "wall_median": statistics.median(r["wall_ms"] for r in recs),
            "wall_mean": statistics.fmean(r["wall_ms"] for r in recs),
            "wall_p90": sorted(r["wall_ms"] for r in recs)[max(0, int(len(recs) * 0.9) - 1)],
            "audio_median": statistics.median(r["audio_s"] for r in recs),
            "passes_mean": statistics.fmean(r.get("passes") or 0 for r in recs),
            "stages_mean": {k: statistics.fmean(x[k] for x in cats) for k in CATS + ["other"]},
            "raw_mean": {},
        }
        keys = sorted({k for r in recs for k in r["stages"]})
        c["raw_mean"] = {k: statistics.fmean(r["stages"].get(k, 0.0) for r in recs) for k in keys}
        firsts = [r["first_audio_ms"] for r in recs if r.get("first_audio_ms") is not None]
        if firsts:
            c["first_audio_median"] = statistics.median(firsts)
        c["first_round_wall_mean"] = statistics.fmean(r["wall_ms"] for r in first_round)
        c["first_round_max"] = max(r["wall_ms"] for r in first_round)
        c["lookahead_used"] = sum(1 for r in recs if r.get("lookahead"))
        c["prefix_used"] = sum(1 for r in recs if r.get("prefix"))
        out["conds"][cond] = c
    return out


def main():
    data = {k: json.loads((BENCH / f"{k}.json").read_text(encoding="utf-8")) for k in ("py", "rs")}
    summary = {k: summarise(k, v) for k, v in data.items()}
    (BENCH / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    p, r = summary["py"], summary["rs"]
    print(f"ready: py {p['ready_s']:.2f}s rs {r['ready_s']:.2f}s | first synthesis: py {p['first_synthesis_s']:.2f}s "
          f"rs {r['first_synthesis_s']:.2f}s | start->first audio: py {p['start_to_first_audio_s']:.2f}s rs {r['start_to_first_audio_s']:.2f}s")
    print(f"{'cond':11s} {'n':>3s} {'audio':>6s} {'py med':>8s} {'rs med':>8s} {'diff':>7s} {'ratio':>6s}  passes py/rs  look py/rs  prefix py/rs")
    for cond in ORDER:
        if cond not in p["conds"]:
            continue
        a, b = p["conds"][cond], r["conds"][cond]
        print(f"{cond:11s} {a['n']:3d} {a['audio_median']:6.2f} {a['wall_median']:8.1f} {b['wall_median']:8.1f} "
              f"{b['wall_median'] - a['wall_median']:7.1f} {b['wall_median'] / a['wall_median']:6.2f}  "
              f"{a['passes_mean']:.2f}/{b['passes_mean']:.2f}   {a['lookahead_used']}/{b['lookahead_used']}   {a['prefix_used']}/{b['prefix_used']}"
              + (f"  first audio {a['first_audio_median']:.0f}/{b['first_audio_median']:.0f}" if "first_audio_median" in a else ""))
    print("\nmean stage ms (py | rs):")
    for cond in ORDER:
        if cond not in p["conds"]:
            continue
        a, b = p["conds"][cond]["stages_mean"], r["conds"][cond]["stages_mean"]
        print(f"{cond:11s} " + "  ".join(f"{k}={a[k]:.1f}|{b[k]:.1f}" for k in CATS + ["other"]))


if __name__ == "__main__":
    sys.exit(main())
