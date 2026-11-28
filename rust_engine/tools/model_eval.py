"""A small reading / length check of one model on one running engine (Python editor_engine or `kataribe-rs serve`),
and the scoring of the recorded runs (Haas-ASR + jacer, like eval/judge.py). Two steps:

  synth (any python, needs only the standard library):
      python -I -X utf8 tools/model_eval.py synth URL RUN_DIR --items ITEMS_CSV [--n 60] [--seed 1001]
          [--speakers none,tsukuyomi] [--chain]
    Sentences: every k-th JSUT line of ITEMS_CSV (columns id,set,文,正解), the same ones for every run.
    RUN_DIR gets wav/*.wav and rows.jsonl (text, wav, speaker, seconds, ms). --chain also makes the sentences as one
    continued script (each line gets the previous line's audio as irodori_context_audio): the blockwise path.

  compare (stdlib only): python -I -X utf8 tools/model_eval.py compare RUN_A RUN_B
    Per condition: how many lines have the same length (seconds), the largest relative difference, and the
    Kana-CER of both when judged.json exists.

  judge (the haas_asr .venv, under the GPU lock):
      <haas_asr>/.venv/Scripts/python.exe -I -X utf8 tools/model_eval.py judge RUN_DIR... [--haas DIR]
    Writes RUN_DIR/judged.json: per condition the Kana-CER (errors / reference characters) and the lines with errors.
"""
import argparse
import base64
import csv
import io
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path

SPEAKER_IDS = {"none": 0, "tsukuyomi": 1642890289}


def call(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method="POST" if data is not None else "GET",
                                 headers={"Content-Type": "application/json"} if data else {})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, r.read(), (time.perf_counter() - t) * 1e3
    except urllib.error.HTTPError as e:
        return e.code, e.read(), (time.perf_counter() - t) * 1e3


def wav_seconds(data):
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() / w.getframerate()


def sentences(items, n):
    rows = list(csv.DictReader(open(items, encoding="utf-8-sig")))
    jsut = [r["文"] for r in rows if r["set"] == "jsut"]
    step = max(1, len(jsut) // n)
    return jsut[::step][:n]


def make_query(base, text, speaker, seed, extra=None):
    status, body, _ = call(base, "/audio_query?" + urllib.parse.urlencode({"text": text, "speaker": speaker}), {})
    if status != 200:
        raise RuntimeError(f"audio_query {status}: {body[:200]!r}")
    q = json.loads(body)
    q.update(irodori_seed=seed, irodori_steps=16)
    q.update(extra or {})
    return q


def synth(args):
    run = Path(args.run)
    (run / "wav").mkdir(parents=True, exist_ok=True)
    texts = sentences(args.items, args.n)
    rows = []
    for sp in args.speakers.split(","):
        sid = SPEAKER_IDS[sp]
        for i, text in enumerate(texts):
            q = make_query(args.url, text, sid, args.seed)
            status, data, ms = call(args.url, f"/synthesis?speaker={sid}", q)
            name = f"{sp}_{i:03d}.wav"
            row = {"text": text, "wav": name, "speaker": sp, "cond": sp}
            if status == 200:
                (run / "wav" / name).write_bytes(data)
                row.update(seconds=round(wav_seconds(data), 3), ms=round(ms, 1))
            else:
                row["error"] = data.decode("utf-8", "replace")[:300]
            rows.append(row)
        print(sp, "done", flush=True)
    if args.chain:
        for sp in args.speakers.split(","):
            sid = SPEAKER_IDS[sp]
            prev_wav, prev_text = None, None
            for i, text in enumerate(texts[:20]):
                extra = {}
                if prev_wav is not None:
                    extra = {"irodori_context_audio": {"dataUrl": "data:audio/wav;base64," + base64.b64encode(prev_wav).decode()},
                             "irodori_prev_text": prev_text}
                q = make_query(args.url, text, sid, args.seed, extra)
                status, data, ms = call(args.url, f"/synthesis?speaker={sid}", q)
                name = f"chain_{sp}_{i:03d}.wav"
                row = {"text": text, "wav": name, "speaker": sp, "cond": f"chain_{sp}"}
                if status == 200:
                    (run / "wav" / name).write_bytes(data)
                    row.update(seconds=round(wav_seconds(data), 3), ms=round(ms, 1))
                    prev_wav, prev_text = data, text
                else:
                    row["error"] = data.decode("utf-8", "replace")[:300]
                rows.append(row)
            print("chain", sp, "done", flush=True)
    with open(run / "rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    bad = [r for r in rows if "error" in r]
    print(f"{len(rows)} lines, {len(bad)} errors", flush=True)
    for r in bad[:3]:
        print(" ", r["wav"], r["error"])


def judge(args):
    import os
    haas = Path(args.haas)
    sys.path[:0] = [str(haas)]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import jacer
    import kda_torch
    kda_torch.install()
    import haas_asr
    import trt_encoder
    model = haas_asr.load_model("third-intelligence/Haas-ja-v1.0")
    trt_encoder.install(model)
    for run in map(Path, args.runs):
        rows = [json.loads(line) for line in open(run / "rows.jsonl", encoding="utf-8")]
        rows = [r for r in rows if "error" not in r]
        rows.sort(key=lambda r: r.get("seconds", 0))
        for i in range(0, len(rows), 16):
            batch = rows[i:i + 16]
            audio = [haas_asr.load_audio(str(run / "wav" / r["wav"])) for r in batch]
            for r, h in zip(batch, model.transcribe(audio, verbose=False)):
                r["asr"] = h.text.strip()
        out = {}
        for r in rows:
            e = jacer.error_counts(r["text"], r["asr"], "cer_kana")
            r["errors"] = e.substitutions + e.deletions + e.insertions
            r["ref_chars"] = e.reference_chars
        for cond in sorted({r["cond"] for r in rows}):
            sub = [r for r in rows if r["cond"] == cond]
            chars = sum(r["ref_chars"] for r in sub)
            errs = sum(r["errors"] for r in sub)
            out[cond] = {"lines": len(sub), "kana_cer_percent": round(100 * errs / max(chars, 1), 3),
                         "lines_with_errors": sum(1 for r in sub if r["errors"]), "mean_seconds": round(sum(r["seconds"] for r in sub) / len(sub), 3)}
        (run / "judged.json").write_text(json.dumps({"summary": out, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(run.name, json.dumps(out, ensure_ascii=False), flush=True)


def compare(args):
    def load(run):
        rows = {}
        for line in open(Path(run) / "rows.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                rows[r["wav"]] = r
        j = Path(run) / "judged.json"
        cer = json.loads(j.read_text(encoding="utf-8"))["summary"] if j.exists() else {}
        return rows, cer
    (a, ca), (b, cb) = load(args.a), load(args.b)
    for cond in sorted({r["cond"] for r in a.values()}):
        names = [n for n, r in a.items() if r["cond"] == cond and n in b]
        diffs = [abs(a[n]["seconds"] - b[n]["seconds"]) / max(a[n]["seconds"], 1e-9) for n in names]
        same = sum(1 for n in names if abs(a[n]["seconds"] - b[n]["seconds"]) < 0.0105)
        within2 = sum(1 for d in diffs if d <= 0.02)
        print(f"{cond:16s} lines {len(names):3d}  same length (<=1 frame) {same:3d}  within 2% {within2:3d}  max rel diff {max(diffs):.3f}"
              f"  mean seconds {sum(a[n]['seconds'] for n in names)/len(names):.3f} vs {sum(b[n]['seconds'] for n in names)/len(names):.3f}"
              f"  CER {ca.get(cond, {}).get('kana_cer_percent', '-')} vs {cb.get(cond, {}).get('kana_cer_percent', '-')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("url")
    s.add_argument("run")
    s.add_argument("--items", required=True)
    s.add_argument("--n", type=int, default=60)
    s.add_argument("--seed", type=int, default=1001)
    s.add_argument("--speakers", default="none,tsukuyomi")
    s.add_argument("--chain", action="store_true")
    j = sub.add_parser("judge")
    j.add_argument("runs", nargs="+")
    j.add_argument("--haas", default=str(Path(__file__).resolve().parents[3] / "kataribe" / "work" / "haas_asr"))
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args()
    {"synth": synth, "judge": judge, "compare": compare}[a.cmd](a)
