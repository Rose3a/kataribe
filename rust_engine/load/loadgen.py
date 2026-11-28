"""Load generator for the kataribe engines (Rust `kataribe-rs serve` or the Python editor_engine).

    python -I -X utf8 loadgen.py --port P --out DIR baseline [--styles a,b,c]
    python -I -X utf8 loadgen.py --port P --out DIR conc --levels 1,2,4,8,16 [--per 6]
    python -I -X utf8 loadgen.py --port P --out DIR endure --n 3000 --conc 4 [--pause-every 500]

Jobs (fixed seeds, so every output has an expected PCM hash from the sequential baseline):
  synth  : /synthesis
  stream : /irodori/synthesis_stream with the same query as a synth job (PCM must be identical)
  look   : /synthesis with irodori_next_text (lookahead)
  chain  : 3 lines; line k>0 sends line k-1's audio as irodori_context_audio (+ prev/next text);
           lines alternate /synthesis and stream, so continuation from streamed audio is covered.
Concurrent continuation chains that got another client's latent would change the hash (cross-talk check).
"""
import argparse
import json
import queue
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lg_common import base_query, call, data_url, make_wav, pct, qpath, sha, stream, wav_info  # noqa: E402

SHORT = ["はい。", "ありがとう！", "えっ、本当に？", "おはようございます。"]
MEDIUM = ["今日はいい天気ですね。散歩にでも行きましょうか。",
          "明日の会議は午後三時からです。資料を忘れずに持ってきてください。",
          "Rustで書き直したエンジンの負荷試験をしています。",
          "うん、行こう。公園の桜がそろそろ咲いているはずだよ。",
          "えー、それはちょっと困るなあ……でも、まあいいか。"]
LONG = ["昔々あるところに、おじいさんとおばあさんが住んでいました。おじいさんは山へ芝刈りに、おばあさんは川へ洗濯に"
        "行きました。おばあさんが川で洗濯をしていると、川上から大きな桃が、どんぶらこ、どんぶらこと流れてきました。"
        "おばあさんはその桃を拾い上げて、家に持って帰ることにしました。",
        "本日は晴天なり。本日は晴天なり。ただいまマイクのテスト中です。音量、音質、遅延のそれぞれについて、"
        "順番に確認していきます。まず最初に、音量が適切かどうかを確かめてください。次に、雑音が入っていないか、"
        "最後に、話し始めから音が出るまでの時間が長すぎないかを見てください。以上で確認は終わりです。"]
CHAINS = [["それでは、会議を始めます。", "まず最初に、先週の売り上げについて報告してください。", "はい、先週は前の週より一割ほど増えました"],
          ["ねえ、聞いて聞いて！", "昨日ね、駅前の新しいお店に行ってきたんだ。", "パンケーキがすっごくおいしかったよ。"],
          ["この先、道路が混雑しています。", "迂回路をご利用ください。", "ご協力ありがとうございます。"],
          ["わたしは、ここで待っています", "あなたが戻ってくるまで、", "ずっと。"]]
WORDS_EN = ["engine", "server", "Python", "Rust", "GPU", "latency", "stream", "buffer", "token", "window", "thread",
            "memory", "kernel", "plan", "voice", "speaker", "context", "queue", "release", "unload", "graph", "cache"]
FRAG = ["今日は", "明日の", "あの", "新しい", "古い", "大きな", "小さな", "静かな", "にぎやかな"]
NOUN = ["駅", "公園", "図書館", "会議", "天気", "猫", "電車", "部屋", "お店", "映画"]
END = ["です。", "でした。", "ですか？", "だね！", "かもしれません。", "……", "だよ。"]


def build_pool(styles):
    """Deterministic job pool. Each job: id, kind, style, seed, lines, stream(list), lookahead(bool)."""
    jobs = []
    texts = SHORT + MEDIUM + LONG
    n = 0
    for i, text in enumerate(texts):
        style = styles[i % len(styles)]
        seed = 5000 + i
        jobs.append({"id": f"synth{i}", "kind": "synth", "style": style, "seed": seed, "lines": [text], "stream": [False]})
        jobs.append({"id": f"stream{i}", "kind": "stream", "style": style, "seed": seed, "lines": [text], "stream": [True],
                     "same_as": f"synth{i}/0"})
        n += 1
    for i, text in enumerate(MEDIUM):
        nxt = MEDIUM[(i + 1) % len(MEDIUM)]
        jobs.append({"id": f"look{i}", "kind": "look", "style": styles[(i + 1) % len(styles)], "seed": 6000 + i,
                     "lines": [text], "next": nxt, "stream": [False]})
    for i, lines in enumerate(CHAINS):
        for la in (False, True):
            jobs.append({"id": f"chain{i}{'L' if la else ''}", "kind": "chain", "style": styles[i % len(styles)],
                         "seed": 7000 + 10 * i + (5 if la else 0), "lines": lines, "lookahead": la,
                         "stream": [k % 2 == (i % 2) for k in range(len(lines))]})
    return jobs


def unique_job(rng, styles, k):
    """A text no other request used (frontend caches, English words, numbers): only validity is checked."""
    parts = [rng.choice(FRAG) + rng.choice(NOUN) + "は" + str(rng.randint(1, 99999)) + "番目の",
             rng.choice(WORDS_EN) + rng.choice(["について", "の話", "と", "を使った"]), rng.choice(NOUN) + rng.choice(END)]
    text = "".join(parts)
    kind = rng.choice(["synth", "stream"])
    return {"id": f"u{k}", "kind": kind, "style": rng.choice(styles), "seed": rng.randint(0, 2 ** 31), "lines": [text],
            "stream": [kind == "stream"], "unique": True, "speed": rng.choice([1.0, 1.0, 0.8, 1.25])}


class Runner:
    def __init__(self, port, t0=None):
        self.port = port
        self.t0 = t0 or time.perf_counter()

    def one(self, job, k, prev_wav, prev_text, next_text):
        text = job["lines"][k]
        q = base_query(text)
        q["irodori_seed"] = job["seed"] + k
        if job.get("speed"):
            q["speedScale"] = job["speed"]
        if prev_wav is not None:
            q["irodori_context_audio"] = data_url(prev_wav)
            q["irodori_prev_text"] = prev_text
        if next_text:
            q["irodori_next_text"] = next_text
        rec = {"job": job["id"], "step": k, "kind": "stream" if job["stream"][k] else "synth", "jobkind": job["kind"],
               "chars": len(text), "t0": round(time.perf_counter() - self.t0, 3)}
        wav = None
        if job["stream"][k]:
            r = stream(self.port, qpath("/irodori/synthesis_stream", speaker=job["style"]), q)
            rec.update(status=r["status"], ms=round(r["ms"], 1), first_ms=r["first_ms"] and round(r["first_ms"], 1),
                       frames=r["frames"])
            err = r["error"]
            if not err:
                if r["header"] != {"sampleRate": 48000, "channels": 1, "format": "s16le"}:
                    err = f"bad header {r['header']}"
                elif not r["ended"] or len(r["pcm"]) % 2:
                    err = "stream not ended / odd length"
            if not err:
                pcm = r["pcm"]
                wav = make_wav(pcm)
        else:
            r = call(self.port, "POST", qpath("/synthesis", speaker=job["style"]), q, raw=True)
            rec.update(status=r["status"], ms=round(r["ms"], 1))
            err = r.get("error")
            if not err and r["status"] != 200:
                err = f"HTTP {r['status']}: {r['body'][:300].decode('utf-8', 'replace')}"
            if not err:
                try:
                    rate, ch, width, pcm = wav_info(r["body"])
                    if (rate, ch, width) != (48000, 1, 2):
                        err = f"bad wav format {(rate, ch, width)}"
                    wav = r["body"]
                except Exception as e:  # noqa: BLE001
                    err = f"bad wav: {e}"
        rec["t1"] = round(time.perf_counter() - self.t0, 3)
        if not err:
            rec["samples"] = len(pcm) // 2
            rec["hash"] = sha(pcm)
            sec = rec["samples"] / 48000
            if not (0.05 <= sec <= 31.0):
                err = f"implausible length {sec:.2f}s"
        rec["ok"] = not err
        if err:
            rec["err"] = err
        return rec, wav

    def job(self, job):
        recs = []
        prev_wav = prev_text = None
        lines = job["lines"]
        for k in range(len(lines)):
            nxt = None
            if job["kind"] == "look":
                nxt = job["next"]
            elif job["kind"] == "chain" and job.get("lookahead") and k + 1 < len(lines):
                nxt = lines[k + 1]
            rec, wav = self.one(job, k, prev_wav, prev_text, nxt)
            recs.append(rec)
            if job["kind"] == "chain":
                if wav is None:
                    break
                prev_wav, prev_text = wav, lines[k]
        return recs


class Probe(threading.Thread):
    """GET /version every `every` s: shows whether light requests wait behind synthesis."""

    def __init__(self, port, every=0.25):
        super().__init__(daemon=True)
        self.port, self.every, self.ms, self.fail, self.stop = port, every, [], 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            r = call(self.port, "GET", "/version", timeout=120)
            if r["status"] == 200:
                self.ms.append(r["ms"])
            else:
                self.fail += 1
            self.stop.wait(self.every)


def run_jobs(port, jobs, conc, expected=None, t0=None):
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    out = []
    lock = threading.Lock()
    runner = Runner(port, t0)

    def worker():
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            recs = runner.job(j)
            with lock:
                out.extend(recs)
                done = len(out)
            if done % 100 < len(recs):
                print(f"  .. {done} requests", flush=True)

    th = [threading.Thread(target=worker) for _ in range(conc)]
    t = time.perf_counter()
    for x in th:
        x.start()
    for x in th:
        x.join()
    wall = time.perf_counter() - t
    if expected:
        for r in out:
            key = f"{r['job']}/{r['step']}"
            if r.get("ok") and key in expected:
                r["match"] = r["hash"] == expected[key]["hash"]
    return out, wall


def summarize(recs, wall, probe=None):
    ok = [r for r in recs if r.get("ok")]
    s = {"requests": len(recs), "ok": len(ok), "errors": len(recs) - len(ok), "wall_s": round(wall, 2),
         "req_per_s": round(len(recs) / wall, 3) if wall else None,
         "audio_s_per_s": round(sum(r["samples"] for r in ok) / 48000 / wall, 2) if wall else None,
         "hash_checked": sum(1 for r in recs if "match" in r), "hash_mismatch": sum(1 for r in recs if r.get("match") is False)}
    for kind in ("synth", "stream"):
        ms = [r["ms"] for r in ok if r["kind"] == kind]
        if ms:
            s[kind] = {"n": len(ms), "p50": round(pct(ms, 50)), "p90": round(pct(ms, 90)), "p99": round(pct(ms, 99)),
                       "max": round(max(ms))}
    first = [r["first_ms"] for r in ok if r["kind"] == "stream" and r.get("first_ms")]
    if first:
        s["stream_first_audio"] = {"p50": round(pct(first, 50)), "p90": round(pct(first, 90)), "max": round(max(first))}
    if probe is not None:
        s["probe_version"] = {"n": len(probe.ms), "fail": probe.fail,
                              "p50": round(pct(probe.ms, 50), 1) if probe.ms else None,
                              "p99": round(pct(probe.ms, 99), 1) if probe.ms else None,
                              "max": round(max(probe.ms), 1) if probe.ms else None}
    errs = {}
    for r in recs:
        if not r.get("ok"):
            errs[r["err"][:120]] = errs.get(r["err"][:120], 0) + 1
    if errs:
        s["error_kinds"] = errs
    return s


def styles_from(port, arg):
    if arg:
        return [int(x) for x in arg.split(",")]
    sp = call(port, "GET", "/speakers")["json"]
    ids = [st["id"] for s in sp for st in s["styles"]]
    return ids[:3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("mode", choices=["baseline", "conc", "endure"])
    ap.add_argument("--styles", default="")
    ap.add_argument("--levels", default="1,2,4,8,16")
    ap.add_argument("--per", type=int, default=6, help="jobs per client per level")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--pause-every", type=int, default=500)
    ap.add_argument("--pause", type=float, default=7.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode != "baseline" and (out / "baseline.json").exists() and not a.styles:
        styles = json.loads((out / "baseline.json").read_text(encoding="utf-8"))["styles"]
    else:
        styles = styles_from(a.port, a.styles)
    pool = build_pool(styles)
    print(f"styles {styles}, pool {len(pool)} jobs", flush=True)
    tag = a.tag or a.mode
    if a.mode == "baseline":
        res = {}
        for rnd in (1, 2):
            recs, wall = run_jobs(a.port, pool, 1)
            res[rnd] = {f"{r['job']}/{r['step']}": r for r in recs}
            print(f"baseline round {rnd}: {summarize(recs, wall)}", flush=True)
        exp = {}
        nondet = []
        for k, r in res[1].items():
            r2 = res[2].get(k)
            if not r.get("ok"):
                print("BASELINE ERROR", k, r.get("err"))
                continue
            if r2 is None or r2.get("hash") != r["hash"]:
                nondet.append((k, r["hash"], r2 and r2.get("hash"), r["samples"], r2 and r2.get("samples")))
            exp[k] = {"hash": r["hash"], "samples": r["samples"], "ms": r["ms"]}
        same = []
        for j in pool:
            if j.get("same_as") and f"{j['id']}/0" in exp and j["same_as"] in exp:
                same.append((j["id"], exp[f"{j['id']}/0"]["hash"] == exp[j["same_as"]]["hash"]))
        (out / "baseline.json").write_text(json.dumps({"styles": styles, "expected": exp, "nondeterministic": nondet,
                                                        "stream_equals_synth": same}, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
        print(f"baseline: {len(exp)} outputs, nondeterministic {len(nondet)}: {nondet[:5]}")
        print(f"stream == synth: {sum(1 for _, v in same if v)}/{len(same)}")
        return
    base = json.loads((out / "baseline.json").read_text(encoding="utf-8"))
    expected = base["expected"]
    if a.mode == "conc":
        results = {}
        for lvl in [int(x) for x in a.levels.split(",")]:
            jobs = [pool[(i * 7 + lvl) % len(pool)] for i in range(max(12, a.per * lvl))]
            probe = Probe(a.port)
            probe.start()
            recs, wall = run_jobs(a.port, jobs, lvl, expected)
            probe.stop.set()
            probe.join()
            s = summarize(recs, wall, probe)
            results[lvl] = s
            print(f"conc {lvl}: {json.dumps(s, ensure_ascii=False)}", flush=True)
            (out / f"{tag}_c{lvl}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs),
                                                    encoding="utf-8")
            time.sleep(1.0)
        (out / f"{tag}_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    # endurance: 70% pool jobs (hash-checked) + 30% unique texts (validity only), pauses for the idle release
    rng = random.Random(12345)
    all_recs = []
    t0 = time.perf_counter()
    done = 0
    chunk_id = 0
    probe = Probe(a.port, every=1.0)
    probe.start()
    while done < a.n:
        jobs = []
        cnt = 0
        while cnt < min(a.pause_every, a.n - done):
            if rng.random() < 0.7:
                j = rng.choice(pool)
            else:
                j = unique_job(rng, styles, done + cnt)
            jobs.append(j)
            cnt += len(j["lines"])
        recs, wall = run_jobs(a.port, jobs, a.conc, expected, t0=t0)
        for r in recs:
            r["chunk"] = chunk_id
        all_recs.extend(recs)
        done += len(recs)
        s = summarize(recs, wall)
        print(f"endure chunk {chunk_id} ({done}/{a.n}) t={time.perf_counter() - t0:.0f}s: {json.dumps(s, ensure_ascii=False)}",
              flush=True)
        print(f"MARKLOAD chunk{chunk_id} end t={time.perf_counter() - t0:.1f}", flush=True)
        chunk_id += 1
        if done < a.n:
            time.sleep(a.pause)
    probe.stop.set()
    probe.join()
    total = summarize(all_recs, time.perf_counter() - t0, probe)
    print("endure total:", json.dumps(total, ensure_ascii=False), flush=True)
    (out / f"{tag}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_recs), encoding="utf-8")
    (out / f"{tag}_summary.json").write_text(json.dumps(total, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
