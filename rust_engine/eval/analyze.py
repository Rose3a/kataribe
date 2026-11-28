"""judged.jsonl・startup.json・load.jsonl をまとめる（GPU なし）。

    ..\\..\\..\\.local\\venv\\Scripts\\python.exe -I -X utf8 analyze.py

結果: results.json と、標準出力に Markdown の表。
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)
B = 10000
rows = [json.loads(l) for l in open(HERE / "judged.jsonl", encoding="utf-8")]
for r in rows:
    r["err"] = r["sub"] + r["del"] + r["ins"]
    r["engine"] = r["run"].split("_")[0]
out = {}


def corpus(rs):
    e = sum(r["err"] for r in rs)
    n = sum(r["ref_chars"] for r in rs)
    return 100 * e / max(n, 1)


def paired(a, b):
    """a, b: id -> row。b − a の Kana-CER 差（pt）と文を引き直すブートストラップの 95% 区間。"""
    ids = sorted(set(a) & set(b))
    ea = np.array([a[i]["err"] for i in ids], float)
    eb = np.array([b[i]["err"] for i in ids], float)
    na = np.array([a[i]["ref_chars"] for i in ids], float)
    nb = np.array([b[i]["ref_chars"] for i in ids], float)
    d = 100 * (eb.sum() / nb.sum() - ea.sum() / na.sum())
    idx = RNG.integers(0, len(ids), (B, len(ids)))
    boots = 100 * (eb[idx].sum(1) / nb[idx].sum(1) - ea[idx].sum(1) / na[idx].sum(1))
    better = int(((eb / nb) < (ea / na)).sum())
    worse = int(((eb / nb) > (ea / na)).sum())
    return {"n": len(ids), "diff_pt": round(d, 3), "ci95": [round(float(np.percentile(boots, 2.5)), 3),
                                                             round(float(np.percentile(boots, 97.5)), 3)],
            "b_better": better, "b_worse": worse, "same": len(ids) - better - worse}


def by(rs, *keys):
    g = defaultdict(list)
    for r in rs:
        g[tuple(r.get(k) for k in keys)].append(r)
    return g


def summary(rs):
    ms = np.array([r["ms"] for r in rs], float)
    sec = np.array([r["seconds"] for r in rs], float)
    return {"n": len(rs), "kana_cer": round(corpus(rs), 3), "lines_with_errors": sum(r["err"] > 0 for r in rs),
            "lines_tail_extra": sum(r["tail_extra"] > 0 for r in rs), "lines_tail_missing": sum(r["tail_missing"] > 0 for r in rs),
            "ms_median": round(float(np.median(ms)), 1), "ms_p90": round(float(np.percentile(ms, 90)), 1),
            "ms_per_audio_s": round(float(ms.sum() / sec.sum()), 1), "audio_s_mean": round(float(sec.mean()), 3)}


# ---------------------------------------------------------------- 1. JSUT CER
cer = [r for r in rows if r.get("task") == "cer"]
conds = sorted({r["cond"] for r in cer}, key=lambda c: ["none_s1001", "none_s1002", "tsukuyomi_s1001", "speaker_b_s1001", "speaker_c_s1001"].index(c))
idx = {(r["engine"], r["cond"], r["id"]): r for r in cer}
out["cer"] = {}
print("## JSUT 500 文の Kana-CER\n")
print("| 条件 | Python CER | Rust CER | Rust−Python（95%区間） | 誤りのある文 Py / Rs | Rust が良い/悪い/同じ | 長さが同じ文 |")
print("|---|---|---|---|---|---|---|")
pool_py, pool_rs = {}, {}
for c in conds:
    py = {i: r for (e, cc, i), r in idx.items() if e == "python" and cc == c}
    rs = {i: r for (e, cc, i), r in idx.items() if e == "rust" and cc == c}
    p = paired(py, rs)
    same_len = sum(abs(py[i]["seconds"] - rs[i]["seconds"]) < 1e-6 for i in set(py) & set(rs))
    out["cer"][c] = {"python": summary(list(py.values())), "rust": summary(list(rs.values())), "rust_minus_python": p,
                     "same_length": same_len}
    for i in py:
        pool_py[(c, i)] = py[i]
    for i in rs:
        pool_rs[(c, i)] = rs[i]
    print(f"| {c} | {out['cer'][c]['python']['kana_cer']:.2f}% | {out['cer'][c]['rust']['kana_cer']:.2f}% | "
          f"{p['diff_pt']:+.2f} [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] | "
          f"{out['cer'][c]['python']['lines_with_errors']} / {out['cer'][c]['rust']['lines_with_errors']} | "
          f"{p['b_better']}/{p['b_worse']}/{p['same']} | {same_len}/{p['n']} |")
p = paired(pool_py, pool_rs)
# 5 条件は同じ 500 文を使うので、区間は文ごとにまとめて引き直す（クラスタ・ブートストラップ）
sids = sorted({i for _, i in pool_py})
ep = np.array([sum(pool_py[(c, i)]["err"] for c in conds) for i in sids], float)
er = np.array([sum(pool_rs[(c, i)]["err"] for c in conds) for i in sids], float)
nn = np.array([sum(pool_py[(c, i)]["ref_chars"] for c in conds) for i in sids], float)
ii = RNG.integers(0, len(sids), (B, len(sids)))
bs = 100 * (er[ii].sum(1) - ep[ii].sum(1)) / nn[ii].sum(1)
p["ci95"] = [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
out["cer_pooled"] = {"python": round(corpus(list(pool_py.values())), 3), "rust": round(corpus(list(pool_rs.values())), 3), **p}
print(f"| 5 条件まとめ | {out['cer_pooled']['python']:.2f}% | {out['cer_pooled']['rust']:.2f}% | {p['diff_pt']:+.2f} "
      f"[{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] | | {p['b_better']}/{p['b_worse']}/{p['same']} | |")

# seed だけ変えたときのぶれ（物差し）
print("\n### seed のぶれ（同じエンジンで seed 1001 → 1002、話者なし）\n")
out["seed_noise"] = {}
for e in ("python", "rust"):
    a = {i: r for (ee, cc, i), r in idx.items() if ee == e and cc == "none_s1001"}
    b = {i: r for (ee, cc, i), r in idx.items() if ee == e and cc == "none_s1002"}
    if a and b:
        out["seed_noise"][e] = paired(a, b)
        q = out["seed_noise"][e]
        print(f"- {e}: {q['diff_pt']:+.2f}pt [{q['ci95'][0]:+.2f}, {q['ci95'][1]:+.2f}]、良い/悪い/同じ {q['b_better']}/{q['b_worse']}/{q['same']}")

# 長さ（同じ文・同じ seed）
print("\n### 音声の長さ（Rust ÷ Python、同じ文・同じ条件）\n")
ratios = [pool_rs[k]["seconds"] / pool_py[k]["seconds"] for k in pool_py if k in pool_rs]
out["length_ratio"] = {"median": round(float(np.median(ratios)), 4), "mean": round(float(np.mean(ratios)), 4),
                       "identical": int(sum(abs(x - 1) < 1e-9 for x in ratios)), "n": len(ratios),
                       "within_2pct": int(sum(abs(x - 1) <= 0.02 for x in ratios))}
print(out["length_ratio"])


# 波形の近さ（長さが同じ組だけ）
def pcm(path):
    y, _ = sf.read(str(path), dtype="float64")
    return y


rel = []
for k in list(pool_py)[:1000]:
    if k in pool_rs and abs(pool_py[k]["seconds"] - pool_rs[k]["seconds"]) < 1e-6:
        x = pcm(HERE / "runs" / pool_py[k]["run"] / "wav" / pool_py[k]["wav"])
        y = pcm(HERE / "runs" / pool_rs[k]["run"] / "wav" / pool_rs[k]["wav"])
        rel.append(float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-9)))
out["waveform_rel_diff_same_length"] = {"n": len(rel), "median": round(float(np.median(rel)), 3) if rel else None,
                                        "p10": round(float(np.percentile(rel, 10)), 3) if rel else None,
                                        "p90": round(float(np.percentile(rel, 90)), 3) if rel else None}
print("波形の相対差（長さが同じ組）", out["waveform_rel_diff_same_length"])

# ---------------------------------------------------------------- 2. 速さ
print("\n## 1 行の時間（HTTP 込み、JSUT 500 文、温まった後）\n")
print("| 条件 | Python 中央値 | Rust 中央値 | Python p90 | Rust p90 | ms / 音声1秒 Py / Rs | 文ごとの比 Rs/Py 中央値 |")
print("|---|---|---|---|---|---|---|")
out["speed"] = {}
for c in conds:
    s = out["cer"][c]
    pr = [idx[("rust", c, i)]["ms"] / idx[("python", c, i)]["ms"] for (e, cc, i) in idx if e == "python" and cc == c and ("rust", c, i) in idx]
    out["speed"][c] = {"ratio_median": round(float(np.median(pr)), 3)}
    print(f"| {c} | {s['python']['ms_median']} | {s['rust']['ms_median']} | {s['python']['ms_p90']} | {s['rust']['ms_p90']} | "
          f"{s['python']['ms_per_audio_s']} / {s['rust']['ms_per_audio_s']} | {np.median(pr):.2f} |")
allpy = [r for r in cer if r["engine"] == "python"]
allrs = [r for r in cer if r["engine"] == "rust"]
for name, rs in (("python", allpy), ("rust", allrs)):
    ms = np.array([r["ms"] for r in rs]); sec = np.array([r["seconds"] for r in rs])
    # 音声の長さで 3 つに分ける
    bins = {"<3s": sec < 3, "3-5s": (sec >= 3) & (sec < 5), ">=5s": sec >= 5}
    out["speed"][name] = {k: {"n": int(m.sum()), "ms_median": round(float(np.median(ms[m])), 1)} for k, m in bins.items() if m.any()}
    print(f"- {name}: " + ", ".join(f"{k} {v['n']}本 {v['ms_median']}ms" for k, v in out['speed'][name].items()))


# CPU・GPU の混み具合（各フェーズ）
def load_of(run):
    p = HERE / "runs" / run / "load.jsonl"
    if not p.exists():
        return None
    L = [json.loads(l) for l in open(p, encoding="utf-8")]
    cpu = np.array([x["cpu"] for x in L])
    return {"samples": len(L), "cpu_mean": round(float(cpu.mean()), 1), "cpu_p90": round(float(np.percentile(cpu, 90)), 1)}


out["load"] = {run.name: load_of(run.name) for run in (HERE / "runs").iterdir()}
print("\nCPU 使用率（2 秒ごと）", out["load"])

# ---------------------------------------------------------------- 3. 続き生成


def edges(path):
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(1)
    f = int(sr * 0.02)
    e = np.sqrt(np.mean(y[: len(y) // f * f].reshape(-1, f) ** 2, 1))
    on = e > max(e.max() * 0.03, 1e-3)
    i = int(np.argmax(on)); j = len(e) - 1 - int(np.argmax(on[::-1]))
    return i * 0.02, (j - i + 1) * 0.02, (len(e) - 1 - j) * 0.02


print("\n## 続き生成（3 台本 26 行 × 3 話者 × 3 seed）\n")
print("| 方式 | エンジン | 2行目以降 CER | 誤りのある行 | 末尾の余計な声 | 1 行目 CER | 行の長さ 平均 | 行間 平均（中央値） | 1 行の時間 中央値 |")
print("|---|---|---|---|---|---|---|---|---|")
out["chains"] = {}
chain_idx = {}
for task in ("chain_prefix", "chain_look"):
    for e in ("python", "rust"):
        rs = sorted([r for r in rows if r.get("task") == task and r["engine"] == e],
                    key=lambda r: (r["script"], r["speaker"], r["seed"], r["line"]))
        if not rs:
            continue
        gaps, heads = [], {}
        prev_tail = None
        for r in rs:
            head, span, tail = edges(HERE / "runs" / r["run"] / "wav" / r["wav"])
            r["voiced_s"] = span
            if r["line"] > 0 and prev_tail is not None:
                r["gap_s"] = round(prev_tail + head, 3)
                gaps.append(r["gap_s"])
            prev_tail = tail
            chain_idx[(task, e, r["script"], r["speaker"], r["seed"], r["line"])] = r
        cont = [r for r in rs if r["line"] > 0]
        first = [r for r in rs if r["line"] == 0]
        s = {"lines": len(rs), "cont_cer": round(corpus(cont), 3), "cont_lines_with_errors": sum(r["err"] > 0 for r in cont),
             "cont_tail_extra": sum(r["tail_extra"] > 0 for r in cont), "first_cer": round(corpus(first), 3),
             "seconds_mean": round(float(np.mean([r["seconds"] for r in rs])), 3),
             "gap_mean": round(float(np.mean(gaps)), 3), "gap_median": round(float(np.median(gaps)), 3),
             "ms_median": round(float(np.median([r["ms"] for r in rs])), 1),
             "ms_median_cont": round(float(np.median([r["ms"] for r in cont])), 1)}
        out["chains"][f"{task}/{e}"] = s
        print(f"| {task} | {e} | {s['cont_cer']:.2f}% | {s['cont_lines_with_errors']}/{len(cont)} | {s['cont_tail_extra']} | "
              f"{s['first_cer']:.2f}% | {s['seconds_mean']:.2f}s | {s['gap_mean']:.2f}s（{s['gap_median']:.2f}） | {s['ms_median']} ms |")
for task in ("chain_prefix", "chain_look"):
    py = {k[2:]: r for k, r in chain_idx.items() if k[0] == task and k[1] == "python" and k[-1] > 0}
    rs = {k[2:]: r for k, r in chain_idx.items() if k[0] == task and k[1] == "rust" and k[-1] > 0}
    if py and rs:
        p = paired(py, rs)
        common = set(py) & set(rs)
        same_len = sum(abs(py[k]["seconds"] - rs[k]["seconds"]) < 1e-6 for k in common)
        dl = [rs[k]["seconds"] - py[k]["seconds"] for k in common]
        dg = [rs[k]["gap_s"] - py[k]["gap_s"] for k in common if "gap_s" in rs[k] and "gap_s" in py[k]]
        out["chains"][f"{task}/rust_minus_python"] = {**p, "same_length": same_len, "len_diff_mean_s": round(float(np.mean(dl)), 3),
                                                      "len_diff_abs_mean_s": round(float(np.mean(np.abs(dl))), 3),
                                                      "gap_diff_mean_s": round(float(np.mean(dg)), 3),
                                                      "gap_diff_abs_mean_s": round(float(np.mean(np.abs(dg))), 3)}
        print(f"- {task} Rust−Python（2 行目以降）: {p['diff_pt']:+.2f}pt [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}]、"
              f"良い/悪い/同じ {p['b_better']}/{p['b_worse']}/{p['same']}、長さが同じ {same_len}/{len(common)}、"
              f"長さの差 平均 {np.mean(dl):+.3f}s（絶対値 {np.mean(np.abs(dl)):.3f}s）、行間の差 平均 {np.mean(dg):+.3f}s（絶対値 {np.mean(np.abs(dg)):.3f}s）")

# ---------------------------------------------------------------- 4. 任意機能
print("\n## 任意機能（JSUT 先頭 50 文）\n")
print("| 条件 | エンジン | CER | 誤りのある文 | 長さ ÷ 基準 | 1 行の時間 中央値 |")
print("|---|---|---|---|---|---|")
out["options"] = {}
for c in ("speed0.8", "speed1.25", "caption", "reference"):
    for e in ("python", "rust"):
        rs = [r for r in rows if r.get("task") == "opt" and r.get("cond") == c and r["engine"] == e]
        if not rs:
            continue
        base_c = "none_s1001" if c == "reference" else "tsukuyomi_s1001"
        ratio = [r["seconds"] / idx[(e, base_c, r["id"])]["seconds"] for r in rs if (e, base_c, r["id"]) in idx]
        s = {"n": len(rs), "kana_cer": round(corpus(rs), 3), "lines_with_errors": sum(r["err"] > 0 for r in rs),
             "len_ratio_vs_base": round(float(np.mean(ratio)), 3), "ms_median": round(float(np.median([r["ms"] for r in rs])), 1)}
        out["options"][f"{c}/{e}"] = s
        print(f"| {c} | {e} | {s['kana_cer']:.2f}% | {s['lines_with_errors']}/{s['n']} | {s['len_ratio_vs_base']:.3f} | {s['ms_median']} ms |")
    py = {r["id"]: r for r in rows if r.get("task") == "opt" and r.get("cond") == c and r["engine"] == "python"}
    rs = {r["id"]: r for r in rows if r.get("task") == "opt" and r.get("cond") == c and r["engine"] == "rust"}
    if py and rs:
        out["options"][f"{c}/rust_minus_python"] = paired(py, rs)
        q = out["options"][f"{c}/rust_minus_python"]
        print(f"|  | Rust−Python | {q['diff_pt']:+.2f} [{q['ci95'][0]:+.2f}, {q['ci95'][1]:+.2f}] | 良い/悪い/同じ {q['b_better']}/{q['b_worse']}/{q['same']} | | |")

# ---------------------------------------------------------------- 5. 起動・ストリーミング・先読みの設定
out["startup"] = {}
for run in sorted((HERE / "runs").iterdir()):
    p = run / "startup.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        out["startup"][run.name] = j.get("startup")
        if "stream" in j:
            st = j["stream"]
            out.setdefault("stream", {})[run.name] = {
                "first_audio_ms_median": round(float(np.median([x["first_audio_ms"] for x in st])), 1),
                "total_ms_median": round(float(np.median([x["total_ms"] for x in st])), 1), "n": len(st)}
        if "lookahead_setting_off" in j:
            out.setdefault("lookcheck", {})[run.name] = j["lookahead_setting_off"]
print("\n起動", json.dumps(out["startup"], ensure_ascii=False))
print("ストリーミング", out.get("stream"))
print("先読みオフの設定で irodori_next_text を送ったとき", out.get("lookcheck"))
# Rust の段ごとの時間（target_bench の "stages:" 行、main の全リクエスト）
import re  # noqa: E402
stages = defaultdict(list)
log = HERE / "runs" / "rust_main" / "engine.log"
if log.exists():
    for line in open(log, encoding="utf-8", errors="replace"):
        if "stages:" in line:
            for k, v in re.findall(r"(\w+)=([0-9.]+)", line.split("stages:", 1)[1]):
                stages[k].append(float(v))
out["rust_stages_median_ms"] = {k: round(float(np.median(v)), 2) for k, v in stages.items()}
print("Rust の段ごとの時間（中央値 ms）", out["rust_stages_median_ms"], "n", len(stages.get("total", [])))
(HERE / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
