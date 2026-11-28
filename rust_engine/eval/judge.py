"""eval/runs/*/rows.jsonl の音声を Haas-ASR（TRT）で書き起こし、jacer の cer_kana で採点する。
haas_asr の .venv で、gpu_lock の下で動かす。

    python -I ../tools/gpu_lock.py run --who eval --minutes 30 -- \\
        ..\\..\\haas_asr\\.venv\\Scripts\\python.exe -I -X utf8 eval/judge.py

結果: eval/asr.csv（書き起こしのキャッシュ、key = <run>/<wav>）と eval/judged.jsonl（行ごとの誤り数・末尾の欠け/余り）。
"""
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
sys.path[:0] = [str(WORK / "haas_asr"), str(WORK / "length_check_trt")]
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import jacer  # noqa: E402
from judge import tail_errors  # noqa: E402  (work/length_check_trt/judge.py)

rows = {}
for run in sorted((HERE / "runs").iterdir()):
    p = run / "rows.jsonl"
    if not p.exists():
        continue
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        r["run"] = run.name
        rows[f"{run.name}/{r['wav']}"] = r  # 同じ wav は最後の行を使う
rows = {k: r for k, r in rows.items() if "error" not in r and (HERE / "runs" / r["run"] / "wav" / r["wav"]).exists()}

asr_path = HERE / "asr.csv"
cache = {}
if asr_path.exists():
    cache = {r["key"]: r["asr"] for r in csv.DictReader(open(asr_path, encoding="utf-8-sig"))}
todo = [k for k in rows if k not in cache]
if todo:
    import kda_torch
    kda_torch.install()
    import haas_asr
    import trt_encoder
    model = haas_asr.load_model("third-intelligence/Haas-ja-v1.0")
    trt_encoder.install(model)
    todo.sort(key=lambda k: rows[k].get("seconds", 0))  # 長さの近いものをまとめる
    new = not asr_path.exists()
    with open(asr_path, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["key", "asr"])
        for i in range(0, len(todo), 16):
            batch = todo[i:i + 16]
            audio = [haas_asr.load_audio(str(HERE / "runs" / rows[k]["run"] / "wav" / rows[k]["wav"])) for k in batch]
            for k, h in zip(batch, model.transcribe(audio, verbose=False)):
                cache[k] = h.text.strip()
                w.writerow([k, cache[k]])
            f.flush()
            if i % 800 == 0:
                print(f"書き起こし {i + len(batch)}/{len(todo)}", flush=True)
    print("書き起こし", len(todo), "本", flush=True)


def kana(s):
    return jacer.normalize_pair(s, s, "cer_kana")[0]


with open(HERE / "judged.jsonl", "w", encoding="utf-8") as f:
    for k, r in rows.items():
        hyp = cache[k]
        e = jacer.error_counts(r["text"], hyp, "cer_kana")
        miss, extra = tail_errors(kana(r["text"]), kana(hyp))
        f.write(json.dumps({**r, "key": k, "asr": hyp, "sub": e.substitutions, "del": e.deletions, "ins": e.insertions,
                            "ref_chars": e.reference_chars, "tail_missing": miss, "tail_extra": extra},
                           ensure_ascii=False) + "\n")
print("採点", len(rows), "行", flush=True)
