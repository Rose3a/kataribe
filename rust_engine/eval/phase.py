"""1 つのエンジンを起動して、評価用の音声を作り、止める（GPU を使う。gpu_lock の下で動かす）。

    python -I tools/gpu_lock.py run --who eval --minutes 60 -- \\
        ../../.local/venv/Scripts/python.exe -I -X utf8 eval/phase.py --engine rust --mode main [--only cer,chains,...]

--engine rust|python  （Rust: 50131、Python: 50132）
--mode main  : 起動時間・1回目・JSUT 500 文×5 条件・続き生成（prefix のみ）・先読みの設定の確認・任意機能・ストリーミング
--mode look  : 「次のセリフも読んで生成」オン（Python はメモリ上だけ、Rust は評価用の設定ファイル）で続き生成＋先読み
結果: eval/runs/<engine>_<mode>/{rows.jsonl, startup.json, engine.log, wav/...}
すでに rows.jsonl にある wav は作り直さない（途中から再開できる）。
"""
import argparse
import base64
import json
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUST = HERE.parent
BOX = RUST.parents[1]
PY = BOX / ".local" / "venv" / "Scripts" / "python.exe"

# two more speakers of your own, by style id: EVAL_SPEAKERS="speaker_b=<style id>,speaker_c=<style id>"
SPEAKERS = {"none": 0, "tsukuyomi": 1642890289,
            **{k.strip(): int(v) for k, v in (kv.split("=") for kv in os.environ.get("EVAL_SPEAKERS", "").split(",") if "=" in kv)}}
for _name in ("speaker_b", "speaker_c"):
    if _name not in SPEAKERS:
        sys.exit(f'set EVAL_SPEAKERS (missing {_name}): EVAL_SPEAKERS="speaker_b=<style id>,speaker_c=<style id>"')
CER_CONDS = [("none", 1001), ("none", 1002), ("tsukuyomi", 1001), ("speaker_b", 1001), ("speaker_c", 1001)]
CHAIN_SPEAKERS = ["tsukuyomi", "speaker_b", "none"]
CHAIN_SEEDS = [1001, 1002, 1003]
CAPTION = "落ち着いた声の女性が、ゆっくりと丁寧に話している。"
REF_WAV = RUST / "results" / "ref_test_44k.wav"
# 2026-11-27 午後: lookahead/続き生成の設定の扱いを Python に合わせ、段ごとの時間をログに出す版
RUST_EXE = "target_bench/release/kataribe-rs.exe"

ap = argparse.ArgumentParser()
ap.add_argument("--engine", choices=["rust", "python"], required=True)
ap.add_argument("--mode", choices=["main", "look"], required=True)
ap.add_argument("--only", default="")
ap.add_argument("--n", type=int, default=500, help="JSUT の文数（先頭から）")
args = ap.parse_args()
only = set(filter(None, args.only.split(",")))
port = 50131 if args.engine == "rust" else 50132
base = f"http://127.0.0.1:{port}"
OUT = HERE / "runs" / f"{args.engine}_{args.mode}"
(OUT / "wav").mkdir(parents=True, exist_ok=True)
sentences = json.loads((HERE / "jsut500.json").read_text(encoding="utf-8"))[:args.n]
chains = json.loads((HERE / "chains.json").read_text(encoding="utf-8"))


def want(task):
    return not only or task in only


# ---------------------------------------------------------------- HTTP
def call(method, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out, status = r.read(), r.status
    except urllib.error.HTTPError as e:
        out, status = e.read(), e.code
    return status, out, (time.perf_counter() - t) * 1e3


def audio_query(text, speaker):
    status, out, ms = call("POST", "/audio_query?" + urllib.parse.urlencode({"text": text, "speaker": speaker}))
    if status != 200:
        raise RuntimeError(f"audio_query {status}: {out[:300]!r}")
    return json.loads(out), ms


def wav_seconds(data):
    # 48 kHz mono 16-bit の WAV（44 バイトのヘッダ）
    return (len(data) - 44) / 2 / 48000


def data_url(wav):
    return {"dataUrl": "data:audio/wav;base64," + base64.b64encode(wav).decode()}


done = set()
rows_path = OUT / "rows.jsonl"
if rows_path.exists():
    done = {json.loads(l)["wav"] for l in open(rows_path, encoding="utf-8")}
rows_f = open(rows_path, "a", encoding="utf-8")


def synth(key, text, speaker, extra=None, meta=None, force=False):
    """/audio_query → 追加の項目 → /synthesis。wav/<key>.wav に保存して 1 行記録する。"""
    rel = f"{key}.wav"
    path = OUT / "wav" / rel
    if rel in done and path.exists() and not force:
        return path.read_bytes()
    sid = SPEAKERS[speaker]
    q, q_ms = audio_query(text, sid)
    q.update(extra or {})
    status, out, ms = call("POST", f"/synthesis?speaker={sid}", q)
    row = {"wav": rel, "t": round(time.time(), 2), "text": text, "speaker": speaker, "ms": round(ms, 1), "query_ms": round(q_ms, 1),
           **(meta or {}), **{k: v for k, v in (extra or {}).items() if k != "irodori_context_audio"
                              and k != "irodori_reference_audio"}}
    if status != 200:
        row.update(status=status, error=out.decode("utf-8", "replace")[:500])
        print("ERROR", row, flush=True)
        rows_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows_f.flush()
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    row["seconds"] = round(wav_seconds(out), 4)
    rows_f.write(json.dumps(row, ensure_ascii=False) + "\n")
    rows_f.flush()
    done.add(rel)
    return out


# ---------------------------------------------------------------- engine process
def start_engine():
    log = open(OUT / "engine.log", "ab")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    if args.engine == "rust":
        settings = HERE / ("rust-settings.json" if args.mode == "main" else "rust-settings-look.json")
        if args.mode == "look" and not settings.exists():
            s = json.loads((BOX / "irodori-tts" / "editor-settings.json").read_text(encoding="utf-8"))
            s["blockwise_lookahead"] = True
            settings.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        env.update(KATARIBE_SETTINGS=str(settings), KATARIBE_USER_DICT=str(HERE / "user_dictionary.json"))
        cmd = [str(RUST / RUST_EXE), "serve", "plans", str(port)]
        cwd = RUST
    else:
        cmd = [str(PY), "-I", "-X", "utf8", str(HERE / "py_engine.py"), "--port", str(port)]
        if args.mode == "look":
            cmd.append("--lookahead")
        cwd = BOX
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    return proc, t0


def stop_engine(proc):
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        pass


def wait_http(proc, t0, limit=300):
    while time.perf_counter() - t0 < limit:
        if proc.poll() is not None:
            raise RuntimeError(f"engine exited with {proc.returncode}")
        try:
            status, _, _ = call("GET", "/version", timeout=2)
            if status == 200:
                return (time.perf_counter() - t0) * 1e3
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(0.1)
    raise RuntimeError("engine did not answer /version")


# ---------------------------------------------------------------- tasks
def task_startup(proc, t0):
    http_ms = wait_http(proc, t0)
    text = "こんにちは、今日はいい天気ですね。"
    out = {"http_ready_ms": round(http_ms, 1), "exe": RUST_EXE if args.engine == "rust" else "py_engine.py (editor_engine)",
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    for i in range(4):
        q, _ = audio_query(text, SPEAKERS["tsukuyomi"])
        q["irodori_seed"] = 1001
        status, wav, ms = call("POST", f"/synthesis?speaker={SPEAKERS['tsukuyomi']}", q)
        out[f"synth{i + 1}_ms"] = round(ms, 1)
        if i == 0:
            out["first_synth_done_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
            out["first_status"] = status
            (OUT / "first.wav").write_bytes(wav)
    print("startup", out, flush=True)
    return out


def task_cer():
    for speaker, seed in CER_CONDS:
        cond = f"{speaker}_s{seed}"
        t = time.perf_counter()
        for s in sentences:
            synth(f"cer/{cond}/{s['id']}", s["text"], speaker, {"irodori_seed": seed},
                  {"task": "cer", "cond": cond, "id": s["id"], "seed": seed})
        print(f"cer {cond}: {time.perf_counter() - t:.0f}s", flush=True)


def task_chains(lookahead):
    t = time.perf_counter()
    for name, lines in chains.items():
        for speaker in CHAIN_SPEAKERS:
            for seed in CHAIN_SEEDS:
                prev = None
                for i, text in enumerate(lines):
                    extra = {"irodori_seed": seed}
                    if prev is not None:
                        extra["irodori_context_audio"] = data_url(prev)
                        extra["irodori_prev_text"] = lines[i - 1]
                    if lookahead and i + 1 < len(lines):
                        extra["irodori_next_text"] = lines[i + 1]
                    tag = "look" if lookahead else "prefix"
                    prev = synth(f"chain_{tag}/{name}_{speaker}_{seed}_{i:02d}", text, speaker, extra,
                                 {"task": f"chain_{tag}", "script": name, "line": i, "seed": seed})
                    if prev is None:
                        break
    print(f"chains lookahead={lookahead}: {time.perf_counter() - t:.0f}s", flush=True)


def task_lookahead_setting():
    """設定で「次のセリフも読んで生成」がオフのとき、irodori_next_text を捨てるか（Python は捨てる）。"""
    lines = chains["喫茶店"]
    res = []
    for i in (0, 6):
        a = synth(f"lookcheck/plain_{i}", lines[i], "tsukuyomi", {"irodori_seed": 1001},
                  {"task": "lookcheck", "line": i})
        b = synth(f"lookcheck/next_{i}", lines[i], "tsukuyomi", {"irodori_seed": 1001, "irodori_next_text": lines[i + 1]},
                  {"task": "lookcheck", "line": i})
        res.append({"line": i, "identical": a == b, "seconds": [wav_seconds(a), wav_seconds(b)]})
    print("lookahead setting off:", res, flush=True)
    return res


def task_options():
    sub = sentences[:50]
    ref = data_url(REF_WAV.read_bytes())
    for s in sub:
        for speed in (0.8, 1.25):
            synth(f"opt/speed{speed}/{s['id']}", s["text"], "tsukuyomi", {"irodori_seed": 1001, "speedScale": speed},
                  {"task": "opt", "cond": f"speed{speed}", "id": s["id"]})
        synth(f"opt/caption/{s['id']}", s["text"], "tsukuyomi", {"irodori_seed": 1001, "irodori_caption": CAPTION},
              {"task": "opt", "cond": "caption", "id": s["id"]})
        synth(f"opt/reference/{s['id']}", s["text"], "none", {"irodori_seed": 1001, "irodori_reference_audio": ref},
              {"task": "opt", "cond": "reference", "id": s["id"]})
    print("options done", flush=True)


def task_stream():
    """/irodori/synthesis_stream の最初の音までの時間（20 文、つくよみ）。"""
    res = []
    sid = SPEAKERS["tsukuyomi"]
    for s in sentences[:20]:
        q, _ = audio_query(s["text"], sid)
        q["irodori_seed"] = 1001
        req = urllib.request.Request(f"{base}/irodori/synthesis_stream?speaker={sid}", data=json.dumps(q).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        first = None
        n = 0
        with urllib.request.urlopen(req, timeout=300) as r:
            header = None
            while True:
                head = r.read(4)
                if len(head) < 4:
                    break
                (m,) = struct.unpack("<I", head)
                err, m = m & 0x80000000, m & 0x7FFFFFFF
                payload = r.read(m) if m else b""
                if err:
                    raise RuntimeError(payload.decode("utf-8", "replace"))
                if header is None:
                    header = payload
                    continue
                if not payload:
                    break
                if first is None:
                    first = (time.perf_counter() - t0) * 1e3
                n += len(payload)
        total = (time.perf_counter() - t0) * 1e3
        res.append({"id": s["id"], "first_audio_ms": round(first, 1), "total_ms": round(total, 1),
                    "seconds": n / 2 / 48000})
    print("stream", res[:3], flush=True)
    return res


def sample_load(stop):
    """CPU 全体の使用率と GPU の使用率を記録する（ほかの作業と重なったかを後で見るため）。"""
    import psutil
    with open(OUT / "load.jsonl", "a", encoding="utf-8") as f:
        while not stop.is_set():
            cpu = psutil.cpu_percent(interval=2.0)
            try:
                gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,clocks.sm",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip()
            except Exception:  # noqa: BLE001
                gpu = ""
            f.write(json.dumps({"t": round(time.time(), 1), "cpu": cpu, "gpu": gpu}) + "\n")
            f.flush()


def main():
    stop = threading.Event()
    threading.Thread(target=sample_load, args=(stop,), daemon=True).start()
    proc, t0 = start_engine()
    report_path = OUT / "startup.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    try:
        report.setdefault("startup", []).append(task_startup(proc, t0))
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        if args.mode == "main":
            if want("cer"):
                task_cer()
            if want("chains"):
                task_chains(False)
            if want("lookcheck"):
                report["lookahead_setting_off"] = task_lookahead_setting()
            if want("options"):
                task_options()
            if want("stream"):
                report["stream"] = task_stream()
        else:
            if want("chains"):
                task_chains(True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    finally:
        stop_engine(proc)
        stop.set()
        rows_f.close()


if __name__ == "__main__":
    main()
