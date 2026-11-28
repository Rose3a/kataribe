"""Run a benchmark command and record its memory from outside, the same way for Python and Rust.

    python measure.py OUT.json -- <command...>

Memory is summed over the command's process tree (the uv venv python.exe is a launcher that
starts the real interpreter as a child).
- RAM: "commit" = psutil private bytes (what Windows charges against RAM+pagefile), polled every
  50 ms with its peak; "wset_private" = private working set (Task Manager's "memory" column),
  read at each MARK.
- VRAM: dedicated GPU memory from the performance counter GPU Process Memory\\Dedicated Usage,
  sampled once a second by one PowerShell process.
- The command prints "MARK <name>" lines and should pause ~3 s after each, so the 1 s GPU
  sampler sees that moment; the GPU value of a mark is read 2.6 s after it.
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

MB = 2 ** 20
out_path = Path(sys.argv[1])
cmd = sys.argv[sys.argv.index("--") + 1:]
t_start = time.perf_counter()
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                        text=True, encoding="utf-8", errors="replace", bufsize=1)
root = psutil.Process(proc.pid)
state = {"commit": 0.0, "peak_commit": 0.0, "gpu": 0.0, "peak_gpu": 0.0, "timeline": [], "gpu_raw": []}
lock = threading.Lock()
# -Continuous resolves the (*) instances once, so processes started later never show up:
# query afresh every time instead (one query takes about a second by itself).
GPU_SCRIPT = ("while ($true) { $c = Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' "
              "-ErrorAction SilentlyContinue; "
              "[Console]::Out.WriteLine((($c.CounterSamples | Where-Object { $_.CookedValue -gt 0 } | "
              "ForEach-Object { $_.InstanceName + '=' + $_.CookedValue }) -join ';')); "
              "[Console]::Out.Flush(); Start-Sleep -Milliseconds 100 }")
gpu_proc = subprocess.Popen(["powershell", "-NoProfile", "-Command", GPU_SCRIPT], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True)


def tree():
    procs = [root]
    try:
        procs += root.children(recursive=True)
    except psutil.Error:
        pass
    return procs


def poll_ram():
    while proc.poll() is None:
        total = 0.0
        for q in tree():
            try:
                total += q.memory_info().private / MB
            except psutil.Error:
                pass
        with lock:
            state["commit"] = total
            state["peak_commit"] = max(state["peak_commit"], total)
        time.sleep(0.05)


def poll_gpu():
    for line in gpu_proc.stdout:
        if proc.poll() is not None:
            break
        pids = {q.pid for q in tree()}
        g = 0.0
        for item in line.strip().split(";"):
            name, _, value = item.partition("=")
            parts = name.split("_")
            if len(parts) > 1 and parts[0] == "pid" and parts[1].isdigit() and int(parts[1]) in pids:
                g += float(value) / MB
        with lock:
            if len(state["gpu_raw"]) < 2:
                state["gpu_raw"].append([sorted(pids), line[:300]])
            state["gpu"] = g
            state["peak_gpu"] = max(state["peak_gpu"], g)
            state["timeline"].append((round(time.perf_counter() - t_start, 2), round(state["commit"]), round(g)))


def wset_private():
    total = 0.0
    for q in tree():
        try:
            total += q.memory_full_info().uss / MB
        except psutil.Error:
            pass
    return total


threading.Thread(target=poll_ram, daemon=True).start()
threading.Thread(target=poll_gpu, daemon=True).start()
marks = []
lines = []
try:
    for line in proc.stdout:
        line = line.rstrip("\n")
        lines.append(line)
        print(line, flush=True)
        if line.startswith("MARK "):
            entry = {"mark": line[5:].strip(), "t": round(time.perf_counter() - t_start, 2),
                     "commit_mb": round(state["commit"]), "wset_private_mb": round(wset_private())}
            marks.append(entry)

            def later(entry=entry):
                time.sleep(2.6)
                with lock:
                    entry["gpu_mb"] = round(state["gpu"])

            threading.Thread(target=later, daemon=True).start()
    proc.wait()
finally:
    gpu_proc.kill()
result = {"cmd": cmd, "returncode": proc.returncode, "wall_s": round(time.perf_counter() - t_start, 2),
          "peak_commit_mb": round(state["peak_commit"]), "peak_gpu_mb": round(state["peak_gpu"]),
          "marks": marks, "timeline": state["timeline"], "gpu_raw": state["gpu_raw"], "stdout": lines}
out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
print("MEASURE " + json.dumps({k: result[k] for k in ("returncode", "wall_s", "peak_commit_mb", "peak_gpu_mb", "marks")},
                              ensure_ascii=False))
