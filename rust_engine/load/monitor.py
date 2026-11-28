"""Sample one process (found by the TCP port it listens on, or by --pid) every --every seconds:
private bytes (commit), working set, private working set (USS, every 5th sample), threads, handles,
and dedicated GPU memory (GPU Process Memory counter, like tools/measure.py).

    python -I monitor.py --port 50133 --out mon.csv [--every 1]
Stops by itself when the process exits.
"""
import argparse
import subprocess
import threading
import time

import psutil

MB = 2 ** 20


def find_pid(port):
    for c in psutil.net_connections(kind="tcp"):
        if c.laddr and c.laddr.port == port and c.status == psutil.CONN_LISTEN:
            return c.pid
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int)
    ap.add_argument("--pid", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=1.0)
    a = ap.parse_args()
    pid = a.pid
    for _ in range(600):
        if pid is None:
            pid = find_pid(a.port)
        if pid:
            break
        time.sleep(0.5)
    p = psutil.Process(pid)
    gpu = {"v": 0.0}
    script = ("while ($true) { $c = Get-Counter '\\GPU Process Memory(pid_%d_*)\\Dedicated Usage' "
              "-ErrorAction SilentlyContinue; [Console]::Out.WriteLine((($c.CounterSamples | Measure-Object "
              "-Property CookedValue -Sum).Sum)); [Console]::Out.Flush(); Start-Sleep -Milliseconds 300 }") % pid
    gp = subprocess.Popen(["powershell", "-NoProfile", "-Command", script], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True)

    def read_gpu():
        for line in gp.stdout:
            try:
                gpu["v"] = float(line.strip() or 0) / MB
            except ValueError:
                pass

    threading.Thread(target=read_gpu, daemon=True).start()
    t0 = time.time()
    n = 0
    uss = 0.0
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("t,unix,commit_mb,wset_mb,uss_mb,threads,handles,gpu_mb\n")
        try:
            while p.is_running():
                try:
                    mi = p.memory_info()
                    if n % 5 == 0:
                        uss = p.memory_full_info().uss / MB
                    f.write(f"{time.time() - t0:.1f},{time.time():.1f},{mi.private / MB:.1f},{mi.wset / MB:.1f},{uss:.1f},"
                            f"{p.num_threads()},{p.num_handles()},{gpu['v']:.0f}\n")
                    f.flush()
                except psutil.NoSuchProcess:
                    break
                n += 1
                time.sleep(a.every)
        finally:
            gp.kill()


if __name__ == "__main__":
    main()
