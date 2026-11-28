"""One GPU job at a time across agents (the GPU is shared with other apps).

    python -I tools/gpu_lock.py run --who NAME [--minutes 30] -- COMMAND ARGS...   # wait, run, release
    python -I tools/gpu_lock.py acquire --who NAME [--minutes 30]                  # for a server you keep running
    python -I tools/gpu_lock.py release --who NAME
    python -I tools/gpu_lock.py status

The lock is work/rust_engine/.gpu.lock (JSON: who, pid, since, expires). A lock whose `run` process is gone,
or whose time is up, is taken over. Hold it only while the GPU is in use; stop your server before release.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / ".gpu.lock"


def pid_alive(pid):
    if not pid:
        return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def read():
    try:
        return json.loads(LOCK.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def stale(info):
    if info is None:
        return True
    if time.time() > info.get("expires", 0):
        return True
    return info.get("pid") is not None and not pid_alive(info["pid"])


def acquire(who, minutes, pid=None):
    waited = 0
    while True:
        info = read()
        if info is not None and stale(info):
            print(f"[gpu_lock] taking over a stale lock from {info.get('who')}", flush=True)
            LOCK.unlink(missing_ok=True)
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if waited % 60 == 0:
                print(f"[gpu_lock] waiting for {read() and read().get('who')} ...", flush=True)
            time.sleep(5)
            waited += 5
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"who": who, "pid": pid, "since": time.time(), "expires": time.time() + minutes * 60}, f)
        print(f"[gpu_lock] acquired by {who}" + (f" after {waited}s" if waited else ""), flush=True)
        return


def release(who):
    info = read()
    if info and info.get("who") == who:
        LOCK.unlink(missing_ok=True)
        print(f"[gpu_lock] released by {who}", flush=True)
    elif info:
        print(f"[gpu_lock] not released: held by {info.get('who')}", flush=True)


def main():
    args = sys.argv[1:]
    action = args[0] if args else "status"
    who = args[args.index("--who") + 1] if "--who" in args else f"pid{os.getpid()}"
    minutes = float(args[args.index("--minutes") + 1]) if "--minutes" in args else 30.0
    if action == "status":
        info = read()
        print("free" if info is None or stale(info) else json.dumps(info))
    elif action == "acquire":
        acquire(who, minutes)
    elif action == "release":
        release(who)
    elif action == "run":
        cmd = args[args.index("--") + 1:]
        acquire(who, minutes, pid=os.getpid())
        try:
            sys.exit(subprocess.run(cmd).returncode)
        finally:
            release(who)
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
