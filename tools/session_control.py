"""Control server of the browser session (open_browser.bat -> tools/browser_session.py).

The Electron editor can switch the engine (Python / Rust) and install or remove components because its main process
does it. The browser editor cannot, so the session supervisor (browser_session.py, which started the engine) serves the
same operations on a small HTTP server bound to 127.0.0.1 only:

  GET  /session                 -> {"token"}   (Origin must be the editor's)
  GET  /backend                 -> EngineBackendInfo  (backend, rustAvailable, pytorchPresent, fallbackNotice ...)
  POST /backend {backend}       -> writes .local\\engine-backend.json (the engine is restarted by /restart-engine)
  POST /ack-fallback            -> forgets the "Rust failed" notice
  POST /restart-engine          -> stops the engine and starts it again (the editor then waits for it)
  GET  /components              -> tools\\components.ps1 -Action list
  POST /components/run {request}-> install / remove one component (stops the engine first if it uses it); returns when done
  GET  /components/job          -> progress of the running job

Security matches the engine: only Origin == the editor's origin, a session token from /session, and a loopback Host.
The same rules and the same argument whitelist as the editor's Electron side (components.ts buildComponentsArgs).
"""
from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

COMPONENTS = ("pytorch", "trt-python", "triton-windows", "rust", "rust-plan", "uv-cache")
NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


def build_components_args(request: dict) -> list[str]:
    """components.ps1 に渡す引数。許可した値だけ通す（components.ts の buildComponentsArgs と同じ）。"""
    if not isinstance(request, dict):
        raise ValueError("request must be an object")
    action, component = request.get("action"), request.get("component")
    if action == "accept-trt-license":  # 同意を記録するだけ（コンポーネントは見ない）
        return ["-Action", "accept-trt-license"]
    if action not in ("install", "remove"):
        raise ValueError(f"unknown action: {action}")
    if component not in COMPONENTS:
        raise ValueError(f"unknown component: {component}")
    args = ["-Action", action, "-Component", component]
    name = request.get("name")
    if name is not None:
        if not isinstance(name, str) or not NAME_PATTERN.match(name):
            raise ValueError(f"invalid name: {name}")
        args += ["-Name", name]
    if request.get("purgeCache") is True:
        args.append("-PurgeCache")
    if request.get("acceptTrtLicense") is True:
        args.append("-AcceptTrtLicense")
    return args


def engine_parts_in_use(backend: str) -> list[str]:
    """動いているエンジンが使っているコンポーネント。インストール・削除の前にエンジンを止める。"""
    return ["rust", "rust-plan", "trt-python"] if backend == "rust" else ["pytorch", "trt-python", "triton-windows"]


class BoxState:
    """.local\\engine-backend.json などの読み書き（engineBackend.ts と同じ約束）。"""

    def __init__(self, box: Path):
        self.box = box
        self.local = box / ".local"

    def _read(self, name: str) -> dict:
        try:
            value = json.loads((self.local / name).read_text(encoding="utf-8-sig"))
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    def saved_backend(self) -> str:
        return "rust" if self._read("engine-backend.json").get("backend") == "rust" else "python"

    def active_backend(self) -> str:
        """serve_editor_engine.bat が選ぶもの（--engine の指定が保存された選択に優先する）。"""
        override = os.environ.get("KATARIBE_ENGINE_BACKEND", "").lower()
        return override if override in ("python", "rust") else self.saved_backend()

    def pytorch_present(self) -> bool:
        venv = self.local / "venv"
        site = [venv / "Lib" / "site-packages"] if os.name == "nt" else venv.glob("lib/python3*/site-packages")
        return any((folder / "torch" / "__init__.py").is_file() for folder in site)

    def rust_paths(self) -> tuple[Path, Path]:
        base = self.local / "rust-engine"
        return (Path(os.environ.get("KATARIBE_RS_EXE") or base / "kataribe-rs.exe"),
                Path(os.environ.get("KATARIBE_RS_PLANS") or base / "plans"))

    def rust_installed(self) -> bool:
        exe, plans = self.rust_paths()
        return exe.is_file() and plans.exists() and not (exe.parent / "install.partial").exists()

    def fallback_notice(self) -> dict | None:
        value = self._read("engine-fallback.json")
        if not isinstance(value.get("reason"), str):
            return None
        return {"reason": value["reason"], "switchedToPython": value.get("switchedToPython") is True,
                "at": value.get("at") if isinstance(value.get("at"), str) else ""}

    def info(self) -> dict:
        info = {"backend": self.active_backend(), "rustAvailable": self.rust_installed(),
                "pytorchPresent": self.pytorch_present(), "debugConsole": False}
        notice = self.fallback_notice()
        if notice:
            info["fallbackNotice"] = notice
        return info

    def _write_json(self, name: str, payload: dict) -> None:
        self.local.mkdir(parents=True, exist_ok=True)
        target = self.local / name
        tmp = self.local / f"{name}.tmp"
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, target)

    def write_backend(self, backend: str) -> None:
        if backend not in ("python", "rust"):
            raise ValueError(f"unknown engine backend: {backend}")
        if backend == "rust" and not self.rust_installed():
            raise ValueError("Rust 版エンジンがインストールされていません")
        current = self._read("engine-backend.json")
        current["backend"] = backend
        self._write_json("engine-backend.json", current)
        # 選んだものが --engine の指定より優先される（このセッションの途中からは）
        os.environ.pop("KATARIBE_ENGINE_BACKEND", None)

    def write_fallback(self, reason: str) -> bool:
        """Rust 版が落ちたとき。PyTorch があれば選択を Python に戻して通知を残す（戻したら True）。"""
        switched = self.pytorch_present()
        if switched:
            self.write_backend("python")
        self._write_json("engine-fallback.json", {
            "reason": reason, "switchedToPython": switched,
            "at": datetime.now(timezone.utc).isoformat()})
        return switched

    def clear_fallback(self) -> None:
        try:
            (self.local / "engine-fallback.json").unlink()
        except OSError:
            pass


class ComponentJob:
    """コンポーネントのインストール・削除を 1 つずつ走らせ、進み具合を覚える（components.ts の ComponentJob と同じ）。"""

    def __init__(self, box: Path):
        self.box = box
        self._lock = threading.Lock()
        self._state = {"running": False, "percent": 0, "text": "", "log": ""}

    @property
    def current(self) -> dict:
        with self._lock:
            return dict(self._state)

    def _script(self) -> Path:
        script = self.box / "tools" / "components.ps1"
        if not script.is_file():
            raise FileNotFoundError(f"tools\\components.ps1 が見つかりません: {script}")
        return script

    def _spawn(self, args: list[str]) -> subprocess.Popen:
        if os.name != "nt":  # components.ps1 は Windows 用
            raise RuntimeError("Linux では、ここから入れたり消したりできません。TensorRT は ./setup.sh --trt で入れてください")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        return subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
             str(self._script()), *args],
            cwd=str(self.box), stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags,
            encoding="utf-8", errors="replace")

    def list(self) -> dict:
        process = self._spawn(["-Action", "list"])
        out, err = process.communicate(timeout=300)
        for line in out.splitlines():
            if line.startswith("{"):
                return json.loads(line)
        raise RuntimeError(f"コンポーネント一覧の取得に失敗しました（終了コード {process.returncode}）: {err[:300]}")

    def run(self, request: dict) -> dict:
        args = build_components_args(request)
        with self._lock:
            if self._state["running"]:
                raise RuntimeError("別のコンポーネント処理が実行中です")
            self._state = {"running": True, "percent": 0, "text": "", "log": ""}
        size = error_code = error_message = None
        try:
            process = self._spawn(args)
            stderr_chunks: list[str] = []
            threading.Thread(target=lambda: stderr_chunks.append(process.stderr.read()), daemon=True).start()
            for raw in process.stdout:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                m = re.match(r"^PROGRESS (\d+) (.*)$", line)
                if m:
                    with self._lock:
                        self._state.update(percent=int(m.group(1)), text=m.group(2))
                elif line.startswith("LOG "):
                    with self._lock:
                        self._state["log"] = line[4:]
                elif re.match(r"^DONE (\d+)", line):
                    size = int(re.match(r"^DONE (\d+)", line).group(1))
                else:
                    m = re.match(r"^ERROR ([a-z-]+): (.*)$", line)
                    if m:
                        error_code, error_message = m.group(1), m.group(2)
                    elif line.startswith("ERROR "):
                        error_code, error_message = "install-failed", line[6:]
            process.wait()
            if error_code is None and process.returncode != 0:
                error_code = "install-failed"
                error_message = ("".join(stderr_chunks)[:500]) or f"終了コード {process.returncode}"
            if error_code is None and size is None:
                error_code, error_message = "install-failed", "処理の完了が確認できませんでした"
        except Exception as exc:  # noqa: BLE001
            error_code, error_message = "install-failed", str(exc)
        finally:
            with self._lock:
                self._state["running"] = False
        if error_code is None:
            return {"ok": True, "bytes": size}
        return {"ok": False, "errorCode": error_code, "errorMessage": error_message, "bytes": size}


class SessionControl:
    """HTTP サーバーと、エンジンの止め方・起動のしかたを持つ側（BrowserSession）との橋渡し。"""

    def __init__(self, box: Path, ui_origin: str, port: int, stop_engine, start_engine):
        self.box = box
        self.ui_origin = ui_origin
        self.port = port
        self.state = BoxState(box)
        self.job = ComponentJob(box)
        self.token = secrets.token_urlsafe(32)
        self.stop_engine = stop_engine
        self.start_engine = start_engine
        self._engine_lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None

    # ---- operations ---------------------------------------------------------------------------------------
    def restart_engine(self) -> None:
        with self._engine_lock:
            self.stop_engine()
            self.start_engine()

    def run_component(self, request: dict) -> dict:
        build_components_args(request)  # validate before stopping anything
        if self.job.current["running"]:
            raise RuntimeError("別のコンポーネント処理が実行中です")
        stopped = (request.get("action") != "accept-trt-license"
                   and request["component"] in engine_parts_in_use(self.state.active_backend()))
        if stopped:
            with self._engine_lock:
                self.stop_engine()
        result = self.job.run(request)
        result["engineStopped"] = stopped
        return result

    # ---- HTTP ---------------------------------------------------------------------------------------------
    def serve(self) -> None:
        control = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):  # コンソールを埋めない
                pass

            def _host_ok(self) -> bool:
                host = (self.headers.get("Host") or "").split(":")[0].lower()
                return host in ("127.0.0.1", "localhost")

            def _origin_ok(self) -> bool:
                return self.headers.get("Origin") == control.ui_origin

            def _cors(self) -> None:
                self.send_header("Access-Control-Allow-Origin", control.ui_origin)
                self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Control-Session")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Vary", "Origin")

            def _json(self, status: int, body) -> None:
                data = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self._cors()
                self.end_headers()
                self.wfile.write(data)

            def _body(self) -> dict:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 1 << 20:
                    raise ValueError("body too large")
                raw = self.rfile.read(length) if length else b"{}"
                value = json.loads(raw or b"{}")
                return value if isinstance(value, dict) else {}

            def _guard(self, needs_token: bool = True) -> bool:
                if not self._host_ok() or not self._origin_ok():
                    self._json(403, {"detail": "invalid local origin"})
                    return False
                if needs_token and self.headers.get("X-Control-Session") != control.token:
                    self._json(403, {"detail": "invalid session"})
                    return False
                return True

            def do_OPTIONS(self):  # noqa: N802
                if not (self._host_ok() and self._origin_ok()):
                    self.send_response(403)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(204)
                self._cors()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):  # noqa: N802
                path = self.path.split("?")[0]
                if path == "/session":
                    if self._guard(needs_token=False):
                        self._json(200, {"token": control.token})
                    return
                if not self._guard():
                    return
                try:
                    if path == "/backend":
                        self._json(200, control.state.info())
                    elif path == "/components":
                        self._json(200, control.job.list())
                    elif path == "/components/job":
                        self._json(200, control.job.current)
                    else:
                        self._json(404, {"detail": "not found"})
                except Exception as exc:  # noqa: BLE001
                    self._json(500, {"detail": str(exc)})

            def do_POST(self):  # noqa: N802
                path = self.path.split("?")[0]
                if not self._guard():
                    return
                print(f"[control] POST {path}", flush=True)
                try:
                    body = self._body()
                    if path == "/backend":
                        control.state.write_backend(str(body.get("backend")))
                        self._json(200, {"ok": True})
                    elif path == "/ack-fallback":
                        control.state.clear_fallback()
                        self._json(200, {"ok": True})
                    elif path == "/restart-engine":
                        control.restart_engine()
                        self._json(200, {"ok": True})
                    elif path == "/components/run":
                        self._json(200, control.run_component(body.get("request") or {}))
                    else:
                        self._json(404, {"detail": "not found"})
                except ValueError as exc:
                    self._json(400, {"detail": str(exc)})
                except Exception as exc:  # noqa: BLE001
                    self._json(500, {"detail": str(exc)})

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, name="session-control", daemon=True).start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
