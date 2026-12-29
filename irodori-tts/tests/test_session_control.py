import json
import os
import socket
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import session_control

ORIGIN = "http://127.0.0.1:5173"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ArgumentWhitelistTests(unittest.TestCase):
    def test_known_values_pass(self):
        self.assertEqual(
            session_control.build_components_args(
                {"action": "remove", "component": "pytorch", "purgeCache": True}),
            ["-Action", "remove", "-Component", "pytorch", "-PurgeCache"])
        self.assertEqual(
            session_control.build_components_args(
                {"action": "install", "component": "rust", "acceptTrtLicense": True}),
            ["-Action", "install", "-Component", "rust", "-AcceptTrtLicense"])
        self.assertEqual(
            session_control.build_components_args(
                {"action": "install", "component": "triton-windows"}),
            ["-Action", "install", "-Component", "triton-windows"])
        self.assertEqual(
            session_control.build_components_args(
                {"action": "remove", "component": "triton-windows"}),
            ["-Action", "remove", "-Component", "triton-windows"])

    def test_accept_license_only_records_the_consent(self):
        self.assertEqual(session_control.build_components_args({"action": "accept-trt-license"}),
                         ["-Action", "accept-trt-license"])

    def test_unknown_or_unsafe_values_are_refused(self):
        for bad in ({"action": "format", "component": "pytorch"},
                    {"action": "remove", "component": "x"},
                    {"action": "remove", "component": "rust-plan", "name": "a b; calc"},
                    "remove pytorch"):
            with self.assertRaises(ValueError):
                session_control.build_components_args(bad)

    def test_parts_in_use_follow_the_running_engine(self):
        self.assertIn("pytorch", session_control.engine_parts_in_use("python"))
        self.assertIn("triton-windows", session_control.engine_parts_in_use("python"))
        self.assertNotIn("pytorch", session_control.engine_parts_in_use("rust"))
        self.assertNotIn("triton-windows", session_control.engine_parts_in_use("rust"))
        self.assertIn("rust", session_control.engine_parts_in_use("rust"))


class BoxStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.box = Path(self.tmp.name)
        self.state = session_control.BoxState(self.box)

    def tearDown(self):
        self.tmp.cleanup()

    def _rust(self):
        rust = self.box / ".local" / "rust-engine"
        (rust / "plans").mkdir(parents=True)
        (rust / "kataribe-rs.exe").write_bytes(b"x")

    def _torch(self):
        lib = ("Lib",) if os.name == "nt" else ("lib", "python3.11")
        torch = self.box.joinpath(".local", "venv", *lib, "site-packages", "torch")
        torch.mkdir(parents=True)
        (torch / "__init__.py").write_text("x")

    def test_defaults_to_python_and_refuses_rust_when_not_installed(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KATARIBE_ENGINE_BACKEND", None)
            self.assertEqual(self.state.active_backend(), "python")
            with self.assertRaises(ValueError):
                self.state.write_backend("rust")

    def test_override_wins_until_the_editor_chooses(self):
        self._rust()
        with patch.dict(os.environ, {"KATARIBE_ENGINE_BACKEND": "rust"}):
            self.assertEqual(self.state.active_backend(), "rust")
            self.state.write_backend("python")
            self.assertEqual(self.state.active_backend(), "python")

    def test_fallback_returns_to_python_only_when_pytorch_is_there(self):
        self._rust()
        self.state.write_backend("rust")
        self.assertFalse(self.state.write_fallback("crashed"))
        self.assertEqual(self.state.saved_backend(), "rust")
        self.assertFalse(self.state.fallback_notice()["switchedToPython"])
        self._torch()
        self.assertTrue(self.state.write_fallback("crashed"))
        self.assertEqual(self.state.saved_backend(), "python")
        self.assertEqual(self.state.info()["fallbackNotice"]["reason"], "crashed")
        self.state.clear_fallback()
        self.assertNotIn("fallbackNotice", self.state.info())

    def test_partial_install_is_not_installed(self):
        self._rust()
        (self.box / ".local" / "rust-engine" / "install.partial").write_text("x")
        self.assertFalse(self.state.info()["rustAvailable"])


class ControlServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.port = free_port()
        self.calls = []
        self.control = session_control.SessionControl(
            Path(self.tmp.name), ORIGIN, self.port,
            lambda: self.calls.append("stop"), lambda: self.calls.append("start"))
        self.control.serve()

    def tearDown(self):
        self.control.stop()
        self.tmp.cleanup()

    def _call(self, path, method="GET", origin=ORIGIN, token=None, body=None):
        headers = {}
        if origin:
            headers["Origin"] = origin
        if token:
            headers["X-Control-Session"] = token
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, None

    def test_other_origins_and_missing_tokens_are_refused(self):
        self.assertEqual(self._call("/session", origin="http://evil.example")[0], 403)
        self.assertEqual(self._call("/session", origin=None)[0], 403)
        status, body = self._call("/session")
        self.assertEqual(status, 200)
        token = body["token"]
        self.assertEqual(self._call("/backend")[0], 403)
        self.assertEqual(self._call("/backend", token="wrong")[0], 403)
        status, info = self._call("/backend", token=token)
        self.assertEqual(status, 200)
        self.assertEqual(info["backend"], "python")
        self.assertFalse(info["rustAvailable"])

    def test_restart_and_bad_requests(self):
        token = self._call("/session")[1]["token"]
        self.assertEqual(self._call("/restart-engine", "POST", token=token, body={})[0], 200)
        self.assertEqual(self.calls, ["stop", "start"])
        self.assertEqual(self._call("/backend", "POST", token=token, body={"backend": "rust"})[0], 400)
        self.assertEqual(self._call("/components/run", "POST", token=token,
                                    body={"request": {"action": "remove", "component": "../x"}})[0], 400)
        self.assertEqual(self.calls, ["stop", "start"])  # nothing was stopped for the refused request


if __name__ == "__main__":
    unittest.main()
