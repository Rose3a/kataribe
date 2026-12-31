"""Windows Triton (triton_v5.py) のカーネル精度・CUDA Graph・フォールバックと
蒸留デコーダ FP16 融合版の単体テスト。"""
from __future__ import annotations

import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

BOX = Path(__file__).resolve().parents[2]
for p in (BOX / "irodori-tts" / "tests", BOX / "irodori-tts" / "wrapper", BOX / "runtime" / "irodori-v5"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codec_fp16  # noqa: E402
import gpu_kernels  # noqa: E402
import triton_v5  # noqa: E402
import velocity_graphs  # noqa: E402
from irodori_tts_v5 import rf  # noqa: E402
from irodori_tts_v5.config import ModelConfig  # noqa: E402
from test_v5_velocity_graph import _conditions, _Tiny  # noqa: E402


@unittest.skipUnless(triton_v5.supported(), "needs triton-windows and RTX 30+ GPU")
class TritonV5Tests(unittest.TestCase):
    def _ref_split_kv_gated(self, q, k, joint, ck, cv, mask_self, mask_ctx):
        rows, frames, heads, head_dim = q.shape
        v = joint[:, :, 2560:3840].view(rows, frames, heads, head_dim)
        g = joint[:, :, 3840:5120]
        kk = torch.cat((k, ck), dim=1).transpose(1, 2)
        vv = torch.cat((v, cv), dim=1).transpose(1, 2)
        allowed = torch.cat((mask_self, mask_ctx), dim=1)[:, None, None, :]
        # 全マスク行は NaN を防ぐため 0 にする
        out = torch.zeros(rows, heads, frames, head_dim, device=q.device, dtype=torch.float32)
        for b in range(rows):
            if allowed[b].any():
                y = F.scaled_dot_product_attention(
                    q[b : b + 1].float().transpose(1, 2),
                    kk[b : b + 1].float(),
                    vv[b : b + 1].float(),
                    attn_mask=allowed[b : b + 1],
                )
                out[b] = y[0]
        return (out.transpose(1, 2).reshape(rows, frames, -1) * torch.sigmoid(g.float())).half()

    @torch.inference_mode()
    def test_split_kv_gated_attn_matches_sdpa(self):
        gen = torch.Generator("cuda").manual_seed(42)
        for rows, frames, width in ((1, 17, 13), (3, 32, 32), (2, 75, 49), (1, 1, 1)):
            q = torch.randn(rows, frames, 20, 64, device="cuda", dtype=torch.float16, generator=gen)
            k = torch.randn(rows, frames, 20, 64, device="cuda", dtype=torch.float16, generator=gen)
            joint = torch.randn(rows, frames, 5120, device="cuda", dtype=torch.float16, generator=gen)
            ck = torch.randn(rows, width, 20, 64, device="cuda", dtype=torch.float16, generator=gen)
            cv = torch.randn(rows, width, 20, 64, device="cuda", dtype=torch.float16, generator=gen)
            mask_self = torch.ones(rows, frames, dtype=torch.bool, device="cuda")
            mask_ctx = torch.ones(rows, width, dtype=torch.bool, device="cuda")
            if frames > 3:
                mask_self[-1, -2:] = False
            if width > 3:
                mask_ctx[0, -2:] = False
            # 全マスク行テスト
            if rows >= 2:
                mask_self[0, :] = False
                mask_ctx[0, :] = False

            actual = triton_v5.split_kv_gated_attn(q, k, joint, ck, cv, mask_self, mask_ctx)
            expected = self._ref_split_kv_gated(q, k, joint, ck, cv, mask_self, mask_ctx)
            self.assertEqual(actual.shape, expected.shape)
            self.assertTrue(torch.isfinite(actual).all())
            max_err = (actual.float() - expected.float()).abs().max().item()
            self.assertLess(max_err, 1e-2, f"shape=({rows},{frames},{width}) max_err={max_err}")

    @torch.inference_mode()
    def test_w8a8_gemm_matches_reference(self):
        gen = torch.Generator("cuda").manual_seed(7)
        for m, n, k in ((32, 1280, 1280), (96, 5120, 1280), (45, 320, 1280)):
            aq = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8, generator=gen)
            bq = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8, generator=gen)
            a_s = (torch.rand(m, device="cuda", dtype=torch.float32, generator=gen) * 0.02 + 0.001)
            b_s = (torch.rand(n, device="cuda", dtype=torch.float32, generator=gen) * 0.02 + 0.001)
            actual = triton_v5.w8a8_gemm(aq, a_s, bq, b_s)
            ref = ((aq.float() @ bq.float().T) * (a_s[:, None] * b_s[None, :])).half()
            rel = ((actual.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)).item()
            self.assertLess(rel, 1e-3, f"shape=({m},{n},{k}) rel={rel}")

    def test_triton_fused_dit_matches_fp32_and_graphs(self):
        torch.manual_seed(0)
        cfg = ModelConfig()
        ref = _Tiny(cfg).cuda().eval()
        with torch.no_grad():
            for name, p in ref.named_parameters():
                if "_up." in name:
                    p.normal_(0, 0.02)
        model = copy.deepcopy(ref).bfloat16()
        with tempfile.TemporaryDirectory() as folder:
            from safetensors.torch import save_file
            ckpt = Path(folder) / "model.safetensors"
            save_file({k: v.contiguous().cpu() for k, v in ref.state_dict().items()}, str(ckpt))
            graph = velocity_graphs.install(model, checkpoint=ckpt)
            self.addCleanup(graph.clear)
            self.assertIsInstance(graph, triton_v5.TritonFusedVelocityGraphs)

            with torch.inference_mode():
                long = triton_v5.MAX_FRAMES + 1
                for rows, frames, text, seed in ((3, 40, 9, 1), (1, 40, 9, 1), (3, 61, 14, 2), (2, long, 40, 5)):
                    c = _conditions(cfg, rows, text, seed)
                    kv = [b.attention.project_context(c) for b in ref.blocks]
                    x = torch.randn(rows, frames, cfg.latent_dim, device="cuda",
                                    generator=torch.Generator("cuda").manual_seed(seed))
                    t = torch.full((rows,), 0.625, device="cuda")
                    mask = torch.ones(rows, frames, dtype=torch.bool, device="cuda")
                    mask[-1, -3:] = False
                    a = ref.velocity(x, t, c, mask, None, kv)
                    b = graph(x, t, c, mask, None, kv)
                    rel = ((a - b).norm() / a.norm()).item()
                    self.assertLess(rel, 0.015, (rows, frames, rel))
                    self.assertFalse(b[-1, -3:].any())

                # speaker_kv_scale 変更の追従
                c = _conditions(cfg, 1, 9, 1)
                kv = [b.attention.project_context(c) for b in ref.blocks]
                rf.scale_speaker_kv(kv, 3.0)
                x = torch.randn(1, 40, cfg.latent_dim, device="cuda")
                t = torch.full((1,), 0.625, device="cuda")
                mask = torch.ones(1, 40, dtype=torch.bool, device="cuda")
                a = ref.velocity(x, t, c, mask, None, kv)
                b = graph(x, t, c, mask, None, kv)
                self.assertLess(((a - b).norm() / a.norm()).item(), 0.015)

    def test_adaln_table_matches_direct_modulation_fp32_timesteps(self):
        import trt_v5

        torch.manual_seed(0)
        cfg = ModelConfig()
        ref = _Tiny(cfg).cuda().eval()
        with torch.no_grad():
            for name, p in ref.named_parameters():
                if "_up." in name:
                    p.normal_(0, 0.02)
        model = copy.deepcopy(ref).bfloat16()
        graph = triton_v5.TritonFusedVelocityGraphs(model)
        self.addCleanup(graph.clear)
        steps = trt_v5.v5_t_schedule(16, "sway", -1.0, "cuda")[:-1]
        with torch.inference_mode():
            sh_pre, sc_pre, ga_pre = graph.adaln_cache._get(("test", 16), steps)
            for i in (0, 5, 11, len(steps) - 1):
                cond = model._timestep_condition(steps[i : i + 1], None, torch.float16)
                sh_0, sc_0, ga_0 = graph._modulation(cond)
                for name, pre, cur in (("shift", sh_pre[i], sh_0), ("scale", sc_pre[i], sc_0), ("gate", ga_pre[i], ga_0)):
                    err = (pre.float() - cur.float()).abs().max().item()
                    self.assertLess(err, 1e-3, f"step={i} {name} max_err={err}")

    def test_disable_env_falls_back(self):
        cfg = ModelConfig()
        model = _Tiny(cfg).cuda().bfloat16().eval()
        with mock.patch.dict(os.environ, {"IRODORI_TRITON": "0"}):
            self.assertIsNone(triton_v5.install(model))
            g = velocity_graphs.install(model)
            self.assertIs(type(g), velocity_graphs.FusedVelocityGraphs)
            g.clear()


@unittest.skipUnless(gpu_kernels.supported(), "needs RTX 30+ GPU")
class DistilledFp16DecoderTests(unittest.TestCase):
    @torch.inference_mode()
    def test_distilled_fp16_matches_fp32(self):
        import codec_decoder
        try:
            dec, _ = codec_decoder.load_distilled_decoder("w768-48k")
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"w768-48k not cached: {exc}")
        ref = dec.cuda().float().eval()
        fast = codec_fp16.DistilledDecoderFp16(ref)
        z = torch.randn(1, 50, 32, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
        expected = ref(z.transpose(1, 2).contiguous())
        actual = fast(z)
        err = (expected - actual).square().sum().clamp_min(1e-30)
        snr = float(10 * torch.log10(expected.square().sum().clamp_min(1e-30) / err))
        self.assertGreater(snr, 45.0, f"SNR={snr:.2f} dB")


class EditorTritonBackendTests(unittest.TestCase):
    def test_triton_is_not_offered_on_rocm(self):
        # ROCm 版の torch は AMD の GPU を cuda として見せ、世代の番号（gfx942 → 9）も 8 以上になる。
        import importlib.util
        from unittest.mock import patch
        import gpu_kernels
        from editor_engine import EditorAdapter
        adapter = EditorAdapter.__new__(EditorAdapter)
        real = importlib.util.find_spec
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "get_device_capability", return_value=(9, 4)), \
                patch.object(torch.cuda, "is_bf16_supported", return_value=True), \
                patch.object(importlib.util, "find_spec",
                             lambda name, *a: None if name == "tensorrt" else (True if name == "triton" else real(name, *a))):
            with patch.object(torch.version, "cuda", None):
                available = adapter.available_backends()
                self.assertFalse(gpu_kernels.supported())
            with patch.object(torch.version, "cuda", "12.8"):
                self.assertTrue(adapter.available_backends()["triton"])
        self.assertTrue(available["cuda"])
        self.assertFalse(available["triton"])
        self.assertFalse(available["trt"])

    def test_available_backends_exposes_triton_key(self):
        import editor_engine

        adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
        avail = adapter.available_backends()
        self.assertIn("triton", avail)
        self.assertIsInstance(avail["triton"], bool)
        if gpu_kernels.supported() and triton_v5.supported():
            self.assertTrue(avail["triton"])

    def test_validate_accepts_and_rejects_triton(self):
        import editor_engine

        adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
        adapter._resolve_local_model = Path  # 手元のモデルの有無に左右されないように
        base = dict(editor_engine.EditorAdapter.DEFAULT_SETTINGS, backend="triton", model="model.safetensors")
        adapter.available_backends = lambda: {"cpu": True, "cuda": True, "triton": True, "trt": False, "radeon": False}
        adapter.validate(base)
        adapter.available_backends = lambda: {"cpu": True, "cuda": True, "triton": False, "trt": False, "radeon": False}
        with self.assertRaises(ValueError):
            adapter.validate(base)
        adapter.available_backends = lambda: {"cpu": True, "cuda": True, "trt": False, "radeon": False}
        with self.assertRaises(ValueError):
            adapter.validate(base)

    def test_build_delegate_impl_sets_irodori_triton_env(self):
        import editor_engine

        with tempfile.TemporaryDirectory() as folder:
            ckpt = Path(folder) / "model.safetensors"
            ckpt.write_bytes(b"")
            for backend, decoder, codec_backend, expected, expected_codec, expect_prepare in (
                ("triton", "full", "auto", "1", "0", False),  # Triton のデコーダ
                ("triton", "w768-48k", "auto", "1", "0", False),
                ("triton", "w768-48k", "trt", "1", "1", True),
                ("cuda", "full", "auto", "0", "0", False),
            ):
                adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
                adapter.settings = dict(editor_engine.EditorAdapter.DEFAULT_SETTINGS, backend=backend, model=str(ckpt),
                                        codec_decoder=decoder, codec_backend=codec_backend)
                adapter._set_progress = mock.Mock()
                adapter._runtime_log = mock.Mock()
                adapter._resolve_local_model = lambda _src, p=ckpt: p
                adapter.model_info = lambda *a, **kw: {}
                adapter._start_dictionary_lookup = lambda: None
                adapter._plan_path = lambda: Path("unused.plan")
                adapter.available_backends = lambda: {"cpu": True, "cuda": True, "triton": True, "trt": True, "radeon": False}
                adapter._prepare_trt_codec = mock.Mock()
                seen = {}

                def fake_adapter(*_args, **_kwargs):
                    seen["IRODORI_TRITON"] = os.environ.get("IRODORI_TRITON")
                    seen["IRODORI_TRT_CODEC"] = os.environ.get("IRODORI_TRT_CODEC")
                    return mock.Mock()

                with (
                    mock.patch.dict(os.environ, {}, clear=False),
                    mock.patch.object(editor_engine, "VoicevoxAdapter", side_effect=fake_adapter),
                ):
                    os.environ.pop("IRODORI_TRT_CODEC", None)
                    adapter._build_delegate_impl(prewarm=False)
                self.assertEqual(seen.get("IRODORI_TRITON"), expected, backend)
                self.assertEqual(seen.get("IRODORI_TRT_CODEC"), expected_codec, backend)
                if expect_prepare:
                    adapter._prepare_trt_codec.assert_called_once()
                else:
                    adapter._prepare_trt_codec.assert_not_called()

    def test_resolve_codec_backend_matrix(self):
        import editor_engine

        adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
        cases = [
            # (trt_avail, backend, codec_backend, env_off, expected)
            (True, "trt", "auto", False, "trt"),
            (True, "triton", "auto", False, "pytorch"),  # TensorRT が入っていても混ぜない
            (True, "cuda", "auto", False, "pytorch"),
            (True, "cpu", "auto", False, "pytorch"),
            (True, "radeon", "auto", False, "pytorch"),
            (False, "trt", "auto", False, "pytorch"),
            (False, "triton", "auto", False, "pytorch"),
            (True, "trt", "auto", True, "pytorch"),
            (True, "triton", "auto", True, "pytorch"),
            (True, "trt", "pytorch", False, "pytorch"),
            (True, "triton", "pytorch", False, "pytorch"),
            (True, "cuda", "trt", False, "trt"),
            (True, "triton", "trt", False, "trt"),
            (True, "trt", "trt", False, "trt"),
            (False, "cuda", "trt", False, "pytorch"),
            (True, "cpu", "trt", False, "pytorch"),
            (True, "radeon", "trt", False, "pytorch"),
        ]
        for trt_avail, backend, codec_backend, env_off, expected in cases:
            adapter.available_backends = lambda t=trt_avail: {
                "cpu": True, "cuda": True, "triton": True, "trt": t, "radeon": True,
            }
            settings = dict(
                editor_engine.EditorAdapter.DEFAULT_SETTINGS,
                backend=backend,
                codec_backend=codec_backend,
            )
            env = {"IRODORI_TRT_CODEC": "0"} if env_off else {}
            with mock.patch.dict(os.environ, env, clear=False):
                if not env_off:
                    os.environ.pop("IRODORI_TRT_CODEC", None)
                got = adapter._resolve_codec_backend(settings)
            self.assertEqual(
                got, expected,
                f"trt={trt_avail} backend={backend} codec_backend={codec_backend} env_off={env_off}",
            )

    def test_auto_follows_the_engine_for_every_decoder(self):
        import editor_engine

        adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
        adapter.available_backends = lambda: {"cpu": True, "cuda": True, "triton": True, "trt": True, "radeon": False}
        for backend, expected in (("trt", "trt"), ("triton", "pytorch"), ("cuda", "pytorch")):
            for decoder in ("full", "w768-48k", "w384-48k", "fast-24k"):
                settings = dict(editor_engine.EditorAdapter.DEFAULT_SETTINGS, backend=backend,
                                codec_backend="auto", codec_decoder=decoder)
                self.assertEqual(adapter._resolve_codec_backend(settings), expected, (backend, decoder))

    def test_validate_codec_backend(self):
        import editor_engine

        adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
        adapter._resolve_local_model = Path  # 手元のモデルの有無に左右されないように
        adapter.available_backends = lambda: {"cpu": True, "cuda": True, "triton": True, "trt": True, "radeon": True}
        for backend in ("cuda", "triton", "trt"):
            adapter.validate(dict(
                editor_engine.EditorAdapter.DEFAULT_SETTINGS,
                backend=backend, model="model.safetensors", codec_backend="trt",
            ))
        for backend in ("cpu", "radeon"):
            with self.assertRaises(ValueError):
                adapter.validate(dict(
                    editor_engine.EditorAdapter.DEFAULT_SETTINGS,
                    backend=backend, model="model.safetensors", codec_backend="trt",
                ))
        with self.assertRaises(ValueError):
            adapter.validate(dict(
                editor_engine.EditorAdapter.DEFAULT_SETTINGS,
                backend="cuda", model="model.safetensors", codec_backend="bogus",
            ))
        adapter.available_backends = lambda: {"cpu": True, "cuda": True, "triton": True, "trt": False, "radeon": False}
        with self.assertRaises(ValueError):
            adapter.validate(dict(
                editor_engine.EditorAdapter.DEFAULT_SETTINGS,
                backend="triton", model="model.safetensors", codec_backend="trt",
            ))
        adapter.validate(dict(
            editor_engine.EditorAdapter.DEFAULT_SETTINGS,
            backend="triton", model="model.safetensors", codec_backend="auto",
        ))
        adapter.validate(dict(
            editor_engine.EditorAdapter.DEFAULT_SETTINGS,
            backend="triton", model="model.safetensors", codec_backend="pytorch",
        ))

    def test_configure_codec_backend_reloads_and_build_restores_env(self):
        import threading
        import editor_engine

        with tempfile.TemporaryDirectory() as folder:
            ckpt = Path(folder) / "model.safetensors"
            ckpt.write_bytes(b"")
            adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
            adapter.state_lock = threading.Lock()
            adapter.operation_lock = threading.Lock()
            adapter.config_path = Path(folder) / "settings.json"
            adapter.settings = dict(
                editor_engine.EditorAdapter.DEFAULT_SETTINGS,
                backend="triton", model=str(ckpt), codec_backend="auto",
            )
            adapter.available_backends = lambda: {"cpu": True, "cuda": True, "triton": True, "trt": True, "radeon": False}
            adapter._cancel_warmup = mock.Mock()
            adapter._close_locked = mock.Mock()
            adapter._apply_asr_settings = mock.Mock()
            adapter._apply_keep_vram = mock.Mock()
            adapter._start_dictionary_lookup = lambda: None
            adapter.delegate = mock.Mock()
            adapter.schedule_prewarm = mock.Mock()
            adapter.status = lambda: dict(settings=dict(adapter.settings))
            adapter._set_progress = mock.Mock()
            adapter._runtime_log = mock.Mock()
            adapter._resolve_local_model = lambda _src, p=ckpt: p
            adapter.model_info = lambda *a, **kw: {}
            adapter._plan_path = lambda: Path("unused.plan")
            adapter._prepare_trt_codec = mock.Mock()

            adapter.configure({"codec_backend": "pytorch"})
            adapter._close_locked.assert_called_once()
            adapter.schedule_prewarm.assert_called_once()

            seen = []

            def fake_adapter(*_args, **_kwargs):
                seen.append(os.environ.get("IRODORI_TRT_CODEC"))
                return mock.Mock()

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(editor_engine, "VoicevoxAdapter", side_effect=fake_adapter),
            ):
                os.environ.pop("IRODORI_TRT_CODEC", None)
                adapter._build_delegate_impl(prewarm=False)
                self.assertIsNone(os.environ.get("IRODORI_TRT_CODEC"))
                adapter.configure({"codec_backend": "trt"})
                adapter._build_delegate_impl(prewarm=False)
                self.assertIsNone(os.environ.get("IRODORI_TRT_CODEC"))
            self.assertEqual(seen, ["0", "1"])


if __name__ == "__main__":
    unittest.main()
