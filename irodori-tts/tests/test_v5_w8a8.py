"""本家の W8A8（目盛りなし・エンコーダも INT8）を速い経路で使うための処理の確認。モデルのファイルは要らない。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

BOX = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BOX / "irodori-tts" / "wrapper"))

import trt_v5  # noqa: E402
import tts_cli  # noqa: E402
import v5_w8a8  # noqa: E402
from editor_engine import EditorAdapter  # noqa: E402

LEAVES = sorted(v5_w8a8.CORE)


class Int8Weight(torch.Tensor):
    """torchao の Int8Tensor の代わり（qdata・scale・act_quant_kwargs だけを持つ）。"""


def int8_linear(seed=0, dynamic=True):
    g = torch.Generator().manual_seed(seed)
    linear = torch.nn.Linear(6, 4, bias=False)
    weight = torch.zeros(4, 6).as_subclass(Int8Weight)
    weight.qdata = torch.randint(-127, 128, (4, 6), generator=g, dtype=torch.int8)
    weight.scale = torch.rand(4, 1, generator=g)
    weight.act_quant_kwargs = object() if dynamic else None
    expected = (weight.qdata.float() * weight.scale).bfloat16()
    linear.__dict__["weight"] = types.SimpleNamespace(
        data=weight, qdata=weight.qdata, scale=weight.scale, act_quant_kwargs=weight.act_quant_kwargs)
    linear._parameters.pop("weight")
    return linear, expected


class Model(torch.nn.Module):
    def __init__(self, dynamic=True):
        super().__init__()
        self.expected = {}

        def add(parent, name, path):
            linear, self.expected[path] = int8_linear(len(self.expected), dynamic)
            parent.add_module(name, linear)
        block = torch.nn.Module()
        block.attention, block.mlp = torch.nn.Module(), torch.nn.Module()
        for leaf in [*LEAVES, "attention.wk_text"]:
            part, name = leaf.split(".")
            add(getattr(block, part), name, f"blocks.0.{leaf}")
        self.blocks = torch.nn.ModuleList([block])
        self.prefix_encoder = torch.nn.Module()
        self.prefix_encoder.blocks = torch.nn.ModuleList([torch.nn.Module()])
        self.prefix_encoder.blocks[0].attention = torch.nn.Module()
        add(self.prefix_encoder.blocks[0].attention, "wq", "prefix_encoder.blocks.0.attention.wq")


class RestoreTests(unittest.TestCase):
    def setUp(self):
        # 本物では module.weight = Parameter(...) が INT8 の Parameter を置き換える
        patcher = patch.object(torch.nn.Linear, "__setattr__", _set_weight, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def check(self, model, plain):
        for name, module in model.named_modules():
            if name in model.expected:
                self.assertEqual(not v5_w8a8._is_w8a8_linear(module), name in plain, name)
                if name in plain:
                    self.assertTrue(torch.equal(module.weight, model.expected[name]), name)

    def test_keeps_the_dit_core_unless_asked(self):
        model = Model()
        extra = {"blocks.0.attention.wk_text", "prefix_encoder.blocks.0.attention.wq"}
        self.assertEqual(v5_w8a8.restore(model), 2)
        self.check(model, extra)
        self.assertTrue(v5_w8a8.has_int8_core(model))
        self.assertEqual(v5_w8a8.restore(model), 0)
        self.assertEqual(v5_w8a8.restore(model, core=True), 8)
        self.check(model, set(model.expected))
        self.assertFalse(v5_w8a8.has_int8_core(model))

    def test_leaves_weight_only_int8_alone(self):
        self.assertEqual(v5_w8a8.restore(Model(dynamic=False), core=True), 0)

    def test_torch_backend_keeps_int8_only_for_the_triton_path(self):
        import triton_v5
        for graphs, triton, core_stays in ((True, True, True), (True, False, False), (False, True, False)):
            backend = types.SimpleNamespace(runtime=types.SimpleNamespace(model=Model()), _graphs_wanted=lambda g=graphs: g)
            with patch.object(triton_v5, "w8a8_supported", return_value=triton):
                tts_cli.TorchBackend._restore_w8a8(backend)
            self.assertEqual(v5_w8a8.has_int8_core(backend.runtime.model), core_stays, (graphs, triton))


def _set_weight(self, name, value):
    if name == "weight" and isinstance(value, torch.nn.Parameter):
        self.__dict__.pop("weight", None)
    torch.nn.Module.__setattr__(self, name, value)


def write_checkpoint(path, scale=1.0, amax=None, quantization=v5_w8a8.QUANTIZATION):
    tensors = {f"blocks.{i}.{leaf}._weight_scale": torch.full((3, 1), scale * (i + 1 + n / 10)).bfloat16()
               for i in range(12) for n, leaf in enumerate(LEAVES)}
    tensors["prefix_encoder.blocks.0.attention.wq._weight_scale"] = torch.rand(3, 1).bfloat16()
    payload = dict(quantization_type=quantization, **({"trt_activation_amax": amax} if amax else {}))
    save_file(tensors, str(path), {"config_json": json.dumps({"prefix_dim": 768, "flow_parameterization": "rf_velocity"}),
                                   "irodori_quantization_json": json.dumps(payload)})
    return path


class BundledScalesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.official = write_checkpoint(self.dir / "official.safetensors")
        bundled = {**json.loads(v5_w8a8.BUNDLED.read_text(encoding="utf-8")),
                   "fingerprint": v5_w8a8.fingerprint(self.official)}
        path = self.dir / "bundled.json"
        path.write_text(json.dumps(bundled), encoding="utf-8")
        for p in (patch.object(v5_w8a8, "BUNDLED", path), patch.dict(os.environ, {"IRODORI_FP8": "0", "IRODORI_FP16": "1"})):
            p.start()
            self.addCleanup(p.stop)
        v5_w8a8._payload.cache_clear()
        self.addCleanup(v5_w8a8._payload.cache_clear)

    def test_the_shipped_table_covers_the_96_layers(self):
        shipped = json.loads((BOX / "irodori-tts/wrapper/data/v5_w8a8_activation.json").read_text(encoding="utf-8"))
        self.assertEqual(set(shipped["trt_activation_amax"]), {f"blocks.{i}.{leaf}" for i in range(12) for leaf in LEAVES})
        self.assertTrue(all(v > 0 for v in shipped["trt_activation_amax"].values()))
        self.assertEqual(set(shipped["trt_bf16_activation"]), {f"blocks.{i}.mlp.w2" for i in range(12)})
        self.assertEqual(len(shipped["fingerprint"]), 64)

    def test_only_the_same_weights_get_the_bundled_scales(self):
        payload, bundled = v5_w8a8.quantization_payload(self.official)
        self.assertTrue(bundled)
        self.assertEqual(len(payload["trt_activation_amax"]), 96)
        self.assertEqual(trt_v5.plan_mode(self.official), "w8a8_fp16")
        other = write_checkpoint(self.dir / "tuned.safetensors", scale=1.5)
        self.assertFalse(v5_w8a8.uses_bundled_scales(other))
        with self.assertRaisesRegex(RuntimeError, "TensorRT"):
            trt_v5.plan_mode(other)
        weight_only = write_checkpoint(self.dir / "wo.safetensors", quantization="int8_weight_only")
        self.assertFalse(v5_w8a8.uses_bundled_scales(weight_only))
        own = write_checkpoint(self.dir / "own.safetensors", amax={"blocks.0.mlp.w1": 3.0})
        self.assertEqual(v5_w8a8.quantization_payload(own)[0]["trt_activation_amax"], {"blocks.0.mlp.w1": 3.0})
        self.assertFalse(v5_w8a8.uses_bundled_scales(own))
        self.assertEqual(v5_w8a8.quantization_payload(self.dir / "missing.safetensors"), ({}, False))

    def test_plan_key_gains_the_scales_only_for_the_bundled_case(self):
        own = write_checkpoint(self.dir / "own.safetensors", amax={"blocks.0.mlp.w1": 3.0})
        with patch.object(trt_v5, "v5_env_identity", return_value={"mode": "w8a8_fp16"}), \
             patch.object(trt_v5, "model_digest", return_value="m"):
            self.assertEqual(trt_v5.cache_identity(own), {"model": "m", "mode": "w8a8_fp16"})
            key = trt_v5.cache_identity(self.official)
        self.assertEqual(key["bundled_scales"], trt_v5.bundled_scales_identity()["bundled_scales"])
        self.assertIn("v5_official_w8a8_builder.py", key["bundled_scales"])

    def test_plan_build_goes_through_the_official_entry(self):
        calls = []

        def run(args, **_):
            calls.append([Path(a).name for a in args[1:3]])
            return types.SimpleNamespace(returncode=1)
        own = write_checkpoint(self.dir / "own.safetensors", amax={"blocks.0.mlp.w1": 3.0})
        for checkpoint, first in ((self.official, "v5_official_w8a8_builder.py"), (own, "v5_fp16_builder.py")):
            calls.clear()
            with patch.object(trt_v5, "v5_env_identity", return_value={"mode": "w8a8_fp16"}), \
                 patch.object(trt_v5, "BOX", self.dir), patch.object(trt_v5.subprocess, "run", run), \
                 self.assertRaises(RuntimeError):
                trt_v5._ensure_plan_mode(checkpoint, "w8a8_fp16", lambda *a: None, lambda m: None)
            self.assertEqual(calls[0][0], first)

    def test_editor_accepts_the_official_model_for_tensorrt(self):
        def info(local, source=v5_w8a8.OFFICIAL_SOURCE):
            import threading
            adapter = EditorAdapter.__new__(EditorAdapter)
            adapter.state_lock, adapter.settings, adapter._model_info_cache = threading.RLock(), {}, {}
            adapter._runtime_log = lambda *_: None
            adapter._resolve_local_model = lambda _: None
            adapter._hf_checkpoint_from_cache = lambda _: local
            adapter._read_hf_config = lambda _: EditorAdapter._config_from_metadata({
                "config_json": '{"prefix_dim": 768}',
                "irodori_quantization_json": json.dumps({"quantization_type": v5_w8a8.QUANTIZATION})})
            return adapter.model_info(source)["trtActivationScales"]
        self.assertTrue(info(None))  # まだダウンロードしていない
        self.assertTrue(info(self.official))
        self.assertFalse(info(write_checkpoint(self.dir / "tuned.safetensors", scale=1.5)))
        self.assertFalse(info(None, "someone/Other-Quantized/int8-dynamic"))


if __name__ == "__main__":
    unittest.main()
