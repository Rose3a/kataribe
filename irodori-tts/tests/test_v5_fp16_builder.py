"""TensorRT 用 ONNX の BF16 を FP16 に替える処理（v5_fp16_builder.py）。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

BOX = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BOX / "irodori-tts" / "bf16-fallback"))

import v5_fp16_builder as builder  # noqa: E402


class Fp16BuilderTests(unittest.TestCase):
    def _model(self):
        """in_proj（転置して入る重み）・out_norm・チェックポイントに無い層 だけの小さなモデル。"""
        torch.manual_seed(0)
        model = torch.nn.Module()
        model.in_proj = torch.nn.Linear(3, 5)
        model.out_norm = torch.nn.Module()
        model.out_norm.weight = torch.nn.Parameter(torch.rand(5))
        model.text_encoder = torch.nn.Linear(3, 5)
        return model

    def test_weights_come_from_the_fp32_checkpoint(self):
        from onnx import TensorProto, helper
        from safetensors.torch import save_file

        model = self._model()
        fp32 = {k: v.clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            save_file(fp32, str(Path(folder) / "model.safetensors"))
            model.bfloat16()
            exact = builder.exact_weights(model, Path(folder) / "model.safetensors")
        self.assertTrue(torch.equal(model.out_norm.weight, fp32["out_norm.weight"]))  # 正規化は FP32 のまま入れる
        self.assertEqual(model.text_encoder.weight.dtype, torch.bfloat16)  # plan に入らない層は触らない

        def bf16(name, value):
            t = TensorProto(name=name, data_type=TensorProto.BFLOAT16, dims=value.shape)
            t.raw_data = value.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
            return t

        nodes = [helper.make_node("Constant", [], ["low"], value=bf16("low", torch.tensor(-1.0e9))),
                 helper.make_node("MatMul", ["x", "w"], ["h"]),
                 helper.make_node("Cast", ["h"], ["f"], to=TensorProto.FLOAT),
                 helper.make_node("Cast", ["f"], ["y"], to=TensorProto.BFLOAT16)]
        io = lambda n, *shape: helper.make_tensor_value_info(n, TensorProto.BFLOAT16, shape)
        graph = helper.make_graph(nodes, "g", [io("x", 1, 3)], [io("y", 1, 5)],
                                  [bf16("w", fp32["in_proj.weight"].T), bf16("other", torch.tensor([0.1]))])
        onnx_model = helper.make_model(graph)
        count = builder.to_fp16(onnx_model, exact)
        self.assertEqual(count, {"exact": 1, "rounded": 2, "casts": 1})
        weight, other = (np.frombuffer(t.raw_data, np.float16) for t in onnx_model.graph.initializer)
        np.testing.assert_array_equal(weight, fp32["in_proj.weight"].T.contiguous().half().numpy().ravel())
        np.testing.assert_array_equal(other, torch.tensor([0.1]).bfloat16().float().half().numpy())
        self.assertEqual(np.frombuffer(onnx_model.graph.node[0].attribute[0].t.raw_data, np.float16)[0], -65504.0)
        self.assertEqual([a.i for n in onnx_model.graph.node[2:] for a in n.attribute], [TensorProto.FLOAT, TensorProto.FLOAT16])
        self.assertNotIn(f"data_type: {TensorProto.BFLOAT16}", str(onnx_model))
        self.assertNotIn(f"elem_type: {TensorProto.BFLOAT16}", str(onnx_model))


if __name__ == "__main__":
    unittest.main()
