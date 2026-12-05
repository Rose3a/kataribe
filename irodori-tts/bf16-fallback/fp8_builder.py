"""Ada 以降（SM 8.9+: RTX 40 / 50 系・L4 / L40S / H100 / RTX PRO 6000）向けの FP8 (E4M3FN) W8A8 ONNX 変換。

BF16 の DiT ONNX の MatMul（定数の重み）を、ONNX opset 19+ の ``FLOAT8E4M3FN`` Q/DQ ノードへ置き換える。
TensorRT 10/11 の STRONGLY_TYPED ビルダーでそのままビルドでき、L4（SM 8.9）・RTX PRO 6000（SM 12.0）で
BF16 比 −22〜28%、現行 INT8 W8A8 比でも −5〜13% の高速化・plan 約 260 MB・ビルド約 1/3 を確認済み。

- 活性スケールは、W8A8 チェックポイントならメタデータ（``trt_activation_amax``）を全層そのまま使う。
  素の BF16 チェックポイントで ``IRODORI_FP8=1`` を指定した場合は、capture 入力での観測最大値 × 1.25 を使う。
- 同じ入力を共有する Linear（wq/wk/wv/gate、w1/w3）は int8_builder.py と同様に 1 つの MatMul + Split にまとめる。
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import int8_builder as ib  # noqa: E402

FP8_MAX = 448.0
CALIB_HEADROOM = 1.25
log = logging.getLogger("fp8_builder")


def gpu_supports_fp8() -> bool:
    """実行中の CUDA GPU がハードウェア FP8（Ada Lovelace SM 8.9 以降）に対応するか。"""
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        return (major, minor) >= (8, 9)
    except Exception:  # noqa: BLE001 - GPU 情報が取れない環境は非対応扱い
        return False


def quantize_fp8_e4m3fn(values: np.ndarray, scale: float) -> bytes:
    """float32 配列を scale で割って FLOAT8E4M3FN の生バイト列にする。"""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
    q = (t / float(scale)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.contiguous().view(torch.uint8).numpy().tobytes()


def rewrite_graph(model, layers: dict) -> tuple[list, list]:
    """BF16 の MatMul（定数の重み）を FP8 (E4M3FN) W8A8 の Q/DQ に置き換える。

    layers: {重みの BF16 生バイトの sha1: (層名, w_t (K, N) float32, amax float)}
    返り値: (置き換えた層, 見つからなかった層)
    """
    from onnx import TensorProto, helper, numpy_helper

    for opset in model.opset_import:
        if opset.domain == "" and opset.version < 19:
            opset.version = 19

    def bf16_tensor(name: str, values: np.ndarray):
        tensor = TensorProto()
        tensor.name, tensor.data_type = name, TensorProto.BFLOAT16
        tensor.dims.extend(values.shape)
        tensor.raw_data = ib.bf16_bytes(values)
        return tensor

    def fp8_tensor(name: str, raw_bytes: bytes, shape: tuple[int, ...]):
        tensor = TensorProto()
        tensor.name, tensor.data_type = name, TensorProto.FLOAT8E4M3FN
        tensor.dims.extend(shape)
        tensor.raw_data = raw_bytes
        return tensor

    inits = {i.name: i for i in model.graph.initializer}
    consts = {n.output[0]: n for n in model.graph.node if n.op_type == "Constant"}

    def weight_raw(name: str):
        tensor = inits.get(name)
        if tensor is None and name in consts:
            tensor = next(a.t for a in consts[name].attribute if a.name == "value")
        if tensor is None or tensor.data_type != TensorProto.BFLOAT16 or len(tensor.dims) != 2:
            return None
        return tensor.raw_data or numpy_helper.to_array(tensor).view(np.uint16).tobytes()

    matched, groups = {}, {}
    for node in model.graph.node:
        raw = weight_raw(node.input[1]) if node.op_type == "MatMul" else None
        entry = layers.get(ib.weight_key(raw)) if raw is not None else None
        if entry is not None:
            matched[id(node)] = entry
            groups.setdefault(node.input[0], []).append(node)
    first = {id(members[0]): members for members in groups.values()}

    nodes, new_inits, done = [], [], []
    for node in model.graph.node:
        if id(node) not in matched:
            nodes.append(node)
            continue
        members = first.get(id(node))
        if members is None:
            continue
        entries = [matched[id(m)] for m in members]
        tag = "fp8." + entries[0][0]
        w_cat = np.concatenate([e[1] for e in entries], axis=1)  # (K, N の合計) float32
        w_scale = float(max(float(np.abs(w_cat).max()), 1e-6) / FP8_MAX)
        w_q_bytes = quantize_fp8_e4m3fn(w_cat, w_scale)

        amax = max(float(e[2]) for e in entries)
        a_scale = float(max(amax, 1e-6) / FP8_MAX)

        new_inits += [
            fp8_tensor(tag + ".wq", w_q_bytes, w_cat.shape),
            bf16_tensor(tag + ".ws", np.array(w_scale, dtype=np.float32)),
            fp8_tensor(tag + ".wz", b"\x00", ()),
            bf16_tensor(tag + ".as", np.array(a_scale, dtype=np.float32)),
            fp8_tensor(tag + ".az", b"\x00", ()),
        ]
        nodes += [
            helper.make_node("DequantizeLinear", [tag + ".wq", tag + ".ws", tag + ".wz"],
                             [tag + ".w"], name=tag + ".wdq"),
            helper.make_node("QuantizeLinear", [node.input[0], tag + ".as", tag + ".az"],
                             [tag + ".aq"], name=tag + ".aq"),
            helper.make_node("DequantizeLinear", [tag + ".aq", tag + ".as", tag + ".az"],
                             [tag + ".a"], name=tag + ".adq"),
        ]
        if len(members) == 1:
            nodes.append(helper.make_node("MatMul", [tag + ".a", tag + ".w"], list(node.output),
                                          name=node.name or tag + ".mm"))
        else:
            sizes = np.array([e[1].shape[1] for e in entries], dtype=np.int64)
            new_inits.append(numpy_helper.from_array(sizes, tag + ".split"))
            nodes += [
                helper.make_node("MatMul", [tag + ".a", tag + ".w"], [tag + ".y"], name=tag + ".mm"),
                helper.make_node("Split", [tag + ".y", tag + ".split"],
                                 [m.output[0] for m in members], name=tag + ".split", axis=-1),
            ]
        done += [e[0] for e in entries]

    used = {i for n in nodes for i in n.input}
    keep = [i for i in model.graph.initializer if i.name in used]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep + new_inits)
    missing = sorted({entry[0] for entry in layers.values()} - set(done))
    return done, missing


def collect_layers_from_blocks(model, amax: dict) -> dict:
    """DiT の blocks 内の全 Linear から FP8 置き換え用の表を作る。

    重みは BF16 化済みのものを読む（W8A8 モデルの場合は int8_builder.dequantize_blocks の後に呼ぶ）。
    """
    import torch

    layers = {}
    for name, module in model.blocks.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        key = f"blocks.{name}"
        if key not in amax:
            continue
        w_t_bf16 = module.weight.detach().to(torch.bfloat16).T.contiguous()
        raw = w_t_bf16.view(torch.uint16).cpu().numpy().tobytes()
        layers[ib.weight_key(raw)] = (key, w_t_bf16.float().cpu().numpy(), float(amax[key]))
    if not layers:
        raise RuntimeError("FP8 対象の DiT Linear 層が見つかりません")
    return layers


def calibrate_amax(wrapper, inputs_list: list, model) -> dict:
    """活性スケールを持たない BF16 モデル向けに、capture 入力から各 Linear 層の活性 amax を計測する。"""
    import torch

    observed: dict[str, float] = {}
    handles = []

    def make_hook(key: str):
        def _hook(_mod, args):
            if not args or not isinstance(args[0], torch.Tensor):
                return
            val = float(args[0].detach().float().abs().max().item())
            if val > observed.get(key, 0.0):
                observed[key] = val
        return _hook

    for name, module in model.blocks.named_modules():
        if isinstance(module, torch.nn.Linear) and "adaln" not in name:
            key = f"blocks.{name}"
            handles.append(module.register_forward_pre_hook(make_hook(key)))
    try:
        with torch.no_grad():
            for xs in inputs_list:
                wrapper(*xs)
    finally:
        for h in handles:
            h.remove()
    return {k: max(v * CALIB_HEADROOM, 1e-6) for k, v in observed.items()}
