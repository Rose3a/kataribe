"""v5 の DiT を FP16 で動かす TensorRT 用 ONNX 変換（全層 FP16 / W8A8 の残りを FP16）。

TensorRT は FP16 の行列積を、途中の足し算も FP16 で行う。RTX 3060 では同じ形の BF16 の 1.6〜1.75 倍速く、
DiT 全体で 25〜33% 短い。仮数が 3 bit 多いので、FP32 との差も BF16 の約 1/3 になる。

v5_builder.py / v5_int8_builder.py で今までどおり BF16 の ONNX を作り、その中の BF16 をすべて FP16 に置き換える
（builder を書き換えないので、今までの plan はそのまま使える）。重みは BF16 で丸めた値ではなく、チェックポイントの
FP32 から直接 FP16 にする。

    v5_fp16_builder.py capture --base adaln
    v5_fp16_builder.py export  --base adaln --label v5_adaln_fp16      # adaln / bf16 / w8a8 / w8a8_bf16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import v5_builder as v5b  # noqa: E402

FP16_MAX = 65504.0
log = logging.getLogger("v5_fp16_builder")


def _key(raw: bytes) -> bytes:
    return hashlib.sha1(raw).digest()


def fp16_bytes(values: np.ndarray) -> bytes:
    """float32 → FP16 の生バイト列。入らない値（注意マスクの -1e9 など）は端に寄せる。"""
    return np.clip(values, -FP16_MAX, FP16_MAX).astype(np.float16).tobytes()


def exact_weights(model, checkpoint: Path | str) -> dict[bytes, bytes]:
    """BF16 にした重みのバイト列 → チェックポイントの FP32 から作った FP16 のバイト列。

    Linear の重みは ONNX では転置して入るので、両方の向きを登録する。正規化の係数は計算が FP32 なので、
    model の方を FP32 の値に替えておく（ONNX にも FP32 のまま入る）。
    """
    import torch
    from safetensors import safe_open

    exact = {}
    with safe_open(str(checkpoint), "pt") as handle:
        names = set(handle.keys())
        for name, param in model.named_parameters():
            if name not in names or name.split(".")[0] not in (
                    "in_proj", "cond_module", "delta_cond_module", "blocks", "out_norm", "out_proj"):
                continue
            value = handle.get_tensor(name)
            if type(param.data) is not torch.Tensor or value.dtype != torch.float32 or value.shape != param.shape:
                continue  # 量子化した層など
            if name.endswith("norm.weight"):
                param.data = value.to(param.device)
                continue
            for v in (value, value.T) if value.ndim == 2 else (value,):
                raw = v.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
                exact[_key(raw)] = fp16_bytes(v.contiguous().numpy())
    return exact


def to_fp16(model, exact: dict[bytes, bytes] | None = None) -> dict:
    """ONNX の中の BF16（重み・定数・Cast・入出力）をすべて FP16 にする。"""
    from onnx import TensorProto

    count = {"exact": 0, "rounded": 0, "casts": 0}

    def tensor(t):
        if t.data_type != TensorProto.BFLOAT16:
            return
        raw = t.raw_data or np.array(t.int32_data, np.uint16).tobytes()
        converted = (exact or {}).get(_key(raw))
        count["rounded" if converted is None else "exact"] += 1
        if converted is None:
            converted = fp16_bytes((np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32))
        t.ClearField("int32_data")
        t.data_type, t.raw_data = TensorProto.FLOAT16, converted

    for t in model.graph.initializer:
        tensor(t)
    for v in (*model.graph.input, *model.graph.output, *model.graph.value_info):
        if v.type.tensor_type.elem_type == TensorProto.BFLOAT16:
            v.type.tensor_type.elem_type = TensorProto.FLOAT16
    for node in model.graph.node:
        for a in node.attribute:
            if a.HasField("t"):
                tensor(a.t)
            elif node.op_type == "Cast" and a.name == "to" and a.i == TensorProto.BFLOAT16:
                a.i = TensorProto.FLOAT16
                count["casts"] += 1
    return count


def _base(name: str):
    """(capture, export)。どちらも今までの builder のもの。"""
    if name.startswith("w8a8"):
        import v5_int8_builder as int8
        adaln = name == "w8a8"
        return lambda: int8.capture(use_adaln=adaln), lambda label: int8.export(label, use_adaln=adaln)
    return lambda: v5b.capture(use_adaln=name == "adaln"), lambda label: v5b.export(label, mode=name)


def export(label: str, base: str) -> Path:
    import onnx
    import torch

    load, exact = v5b._load_v5_runtime, {}

    def load_exact():
        rt = load()
        exact.update(exact_weights(rt.model, os.environ["IRODORI_CHECKPOINT"]))
        return rt

    v5b._load_v5_runtime = load_exact
    try:
        out = _base(base)[1](label)
    finally:
        v5b._load_v5_runtime = load
    model = onnx.load(str(out))
    count = to_fp16(model, exact)
    onnx.save(model, str(out))
    for path in v5b.WORK.glob("inputs_b*.pt"):  # 検証（trt_v5.py --verify）用の入力も plan の型にする
        xs = torch.load(path, weights_only=True, map_location="cpu")
        torch.save(tuple(x.half() if x.dtype == torch.bfloat16 else x for x in xs), path)
    manifest = v5b.artifact_path(label, ".export.json")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record.update({"fp16": count, "bytes": out.stat().st_size, "sha256": v5b.sha256(out)})
    manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("V5_FP16_EXPORTED", json.dumps(count), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("capture", "export"))
    parser.add_argument("--base", choices=("adaln", "bf16", "w8a8", "w8a8_bf16"), required=True)
    parser.add_argument("--label", default="v5_fp16")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    v5b._ensure_paths()
    if args.action == "capture":
        _base(args.base)[0]()
    else:
        export(args.label, args.base)


if __name__ == "__main__":
    main()
