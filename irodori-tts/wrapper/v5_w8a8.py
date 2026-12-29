"""本家の W8A8（Irodori-TTS-v5-Small-Quantized/int8-dynamic）を、速い経路で使えるようにする。

本家の W8A8 は、DiT の主な 96 層のほかに、エンコーダや文脈の K/V 変換など 448 層も INT8 になっている。
- PyTorch（CUDA・win-triton）: 448 層が INT8 のままだと CUDA Graph も Triton も使えず、torchao の計算で 1 行に
  約 6 秒かかる。読み込んだあとに BF16 へ戻す（restore）。戻す量は約 0.7GB。
- TensorRT: plan に要る活性の目盛り（trt_activation_amax）がメタデータに無い。96 層の重みは
  v5_quantize_w8a8.py の出力と同じなので、そこで測った値を同梱し（data/v5_w8a8_activation.json）、
  重みの scale の指紋が同じチェックポイントにだけ使う（別の重みに当てると音が崩れる）。
"""
from __future__ import annotations

import functools
import hashlib
import json
import struct
from pathlib import Path

QUANTIZATION = "int8_dynamic_activation_int8_weight"
BUNDLED = Path(__file__).resolve().parent / "data" / "v5_w8a8_activation.json"
OFFICIAL_SOURCE = "Aratako/Irodori-TTS-v5-Small-Quantized/int8-dynamic"
CORE = frozenset([f"attention.{n}" for n in ("wq", "wk", "wv", "gate", "wo")] + [f"mlp.{n}" for n in ("w1", "w2", "w3")])


def is_core(name: str) -> bool:
    """DiT の主な 96 層（blocks.N.attention.wq など）か。"""
    parts = name.split(".")
    return len(parts) == 4 and parts[0] == "blocks" and ".".join(parts[2:]) in CORE


# ------------------------------------------------------------------ 活性の目盛り
def _header(handle) -> tuple[dict, int]:
    size = struct.unpack("<Q", handle.read(8))[0]
    if not 0 < size <= 64 * 1024 * 1024:
        raise ValueError("invalid safetensors header")
    return json.loads(handle.read(size).decode("utf-8", "replace")), 8 + size


def fingerprint(checkpoint) -> str | None:
    """主な 96 層の scale（重みの各行の最大値から決まる。計 約 0.25MB）の sha256。96 層そろっていなければ None。"""
    with open(checkpoint, "rb") as handle:
        header, base = _header(handle)
        names = sorted(k for k in header if k.endswith("._weight_scale") and is_core(k.rsplit(".", 1)[0]))
        if len(names) != 96:
            return None
        h = hashlib.sha256()
        for name in names:
            begin, end = header[name]["data_offsets"]
            handle.seek(base + begin)
            h.update(f"{name}:{header[name]['dtype']}\n".encode())
            h.update(handle.read(end - begin))
    return h.hexdigest()


@functools.lru_cache(maxsize=16)
def _payload(path: str, _size: int, _mtime_ns: int) -> tuple[str, bool]:
    with open(path, "rb") as handle:
        header, _ = _header(handle)
    payload = json.loads((header.get("__metadata__") or {}).get("irodori_quantization_json") or "{}")
    if payload.get("quantization_type") != QUANTIZATION or payload.get("trt_activation_amax"):
        return json.dumps(payload), False
    bundled = json.loads(BUNDLED.read_text(encoding="utf-8"))
    if fingerprint(path) != bundled["fingerprint"]:
        return json.dumps(payload), False
    return json.dumps({**payload, **{k: bundled[k] for k in ("trt_activation_amax", "trt_bf16_activation")}}), True


def quantization_payload(checkpoint) -> tuple[dict, bool]:
    """（量子化のメタデータ。目盛りが無ければ同梱のものを足す, 同梱の目盛りを使ったか）"""
    path = Path(checkpoint).resolve()
    try:
        stat = path.stat()
        text, bundled = _payload(str(path), stat.st_size, stat.st_mtime_ns)
        return json.loads(text), bundled
    except (OSError, ValueError, TypeError, KeyError, AttributeError, struct.error):
        return {}, False


def uses_bundled_scales(checkpoint) -> bool:
    return quantization_payload(checkpoint)[1]


# ------------------------------------------------------------------ INT8 → BF16
def _is_w8a8_linear(module) -> bool:
    import torch
    weight = getattr(module, "weight", None)
    return (isinstance(module, torch.nn.Linear) and hasattr(weight, "qdata") and hasattr(weight, "scale")
            and getattr(weight, "act_quant_kwargs", None) is not None)


def restore(model, *, core: bool = False) -> int:
    """W8A8 の Linear を BF16（q × scale）に戻し、戻した層の数を返す。core=False なら DiT の主な 96 層は残す。

    INT8（重みだけ）や INT4 のモデルには何もしない。
    """
    import torch
    count = 0
    with torch.inference_mode(False), torch.no_grad():
        for name, module in model.named_modules():
            if not _is_w8a8_linear(module) or (is_core(name) and not core):
                continue
            weight = module.weight.data
            dense = (weight.qdata.float() * weight.scale.float().reshape(-1, 1)).to(torch.bfloat16)
            module.weight = torch.nn.Parameter(dense, requires_grad=False)
            count += 1
    return count


def has_int8_core(model) -> bool:
    return any(is_core(name) and _is_w8a8_linear(module) for name, module in model.named_modules())
