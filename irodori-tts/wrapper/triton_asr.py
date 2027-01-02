"""Haas-ja-v1.5（ONNX int8 FastConformer + decoder.bin KDA/TDT）を win-triton で GPU 実行する。

追加のダウンロードや依存（onnx など）を増やさず、既存の models/asr/Haas-ja-v1.5-int8 を
そのまま読み込んで CUDA + Triton で高速化する。
無効化: IRODORI_TRITON=0 または IRODORI_TRITON_ASR=0。

主な構成:
1. 依存ゼロの軽量 protobuf パーサ（_parse_encoder_onnx）で encoder.onnx を解析し、
   encoder_weights.bin から memmap 経由で必要箇所だけ GPU へ置く（FiLM は speaker_weight=0 固定で省略）。
2. Triton カーネル（すべて動的長さに do_not_specialize 指定、ロード後の再コンパイルゼロ）:
   - _w8a8_gemm_kernel: 対称 INT8 Tensor Core GEMM（全 219 MatMulInteger が zero_point==0）
   - _layernorm_quant_kernel: 残差加算 + LayerNorm + per-row INT8 量子化を融合
   - _quant_row_kernel: SiLU（任意）+ per-row INT8 量子化
   - _qv_pos_kernel / _rel_pos_attn_kernel: 相対位置アテンション（rel_shift の Pad/Reshape/Slice を排除）
   - _glu_dwconv_silu_quant_kernel: GLU + Depthwise Conv1d(k=9) + SiLU + per-row INT8 量子化を融合
3. GPU log-mel フロントエンド（asr_timeline.log_mel と同じ float64 計算を GPU 上で実行）。
4. GPU 投機的ブロック Joint（幅 16）+ GPU KDA/TDT デコーダ（逐次貪欲と数学的に完全一致）。
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import triton_v5

VENDOR_DIR = Path(__file__).resolve().parent / "vendor"

EXPECTED_LAYERS = 24
ENCODER_DIM = 1024
JOINT_DIM = 640
NUM_HEADS = 8
HEAD_DIM = 128
CONV_KERNEL = 9
PE_CENTER = 4999
MAX_T = 1024  # 最大約 82 秒（Haas の 1 回の上限は 30 秒）
LN_EPS = 1e-5
DECODER_SPEC_BLOCK = 16
DEFAULT_MIN_FREE_VRAM = 1024 * 1024 * 1024  # 1 GiB

_TRITON_KERNELS = None


def supported() -> bool:
    """win-triton で Haas-ja ASR を動かしてよい環境か。"""
    if os.environ.get("IRODORI_TRITON_ASR", "1") == "0":
        return False
    return triton_v5.supported()


def enough_vram(min_free_bytes: int = DEFAULT_MIN_FREE_VRAM) -> bool:
    """空き VRAM が足りるか。取得できなければ False。"""
    try:
        free, _total = torch.cuda.mem_get_info()
        return int(free) >= int(min_free_bytes)
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------ 軽量 Protobuf パーサ（onnx 非依存）
def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _skip_field(buf: memoryview, pos: int, wire: int) -> int:
    if wire == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire == 1:
        return pos + 8
    if wire == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire == 5:
        return pos + 4
    raise ValueError(f"unsupported protobuf wire type: {wire}")


def _iter_fields(buf: memoryview, start: int = 0, end: int | None = None):
    if end is None:
        end = len(buf)
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire = tag & 7
        if wire == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire, val
        elif wire == 2:
            length, pos = _read_varint(buf, pos)
            yield field_num, wire, (pos, pos + length)
            pos += length
        else:
            pos = _skip_field(buf, pos, wire)


def _parse_string_pair(buf: memoryview, start: int, end: int) -> tuple[str, str]:
    key = ""
    value = ""
    for fnum, wire, data in _iter_fields(buf, start, end):
        if wire == 2:
            s = bytes(buf[data[0]:data[1]]).decode("utf-8")
            if fnum == 1:
                key = s
            elif fnum == 2:
                value = s
    return key, value


def _parse_tensor_proto(buf: memoryview, start: int, end: int) -> dict:
    name = ""
    data_type = 0
    dims: list[int] = []
    raw_data: bytes | None = None
    float_data: list[float] = []
    int32_data: list[int] = []
    ext: dict[str, str] = {}
    for fnum, wire, data in _iter_fields(buf, start, end):
        if fnum == 1:
            if wire == 0:
                dims.append(int(data))
            elif wire == 2:
                p, pe = data
                while p < pe:
                    v, p = _read_varint(buf, p)
                    dims.append(int(v))
        elif fnum == 2 and wire == 0:
            data_type = int(data)
        elif fnum == 4 and wire == 2:
            arr = np.frombuffer(bytes(buf[data[0]:data[1]]), dtype="<f4")
            float_data.extend(arr.tolist())
        elif fnum == 5:
            if wire == 0:
                int32_data.append(int(data))
            elif wire == 2:
                p, pe = data
                while p < pe:
                    v, p = _read_varint(buf, p)
                    int32_data.append(int(v))
        elif fnum == 8 and wire == 2:
            name = bytes(buf[data[0]:data[1]]).decode("utf-8")
        elif fnum == 9 and wire == 2:
            raw_data = bytes(buf[data[0]:data[1]])
        elif fnum == 13 and wire == 2:
            k, v = _parse_string_pair(buf, data[0], data[1])
            ext[k] = v
    return {
        "name": name,
        "data_type": data_type,
        "dims": tuple(dims),
        "raw_data": raw_data,
        "float_data": float_data,
        "int32_data": int32_data,
        "ext": ext,
    }


def _parse_node_proto(buf: memoryview, start: int, end: int) -> tuple[str, list[str], list[str]]:
    inputs: list[str] = []
    outputs: list[str] = []
    op_type = ""
    for fnum, wire, data in _iter_fields(buf, start, end):
        if wire != 2:
            continue
        if fnum == 1:
            inputs.append(bytes(buf[data[0]:data[1]]).decode("utf-8"))
        elif fnum == 2:
            outputs.append(bytes(buf[data[0]:data[1]]).decode("utf-8"))
        elif fnum == 4:
            op_type = bytes(buf[data[0]:data[1]]).decode("utf-8")
    return op_type, inputs, outputs


def _parse_encoder_onnx(onnx_path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    """encoder.onnx から (MatMulInteger 出力名 -> 重み initializer 名, initializer 辞書) を返す。"""
    raw = onnx_path.read_bytes()
    buf = memoryview(raw)
    graph_span: tuple[int, int] | None = None
    for fnum, wire, data in _iter_fields(buf):
        if fnum == 7 and wire == 2:
            graph_span = data
            break
    if graph_span is None:
        raise ValueError(f"encoder.onnx has no graph: {onnx_path}")

    mm_map: dict[str, str] = {}
    inits: dict[str, dict] = {}
    for fnum, wire, data in _iter_fields(buf, graph_span[0], graph_span[1]):
        if wire != 2:
            continue
        if fnum == 1:
            op_type, inputs, outputs = _parse_node_proto(buf, data[0], data[1])
            if op_type == "MatMulInteger" and len(inputs) >= 2 and outputs:
                mm_map[outputs[0]] = inputs[1]
        elif fnum == 5:
            info = _parse_tensor_proto(buf, data[0], data[1])
            if info["name"]:
                inits[info["name"]] = info
    return mm_map, inits


def _load_init_array(info: dict, weights_mm: np.memmap, directory: Path) -> np.ndarray:
    dtype_code = info["data_type"]
    if dtype_code == 1:
        dt = np.dtype("<f4")
    elif dtype_code == 3:
        dt = np.dtype("int8")
    else:
        raise ValueError(f"unsupported initializer dtype {dtype_code} for {info['name']}")
    dims = info["dims"]
    if info["raw_data"] is not None:
        return np.frombuffer(info["raw_data"], dtype=dt).reshape(dims)
    if info["float_data"] and dtype_code == 1:
        return np.asarray(info["float_data"], dtype=dt).reshape(dims)
    if info["int32_data"] and dtype_code == 3:
        return np.asarray(info["int32_data"], dtype=dt).reshape(dims)
    ext = info["ext"]
    loc = ext.get("location", "")
    if loc != "encoder_weights.bin":
        raise ValueError(f"unexpected external data location {loc!r} for {info['name']}")
    offset = int(ext.get("offset", "0"))
    length = int(ext.get("length", "0"))
    view = weights_mm[offset : offset + length].view(dt)
    return view.reshape(dims)


# ------------------------------------------------------------------ Triton カーネル
def _get_triton_kernels():
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    triton, tl = triton_v5._import_triton()

    @triton.jit(do_not_specialize=["M", "N", "K", "alpha"])
    def _w8a8_gemm_kernel(
        A_ptr, B_ptr, C_ptr,
        AS_ptr, BS_ptr, BIAS_ptr,
        M, N, K, alpha,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_FP16: tl.constexpr,
    ):
        """A_q [M, K] int8 @ B_q [N, K]^T int8 -> C [M, N] (fp16 or fp32). K は 64 の倍数、N は 128 の倍数。"""
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        m_mask = offs_m < M
        a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = B_ptr + offs_n[None, :] * K + offs_k[:, None]

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        for _ in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=m_mask[:, None], other=0)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K

        a_scale = tl.load(AS_ptr + offs_m, mask=m_mask, other=0.0)
        b_scale = tl.load(BS_ptr + offs_n)
        c = acc.to(tl.float32) * (a_scale[:, None] * b_scale[None, :])
        if HAS_BIAS:
            c = c + tl.load(BIAS_ptr + offs_n)[None, :]
        c = c * alpha
        c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
        if OUT_FP16:
            tl.store(c_ptrs, c.to(tl.float16), mask=m_mask[:, None])
        else:
            tl.store(c_ptrs, c, mask=m_mask[:, None])

    @triton.jit(do_not_specialize=["T", "alpha"])
    def _layernorm_quant_kernel(
        X_ptr, UPD_ptr, W_ptr, B_ptr,
        OUT_Q_ptr, OUT_S_ptr,
        T, alpha,
        D: tl.constexpr,
        EPS: tl.constexpr,
        HAS_UPD: tl.constexpr,
        WRITE_X_NORM: tl.constexpr,
        DO_QUANT: tl.constexpr = True,
    ):
        """(任意: x += alpha * upd) → LayerNorm(x, w, b) → (任意: per-row 対称 INT8 量子化)。"""
        row = tl.program_id(0)
        offs = tl.arange(0, D)
        base = row * D + offs
        x = tl.load(X_ptr + base).to(tl.float32)
        if HAS_UPD:
            u = tl.load(UPD_ptr + base).to(tl.float32)
            x = x + alpha * u
            if not WRITE_X_NORM:
                tl.store(X_ptr + base, x)
        mean = tl.sum(x, axis=0) / D
        diff = x - mean
        var = tl.sum(diff * diff, axis=0) / D
        rstd = tl.rsqrt(var + EPS)
        w = tl.load(W_ptr + offs).to(tl.float32)
        b = tl.load(B_ptr + offs).to(tl.float32)
        y = diff * rstd * w + b
        if WRITE_X_NORM:
            tl.store(X_ptr + base, y)
        if DO_QUANT:
            amax = tl.max(tl.abs(y), axis=0)
            sc = amax / 127.0
            inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
            q = tl.extra.cuda.libdevice.rint(y * inv_sc)
            q = tl.maximum(tl.minimum(q, 127.0), -127.0).to(tl.int8)
            tl.store(OUT_Q_ptr + base, q)
            tl.store(OUT_S_ptr + row, sc)

    @triton.jit(do_not_specialize=["T"])
    def _quant_row_kernel(
        X_ptr, OUT_Q_ptr, OUT_S_ptr,
        T,
        D: tl.constexpr,
        SILU: tl.constexpr,
    ):
        """(任意: SiLU) → per-row 対称 INT8 量子化。"""
        row = tl.program_id(0)
        offs = tl.arange(0, D)
        base = row * D + offs
        x = tl.load(X_ptr + base).to(tl.float32)
        if SILU:
            x = x * tl.sigmoid(x)
        amax = tl.max(tl.abs(x), axis=0)
        sc = amax / 127.0
        inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        q = tl.extra.cuda.libdevice.rint(x * inv_sc)
        q = tl.maximum(tl.minimum(q, 127.0), -127.0).to(tl.int8)
        tl.store(OUT_Q_ptr + base, q)
        tl.store(OUT_S_ptr + row, sc)

    @triton.jit(do_not_specialize=["T", "P_LEN"])
    def _qv_pos_kernel(
        QKV_ptr, POS_ptr, POS_BIAS_V_ptr, BD_ptr,
        T, P_LEN,
        H: tl.constexpr,
        HEAD_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """bd[h, m, p] = (q[m, h] + pos_bias_v[h]) @ pos[p, h]^T。"""
        pid_m = tl.program_id(0)
        pid_p = tl.program_id(1)
        h = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_p = pid_p * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_D)
        m_valid = offs_m < T
        p_valid = offs_p < P_LEN

        q_stride_t = 3 * H * HEAD_D
        q_ptrs = QKV_ptr + offs_m[:, None] * q_stride_t + h * HEAD_D + offs_d[None, :]
        q = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0).to(tl.float32)
        bv = tl.load(POS_BIAS_V_ptr + h * HEAD_D + offs_d).to(tl.float32)
        qv = (q + bv[None, :]).to(tl.float16)

        pos_stride_t = H * HEAD_D
        p_ptrs = POS_ptr + offs_p[None, :] * pos_stride_t + h * HEAD_D + offs_d[:, None]
        p = tl.load(p_ptrs, mask=p_valid[None, :], other=0.0).to(tl.float16)

        acc = tl.dot(qv, p, out_dtype=tl.float32)
        bd_ptrs = BD_ptr + h * T * P_LEN + offs_m[:, None] * P_LEN + offs_p[None, :]
        tl.store(bd_ptrs, acc, mask=m_valid[:, None] & p_valid[None, :])

    @triton.jit(do_not_specialize=["T", "P_LEN"])
    def _rel_pos_attn_kernel(
        QKV_ptr, POS_BIAS_U_ptr, BD_ptr, OUT_ptr,
        T, P_LEN,
        sm_scale,
        H: tl.constexpr,
        HEAD_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """FastConformer 相対位置アテンション（rel_shift をインデックス計算で直接参照）。"""
        pid_m = tl.program_id(0)
        h = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_D)
        m_valid = offs_m < T

        qkv_stride_t = 3 * H * HEAD_D
        q_ptrs = QKV_ptr + offs_m[:, None] * qkv_stride_t + h * HEAD_D + offs_d[None, :]
        q = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0).to(tl.float32)
        bu = tl.load(POS_BIAS_U_ptr + h * HEAD_D + offs_d).to(tl.float32)
        qu = (q + bu[None, :]).to(tl.float16)

        k_base = QKV_ptr + H * HEAD_D + h * HEAD_D
        v_base = QKV_ptr + 2 * H * HEAD_D + h * HEAD_D
        bd_base = BD_ptr + h * T * P_LEN

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_D], dtype=tl.float32)

        for start_n in range(0, T, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = offs_n < T
            k_ptrs = k_base + offs_n[None, :] * qkv_stride_t + offs_d[:, None]
            k = tl.load(k_ptrs, mask=n_valid[None, :], other=0.0).to(tl.float16)
            ac = tl.dot(qu, k, out_dtype=tl.float32)

            rel_idx = (T - 1) + offs_n[None, :] - offs_m[:, None]
            mask_mn = m_valid[:, None] & n_valid[None, :]
            bd = tl.load(bd_base + offs_m[:, None] * P_LEN + rel_idx, mask=mask_mn, other=0.0)

            qk = (ac + bd) * sm_scale
            qk = tl.where(n_valid[None, :], qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(qk - m_ij[:, None])
            p = tl.where(n_valid[None, :], p, 0.0)

            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v_ptrs = v_base + offs_n[:, None] * qkv_stride_t + offs_d[None, :]
            v = tl.load(v_ptrs, mask=n_valid[:, None], other=0.0).to(tl.float16)
            acc = tl.dot(p.to(tl.float16), v, acc, out_dtype=tl.float32)
            m_i = m_ij

        acc = acc * (1.0 / l_i)[:, None]
        o_ptrs = OUT_ptr + offs_m[:, None] * (H * HEAD_D) + h * HEAD_D + offs_d[None, :]
        tl.store(o_ptrs, acc.to(tl.float16), mask=m_valid[:, None])

    @triton.jit(do_not_specialize=["T"])
    def _glu_dwconv_silu_quant_kernel(
        PW1_ptr, DW_W_ptr, DW_B_ptr,
        OUT_Q_ptr, OUT_S_ptr,
        T,
        C: tl.constexpr,
        K: tl.constexpr,
    ):
        """GLU + Depthwise Conv1d(k=9, pad=4) + SiLU + per-row INT8 量子化（転置ゼロ）。"""
        t = tl.program_id(0)
        c = tl.arange(0, C)
        HALF: tl.constexpr = K // 2
        acc = tl.load(DW_B_ptr + c).to(tl.float32)
        for k in tl.static_range(K):
            r = t + k - HALF
            valid = (r >= 0) & (r < T)
            row_base = PW1_ptr + r * (2 * C)
            a = tl.load(row_base + c, mask=valid, other=0.0).to(tl.float32)
            b = tl.load(row_base + C + c, mask=valid, other=0.0).to(tl.float32)
            g = a * tl.sigmoid(b)
            w = tl.load(DW_W_ptr + k * C + c).to(tl.float32)
            acc += g * w
        y = acc * tl.sigmoid(acc)
        amax = tl.max(tl.abs(y), axis=0)
        sc = amax / 127.0
        inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        q = tl.extra.cuda.libdevice.rint(y * inv_sc)
        q = tl.maximum(tl.minimum(q, 127.0), -127.0).to(tl.int8)
        tl.store(OUT_Q_ptr + t * C + c, q)
        tl.store(OUT_S_ptr + t, sc)

    _TRITON_KERNELS = (
        _w8a8_gemm_kernel,
        _layernorm_quant_kernel,
        _quant_row_kernel,
        _qv_pos_kernel,
        _rel_pos_attn_kernel,
        _glu_dwconv_silu_quant_kernel,
    )
    return _TRITON_KERNELS


def _quant_rows_host(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ロード時の 1 回だけ pe を per-row 対称 INT8 量子化する。"""
    x_f32 = np.asarray(x, dtype=np.float32)
    amax = np.max(np.abs(x_f32), axis=-1)
    scale = amax / np.float32(127.0)
    inv = np.where(amax > 0.0, np.float32(127.0) / np.maximum(amax, np.float32(1e-30)), np.float32(0.0))
    q = np.clip(np.rint(x_f32 * inv[..., None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scale, dtype=np.float32)


def _gemm(a_q, a_s, b_q, b_s, out, bias=None, alpha: float = 1.0, out_fp16: bool = False):
    triton, _ = triton_v5._import_triton()
    gemm_kernel = _get_triton_kernels()[0]
    m, k = a_q.shape
    n = b_q.shape[0]
    if m <= 64:
        bm, bn, bk, warps = 32, 64, 64, 4
    else:
        bm, bn, bk, warps = 64, 128, 64, 8
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    bias_ptr = bias if bias is not None else b_s
    gemm_kernel[grid](
        a_q, b_q, out,
        a_s, b_s, bias_ptr,
        m, n, k, float(alpha),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8,
        HAS_BIAS=bias is not None,
        OUT_FP16=out_fp16,
        num_warps=warps, num_stages=3,
    )
    return out


# ------------------------------------------------------------------ GPU Log-Mel フロントエンド
class _GpuMelFrontend:
    """asr_timeline.log_mel と同じ float64 計算を GPU 上で行う。"""

    def __init__(self, directory: Path, mel_cfg: dict, device: torch.device):
        self.n_fft = int(mel_cfg["n_fft"])
        self.hop = int(mel_cfg["hop"])
        self.preemph = np.float32(mel_cfg["preemph"])
        self.log_guard = float(np.float32(mel_cfg["log_guard"]))
        self.std_eps = float(mel_cfg["std_eps"])
        self.n_mels = int(mel_cfg["n_mels"])
        self.device = device

        n_bins = self.n_fft // 2 + 1
        win = np.fromfile(directory / "mel_window.f32", dtype="<f4")
        padded = np.zeros(self.n_fft, dtype=np.float32)
        left = (self.n_fft - win.size) // 2
        padded[left : left + win.size] = win
        self.window = torch.from_numpy(padded).to(device=device, dtype=torch.float32)

        bank = np.fromfile(directory / "mel_filterbank.f32", dtype="<f4").reshape(self.n_mels, n_bins)
        self.filterbank64 = torch.from_numpy(bank.astype(np.float64)).to(device=device, dtype=torch.float64)

    def __call__(self, audio_np: np.ndarray) -> torch.Tensor:
        x_np = np.asarray(audio_np, dtype=np.float32).ravel()
        frames = x_np.size // self.hop
        if frames == 0:
            return torch.zeros((self.n_mels, 0), device=self.device, dtype=torch.float32)
        x = torch.from_numpy(np.ascontiguousarray(x_np)).to(device=self.device, dtype=torch.float32)
        half = self.n_fft // 2
        sig = torch.zeros(x.numel() + 2 * half, device=self.device, dtype=torch.float32)
        sig[half] = x[0]
        if x.numel() > 1:
            sig[half + 1 : half + x.numel()] = x[1:] - float(self.preemph) * x[:-1]
        windowed = torch.as_strided(sig, (frames, self.n_fft), (self.hop, 1)) * self.window
        spectrum = torch.fft.rfft(windowed.double(), n=self.n_fft, dim=1)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.log(self.filterbank64 @ power.transpose(0, 1) + self.log_guard)
        mel64 = mel.float().double()
        mean = mel64.mean(dim=1, keepdim=True)
        if frames > 1:
            std = torch.sqrt(((mel64 - mean).square().sum(dim=1, keepdim=True)) / (frames - 1))
        else:
            std = torch.zeros_like(mean)
        return ((mel64 - mean) / (std + self.std_eps)).float()


# ------------------------------------------------------------------ GPU KDA / TDT デコーダ
class _GpuDecoderWeights:
    """decoder.bin（NativeDecoderWeights）をそのまま FP32 で GPU へ載せたもの。"""

    def __init__(self, weights, device: torch.device):
        def gpu(arr: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.array(arr, dtype=np.float32, copy=True)).to(device=device)

        self.device = device
        self.pred_layers = int(weights.pred_layers)
        self.pred_hidden = int(weights.pred_hidden)
        self.kda_heads = int(weights.kda_heads)
        self.kda_head_dim = int(weights.kda_head_dim)
        self.kda_head_v_dim = int(weights.kda_head_v_dim)
        self.kda_conv = int(weights.kda_conv)
        self.joint_hidden = int(weights.joint_hidden)
        self.vocab_size = int(weights.vocab_size)
        self.n_durations = int(weights.n_durations)
        self.has_final_norm = bool(weights.has_final_norm)
        self.norm_eps = float(weights.norm_eps)
        self.qk_l2norm_eps = float(weights.qk_l2norm_eps)

        self.embed = gpu(weights.embed)
        self.modes = gpu(weights.modes)
        self.layers = []
        for layer in weights.layers:
            self.layers.append({
                "norm_w": gpu(layer.norm_w),
                "norm_b": gpu(layer.norm_b),
                "in_proj": gpu(layer.in_proj),
                "q_conv": gpu(layer.q_conv),
                "k_conv": gpu(layer.k_conv),
                "v_conv": gpu(layer.v_conv),
                "f1": gpu(layer.f1),
                "a": gpu(np.exp(layer.a_log))[:, None],
                "dt_bias": gpu(layer.dt_bias),
                "g1": gpu(layer.g1),
                "g1_bias": gpu(layer.g1_bias),
                "o_norm": gpu(layer.o_norm)[None, :],
                "o_proj": gpu(layer.o_proj),
            })
        self.final_norm_w = gpu(weights.final_norm_w) if self.has_final_norm else None
        self.final_norm_b = gpu(weights.final_norm_b) if self.has_final_norm else None
        self.joint_pred_w = gpu(weights.joint_pred_w)
        self.joint_pred_b = gpu(weights.joint_pred_b)
        self.joint_out_w = gpu(weights.joint_out_w)
        self.joint_out_b = gpu(weights.joint_out_b)


class _GpuDecoderSession:
    """投機的ブロック Joint（幅 16）+ 逐次 KDA 予測ネット（CUDA Graph 化、NativeDecoderSession と完全一致）。"""

    def __init__(self, w: _GpuDecoderWeights, durations, max_symbols: int | None, mode: int = 0,
                 *, use_cuda_graph: bool = True):
        self.w = w
        self.durations = tuple(int(d) for d in durations)
        self.max_symbols = max_symbols
        self.blank_id = w.vocab_size
        self._default_mode = int(mode)
        H, K, V, W = w.kda_heads, w.kda_head_dim, w.kda_head_v_dim, w.kda_conv
        HK, HV = H * K, H * V
        dev = w.device
        self._scale = 1.0 / math.sqrt(K)
        with torch.no_grad():
            self._label_buf = torch.zeros((1,), device=dev, dtype=torch.long)
            self._mode_buf = torch.zeros((w.pred_hidden,), device=dev, dtype=torch.float32)
            self._conv_q = [torch.zeros((HK, W), device=dev, dtype=torch.float32) for _ in range(w.pred_layers)]
            self._conv_k = [torch.zeros((HK, W), device=dev, dtype=torch.float32) for _ in range(w.pred_layers)]
            self._conv_v = [torch.zeros((HV, W), device=dev, dtype=torch.float32) for _ in range(w.pred_layers)]
            self._memory = [torch.zeros((H, K, V), device=dev, dtype=torch.float32) for _ in range(w.pred_layers)]
            self._pred_proj = torch.zeros(w.joint_hidden, device=dev, dtype=torch.float32)
            self._enc_win = torch.zeros((DECODER_SPEC_BLOCK, w.joint_hidden), device=dev, dtype=torch.float32)
            self._out_packed = torch.zeros((2, DECODER_SPEC_BLOCK), device=dev, dtype=torch.long)

        self._advance_graph: torch.cuda.CUDAGraph | None = None
        self._joint_graph: torch.cuda.CUDAGraph | None = None
        if use_cuda_graph and dev.type == "cuda":
            self._capture_graphs()
        self.reset(self._default_mode)

    def _capture_graphs(self) -> None:
        dev = self.w.device
        try:
            stream = torch.cuda.Stream(device=dev)
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream), torch.no_grad():
                self._label_buf.fill_(self.blank_id)
                self._mode_buf.copy_(self.w.modes[self._default_mode])
                for _ in range(3):
                    self._advance_body()
                    self._joint_body()
            torch.cuda.current_stream(dev).wait_stream(stream)
            stream.synchronize()

            adv_graph = torch.cuda.CUDAGraph()
            jnt_graph = torch.cuda.CUDAGraph()
            with torch.no_grad():
                with torch.cuda.graph(adv_graph, stream=stream):
                    self._advance_body()
                with torch.cuda.graph(jnt_graph, stream=stream):
                    self._joint_body()
            stream.synchronize()
            self._advance_graph = adv_graph
            self._joint_graph = jnt_graph
        except Exception:  # noqa: BLE001
            self._advance_graph = None
            self._joint_graph = None

    @staticmethod
    def _short_conv(x: torch.Tensor, cache: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        cache[:, :-1].copy_(cache[:, 1:].clone())
        cache[:, -1].copy_(x)
        return F.silu((cache * w).sum(dim=1))

    def _kda_step(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        w = self.w
        layer = w.layers[idx]
        H, K, V = w.kda_heads, w.kda_head_dim, w.kda_head_v_dim
        HK, HV = H * K, H * V

        proj = torch.mv(layer["in_proj"], x)
        q = self._short_conv(proj[:HK], self._conv_q[idx], layer["q_conv"]).view(H, K)
        k = self._short_conv(proj[HK : 2 * HK], self._conv_k[idx], layer["k_conv"]).view(H, K)
        v = self._short_conv(proj[2 * HK : 2 * HK + HV], self._conv_v[idx], layer["v_conv"]).view(H, V)
        f0 = proj[2 * HK + HV : 2 * HK + HV + V]
        g0 = proj[2 * HK + HV + V : 2 * HK + HV + 2 * V]
        beta = torch.sigmoid(proj[2 * HK + HV + 2 * V :])

        g = (torch.mv(layer["f1"], f0) + layer["dt_bias"]).view(H, K)
        gate = torch.sigmoid(torch.mv(layer["g1"], g0) + layer["g1_bias"]).view(H, V)

        q = q * (self._scale / torch.sqrt((q * q).sum(dim=1, keepdim=True) + w.qk_l2norm_eps))
        k = k / torch.sqrt((k * k).sum(dim=1, keepdim=True) + w.qk_l2norm_eps)
        decay = torch.exp(-layer["a"] * F.softplus(g))

        S = self._memory[idx]
        S.mul_(decay[:, :, None])
        kS = torch.bmm(k[:, None, :], S)[:, 0, :]
        delta = (v - kS) * beta[:, None]
        S.add_(k[:, :, None] * delta[:, None, :])
        o = torch.bmm(q[:, None, :], S)[:, 0, :]

        ms = (o * o).mean(dim=1, keepdim=True)
        rstd = torch.rsqrt(ms + w.norm_eps)
        o = o * rstd * layer["o_norm"] * gate
        return torch.mv(layer["o_proj"], o.reshape(HV))

    def _advance_body(self) -> None:
        w = self.w
        x = w.embed.index_select(0, self._label_buf).squeeze(0) + self._mode_buf
        for i, layer in enumerate(w.layers):
            normed = F.layer_norm(x, (w.pred_hidden,), layer["norm_w"], layer["norm_b"], w.norm_eps)
            x = x + self._kda_step(i, normed)
        if w.has_final_norm:
            x = F.layer_norm(x, (w.pred_hidden,), w.final_norm_w, w.final_norm_b, w.norm_eps)
        self._pred_proj.copy_(torch.mv(w.joint_pred_w, x) + w.joint_pred_b)

    def _joint_body(self) -> None:
        w = self.w
        h = F.relu(self._enc_win + self._pred_proj[None, :])
        logits = F.linear(h, w.joint_out_w, w.joint_out_b)
        n_labels = self.blank_id + 1
        self._out_packed[0].copy_(logits[:, :n_labels].argmax(dim=-1))
        self._out_packed[1].copy_(logits[:, n_labels:].argmax(dim=-1))

    def _run_advance(self, label: int) -> None:
        self._label_buf.fill_(int(label))
        if self._advance_graph is not None:
            self._advance_graph.replay()
        else:
            self._advance_body()

    def _joint_block(self, projected: torch.Tensor, start: int, stop: int) -> tuple[list[int], list[int]]:
        n = stop - start
        self._enc_win[:n].copy_(projected[start:stop])
        if self._joint_graph is not None:
            self._joint_graph.replay()
        else:
            self._joint_body()
        packed = self._out_packed[:, :n].cpu().tolist()
        return packed[0], [self.durations[i] for i in packed[1]]

    def reset(self, mode: int = 0) -> None:
        with torch.no_grad():
            for c in self._conv_q:
                c.zero_()
            for c in self._conv_k:
                c.zero_()
            for c in self._conv_v:
                c.zero_()
            for m in self._memory:
                m.zero_()
            self._mode_buf.copy_(self.w.modes[mode])
            self._run_advance(self.blank_id)

    def decode_records(self, projected: torch.Tensor, offset: float, frame: float,
                       mode: int | None = None) -> list[tuple[int, float]]:
        """haas_onnx.decoder.greedy_chunk と同じルールで (token, seconds) を返す。"""
        frames = int(projected.shape[0])
        if frames <= 0:
            return []
        self.reset(self._default_mode if mode is None else int(mode))
        records: list[tuple[int, float]] = []
        t = 0
        last_time, repeats = -1, 0
        cache_start = -1
        cache_tok: list[int] = []
        cache_dur: list[int] = []
        blank_id = self.blank_id
        max_symbols = self.max_symbols
        with torch.no_grad():
            while t < frames:
                if not (cache_start <= t < cache_start + len(cache_tok)):
                    cache_start = t
                    cache_tok, cache_dur = self._joint_block(
                        projected, t, min(t + DECODER_SPEC_BLOCK, frames))
                label_time = t
                idx = t - cache_start
                token, duration = cache_tok[idx], cache_dur[idx]
                if token == blank_id and duration == 0:
                    duration = 1
                t += duration
                while token == blank_id and t < frames:
                    if not (cache_start <= t < cache_start + len(cache_tok)):
                        cache_start = t
                        cache_tok, cache_dur = self._joint_block(
                            projected, t, min(t + DECODER_SPEC_BLOCK, frames))
                    label_time = t
                    idx = t - cache_start
                    token, duration = cache_tok[idx], cache_dur[idx]
                    if token == blank_id and duration == 0:
                        duration = 1
                    t += duration
                if token == blank_id:
                    break
                repeats = repeats + 1 if last_time == label_time else 1
                last_time = label_time
                if t < frames and max_symbols is not None and repeats >= max_symbols and last_time == t:
                    t += 1
                emit_frame = min(t, frames - 1)
                records.append((int(token), offset + int(emit_frame) * frame))
                self._run_advance(token)
                cache_start = -1
                cache_tok = []
        return records


# ------------------------------------------------------------------ TritonHaasModel
class TritonHaasModel:
    """Haas-ja-v1.5 の encoder + decoder を CUDA + Triton で実行する。"""

    def __init__(self, directory: Path, config: dict | None = None, *, device: str = "cuda"):
        if not supported():
            raise RuntimeError("win-triton ASR is not supported in this environment")
        self.directory = Path(directory)
        self.config = config if config is not None else json.loads(
            (self.directory / "config.json").read_text(encoding="utf-8"))
        self.device = torch.device(device)
        self._lock = threading.Lock()
        self._closed = False

        if int(self.config.get("encoder_dim", ENCODER_DIM)) != ENCODER_DIM:
            raise ValueError(f"unsupported encoder_dim: {self.config.get('encoder_dim')}")
        if int(self.config.get("joint_dim", JOINT_DIM)) != JOINT_DIM:
            raise ValueError(f"unsupported joint_dim: {self.config.get('joint_dim')}")

        onnx_path = self.directory / "encoder.onnx"
        weights_path = self.directory / "encoder_weights.bin"
        mm_map, inits = _parse_encoder_onnx(onnx_path)
        weights_mm = np.memmap(weights_path, dtype=np.uint8, mode="r")
        try:
            self._load_encoder_weights(mm_map, inits, weights_mm)
        finally:
            del weights_mm

        self.frontend = _GpuMelFrontend(self.directory, self.config["mel"], self.device)
        if str(VENDOR_DIR) not in sys.path:
            sys.path.append(str(VENDOR_DIR))
        from haas_onnx.decoder import NativeDecoderWeights
        from haas_onnx.runtime import (QUIET_WINDOW_SECONDS, SEARCH_SECONDS, Tokenizer,
                                       split_at_quiet_points)

        self.tokenizer = Tokenizer(self.directory, self.config["punctuation"])
        self.split = split_at_quiet_points
        self.search = SEARCH_SECONDS
        self.quiet = QUIET_WINDOW_SECONDS
        self.durations = tuple(self.config["durations"])
        self.max_symbols = self.config["max_symbols"]
        self.decoder_weights = _GpuDecoderWeights(
            NativeDecoderWeights(self.directory / "decoder.bin"), self.device)
        self._decoder = _GpuDecoderSession(self.decoder_weights, self.durations, self.max_symbols, mode=0)

        self._scratch: dict[str, torch.Tensor] = {}
        self._scratch_t = 0
        self._warmup()

    def _load_encoder_weights(self, mm_map: dict[str, str], inits: dict[str, dict], weights_mm: np.memmap) -> None:
        # zero_point がすべて 0 であることを検証
        for name, info in inits.items():
            if name.endswith("_zero_point"):
                zp = _load_init_array(info, weights_mm, self.directory)
                if np.any(zp != 0):
                    raise ValueError(f"non-zero quantization zero_point in {name}")

        def gpu_f32(name: str) -> torch.Tensor:
            arr = _load_init_array(inits[name], weights_mm, self.directory)
            return torch.from_numpy(np.array(arr, dtype=np.float32, copy=True)).to(device=self.device)

        def gpu_q(key: str) -> tuple[torch.Tensor, torch.Tensor]:
            w_name = mm_map[key]
            s_name = w_name.replace("_quantized", "_scale")
            w_arr = _load_init_array(inits[w_name], weights_mm, self.directory)
            s_arr = _load_init_array(inits[s_name], weights_mm, self.directory)
            w_nk = torch.from_numpy(np.array(w_arr, dtype=np.int8, copy=True)).to(device=self.device).t().contiguous()
            return (
                w_nk,
                torch.from_numpy(np.array(s_arr, dtype=np.float32, copy=True)).to(device=self.device),
            )

        # Subsampling conv weights (FP32, ~0.6 MB)
        self.sub_conv = {
            "c0_w": gpu_f32("sub.conv.0.weight"),
            "c0_b": gpu_f32("sub.conv.0.bias"),
            "c2_w": gpu_f32("sub.conv.2.weight"),
            "c2_b": gpu_f32("sub.conv.2.bias"),
            "c3_w": gpu_f32("sub.conv.3.weight"),
            "c3_b": gpu_f32("sub.conv.3.bias"),
            "c5_w": gpu_f32("sub.conv.5.weight"),
            "c5_b": gpu_f32("sub.conv.5.bias"),
            "c6_w": gpu_f32("sub.conv.6.weight"),
            "c6_b": gpu_f32("sub.conv.6.bias"),
        }
        self.sub_out_q, self.sub_out_s = gpu_q("/sub/out/MatMul_output_0_output_quantized")
        self.sub_out_b = gpu_f32("sub.out.bias")

        # Positional encoding: MAX_T に絞り、ロード時に 1 回だけ per-row INT8 量子化
        pe_full = _load_init_array(inits["pe"], weights_mm, self.directory)
        pe_slice = pe_full[0, PE_CENTER - MAX_T + 1 : PE_CENTER + MAX_T, :]
        pe_q, pe_s = _quant_rows_host(pe_slice)
        self.pe_q = torch.from_numpy(pe_q).to(device=self.device)
        self.pe_s = torch.from_numpy(pe_s).to(device=self.device)

        # 24 Conformer layers
        self.layers = []
        for i in range(EXPECTED_LAYERS):
            p = f"/layers.{i}"
            lp = f"layers.{i}"
            dw_w = _load_init_array(inits[f"{lp}.conv.dw.weight"], weights_mm, self.directory)
            if dw_w.shape != (ENCODER_DIM, 1, CONV_KERNEL):
                raise ValueError(f"unexpected dw conv weight shape for layer {i}: {dw_w.shape}")
            dw_w_t = np.ascontiguousarray(dw_w[:, 0, :].T, dtype=np.float32)  # [9, 1024]
            self.layers.append({
                "norm_ff1_w": gpu_f32(f"{lp}.norm_ff1.weight"),
                "norm_ff1_b": gpu_f32(f"{lp}.norm_ff1.bias"),
                "ff1_l1": gpu_q(f"{p}/ff1/linear1/MatMul_output_0_output_quantized"),
                "ff1_l2": gpu_q(f"{p}/ff1/linear2/MatMul_output_0_output_quantized"),
                "norm_att_w": gpu_f32(f"{lp}.norm_att.weight"),
                "norm_att_b": gpu_f32(f"{lp}.norm_att.bias"),
                "qkv": gpu_q(f"{p}/attn/linear_qkv/MatMul_output_0_output_quantized"),
                "pos": gpu_q(f"{p}/attn/linear_pos/MatMul_output_0_output_quantized"),
                "pos_bias_u": gpu_f32(f"{lp}.attn.pos_bias_u"),
                "pos_bias_v": gpu_f32(f"{lp}.attn.pos_bias_v"),
                "attn_out": gpu_q(f"{p}/attn/linear_out/MatMul_output_0_output_quantized"),
                "norm_conv_w": gpu_f32(f"{lp}.norm_conv.weight"),
                "norm_conv_b": gpu_f32(f"{lp}.norm_conv.bias"),
                "pw1": gpu_q(f"{p}/conv/pw1/MatMul_output_0_output_quantized"),
                "dw_w": torch.from_numpy(dw_w_t).to(device=self.device),
                "dw_b": gpu_f32(f"{lp}.conv.dw.bias"),
                "pw2": gpu_q(f"{p}/conv/pw2/MatMul_output_0_output_quantized"),
                "norm_ff2_w": gpu_f32(f"{lp}.norm_ff2.weight"),
                "norm_ff2_b": gpu_f32(f"{lp}.norm_ff2.bias"),
                "ff2_l1": gpu_q(f"{p}/ff2/linear1/MatMul_output_0_output_quantized"),
                "ff2_l2": gpu_q(f"{p}/ff2/linear2/MatMul_output_0_output_quantized"),
                "norm_out_w": gpu_f32(f"{lp}.norm_out.weight"),
                "norm_out_b": gpu_f32(f"{lp}.norm_out.bias"),
            })
        if self.layers[0]["qkv"][0].shape != (3 * ENCODER_DIM, ENCODER_DIM):
            raise ValueError(f"unexpected qkv weight shape: {self.layers[0]['qkv'][0].shape}")
        self.proj_q, self.proj_s = gpu_q("/project/MatMul_output_0_output_quantized")
        self.proj_b = gpu_f32("project.bias")

    def _ensure_scratch(self, t: int) -> dict[str, torch.Tensor]:
        if t <= self._scratch_t and self._scratch:
            return self._scratch
        cap = max(t, 64)
        p_cap = 2 * cap - 1
        dev = self.device
        self._scratch = {
            "q4096": torch.empty((cap, 4096), device=dev, dtype=torch.int8),
            "q1024": torch.empty((cap, 1024), device=dev, dtype=torch.int8),
            "s": torch.empty((cap,), device=dev, dtype=torch.float32),
            "x": torch.empty((cap, 1024), device=dev, dtype=torch.float32),
            "upd": torch.empty((cap, 1024), device=dev, dtype=torch.float32),
            "ff": torch.empty((cap, 4096), device=dev, dtype=torch.float32),
            "qkv": torch.empty((cap, 3072), device=dev, dtype=torch.float16),
            "pos": torch.empty((p_cap, 1024), device=dev, dtype=torch.float16),
            "attn_out": torch.empty((cap, 1024), device=dev, dtype=torch.float16),
            "pw1": torch.empty((cap, 2048), device=dev, dtype=torch.float16),
            "bd": torch.empty((NUM_HEADS * cap * p_cap,), device=dev, dtype=torch.float32),
            "proj": torch.empty((cap, JOINT_DIM), device=dev, dtype=torch.float32),
        }
        self._scratch_t = cap
        return self._scratch

    def _warmup(self) -> None:
        """短尺ダミー入力で 1 回流し、全 Triton カーネルのコンパイルをロード時に完了させる。"""
        dummy_mel = torch.zeros((self.frontend.n_mels, 128), device=self.device, dtype=torch.float32)
        with torch.no_grad():
            proj = self._encode_mel_locked(dummy_mel)
            self._decoder.decode_records(proj, 0.0, 0.08)
        torch.cuda.synchronize(self.device)

    def _encode_mel_locked(self, mel: torch.Tensor) -> torch.Tensor:
        triton, _ = triton_v5._import_triton()
        (_gemm_k, ln_q_k, q_row_k, qv_pos_k, attn_k, glu_dw_k) = _get_triton_kernels()

        # Subsampling convs (FP32)
        sc = self.sub_conv
        x = mel.transpose(0, 1).unsqueeze(0).unsqueeze(0).contiguous()  # [1, 1, M, 128]
        x = F.relu(F.conv2d(x, sc["c0_w"], sc["c0_b"], stride=2, padding=1))
        x = F.conv2d(x, sc["c2_w"], sc["c2_b"], stride=2, padding=1, groups=256)
        x = F.relu(F.conv2d(x, sc["c3_w"], sc["c3_b"], stride=1, padding=0))
        x = F.conv2d(x, sc["c5_w"], sc["c5_b"], stride=2, padding=1, groups=256)
        x = F.relu(F.conv2d(x, sc["c6_w"], sc["c6_b"], stride=1, padding=0))
        _b, c, t, fdim = x.shape
        if t <= 0:
            return torch.zeros((0, JOINT_DIM), device=self.device, dtype=torch.float32)
        if t > MAX_T:
            raise ValueError(f"encoder sequence too long for Triton Haas-ja: T={t} > {MAX_T}")
        x_flat = x.permute(0, 2, 1, 3).reshape(t, c * fdim).contiguous()

        buf = self._ensure_scratch(t)
        q4096 = buf["q4096"][:t]
        q1024 = buf["q1024"][:t]
        s_row = buf["s"][:t]
        x_buf = buf["x"][:t]
        upd = buf["upd"][:t]
        ff = buf["ff"][:t]
        qkv = buf["qkv"][:t]
        p_len = 2 * t - 1
        pos = buf["pos"][:p_len]
        attn_out = buf["attn_out"][:t]
        pw1 = buf["pw1"][:t]
        bd = buf["bd"][: NUM_HEADS * t * p_len]
        proj = buf["proj"][:t]

        # sub.out: quantize [T, 4096] -> GEMM * 32.0 -> x_buf [T, 1024]
        q_row_k[(t,)](x_flat, q4096, s_row, t, D=4096, SILU=False, num_warps=8)
        _gemm(q4096, s_row, self.sub_out_q, self.sub_out_s, x_buf, bias=self.sub_out_b, alpha=32.0, out_fp16=False)

        pe_start = MAX_T - t
        pe_q = self.pe_q[pe_start : pe_start + p_len]
        pe_s = self.pe_s[pe_start : pe_start + p_len]
        sm_scale = (1.0 / math.sqrt(HEAD_DIM)) * 1.4426950408889634
        bm_attn, bn_attn = 32, 32
        grid_pos = (triton.cdiv(t, bm_attn), triton.cdiv(p_len, bn_attn), NUM_HEADS)
        grid_attn = (triton.cdiv(t, bm_attn), NUM_HEADS)

        last_layer = len(self.layers) - 1
        for li, layer in enumerate(self.layers):
            # FF1: norm_ff1 -> l1 -> silu+quant -> l2
            ln_q_k[(t,)](
                x_buf, upd, layer["norm_ff1_w"], layer["norm_ff1_b"], q1024, s_row,
                t, 0.0, D=ENCODER_DIM, EPS=LN_EPS, HAS_UPD=False, WRITE_X_NORM=False, num_warps=4)
            _gemm(q1024, s_row, layer["ff1_l1"][0], layer["ff1_l1"][1], ff, out_fp16=False)
            q_row_k[(t,)](ff, q4096, s_row, t, D=4096, SILU=True, num_warps=8)
            _gemm(q4096, s_row, layer["ff1_l2"][0], layer["ff1_l2"][1], upd, out_fp16=False)

            # Attn: x += 0.5*upd -> norm_att -> qkv & pos -> rel_pos_attn -> quant -> linear_out
            ln_q_k[(t,)](
                x_buf, upd, layer["norm_att_w"], layer["norm_att_b"], q1024, s_row,
                t, 0.5, D=ENCODER_DIM, EPS=LN_EPS, HAS_UPD=True, WRITE_X_NORM=False, num_warps=4)
            _gemm(q1024, s_row, layer["qkv"][0], layer["qkv"][1], qkv, out_fp16=True)
            _gemm(pe_q, pe_s, layer["pos"][0], layer["pos"][1], pos, out_fp16=True)
            qv_pos_k[grid_pos](
                qkv, pos, layer["pos_bias_v"], bd,
                t, p_len, H=NUM_HEADS, HEAD_D=HEAD_DIM, BLOCK_M=bm_attn, BLOCK_N=bn_attn,
                num_warps=4, num_stages=2)
            attn_k[grid_attn](
                qkv, layer["pos_bias_u"], bd, attn_out,
                t, p_len, sm_scale, H=NUM_HEADS, HEAD_D=HEAD_DIM, BLOCK_M=bm_attn, BLOCK_N=bn_attn,
                num_warps=4, num_stages=2)
            q_row_k[(t,)](attn_out, q1024, s_row, t, D=ENCODER_DIM, SILU=False, num_warps=4)
            _gemm(q1024, s_row, layer["attn_out"][0], layer["attn_out"][1], upd, out_fp16=False)

            # Conv: x += upd -> norm_conv -> pw1 -> GLU+dwconv+SiLU+quant -> pw2
            ln_q_k[(t,)](
                x_buf, upd, layer["norm_conv_w"], layer["norm_conv_b"], q1024, s_row,
                t, 1.0, D=ENCODER_DIM, EPS=LN_EPS, HAS_UPD=True, WRITE_X_NORM=False, num_warps=4)
            _gemm(q1024, s_row, layer["pw1"][0], layer["pw1"][1], pw1, out_fp16=True)
            glu_dw_k[(t,)](
                pw1, layer["dw_w"], layer["dw_b"], q1024, s_row,
                t, C=ENCODER_DIM, K=CONV_KERNEL, num_warps=4)
            _gemm(q1024, s_row, layer["pw2"][0], layer["pw2"][1], upd, out_fp16=False)

            # FF2: x += upd -> norm_ff2 -> l1 -> silu+quant -> l2
            ln_q_k[(t,)](
                x_buf, upd, layer["norm_ff2_w"], layer["norm_ff2_b"], q1024, s_row,
                t, 1.0, D=ENCODER_DIM, EPS=LN_EPS, HAS_UPD=True, WRITE_X_NORM=False, num_warps=4)
            _gemm(q1024, s_row, layer["ff2_l1"][0], layer["ff2_l1"][1], ff, out_fp16=False)
            q_row_k[(t,)](ff, q4096, s_row, t, D=4096, SILU=True, num_warps=8)
            _gemm(q4096, s_row, layer["ff2_l2"][0], layer["ff2_l2"][1], upd, out_fp16=False)

            # norm_out: x = norm_out(x + 0.5*upd); only the last layer needs INT8 quantization for proj.
            ln_q_k[(t,)](
                x_buf, upd, layer["norm_out_w"], layer["norm_out_b"], q1024, s_row,
                t, 0.5, D=ENCODER_DIM, EPS=LN_EPS, HAS_UPD=True, WRITE_X_NORM=True,
                DO_QUANT=(li == last_layer), num_warps=4)

        _gemm(q1024, s_row, self.proj_q, self.proj_s, proj, bias=self.proj_b, alpha=1.0, out_fp16=False)
        return proj

    def encode_mel(self, mel: np.ndarray | torch.Tensor) -> torch.Tensor:
        """メル [n_mels, frames] → projected [T, 640] (GPU float32)。"""
        with self._lock, torch.no_grad():
            if self._closed:
                raise RuntimeError("TritonHaasModel is closed")
            if isinstance(mel, torch.Tensor):
                mel_t = mel.to(device=self.device, dtype=torch.float32)
            else:
                mel_t = torch.from_numpy(np.ascontiguousarray(mel, dtype=np.float32)).to(device=self.device)
            return self._encode_mel_locked(mel_t).clone()

    def transcribe_chunk(self, audio_np: np.ndarray, offset: float, frame: float) -> list[tuple[int, float]]:
        """1 チャンク音声 [N] (float32 16kHz) → [(token_id, seconds)]。"""
        with self._lock, torch.no_grad():
            if self._closed:
                raise RuntimeError("TritonHaasModel is closed")
            mel = self.frontend(audio_np)
            if mel.shape[1] == 0:
                return []
            proj = self._encode_mel_locked(mel)
            return self._decoder.decode_records(proj, offset, frame)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._scratch.clear()
            self._scratch_t = 0
            for attr in (
                "sub_conv", "sub_out_q", "sub_out_s", "sub_out_b",
                "pe_q", "pe_s", "layers", "proj_q", "proj_s", "proj_b",
                "frontend", "decoder_weights", "_decoder",
            ):
                if hasattr(self, attr):
                    setattr(self, attr, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
