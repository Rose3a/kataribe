"""Windows Triton (triton-windows) による Irodori-TTS v5 CUDA 高速化。

TensorRT 版（trt_v5.py / v5_int8_builder.py）の考え方を、plan 構築なしの PyTorch/CUDA 経路へ
持ち込んだ実装。IRODORI_TRITON=0 で無効化できる（既存の NVRTC FusedVelocityGraphs へ戻る）。

主な最適化:
1. adaLN 事前計算テーブル（RF / PDD モデル）
   毎ステップ計算していた _modulation(cond_embed) を、スケジュールごとに 1 回だけ計算して使い回す。
2. Split-KV FlashAttention + Attention Gate 融合（_split_kv_gated_attn_kernel）
   Q/K を (B, T, H, 64) のまま置き、V と gate を joint (B, T, 5120) から直接読む。
   文脈 K/V（slot.k / slot.v）もコピーせずに 2 段ループの online softmax で結合し、
   以下をすべて省く:
   - K/V の fill パディングと bias テンソル確保
   - 層ごとの slot.k / slot.v のコピー（24 回/step）
   - V の書き出し（12 回/step）
   - SDPA の transpose / contiguous
   - gate_attention カーネル起動（12 回/step）
3. W8A8 INT8 Tensor Core GEMM（TritonW8A8VelocityGraphs）
   torchao の W8A8 モデル（Irodori-TTS-v5-Small-W8A8 など）で、Windows では遅い PyTorch/torchao
   の INT8 計算を、Triton の tl.dot(int8, int8 -> int32) に置き換える。
   mlp.w2（trt_bf16_activation）は TensorRT 版と同じく FP16 に保ち、精度劣化を防ぐ。
"""
from __future__ import annotations

from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import struct
import sys

import torch
import torch.nn.functional as F

import gpu_kernels
import trt_v5
import velocity_graphs

DIM, HEADS, HEAD_DIM = velocity_graphs.DIM, velocity_graphs.HEADS, velocity_graphs.HEAD_DIM
DIT_PARTS = velocity_graphs.DIT_PARTS
MAX_FRAMES = velocity_graphs.MAX_FRAMES
FRAME_STEP = velocity_graphs.FRAME_STEP

_TRITON_OK: bool | None = None
_ADALN_CACHES: dict[int, _AdaLNTableCache] = {}


def _import_triton():
    # キャッシュをワークスペース内に寄せ、再起動や別プロセスでも再利用する。
    if "TRITON_CACHE_DIR" not in os.environ:
        cache_dir = Path(__file__).resolve().parents[2] / ".cache" / "triton"
        os.environ["TRITON_CACHE_DIR"] = str(cache_dir)
    import triton
    import triton.language as tl
    return triton, tl


def supported() -> bool:
    """Triton 経路を使ってよい環境か。IRODORI_TRITON=0 で無効化できる。"""
    global _TRITON_OK
    if os.environ.get("IRODORI_TRITON", "1") == "0" or not gpu_kernels.supported():
        return False
    if _TRITON_OK is None:
        try:
            _import_triton()
            _TRITON_OK = True
        except Exception:  # noqa: BLE001
            _TRITON_OK = False
    return _TRITON_OK


def _is_int8_linear(module) -> bool:
    w = getattr(module, "weight", None)
    return isinstance(module, torch.nn.Linear) and hasattr(w, "qdata") and hasattr(w, "scale")


def _dit_core_modules(model):
    """(attention.wq/wk/wv/gate/wo, mlp.w1/w2/w3) の 96 層を返す。"""
    for block in model.blocks:
        a = block.attention
        m = block.mlp
        yield a.wq, a.wk, a.wv, a.gate, a.wo, m.w1, m.w2, m.w3


def fp16_supported(model) -> bool:
    """非量子化の v5 Small（FusedVelocityGraphs 互換）か。"""
    return supported() and velocity_graphs.fused_supported(model)


def w8a8_supported(model) -> bool:
    """DiT ブロックが torchao の W8A8 INT8（qdata + scale）で構成された v5 Small か。"""
    if not supported() or not len(model.blocks):
        return False
    for block in model.blocks:
        a, m = block.attention, block.mlp
        if a.heads != HEADS or a.head_dim != HEAD_DIM:
            return False
        core = (a.wq, a.wk, a.wv, a.gate, a.wo, m.w1, m.w2, m.w3)
        if not all(_is_int8_linear(lin) for lin in core):
            return False
        # core 以外（norm や context KV など）は素の浮動小数点 Tensor
        core_ids = {id(lin.weight) for lin in core}
        if any(
            id(p) not in core_ids and (type(p.data) is not torch.Tensor or not p.is_cuda or not p.is_floating_point())
            for p in block.parameters()
        ):
            return False
    return True


# ------------------------------------------------------------------ NVRTC helpers (compact Q/K & norm+quant)
_COMPACT_KERNELS = r"""
__device__ __forceinline__ float warp_sum(float v){
  for(int o=16;o;o>>=1) v+=__shfl_xor_sync(0xffffffffu,v,o);
  return v;
}
__device__ __forceinline__ float warp_max(float v){
  for(int o=16;o;o>>=1) v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,o));
  return v;
}
// q・k の正規化と回転（前半の頭だけ）。v は joint の中から Triton attention が直接読むので書かない。
extern "C" __global__ void qk_rope_compact(const half_t* x,const float* wq,const float* wk,
                                           const float* cs,const float* sn,
                                           half_t* query,half_t* keys,int T,float eps){
  int is_key=blockIdx.y, row=blockIdx.x/4, head=(blockIdx.x%4)*5+(threadIdx.x>>5), p=threadIdx.x&31, c=head*64+2*p;
  const half_t* in=x+(long long)row*5120+(is_key?1280:0)+c;
  const float* w=(is_key?wk:wq)+c;
  float a=h2f(in[0]), b=h2f(in[1]), inv=rsqrtf(warp_sum(a*a+b*b)/64.f+eps);
  a*=inv*w[0]; b*=inv*w[1];
  if(head<10){ float co=cs[(long long)row*32+p], si=sn[(long long)row*32+p], t=a*co-b*si; b=a*si+b*co; a=t; }
  half_t* o=(is_key?keys:query)+(long long)row*1280+c;
  o[0]=f2h(a); o[1]=f2h(b);
}
// 残差更新 + RMSNorm + adaLN + per-row INT8 対称量子化（W8A8 用）。1 ブロック = 1 フレーム
extern "C" __global__ void add_norm_quant(half_t* res,const half_t* upd,const float* gate,
                                          const float* scale,const float* shift,
                                          signed char* out_q,float* out_scale,int has_upd,float eps){
  __shared__ float part[8];
  __shared__ float smax[8];
  int t=threadIdx.x; long long base=(long long)blockIdx.x*1280; float r[5], s=0.f;
  for(int i=0;i<5;i++){
    int c=t+i*256; float v=h2f(res[base+c]);
    if(has_upd){ half_t w=f2h(v+gate[c]*h2f(upd[base+c])); res[base+c]=w; v=h2f(w); }
    r[i]=v; s+=v*v;
  }
  s=warp_sum(s);
  if((t&31)==0) part[t>>5]=s;
  __syncthreads();
  float total=0.f; for(int i=0;i<8;i++) total+=part[i];
  float inv=rsqrtf(total/1280.f+eps);
  float y[5], amax=0.f;
  for(int i=0;i<5;i++){
    int c=t+i*256;
    float v=h2f(f2h(r[i]*inv*scale[c]+shift[c]));
    y[i]=v;
    amax=fmaxf(amax,fabsf(v));
  }
  amax=warp_max(amax);
  if((t&31)==0) smax[t>>5]=amax;
  __syncthreads();
  float gmax=0.f; for(int i=0;i<8;i++) gmax=fmaxf(gmax,smax[i]);
  float sc=gmax/127.f;
  float inv_sc=sc>0.f ? (127.f/gmax) : 0.f;
  if(t==0) out_scale[blockIdx.x]=sc;
  for(int i=0;i<5;i++){
    int c=t+i*256;
    int q=__float2int_rn(y[i]*inv_sc);
    if(q>127) q=127; else if(q<-127) q=-127;
    out_q[base+c]=(signed char)q;
  }
}
// FP16 行ごとの動的 INT8 対称量子化（wo の入力用）。1 ブロック = 1 フレーム
extern "C" __global__ void quant_row_1280(const half_t* x,signed char* out_q,float* out_scale){
  __shared__ float smax[8];
  int t=threadIdx.x; long long base=(long long)blockIdx.x*1280; float y[5], amax=0.f;
  for(int i=0;i<5;i++){
    float v=h2f(x[base+t+i*256]);
    y[i]=v;
    amax=fmaxf(amax,fabsf(v));
  }
  amax=warp_max(amax);
  if((t&31)==0) smax[t>>5]=amax;
  __syncthreads();
  float gmax=0.f; for(int i=0;i<8;i++) gmax=fmaxf(gmax,smax[i]);
  float sc=gmax/127.f;
  float inv_sc=sc>0.f ? (127.f/gmax) : 0.f;
  if(t==0) out_scale[blockIdx.x]=sc;
  for(int i=0;i<5;i++){
    int q=__float2int_rn(y[i]*inv_sc);
    if(q>127) q=127; else if(q<-127) q=-127;
    out_q[base+t+i*256]=(signed char)q;
  }
}
"""


# ------------------------------------------------------------------ Triton kernels
_TRITON_KERNELS = None


def _get_triton_kernels():
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    triton, tl = _import_triton()

    @triton.jit(do_not_specialize=["T", "W"])
    def _split_kv_gated_attn_kernel(
        Q_ptr, K_ptr, JOINT_ptr,
        CK_ptr, CV_ptr,
        M_SELF_ptr, M_CTX_ptr,
        OUT_ptr,
        stride_qb, stride_qt, stride_qh,
        stride_jb, stride_jt,
        stride_cb, stride_cw, stride_ch,
        stride_ob, stride_ot,
        T, W,
        sm_scale,
        H: tl.constexpr,
        HEAD_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_D)
        m_valid = offs_m < T

        q_ptrs = Q_ptr + b * stride_qb + offs_m[:, None] * stride_qt + h * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_D], dtype=tl.float32)

        # Loop 1: self K (compact) & self V (directly from joint[:, :, 2560:])
        k_base = K_ptr + b * stride_qb + h * stride_qh
        v_base = JOINT_ptr + b * stride_jb + 2560 + h * HEAD_D
        ms_base = M_SELF_ptr + b * T
        for start_n in range(0, T, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = offs_n < T
            k_mask = tl.load(ms_base + offs_n, mask=n_valid, other=0) != 0
            if tl.max(k_mask.to(tl.int32), 0) != 0:
                k_ptrs = k_base + offs_n[None, :] * stride_qt + offs_d[:, None]
                k = tl.load(k_ptrs, mask=n_valid[None, :], other=0.0)
                qk = tl.dot(q, k, out_dtype=tl.float32) * sm_scale
                qk = tl.where(k_mask[None, :], qk, -float("inf"))

                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                m_ij_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
                alpha = tl.math.exp2(m_i - m_ij_safe)
                alpha = tl.where(m_i == -float("inf"), 0.0, alpha)
                p = tl.math.exp2(qk - m_ij_safe[:, None])
                p = tl.where(k_mask[None, :], p, 0.0)

                l_i = l_i * alpha + tl.sum(p, 1)
                acc = acc * alpha[:, None]
                v_ptrs = v_base + offs_n[:, None] * stride_jt + offs_d[None, :]
                v = tl.load(v_ptrs, mask=n_valid[:, None], other=0.0)
                acc = tl.dot(p.to(tl.float16), v, acc, out_dtype=tl.float32)
                m_i = m_ij

        # Loop 2: context K/V (directly from slot.k[i] / slot.v[i]; stride_cb==0 broadcasts B=1)
        ck_base = CK_ptr + b * stride_cb + h * stride_ch
        cv_base = CV_ptr + b * stride_cb + h * stride_ch
        mc_base = M_CTX_ptr + b * W
        for start_n in range(0, W, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = offs_n < W
            c_mask = tl.load(mc_base + offs_n, mask=n_valid, other=0) != 0
            if tl.max(c_mask.to(tl.int32), 0) != 0:
                ck_ptrs = ck_base + offs_n[None, :] * stride_cw + offs_d[:, None]
                ck = tl.load(ck_ptrs, mask=n_valid[None, :], other=0.0)
                qk = tl.dot(q, ck, out_dtype=tl.float32) * sm_scale
                qk = tl.where(c_mask[None, :], qk, -float("inf"))

                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                m_ij_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
                alpha = tl.math.exp2(m_i - m_ij_safe)
                alpha = tl.where(m_i == -float("inf"), 0.0, alpha)
                p = tl.math.exp2(qk - m_ij_safe[:, None])
                p = tl.where(c_mask[None, :], p, 0.0)

                l_i = l_i * alpha + tl.sum(p, 1)
                acc = acc * alpha[:, None]
                cv_ptrs = cv_base + offs_n[:, None] * stride_cw + offs_d[None, :]
                cv = tl.load(cv_ptrs, mask=n_valid[:, None], other=0.0)
                acc = tl.dot(p.to(tl.float16), cv, acc, out_dtype=tl.float32)
                m_i = m_ij

        # Normalize (guard all-masked rows) and fuse sigmoid(gate) from joint[:, :, 3840:]
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        acc = acc * inv_l[:, None]
        g_ptrs = JOINT_ptr + b * stride_jb + offs_m[:, None] * stride_jt + 3840 + h * HEAD_D + offs_d[None, :]
        g = tl.load(g_ptrs, mask=m_valid[:, None], other=0.0).to(tl.float32)
        out = acc * tl.sigmoid(g)
        o_ptrs = OUT_ptr + b * stride_ob + offs_m[:, None] * stride_ot + h * HEAD_D + offs_d[None, :]
        tl.store(o_ptrs, out.to(tl.float16), mask=m_valid[:, None])

    @triton.jit(do_not_specialize=["M"])
    def _w8a8_gemm_kernel(
        A_ptr, B_ptr, C_ptr,
        AS_ptr, BS_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bn, stride_bk,
        stride_cm, stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
    ):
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

        a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = B_ptr + (offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        m_mask = offs_m[:, None] < M
        if EVEN_N:
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                if EVEN_K:
                    a = tl.load(a_ptrs, mask=m_mask, other=0)
                    b = tl.load(b_ptrs)
                else:
                    k_rem = K - k * BLOCK_K
                    a = tl.load(a_ptrs, mask=m_mask & (offs_k[None, :] < k_rem), other=0)
                    b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0)
                acc = tl.dot(a, b, acc, out_dtype=tl.int32)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
            a_scale = tl.load(AS_ptr + offs_m, mask=offs_m < M, other=0.0)
            b_scale = tl.load(BS_ptr + offs_n)
            c = acc.to(tl.float32) * (a_scale[:, None] * b_scale[None, :])
            c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
            tl.store(c_ptrs, c.to(tl.float16), mask=m_mask)
        else:
            n_mask = offs_n[None, :] < N
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                if EVEN_K:
                    a = tl.load(a_ptrs, mask=m_mask, other=0)
                    b = tl.load(b_ptrs, mask=n_mask, other=0)
                else:
                    k_rem = K - k * BLOCK_K
                    a = tl.load(a_ptrs, mask=m_mask & (offs_k[None, :] < k_rem), other=0)
                    b = tl.load(b_ptrs, mask=n_mask & (offs_k[:, None] < k_rem), other=0)
                acc = tl.dot(a, b, acc, out_dtype=tl.int32)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
            a_scale = tl.load(AS_ptr + offs_m, mask=offs_m < M, other=0.0)
            b_scale = tl.load(BS_ptr + offs_n, mask=offs_n < N, other=0.0)
            c = acc.to(tl.float32) * (a_scale[:, None] * b_scale[None, :])
            c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
            tl.store(c_ptrs, c.to(tl.float16), mask=m_mask & n_mask)

    @triton.jit(do_not_specialize=["M"])
    def _w8a8_up_swiglu_kernel(
        A_ptr, B_ptr, C_ptr,
        AS_ptr, BS_ptr,
        M, H, K,
        stride_am, stride_ak,
        stride_bn, stride_bk,
        stride_cm, stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
    ):
        """Paired INT8 GEMM for [w1; w3] + SwiGLU(a) * b -> FP16 [M, H] without HBM intermediate."""
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(H, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b1_ptrs = B_ptr + (offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk)
        b3_ptrs = b1_ptrs + H * stride_bn

        acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        acc3 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        m_mask = offs_m[:, None] < M
        if EVEN_N:
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                if EVEN_K:
                    a = tl.load(a_ptrs, mask=m_mask, other=0)
                    b1 = tl.load(b1_ptrs)
                    b3 = tl.load(b3_ptrs)
                else:
                    k_rem = K - k * BLOCK_K
                    a = tl.load(a_ptrs, mask=m_mask & (offs_k[None, :] < k_rem), other=0)
                    b1 = tl.load(b1_ptrs, mask=offs_k[:, None] < k_rem, other=0)
                    b3 = tl.load(b3_ptrs, mask=offs_k[:, None] < k_rem, other=0)
                acc1 = tl.dot(a, b1, acc1, out_dtype=tl.int32)
                acc3 = tl.dot(a, b3, acc3, out_dtype=tl.int32)
                a_ptrs += BLOCK_K * stride_ak
                b1_ptrs += BLOCK_K * stride_bk
                b3_ptrs += BLOCK_K * stride_bk
            a_scale = tl.load(AS_ptr + offs_m, mask=offs_m < M, other=0.0)
            bs1 = tl.load(BS_ptr + offs_n)
            bs3 = tl.load(BS_ptr + offs_n + H)
            c1 = acc1.to(tl.float32) * (a_scale[:, None] * bs1[None, :])
            c3 = acc3.to(tl.float32) * (a_scale[:, None] * bs3[None, :])
            out = (c1 * tl.sigmoid(c1)) * c3
            c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
            tl.store(c_ptrs, out.to(tl.float16), mask=m_mask)
        else:
            n_mask = offs_n[None, :] < H
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                if EVEN_K:
                    a = tl.load(a_ptrs, mask=m_mask, other=0)
                    b1 = tl.load(b1_ptrs, mask=n_mask, other=0)
                    b3 = tl.load(b3_ptrs, mask=n_mask, other=0)
                else:
                    k_rem = K - k * BLOCK_K
                    a = tl.load(a_ptrs, mask=m_mask & (offs_k[None, :] < k_rem), other=0)
                    b1 = tl.load(b1_ptrs, mask=n_mask & (offs_k[:, None] < k_rem), other=0)
                    b3 = tl.load(b3_ptrs, mask=n_mask & (offs_k[:, None] < k_rem), other=0)
                acc1 = tl.dot(a, b1, acc1, out_dtype=tl.int32)
                acc3 = tl.dot(a, b3, acc3, out_dtype=tl.int32)
                a_ptrs += BLOCK_K * stride_ak
                b1_ptrs += BLOCK_K * stride_bk
                b3_ptrs += BLOCK_K * stride_bk
            a_scale = tl.load(AS_ptr + offs_m, mask=offs_m < M, other=0.0)
            bs1 = tl.load(BS_ptr + offs_n, mask=offs_n < H, other=0.0)
            bs3 = tl.load(BS_ptr + offs_n + H, mask=offs_n < H, other=0.0)
            c1 = acc1.to(tl.float32) * (a_scale[:, None] * bs1[None, :])
            c3 = acc3.to(tl.float32) * (a_scale[:, None] * bs3[None, :])
            out = (c1 * tl.sigmoid(c1)) * c3
            c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
            tl.store(c_ptrs, out.to(tl.float16), mask=m_mask & n_mask)

    _TRITON_KERNELS = (_split_kv_gated_attn_kernel, _w8a8_gemm_kernel, _w8a8_up_swiglu_kernel)
    return _TRITON_KERNELS


def split_kv_gated_attn(q, k, joint, ck, cv, mask_self, mask_ctx, out=None,
                        *, block_m=None, block_n=None, num_warps=4, num_stages=3):
    """Triton Split-KV FlashAttention + sigmoid(gate) 融合。

    q, k: (B, T, H, 64) fp16 contiguous
    joint: (B, T, 5120) fp16 contiguous（v は 2560..3840、gate は 3840..5120）
    ck, cv: (B, W, H, 64) fp16 contiguous
    mask_self: (B, T) bool/uint8, mask_ctx: (B, W) bool/uint8
    """
    triton, _ = _import_triton()
    attn_kernel = _get_triton_kernels()[0]
    rows, frames, heads, head_dim = q.shape
    width = ck.shape[1]
    if out is None:
        out = q.new_empty(rows, frames, heads * head_dim)
    if block_m is None:
        block_m = 64
    if block_n is None:
        block_n = 32 if frames <= 256 else 64
    sm_scale = (1.0 / math.sqrt(head_dim)) * 1.4426950408889634
    stride_cb = 0 if ck.shape[0] == 1 else ck.stride(0)
    grid = (triton.cdiv(frames, block_m), rows * heads)
    attn_kernel[grid](
        q, k, joint, ck, cv,
        mask_self, mask_ctx,
        out,
        q.stride(0), q.stride(1), q.stride(2),
        joint.stride(0), joint.stride(1),
        stride_cb, ck.stride(1), ck.stride(2),
        out.stride(0), out.stride(1),
        frames, width,
        sm_scale,
        H=heads, HEAD_D=head_dim,
        BLOCK_M=block_m, BLOCK_N=block_n,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


def w8a8_gemm(a_q, a_scale, b_q, b_scale, out=None,
              *, block_m=None, block_n=None, block_k=64, num_warps=None, num_stages=3):
    """Triton INT8 Tensor Core GEMM: (M, K) int8 @ (N, K)^T int8 -> (M, N) fp16。"""
    triton, _ = _import_triton()
    gemm_kernel = _get_triton_kernels()[1]
    m, k = a_q.shape
    n = b_q.shape[0]
    if out is None:
        out = torch.empty((m, n), device=a_q.device, dtype=torch.float16)
    if block_m is None:
        block_m = 32 if m <= 128 else 64
    if block_n is None:
        block_n = 64 if m <= 128 else 128
    if num_warps is None:
        num_warps = 4 if m <= 128 else 8
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    gemm_kernel[grid](
        a_q, b_q, out,
        a_scale, b_scale,
        m, n, k,
        a_q.stride(0), a_q.stride(1),
        b_q.stride(0), b_q.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8,
        EVEN_K=(k % block_k == 0), EVEN_N=(n % block_n == 0),
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


def w8a8_up_swiglu(a_q, a_scale, b_q, b_scale, out=None,
                   *, block_m=None, block_n=None, block_k=64, num_warps=None, num_stages=3):
    """Fused Triton INT8 GEMM for [w1; w3] + SwiGLU(a)*b -> FP16 (M, H)."""
    triton, _ = _import_triton()
    up_kernel = _get_triton_kernels()[2]
    m, k = a_q.shape
    h = b_q.shape[0] // 2
    if out is None:
        out = torch.empty((m, h), device=a_q.device, dtype=torch.float16)
    if block_m is None:
        block_m = 32 if m <= 128 else 64
    if block_n is None:
        block_n = 32 if m <= 128 else 64
    if num_warps is None:
        num_warps = 4
    grid = (triton.cdiv(m, block_m) * triton.cdiv(h, block_n),)
    up_kernel[grid](
        a_q, b_q, out,
        a_scale, b_scale,
        m, h, k,
        a_q.stride(0), a_q.stride(1),
        b_q.stride(0), b_q.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8,
        EVEN_K=(k % block_k == 0), EVEN_N=(h % block_n == 0),
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


# ------------------------------------------------------------------ adaLN precompute cache (mirrors trt_v5)
class _AdaLNTableCache:
    """RF / PDD モデルの adaLN (shift, scale, gate) テーブルをスケジュールごとにキャッシュする。"""

    def __init__(self, compute_fn, device, dtype):
        self._compute_fn = compute_fn
        self.device = device
        self.dtype = dtype
        self._tables: OrderedDict = OrderedDict()
        self.state = None

    def _get(self, key, t_values):
        entry = self._tables.get(key)
        if entry is None:
            # Keep t_values in FP32 so get_timestep_embedding (freq up to 1000.0) stays accurate;
            # _timestep_condition(..., torch.float16) casts the resulting embedding to FP16.
            t_in = t_values.to(device=self.device, dtype=torch.float32)
            # compute_fn returns (shift, scale, gate), each (S, L, 2, DIM)
            with velocity_graphs.persistent():
                entry = self._compute_fn(t_in)
            self._tables[key] = entry
            if len(self._tables) > 4:
                self._tables.popitem(last=False)
        else:
            self._tables.move_to_end(key)
        return entry

    def begin(self, num_steps: int, mode: str = "linear", sway_coeff: float = -1.0,
              independent: bool = True, skip_steps: int = 0):
        if not independent:
            self.state = None
            return
        steps = trt_v5.v5_t_schedule(int(num_steps), mode, sway_coeff, self.device)[int(skip_steps):-1]
        key = ("rf", int(num_steps), mode, float(sway_coeff), int(skip_steps))
        self.state = {"tables": self._get(key, steps), "n": 0, "count": int(steps.shape[0])}

    def begin_times(self, t_values, key=None):
        if key is None:
            self.state = None
            return
        tables = self._get(key, t_values)
        self.state = {"tables": tables, "n": 0, "count": int(t_values.shape[0])}

    def next_mod(self):
        state = self.state
        if state is None or state["n"] >= state["count"]:
            return None
        idx = state["n"]
        state["n"] += 1
        shift, scale, gate = state["tables"]
        return shift[idx], scale[idx], gate[idx]

    def end(self):
        self.state = None

    def clear(self):
        self.state = None
        self._tables.clear()


def _install_adaln_hook(model, cache: _AdaLNTableCache) -> None:
    if str(trt_v5.V5_RUNTIME_DIR) not in sys.path:
        sys.path.insert(0, str(trt_v5.V5_RUNTIME_DIR))
    from irodori_tts_v5 import generation as v5_gen
    from irodori_tts_v5 import pdd as v5_pdd
    from irodori_tts_v5 import rf as v5_rf

    _ADALN_CACHES[id(model)] = cache

    if not getattr(v5_pdd.sample_pdd, "_v5_triton_adaln_hooked", False):
        orig_pdd = v5_pdd.sample_pdd

        def hooked_pdd(m, *args, **kwargs):
            c = _ADALN_CACHES.get(id(m))
            if c is None:
                return orig_pdd(m, *args, **kwargs)
            pdd_steps = int(kwargs.get("steps") or getattr(m, "pdd_steps", 0) or 0)
            if pdd_steps <= 0:
                return orig_pdd(m, *args, **kwargs)
            t_all = v5_pdd.pdd_schedule(pdd_steps, device=c.device)[:-1]
            c.begin_times(t_all, key=("pdd", pdd_steps))
            try:
                return orig_pdd(m, *args, **kwargs)
            finally:
                c.end()

        hooked_pdd._v5_triton_adaln_hooked = True  # type: ignore[attr-defined]
        v5_pdd.sample_pdd = hooked_pdd
        v5_gen.sample_pdd = hooked_pdd

    if not getattr(v5_rf.sample_euler_rf_cfg, "_v5_triton_adaln_hooked", False):
        orig_rf = v5_rf.sample_euler_rf_cfg

        def hooked_rf(m, *args, **kwargs):
            c = _ADALN_CACHES.get(id(m))
            if c is None:
                return orig_rf(m, *args, **kwargs)
            num_steps = kwargs.get("num_steps", 40)
            mode = kwargs.get("t_schedule_mode", "linear")
            sway = kwargs.get("sway_coeff", -1.0)
            cfg_mode = str(kwargs.get("cfg_guidance_mode", "independent")).strip().lower()
            raw_solver = kwargs.get("rf_solver")
            solver = (
                os.environ.get("IRODORI_RF_SOLVER", "euler") if raw_solver is None else str(raw_solver)
            ).strip().lower()
            skip_steps = trt_v5.v5_cfg_zero_skip_steps(
                num_steps, mode=mode, sway_coeff=sway,
                use_cfg_zero_star=bool(kwargs.get("use_cfg_zero_star", True)),
                cfg_zero_init_steps=int(kwargs.get("cfg_zero_init_steps", 1)),
            )
            c.begin(num_steps, mode=mode, sway_coeff=sway,
                    independent=(cfg_mode == "independent" and solver in ("euler", "ab2")),
                    skip_steps=skip_steps)
            try:
                return orig_rf(m, *args, **kwargs)
            finally:
                c.end()

        hooked_rf._v5_triton_adaln_hooked = True  # type: ignore[attr-defined]
        v5_rf.sample_euler_rf_cfg = hooked_rf
        v5_gen.sample_euler_rf_cfg = hooked_rf


def _uninstall_adaln_hook(model) -> None:
    if model is not None:
        cache = _ADALN_CACHES.pop(id(model), None)
        if cache is not None:
            cache.clear()


def _modulation_batch(adaln, cond_embed):
    """(S, 1, 3*DIM) -> (shift, 1+scale, tanh(gate)), 各 (S, L, 2, DIM)。"""
    down, up, bias = adaln
    cond = cond_embed.view(cond_embed.shape[0], 3, DIM)  # (S, 3, DIM)
    low = torch.einsum("spd,lapkd->slapk", F.silu(cond), down)
    mod = torch.einsum("slapk,lapdk->slapd", low, up).float() + bias[None] + cond.float()[:, None, None]
    return mod[:, :, :, 0].contiguous(), (mod[:, :, :, 1] + 1.0).contiguous(), mod[:, :, :, 2].tanh().contiguous()


def _read_bf16_activation_leaves(checkpoint: Path | str | None) -> set[str]:
    if not checkpoint or Path(checkpoint).suffix != ".safetensors":
        return {"mlp.w2"}
    try:
        with open(checkpoint, "rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                return {"mlp.w2"}
            header_len = struct.unpack("<Q", raw)[0]
            if not 0 < header_len <= 64 * 1024 * 1024:
                return {"mlp.w2"}
            header = json.loads(handle.read(header_len).decode("utf-8", "replace"))
        meta = header.get("__metadata__") or {}
        payload = json.loads(meta.get("irodori_quantization_json") or "{}")
        items = payload.get("trt_bf16_activation")
        if isinstance(items, list):
            return {str(x) for x in items}
    except (OSError, ValueError, TypeError, struct.error):
        pass
    return {"mlp.w2"}


# ------------------------------------------------------------------ FP16 Triton DiT
class TritonFusedVelocityGraphs(velocity_graphs.FusedVelocityGraphs):
    """FP16 DiT + Triton Split-KV Gated FlashAttention + adaLN 事前計算テーブル。"""

    supports_broadcast_kv = True
    velocity_input_dtype = torch.float16

    def __init__(self, model, checkpoint=None, log=None):
        self.qk_rope_compact, = gpu_kernels.build(_COMPACT_KERNELS, "qk_rope_compact")
        # 事前に Triton カーネルをロードして失敗時は上位でフォールバックさせる
        _get_triton_kernels()
        super().__init__(model, checkpoint=checkpoint, log=log)
        self.adaln_cache: _AdaLNTableCache | None = None
        self._pre_call = None
        if getattr(model, "delta_cond_module", None) is None and os.environ.get("IRODORI_TRITON_ADALN", "1") != "0":
            device = next(model.parameters()).device
            self.adaln_cache = _AdaLNTableCache(self._compute_tables, device, torch.float16)
            self._pre_call = velocity_graphs.GraphedCall(
                self._core_precomputed, "v5_triton_velocity_pre", max_graphs=velocity_graphs.MAX_GRAPHS, log=log
            )
            _install_adaln_hook(model, self.adaln_cache)

    replays = property(lambda self: self.call.replays + (self._pre_call.replays if self._pre_call else 0))
    captures = property(lambda self: self.call.captures + (self._pre_call.captures if self._pre_call else 0))
    eager = property(lambda self: self.call.eager + (self._pre_call.eager if self._pre_call else 0) + self.skipped)

    def _compute_tables(self, t_values):
        cond_embed = self.model._timestep_condition(t_values, None, torch.float16)
        return _modulation_batch(self.adaln, cond_embed)

    def _core_precomputed(self, x, shift, scale, gate, mask, target_start, slot):
        with gpu_kernels.fp16_accumulation():
            return self._fused_triton(x, shift, scale, gate, mask, target_start, slot)

    def _core(self, x, cond_embed, mask, target_start, slot):
        with gpu_kernels.fp16_accumulation():
            shift, scale, gate = self._modulation(cond_embed)
            return self._fused_triton(x, shift, scale, gate, mask, target_start, slot)

    def _fused_triton(self, x, shift, scale, gate, mask, target_start, slot):
        rows, frames, _ = x.shape
        total = rows * frames
        positions = (target_start[:, None] + torch.arange(frames, device=x.device)[None]).float().reshape(-1, 1)
        angle = positions * 10000.0 ** (-torch.arange(0, HEAD_DIM, 2, device=x.device).float() / HEAD_DIM)
        cos, sin = angle.cos(), angle.sin()

        residual = self.model.in_proj(x).contiguous()
        update, update_gate = None, gate[0, 0]
        q = x.new_empty(rows, frames, HEADS, HEAD_DIM)
        k = x.new_empty(rows, frames, HEADS, HEAD_DIM)
        gated = torch.empty_like(residual)

        def normalize(sc, sh, eps):
            out = torch.empty_like(residual)
            self.add_norm(total, 256, residual, residual if update is None else update, update_gate,
                          sc, sh, out, int(update is not None), float(eps))
            return out

        for i, block in enumerate(self.model.blocks):
            a = block.attention
            joint = F.linear(normalize(scale[i, 0], shift[i, 0], block.attention_adaln.eps), self.qkvg[i])
            self.qk_rope_compact((total * 4, 2), 160, joint, self.q_scale[i], self.k_scale[i],
                                 cos, sin, q, k, frames, float(a.q_norm.eps))
            split_kv_gated_attn(q, k, joint, slot.k[i], slot.v[i], mask, slot.mask, out=gated)
            update, update_gate = a.wo(gated), gate[i, 0]

            joint = F.linear(normalize(scale[i, 1], shift[i, 1], block.mlp_adaln.eps), self.up[i])
            hidden_dim = joint.shape[-1] // 2
            mlp_gated = x.new_empty(rows, frames, hidden_dim)
            self.swiglu((total * hidden_dim + 1023) // 1024, 256, joint, mlp_gated, total, hidden_dim)
            update, update_gate = block.mlp.w2(mlp_gated), gate[i, 1]

        out = self.model.out_proj(normalize(self.out_scale, self.no_shift, self.model.out_norm.eps))
        return out.float() * mask[:, :, None]

    def __call__(self, x_t, t, conditions, latent_mask, delta_t=None, context_kv=None):
        if context_kv is None:
            context_kv = self.model.project_context(conditions)
        frames = int(x_t.shape[1])
        pre = self.adaln_cache.next_mod() if (self.adaln_cache is not None and delta_t is None) else None
        slot = self._slot(conditions, context_kv)
        if pre is not None and self._pre_call is not None:
            shift, scale, gate = pre
            if self._pre_call.disabled or frames > MAX_FRAMES or torch.is_grad_enabled():
                self.skipped += 1
                return self._core_precomputed(x_t.half(), shift, scale, gate, latent_mask,
                                              conditions.target_start, slot)
            width = velocity_graphs._round_frames(frames)
            out = self._pre_call(F.pad(x_t.half(), (0, 0, 0, width - frames)),
                                 shift, scale, gate,
                                 F.pad(latent_mask, (0, width - frames)),
                                 conditions.target_start, slot)
            return out[:, :frames]
        return super().__call__(x_t, t, conditions, latent_mask, delta_t, context_kv)

    def release(self):
        self.packed.clear()
        for slot in self.slots.values():
            slot.source = None
        all_entries = list(self.call.graphs.values())
        if self._pre_call is not None:
            all_entries.extend(self._pre_call.graphs.values())
        used = {id(v) for entry in all_entries for v in entry[0] if isinstance(v, velocity_graphs._ContextSlot)}
        for key in [k for k, slot in self.slots.items() if id(slot) not in used]:
            del self.slots[key]

    def clear(self):
        _uninstall_adaln_hook(self.model)
        self.adaln_cache = None
        if self._pre_call is not None:
            self._pre_call.clear()
            self._pre_call = None
        super().clear()


# ------------------------------------------------------------------ W8A8 Triton INT8 DiT
class TritonW8A8VelocityGraphs(velocity_graphs.VelocityGraphs):
    """v5 W8A8 モデル用: DiT 96 層を Triton INT8 Tensor Core GEMM で流す（mlp.w2 は FP16）。"""

    kv_dtype = torch.float16
    supports_broadcast_kv = True
    velocity_input_dtype = torch.float16

    def __init__(self, model, checkpoint=None, log=None):
        self.add_norm, self.swiglu = gpu_kernels.build(velocity_graphs._KERNELS, "add_norm", "swiglu")
        self.qk_rope_compact, self.add_norm_quant, self.quant_row = gpu_kernels.build(
            _COMPACT_KERNELS, "qk_rope_compact", "add_norm_quant", "quant_row_1280"
        )
        _get_triton_kernels()
        super().__init__(model, log=log)
        self.call = velocity_graphs.GraphedCall(
            self._core_precomputed, "v5_triton_w8a8", max_graphs=velocity_graphs.MAX_GRAPHS, log=log
        )
        self._cond_call = velocity_graphs.GraphedCall(
            self._core_cond, "v5_triton_w8a8_cond", max_graphs=velocity_graphs.MAX_GRAPHS, log=log
        )
        with torch.inference_mode(False), torch.no_grad():
            self._pack_w8a8_weights(model, checkpoint)
        self.adaln_cache: _AdaLNTableCache | None = None
        if getattr(model, "delta_cond_module", None) is None and os.environ.get("IRODORI_TRITON_ADALN", "1") != "0":
            device = next(model.parameters()).device
            self.adaln_cache = _AdaLNTableCache(self._compute_tables, device, torch.float16)
            _install_adaln_hook(model, self.adaln_cache)

    replays = property(lambda self: self.call.replays + (self._cond_call.replays if hasattr(self, "_cond_call") else 0))
    captures = property(lambda self: self.call.captures + (self._cond_call.captures if hasattr(self, "_cond_call") else 0))
    eager = property(lambda self: self.call.eager + (self._cond_call.eager if hasattr(self, "_cond_call") else 0) + self.skipped)

    def _pack_w8a8_weights(self, model, checkpoint):
        source = velocity_graphs._Weights(checkpoint)
        bf16_act = _read_bf16_activation_leaves(checkpoint)
        names = {id(p): name for name, p in model.named_parameters()}

        def load(param):
            return source(names[id(param)], param)

        def q_parts(linear):
            w = linear.weight.data
            q = w.qdata.detach().to(dtype=torch.int8, device="cuda")
            sc = w.scale.detach().reshape(-1).to(dtype=torch.float32, device="cuda")
            return q, sc

        def join_q(linears):
            qs, scs = zip(*(q_parts(lin) for lin in linears))
            return torch.cat(qs, dim=0).contiguous(), torch.cat(scs, dim=0).contiguous()

        def free_linear(linear):
            linear._parameters["weight"] = torch.nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device="cpu"), requires_grad=False
            )

        def stack(kind, tensor):
            params = [getattr(getattr(ada, f"{part}_{kind}"), tensor) for block in model.blocks
                      for ada in (block.attention_adaln, block.mlp_adaln) for part in ("shift", "scale", "gate")]
            stacked = torch.stack([load(p).half() for p in params])
            for p, part in zip(params, stacked):
                p.data = part
            return stacked.view(len(model.blocks), 2, 3, *params[0].shape)

        self.qkvg_q, self.qkvg_s = [], []
        self.wo_q, self.wo_s = [], []
        self.up_q, self.up_s = [], []
        self.w2_fp16, self.w2_q, self.w2_s = [], [], []
        self.q_scale, self.k_scale = [], []

        for idx, block in enumerate(model.blocks):
            a, m = block.attention, block.mlp
            gq, gs = join_q([a.wq, a.wk, a.wv, a.gate])
            self.qkvg_q.append(gq)
            self.qkvg_s.append(gs)
            oq, os_ = q_parts(a.wo)
            self.wo_q.append(oq.contiguous())
            self.wo_s.append(os_.contiguous())
            uq, us = join_q([m.w1, m.w3])
            self.up_q.append(uq)
            self.up_s.append(us)

            w2_name = f"blocks.{idx}.mlp.w2"
            w2q, w2s = q_parts(m.w2)
            if w2_name in bf16_act or "mlp.w2" in bf16_act:
                self.w2_fp16.append((w2q.float() * w2s[:, None]).half().contiguous())
                self.w2_q.append(None)
                self.w2_s.append(None)
            else:
                self.w2_fp16.append(None)
                self.w2_q.append(w2q.contiguous())
                self.w2_s.append(w2s.contiguous())

            for lin in (a.wq, a.wk, a.wv, a.gate, a.wo, m.w1, m.w2, m.w3):
                free_linear(lin)

            self.q_scale.append(load(a.q_norm.weight).float().contiguous())
            self.k_scale.append(load(a.k_norm.weight).float().contiguous())

        self.adaln = stack("down", "weight"), stack("up", "weight"), stack("up", "bias").float()
        self.out_scale = load(model.out_norm.weight).float().contiguous()
        self.no_shift = torch.zeros_like(self.out_scale)
        for part in ("in_proj", "cond_module", "delta_cond_module", "out_proj"):
            module = getattr(model, part, None)
            if module is not None:
                for p in module.parameters():
                    p.data = load(p).half()

    def _compute_tables(self, t_values):
        cond_embed = self.model._timestep_condition(t_values, None, torch.float16)
        return _modulation_batch(self.adaln, cond_embed)

    def _core_cond(self, x, cond_embed, mask, target_start, slot):
        with gpu_kernels.fp16_accumulation():
            shift, scale, gate = _modulation_batch(self.adaln, cond_embed)
            return self._fused_w8a8(x, shift[0], scale[0], gate[0], mask, target_start, slot)

    def _core_precomputed(self, x, shift, scale, gate, mask, target_start, slot):
        with gpu_kernels.fp16_accumulation():
            return self._fused_w8a8(x, shift, scale, gate, mask, target_start, slot)

    def _fused_w8a8(self, x, shift, scale, gate, mask, target_start, slot):
        rows, frames, _ = x.shape
        total = rows * frames
        positions = (target_start[:, None] + torch.arange(frames, device=x.device)[None]).float().reshape(-1, 1)
        angle = positions * 10000.0 ** (-torch.arange(0, HEAD_DIM, 2, device=x.device).float() / HEAD_DIM)
        cos, sin = angle.cos(), angle.sin()

        residual = self.model.in_proj(x).contiguous()
        update, update_gate = None, gate[0, 0]

        xq = torch.empty((total, DIM), device=x.device, dtype=torch.int8)
        xs = torch.empty((total,), device=x.device, dtype=torch.float32)
        q = x.new_empty(rows, frames, HEADS, HEAD_DIM)
        k = x.new_empty(rows, frames, HEADS, HEAD_DIM)
        gated = torch.empty_like(residual)
        qkvg_out = x.new_empty(total, 5120)
        hidden_dim = self.up_q[0].shape[0] // 2
        mlp_gated = x.new_empty(rows, frames, hidden_dim)
        mlp_gated_2d = mlp_gated.view(total, hidden_dim)
        wo_out = x.new_empty(total, DIM)

        for i, block in enumerate(self.model.blocks):
            a = block.attention
            self.add_norm_quant(total, 256, residual, residual if update is None else update, update_gate,
                                scale[i, 0], shift[i, 0], xq, xs, int(update is not None), float(block.attention_adaln.eps))
            w8a8_gemm(xq, xs, self.qkvg_q[i], self.qkvg_s[i], out=qkvg_out)
            joint = qkvg_out.view(rows, frames, 5120)
            self.qk_rope_compact((total * 4, 2), 160, joint, self.q_scale[i], self.k_scale[i],
                                 cos, sin, q, k, frames, float(a.q_norm.eps))
            split_kv_gated_attn(q, k, joint, slot.k[i], slot.v[i], mask, slot.mask, out=gated)
            self.quant_row(total, 256, gated, xq, xs)
            w8a8_gemm(xq, xs, self.wo_q[i], self.wo_s[i], out=wo_out)
            update, update_gate = wo_out.view(rows, frames, DIM), gate[i, 0]

            self.add_norm_quant(total, 256, residual, update, update_gate,
                                scale[i, 1], shift[i, 1], xq, xs, 1, float(block.mlp_adaln.eps))
            w8a8_up_swiglu(xq, xs, self.up_q[i], self.up_s[i], out=mlp_gated_2d)
            if self.w2_fp16[i] is not None:
                update = F.linear(mlp_gated, self.w2_fp16[i])
            else:
                flat_h = mlp_gated.view(total, hidden_dim)
                hs = flat_h.abs().amax(dim=-1).float() / 127.0
                inv_hs = torch.where(hs > 0, 1.0 / hs, torch.zeros_like(hs))
                hq = (flat_h.float() * inv_hs[:, None]).round().clamp(-127, 127).to(torch.int8)
                update = w8a8_gemm(hq, hs, self.w2_q[i], self.w2_s[i]).view(rows, frames, DIM)
            update_gate = gate[i, 1]

        norm_out = torch.empty_like(residual)
        self.add_norm(total, 256, residual, update, update_gate,
                      self.out_scale, self.no_shift, norm_out, 1, float(self.model.out_norm.eps))
        out = self.model.out_proj(norm_out)
        return out.float() * mask[:, :, None]

    def __call__(self, x_t, t, conditions, latent_mask, delta_t=None, context_kv=None):
        if context_kv is None:
            context_kv = self.model.project_context(conditions)
        frames = int(x_t.shape[1])
        pre = self.adaln_cache.next_mod() if (self.adaln_cache is not None and delta_t is None) else None
        slot = self._slot(conditions, context_kv)
        if pre is not None:
            shift, scale, gate = pre
            if self.call.disabled or frames > MAX_FRAMES or torch.is_grad_enabled():
                self.skipped += 1
                return self._core_precomputed(x_t.half(), shift, scale, gate, latent_mask,
                                              conditions.target_start, slot)
            width = velocity_graphs._round_frames(frames)
            out = self.call(F.pad(x_t.half(), (0, 0, 0, width - frames)),
                            shift, scale, gate,
                            F.pad(latent_mask, (0, width - frames)),
                            conditions.target_start, slot)
            return out[:, :frames]
        cond_embed = self.model._timestep_condition(t, delta_t, torch.float16)
        if self._cond_call.disabled or frames > MAX_FRAMES or torch.is_grad_enabled():
            self.skipped += 1
            return self._core_cond(x_t.half(), cond_embed, latent_mask, conditions.target_start, slot)
        width = velocity_graphs._round_frames(frames)
        out = self._cond_call(F.pad(x_t.half(), (0, 0, 0, width - frames)), cond_embed,
                              F.pad(latent_mask, (0, width - frames)),
                              conditions.target_start, slot)
        return out[:, :frames]

    def release(self):
        self.packed.clear()
        for slot in self.slots.values():
            slot.source = None
        all_entries = list(self.call.graphs.values())
        if hasattr(self, "_cond_call"):
            all_entries.extend(self._cond_call.graphs.values())
        used = {id(v) for entry in all_entries for v in entry[0] if isinstance(v, velocity_graphs._ContextSlot)}
        for key in [k for k, slot in self.slots.items() if id(slot) not in used]:
            del self.slots[key]

    def clear(self):
        _uninstall_adaln_hook(self.model)
        self.adaln_cache = None
        if hasattr(self, "_cond_call"):
            self._cond_call.clear()
        super().clear()


def install(model, log=None, checkpoint=None):
    """条件に合えば Triton 版の VelocityGraphs を入れて返す。対象外・無効なら None。"""
    if not supported():
        return None
    if w8a8_supported(model):
        wrapper = TritonW8A8VelocityGraphs(model, checkpoint=checkpoint, log=log)
        model.velocity = wrapper
        return wrapper
    if fp16_supported(model):
        wrapper = TritonFusedVelocityGraphs(model, checkpoint=checkpoint, log=log)
        model.velocity = wrapper
        return wrapper
    return None
