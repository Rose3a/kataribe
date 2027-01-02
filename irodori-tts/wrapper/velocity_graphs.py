"""PyTorch 版（TensorRT なしの CUDA）の v5 DiT を CUDA Graph で流す。

素の PyTorch では DiT 1 回（12 層）の数百個の小さなカーネルを毎ステップ CPU から積み直しており、
短い行ではその手間が GPU の計算より長い。1 回ぶんを記録し、同じ形のあいだはリプレイする。

- フレーム数と文脈の長さは区切りまで 0 で埋め（マスクで無視される）、行をまたいで同じグラフを使う。
- 文脈 K/V は 12 層ぶんを 1 組の固定バッファ（_ContextSlot）に置き、行ごとに 1 回だけ書き込む。
  どの枝にも使われない列は詰める（TensorRT 版の trt_v5._pack_context と同じ）。
- 長い行（MAX_FRAMES 超）は GPU の計算が大半で得が小さく、作業領域だけ増えるので素のまま流す。

RTX 30 系以降の v5 Small（MeanFlow・PDD も同じ形）では、DiT だけ FP16 にして演算をまとめた
FusedVelocityGraphs を使う。BF16 の約 1.7 倍速く、FP32 との差も約 1/4 になる（RTX 3060）。
"""
from __future__ import annotations

import sys
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F

from cuda_graphs import GraphedCall, persistent
import gpu_kernels
import trt_v5

FRAME_STEP = 32
CONTEXT_STEP = 32
CONTEXT_BUCKETS = (64, 128, 256, 512, 1024)
MAX_FRAMES = 512
MAX_GRAPHS = 40


def _round_up(size: int, step: int) -> int:
    return max(step, (size + step - 1) // step * step)


def _round_frames(frames: int) -> int:
    """32 step up to 128, then 64 step up to MAX_FRAMES to reduce graph thrashing."""
    if frames <= 128:
        return _round_up(frames, 32)
    return _round_up(frames, 64)


def _round_context(size: int) -> int:
    """Coarse geometric buckets for context KV width (masked tiles are skipped)."""
    for bucket in CONTEXT_BUCKETS:
        if size <= bucket:
            return bucket
    return _round_up(size, 256)


class _ContextSlot:
    """(行数, 文脈の長さ) ごとの固定バッファ。グラフはこの場所を直接読む。"""

    def __init__(self, layers, batch, width, heads, head_dim, device, dtype, kv_batch=None):
        kv_b = batch if kv_batch is None else kv_batch
        shape = (layers, kv_b, width, heads, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.mask = torch.zeros((batch, width), device=device, dtype=torch.bool)
        self.kv_batch = kv_b
        self.source = None

    def load(self, source, mask, k, v):
        width = mask.shape[1]
        self.mask.zero_()
        self.mask[:, :width].copy_(mask)
        if self.kv_batch == 1 and k.shape[1] > 1:
            self.k[:, :, :width].copy_(k[:, :1])
            self.v[:, :, :width].copy_(v[:, :1])
        else:
            self.k[:, :, :width].copy_(k)
            self.v[:, :, :width].copy_(v)
        # 前の行の値が残っていてもマスクで見えないが、リプレイの結果を行の順に依らせない
        self.k[:, :, width:].zero_()
        self.v[:, :, width:].zero_()
        self.source = source


class VelocityGraphs:
    """``model.velocity`` の差し替え。回数の属性は GraphedCall と同じ（速度検証パネル用）。"""

    def __init__(self, model, log=None):
        from irodori_tts_v5.layers import half_rotary
        self.model, self.eager_velocity, self.half_rotary = model, model.velocity, half_rotary
        self.call = GraphedCall(self._core, 'v5_velocity', max_graphs=MAX_GRAPHS, log=log)
        self.slots: OrderedDict = OrderedDict()
        self.packed: dict = {}
        self.skipped = 0
        trt_v5._install_scale_kv_hook()

    kv_dtype = None  # 文脈 K/V の固定バッファの型（None は元のまま）
    supports_broadcast_kv = False
    velocity_input_dtype = None

    replays = property(lambda self: self.call.replays)
    captures = property(lambda self: self.call.captures)
    eager = property(lambda self: self.call.eager + self.skipped)
    last_key = property(lambda self: self.call.last_key)
    graphs = property(lambda self: self.call.graphs)

    def _core(self, x, cond_embed, mask, target_start, slot):
        rows, frames, _ = x.shape
        positions = target_start[:, None] + torch.arange(frames, device=x.device)[None]
        allowed = torch.cat((mask, slot.mask), 1)[:, None, None, :]
        h = self.model.in_proj(x)
        for i, block in enumerate(self.model.blocks):
            a = block.attention
            y, gate = block.attention_adaln(h, cond_embed)
            q = self.half_rotary(a.q_norm(a.wq(y).reshape(rows, frames, a.heads, a.head_dim)), positions)
            k = self.half_rotary(a.k_norm(a.wk(y).reshape(rows, frames, a.heads, a.head_dim)), positions)
            v = a.wv(y).reshape(rows, frames, a.heads, a.head_dim)
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                torch.cat((k, slot.k[i]), 1).transpose(1, 2),
                torch.cat((v, slot.v[i]), 1).transpose(1, 2),
                attn_mask=allowed)
            out = out.transpose(1, 2).reshape(rows, frames, -1) * torch.sigmoid(a.gate(y))
            h = h + gate * a.wo(out)
            y, gate = block.mlp_adaln(h, cond_embed)
            h = h + gate * block.mlp(y)
        out = self.model.out_proj(self.model.out_norm(h)).to(dtype=x.dtype)
        return out * mask[:, :, None]

    def _slot(self, conditions, context_kv):
        source = (id(context_kv), id(conditions), trt_v5._KV_MUTATION_EPOCH.get(id(context_kv), 0))
        entry = self.packed.get(source)
        shared_b1 = bool(self.supports_broadcast_kv and getattr(context_kv, "_shared_batch1", False))
        if entry is None:
            mask, k, v = trt_v5._pack_context(conditions, context_kv, unique_kv=shared_b1)
            # 参照を持っておく（合成中に id が使い回されないように）。release() で手放す
            entry = self.packed[source] = (conditions, context_kv, mask, k, v)
        _, _, mask, k, v = entry
        batch = int(mask.shape[0])
        width = _round_context(int(mask.shape[1])) if self.supports_broadcast_kv else _round_up(int(mask.shape[1]), CONTEXT_STEP)
        kv_batch = 1 if (shared_b1 and k.shape[1] == 1) else batch
        key = (batch, width, kv_batch) if self.supports_broadcast_kv else (batch, width)
        slot = self.slots.get(key)
        if slot is None:
            with persistent():
                slot = self.slots[key] = _ContextSlot(
                    k.shape[0], batch, width, k.shape[3], k.shape[4],
                    k.device, self.kv_dtype or k.dtype, kv_batch=kv_batch,
                )
        if slot.source != source:
            slot.load(source, mask, k, v)
        return slot

    def __call__(self, x_t, t, conditions, latent_mask, delta_t=None, context_kv=None):
        frames = int(x_t.shape[1])
        if (context_kv is None or self.call.disabled or not x_t.is_cuda or frames > MAX_FRAMES
                or torch.is_grad_enabled() or self.model.training):
            self.skipped += 1
            return self.eager_velocity(x_t, t, conditions, latent_mask, delta_t, context_kv)
        width = _round_frames(frames)
        cond_embed = self.model._timestep_condition(t, delta_t, x_t.dtype)
        slot = self._slot(conditions, context_kv)
        out = self.call(F.pad(x_t, (0, 0, 0, width - frames)), cond_embed,
                        F.pad(latent_mask, (0, width - frames)), conditions.target_start, slot)
        return out[:, :frames]

    def release(self):
        """1 行終わったら、その行の文脈を手放す（グラフと固定バッファは残す）。"""
        self.packed.clear()
        for slot in self.slots.values():
            slot.source = None
        # 捨てられたグラフだけが使っていたバッファを返す
        used = {id(v) for entry in self.call.graphs.values() for v in entry[0] if isinstance(v, _ContextSlot)}
        for key in [k for k, slot in self.slots.items() if id(slot) not in used]:
            del self.slots[key]

    def clear(self):
        self.packed.clear()
        self.call.clear()
        self.slots.clear()


# ------------------------------------------------------------------ FP16・演算をまとめた版
DIM, HEADS, HEAD_DIM = 1280, 20, 64
DIT_PARTS = ("in_proj", "cond_module", "delta_cond_module", "blocks", "out_norm", "out_proj")

_KERNELS = r"""
__device__ __forceinline__ float warp_sum(float v){
  for(int o=16;o;o>>=1) v+=__shfl_xor_sync(0xffffffffu,v,o);
  return v;
}
// 残差に前の層の出力を足し（res += gate*upd）、RMS で正規化して scale・shift を掛ける。1 ブロック = 1 フレーム
extern "C" __global__ void add_norm(half_t* res,const half_t* upd,const float* gate,const float* scale,const float* shift,
                                    half_t* out,int has_upd,float eps){
  __shared__ float part[8];
  int t=threadIdx.x; long long base=(long long)blockIdx.x*1280; float r[5],s=0;
  for(int i=0;i<5;i++){
    int c=t+i*256; float v=h2f(res[base+c]);
    if(has_upd){ half_t w=f2h(v+gate[c]*h2f(upd[base+c])); res[base+c]=w; v=h2f(w); }
    r[i]=v; s+=v*v;
  }
  s=warp_sum(s);
  if((t&31)==0) part[t>>5]=s;
  __syncthreads();
  s=0; for(int i=0;i<8;i++) s+=part[i];
  float inv=rsqrtf(s/1280.f+eps);
  for(int i=0;i<5;i++){ int c=t+i*256; out[base+c]=f2h(r[i]*inv*scale[c]+shift[c]); }
}
// q・k の正規化と回転（前半の頭だけ）、k・v を K/V バッファの先頭 T フレームへ書く。1 warp = 1 つの頭
extern "C" __global__ void qk_rope(const half_t* x,const float* wq,const float* wk,const float* cs,const float* sn,
                                   half_t* query,half_t* keys,half_t* values,int T,int K,float eps){
  int is_key=blockIdx.y, row=blockIdx.x/4, head=(blockIdx.x%4)*5+(threadIdx.x>>5), p=threadIdx.x&31, c=head*64+2*p;
  const half_t* in=x+(long long)row*5120+(is_key?1280:0)+c; const float* w=(is_key?wk:wq)+c;
  float a=h2f(in[0]), b=h2f(in[1]), inv=rsqrtf(warp_sum(a*a+b*b)/64.f+eps);
  a*=inv*w[0]; b*=inv*w[1];
  if(head<10){ float co=cs[(long long)row*32+p], si=sn[(long long)row*32+p], t=a*co-b*si; b=a*si+b*co; a=t; }
  if(!is_key){ half_t* o=query+(long long)row*1280+c; o[0]=f2h(a); o[1]=f2h(b); return; }
  long long d=((long long)(row/T)*K+row%T)*1280+c;
  keys[d]=f2h(a); keys[d+1]=f2h(b);
  const half_t* v=x+(long long)row*5120+2560+c; values[d]=v[0]; values[d+1]=v[1];
}
// y*sigmoid(g)。g は q/k/v/gate をまとめた積の最後の 1/4
extern "C" __global__ void gate_attention(const half_t* y,const half_t* x,half_t* out,int rows){
  unsigned int i=(unsigned int)blockIdx.x*1024u+threadIdx.x, n=(unsigned int)rows*1280u;
  for(int k=0;k<4;k++,i+=256u) if(i<n){
    unsigned int r=i/1280u, c=i-r*1280u;
    out[i]=f2h(h2f(y[i])/(1.f+__expf(-h2f(x[(long long)r*5120+3840+c]))));
  }
}
// silu(a)*b。a・b は w1/w3 をまとめた積の前半・後半
extern "C" __global__ void swiglu(const half_t* x,half_t* out,int rows,int W){
  unsigned int uW=(unsigned int)W;
  unsigned int i=(unsigned int)blockIdx.x*1024u+threadIdx.x, n=(unsigned int)rows*uW;
  for(int k=0;k<4;k++,i+=256u) if(i<n){
    unsigned int row=i/uW, c=i-row*uW;
    long long r=(long long)row*2*uW+c;
    float a=h2f(x[r]);
    out[i]=f2h(a/(1.f+__expf(-a))*h2f(x[r+uW]));
  }
}
"""


def fused_supported(model) -> bool:
    """カーネルの形（v5 Small）に合い、量子化していない DiT か。"""
    if not gpu_kernels.supported() or not len(model.blocks):
        return False
    return all(b.attention.heads == HEADS and b.attention.head_dim == HEAD_DIM
               and type(p.data) is torch.Tensor and p.is_cuda and p.is_floating_point()
               for b in model.blocks for p in b.parameters())


class _Weights:
    """チェックポイントの FP32 の重み。読めないときは、読み込み済み（BF16）の値を使う。"""

    def __init__(self, checkpoint):
        self.file, self.names = None, set()
        if checkpoint and Path(checkpoint).suffix == ".safetensors":
            from safetensors import safe_open
            self.file = safe_open(str(checkpoint), "pt")
            self.names = set(self.file.keys())

    def __call__(self, name: str, param: torch.Tensor) -> torch.Tensor:
        if name in self.names and list(self.file.get_slice(name).get_shape()) == list(param.shape):
            return self.file.get_tensor(name).to(param.device)
        return param.data


class FusedVelocityGraphs(VelocityGraphs):
    """DiT を FP16 で流す版。エンコーダ・時間予測・文脈 K/V の計算は BF16 のまま。

    - q/k/v/gate と w1/w3 は重みを 1 枚につなぎ、行列積を 1 回にする。model の重みはその一部を指すので増えない。
    - adaLN は全層ぶんの重みを積み、1 回でまとめて計算する（同じ呼び出しの行はすべて同じ時刻 t）。
    - 正規化・回転・ゲートは、まとめたカーネル（_KERNELS）で流す。
    - K/V は層をまたいで 1 組のバッファを使い回す。
    """

    kv_dtype = torch.float16
    velocity_input_dtype = torch.float16

    def __init__(self, model, checkpoint=None, log=None):
        self.add_norm, self.qk_rope, self.gate_attention, self.swiglu = gpu_kernels.build(
            _KERNELS, "add_norm", "qk_rope", "gate_attention", "swiglu")
        super().__init__(model, log=log)
        with torch.inference_mode(False), torch.no_grad():
            self._pack_weights(model, _Weights(checkpoint))

    def _pack_weights(self, model, source):
        names = {id(p): name for name, p in model.named_parameters()}

        def load(param):
            return source(names[id(param)], param)

        def join(params, dim=0):
            """params を dim でつないだ FP16 の 1 枚にし、各 param はその一部を指すようにする。"""
            joined = torch.cat([load(p).half() for p in params], dim).contiguous()
            for p, part in zip(params, joined.split([p.shape[dim] for p in params], dim)):
                p.data = part
            return joined

        def stack(kind, tensor):
            """adaLN の (層, attention/mlp, shift/scale/gate, ...) の 1 枚。"""
            params = [getattr(getattr(ada, f"{part}_{kind}"), tensor) for block in model.blocks
                      for ada in (block.attention_adaln, block.mlp_adaln) for part in ("shift", "scale", "gate")]
            stacked = torch.stack([load(p).half() for p in params])
            for p, part in zip(params, stacked):
                p.data = part
            return stacked.view(len(model.blocks), 2, 3, *params[0].shape)

        attention = [block.attention for block in model.blocks]
        self.qkvg = [join([a.wq.weight, a.wk.weight, a.wv.weight, a.gate.weight]) for a in attention]
        self.up = [join([block.mlp.w1.weight, block.mlp.w3.weight]) for block in model.blocks]
        self.adaln = stack("down", "weight"), stack("up", "weight"), stack("up", "bias").float()
        # 正規化の係数は小さいので FP32 で持つ。k_norm は文脈 K/V の計算でも使うので、model の方は変えない。
        self.q_scale = [load(a.q_norm.weight).float().contiguous() for a in attention]
        self.k_scale = [load(a.k_norm.weight).float().contiguous() for a in attention]
        self.out_scale = load(model.out_norm.weight).float().contiguous()
        self.no_shift = torch.zeros_like(self.out_scale)
        singles = [p for a, block in zip(attention, model.blocks) for p in (a.wo.weight, block.mlp.w2.weight)]
        for part in ("in_proj", "cond_module", "delta_cond_module", "out_proj"):
            module = getattr(model, part, None)
            singles += list(module.parameters()) if module is not None else []
        for p in singles:
            p.data = load(p).half()

    def _modulation(self, cond_embed):
        """全層の (shift, 1 + scale, gate)。各 (層, attention/mlp, DIM)。"""
        down, up, bias = self.adaln
        cond = cond_embed[0, 0].view(3, DIM)
        low = torch.einsum("pd,lapkd->lapk", F.silu(cond), down)
        mod = torch.einsum("lapk,lapdk->lapd", low, up).float() + bias + cond.float()
        return mod[:, :, 0].contiguous(), (mod[:, :, 1] + 1.0).contiguous(), mod[:, :, 2].tanh()

    def _core(self, x, cond_embed, mask, target_start, slot):
        with gpu_kernels.fp16_accumulation():
            return self._fused(x, cond_embed, mask, target_start, slot)

    def _fused(self, x, cond_embed, mask, target_start, slot):
        rows, frames, _ = x.shape
        # K/V の長さが 16 の倍数でないと、attention がマスクを頭ごとに展開してそろえる（55 秒の行で約 0.28GB）。
        # 足りない分は、マスクで隠した 0 の列で埋める。グラフで流す形は元から 32 の倍数
        width = slot.k.shape[2]
        fill = -(frames + width) % 16
        total, keys = rows * frames, frames + width + fill
        shift, scale, gate = self._modulation(cond_embed)
        positions = (target_start[:, None] + torch.arange(frames, device=x.device)[None]).float().reshape(-1, 1)
        angle = positions * 10000.0 ** (-torch.arange(0, HEAD_DIM, 2, device=x.device).float() / HEAD_DIM)
        cos, sin = angle.cos(), angle.sin()
        hidden = ~torch.cat((mask, slot.mask), 1)
        if fill:
            hidden = F.pad(hidden, (0, fill), value=True)
        bias = x.new_zeros(hidden.shape).masked_fill_(hidden, float("-inf"))
        bias = bias[:, None, None, :].expand(rows, HEADS, frames, keys)
        k, v = (x.new_empty(rows, keys, HEADS, HEAD_DIM) for _ in range(2))
        if fill:
            k[:, -fill:], v[:, -fill:] = 0, 0
        residual = self.model.in_proj(x).contiguous()
        update, update_gate = None, gate[0, 0]

        def normalize(scale, shift, eps):
            out = torch.empty_like(residual)
            self.add_norm(total, 256, residual, residual if update is None else update, update_gate, scale, shift,
                          out, int(update is not None), float(eps))
            return out

        for i, block in enumerate(self.model.blocks):
            a = block.attention
            joint = F.linear(normalize(scale[i, 0], shift[i, 0], block.attention_adaln.eps), self.qkvg[i])
            k[:, frames:frames + width].copy_(slot.k[i])
            v[:, frames:frames + width].copy_(slot.v[i])
            q = x.new_empty(rows, frames, HEADS, HEAD_DIM)
            self.qk_rope((total * 4, 2), 160, joint, self.q_scale[i], self.k_scale[i], cos, sin, q, k, v,
                         frames, keys, float(a.q_norm.eps))
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                               attn_mask=bias).transpose(1, 2).contiguous()
            gated = torch.empty_like(residual)
            self.gate_attention((total * DIM + 1023) // 1024, 256, y, joint, gated, total)
            update, update_gate = a.wo(gated), gate[i, 0]
            joint = F.linear(normalize(scale[i, 1], shift[i, 1], block.mlp_adaln.eps), self.up[i])
            hidden_dim = joint.shape[-1] // 2
            gated = x.new_empty(rows, frames, hidden_dim)
            self.swiglu((total * hidden_dim + 1023) // 1024, 256, joint, gated, total, hidden_dim)
            update, update_gate = block.mlp.w2(gated), gate[i, 1]
        out = self.model.out_proj(normalize(self.out_scale, self.no_shift, self.model.out_norm.eps))
        return out.float() * mask[:, :, None]

    def __call__(self, x_t, t, conditions, latent_mask, delta_t=None, context_kv=None):
        if context_kv is None:
            context_kv = self.model.project_context(conditions)
        frames = int(x_t.shape[1])
        cond_embed = self.model._timestep_condition(t, delta_t, torch.float16)
        slot = self._slot(conditions, context_kv)
        if self.call.disabled or frames > MAX_FRAMES or torch.is_grad_enabled():
            self.skipped += 1
            return self._core(x_t.half(), cond_embed, latent_mask, conditions.target_start, slot)
        width = _round_frames(frames)
        out = self.call(F.pad(x_t.half(), (0, 0, 0, width - frames)), cond_embed,
                        F.pad(latent_mask, (0, width - frames)), conditions.target_start, slot)
        return out[:, :frames]


def install(model, log=None, checkpoint=None) -> VelocityGraphs:
    wrapper = None
    try:
        import triton_v5
        if triton_v5.supported():
            wrapper = triton_v5.install(model, log=log, checkpoint=checkpoint)
            if wrapper is not None:
                return wrapper
    except Exception as exc:  # noqa: BLE001 - NVRTC FP16 / BF16 へフォールバック
        print(f"[torch] Triton DiT unavailable, falling back: {exc}", file=sys.stderr, flush=True)
    if fused_supported(model):
        try:
            wrapper = FusedVelocityGraphs(model, checkpoint, log=log)
        except Exception as exc:  # noqa: BLE001 - 今までの BF16 で動かす
            print(f"[torch] FP16 DiT unavailable, using BF16: {exc}", file=sys.stderr, flush=True)
            for part in DIT_PARTS:  # 途中まで FP16 にした重みを戻す
                for p in getattr(model, part).parameters() if getattr(model, part, None) is not None else ():
                    p.data = p.data.bfloat16()
    wrapper = wrapper or VelocityGraphs(model, log=log)
    model.velocity = wrapper
    return wrapper
