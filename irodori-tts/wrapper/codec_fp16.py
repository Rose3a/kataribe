"""PyTorch 版のフル 48kHz デコーダを FP16・channels-last で流す（TensorRT を使わない CUDA 用）。

今までの BF16 の約 1.4 倍速く、FP32 との SNR は 44 → 63 dB。BF16 では静かな所の 12kHz より上に数 dB の
ノイズが乗るが、それも消える（RTX 3060）。形と順番は dacvae の Decoder と同じで、違うのは計算のしかただけ:

- 音の並びを (B, 1, 時間, チャンネル) にし、畳み込みは 2 次元で行う
- Snake と、その前の畳み込みの bias、または残差の足し算を 1 つのカーネルにまとめる（中は FP32）

参照音声のエンコーダは BF16 のまま（話者の声が変わらないように）。考え方は本家 #77 による。
"""
from __future__ import annotations

import dataclasses
import gc
import os
import sys

import torch
import torch.nn.functional as F
from torch import nn

import gpu_kernels

_KERNELS = r"""
// x に bias を足し、skip があればそれも足す。なければ Snake（x + sin(a x)^2 / a）
extern "C" __global__ void snake(const half_t* x,const half_t* alpha,const half_t* bias,const half_t* skip,half_t* out,
                                 int C,int has_bias,int has_skip,int blocks,int tail){
  long long n=(long long)(blocks-1)*1024+tail, i=(long long)blockIdx.x*1024+threadIdx.x;
  for(int k=0;k<4;k++,i+=256) if(i<n){
    int c=i%C; float v=h2f(x[i]);
    if(has_bias) v+=h2f(bias[c]);
    if(has_skip) v+=h2f(skip[i]);
    else{ float a=h2f(alpha[c]), s=sinf(a*v); v+=s*s/(a+1e-9f); }
    out[i]=f2h(v);
  }
}
"""


def _weight(conv) -> torch.Tensor:
    if hasattr(conv, "weight_g"):
        return torch._weight_norm(conv.weight_v, conv.weight_g, 0)
    return conv.weight


class _Conv:
    def __init__(self, conv):
        if conv.groups != 1 or getattr(conv, "pad_mode", "none") != "none" or conv.bias is None:
            raise ValueError("unsupported DACVAE convolution")
        self.weight = _weight(conv).detach().half().unsqueeze(2).contiguous(memory_format=torch.channels_last)
        self.bias = conv.bias.detach().half().contiguous()
        self.options = {"stride": (1, conv.stride[0]), "padding": (0, conv.padding[0]), "dilation": (1, conv.dilation[0])}
        self.run = F.conv2d
        if isinstance(conv, nn.ConvTranspose1d):
            self.run = F.conv_transpose2d
            self.options["output_padding"] = (0, conv.output_padding[0])

    def __call__(self, x, bias=True):
        return self.run(x, self.weight, self.bias if bias else None, **self.options)


class Decoder:
    """dacvae の量子化器の出口とデコーダ（FP32 で読んだもの）から作る。latent (B, T, 32) → 音 (B, 1, samples)。"""

    def __init__(self, model):
        from dacvae.model.dacvae import DecoderBlock, ResidualUnit
        from dacvae.nn.layers import Snake1d

        self.snake, = gpu_kernels.build(_KERNELS, "snake")
        self.latent = _Conv(model.quantizer.out_proj)
        first, *blocks = model.decoder.model
        self.first = _Conv(first)
        self.blocks = []
        for block in blocks:
            if not isinstance(block, DecoderBlock) or block._chunk_size != 2 or len(block.block) != 12:
                raise ValueError("unsupported DACVAE decoder block")
            act, up, *units = (block.block[i] for i in (0, 1, 4, 5, 8))
            if not isinstance(act, Snake1d) or not isinstance(block.block[9], nn.Identity):
                raise ValueError("unsupported DACVAE decoder block")
            layers = []
            for unit in units:
                if not isinstance(unit, ResidualUnit) or len(unit.block) != 4:
                    raise ValueError("unsupported DACVAE residual unit")
                a, conv, b, out = unit.block
                layers.append((self._alpha(a), _Conv(conv), self._alpha(b), _Conv(out)))
            self.blocks.append((self._alpha(act), _Conv(up), layers))
        act, last, tanh, *_ = model.decoder.wm_model.encoder_block.pre  # 透かしの前の、音にする所
        if not isinstance(tanh, nn.Tanh):
            raise ValueError("unsupported DACVAE output layer")
        self.last = self._alpha(act), _Conv(last)

    @staticmethod
    def _alpha(snake) -> torch.Tensor:
        return snake.alpha.detach().half().flatten().contiguous()

    def _mix(self, x, alpha=None, bias=None, skip=None):
        """x・skip は channels-last の (B, C, 1, T)。"""
        out = torch.empty_like(x, memory_format=torch.channels_last)
        blocks = (x.numel() + 1023) // 1024
        self.snake(blocks, 256, x, x if alpha is None else alpha, x if bias is None else bias, x if skip is None else skip,
                   out, x.shape[1], int(bias is not None), int(skip is not None), blocks, x.numel() - (blocks - 1) * 1024)
        return out

    @torch.inference_mode()
    def __call__(self, latent: torch.Tensor) -> torch.Tensor:
        x = latent.to(self.first.weight.device, torch.float16).transpose(1, 2).unsqueeze(2)
        x = self.latent(x.contiguous(memory_format=torch.channels_last))
        x, bias = self.first(x, bias=False), self.first.bias
        for alpha, up, units in self.blocks:
            x, bias = up(self._mix(x, alpha, bias)), None
            for a, conv, b, out in units:
                y = conv(self._mix(x, a), bias=False)
                y = out(self._mix(y, b, conv.bias), bias=False)
                x = self._mix(y, bias=out.bias, skip=x)
        alpha, conv = self.last
        return conv(self._mix(x, alpha)).squeeze(2).float().tanh()


def wanted() -> bool:
    """フル版デコーダを FP16 で流せるか。True なら codec を FP32 で読み、install() に渡す。"""
    return (os.environ.get("IRODORI_CODEC_DECODER", "full") or "full") == "full" and gpu_kernels.supported()


def install(runtime) -> bool:
    """FP32 で読んだ codec のデコーダを FP16 版にし、残り（参照音声のエンコーダ）を BF16 にする。"""
    codec = runtime.codec
    decoder = None
    try:
        decoder = Decoder(codec.model)
        hop = int(codec.model.hop_length)
        shape = tuple(decoder(torch.zeros(1, 2, codec.latent_dim)).shape)
        if shape != (1, 1, 2 * hop):
            raise ValueError(f"unexpected output {shape}")
    except Exception as exc:  # noqa: BLE001 - 今までの BF16 で動かす
        decoder = None
        print(f"[torch] FP16 codec decoder unavailable, using BF16: {exc}", file=sys.stderr, flush=True)
    if decoder is not None:
        codec.model.quantizer.out_proj = nn.Identity()
        codec.model.decoder = nn.Identity()  # 元の重みは手放す
        codec.decode_latent = decoder
    codec.model.to(torch.bfloat16)
    for module in codec.model.modules():
        if isinstance(vars(module).get("weight"), torch.Tensor):  # weight_norm の計算結果は .to() で変わらない
            module.weight = module.weight.to(torch.bfloat16)
    codec.dtype = torch.bfloat16
    # dacvae の Snake は JIT で、型ごとに最初の 1 回だけ値が少し違う。codec の読み込みが FP32 で済ませた空の
    # エンコードを BF16 でもしておく（しないと、最初に使う参照音声だけ約 1% ずれる）
    with torch.inference_mode():
        codec.model.encode(torch.zeros(1, 1, 2048, device=codec.device, dtype=codec.dtype))
    runtime.key = dataclasses.replace(runtime.key, codec_precision="bf16")
    gc.collect()  # dacvae の部品は循環参照を持ち、待つと FP32 の重み（約 300MB）が GPU に残る
    return decoder is not None
