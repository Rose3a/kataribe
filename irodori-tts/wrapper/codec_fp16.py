"""PyTorch 版のフル 48kHz デコーダを FP16・channels-last で流す（TensorRT を使わない CUDA 用）。

今までの BF16 の約 1.4 倍速く、FP32 との SNR は 44 → 63 dB。BF16 では静かな所の 12kHz より上に数 dB の
ノイズが乗るが、それも消える（RTX 3060）。形と順番は dacvae の Decoder と同じで、違うのは計算のしかただけ:

- 音の並びを (B, 1, 時間, チャンネル) にし、畳み込みは 2 次元で行う
- Snake と、その前の畳み込みの bias、または残差の足し算を 1 つのカーネルにまとめる（中は FP32）

参照音声のエンコーダも、v5 では FP16 で流す（TensorRT でも同じ。v4 系は BF16 のまま）。BF16 では音の値も
8 bit に丸めるので、latent が FP32 と約 22% ずれていた（FP16 は約 5%、JVNV の録音など 15 本の中央値）。
考え方は本家 #77 による。
"""
from __future__ import annotations

import copy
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

    def _mix(self, x, alpha=None, bias=None, skip=None, keep=False):
        """x・skip は channels-last の (B, C, 1, T)。x をあとで使わないなら、x に上書きする（作業領域が約 3/4 になる）。"""
        out = torch.empty_like(x, memory_format=torch.channels_last) if keep else x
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
                y = conv(self._mix(x, a, keep=True), bias=False)
                y = out(self._mix(y, b, conv.bias), bias=False)
                x = self._mix(y, bias=out.bias, skip=x)
                del y  # x と同じ場所。残すと、次の段のあいだも 1 枚ぶん持ったままになる
        alpha, conv = self.last
        return conv(self._mix(x, alpha)).squeeze(2).float().tanh()


class DistilledDecoderFp16:
    """蒸留 48kHz デコーダ（w768-48k / w384-48k）を FP16・channels-last・融合 Snake（中は FP32）で流す。"""

    def __init__(self, distilled):
        self.snake, = gpu_kernels.build(_KERNELS, "snake")
        self.latent = _Conv(distilled.projection)
        self.first = _Conv(distilled.intro)
        self.blocks = []
        for seq in distilled.blocks:
            act, up, *units = seq
            layers = []
            for unit in units:
                a, conv, b, out = unit.layers
                layers.append((self._alpha(a), _Conv(conv), self._alpha(b), _Conv(out)))
            self.blocks.append((self._alpha(act), _Conv(up), layers))
        act, last, tanh = distilled.post
        if not isinstance(tanh, nn.Tanh):
            raise ValueError("unsupported distilled decoder output layer")
        self.last = self._alpha(act), _Conv(last)

    @staticmethod
    def _alpha(snake) -> torch.Tensor:
        return snake.alpha.detach().half().flatten().contiguous()

    def _mix(self, x, alpha=None, bias=None, skip=None, keep=False):
        out = torch.empty_like(x, memory_format=torch.channels_last) if keep else x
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
                y = conv(self._mix(x, a, keep=True), bias=False)
                y = out(self._mix(y, b, conv.bias), bias=False)
                x = self._mix(y, bias=out.bias, skip=x)
                del y
        alpha, conv = self.last
        return conv(self._mix(x, alpha)).squeeze(2).float().tanh()


def install_distilled(runtime, variant: str) -> bool:
    """蒸留 48kHz デコーダ（w768-48k / w384-48k）を FP16・融合 Snake 版で入れる。"""
    if not gpu_kernels.supported():
        return False
    import codec_decoder
    try:
        dec, cfg = codec_decoder.load_distilled_decoder(variant)
        if int(cfg.get("sample_rate", 0)) != 48000:
            return False
        fast = DistilledDecoderFp16(dec.cuda())
        probe = fast(torch.zeros(1, 2, runtime.codec.latent_dim))
        hop = int(runtime.codec.model.hop_length)
        if tuple(probe.shape) != (1, 1, 2 * hop):
            raise ValueError(f"unexpected distilled output {tuple(probe.shape)}")
        runtime.codec.model.quantizer.out_proj = nn.Identity()
        runtime.codec.model.decoder = nn.Identity()
        runtime.codec.decode_latent = fast
        runtime.codec.decoder_variant = variant
        gc.collect()
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[torch] FP16 distilled decoder ({variant}) unavailable: {exc}", file=sys.stderr, flush=True)
        return False


def wanted() -> bool:
    """フル版デコーダを FP16 で流せるか。True なら codec を FP32 で読み、install() に渡す。"""
    return (os.environ.get("IRODORI_CODEC_DECODER", "full") or "full") == "full" and gpu_kernels.supported()


def encoder_wanted(generation: str) -> bool:
    """参照音声のエンコーダを FP16 で流すか（v5 だけ）。True なら codec を FP32 で読み、install() に渡す。"""
    return generation == "v5" and gpu_kernels.supported()


def _install_encoder(codec, encoder, in_proj) -> None:
    """FP32 で読んだエンコーダを FP16 にして codec に戻し、encode_waveform が音を FP16 で渡すようにする。

    途中の値は、最大音量の雑音でも 5,415 までで FP16 に収まる。
    """
    for module in (*encoder.modules(), in_proj):
        if "weight_g" in module._parameters:  # 毎回の重みの計算を、FP32 で先に済ませる
            nn.utils.remove_weight_norm(module)
    codec.model.encoder, codec.model.quantizer.in_proj = encoder.half(), in_proj.half()
    view = copy.copy(codec)  # 同じ部品を使い、型だけ違う（codec.dtype はデコーダの型のまま）
    view.dtype = torch.float16
    codec.encode_waveform = view.encode_waveform


def auto_uses_triton(backend: str, decoder: str | None) -> bool:
    """ボコーダが「自動」のとき、TensorRT が入っていても Triton のデコーダを使うか。

    win-triton のフル版だけ。速さは TensorRT とほぼ同じで、VRAM と静かな所の高域ノイズが少ない。
    蒸留版と 24kHz には Triton 版がない。
    """
    return (backend == "triton" and (decoder or "full") == "full"
            and os.environ.get("IRODORI_TRITON_CODEC", "1") != "0" and os.environ.get("IRODORI_FP16", "1") != "0")


def _triton_decoder(codec):
    """win-triton のデコーダ（triton_codec）。使えなければ None。"""
    try:
        import triton_codec
        return triton_codec.build(codec.model, codec.latent_dim, int(codec.model.hop_length)) if triton_codec.wanted() else None
    except Exception as exc:  # noqa: BLE001 - cuDNN の方で動かす
        print(f"[torch] Triton codec decoder unavailable, using cuDNN: {exc}", file=sys.stderr, flush=True)
        return None


def install(runtime, *, decoder: bool = True, encoder: bool = False, triton: bool = False) -> bool:
    """FP32 で読んだ codec のデコーダ（decoder）と参照音声のエンコーダ（encoder）を FP16 にし、残りを BF16 にする。

    triton なら、デコーダは Triton 版を先に試す。デコーダを FP16 版に替えられたら True。
    """
    codec = runtime.codec
    model = codec.model
    fast = _triton_decoder(codec) if decoder and triton else None
    if decoder and fast is None:
        try:
            fast = Decoder(model)
            hop = int(model.hop_length)
            shape = tuple(fast(torch.zeros(1, 2, codec.latent_dim)).shape)
            if shape != (1, 1, 2 * hop):
                raise ValueError(f"unexpected output {shape}")
        except Exception as exc:  # noqa: BLE001 - 今までの BF16 で動かす
            fast = None
            print(f"[torch] FP16 codec decoder unavailable, using BF16: {exc}", file=sys.stderr, flush=True)
    if fast is not None:
        model.quantizer.out_proj = nn.Identity()
        model.decoder = nn.Identity()  # 元の重みは手放す
        codec.decode_latent = fast
    from fast_decoder import FastDecoder
    fp32_decoder = model.decoder if isinstance(model.decoder, FastDecoder) else None
    if fp32_decoder is not None:
        model.decoder = nn.Identity()  # 先に入れ替えた 24kHz のデコーダは FP32 でしか動かないので、型を変えない
    if encoder:
        parts = model.encoder, model.quantizer.in_proj
        model.encoder = model.quantizer.in_proj = nn.Identity()
    model.to(torch.bfloat16)
    for module in model.modules():
        if isinstance(vars(module).get("weight"), torch.Tensor):  # weight_norm の計算結果は .to() で変わらない
            module.weight = module.weight.to(torch.bfloat16)
    codec.dtype = torch.bfloat16
    # dacvae の Snake は JIT で、型ごとに最初の 1 回だけ値が少し違う。codec の読み込みが FP32 で済ませた空の
    # エンコードを、使う型でもしておく（しないと、最初に使う参照音声だけ約 1% ずれる）
    if encoder:  # 重みを作り直すので inference_mode の外で（中で作った重みは、あとで置き直すと使えない）
        _install_encoder(codec, *parts)
    with torch.inference_mode():
        if encoder:
            codec.encode_waveform(torch.zeros(1, 1, 2048), codec.sample_rate, normalize_db=None, ensure_max=False)
            if fast is None and fp32_decoder is None:
                model.decode(torch.zeros(1, codec.latent_dim, 2, device=codec.device, dtype=codec.dtype))
        else:
            model.encode(torch.zeros(1, 1, 2048, device=codec.device, dtype=codec.dtype))
    if fp32_decoder is not None:
        model.decoder = fp32_decoder
    runtime.key = dataclasses.replace(runtime.key, codec_precision="bf16")
    gc.collect()  # dacvae の部品は循環参照を持ち、待つと FP32 の重み（約 300MB）が GPU に残る
    return fast is not None
