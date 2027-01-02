"""フル版 48kHz デコーダを Triton で流す（win-triton のとき。TensorRT の plan は要らない）。

codec_fp16.Decoder（cuDNN の畳み込みと NVRTC の Snake）の約 1.6 倍速く、TensorRT の plan とほぼ同じ（RTX 3060）。
重みと形は codec_fp16.Decoder と同じで、違うのは計算のまとめ方だけ:

- bias・残差の足し算・Snake を畳み込みの出口に入れる。1x1 の出口では、残差を足した x と、次の畳み込みが使う
  Snake(x) を同時に書く。96ch / 192ch ではさらに 7 タップ → Snake → 1x1 も 1 カーネルにまとめる
- Snake の sin は sin.approx.f32 を使い（位相と補正は FP32）、レジスタ退避を無くす（本家 #89 による）
- 行列積は FP16 で足し込む（GeForce では FP32 で足し込む cuDNN より上限が高い）。最後の 96ch だけは FP32。
  FP16 だと静かな所の 12kHz より上に約 0.3dB のノイズが増えるため
- 出力チャンネルを 3 組まとめて計算し、入力を使い回す（遅さの主な原因は計算ではなく、キャッシュからの読み込み）

カーネルは最初の 1 回だけコンパイルし、triton_v5 と同じ .cache/triton に残る。考え方は本家 #77 による。
"""
from __future__ import annotations

import os
import sys
import time

import torch

import codec_fp16
import triton_v5

triton, tl = triton_v5._import_triton()

WIDE = (96, 48)  # FP32 で足し込むチャンネル数
FRONT, BACK = 32, 128  # バッファの前後に付ける 0 の行。カーネルは前 27 行・後ろ M + 27 行まで、端を気にせず読む
# (M, N, K, warps, stages)。1 プログラムで M 時刻 × 3N チャンネル、内積は K ずつ。RTX 3060 で測って決めた
TILES = {
    ("up", 768): (64, 64, 32, 4, 2), ("conv7", 768): (64, 64, 32, 4, 2), ("conv1", 768): (64, 32, 64, 4, 2),
    ("up", 384): (64, 32, 64, 4, 1), ("conv7", 384): (64, 64, 64, 4, 2), ("conv1", 384): (64, 32, 64, 4, 2),
    ("up", 192): (64, 32, 64, 4, 1), ("res", 192): (64, 64, 64, 4, 2),
    ("up", 96): (64, 32, 64, 4, 2), ("res", 96): (64, 32, 32, 4, 2),
    ("up", 48): (64, 16, 32, 4, 2), ("res", 48): (64, 16, 32, 4, 2),
}
# 長さや間隔の値（1 か、16 の倍数か）で別のカーネルを作らせない。作ると、合成の途中でコンパイルが始まる
_PLAIN = ["T", "D", "KEEP"]


@triton.jit
def _snake(x, a):
    """Snake（x + sin(a * x)^2 / a）。sin.approx.f32 でレジスタ退避を防ぎ、位相と補正は FP32 で保つ。"""
    z = tl.inline_asm_elementwise(
        "sin.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[a * x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return x + z * z / (a + 1.0e-9)


@triton.jit
def _emit(acc, col, off, valid, Bias, Alpha, Skip, Raw, Out, KEEP):
    """acc に bias（と Skip）を足した値を Raw に、それに Snake をかけた値を Out に書く。計算は FP32。"""
    v = acc.to(tl.float32) + tl.load(Bias + col).to(tl.float32)[None, :]
    if Skip is not None:
        v = v + tl.load(Skip + off, valid, 0.0).to(tl.float32)
    if Raw is not None:
        tl.store(Raw + off, v.to(tl.float16), valid & (KEEP != 0))
    a = tl.load(Alpha + col).to(tl.float32)[None, :]
    tl.store(Out + off, _snake(v, a).to(tl.float16), valid)


@triton.jit(do_not_specialize=_PLAIN)
def _conv(X, W, Bias, Alpha, Skip, Raw, Out, T, D, KEEP, C: tl.constexpr, TAPS: tl.constexpr,
          M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, WIDE: tl.constexpr):
    """刻み 1・間隔 D・TAPS タップの畳み込み。"""
    ACC: tl.constexpr = tl.float32 if WIDE else tl.float16
    GROUPS: tl.constexpr = C // (3 * N)
    pid = tl.program_id(0)
    row = pid // GROUPS * M + tl.arange(0, M)
    c0 = pid % GROUPS * (3 * N) + tl.arange(0, N)
    c1 = c0 + N
    c2 = c1 + N
    kk = tl.arange(0, K)
    a0 = tl.full((M, N), 0, ACC)
    a1 = tl.full((M, N), 0, ACC)
    a2 = tl.full((M, N), 0, ACC)
    for k in range(0, TAPS * C, K):
        r = row + (k // C - TAPS // 2) * D
        x = tl.load(X + r[:, None] * C + k % C + kk[None, :])
        w = W + k + kk[:, None]
        a0 = tl.dot(x, tl.load(w + c0[None, :] * (TAPS * C)), a0, out_dtype=ACC)
        a1 = tl.dot(x, tl.load(w + c1[None, :] * (TAPS * C)), a1, out_dtype=ACC)
        a2 = tl.dot(x, tl.load(w + c2[None, :] * (TAPS * C)), a2, out_dtype=ACC)
    base = row[:, None] * C
    valid = row[:, None] < T
    _emit(a0, c0, base + c0[None, :], valid, Bias, Alpha, Skip, Raw, Out, KEEP)
    _emit(a1, c1, base + c1[None, :], valid, Bias, Alpha, Skip, Raw, Out, KEEP)
    _emit(a2, c2, base + c2[None, :], valid, Bias, Alpha, Skip, Raw, Out, KEEP)


@triton.jit(do_not_specialize=_PLAIN)
def _residual(X, W1, B1, A1, W2, B2, A2, Skip, Raw, Out, T, D, KEEP, C: tl.constexpr, TAPS: tl.constexpr,
              M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, WIDE: tl.constexpr):
    """7 タップ畳み込み → Snake → 1x1 畳み込み → 残差足し算（と次の Snake）を 1 カーネルで計算する。3N == C。"""
    ACC: tl.constexpr = tl.float32 if WIDE else tl.float16
    row = tl.program_id(0) * M + tl.arange(0, M)
    c0 = tl.arange(0, N)
    c1 = c0 + N
    c2 = c1 + N
    kk = tl.arange(0, K)
    a0 = tl.full((M, N), 0, ACC)
    a1 = tl.full((M, N), 0, ACC)
    a2 = tl.full((M, N), 0, ACC)
    for k in range(0, TAPS * C, K):
        r = row + (k // C - TAPS // 2) * D
        x = tl.load(X + r[:, None] * C + k % C + kk[None, :])
        w = W1 + k + kk[:, None]
        a0 = tl.dot(x, tl.load(w + c0[None, :] * (TAPS * C)), a0, out_dtype=ACC)
        a1 = tl.dot(x, tl.load(w + c1[None, :] * (TAPS * C)), a1, out_dtype=ACC)
        a2 = tl.dot(x, tl.load(w + c2[None, :] * (TAPS * C)), a2, out_dtype=ACC)
    h0 = _snake(a0.to(tl.float32) + tl.load(B1 + c0).to(tl.float32)[None, :],
                tl.load(A1 + c0).to(tl.float32)[None, :]).to(tl.float16)
    h1 = _snake(a1.to(tl.float32) + tl.load(B1 + c1).to(tl.float32)[None, :],
                tl.load(A1 + c1).to(tl.float32)[None, :]).to(tl.float16)
    h2 = _snake(a2.to(tl.float32) + tl.load(B1 + c2).to(tl.float32)[None, :],
                tl.load(A1 + c2).to(tl.float32)[None, :]).to(tl.float16)
    base = row[:, None] * C
    valid = row[:, None] < T
    for o in tl.static_range(3):
        co = o * N + c0
        acc = tl.full((M, N), 0, ACC)
        acc = tl.dot(h0, tl.load(W2 + c0[:, None] + co[None, :] * C), acc, out_dtype=ACC)
        acc = tl.dot(h1, tl.load(W2 + c1[:, None] + co[None, :] * C), acc, out_dtype=ACC)
        acc = tl.dot(h2, tl.load(W2 + c2[:, None] + co[None, :] * C), acc, out_dtype=ACC)
        _emit(acc, co, base + co[None, :], valid, B2, A2, Skip, Raw, Out, KEEP)


@triton.jit(do_not_specialize=_PLAIN)
def _up(X, W, Bias, Alpha, Raw, Out, T, C: tl.constexpr, S: tl.constexpr,
        M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, WIDE: tl.constexpr):
    """刻み S・幅 2S の転置畳み込み（入力は 2C チャンネル）。出力 1 点は入力 2 点だけで決まるので、同じ位相の出力をまとめる。"""
    ACC: tl.constexpr = tl.float32 if WIDE else tl.float16
    GROUPS: tl.constexpr = C // (3 * N)
    I: tl.constexpr = 2 * C
    pid = tl.program_id(0)
    row = pid // (S * GROUPS) * M + tl.arange(0, M)
    phase = pid % (S * GROUPS) // GROUPS
    c0 = pid % GROUPS * (3 * N) + tl.arange(0, N)
    c1 = c0 + N
    c2 = c1 + N
    kk = tl.arange(0, K)
    a0 = tl.full((M, N), 0, ACC)
    a1 = tl.full((M, N), 0, ACC)
    a2 = tl.full((M, N), 0, ACC)
    for k in range(0, 2 * I, K):
        r = row - k // I
        x = tl.load(X + r[:, None] * I + k % I + kk[None, :])
        w = W + (k % I + kk[:, None]) * (2 * S * C) + (phase + k // I * S) * C
        a0 = tl.dot(x, tl.load(w + c0[None, :]), a0, out_dtype=ACC)
        a1 = tl.dot(x, tl.load(w + c1[None, :]), a1, out_dtype=ACC)
        a2 = tl.dot(x, tl.load(w + c2[None, :]), a2, out_dtype=ACC)
    t = row * S + phase - S // 2
    base = t[:, None] * C
    valid = (t[:, None] >= 0) & (t[:, None] < T * S)
    _emit(a0, c0, base + c0[None, :], valid, Bias, Alpha, None, Raw, Out, 1)
    _emit(a1, c1, base + c1[None, :], valid, Bias, Alpha, None, Raw, Out, 1)
    _emit(a2, c2, base + c2[None, :], valid, Bias, Alpha, None, Raw, Out, 1)


@triton.jit(do_not_specialize=_PLAIN)
def _last(X, W, Bias, Out, T, C: tl.constexpr, WIDTH: tl.constexpr, M: tl.constexpr):
    """7 タップで 1 チャンネルの音にし、tanh をかける。すべて FP32。"""
    row = tl.program_id(0) * M + tl.arange(0, M)
    cc = tl.arange(0, WIDTH)
    acc = tl.zeros((M,), tl.float32)
    for k in tl.static_range(7):
        x = tl.load(X + (row[:, None] + k - 3) * C + cc[None, :], cc[None, :] < C, 0.0)
        w = tl.load(W + k * C + cc, cc < C, 0.0)
        acc += tl.sum(x.to(tl.float32) * w.to(tl.float32)[None, :], 1)
    v = acc + tl.load(Bias).to(tl.float32)
    e = tl.exp(-2.0 * tl.abs(v))
    y = (1.0 - e) / (1.0 + e)
    tl.store(Out + row, tl.where(v < 0, -y, y), row < T)


def _buffer(frames: int, channels: int) -> torch.Tensor:
    """(frames, channels) の FP16。前後に 0 の行がある。"""
    whole = torch.empty(FRONT + frames + BACK, channels, device="cuda", dtype=torch.float16)
    whole[:FRONT] = 0
    whole[FRONT + frames:] = 0
    return whole[FRONT:FRONT + frames]


def _plain_conv(conv, channels: int, taps: int, dilation: int) -> bool:
    return (tuple(conv.weight.shape) == (channels, channels, 1, taps) and conv.run is torch.nn.functional.conv2d
            and conv.options == {"stride": (1, 1), "padding": (0, taps // 2 * dilation), "dilation": (1, dilation)})


class Decoder(codec_fp16.Decoder):
    """latent (B, T, 32) → 音 (B, 1, samples)。値が FP16 に収まらなかったときは、cuDNN の方で作り直す。"""

    def __init__(self, model, *, _base=None):
        if _base is None:
            super().__init__(model)
        else:
            self.snake = _base.snake
            self.latent = _base.latent
            self.first = _base.first
            self.blocks = _base.blocks
            self.last = _base.last
            self._fallback_dec = _base
        self.fallbacks = 0
        for _, up, units in self.blocks:
            c, stride = up.weight.shape[1], up.options["stride"][1]
            if (("up", c) not in TILES or tuple(up.weight.shape) != (2 * c, c, 1, 2 * stride)
                    or up.options != {"stride": (1, stride), "padding": (0, stride // 2), "dilation": (1, 1),
                                      "output_padding": (0, 0)}
                    or not all(conv.options["dilation"][1] <= 9 and _plain_conv(conv, c, 7, conv.options["dilation"][1])
                               and _plain_conv(out, c, 1, 1) for _, conv, _, out in units)):
                raise ValueError("unsupported DACVAE decoder block")
        last = self.last[1]
        if tuple(last.weight.shape) != (1, self.blocks[-1][1].weight.shape[1], 1, 7) or last.options["padding"] != (0, 3):
            raise ValueError("unsupported DACVAE output layer")

    @staticmethod
    def _conv(x, conv, alpha, out, skip=None, raw=None, keep=True):
        frames, c = x.shape
        taps = conv.weight.shape[-1]
        m, n, k, warps, stages = TILES[f"conv{taps}", c]
        _conv[(triton.cdiv(frames, m) * (c // (3 * n)),)](
            x, conv.weight, conv.bias, alpha, skip, raw, out, frames, conv.options["dilation"][1], int(keep),
            c, taps, m, n, k, c in WIDE, num_warps=warps, num_stages=stages)

    @staticmethod
    def _residual(x, conv, alpha1, point, alpha2, skip, raw, out, keep):
        frames, c = x.shape
        taps = conv.weight.shape[-1]
        m, n, k, warps, stages = TILES["res", c]
        _residual[(triton.cdiv(frames, m),)](
            x, conv.weight, conv.bias, alpha1, point.weight, point.bias, alpha2,
            skip, raw, out, frames, conv.options["dilation"][1], int(keep),
            c, taps, m, n, k, c in WIDE, num_warps=warps, num_stages=stages)

    @staticmethod
    def _up(x, conv, alpha, raw, out):
        frames, c, stride = x.shape[0], conv.weight.shape[1], conv.options["stride"][1]
        m, n, k, warps, stages = TILES["up", c]
        _up[(triton.cdiv(frames + 1, m) * stride * (c // (3 * n)),)](
            x, conv.weight, conv.bias, alpha, raw, out, frames, c, stride, m, n, k, c in WIDE,
            num_warps=warps, num_stages=stages)

    def _one(self, latent) -> torch.Tensor:
        x = latent.to("cuda", torch.float16).transpose(1, 2).unsqueeze(2)
        x = self.latent(x.contiguous(memory_format=torch.channels_last))
        x = self._mix(self.first(x, bias=False), self.blocks[0][0], self.first.bias)
        s = _buffer(x.shape[-1], x.shape[1])  # いつも Snake をかけたあとの値
        s.copy_(x[0, :, 0].t())
        del x
        following = [alpha for alpha, _, _ in self.blocks[1:]] + [self.last[0]]
        for (_, up, units), after in zip(self.blocks, following):
            c = up.weight.shape[1]
            shape = s.shape[0] * up.options["stride"][1], c
            # raw is only indexed in-bounds by _emit (never by 7-tap convs), so skip zero halos.
            raw = torch.empty(shape, device="cuda", dtype=torch.float16)
            out = _buffer(*shape)
            self._up(s, up, units[0][0], raw, out)
            s = out  # 前の段はここで手放す（次の確保より先に）
            y = _buffer(*shape)
            if ("res", c) in TILES:
                # 7 タップは隣ブロックの端も読むので、s へ上書きせず y と入れ替える
                for i, (_, conv, alpha, point) in enumerate(units):
                    more = i + 1 < len(units)
                    self._residual(s, conv, alpha, point, units[i + 1][0] if more else after, raw, raw, y, more)
                    s, y = y, s
            else:
                for i, (_, conv, alpha, point) in enumerate(units):
                    more = i + 1 < len(units)
                    self._conv(s, conv, alpha, y)
                    self._conv(y, point, units[i + 1][0] if more else after, s, skip=raw, raw=raw, keep=more)
            del raw, out, y
        conv = self.last[1]
        frames, c = s.shape
        audio = torch.empty(frames, device="cuda", dtype=torch.float32)
        _last[(triton.cdiv(frames, 64),)](s, conv.weight, conv.bias, audio, frames, c, triton.next_power_of_2(c), 64,
                                          num_warps=4)
        return audio

    @torch.inference_mode()
    def __call__(self, latent: torch.Tensor) -> torch.Tensor:
        audio = torch.stack([self._one(row[None]) for row in latent]).unsqueeze(1)
        # このあとすぐ CPU に写すので、ここで待っても遅くならない
        if not bool(torch.isfinite(audio).all()):
            self.fallbacks += 1
            print("[triton] non-finite FP16 output; decoding this line with cuDNN", file=sys.stderr, flush=True)
            fallback = getattr(self, "_fallback_dec", None)
            return fallback(latent) if fallback is not None else super().__call__(latent)
        return audio


def wanted() -> bool:
    """win-triton が選ばれていて使えるか。IRODORI_TRITON_CODEC=0 で、デコーダだけ今までの方に戻せる（比較用）。"""
    return os.environ.get("IRODORI_TRITON_CODEC", "1") != "0" and triton_v5.supported()


def build(model, latent_dim: int, hop: int) -> Decoder:
    """デコーダを作り、短い latent を流してカーネルを全部そろえる（最初の 1 回だけコンパイルに時間がかかる）。"""
    started = time.perf_counter()
    decoder = Decoder(model)
    shape = tuple(decoder(torch.zeros(1, 2, latent_dim)).shape)
    if shape != (1, 1, 2 * hop):
        raise ValueError(f"unexpected output {shape}")
    print(f"[torch] codec decoder (Triton): full, ready in {time.perf_counter() - started:.1f} s", file=sys.stderr, flush=True)
    return decoder


def install_distilled(runtime, variant: str) -> bool:
    """Install distilled 48kHz decoder (e.g. w768-48k) using Triton kernels when supported."""
    if not wanted():
        return False
    import codec_decoder
    try:
        started = time.perf_counter()
        dec, cfg = codec_decoder.load_distilled_decoder(variant)
        if int(cfg.get("sample_rate", 0)) != 48000:
            return False
        base = codec_fp16.DistilledDecoderFp16(dec.cuda())
        fast = Decoder(None, _base=base)
        hop = int(runtime.codec.model.hop_length)
        shape = tuple(fast(torch.zeros(1, 2, runtime.codec.latent_dim)).shape)
        if shape != (1, 1, 2 * hop):
            raise ValueError(f"unexpected distilled output {shape}")
        runtime.codec.model.quantizer.out_proj = torch.nn.Identity()
        runtime.codec.model.decoder = torch.nn.Identity()
        runtime.codec.decode_latent = fast
        runtime.codec.decoder_variant = variant
        print(f"[torch] codec decoder (Triton): {variant}, ready in {time.perf_counter() - started:.1f} s",
              file=sys.stderr, flush=True)
        return True
    except Exception as exc:  # noqa: BLE001 - fall back to codec_fp16
        print(f"[torch] Triton distilled decoder ({variant}) unavailable: {exc}", file=sys.stderr, flush=True)
        return False
