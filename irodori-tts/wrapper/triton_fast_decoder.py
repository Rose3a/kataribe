"""24kHz のデコーダ（fast_decoder.FastDecoder）を Triton で流す（win-triton のとき。TensorRT の plan は要らない）。

計算も精度（FP32、TF32 は使わない）も FastDecoder と同じで、違うのはまとめ方だけ:

- PyTorch では短い行でも長い行でも、細かい命令を数百回送る時間で決まる。層ごとに 4〜5 個のカーネルへまとめる
- 残差を足すカーネルが、足した x と、次の層が使う RMSNorm(x) を同時に書く
- アテンションは前後 window コマだけを計算する。全体のマスクが要らないので、長い行も窓に分けない
- 逆 STFT は FFT だけ PyTorch に任せ、窓かけ・重ね合わせ・音量の丸めを 1 カーネルにする

カーネルは最初の 1 回だけコンパイルし、triton_v5 と同じ .cache/triton に残る。
"""
from __future__ import annotations

import sys
import time

import torch

import triton_v5
from fast_decoder import HOP, LIMIT_KNEE

triton, tl = triton_v5._import_triton()

EPS = tl.constexpr(1e-5)  # vendor.lfm_decoder.RMSNorm
FFT_ROWS = 64  # FFT の本数をこの倍数にそろえる（cuFFT は本数ごとに準備が要り、行の長さが変わるたびに待つため）
_PLAIN = ["T"]  # 長さの値で別のカーネルを作らせない


@triton.jit
def _finish(h, x, off, valid, Post, Next, X, Normed, C: tl.constexpr):
    """x + RMSNorm(h) を X に、それの RMSNorm を Normed に書く。h と x は (M, C) の行全体。"""
    cc = tl.arange(0, C)
    h = h * tl.rsqrt(tl.sum(h * h, 1) / C + EPS)[:, None] * tl.load(Post + cc)[None, :]
    x = x + h
    tl.store(X + off, x, valid)
    n = x * tl.rsqrt(tl.sum(x * x, 1) / C + EPS)[:, None] * tl.load(Next + cc)[None, :]
    tl.store(Normed + off, n, valid)


@triton.jit(do_not_specialize=_PLAIN)
def _start(Z, W, Bias, Next, X, Normed, T, UP: tl.constexpr, D: tl.constexpr, C: tl.constexpr, M: tl.constexpr):
    """latent を C チャンネルにして、UP 回ずつ繰り返す。"""
    row = tl.program_id(0) * M + tl.arange(0, M)
    cc = tl.arange(0, C)
    dd = tl.arange(0, D)
    valid = row[:, None] < T
    z = tl.load(Z + row[:, None] * D + dd[None, :], valid, 0.0)
    x = tl.dot(z, tl.load(W + dd[:, None] * C + cc[None, :]), input_precision="ieee") + tl.load(Bias + cc)[None, :]
    n = x * tl.rsqrt(tl.sum(x * x, 1) / C + EPS)[:, None] * tl.load(Next + cc)[None, :]
    for i in tl.static_range(UP):
        off = (row[:, None] * UP + i) * C + cc[None, :]
        tl.store(X + off, x, valid)
        tl.store(Normed + off, n, valid)


@triton.jit(do_not_specialize=_PLAIN)
def _wide(A, W, Out, T, KIND: tl.constexpr, C: tl.constexpr, OUT: tl.constexpr,
          M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    """正規化済みの行に掛ける行列。KIND 0: そのまま OUT 列、1: silu(1 組目) * 2 組目、2: 1 組目 * 3 組目 と 2 組目。

    KIND 2 は Out の前半 OUT 列に積、後ろ OUT 列に 2 組目を書く。"""
    GROUPS: tl.constexpr = OUT // N
    SETS: tl.constexpr = KIND + 1
    pid = tl.program_id(0)
    row = pid // GROUPS * M + tl.arange(0, M)
    cc = pid % GROUPS * N + tl.arange(0, N)
    kk = tl.arange(0, K)
    valid = row[:, None] < T
    a0 = tl.zeros((M, N), tl.float32)
    a1 = tl.zeros((M, N), tl.float32)
    a2 = tl.zeros((M, N), tl.float32)
    for k in range(0, C, K):
        x = tl.load(A + row[:, None] * C + k + kk[None, :], valid, 0.0)
        w = W + (k + kk[:, None]) * (SETS * OUT) + cc[None, :]
        a0 += tl.dot(x, tl.load(w), input_precision="ieee")
        if KIND >= 1:
            a1 += tl.dot(x, tl.load(w + OUT), input_precision="ieee")
        if KIND == 2:
            a2 += tl.dot(x, tl.load(w + 2 * OUT), input_precision="ieee")
    if KIND == 0:
        tl.store(Out + row[:, None] * OUT + cc[None, :], a0, valid)
    elif KIND == 1:
        tl.store(Out + row[:, None] * OUT + cc[None, :], a0 / (1.0 + tl.exp(-a0)) * a1, valid)
    else:
        off = row[:, None] * (2 * OUT) + cc[None, :]
        tl.store(Out + off, a0 * a2, valid)
        tl.store(Out + off + OUT, a1, valid)


@triton.jit(do_not_specialize=_PLAIN)
def _down(A, W, Post, Next, X, Normed, T, IN: tl.constexpr, C: tl.constexpr, M: tl.constexpr, K: tl.constexpr):
    """IN 列を C 列に戻し、正規化して残差に足す。"""
    row = tl.program_id(0) * M + tl.arange(0, M)
    cc = tl.arange(0, C)
    kk = tl.arange(0, K)
    valid = row[:, None] < T
    acc = tl.zeros((M, C), tl.float32)
    for k in range(0, IN, K):
        a = tl.load(A + row[:, None] * IN + k + kk[None, :], valid, 0.0)
        acc += tl.dot(a, tl.load(W + (k + kk[:, None]) * C + cc[None, :]), input_precision="ieee")
    off = row[:, None] * C + cc[None, :]
    _finish(acc, tl.load(X + off, valid, 0.0), off, valid, Post, Next, X, Normed, C)


@triton.jit(do_not_specialize=_PLAIN)
def _conv_down(A, Taps, W, Post, Next, X, Normed, T, TAPS: tl.constexpr, C: tl.constexpr,
               M: tl.constexpr, K: tl.constexpr):
    """チャンネルごとの畳み込みにゲートを掛け、C 列に混ぜて、正規化して残差に足す。A は _wide の KIND 2 の出力。"""
    row = tl.program_id(0) * M + tl.arange(0, M)
    cc = tl.arange(0, C)
    kk = tl.arange(0, K)
    valid = row[:, None] < T
    acc = tl.zeros((M, C), tl.float32)
    for k in range(0, C, K):
        y = tl.zeros((M, K), tl.float32)
        for j in tl.static_range(TAPS):
            r = row[:, None] + j - TAPS // 2
            y += tl.load(A + r * (2 * C) + k + kk[None, :], (r >= 0) & (r < T), 0.0) * tl.load(Taps + j * C + k + kk)[None, :]
        y = y * tl.load(A + row[:, None] * (2 * C) + C + k + kk[None, :], valid, 0.0)
        acc += tl.dot(y, tl.load(W + (k + kk[:, None]) * C + cc[None, :]), input_precision="ieee")
    off = row[:, None] * C + cc[None, :]
    _finish(acc, tl.load(X + off, valid, 0.0), off, valid, Post, Next, X, Normed, C)


@triton.jit(do_not_specialize=_PLAIN)
def _attention(P, QNorm, KNorm, Cos, Sin, Out, T, WINDOW: tl.constexpr, HEADS: tl.constexpr, KV: tl.constexpr,
               H: tl.constexpr, WIDTH: tl.constexpr, M: tl.constexpr, L: tl.constexpr):
    """前後 WINDOW コマのアテンション。P の列は q（HEADS*H）・k（KV*H）・v（KV*H）・g（HEADS）の順。

    Load each half of Q/K once, compute RMSNorm once, rotate (lo, hi) with half-width Cos/Sin,
    and sum the two half-width dot products (halving global loads and RMSNorm reductions)."""
    pid = tl.program_id(0)
    head = pid % HEADS
    kv = head // (HEADS // KV)
    first = pid // HEADS * M
    row = first + tl.arange(0, M)
    col = first - WINDOW + tl.arange(0, L)
    HALF: tl.constexpr = H // 2
    hh_lo = tl.arange(0, HALF)
    hh_hi = hh_lo + HALF
    row_ok = row[:, None] < T
    col_ok = (col[:, None] >= 0) & (col[:, None] < T)
    q_at = P + row[:, None] * WIDTH + head * H
    k_at = P + col[:, None] * WIDTH + (HEADS + kv) * H

    q_lo = tl.load(q_at + hh_lo[None, :], row_ok, 0.0)
    q_hi = tl.load(q_at + hh_hi[None, :], row_ok, 0.0)
    rstd_q = tl.rsqrt((tl.sum(q_lo * q_lo, 1) + tl.sum(q_hi * q_hi, 1)) / H + EPS)[:, None]
    q_lo = q_lo * rstd_q * tl.load(QNorm + hh_lo)[None, :]
    q_hi = q_hi * rstd_q * tl.load(QNorm + hh_hi)[None, :]

    k_lo = tl.load(k_at + hh_lo[None, :], col_ok, 0.0)
    k_hi = tl.load(k_at + hh_hi[None, :], col_ok, 0.0)
    rstd_k = tl.rsqrt((tl.sum(k_lo * k_lo, 1) + tl.sum(k_hi * k_hi, 1)) / H + EPS)[:, None]
    k_lo = k_lo * rstd_k * tl.load(KNorm + hh_lo)[None, :]
    k_hi = k_hi * rstd_k * tl.load(KNorm + hh_hi)[None, :]

    at_q = row[:, None] * H + hh_lo[None, :]
    at_k = col[:, None] * H + hh_lo[None, :]
    cos_q = tl.load(Cos + at_q, row_ok, 0.0)
    sin_q = tl.load(Sin + at_q, row_ok, 0.0)
    cos_k = tl.load(Cos + at_k, col_ok, 0.0)
    sin_k = tl.load(Sin + at_k, col_ok, 0.0)

    qr_lo = q_lo * cos_q - q_hi * sin_q
    qr_hi = q_hi * cos_q + q_lo * sin_q
    kr_lo = k_lo * cos_k - k_hi * sin_k
    kr_hi = k_hi * cos_k + k_lo * sin_k

    score = (
        tl.dot(qr_lo, tl.trans(kr_lo), input_precision="ieee")
        + tl.dot(qr_hi, tl.trans(kr_hi), input_precision="ieee")
    ) * (H ** -0.5)
    far = tl.abs(row[:, None] - col[None, :]) > WINDOW
    score = tl.where(far | (col[None, :] < 0) | (col[None, :] >= T), -1.0e30, score)
    score = tl.exp(score - tl.max(score, 1)[:, None])
    score = score / tl.sum(score, 1)[:, None]
    v_at = P + col[:, None] * WIDTH + (HEADS + KV + kv) * H
    v_lo = tl.load(v_at + hh_lo[None, :], col_ok, 0.0)
    v_hi = tl.load(v_at + hh_hi[None, :], col_ok, 0.0)
    gate_s = 1.0 / (1.0 + tl.exp(-tl.load(P + row * WIDTH + (HEADS + 2 * KV) * H + head, row < T, 0.0)))[:, None]
    out_lo = tl.dot(score, v_lo, input_precision="ieee") * gate_s
    out_hi = tl.dot(score, v_hi, input_precision="ieee") * gate_s
    o_at = Out + row[:, None] * (HEADS * H) + head * H
    tl.store(o_at + hh_lo[None, :], out_lo, row_ok)
    tl.store(o_at + hh_hi[None, :], out_hi, row_ok)


@triton.jit(do_not_specialize=_PLAIN)
def _spectrum(A, W, Bias, Out, T, TOP: tl.constexpr, C: tl.constexpr, BINS: tl.constexpr, PAD: tl.constexpr,
              FULL: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    """音量と位相の行列を掛け、複素数のスペクトルにする。最後の 1 本は実部の半分だけ（FastDecoder.synthesize と同じ）。"""
    GROUPS: tl.constexpr = PAD // N
    pid = tl.program_id(0)
    row = pid // GROUPS * M + tl.arange(0, M)
    cc = pid % GROUPS * N + tl.arange(0, N)
    kk = tl.arange(0, K)
    valid = row[:, None] < T
    mag = tl.zeros((M, N), tl.float32)
    phase = tl.zeros((M, N), tl.float32)
    for k in range(0, C, K):
        x = tl.load(A + row[:, None] * C + k + kk[None, :], valid, 0.0)
        w = W + (k + kk[:, None]) * (2 * PAD) + cc[None, :]
        mag += tl.dot(x, tl.load(w), input_precision="ieee")
        phase += tl.dot(x, tl.load(w + PAD), input_precision="ieee")
    size = tl.exp(tl.minimum(mag + tl.load(Bias + cc)[None, :], TOP))
    phase = phase + tl.load(Bias + PAD + cc)[None, :]
    last = cc[None, :] == BINS - 1
    keep = valid & (cc[None, :] < BINS)
    off = (row[:, None] * FULL + cc[None, :]) * 2
    tl.store(Out + off, size * tl.cos(phase) * tl.where(last, 0.5, 1.0), keep)
    tl.store(Out + off + 1, tl.where(last, 0.0, size * tl.sin(phase)), keep)


@triton.jit(do_not_specialize=_PLAIN)
def _overlap(F, Window, Out, T, SCALE: tl.constexpr, GAIN: tl.constexpr, KNEE: tl.constexpr, HOP_: tl.constexpr,
             PARTS: tl.constexpr, M: tl.constexpr):
    """窓を掛けて重ね、窓の 2 乗の和で割り、KNEE から上をなめらかに 1.0 までに収める。"""
    WIDTH: tl.constexpr = PARTS * HOP_
    at = tl.program_id(0) * M + tl.arange(0, M)
    pos = at + (WIDTH - HOP_) // 2
    total = tl.zeros((M,), tl.float32)
    weight = tl.zeros((M,), tl.float32)
    for i in tl.static_range(PARTS):
        frame = pos // HOP_ - i
        inside = pos % HOP_ + i * HOP_
        ok = (frame >= 0) & (frame < T) & (at < T * HOP_)
        w = tl.load(Window + inside, ok, 0.0)
        total += tl.load(F + frame * WIDTH + inside, ok, 0.0) * w
        weight += w * w
    y = total * SCALE / tl.where(weight > 0, weight, 1.0) * GAIN
    size = tl.abs(y)
    e = tl.exp(-2.0 * tl.maximum(size - KNEE, 0.0) / (1.0 - KNEE))
    bent = KNEE + (1.0 - KNEE) * (1.0 - e) / (1.0 + e)
    tl.store(Out + at, tl.where(size > KNEE, tl.where(y < 0, -bent, bent), y), at < T * HOP_)


# (M, N, K, warps, stages) か (M, K, warps, stages)。RTX 3060 で測って決めた
TILES = {"wide": (32, 64, 16, 4, 1), "gate": (64, 64, 16, 4, 1), "split": (32, 32, 16, 4, 1), "down": (16, 16, 4, 1),
         "conv": (32, 16, 4, 1), "spectrum": (32, 64, 16, 4, 1)}


def _pad(x: torch.Tensor, width: int) -> torch.Tensor:
    return torch.nn.functional.pad(x, (0, width - x.shape[-1]))


class Decoder:
    """latent (B, T, 32) → 音 (B, 1, T * 1920)、48kHz・FP32。"""

    def __init__(self, decoder):
        m = decoder.lfm
        dim, first = m.in_proj.out_features, m.layers[0]
        attention = [layer.self_attn for layer in m.layers if layer.is_attention]
        self.dim, self.upsample = dim, m.upsample
        self.ffn = first.feed_forward.w1.out_features
        self.parts = m.n_fft // m.hop_length
        self.hop, self.n_fft = decoder.hop, decoder.n_fft
        self.bins = m.n_fft // 2 + 1
        self.head_pad = triton.cdiv(self.bins, 64) * 64
        self.scale, self.gain, self.top = float(decoder.ratio), m.output_gain, m.max_log_magnitude
        if (dim & (dim - 1) or dim % 64 or self.ffn % 64 or m.n_fft % m.hop_length or decoder.hop * m.upsample != HOP
                or m.in_proj.in_features != 32):
            raise ValueError("unsupported fast decoder shape")
        put = lambda x: x.detach().to("cuda", torch.float32).contiguous()  # noqa: E731
        self.first = put(m.in_proj.weight.t()), put(m.in_proj.bias)
        norms = [n for layer in m.layers for n in (layer.operator_norm, layer.ffn_norm)] + [m.norm]
        if any(n.eps != EPS.value for n in m.modules() if hasattr(n, "eps")):
            raise ValueError("unsupported RMSNorm")
        self.norms = [put(n.weight) for n in norms]
        self.layers = []
        for layer in m.layers:
            if layer.is_attention:
                a = layer.self_attn
                gate = _pad(a.g_proj.weight.t(), 64)
                proj = torch.cat((torch.cat((a.q_proj.weight, a.k_proj.weight, a.v_proj.weight)).t(), gate), dim=1)
                op = put(proj), put(a.o_proj.weight.t()), put(a.q_norm.weight), put(a.k_norm.weight)
            else:
                c = layer.conv
                op = put(c.in_proj.weight.t()), put(c.out_proj.weight.t()), put(c.conv.weight[:, 0].t())
            f = layer.feed_forward
            self.layers.append((layer.is_attention, op, put(layer.post_operator_norm.weight),
                                put(torch.cat((f.w1.weight, f.w3.weight)).t()), put(f.w2.weight.t()),
                                put(layer.post_ffn_norm.weight)))
        self.window_frames = m.window
        if attention:
            a = attention[0]
            self.heads, self.kv, self.head_dim = a.num_heads, a.num_kv_heads, a.head_dim
            self.width = (self.heads + 2 * self.kv) * self.head_dim + 64
            if self.heads * self.head_dim != dim or self.width % 64 or self.heads > 64 or 64 + 2 * m.window > 128:
                raise ValueError("unsupported fast decoder attention")
        mag, phase = m.head.weight.t().split(self.bins, dim=1)
        self.head = put(torch.cat((_pad(mag, self.head_pad), _pad(phase, self.head_pad)), dim=1))
        self.head_bias = put(torch.cat([_pad(x, self.head_pad) for x in m.head.bias.split(self.bins)]))
        self.hann = put(decoder.window)
        self.inv_freq = put(m.inv_freq)
        self.cos = self.sin = None

    def _tables(self, frames: int) -> None:
        if self.cos is None or self.cos.shape[0] < frames:
            size = max(2048, triton.next_power_of_2(frames))
            freqs = torch.arange(size, device="cuda")[:, None].float() * self.inv_freq
            emb = torch.cat((freqs, freqs), dim=-1)
            self.cos, self.sin = emb.cos(), emb.sin()

    def _wide(self, name, kind, a, w, out, frames, columns):
        m, n, k, warps, stages = TILES[name]
        _wide[(triton.cdiv(frames, m) * (columns // n),)](a, w, out, frames, kind, self.dim, columns, m, n, k,
                                                         num_warps=warps, num_stages=stages)

    def _down(self, a, w, post, after, x, n, frames, columns):
        m, k, warps, stages = TILES["down"]
        _down[(triton.cdiv(frames, m),)](a, w, post, after, x, n, frames, columns, self.dim, m, k, num_warps=warps, num_stages=stages)

    def _one(self, latent: torch.Tensor) -> torch.Tensor:
        z = latent.to("cuda", torch.float32).contiguous()
        frames, dim = z.shape[0] * self.upsample, self.dim
        self._tables(frames)
        empty = lambda *shape: torch.empty(shape, device="cuda", dtype=torch.float32)  # noqa: E731
        x, n = empty(frames, dim), empty(frames, dim)
        inner, hidden = empty(frames, max(2 * dim, self.width)), empty(frames, self.ffn)
        mixed = empty(frames, dim)
        _start[(triton.cdiv(z.shape[0], 32),)](z, *self.first, self.norms[0], x, n, z.shape[0], self.upsample, 32, dim, 32,
                                               num_warps=4)
        for i, (is_attention, op, post, up, down, post_ffn) in enumerate(self.layers):
            ffn_norm, after = self.norms[2 * i + 1], self.norms[2 * i + 2]
            if is_attention:
                proj, out, q_norm, k_norm = op
                self._wide("wide", 0, n, proj, inner, frames, self.width)
                _attention[(triton.cdiv(frames, 64) * self.heads,)](
                    inner, q_norm, k_norm, self.cos, self.sin, mixed, frames, self.window_frames, self.heads, self.kv,
                    self.head_dim, self.width, 64, 128, num_warps=8)
                self._down(mixed, out, post, ffn_norm, x, n, frames, dim)
            else:
                split, out, taps = op
                self._wide("split", 2, n, split, inner, frames, dim)
                m, k, warps, stages = TILES["conv"]
                _conv_down[(triton.cdiv(frames, m),)](inner, taps, out, post, ffn_norm, x, n, frames,
                                                      taps.shape[0], dim, m, k, num_warps=warps, num_stages=stages)
            self._wide("gate", 1, n, up, hidden, frames, self.ffn)
            self._down(hidden, down, post_ffn, after, x, n, frames, self.ffn)
        return self._istft(n, frames)

    def _istft(self, n: torch.Tensor, frames: int) -> torch.Tensor:
        m, cols, k, warps, stages = TILES["spectrum"]
        full = self.n_fft // 2 + 1
        spec = torch.zeros(triton.cdiv(frames, FFT_ROWS) * FFT_ROWS, full, 2, device="cuda", dtype=torch.float32)
        _spectrum[(triton.cdiv(frames, m) * (self.head_pad // cols),)](
            n, self.head, self.head_bias, spec, frames, self.top, self.dim, self.bins, self.head_pad, full, m, cols, k,
            num_warps=warps, num_stages=stages)
        wave = torch.fft.irfft(torch.view_as_complex(spec), self.n_fft, dim=1)
        audio = torch.empty(frames * self.hop, device="cuda", dtype=torch.float32)
        _overlap[(triton.cdiv(audio.numel(), 1024),)](wave, self.hann, audio, frames, self.scale, self.gain, LIMIT_KNEE,
                                                      self.hop, self.parts, 1024, num_warps=4)
        return audio

    @torch.inference_mode()
    def __call__(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.stack([self._one(row) for row in latent]).unsqueeze(1)


def install(runtime) -> bool:
    """win-triton なら ``codec.decode_latent`` をこのデコーダにする。使えなければ何もせず False（PyTorch の方で動かす）。"""
    import fast_decoder
    import triton_codec

    codec = runtime.codec
    if str(codec.device).split(":")[0] != "cuda" or not triton_codec.wanted():
        return False
    fast_decoder._check_codec(codec)
    started = time.perf_counter()
    try:
        decoder = Decoder(fast_decoder.load())
        audio = decoder(torch.zeros(1, 2, 32))  # カーネルを全部そろえる（最初の 1 回だけコンパイルに時間がかかる）
        if tuple(audio.shape) != (1, 1, 2 * HOP) or not bool(torch.isfinite(audio).all()):
            raise ValueError(f"unexpected output {tuple(audio.shape)}")
    except Exception as exc:  # noqa: BLE001 - PyTorch の方で動かす
        print(f"[torch] Triton codec decoder unavailable, using PyTorch: {exc}", file=sys.stderr, flush=True)
        return False
    codec.model.quantizer.out_proj = torch.nn.Identity()
    codec.model.decoder = torch.nn.Identity()  # 元の重みは手放す
    codec.decode_latent = decoder
    codec.decoder_variant = fast_decoder.VARIANT
    print(f"[torch] codec decoder (Triton): {fast_decoder.VARIANT}, ready in {time.perf_counter() - started:.1f} s",
          file=sys.stderr, flush=True)
    return True
