// The RF Euler step with independent CFG on the GPU, rounding exactly like the host loop in engine::sample
// (and torch's bf16 tensor ops): every intermediate is an f32 result rounded to bf16 (round to nearest even),
// no fused multiply-add. Also `scale_bf16` (the speaker / caption strength). Compiled by src/bin/gen_ptx.rs.

__device__ __forceinline__ float bf(unsigned short b) { return __uint_as_float(((unsigned int)b) << 16); }

__device__ __forceinline__ unsigned short to_bf(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x0040u); // NaN stays NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

// x += bf(bf(v) * dt), where v = c0 + sum_k scale_k * (c0 - c_k) when k > 0. v holds the cond row then the k
// unconditional rows, each n elements.
extern "C" __global__ void euler_cfg(unsigned short* x, const unsigned short* v, long long n, int k,
                                     float s0, float s1, float s2, float dt) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    unsigned short c0b = v[j];
    float c0 = bf(c0b);
    unsigned short vv = c0b;
    float s[3] = {s0, s1, s2};
    for (int i = 0; i < k && i < 3; i++) {
        float ck = bf(v[(long long)(i + 1) * n + j]);
        unsigned short d = to_bf(__fsub_rn(c0, ck));
        unsigned short m = to_bf(__fmul_rn(s[i], bf(d)));
        vv = to_bf(__fadd_rn(bf(vv), bf(m)));
    }
    unsigned short step = to_bf(__fmul_rn(bf(vv), dt));
    x[j] = to_bf(__fadd_rn(bf(x[j]), bf(step)));
}

extern "C" __global__ void scale_bf16(const unsigned short* src, unsigned short* dst, long long n, float s) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    dst[j] = to_bf(__fmul_rn(bf(src[j]), s));
}
