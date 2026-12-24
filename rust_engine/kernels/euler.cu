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

extern "C" __global__ void cfg_zero_scales(const unsigned short* v, long long n, int k, float* out_scales) {
    __shared__ float sh_dot[256];
    __shared__ float sh_den[256];
    int tid = threadIdx.x;
    for (int i = 0; i < k && i < 3; i++) {
        float dot = 0.0f;
        float den = 0.0f;
        const unsigned short* ck_row = v + (long long)(i + 1) * n;
        for (long long j = tid; j < n; j += blockDim.x) {
            float c0 = bf(v[j]);
            float ck = bf(ck_row[j]);
            dot = __fadd_rn(dot, __fmul_rn(c0, ck));
            den = __fadd_rn(den, __fmul_rn(ck, ck));
        }
        sh_dot[tid] = dot;
        sh_den[tid] = den;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                sh_dot[tid] = __fadd_rn(sh_dot[tid], sh_dot[tid + s]);
                sh_den[tid] = __fadd_rn(sh_den[tid], sh_den[tid + s]);
            }
            __syncthreads();
        }
        if (tid == 0) {
            float denom = sh_den[0] > 1e-8f ? sh_den[0] : 1e-8f;
            out_scales[i] = bf(to_bf(__fdiv_rn(sh_dot[0], denom)));
        }
        __syncthreads();
    }
}

// x += bf(bf(v) * dt), where v = c0 + sum_k scale_k * (c0 - bf(z_scales[k] * c_k)).
extern "C" __global__ void euler_cfg_zero(unsigned short* x, const unsigned short* v, long long n, int k,
                                          float s0, float s1, float s2, const float* z_scales, float dt) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    unsigned short c0b = v[j];
    float c0 = bf(c0b);
    unsigned short vv = c0b;
    float s[3] = {s0, s1, s2};
    for (int i = 0; i < k && i < 3; i++) {
        float ck = bf(v[(long long)(i + 1) * n + j]);
        unsigned short su = to_bf(__fmul_rn(z_scales[i], ck));
        unsigned short d = to_bf(__fsub_rn(c0, bf(su)));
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

// PDD multi-head Euler step (matches irodori_tts_v5.pdd.sample_pdd):
// accumulates in FP32 (`x_f32`) and writes the BF16 input (`x_bf16`) for the next step.
// `v_all` has shape (frames, num_heads, 32) bf16.
extern "C" __global__ void pdd_euler_step(float* x_f32, unsigned short* x_bf16, const unsigned short* v_all,
                                          long long n_elems, int num_heads, int head_idx, float dt, int first_step) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_elems) return;
    long long frame = j >> 5;
    long long dim = j & 31;
    long long v_idx = (frame * (long long)num_heads + (long long)head_idx) * 32 + dim;
    float cur = first_step ? bf(x_bf16[j]) : x_f32[j];
    float v = bf(v_all[v_idx]);
    float nx = __fadd_rn(cur, __fmul_rn(dt, v)); // torch: two kernels, no FMA
    x_f32[j] = nx;
    x_bf16[j] = to_bf(nx);
}

// Concatenate up to 5 context K or V tensors (L, 1, len_i, row_elems) along the token axis and repeat the
// result over `batch` rows: dst (L, batch, sum len_i, row_elems) bf16. A source with len 0 is skipped.
extern "C" __global__ void concat_kv_layers(unsigned short* dst,
                                            const unsigned short* s0, long long l0,
                                            const unsigned short* s1, long long l1,
                                            const unsigned short* s2, long long l2,
                                            const unsigned short* s3, long long l3,
                                            const unsigned short* s4, long long l4,
                                            int num_layers, long long batch, long long row_elems) {
    long long total_len = l0 + l1 + l2 + l3 + l4;
    long long total = (long long)num_layers * batch * total_len * row_elems;
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    long long elem = j % row_elems;
    long long rest = j / row_elems;
    long long tok = rest % total_len;
    long long layer = rest / total_len / batch;
    const unsigned short* src;
    long long len;
    if (tok < l0) { src = s0; len = l0; }
    else if ((tok -= l0) < l1) { src = s1; len = l1; }
    else if ((tok -= l1) < l2) { src = s2; len = l2; }
    else if ((tok -= l2) < l3) { src = s3; len = l3; }
    else { tok -= l3; src = s4; len = l4; }
    dst[j] = src[(layer * len + tok) * row_elems + elem];
}

// CFG-Zero* scales of v5's guided branches (rf._cfg_zero_scale): for each row i + 1 of `v` whose bit is set in
// `zero_mask`, bf16(dot(c0, ci) / max(dot(ci, ci), 1e-8)) in f32. One block of 256 threads.
extern "C" __global__ void v5_zero_scales(const unsigned short* v, long long n, int k, int zero_mask, float* out) {
    __shared__ float sh_dot[256];
    __shared__ float sh_den[256];
    int tid = threadIdx.x;
    for (int i = 0; i < k && i < 5; i++) {
        if (!((zero_mask >> i) & 1)) {
            if (tid == 0) out[i] = 1.0f;
            continue;
        }
        float dot = 0.0f;
        float den = 0.0f;
        const unsigned short* ci = v + (long long)(i + 1) * n;
        for (long long j = tid; j < n; j += blockDim.x) {
            float c0 = bf(v[j]);
            float cv = bf(ci[j]);
            dot = __fadd_rn(dot, __fmul_rn(c0, cv));
            den = __fadd_rn(den, __fmul_rn(cv, cv));
        }
        sh_dot[tid] = dot;
        sh_den[tid] = den;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                sh_dot[tid] = __fadd_rn(sh_dot[tid], sh_dot[tid + s]);
                sh_den[tid] = __fadd_rn(sh_den[tid], sh_den[tid + s]);
            }
            __syncthreads();
        }
        if (tid == 0) {
            float denom = sh_den[0] > 1e-8f ? sh_den[0] : 1e-8f;
            out[i] = bf(to_bf(__fdiv_rn(sh_dot[0], denom)));
        }
        __syncthreads();
    }
}

// v5's independent CFG + Euler step (rf.sample_euler_rf_cfg): v = c0; for each branch i,
// v += coef_i * (c0 - s_i * c_{i+1}) (s_i = CFG-Zero* scale when bit i of zero_mask is set, else no scaling);
// x += v * dt. Every op rounds to bf16 like torch's bf16 tensor ops; dt is already a bf16 value.
extern "C" __global__ void v5_cfg_euler(unsigned short* x, const unsigned short* v, long long n, int k,
                                        float k0, float k1, float k2, float k3, float k4, int zero_mask,
                                        const float* z_scales, float dt) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    unsigned short c0b = v[j];
    float c0 = bf(c0b);
    unsigned short vv = c0b;
    float coef[5] = {k0, k1, k2, k3, k4};
    for (int i = 0; i < k && i < 5; i++) {
        float ci = bf(v[(long long)(i + 1) * n + j]);
        unsigned short d;
        if ((zero_mask >> i) & 1) {
            unsigned short su = to_bf(__fmul_rn(z_scales[i], ci));
            d = to_bf(__fsub_rn(c0, bf(su)));
        } else {
            d = to_bf(__fsub_rn(c0, ci));
        }
        unsigned short m = to_bf(__fmul_rn(coef[i], bf(d)));
        vv = to_bf(__fadd_rn(bf(vv), bf(m)));
    }
    unsigned short step = to_bf(__fmul_rn(bf(vv), dt));
    x[j] = to_bf(__fadd_rn(bf(x[j]), bf(step)));
}

// ---- DiT plans whose floating-point side is FP16 (dit_mode "*_fp16") ----
// Python gives such a plan x, the adaLN rows and the context K/V as FP16 and takes the velocities back as FP32, so
// guidance and the Euler steps run in FP32 here: every op rounds once, no FMA (torch runs them as separate kernels).
__device__ __forceinline__ float hf(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short to_hf(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

// dst = src in the other 16-bit type: bf16 -> f16 (to_f16) or f16 -> bf16. May work in place.
extern "C" __global__ void cast16(const unsigned short* src, unsigned short* dst, long long n, int to_f16) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    dst[j] = to_f16 ? to_hf(bf(src[j])) : to_bf(hf(src[j]));
}

// v5_zero_scales on FP16 velocities; the scale stays f32.
extern "C" __global__ void v5_zero_scales_f16(const unsigned short* v, long long n, int k, int zero_mask, float* out) {
    __shared__ float sh_dot[256];
    __shared__ float sh_den[256];
    int tid = threadIdx.x;
    for (int i = 0; i < k && i < 5; i++) {
        if (!((zero_mask >> i) & 1)) {
            if (tid == 0) out[i] = 1.0f;
            continue;
        }
        float dot = 0.0f;
        float den = 0.0f;
        const unsigned short* ci = v + (long long)(i + 1) * n;
        for (long long j = tid; j < n; j += blockDim.x) {
            float c0 = hf(v[j]);
            float cv = hf(ci[j]);
            dot = __fadd_rn(dot, __fmul_rn(c0, cv));
            den = __fadd_rn(den, __fmul_rn(cv, cv));
        }
        sh_dot[tid] = dot;
        sh_den[tid] = den;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                sh_dot[tid] = __fadd_rn(sh_dot[tid], sh_dot[tid + s]);
                sh_den[tid] = __fadd_rn(sh_den[tid], sh_den[tid + s]);
            }
            __syncthreads();
        }
        if (tid == 0) out[i] = __fdiv_rn(sh_dot[0], sh_den[0] > 1e-8f ? sh_den[0] : 1e-8f);
        __syncthreads();
    }
}

// v5_cfg_euler in FP32 on FP16 velocities. x is the FP32 state; x16 gets the next FP16 input of the plan, rounded to
// bf16 first when via_bf16 (the RF sampler hands the model x in the model's dtype, MeanFlow hands it over as it is).
extern "C" __global__ void v5_cfg_euler_f32(float* x, unsigned short* x16, const unsigned short* v, long long n, int k,
                                            float k0, float k1, float k2, float k3, float k4, int zero_mask,
                                            const float* z_scales, float dt, int via_bf16) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float c0 = hf(v[j]);
    float vv = c0;
    float coef[5] = {k0, k1, k2, k3, k4};
    for (int i = 0; i < k && i < 5; i++) {
        float ci = hf(v[(long long)(i + 1) * n + j]);
        if ((zero_mask >> i) & 1) ci = __fmul_rn(z_scales[i], ci);
        vv = __fadd_rn(vv, __fmul_rn(coef[i], __fsub_rn(c0, ci)));
    }
    float nx = __fadd_rn(x[j], __fmul_rn(vv, dt));
    x[j] = nx;
    x16[j] = to_hf(via_bf16 ? bf(to_bf(nx)) : nx);
}

// pdd_euler_step on FP16 velocities: x16 gets the next FP16 input of the plan (the bf16 state, as Python casts it).
extern "C" __global__ void pdd_euler_step_f16(float* x_f32, unsigned short* x_bf16, unsigned short* x16,
                                              const unsigned short* v_all, long long n_elems, int num_heads,
                                              int head_idx, float dt, int first_step) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_elems) return;
    long long v_idx = ((j >> 5) * (long long)num_heads + (long long)head_idx) * 32 + (j & 31);
    float cur = first_step ? bf(x_bf16[j]) : x_f32[j];
    float nx = __fadd_rn(cur, __fmul_rn(dt, hf(v_all[v_idx])));
    x_f32[j] = nx;
    x_bf16[j] = to_bf(nx);
    x16[j] = to_hf(bf(x_bf16[j]));
}
