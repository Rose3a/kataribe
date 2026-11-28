// torch.randn on CUDA (normal_ with a seeded torch.Generator), reproduced bit for bit:
// ATen/native/cuda/DistributionTemplates.h (distribution_elementwise_grid_stride_kernel, unroll 4)
// + cuRAND Philox4_32_10 (curand_init(seed, subsequence = thread index, offset)) + curand_normal4.
// Compiled to PTX at development time (src/bin/gen_ptx.rs) and embedded; no NVRTC at run time.

struct u4 { unsigned int x, y, z, w; };
struct u2 { unsigned int x, y; };

__device__ __forceinline__ u4 philox_round(u4 c, u2 k) {
    unsigned int lo0 = 0xD2511F53u * c.x;
    unsigned int hi0 = __umulhi(0xD2511F53u, c.x);
    unsigned int lo1 = 0xCD9E8D57u * c.z;
    unsigned int hi1 = __umulhi(0xCD9E8D57u, c.z);
    u4 r;
    r.x = hi1 ^ c.y ^ k.x;
    r.y = lo1;
    r.z = hi0 ^ c.w ^ k.y;
    r.w = lo0;
    return r;
}

__device__ __forceinline__ u2 bump(u2 k) {
    k.x += 0x9E3779B9u;
    k.y += 0xBB67AE85u;
    return k;
}

__device__ __forceinline__ u4 philox10(u4 c, u2 k) {
    c = philox_round(c, k); k = bump(k);
    c = philox_round(c, k); k = bump(k);
    c = philox_round(c, k); k = bump(k);
    c = philox_round(c, k); k = bump(k);
    c = philox_round(c, k); k = bump(k);
    c = philox_round(c, k); k = bump(k);
    c = philox_round(c, k); k = bump(k);
    c = philox_round(c, k); k = bump(k);
    c = philox_round(c, k); k = bump(k);
    return philox_round(c, k);
}

__device__ __forceinline__ void incr(u4& c) {
    if (++c.x) return;
    if (++c.y) return;
    if (++c.z) return;
    ++c.w;
}

__device__ __forceinline__ void incr_n(u4& c, unsigned long long n) {
    unsigned int nlo = (unsigned int)n;
    unsigned int nhi = (unsigned int)(n >> 32);
    c.x += nlo;
    if (c.x < nlo) nhi++;
    c.y += nhi;
    if (nhi <= c.y) return;
    if (++c.z) return;
    ++c.w;
}

#define CURAND_2POW32_INV (2.3283064e-10f)
#define CURAND_2POW32_INV_2PI (2.3283064e-10f * 6.2831855f)

template <bool FAST>
__device__ __forceinline__ void box_muller(unsigned int x, unsigned int y, float& a, float& b) {
    float u = x * CURAND_2POW32_INV + (CURAND_2POW32_INV / 2.0f);
    float v = y * CURAND_2POW32_INV_2PI + (CURAND_2POW32_INV_2PI / 2.0f);
    float s = sqrtf(-2.0f * logf(u));
    if (FAST) {
        __sincosf(v, &a, &b);
    } else {
        sincosf(v, &a, &b);
    }
    a *= s;
    b *= s;
}

template <bool FAST>
__device__ void randn_body(float* out, long long numel, unsigned long long seed, unsigned long long offset) {
    long long idx = ((long long)blockIdx.x) * blockDim.x + threadIdx.x;
    // curand_init(seed, idx, offset): key = seed, counter.zw = subsequence, then skip `offset`
    u4 c; c.x = 0; c.y = 0; c.z = 0; c.w = 0;
    u2 k; k.x = (unsigned int)seed; k.y = (unsigned int)(seed >> 32);
    unsigned int slo = (unsigned int)idx, shi = (unsigned int)((unsigned long long)idx >> 32);
    c.z += slo;
    if (c.z < slo) shi++;
    c.w += shi;
    incr_n(c, offset / 4);  // torch keeps offsets at multiples of 4, so the state index stays 0
    long long stride = (long long)blockDim.x * gridDim.x;
    long long rounded = ((numel - 1) / (stride * 4) + 1) * stride * 4;
    for (long long li0 = idx; li0 < rounded; li0 += stride * 4) {
        u4 r = philox10(c, k);
        incr(c);
        float v[4];
        box_muller<FAST>(r.x, r.y, v[0], v[1]);
        box_muller<FAST>(r.z, r.w, v[2], v[3]);
        #pragma unroll
        for (int ii = 0; ii < 4; ii++) {
            long long li = li0 + stride * ii;
            if (li < numel) out[li] = v[ii] * 1.0f + 0.0f;  // transformation::normal(val, mean=0, std=1)
        }
        __syncthreads();
    }
}

extern "C" __global__ void randn_fast(float* out, long long numel, unsigned long long seed, unsigned long long offset) {
    randn_body<true>(out, numel, seed, offset);
}

extern "C" __global__ void randn_accurate(float* out, long long numel, unsigned long long seed, unsigned long long offset) {
    randn_body<false>(out, numel, seed, offset);
}
