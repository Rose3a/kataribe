//! torch.randn(..., device="cuda", generator=torch.Generator("cuda").manual_seed(seed)).
//! CUDA: the kernel (kernels/randn.cu) runs on the GPU because cuRAND's Box-Muller uses the GPU's own
//! math; the grid size follows torch (it depends on the SM count, so it is read from the device). Bit for bit.
//! Host (CPU / DirectML backends): the same Philox4x32-10 stream, grid-stride layout and logf (ported from
//! the PTX of logf), with the one GPU-only piece -- the `__sincosf` hardware approximation -- replaced by
//! an exact sin of the same argument. A few elements differ in the last bits of f32 (see `randn-check`).
use crate::gpu::Gpu;
use anyhow::Result;
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const PTX: &str = include_str!("../kernels/randn.ptx");
const BLOCK: u32 = 256;
/// torch's grid cap is SMs * (threads per SM / 256); 168 on an RTX 3060. Only lengths above
/// 168 * 256 elements (1344 frames, far beyond the 750-frame limit) would depend on it.
const HOST_MAX_GRID: u32 = 168;

pub enum TorchRandn {
    Cuda { fast: CudaFunction, accurate: CudaFunction, max_grid: u32 },
    Host,
}

impl TorchRandn {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        if gpu.is_host() {
            return Ok(TorchRandn::Host);
        }
        let c = gpu.cuda();
        let module = c.ctx.load_module(Ptx::from_src(PTX))?;
        let sms = c.ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        let threads = c.ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)? as u32;
        Ok(TorchRandn::Cuda {
            fast: module.load_function("randn_fast")?,
            accurate: module.load_function("randn_accurate")?,
            max_grid: sms * (threads / BLOCK),
        })
    }

    /// N(0,1) floats for the first draw after manual_seed(seed) (offset 0), as torch makes them
    /// for a tensor of `numel` elements. `fast` picks cuRAND's device sin/cos variant.
    pub fn randn_f32(&self, gpu: &Gpu, numel: usize, seed: u64, offset: u64, fast: bool) -> Result<Vec<f32>> {
        match self {
            TorchRandn::Cuda { fast: f_fast, accurate, max_grid } => {
                let stream = &gpu.cuda().stream;
                let grid = (numel as u32).div_ceil(BLOCK).min(*max_grid).max(1);
                let mut out = stream.alloc_zeros::<f32>(numel.max(1))?;
                let n = numel as i64;
                let f = if fast { f_fast } else { accurate };
                let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 };
                let mut b = stream.launch_builder(f);
                b.arg(&mut out).arg(&n).arg(&seed).arg(&offset);
                unsafe { b.launch(cfg)? };
                Ok(stream.clone_dtoh(&out)?)
            }
            TorchRandn::Host => Ok(host_randn(numel, seed, offset, HOST_MAX_GRID)),
        }
    }

    /// The initial noise of rf.sample_euler_rf_cfg: torch.randn((1, T, 32), dtype=bf16) -> bf16 bits.
    /// KATARIBE_HOST_RNG=1 makes the CUDA path use the host port too (to compare the two).
    pub fn randn_bf16(&self, gpu: &Gpu, numel: usize, seed: u64) -> Result<Vec<u16>> {
        if std::env::var_os("KATARIBE_HOST_RNG").is_some() {
            return Ok(host_randn(numel, seed, 0, HOST_MAX_GRID).into_iter().map(crate::engine::to_bf).collect());
        }
        Ok(self.randn_f32(gpu, numel, seed, 0, true)?.into_iter().map(crate::engine::to_bf).collect())
    }
}

// ------------------------------------------------------------------ host port of kernels/randn.cu

#[inline]
fn philox_round(c: [u32; 4], k: [u32; 2]) -> [u32; 4] {
    let p0 = 0xD2511F53u64 * c[0] as u64;
    let p1 = 0xCD9E8D57u64 * c[2] as u64;
    [(p1 >> 32) as u32 ^ c[1] ^ k[0], p1 as u32, (p0 >> 32) as u32 ^ c[3] ^ k[1], p0 as u32]
}

#[inline]
fn philox10(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    for _ in 0..9 {
        c = philox_round(c, k);
        k[0] = k[0].wrapping_add(0x9E3779B9);
        k[1] = k[1].wrapping_add(0xBB67AE85);
    }
    philox_round(c, k)
}

#[inline]
fn incr(c: &mut [u32; 4]) {
    for w in c.iter_mut() {
        *w = w.wrapping_add(1);
        if *w != 0 {
            return;
        }
    }
}

fn incr_n(c: &mut [u32; 4], n: u64) {
    let nlo = n as u32;
    let mut nhi = (n >> 32) as u32;
    c[0] = c[0].wrapping_add(nlo);
    if c[0] < nlo {
        nhi = nhi.wrapping_add(1);
    }
    c[1] = c[1].wrapping_add(nhi);
    if nhi <= c[1] {
        return;
    }
    c[2] = c[2].wrapping_add(1);
    if c[2] != 0 {
        return;
    }
    c[3] = c[3].wrapping_add(1);
}

/// CUDA's logf (libdevice __nv_logf, as compiled into kernels/randn.ptx without fast-math), step by step
/// with the same fused multiply-adds, so the result is bit-identical.
pub fn cuda_logf(a: f32) -> f32 {
    let small = a < f32::from_bits(0x0080_0000);
    let x = if small { a * f32::from_bits(0x4B00_0000) } else { a };
    let e0 = if small { f32::from_bits(0xC1B8_0000) } else { 0.0 };
    let ix = x.to_bits();
    let e = ix.wrapping_add(0xC0D5_5555) & 0xFF80_0000; // ix - 0x3F2AAAAB, exponent bits
    let m = f32::from_bits(ix.wrapping_sub(e));
    let ef = (e as i32 as f32).mul_add(f32::from_bits(0x3400_0000), e0);
    let f = m + f32::from_bits(0xBF80_0000);
    let mut p = f32::from_bits(0xBE05_5027).mul_add(f, f32::from_bits(0x3E10_39F6));
    for c in [0xBDF8_CDCCu32, 0x3E0F_2955, 0xBE2A_D8B9, 0x3E4C_ED0B, 0xBE7F_FF22, 0x3EAA_AA78, 0xBF00_0000] {
        p = p.mul_add(f, f32::from_bits(c));
    }
    let q = f * p;
    let r = q.mul_add(f, f);
    let mut out = ef.mul_add(f32::from_bits(0x3F31_7218), r);
    if ix >= 0x7F80_0000 {
        out = x.mul_add(f32::INFINITY, f32::INFINITY);
    }
    out
}

/// `__sinf` / `__cosf` (PTX sin.approx / cos.approx): the GPU multiplies by 1/(2*pi) rounding toward zero
/// and evaluates sin(2*pi*r) in its special function unit. The unit's own rounding is not public; this
/// takes the exact value of the same reduced argument.
fn sincos_approx(v: f32) -> (f32, f32) {
    let prod = v as f64 * f32::from_bits(0x3E22_F983) as f64; // exact in f64
    let r = round_toward_zero_f32(prod);
    let a = std::f64::consts::TAU * r as f64;
    (a.sin() as f32, a.cos() as f32)
}

fn round_toward_zero_f32(x: f64) -> f32 {
    let f = x as f32; // nearest
    if (f as f64).abs() > x.abs() { f32::from_bits(f.to_bits() - 1) } else { f }
}

/// curand's _curand_box_muller with the device math (logf as above, sqrtf correctly rounded).
#[inline]
fn box_muller(x: u32, y: u32) -> [f32; 2] {
    let u = (x as f32).mul_add(f32::from_bits(0x2F80_0000), f32::from_bits(0x2F00_0000));
    let v = (y as f32).mul_add(f32::from_bits(0x30C9_0FDB), f32::from_bits(0x3049_0FDB));
    let l = cuda_logf(u);
    let s = (if u == 0.0 { f32::INFINITY } else { l * -2.0 }).sqrt();
    let (sn, cs) = sincos_approx(v);
    [s.mul_add(sn, 0.0), s * cs + 0.0]
}

/// The randn_fast kernel on the CPU: thread `idx` of a grid of ceil(numel/256) (capped) blocks of 256.
pub fn host_randn(numel: usize, seed: u64, offset: u64, max_grid: u32) -> Vec<f32> {
    let mut out = vec![0f32; numel];
    if numel == 0 {
        return out;
    }
    let grid = (numel as u32).div_ceil(BLOCK).min(max_grid).max(1) as u64;
    let stride = BLOCK as u64 * grid;
    let n = numel as u64;
    let rounded = ((n - 1) / (stride * 4) + 1) * stride * 4;
    let k = [seed as u32, (seed >> 32) as u32];
    for idx in 0..stride {
        let mut c = [0u32, 0, idx as u32, (idx >> 32) as u32];
        incr_n(&mut c, offset / 4);
        let mut li0 = idx;
        while li0 < rounded {
            let r = philox10(c, k);
            incr(&mut c);
            let a = box_muller(r[0], r[1]);
            let b = box_muller(r[2], r[3]);
            let vals = [a[0], a[1], b[0], b[1]];
            for (ii, v) in vals.iter().enumerate() {
                let li = li0 + stride * ii as u64;
                if li < n {
                    out[li as usize] = v * 1.0 + 0.0;
                }
            }
            li0 += stride * 4;
        }
    }
    out
}
