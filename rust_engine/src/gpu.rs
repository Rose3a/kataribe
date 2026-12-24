//! Device memory for the pipeline: CUDA (driver API via cudarc; one context, one stream, byte buffers
//! TensorRT can bind) or plain host memory (the ONNX Runtime backends: CPU and DirectML, where ONNX
//! Runtime moves the data itself).
//! Buffers are addressed by a u64 "pointer" either way (a device pointer, or a host address), so the
//! pipeline's offset arithmetic, copies and zero fills work the same on both.
use anyhow::Result;
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::collections::HashMap;
use std::sync::Arc;

pub struct Cuda {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    /// kernels/euler.cu: the Euler + CFG step, PDD Euler step, KV concat, and bf16 strength scaling
    euler: CudaFunction,
    cfg_zero_scales: CudaFunction,
    euler_zero: CudaFunction,
    scale: CudaFunction,
    pdd_euler: CudaFunction,
    concat_kv: CudaFunction,
    v5_zero: CudaFunction,
    v5_euler: CudaFunction,
    /// the same steps for a DiT plan in FP16
    cast16: CudaFunction,
    v5_zero_f16: CudaFunction,
    v5_euler_f32: CudaFunction,
    pdd_euler_f16: CudaFunction,
}

pub struct Gpu {
    cuda: Option<Cuda>,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        let ctx = CudaContext::new(0)?;
        // Everything runs on one stream, so cudarc's per-buffer event tracking is pure overhead.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let module = ctx.load_module(Ptx::from_src(include_str!("../kernels/euler.ptx")))?;
        let euler = module.load_function("euler_cfg")?;
        let cfg_zero_scales = module.load_function("cfg_zero_scales")?;
        let euler_zero = module.load_function("euler_cfg_zero")?;
        let scale = module.load_function("scale_bf16")?;
        let pdd_euler = module.load_function("pdd_euler_step")?;
        let concat_kv = module.load_function("concat_kv_layers")?;
        let v5_zero = module.load_function("v5_zero_scales")?;
        let v5_euler = module.load_function("v5_cfg_euler")?;
        let cast16 = module.load_function("cast16")?;
        let v5_zero_f16 = module.load_function("v5_zero_scales_f16")?;
        let v5_euler_f32 = module.load_function("v5_cfg_euler_f32")?;
        let pdd_euler_f16 = module.load_function("pdd_euler_step_f16")?;
        Ok(Gpu { cuda: Some(Cuda { ctx, stream, euler, cfg_zero_scales, euler_zero, scale, pdd_euler, concat_kv, v5_zero, v5_euler,
                                   cast16, v5_zero_f16, v5_euler_f32, pdd_euler_f16 }) })
    }

    /// Host memory only (ONNX Runtime backends). No CUDA driver is touched.
    pub fn host() -> Self {
        Gpu { cuda: None }
    }

    pub fn is_host(&self) -> bool {
        self.cuda.is_none()
    }

    /// The CUDA context and stream (TensorRT path only).
    pub fn cuda(&self) -> &Cuda {
        self.cuda.as_ref().expect("this pipeline runs on host memory (ONNX Runtime), not CUDA")
    }

    pub fn raw_stream(&self) -> u64 {
        self.cuda.as_ref().map(|c| c.stream.cu_stream() as u64).unwrap_or(0)
    }

    pub fn upload(&self, bytes: &[u8]) -> Result<DevBuf> {
        match &self.cuda {
            Some(c) => Ok(DevBuf::Cuda(c.stream.clone_htod(bytes)?)),
            None => {
                let mut b = DevBuf::host(bytes.len());
                b.host_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
                Ok(b)
            }
        }
    }

    pub fn alloc(&self, bytes: usize) -> Result<DevBuf> {
        match &self.cuda {
            Some(c) => Ok(DevBuf::Cuda(c.stream.alloc_zeros::<u8>(bytes.max(1))?)),
            None => Ok(DevBuf::host(bytes)),
        }
    }

    pub fn write(&self, dst: &mut DevBuf, bytes: &[u8]) -> Result<()> {
        match dst {
            DevBuf::Cuda(s) => {
                let mut view = s.slice_mut(0..bytes.len());
                self.cuda().stream.memcpy_htod(bytes, &mut view)?;
            }
            DevBuf::Host(..) => dst.host_bytes_mut()[..bytes.len()].copy_from_slice(bytes),
        }
        Ok(())
    }

    pub fn read(&self, src: &DevBuf, len: usize) -> Result<Vec<u8>> {
        match src {
            DevBuf::Cuda(s) => {
                let view = s.slice(0..len);
                let mut out = vec![0u8; len];
                self.cuda().stream.memcpy_dtoh(&view, &mut out)?;
                Ok(out)
            }
            DevBuf::Host(..) => Ok(src.host_bytes()[..len].to_vec()),
        }
    }

    /// Copy `bytes` from a raw device pointer (or host address) to the host (waits for the stream).
    pub fn read_raw(&self, ptr: u64, bytes: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; bytes];
        self.read_raw_into(ptr, &mut out)?;
        Ok(out)
    }

    /// Copy `dst.len()` bytes from a raw device pointer (or host address) directly into `dst` (waits for the stream).
    pub fn read_raw_into(&self, ptr: u64, dst: &mut [u8]) -> Result<()> {
        if !dst.is_empty() {
            match &self.cuda {
                Some(c) => {
                    unsafe { cudarc::driver::result::memcpy_dtoh_async(dst, ptr, c.stream.cu_stream())? };
                    c.stream.synchronize()?;
                }
                None => unsafe { std::ptr::copy_nonoverlapping(ptr as *const u8, dst.as_mut_ptr(), dst.len()) },
            }
        }
        Ok(())
    }

    /// Copy host bytes to a raw device pointer (or host address); the stream waits for nothing.
    pub fn write_raw(&self, ptr: u64, bytes: &[u8]) -> Result<()> {
        if !bytes.is_empty() {
            match &self.cuda {
                Some(c) => unsafe { cudarc::driver::result::memcpy_htod_async(ptr, bytes, c.stream.cu_stream())? },
                None => unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr as *mut u8, bytes.len()) },
            }
        }
        Ok(())
    }

    /// x += Euler step of the CFG-combined velocity (bit for bit what engine::sample's host loop computes).
    /// `v`: the cond row then `k` (<= 3) unconditional rows, n bf16 each.
    pub fn euler_cfg(&self, x: u64, v: u64, n: usize, scales: &[f32], dt: f32) -> Result<()> {
        let c = self.cuda();
        let mut s = [0f32; 3];
        s[..scales.len().min(3)].copy_from_slice(&scales[..scales.len().min(3)]);
        let (n, k) = (n as i64, scales.len().min(3) as i32);
        let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = c.stream.launch_builder(&c.euler);
        b.arg(&x).arg(&v).arg(&n).arg(&k).arg(&s[0]).arg(&s[1]).arg(&s[2]).arg(&dt);
        unsafe { b.launch(cfg)? };
        Ok(())
    }

    /// CFG-Zero* variant of `euler_cfg`: projects each unconditional branch onto `v_cond` with s*
    /// on the GPU (async, no host sync) before applying the CFG combination and Euler step.
    /// `z_scales`: scratch device buffer of at least 12 bytes (3 f32).
    pub fn euler_cfg_zero(&self, x: u64, v: u64, n: usize, scales: &[f32], z_scales: u64, dt: f32) -> Result<()> {
        if scales.is_empty() {
            return self.euler_cfg(x, v, n, scales, dt);
        }
        let c = self.cuda();
        let mut s = [0f32; 3];
        s[..scales.len().min(3)].copy_from_slice(&scales[..scales.len().min(3)]);
        let (n_i64, k) = (n as i64, scales.len().min(3) as i32);
        let red_cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut rb = c.stream.launch_builder(&c.cfg_zero_scales);
        rb.arg(&v).arg(&n_i64).arg(&k).arg(&z_scales);
        unsafe { rb.launch(red_cfg)? };
        let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = c.stream.launch_builder(&c.euler_zero);
        b.arg(&x).arg(&v).arg(&n_i64).arg(&k).arg(&s[0]).arg(&s[1]).arg(&s[2]).arg(&z_scales).arg(&dt);
        unsafe { b.launch(cfg)? };
        Ok(())
    }

    /// dst = bf16(bf16 src * s) over n elements (device pointers; may be the same buffer).
    pub fn scale_bf16(&self, src: u64, dst: u64, n: usize, s: f32) -> Result<()> {
        let c = self.cuda();
        let n = n as i64;
        let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = c.stream.launch_builder(&c.scale);
        b.arg(&src).arg(&dst).arg(&n).arg(&s);
        unsafe { b.launch(cfg)? };
        Ok(())
    }

    /// PDD multi-head Euler step on GPU (async, no host sync).
    #[allow(clippy::too_many_arguments)]
    pub fn pdd_euler_step(&self, x_f32: u64, x_bf16: u64, v_all: u64, n_elems: usize,
                          num_heads: i32, head_idx: i32, dt: f32, first_step: bool) -> Result<()> {
        let c = self.cuda();
        let n_i64 = n_elems as i64;
        let first_i32: i32 = if first_step { 1 } else { 0 };
        let cfg = LaunchConfig { grid_dim: ((n_elems as u32).div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = c.stream.launch_builder(&c.pdd_euler);
        b.arg(&x_f32).arg(&x_bf16).arg(&v_all).arg(&n_i64).arg(&num_heads).arg(&head_idx).arg(&dt).arg(&first_i32);
        unsafe { b.launch(cfg)? };
        Ok(())
    }

    /// v5's independent CFG + Euler step: `v` holds the cond row then one row per guided branch (n bf16 each);
    /// `coefs[i]` scales branch i, which uses the CFG-Zero* scale when `zero[i]`. `z_scales`: 5 f32 of scratch.
    pub fn v5_cfg_euler(&self, x: u64, v: u64, n: usize, coefs: &[f32], zero: &[bool], z_scales: u64, dt: f32) -> Result<()> {
        assert!(coefs.len() <= 5 && coefs.len() == zero.len());
        let c = self.cuda();
        let mut kk = [0f32; 5];
        kk[..coefs.len()].copy_from_slice(coefs);
        let mask: i32 = zero.iter().enumerate().map(|(i, &z)| (z as i32) << i).sum();
        let (n64, k) = (n as i64, coefs.len() as i32);
        if mask != 0 {
            let red = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut rb = c.stream.launch_builder(&c.v5_zero);
            rb.arg(&v).arg(&n64).arg(&k).arg(&mask).arg(&z_scales);
            unsafe { rb.launch(red)? };
        }
        let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = c.stream.launch_builder(&c.v5_euler);
        b.arg(&x).arg(&v).arg(&n64).arg(&k);
        for coef in &kk {
            b.arg(coef);
        }
        b.arg(&mask).arg(&z_scales).arg(&dt);
        unsafe { b.launch(cfg)? };
        Ok(())
    }

    /// n bf16 values at `p` to FP16 in place (`to_f16`), or back.
    pub fn cast16(&self, p: u64, n: usize, to_f16: bool) -> Result<()> {
        let c = self.cuda();
        let (n64, dir) = (n as i64, to_f16 as i32);
        let cfg = LaunchConfig { grid_dim: ((n as u64).div_ceil(256).max(1) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = c.stream.launch_builder(&c.cast16);
        b.arg(&p).arg(&p).arg(&n64).arg(&dir);
        unsafe { b.launch(cfg)? };
        Ok(())
    }

    /// `v5_cfg_euler` for a DiT plan in FP16: `v` holds FP16 rows, the state `x` is f32 and the step is computed in
    /// f32. `x16` gets the plan's next input, through bf16 when `via_bf16` (the RF sampler).
    #[allow(clippy::too_many_arguments)]
    pub fn v5_cfg_euler_f32(&self, x: u64, x16: u64, v: u64, n: usize, coefs: &[f32], zero: &[bool], z_scales: u64, dt: f32,
                            via_bf16: bool) -> Result<()> {
        assert!(coefs.len() <= 5 && coefs.len() == zero.len());
        let c = self.cuda();
        let mut kk = [0f32; 5];
        kk[..coefs.len()].copy_from_slice(coefs);
        let mask: i32 = zero.iter().enumerate().map(|(i, &z)| (z as i32) << i).sum();
        let (n64, k, via) = (n as i64, coefs.len() as i32, via_bf16 as i32);
        if mask != 0 {
            let red = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut rb = c.stream.launch_builder(&c.v5_zero_f16);
            rb.arg(&v).arg(&n64).arg(&k).arg(&mask).arg(&z_scales);
            unsafe { rb.launch(red)? };
        }
        let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = c.stream.launch_builder(&c.v5_euler_f32);
        b.arg(&x).arg(&x16).arg(&v).arg(&n64).arg(&k);
        for coef in &kk {
            b.arg(coef);
        }
        b.arg(&mask).arg(&z_scales).arg(&dt).arg(&via);
        unsafe { b.launch(cfg)? };
        Ok(())
    }

    /// `pdd_euler_step` for a DiT plan in FP16; `x16` gets the plan's next input.
    #[allow(clippy::too_many_arguments)]
    pub fn pdd_euler_step_f16(&self, x_f32: u64, x_bf16: u64, x16: u64, v_all: u64, n_elems: usize,
                              num_heads: i32, head_idx: i32, dt: f32, first_step: bool) -> Result<()> {
        let c = self.cuda();
        let (n64, first) = (n_elems as i64, first_step as i32);
        let cfg = LaunchConfig { grid_dim: ((n_elems as u32).div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = c.stream.launch_builder(&c.pdd_euler_f16);
        b.arg(&x_f32).arg(&x_bf16).arg(&x16).arg(&v_all).arg(&n64).arg(&num_heads).arg(&head_idx).arg(&dt).arg(&first);
        unsafe { b.launch(cfg)? };
        Ok(())
    }

    /// Concatenate up to 5 context K or V tensors (L, 1, len, row_elems) along the token axis, repeated over
    /// `batch` rows: dst (L, batch, sum len, row_elems), one launch. `parts`: (pointer, len); len 0 is skipped.
    pub fn concat_kv_layers(&self, dst: u64, parts: &[(u64, usize)], num_layers: usize, batch: usize,
                            row_elems: usize) -> Result<()> {
        assert!(parts.len() <= 5, "concat_kv_layers takes at most 5 parts");
        let mut p = [(0u64, 0i64); 5];
        for (slot, &(ptr, len)) in p.iter_mut().zip(parts) {
            *slot = (ptr, len as i64);
        }
        let total_len: i64 = p.iter().map(|x| x.1).sum();
        let total = num_layers as i64 * batch as i64 * total_len * row_elems as i64;
        if total == 0 {
            return Ok(());
        }
        let c = self.cuda();
        let nl = num_layers as i32;
        let (bt, re) = (batch as i64, row_elems as i64);
        let cfg = LaunchConfig { grid_dim: ((total as u64).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = c.stream.launch_builder(&c.concat_kv);
        b.arg(&dst);
        for (ptr, len) in &p {
            b.arg(ptr).arg(len);
        }
        b.arg(&nl).arg(&bt).arg(&re);
        unsafe { b.launch(cfg)? };
        Ok(())
    }

    pub fn sync(&self) -> Result<()> {
        if let Some(c) = &self.cuda {
            c.stream.synchronize()?;
        }
        Ok(())
    }

    /// Device-to-device copy on the stream (raw pointers, async); a memmove on the host.
    pub fn dtod(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        if bytes > 0 {
            match &self.cuda {
                Some(c) => unsafe { cudarc::driver::result::memcpy_dtod_async(dst, src, bytes, c.stream.cu_stream())? },
                None => unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, bytes) },
            }
        }
        Ok(())
    }

    pub fn zero(&self, dst: u64, bytes: usize) -> Result<()> {
        if bytes > 0 {
            match &self.cuda {
                Some(c) => unsafe { cudarc::driver::result::memset_d8_async(dst, 0, bytes, c.stream.cu_stream())? },
                None => unsafe { std::ptr::write_bytes(dst as *mut u8, 0, bytes) },
            }
        }
        Ok(())
    }

    /// (free, total) bytes on the device; (0, 0) on the host.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        match &self.cuda {
            Some(c) => Ok(c.ctx.mem_get_info()?),
            None => Ok((0, 0)),
        }
    }
}

/// Whole-GPU memory through the CUDA driver (cuMemGetInfo): (used, total) in bytes. None without CUDA.
pub fn vram_info() -> Option<(usize, usize)> {
    static CTX: std::sync::OnceLock<Option<Arc<CudaContext>>> = std::sync::OnceLock::new();
    let ctx = CTX.get_or_init(|| CudaContext::new(0).ok()).as_ref()?;
    let (free, total) = ctx.mem_get_info().ok()?;
    Some((total - free, total))
}

/// Watches whole-GPU use on a thread while a line is generated, to report its peak.
pub struct VramSampler {
    stop: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    peak: Arc<std::sync::atomic::AtomicUsize>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl VramSampler {
    pub fn start() -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let stop = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let peak = Arc::new(AtomicUsize::new(vram_info().map(|v| v.0).unwrap_or(0)));
        let (s, p) = (stop.clone(), peak.clone());
        let handle = std::thread::spawn(move || {
            let (lock, cvar) = &*s;
            let mut stopped = lock.lock().unwrap();
            while !*stopped {
                drop(stopped);
                if let Some((used, _)) = vram_info() {
                    p.fetch_max(used, Ordering::Relaxed);
                }
                stopped = lock.lock().unwrap();
                if *stopped {
                    break;
                }
                (stopped, _) = cvar.wait_timeout(stopped, std::time::Duration::from_millis(10)).unwrap();
            }
        });
        VramSampler { stop, peak, handle: Some(handle) }
    }

    /// Stop sampling; the highest whole-GPU use seen (bytes).
    pub fn finish(mut self) -> usize {
        use std::sync::atomic::Ordering;
        {
            let (lock, cvar) = &*self.stop;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if let Some((used, _)) = vram_info() {
            self.peak.fetch_max(used, Ordering::Relaxed);
        }
        self.peak.load(Ordering::Relaxed)
    }
}

pub enum DevBuf {
    Cuda(CudaSlice<u8>),
    /// 8-byte aligned host memory (so f32 / i64 views are aligned) and its length in bytes
    Host(Vec<u64>, usize),
}

impl DevBuf {
    fn host(bytes: usize) -> Self {
        DevBuf::Host(vec![0u64; bytes.max(1).div_ceil(8)], bytes.max(1))
    }

    fn host_bytes(&self) -> &[u8] {
        match self {
            DevBuf::Host(v, n) => unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, *n) },
            DevBuf::Cuda(_) => unreachable!(),
        }
    }

    fn host_bytes_mut(&mut self) -> &mut [u8] {
        match self {
            DevBuf::Host(v, n) => unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, *n) },
            DevBuf::Cuda(_) => unreachable!(),
        }
    }

    pub fn ptr(&self, gpu: &Gpu) -> u64 {
        match self {
            DevBuf::Cuda(s) => {
                let (p, _sync) = s.device_ptr(&gpu.cuda().stream);
                p as u64
            }
            DevBuf::Host(v, _) => v.as_ptr() as u64,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            DevBuf::Cuda(s) => s.len(),
            DevBuf::Host(_, n) => *n,
        }
    }
}

/// Grow-only named scratch buffers (like a caching allocator, but explicit).
#[derive(Default)]
pub struct Pool {
    bufs: HashMap<String, DevBuf>,
}

impl Pool {
    pub fn get(&mut self, gpu: &Gpu, name: &str, bytes: usize) -> Result<&mut DevBuf> {
        let need = bytes.max(1);
        let grow = self.bufs.get(name).map(|b| b.len() < need).unwrap_or(true);
        if grow {
            self.bufs.remove(name);
            self.bufs.insert(name.to_string(), gpu.alloc(need)?);
        }
        Ok(self.bufs.get_mut(name).unwrap())
    }

    pub fn clear(&mut self) {
        self.bufs.clear();
    }

    pub fn ptr(&mut self, gpu: &Gpu, name: &str, bytes: usize) -> Result<u64> {
        Ok(self.get(gpu, name, bytes)?.ptr(gpu))
    }

    pub fn peek_ptr(&self, gpu: &Gpu, name: &str) -> Option<u64> {
        self.bufs.get(name).map(|b| b.ptr(gpu))
    }

    pub fn bytes(&self) -> usize {
        self.bufs.values().map(|b| b.len()).sum()
    }
}

pub fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

pub fn from_bytes<T: Copy + Default>(b: &[u8]) -> Vec<T> {
    let n = b.len() / std::mem::size_of::<T>();
    let mut out = vec![T::default(); n];
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) };
    out
}
