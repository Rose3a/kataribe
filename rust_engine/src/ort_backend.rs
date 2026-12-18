//! ONNX Runtime models (the `ort` crate, onnxruntime.dll loaded at run time) for the CPU and DirectML
//! backends. The pipeline keeps working on host buffers addressed by u64 (gpu.rs host mode); ONNX Runtime
//! copies to and from the GPU itself with DirectML.
//!
//! The ONNX variants (tools/export_ort.py) compute in fp32 (CPU) or fp16 (DirectML), while the pipeline
//! speaks the TensorRT plans' dtypes (bf16 states / K/V / latents, fp16 codec I/O). The metadata entry
//! `kataribe_wire_dtypes` names that dtype per graph input/output; values are converted at the boundary.
use crate::backend::{self, Backend};
use crate::gpu::{Gpu, Pool};
use anyhow::{Context, Result, anyhow, bail};
use half::{bf16, f16};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{DynValue, Tensor, TensorElementType, TensorRef, ValueType};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum El {
    F32,
    F16,
    Bf16,
    I64,
    I32,
    I8,
    U8,
    Bool,
}

impl El {
    pub fn size(self) -> usize {
        match self {
            El::F32 | El::I32 => 4,
            El::F16 | El::Bf16 => 2,
            El::I64 => 8,
            El::I8 | El::U8 | El::Bool => 1,
        }
    }
    fn from_ort(t: TensorElementType) -> Result<El> {
        Ok(match t {
            TensorElementType::Float32 => El::F32,
            TensorElementType::Float16 => El::F16,
            TensorElementType::Bfloat16 => El::Bf16,
            TensorElementType::Int64 => El::I64,
            TensorElementType::Int32 => El::I32,
            TensorElementType::Int8 => El::I8,
            TensorElementType::Uint8 => El::U8,
            TensorElementType::Bool => El::Bool,
            other => bail!("unsupported tensor type {other:?}"),
        })
    }
    fn from_onnx_name(s: &str) -> Option<El> {
        Some(match s {
            "float" => El::F32,
            "float16" => El::F16,
            "bfloat16" => El::Bf16,
            "int64" => El::I64,
            "int32" => El::I32,
            "int8" => El::I8,
            "uint8" => El::U8,
            "bool" => El::Bool,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct OrtIo {
    pub name: String,
    /// what the session takes / gives
    pub dtype: El,
    /// what the pipeline hands over / expects (the TensorRT plan's dtype)
    pub wire: El,
    /// -1 for dynamic axes
    pub shape: Vec<i64>,
}

pub struct OrtModel {
    session: Mutex<Session>,
    pub inputs: Vec<OrtIo>,
    pub outputs: Vec<OrtIo>,
    pub meta: HashMap<String, String>,
    pub name: String,
    /// accumulated time inside Session::run (ms), and calls
    pub run_ms: Mutex<(f64, usize)>,
}

static ENV: OnceLock<std::result::Result<ort::environment::Environment, String>> = OnceLock::new();

pub(crate) fn environment() -> Result<&'static ort::environment::Environment> {
    let r = ENV.get_or_init(|| {
        let dll = backend::ort_dll();
        if !dll.exists() {
            return Err(format!("onnxruntime.dll not found at {} (set KATARIBE_ORT_DLL)", dll.display()));
        }
        if backend::current() == Backend::Dml {
            // Windows has an older DirectML.dll in System32; load the one shipped next to onnxruntime.dll first.
            let dml = dll.with_file_name("DirectML.dll");
            if dml.exists() {
                ort::util::preload_dylib(&dml).map_err(|e| format!("preload {}: {e}", dml.display()))?;
            }
        }
        let builder = ort::init_from(&dll).map_err(|e| format!("load {}: {e}", dll.display()))?;
        builder.with_name("kataribe").build().map_err(|e| format!("ONNX Runtime environment: {e}"))
    });
    r.as_ref().map_err(|e| anyhow!("{e}"))
}

macro_rules! ortb {
    ($e:expr) => {
        $e.map_err(|e| anyhow!("{e}"))?
    };
}

fn outlet_io(name: &str, t: &ValueType, wire: &HashMap<String, String>) -> Result<OrtIo> {
    let ValueType::Tensor { ty, shape, .. } = t else { bail!("{name}: not a tensor") };
    let dtype = El::from_ort(*ty)?;
    let wire = wire.get(name).and_then(|s| El::from_onnx_name(s)).unwrap_or(dtype);
    Ok(OrtIo { name: name.to_string(), dtype, wire, shape: shape.iter().copied().collect() })
}

impl OrtModel {
    pub fn load(path: &Path) -> Result<Self> {
        let env = environment()?;
        let t = Instant::now();
        let mut b = ortb!(Session::builder(env));
        b = ortb!(b.with_optimization_level(GraphOptimizationLevel::All));
        let ep = if backend::forced_cpu(path) { Backend::Cpu } else { backend::current() };
        match ep {
            Backend::Dml => {
                let mut ep = ort::ep::DirectML::default();
                if let Some(id) = std::env::var("KATARIBE_DML_DEVICE").ok().and_then(|s| s.parse().ok()) {
                    ep = ep.with_device_id(id);
                } else {
                    ep = ep.with_performance_preference(ort::ep::directml::PerformancePreference::HighPerformance);
                }
                // DirectML needs sequential execution and no memory pattern
                b = ortb!(b.with_memory_pattern(false));
                b = ortb!(b.with_parallel_execution(false));
                b = ortb!(b.with_execution_providers([ep.build().error_on_failure()]));
            }
            _ => {
                // memory pattern off: with a new latent length every line it keeps a new block per shape
                // (the codec grew to 4.7 GB); the arena alone reuses its blocks at the same speed
                b = ortb!(b.with_memory_pattern(false));
                if let Some(n) = std::env::var("KATARIBE_ORT_THREADS").ok().and_then(|s| s.parse().ok()) {
                    b = ortb!(b.with_intra_threads(n));
                }
            }
        }
        if let Ok(dir) = std::env::var("KATARIBE_ORT_PROFILE") {
            let stem = path.file_stem().unwrap().to_string_lossy();
            b = ortb!(b.with_profiling(Path::new(&dir).join(format!("{stem}"))));
        }
        let session = b.commit_from_file(path).map_err(|e| anyhow!("load {}: {e}", path.display()))?;
        let mut meta: HashMap<String, String> = HashMap::new();
        if let Ok(m) = session.metadata() {
            if let Ok(keys) = m.custom_keys() {
                for k in keys {
                    if let Some(v) = m.custom(&k) {
                        meta.insert(k, v);
                    }
                }
            }
        }
        let wire: HashMap<String, String> = meta.get("kataribe_wire_dtypes")
            .and_then(|s| serde_json::from_str(s).ok()).unwrap_or_default();
        let inputs = session.inputs().iter().map(|o| outlet_io(o.name(), o.dtype(), &wire)).collect::<Result<Vec<_>>>()?;
        let outputs = session.outputs().iter().map(|o| outlet_io(o.name(), o.dtype(), &wire)).collect::<Result<Vec<_>>>()?;
        if std::env::var_os("KATARIBE_DEBUG").is_some() {
            eprintln!("ort: loaded {} in {:.2}s ({})", path.display(), t.elapsed().as_secs_f64(),
                      meta.get("kataribe_variant").map(|s| s.as_str()).unwrap_or("?"));
        }
        Ok(OrtModel {
            session: Mutex::new(session),
            inputs,
            outputs,
            meta,
            name: path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            run_ms: Mutex::new((0.0, 0)),
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.inputs.iter().chain(&self.outputs).any(|io| io.name == name)
    }

    pub fn input(&self, name: &str) -> Option<&OrtIo> {
        self.inputs.iter().find(|io| io.name == name)
    }

    /// The smallest shape the TensorRT build allowed for an input (metadata `kataribe_profile_min`), e.g. the
    /// speaker patch size as the prefix/speaker encoders' smallest latent length.
    pub fn profile_min(&self, name: &str) -> Option<Vec<i64>> {
        let all: HashMap<String, Vec<i64>> = serde_json::from_str(self.meta.get("kataribe_profile_min")?).ok()?;
        all.get(name).cloned()
    }

    /// Run with inputs in host memory (name, shape, address of the wire-dtype data). Outputs are converted to
    /// their wire dtype into `outs` under `prefix + name`; returns (name, shape, address) in graph order.
    pub fn run(&self, gpu: &Gpu, inputs: &[(&str, Vec<i64>, u64)], outs: &mut Pool, prefix: &str)
               -> Result<Vec<(String, Vec<i64>, u64)>> {
        let mut values: Vec<(String, ort::session::SessionInputValue<'_>)> = Vec::with_capacity(inputs.len());
        for (name, shape, ptr) in inputs {
            let io = self.input(name).ok_or_else(|| anyhow!("{}: no input {name}", self.name))?;
            let n: usize = shape.iter().product::<i64>().max(0) as usize;
            let v = unsafe { input_value(io, shape, *ptr, n) }.with_context(|| format!("{}: input {name}", self.name))?;
            values.push((name.to_string(), v));
        }
        let t = Instant::now();
        let mut session = self.session.lock().unwrap();
        let outputs = session.run(values).map_err(|e| anyhow!("{} run: {e}", self.name))?;
        {
            let mut r = self.run_ms.lock().unwrap();
            r.0 += t.elapsed().as_secs_f64() * 1e3;
            r.1 += 1;
        }
        let mut result = Vec::with_capacity(self.outputs.len());
        for io in &self.outputs {
            let value = outputs.get(&io.name).ok_or_else(|| anyhow!("{}: no output {}", self.name, io.name))?;
            let (shape, ptr) = output_to_pool(gpu, io, value, outs, &format!("{prefix}{}", io.name))
                .with_context(|| format!("{}: output {}", self.name, io.name))?;
            result.push((io.name.clone(), shape, ptr));
        }
        Ok(result)
    }

    pub fn take_run_ms(&self) -> (f64, usize) {
        std::mem::take(&mut *self.run_ms.lock().unwrap())
    }
}

unsafe fn slice<'a, T>(ptr: u64, n: usize) -> &'a [T] {
    if n == 0 {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(ptr as *const T, n) }
}

fn view<'a, T: ort::value::PrimitiveTensorElementType + Clone + std::fmt::Debug + 'static>(shape: &[i64], data: &'a [T])
    -> Result<ort::session::SessionInputValue<'a>> {
    Ok(ortb!(TensorRef::from_array_view((shape.to_vec(), data))).into())
}

fn owned<T: ort::value::PrimitiveTensorElementType + Clone + std::fmt::Debug + 'static>(shape: &[i64], data: Vec<T>)
    -> Result<ort::session::SessionInputValue<'static>> {
    Ok(ortb!(Tensor::from_array((shape.to_vec(), data))).into())
}

/// One input as an ORT value: a view of the host buffer when the dtypes agree, else a converted copy.
unsafe fn input_value<'a>(io: &OrtIo, shape: &[i64], ptr: u64, n: usize) -> Result<ort::session::SessionInputValue<'a>> {
    unsafe {
        match (io.wire, io.dtype) {
            (a, b) if a == b => match a {
                El::F32 => view(shape, slice::<f32>(ptr, n)),
                El::F16 => view(shape, slice::<f16>(ptr, n)),
                El::Bf16 => view(shape, slice::<bf16>(ptr, n)),
                El::I64 => view(shape, slice::<i64>(ptr, n)),
                El::I32 => view(shape, slice::<i32>(ptr, n)),
                El::I8 => view(shape, slice::<i8>(ptr, n)),
                El::U8 => view(shape, slice::<u8>(ptr, n)),
                El::Bool => view(shape, slice::<bool>(ptr, n)), // masks hold 0 / 1
            },
            (El::Bf16, El::F32) => owned(shape, slice::<u16>(ptr, n).iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()),
            (El::F16, El::F32) => owned(shape, slice::<f16>(ptr, n).iter().map(|v| v.to_f32()).collect()),
            (El::Bf16, El::F16) => owned(shape, slice::<u16>(ptr, n).iter()
                .map(|&b| f16::from_f32(f32::from_bits((b as u32) << 16))).collect()),
            (El::F32, El::F16) => owned(shape, slice::<f32>(ptr, n).iter().map(|&v| f16::from_f32(v)).collect()),
            (El::U8, El::Bool) => owned(shape, slice::<u8>(ptr, n).iter().map(|&v| v != 0).collect()),
            (w, d) => bail!("no conversion from {w:?} to {d:?}"),
        }
    }
}

fn output_to_pool(gpu: &Gpu, io: &OrtIo, value: &DynValue, outs: &mut Pool, key: &str) -> Result<(Vec<i64>, u64)> {
    macro_rules! ext {
        ($t:ty) => {{
            let (s, d) = ortb!(value.try_extract_tensor::<$t>());
            (s.iter().copied().collect::<Vec<i64>>(), d)
        }};
    }
    fn put<T: Copy>(gpu: &Gpu, outs: &mut Pool, key: &str, data: impl ExactSizeIterator<Item = T>) -> Result<u64> {
        let n = data.len();
        let buf = outs.get(gpu, key, n * std::mem::size_of::<T>())?;
        let p = buf.ptr(gpu);
        let dst = unsafe { std::slice::from_raw_parts_mut(p as *mut T, n) };
        for (d, v) in dst.iter_mut().zip(data) {
            *d = v;
        }
        Ok(p)
    }
    let ty = match value.dtype() {
        ValueType::Tensor { ty, .. } => El::from_ort(*ty)?,
        _ => bail!("not a tensor"),
    };
    Ok(match (ty, io.wire) {
        (El::F32, El::F32) => { let (s, d) = ext!(f32); let p = put(gpu, outs, key, d.iter().copied())?; (s, p) }
        (El::F32, El::Bf16) => { let (s, d) = ext!(f32); let p = put(gpu, outs, key, d.iter().map(|&v| bf16::from_f32(v)))?; (s, p) }
        (El::F32, El::F16) => { let (s, d) = ext!(f32); let p = put(gpu, outs, key, d.iter().map(|&v| f16::from_f32(v)))?; (s, p) }
        (El::F16, El::F16) => { let (s, d) = ext!(f16); let p = put(gpu, outs, key, d.iter().copied())?; (s, p) }
        (El::F16, El::F32) => { let (s, d) = ext!(f16); let p = put(gpu, outs, key, d.iter().map(|v| v.to_f32()))?; (s, p) }
        (El::F16, El::Bf16) => { let (s, d) = ext!(f16); let p = put(gpu, outs, key, d.iter().map(|v| bf16::from_f32(v.to_f32())))?; (s, p) }
        (El::Bf16, El::Bf16) => { let (s, d) = ext!(bf16); let p = put(gpu, outs, key, d.iter().copied())?; (s, p) }
        (El::I64, El::I64) => { let (s, d) = ext!(i64); let p = put(gpu, outs, key, d.iter().copied())?; (s, p) }
        (El::I32, El::I32) => { let (s, d) = ext!(i32); let p = put(gpu, outs, key, d.iter().copied())?; (s, p) }
        (El::I64, El::I32) => { let (s, d) = ext!(i64); let p = put(gpu, outs, key, d.iter().map(|&v| v as i32))?; (s, p) }
        (El::Bool, El::Bool) | (El::Bool, El::U8) => { let (s, d) = ext!(bool); let p = put(gpu, outs, key, d.iter().map(|&v| v as u8))?; (s, p) }
        (t, w) => bail!("no conversion from {t:?} to {w:?}"),
    })
}
