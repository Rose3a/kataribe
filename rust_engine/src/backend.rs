//! Which runtime runs the models: TensorRT plans on CUDA (the default), or ONNX Runtime with the CPU or
//! DirectML execution provider (any DirectX 12 GPU: AMD Radeon, Intel, NVIDIA without TensorRT).
//!
//! KATARIBE_BACKEND = trt | cpu | dml   (or `--backend` on the command line, which sets it)
//! KATARIBE_ORT_DLL  = path of onnxruntime.dll (default: next to the exe; with the TensorRT backend the Python
//!                    engine's venv first; then the development copy, then the venv)
//! KATARIBE_ORT_THREADS = CPU threads per model (default: ONNX Runtime's choice, the physical cores)
//! KATARIBE_DML_DEVICE = DirectML adapter index (default: the high-performance GPU)
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Trt,
    Cpu,
    Dml,
}

impl Backend {
    pub fn parse(s: &str) -> Option<Backend> {
        match s.to_ascii_lowercase().as_str() {
            "trt" | "tensorrt" | "cuda" => Some(Backend::Trt),
            "cpu" => Some(Backend::Cpu),
            "dml" | "directml" | "radeon" => Some(Backend::Dml),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Backend::Trt => "trt",
            Backend::Cpu => "cpu",
            Backend::Dml => "dml",
        }
    }

    /// The models are ONNX files run by ONNX Runtime (host memory pipeline).
    pub fn is_ort(self) -> bool {
        self != Backend::Trt
    }

    /// File extension of the model files this backend loads.
    pub fn ext(self) -> &'static str {
        if self.is_ort() { "onnx" } else { "plan" }
    }
}

static BACKEND: OnceLock<Backend> = OnceLock::new();

/// Set the backend once (before the first model is loaded). Later calls are ignored.
pub fn set(b: Backend) {
    let _ = BACKEND.set(b);
}

pub fn current() -> Backend {
    *BACKEND.get_or_init(|| {
        std::env::var("KATARIBE_BACKEND").ok().and_then(|s| Backend::parse(&s)).unwrap_or(Backend::Trt)
    })
}

/// `<dir>/<stem>.plan` or `<dir>/<stem>.onnx`. With DirectML, `<stem>.cpu.onnx` wins when present: a model
/// DirectML cannot run, kept on the CPU execution provider (the adaLN table, made once per step setting).
pub fn model_file(dir: &Path, stem: &str) -> PathBuf {
    if current() == Backend::Dml {
        let cpu = dir.join(format!("{stem}.cpu.onnx"));
        if cpu.exists() {
            return cpu;
        }
    }
    dir.join(format!("{stem}.{}", current().ext()))
}

/// A `.cpu.onnx` file runs on the CPU execution provider whatever the backend.
pub fn forced_cpu(path: &Path) -> bool {
    path.file_name().map(|n| n.to_string_lossy().ends_with(".cpu.onnx")).unwrap_or(false)
}

/// onnxruntime.dll to load: KATARIBE_ORT_DLL, else next to the exe, else the development copy
/// (the onnxruntime-directml 1.24.4 wheel extracted into third_party; its CPU EP serves the cpu backend too).
pub fn ort_dll() -> PathBuf {
    if let Some(p) = std::env::var_os("KATARIBE_ORT_DLL") {
        return PathBuf::from(p);
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())) {
        let p = dir.join("onnxruntime.dll");
        if p.exists() {
            return p;
        }
    }
    // the Python engine's onnxruntime (its setup installs it): CPU only. With the TensorRT backend only the
    // lip-sync timeline runs on ONNX Runtime, and with the Python engine's build it gives the Python engine's
    // results (int8 kernels differ between versions).
    let venv = crate::kataribe_home().join(r".local\venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll");
    if current() == Backend::Trt && venv.exists() {
        return venv;
    }
    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(r"third_party\ort-dml-1.24.4\onnxruntime\capi\onnxruntime.dll");
    if dev.exists() {
        return dev;
    }
    venv
}
