//! One model of the pipeline: a TensorRT plan (CUDA) or an ONNX Runtime session (CPU / DirectML).
//! Both take inputs as (name, shape, pointer) in the pipeline's buffers and put their outputs into a Pool.
use crate::gpu::{Gpu, Pool};
use crate::ort_backend::OrtModel;
use crate::trt::Engine;
use anyhow::{Result, anyhow};
use std::path::Path;

pub enum Model {
    Trt(Engine),
    Ort(OrtModel),
}

impl Model {
    /// `.onnx` -> ONNX Runtime, anything else -> TensorRT plan.
    pub fn load(path: &Path) -> Result<Model> {
        if path.extension().map(|e| e == "onnx").unwrap_or(false) {
            Ok(Model::Ort(OrtModel::load(path)?))
        } else {
            Ok(Model::Trt(Engine::load(path, true)?))
        }
    }

    /// `<dir>/<stem>.plan` or `.onnx` for the current backend.
    pub fn load_stem(dir: &Path, stem: &str) -> Result<Model> {
        Model::load(&crate::backend::model_file(dir, stem))
    }

    pub fn has(&self, name: &str) -> bool {
        match self {
            Model::Trt(e) => e.has(name),
            Model::Ort(m) => m.has(name),
        }
    }

    /// The input's declared shape (-1 for dynamic axes).
    pub fn input_shape(&self, name: &str) -> Result<Vec<i64>> {
        match self {
            Model::Trt(e) => e.io(name).map(|io| io.engine_shape.clone()),
            Model::Ort(m) => m.input(name).map(|io| io.shape.clone()),
        }
        .ok_or_else(|| anyhow!("model has no input {name}"))
    }

    /// Element type of an input as (bytes, is bf16): TensorRT's binding; ONNX Runtime models take float32 here.
    pub fn input_elem(&self, name: &str) -> Option<(usize, bool)> {
        match self {
            Model::Trt(e) => e.io(name).map(|io| (io.dtype.size(), matches!(io.dtype, crate::trt::DType::Bf16))),
            Model::Ort(m) => m.input(name).map(|_| (4, false)),
        }
    }

    /// Whether an input or output of a TensorRT plan is FP16.
    pub fn is_f16(&self, name: &str) -> bool {
        matches!(self, Model::Trt(e) if e.io(name).is_some_and(|io| matches!(io.dtype, crate::trt::DType::F16)))
    }

    /// Largest size of `axis` the model accepts (TensorRT profile max; unlimited for ONNX Runtime).
    pub fn max_dim(&self, name: &str, axis: usize) -> Option<i64> {
        match self {
            Model::Trt(e) => e.max_dim(name, axis),
            Model::Ort(_) => Some(i64::MAX / 2),
        }
    }

    /// Smallest size of `axis` (TensorRT profile min; the export's metadata for ONNX Runtime).
    pub fn min_dim(&self, name: &str, axis: usize) -> Option<i64> {
        match self {
            Model::Trt(e) => e.io(name).and_then(|io| io.profile.as_ref()).map(|p| p[0][axis]),
            Model::Ort(m) => m.profile_min(name).and_then(|s| s.get(axis).copied()),
        }
    }

    /// Run with every input in the pipeline's buffers. Outputs go to `outs` under `prefix + name`.
    /// Returns (name, shape, pointer) per output. TensorRT: does not wait for the GPU.
    pub fn run(&self, gpu: &Gpu, inputs: &[(&str, Vec<i64>, u64)], outs: &mut Pool, prefix: &str,
               scratch: &mut Pool) -> Result<Vec<(String, Vec<i64>, u64)>> {
        match self {
            Model::Trt(e) => {
                for (name, shape, ptr) in inputs {
                    e.set_input_shape(name, shape)?;
                    e.set_address(name, *ptr)?;
                }
                let mut result = Vec::new();
                for io in e.ios.iter().filter(|io| !io.input) {
                    let shape = e.shape(&io.name)?;
                    let bytes = shape.iter().product::<i64>().max(1) as usize * io.dtype.size();
                    let p = outs.ptr(gpu, &format!("{prefix}{}", io.name), bytes)?;
                    e.set_address(&io.name, p)?;
                    result.push((io.name.clone(), shape, p));
                }
                crate::engine::bind_scratch(gpu, e, scratch)?;
                e.enqueue(gpu.raw_stream())?;
                Ok(result)
            }
            Model::Ort(m) => m.run(gpu, inputs, outs, prefix),
        }
    }

    /// Time spent inside ONNX Runtime since the last call (ms, runs); zero for TensorRT.
    pub fn take_run_ms(&self) -> (f64, usize) {
        match self {
            Model::Trt(_) => (0.0, 0),
            Model::Ort(m) => m.take_run_ms(),
        }
    }
}
