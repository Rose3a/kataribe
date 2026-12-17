//! Reading the capture files (safetensors) into host tensors.
use anyhow::{Context, Result, anyhow};
use safetensors::{Dtype, SafeTensors};
use std::path::Path;

pub struct Host {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl Host {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn u16s(&self) -> Vec<u16> {
        crate::gpu::from_bytes(&self.data)
    }
    pub fn f32s(&self) -> Vec<f32> {
        match self.dtype {
            Dtype::F32 => crate::gpu::from_bytes(&self.data),
            Dtype::BF16 => self.u16s().into_iter().map(|b| half::bf16::from_bits(b).to_f32()).collect(),
            Dtype::F16 => self.u16s().into_iter().map(|b| half::f16::from_bits(b).to_f32()).collect(),
            d => panic!("f32s: unsupported {d:?}"),
        }
    }
    pub fn i64s(&self) -> Vec<i64> {
        crate::gpu::from_bytes(&self.data)
    }
}

pub struct Capture {
    bytes: memmap2::Mmap,
}

impl Capture {
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let bytes = unsafe { memmap2::Mmap::map(&file)? };
        Ok(Capture { bytes })
    }

    pub fn get(&self, name: &str) -> Result<Host> {
        let st = SafeTensors::deserialize(&self.bytes)?;
        let t = st.tensor(name).map_err(|e| anyhow!("{name}: {e}"))?;
        Ok(Host { dtype: t.dtype(), shape: t.shape().to_vec(), data: t.data().to_vec() })
    }

    pub fn names(&self) -> Vec<String> {
        SafeTensors::deserialize(&self.bytes).map(|st| st.names().into_iter().map(|n| n.to_string()).collect()).unwrap_or_default()
    }

    pub fn has(&self, name: &str) -> bool {
        SafeTensors::deserialize(&self.bytes).map(|st| st.tensor(name).is_ok()).unwrap_or(false)
    }
}
