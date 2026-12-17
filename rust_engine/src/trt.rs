//! Safe-ish wrapper over shim/trt_shim.cpp (TensorRT 11 runtime through a C ABI).
use anyhow::{Context, Result, anyhow, bail};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;

unsafe extern "C" {
    fn trt_last_error() -> *const c_char;
    fn trt_init(dll_path: *const u16, log_level: c_int) -> c_int;
    fn trt_engine_load(data: *const c_void, size: usize, user_managed: c_int) -> *mut c_void;
    fn trt_engine_free(handle: *mut c_void);
    fn trt_num_io(handle: *mut c_void) -> c_int;
    fn trt_io_name(handle: *mut c_void, index: c_int) -> *const c_char;
    fn trt_io_is_input(handle: *mut c_void, name: *const c_char) -> c_int;
    fn trt_io_dtype(handle: *mut c_void, name: *const c_char) -> c_int;
    fn trt_profile_shape(handle: *mut c_void, name: *const c_char, which: c_int, dims: *mut i64, cap: c_int) -> c_int;
    fn trt_engine_shape(handle: *mut c_void, name: *const c_char, dims: *mut i64, cap: c_int) -> c_int;
    fn trt_set_input_shape(handle: *mut c_void, name: *const c_char, dims: *const i64, rank: c_int) -> c_int;
    fn trt_context_shape(handle: *mut c_void, name: *const c_char, dims: *mut i64, cap: c_int) -> c_int;
    fn trt_set_address(handle: *mut c_void, name: *const c_char, ptr: u64) -> c_int;
    fn trt_scratch_for_shapes(handle: *mut c_void) -> i64;
    fn trt_set_scratch(handle: *mut c_void, ptr: u64, size: i64);
    fn trt_engine_scratch_max(handle: *mut c_void) -> i64;
    fn trt_enqueue(handle: *mut c_void, stream: u64) -> c_int;
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(trt_last_error()).to_string_lossy().into_owned() }
}

fn check(code: c_int) -> Result<()> {
    if code == 0 { Ok(()) } else { Err(anyhow!(last_error())) }
}

/// Load nvinfer_11.dll and create the runtime (once per process).
pub fn init(dll: &Path, log_level: i32) -> Result<()> {
    if !dll.exists() {
        let tried: Vec<String> = crate::nvinfer_candidates().iter().map(|p| p.display().to_string()).collect();
        bail!("TensorRT（nvinfer_11.dll）が見つかりません。`kataribe-rs fetch-trt <フォルダ>` で取得して trt フォルダに置くか、KATARIBE_NVINFER で指定してください。探した場所：{}", tried.join(" / "));
    }
    let wide: Vec<u16> = dll.as_os_str().encode_wide_nul();
    check(unsafe { trt_init(wide.as_ptr(), log_level) }).context("TensorRT init")
}

trait EncodeWideNul {
    fn encode_wide_nul(&self) -> Vec<u16>;
}
impl EncodeWideNul for std::ffi::OsStr {
    fn encode_wide_nul(&self) -> Vec<u16> {
        use std::os::windows::ffi::OsStrExt;
        self.encode_wide().chain(std::iter::once(0)).collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    I8,
    I32,
    Bool,
    U8,
    Bf16,
    I64,
    Other(i32),
}

impl DType {
    fn from_raw(v: i32) -> Self {
        match v {
            0 => DType::F32,
            1 => DType::F16,
            2 => DType::I8,
            3 => DType::I32,
            4 => DType::Bool,
            5 => DType::U8,
            7 => DType::Bf16,
            8 => DType::I64,
            x => DType::Other(x),
        }
    }
    pub fn size(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::Bf16 => 2,
            DType::I8 | DType::Bool | DType::U8 => 1,
            DType::I64 => 8,
            DType::Other(_) => 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Io {
    pub name: String,
    pub cname: CString,
    pub input: bool,
    pub dtype: DType,
    pub engine_shape: Vec<i64>,
    pub profile: Option<[Vec<i64>; 3]>,
}

pub struct Engine {
    handle: *mut c_void,
    pub ios: Vec<Io>,
    pub user_managed: bool,
}

unsafe impl Send for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { trt_engine_free(self.handle) }
    }
}

fn dims(f: impl FnOnce(*mut i64, c_int) -> c_int) -> Option<Vec<i64>> {
    let mut buf = [0i64; 8];
    let n = f(buf.as_mut_ptr(), 8);
    if n < 0 { None } else { Some(buf[..n as usize].to_vec()) }
}

impl Engine {
    /// Deserialize a plan. The file is memory-mapped (no private copy of the whole plan on the heap: the
    /// pages come from the file cache) and unmapped right after (TensorRT copies what it keeps).
    pub fn load(path: &Path, user_managed: bool) -> Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("read {}", path.display()))?;
        let bytes = unsafe { memmap2::Mmap::map(&file) }.with_context(|| format!("map {}", path.display()))?;
        let handle = unsafe { trt_engine_load(bytes.as_ptr() as *const c_void, bytes.len(), user_managed as c_int) };
        drop(bytes);
        if handle.is_null() {
            bail!("load {}: {}", path.display(), last_error());
        }
        let n = unsafe { trt_num_io(handle) };
        let mut ios = Vec::new();
        for i in 0..n {
            let name = unsafe { CStr::from_ptr(trt_io_name(handle, i)) }.to_string_lossy().into_owned();
            let cname = CString::new(name.clone())?;
            let input = unsafe { trt_io_is_input(handle, cname.as_ptr()) } == 1;
            let dtype = DType::from_raw(unsafe { trt_io_dtype(handle, cname.as_ptr()) });
            let engine_shape = dims(|p, c| unsafe { trt_engine_shape(handle, cname.as_ptr(), p, c) }).unwrap_or_default();
            let profile = if input {
                let get = |w| dims(|p, c| unsafe { trt_profile_shape(handle, cname.as_ptr(), w, p, c) }).unwrap_or_default();
                Some([get(0), get(1), get(2)])
            } else {
                None
            };
            ios.push(Io { name, cname, input, dtype, engine_shape, profile });
        }
        Ok(Engine { handle, ios, user_managed })
    }

    pub fn io(&self, name: &str) -> Option<&Io> {
        self.ios.iter().find(|io| io.name == name)
    }

    fn cname(&self, name: &str) -> Result<&CString> {
        self.io(name).map(|io| &io.cname).ok_or_else(|| anyhow!("plan has no tensor {name}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.io(name).is_some()
    }

    pub fn set_input_shape(&self, name: &str, shape: &[i64]) -> Result<()> {
        let c = self.cname(name)?;
        check(unsafe { trt_set_input_shape(self.handle, c.as_ptr(), shape.as_ptr(), shape.len() as c_int) })
    }

    pub fn shape(&self, name: &str) -> Result<Vec<i64>> {
        let c = self.cname(name)?;
        dims(|p, cap| unsafe { trt_context_shape(self.handle, c.as_ptr(), p, cap) }).ok_or_else(|| anyhow!("no shape for {name}"))
    }

    pub fn set_address(&self, name: &str, ptr: u64) -> Result<()> {
        let c = self.cname(name)?;
        check(unsafe { trt_set_address(self.handle, c.as_ptr(), ptr) })
    }

    pub fn scratch_for_shapes(&self) -> i64 {
        unsafe { trt_scratch_for_shapes(self.handle) }
    }

    pub fn set_scratch(&self, ptr: u64, size: i64) {
        unsafe { trt_set_scratch(self.handle, ptr, size) }
    }

    pub fn scratch_max(&self) -> i64 {
        unsafe { trt_engine_scratch_max(self.handle) }
    }

    pub fn enqueue(&self, stream: u64) -> Result<()> {
        check(unsafe { trt_enqueue(self.handle, stream) })
    }

    /// Largest batch the profile of `name` allows (first axis, or `axis`).
    pub fn max_dim(&self, name: &str, axis: usize) -> Option<i64> {
        self.io(name).and_then(|io| io.profile.as_ref()).map(|p| p[2][axis])
    }
}

// ---------------------------------------------------------------- building plans from ONNX
unsafe extern "C" {
    fn trt_build_begin(parser_dll: *const u16, onnx: *const c_char, strongly_typed: c_int) -> *mut c_void;
    fn trt_build_profile(h: *mut c_void, name: *const c_char, mn: *const i64, opt: *const i64, mx: *const i64, rank: c_int) -> c_int;
    fn trt_build_num_inputs(h: *mut c_void) -> c_int;
    fn trt_build_input_name(h: *mut c_void, i: c_int) -> *const c_char;
    fn trt_build_input_dims(h: *mut c_void, i: c_int, dims: *mut i64, cap: c_int) -> c_int;
    fn trt_build_finish(h: *mut c_void, workspace: i64, opt_level: c_int, tf32: c_int, out: *const u16) -> c_int;
    fn trt_preload(path: *const u16) -> c_int;
}

/// Load the builder resources for this GPU (sm<major><minor>) and the PTX fallback before building.
pub fn preload_builder_resources(major: i32, minor: i32) -> Result<()> {
    let dir = crate::nvinfer_dll().parent().map(|p| p.to_path_buf()).unwrap_or_default();
    for name in [format!("nvinfer_builder_resource_sm{major}{minor}_11.dll"), "nvinfer_builder_resource_ptx_11.dll".to_string()] {
        let path = dir.join(&name);
        if path.exists() {
            let w = path.as_os_str().encode_wide_nul();
            check(unsafe { trt_preload(w.as_ptr()) }).with_context(|| name.clone())?;
        }
    }
    Ok(())
}

/// One input's (min, opt, max) shapes.
pub struct ProfileShape {
    pub name: String,
    pub min: Vec<i64>,
    pub opt: Vec<i64>,
    pub max: Vec<i64>,
}

/// Build a serialized plan from an ONNX file (the parser DLL sits next to nvinfer).
/// `profile(name, dims_from_onnx)` returns the (min, opt, max) for each dynamic input.
pub fn build_plan(onnx: &Path, out: &Path, strongly_typed: bool, tf32: bool, opt_level: i32, workspace: i64,
                  profile: &dyn Fn(&str, &[i64]) -> Option<ProfileShape>) -> Result<()> {
    let parser = crate::nvinfer_dll().with_file_name("nvonnxparser_11.dll");
    let pw = parser.as_os_str().encode_wide_nul();
    let onnx_c = CString::new(onnx.to_string_lossy().as_bytes())?;
    let h = unsafe { trt_build_begin(pw.as_ptr(), onnx_c.as_ptr(), strongly_typed as c_int) };
    if h.is_null() {
        bail!("{}", last_error());
    }
    let n = unsafe { trt_build_num_inputs(h) };
    for i in 0..n {
        let name = unsafe { CStr::from_ptr(trt_build_input_name(h, i)) }.to_string_lossy().into_owned();
        let d = dims(|p, c| unsafe { trt_build_input_dims(h, i, p, c) }).unwrap_or_default();
        let shape = if d.iter().all(|&x| x >= 0) {
            ProfileShape { name: name.clone(), min: d.clone(), opt: d.clone(), max: d.clone() }
        } else {
            profile(&name, &d).ok_or_else(|| anyhow!("no profile for dynamic input {name} {d:?}"))?
        };
        let c = CString::new(name)?;
        check(unsafe { trt_build_profile(h, c.as_ptr(), shape.min.as_ptr(), shape.opt.as_ptr(), shape.max.as_ptr(), shape.min.len() as c_int) })?;
    }
    let ow = out.as_os_str().encode_wide_nul();
    check(unsafe { trt_build_finish(h, workspace, opt_level, tf32 as c_int, ow.as_ptr()) })
}
