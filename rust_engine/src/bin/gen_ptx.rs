//! Development-time tool: compile kernels/*.cu to PTX with NVRTC (the copy that ships with torch is enough).
//! The engine embeds the PTX, so NVRTC is not needed at run time.
//!     PATH=<dir with nvrtc64_12.dll>:$PATH cargo run --release --bin gen_ptx
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

fn main() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().map(|e| e == "cu").unwrap_or(false) {
            let src = std::fs::read_to_string(&path).unwrap();
            // the defaults nvcc uses for torch's kernels: fmad on, precise sqrt/div, no ftz, no fast-math
            let opts = CompileOptions {
                arch: Some("compute_75"),
                fmad: Some(true),
                ftz: Some(false),
                prec_sqrt: Some(true),
                prec_div: Some(true),
                use_fast_math: Some(false),
                ..Default::default()
            };
            let ptx = compile_ptx_with_opts(&src, opts).unwrap_or_else(|e| panic!("{}: {e:?}", path.display()));
            let out = path.with_extension("ptx");
            std::fs::write(&out, ptx.to_src()).unwrap();
            println!("{} -> {}", path.display(), out.display());
        }
    }
}
