//! `build-plans ONNX_DIR OUT_DIR`: make the GPU-specific TensorRT plans on the user's PC from the
//! shipped ONNX files (no PyTorch). Shapes follow the Python builds (export_encoders.py,
//! export_watermark.py, export_codec_encoder.py, bf16-fallback/fallback_bf16.py, trt_codec.py).
use crate::trt::{ProfileShape, build_plan};
use anyhow::Result;
use std::path::Path;
use std::time::Instant;

fn p(name: &str, min: &[i64], opt: &[i64], max: &[i64]) -> Option<ProfileShape> {
    Some(ProfileShape { name: name.into(), min: min.into(), opt: opt.into(), max: max.into() })
}

/// (file stem, strongly typed, TF32 allowed, profile)
fn spec(stem: &str) -> Option<(bool, bool, fn(&str, &[i64]) -> Option<ProfileShape>)> {
    Some(match stem {
        "text" | "dur" | "caption" => (true, true, |_, _| None),
        // text encoder for any length 8..256 (ids/mask (1, L)); output (1, L, 512)
        "text_dyn" => (true, true, |n, _| p(n, &[1, 8], &[1, 32], &[1, 256])),
        "kv" => (true, true, |n, _| match n {
            "text_state" => p(n, &[1, 1, 512], &[3, 48, 512], &[3, 256, 512]),
            "speaker_state" => p(n, &[1, 1, 768], &[3, 16, 768], &[3, 192, 768]),
            "caption_state" => p(n, &[1, 1, 512], &[3, 1, 512], &[3, 512, 512]),
            _ => None,
        }),
        "adaln" => (true, true, |n, _| p(n, &[1], &[16], &[64])),
        "prefix" | "speaker" => (true, true, |n, d| match n {
            "latent" => p(n, &[1, 4, 32], &[1, 200, 32], &[1, 2048, 32]),
            "enc_rope" | "prefix_rope" => p(n, &[1, d[1], d[2]], &[50, d[1], d[2]], &[512, d[1], d[2]]),
            _ => None,
        }),
        "watermark" => (true, true, |n, d| p(n, &[1, 1, d[2], 1], &[1, 1, d[2], 220], &[1, 1, d[2], 700])),
        "codec_encoder" => (false, false, |n, _| p(n, &[1, 1, 1920], &[1, 1, 1920 * 250], &[1, 1, 1920 * 780])),
        "codec_decoder" => (true, true, |n, _| p(n, &[1, 1, 32], &[1, 200, 32], &[1, 750, 32])),
        "dit" => (true, true, |n, d| {
            let (b_lo, b_opt, b_hi) = (1, 3, 3);
            match n {
                "x" => p(n, &[b_lo, 1, 32], &[b_opt, 200, 32], &[b_hi, 750, 32]),
                "t" => p(n, &[b_lo, d[1], d[2], d[3], d[4]], &[b_opt, d[1], d[2], d[3], d[4]], &[b_hi, d[1], d[2], d[3], d[4]]),
                "delta_t" => p(n, &[b_lo], &[b_opt], &[b_hi]),
                "text_mask" => p(n, &[b_lo, 1], &[b_opt, 48], &[b_hi, 256]),
                "speaker_mask" => p(n, &[b_lo, 1], &[b_opt, 16], &[b_hi, 192]),
                "caption_mask" => p(n, &[b_lo, 1], &[b_opt, 1], &[b_hi, 512]),
                "rope_cos" | "rope_sin" => p(n, &[1, 32], &[200, 32], &[750, 32]),
                "kv_0" | "kv_1" => p(n, &[12, b_lo, 1, 20, 64], &[12, b_opt, 48, 20, 64], &[12, b_hi, 256, 20, 64]),
                "kv_2" | "kv_3" => p(n, &[12, b_lo, 1, 20, 64], &[12, b_opt, 16, 20, 64], &[12, b_hi, 192, 20, 64]),
                "kv_4" | "kv_5" => p(n, &[12, b_lo, 1, 20, 64], &[12, b_opt, 1, 20, 64], &[12, b_hi, 512, 20, 64]),
                _ => None,
            }
        }),
        _ => return None,
    })
}

pub fn run(onnx_dir: &Path, out_dir: &Path, only: Option<&str>) -> Result<()> {
    let gpu = crate::gpu::Gpu::new()?;
    crate::trt::init(&crate::nvinfer_dll(), 2)?;
    use cudarc::driver::sys::CUdevice_attribute as A;
    let major = gpu.cuda().ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
    let minor = gpu.cuda().ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
    crate::trt::preload_builder_resources(major, minor)?;
    std::fs::create_dir_all(out_dir)?;
    let mut entries: Vec<_> = std::fs::read_dir(onnx_dir)?.flatten().map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "onnx").unwrap_or(false)).collect();
    entries.sort();
    for onnx in entries {
        let stem = onnx.file_stem().unwrap().to_string_lossy().into_owned();
        if only.map(|o| !o.split(',').any(|s| s == stem)).unwrap_or(false) {
            continue;
        }
        let Some((strong, tf32, profile)) = spec(&stem) else {
            println!("skip {stem}: no build spec");
            continue;
        };
        let out = out_dir.join(format!("{stem}.plan"));
        let t = Instant::now();
        let workspace = if stem == "dit" { 4i64 << 30 } else { 2i64 << 30 };
        build_plan(&onnx, &out, strong, tf32, workspace, &profile)?;
        println!("{stem}: {:.1}s, {:.0} MB", t.elapsed().as_secs_f64(), std::fs::metadata(&out)?.len() as f64 / 1048576.0);
    }
    Ok(())
}

/// The codec decoder plan for the server: `codec` when it exists, else built once from `codec_decoder.onnx`
/// (next to the plans, or in the engine's own plans folder) into `<plans>/codec_decoder.plan`.
/// Without either, say what is missing instead of failing later with a file error.
pub fn ensure_codec(plans: &Path, codec: &Path) -> Result<std::path::PathBuf> {
    if codec.exists() {
        return Ok(codec.to_path_buf());
    }
    let onnx_dir = [plans.to_path_buf(), crate::rust_dir().join("plans")].into_iter()
        .find(|d| d.join("codec_decoder.onnx").exists());
    let Some(onnx_dir) = onnx_dir else {
        anyhow::bail!("音声デコーダの plan（codec_decoder.plan）がありません。{} に codec_decoder.plan を置くか、作る材料の codec_decoder.onnx を置いてください（起動時に plan を作ります）。Python 版の .cache/trt-codec 内の codec_fp16.plan があればそれも使えます", plans.display());
    };
    eprintln!("[rust-engine] codec_decoder.plan がないため、codec_decoder.onnx から作ります（初回だけ、数十秒〜数分）");
    let out = plans.join("codec_decoder.plan");
    run(&onnx_dir, plans, Some("codec_decoder"))?;
    if !out.exists() {
        anyhow::bail!("codec_decoder.plan を作れませんでした");
    }
    Ok(out)
}
