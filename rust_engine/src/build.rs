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

/// Whether the CUDA GPU natively supports hardware FP8 (Ada Lovelace SM 8.9 and newer).
pub fn gpu_supports_fp8(major: i32, minor: i32) -> bool {
    (major, minor) >= (8, 9)
}

fn dit_profile(n: &str, d: &[i64]) -> Option<ProfileShape> {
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
}

/// (strongly typed, TF32 allowed, TRT builder optimization level, profile)
fn spec(stem: &str) -> Option<(bool, bool, i32, fn(&str, &[i64]) -> Option<ProfileShape>)> {
    Some(match stem {
        "text" | "dur" | "caption" => (true, true, 3, |_, _| None),
        // text encoder for any length 8..256 (ids/mask (1, L)); output (1, L, 512)
        "text_dyn" => (true, true, 3, |n, _| p(n, &[1, 8], &[1, 32], &[1, 256])),
        "kv" => (true, true, 3, |n, _| match n {
            "text_state" => p(n, &[1, 1, 512], &[3, 48, 512], &[3, 256, 512]),
            "speaker_state" => p(n, &[1, 1, 768], &[3, 16, 768], &[3, 192, 768]),
            "caption_state" => p(n, &[1, 1, 512], &[3, 1, 512], &[3, 512, 512]),
            _ => None,
        }),
        "adaln" => (true, true, 3, |n, _| p(n, &[1], &[16], &[64])),
        "prefix" | "speaker" => (true, true, 3, |n, d| match n {
            "latent" => p(n, &[1, 4, 32], &[1, 200, 32], &[1, 2048, 32]),
            "enc_rope" | "prefix_rope" => p(n, &[1, d[1], d[2]], &[50, d[1], d[2]], &[512, d[1], d[2]]),
            _ => None,
        }),
        "watermark" => (true, true, 3, |n, d| p(n, &[1, 1, d[2], 1], &[1, 1, d[2], 220], &[1, 1, d[2], 700])),
        "codec_encoder" => (false, false, 3, |n, _| p(n, &[1, 1, 1920], &[1, 1, 1920 * 250], &[1, 1, 1920 * 780])),
        // 2D FP16 codecs (w768-48k, and the full one since trt_codec.FULL_PRECISION): level 5 fuses the Snake ops
        // into single kernels (w768 ~2.5x, full ~1.3x faster). A 1-D full ONNX from an older export also builds fine.
        "codec_decoder_w768_48k" | "codec_decoder" => (true, true, 5, |n, _| p(n, &[1, 1, 32], &[1, 200, 32], &[1, 750, 32])),
        "codec_decoder_w384_48k" => (true, true, 3, |n, _| p(n, &[1, 1, 32], &[1, 200, 32], &[1, 750, 32])),
        "dit" | "dit_fp8" => (true, true, 3, dit_profile),
        // Irodori-TTS v5 (tools/export_v5_model.py): everything around the DiT, whose plan is the Python engine's.
        "v5_text" => (true, true, 3, |n, _| p(n, &[1, 2], &[1, 64], &[1, 1024])),
        "v5_caption" => (true, true, 3, |n, _| p(n, &[1, 2], &[1, 32], &[1, 512])),
        "v5_dur" => (true, true, 3, |n, d| match n {
            "text_state" => p(n, &[1, 1, d[2]], &[1, 64, d[2]], &[1, 1024, d[2]]),
            _ => None,
        }),
        "v5_kv_text" => (true, true, 3, |n, d| p(n, &[1, 1, d[2]], &[1, 64, d[2]], &[2, 1024, d[2]])),
        "v5_kv_speaker" => (true, true, 3, |n, d| p(n, &[1, 1, d[2]], &[1, 16, d[2]], &[1, 512, d[2]])),
        "v5_kv_voice" | "v5_kv_style" => (true, true, 3, |n, d| p(n, &[1, 1, d[2]], &[1, 32, d[2]], &[1, 512, d[2]])),
        "v5_prefix" | "v5_speaker" => (true, true, 3, |n, d| match n {
            "patched" => p(n, &[1, 1, d[2]], &[1, 64, d[2]], &[1, 512, d[2]]),
            "patch_mask" => p(n, &[1, 1], &[1, 64], &[1, 512]),
            _ => None,
        }),
        "v5_adaln" => (true, true, 3, |n, _| p(n, &[1], &[16], &[80])),
        _ => return None,
    })
}

pub fn run(onnx_dir: &Path, out_dir: &Path, only: Option<&str>) -> Result<()> {
    let gpu = crate::gpu::Gpu::new()?;
    crate::trt::init(&crate::nvinfer_dll(), 2)?;
    use cudarc::driver::sys::CUdevice_attribute as A;
    let major = gpu.cuda().ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
    let minor = gpu.cuda().ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
    let fp8_ok = gpu_supports_fp8(major, minor)
        && std::env::var("KATARIBE_FP8").map(|v| v != "0").unwrap_or(true);
    let has_dit_fp8 = onnx_dir.join("dit_fp8.onnx").exists();
    let explicit_dit_fp8 = only.map(|o| o.split(',').any(|s| s == "dit_fp8")).unwrap_or(false);
    crate::trt::preload_builder_resources(major, minor)?;
    std::fs::create_dir_all(out_dir)?;
    let mut entries: Vec<_> = std::fs::read_dir(onnx_dir)?.flatten().map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "onnx").unwrap_or(false)).collect();
    entries.sort();
    for onnx in entries {
        let stem = onnx.file_stem().unwrap().to_string_lossy().into_owned();
        // When both dit.onnx and dit_fp8.onnx are shipped, pick dit_fp8.onnx -> dit.plan on SM 8.9+ (Ada/Blackwell)
        // and dit.onnx -> dit.plan on SM < 8.9 (Ampere), unless the caller explicitly asked for "dit_fp8".
        if !explicit_dit_fp8 && stem == "dit_fp8" {
            continue;
        }
        if only.map(|o| !o.split(',').any(|s| s == stem)).unwrap_or(false) {
            continue;
        }
        let Some((strong, tf32, opt_level, profile)) = spec(&stem) else {
            println!("skip {stem}: no build spec");
            continue;
        };
        let use_fp8_for_dit = stem == "dit" && fp8_ok && has_dit_fp8;
        let src = if use_fp8_for_dit { onnx_dir.join("dit_fp8.onnx") } else { onnx };
        let out = out_dir.join(format!("{stem}.plan"));
        let t = Instant::now();
        let workspace = if stem == "dit" || stem == "dit_fp8" { 4i64 << 30 } else { 2i64 << 30 };
        build_plan(&src, &out, strong, tf32, opt_level, workspace, &profile)?;
        let tag = if use_fp8_for_dit {
            format!("{stem} (FP8, SM {major}.{minor})")
        } else if opt_level != 3 {
            format!("{stem} (opt={opt_level})")
        } else {
            stem
        };
        println!("{tag}: {:.1}s, {:.0} MB", t.elapsed().as_secs_f64(), std::fs::metadata(&out)?.len() as f64 / 1048576.0);
    }
    Ok(())
}

/// The codec decoder plan for the server: `codec` when it exists, else built once from `<stem>.onnx`
/// (next to the plans, or in the engine's own plans folder) into `<plans>/<stem>.plan`.
/// Without either, say what is missing instead of failing later with a file error.
pub fn ensure_codec_variant(plans: &Path, codec: &Path, variant: &str) -> Result<std::path::PathBuf> {
    if codec.exists() {
        return Ok(codec.to_path_buf());
    }
    let stem = crate::codec_plan_stem(variant);
    let onnx_name = format!("{stem}.onnx");
    let onnx_dir = [plans.to_path_buf(), crate::rust_dir().join("plans")].into_iter()
        .find(|d| d.join(&onnx_name).exists());
    if let Some(onnx_dir) = onnx_dir {
        eprintln!("[rust-engine] {stem}.plan がないため、{onnx_name} から作ります（初回だけ、数十秒〜数分）");
        let out = plans.join(format!("{stem}.plan"));
        run(&onnx_dir, plans, Some(stem))?;
        if !out.exists() {
            anyhow::bail!("{stem}.plan を作れませんでした");
        }
        return Ok(out);
    }
    // Fallback to the generic codec_decoder.onnx when a distilled variant is requested but only full ONNX is present.
    if stem != "codec_decoder" {
        let fallback_plan = plans.join("codec_decoder.plan");
        if fallback_plan.exists() {
            return Ok(fallback_plan);
        }
        let fallback_onnx = [plans.to_path_buf(), crate::rust_dir().join("plans")].into_iter()
            .find(|d| d.join("codec_decoder.onnx").exists());
        if let Some(onnx_dir) = fallback_onnx {
            eprintln!("[rust-engine] {stem}.plan がないため、codec_decoder.onnx から作ります（初回だけ、数十秒〜数分）");
            run(&onnx_dir, plans, Some("codec_decoder"))?;
            if fallback_plan.exists() {
                return Ok(fallback_plan);
            }
        }
    }
    anyhow::bail!("音声デコーダの plan（{stem}.plan）がありません。{} に {stem}.plan を置くか、作る材料の {onnx_name} を置いてください（起動時に plan を作ります）。Python 版の .cache/trt-codec 内の codec_fp16.plan があればそれも使えます", plans.display());
}

pub fn ensure_codec(plans: &Path, codec: &Path) -> Result<std::path::PathBuf> {
    ensure_codec_variant(plans, codec, &crate::codec_decoder_env())
}

#[cfg(test)]
mod fp8_build_tests {
    use super::*;

    #[test]
    fn fp8_capability_gate_matches_ada_and_newer() {
        assert!(!gpu_supports_fp8(7, 5)); // Turing
        assert!(!gpu_supports_fp8(8, 0)); // Ampere A100
        assert!(!gpu_supports_fp8(8, 6)); // Ampere RTX 30
        assert!(gpu_supports_fp8(8, 9));  // Ada RTX 40 / L4 / L40S
        assert!(gpu_supports_fp8(9, 0));  // Hopper H100
        assert!(gpu_supports_fp8(10, 0)); // Blackwell B200
        assert!(gpu_supports_fp8(12, 0)); // Blackwell RTX 50 / RTX PRO 6000
    }

    #[test]
    fn dit_fp8_spec_is_strongly_typed() {
        let (strong, tf32, opt_level, _) = spec("dit_fp8").expect("dit_fp8 build spec");
        assert!(strong);
        assert!(tf32);
        assert_eq!(opt_level, 3);
    }

    #[test]
    fn distilled_codec_specs_use_expected_opt_levels() {
        let (s768, t768, opt768, _) = spec("codec_decoder_w768_48k").expect("w768 spec");
        assert!(s768 && t768 && opt768 == 5);
        let (s384, t384, opt384, _) = spec("codec_decoder_w384_48k").expect("w384 spec");
        assert!(s384 && t384 && opt384 == 3);
        // the full codec is exported in 2-D too (trt_codec.FULL_PRECISION): level 5
        let (sf, tf, optf, _) = spec("codec_decoder").expect("full spec");
        assert!(sf && tf && optf == 5);
    }
}
