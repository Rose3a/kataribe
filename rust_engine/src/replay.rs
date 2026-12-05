//! Stage 1: replay a Python capture (same conditions, same initial noise) through the Rust
//! sampler + plans and compare every DiT call, the final latent and the waveform.
use crate::engine::{self, CfgSetup, Codec, Dit, DitStatic, LATENT_DIM, bf};
use crate::gpu::{DevBuf, Gpu, Pool, as_bytes};
use crate::tensors::Capture;
use anyhow::{Context, Result};
use serde_json::Value;
use std::path::Path;
use std::time::Instant;

pub const KV_NAMES: [&str; 11] = [
    "text_mask", "speaker_mask", "caption_mask", "rope_cos", "rope_sin", "kv_0", "kv_1", "kv_2", "kv_3", "kv_4", "kv_5",
];

fn load_static(gpu: &Gpu, cap: &Capture, b: usize, keep: &mut Vec<DevBuf>) -> Result<DitStatic> {
    let mut inputs = Vec::new();
    for name in KV_NAMES {
        let h = cap.get(&format!("b{b}.{name}"))?;
        let shape = h.shape.iter().map(|&d| d as i64).collect();
        let buf = gpu.upload(&h.data)?;
        inputs.push((name.to_string(), shape, buf.ptr(gpu)));
        keep.push(buf);
    }
    Ok(DitStatic { batch: b, inputs })
}

/// adaLN table (S, 12, 2, 3, 1280) expanded to (S, b, ...) like AdalnPrecompute.mod_for.
fn expand_table(table: &[u16], steps: usize, b: usize) -> Vec<u16> {
    let row = table.len() / steps;
    let mut out = Vec::with_capacity(table.len() * b);
    for s in 0..steps {
        for _ in 0..b {
            out.extend_from_slice(&table[s * row..(s + 1) * row]);
        }
    }
    out
}

struct Diff {
    max_abs: f32,
    mismatched: usize,
    n: usize,
}

fn diff_bf16(a: &[u16], b: &[u16]) -> Diff {
    let mut d = Diff { max_abs: 0.0, mismatched: 0, n: a.len().min(b.len()) };
    for (x, y) in a.iter().zip(b) {
        if x != y {
            d.mismatched += 1;
            d.max_abs = d.max_abs.max((bf(*x) - bf(*y)).abs());
        }
    }
    d
}

pub fn run(dir: &Path, dit_path: &Path, codec_path: &Path, repeat: usize) -> Result<()> {
    let t_start = Instant::now();
    let gpu = Gpu::new()?;
    crate::trt::init(&crate::nvinfer_dll(), 2)?;
    let t_init = t_start.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let mut dit = Dit::load(dit_path)?;
    let t_dit = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let mut codec = Codec::load(codec_path, 1920)?;
    let mut scratch = Pool::default();
    let t_codec = t0.elapsed().as_secs_f64();
    println!("startup: cuda+trt init {:.2}s, DiT plan {:.2}s, codec plan {:.2}s, total {:.2}s",
             t_init, t_dit, t_codec, t_start.elapsed().as_secs_f64());

    let mut i = 0;
    while dir.join(format!("line{i}.safetensors")).exists() {
        let cap = Capture::open(&dir.join(format!("line{i}.safetensors")))?;
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("line{i}.json")))?)?;
        let steps = meta["num_steps"].as_u64().context("num_steps")? as usize;
        let t_len = meta["sequence_length"].as_u64().context("sequence_length")? as usize;
        let latent_steps = meta["latent_steps"].as_u64().unwrap_or(t_len as u64) as usize;
        let rate = meta["sample_rate"].as_u64().unwrap_or(48000) as usize;
        let calls: Vec<usize> = meta["calls"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let cfg_b = calls[0];
        // independent CFG: cond, then text / speaker / caption in that order when enabled
        let mut scales = Vec::new();
        let enc_speaker = cap.get("enc.speaker_mask").map(|h| h.data.iter().any(|&v| v != 0)).unwrap_or(false);
        let enc_caption = cap.get("enc.caption_mask").map(|h| h.data.iter().any(|&v| v != 0)).unwrap_or(false);
        if meta["cfg_scale_text"].as_f64().unwrap() > 0.0 { scales.push(meta["cfg_scale_text"].as_f64().unwrap() as f32); }
        if meta["cfg_scale_speaker"].as_f64().unwrap() > 0.0 && enc_speaker { scales.push(meta["cfg_scale_speaker"].as_f64().unwrap() as f32); }
        if meta["cfg_scale_caption"].as_f64().unwrap() > 0.0 && enc_caption { scales.push(meta["cfg_scale_caption"].as_f64().unwrap() as f32); }
        assert_eq!(scales.len() + 1, cfg_b, "CFG branches do not match the capture");
        let cfg = CfgSetup {
            scales,
            cfg_min_t: meta["cfg_min_t"].as_f64().unwrap(),
            cfg_max_t: meta["cfg_max_t"].as_f64().unwrap(),
            cfg_zero_star: meta.get("use_cfg_zero_star").and_then(|v| v.as_bool()).unwrap_or(false),
            cfg_zero_init_steps: meta.get("cfg_zero_init_steps").and_then(|v| v.as_u64()).unwrap_or(1) as usize,
        };

        let mut keep = Vec::new();
        let cfg_static = load_static(&gpu, &cap, cfg_b, &mut keep)?;
        let cond_static = load_static(&gpu, &cap, 1, &mut keep)?;
        let table = cap.get("adaln_table")?.u16s();
        let wide = gpu.upload(as_bytes(&expand_table(&table, steps, cfg_b)))?;
        let narrow = gpu.upload(as_bytes(&table))?;
        let row_bytes = table.len() / steps * 2;
        let (wp, np) = (wide.ptr(&gpu), narrow.ptr(&gpu));
        let mod_ptr = |s: usize, b: usize| if b == 1 { np + (s * row_bytes) as u64 } else { wp + (s * row_bytes * b) as u64 };
        let t_schedule = cap.get("t_schedule")?.f32s();
        let x0 = cap.get("call0.x")?.u16s();
        let x_init = &x0[..t_len * LATENT_DIM];

        let mut timings = Vec::new();
        for r in 0..repeat.max(1) {
            let mut call_diffs: Vec<Diff> = Vec::new();
            let mut k = 0usize;
            let t_line = Instant::now();
            let mut outs: Vec<Vec<u16>> = Vec::new();
            let (z, stats) = engine::sample(&gpu, &mut dit, x_init, t_len, &t_schedule, &cfg, std::slice::from_ref(&cfg_static),
                                            &cond_static, &mod_ptr, &mut scratch, |_i, d, g| {
                if r == 0 {
                    outs.push(d.last_v(g)?);
                }
                Ok(engine::Ctl::Continue)
            })?;
            let z = z.unwrap();
            for (k, out) in outs.iter().enumerate() {
                if let Ok(want) = cap.get(&format!("call{k}.v")) {
                    call_diffs.push(diff_bf16(out, &want.u16s()));
                }
            }
            let _ = &mut k;
            let post = engine::post_process(&gpu, &mut codec, &z, latent_steps, latent_steps * 1920, rate, Some(0.3), None,
                                            &mut scratch, engine::DecodeMode { sink: None, chunk_frames: None })?;
            let line_ms = t_line.elapsed().as_secs_f64() * 1e3;
            timings.push((stats.total_ms, stats.plan_ms, post.trim_ms, post.decode_ms, line_ms));
            if r == 0 {
                let first_bad = call_diffs.iter().position(|d| d.mismatched > 0);
                let zd = diff_bf16(&z, &cap.get("z")?.u16s());
                let want_audio = cap.get("audio")?.f32s();
                let max_audio = post.audio.iter().zip(&want_audio).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                println!("line{i}: frames={} calls={:?}", post.frames, stats.calls);
                println!("  DiT calls identical: {}/{} (first diff at {:?}, max |dv|={:.3e})",
                         call_diffs.iter().filter(|d| d.mismatched == 0).count(), call_diffs.len(), first_bad,
                         call_diffs.iter().map(|d| d.max_abs).fold(0f32, f32::max));
                println!("  z: {}/{} elements differ (max {:.3e})", zd.mismatched, zd.n, zd.max_abs);
                println!("  audio: {} vs {} samples, max |diff| {:.3e}, trim head/tail {}/{} (python {}/{})",
                         post.audio.len(), want_audio.len(), max_audio, post.head_cut, post.tail_cut,
                         meta["edge_head"], meta["edge_tail"]);
                engine::write_wav(&crate::out_dir(dir).join(format!("line{i}.rs.wav")), &post.audio, rate)?;
            }
        }
        let warm = if timings.len() > 1 { &timings[1..] } else { &timings[..] };
        let med = |f: fn(&(f64, f64, f64, f64, f64)) -> f64| {
            let mut v: Vec<f64> = warm.iter().map(f).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        println!("  time (median of {} warm runs): sample {:.1} ms (plan {:.1}), tail-trim {:.1} ms, decode {:.1} ms, line {:.1} ms",
                 warm.len(), med(|t| t.0), med(|t| t.1), med(|t| t.2), med(|t| t.3), med(|t| t.4));
        i += 1;
    }
    let (free, total) = gpu.mem_info()?;
    println!("device memory in use (whole GPU): {:.0} MB of {:.0} MB", (total - free) as f64 / 1048576.0, total as f64 / 1048576.0);
    Ok(())
}
