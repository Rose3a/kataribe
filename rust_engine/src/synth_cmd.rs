//! `synth`: whole lines in Rust, compared with a Python capture and timed.
//! Front-end inputs (token ids, edge marks, last-token flag, speaker embedding, the previous line's
//! latent for continued lines) come from the capture; everything after that runs here.
//! The initial noise is Rust's own torch-compatible generator. Prints MARK lines for tools/measure.py.
use crate::engine::{LATENT_DIM, bf, write_wav};
use crate::pipeline::{Caption, Pipeline, Prefix, Request, Speaker, Tokens};
use crate::tensors::Capture;
use anyhow::{Context, Result};
use serde_json::Value;
use std::path::Path;
use std::time::{Duration, Instant};

fn mark(name: &str) {
    println!("MARK {name}");
    std::thread::sleep(Duration::from_secs(3));
}

pub fn rel(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let (mut e, mut r) = (0f64, 0f64);
    for i in 0..n {
        let d = (a[i] - b[i]) as f64;
        e += d * d;
        r += (b[i] as f64) * (b[i] as f64);
    }
    (e / r.max(1e-30)).sqrt()
}

pub struct Line {
    pub req: Request,
    pub want_frames: usize,
    pub want_z: Vec<f32>,
    pub want_audio: Vec<f32>,
    pub want_length_check: String,
    pub text: String,
}

pub fn load_line(dir: &Path, i: usize) -> Result<Line> {
    let cap = Capture::open(&dir.join(format!("line{i}.safetensors")))?;
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("line{i}.json")))?)?;
    let f = |k: &str| meta[k].as_f64().with_context(|| k.to_string());
    let prefix = if cap.has("prefix_latent") {
        Some(Prefix {
            latent: cap.get("prefix_latent")?.f32s(),
            tail_seconds: f("prefix_tail_seconds")?,
            lead_frames: meta["prefix_lead_frames"].as_u64().unwrap_or(20) as usize,
            seconds: f("prefix_seconds").unwrap_or(15.0),
            gap_scale: 1.0,
            gap_max: None,
        })
    } else {
        None
    };
    let lc = meta["length_check"].as_str().unwrap_or("off").to_string();
    let req = Request {
        tokens: Tokens { ids: cap.get("text_ids")?.i64s(), mask: cap.get("text_mask_ids")?.data,
                         edge_mask: cap.get("dur.in.edge_mask")?.data },
        lookahead_line: if cap.has("line_ids") && cap.has("line_edge_mask") {
            Some(Tokens { ids: cap.get("line_ids")?.i64s(), mask: cap.get("line_mask")?.data,
                          edge_mask: cap.get("line_edge_mask")?.data })
        } else {
            None
        },
        last_token_is_punct: meta["last_token_is_punct"].as_bool().unwrap_or(true),
        duration_features: cap.get("dur.in.duration_features").map(|h| h.f32s()).unwrap_or_default(),
        edge_cap_frames: cap.get("dur.in.edge_cap_frames").ok().map(|h| h.f32s()[0]),
        speaker: if cap.has("enc.speaker_override") {
            Some(Speaker::Embedding(cap.get("enc.speaker_override")?.u16s()))
        } else if cap.has("ref_latent") && cap.get("ref_mask")?.data.iter().any(|&m| m != 0) {
            Some(Speaker::Latent(cap.get("ref_latent")?.f32s()))
        } else {
            None
        },
        reference_strength: 1.0,
        caption: match (cap.get("caption_ids"), cap.get("caption_mask_ids")) {
            (Ok(ids), Ok(mask)) if mask.data.iter().any(|&m| m != 0) =>
                Some(Caption { ids: ids.i64s(), mask: mask.data, strength: 1.0 }),
            _ => None,
        },
        cfg_caption: f("cfg_scale_caption")? as f32,
        steps: meta["num_steps"].as_u64().unwrap() as usize,
        cfg_text: f("cfg_scale_text")? as f32,
        cfg_speaker: f("cfg_scale_speaker")? as f32,
        cfg_min_t: f("cfg_min_t")?,
        cfg_max_t: f("cfg_max_t")?,
        sway: f("sway_coeff")? as f32,
        duration_scale: 1.0,
        seconds: None,
        noise: None,
        seed: meta["seed"].as_u64().unwrap_or(11),
        tail_silence_max: Some(0.3),
        prefix,
        watermark: meta.get("reference_wav").and_then(|v| v.as_str()).is_some(),
        length_check: lc != "off" && lc != "skipped" || meta["length_check_log"].as_array().map(|a| !a.is_empty()).unwrap_or(false),
    };
    Ok(Line {
        req,
        want_frames: meta["sequence_length"].as_u64().unwrap_or(0) as usize,
        want_z: cap.get("z")?.f32s(),
        want_audio: cap.get("audio")?.f32s(),
        want_length_check: format!("{} {} {}", lc, meta["length_check_log"], meta["lookahead"]),
        text: meta["text"].as_str().unwrap_or("").to_string(),
    })
}

pub fn load_lines(dir: &Path) -> Result<Vec<Line>> {
    let mut lines = Vec::new();
    let mut i = 0;
    while dir.join(format!("line{i}.safetensors")).exists() {
        lines.push(load_line(dir, i)?);
        i += 1;
    }
    Ok(lines)
}

pub fn run(dir: &Path, plans: &Path, dit: &Path, codec: &Path, repeat: usize, chain: bool) -> Result<()> {
    let t0 = Instant::now();
    let mut p = Pipeline::load(plans, dit, codec)?;
    let startup = t0.elapsed().as_secs_f64();
    let parts: Vec<String> = p.load_times.iter().map(|(n, s)| format!("{n} {s:.2}s")).collect();
    println!("startup: {} -> ready {startup:.2}s", parts.join(", "));
    mark("loaded");

    let lines = load_lines(dir)?;
    let t = Instant::now();
    p.synth(&lines[0].req)?;
    println!("first line after load: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    if repeat > 1 {
        for _ in 0..2 {
            for l in &lines {
                p.synth(&l.req)?;
            }
        }
    }
    mark("warm");

    let mut summary = Vec::new();
    let mut prev_kept: Option<Vec<f32>> = None;
    for (i, l) in lines.iter().enumerate() {
        let mut req = l.req.clone();
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("line{i}.json")))?)?;
        if let Some(path) = meta.get("reference_wav").and_then(|v| v.as_str()) {
            // encode the reference file itself (codec encoder plan), not Python's latent
            let raw = std::fs::read(path)?;
            req.speaker = Some(Speaker::Latent(p.encode_reference(&raw)?));
        }
        if chain {
            // continue from Rust's own previous line instead of the captured Python latent
            if let (Some(pre), Some(kept)) = (req.prefix.as_mut(), prev_kept.as_ref()) {
                pre.latent = kept.clone();
            }
        }
        let mut rows = Vec::new();
        let mut first = None;
        for _ in 0..repeat.max(1) {
            let t = Instant::now();
            let out = p.synth(&req)?;
            rows.push((t.elapsed().as_secs_f64() * 1e3, out.times.clone()));
            if first.is_none() {
                first = Some(out);
            }
        }
        let out = first.unwrap();
        prev_kept = Some(out.kept_latent.clone());
        let med = |f: &dyn Fn(&(f64, crate::pipeline::Times)) -> f64| {
            let mut v: Vec<f64> = rows.iter().map(f).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let z: Vec<f32> = out.z.iter().map(|&v| bf(v)).collect();
        let z_rel = if z.len() == l.want_z.len() { rel(&z, &l.want_z) } else { f64::NAN };
        let audio_rel = if out.audio.len() == l.want_audio.len() { rel(&out.audio, &l.want_audio) } else { f64::NAN };
        println!("line{i}: {} frames {} (python {}), audio {} vs {} samples, prefix {}, passes {}",
                 l.text.chars().take(20).collect::<String>(), out.z.len() / LATENT_DIM, l.want_frames,
                 out.audio.len(), l.want_audio.len(), req.prefix.is_some(), out.times.passes);
        println!("  length check: rust [{}] python [{}]", out.length_check, l.want_length_check);
        println!("  vs python: z rel {z_rel:.4}, audio rel {audio_rel:.4}");
        println!("  time (median of {}): text {:.1}, dur {:.1}, kv {:.1}, adaln {:.1}, sample {:.1} (plan {:.1}), trim {:.1}, decode {:.1}, total {:.1} ms",
                 rows.len(), med(&|r| r.1.text), med(&|r| r.1.dur), med(&|r| r.1.kv), med(&|r| r.1.adaln),
                 med(&|r| r.1.sample), med(&|r| r.1.plan), med(&|r| r.1.trim), med(&|r| r.1.decode), med(&|r| r.0));
        write_wav(&crate::out_dir(dir).join(format!("line{i}.rs{}.wav", if chain { ".chain" } else { "" })), &out.audio, 48000)?;
        if std::env::var_os("KATARIBE_OUT_DIR").is_some() {
            // raw outputs so two builds can be compared bit for bit (tools/compare_raw.py)
            let o = crate::out_dir(dir);
            let tag = if chain { ".chain" } else { "" };
            std::fs::write(o.join(format!("line{i}{tag}.audio.f32")), crate::gpu::as_bytes(&out.audio))?;
            std::fs::write(o.join(format!("line{i}{tag}.z.bf16")), crate::gpu::as_bytes(&out.z))?;
            std::fs::write(o.join(format!("line{i}{tag}.kept.f32")), crate::gpu::as_bytes(&out.kept_latent))?;
        }
        summary.push(serde_json::json!({
            "line": i, "frames": out.z.len() / LATENT_DIM, "python_frames": l.want_frames, "wall_ms": med(&|r| r.0),
            "text": med(&|r| r.1.text), "dur": med(&|r| r.1.dur), "kv": med(&|r| r.1.kv), "adaln": med(&|r| r.1.adaln),
            "sample": med(&|r| r.1.sample), "plan": med(&|r| r.1.plan), "trim": med(&|r| r.1.trim),
            "decode": med(&|r| r.1.decode), "z_rel": z_rel, "audio_rel": audio_rel, "audio_s": out.audio.len() as f64 / 48000.0,
            "length_check": out.length_check,
        }));
    }
    let (free, total) = p.gpu.mem_info()?;
    println!("whole-GPU memory in use after the runs: {:.0} MB (pools: scratch {:.0} MB, buffers {:.0} MB)",
             (total - free) as f64 / 1048576.0, p.scratch.bytes() as f64 / 1048576.0, p.bufs.bytes() as f64 / 1048576.0);
    mark("done");
    std::thread::sleep(Duration::from_millis(3500));
    p.release();
    p.gpu.sync()?;
    mark("idle");
    println!("RESULT {}", serde_json::to_string(&summary)?);
    Ok(())
}
