//! `v5-check <capture_dir> <model_dir> [--replay]`: compare the Rust v5 path with what the Python engine recorded
//! (tools/capture_v5_ref.py), stage by stage. Each captured line is synthesized again from the request Python
//! sampled (token ids, speaker, history, seed, guidance) with the pipeline's trace on, and every stage is set
//! against the recording: text states, the duration, noise, adaLN rows, packed context, RoPE, each DiT call,
//! the latent and the audio. `--replay` also feeds the recorded DiT inputs through the plan (must be bit-exact).
use crate::gpu::{Gpu, Pool, as_bytes, from_bytes};
use crate::model::Model;
use crate::tensors::Capture;
use crate::v5::{V5Guidance, V5Pipeline, V5Request, V5Speaker};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub fn lines(dir: &Path) -> Result<Vec<(String, Value, Capture)>> {
    let mut out = Vec::new();
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().map(|e| e == "json").unwrap_or(false) && p.file_name().unwrap() != "summary.json")
        .collect();
    names.sort();
    for j in names {
        let stem = j.file_stem().unwrap().to_string_lossy().into_owned();
        let st = dir.join(format!("{stem}.safetensors"));
        if !st.exists() {
            continue;
        }
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(&j)?)?;
        out.push((stem, meta, Capture::open(&st)?));
    }
    Ok(out)
}

/// (values that differ, max abs difference, relative RMS difference)
pub fn bf16_diff(a: &[u16], b: &[u16]) -> (usize, f32, f64) {
    let fa: Vec<f32> = a.iter().map(|&x| crate::engine::bf(x)).collect();
    let fb: Vec<f32> = b.iter().map(|&x| crate::engine::bf(x)).collect();
    let mism = a.iter().zip(b).filter(|(x, y)| x != y).count();
    let (m, r) = f32_diff(&fa, &fb);
    (mism, m, r)
}

fn f32_diff(a: &[f32], b: &[f32]) -> (f32, f64) {
    let mut maxd = 0f32;
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        maxd = maxd.max((x - y).abs());
        num += ((x - y) as f64).powi(2);
        den += (y as f64).powi(2);
    }
    (maxd, (num / den.max(1e-30)).sqrt())
}

fn show_bf16(name: &str, got: &[u8], want: &[u8]) -> String {
    show_16(name, got, want, false)
}

/// bf16 values, or FP16 ones (`f16`: what a DiT plan in FP16 takes and returns)
fn show_16(name: &str, got: &[u8], want: &[u8], f16: bool) -> String {
    let (g, w): (Vec<u16>, Vec<u16>) = (from_bytes(got), from_bytes(want));
    if g.len() != w.len() {
        return format!("{name}: size {} vs {}", g.len(), w.len());
    }
    let (mism, maxd, rel) = if f16 {
        let wide = |v: &[u16]| -> Vec<f32> { v.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect() };
        let (m, r) = f32_diff(&wide(&g), &wide(&w));
        (g.iter().zip(&w).filter(|(x, y)| x != y).count(), m, r)
    } else {
        bf16_diff(&g, &w)
    };
    if mism == 0 { format!("{name}=exact") } else { format!("{name}: {mism}/{} differ rel {rel:.2e} max {maxd:.2e}", g.len()) }
}

fn show_f32(name: &str, got: &[u8], want: &[u8]) -> String {
    let (g, w): (Vec<f32>, Vec<f32>) = (from_bytes(got), from_bytes(want));
    if g.len() != w.len() {
        return format!("{name}: size {} vs {}", g.len(), w.len());
    }
    let mism = g.iter().zip(&w).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let (maxd, rel) = f32_diff(&g, &w);
    if mism == 0 { format!("{name}=exact") } else { format!("{name}: {mism}/{} differ rel {rel:.2e} max {maxd:.2e}", g.len()) }
}

fn valid_ids(cap: &Capture, ids: &str, mask: &str) -> Result<Option<Vec<i64>>> {
    if !cap.has(ids) {
        return Ok(None);
    }
    let (i, m) = (cap.get(ids)?.i64s(), cap.get(mask)?.data);
    let v: Vec<i64> = i.iter().zip(&m).filter(|p| *p.1 != 0).map(|p| *p.0).collect();
    Ok(if v.is_empty() { None } else { Some(v) })
}

/// The request Python sampled for a captured line.
pub fn request_of(meta: &Value, cap: &Capture) -> Result<V5Request> {
    let r = &meta["requests"][0];
    let f = |v: &Value, d: f64| v.as_f64().unwrap_or(d);
    let g = &meta["guidance"];
    let guidance = V5Guidance {
        text: f(&g["scale_text"], 0.0),
        speaker: f(&g["scale_speaker"], 0.0),
        voice: f(&g["scale_voice"], 0.0),
        style: f(&g["scale_style"], 0.0),
        tag: f(&g["scale_tag"], 0.0),
        min_t: f(&g["min_t"], 0.5),
        max_t: f(&g["max_t"], 1.0),
        min_t_voice: f(&g["min_t_voice"], 0.7),
        min_t_style: f(&g["min_t_style"], 0.7),
        min_t_tag: f(&g["min_t_tag"], 0.7),
    };
    let text_ids = valid_ids(cap, "batch.text_ids", "batch.text_mask")?.context("batch.text_ids")?;
    let new_text_ids = valid_ids(cap, "new_text_ids", "new_text_mask")?.filter(|n| *n != text_ids);
    let untagged_ids = if meta["include_untagged_text"].as_bool().unwrap_or(false) {
        valid_ids(cap, "batch.untagged_ids", "batch.untagged_mask")?
    } else {
        None
    };
    let speaker = if cap.has("req.ref_embed") {
        V5Speaker::Embedding(cap.get("req.ref_embed")?.u16s())
    } else if cap.has("batch.ref_mask") && cap.get("batch.ref_mask")?.data.iter().any(|&m| m != 0) {
        V5Speaker::Latent(cap.get("batch.ref_latent")?.f32s())
    } else {
        V5Speaker::None
    };
    let history = if cap.has("history_latent") { cap.get("history_latent")?.f32s() } else { Vec::new() };
    let rf = &meta["rf_options"];
    let sway = (rf["t_schedule_mode"].as_str() == Some("sway")).then(|| f(&rf["sway_coeff"], -1.0));
    Ok(V5Request {
        text_ids,
        new_text_ids,
        untagged_ids,
        voice_ids: valid_ids(cap, "batch.voice_ids", "batch.voice_mask")?,
        style_ids: valid_ids(cap, "batch.style_ids", "batch.style_mask")?,
        speaker,
        history,
        tail_seconds: f(&r["continuation_tail_seconds"], 0.0),
        gap_max: r["continuation_gap_max"].as_f64(),
        retry_on_cutoff: r["continuation_retry_on_cutoff"].as_bool().unwrap_or(false),
        seed: meta["used_seed"].as_u64().unwrap_or(0),
        steps: meta["num_steps"].as_u64().unwrap_or(4) as usize,
        guidance,
        sway,
        duration_scale: f(&meta["duration_scale"], 1.0),
        seconds: r["seconds"].as_f64(),
        min_seconds: f(&meta["min_seconds"], 0.5),
        max_seconds: f(&meta["max_seconds"], 60.0),
        watermark: meta["watermark"].as_bool().unwrap_or(false),
    })
}

/// Replay each recorded DiT call through `plan`: the Rust side of the plan call must be bit-exact.
fn dit_replay(gpu: &Gpu, plan: &Model, stem: &str, meta: &Value, cap: &Capture) -> Result<()> {
    let ctx_of: Vec<usize> = meta["dit_ctx"].as_array().map(|a| a.iter().map(|v| v.as_u64().unwrap() as usize).collect())
        .unwrap_or_default();
    let mut bufs = Pool::default();
    let mut scratch = Pool::default();
    let mut total = 0usize;
    for (i, &c) in ctx_of.iter().enumerate() {
        let mut ins: Vec<(String, Vec<i64>, u64)> = Vec::new();
        // the adaLN rows, or the raw t of a plan that takes it (MeanFlow)
        let tkey = if cap.has(&format!("dit{i}.mod")) { format!("dit{i}.mod") } else { format!("dit{i}.t") };
        for (name, key) in [("x", format!("dit{i}.x")), ("t", tkey), ("latent_mask", format!("dit{i}.latent_mask")),
                            ("ctx_mask", format!("ctx{c}.mask")), ("rope_cos", format!("ctx{c}.rope_cos")),
                            ("rope_sin", format!("ctx{c}.rope_sin")), ("ctx_k", format!("ctx{c}.k")), ("ctx_v", format!("ctx{c}.v"))] {
            let h = cap.get(&key)?;
            let b = bufs.get(gpu, name, h.data.len())?;
            gpu.write(b, &h.data)?;
            ins.push((name.to_string(), h.shape.iter().map(|&d| d as i64).collect(), b.ptr(gpu)));
        }
        if plan.has("delta_t") {
            // MeanFlow: delta_t = t - next t (recorded by newer captures; else from the recorded t of the next call)
            let rows = ins[0].1[0] as usize;
            let d: Vec<f32> = if cap.has(&format!("dit{i}.delta_t")) {
                cap.get(&format!("dit{i}.delta_t"))?.f32s()
            } else {
                let t = cap.get(&format!("dit{i}.t"))?.f32s()[0];
                let next = if cap.has(&format!("dit{}.t", i + 1)) && i + 1 < ctx_of.len() { cap.get(&format!("dit{}.t", i + 1))?.f32s()[0] } else { 0.0 };
                // a retry starts again at t = 1: the last step of the first run goes to 0
                let next = if next > t { 0.0 } else { next };
                vec![t - next; rows]
            };
            let b = bufs.get(gpu, "delta_t", d.len() * 4)?;
            gpu.write(b, as_bytes(&d))?;
            ins.push(("delta_t".to_string(), vec![d.len() as i64], b.ptr(gpu)));
        }
        // V5TrtAdapter._run: rows in pieces of the plan's batch limit (ctx_k / ctx_v split on axis 1)
        let rows = ins[0].1[0] as usize;
        let frames = ins[0].1[1] as usize;
        let limit = crate::v5::dit_batch_limit(plan, frames);
        let want = cap.get(&format!("dit{i}.out"))?;
        let want = want.u16s();
        let per_row = want.len() / rows;
        let mut start = 0;
        while start < rows {
            let nb = (rows - start).min(limit);
            let mut refs: Vec<(&str, Vec<i64>, u64)> = Vec::new();
            for (name, shape, ptr) in &ins {
                let axis = if name == "ctx_k" || name == "ctx_v" { 1 } else { 0 };
                let mut sh = shape.clone();
                sh[axis] = nb as i64;
                let elem = if name.starts_with("rope") { 4 } else if name.ends_with("mask") { 1 } else { 2 };
                let inner: i64 = shape[axis + 1..].iter().product();
                let p = if axis == 0 {
                    ptr + (start as i64 * inner * elem) as u64
                } else {
                    // (12, B, C, 20, 64): gather the rows of every layer
                    let outer = shape[0] as usize;
                    let row = (inner * elem) as usize;
                    let piece = bufs.get(gpu, &format!("piece_{name}"), outer * nb * row)?.ptr(gpu);
                    for l in 0..outer {
                        gpu.dtod(piece + (l * nb * row) as u64, ptr + ((l * rows + start) * row) as u64, nb * row)?;
                    }
                    piece
                };
                refs.push((name.as_str(), sh, p));
            }
            let outs = plan.run(gpu, &refs, &mut bufs, "out.", &mut scratch)?;
            let got: Vec<u16> = from_bytes(&gpu.read_raw(outs[0].2, nb * per_row * 2)?);
            total += bf16_diff(&got, &want[start * per_row..(start + nb) * per_row]).0;
            start += nb;
        }
    }
    println!("  {stem}: DiT replay {} calls: {}", ctx_of.len(), if total == 0 { "bit-exact".into() } else { format!("{total} values differ") });
    Ok(())
}

pub fn run(capture_dir: &Path, model_dir: &Path, replay: bool) -> Result<()> {
    let summary: Value = serde_json::from_str(&std::fs::read_to_string(capture_dir.join("summary.json")).context("summary.json")?)?;
    let codec = PathBuf::from(summary["codec_plan"].as_str().unwrap_or(""));
    if !codec.exists() {
        bail!("codec plan of the capture not found: {}", codec.display());
    }
    let mut p = V5Pipeline::load(model_dir, &codec)?;
    println!("model {} / codec {}", model_dir.display(), codec.display());
    let out_dir = crate::out_dir(capture_dir);
    for (stem, meta, cap) in lines(capture_dir)? {
        if replay {
            dit_replay(&p.gpu, &p.dit, &stem, &meta, &cap)?;
        }
        let req = request_of(&meta, &cap)?;
        p.trace = Some(Vec::new());
        let out = p.synthesize(&req)?;
        // the warm time: once more without the trace
        p.trace = None;
        let warm = p.synthesize(&req)?;
        p.trace = Some(Vec::new());
        let again = p.synthesize(&req)?;
        let trace: HashMap<String, Vec<u8>> = p.trace.take().unwrap().into_iter().collect();
        let det = if again.audio == out.audio { "" } else { " NOT DETERMINISTIC" };
        let want_frames = meta["target"][0][0].as_u64().unwrap_or(0) as usize;
        let decode = meta["decode"].as_array().cloned().unwrap_or_default();
        let last = decode.len().saturating_sub(1);
        let py_retry = decode.len() > 1;
        println!("{stem}: frames {} (py {}), retry {} (py {}), audio {:.2}s, warm {:.1} ms (py {:.1}), calls {}{det}",
                 out.target_frames, decode.last().and_then(|d| d["target_frames"].as_u64()).unwrap_or(want_frames as u64),
                 out.retried, py_retry, out.audio.len() as f64 / 48000.0, warm.times.total,
                 meta["wall_warm_s"].as_f64().unwrap_or(0.0) * 1e3, out.times.dit_calls);
        let mut parts = Vec::new();
        // text states: the captured batch holds [new text, full text, untagged] rows padded to one width
        let tstate = cap.get("text0.state")?;
        let (rows, width) = (tstate.shape[0], tstate.shape[1]);
        let tids = cap.get("text0.ids")?.i64s();
        let dim = tstate.shape[2];
        let row_of = |ids: &[i64]| (0..rows).find(|&r| tids[r * width..r * width + ids.len()] == *ids);
        if let Some(r) = row_of(&req.text_ids) {
            let n = req.text_ids.len() * dim * 2;
            let off = r * width * dim * 2;
            parts.push(show_bf16("text", &trace["text.full"], &tstate.data[off..off + n]));
        }
        if cap.has("dur.log_frames") {
            parts.push(show_f32("dur", &trace["dur.log_frames"], &cap.get("dur.log_frames")?.data));
        }
        if cap.has("noise0") {
            parts.push(show_bf16("noise", &trace["noise"], &cap.get("noise0")?.data));
        }
        println!("  {}", parts.join(", "));
        // the DiT calls of the final generation (after a retry: the calls of the retry)
        let ctx_of: Vec<usize> = meta["dit_ctx"].as_array().map(|a| a.iter().map(|v| v.as_u64().unwrap() as usize).collect())
            .unwrap_or_default();
        let rust_calls = (0..).take_while(|i| trace.contains_key(&format!("dit{i}.out"))).count();
        let skip_py = ctx_of.len().saturating_sub(rust_calls);
        let skip_rs = rust_calls.saturating_sub(ctx_of.len());
        let f16 = p.dit_f16;
        if f16 != meta["dit_f16"].as_bool().unwrap_or(false) {
            bail!("the capture and dit.plan are of different types (FP16 / bf16): capture again or export the model again");
        }
        // a plan in FP16 is stepped in f32, which the recording has only at both ends: the state from Python's noise
        // through every recorded velocity
        let state = p.gpu.alloc(cap.get("noise0")?.numel() * 4)?;
        if f16 {
            p.gpu.write_raw(state.ptr(&p.gpu), as_bytes(&cap.get("noise0")?.f32s()))?;
        }
        for i in 0..rust_calls.min(ctx_of.len()) {
            let (pi, ri) = (i + skip_py, i + skip_rs);
            let c = ctx_of[pi];
            let mut parts = Vec::new();
            let pmod = if cap.has(&format!("dit{pi}.mod")) { cap.get(&format!("dit{pi}.mod"))? } else { cap.get(&format!("dit{pi}.t"))? };
            let rb = trace[&format!("dit{ri}.mod")].len();
            parts.push(if p.info.meanflow { show_f32("t", &trace[&format!("dit{ri}.mod")], &pmod.data[..rb]) } else {
                show_16("mod", &trace[&format!("dit{ri}.mod")], &pmod.data[..rb], f16)
            });
            let px = cap.get(&format!("dit{pi}.x"))?;
            let xb = trace[&format!("dit{ri}.x")].len();
            parts.push(show_16("x", &trace[&format!("dit{ri}.x")], &px.data[..xb], f16));
            let pk = cap.get(&format!("ctx{c}.k"))?;
            if trace[&format!("dit{ri}.ctx_k")].len() == pk.data.len() {
                parts.push(show_16("ctx_k", &trace[&format!("dit{ri}.ctx_k")], &pk.data, f16));
                parts.push(show_16("ctx_v", &trace[&format!("dit{ri}.ctx_v")], &cap.get(&format!("ctx{c}.v"))?.data, f16));
            } else {
                parts.push(format!("ctx {:?}", pk.shape));
            }
            let pr = cap.get(&format!("ctx{c}.rope_cos"))?;
            let rr = &trace[&format!("dit{ri}.rope_cos")];
            parts.push(show_f32("rope", rr, &pr.data[..rr.len()]));
            parts.push(show_16("out", &trace[&format!("dit{ri}.out")], &cap.get(&format!("dit{pi}.out"))?.data, f16));
            // the guidance + Euler step on Python's x and velocities, against Python's next x
            if let (Some(rec), true) = (trace.get(&format!("cfg{ri}")), f16 || pi + 1 < ctx_of.len()) {
                let rec: Vec<f32> = from_bytes(rec);
                let dt = rec[0];
                let coefs: Vec<f32> = rec[1..].chunks(2).map(|c| c[0]).collect();
                let zero: Vec<bool> = rec[1..].chunks(2).map(|c| c[1] != 0.0).collect();
                let pout = cap.get(&format!("dit{pi}.out"))?;
                let n = xb / 2;
                if pout.data.len() == (coefs.len() + 1) * xb {
                    let xbuf = p.gpu.upload(&px.data[..xb])?;
                    let vbuf = p.gpu.upload(&pout.data)?;
                    let zs = p.gpu.alloc(64)?;
                    let (x, v) = (xbuf.ptr(&p.gpu), vbuf.ptr(&p.gpu));
                    if f16 {
                        p.gpu.v5_cfg_euler_f32(state.ptr(&p.gpu), x, v, n, &coefs, &zero, zs.ptr(&p.gpu), dt, true)?;
                    } else {
                        p.gpu.v5_cfg_euler(x, v, n, &coefs, &zero, zs.ptr(&p.gpu), dt)?;
                    }
                    if pi + 1 < ctx_of.len() {
                        let next = cap.get(&format!("dit{}.x", pi + 1))?;
                        parts.push(show_16("step", &p.gpu.read_raw(x, xb)?, &next.data[..xb], f16));
                    } else {
                        let z = cap.get(&format!("decode{last}.latents"))?;
                        parts.push(show_f32("last step", &p.gpu.read_raw(state.ptr(&p.gpu), n * 4)?, as_bytes(&z.f32s())));
                    }
                } else {
                    parts.push(format!("step: rows {} vs {}", coefs.len() + 1, pout.data.len() / xb));
                }
            }
            println!("  dit{pi}: {}", parts.join(", "));
        }
        let zk = format!("decode{last}.latents");
        if cap.has(&zk) {
            let pz = cap.get(&zk)?;
            parts = vec![if pz.dtype == safetensors::Dtype::F32 { show_f32("z", &trace["z"], &pz.data) } else { show_bf16("z", &trace["z"], &pz.data) }];
            let pa = cap.get(&format!("decode{last}.audio"))?.f32s();
            let ra: Vec<f32> = from_bytes(&trace["audio"]);
            let n = ra.len().min(pa.len());
            parts.push(format!("audio {} vs {} samples, rel {:.2e}", ra.len(), pa.len(), f32_diff(&ra[..n], &pa[..n]).1));
            let pk = cap.get(&format!("decode{last}.kept_latent"))?;
            parts.push(format!("kept {} vs {} frames", out.kept_latent.len() / 32, pk.shape[0]));
            println!("  {}", parts.join(", "));
        }
        crate::engine::write_wav(&out_dir.join(format!("rust_{stem}.wav")), &out.audio, 48000)?;
    }
    Ok(())
}
