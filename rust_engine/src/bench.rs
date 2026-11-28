//! `dit-bench <capture_dir> [line]`: where the time of one DiT call goes (host enqueue vs GPU),
//! with and without a sync per call, and replayed as a CUDA graph. Exploration tool.
use crate::engine::{Dit, DitStatic, LATENT_DIM};
use crate::gpu::{DevBuf, Gpu, Pool, as_bytes};
use crate::replay::KV_NAMES;
use crate::tensors::Capture;
use anyhow::{Context, Result};
use serde_json::Value;
use std::path::Path;
use std::time::Instant;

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

pub fn run(dir: &Path, dit_path: &Path, lines: &[usize]) -> Result<()> {
    let gpu = Gpu::new()?;
    crate::trt::init(&crate::nvinfer_dll(), 2)?;
    let mut dit = Dit::load(dit_path)?;
    let mut scratch = Pool::default();
    for &i in lines {
        let cap = Capture::open(&dir.join(format!("line{i}.safetensors")))?;
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("line{i}.json")))?)?;
        let t_len = meta["sequence_length"].as_u64().context("sequence_length")? as usize;
        let calls: Vec<usize> = meta["calls"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let mut keep = Vec::new();
        for b in [calls[0], 1] {
            let st = load_static(&gpu, &cap, b, &mut keep)?;
            let table = cap.get("adaln_table")?.u16s();
            let row = table.len() / meta["num_steps"].as_u64().unwrap() as usize;
            let mut wide = Vec::new();
            for _ in 0..b {
                wide.extend_from_slice(&table[..row]);
            }
            let modb = gpu.upload(as_bytes(&wide))?;
            let x0 = cap.get("call0.x")?.u16s();
            let x: Vec<u16> = x0[..t_len * LATENT_DIM].iter().cycle().take(t_len * LATENT_DIM * b).cloned().collect();
            // warm
            for _ in 0..3 {
                dit.run(&gpu, &x, t_len, modb.ptr(&gpu), &st, &mut scratch)?;
            }
            let n = 20;
            let t = Instant::now();
            for _ in 0..n {
                dit.run(&gpu, &x, t_len, modb.ptr(&gpu), &st, &mut scratch)?;
            }
            let sync_ms = t.elapsed().as_secs_f64() * 1e3 / n as f64;
            // async: enqueue n calls back to back (same bindings), one sync at the end
            let (enq_total, async_ms) = {
                let e = trt(&dit.engine)?;
                let mut enq = 0.0;
                gpu.sync()?;
                let t = Instant::now();
                for _ in 0..n {
                    let t1 = Instant::now();
                    e.enqueue(gpu.raw_stream())?;
                    enq += t1.elapsed().as_secs_f64() * 1e3;
                }
                gpu.sync()?;
                (enq / n as f64, t.elapsed().as_secs_f64() * 1e3 / n as f64)
            };
            // GPU time per call from events
            let ev0 = gpu.cuda().ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let ev1 = gpu.cuda().ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            ev0.record(&gpu.cuda().stream)?;
            for _ in 0..n {
                trt(&dit.engine)?.enqueue(gpu.raw_stream())?;
            }
            ev1.record(&gpu.cuda().stream)?;
            let gpu_ms = ev0.elapsed_ms(&ev1)? as f64 / n as f64;
            // setup cost (shapes, addresses, scratch query) of one call without enqueue
            let t = Instant::now();
            for _ in 0..n {
                let e = trt(&dit.engine)?;
                e.set_input_shape("x", &[b as i64, t_len as i64, LATENT_DIM as i64])?;
                for (name, shape, ptr) in &st.inputs {
                    if e.has(name) {
                        e.set_input_shape(name, shape)?;
                        e.set_address(name, *ptr)?;
                    }
                }
                crate::engine::bind_scratch(&gpu, e, &mut scratch)?;
            }
            let setup_ms = t.elapsed().as_secs_f64() * 1e3 / n as f64;
            // CUDA graph of one call
            let graph_ms = {
                gpu.sync()?;
                let tc = Instant::now();
                gpu.cuda().stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                let r = trt(&dit.engine)?.enqueue(gpu.raw_stream());
                let g = gpu.cuda().stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?;
                let capture_ms = tc.elapsed().as_secs_f64() * 1e3;
                match (r, g) {
                    (Ok(()), Some(g)) => {
                        g.upload()?;
                        g.launch()?;
                        gpu.sync()?;
                        let t = Instant::now();
                        for _ in 0..n {
                            g.launch()?;
                        }
                        gpu.sync()?;
                        format!("{:.2} ms/call (capture {capture_ms:.1} ms)", t.elapsed().as_secs_f64() * 1e3 / n as f64)
                    }
                    (r, _) => format!("capture failed: {r:?}"),
                }
            };
            println!("line{i} T={t_len} b={b}: sync/call {sync_ms:.2} ms, async {async_ms:.2} ms/call (enqueue CPU {enq_total:.2} ms), \
                      GPU {gpu_ms:.2} ms/call, shape+bind setup {setup_ms:.3} ms; graph {graph_ms}");
        }
    }
    Ok(())
}

/// The resampler as it was (plain loop), to check the vectorised one bit for bit.
fn resample_naive(x: &[f32], orig: u32, new: u32) -> Vec<f32> {
    fn gcd(a: u32, b: u32) -> u32 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    if orig == new {
        return x.to_vec();
    }
    let g = gcd(orig, new);
    let (of, nf) = ((orig / g) as i64, (new / g) as i64);
    let lowpass_width = 6.0f32;
    let base = (of.min(nf) as f32) * 0.99f32;
    let width = ((lowpass_width as f64) * of as f64 / base as f64).ceil() as i64;
    let taps = (2 * width + of) as usize;
    let mut kernel = vec![0f32; nf as usize * taps];
    let pi = std::f32::consts::PI;
    for j in 0..nf as usize {
        for (k, slot) in kernel[j * taps..(j + 1) * taps].iter_mut().enumerate() {
            let idx = (k as i64 - width) as f32 / of as f32;
            let mut t = (-(j as f32)) / nf as f32 + idx;
            t *= base;
            t = t.clamp(-lowpass_width, lowpass_width);
            let w = (t * pi / lowpass_width / 2.0).cos();
            let window = w * w;
            let tp = t * pi;
            let s = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
            *slot = s * (window * (base / of as f32));
        }
    }
    let len = x.len() as i64;
    let padded_len = len + 2 * width + of;
    let get = |i: i64| -> f32 { if i >= width && i < width + len { x[(i - width) as usize] } else { 0.0 } };
    let frames = (padded_len - taps as i64) / of + 1;
    let target = ((nf as f64 * len as f64) / of as f64).ceil() as usize;
    let mut out = Vec::with_capacity((frames * nf) as usize);
    for f in 0..frames {
        let start = f * of;
        for j in 0..nf as usize {
            let kj = &kernel[j * taps..(j + 1) * taps];
            let mut acc = 0f32;
            for (k, &w) in kj.iter().enumerate() {
                acc += w * get(start + k as i64);
            }
            out.push(acc);
        }
    }
    out.truncate(target);
    out
}

/// `resample-check`: the vectorised resampler against the plain loop on test signals (CPU only).
pub fn resample_check() {
    let mut seed = 12345u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    for (orig, new, secs) in [(48000u32, 44100u32, 13.5f64), (44100, 48000, 13.5), (48000, 44100, 0.7), (16000, 48000, 3.0),
                               (22050, 48000, 2.0), (24000, 48000, 5.0), (44100, 48000, 0.01), (32000, 48000, 1.3)] {
        let n = (orig as f64 * secs) as usize;
        let x: Vec<f32> = (0..n).map(|i| 0.3 * (i as f32 * 0.01).sin() + 0.2 * rnd()).collect();
        let t = Instant::now();
        let want = resample_naive(&x, orig, new);
        let t_old = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let got = crate::audio::resample(&x, orig, new);
        let t_new = t.elapsed().as_secs_f64() * 1e3;
        let same = want.len() == got.len() && want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits());
        println!("{orig:>5} -> {new:>5}, {secs:>5.2}s: {} ({} samples), plain {t_old:.1} ms, new {t_new:.1} ms",
                 if same { "identical" } else { "DIFFERENT" }, got.len());
    }
}

/// `codec-bench <capture.safetensors>`: one codec call at several lengths, plain vs replayed as a CUDA graph.
pub fn codec_bench(path: &Path, codec_path: &Path) -> Result<()> {
    let gpu = Gpu::new()?;
    crate::trt::init(&crate::nvinfer_dll(), 2)?;
    let mut codec = crate::engine::Codec::load(codec_path, 1920)?;
    let mut scratch = Pool::default();
    let cap = Capture::open(path)?;
    let z = cap.get("z")?.f32s();
    let total = z.len() / LATENT_DIM;
    for frames in [20usize, 24, 50, 96, total] {
        let lat = &z[..frames.min(total) * LATENT_DIM];
        let f = frames.min(total);
        for _ in 0..3 {
            codec.decode(&gpu, lat, f, &mut scratch)?;
        }
        let n = 20;
        let t = Instant::now();
        for _ in 0..n {
            codec.decode(&gpu, lat, f, &mut scratch)?;
        }
        let plain = t.elapsed().as_secs_f64() * 1e3 / n as f64;
        // the same call, enqueue only (bindings already set by decode), timed by events
        let e = trt(&codec.engine)?;
        let ev0 = gpu.cuda().ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let ev1 = gpu.cuda().ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        gpu.sync()?;
        let t = Instant::now();
        ev0.record(&gpu.cuda().stream)?;
        e.enqueue(gpu.raw_stream())?;
        ev1.record(&gpu.cuda().stream)?;
        let enq = t.elapsed().as_secs_f64() * 1e3;
        let g_ms = ev0.elapsed_ms(&ev1)?;
        gpu.cuda().stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        e.enqueue(gpu.raw_stream())?;
        let g = gpu.cuda().stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?.unwrap();
        g.launch()?;
        gpu.sync()?;
        let t = Instant::now();
        for _ in 0..n {
            g.launch()?;
            gpu.sync()?;
        }
        let graph = t.elapsed().as_secs_f64() * 1e3 / n as f64;
        println!("codec {f:>3} frames: decode() {plain:.2} ms, enqueue CPU {enq:.2} ms, GPU {g_ms:.2} ms, graph+sync {graph:.2} ms");
    }
    Ok(())
}

/// The benches time TensorRT plans directly.
fn trt(m: &crate::model::Model) -> Result<&crate::trt::Engine> {
    match m {
        crate::model::Model::Trt(e) => Ok(e),
        _ => anyhow::bail!("dit-bench / codec-bench need TensorRT plans"),
    }
}
