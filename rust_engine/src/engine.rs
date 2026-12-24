//! DiT / codec plan runners, the RF Euler sampler with CFG, and the post-processing
//! (tail-silence trim, flattening point), mirroring irodori_tts.rf / inference_runtime.
use crate::gpu::{Gpu, Pool, as_bytes, from_bytes};
use crate::model::Model;
use crate::trt::Engine;
use anyhow::{Result, bail};
use half::{bf16, f16};
use std::path::Path;
use std::time::Instant;

pub const LATENT_DIM: usize = 32;

#[inline]
pub fn bf(x: u16) -> f32 {
    bf16::from_bits(x).to_f32()
}
#[inline]
pub fn to_bf(x: f32) -> u16 {
    bf16::from_f32(x).to_bits() // round to nearest even, like torch
}

/// Scratch memory shared by every plan: they all run one after another on the same stream,
/// so one buffer sized for the largest request is enough (USER_MANAGED contexts).
pub fn bind_scratch(gpu: &Gpu, e: &Engine, scratch: &mut Pool) -> Result<()> {
    let need = e.scratch_for_shapes().max(1) as usize;
    let p = scratch.ptr(gpu, "shared", need)?;
    e.set_scratch(p, need as i64);
    Ok(())
}

/// Run a model whose inputs already live in the pipeline's buffers. Outputs go to `outs` under `prefix + name`.
/// Returns (name, shape, device pointer) per output. TensorRT: does not wait for the GPU.
pub fn run_plan(gpu: &Gpu, e: &Model, inputs: &[(&str, Vec<i64>, u64)], outs: &mut Pool, prefix: &str,
                scratch: &mut Pool) -> Result<Vec<(String, Vec<i64>, u64)>> {
    e.run(gpu, inputs, outs, prefix, scratch)
}

/// Static plan inputs for one CFG batch size (masks, RoPE tables, context K/V): name, shape, pointer.
pub struct DitStatic {
    pub batch: usize,
    pub inputs: Vec<(String, Vec<i64>, u64)>,
}

pub struct Dit {
    pub engine: Model,
    pool: Pool,
    pub calls: usize,
    pub gpu_ms: f64,
    /// device pointer and length of the last call's `pointer` output (text position per frame)
    last_pointer: (u64, usize),
    last_v: (u64, usize),
    /// CUDA graphs of whole plan calls, keyed by every binding (shapes and addresses): a call whose
    /// bindings have been seen before is captured once (when `allow_capture` is true) and then replayed,
    /// skipping TensorRT's per-call kernel launches and host setup FFI.
    /// KATARIBE_CUDA_GRAPH=0 turns it off.
    graphs: Vec<(u64, Vec<u64>, Graph)>,
    next_graph_id: u64,
    seen_sigs: Vec<Vec<u64>>,
    use_graphs: bool,
    /// graph launches (a capture counts here too, as it launches the new graph) and captures, for the speed view
    pub graph_launches: usize,
    pub graph_captures: usize,
}

const MAX_GRAPHS: usize = 8;

/// Metadata for replaying a captured CUDA graph directly without repeating TensorRT shape/address FFI.
#[derive(Clone, Copy)]
struct GraphFastPath {
    graph_id: u64,
    staged_t_ptr: u64,
    t_bytes: usize,
    v_ptr: u64,
    v_bytes: usize,
    pointer_ptr: u64,
    pointer_len: usize,
    scratch_ptr: u64,
}

/// A captured plan call. The pipeline (and so its graphs) sits behind the server's engine mutex: it is
/// used by one thread at a time, which is all a CUDA graph needs (cudarc binds the context on launch).
struct Graph(cudarc::driver::CudaGraph);
unsafe impl Send for Graph {}

impl Dit {
    pub fn load(path: &Path) -> Result<Self> {
        Ok(Self::from_engine(Model::load(path)?))
    }

    pub fn from_engine(engine: Model) -> Self {
        // With the async GPU loop (`sample_gpu`), host enqueue (~0.8 ms) is already hidden behind GPU execution,
        // whereas capturing a fresh CUDA graph per distinct (t_len, lt) adds 5-18 ms of WDDM stall on step 1.
        // Keep CUDA graph capture opt-in via KATARIBE_CUDA_GRAPH=1.
        let use_graphs = matches!(engine, Model::Trt(_))
            && std::env::var("KATARIBE_CUDA_GRAPH").map(|v| v == "1").unwrap_or(false);
        Dit { engine, pool: Pool::default(), calls: 0, gpu_ms: 0.0, last_pointer: (0, 0), last_v: (0, 0),
              graphs: Vec::new(), next_graph_id: 1, seen_sigs: Vec::new(), use_graphs, graph_launches: 0,
              graph_captures: 0 }
    }

    /// Whether plan calls are captured and replayed as CUDA graphs (KATARIBE_CUDA_GRAPH=1, and capturable).
    pub fn graphs_enabled(&self) -> bool {
        self.use_graphs
    }

    /// Forget the captured graphs (they point into buffers that are about to be freed).
    pub fn drop_graphs(&mut self) {
        self.graphs.clear();
        self.seen_sigs.clear();
    }

    /// Enqueue the TensorRT plan with the current bindings: replay a graph captured for exactly these bindings,
    /// capture one when these bindings were already seen (TensorRT wants one normal enqueue after a
    /// shape change before capturing) and `allow_capture` is true, or enqueue normally.
    /// Returns the graph id when a CUDA graph was launched (for fast-path replay on subsequent steps).
    fn enqueue(&mut self, gpu: &Gpu, sig: Vec<u64>, allow_capture: bool) -> Result<Option<u64>> {
        let Model::Trt(engine) = &self.engine else { bail!("enqueue needs a TensorRT plan") };
        if !self.use_graphs {
            engine.enqueue(gpu.raw_stream())?;
            return Ok(None);
        }
        if let Some((id, _, g)) = self.graphs.iter().find(|(_, s, _)| *s == sig) {
            g.0.launch()?;
            self.graph_launches += 1;
            return Ok(Some(*id));
        }
        let seen = self.seen_sigs.iter().any(|s| *s == sig);
        if !seen || !allow_capture {
            if !seen {
                if self.seen_sigs.len() >= MAX_GRAPHS {
                    self.seen_sigs.remove(0);
                }
                self.seen_sigs.push(sig);
            }
            engine.enqueue(gpu.raw_stream())?;
            return Ok(None);
        }
        use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
        let stream = &gpu.cuda().stream;
        stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let queued = engine.enqueue(gpu.raw_stream());
        let graph = stream.end_capture(CUgraphInstantiate_flags(0));
        match (queued, graph) {
            (Ok(()), Ok(Some(g))) => {
                g.launch()?;
                self.graph_launches += 1;
                self.graph_captures += 1;
                let id = self.next_graph_id;
                self.next_graph_id += 1;
                if self.graphs.len() >= MAX_GRAPHS {
                    self.graphs.remove(0);
                }
                self.graphs.push((id, sig, Graph(g)));
                Ok(Some(id))
            }
            (q, g) => {
                // this plan cannot be captured: run it normally from now on
                eprintln!("[kataribe] CUDA graph capture failed ({:?} / {:?}); plain enqueue from now on", q.err(), g.err());
                self.use_graphs = false;
                engine.enqueue(gpu.raw_stream())?;
                Ok(None)
            }
        }
    }

    /// Fast-path replay for a step whose shapes and bindings are unchanged from the captured graph:
    /// updates only the staged adaLN buffer and launches the graph directly (zero TensorRT FFI calls).
    fn replay_fast(&mut self, gpu: &Gpu, fp: &GraphFastPath, mod_ptr: u64, scratch: &Pool) -> Result<Option<(u64, usize)>> {
        if !self.use_graphs
            || scratch.peek_ptr(gpu, "shared") != Some(fp.scratch_ptr)
            || self.pool.peek_ptr(gpu, "t") != Some(fp.staged_t_ptr)
            || self.pool.peek_ptr(gpu, "v") != Some(fp.v_ptr)
            || (fp.pointer_ptr != 0 && self.pool.peek_ptr(gpu, "pointer") != Some(fp.pointer_ptr))
        {
            return Ok(None);
        }
        let Some((_, _, g)) = self.graphs.iter().find(|(id, _, _)| *id == fp.graph_id) else {
            return Ok(None);
        };
        gpu.dtod(fp.staged_t_ptr, mod_ptr, fp.t_bytes)?;
        g.0.launch()?;
        self.graph_launches += 1;
        self.last_v = (fp.v_ptr, fp.v_bytes);
        if fp.pointer_ptr != 0 {
            self.last_pointer = (fp.pointer_ptr, fp.pointer_len);
        }
        Ok(Some((fp.v_ptr, fp.v_bytes)))
    }

    pub fn max_batch(&self) -> usize {
        self.engine.max_dim("x", 0).unwrap_or(1) as usize
    }

    /// One plan call. `x`: (b, T, 32) bf16 bits, `mod_ptr`: device pointer to (b, 12, 2, 3, 1280) bf16.
    pub fn run(&mut self, gpu: &Gpu, x: &[u16], t_len: usize, mod_ptr: u64, stat: &DitStatic,
               scratch: &mut Pool) -> Result<Vec<u16>> {
        let b = stat.batch;
        let mut ms = self.engine.input_shape("t")?;
        ms[0] = b as i64;
        if matches!(self.engine, Model::Trt(_)) {
            return self.run_trt(gpu, x, t_len, mod_ptr, stat, scratch, ms);
        }
        let xb = self.pool.get(gpu, "x", x.len() * 2)?;
        gpu.write(xb, as_bytes(x))?;
        let xp = xb.ptr(gpu);
        let mut inputs: Vec<(&str, Vec<i64>, u64)> = vec![
            ("x", vec![b as i64, t_len as i64, LATENT_DIM as i64], xp),
            ("t", ms, mod_ptr),
        ];
        for (name, shape, ptr) in &stat.inputs {
            if self.engine.has(name) {
                inputs.push((name.as_str(), shape.clone(), *ptr));
            }
        }
        let t0 = Instant::now();
        let outs = self.engine.run(gpu, &inputs, &mut self.pool, "", scratch)?;
        let (_, vshape, vp) = outs.iter().find(|o| o.0 == "v").ok_or_else(|| anyhow::anyhow!("DiT has no v output"))?;
        let vbytes = vshape.iter().product::<i64>() as usize * 2;
        self.last_v = (*vp, vbytes);
        if let Some((_, pshape, pp)) = outs.iter().find(|o| o.0 == "pointer") {
            self.last_pointer = (*pp, pshape.iter().product::<i64>().max(0) as usize);
        }
        let out = gpu.read_raw(*vp, vbytes)?; // waits for the plan
        self.gpu_ms += t0.elapsed().as_secs_f64() * 1e3;
        self.calls += 1;
        Ok(from_bytes(&out))
    }

    /// Dit::run for a TensorRT plan: bind everything directly so a call can be captured as a CUDA graph.
    #[allow(clippy::too_many_arguments)]
    fn run_trt(&mut self, gpu: &Gpu, x: &[u16], t_len: usize, mod_ptr: u64, stat: &DitStatic,
               scratch: &mut Pool, ms: Vec<i64>) -> Result<Vec<u16>> {
        let xb = self.pool.get(gpu, "x", x.len() * 2)?;
        gpu.write(xb, as_bytes(x))?;
        let xp = xb.ptr(gpu);
        let t0 = Instant::now();
        let (vp, vbytes) = self.enqueue_trt(gpu, xp, t_len, mod_ptr, stat, scratch, ms)?;
        let out = gpu.read_raw(vp, vbytes)?; // waits for the plan
        self.gpu_ms += t0.elapsed().as_secs_f64() * 1e3;
        self.calls += 1;
        Ok(from_bytes(&out))
    }

    /// Queue one call of a TensorRT DiT plan on the stream without waiting: `xp` is the device pointer of the
    /// (b, T, 32) bf16 input; returns the device pointer and size of the velocity output.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_trt(&mut self, gpu: &Gpu, xp: u64, t_len: usize, mod_ptr: u64, stat: &DitStatic,
                       scratch: &mut Pool, ms: Vec<i64>) -> Result<(u64, usize)> {
        let (vp, vbytes, _) = self.enqueue_trt_ext(gpu, xp, t_len, mod_ptr, stat, scratch, &ms, true)?;
        Ok((vp, vbytes))
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_trt_ext(&mut self, gpu: &Gpu, xp: u64, t_len: usize, mod_ptr: u64, stat: &DitStatic,
                       scratch: &mut Pool, ms: &[i64], allow_capture: bool) -> Result<(u64, usize, Option<GraphFastPath>)> {
        let b = stat.batch;
        let Model::Trt(e) = &self.engine else { unreachable!() };
        e.set_input_shape("x", &[b as i64, t_len as i64, LATENT_DIM as i64])?;
        e.set_input_shape("t", ms)?;
        // signature of every binding: a graph is replayed only for exactly the same shapes and addresses
        let mut sig: Vec<u64> = vec![b as u64, t_len as u64];
        let t_bytes = ms.iter().product::<i64>() as usize * 2;
        let mod_ptr = if self.use_graphs {
            // a graph bakes in addresses: copy this step's adaLN rows into one fixed buffer
            let staged = self.pool.ptr(gpu, "t", t_bytes)?;
            gpu.dtod(staged, mod_ptr, t_bytes)?;
            staged
        } else {
            mod_ptr
        };
        let Model::Trt(e) = &self.engine else { unreachable!() };
        e.set_address("t", mod_ptr)?;
        sig.push(mod_ptr);
        for (name, shape, ptr) in &stat.inputs {
            if e.has(name) {
                e.set_input_shape(name, shape)?;
                e.set_address(name, *ptr)?;
                sig.push(*ptr);
                sig.extend(shape.iter().map(|&d| d as u64));
            }
        }
        let need = e.scratch_for_shapes().max(1) as usize;
        let sp = scratch.ptr(gpu, "shared", need)?;
        e.set_scratch(sp, need as i64);
        sig.extend([sp, need as u64]);
        let Model::Trt(e) = &self.engine else { unreachable!() };
        e.set_address("x", xp)?;
        let vshape = e.shape("v")?;
        let vbytes = vshape.iter().product::<i64>() as usize * 2;
        let vp = self.pool.get(gpu, "v", vbytes)?.ptr(gpu);
        let Model::Trt(e) = &self.engine else { unreachable!() };
        e.set_address("v", vp)?;
        sig.extend([xp, vp]);
        self.last_v = (vp, vbytes);
        let mut pointer_info = (0u64, 0usize);
        if e.has("pointer") {
            let pshape = e.shape("pointer")?;
            let pbytes = pshape.iter().product::<i64>().max(1) as usize * 4;
            let pp = self.pool.get(gpu, "pointer", pbytes)?.ptr(gpu);
            let Model::Trt(e) = &self.engine else { unreachable!() };
            e.set_address("pointer", pp)?;
            sig.push(pp);
            let plen = pshape.iter().product::<i64>().max(0) as usize;
            self.last_pointer = (pp, plen);
            pointer_info = (pp, plen);
        }
        let graph_id = self.enqueue(gpu, sig, allow_capture)?;
        let fast = graph_id.map(|id| GraphFastPath {
            graph_id: id,
            staged_t_ptr: mod_ptr,
            t_bytes,
            v_ptr: vp,
            v_bytes: vbytes,
            pointer_ptr: pointer_info.0,
            pointer_len: pointer_info.1,
            scratch_ptr: sp,
        });
        Ok((vp, vbytes, fast))
    }

    pub fn is_trt(&self) -> bool {
        matches!(self.engine, Model::Trt(_))
    }

    /// The adaLN `t` input shape for a CFG batch of `b` rows.
    pub fn t_shape(&self, b: usize) -> Result<Vec<i64>> {
        let mut ms = self.engine.input_shape("t")?;
        ms[0] = b as i64;
        Ok(ms)
    }

    /// The last call's velocity output (bf16 bits).
    pub fn last_v(&self, gpu: &Gpu) -> Result<Vec<u16>> {
        Ok(from_bytes(&gpu.read_raw(self.last_v.0, self.last_v.1)?))
    }

    pub fn has_pointer(&self) -> bool {
        self.engine.has("pointer")
    }

    /// Text position each audio frame attends to most in layer 0 (cond row) of the last call.
    pub fn pointer(&self, gpu: &Gpu) -> Result<Vec<i32>> {
        let (p, n) = self.last_pointer;
        if p == 0 {
            bail!("this DiT plan has no pointer output");
        }
        Ok(from_bytes(&gpu.read_raw(p, n * 4)?))
    }
}

pub struct Codec {
    pub engine: Model,
    pool: Pool,
    pub hop: usize,
    /// Reusable host staging buffers for FP16 latent input / FP16 audio output (avoids per-call alloc + extra copy).
    half_in: Vec<f16>,
    half_out: Vec<f16>,
}

impl Codec {
    pub fn load(path: &Path, hop: usize) -> Result<Self> {
        Ok(Self::from_engine(Model::load(path)?, hop))
    }

    pub fn from_engine(engine: Model, hop: usize) -> Self {
        Codec { engine, pool: Pool::default(), hop, half_in: Vec::new(), half_out: Vec::new() }
    }

    /// latent (T, 32) as f32 -> waveform (f32). FP16 plan, scratch sized for this length.
    pub fn decode(&mut self, gpu: &Gpu, latent: &[f32], frames: usize, scratch: &mut Pool) -> Result<Vec<f32>> {
        let audio = self.decode_unchecked(gpu, latent, frames, scratch)?;
        if audio.iter().any(|v| !v.is_finite()) {
            bail!("codec produced non-finite samples (Python falls back to the PyTorch codec here)");
        }
        Ok(audio)
    }

    /// Decode `spans` of the latent with MARGIN frames of context on each side (thrown away), as
    /// stream_decode.StreamingDecode does; equal to one decode for the TensorRT codec.
    /// `sink` gets every window except the last (the runtime may still trim the tail).
    pub fn decode_windows(&mut self, gpu: &Gpu, latent: &[f32], frames: usize, spans: &[(usize, usize)],
                          scratch: &mut Pool, mut sink: Option<&mut dyn FnMut(&[f32])>) -> Result<Vec<f32>> {
        let d = LATENT_DIM;
        let hop = self.hop;
        let mut out = Vec::with_capacity(frames * hop);
        for &(start, end) in spans {
            let lo = start.saturating_sub(STREAM_MARGIN);
            let hi = frames.min(end + STREAM_MARGIN);
            let audio = self.decode(gpu, &latent[lo * d..hi * d], hi - lo, scratch)?;
            let a = (start - lo) * hop;
            let piece = &audio[a..a + (end - start) * hop];
            if end < frames {
                if let Some(s) = sink.as_mut() {
                    s(piece);
                }
            }
            out.extend_from_slice(piece);
        }
        Ok(out)
    }

    pub fn release_scratch(&mut self) {
        self.pool.clear();
        self.half_in.clear();
        self.half_in.shrink_to_fit();
        self.half_out.clear();
        self.half_out.shrink_to_fit();
    }

    /// The most latent frames one run of the plan takes (its profile; 750 = 30 s for the codec plans of both
    /// engines). KATARIBE_CODEC_MAX_FRAMES lowers it, to check the windowed decode on short lines.
    fn max_frames(&self) -> usize {
        let plan = self.engine.max_dim("latent", 1).map(|m| m as usize).unwrap_or(usize::MAX);
        let forced = std::env::var("KATARIBE_CODEC_MAX_FRAMES").ok().and_then(|v| v.parse::<usize>().ok());
        forced.map_or(plan, |f| plan.min(f.max(4 * STREAM_MARGIN + 1)))
    }

    /// Like `decode`, without the finite check (the caller checks the part it keeps). A latent longer than the
    /// plan takes (a v5 line runs up to 60 s) is decoded in windows with STREAM_MARGIN frames of context on each
    /// side, the same samples as one run (see SegmentDecoder); Python decodes those lines with PyTorch instead.
    fn decode_unchecked(&mut self, gpu: &Gpu, latent: &[f32], frames: usize, scratch: &mut Pool) -> Result<Vec<f32>> {
        let max = self.max_frames();
        if frames <= max {
            return self.decode_once(gpu, latent, frames, scratch);
        }
        let chunk = max - 2 * STREAM_MARGIN;
        let mut out = Vec::with_capacity(frames * self.hop);
        for (start, end) in windows(frames, chunk, &[chunk]) {
            let lo = start.saturating_sub(STREAM_MARGIN);
            let hi = frames.min(end + STREAM_MARGIN);
            let audio = self.decode_once(gpu, &latent[lo * LATENT_DIM..hi * LATENT_DIM], hi - lo, scratch)?;
            let a = (start - lo) * self.hop;
            out.extend_from_slice(&audio[a..a + (end - start) * self.hop]);
        }
        Ok(out)
    }

    /// One run of the plan.
    fn decode_once(&mut self, gpu: &Gpu, latent: &[f32], frames: usize, scratch: &mut Pool) -> Result<Vec<f32>> {
        use half::slice::HalfFloatSliceExt;
        self.half_in.resize(latent.len(), f16::ZERO);
        self.half_in.convert_from_f32_slice(latent);
        let half_bytes = unsafe { std::slice::from_raw_parts(self.half_in.as_ptr() as *const u8, self.half_in.len() * 2) };
        let lb = self.pool.get(gpu, "latent", half_bytes.len())?;
        gpu.write(lb, half_bytes)?;
        let lp = lb.ptr(gpu);
        let outs = self.engine.run(gpu, &[("latent", vec![1, frames as i64, LATENT_DIM as i64], lp)], &mut self.pool, "",
                                   scratch)?;
        let (_, ashape, ap) = &outs[0];
        let elems = ashape.iter().product::<i64>() as usize;
        self.half_out.resize(elems, f16::ZERO);
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(self.half_out.as_mut_ptr() as *mut u8, elems * 2) };
        gpu.read_raw_into(*ap, out_bytes)?;
        let mut audio = vec![0f32; elems];
        self.half_out.convert_to_f32_slice(&mut audio); // F16C when the CPU has it; exact either way
        Ok(audio)
    }
}

/// Codec output of any frame range [a, b) of a latent, decoded as its own sequence, put together from one
/// decode of the whole latent plus short edge windows. A frame of the TensorRT codec depends on at most
/// STREAM_MARGIN latent frames on each side (the streaming windows rely on the same fact and are checked
/// bit for bit by `decode-check` / `margin-check`): so frame f of the segment equals frame f of the whole
/// decode when the segment holds f's context on both sides (or shares the sequence edge), and the first /
/// last STREAM_MARGIN frames next to an inner edge come from a 2*STREAM_MARGIN window at that edge.
/// This replaces post_process's separate decodes of the trimmed edges (up to 2 s each) and of the trimmed line.
pub struct SegmentDecoder {
    latent: Vec<f32>,
    total: usize,
    full: Vec<f32>,
    hop: usize,
}

impl SegmentDecoder {
    /// Decode the whole latent once (in `chunk` frame windows when set, as the low-VRAM decode does).
    pub fn new(gpu: &Gpu, codec: &mut Codec, latent: Vec<f32>, chunk: Option<usize>, scratch: &mut Pool) -> Result<Self> {
        let total = latent.len() / LATENT_DIM;
        let full = match chunk.filter(|&c| total > c + 2 * STREAM_MARGIN) {
            Some(c) => {
                let mut out = Vec::with_capacity(total * codec.hop);
                for (start, end) in windows(total, c, &[c]) {
                    let lo = start.saturating_sub(STREAM_MARGIN);
                    let hi = total.min(end + STREAM_MARGIN);
                    let audio = codec.decode_unchecked(gpu, &latent[lo * LATENT_DIM..hi * LATENT_DIM], hi - lo, scratch)?;
                    let a = (start - lo) * codec.hop;
                    out.extend_from_slice(&audio[a..a + (end - start) * codec.hop]);
                }
                out
            }
            None => codec.decode_unchecked(gpu, &latent, total, scratch)?,
        };
        Ok(SegmentDecoder { latent, total, full, hop: codec.hop })
    }

    /// The waveform `Codec::decode` gives for latent frames [a, b) (with its non-finite check).
    pub fn segment(&self, gpu: &Gpu, codec: &mut Codec, a: usize, b: usize, scratch: &mut Pool) -> Result<Vec<f32>> {
        let (m, hop, d) = (STREAM_MARGIN, self.hop, LATENT_DIM);
        let left = a > 0; // an inner edge: the frames next to it lose their context
        let right = b < self.total;
        let audio = if (a, b) == (0, self.total) {
            self.full.clone()
        } else if b - a < 4 * m + 1 {
            codec.decode_unchecked(gpu, &self.latent[a * d..b * d], b - a, scratch)?
        } else {
            let mut out = Vec::with_capacity((b - a) * hop);
            let mid_lo = if left { a + m } else { a };
            let mid_hi = if right { b - m } else { b };
            if left {
                let w = codec.decode_unchecked(gpu, &self.latent[a * d..(a + 2 * m) * d], 2 * m, scratch)?;
                out.extend_from_slice(&w[..m * hop]);
            }
            out.extend_from_slice(&self.full[mid_lo * hop..mid_hi * hop]);
            if right {
                let w = codec.decode_unchecked(gpu, &self.latent[(b - 2 * m) * d..b * d], 2 * m, scratch)?;
                out.extend_from_slice(&w[m * hop..]);
            }
            out
        };
        if audio.iter().any(|v| !v.is_finite()) {
            bail!("codec produced non-finite samples (Python falls back to the PyTorch codec here)");
        }
        Ok(audio)
    }

    /// Direct slice of the full decode for silence measurement (avoids redundant 20-frame edge re-decode).
    pub fn slice_full(&self, a: usize, b: usize) -> &[f32] {
        &self.full[a * self.hop..b * self.hop]
    }

    /// Consuming version of `segment`: moves `self.full` without cloning when the whole line is kept.
    pub fn into_segment(self, gpu: &Gpu, codec: &mut Codec, a: usize, b: usize, scratch: &mut Pool) -> Result<Vec<f32>> {
        if (a, b) == (0, self.total) {
            if self.full.iter().any(|v| !v.is_finite()) {
                bail!("codec produced non-finite samples (Python falls back to the PyTorch codec here)");
            }
            return Ok(self.full);
        }
        self.segment(gpu, codec, a, b, scratch)
    }

    pub fn total(&self) -> usize {
        self.total
    }
}

pub const STREAM_FIRST: usize = 12; // 0.48 s
/// Window sizes after the first one. Every window costs ~2 ms plus its 2 x STREAM_MARGIN context frames, so
/// they double up to 192 frames (7.7 s) instead of staying at 48 (Python's 24, 48, 48, ...): the audio is the
/// same bit for bit (any tiling is), each window still arrives long before the audio sent so far has played.
pub const STREAM_NEXT: [usize; 4] = [24, 48, 96, 192];
pub const STREAM_MARGIN: usize = 10;

/// stream_decode.windows: (start, end) latent-frame ranges tiling `total`.
pub fn windows(total: usize, first: usize, sizes: &[usize]) -> Vec<(usize, usize)> {
    let (mut start, mut index, mut out) = (0usize, 0usize, Vec::new());
    while start < total {
        let size = if index == 0 { first } else { sizes[(index - 1).min(sizes.len() - 1)] };
        out.push((start, (start + size).min(total)));
        start += size;
        index += 1;
    }
    out
}

/// How the final decode runs: streamed windows to a sink, fixed windows (low VRAM), or in one piece.
pub struct DecodeMode<'a> {
    pub sink: Option<&'a mut dyn FnMut(&[f32])>,
    pub chunk_frames: Option<usize>,
}

pub const CFG_ZERO_INIT_MAX_DT: f32 = 0.05;

/// Number of leading Zero-Init steps to skip (matches Python rf.cfg_zero_skip_steps).
/// Only skips initial steps whose width `t[i] - t[i + 1]` is below `CFG_ZERO_INIT_MAX_DT`
/// and keeps at least one active step, so linear or very-low-step (<= 4) schedules fall back
/// safely to s* scaling alone.
pub fn cfg_zero_skip_steps(t_schedule: &[f32], cfg_zero_star: bool, init_steps: usize) -> usize {
    if !cfg_zero_star || init_steps == 0 || t_schedule.len() < 2 {
        return 0;
    }
    let steps = t_schedule.len() - 1;
    if steps <= init_steps {
        return 0;
    }
    let mut skip = 0;
    for i in 0..init_steps {
        if t_schedule[i] - t_schedule[i + 1] < CFG_ZERO_INIT_MAX_DT {
            skip += 1;
        } else {
            break;
        }
    }
    skip
}

/// Optimal CFG-Zero* projection scale s* = bf16(dot(v_cond, v_uncond) / max(||v_uncond||^2, 1e-8)).
pub fn cfg_zero_scale(c0: &[u16], ck: &[u16]) -> f32 {
    let mut dot = 0.0f32;
    let mut den = 0.0f32;
    for (&a, &b) in c0.iter().zip(ck.iter()) {
        let fa = bf(a);
        let fb = bf(b);
        dot += fa * fb;
        den += fb * fb;
    }
    bf(to_bf(dot / den.max(1e-8)))
}

pub struct CfgSetup {
    /// Guidance scale per unconditional branch, in plan batch order after the cond row.
    pub scales: Vec<f32>,
    pub cfg_min_t: f64,
    pub cfg_max_t: f64,
    /// CFG-Zero*: optimal s* projection scaling and Zero-Init step skip.
    pub cfg_zero_star: bool,
    pub cfg_zero_init_steps: usize,
}

#[derive(Default, Debug, Clone)]
pub struct SampleStats {
    pub plan_ms: f64,
    pub host_ms: f64,
    pub total_ms: f64,
    pub calls: Vec<usize>,
}

/// What the per-call hook tells the sampler.
pub enum Ctl {
    Continue,
    Stop,
}

/// Euler RF sampling with independent CFG (rf.sample_euler_rf_cfg, bf16 rounding step by step).
/// `cfg_slices`: the CFG batch (cond row first) split into plan-sized pieces, as run_engine.Adapter.run does.
/// `mod_ptr(step, batch)` gives the device pointer of that step's adaLN mod rows for that batch.
/// `on_call(call_index, dit)` runs after every DiT call (the cond row's pointer is readable then);
/// returning Stop ends sampling early (None).
#[allow(clippy::too_many_arguments)]
pub fn sample(
    gpu: &Gpu,
    dit: &mut Dit,
    x_init: &[u16],
    t_len: usize,
    t_schedule: &[f32],
    cfg: &CfgSetup,
    cfg_slices: &[DitStatic],
    cond_static: &DitStatic,
    mod_ptr: &dyn Fn(usize, usize) -> u64,
    scratch: &mut Pool,
    mut on_call: impl FnMut(usize, &Dit, &Gpu) -> Result<Ctl>,
) -> Result<(Option<Vec<u16>>, SampleStats)> {
    if dit.is_trt() && !gpu.is_host() && std::env::var("KATARIBE_GPU_LOOP").map(|v| v != "0").unwrap_or(true) {
        return sample_gpu(gpu, dit, x_init, t_len, t_schedule, cfg, cfg_slices, cond_static, mod_ptr, scratch, on_call);
    }
    let start = Instant::now();
    let plan_before = dit.gpu_ms;
    let n = t_len * LATENT_DIM;
    let mut x = x_init.to_vec();
    let mut stats = SampleStats::default();
    let steps = t_schedule.len() - 1;
    let finish = |stats: &mut SampleStats, dit: &Dit| {
        stats.total_ms = start.elapsed().as_secs_f64() * 1e3;
        stats.plan_ms = dit.gpu_ms - plan_before;
        stats.host_ms = stats.total_ms - stats.plan_ms;
    };
    let skip = cfg_zero_skip_steps(t_schedule, cfg.cfg_zero_star, cfg.cfg_zero_init_steps);
    for i in skip..steps {
        let t = t_schedule[i];
        // t_next - t is a 0-dim f32 CUDA tensor; torch casts it to the common dtype (bf16)
        // before multiplying with the bf16 velocity, so round it first.
        let dt = bf(to_bf(t_schedule[i + 1] - t));
        let use_cfg = !cfg.scales.is_empty() && cfg.cfg_min_t <= t as f64 && t as f64 <= cfg.cfg_max_t;
        let v: Vec<u16> = if use_cfg {
            let mut out: Vec<u16> = Vec::with_capacity(n * (cfg.scales.len() + 1));
            let mut first = true;
            for piece in cfg_slices {
                let b = piece.batch;
                let mut xin = Vec::with_capacity(n * b);
                for _ in 0..b {
                    xin.extend_from_slice(&x);
                }
                out.extend(dit.run(gpu, &xin, t_len, mod_ptr(i, b), piece, scratch)?);
                if first {
                    // the pointer belongs to the cond row (first slice); later slices must not count as calls
                    first = false;
                    if let Ctl::Stop = on_call(i, dit, gpu)? {
                        finish(&mut stats, dit);
                        return Ok((None, stats));
                    }
                }
            }
            let c0 = &out[..n];
            let mut v = c0.to_vec();
            for (k, &s) in cfg.scales.iter().enumerate() {
                let ck = &out[(k + 1) * n..(k + 2) * n];
                if cfg.cfg_zero_star {
                    let s_star = cfg_zero_scale(c0, ck);
                    for j in 0..n {
                        let su = to_bf(s_star * bf(ck[j]));
                        let d = to_bf(bf(c0[j]) - bf(su));
                        let m = to_bf(s * bf(d));
                        v[j] = to_bf(bf(v[j]) + bf(m));
                    }
                } else {
                    for j in 0..n {
                        let d = to_bf(bf(c0[j]) - bf(ck[j]));
                        let m = to_bf(s * bf(d));
                        v[j] = to_bf(bf(v[j]) + bf(m));
                    }
                }
            }
            stats.calls.push(cfg.scales.len() + 1);
            v
        } else {
            let out = dit.run(gpu, &x, t_len, mod_ptr(i, 1), cond_static, scratch)?;
            stats.calls.push(1);
            if let Ctl::Stop = on_call(i, dit, gpu)? {
                finish(&mut stats, dit);
                return Ok((None, stats));
            }
            out
        };
        for j in 0..n {
            let step = to_bf(bf(v[j]) * dt);
            x[j] = to_bf(bf(x[j]) + bf(step));
        }
    }
    finish(&mut stats, dit);
    Ok((Some(x), stats))
}

/// `sample` with the whole loop on the GPU: x and the velocities stay in device buffers, the CFG combination and
/// the Euler update are one kernel (kernels/euler.cu, same rounding as the host loop), and nothing waits for the
/// GPU between steps (the host queues step i+1 while step i runs). Only the length-check hook reads back (the
/// pointer at the last call) and the final x is copied to the host. Same result as `sample`, bit for bit.
#[allow(clippy::too_many_arguments)]
fn sample_gpu(
    gpu: &Gpu,
    dit: &mut Dit,
    x_init: &[u16],
    t_len: usize,
    t_schedule: &[f32],
    cfg: &CfgSetup,
    cfg_slices: &[DitStatic],
    cond_static: &DitStatic,
    mod_ptr: &dyn Fn(usize, usize) -> u64,
    scratch: &mut Pool,
    mut on_call: impl FnMut(usize, &Dit, &Gpu) -> Result<Ctl>,
) -> Result<(Option<Vec<u16>>, SampleStats)> {
    let start = Instant::now();
    let n = t_len * LATENT_DIM;
    let mut stats = SampleStats::default();
    let steps = t_schedule.len() - 1;
    let rows: usize = cfg_slices.iter().map(|s| s.batch).sum();
    // device buffers: x, the replicated plan input per batch size, all velocity rows of a step
    let xp = dit.pool.ptr(gpu, "g.x", n * 2)?;
    gpu.write_raw(xp, as_bytes(x_init))?;
    let vall = dit.pool.ptr(gpu, "g.vall", rows.max(1) * n * 2)?;
    let z_scales = dit.pool.ptr(gpu, "g.czs", 16)?;
    let mut xin: Vec<(usize, u64)> = Vec::new();
    for b in cfg_slices.iter().map(|s| s.batch).filter(|&b| b > 1) {
        if !xin.iter().any(|(k, _)| *k == b) {
            xin.push((b, dit.pool.ptr(gpu, &format!("g.xin{b}"), b * n * 2)?));
        }
    }
    let finish = |stats: &mut SampleStats| {
        stats.total_ms = start.elapsed().as_secs_f64() * 1e3;
        stats.plan_ms = stats.total_ms; // the plan calls are not timed one by one any more
        stats.host_ms = 0.0;
    };
    let cfg_steps: Vec<bool> = (0..steps)
        .map(|i| {
            let t = t_schedule[i] as f64;
            !cfg.scales.is_empty() && cfg.cfg_min_t <= t && t <= cfg.cfg_max_t
        })
        .collect();
    let t_shape_1 = dit.t_shape(1)?;
    let t_shapes_cfg: Vec<Vec<i64>> = cfg_slices.iter().map(|s| dit.t_shape(s.batch)).collect::<Result<_>>()?;
    let mut fast_cfg: Vec<Option<GraphFastPath>> = vec![None; cfg_slices.len()];
    let mut fast_cond: Option<GraphFastPath> = None;
    let multi_slice = cfg_slices.len() > 1;
    let skip = cfg_zero_skip_steps(t_schedule, cfg.cfg_zero_star, cfg.cfg_zero_init_steps);
    for i in skip..steps {
        let t = t_schedule[i];
        let dt = bf(to_bf(t_schedule[i + 1] - t));
        let use_cfg = cfg_steps[i];
        // Only capture a CUDA graph when at least one later step will reuse the same mode
        let allow_capture = cfg_steps[i + 1..].iter().any(|&c| c == use_cfg);
        let (v, scales): (u64, &[f32]) = if use_cfg {
            let mut row = 0usize;
            let mut single_vp = 0u64;
            for (si, piece) in cfg_slices.iter().enumerate() {
                let b = piece.batch;
                let input = if b == 1 {
                    xp
                } else {
                    let p = xin.iter().find(|(k, _)| *k == b).unwrap().1;
                    for j in 0..b {
                        gpu.dtod(p + (j * n * 2) as u64, xp, n * 2)?;
                    }
                    p
                };
                let (vp, vbytes) = if let Some(fp) = fast_cfg[si] {
                    if let Some(res) = dit.replay_fast(gpu, &fp, mod_ptr(i, b), scratch)? {
                        res
                    } else {
                        let (vp, vbytes, next_fp) = dit.enqueue_trt_ext(gpu, input, t_len, mod_ptr(i, b), piece, scratch,
                                                                        &t_shapes_cfg[si], allow_capture)?;
                        fast_cfg[si] = next_fp;
                        (vp, vbytes)
                    }
                } else {
                    let (vp, vbytes, next_fp) = dit.enqueue_trt_ext(gpu, input, t_len, mod_ptr(i, b), piece, scratch,
                                                                    &t_shapes_cfg[si], allow_capture)?;
                    fast_cfg[si] = next_fp;
                    (vp, vbytes)
                };
                if multi_slice {
                    gpu.dtod(vall + (row * n * 2) as u64, vp, vbytes.min(b * n * 2))?;
                } else {
                    single_vp = vp;
                }
                row += b;
                dit.calls += 1;
                if si == 0 {
                    // the pointer belongs to the cond row (first slice); later slices must not count as calls
                    if let Ctl::Stop = on_call(i, dit, gpu)? {
                        finish(&mut stats);
                        return Ok((None, stats));
                    }
                }
            }
            stats.calls.push(cfg.scales.len() + 1);
            (if multi_slice { vall } else { single_vp }, &cfg.scales)
        } else {
            let (vp, _) = if let Some(fp) = fast_cond {
                if let Some(res) = dit.replay_fast(gpu, &fp, mod_ptr(i, 1), scratch)? {
                    res
                } else {
                    let (vp, vbytes, next_fp) = dit.enqueue_trt_ext(gpu, xp, t_len, mod_ptr(i, 1), cond_static, scratch,
                                                                    &t_shape_1, allow_capture)?;
                    fast_cond = next_fp;
                    (vp, vbytes)
                }
            } else {
                let (vp, vbytes, next_fp) = dit.enqueue_trt_ext(gpu, xp, t_len, mod_ptr(i, 1), cond_static, scratch,
                                                                &t_shape_1, allow_capture)?;
                fast_cond = next_fp;
                (vp, vbytes)
            };
            dit.calls += 1;
            stats.calls.push(1);
            if let Ctl::Stop = on_call(i, dit, gpu)? {
                finish(&mut stats);
                return Ok((None, stats));
            }
            (vp, &[])
        };
        if cfg.cfg_zero_star && !scales.is_empty() {
            gpu.euler_cfg_zero(xp, v, n, scales, z_scales, dt)?;
        } else {
            gpu.euler_cfg(xp, v, n, scales, dt)?;
        }
    }
    let x: Vec<u16> = from_bytes(&gpu.read_raw(xp, n * 2)?);
    finish(&mut stats);
    Ok((Some(x), stats))
}

/// inference_runtime.leading_silence_seconds: 10 ms RMS windows below max - 40 dB count as silence.
pub fn leading_silence_seconds(samples: &[f32], rate: usize) -> f64 {
    let window = (rate / 100).max(1);
    let count = samples.len() / window;
    if count == 0 {
        return 0.0;
    }
    let rms: Vec<f32> = (0..count)
        .map(|w| {
            let s = &samples[w * window..(w + 1) * window];
            (s.iter().map(|v| v * v).sum::<f32>() / window as f32).sqrt()
        })
        .collect();
    let max = rms.iter().cloned().fold(f32::MIN, f32::max);
    let thr = max * 10f32.powf(-40.0 / 20.0);
    let first = rms.iter().position(|&r| r > thr).unwrap_or(count);
    (first * window) as f64 / rate as f64
}

/// inference_runtime.find_flattening_point on a bf16 latent (T, D).
/// Uses O(T * D) per-frame prefix sums instead of an O(T * window * D) inner scan.
pub fn find_flattening_point(latent: &[u16], t_len: usize, window: usize, std_thr: f32, mean_thr: f32) -> usize {
    let values: Vec<f32> = latent.iter().map(|&b| bf(b)).collect();
    flattening_point(&values, t_len, window, std_thr, mean_thr, |v| bf(to_bf(v)))
}

/// The same for a latent of any dtype: `round` rounds to it (statistics and thresholds are compared in that dtype).
pub fn flattening_point(latent: &[f32], t_len: usize, window: usize, std_thr: f32, mean_thr: f32,
                        round: impl Fn(f32) -> f32) -> usize {
    if t_len == 0 || window == 0 {
        return t_len;
    }
    let d = LATENT_DIM;
    let std_thr = round(std_thr); // the python float is compared in the latent dtype
    let mean_thr = round(mean_thr);
    let mut pref_sum = Vec::with_capacity(t_len + 1);
    let mut pref_sq = Vec::with_capacity(t_len + 1);
    pref_sum.push(0.0f64);
    pref_sq.push(0.0f64);
    let (mut acc_s, mut acc_q) = (0.0f64, 0.0f64);
    for t in 0..t_len {
        let mut rs = 0.0f64;
        let mut rq = 0.0f64;
        for &v in &latent[t * d..(t + 1) * d] {
            let v = v as f64;
            rs += v;
            rq += v * v;
        }
        acc_s += rs;
        acc_q += rq;
        pref_sum.push(acc_s);
        pref_sq.push(acc_q);
    }
    let n = (window * d) as f64;
    for i in 0..t_len {
        let end = (i + window).min(t_len);
        let sum = pref_sum[end] - pref_sum[i];
        let sq = pref_sq[end] - pref_sq[i];
        let mean = sum / n;
        let var = (sq / n - mean * mean).max(0.0);
        let std = var.sqrt() as f32;
        if round(std) < std_thr && round(mean as f32).abs() < mean_thr {
            return i;
        }
    }
    t_len
}

pub struct PostResult {
    pub audio: Vec<f32>,
    /// the latent after the edge cuts
    pub z: Vec<u16>,
    pub head_cut: usize,
    pub tail_cut: usize,
    pub frames: usize,
    pub decode_ms: f64,
    pub trim_ms: f64,
}

/// inference_runtime._edge_silence_seconds: decode up to 2 s at that edge and measure its silence.
fn edge_silence_seconds(gpu: &Gpu, codec: &mut Codec, latent: &[u16], rate: usize, at_end: bool,
                        scratch: &mut Pool) -> Result<f64> {
    let d = LATENT_DIM;
    let total = latent.len() / d;
    let frames = total.min(2 * rate / codec.hop);
    if frames == 0 {
        return Ok(0.0);
    }
    let part = if at_end { &latent[(total - frames) * d..] } else { &latent[..frames * d] };
    let part: Vec<f32> = part.iter().map(|&v| bf(v)).collect();
    let audio = codec.decode(gpu, &part, frames, scratch)?;
    Ok(if at_end {
        let flipped: Vec<f32> = audio.iter().rev().cloned().collect();
        leading_silence_seconds(&flipped, rate)
    } else {
        leading_silence_seconds(&audio, rate)
    })
}

/// Edge trims (inference_runtime._edge_trim_frames), final decode, flattening-point cut.
/// `gap`: (previous line's trailing silence, prefix_gap_scale, prefix_gap_max) when a continued
/// line's leading silence should be shortened.
#[allow(clippy::too_many_arguments)]
pub fn post_process(gpu: &Gpu, codec: &mut Codec, z: &[u16], latent_steps: usize, target_samples: usize, rate: usize,
                    tail_silence_max: Option<f64>, gap: Option<(f64, f64, Option<f64>)>,
                    scratch: &mut Pool, mode: DecodeMode) -> Result<PostResult> {
    let cpu = crate::backend::current() == crate::backend::Backend::Cpu;
    let mode = if cpu && mode.chunk_frames.is_none() {
        // CPU: decode long lines in windows so the codec's working memory stays bounded (~1.3 GB at 150 frames
        // instead of 2.6 GB at 338 frames / 4.5 GB at 750); the result equals one decode (margin 10 frames)
        DecodeMode { sink: mode.sink, chunk_frames: Some(CPU_CHUNK_FRAMES) }
    } else {
        mode
    };
    if mode.sink.is_none() && segment_decode_enabled() {
        // one decode of the whole latent; the edges and the trimmed line are taken from it (every backend)
        return post_process_segments(gpu, codec, z, latent_steps, target_samples, rate, tail_silence_max, gap, scratch,
                                     mode.chunk_frames, None);
    }
    let d = LATENT_DIM;
    let hop = codec.hop;
    let fps = rate as f64 / hop as f64;
    let mut z: Vec<u16> = z[..latent_steps * d].to_vec();
    let total = latent_steps;
    let (mut head_cut, mut tail_cut) = (0usize, 0usize);
    let mut target = target_samples;
    let t0 = Instant::now();
    if let Some((tail_before, scale, gap_max)) = gap {
        let head = edge_silence_seconds(gpu, codec, &z, rate, false, scratch)?;
        let tail_before = tail_before.max(0.0);
        let mut g = (tail_before + head) * scale.clamp(0.0, 1.0);
        if let Some(m) = gap_max {
            g = g.min(m);
        }
        let keep = 0.05f64.max(g - tail_before);
        head_cut = (((head - keep) * fps) as i64).min(total as i64 - 1).max(0) as usize;
    }
    if let Some(max) = tail_silence_max {
        if total - head_cut > 1 {
            let tail = edge_silence_seconds(gpu, codec, &z[head_cut * d..], rate, true, scratch)?;
            let keep = max.max(0.05);
            tail_cut = (((tail - keep) * fps) as i64).min((total - head_cut - 1) as i64).max(0) as usize;
        }
    }
    let trim_ms = t0.elapsed().as_secs_f64() * 1e3;
    if head_cut > 0 || tail_cut > 0 {
        z = z[head_cut * d..(total - tail_cut) * d].to_vec();
        target = (z.len() / d) * hop;
    }
    let frames = z.len() / d;
    let t1 = Instant::now();
    let latent: Vec<f32> = z.iter().map(|&v| bf(v)).collect();
    let DecodeMode { sink, chunk_frames } = mode;
    let mut audio = if sink.is_some() && frames > STREAM_FIRST + STREAM_MARGIN {
        codec.decode_windows(gpu, &latent, frames, &windows(frames, STREAM_FIRST, &STREAM_NEXT), scratch, sink)?
    } else if let Some(chunk) = chunk_frames.filter(|&c| frames > c + 2 * STREAM_MARGIN) {
        codec.decode_windows(gpu, &latent, frames, &windows(frames, chunk, &[chunk]), scratch, None)?
    } else {
        codec.decode(gpu, &latent, frames, scratch)?
    };
    let mut max_samples = target;
    let flat = find_flattening_point(&z, frames, 20, 0.05, 0.1);
    if flat * hop > 0 {
        max_samples = max_samples.min(flat * hop);
    }
    audio.truncate(max_samples);
    let decode_ms = t1.elapsed().as_secs_f64() * 1e3;
    Ok(PostResult { audio, z, head_cut, tail_cut, frames, decode_ms, trim_ms })
}

pub const CPU_CHUNK_FRAMES: usize = 150;

/// KATARIBE_SEGMENT_DECODE=0 goes back to decoding every trimmed edge and the trimmed line separately.
pub fn segment_decode_enabled() -> bool {
    std::env::var("KATARIBE_SEGMENT_DECODE").map(|v| v != "0").unwrap_or(true)
}

/// post_process without streaming: the same edge measurements, cuts and final audio, but every decode is
/// taken from one decode of the whole latent (SegmentDecoder) instead of decoding up to 2 s at each edge and
/// then the trimmed line again. `parent`: an existing decode whose frames [0, latent_steps) are this z
/// (the lookahead decode of the joined lines).
#[allow(clippy::too_many_arguments)]
pub fn post_process_segments(gpu: &Gpu, codec: &mut Codec, z: &[u16], latent_steps: usize, target_samples: usize,
                             rate: usize, tail_silence_max: Option<f64>, gap: Option<(f64, f64, Option<f64>)>,
                             scratch: &mut Pool, chunk_frames: Option<usize>, parent: Option<SegmentDecoder>)
                             -> Result<PostResult> {
    let d = LATENT_DIM;
    let hop = codec.hop;
    let fps = rate as f64 / hop as f64;
    let total = latent_steps;
    let t_full = Instant::now();
    let seg = match parent {
        Some(p) if p.total() >= total => p,
        _ => SegmentDecoder::new(gpu, codec, z[..total * d].iter().map(|&v| bf(v)).collect(), chunk_frames, scratch)?,
    };
    let full_ms = t_full.elapsed().as_secs_f64() * 1e3;
    let edge = 2 * rate / hop; // edge_silence_seconds: up to 2 s
    let (mut head_cut, mut tail_cut) = (0usize, 0usize);
    let mut target = target_samples;
    let t0 = Instant::now();
    if let Some((tail_before, scale, gap_max)) = gap {
        let head = if total.min(edge) == 0 {
            0.0
        } else {
            leading_silence_seconds(seg.slice_full(0, total.min(edge)), rate)
        };
        let tail_before = tail_before.max(0.0);
        let mut g = (tail_before + head) * scale.clamp(0.0, 1.0);
        if let Some(m) = gap_max {
            g = g.min(m);
        }
        let keep = 0.05f64.max(g - tail_before);
        head_cut = (((head - keep) * fps) as i64).min(total as i64 - 1).max(0) as usize;
    }
    if let Some(max) = tail_silence_max {
        if total - head_cut > 1 {
            let frames = (total - head_cut).min(edge);
            let audio = seg.slice_full(total - frames, total);
            let flipped: Vec<f32> = audio.iter().rev().cloned().collect();
            let tail = leading_silence_seconds(&flipped, rate);
            let keep = max.max(0.05);
            tail_cut = (((tail - keep) * fps) as i64).min((total - head_cut - 1) as i64).max(0) as usize;
        }
    }
    let trim_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let z: Vec<u16> = z[head_cut * d..(total - tail_cut) * d].to_vec();
    if head_cut > 0 || tail_cut > 0 {
        target = (z.len() / d) * hop;
    }
    let frames = z.len() / d;
    let mut audio = seg.into_segment(gpu, codec, head_cut, total - tail_cut, scratch)?;
    let mut max_samples = target;
    let flat = find_flattening_point(&z, frames, 20, 0.05, 0.1);
    if flat * hop > 0 {
        max_samples = max_samples.min(flat * hop);
    }
    audio.truncate(max_samples);
    let decode_ms = full_ms + t1.elapsed().as_secs_f64() * 1e3;
    Ok(PostResult { audio, z, head_cut, tail_cut, frames, decode_ms, trim_ms })
}

/// 16-bit PCM WAV writer (libsndfile exact, single bulk write).
pub fn write_wav(path: &Path, audio: &[f32], rate: usize) -> Result<()> {
    let bytes = crate::audio::pcm16_wav_bytes(audio, rate as u32);
    std::fs::write(path, bytes)?;
    Ok(())
}

#[cfg(test)]
mod cfg_zero_tests {
    use super::*;
    use crate::pipeline::t_schedule;

    #[test]
    fn skip_steps_matches_python_guard() {
        assert_eq!(cfg_zero_skip_steps(&t_schedule(16, -1.0), true, 1), 1);
        assert_eq!(cfg_zero_skip_steps(&t_schedule(8, -1.0), true, 1), 1);
        assert_eq!(cfg_zero_skip_steps(&t_schedule(6, -1.0), true, 1), 1);
        assert_eq!(cfg_zero_skip_steps(&t_schedule(5, -1.0), true, 1), 1);
        assert_eq!(cfg_zero_skip_steps(&t_schedule(4, -1.0), true, 1), 0);
        assert_eq!(cfg_zero_skip_steps(&t_schedule(8, 0.0), true, 1), 0);
        assert_eq!(cfg_zero_skip_steps(&t_schedule(16, -1.0), false, 1), 0);
        assert_eq!(cfg_zero_skip_steps(&t_schedule(16, -1.0), true, 0), 0);
        assert_eq!(cfg_zero_skip_steps(&t_schedule(1, -1.0), true, 1), 0);
    }

    #[test]
    fn scale_projects_uncond_onto_cond() {
        let c0: Vec<u16> = [2.0f32, 4.0, -6.0, 8.0].iter().map(|&v| to_bf(v)).collect();
        let ck: Vec<u16> = [1.0f32, 2.0, -3.0, 4.0].iter().map(|&v| to_bf(v)).collect();
        assert!((cfg_zero_scale(&c0, &ck) - 2.0).abs() < 1e-3);
        let zeros = vec![to_bf(0.0); 4];
        assert_eq!(cfg_zero_scale(&c0, &zeros), 0.0);
    }

    fn find_flattening_point_naive(latent: &[u16], t_len: usize, window: usize, std_thr: f32, mean_thr: f32) -> usize {
        if t_len == 0 || window == 0 {
            return t_len;
        }
        let d = LATENT_DIM;
        let std_thr = bf(to_bf(std_thr));
        let mean_thr = bf(to_bf(mean_thr));
        let fvals: Vec<f32> = latent[..t_len * d].iter().map(|&v| bf(v)).collect();
        let n = (window * d) as f32;
        for i in 0..t_len {
            let valid_rows = window.min(t_len - i);
            let slice = &fvals[i * d..(i + valid_rows) * d];
            let mean = slice.iter().sum::<f32>() / n;
            let pad_zeros = (window - valid_rows) * d;
            let var_sum: f32 = slice.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>()
                + (pad_zeros as f32) * (mean * mean);
            let std = (var_sum / n).sqrt();
            if bf(to_bf(std)) < std_thr && bf(to_bf(mean)).abs() < mean_thr {
                return i;
            }
        }
        t_len
    }

    #[test]
    fn find_flattening_point_prefix_sum_matches_naive() {
        let mut seed = 0x5EED_1234_5678_9ABCu64;
        let mut next_f32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for case in 0..80 {
            let frames = 1 + (case * 17) % 260;
            let start = (case * 13) % (frames + 1);
            let scale = ((case % 10) as f32) * 0.02;
            let offset = (((case % 7) as f32) - 3.0) * 0.04;
            let mut lat = Vec::with_capacity(frames * LATENT_DIM);
            for t in 0..frames {
                for _ in 0..LATENT_DIM {
                    let v = if t < start { next_f32() * 0.8 } else { next_f32() * scale + offset };
                    lat.push(to_bf(v));
                }
            }
            for &window in &[1usize, 5, 20] {
                assert_eq!(
                    find_flattening_point(&lat, frames, window, 0.05, 0.1),
                    find_flattening_point_naive(&lat, frames, window, 0.05, 0.1),
                    "mismatch at case={case} frames={frames} window={window}"
                );
            }
        }
        assert_eq!(find_flattening_point(&[], 0, 20, 0.05, 0.1), 0);
        let ones = vec![to_bf(1.0); 40 * LATENT_DIM];
        assert_eq!(find_flattening_point(&ones, 40, 20, 0.05, 0.1), 40);
        let zeros = vec![to_bf(0.0); 5 * LATENT_DIM];
        assert_eq!(find_flattening_point(&zeros, 5, 20, 0.05, 0.1), 0);
    }
}
