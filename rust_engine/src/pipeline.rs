//! The whole synthesis on the GPU without PyTorch (mirrors irodori_tts.inference_runtime.synthesize,
//! wrapper/length_check.py and the TrtBackend adapters).
//! token ids + speaker embedding -> text plan -> duration plan -> K/V plan (+ prefix plan) -> adaLN plan
//! -> DiT plan (Euler RF with CFG) -> codec plan -> waveform.
use crate::engine::{self, CfgSetup, Codec, Ctl, Dit, DitStatic, LATENT_DIM, run_plan, to_bf};
use crate::gpu::{DevBuf, Gpu, Pool, as_bytes, from_bytes};
use crate::length_check;
use crate::backend::model_file;
use crate::model::Model as Engine;
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

pub const TEXT_LEN: usize = 256;
const TEXT_DIM: usize = 512;
const SPEAKER_TOKENS: usize = 16;
const SPEAKER_DIM: usize = 768;
const CAPTION_LEN: usize = 512;
const CAPTION_DIM: usize = 512;
pub const SAMPLE_RATE: usize = 48000;
pub const HOP: usize = 1920;
const MIN_SECONDS: f64 = 0.5;
const MAX_SECONDS: f64 = 30.0;
/// caption slot of the DiT plan; the blockwise prefix K/V is appended to it
const CAPTION_SLOT: usize = 512;
const TEXT_CACHE: usize = 8;
const CAPTION_CACHE: usize = 4;
const KV_ROW: usize = 20 * 64 * 2; // one token of one layer's K or V (heads * head_dim, bf16)

/// One text as the model reads it (padded to TEXT_LEN), with the duration edge marks
/// (BOS and the sentence-final punctuation tokens, inference_runtime._duration_edge_mask).
#[derive(Clone)]
pub struct Tokens {
    pub ids: Vec<i64>,
    pub mask: Vec<u8>,
    pub edge_mask: Vec<u8>,
}

impl Tokens {
    pub fn valid(&self) -> usize {
        self.mask.iter().filter(|&&m| m != 0).count()
    }
}

#[derive(Clone)]
pub enum Speaker {
    /// speaker-inversion embedding tokens (n, 768) as bf16 bits (cassette, mixed speakers)
    Embedding(Vec<u16>),
    /// a saved reference latent (frames, 32): voice-design voices; goes through the speaker encoder
    Latent(Vec<f32>),
}

#[derive(Clone)]
pub struct Caption {
    /// caption tokenizer output padded to 512
    pub ids: Vec<i64>,
    pub mask: Vec<u8>,
    pub strength: f32,
}

/// Continue from the previous line (blockwise).
#[derive(Clone)]
pub struct Prefix {
    /// the previous line's latent (frames, 32) as kept by the previous synthesis
    pub latent: Vec<f32>,
    /// trailing silence of the previous line's audio (context_latents.trailing_silence_seconds)
    pub tail_seconds: f64,
    /// silence to add before this line (tts_cli.blockwise_lead_frames)
    pub lead_frames: usize,
    /// how much of the previous latent to look at (blockwise_prefix_seconds)
    pub seconds: f64,
    pub gap_scale: f64,
    pub gap_max: Option<f64>,
}

#[derive(Clone)]
pub struct Request {
    /// the text to speak (this line + the next one when `lookahead_line` is set)
    pub tokens: Tokens,
    /// lookahead: this line alone; the joined text is generated and cut at the gap
    pub lookahead_line: Option<Tokens>,
    /// last token of `tokens` is punctuation only (length_check.last_token_is_punct)
    pub last_token_is_punct: bool,
    pub duration_features: Vec<f32>,
    pub edge_cap_frames: Option<f32>,
    /// None = no speaker ("話者なし")
    pub speaker: Option<Speaker>,
    /// _apply_condition_strength on the speaker state (the voice's speaker strength; 1 for cassettes,
    /// whose embedding the front end has already scaled)
    pub reference_strength: f32,
    pub caption: Option<Caption>,
    pub cfg_caption: f32,
    pub steps: usize,
    pub cfg_text: f32,
    pub cfg_speaker: f32,
    pub cfg_min_t: f64,
    pub cfg_max_t: f64,
    pub sway: f32,
    pub duration_scale: f64,
    /// manual length in seconds (skips the duration predictor)
    pub seconds: Option<f64>,
    pub seed: u64,
    /// (T, 32) bf16 initial noise for tests; None = torch's generator from `seed`
    pub noise: Option<Vec<u16>>,
    pub tail_silence_max: Option<f64>,
    pub prefix: Option<Prefix>,
    pub length_check: bool,
    /// SilentCipher watermark on the output (reference audio, or continuing a watermarked line)
    pub watermark: bool,
}

#[derive(Default, Debug, Clone)]
pub struct Times {
    pub text: f64,
    pub dur: f64,
    pub kv: f64,
    pub adaln: f64,
    pub sample: f64,
    pub plan: f64,
    pub trim: f64,
    pub decode: f64,
    /// SilentCipher watermark (reference / re-encoded context audio only)
    pub watermark: f64,
    pub total: f64,
    pub passes: usize,
}

pub struct Output {
    pub audio: Vec<f32>,
    /// the latent of the returned audio: the next line's prefix
    pub kept_latent: Vec<f32>,
    pub latent_steps: usize,
    pub pred_frames: f64,
    pub z: Vec<u16>,
    pub t_schedule: Vec<f32>,
    pub times: Times,
    pub length_check: String,
    pub head_cut: usize,
    pub tail_cut: usize,
}

struct AdalnEntry {
    t_schedule: Vec<f32>,
    narrow: DevBuf,
    wide: HashMap<usize, DevBuf>,
    row_bytes: usize,
}

/// Everything about one request that does not depend on the latent length.
struct Cond {
    text_state: u64,
    valid: usize,
    pred_frames: f64,
    token_frames: Vec<f32>,
    content_frames: f64,
    lookahead_ratio: Option<f64>,
    cfg: CfgSetup,
    cfg_slices: Vec<DitStatic>,
    cond_static: DitStatic,
    lead_frames: usize,
}

pub struct Pipeline {
    pub gpu: Gpu,
    text: Engine,
    dur: Engine,
    kv: Engine,
    adaln: Engine,
    prefix: Option<Engine>,
    pub dit: Dit,
    pub codec: Codec,
    pub scratch: Pool,
    pub bufs: Pool,
    rope_cos: DevBuf,
    rope_sin: DevBuf,
    enc_rope: Option<DevBuf>,
    prefix_rope: Option<DevBuf>,
    prefix_patch: usize,
    zeros: DevBuf,
    adaln_cache: HashMap<(usize, u32), AdalnEntry>,
    adaln_last: Option<(usize, u32)>,
    rng: crate::rng::TorchRandn,
    caption: Option<Engine>,
    speaker_plan: Option<Engine>,
    codec_encoder: Option<crate::reference::CodecEncoder>,
    watermarker: Option<crate::watermark::Watermarker>,
    ref_cache: Option<(u64, Vec<f32>)>,
    /// text_state per distinct (ids, mask), newest first: the text encoder is a pure function of its tokens, so a
    /// repeated line (another seed, a retry, the same line in a lookahead pair) does not run the plan again.
    text_cache: Vec<(Vec<i64>, Vec<u8>, DevBuf)>,
    /// the text plan takes (1, L) for L in 8..256 (KATARIBE_TEXT_DYN=1 with plans/text_dyn.plan)
    text_dyn: bool,
    /// caption state (after caption_norm and the strength) per (ids, mask, strength), newest first: the caption is the
    /// same for every line of a session, so only the first line pays for the caption plan.
    caption_cache: Vec<(Vec<i64>, Vec<u8>, u32, DevBuf)>,
    speaker_cache: Option<(u64, DevBuf, usize)>,
    prefix_stride: usize,
    plans_dir: std::path::PathBuf,
    /// codec encoder / watermark plans (the same for every model)
    shared_dir: std::path::PathBuf,
    /// reference audio/latent cap (the DiT plan's speaker axis: 192 tokens = 30.54 s)
    pub max_ref_seconds: f64,
    pub load_times: Vec<(String, f64)>,
    /// low VRAM: decode long audio in windows of this many frames (Python's IRODORI_CODEC_CHUNK_FRAMES)
    pub chunk_frames: Option<usize>,
}

/// rf.sample_euler_rf_cfg's t schedule in f32 (torch.linspace formula, then the sway warp).
/// The GPU's cos can differ by 1 ulp; after the bf16 rounding (t for adaLN, dt) it is the same.
pub fn t_schedule(steps: usize, sway: f32) -> Vec<f32> {
    let n = steps + 1;
    let step = 1.0f32 / (n as f32 - 1.0);
    let half = n / 2;
    let half_pi = (0.5 * std::f64::consts::PI) as f32;
    (0..n)
        .map(|i| {
            let u = if i < half { step * i as f32 } else { 1.0 - step * (n - i - 1) as f32 };
            let w = ((half_pi * u).cos() + u) - 1.0;
            let u = (u + sway * w).clamp(0.0, 1.0);
            (1.0 - u) * 0.999f32
        })
        .collect()
}

fn min_frames() -> usize {
    (MIN_SECONDS * SAMPLE_RATE as f64 / HOP as f64).ceil() as usize
}
fn max_frames() -> usize {
    (MAX_SECONDS * SAMPLE_RATE as f64 / HOP as f64).floor() as usize
}

/// inference_runtime.prefix_lead_within
fn prefix_lead_within(latent_steps: usize, lead: usize, max: usize) -> usize {
    lead.min(max.saturating_sub(latent_steps))
}

/// inference_runtime.lookahead_cut_frame
fn lookahead_cut_frame(audio: &[f32], rate: usize, hop: usize, ratio: f64, total_frames: usize) -> Option<usize> {
    let window = (rate / 100).max(1);
    let count = audio.len() / window;
    let fps = rate as f64 / hop as f64;
    if count == 0 || total_frames <= 1 {
        return None;
    }
    let rms: Vec<f32> = (0..count)
        .map(|w| (audio[w * window..(w + 1) * window].iter().map(|v| v * v).sum::<f32>() / window as f32).sqrt())
        .collect();
    let max = rms.iter().cloned().fold(f32::MIN, f32::max);
    let thr = max * 0.01;
    let first = rms.iter().position(|&r| r >= thr)?;
    let last = rms.iter().rposition(|&r| r >= thr)?;
    let (first, last) = (first as f64 * 0.01, last as f64 * 0.01);
    let center = first + ratio * (last - first);
    let lo = ((center - 0.8) * 100.0).max(0.0) as usize;
    let hi = count.min(((center + 0.8) * 100.0) as usize + 1);
    if hi <= lo {
        return None;
    }
    let (mut best, mut start): (Option<(usize, usize)>, Option<usize>) = (None, None);
    for i in lo..hi {
        if rms[i] < thr {
            let s = *start.get_or_insert(i);
            if best.map(|(a, b)| i + 1 - s > b - a).unwrap_or(true) {
                best = Some((s, i + 1));
            }
        } else {
            start = None;
        }
    }
    let (a, b) = best?;
    if ((b - a) as f64) < 0.15 * 100.0 {
        return None;
    }
    let (gap_start, gap_end) = (a as f64 * 0.01, b as f64 * 0.01);
    let frame = ((gap_end * fps) as i64).min(((gap_start + 0.04) * fps).ceil() as i64);
    Some(frame.clamp(1, total_frames as i64 - 1) as usize)
}

impl Pipeline {
    /// One folder holding every plan (the layout before per-model folders).
    pub fn load(plans: &Path, dit_path: &Path, codec_path: &Path) -> Result<Self> {
        Self::load_with(plans, plans, dit_path, codec_path)
    }

    /// `plans`: the model's own plans (text, duration, K/V, adaLN, prefix, caption, speaker, assets, model.json);
    /// `shared`: what every model uses (codec encoder, watermark, voice latents).
    pub fn load_with(plans: &Path, shared: &Path, dit_path: &Path, codec_path: &Path) -> Result<Self> {
        let mut load_times = Vec::new();
        let t = Instant::now();
        let gpu = if crate::backend::current().is_ort() {
            Gpu::host() // ONNX Runtime (CPU / DirectML): host buffers, ORT moves the data
        } else {
            let gpu = Gpu::new()?;
            crate::trt::init(&crate::nvinfer_dll(), 2)?;
            gpu
        };
        load_times.push(("cuda+trt init".to_string(), t.elapsed().as_secs_f64()));
        // deserialize the plans on parallel threads (file reads and TensorRT's CPU-side setup overlap; the
        // runtime is shared, each engine is its own object), biggest first; KATARIBE_SERIAL_LOAD=1 loads in turn
        let t_plans = Instant::now();
        let prefix_path = model_file(plans, "prefix");
        let mut jobs: Vec<(&str, std::path::PathBuf)> = vec![
            ("text plan", model_file(plans, if std::env::var_os("KATARIBE_TEXT_DYN").is_some() { "text_dyn" } else { "text" })),
            ("DiT plan", dit_path.to_path_buf()),
            ("codec plan", codec_path.to_path_buf()),
            ("kv plan", model_file(plans, "kv")),
            ("adaln plan", model_file(plans, "adaln")),
            ("duration plan", model_file(plans, "dur")),
        ];
        if prefix_path.exists() {
            jobs.push(("prefix plan", prefix_path));
        }
        let load_one = |path: &Path| -> Result<(Engine, f64)> {
            let t = Instant::now();
            let e = Engine::load(path)?;
            Ok((e, t.elapsed().as_secs_f64()))
        };
        let mut loaded: HashMap<&str, Engine> = HashMap::new();
        if gpu.is_host() || std::env::var_os("KATARIBE_SERIAL_LOAD").is_some() {
            // ONNX Runtime sessions (and KATARIBE_SERIAL_LOAD=1) load one after another
            for (name, path) in &jobs {
                let (e, s) = load_one(path)?;
                load_times.push((name.to_string(), s));
                loaded.insert(name, e);
            }
        } else {
            let ctx = gpu.cuda().ctx.clone();
            let results: Vec<(&str, Result<(Engine, f64)>)> = std::thread::scope(|sc| {
                let handles: Vec<_> = jobs.iter().map(|(name, path)| {
                    let ctx = ctx.clone();
                    let load_one = &load_one;
                    (*name, sc.spawn(move || {
                        ctx.bind_to_thread()?;
                        load_one(path)
                    }))
                }).collect();
                handles.into_iter().map(|(n, h)| (n, h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("plan loader panicked"))))).collect()
            });
            for (name, r) in results {
                let (e, s) = r.with_context(|| name.to_string())?;
                load_times.push((name.to_string(), s));
                loaded.insert(name, e);
            }
        }
        load_times.push(("plans (wall)".to_string(), t_plans.elapsed().as_secs_f64()));
        let mut take = |name: &str| loaded.remove(name).with_context(|| format!("{name} missing"));
        let text = take("text plan")?;
        // a text plan built for any length 8..256 (text_dyn): encode only the used tokens
        let text_dyn = text.min_dim("ids", 1).map(|m| (m as usize) < TEXT_LEN).unwrap_or(false);
        let dur = take("duration plan")?;
        let kv = take("kv plan")?;
        let adaln = take("adaln plan")?;
        let prefix = take("prefix plan").ok();
        let dit = Dit::from_engine(take("DiT plan")?);
        let codec = Codec::from_engine(take("codec plan")?, HOP);
        let assets = crate::tensors::Capture::open(&plans.join("assets.safetensors"))?;
        let rope_cos = gpu.upload(&assets.get("rope_cos")?.data)?;
        let rope_sin = gpu.upload(&assets.get("rope_sin")?.data)?;
        let enc_rope = if assets.has("enc_rope") { Some(gpu.upload(&assets.get("enc_rope")?.data)?) } else { None };
        // a model without the blockwise prefix has no prefix RoPE table
        let prefix_rope = if assets.has("prefix_rope") { Some(gpu.upload(&assets.get("prefix_rope")?.data)?) } else { None };
        // speaker_patch_size (latent frames per speaker token): model.json, else the prefix plan's smallest latent length
        let prefix_patch = std::fs::read_to_string(plans.join("model.json")).ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .and_then(|v| v.get("speaker_patch_size").and_then(|n| n.as_u64())).map(|n| n as usize)
            .or_else(|| prefix.as_ref().and_then(|p| p.min_dim("latent", 1)).map(|v| v as usize))
            .unwrap_or(4);
        // zeros for unconditional branches, the empty caption and the missing speaker
        let zeros = gpu.alloc(CAPTION_LEN * CAPTION_DIM * 2 * 4)?;
        let rng = crate::rng::TorchRandn::new(&gpu)?;
        gpu.sync()?;
        Ok(Pipeline { gpu, text, dur, kv, adaln, prefix, dit, codec, scratch: Pool::default(), bufs: Pool::default(),
                      rope_cos, rope_sin, enc_rope, prefix_rope, prefix_patch, zeros, adaln_cache: HashMap::new(), adaln_last: None, rng,
                      caption: None, speaker_plan: None, codec_encoder: None, watermarker: None, ref_cache: None,
                      speaker_cache: None, text_dyn, text_cache: Vec::new(), caption_cache: Vec::new(), prefix_stride: 0,
                      plans_dir: plans.to_path_buf(), shared_dir: shared.to_path_buf(), max_ref_seconds: 30.54, load_times, chunk_frames: None })
    }

    fn codec_encoder(&mut self) -> Result<&mut crate::reference::CodecEncoder> {
        if self.codec_encoder.is_none() {
            self.codec_encoder = Some(crate::reference::CodecEncoder::load(&self.shared_dir)?);
        }
        Ok(self.codec_encoder.as_mut().unwrap())
    }

    /// Reference audio file -> latent (frames, 32): trimmed to max_ref_seconds, -16 LUFS, ensure_max
    /// (inference_runtime._load_reference_latent with one ref_wav). Cached for the last file.
    pub fn encode_reference(&mut self, raw: &[u8]) -> Result<Vec<f32>> {
        let hash = raw.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3));
        if let Some((h, lat)) = &self.ref_cache {
            if *h == hash {
                return Ok(lat.clone());
            }
        }
        let (mut channels, rate) = crate::audio::decode_audio(raw)?;
        let max_samples = ((self.max_ref_seconds * rate as f64) as usize).max(1);
        for c in channels.iter_mut() {
            c.truncate(max_samples);
        }
        let gpu = &self.gpu as *const Gpu;
        let scratch = &mut self.scratch as *mut Pool;
        // the encoder and the pools are distinct fields
        let lat = self.codec_encoder()?.encode(unsafe { &*gpu }, &channels, rate, Some(-16.0), true, unsafe { &mut *scratch })?;
        let max_frames = (self.max_ref_seconds * SAMPLE_RATE as f64 / HOP as f64).ceil() as usize;
        let lat = lat[..lat.len().min(max_frames * LATENT_DIM)].to_vec();
        self.ref_cache = Some((hash, lat.clone()));
        Ok(lat)
    }

    /// A previous line this run did not make -> latent of its last `tail_seconds` (no normalisation).
    pub fn encode_context(&mut self, raw: &[u8], tail_seconds: f64) -> Result<Vec<f32>> {
        let (channels, rate) = match hound::WavReader::new(std::io::Cursor::new(raw)) {
            Ok(mut r) if r.spec().sample_format == hound::SampleFormat::Int && r.spec().bits_per_sample == 16 => {
                let ch = r.spec().channels.max(1) as usize;
                let rate = r.spec().sample_rate;
                let s: Vec<f32> = r.samples::<i16>().map_while(|v| v.ok()).step_by(ch).map(|v| v as f32 / 32768.0).collect();
                (vec![s], rate)
            }
            _ => {
                let (chs, rate) = crate::audio::decode_audio(raw)?;
                let n = chs[0].len();
                let mono: Vec<f32> = (0..n).map(|i| chs.iter().map(|c| c[i]).sum::<f32>() / chs.len() as f32).collect();
                (vec![mono], rate)
            }
        };
        let tail = (tail_seconds * rate as f64) as usize;
        let s = &channels[0];
        let part = vec![s[s.len().saturating_sub(tail)..].to_vec()];
        if part[0].is_empty() {
            bail!("previous line has no audio");
        }
        let gpu = &self.gpu as *const Gpu;
        let scratch = &mut self.scratch as *mut Pool;
        self.codec_encoder()?.encode(unsafe { &*gpu }, &part, rate, None, false, unsafe { &mut *scratch })
    }

    pub fn supports_prefix(&self) -> bool {
        self.prefix.is_some()
    }

    /// Free per-request buffers and the shared scratch (what IdleRelease does in Python).
    pub fn release(&mut self) {
        self.dit.drop_graphs();
        self.scratch.clear();
        self.bufs.clear();
        self.codec.release_scratch();
        if let Some(e) = self.codec_encoder.as_mut() {
            e.release();
        }
        if let Some(w) = self.watermarker.as_mut() {
            w.release();
        }
        // adaLN tables: keep the one used last (B6: one ~27 MB entry per distinct step count otherwise stays)
        if let Some(k) = self.adaln_last {
            self.adaln_cache.retain(|key, _| *key == k);
        }
        // cudarc frees into the stream-ordered pool; a synchronize hands it back to the driver (release
        // threshold 0). Without it idle VRAM stayed at the last request's peak until the next request (B2).
        let _ = self.gpu.sync();
    }

    /// Wait for the stream so the per-stage times mean what they say (KATARIBE_STAGE_SYNC=1). Off by default: the
    /// stages are queued on one stream, and the first thing that needs a result (the duration read-back, the DiT
    /// read-back) waits for all of them anyway.
    fn stage_sync(&self) -> Result<()> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ON.get_or_init(|| std::env::var_os("KATARIBE_STAGE_SYNC").is_some()) {
            self.gpu.sync()?;
        }
        Ok(())
    }

    fn upload_to(&mut self, name: &str, bytes: &[u8]) -> Result<u64> {
        let buf = self.bufs.get(&self.gpu, name, bytes.len())?;
        self.gpu.write(buf, bytes)?;
        Ok(buf.ptr(&self.gpu))
    }

    fn adaln_table(&mut self, steps: usize, sway: f32, batches: &[usize]) -> Result<(Vec<f32>, u64, HashMap<usize, u64>, usize)> {
        let key = (steps, sway.to_bits());
        self.adaln_last = Some(key);
        if !self.adaln_cache.contains_key(&key) {
            if self.adaln_cache.len() >= 4 {
                // bounded: requests with many different step counts must not grow VRAM without end
                self.adaln_cache.clear();
            }
            let ts = t_schedule(steps, sway);
            let tb: Vec<u16> = ts[..steps].iter().map(|&t| to_bf(t)).collect();
            let tp = self.upload_to("adaln.t", as_bytes(&tb))?;
            let outs = run_plan(&self.gpu, &self.adaln, &[("t", vec![steps as i64], tp)], &mut self.bufs, "adaln.",
                                &mut self.scratch)?;
            let (_, shape, ptr) = &outs[0];
            let bytes = shape.iter().product::<i64>() as usize * 2;
            let narrow = self.gpu.alloc(bytes)?;
            self.gpu.dtod(narrow.ptr(&self.gpu), *ptr, bytes)?;
            self.adaln_cache.insert(key, AdalnEntry { t_schedule: ts, narrow, wide: HashMap::new(), row_bytes: bytes / steps });
        }
        let gpu = &self.gpu;
        let entry = self.adaln_cache.get_mut(&key).unwrap();
        let mut wides = HashMap::new();
        for &batch in batches {
            if batch > 1 && !entry.wide.contains_key(&batch) {
                // (S, b, ...) like AdalnPrecompute.mod_for's expand: each step's row repeated b times
                let rb = entry.row_bytes;
                let wide = gpu.alloc(rb * steps * batch)?;
                for s in 0..steps {
                    for j in 0..batch {
                        gpu.dtod(wide.ptr(gpu) + ((s * batch + j) * rb) as u64, entry.narrow.ptr(gpu) + (s * rb) as u64, rb)?;
                    }
                }
                entry.wide.insert(batch, wide);
            }
            if batch > 1 {
                wides.insert(batch, entry.wide[&batch].ptr(gpu));
            }
        }
        Ok((entry.t_schedule.clone(), entry.narrow.ptr(gpu), wides, entry.row_bytes))
    }

    fn encode_text(&mut self, tok: &Tokens, name: &str) -> Result<u64> {
        if tok.ids.len() != TEXT_LEN || tok.mask.len() != TEXT_LEN {
            bail!("ids/mask must be padded to {TEXT_LEN}");
        }
        // the duration predictor reads the mask from this buffer, hit or miss
        let mask_p = self.upload_to(&format!("{name}.mask"), &tok.mask)?;
        if let Some(i) = self.text_cache.iter().position(|(ids, mask, _)| *ids == tok.ids && *mask == tok.mask) {
            let hit = self.text_cache.remove(i);
            self.text_cache.insert(0, hit);
            return Ok(self.text_cache[0].2.ptr(&self.gpu));
        }
        let ids_p = self.upload_to(&format!("{name}.ids"), as_bytes(&tok.ids))?;
        // dynamic plan: only up to the last valid token, rounded up to 8 (rows past it are masked anyway)
        let len = if self.text_dyn {
            let last = tok.mask.iter().rposition(|&m| m != 0).map(|i| i + 1).unwrap_or(1);
            (last.div_ceil(8) * 8).clamp(8, TEXT_LEN)
        } else {
            TEXT_LEN
        };
        let outs = run_plan(&self.gpu, &self.text, &[("ids", vec![1, len as i64], ids_p),
                                                     ("mask", vec![1, len as i64], mask_p)],
                            &mut self.bufs, &format!("{name}.text."), &mut self.scratch)?;
        // keep a copy (zero-padded to TEXT_LEN rows): the plan's output buffer is reused by the next request
        let bytes = outs[0].1.iter().product::<i64>() as usize * 2;
        let keep = self.gpu.alloc(TEXT_LEN * TEXT_DIM * 2)?;
        let ptr = keep.ptr(&self.gpu);
        self.gpu.dtod(ptr, outs[0].2, bytes)?;
        self.text_cache.insert(0, (tok.ids.clone(), tok.mask.clone(), keep));
        self.text_cache.truncate(TEXT_CACHE);
        Ok(ptr)
    }

    /// Duration predictor: (predicted frames, per-token frames of the valid tokens).
    #[allow(clippy::too_many_arguments)]
    fn duration(&mut self, req: &Request, tok: &Tokens, text_state: u64, spk_p: u64, has_speaker: bool,
                cap_p: u64, cap_mask_p: u64, has_caption: bool, name: &str) -> Result<(f64, Vec<f32>)> {
        let zeros_p = self.zeros.ptr(&self.gpu);
        let spk_mask: Vec<u8> = vec![has_speaker as u8; SPEAKER_TOKENS];
        let spk_mask_p = self.upload_to(&format!("{name}.dur.speaker_mask"), &spk_mask)?;
        let mask_p = self.bufs.ptr(&self.gpu, &format!("{name}.mask"), 0)?;
        let feats = if req.duration_features.is_empty() { vec![0f32; 14] } else { req.duration_features.clone() };
        let feats_p = self.upload_to(&format!("{name}.dur.feats"), as_bytes(&feats))?;
        let edge_p = self.upload_to(&format!("{name}.dur.edge"), &tok.edge_mask)?;
        let cap_frames_p = self.upload_to(&format!("{name}.dur.edge_cap"), as_bytes(&[req.edge_cap_frames.unwrap_or(1e9)]))?;
        let has_spk_p = self.upload_to(&format!("{name}.dur.has_speaker"), &[has_speaker as u8])?;
        let has_cap_p = self.upload_to(&format!("{name}.dur.has_caption"), &[has_caption as u8])?;
        let edge_mask_p = if req.edge_cap_frames.is_some() { edge_p } else { zeros_p };
        let all: Vec<(&str, Vec<i64>, u64)> = vec![
            ("text_state", vec![1, TEXT_LEN as i64, TEXT_DIM as i64], text_state),
            ("text_mask", vec![1, TEXT_LEN as i64], mask_p),
            ("speaker_state", vec![1, SPEAKER_TOKENS as i64, SPEAKER_DIM as i64], spk_p),
            ("speaker_mask", vec![1, SPEAKER_TOKENS as i64], spk_mask_p),
            ("caption_state", vec![1, CAPTION_LEN as i64, CAPTION_DIM as i64], cap_p),
            ("caption_mask", vec![1, CAPTION_LEN as i64], cap_mask_p),
            ("duration_features", vec![1, feats.len() as i64], feats_p),
            ("has_speaker", vec![1], has_spk_p),
            ("has_caption", vec![1], has_cap_p),
            ("edge_mask", vec![1, TEXT_LEN as i64], edge_mask_p),
            ("edge_cap_frames", vec![1], cap_frames_p),
        ];
        // ONNX export drops inputs the graph does not read
        let present: Vec<(&str, Vec<i64>, u64)> = all.into_iter().filter(|(n, _, _)| self.dur.has(n)).collect();
        let outs = run_plan(&self.gpu, &self.dur, &present, &mut self.bufs, &format!("{name}.dur.out."), &mut self.scratch)?;
        let log_p = outs.iter().find(|o| o.0 == "log_frames").context("log_frames")?.2;
        let tok_p = outs.iter().find(|o| o.0 == "token_frames").context("token_frames")?.2;
        let log: Vec<f32> = from_bytes(&self.gpu.read_raw(log_p, 4)?);
        let token_frames: Vec<f32> = from_bytes(&self.gpu.read_raw(tok_p, TEXT_LEN * 4)?);
        Ok((log[0].exp_m1() as f64, token_frames[..tok.valid()].to_vec()))
    }

    /// Text, speaker, duration, context K/V (with the prefix in the caption slot) for one request.
    fn conditions(&mut self, req: &Request, times: &mut Times) -> Result<Cond> {
        let t = Instant::now();
        let text_state = self.encode_text(&req.tokens, "main")?;
        self.stage_sync()?;
        times.text += t.elapsed().as_secs_f64() * 1e3;

        // ---- speaker state: cassette embedding as is, or a voice latent through the speaker encoder;
        // then _apply_condition_strength(reference_strength)
        let t = Instant::now();
        let mut spk: Option<(u64, usize)> = None; // (device pointer, tokens)
        match &req.speaker {
            Some(Speaker::Embedding(e)) => {
                let n = e.len() / SPEAKER_DIM;
                spk = Some((self.upload_to("in.speaker", as_bytes(e))?, n));
            }
            Some(Speaker::Latent(lat)) => {
                let (p, n) = self.speaker_from_latent(lat)?;
                spk = Some((p, n));
            }
            None => {}
        }
        let strength = req.reference_strength;
        if let Some((p, n)) = spk {
            if strength <= 0.0 {
                spk = None;
            } else if strength < 1.0 {
                if self.gpu.is_host() {
                    let raw: Vec<u16> = from_bytes(&self.gpu.read_raw(p, n * SPEAKER_DIM * 2)?);
                    let scaled: Vec<u16> = raw.iter().map(|&v| to_bf(engine::bf(v) * strength)).collect();
                    spk = Some((self.upload_to("in.speaker_scaled", as_bytes(&scaled))?, n));
                } else {
                    // on the GPU (kernels/euler.cu scale_bf16): no read-back, same rounding
                    let dst = self.bufs.ptr(&self.gpu, "in.speaker_scaled", n * SPEAKER_DIM * 2)?;
                    self.gpu.scale_bf16(p, dst, n * SPEAKER_DIM, strength)?;
                    spk = Some((dst, n));
                }
            }
        }
        let has_speaker = spk.is_some();
        // the duration predictor only reads the first speaker token; its plan input is (1, 16, 768)
        let zeros_p = self.zeros.ptr(&self.gpu);
        let dur_spk = self.bufs.ptr(&self.gpu, "in.dur_speaker", SPEAKER_TOKENS * SPEAKER_DIM * 2)?;
        self.gpu.zero(dur_spk, SPEAKER_TOKENS * SPEAKER_DIM * 2)?;
        if let Some((p, n)) = spk {
            self.gpu.dtod(dur_spk, p, n.min(SPEAKER_TOKENS) * SPEAKER_DIM * 2)?;
        }

        // ---- caption (lazy plan; caption_norm, then the strength)
        let mut cap: Option<(u64, usize)> = None; // (state pointer, valid length)
        let mut cap_mask_full = vec![0u8; CAPTION_LEN];
        if let Some(c) = &req.caption {
            if c.mask.iter().any(|&m| m != 0) && c.strength > 0.0 {
                let p = self.encode_caption(c)?;
                cap_mask_full = c.mask.clone();
                let lc = c.mask.iter().rposition(|&m| m != 0).map(|i| i + 1).unwrap_or(1);
                cap = Some((p, lc));
            }
        }
        let has_caption = cap.is_some();
        self.stage_sync()?;
        times.text += t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        let cap_state_p = cap.map(|c| c.0).unwrap_or(zeros_p);
        let cap_mask_p = self.upload_to("in.caption_mask", &cap_mask_full)?;
        let (pred_frames, token_frames) = if req.seconds.is_none() {
            self.duration(req, &req.tokens, text_state, dur_spk, has_speaker, cap_state_p, cap_mask_p, has_caption, "main")?
        } else {
            (0.0, Vec::new())
        };
        if std::env::var_os("KATARIBE_DEBUG").is_some() {
            let cs: Vec<u16> = from_bytes(&self.gpu.read_raw(cap_state_p, 64)?);
            let cm: Vec<u8> = self.gpu.read_raw(cap_mask_p, 16)?;
            eprintln!("debug: pred_frames {pred_frames:.2} has_caption {has_caption} has_speaker {has_speaker} cap_state[0..8] {:?} cap_mask[0..16] {:?} tokens {:?}",
                      cs.iter().take(8).map(|&v| engine::bf(v)).collect::<Vec<_>>(), cm, &token_frames[..token_frames.len().min(6)]);
        }
        let content_frames: f64 = token_frames.iter().zip(&req.tokens.edge_mask).filter(|(_, e)| **e == 0).map(|(f, _)| *f as f64).sum();
        let mut lookahead_ratio = None;
        if let (Some(line), None) = (&req.lookahead_line, req.seconds) {
            let line_state = self.encode_text(line, "line")?;
            let (line_frames, _) = self.duration(req, line, line_state, dur_spk, has_speaker, cap_state_p, cap_mask_p,
                                                 has_caption, "line")?;
            lookahead_ratio = Some((line_frames / pred_frames.max(1.0)).clamp(0.05, 0.95));
        }
        times.dur += t.elapsed().as_secs_f64() * 1e3;

        // ---- context K/V rows for independent CFG: cond, then no text / no speaker / no caption,
        // in plan-sized slices (run_engine.Adapter.run); compact lengths over the whole batch
        let t = Instant::now();
        let lt = req.tokens.mask.iter().rposition(|&m| m != 0).map(|i| i + 1).unwrap_or(1);
        let ls = spk.map(|s| s.1).unwrap_or(1);
        let lc = cap.map(|c| c.1).unwrap_or(1);
        let cfg_speaker = if has_speaker || req.speaker.is_some() { req.cfg_speaker } else { 0.0 };
        let mut rows: Vec<[bool; 3]> = vec![[true, has_speaker, has_caption]];
        let mut scales = Vec::new();
        if req.cfg_text > 0.0 {
            rows.push([false, has_speaker, has_caption]);
            scales.push(req.cfg_text);
        }
        if cfg_speaker > 0.0 {
            rows.push([true, false, has_caption]);
            scales.push(cfg_speaker);
        }
        if has_caption && req.cfg_caption > 0.0 {
            rows.push([true, has_speaker, false]);
            scales.push(req.cfg_caption);
        }
        let cfg = CfgSetup {
            scales,
            cfg_min_t: req.cfg_min_t,
            cfg_max_t: req.cfg_max_t,
            cfg_zero_star: std::env::var("KATARIBE_CFG_ZERO_STAR").map(|v| v != "0").unwrap_or(true),
            cfg_zero_init_steps: 1,
        };

        // prefix K/V (encode_prefix + project_prefix_kv), appended after the caption tokens
        let mut prefix_kv: Option<(u64, u64, usize)> = None;
        let mut lead_frames = 0;
        if let (Some(pre), true) = (&req.prefix, self.prefix.is_some()) {
            let patch = self.prefix_patch;
            let limit = (pre.seconds * SAMPLE_RATE as f64 / HOP as f64) as usize;
            let total = pre.latent.len() / LATENT_DIM;
            let frames = (total.min(limit) / patch) * patch;
            if frames > 0 {
                let lat: Vec<u16> = pre.latent[(total - frames) * LATENT_DIM..].iter().map(|&v| to_bf(v)).collect();
                let n_all = frames / patch;
                let lat_p = self.upload_to("prefix.latent", as_bytes(&lat))?;
                let enc = self.enc_rope.as_ref().context("assets have no enc_rope")?;
                let pre_rope = self.prefix_rope.as_ref().context("assets have no prefix_rope")?;
                let row_enc = enc.len() / CAPTION_SLOT;
                let row_pre = pre_rope.len() / CAPTION_SLOT;
                let er = enc.ptr(&self.gpu);
                let pr = pre_rope.ptr(&self.gpu) + ((CAPTION_SLOT - n_all) * row_pre) as u64;
                let dims = |row: usize| (row / 8) as i64; // (n, D/2, 2) f32
                let plan = self.prefix.as_ref().unwrap();
                let outs = run_plan(&self.gpu, plan, &[
                    ("latent", vec![1, frames as i64, LATENT_DIM as i64], lat_p),
                    ("enc_rope", vec![n_all as i64, dims(row_enc), 2], er),
                    ("prefix_rope", vec![n_all as i64, dims(row_pre), 2], pr),
                ], &mut self.bufs, "prefix.out.", &mut self.scratch)?;
                // the caption slot holds at most CAPTION_SLOT tokens: drop the oldest prefix tokens
                let keep = n_all.min(CAPTION_SLOT - lc);
                let skip = n_all - keep;
                prefix_kv = Some((outs[0].2 + (skip * KV_ROW) as u64, outs[1].2 + (skip * KV_ROW) as u64, keep));
                // per layer the prefix K/V rows start at layer * n_all; remember the stride
                self.prefix_stride = n_all;
                lead_frames = pre.lead_frames;
            }
        }

        let max_b = self.dit.max_batch();
        let mut all_slices: Vec<(String, Vec<[bool; 3]>)> = vec![("c".to_string(), vec![rows[0]])];
        for (i, c) in rows.chunks(max_b).enumerate() {
            all_slices.push((format!("s{i}"), c.to_vec()));
        }
        let row_t = lt * TEXT_DIM * 2;
        let row_s = ls * SPEAKER_DIM * 2;
        let row_c = lc * CAPTION_DIM * 2;
        let mut cfg_slices = Vec::new();
        let mut cond_static = None;
        for (name, slice) in all_slices {
            let b = slice.len();
            let tp = self.bufs.ptr(&self.gpu, &format!("kv.{name}.t"), row_t * b)?;
            let sp = self.bufs.ptr(&self.gpu, &format!("kv.{name}.s"), row_s * b)?;
            let cp = self.bufs.ptr(&self.gpu, &format!("kv.{name}.c"), row_c * b)?;
            let (mut tmask, mut smask, mut cmask_rows) = (Vec::new(), Vec::new(), Vec::new());
            for (j, &[has_t, has_s, has_c]) in slice.iter().enumerate() {
                if has_t {
                    self.gpu.dtod(tp + (j * row_t) as u64, text_state, row_t)?;
                    tmask.extend_from_slice(&req.tokens.mask[..lt]);
                } else {
                    self.gpu.zero(tp + (j * row_t) as u64, row_t)?;
                    tmask.extend(std::iter::repeat_n(0u8, lt));
                }
                match (has_s, spk) {
                    (true, Some((p, _))) => {
                        self.gpu.dtod(sp + (j * row_s) as u64, p, row_s)?;
                        smask.extend(std::iter::repeat_n(1u8, ls));
                    }
                    _ => {
                        self.gpu.zero(sp + (j * row_s) as u64, row_s)?;
                        smask.extend(std::iter::repeat_n(0u8, ls));
                    }
                }
                match (has_c, cap) {
                    (true, Some((p, _))) => {
                        self.gpu.dtod(cp + (j * row_c) as u64, p, row_c)?;
                        cmask_rows.push(cap_mask_full[..lc].to_vec());
                    }
                    _ => {
                        self.gpu.zero(cp + (j * row_c) as u64, row_c)?;
                        cmask_rows.push(vec![0u8; lc]);
                    }
                }
            }
            let outs = run_plan(&self.gpu, &self.kv, &[
                ("text_state", vec![b as i64, lt as i64, TEXT_DIM as i64], tp),
                ("speaker_state", vec![b as i64, ls as i64, SPEAKER_DIM as i64], sp),
                ("caption_state", vec![b as i64, lc as i64, CAPTION_DIM as i64], cp),
            ], &mut self.bufs, &format!("kv.{name}.out."), &mut self.scratch)?;
            let tm = self.upload_to(&format!("kv.{name}.tmask"), &tmask)?;
            let sm = self.upload_to(&format!("kv.{name}.smask"), &smask)?;
            let mut inputs = vec![
                ("text_mask".to_string(), vec![b as i64, lt as i64], tm),
                ("speaker_mask".to_string(), vec![b as i64, ls as i64], sm),
            ];
            let mut kv: Vec<(String, Vec<i64>, u64)> = outs;
            let mut cmask = Vec::new();
            if let Some((pk, pv, n)) = prefix_kv {
                // caption slot = [caption 0..lc, prefix (newest n tokens)] for every row (_PrefixToCaption)
                let l = lc + n;
                let stride = self.prefix_stride;
                for (idx, src) in [(4usize, pk), (5usize, pv)] {
                    let cap_kv = kv.iter().find(|o| o.0 == format!("kv_{idx}")).unwrap().2;
                    let dst = self.bufs.ptr(&self.gpu, &format!("kv.{name}.cap{idx}"), 12 * b * l * KV_ROW)?;
                    for layer in 0..12 {
                        for j in 0..b {
                            let row = (layer * b + j) * l;
                            self.gpu.dtod(dst + (row * KV_ROW) as u64, cap_kv + ((layer * b + j) * lc * KV_ROW) as u64,
                                          lc * KV_ROW)?;
                            self.gpu.dtod(dst + ((row + lc) * KV_ROW) as u64, src + ((layer * stride) * KV_ROW) as u64,
                                          n * KV_ROW)?;
                        }
                    }
                    let entry = kv.iter_mut().find(|o| o.0 == format!("kv_{idx}")).unwrap();
                    *entry = (format!("kv_{idx}"), vec![12, b as i64, l as i64, 20, 64], dst);
                }
                for r in &cmask_rows {
                    cmask.extend_from_slice(r);
                    cmask.extend(std::iter::repeat_n(1u8, n));
                }
                let cm = self.upload_to(&format!("kv.{name}.cmask"), &cmask)?;
                inputs.push(("caption_mask".to_string(), vec![b as i64, l as i64], cm));
            } else {
                for r in &cmask_rows {
                    cmask.extend_from_slice(r);
                }
                let cm = self.upload_to(&format!("kv.{name}.cmask"), &cmask)?;
                inputs.push(("caption_mask".to_string(), vec![b as i64, lc as i64], cm));
            }
            inputs.extend(kv);
            let st = DitStatic { batch: b, inputs };
            if name == "c" {
                cond_static = Some(st);
            } else {
                cfg_slices.push(st);
            }
        }
        self.stage_sync()?;
        times.kv += t.elapsed().as_secs_f64() * 1e3;
        Ok(Cond {
            text_state,
            valid: req.tokens.valid(),
            pred_frames,
            token_frames,
            content_frames,
            lookahead_ratio,
            cfg,
            cfg_slices,
            cond_static: cond_static.unwrap(),
            lead_frames,
        })
    }

    /// Caption ids (1, 512) -> caption_norm(caption_encoder) * strength. The plan is loaded on first use
    /// (it carries its own copy of the 600 MB text backbone).
    fn encode_caption(&mut self, c: &Caption) -> Result<u64> {
        if self.caption.is_none() {
            self.caption = Some(Engine::load(&model_file(&self.plans_dir, "caption"))?);
        }
        if let Some(i) = self.caption_cache.iter()
            .position(|(ids, mask, s, _)| *ids == c.ids && *mask == c.mask && *s == c.strength.to_bits()) {
            let hit = self.caption_cache.remove(i);
            self.caption_cache.insert(0, hit);
            return Ok(self.caption_cache[0].3.ptr(&self.gpu));
        }
        let ids_p = self.upload_to("caption.ids", as_bytes(&c.ids))?;
        let mask_p = self.upload_to("caption.mask", &c.mask)?;
        let plan = self.caption.as_ref().unwrap();
        let outs = run_plan(&self.gpu, plan, &[("ids", vec![1, CAPTION_LEN as i64], ids_p),
                                               ("mask", vec![1, CAPTION_LEN as i64], mask_p)],
                            &mut self.bufs, "caption.out.", &mut self.scratch)?;
        let p = outs[0].2;
        let bytes = CAPTION_LEN * CAPTION_DIM * 2;
        let keep = self.gpu.alloc(bytes)?;
        let kp = keep.ptr(&self.gpu);
        if c.strength < 1.0 && !self.gpu.is_host() {
            self.gpu.scale_bf16(p, kp, CAPTION_LEN * CAPTION_DIM, c.strength)?;
        } else if c.strength < 1.0 {
            let raw: Vec<u16> = from_bytes(&self.gpu.read_raw(p, bytes)?);
            let scaled: Vec<u16> = raw.iter().map(|&v| to_bf(engine::bf(v) * c.strength)).collect();
            self.gpu.write_raw(kp, as_bytes(&scaled))?;
        } else {
            self.gpu.dtod(kp, p, bytes)?;
        }
        self.caption_cache.insert(0, (c.ids.clone(), c.mask.clone(), c.strength.to_bits(), keep));
        self.caption_cache.truncate(CAPTION_CACHE);
        Ok(kp)
    }

    /// A saved voice latent (frames, 32) -> speaker state (1 + frames/patch tokens), cached per latent.
    fn speaker_from_latent(&mut self, lat: &[f32]) -> Result<(u64, usize)> {
        let patch = self.prefix_patch;
        let limit = ((self.max_ref_seconds * SAMPLE_RATE as f64) / HOP as f64).ceil() as usize;
        let frames_all = (lat.len() / LATENT_DIM).min(limit);
        let frames = (frames_all / patch) * patch;
        if frames == 0 {
            bail!("reference latent is too short");
        }
        let key: Vec<u32> = lat[..frames * LATENT_DIM].iter().map(|v| v.to_bits()).collect();
        let hash = key.iter().fold(0xcbf29ce484222325u64, |h, &v| (h ^ v as u64).wrapping_mul(0x100000001b3));
        if let Some((h, buf, n)) = &self.speaker_cache {
            if *h == hash {
                return Ok((buf.ptr(&self.gpu), *n));
            }
        }
        if self.speaker_plan.is_none() {
            self.speaker_plan = Some(Engine::load(&model_file(&self.plans_dir, "speaker"))?);
        }
        let bf: Vec<u16> = lat[..frames * LATENT_DIM].iter().map(|&v| to_bf(v)).collect();
        let lat_p = self.upload_to("speaker.latent", as_bytes(&bf))?;
        let enc = self.enc_rope.as_ref().context("assets have no enc_rope")?;
        let row_enc = enc.len() / CAPTION_SLOT;
        let n = frames / patch;
        let plan = self.speaker_plan.as_ref().unwrap();
        let outs = run_plan(&self.gpu, plan, &[
            ("latent", vec![1, frames as i64, LATENT_DIM as i64], lat_p),
            ("enc_rope", vec![n as i64, (row_enc / 8) as i64, 2], enc.ptr(&self.gpu)),
        ], &mut self.bufs, "speaker.out.", &mut self.scratch)?;
        let tokens = n + 1;
        let buf = self.gpu.alloc(tokens * SPEAKER_DIM * 2)?;
        self.gpu.dtod(buf.ptr(&self.gpu), outs[0].2, tokens * SPEAKER_DIM * 2)?;
        let p = buf.ptr(&self.gpu);
        self.speaker_cache = Some((hash, buf, tokens));
        Ok((p, tokens))
    }

    /// speaker_patch_size (latent frames per speaker token)
    pub fn speaker_patch(&self) -> usize {
        self.prefix_patch
    }

    /// Audio channels at `rate` -> latent (frames, 32), the codec encoder as speaker_train.encode uses it
    /// (DACVAECodec.encode_waveform with its default -16 LUFS per clip).
    pub fn encode_audio(&mut self, channels: &[Vec<f32>], rate: u32) -> Result<Vec<f32>> {
        let gpu = &self.gpu as *const Gpu;
        let scratch = &mut self.scratch as *mut Pool;
        // the encoder and the pools are distinct fields
        self.codec_encoder()?.encode(unsafe { &*gpu }, channels, rate, Some(-16.0), true, unsafe { &mut *scratch })
    }

    /// Reference latent (frames, 32) -> the whole speaker state (1 + frames/patch, 768) as f32: the speaker
    /// plan (speaker_encoder, speaker_norm, the prepended mean token) through `speaker_from_latent`, but without
    /// its reference-audio cap: `max_frames` caps the input (the plan takes up to 512 tokens = 2048 frames = 81.9 s).
    pub fn speaker_state(&mut self, lat: &[f32], max_frames: usize) -> Result<Vec<f32>> {
        let frames = (lat.len() / LATENT_DIM).min(max_frames).min(CAPTION_SLOT * self.prefix_patch);
        let keep = self.max_ref_seconds;
        self.max_ref_seconds = f64::INFINITY;
        let out = self.speaker_from_latent(&lat[..frames * LATENT_DIM]);
        self.max_ref_seconds = keep;
        let (p, tokens) = out?;
        let raw: Vec<u16> = from_bytes(&self.gpu.read_raw(p, tokens * SPEAKER_DIM * 2)?);
        Ok(raw.iter().map(|&v| engine::bf(v)).collect())
    }

    /// (latent steps incl. the prefix lead, target samples) for a predicted or manual length.
    fn frames_for(&self, cond: &Cond, req: &Request, manual: Option<f64>) -> (usize, usize) {
        let (mut steps, mut target) = match manual {
            Some(sec) => {
                let clamped = MAX_SECONDS.min(MIN_SECONDS.max(sec));
                let target = ((clamped * SAMPLE_RATE as f64) as i64).max(1) as usize;
                (target.div_ceil(HOP), target)
            }
            None => {
                let s = (cond.pred_frames * req.duration_scale).round_ties_even() as i64;
                let s = s.clamp(min_frames() as i64, max_frames() as i64) as usize;
                (s, s * HOP)
            }
        };
        if req.prefix.is_some() && cond.lead_frames > 0 {
            let lead = prefix_lead_within(steps, cond.lead_frames, max_frames());
            steps += lead;
            target = steps * HOP;
        }
        (steps, target)
    }

    /// One sampling pass of `t_len` frames. `watch(call, dit)` runs after every DiT call.
    fn sample_pass(&mut self, cond: &Cond, req: &Request, t_len: usize, times: &mut Times,
                   watch: &mut dyn FnMut(usize, &Dit, &Gpu) -> Result<Ctl>) -> Result<(Option<Vec<u16>>, Vec<f32>)> {
        let t = Instant::now();
        let mut sizes: Vec<usize> = cond.cfg_slices.iter().map(|s| s.batch).collect();
        sizes.push(1);
        let (ts, narrow, wides, row_bytes) = self.adaln_table(req.steps, req.sway, &sizes)?;
        times.adaln += t.elapsed().as_secs_f64() * 1e3;
        let rope = [self.rope_cos.ptr(&self.gpu), self.rope_sin.ptr(&self.gpu)];
        let with_rope = |s: &DitStatic| {
            let mut inputs = s.inputs.clone();
            inputs.push(("rope_cos".to_string(), vec![t_len as i64, 32], rope[0]));
            inputs.push(("rope_sin".to_string(), vec![t_len as i64, 32], rope[1]));
            DitStatic { batch: s.batch, inputs }
        };
        let slices: Vec<DitStatic> = cond.cfg_slices.iter().map(with_rope).collect();
        let cond_static = with_rope(&cond.cond_static);
        let noise = match &req.noise {
            Some(n) if n.len() == t_len * LATENT_DIM => n.clone(),
            _ => self.rng.randn_bf16(&self.gpu, t_len * LATENT_DIM, req.seed)?, // torch's CUDA generator
        };
        let mod_ptr = |s: usize, b: usize| if b == 1 { narrow + (s * row_bytes) as u64 } else { wides[&b] + (s * row_bytes * b) as u64 };
        let (z, stats) = engine::sample(&self.gpu, &mut self.dit, &noise, t_len, &ts, &cond.cfg, &slices, &cond_static,
                                        &mod_ptr, &mut self.scratch, |i, d, g| watch(i, d, g))?;
        times.sample += stats.total_ms;
        times.plan += stats.plan_ms;
        times.passes += 1;
        Ok((z, ts))
    }

    /// Lookahead cut, edge trims, decode, flattening point; returns (audio, kept latent, z, heads/tails).
    fn finish(&mut self, req: &Request, cond: &Cond, z: Vec<u16>, latent_steps: usize, target: usize,
              times: &mut Times, sink: Option<&mut dyn FnMut(&[f32])>) -> Result<(Vec<f32>, Vec<f32>, Vec<u16>, usize, usize, usize)> {
        let d = LATENT_DIM;
        let mut z: Vec<u16> = z[..latent_steps * d].to_vec();
        let (mut latent_steps, mut target) = (latent_steps, target);
        // without streaming, the lookahead decode of the joined lines also serves the trims and the final audio
        let mut parent: Option<engine::SegmentDecoder> = None;
        if let Some(ratio) = cond.lookahead_ratio {
            let t = Instant::now();
            let lat: Vec<f32> = z.iter().map(|&v| engine::bf(v)).collect();
            let audio = if sink.is_none() && engine::segment_decode_enabled() {
                let seg = engine::SegmentDecoder::new(&self.gpu, &mut self.codec, lat, self.chunk_frames, &mut self.scratch)?;
                let audio = seg.segment(&self.gpu, &mut self.codec, 0, latent_steps, &mut self.scratch)?;
                parent = Some(seg);
                audio
            } else {
                self.codec.decode(&self.gpu, &lat, latent_steps, &mut self.scratch)?
            };
            let cut = lookahead_cut_frame(&audio, SAMPLE_RATE, HOP, ratio, latent_steps).ok_or(LookaheadNoGap)?;
            z.truncate(cut * d);
            latent_steps = cut;
            target = cut * HOP;
            times.trim += t.elapsed().as_secs_f64() * 1e3;
        }
        let gap = req.prefix.as_ref().filter(|p| p.gap_scale < 1.0 || p.gap_max.is_some());
        let gap = gap.map(|p| (p.tail_seconds, p.gap_scale, p.gap_max));
        let post = if parent.is_some() {
            engine::post_process_segments(&self.gpu, &mut self.codec, &z, latent_steps, target, SAMPLE_RATE,
                                          req.tail_silence_max, gap, &mut self.scratch, self.chunk_frames, parent)?
        } else {
            engine::post_process(&self.gpu, &mut self.codec, &z, latent_steps, target, SAMPLE_RATE,
                                 req.tail_silence_max, gap, &mut self.scratch,
                                 engine::DecodeMode { sink, chunk_frames: self.chunk_frames })?
        };
        times.trim += post.trim_ms;
        times.decode += post.decode_ms;
        let kept_frames = post.audio.len().div_ceil(HOP).min(post.z.len() / d);
        let kept: Vec<f32> = post.z[..kept_frames * d].iter().map(|&v| engine::bf(v)).collect();
        let mut audio = post.audio;
        if req.watermark {
            let t = Instant::now();
            if self.watermarker.is_none() {
                self.watermarker = Some(crate::watermark::Watermarker::load(&self.shared_dir)?);
            }
            audio = self.watermarker.as_mut().unwrap().encode(&self.gpu, &audio, SAMPLE_RATE as u32, &mut self.scratch)?;
            times.watermark += t.elapsed().as_secs_f64() * 1e3;
        }
        Ok((audio, kept, z, post.frames, post.head_cut, post.tail_cut))
    }

    pub fn synth(&mut self, req: &Request) -> Result<Output> {
        self.synth_inner(req, false, &mut |_| {})
    }

    /// Like `synth`, but the final decode hands its first windows to `sink` while the rest is decoded
    /// (streaming playback). The returned audio is authoritative; the caller sends what the sink missed.
    pub fn synth_stream(&mut self, req: &Request, sink: &mut dyn FnMut(&[f32])) -> Result<Output> {
        self.synth_inner(req, true, sink)
    }

    fn synth_inner(&mut self, req: &Request, stream: bool, sink: &mut dyn FnMut(&[f32])) -> Result<Output> {
        match self.synth_once(req, stream, &mut *sink) {
            Err(e) if e.downcast_ref::<LookaheadNoGap>().is_some() => {
                // tts_cli: no clear gap between this line and the next; make this line on its own
                let mut alone = req.clone();
                alone.tokens = req.lookahead_line.clone().unwrap();
                alone.lookahead_line = None;
                self.synth_once(&alone, stream, sink)
            }
            other => other,
        }
    }

    fn synth_once(&mut self, req: &Request, stream: bool, sink: &mut dyn FnMut(&[f32])) -> Result<Output> {
        let start = Instant::now();
        let mut times = Times::default();
        let cond = self.conditions(req, &mut times)?;
        let (first_steps, first_target) = self.frames_for(&cond, req, req.seconds);
        let check = req.length_check && req.seconds.is_none() && req.lookahead_line.is_none() && self.dit.has_pointer();
        let mut info = "skipped".to_string();
        let (z, ts, latent_steps, target) = if !check {
            let (z, ts) = self.sample_pass(&cond, req, first_steps, &mut times, &mut |_, _, _| Ok(Ctl::Continue))?;
            (z.unwrap(), ts, first_steps, first_target)
        } else {
            // ---- length_check.synthesize: judge the first pass at its last DiT call
            let lead = if req.prefix.is_some() { req.prefix.as_ref().unwrap().lead_frames } else { 0 };
            let tokens = length_check::DurationTokens { frames: cond.token_frames.clone(), content_frames: cond.content_frames };
            let punct = req.last_token_is_punct;
            let valid = cond.valid;
            let last_call = req.steps - 1;
            let mut estimate: Option<usize> = None;
            let mut stop_frames: Option<usize> = None;
            let first_frames = first_steps;
            let (first, ts) = self.sample_pass(&cond, req, first_steps, &mut times, &mut |i, d, g| {
                if i == last_call {
                    let pointer = d.pointer(g)?;
                    estimate = length_check::estimated_frames(&pointer, valid, 1, 25.0, punct, Some(&tokens), lead);
                    if let Some(f) = estimate {
                        if (f as f64) < first_frames as f64 * (1.0 - length_check::RESYNTH_SHRINK) {
                            stop_frames = Some(f);
                            return Ok(Ctl::Stop);
                        }
                    }
                }
                Ok(Ctl::Continue)
            })?;
            if let Some(z) = first {
                info = format!("kept {first_frames} frames (estimate {estimate:?})");
                (z, ts, first_steps, first_target)
            } else {
                let mut frames = stop_frames.unwrap();
                let mut second = None;
                for attempt in 0..=length_check::RETRIES {
                    let seconds = (frames.saturating_sub(lead).max(1) * HOP) as f64 / SAMPLE_RATE as f64;
                    let (steps2, target2) = self.frames_for(&cond, req, Some(seconds));
                    let mut reached = true;
                    let (z2, ts2) = self.sample_pass(&cond, req, steps2, &mut times, &mut |i, d, g| {
                        if i == last_call && length_check::reading_end(&d.pointer(g)?, valid, punct).is_none() {
                            reached = false;
                            return Ok(Ctl::Stop);
                        }
                        Ok(Ctl::Continue)
                    })?;
                    if let Some(z2) = z2 {
                        info = format!("resynthesized {first_frames} -> {frames} frames{}",
                                       if attempt > 0 { format!(" (retry {attempt})") } else { String::new() });
                        second = Some((z2, ts2, steps2, target2));
                        break;
                    }
                    let _ = reached;
                    let longer = ((frames as f64) * length_check::RETRY_GROWTH).ceil() as usize;
                    if longer as f64 >= first_frames as f64 * (1.0 - length_check::MIN_SHRINK) {
                        break;
                    }
                    frames = longer;
                }
                match second {
                    Some(s) => s,
                    None => {
                        info = format!("fallback to the first pass ({first_frames} frames)");
                        let (z, ts) = self.sample_pass(&cond, req, first_steps, &mut times, &mut |_, _, _| Ok(Ctl::Continue))?;
                        (z.unwrap(), ts, first_steps, first_target)
                    }
                }
            }
        };
        let (audio, kept, z, frames, head, tail) = self.finish(req, &cond, z, latent_steps, target, &mut times,
                                                                     if stream && !req.watermark { Some(sink) } else { None })?;
        times.total = start.elapsed().as_secs_f64() * 1e3;
        Ok(Output { audio, kept_latent: kept, latent_steps: frames, pred_frames: cond.pred_frames, z,
                    t_schedule: ts, times, length_check: info, head_cut: head, tail_cut: tail })
    }
}

/// The joined lines had no clear silence between them (inference_runtime.LookaheadNoGap).
#[derive(Debug)]
pub struct LookaheadNoGap;

impl std::fmt::Display for LookaheadNoGap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no clear gap between this line and the next")
    }
}

impl std::error::Error for LookaheadNoGap {}
