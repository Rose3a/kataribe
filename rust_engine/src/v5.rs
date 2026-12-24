//! Irodori-TTS v5 on TensorRT, without PyTorch. tools/export_v5_model.py makes the plans from the checkpoint the
//! Python engine loads, and dit.plan is the Python engine's own DiT plan, so the same model runs here.
//! Mirrors irodori_tts_v5's InferenceRuntime (duration, continuation, decode, cutoff retry), generation, the rf
//! (independent CFG with CFG-Zero* and the tag branch) and pdd samplers, and kataribe's trt_v5 adapter (packed
//! context K/V, RoPE, the adaLN table), for one candidate.
use crate::engine::{Codec, LATENT_DIM, bf, flattening_point, to_bf};
use crate::gpu::{DevBuf, Gpu, Pool, as_bytes, from_bytes};
use crate::model::Model;
use crate::tensors::Capture;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

const DURATION_MAX_LOG_RATE: f32 = 3.0;
/// codec frames per second: a continuation is decoded with this much of its history as left context
const FRAMES_PER_SECOND: usize = 25;
const CACHE_SIZE: usize = 8;
/// the DiT plan takes at most this many rows; trt_v5.V5TrtAdapter._run splits larger batches
/// trt_v5.V5TrtAdapter._run: the rows of one DiT call, at most the plan's batch (3 past 750 frames)
pub fn dit_batch_limit(dit: &Model, frames: usize) -> usize {
    let limit = dit.max_dim("x", 0).unwrap_or(2).max(1) as usize;
    if frames > 750 && limit > 3 { 3 } else { limit }
}

const BRACKET_OPEN: i32 = 1;
const BRACKET_CLOSE_FIRST: i32 = 2;
const BRACKET_INSIDE_AFTER: i32 = 4;
const BRACKET_SELF_CLOSED: i32 = 8;

/// model.json of a v5 model folder
#[derive(Clone, Debug)]
pub struct V5Info {
    pub pdd_steps: Option<usize>,
    /// MeanFlow checkpoint: guidance-free linear sampler, the DiT takes t and delta_t (no adaLN table)
    pub meanflow: bool,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub text_dim: usize,
    pub speaker_dim: usize,
    pub caption_dim: usize,
    pub dur_hidden: usize,
    pub max_clip_frames: usize,
    pub max_prefix_frames: usize,
    pub min_frames: usize,
    pub prefix_patch: usize,
    pub speaker_patch: usize,
    pub sample_rate: usize,
    pub hop: usize,
    pub max_ref_seconds: f64,
    pub has_duration: bool,
}

impl V5Info {
    pub fn read(dir: &Path) -> Result<Self> {
        let j: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("model.json"))
            .with_context(|| format!("{} に model.json がありません", dir.display()))?)?;
        let u = |k: &str, d: usize| j[k].as_u64().map(|v| v as usize).unwrap_or(d);
        let model_dim = u("model_dim", 1280);
        let heads = u("num_heads", 20);
        Ok(V5Info {
            pdd_steps: j["pdd_steps"].as_u64().map(|v| v as usize).filter(|&v| v > 0),
            meanflow: j["flow"].as_str().or(j["flow_parameterization"].as_str()).map(|f| f.trim().eq_ignore_ascii_case("meanflow")).unwrap_or(false),
            layers: u("num_layers", 12),
            heads,
            head_dim: model_dim / heads,
            text_dim: u("text_dim", 512),
            speaker_dim: u("speaker_dim", 768),
            caption_dim: u("caption_dim", 512),
            dur_hidden: u("duration_hidden_dim", 1024),
            max_clip_frames: u("max_clip_frames", 1500),
            max_prefix_frames: u("max_prefix_frames", 1500),
            min_frames: u("min_frames", 25),
            prefix_patch: u("prefix_patch_size", 4),
            speaker_patch: u("speaker_patch_size", 4),
            sample_rate: u("sample_rate", 48000),
            hop: u("hop_length", 1920),
            max_ref_seconds: j["max_ref_seconds"].as_f64().unwrap_or(120.0),
            has_duration: j["has_duration_predictor"].as_bool().unwrap_or(true),
        })
    }

    fn row_elems(&self) -> usize {
        self.heads * self.head_dim
    }

    /// bytes of one adaLN row (layers, 2, 3, model_dim), bf16 or FP16
    fn mod_bytes(&self) -> usize {
        self.layers * 6 * self.row_elems() * 2
    }
}

/// CfgGuidance (Python floats: kept as f64 so the interval tests compare exactly as Python does)
#[derive(Clone, Debug)]
pub struct V5Guidance {
    pub text: f64,
    pub speaker: f64,
    pub voice: f64,
    pub style: f64,
    pub tag: f64,
    pub min_t: f64,
    pub max_t: f64,
    pub min_t_voice: f64,
    pub min_t_style: f64,
    pub min_t_tag: f64,
}

impl Default for V5Guidance {
    fn default() -> Self {
        V5Guidance { text: 0.0, speaker: 0.0, voice: 0.0, style: 0.0, tag: 0.0, min_t: 0.5, max_t: 1.0,
                     min_t_voice: 0.7, min_t_style: 0.7, min_t_tag: 0.7 }
    }
}

impl V5Guidance {
    fn tag_start(&self) -> f64 {
        self.min_t_tag.max(self.min_t)
    }

    /// CfgGuidance.needs_tag_branch
    pub fn needs_tag_branch(&self) -> bool {
        let text = self.text.max(0.0);
        let later = text > 0.0 && self.min_t_tag > self.min_t;
        self.tag != text || later
    }
}

/// The speaker condition: a Speaker Inversion embedding (tokens x speaker_dim, bf16 bits), a reference latent
/// (frames x 32), or none.
#[derive(Clone)]
pub enum V5Speaker {
    None,
    Embedding(Vec<u16>),
    Latent(Vec<f32>),
}

#[derive(Clone)]
pub struct V5Request {
    /// the conditioning text (with the previous line's text for a continuation), BOS first
    pub text_ids: Vec<i64>,
    /// the text whose duration is predicted, when it differs from `text_ids` (continuation)
    pub new_text_ids: Option<Vec<i64>>,
    /// the text without tags, when it has tags and the guidance needs a tag branch (RF only)
    pub untagged_ids: Option<Vec<i64>>,
    pub voice_ids: Option<Vec<i64>>,
    pub style_ids: Option<Vec<i64>>,
    pub speaker: V5Speaker,
    /// every frame of the preceding audio (frames x 32); empty starts fresh
    pub history: Vec<f32>,
    /// trailing silence of the previous line (continuation_tail_seconds)
    pub tail_seconds: f64,
    /// continuation_gap_max: trim the continuation's leading silence to this gap
    pub gap_max: Option<f64>,
    pub retry_on_cutoff: bool,
    pub seed: u64,
    pub steps: usize,
    pub guidance: V5Guidance,
    /// sway coefficient of the RF schedule; None = linear
    pub sway: Option<f64>,
    pub duration_scale: f64,
    pub seconds: Option<f64>,
    pub min_seconds: f64,
    pub max_seconds: f64,
    /// SilentCipher watermark on the finished audio (reference audio, speakers made from audio, re-encoded context)
    pub watermark: bool,
}

#[derive(Default, Clone, Debug)]
pub struct V5Times {
    pub text: f64,
    pub caption: f64,
    pub speaker: f64,
    pub dur: f64,
    pub kv: f64,
    pub sample: f64,
    pub decode: f64,
    pub watermark: f64,
    pub total: f64,
    pub dit_calls: usize,
}

pub struct V5Output {
    pub audio: Vec<f32>,
    /// the latent of the returned audio (frames x 32): the next line continues from it
    pub kept_latent: Vec<f32>,
    pub target_frames: usize,
    pub predicted_frames: f64,
    pub retried: bool,
    pub times: V5Times,
}

/// The sampled latent (frames x 32) and whether its dtype in Python is bf16: a plan in BF16 and the PDD sampler
/// return bf16, the RF and MeanFlow samplers on a plan in FP16 return FP32.
struct Latent {
    values: Vec<f32>,
    bf16: bool,
}

impl Latent {
    fn from_bf16(bits: &[u16]) -> Self {
        Latent { values: bits.iter().map(|&b| bf(b)).collect(), bf16: true }
    }

    /// a value as the latent's dtype holds it
    fn round(&self, v: f32) -> f32 {
        if self.bf16 { bf(to_bf(v)) } else { v }
    }

    /// the bytes of the tensor Python has at this point (v5-check)
    fn bytes(&self) -> Vec<u8> {
        if self.bf16 { as_bytes(&self.values.iter().map(|&v| to_bf(v)).collect::<Vec<u16>>()).to_vec() } else { as_bytes(&self.values).to_vec() }
    }
}

/// adaLN rows stored as `rows_f16` ? FP16 : bf16 -> the type the DiT plan takes. The two differ only when the model
/// folder's v5_assets and dit.plan come from exports of different kinds.
fn fit_rows(rows: &[u8], rows_f16: bool, plan_f16: bool) -> std::borrow::Cow<'_, [u8]> {
    if rows_f16 == plan_f16 {
        return rows.into();
    }
    let fitted: Vec<u16> = from_bytes::<u16>(rows).into_iter().map(|b| {
        if plan_f16 { half::f16::from_f32(bf(b)).to_bits() } else { to_bf(half::f16::from_bits(b).to_f32()) }
    }).collect();
    as_bytes(&fitted).to_vec().into()
}

/// One packed DiT batch of an RF step (or the single row of PDD / an unguided step): the rows' masks, RoPE,
/// latent mask and packed context, split into chunks the plan takes.
struct Pack {
    rows: usize,
    ctx_len: usize,
    chunks: Vec<Chunk>,
}

struct Chunk {
    start: usize,
    rows: usize,
    ctx_k: DevBuf,
    ctx_v: DevBuf,
    ctx_mask: DevBuf,
    rope_cos: DevBuf,
    rope_sin: DevBuf,
    latent_mask: DevBuf,
}

/// Device copies of one projected context (12, 1, len, heads, head_dim).
struct Kv {
    k: DevBuf,
    v: DevBuf,
    len: usize,
}

pub struct V5Pipeline {
    pub gpu: Gpu,
    pub info: V5Info,
    text: Model,
    caption: Option<Model>,
    dur: Option<Model>,
    kv_text: Model,
    kv_speaker: Model,
    kv_voice: Option<Model>,
    kv_style: Option<Model>,
    prefix: Option<Model>,
    speaker_enc: Option<Model>,
    adaln: Option<Model>,
    pub dit: Model,
    /// the DiT plan's floating-point side is FP16 (trt_v5.FP16_BASE; the encoders stay bf16): x, the adaLN rows and
    /// the context go in as FP16, the velocities come out as FP16 and are added up in FP32
    pub dit_f16: bool,
    pub codec: Codec,
    pub scratch: Pool,
    pub bufs: Pool,
    /// adaLN tables of the Python engine's schedules: (t bf16 bits of the steps, rows in the DiT plan's type)
    adaln_tables: Vec<(Vec<u16>, Vec<u8>)>,
    /// the rows last put on the device: (t sequence, buffer)
    adaln_dev: Option<(Vec<u16>, DevBuf)>,
    rope_cos: DevBuf,
    rope_sin: DevBuf,
    rope_len: usize,
    null_speaker: Vec<u16>,
    bracket_codes: Vec<i8>,
    scope_pairs: Vec<(i64, i64)>,
    unit_norm_w: Vec<f32>,
    unit_proj_w: Vec<f32>,
    unit_proj_b: f32,
    dur_eps: f32,
    rng: crate::rng::TorchRandn,
    text_cache: Vec<(Vec<i64>, DevBuf)>,
    caption_cache: Vec<(Vec<i64>, bool, DevBuf)>,
    speaker_cache: Option<(u64, DevBuf, usize, Kv)>,
    /// when Some: named host copies of the stages (v5-check)
    pub trace: Option<Vec<(String, Vec<u8>)>>,
    pub load_times: Vec<(String, f64)>,
    /// the plans folder holding codec_encoder.plan and the watermark plans (shared with the v4 models)
    pub shared_dir: PathBuf,
    codec_encoder: Option<crate::reference::CodecEncoder>,
    watermarker: Option<crate::watermark::Watermarker>,
    ref_cache: Option<(u64, Vec<f32>)>,
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn hash_u16s(data: &[u16]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &v in data {
        h ^= v as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^ ((data.len() as u64) << 32)
}

fn hash_f32s(data: &[f32]) -> u64 {
    let bits: Vec<u16> = data.iter().flat_map(|v| { let b = v.to_bits(); [b as u16, (b >> 16) as u16] }).collect();
    hash_u16s(&bits) ^ 0x5bd1_e995
}

/// layers.masked_mean of an all-valid (len, dim) bf16 state, in bf16 as torch computes it
fn mean_tokens(state: &[u16], len: usize, dim: usize) -> Vec<u16> {
    let denom = len.max(1) as f32;
    (0..dim).map(|d| {
        let s: f32 = (0..len).map(|t| bf(state[t * dim + d])).sum();
        to_bf(bf(to_bf(s)) / denom)
    }).collect()
}

/// audio_io.{leading,trailing}_silence_seconds: 10 ms RMS windows below peak + floor_db count as silence.
fn silence_seconds(audio: &[f32], rate: usize, floor_db: f64, trailing: bool) -> f64 {
    let window = (rate / 100).max(1);
    let count = audio.len() / window;
    if count == 0 {
        return 0.0;
    }
    let rms: Vec<f32> = (0..count).map(|w| {
        let s = &audio[w * window..(w + 1) * window];
        (s.iter().map(|v| v * v).sum::<f32>() / window as f32).sqrt()
    }).collect();
    let peak = rms.iter().cloned().fold(0f32, f32::max) as f64;
    if peak <= 1e-6 {
        return (count * window) as f64 / rate as f64;
    }
    let thr = (peak * 10f64.powf(floor_db / 20.0)) as f32;
    let silent = if trailing {
        match rms.iter().rposition(|&r| r > thr) {
            Some(last) => count - 1 - last,
            None => count,
        }
    } else {
        rms.iter().position(|&r| r > thr).unwrap_or(count)
    };
    (silent * window) as f64 / rate as f64
}

/// layers.patch_sequence_with_mask of an all-valid latent (frames x 32): (patches, patch * 32), zero padded.
fn patch_latent(latent: &[f32], patch: usize) -> (Vec<u16>, usize) {
    let frames = latent.len() / LATENT_DIM;
    let patches = frames.div_ceil(patch).max(1);
    let mut out = vec![0u16; patches * patch * LATENT_DIM];
    for (o, &v) in out.iter_mut().zip(latent) {
        *o = to_bf(v);
    }
    (out, patches)
}

impl V5Pipeline {
    pub fn load(dir: &Path, codec_path: &Path) -> Result<Self> {
        let mut load_times = Vec::new();
        let t0 = Instant::now();
        let info = V5Info::read(dir)?;
        let gpu = Gpu::new()?;
        crate::trt::init(&crate::nvinfer_dll(), 2)?;
        load_times.push(("cuda+trt".to_string(), t0.elapsed().as_secs_f64()));
        let has = |stem: &str| crate::backend::model_file(dir, stem).exists();
        let tw = Instant::now();
        let load = |stem: &str| -> Result<Model> {
            Model::load_stem(dir, stem).with_context(|| format!("{stem} を読み込めません（{}）", dir.display()))
        };
        let opt = |stem: &str| -> Result<Option<Model>> { if has(stem) { load(stem).map(Some) } else { Ok(None) } };
        let (text, caption, dur, kv_text, kv_speaker, kv_voice, kv_style, prefix, speaker_enc, adaln, dit, codec) =
            std::thread::scope(|s| {
                let a = s.spawn(|| load("v5_text"));
                let b = s.spawn(|| opt("v5_caption"));
                let c = s.spawn(|| opt("v5_dur"));
                let d = s.spawn(|| load("v5_kv_text"));
                let e = s.spawn(|| load("v5_kv_speaker"));
                let f = s.spawn(|| opt("v5_kv_voice"));
                let g = s.spawn(|| opt("v5_kv_style"));
                let h = s.spawn(|| opt("v5_prefix"));
                let i = s.spawn(|| opt("v5_speaker"));
                let j = s.spawn(|| opt("v5_adaln"));
                let k = s.spawn(|| Model::load(&dir.join("dit.plan")).context("dit.plan を読み込めません"));
                let l = s.spawn(|| Model::load(codec_path).with_context(|| format!("codec {}", codec_path.display())));
                (a.join().unwrap(), b.join().unwrap(), c.join().unwrap(), d.join().unwrap(), e.join().unwrap(),
                 f.join().unwrap(), g.join().unwrap(), h.join().unwrap(), i.join().unwrap(), j.join().unwrap(),
                 k.join().unwrap(), l.join().unwrap())
            });
        load_times.push(("plans".to_string(), tw.elapsed().as_secs_f64()));
        let dit = dit?;
        let dit_f16 = dit.is_f16("x");
        let assets = Capture::open(&dir.join("v5_assets.safetensors"))?;
        let mut adaln_tables = Vec::new();
        for name in assets.names() {
            if let Some(stem) = name.strip_prefix("adaln.").and_then(|n| n.strip_suffix(".t")) {
                let rows = assets.get(&format!("adaln.{stem}.rows"))?;
                let rows_f16 = rows.dtype == safetensors::Dtype::F16;
                adaln_tables.push((assets.get(&name)?.u16s(), fit_rows(&rows.data, rows_f16, dit_f16).into_owned()));
            }
        }
        let rc = assets.get("rope_cos")?;
        let rope_len = rc.shape[0];
        let rope_cos = gpu.upload(&rc.data)?;
        let rope_sin = gpu.upload(&assets.get("rope_sin")?.data)?;
        let (mut null_speaker, mut bracket_codes, mut scope_pairs) = (vec![0u16; info.speaker_dim], Vec::new(), Vec::new());
        let (mut unit_norm_w, mut unit_proj_w, mut unit_proj_b) = (Vec::new(), Vec::new(), 0.0);
        if assets.has("dur.null_speaker") {
            null_speaker = assets.get("dur.null_speaker")?.u16s();
            bracket_codes = assets.get("dur.bracket_codes")?.data.iter().map(|&b| b as i8).collect();
            let open = assets.get("dur.scope_open_ids")?.i64s();
            let close = assets.get("dur.scope_close_ids")?.i64s();
            scope_pairs = open.into_iter().zip(close).collect();
            unit_norm_w = assets.get("dur.unit_norm_weight")?.f32s();
            unit_proj_w = assets.get("dur.unit_proj_weight")?.f32s();
            unit_proj_b = assets.get("dur.unit_proj_bias")?.f32s()[0];
        }
        let dur_eps = serde_json::from_str::<Value>(&std::fs::read_to_string(dir.join("model.json"))?)?["duration_eps"]
            .as_f64().unwrap_or(1e-5) as f32;
        let rng = crate::rng::TorchRandn::new(&gpu)?;
        Ok(V5Pipeline {
            info: info.clone(),
            text: text?,
            caption: caption?,
            dur: dur?,
            kv_text: kv_text?,
            kv_speaker: kv_speaker?,
            kv_voice: kv_voice?,
            kv_style: kv_style?,
            prefix: prefix?,
            speaker_enc: speaker_enc?,
            adaln: adaln?,
            dit,
            dit_f16,
            codec: Codec::from_engine(codec?, info.hop),
            scratch: Pool::default(),
            bufs: Pool::default(),
            adaln_tables,
            adaln_dev: None,
            rope_cos,
            rope_sin,
            rope_len,
            null_speaker,
            bracket_codes,
            scope_pairs,
            unit_norm_w,
            unit_proj_w,
            unit_proj_b,
            dur_eps,
            rng,
            text_cache: Vec::new(),
            caption_cache: Vec::new(),
            speaker_cache: None,
            trace: None,
            load_times,
            shared_dir: dir.parent().and_then(|p| p.parent()).map(Path::to_path_buf).unwrap_or_else(|| dir.to_path_buf()),
            codec_encoder: None,
            watermarker: None,
            ref_cache: None,
            gpu,
        })
    }

    /// Give back the per-request buffers (the idle release of the server).
    pub fn release(&mut self) {
        self.scratch.clear();
        self.bufs.clear();
        self.codec.release_scratch();
    }

    pub fn supports_prefix(&self) -> bool {
        self.prefix.is_some()
    }

    pub fn supports_captions(&self) -> bool {
        self.caption.is_some() && self.kv_voice.is_some() && self.kv_style.is_some()
    }

    fn trace_dev(&mut self, name: &str, ptr: u64, bytes: usize) -> Result<()> {
        if self.trace.is_some() {
            let data = self.gpu.read_raw(ptr, bytes)?;
            self.trace.as_mut().unwrap().push((name.to_string(), data));
        }
        Ok(())
    }

    fn trace_host(&mut self, name: &str, data: &[u8]) {
        if let Some(t) = self.trace.as_mut() {
            t.push((name.to_string(), data.to_vec()));
        }
    }

    /// text_encoder + text_norm of all-valid ids: (len, text_dim) bf16, cached per ids.
    fn text_state(&mut self, ids: &[i64]) -> Result<u64> {
        if let Some(pos) = self.text_cache.iter().position(|(i, _)| i == ids) {
            let e = self.text_cache.remove(pos);
            let p = e.1.ptr(&self.gpu);
            self.text_cache.insert(0, e);
            return Ok(p);
        }
        let n = ids.len();
        let idp = { let b = self.bufs.get(&self.gpu, "text_ids", n * 8)?; self.gpu.write(b, as_bytes(ids))?; b.ptr(&self.gpu) };
        let mkp = { let b = self.bufs.get(&self.gpu, "text_mask", n)?; self.gpu.write(b, &vec![1u8; n])?; b.ptr(&self.gpu) };
        let outs = self.text.run(&self.gpu, &[("ids", vec![1, n as i64], idp), ("mask", vec![1, n as i64], mkp)],
                                 &mut self.bufs, "text.", &mut self.scratch)?;
        let bytes = n * self.info.text_dim * 2;
        let keep = self.gpu.alloc(bytes)?;
        self.gpu.dtod(keep.ptr(&self.gpu), outs[0].2, bytes)?;
        let p = keep.ptr(&self.gpu);
        self.text_cache.insert(0, (ids.to_vec(), keep));
        self.text_cache.truncate(CACHE_SIZE);
        Ok(p)
    }

    /// caption backbone + caption (voice) or style projector: (len, caption_dim) bf16, cached.
    fn caption_state(&mut self, ids: &[i64], style: bool) -> Result<u64> {
        if let Some(pos) = self.caption_cache.iter().position(|(i, s, _)| i == ids && *s == style) {
            let e = self.caption_cache.remove(pos);
            let p = e.2.ptr(&self.gpu);
            self.caption_cache.insert(0, e);
            return Ok(p);
        }
        let model = self.caption.as_ref().ok_or_else(|| anyhow!("このモデルの plan はキャプションに対応していません"))?;
        let n = ids.len();
        let idp = { let b = self.bufs.get(&self.gpu, "cap_ids", n * 8)?; self.gpu.write(b, as_bytes(ids))?; b.ptr(&self.gpu) };
        let mkp = { let b = self.bufs.get(&self.gpu, "cap_mask", n)?; self.gpu.write(b, &vec![1u8; n])?; b.ptr(&self.gpu) };
        let outs = model.run(&self.gpu, &[("ids", vec![1, n as i64], idp), ("mask", vec![1, n as i64], mkp)],
                             &mut self.bufs, "cap.", &mut self.scratch)?;
        let want = if style { "style_state" } else { "voice_state" };
        let src = outs.iter().find(|o| o.0 == want).ok_or_else(|| anyhow!("v5_caption has no {want}"))?.2;
        let bytes = n * self.info.caption_dim * 2;
        let keep = self.gpu.alloc(bytes)?;
        self.gpu.dtod(keep.ptr(&self.gpu), src, bytes)?;
        let p = keep.ptr(&self.gpu);
        self.caption_cache.insert(0, (ids.to_vec(), style, keep));
        self.caption_cache.truncate(CACHE_SIZE);
        Ok(p)
    }

    /// Run one of the kv plans on (len, dim) at `state` into fresh device buffers.
    fn project(&mut self, which: &str, state: u64, len: usize, dim: usize) -> Result<Kv> {
        let model = match which {
            "text" => &self.kv_text,
            "speaker" => &self.kv_speaker,
            "voice" => self.kv_voice.as_ref().ok_or_else(|| anyhow!("v5_kv_voice.plan がありません"))?,
            _ => self.kv_style.as_ref().ok_or_else(|| anyhow!("v5_kv_style.plan がありません"))?,
        };
        let outs = model.run(&self.gpu, &[("state", vec![1, len as i64, dim as i64], state)], &mut self.bufs,
                             &format!("kv_{which}."), &mut self.scratch)?;
        self.keep_kv(&outs, len)
    }

    fn keep_kv(&mut self, outs: &[(String, Vec<i64>, u64)], len: usize) -> Result<Kv> {
        let bytes = self.info.layers * len * self.info.row_elems() * 2;
        let get = |n: &str| outs.iter().find(|o| o.0 == n).map(|o| o.2).ok_or_else(|| anyhow!("kv plan has no {n}"));
        let (kp, vp) = (get("k")?, get("v")?);
        let k = self.gpu.alloc(bytes)?;
        let v = self.gpu.alloc(bytes)?;
        self.gpu.dtod(k.ptr(&self.gpu), kp, bytes)?;
        self.gpu.dtod(v.ptr(&self.gpu), vp, bytes)?;
        Ok(Kv { k, v, len })
    }

    /// The speaker state (tokens, speaker_dim) and its K/V, cached for the last speaker; None without one.
    fn speaker(&mut self, spk: &V5Speaker) -> Result<Option<(u64, usize, u64, u64)>> {
        let key = match spk {
            V5Speaker::None => return Ok(None),
            V5Speaker::Embedding(e) => hash_u16s(e),
            V5Speaker::Latent(l) => hash_f32s(l),
        };
        if let Some((h, st, n, kv)) = &self.speaker_cache {
            if *h == key {
                return Ok(Some((st.ptr(&self.gpu), *n, kv.k.ptr(&self.gpu), kv.v.ptr(&self.gpu))));
            }
        }
        let dim = self.info.speaker_dim;
        let (state, tokens) = match spk {
            V5Speaker::Embedding(e) => {
                if e.is_empty() || e.len() % dim != 0 {
                    bail!("話者の埋め込みの大きさが合いません（{} 値）", e.len());
                }
                (self.gpu.upload(as_bytes(e))?, e.len() / dim)
            }
            V5Speaker::Latent(l) => {
                let enc = self.speaker_enc.as_ref().ok_or_else(|| anyhow!("このモデルの plan は参照音声に対応していません"))?;
                let cap = ((self.info.max_ref_seconds.min(60.0) * self.info.sample_rate as f64 / self.info.hop as f64).ceil()
                    as usize).max(1);
                let frames = (l.len() / LATENT_DIM).min(cap);
                let (patched, patches) = patch_latent(&l[..frames * LATENT_DIM], self.info.speaker_patch);
                let pp = { let b = self.bufs.get(&self.gpu, "spk_patched", patched.len() * 2)?; self.gpu.write(b, as_bytes(&patched))?; b.ptr(&self.gpu) };
                let mp = { let b = self.bufs.get(&self.gpu, "spk_pmask", patches)?; self.gpu.write(b, &vec![1u8; patches])?; b.ptr(&self.gpu) };
                let w = (self.info.speaker_patch * LATENT_DIM) as i64;
                let outs = enc.run(&self.gpu, &[("patched", vec![1, patches as i64, w], pp), ("patch_mask", vec![1, patches as i64], mp)],
                                   &mut self.bufs, "spk.", &mut self.scratch)?;
                let tokens = patches + 1;
                let keep = self.gpu.alloc(tokens * dim * 2)?;
                self.gpu.dtod(keep.ptr(&self.gpu), outs[0].2, tokens * dim * 2)?;
                (keep, tokens)
            }
            V5Speaker::None => unreachable!(),
        };
        let sp = state.ptr(&self.gpu);
        let kv = self.project("speaker", sp, tokens, dim)?;
        let (kp, vp) = (kv.k.ptr(&self.gpu), kv.v.ptr(&self.gpu));
        self.speaker_cache = Some((key, state, tokens, kv));
        Ok(Some((sp, tokens, kp, vp)))
    }

    /// DurationPredictor.forward for one all-valid row: the predicted frames, expm1(log1p(total)).
    fn predict_frames(&mut self, text: u64, ids: &[i64], spk_vec: &[u16], voice_vec: &[u16], style_vec: &[u16]) -> Result<f64> {
        let n = ids.len();
        let model = self.dur.as_ref().ok_or_else(|| anyhow!("このモデルには時間予測がありません（秒数を指定してください）"))?;
        let up = |bufs: &mut Pool, gpu: &Gpu, name: &str, v: &[u16]| -> Result<u64> {
            let b = bufs.get(gpu, name, v.len() * 2)?;
            gpu.write(b, as_bytes(v))?;
            Ok(b.ptr(gpu))
        };
        let sp = up(&mut self.bufs, &self.gpu, "dur_spk", spk_vec)?;
        let vp = up(&mut self.bufs, &self.gpu, "dur_voice", voice_vec)?;
        let stp = up(&mut self.bufs, &self.gpu, "dur_style", style_vec)?;
        let info = &self.info;
        let outs = model.run(&self.gpu, &[
            ("text_state", vec![1, n as i64, info.text_dim as i64], text),
            ("speaker_vec", vec![1, info.speaker_dim as i64], sp),
            ("voice_vec", vec![1, info.caption_dim as i64], vp),
            ("style_vec", vec![1, info.caption_dim as i64], stp),
        ], &mut self.bufs, "dur.", &mut self.scratch)?;
        let get = |name: &str| outs.iter().find(|o| o.0 == name).map(|o| o.2).ok_or_else(|| anyhow!("v5_dur has no {name}"));
        let logits: Vec<f32> = from_bytes(&self.gpu.read_raw(get("token_logits")?, n * 4)?);
        let alpha: Vec<f32> = from_bytes(&self.gpu.read_raw(get("scope_alpha")?, n * 4)?);

        // duration_units.build_duration_token_layout for one row of valid tokens
        let code = |p: usize| -> i32 {
            if self.bracket_codes.is_empty() { 0 } else { self.bracket_codes[(ids[p].max(0) as usize).min(self.bracket_codes.len() - 1)] as i32 }
        };
        let codes: Vec<i32> = (0..n).map(code).collect();
        let has = |p: usize| codes[p] != 0;
        let opens = |p: usize| codes[p] & BRACKET_OPEN != 0;
        let close_first = |p: usize| codes[p] & BRACKET_CLOSE_FIRST != 0;
        let inside_after = |p: usize| codes[p] & BRACKET_INSIDE_AFTER != 0;
        let self_closed = |p: usize| codes[p] & BRACKET_SELF_CLOSED != 0;
        let mut state_after = vec![false; n];
        let mut last_bracket: isize = -1;
        for p in 0..n {
            if has(p) {
                last_bracket = p as isize;
            }
            state_after[p] = last_bracket >= 0 && inside_after(last_bracket as usize);
        }
        let mut first_at_or_after = vec![n; n + 1];
        for p in (0..n).rev() {
            first_at_or_after[p] = if has(p) { p } else { first_at_or_after[p + 1] };
        }
        let closed_at_open: Vec<bool> = (0..n).map(|p| {
            let nb = if p + 1 < n { first_at_or_after[p + 1] } else { n };
            let next_closes = nb < n && close_first(nb);
            opens(p) && if inside_after(p) { next_closes } else { self_closed(p) }
        }).collect();
        let mut silent = vec![false; n];
        let mut unit = vec![-1isize; n];
        let mut last_open: isize = -1;
        let mut units = 0isize;
        for p in 0..n {
            if opens(p) {
                last_open = p as isize;
            }
            let inside_before = p > 0 && state_after[p - 1];
            let unit_closed = last_open >= 0 && closed_at_open[last_open as usize];
            let member = (inside_before || opens(p)) && unit_closed;
            if member {
                if opens(p) {
                    units += 1;
                }
                unit[p] = units - 1;
                silent[p] = true;
            }
        }
        // scope tags: per pair, the source of each enclosed token is the last opening tag at its depth
        let k = self.scope_pairs.len();
        let mut source = vec![-1isize; n * k];
        for (pi, &(open_id, close_id)) in self.scope_pairs.iter().enumerate() {
            let (mut raw, mut cummin) = (0i64, i64::MAX);
            let mut last_at_depth: HashMap<i64, usize> = HashMap::new();
            for p in 0..n {
                let is_open = ids[p] == open_id;
                let is_close = ids[p] == close_id;
                if is_open || is_close {
                    silent[p] = true;
                }
                raw += is_open as i64 - is_close as i64;
                cummin = cummin.min(raw);
                let depth = raw - cummin.min(0);
                if is_open {
                    last_at_depth.insert(depth, p);
                }
                if depth > 0 && !is_open && !is_close {
                    if let Some(&q) = last_at_depth.get(&depth) {
                        source[p * k + pi] = q as isize;
                    }
                }
            }
        }
        // DurationPredictor.sum_token_frames
        let mut frames: Vec<f32> = (0..n).map(|p| {
            let mut f = softplus(logits[p]);
            if k > 0 {
                let mut rate = 0f32;
                for pi in 0..k {
                    let s = source[p * k + pi];
                    if s >= 0 {
                        rate += alpha[s as usize];
                    }
                }
                f *= rate.clamp(-DURATION_MAX_LOG_RATE, DURATION_MAX_LOG_RATE).exp();
            }
            if silent[p] { 0.0 } else { f }
        }).collect();
        if units > 0 {
            let hd = self.info.dur_hidden;
            let h: Vec<u16> = from_bytes(&self.gpu.read_raw(get("h")?, n * hd * 2)?);
            for u in 0..units {
                let members: Vec<usize> = (0..n).filter(|&p| unit[p] == u).collect();
                let count = members.len() as f32;
                let mean: Vec<f32> = (0..hd).map(|d| {
                    let s: f32 = members.iter().map(|&p| bf(h[p * hd + d])).sum();
                    bf(to_bf(s / count))
                }).collect();
                let ms = mean.iter().map(|x| x * x).sum::<f32>() / hd as f32;
                let inv = 1.0 / (ms + self.dur_eps).sqrt();
                let mut acc = 0f32;
                for d in 0..hd {
                    acc += bf(to_bf(mean[d] * inv * self.unit_norm_w[d])) * self.unit_proj_w[d];
                }
                let logit = bf(to_bf(acc + self.unit_proj_b));
                let share = softplus(logit) / count;
                for &p in &members {
                    frames[p] += share;
                }
            }
        }
        let total: f32 = frames.iter().sum();
        let log_frames = total.max(0.0).ln_1p();
        self.trace_host("dur.log_frames", as_bytes(&[log_frames]));
        Ok(log_frames.exp_m1() as f64)
    }

    /// adaLN rows (layers, 2, 3, model_dim) of the steps `ts` (t bf16 bits), one after another on the device: the
    /// Python engine's own table when the schedule is one of the exported ones (V5AdalnPrecompute.table computes
    /// all steps of a synthesis in one call, and its rows depend on that), else the v5_adaln plan.
    fn mod_rows(&mut self, ts: &[u16]) -> Result<u64> {
        if let Some((seq, buf)) = &self.adaln_dev {
            if seq == ts {
                return Ok(buf.ptr(&self.gpu));
            }
        }
        let rb = self.info.mod_bytes();
        let buf = match self.adaln_tables.iter().find(|(seq, _)| seq == ts) {
            Some((_, rows)) => self.gpu.upload(&rows[..ts.len() * rb])?,
            None => {
                let plan = self.adaln.as_ref().ok_or_else(|| anyhow!("この手順数の adaLN の表がなく、v5_adaln.plan もありません"))?;
                let tp = { let b = self.bufs.get(&self.gpu, "adaln_t", ts.len() * 2)?; self.gpu.write(b, as_bytes(ts))?; b.ptr(&self.gpu) };
                let outs = plan.run(&self.gpu, &[("t", vec![ts.len() as i64], tp)], &mut self.bufs, "adaln.", &mut self.scratch)?;
                let buf = self.gpu.alloc(ts.len() * rb)?;
                self.gpu.dtod(buf.ptr(&self.gpu), outs[0].2, ts.len() * rb)?;
                if plan.is_f16("mod") != self.dit_f16 {
                    self.gpu.cast16(buf.ptr(&self.gpu), ts.len() * rb / 2, self.dit_f16)?;
                }
                buf
            }
        };
        let p = buf.ptr(&self.gpu);
        self.adaln_dev = Some((ts.to_vec(), buf));
        Ok(p)
    }

    /// Pack the context of `rows` branches (trt_v5._pack_context after rf._pack_branches): text (full text,
    /// or the untagged text in a "tag" row), speaker, voice, style, prefix; a row's dropped condition is masked.
    /// Columns invalid in every row are left out, as Python compacts them.
    #[allow(clippy::too_many_arguments)]
    fn make_pack(&mut self, branches: &[&str], text: &Kv, untagged: Option<&Kv>, speaker: Option<(u64, u64, usize)>,
                 voice: Option<&Kv>, style: Option<&Kv>, prefix: Option<&Kv>, frames: usize, target_start: usize) -> Result<Pack> {
        let rows = branches.len();
        let has_tag = branches.contains(&"tag");
        let tw = if has_tag { text.len.max(untagged.map(|u| u.len).unwrap_or(0)) } else { text.len };
        let sl = speaker.map(|s| s.2).unwrap_or(0);
        let vl = voice.map(|v| v.len).unwrap_or(0);
        let stl = style.map(|v| v.len).unwrap_or(0);
        let pl = prefix.map(|v| v.len).unwrap_or(0);
        let c = tw + sl + vl + stl + pl;
        let (layers, re) = (self.info.layers, self.info.row_elems());
        // the text part at width tw (zero beyond the text)
        let pad = |gpu: &Gpu, kv: &Kv, width: usize| -> Result<(DevBuf, DevBuf)> {
            let bytes = layers * width * re * 2;
            let (k, v) = (gpu.alloc(bytes)?, gpu.alloc(bytes)?);
            gpu.zero(k.ptr(gpu), bytes)?;
            gpu.zero(v.ptr(gpu), bytes)?;
            for l in 0..layers {
                let (src, dst, n) = ((l * kv.len * re * 2) as u64, (l * width * re * 2) as u64, kv.len * re * 2);
                gpu.dtod(k.ptr(gpu) + dst, kv.k.ptr(gpu) + src, n)?;
                gpu.dtod(v.ptr(gpu) + dst, kv.v.ptr(gpu) + src, n)?;
            }
            Ok((k, v))
        };
        let text_padded = if tw > text.len { Some(pad(&self.gpu, text, tw)?) } else { None };
        let untag_padded = match (has_tag, untagged) {
            (true, Some(u)) if tw > u.len => Some(pad(&self.gpu, u, tw)?),
            _ => None,
        };
        let (tk, tv) = match &text_padded { Some((k, v)) => (k.ptr(&self.gpu), v.ptr(&self.gpu)), None => (text.k.ptr(&self.gpu), text.v.ptr(&self.gpu)) };
        let (sk, sv) = speaker.map(|s| (s.0, s.1)).unwrap_or((0, 0));
        let ptrs = |kv: Option<&Kv>, g: &Gpu| kv.map(|x| (x.k.ptr(g), x.v.ptr(g))).unwrap_or((0, 0));
        let (vk, vv) = ptrs(voice, &self.gpu);
        let (stk, stv) = ptrs(style, &self.gpu);
        let (pk, pv) = ptrs(prefix, &self.gpu);
        let mut masks = vec![0u8; rows * c];
        for (r, b) in branches.iter().enumerate() {
            let m = &mut masks[r * c..(r + 1) * c];
            let text_valid = match *b { "text" => 0, "tag" => untagged.map(|u| u.len).unwrap_or(0), _ => text.len };
            m[..text_valid].fill(1);
            if *b != "speaker" { m[tw..tw + sl].fill(1); }
            if *b != "voice" { m[tw + sl..tw + sl + vl].fill(1); }
            if *b != "style" { m[tw + sl + vl..tw + sl + vl + stl].fill(1); }
            m[c - pl..].fill(1);
        }
        let keep: Vec<usize> = (0..c).filter(|&j| (0..rows).any(|r| masks[r * c + j] != 0)).collect();
        if keep.len() != c {
            // only text padding can be empty in every row here (a pack without the tag row never pads)
            bail!("internal: unexpected empty context columns");
        }
        let cos = self.rope_cos.ptr(&self.gpu) + (target_start * self.info.head_dim / 2 * 4) as u64;
        let sin = self.rope_sin.ptr(&self.gpu) + (target_start * self.info.head_dim / 2 * 4) as u64;
        if target_start + frames > self.rope_len {
            bail!("RoPE の表が足りません（{} > {}）", target_start + frames, self.rope_len);
        }
        let rope_row = frames * self.info.head_dim / 2 * 4;
        let mut chunks = Vec::new();
        let mut start = 0;
        let limit = dit_batch_limit(&self.dit, frames);
        while start < rows {
            let nb = (rows - start).min(limit);
            let bytes = layers * nb * c * re * 2;
            let (ck, cv) = (self.gpu.alloc(bytes)?, self.gpu.alloc(bytes)?);
            let parts_k = [(tk, tw), (sk, sl), (vk, vl), (stk, stl), (pk, pl)];
            let parts_v = [(tv, tw), (sv, sl), (vv, vl), (stv, stl), (pv, pl)];
            self.gpu.concat_kv_layers(ck.ptr(&self.gpu), &parts_k, layers, nb, re)?;
            self.gpu.concat_kv_layers(cv.ptr(&self.gpu), &parts_v, layers, nb, re)?;
            for r in 0..nb {
                if branches[start + r] != "tag" {
                    continue;
                }
                let u = untagged.ok_or_else(|| anyhow!("internal: tag branch without untagged text"))?;
                let (uk, uv, ulen) = match &untag_padded { Some((k, v)) => (k.ptr(&self.gpu), v.ptr(&self.gpu), tw), None => (u.k.ptr(&self.gpu), u.v.ptr(&self.gpu), u.len) };
                for l in 0..layers {
                    let dst = (((l * nb + r) * c) * re * 2) as u64;
                    let src = (l * ulen * re * 2) as u64;
                    self.gpu.dtod(ck.ptr(&self.gpu) + dst, uk + src, tw * re * 2)?;
                    self.gpu.dtod(cv.ptr(&self.gpu) + dst, uv + src, tw * re * 2)?;
                }
            }
            if self.dit_f16 {
                self.gpu.cast16(ck.ptr(&self.gpu), bytes / 2, true)?;
                self.gpu.cast16(cv.ptr(&self.gpu), bytes / 2, true)?;
            }
            let mask = self.gpu.upload(&masks[start * c..(start + nb) * c])?;
            let (rc, rs) = (self.gpu.alloc(nb * rope_row)?, self.gpu.alloc(nb * rope_row)?);
            for r in 0..nb {
                self.gpu.dtod(rc.ptr(&self.gpu) + (r * rope_row) as u64, cos, rope_row)?;
                self.gpu.dtod(rs.ptr(&self.gpu) + (r * rope_row) as u64, sin, rope_row)?;
            }
            let lm = self.gpu.upload(&vec![1u8; nb * frames])?;
            chunks.push(Chunk { start, rows: nb, ctx_k: ck, ctx_v: cv, ctx_mask: mask, rope_cos: rc, rope_sin: rs, latent_mask: lm });
            start += nb;
        }
        Ok(Pack { rows, ctx_len: c, chunks })
    }

    /// One DiT evaluation of every row of `pack` at the same x and adaLN row: velocities (rows, frames, out_dim)
    /// at the returned pointer. x and the velocities are in the plan's type (bf16 or FP16).
    fn run_pack(&mut self, pack: &Pack, x: u64, mod_row: u64, frames: usize, out_dim: usize, call: usize) -> Result<u64> {
        self.run_pack_with(pack, x, mod_row, frames, out_dim, call, None)
    }

    /// `delta_row`: one row of the plan's delta_t input (MeanFlow); with it `mod_row` is one raw t value.
    #[allow(clippy::too_many_arguments)]
    fn run_pack_with(&mut self, pack: &Pack, x: u64, mod_row: u64, frames: usize, out_dim: usize, call: usize,
                     delta_row: Option<u64>) -> Result<u64> {
        let (layers, heads, hd) = (self.info.layers as i64, self.info.heads as i64, self.info.head_dim as i64);
        let raw_t = self.dit.input_shape("t").map(|s| s.len() == 1).unwrap_or(false);
        let te = self.dit.input_elem("t").map(|e| e.0).unwrap_or(4);
        let rb = if raw_t { te } else { self.info.mod_bytes() };
        let xb = frames * LATENT_DIM * 2;
        let ob = frames * out_dim * 2;
        let vall = self.bufs.ptr(&self.gpu, "v_all", pack.rows * ob)?;
        let most = pack.chunks.iter().map(|c| c.rows).max().unwrap_or(1);
        let xr = self.bufs.ptr(&self.gpu, "x_rows", most * xb)?;
        let mr = self.bufs.ptr(&self.gpu, "mod_rep", most * rb)?;
        for r in 0..most {
            self.gpu.dtod(xr + (r * xb) as u64, x, xb)?;
            self.gpu.dtod(mr + (r * rb) as u64, mod_row, rb)?;
        }
        let dr = match delta_row {
            Some(d) => {
                let de = self.dit.input_elem("delta_t").map(|e| e.0).unwrap_or(4);
                let p = self.bufs.ptr(&self.gpu, "delta_rep", most * de)?;
                for r in 0..most {
                    self.gpu.dtod(p + (r * de) as u64, d, de)?;
                }
                Some(p)
            }
            None => None,
        };
        let (f, c) = (frames as i64, pack.ctx_len as i64);
        for ch in &pack.chunks {
            let b = ch.rows as i64;
            let mut ins = vec![
                ("x", vec![b, f, LATENT_DIM as i64], xr),
                ("t", if raw_t { vec![b] } else { vec![b, layers, 2, 3, heads * hd] }, mr),
                ("latent_mask", vec![b, f], ch.latent_mask.ptr(&self.gpu)),
                ("ctx_mask", vec![b, c], ch.ctx_mask.ptr(&self.gpu)),
                ("rope_cos", vec![b, f, hd / 2], ch.rope_cos.ptr(&self.gpu)),
                ("rope_sin", vec![b, f, hd / 2], ch.rope_sin.ptr(&self.gpu)),
                ("ctx_k", vec![layers, b, c, heads, hd], ch.ctx_k.ptr(&self.gpu)),
                ("ctx_v", vec![layers, b, c, heads, hd], ch.ctx_v.ptr(&self.gpu)),
            ];
            if let Some(p) = dr {
                ins.push(("delta_t", vec![b], p));
            }
            let outs = self.dit.run(&self.gpu, &ins, &mut self.bufs, "dit.", &mut self.scratch)?;
            self.gpu.dtod(vall + (ch.start * ob) as u64, outs[0].2, ch.rows * ob)?;
            if self.trace.is_some() && ch.start == 0 {
                self.trace_dev(&format!("dit{call}.x"), xr, xb)?;
                self.trace_dev(&format!("dit{call}.mod"), mr, rb)?;
                self.trace_dev(&format!("dit{call}.ctx_k"), ch.ctx_k.ptr(&self.gpu), ch.ctx_k.len())?;
                self.trace_dev(&format!("dit{call}.ctx_v"), ch.ctx_v.ptr(&self.gpu), ch.ctx_v.len())?;
                self.trace_dev(&format!("dit{call}.rope_cos"), ch.rope_cos.ptr(&self.gpu), frames * (hd as usize / 2) * 4)?;
            }
        }
        if self.trace.is_some() {
            self.trace_dev(&format!("dit{call}.out"), vall, pack.rows * ob)?;
        }
        Ok(vall)
    }

    /// Everything before sampling that does not depend on the target length.
    fn synth_inner(&mut self, req: &V5Request, times: &mut V5Times) -> Result<V5Output> {
        let info = self.info.clone();
        let t = Instant::now();
        let text = self.text_state(&req.text_ids)?;
        let new_ids = req.new_text_ids.as_ref().filter(|n| **n != req.text_ids);
        let new_text = match new_ids { Some(n) => self.text_state(n)?, None => text };
        let untag_text = match &req.untagged_ids { Some(u) => Some(self.text_state(u)?), None => None };
        if self.trace.is_some() {
            self.trace_dev("text.full", text, req.text_ids.len() * info.text_dim * 2)?;
            let nl = new_ids.map(|n| n.len()).unwrap_or(req.text_ids.len());
            self.trace_dev("text.new", new_text, nl * info.text_dim * 2)?;
        }
        times.text = t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        let voice = match &req.voice_ids { Some(ids) => Some((self.caption_state(ids, false)?, ids.len())), None => None };
        let style = match &req.style_ids { Some(ids) => Some((self.caption_state(ids, true)?, ids.len())), None => None };
        times.caption = t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        let speaker = self.speaker(&req.speaker)?;
        times.speaker = t.elapsed().as_secs_f64() * 1e3;

        // the target length (InferenceRuntime._resolve_target_length)
        let t = Instant::now();
        let sr = info.sample_rate as f64;
        let hop = info.hop;
        let history_all = req.history.len() / LATENT_DIM;
        let history: &[f32] = &req.history[history_all.saturating_sub(info.max_prefix_frames) * LATENT_DIM..];
        let mut max_seconds = req.max_seconds;
        if history_all > 0 {
            let room = info.max_clip_frames - info.min_frames;
            max_seconds = max_seconds.min(room as f64 * hop as f64 / sr);
        }
        let max_samples = if max_seconds.is_finite() { Some((max_seconds * sr).floor() as usize) } else { None };
        let (mut target_frames, mut target_samples, predicted) = if let Some(secs) = req.seconds {
            let s = secs.max(req.min_seconds).min(max_seconds);
            let samples = ((s * sr) as usize).max(1);
            (samples.div_ceil(hop), samples, 0.0)
        } else {
            let sd = info.speaker_dim;
            let spk_vec: Vec<u16> = match speaker {
                Some((sp, _, _, _)) => from_bytes(&self.gpu.read_raw(sp, sd * 2)?),
                None => self.null_speaker.clone(),
            };
            let cd = info.caption_dim;
            let mut vec_of = |c: Option<(u64, usize)>| -> Result<Vec<u16>> {
                Ok(match c {
                    Some((p, n)) => mean_tokens(&from_bytes::<u16>(&self.gpu.read_raw(p, n * cd * 2)?), n, cd),
                    None => vec![0u16; cd],
                })
            };
            let (vv, sv) = (vec_of(voice)?, vec_of(style)?);
            let ids = new_ids.cloned().unwrap_or_else(|| req.text_ids.clone());
            let predicted = self.predict_frames(new_text, &ids, &spk_vec, &vv, &sv)?;
            let min_frames = ((req.min_seconds * sr / hop as f64).ceil() as usize).max(1);
            let max_frames = max_samples.map(|m| (m / hop).max(1)).unwrap_or(usize::MAX);
            // Python's round() (half to even) of the scaled f64
            let tf = (predicted * req.duration_scale).round_ties_even() as i64;
            let tf = (tf.max(min_frames as i64) as usize).min(max_frames);
            let mut ts = tf * hop;
            if let Some(m) = max_samples {
                ts = ts.min(m);
            }
            (tf, ts, predicted)
        };
        times.dur = t.elapsed().as_secs_f64() * 1e3;

        // text, untagged text and caption K/V (they do not depend on the length)
        let t = Instant::now();
        let text_kv = self.project("text", text, req.text_ids.len(), info.text_dim)?;
        let untag_kv = match (untag_text, &req.untagged_ids) { (Some(p), Some(u)) => Some(self.project("text", p, u.len(), info.text_dim)?), _ => None };
        let voice_kv = match voice { Some((p, n)) => Some(self.project("voice", p, n, info.caption_dim)?), None => None };
        let style_kv = match style { Some((p, n)) => Some(self.project("style", p, n, info.caption_dim)?), None => None };
        times.kv = t.elapsed().as_secs_f64() * 1e3;

        let mut retried = false;
        loop {
            let z = self.generate(req, target_frames, history, speaker, &text_kv, untag_kv.as_ref(), voice_kv.as_ref(),
                                  style_kv.as_ref(), times)?;
            let t = Instant::now();
            let (audio, kept_latent, hit_cutoff) = self.decode(req, &z, target_frames, target_samples, history)?;
            times.decode += t.elapsed().as_secs_f64() * 1e3;
            if !retried && hit_cutoff && req.retry_on_cutoff && req.seconds.is_none() && history_all > 0 {
                // InferenceRuntime._cutoff_retry_target_length
                let max_frames = match max_samples {
                    None => info.max_clip_frames,
                    Some(m) => (m / hop).min(info.max_clip_frames).max(1),
                };
                let expanded = ((target_frames as f64 * 1.22).round_ties_even() as usize).max(target_frames + 15);
                let retry = max_frames.min(expanded);
                if retry > target_frames {
                    target_frames = retry;
                    target_samples = retry * hop;
                    if let Some(m) = max_samples {
                        target_samples = target_samples.min(m);
                    }
                    retried = true;
                    continue;
                }
            }
            return Ok(V5Output { audio, kept_latent, target_frames, predicted_frames: predicted, retried, times: times.clone() });
        }
    }

    pub fn synthesize(&mut self, req: &V5Request) -> Result<V5Output> {
        let t = Instant::now();
        let mut times = V5Times::default();
        let mut out = self.synth_inner(req, &mut times)?;
        if req.watermark && !out.audio.is_empty() {
            // InferenceRuntime._finish: SilentCipher on the decoded, trimmed audio
            let tw = Instant::now();
            if self.watermarker.is_none() {
                self.watermarker = Some(crate::watermark::Watermarker::load(&self.shared_dir)?);
            }
            let sr = self.info.sample_rate as u32;
            out.audio = self.watermarker.as_mut().unwrap().encode(&self.gpu, &out.audio, sr, &mut self.scratch)?;
            out.times.watermark = tw.elapsed().as_secs_f64() * 1e3;
        }
        out.times.total = t.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }

    fn codec_encoder(&mut self) -> Result<&mut crate::reference::CodecEncoder> {
        if self.codec_encoder.is_none() {
            self.codec_encoder = Some(crate::reference::CodecEncoder::load(&self.shared_dir)?);
        }
        Ok(self.codec_encoder.as_mut().unwrap())
    }

    /// Seconds of reference audio the speaker encoder takes: the model's max_ref_seconds, at most 60
    /// (tts_cli: 60 s = 376 speaker tokens, leaving room for the rest of the context).
    pub fn max_ref_seconds(&self) -> f64 {
        self.info.max_ref_seconds.min(60.0)
    }

    /// Reference audio file -> latent (frames, 32): cut to max_ref_seconds, -16 dB, peak safety
    /// (reference.encode_reference_wavs with one file). Cached for the last file.
    pub fn encode_reference(&mut self, raw: &[u8]) -> Result<Vec<f32>> {
        let hash = raw.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3));
        if let Some((h, lat)) = &self.ref_cache {
            if *h == hash {
                return Ok(lat.clone());
            }
        }
        let (mut channels, rate) = crate::audio::decode_audio(raw)?;
        let max_samples = ((self.max_ref_seconds() * rate as f64) as usize).max(1);
        for c in channels.iter_mut() {
            c.truncate(max_samples);
        }
        let gpu = &self.gpu as *const Gpu;
        let scratch = &mut self.scratch as *mut Pool;
        // the encoder and the pools are distinct fields
        let lat = self.codec_encoder()?.encode(unsafe { &*gpu }, &channels, rate, Some(-16.0), true, unsafe { &mut *scratch })?;
        if lat.is_empty() {
            bail!("参照音声から latent が作れませんでした（短すぎます）");
        }
        self.ref_cache = Some((hash, lat.clone()));
        Ok(lat)
    }

    /// Audio -> latent (frames, 32) at -16 dB with peak safety, uncut (a voice design's latent).
    pub fn encode_audio(&mut self, channels: &[Vec<f32>], rate: u32) -> Result<Vec<f32>> {
        let gpu = &self.gpu as *const Gpu;
        let scratch = &mut self.scratch as *mut Pool;
        self.codec_encoder()?.encode(unsafe { &*gpu }, channels, rate, Some(-16.0), true, unsafe { &mut *scratch })
    }

    /// A previous line this run did not make -> latent of its last `tail_seconds` (context_latents.context_latent:
    /// mono, no normalisation).
    pub fn encode_context(&mut self, raw: &[u8], tail_seconds: f64) -> Result<Vec<f32>> {
        let (chs, rate) = crate::audio::decode_audio(raw)?;
        let n = chs[0].len();
        let mono: Vec<f32> = if chs.len() == 1 { chs[0].clone() } else {
            (0..n).map(|i| chs.iter().map(|c| c[i]).sum::<f32>() / chs.len() as f32).collect()
        };
        let tail = (tail_seconds * rate as f64) as usize;
        let part = vec![mono[mono.len().saturating_sub(tail)..].to_vec()];
        if part[0].is_empty() {
            bail!("previous line has no audio");
        }
        let gpu = &self.gpu as *const Gpu;
        let scratch = &mut self.scratch as *mut Pool;
        self.codec_encoder()?.encode(unsafe { &*gpu }, &part, rate, None, false, unsafe { &mut *scratch })
    }

    /// generation.generate_latents for one row: crop the history to the clip, encode it, sample.
    #[allow(clippy::too_many_arguments)]
    fn generate(&mut self, req: &V5Request, frames: usize, history: &[f32], speaker: Option<(u64, usize, u64, u64)>,
                text_kv: &Kv, untag_kv: Option<&Kv>, voice_kv: Option<&Kv>, style_kv: Option<&Kv>,
                times: &mut V5Times) -> Result<Latent> {
        let info = self.info.clone();
        let t = Instant::now();
        // generation._crop_histories: history and target together stay within the clip
        let hist_frames = history.len() / LATENT_DIM;
        let keep = hist_frames.min(info.max_clip_frames.saturating_sub(frames));
        let cropped = &history[(hist_frames - keep) * LATENT_DIM..];
        let target_start = keep;
        let prefix_kv = if keep > 0 {
            let model = self.prefix.as_ref().ok_or_else(|| anyhow!("このモデルの plan は続き生成に対応していません"))?;
            let (patched, patches) = patch_latent(cropped, info.prefix_patch);
            let pp = { let b = self.bufs.get(&self.gpu, "prefix_patched", patched.len() * 2)?; self.gpu.write(b, as_bytes(&patched))?; b.ptr(&self.gpu) };
            let mp = { let b = self.bufs.get(&self.gpu, "prefix_pmask", patches)?; self.gpu.write(b, &vec![1u8; patches])?; b.ptr(&self.gpu) };
            let w = (info.prefix_patch * LATENT_DIM) as i64;
            let outs = model.run(&self.gpu, &[("patched", vec![1, patches as i64, w], pp), ("patch_mask", vec![1, patches as i64], mp)],
                                 &mut self.bufs, "prefix.", &mut self.scratch)?;
            Some(self.keep_kv(&outs, patches)?)
        } else {
            None
        };
        times.kv += t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        let n = frames * LATENT_DIM;
        let noise = self.rng.randn_bf16(&self.gpu, n, req.seed)?;
        self.trace_host("noise", as_bytes(&noise));
        let x_bf = self.bufs.ptr(&self.gpu, "x_bf", n * 2)?;
        self.gpu.write_raw(x_bf, as_bytes(&noise))?;
        // a plan in FP16: its own copy of x, next to the state (f32 in the RF and MeanFlow samplers)
        let x16 = self.bufs.ptr(&self.gpu, "x_f16", n * 2)?;
        let x32 = self.bufs.ptr(&self.gpu, "x_f32", n * 4)?;
        if self.dit_f16 {
            let wide: Vec<f32> = noise.iter().map(|&b| bf(b)).collect();
            self.gpu.write_raw(x32, as_bytes(&wide))?;
            self.gpu.write_raw(x16, as_bytes(&wide.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect::<Vec<u16>>()))?;
        }
        let x_in = if self.dit_f16 { x16 } else { x_bf };
        let spk = speaker.map(|(_, n, k, v)| (k, v, n));
        let z = if let Some(heads) = info.pdd_steps {
            // pdd.sample_pdd: cosine grid in float64 -> float32, heads picked per step, FP32 accumulation
            let steps = req.steps.max(1);
            // torch.linspace(0, pi/2, steps + 1, float64): start + i*step for the first half, end - (n-1-i)*step after
            let (count, end) = (steps + 1, std::f64::consts::PI / 2.0);
            let step = end / steps as f64;
            let grid: Vec<f32> = (0..count).map(|i| {
                if i == 0 { 1.0 } else if i == steps { 0.0 } else {
                    let u = if i < count / 2 { step * i as f64 } else { end - step * (count - i - 1) as f64 };
                    u.cos() as f32
                }
            }).collect();
            let ts: Vec<u16> = grid[..steps].iter().map(|&v| to_bf(v)).collect();
            let mods = self.mod_rows(&ts)?;
            let pack = self.make_pack(&["cond"], text_kv, None, spk, voice_kv, style_kv, prefix_kv.as_ref(), frames, target_start)?;
            let rb = info.mod_bytes();
            for i in 0..steps {
                let v = self.run_pack(&pack, x_in, mods + (i * rb) as u64, frames, heads * LATENT_DIM, i)?;
                let head = if steps == heads { i } else { (heads - 1).min(i * heads / steps) };
                let dt = grid[i + 1] - grid[i];
                if self.dit_f16 {
                    self.gpu.pdd_euler_step_f16(x32, x_bf, x16, v, n, heads as i32, head as i32, dt, i == 0)?;
                } else {
                    self.gpu.pdd_euler_step(x32, x_bf, v, n, heads as i32, head as i32, dt, i == 0)?;
                }
                times.dit_calls += 1;
            }
            Latent::from_bf16(&from_bytes::<u16>(&self.gpu.read_raw(x_bf, n * 2)?))
        } else if info.meanflow {
            // meanflow.sample_euler_meanflow: schedule torch.linspace(1, 0, steps + 1) in float32, one conditional
            // evaluation per step with delta_t = t - next, x += v * (next - t) in the model dtype (bf16; FP32 when the
            // plan is in FP16)
            let steps = req.steps.max(1);
            let count = steps + 1;
            let step = (0.0f32 - 1.0) / steps as f32;
            let sched: Vec<f32> = (0..count).map(|i| {
                if i < count / 2 { 1.0 + step * i as f32 } else { 0.0 - step * (count - i - 1) as f32 }
            }).collect();
            let (te, t_bf) = self.dit.input_elem("t").unwrap_or((4, false));
            let (de, d_bf) = self.dit.input_elem("delta_t").unwrap_or((4, false));
            let enc = |v: f32, bf16: bool| -> Vec<u8> {
                if bf16 { to_bf(v).to_le_bytes().to_vec() } else { v.to_le_bytes().to_vec() }
            };
            let mut tbytes = Vec::new();
            let mut dbytes = Vec::new();
            for i in 0..steps {
                tbytes.extend(enc(sched[i], t_bf));
                dbytes.extend(enc(sched[i] - sched[i + 1], d_bf));
            }
            let tp = { let b = self.bufs.get(&self.gpu, "mf_t", tbytes.len())?; self.gpu.write(b, &tbytes)?; b.ptr(&self.gpu) };
            let dp = { let b = self.bufs.get(&self.gpu, "mf_delta", dbytes.len())?; self.gpu.write(b, &dbytes)?; b.ptr(&self.gpu) };
            let pack = self.make_pack(&["cond"], text_kv, None, spk, voice_kv, style_kv, prefix_kv.as_ref(), frames, target_start)?;
            let zs = self.bufs.ptr(&self.gpu, "z_scales", 8 * 4)?;
            for i in 0..steps {
                let v = self.run_pack_with(&pack, x_in, tp + (i * te) as u64, frames, LATENT_DIM, i, Some(dp + (i * de) as u64))?;
                let dt = sched[i + 1] - sched[i];
                if self.dit_f16 {
                    self.gpu.v5_cfg_euler_f32(x32, x16, v, n, &[], &[], zs, dt, false)?;
                } else {
                    self.gpu.v5_cfg_euler(x_bf, v, n, &[], &[], zs, bf(to_bf(dt)))?;
                }
                times.dit_calls += 1;
            }
            self.final_latent(x_bf, x32, n)?
        } else {
            self.sample_rf(req, frames, (x_bf, x16, x32), text_kv, untag_kv, spk, voice_kv, style_kv, prefix_kv.as_ref(), target_start, times)?
        };
        times.sample += t.elapsed().as_secs_f64() * 1e3;
        if self.trace.is_some() {
            self.trace_host("z", &z.bytes());
        }
        Ok(z)
    }

    /// The state of the RF and MeanFlow samplers after the last step.
    fn final_latent(&self, x_bf: u64, x32: u64, n: usize) -> Result<Latent> {
        Ok(if self.dit_f16 {
            Latent { values: from_bytes(&self.gpu.read_raw(x32, n * 4)?), bf16: false }
        } else {
            Latent::from_bf16(&from_bytes::<u16>(&self.gpu.read_raw(x_bf, n * 2)?))
        })
    }

    /// rf.sample_euler_rf_cfg (independent CFG, Euler, CFG-Zero*) for one row. `x`: the buffers holding the noise,
    /// (bf16 state, FP16 plan input, f32 state); the last two only for a plan in FP16.
    #[allow(clippy::too_many_arguments)]
    fn sample_rf(&mut self, req: &V5Request, frames: usize, x: (u64, u64, u64), text_kv: &Kv, untag_kv: Option<&Kv>,
                 spk: Option<(u64, u64, usize)>, voice_kv: Option<&Kv>, style_kv: Option<&Kv>, prefix_kv: Option<&Kv>,
                 target_start: usize, times: &mut V5Times) -> Result<Latent> {
        let (x_bf, x16, x32) = x;
        let g = &req.guidance;
        let steps = req.steps.max(1);
        let schedule = crate::pipeline::t_schedule(steps, req.sway.unwrap_or(0.0) as f32);
        let tlist: Vec<f64> = schedule[..steps].iter().map(|&v| v as f64).collect();
        // guided conditions in CONDITION_NAMES order (scale > 0 and present), then the tag branch
        let mut scales: Vec<(&str, f64)> = Vec::new();
        if g.text > 0.0 { scales.push(("text", g.text)); }
        if g.speaker > 0.0 && spk.is_some() { scales.push(("speaker", g.speaker)); }
        if g.voice > 0.0 && voice_kv.is_some() { scales.push(("voice", g.voice)); }
        if g.style > 0.0 && style_kv.is_some() { scales.push(("style", g.style)); }
        let text_scale = if g.text > 0.0 { g.text } else { 0.0 };
        let tag_coefs: Vec<f64> = tlist.iter().map(|&t| {
            (if g.tag_start() <= t && t <= g.max_t { g.tag } else { 0.0 })
                - (if g.min_t <= t && t <= g.max_t { text_scale } else { 0.0 })
        }).collect();
        if untag_kv.is_some() && tag_coefs.iter().any(|&c| c != 0.0) {
            scales.push(("tag", g.tag));
        }
        let min_t = |name: &str| match name { "voice" => g.min_t_voice, "style" => g.min_t_style, _ => g.min_t };
        let active: Vec<Vec<&str>> = tlist.iter().enumerate().map(|(i, &t)| {
            scales.iter().map(|s| s.0).filter(|&name| {
                if name == "tag" { tag_coefs[i] != 0.0 } else { min_t(name) <= t && t <= g.max_t }
            }).collect()
        }).collect();
        let skip = crate::engine::cfg_zero_skip_steps(&schedule, true, 1);
        let used: Vec<usize> = (skip..steps).collect();
        let ts: Vec<u16> = used.iter().map(|&i| to_bf(schedule[i])).collect();
        let mods = self.mod_rows(&ts)?;
        let rb = self.info.mod_bytes();
        let mut packs: Vec<(Vec<&str>, Pack)> = Vec::new();
        let n = frames * LATENT_DIM;
        let zs = self.bufs.ptr(&self.gpu, "z_scales", 8 * 4)?;
        for (j, &i) in used.iter().enumerate() {
            let names = &active[i];
            let pos = match packs.iter().position(|(k, _)| k == names) {
                Some(p) => p,
                None => {
                    let mut branches = vec!["cond"];
                    branches.extend(names.iter().copied());
                    let pack = self.make_pack(&branches, text_kv, untag_kv, spk, voice_kv, style_kv, prefix_kv, frames, target_start)?;
                    packs.push((names.clone(), pack));
                    packs.len() - 1
                }
            };
            let pack = &packs[pos].1;
            let v = self.run_pack(pack, if self.dit_f16 { x16 } else { x_bf }, mods + (j * rb) as u64, frames, LATENT_DIM, times.dit_calls)?;
            times.dit_calls += 1;
            let coefs: Vec<f32> = names.iter().map(|&nm| if nm == "tag" { tag_coefs[i] as f32 } else {
                scales.iter().find(|s| s.0 == nm).unwrap().1 as f32
            }).collect();
            let zero: Vec<bool> = names.iter().map(|&nm| nm != "tag").collect();
            let dt = schedule[i + 1] - schedule[i];
            let dt = if self.dit_f16 { dt } else { bf(to_bf(dt)) };
            if self.trace.is_some() {
                let mut rec: Vec<f32> = vec![dt];
                rec.extend(coefs.iter().zip(&zero).flat_map(|(&c, &z)| [c, if z { 1.0 } else { 0.0 }]));
                self.trace_host(&format!("cfg{}", times.dit_calls - 1), as_bytes(&rec));
            }
            if self.dit_f16 {
                self.gpu.v5_cfg_euler_f32(x32, x16, v, n, &coefs, &zero, zs, dt, true)?;
            } else {
                self.gpu.v5_cfg_euler(x_bf, v, n, &coefs, &zero, zs, dt)?;
            }
        }
        self.final_latent(x_bf, x32, n)
    }

    /// InferenceRuntime._decode + _decode_candidates for one row: decode (a continuation with one second of
    /// its history as left context), keep up to the flattening point, trim a continuation's leading silence.
    /// Returns (audio, kept latent, hit_cutoff).
    fn decode(&mut self, req: &V5Request, z: &Latent, frames: usize, target_samples: usize, history: &[f32])
              -> Result<(Vec<f32>, Vec<f32>, bool)> {
        let hop = self.info.hop;
        let sr = self.info.sample_rate;
        let hist_frames = history.len() / LATENT_DIM;
        let ctx = hist_frames.min(FRAMES_PER_SECOND);
        let mut lat: Vec<f32> = Vec::with_capacity((ctx + frames) * LATENT_DIM);
        lat.extend(history[(hist_frames - ctx) * LATENT_DIM..].iter().map(|&v| z.round(v)));
        lat.extend_from_slice(&z.values[..frames * LATENT_DIM]);
        let decoded = self.codec.decode(&self.gpu, &lat, ctx + frames, &mut self.scratch)?;
        let mut audio = decoded[ctx * hop..].to_vec();
        let flat = flattening_point(&z.values, frames, 20, 0.05, 0.1, |v| z.round(v));
        let flat_samples = flat * hop;
        let kept = if flat_samples > 0 { target_samples.min(flat_samples) } else { target_samples };
        let trimmed_early = kept < target_samples;
        audio.truncate(kept);
        let tail = silence_seconds(&audio, sr, -40.0, true);
        let hit_cutoff = !trimmed_early && tail < 0.06;
        let kept_frames = frames.min(kept.div_ceil(hop)).max(1);
        let mut kept_lat = z.values[..kept_frames * LATENT_DIM].to_vec();
        if let Some(gap) = req.gap_max.filter(|_| hist_frames > 0 && kept_frames > 1) {
            let head = silence_seconds(&audio, sr, -42.0, false);
            let keep = 0.06f64.max(gap - req.tail_seconds.max(0.0));
            let fps = sr as f64 / hop as f64;
            let cut = (((head - keep) * fps) as i64).clamp(0, kept_frames as i64 - 1) as usize;
            if cut > 0 {
                let cut_samples = (cut * hop).min(audio.len().saturating_sub(hop));
                audio.drain(..cut_samples);
                kept_lat.drain(..cut * LATENT_DIM);
            }
        }
        self.trace_host("audio", as_bytes(&audio));
        Ok((audio, kept_lat, hit_cutoff))
    }
}
