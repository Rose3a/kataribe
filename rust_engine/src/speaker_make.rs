//! Speakers without PyTorch: make a speaker file from audio, and the two speaker mixes.
//!
//! "From audio" is speaker_train.py's starting point (its `init: zeroshot`, i.e. a 0-step training):
//! each clip -> trim_silence (-40 dB of the peak, 50 ms pad) -> codec encoder (-16 LUFS per clip)
//! -> latents concatenated up to `max_seconds` -> speaker plan (speaker_encoder, speaker_norm, mean token)
//! -> 16 tokens: the mean token + adaptive_avg_pool1d of the rest to 15
//! -> `<name>.speaker.safetensors` (F32 "speaker_embedding", like the trainer), which SpeakerCassette
//!    and the Rust catalog load like any registered speaker.
//! The mixes mirror speaker_mix.compose_speaker_mix (per-token recipe, *.mix.json) and
//! tts_cli.mix_line_speakers (base speaker * strength + up to 3 additional speakers, *.line-mix.json).
use crate::pipeline::Pipeline;
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

pub const SPEAKER_DIM: usize = 768;
/// SpeakerCassette accepts 1..=64 tokens; the trainer and the token mix use 16
pub const DEFAULT_TOKENS: usize = 16;
pub const MAX_TOKENS: usize = 64;
/// speaker_train.INIT_REF_SECONDS
pub const DEFAULT_SECONDS: f64 = 60.0;
const FPS: f64 = 25.0;
const MIN_CLIP_SECONDS: f64 = 0.5;

pub struct MakeOptions {
    /// tokens to keep: 16 like the trainer; 0 = the whole state (1 + frames/4, at most 64)
    pub tokens: usize,
    /// audio to read (after the silence trim), seconds
    pub max_seconds: f64,
    pub trim: bool,
}

impl Default for MakeOptions {
    fn default() -> Self {
        MakeOptions { tokens: DEFAULT_TOKENS, max_seconds: DEFAULT_SECONDS, trim: true }
    }
}

pub struct Made {
    /// (tokens, 768) f32
    pub embedding: Vec<f32>,
    pub tokens: usize,
    pub clips_used: usize,
    pub clips_skipped: usize,
    /// audio seconds that went into the speaker encoder
    pub seconds: f64,
    pub encode_ms: f64,
    pub speaker_ms: f64,
}

/// speaker_train.trim_silence on a mono signal: 10 ms windows, keep from the first to the last window whose
/// peak reaches `thresh_db` below the clip's peak, plus `pad` seconds on both sides.
pub fn trim_silence(mono: &[f32], sr: u32, pad: f64, thresh_db: f64) -> (usize, usize) {
    let peak = mono.iter().fold(0f32, |m, v| m.max(v.abs()));
    let hop = ((sr as f64 * 0.01) as usize).max(1);
    let n = mono.len() / hop;
    if peak <= 0.0 || n == 0 {
        return (0, mono.len());
    }
    let thr = peak * 10f32.powf((thresh_db / 20.0) as f32);
    let loud: Vec<usize> = (0..n).filter(|&w| mono[w * hop..(w + 1) * hop].iter().fold(0f32, |m, v| m.max(v.abs())) >= thr).collect();
    if loud.is_empty() {
        return (0, mono.len());
    }
    let start = loud[0] * hop;
    let end = mono.len().min((loud[loud.len() - 1] + 1) * hop);
    let p = (sr as f64 * pad) as usize;
    (start.saturating_sub(p), mono.len().min(end + p))
}

/// torch.nn.functional.adaptive_avg_pool1d over the token axis: (n, D) -> (out, D);
/// bin i averages rows floor(i*n/out) .. ceil((i+1)*n/out).
pub fn adaptive_avg_pool(rows: &[f32], n: usize, out: usize, dim: usize) -> Vec<f32> {
    let mut y = vec![0f32; out * dim];
    for i in 0..out {
        let a = (i * n) / out;
        let b = ((i + 1) * n).div_ceil(out);
        let cnt = (b - a) as f32;
        for r in a..b {
            for d in 0..dim {
                y[i * dim + d] += rows[r * dim + d];
            }
        }
        for d in 0..dim {
            y[i * dim + d] /= cnt;
        }
    }
    y
}

/// The trainer's init: token 0 = the mean token, the rest pooled to `tokens - 1`.
pub fn pool_state(state: &[f32], tokens: usize) -> Vec<f32> {
    let n = state.len() / SPEAKER_DIM - 1;
    let mut out = state[..SPEAKER_DIM].to_vec();
    out.extend(adaptive_avg_pool(&state[SPEAKER_DIM..], n, tokens - 1, SPEAKER_DIM));
    out
}

/// A stable order for the clips of a folder that spreads over the whole folder (not just its first files).
pub fn spread_order(names: &[String]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..names.len()).collect();
    let h = |s: &str| s.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    idx.sort_by_key(|&i| (h(&names[i]), i));
    idx
}

/// Clips (encoded audio files in the given order) -> speaker embedding.
pub fn make_from_clips(p: &mut Pipeline, clips: &[(String, Vec<u8>)], opt: &MakeOptions) -> Result<Made> {
    if opt.tokens != 0 && !(2..=MAX_TOKENS).contains(&opt.tokens) {
        bail!("tokens must be 0 (all) or 2..={MAX_TOKENS}");
    }
    let patch = p.speaker_patch();
    let max_frames = (opt.max_seconds * FPS).ceil() as usize;
    let t = Instant::now();
    let mut latent: Vec<f32> = Vec::new();
    let (mut used, mut skipped) = (0, 0);
    for (name, raw) in clips {
        if latent.len() / crate::engine::LATENT_DIM >= max_frames {
            break;
        }
        let (channels, rate) = match crate::audio::decode_audio(raw) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[speaker] skipped {name}: {e}");
                skipped += 1;
                continue;
            }
        };
        let n = channels[0].len();
        let mono: Vec<f32> = if channels.len() == 1 {
            channels[0].clone()
        } else {
            (0..n).map(|i| channels.iter().map(|c| c[i]).sum::<f32>() / channels.len() as f32).collect()
        };
        let (a, b) = if opt.trim { trim_silence(&mono, rate, 0.05, -40.0) } else { (0, mono.len()) };
        if ((b - a) as f64) < MIN_CLIP_SECONDS * rate as f64 {
            skipped += 1;
            continue;
        }
        let lat = p.encode_audio(&[mono[a..b].to_vec()], rate).with_context(|| format!("encoding {name}"))?;
        latent.extend_from_slice(&lat);
        used += 1;
    }
    let frames = latent.len() / crate::engine::LATENT_DIM;
    if frames < patch * 2 {
        bail!("音声が短すぎます（無音を除いて {:.2} 秒）", frames as f64 / FPS);
    }
    let encode_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    // like the trainer: every clip read so far (the last one may run past max_seconds); the plan caps at 512 tokens
    let limit = if opt.tokens == 0 { (MAX_TOKENS - 1) * patch } else { usize::MAX };
    let state = p.speaker_state(&latent, limit)?;
    let speaker_ms = t.elapsed().as_secs_f64() * 1e3;
    let n = state.len() / SPEAKER_DIM;
    let embedding = if opt.tokens == 0 { state } else { pool_state(&state, opt.tokens) };
    let tokens = embedding.len() / SPEAKER_DIM;
    Ok(Made { embedding, tokens, clips_used: used, clips_skipped: skipped,
              seconds: ((n - 1) * patch) as f64 / FPS, encode_ms, speaker_ms })
}

/// Write `speaker_embedding` (tokens, 768) with metadata; F32 like the trainer, or BF16 (the line mix keeps the
/// synthesis values bit for bit). Written to a temporary name first, then renamed.
pub fn save_speaker(path: &Path, embedding: &[f32], bf16: bool, meta: HashMap<String, String>) -> Result<()> {
    if !path.file_name().map(|n| n.to_string_lossy().ends_with(".speaker.safetensors")).unwrap_or(false) {
        bail!("speaker files end with .speaker.safetensors: {}", path.display());
    }
    let tokens = embedding.len() / SPEAKER_DIM;
    if tokens == 0 || embedding.len() % SPEAKER_DIM != 0 || !embedding.iter().all(|v| v.is_finite()) {
        bail!("the embedding must be finite (n, {SPEAKER_DIM})");
    }
    let bytes: Vec<u8> = if bf16 {
        embedding.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect()
    } else {
        embedding.iter().flat_map(|v| v.to_le_bytes()).collect()
    };
    let dtype = if bf16 { safetensors::Dtype::BF16 } else { safetensors::Dtype::F32 };
    let view = safetensors::tensor::TensorView::new(dtype, vec![tokens, SPEAKER_DIM], &bytes)?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("tmp");
    safetensors::serialize_to_file([("speaker_embedding", view)], Some(meta), &tmp)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// speaker_mix.compose_speaker_mix: 16 tokens, each a list of (speaker, strength). Within a token the speakers
/// are averaged by strength and scaled by the largest strength; a token without speakers stays zero.
pub fn compose_mix(tokens: &[Vec<(String, f64)>], get: &mut dyn FnMut(&str) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
    if tokens.len() != DEFAULT_TOKENS {
        bail!("tokens must contain exactly 16 entries");
    }
    let mut out = vec![0f32; DEFAULT_TOKENS * SPEAKER_DIM];
    let mut cache: HashMap<String, Vec<f32>> = HashMap::new();
    for (ti, entries) in tokens.iter().enumerate() {
        if entries.len() > 32 {
            bail!("token {} must contain a speaker list (max 32)", ti + 1);
        }
        let (mut total, mut gain) = (0f64, 0f64); // python floats
        let mut weighted = vec![0f32; SPEAKER_DIM];
        let mut seen = std::collections::HashSet::new();
        for (name, strength) in entries {
            if !seen.insert(name.clone()) {
                bail!("token {} has an invalid or duplicate speaker", ti + 1);
            }
            if !strength.is_finite() || !(0.0..=1.0).contains(strength) {
                bail!("strength must be a number between 0 and 1");
            }
            if *strength == 0.0 {
                continue;
            }
            if !cache.contains_key(name) {
                // cassette.get(name).float(): the file's values rounded to bf16
                let src: Vec<f32> = get(name)?.iter().map(|&v| crate::engine::bf(crate::engine::to_bf(v))).collect();
                if src.len() != DEFAULT_TOKENS * SPEAKER_DIM || !src.iter().all(|v| v.is_finite()) {
                    bail!("speaker {name} must have a finite 16x768 embedding");
                }
                cache.insert(name.clone(), src);
            }
            let src = &cache[name];
            let s = *strength as f32; // torch: tensor(f32) * python float
            for d in 0..SPEAKER_DIM {
                weighted[d] += src[ti * SPEAKER_DIM + d] * s;
            }
            total += *strength;
            gain = gain.max(*strength);
        }
        if total > 0.0 {
            let k = (gain / total) as f32;
            for d in 0..SPEAKER_DIM {
                out[ti * SPEAKER_DIM + d] = weighted[d] * k;
            }
        }
    }
    Ok(out)
}

/// tts_cli.mix_line_speakers / _add_speakers on bf16 values: base * strength (bf16), then each additional
/// speaker * strength added in f32 over the zero-padded longer row count, rounded to bf16 after each one.
/// Returns f32 values that are exactly bf16. None when every strength is 0.
pub fn line_mix(base: Option<(Vec<f32>, f64)>, additions: &[(Vec<f32>, f64)]) -> Option<Vec<f32>> {
    let rb = |v: f32| crate::engine::bf(crate::engine::to_bf(v));
    let mut tensor: Option<Vec<f32>> = None;
    if let Some((emb, s)) = base {
        if s > 0.0 {
            tensor = Some(emb.iter().map(|&v| rb(rb(v) * s as f32)).collect());
        }
    }
    for (second, s) in additions {
        if *s == 0.0 {
            continue;
        }
        tensor = Some(match tensor {
            None => second.iter().map(|&v| rb(rb(v) * *s as f32)).collect(),
            Some(primary) => {
                let rows = primary.len().max(second.len());
                (0..rows).map(|i| {
                    let a = primary.get(i).copied().unwrap_or(0.0);
                    let b = second.get(i).map(|&v| rb(v)).unwrap_or(0.0) * *s as f32;
                    rb(a + b)
                }).collect()
            }
        });
    }
    tensor
}
