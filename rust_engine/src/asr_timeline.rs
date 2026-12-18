//! The lip-sync / per-character timeline (POST /irodori/timeline), as irodori-tts/wrapper/asr_timeline.py does it:
//! Haas-ja-v1.5 (ONNX int8, third-intelligence/Haas-ja-v1.5-ONNX) on the ONNX Runtime CPU provider, with the
//! log-mel front end, the greedy TDT decoding (KDA prediction network and joint from decoder.bin) and the
//! detokenizer of the Haas-ASR on-device runtime (ondevice/common/runtime.py and decoder.py, vendored on the
//! Python side as wrapper/vendor/haas_onnx), then the same placing of the line's characters:
//!
//! * the times move TIME_SHIFT seconds earlier (Haas emits a label about 0.55 s after its sound);
//! * TAIL_PAD seconds of silence follow the audio, so the last labels are not squeezed into its end;
//! * characters the ASR did not hear go on the voiced parts (by loudness); a line where under half of them
//!   were heard (a gasp, a sob) skips the ASR and puts each pause-separated group on a stretch of voice.
//!
//! Environment as on the Python side: IRODORI_ASR_DIR, IRODORI_ASR_REPO, IRODORI_ASR_REVISION,
//! IRODORI_ASR_TIME_SHIFT, IRODORI_ASR_HEAD_PAD, IRODORI_ASR_TAIL_PAD.
use crate::backend;
use anyhow::{Context, Result, anyhow, bail};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use realfft::RealFftPlanner;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub const SAMPLE_RATE: usize = 16000;
pub const FRAME_SECONDS: f64 = 0.08;
pub const MODEL_NAME: &str = "Haas-ja-v1.5-int8";
const DEFAULT_REPO: &str = "third-intelligence/Haas-ja-v1.5-ONNX";
const DEFAULT_REVISION: &str = "c456bae7792f550169e40c6141ce311f112795c7";
/// the files of the model folder the timeline uses, with their sizes at DEFAULT_REVISION
pub const ASR_FILES: [(&str, u64); 8] = [
    ("Haas-ja-v1.5-int8/config.json", 829),
    ("Haas-ja-v1.5-int8/decoder.bin", 25_019_004),
    ("Haas-ja-v1.5-int8/encoder.onnx", 1_046_376),
    ("Haas-ja-v1.5-int8/encoder_weights.bin", 655_100_928),
    ("Haas-ja-v1.5-int8/mel_filterbank.f32", 131_584),
    ("Haas-ja-v1.5-int8/mel_window.f32", 1_600),
    ("Haas-ja-v1.5-int8/tokenizer.json", 405_686),
    ("Haas-ja-v1.5-int8/vocab.json", 23_661),
];
/// longer audio is cut at quiet points (one Haas pass takes up to 30 s)
const CHUNK_SECONDS: f64 = 30.0;
const SEARCH_SECONDS: f64 = 2.0;
const QUIET_WINDOW_SECONDS: f64 = 0.1;
/// a line with fewer heard characters than this share skips the ASR (see the module doc)
const MIN_MATCHED_RATIO: f64 = 0.5;
/// asr_timeline.py _PUNCTUATION: characters without a time of their own
const PUNCTUATION: &str = " 　、。，．！？!?,.・:;；「」『』（）()[]{}〈〉《》…‥~〜ー-―—’‘“”\"'+=*/\\|@#$%^&_`";
/// asr_timeline.py _PAUSE_MARKS: the marks that end a stretch of voice (a long-vowel mark does not)
const PAUSE_MARKS: &str = " 　、。，．！？!?,.…‥";

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(default)
}

pub fn time_shift() -> f64 {
    env_f64("IRODORI_ASR_TIME_SHIFT", 0.56)
}

fn head_pad() -> f64 {
    env_f64("IRODORI_ASR_HEAD_PAD", 0.0).max(0.0)
}

fn tail_pad() -> f64 {
    env_f64("IRODORI_ASR_TAIL_PAD", 1.0).max(0.0)
}

pub fn repo() -> String {
    std::env::var("IRODORI_ASR_REPO").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| DEFAULT_REPO.into())
}

pub fn revision() -> String {
    std::env::var("IRODORI_ASR_REVISION").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| DEFAULT_REVISION.into())
}

/// models\asr of the kataribe folder (shared with the Python engine), or IRODORI_ASR_DIR
pub fn model_folder(box_dir: &Path) -> PathBuf {
    std::env::var_os("IRODORI_ASR_DIR").map(PathBuf::from).unwrap_or_else(|| box_dir.join("models").join("asr"))
}

/// every file there with the expected size
pub fn model_ready(folder: &Path) -> bool {
    ASR_FILES.iter().all(|(name, size)| std::fs::metadata(folder.join(name)).map(|m| m.is_file() && m.len() == *size).unwrap_or(false))
}

// ------------------------------------------------------------------------------------------ download
#[derive(Default)]
struct FetchStatus {
    running: bool,
    error: Option<String>,
}

/// Fetches the model files in a thread of its own, as ensure_asr_model: a request waits a while for it,
/// and the download goes on when it stops waiting.
#[derive(Default)]
pub struct Fetcher {
    status: Arc<(Mutex<FetchStatus>, Condvar)>,
}

pub struct FetchState {
    pub ready: bool,
    pub pending: bool,
    pub error: Option<String>,
}

impl Fetcher {
    pub fn ensure(&self, folder: &Path, wait: Duration, log: Arc<dyn Fn(String) + Send + Sync>) -> FetchState {
        if model_ready(folder) {
            return FetchState { ready: true, pending: false, error: None };
        }
        let (lock, cond) = &*self.status;
        let mut status = lock.lock().unwrap();
        if !status.running {
            status.running = true;
            status.error = None;
            let shared = self.status.clone();
            let folder = folder.to_path_buf();
            std::thread::Builder::new().name("asr-model-fetch".into()).spawn(move || {
                let result = fetch(&folder, &*log);
                if let Err(e) = &result {
                    log(format!("ASR model download failed: {e:#}"));
                }
                let (lock, cond) = &*shared;
                let mut status = lock.lock().unwrap();
                status.running = false;
                status.error = result.err().map(|e| format!("{e:#}"));
                cond.notify_all();
            }).expect("spawn the ASR model download");
        }
        let (status, _) = cond.wait_timeout_while(status, wait, |s| s.running).unwrap();
        FetchState { ready: model_ready(folder), pending: status.running, error: status.error.clone() }
    }
}

fn fetch(folder: &Path, log: &dyn Fn(String)) -> Result<()> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(ureq::tls::TlsConfig::builder().provider(ureq::tls::TlsProvider::NativeTls).build())
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .user_agent("kataribe-rs asr-timeline")
        .build()
        .into();
    let (repo, rev) = (repo(), revision());
    for (name, size) in ASR_FILES {
        let target = folder.join(name);
        if std::fs::metadata(&target).map(|m| m.len() == size).unwrap_or(false) {
            continue;
        }
        if let Some(dir) = target.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        log(format!("ASR model download: {name} ({size} bytes) from {repo}@{}", &rev[..rev.len().min(12)]));
        let url = format!("https://huggingface.co/{repo}/resolve/{rev}/{name}");
        let resp = agent.get(&url).call().map_err(|e| anyhow!("{name} のダウンロードに失敗しました（{e}）"))?;
        let mut reader = resp.into_body().into_reader();
        let part = target.with_extension(format!("{}.part", target.extension().and_then(|e| e.to_str()).unwrap_or("")));
        {
            let mut out = std::io::BufWriter::new(std::fs::File::create(&part).with_context(|| format!("create {}", part.display()))?);
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = reader.read(&mut buf).with_context(|| format!("{name} の受信が途切れました"))?;
                if n == 0 {
                    break;
                }
                out.write_all(&buf[..n])?;
            }
            out.flush()?;
        }
        let actual = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if actual != size {
            let _ = std::fs::remove_file(&part);
            bail!("{name} のサイズが想定と違います（{actual} != {size}）。取得をやり直してください");
        }
        std::fs::rename(&part, &target).with_context(|| format!("move {} into place", target.display()))?;
    }
    log("ASR model download finished".into());
    Ok(())
}

// ------------------------------------------------------------------------------------------ WAV
/// asr_timeline.py decode_wav: a RIFF/WAVE payload as 16 kHz mono float32 (float or PCM, any channels)
pub fn decode_wav(payload: &[u8]) -> Result<Vec<f32>> {
    if payload.len() < 12 || &payload[..4] != b"RIFF" || &payload[8..12] != b"WAVE" {
        bail!("not a RIFF/WAVE payload");
    }
    let u16_at = |o: usize| u16::from_le_bytes([payload[o], payload[o + 1]]) as u32;
    let u32_at = |o: usize| u32::from_le_bytes([payload[o], payload[o + 1], payload[o + 2], payload[o + 3]]);
    let mut offset = 12usize;
    let mut fmt: Option<(u32, u32, u32, u32)> = None;
    let mut data: Option<&[u8]> = None;
    while offset + 8 <= payload.len() {
        let id = &payload[offset..offset + 4];
        let size = u32_at(offset + 4) as usize;
        let body = &payload[(offset + 8).min(payload.len())..(offset + 8).saturating_add(size).min(payload.len())];
        if id == b"fmt " && body.len() >= 16 {
            let o = offset + 8;
            fmt = Some((u16_at(o), u16_at(o + 2), u32_at(o + 4), u16_at(o + 14)));
        } else if id == b"data" {
            data = Some(body);
        }
        offset = offset.saturating_add(8 + size + size % 2);
    }
    let (Some((format, channels, rate, bits)), Some(data)) = (fmt, data) else { bail!("WAV is missing fmt/data chunk") };
    let channels = channels.max(1) as usize;
    let mut samples: Vec<f32> = if format == 3 || (format == 0xFFFE && bits == 32) {
        data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    } else if bits == 16 {
        data.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect()
    } else if bits == 32 {
        data.chunks_exact(4).map(|b| (i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 / 2147483648.0) as f32).collect()
    } else if bits == 8 {
        data.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect()
    } else {
        bail!("unsupported WAV format: {format} / {bits} bit");
    };
    if channels > 1 {
        samples = samples.chunks_exact(channels).map(|c| c.iter().sum::<f32>() / channels as f32).collect();
    }
    Ok(if rate as usize != SAMPLE_RATE { resample_poly(&samples, rate as usize, SAMPLE_RATE) } else { samples })
}

/// I0, the modified Bessel function of the first kind of order 0 (its power series; the arguments here are small)
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    let q = x * x / 4.0;
    for k in 1..200 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// numpy's pairwise summation of a contiguous float64 array (np.sum), so the filter is scaled as scipy scales it
fn numpy_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        numpy_sum(&a[..n2]) + numpy_sum(&a[n2..])
    }
}

/// scipy.signal.resample_poly(x, up, down) for float32 audio, as scipy computes it: the Kaiser (beta 5) low-pass
/// from firwin in float64, rounded to float32 (scipy matches the filter to the input's dtype), and upfirdn's
/// float32 polyphase sums in its order, with zero padding. The Python engine resamples with scipy, so both
/// engines hand the ASR the same samples.
pub fn resample_poly(x: &[f32], source: usize, target: usize) -> Vec<f32> {
    fn gcd(a: usize, b: usize) -> usize { if b == 0 { a } else { gcd(b, a % b) } }
    let g = gcd(source, target).max(1);
    let (up, down) = (target / g, source / g);
    if up == down || x.is_empty() {
        return x.to_vec();
    }
    let n_in = x.len();
    let n_out = (n_in * up) / down + usize::from((n_in * up) % down != 0);
    let max_rate = up.max(down);
    let half_len = 10 * max_rate;
    let numtaps = 2 * half_len + 1;
    // firwin(numtaps, 1 / max_rate, window=("kaiser", 5.0)), in numpy's order of operations
    let cutoff = 1.0 / max_rate as f64;
    let alpha = 0.5 * (numtaps - 1) as f64;
    let i0_beta = bessel_i0(5.0);
    let mut h64: Vec<f64> = (0..numtaps).map(|n| {
        let m = n as f64 - alpha;
        let xm = cutoff * m;
        let y = std::f64::consts::PI * if xm == 0.0 { 1.0e-20 } else { xm };
        let r = (n as f64 - alpha) / alpha;
        let win = bessel_i0(5.0 * (1.0 - r * r).sqrt()) / i0_beta;
        cutoff * (y.sin() / y) * win
    }).collect();
    let sum = numpy_sum(&h64);
    for v in h64.iter_mut() {
        *v /= sum;
    }
    let mut h: Vec<f32> = h64.iter().map(|&v| (v as f32) * up as f32).collect();
    let n_pre_pad = down - half_len % down;
    let n_pre_remove = (half_len + n_pre_pad) / down;
    let output_len = |len_h: usize| ((n_in - 1) * up + len_h - 1) / down + 1;
    let mut n_post_pad = 0;
    while output_len(numtaps + n_pre_pad + n_post_pad) < n_out + n_pre_remove {
        n_post_pad += 1;
    }
    let mut padded = vec![0f32; n_pre_pad];
    padded.append(&mut h);
    padded.extend(std::iter::repeat_n(0f32, n_post_pad));
    let y = upfirdn(&padded, x, up, down);
    y[n_pre_remove..(n_pre_remove + n_out).min(y.len())].to_vec()
}

/// scipy.signal.upfirdn (mode constant, cval 0) for float32: _pad_h's transposed, flipped phases and
/// _upfirdn_apply's loop, summing out[y] = out[y] + x * h in the same order
fn upfirdn(h: &[f32], x: &[f32], up: usize, down: usize) -> Vec<f32> {
    let len_h = h.len();
    let len_x = x.len();
    let h_padlen = len_h + (up - len_h % up) % up;
    let per_phase = h_padlen / up;
    // h_full.reshape(-1, up).T[:, ::-1].ravel()
    let mut flip = vec![0f32; h_padlen];
    for t in 0..up {
        for j in 0..per_phase {
            let src = (per_phase - 1 - j) * up + t;
            flip[t * per_phase + j] = if src < len_h { h[src] } else { 0.0 };
        }
    }
    let len_out = ((len_x - 1) * up + len_h - 1) / down + 1;
    let mut out = vec![0f32; len_out];
    let padded_len = len_x + per_phase - 1;
    let (mut x_idx, mut y_idx, mut t) = (0usize, 0usize, 0usize);
    while x_idx < padded_len {
        let mut h_idx = t * per_phase;
        let first = x_idx as isize - per_phase as isize + 1;
        let lo = if first < 0 { h_idx += (-first) as usize; 0 } else { first as usize };
        for xc in lo..=x_idx {
            // past the end the signal is the constant 0: out + 0 * h leaves out as it is
            if xc < len_x {
                out[y_idx] = out[y_idx] + x[xc] * flip[h_idx];
            }
            h_idx += 1;
        }
        y_idx += 1;
        if y_idx >= len_out {
            break;
        }
        t += down;
        x_idx += t / up;
        t %= up;
    }
    out
}

// ------------------------------------------------------------------------------------------ numeric helpers
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// out = w @ x for a row-major [rows, x.len()] matrix
fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    for (r, o) in out.iter_mut().enumerate() {
        *o = dot(&w[r * cols..(r + 1) * cols], x);
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.min(20.0).exp().ln_1p() }
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let mean = (x.iter().map(|&v| v as f64).sum::<f64>() / x.len() as f64) as f32;
    let diff: Vec<f32> = x.iter().map(|&v| v - mean).collect();
    let rstd = (1.0 / (dot(&diff, &diff) as f64 / x.len() as f64 + eps as f64).sqrt()) as f32;
    diff.iter().zip(w).zip(b).map(|((&d, &w), &b)| d * rstd * w + b).collect()
}

// ------------------------------------------------------------------------------------------ mel front end
struct MelFrontend {
    n_fft: usize,
    hop: usize,
    preemph: f32,
    log_guard: f32,
    std_eps: f64,
    n_mels: usize,
    /// the model's window, centred in n_fft
    window: Vec<f32>,
    /// [n_mels, n_fft / 2 + 1]
    bank: Vec<f32>,
    fft: Arc<dyn realfft::RealToComplex<f64>>,
}

impl MelFrontend {
    fn load(dir: &Path, cfg: &Value) -> Result<Self> {
        let m = &cfg["mel"];
        let num = |k: &str| m[k].as_f64().ok_or_else(|| anyhow!("config.json: mel.{k} missing"));
        let (n_fft, hop, n_mels) = (num("n_fft")? as usize, num("hop")? as usize, num("n_mels")? as usize);
        let floats = |name: &str| -> Result<Vec<f32>> {
            let raw = std::fs::read(dir.join(name)).with_context(|| format!("read {name}"))?;
            Ok(raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
        };
        let model_window = floats("mel_window.f32")?;
        let bank = floats("mel_filterbank.f32")?;
        if model_window.len() > n_fft || bank.len() != n_mels * (n_fft / 2 + 1) {
            bail!("mel_window.f32 / mel_filterbank.f32 do not fit config.json");
        }
        let mut window = vec![0f32; n_fft];
        let left = (n_fft - model_window.len()) / 2;
        window[left..left + model_window.len()].copy_from_slice(&model_window);
        Ok(MelFrontend {
            n_fft, hop, n_mels, window, bank,
            preemph: num("preemph")? as f32,
            log_guard: num("log_guard")? as f32,
            std_eps: num("std_eps")?,
            fft: RealFftPlanner::<f64>::new().plan_fft_forward(n_fft),
        })
    }

    /// mono audio -> normalised log-mel [n_mels, frames] (row-major) and frames. The FFT, power, filterbank and
    /// log are computed in float64 and rounded to float32 after the log, as asr_timeline.py log_mel does, so both
    /// engines get the same features (float32 FFTs and products round differently per implementation).
    fn compute(&self, x: &[f32]) -> (Vec<f32>, usize) {
        let frames = x.len() / self.hop;
        if frames == 0 {
            return (Vec::new(), 0);
        }
        let half = self.n_fft / 2;
        let mut sig = vec![0f32; x.len() + 2 * half];
        sig[half] = x[0];
        for i in 1..x.len() {
            sig[half + i] = x[i] - self.preemph * x[i - 1];
        }
        let n_bins = self.n_fft / 2 + 1;
        let mut mel = vec![0f32; self.n_mels * frames];
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = vec![0f64; n_bins];
        let bank: Vec<f64> = self.bank.iter().map(|&v| v as f64).collect();
        let guard = self.log_guard as f64;
        for t in 0..frames {
            let frame = &sig[t * self.hop..t * self.hop + self.n_fft];
            for ((d, &s), &w) in input.iter_mut().zip(frame).zip(&self.window) {
                *d = (s * w) as f64;
            }
            self.fft.process_with_scratch(&mut input, &mut spectrum, &mut scratch).expect("rfft");
            for (p, c) in power.iter_mut().zip(&spectrum) {
                *p = c.re * c.re + c.im * c.im;
            }
            for m in 0..self.n_mels {
                let row = &bank[m * n_bins..(m + 1) * n_bins];
                let e: f64 = row.iter().zip(&power).map(|(a, b)| a * b).sum();
                mel[m * frames + t] = (e + guard).ln() as f32;
            }
        }
        // per-feature normalisation in float64, as NeMo computes it
        for row in mel.chunks_exact_mut(frames) {
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / frames as f64;
            let std = if frames > 1 {
                (row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / (frames - 1) as f64).sqrt()
            } else {
                0.0
            };
            for v in row.iter_mut() {
                *v = ((*v as f64 - mean) / (std + self.std_eps)) as f32;
            }
        }
        (mel, frames)
    }
}

// ------------------------------------------------------------------------------------------ decoder.bin
struct KdaLayer {
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    in_proj: Vec<f32>,
    q_conv: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    f1: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    g1: Vec<f32>,
    g1_bias: Vec<f32>,
    o_norm: Vec<f32>,
    o_proj: Vec<f32>,
}

/// decoder.py NativeDecoderWeights: the prediction network (KDA layers) and the joint as float32
struct DecoderWeights {
    hidden: usize,
    heads: usize,
    head_dim: usize,
    head_v_dim: usize,
    conv: usize,
    joint_hidden: usize,
    vocab_size: usize,
    n_durations: usize,
    norm_eps: f32,
    qk_eps: f32,
    embed: Vec<f32>,
    mode0: Vec<f32>,
    layers: Vec<KdaLayer>,
    final_norm: Option<(Vec<f32>, Vec<f32>)>,
    joint_pred_w: Vec<f32>,
    joint_pred_b: Vec<f32>,
    joint_out_w: Vec<f32>,
    joint_out_b: Vec<f32>,
}

impl DecoderWeights {
    fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        if raw.len() < 60 || &raw[..4] != b"HKDA" {
            bail!("decoder.bin: unsupported header");
        }
        let u = |i: usize| u32::from_le_bytes([raw[4 + 4 * i], raw[5 + 4 * i], raw[6 + 4 * i], raw[7 + 4 * i]]) as usize;
        let f = |o: usize| f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        let (version, layers, d, h, k, v, w, has_final, j, vocab, n_dur, n_modes) =
            (u(0), u(1), u(2), u(3), u(4), u(5), u(6), u(7), u(8), u(9), u(10), u(11));
        if version != 1 {
            bail!("decoder.bin: unsupported version {version}");
        }
        let (norm_eps, qk_eps) = (f(52), f(56));
        let data: Vec<f32> = raw[60..].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let mut pos = 0usize;
        let mut take = |n: usize| -> Result<Vec<f32>> {
            let s = data.get(pos..pos + n).ok_or_else(|| anyhow!("decoder.bin is truncated"))?.to_vec();
            pos += n;
            Ok(s)
        };
        let (hk, hv) = (h * k, h * v);
        let in_rows = 2 * hk + hv + 2 * v + h;
        let embed = take((vocab + 1) * d)?;
        let modes = take(n_modes * d)?;
        let mut ls = Vec::with_capacity(layers);
        for _ in 0..layers {
            ls.push(KdaLayer {
                norm_w: take(d)?, norm_b: take(d)?, in_proj: take(in_rows * d)?,
                q_conv: take(hk * w)?, k_conv: take(hk * w)?, v_conv: take(hv * w)?,
                f1: take(hk * v)?, a_log: take(h)?, dt_bias: take(hk)?,
                g1: take(hv * v)?, g1_bias: take(hv)?, o_norm: take(v)?, o_proj: take(d * hv)?,
            });
        }
        let final_norm = if has_final != 0 { Some((take(d)?, take(d)?)) } else { None };
        let n_out = vocab + 1 + n_dur;
        Ok(DecoderWeights {
            hidden: d, heads: h, head_dim: k, head_v_dim: v, conv: w, joint_hidden: j, vocab_size: vocab,
            n_durations: n_dur, norm_eps, qk_eps, embed, mode0: modes[..d].to_vec(), layers: ls, final_norm,
            joint_pred_w: take(j * d)?, joint_pred_b: take(j)?, joint_out_w: take(n_out * j)?, joint_out_b: take(n_out)?,
        })
    }
}

/// decoder.py NativeDecoderSession: one stream's greedy TDT decoding (default mode, no boosting)
struct DecoderSession<'a> {
    w: &'a DecoderWeights,
    conv_q: Vec<Vec<f32>>,
    conv_k: Vec<Vec<f32>>,
    conv_v: Vec<Vec<f32>>,
    memory: Vec<Vec<f32>>,
    pred_proj: Vec<f32>,
}

/// shift the [rows, width] cache left by one, put x in its last column, and silu(sum(cache * w, axis=1))
fn short_conv(x: &[f32], cache: &mut [f32], w: &[f32], width: usize) -> Vec<f32> {
    x.iter().enumerate().map(|(r, &xr)| {
        let row = &mut cache[r * width..(r + 1) * width];
        row.copy_within(1.., 0);
        row[width - 1] = xr;
        let mut s = 0f32;
        for (c, wc) in row.iter().zip(&w[r * width..(r + 1) * width]) {
            s += c * wc;
        }
        s * sigmoid(s)
    }).collect()
}

impl<'a> DecoderSession<'a> {
    fn new(w: &'a DecoderWeights) -> Self {
        let (hk, hv) = (w.heads * w.head_dim, w.heads * w.head_v_dim);
        let n = w.layers.len();
        let mut s = DecoderSession {
            w,
            conv_q: vec![vec![0f32; hk * w.conv]; n],
            conv_k: vec![vec![0f32; hk * w.conv]; n],
            conv_v: vec![vec![0f32; hv * w.conv]; n],
            memory: vec![vec![0f32; w.heads * w.head_dim * w.head_v_dim]; n],
            pred_proj: vec![0f32; w.joint_hidden],
        };
        s.advance(w.vocab_size);
        s
    }

    fn kda_step(&mut self, idx: usize, x: &[f32]) -> Vec<f32> {
        let w = self.w;
        let l = &w.layers[idx];
        let (h, k, v) = (w.heads, w.head_dim, w.head_v_dim);
        let (hk, hv) = (h * k, h * v);
        let mut proj = vec![0f32; 2 * hk + hv + 2 * v + h];
        matvec(&l.in_proj, x, &mut proj);
        let mut q = short_conv(&proj[..hk], &mut self.conv_q[idx], &l.q_conv, w.conv);
        let mut kk = short_conv(&proj[hk..2 * hk], &mut self.conv_k[idx], &l.k_conv, w.conv);
        let vv = short_conv(&proj[2 * hk..2 * hk + hv], &mut self.conv_v[idx], &l.v_conv, w.conv);
        let f0 = &proj[2 * hk + hv..2 * hk + hv + v];
        let g0 = &proj[2 * hk + hv + v..2 * hk + hv + 2 * v];
        let beta: Vec<f32> = proj[2 * hk + hv + 2 * v..].iter().map(|&b| sigmoid(b)).collect();
        let mut g = vec![0f32; hk];
        matvec(&l.f1, f0, &mut g);
        for (gi, b) in g.iter_mut().zip(&l.dt_bias) {
            *gi += b;
        }
        let mut gate = vec![0f32; hv];
        matvec(&l.g1, g0, &mut gate);
        for (gi, b) in gate.iter_mut().zip(&l.g1_bias) {
            *gi = sigmoid(*gi + b);
        }
        let scale = (1.0 / (k as f64).sqrt()) as f32;
        let s = &mut self.memory[idx];
        let mut o = vec![0f32; hv];
        for hh in 0..h {
            let qh = &mut q[hh * k..(hh + 1) * k];
            let qn = scale / (qh.iter().map(|x| x * x).sum::<f32>() + w.qk_eps).sqrt();
            qh.iter_mut().for_each(|x| *x *= qn);
            let kh = &mut kk[hh * k..(hh + 1) * k];
            let kn = (kh.iter().map(|x| x * x).sum::<f32>() + w.qk_eps).sqrt();
            kh.iter_mut().for_each(|x| *x /= kn);
            let a = l.a_log[hh].exp();
            let sh = &mut s[hh * k * v..(hh + 1) * k * v];
            for i in 0..k {
                let decay = (-a * softplus(g[hh * k + i])).exp();
                sh[i * v..(i + 1) * v].iter_mut().for_each(|x| *x *= decay);
            }
            let mut delta = vec![0f32; v];
            for j in 0..v {
                let mut ks = 0f32;
                for i in 0..k {
                    ks += kh[i] * sh[i * v + j];
                }
                delta[j] = (vv[hh * v + j] - ks) * beta[hh];
            }
            for i in 0..k {
                let ki = kh[i];
                for j in 0..v {
                    sh[i * v + j] += ki * delta[j];
                }
            }
            let oh = &mut o[hh * v..(hh + 1) * v];
            for j in 0..v {
                let mut acc = 0f32;
                for i in 0..k {
                    acc += qh[i] * sh[i * v + j];
                }
                oh[j] = acc;
            }
            let ms = oh.iter().map(|x| x * x).sum::<f32>() / v as f32;
            let rstd = 1.0 / (ms + w.norm_eps).sqrt();
            for j in 0..v {
                oh[j] = oh[j] * rstd * l.o_norm[j] * gate[hh * v + j];
            }
        }
        let mut out = vec![0f32; w.hidden];
        matvec(&l.o_proj, &o, &mut out);
        out
    }

    fn advance(&mut self, label: usize) {
        let w = self.w;
        let d = w.hidden;
        let mut x: Vec<f32> = w.embed[label * d..(label + 1) * d].iter().zip(&w.mode0).map(|(a, b)| a + b).collect();
        for i in 0..w.layers.len() {
            let normed = layer_norm(&x, &w.layers[i].norm_w, &w.layers[i].norm_b, w.norm_eps);
            let y = self.kda_step(i, &normed);
            x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
        }
        if let Some((fw, fb)) = &w.final_norm {
            x = layer_norm(&x, fw, fb, w.norm_eps);
        }
        matvec(&w.joint_pred_w, &x, &mut self.pred_proj);
        self.pred_proj.iter_mut().zip(&w.joint_pred_b).for_each(|(a, b)| *a += b);
    }

    /// (label, duration in frames) at one encoder frame
    fn joint(&self, frame: &[f32], durations: &[usize]) -> (usize, usize) {
        let w = self.w;
        let hidden: Vec<f32> = frame.iter().zip(&self.pred_proj).map(|(a, b)| (a + b).max(0.0)).collect();
        let n_labels = w.vocab_size + 1;
        let j = w.joint_hidden;
        let logit = |r: usize| dot(&w.joint_out_w[r * j..(r + 1) * j], &hidden) + w.joint_out_b[r];
        let argmax = |range: std::ops::Range<usize>| {
            let mut best = (range.start, f32::NEG_INFINITY);
            for r in range {
                let v = logit(r);
                if v > best.1 {
                    best = (r, v);
                }
            }
            best.0
        };
        let token = argmax(0..n_labels);
        let dur = argmax(n_labels..n_labels + w.n_durations) - n_labels;
        let mut duration = durations[dur];
        if token == w.vocab_size && duration == 0 {
            duration = 1;
        }
        (token, duration)
    }

    /// decoder.py greedy_chunk for one whole piece: calls `emit(label, frame)` with the frame the label is
    /// fed at (after its duration, at most the last frame), as the Python wrapper records it
    fn decode(&mut self, projected: &[f32], frames: usize, durations: &[usize], max_symbols: usize,
              mut emit: impl FnMut(usize, usize)) {
        let j = self.w.joint_hidden;
        let blank = self.w.vocab_size;
        let (mut t, mut last_time, mut repeats) = (0usize, -1i64, 0usize);
        while t < frames {
            let mut label_time = t;
            let (mut token, mut duration) = self.joint(&projected[t * j..(t + 1) * j], durations);
            t += duration;
            while token == blank && t < frames {
                label_time = t;
                (token, duration) = self.joint(&projected[t * j..(t + 1) * j], durations);
                t += duration;
            }
            if token == blank {
                break;
            }
            repeats = if last_time == label_time as i64 { repeats + 1 } else { 1 };
            last_time = label_time as i64;
            if t < frames && repeats >= max_symbols && last_time == t as i64 {
                t += 1;
            }
            emit(token, t.min(frames - 1));
            self.advance(token);
        }
    }
}

// ------------------------------------------------------------------------------------------ text
/// runtime.py decode_utf8: one U+FFFD per byte that does not start a valid character
fn decode_utf8(data: &[u8]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < data.len() {
        let lead = data[i];
        let size = if lead < 0x80 { 1 } else if lead < 0xE0 { 2 } else if lead < 0xF0 { 3 } else { 4 };
        match data.get(i..i + size).and_then(|s| std::str::from_utf8(s).ok()) {
            Some(s) => {
                out.push_str(s);
                i += size;
            }
            None => {
                out.push('\u{FFFD}');
                i += 1;
            }
        }
    }
    out
}

/// Python's str.isspace, near enough (Rust's whitespace plus the separators Python also counts)
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1C}'..='\u{1F}').contains(&c)
}

struct Tokenizer {
    pieces: Vec<String>,
    control: HashSet<String>,
    punctuation: HashSet<char>,
}

impl Tokenizer {
    fn load(dir: &Path, cfg: &Value) -> Result<Self> {
        let pieces: Vec<String> = serde_json::from_slice(&std::fs::read(dir.join("vocab.json")).context("read vocab.json")?)?;
        let control = match std::fs::read(dir.join("tokenizer.json")) {
            Ok(raw) => {
                let t: Value = serde_json::from_slice(&raw)?;
                t["pieces"].as_array().map(|a| a.iter().filter(|p| p[2].as_str() == Some("control"))
                    .filter_map(|p| p[0].as_str().map(String::from)).collect()).unwrap_or_default()
            }
            Err(_) => ["<s>", "</s>", "<pad>"].iter().map(|s| s.to_string()).collect(),
        };
        let punctuation = cfg["punctuation"].as_array().map(|a| a.iter().filter_map(|p| p.as_str().and_then(|s| s.chars().next())).collect())
            .unwrap_or_default();
        Ok(Tokenizer { pieces, control, punctuation })
    }

    /// runtime.py detokenize: SentencePiece decoding, then no space before punctuation, stripped
    fn text(&self, ids: &[usize]) -> String {
        let mut parts = String::new();
        let mut run: Vec<u8> = Vec::new();
        for &id in ids {
            let piece = self.pieces.get(id).map(|s| s.as_str()).unwrap_or("<unk>");
            let byte = piece.strip_prefix("<0x").and_then(|s| s.strip_suffix('>'))
                .filter(|h| h.len() == 2).and_then(|h| u8::from_str_radix(h, 16).ok());
            if let Some(b) = byte {
                run.push(b);
                continue;
            }
            if !run.is_empty() {
                parts.push_str(&decode_utf8(&run));
                run.clear();
            }
            if piece == "<unk>" {
                parts.push_str(" \u{2047} ");
            } else if !self.control.contains(piece) {
                parts.push_str(&piece.replace('\u{2581}', " "));
            }
        }
        parts.push_str(&decode_utf8(&run));
        let chars: Vec<char> = parts.chars().collect();
        let kept: String = chars.iter().enumerate()
            .filter(|(i, c)| !(is_space(**c) && i + 1 < chars.len() && self.punctuation.contains(&chars[i + 1])))
            .map(|(_, c)| *c).collect();
        kept.trim_matches(is_space).to_string()
    }
}

/// asr_timeline.py pieces_with_times: each label's new characters (the text of the labels so far, minus the
/// text before it: byte labels add nothing until their character is complete, and the character takes the
/// time of the label that completes it) with its time
fn pieces_with_times(tok: &Tokenizer, records: &[(usize, f64)]) -> (String, Vec<String>, Vec<f64>) {
    let mut ids = Vec::with_capacity(records.len());
    let (mut tokens, mut stamps) = (Vec::new(), Vec::new());
    let mut previous = String::new();
    for &(id, seconds) in records {
        ids.push(id);
        let text = tok.text(&ids);
        if text.ends_with('\u{FFFD}') {
            continue; // bytes that are not a whole character yet (the next labels complete it)
        }
        let (len_text, len_prev) = (text.chars().count(), previous.chars().count());
        let added: String = if text.starts_with(&previous) || len_text > len_prev { text.chars().skip(len_prev).collect() } else { String::new() };
        previous = text;
        if !added.is_empty() {
            tokens.push(added);
            stamps.push(seconds);
        }
    }
    (if ids.is_empty() { String::new() } else { tok.text(&ids) }, tokens, stamps)
}

fn to_hiragana(c: char) -> char {
    let code = c as u32;
    if (0x30A1..=0x30F6).contains(&code) {
        return char::from_u32(code - 0x60).unwrap_or(c);
    }
    c
}

/// asr_timeline.py normalize: without punctuation and spaces, katakana as hiragana
pub fn normalize(text: &str) -> Vec<char> {
    text.chars().filter(|c| !PUNCTUATION.contains(*c) && !is_space(*c)).map(to_hiragana).collect()
}

/// asr_timeline.py pause_groups: the characters per pause-separated group (counted as normalize does)
fn pause_groups(text: &str) -> Vec<usize> {
    let (mut groups, mut count) = (Vec::new(), 0usize);
    for c in text.chars() {
        if PAUSE_MARKS.contains(c) || is_space(c) {
            if count > 0 {
                groups.push(count);
            }
            count = 0;
        } else if !PUNCTUATION.contains(c) {
            count += 1;
        }
    }
    if count > 0 {
        groups.push(count);
    }
    groups
}

/// asr_timeline.py _align: a monotone (Levenshtein) alignment; for each reference character the hypothesis
/// position it matched, if any
fn align(reference: &[char], hypothesis: &[char]) -> Vec<Option<usize>> {
    let (n, m) = (reference.len(), hypothesis.len());
    if n == 0 || m == 0 {
        return vec![None; n];
    }
    let mut rows: Vec<Vec<usize>> = vec![(0..=m).collect()];
    for i in 1..=n {
        let mut current = vec![0usize; m + 1];
        current[0] = i;
        let previous = &rows[i - 1];
        for j in 1..=m {
            let cost = usize::from(reference[i - 1] != hypothesis[j - 1]);
            current[j] = (previous[j] + 1).min(current[j - 1] + 1).min(previous[j - 1] + cost);
        }
        rows.push(current);
    }
    let mut mapping = vec![None; n];
    let (mut i, mut j) = (n, m);
    while i > 0 && j > 0 {
        let cost = usize::from(reference[i - 1] != hypothesis[j - 1]);
        if rows[i][j] == rows[i - 1][j - 1] + cost {
            if cost == 0 {
                mapping[i - 1] = Some(j - 1);
            }
            i -= 1;
            j -= 1;
        } else if rows[i][j] == rows[i - 1][j] + 1 {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    mapping
}

// ------------------------------------------------------------------------------------------ voice by loudness
/// asr_timeline.py voiced_segments: [(start, end)] seconds where the voice is (within 35 dB of the loudest
/// 25 ms, above -60 dB), joining gaps shorter than gap_seconds
pub fn voiced_segments(samples: &[f32], gap_seconds: f64) -> Vec<(f64, f64)> {
    let n = samples.len();
    if n < 400 {
        return Vec::new();
    }
    let mut prefix = vec![0f64; n + 1];
    for (i, &s) in samples.iter().enumerate() {
        prefix[i + 1] = prefix[i] + (s as f64) * (s as f64);
    }
    // np.convolve(x * x, ones(400) / 400, "same")[::160]: the 400 samples from i - 200 to i + 199
    let db: Vec<f64> = (0..n).step_by(SAMPLE_RATE / 100).map(|i| {
        let (lo, hi) = (i.saturating_sub(200), (i + 200).min(n));
        let rms = ((prefix[hi] - prefix[lo]) / 400.0).max(0.0).sqrt();
        20.0 * (rms + 1e-9).log10()
    }).collect();
    let top = db.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let floor = (top - 35.0).max(-60.0);
    let mut segments: Vec<(f64, f64)> = Vec::new();
    let mut start: Option<usize> = None;
    for i in 0..=db.len() {
        let on = i < db.len() && db[i] > floor;
        if on && start.is_none() {
            start = Some(i);
        } else if !on {
            if let Some(s) = start.take() {
                match segments.last_mut() {
                    Some(last) if (s as f64 - last.1 * 100.0) * 0.01 < gap_seconds => last.1 = i as f64 * 0.01,
                    _ => segments.push((s as f64 * 0.01, i as f64 * 0.01)),
                }
            }
        }
    }
    segments
}

/// asr_timeline.py spread_over_voice: `count` start times, evenly over the voiced parts of [begin, end]
fn spread_over_voice(segments: &[(f64, f64)], begin: f64, end: f64, count: usize) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    let parts: Vec<(f64, f64)> = segments.iter().map(|&(a, b)| (a.max(begin), b.min(end))).filter(|(a, b)| b > a).collect();
    let total: f64 = parts.iter().map(|(a, b)| b - a).sum();
    if total <= 0.0 {
        return (0..count).map(|i| begin + (end - begin) * i as f64 / count as f64).collect();
    }
    let mut starts = Vec::with_capacity(count);
    for i in 0..count {
        let mut rest = total * i as f64 / count as f64;
        for &(a, b) in &parts {
            if rest < b - a {
                starts.push(a + rest);
                break;
            }
            rest -= b - a;
        }
    }
    starts
}

#[derive(Clone, Debug)]
pub struct Anchor {
    pub ch: char,
    pub start: f64,
    pub end: f64,
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// asr_timeline.py AsrTimeline._spread_by_voice: the line on the voice alone (see the module doc)
fn spread_by_voice(text: &str, reference: &[char], samples: &[f32]) -> Vec<Anchor> {
    let segments = voiced_segments(samples, 0.12);
    let duration = samples.len() as f64 / SAMPLE_RATE as f64;
    let groups = pause_groups(text);
    let mut windows = segments.clone();
    while !groups.is_empty() && windows.len() > groups.len() {
        let k = (0..windows.len() - 1).min_by(|&a, &b| {
            let (ga, gb) = (windows[a + 1].0 - windows[a].1, windows[b + 1].0 - windows[b].1);
            ga.partial_cmp(&gb).unwrap()
        }).unwrap();
        windows[k] = (windows[k].0, windows[k + 1].1);
        windows.remove(k + 1);
    }
    let (mut starts, mut ends) = (Vec::new(), Vec::new());
    if !segments.is_empty() && groups.len() == windows.len() && groups.iter().sum::<usize>() == reference.len() {
        for (&count, &(begin, finish)) in groups.iter().zip(&windows) {
            let part = spread_over_voice(&segments, begin, finish, count);
            ends.extend(part[1..].iter().cloned());
            ends.push(finish);
            starts.extend(part);
        }
    } else {
        let begin = segments.first().map(|s| s.0).unwrap_or(0.0);
        let finish = segments.last().map(|s| s.1).unwrap_or(duration);
        starts = spread_over_voice(&segments, begin, finish, reference.len());
        ends = starts.iter().skip(1).cloned().collect();
        ends.push(finish);
    }
    reference.iter().zip(starts).zip(ends).map(|((&ch, s), e)| Anchor { ch, start: round3(s), end: round3(e) }).collect()
}

/// asr_timeline.py AsrTimeline._fill_unmatched: times for the characters the ASR did not hear
fn fill_unmatched(reference: &[char], anchors: &mut [Option<Anchor>], samples: &[f32]) {
    if anchors.iter().all(|a| a.is_some()) {
        return;
    }
    let segments = voiced_segments(samples, 0.12);
    let voice_on = segments.first().map(|s| s.0).unwrap_or(0.0);
    let voice_off = segments.last().map(|s| s.1).unwrap_or(samples.len() as f64 / SAMPLE_RATE as f64);
    let n = anchors.len();
    let mut index = 0;
    while index < n {
        if anchors[index].is_some() {
            index += 1;
            continue;
        }
        let mut stop = index;
        while stop < n && anchors[stop].is_none() {
            stop += 1;
        }
        let count = stop - index;
        let begin = if index > 0 { anchors[index - 1].as_ref().unwrap().end } else { voice_on };
        let finish = if stop < n { anchors[stop].as_ref().unwrap().start } else { voice_off };
        let (starts, ends): (Vec<f64>, Vec<f64>) = if finish - begin >= FRAME_SECONDS * count as f64 * 0.5 {
            let s = spread_over_voice(&segments, begin, finish, count);
            let mut e: Vec<f64> = s[1..].to_vec();
            e.push(finish);
            (s, e)
        } else if index == 0 {
            (vec![(finish - FRAME_SECONDS).max(0.0); count], vec![finish; count])
        } else {
            let end = if stop < n { begin.max(finish) } else { begin + FRAME_SECONDS };
            (vec![begin; count], vec![end; count])
        };
        for o in 0..count {
            anchors[index + o] = Some(Anchor { ch: reference[index + o], start: round3(starts[o]), end: round3(ends[o]) });
        }
        index = stop;
    }
}

// ------------------------------------------------------------------------------------------ the model
pub struct Transcript {
    pub text: String,
    pub tokens: Vec<String>,
    pub timestamps: Vec<f64>,
}

/// The loaded Haas model: encoder session, decoder weights, front end and tokenizer.
pub struct Model {
    encoder: Mutex<Session>,
    decoder: DecoderWeights,
    mel: MelFrontend,
    tok: Tokenizer,
    durations: Vec<usize>,
    max_symbols: usize,
    subsampling: usize,
    speaker_dim: usize,
    pub time_shift: f64,
    pub head_pad: f64,
    pub tail_pad: f64,
}

/// intra-op threads of the encoder: a quarter of the CPUs, at least 2 (as the Python engine)
pub fn default_threads() -> usize {
    (std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4) / 4).max(2)
}

impl Model {
    /// `folder` is the models\asr folder (MODEL_NAME inside it)
    pub fn load(folder: &Path, threads: usize) -> Result<Self> {
        let dir = folder.join(MODEL_NAME);
        let cfg: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("read config.json")?)?;
        let env = crate::ort_backend::environment()?;
        let mut b = Session::builder(env).map_err(|e| anyhow!("{e}"))?;
        b = b.with_optimization_level(GraphOptimizationLevel::All).map_err(|e| anyhow!("{e}"))?;
        b = b.with_intra_threads(threads.max(1)).map_err(|e| anyhow!("{e}"))?;
        b = b.with_inter_threads(1).map_err(|e| anyhow!("{e}"))?;
        // a new audio length every call: the arena alone, no per-shape memory pattern
        b = b.with_memory_pattern(false).map_err(|e| anyhow!("{e}"))?;
        let encoder = b.commit_from_file(dir.join("encoder.onnx")).map_err(|e| anyhow!("load encoder.onnx: {e}"))?;
        let durations: Vec<usize> = cfg["durations"].as_array().ok_or_else(|| anyhow!("config.json: durations"))?
            .iter().filter_map(|v| v.as_u64().map(|d| d as usize)).collect();
        let decoder = DecoderWeights::load(&dir.join("decoder.bin"))?;
        if durations.len() != decoder.n_durations {
            bail!("config.json durations do not fit decoder.bin");
        }
        Ok(Model {
            encoder: Mutex::new(encoder),
            mel: MelFrontend::load(&dir, &cfg)?,
            tok: Tokenizer::load(&dir, &cfg)?,
            decoder,
            durations,
            max_symbols: cfg["max_symbols"].as_u64().unwrap_or(10) as usize,
            subsampling: cfg["subsampling"].as_u64().unwrap_or(8) as usize,
            speaker_dim: cfg["speaker_embedding_dim"].as_u64().unwrap_or(0) as usize,
            time_shift: time_shift(),
            head_pad: head_pad(),
            tail_pad: tail_pad(),
        })
    }

    /// mel [n_mels, frames] -> the joint's encoder input [frames', joint_hidden] and frames'
    fn encode(&self, mel: Vec<f32>, frames: usize) -> Result<(Vec<f32>, usize)> {
        let mut inputs: Vec<(String, ort::session::SessionInputValue<'static>)> = vec![(
            "mel".into(),
            Tensor::from_array((vec![1i64, self.mel.n_mels as i64, frames as i64], mel)).map_err(|e| anyhow!("{e}"))?.into(),
        )];
        if self.speaker_dim > 0 {
            inputs.push(("speaker_embedding".into(),
                         Tensor::from_array((vec![1i64, self.speaker_dim as i64], vec![0f32; self.speaker_dim])).map_err(|e| anyhow!("{e}"))?.into()));
            inputs.push(("speaker_weight".into(), Tensor::from_array((vec![1i64], vec![0f32])).map_err(|e| anyhow!("{e}"))?.into()));
        }
        let mut session = self.encoder.lock().unwrap();
        let outputs = session.run(inputs).map_err(|e| anyhow!("encoder run: {e}"))?;
        let (shape, data) = outputs.get("encoded_projected").ok_or_else(|| anyhow!("encoder: no encoded_projected"))?
            .try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        let (_, length) = outputs.get("encoded_length").ok_or_else(|| anyhow!("encoder: no encoded_length"))?
            .try_extract_tensor::<i32>().map_err(|e| anyhow!("{e}"))?;
        let j = self.decoder.joint_hidden;
        let n = (length[0].max(0) as usize).min(shape[1].max(0) as usize);
        if shape.len() != 3 || shape[2] as usize != j {
            bail!("encoder output {shape:?} does not fit decoder.bin");
        }
        Ok((data[..n * j].to_vec(), n))
    }

    /// asr_timeline.py AsrTimeline.transcribe: labels as text pieces with their (shifted) times
    pub fn transcribe(&self, x: &[f32]) -> Result<Transcript> {
        let sr = SAMPLE_RATE as f64;
        let hop = self.mel.hop;
        let head = vec![0f32; (self.head_pad * sr) as usize];
        let tail = vec![0f32; (self.tail_pad * sr) as usize];
        let limit = ((CHUNK_SECONDS - self.head_pad - self.tail_pad) * sr) as usize;
        let ranges = if x.len() <= limit {
            vec![(0, x.len())]
        } else {
            split_at_quiet_points(x, limit, (SEARCH_SECONDS * sr) as usize, (QUIET_WINDOW_SECONDS * sr) as usize)
        };
        let frame = (hop * self.subsampling) as f64 / sr;
        let mut out = Transcript { text: String::new(), tokens: Vec::new(), timestamps: Vec::new() };
        for (start, stop) in ranges {
            if stop - start < 2 * hop {
                continue;
            }
            let mut audio = Vec::with_capacity(head.len() + stop - start + tail.len());
            audio.extend_from_slice(&head);
            audio.extend_from_slice(&x[start..stop]);
            audio.extend_from_slice(&tail);
            let (mel, frames) = self.mel.compute(&audio);
            if frames == 0 {
                continue;
            }
            if let Some(dir) = std::env::var_os("KATARIBE_ASR_DUMP") {
                // debugging the match with the Python engine: the features of each piece
                let bytes: Vec<u8> = mel.iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = std::fs::write(Path::new(&dir).join(format!("mel_{start}.f32")), bytes);
                let bytes: Vec<u8> = audio.iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = std::fs::write(Path::new(&dir).join(format!("audio_{start}.f32")), bytes);
            }
            let (projected, enc_frames) = self.encode(mel, frames)?;
            if let Some(dir) = std::env::var_os("KATARIBE_ASR_DUMP") {
                let bytes: Vec<u8> = projected.iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = std::fs::write(Path::new(&dir).join(format!("enc_{start}.f32")), bytes);
            }
            let offset = start as f64 / sr - self.head_pad;
            let mut records: Vec<(usize, f64)> = Vec::new();
            if enc_frames > 0 {
                let mut session = DecoderSession::new(&self.decoder);
                session.decode(&projected, enc_frames, &self.durations, self.max_symbols,
                               |token, t| records.push((token, offset + t as f64 * frame)));
            }
            let (text, tokens, stamps) = pieces_with_times(&self.tok, &records);
            let (begin, end) = (start as f64 / sr, stop as f64 / sr);
            out.text.push_str(&text);
            out.tokens.extend(tokens);
            out.timestamps.extend(stamps.into_iter().map(|s| end.min(begin.max(s - self.time_shift))));
        }
        Ok(out)
    }

    /// asr_timeline.py AsrTimeline.anchors: the time of each character of the line (punctuation left out),
    /// as the JSON the editor reads (text, asrText, anchors, resolution, audioSeconds, asrSeconds)
    pub fn anchors(&self, text: &str, samples: &[f32]) -> Result<Value> {
        let t0 = Instant::now();
        let asr = self.transcribe(samples)?;
        let asr_seconds = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
        let reference = normalize(text);
        let (mut hyp, mut times) = (Vec::new(), Vec::new());
        for (token, &stamp) in asr.tokens.iter().zip(&asr.timestamps) {
            for c in normalize(token) {
                hyp.push(c);
                times.push(stamp);
            }
        }
        if let Some(&last) = times.last() {
            times.push(last + FRAME_SECONDS);
        }
        let mapping = align(&reference, &hyp);
        let matched = mapping.iter().filter(|p| p.is_some()).count();
        let anchors: Vec<Anchor> = if !reference.is_empty() && (matched as f64) < MIN_MATCHED_RATIO * reference.len() as f64 {
            spread_by_voice(text, &reference, samples)
        } else {
            let mut list: Vec<Option<Anchor>> = reference.iter().zip(&mapping).map(|(&ch, pos)| pos.map(|p| {
                let start = times[p];
                let end = if p + 1 < times.len() { times[p + 1] } else { start + FRAME_SECONDS };
                Anchor { ch, start: round3(start), end: round3(end) }
            })).collect();
            fill_unmatched(&reference, &mut list, samples);
            list.into_iter().map(|a| a.expect("filled")).collect()
        };
        Ok(json!({
            "text": text,
            "asrText": asr.text,
            "anchors": anchors.iter().map(|a| json!({"char": a.ch.to_string(), "start": a.start, "end": a.end})).collect::<Vec<_>>(),
            "resolution": FRAME_SECONDS,
            "audioSeconds": round3(samples.len() as f64 / SAMPLE_RATE as f64),
            "asrSeconds": asr_seconds,
        }))
    }
}

/// runtime.py _quietest_window: offset of the `window`-sample span with the least energy
fn quietest_window(audio: &[f32], window: usize) -> usize {
    let hop = 160;
    if window >= hop && window % hop == 0 && audio.len() >= window {
        let n_frames = audio.len() / hop;
        let w_frames = window / hop;
        if n_frames > w_frames {
            let mut energy = vec![0f64; n_frames + 1];
            for f in 0..n_frames {
                let e: f32 = audio[f * hop..(f + 1) * hop].iter().map(|v| v * v).sum();
                energy[f + 1] = energy[f] + e as f64;
            }
            let best = (0..=n_frames - w_frames).min_by(|&a, &b| {
                (energy[a + w_frames] - energy[a]).partial_cmp(&(energy[b + w_frames] - energy[b])).unwrap()
            }).unwrap();
            return best * hop;
        }
    }
    let mut energy = vec![0f64; audio.len() + 1];
    for (i, &v) in audio.iter().enumerate() {
        energy[i + 1] = energy[i] + (v as f64) * (v as f64);
    }
    (0..=audio.len().saturating_sub(window)).min_by(|&a, &b| {
        (energy[a + window] - energy[a]).partial_cmp(&(energy[b + window] - energy[b])).unwrap()
    }).unwrap_or(0)
}

/// runtime.py split_at_quiet_points: ranges covering the audio, each cut at the quietest window near its target
fn split_at_quiet_points(audio: &[f32], chunk: usize, search: usize, window: usize) -> Vec<(usize, usize)> {
    let n = audio.len();
    let mut bounds = Vec::new();
    let mut start = 0usize;
    while n - start > chunk {
        let target = start + chunk;
        let low = (start + chunk / 2).max(target.saturating_sub(search));
        let high = (n.saturating_sub(window)).min(target + search);
        let mut cut = target;
        if high > low {
            cut = low + quietest_window(&audio[low..high + window], window) + window / 2;
        }
        bounds.push((start, cut));
        start = cut;
    }
    if start < n {
        bounds.push((start, n));
    }
    bounds
}

// ------------------------------------------------------------------------------------------ the engine's side
/// What the server keeps: the model, loaded on first use, and the download.
/// Minutes without use before the model is dropped (about 1 GB of RAM); 0 keeps it. Setting asr_idle_minutes.
pub const DEFAULT_IDLE_MINUTES: u64 = 10;

/// The settings asr_threads / asr_idle_minutes and the use of the loaded model.
struct Knobs {
    threads: usize,
    idle: Duration,
    last_used: Instant,
    busy: usize,
    last_seconds: Option<f64>,
}

/// Whether a model unused since `last_used` is to be dropped at `now` (never while a line is measured).
fn idle_expired(idle: Duration, last_used: Instant, busy: usize, now: Instant) -> bool {
    busy == 0 && !idle.is_zero() && now.saturating_duration_since(last_used) >= idle
}

pub struct Timeline {
    pub folder: PathBuf,
    // lock order: model, then knobs
    model: Mutex<Option<Arc<Model>>>,
    knobs: Mutex<Knobs>,
    pub fetcher: Fetcher,
}

impl Timeline {
    pub fn new(box_dir: &Path) -> Self {
        Timeline {
            folder: model_folder(box_dir),
            model: Mutex::new(None),
            knobs: Mutex::new(Knobs {
                threads: default_threads(),
                idle: Duration::from_secs(DEFAULT_IDLE_MINUTES * 60),
                last_used: Instant::now(),
                busy: 0,
                last_seconds: None,
            }),
            fetcher: Fetcher::default(),
        }
    }

    pub fn available(&self) -> bool {
        model_ready(&self.folder)
    }

    pub fn loaded(&self) -> bool {
        self.model.lock().unwrap().is_some()
    }

    /// asr_threads (0: a quarter of the CPUs) and asr_idle_minutes (0: keep the model). The encoder's threads
    /// are fixed when it is loaded, so a new count drops the loaded model and the next line loads it again.
    /// Returns whether the model was dropped.
    pub fn configure(&self, threads: usize, idle_minutes: u64) -> bool {
        let mut slot = self.model.lock().unwrap();
        let mut k = self.knobs.lock().unwrap();
        let wanted = if threads == 0 { default_threads() } else { threads };
        let mut dropped = false;
        if wanted != k.threads {
            k.threads = wanted;
            dropped = slot.take().is_some();
        }
        k.idle = Duration::from_secs(idle_minutes * 60);
        dropped
    }

    /// Drop the model when it has not been used for asr_idle_minutes (called from the server's idle loop;
    /// never waits for a model being loaded). Returns whether it was dropped.
    pub fn release_if_idle(&self) -> bool {
        let Ok(mut slot) = self.model.try_lock() else { return false };
        if slot.is_none() {
            return false;
        }
        let k = self.knobs.lock().unwrap();
        if !idle_expired(k.idle, k.last_used, k.busy, Instant::now()) {
            return false;
        }
        drop(k);
        slot.take();
        true
    }

    pub fn idle_minutes(&self) -> u64 {
        self.knobs.lock().unwrap().idle.as_secs() / 60
    }

    pub fn status(&self) -> Value {
        let loaded = self.loaded();
        let k = self.knobs.lock().unwrap();
        json!({
            "available": self.available(), "loaded": loaded, "model": MODEL_NAME,
            "sampleRate": SAMPLE_RATE, "resolution": FRAME_SECONDS, "timeShift": time_shift(),
            "threads": k.threads, "idleMinutes": k.idle.as_secs_f64() / 60.0,
            "lastSeconds": k.last_seconds, "error": Value::Null,
        })
    }

    pub fn model(&self) -> Result<Arc<Model>> {
        let mut slot = self.model.lock().unwrap();
        if let Some(m) = slot.as_ref() {
            return Ok(m.clone());
        }
        if !self.available() {
            bail!("ASR model not found: {}", self.folder.join(MODEL_NAME).display());
        }
        let threads = self.knobs.lock().unwrap().threads;
        let m = Arc::new(Model::load(&self.folder, threads)?);
        *slot = Some(m.clone());
        self.knobs.lock().unwrap().last_used = Instant::now();
        Ok(m)
    }

    /// Model::anchors on the shared model (loaded on first use); counts as use for asr_idle_minutes.
    pub fn anchors(&self, text: &str, samples: &[f32]) -> Result<Value> {
        self.knobs.lock().unwrap().busy += 1;
        let started = Instant::now();
        let result = self.model().and_then(|m| m.anchors(text, samples));
        let mut k = self.knobs.lock().unwrap();
        k.busy -= 1;
        k.last_used = Instant::now();
        if result.is_ok() {
            k.last_seconds = Some((started.elapsed().as_secs_f64() * 100.0).round() / 100.0);
        }
        result
    }
}

/// kataribe-rs asr-timeline <list.tsv> [model_folder]: each line "wav path<TAB>text" -> one JSON line of
/// anchors on stdout (to compare with the Python engine)
pub fn run_cli(args: &[String]) -> Result<()> {
    let list = args.first().ok_or_else(|| anyhow!("asr-timeline <list.tsv> [model_folder]"))?;
    let folder = args.get(1).map(PathBuf::from).unwrap_or_else(|| model_folder(&crate::kataribe_home()));
    let _ = backend::current();
    let t = Instant::now();
    let model = Model::load(&folder, default_threads())?;
    eprintln!("asr-timeline: model loaded in {:.2}s ({} threads)", t.elapsed().as_secs_f64(), default_threads());
    let out = std::io::stdout();
    let mut out = out.lock();
    for line in std::fs::read_to_string(list)?.lines() {
        let Some((wav, text)) = line.split_once('\t') else { continue };
        let samples = decode_wav(&std::fs::read(wav).with_context(|| format!("read {wav}"))?)?;
        let t = Instant::now();
        let mut result = model.anchors(text, &samples)?;
        result["wav"] = json!(wav);
        result["seconds"] = json!(t.elapsed().as_secs_f64());
        writeln!(out, "{}", serde_json::to_string(&result)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_release_waits_for_the_minutes_and_for_the_line() {
        let start = Instant::now();
        let ten = Duration::from_secs(600);
        assert!(!idle_expired(ten, start, 0, start + Duration::from_secs(599)));
        assert!(idle_expired(ten, start, 0, start + Duration::from_secs(601)));
        assert!(!idle_expired(ten, start, 1, start + Duration::from_secs(10_000)), "busy");
        assert!(!idle_expired(Duration::ZERO, start, 0, start + Duration::from_secs(10_000)), "0 keeps it");
    }

    #[test]
    fn zero_threads_is_a_quarter_of_the_cpus() {
        let t = Timeline::new(Path::new("."));
        assert!(!t.configure(0, 10));
        assert_eq!(t.status()["threads"], json!(default_threads()));
        assert!(!t.configure(7, 0), "nothing loaded to drop");
        assert_eq!(t.status()["threads"], json!(7));
        assert_eq!(t.idle_minutes(), 0);
    }

    fn tone(seconds: f64) -> Vec<f32> {
        (0..(seconds * SAMPLE_RATE as f64) as usize).map(|i| 0.3 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16000.0).sin()).collect()
    }

    fn silence(seconds: f64) -> Vec<f32> {
        vec![0.0; (seconds * SAMPLE_RATE as f64) as usize]
    }

    #[test]
    fn long_vowel_marks_are_not_pauses() {
        assert_eq!(pause_groups("きゃーっ！"), vec![3]);
        assert_eq!(pause_groups("はぁ……はぁ……"), vec![2, 2]);
    }

    #[test]
    fn voiced_segments_skip_pauses() {
        let audio = [silence(0.2), tone(0.5), silence(0.6), tone(0.4), silence(0.3)].concat();
        let seg = voiced_segments(&audio, 0.12);
        assert_eq!(seg.len(), 2);
        assert!((seg[0].0 - 0.2).abs() < 0.03 && (seg[1].1 - 1.7).abs() < 0.03, "{seg:?}");
    }

    #[test]
    fn extra_voice_chunks_are_joined_to_match_the_groups() {
        let audio = [silence(0.1), tone(0.3), silence(1.2), tone(0.2), silence(0.6), tone(0.2), silence(0.3)].concat();
        let text = "うぅ……ひっく……";
        let a = spread_by_voice(text, &normalize(text), &audio);
        assert!(a[..2].iter().all(|x| x.start < 0.45), "{a:?}");
        assert!((a[2].start - 1.6).abs() < 0.03 && a[4].start > 2.3, "{a:?}");
    }

    #[test]
    fn nothing_heard_spreads_over_the_voice() {
        let audio = [silence(0.3), tone(0.8), silence(0.4)].concat();
        let reference = normalize("んっ……");
        let mut list = vec![None, None];
        fill_unmatched(&reference, &mut list, &audio);
        let starts: Vec<f64> = list.iter().map(|a| a.as_ref().unwrap().start).collect();
        assert!((starts[0] - 0.3).abs() < 0.03 && (starts[1] - 0.7).abs() < 0.03, "{starts:?}");
    }

    #[test]
    fn align_matches_python() {
        let r: Vec<char> = "うぅひっく".chars().collect();
        let h: Vec<char> = "うっ".chars().collect();
        assert_eq!(align(&r, &h), vec![Some(0), None, None, Some(1), None]);
    }

    #[test]
    fn byte_pieces_decode_once_complete() {
        let tok = Tokenizer {
            pieces: vec!["<0xE3>".into(), "<0x81>".into(), "<0x82>".into(), "\u{2581}い".into()],
            control: HashSet::new(),
            punctuation: HashSet::new(),
        };
        let (text, tokens, stamps) = pieces_with_times(&tok, &[(0, 0.1), (1, 0.2), (2, 0.3), (3, 0.5)]);
        assert_eq!(text, "あ い");
        assert_eq!(tokens, vec!["あ".to_string(), " い".to_string()]);
        assert_eq!(stamps, vec![0.3, 0.5]);
    }

    #[test]
    fn resample_keeps_a_low_tone() {
        let x: Vec<f32> = (0..48000).map(|i| (2.0 * std::f32::consts::PI * 200.0 * i as f32 / 48000.0).sin()).collect();
        let y = resample_poly(&x, 48000, 16000);
        assert_eq!(y.len(), 16000);
        let expect = (2.0 * std::f32::consts::PI * 200.0 * 8000.0 / 16000.0).sin();
        assert!((y[8000] - expect).abs() < 1e-3, "{} vs {expect}", y[8000]);
    }
}
