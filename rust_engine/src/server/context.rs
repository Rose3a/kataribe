//! wrapper/context_latents.py: remember the latent of every returned WAV by a hash of its PCM (`fast_key`),
//! so the next line can continue from it (blockwise), and the previous line's trailing silence.
use anyhow::{Result, bail};
use base64::Engine as _;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

const LIMIT: usize = 64;
const MAX_CONTEXT_BYTES: usize = 10 * 1024 * 1024;

type Items = VecDeque<(String, Vec<f32>, bool)>;

pub struct ContextStore {
    items: Arc<Mutex<Items>>,
    /// digests being computed after the response was sent (put_deferred); every lookup waits for them
    pending: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl Default for ContextStore {
    fn default() -> Self {
        ContextStore { items: Arc::new(Mutex::new(VecDeque::new())), pending: Mutex::new(Vec::new()) }
    }
}

impl ContextStore {
    pub fn put(&self, digest: &str, latent: Vec<f32>, watermarked: bool) {
        Self::insert(&self.items, digest, latent, watermarked);
    }

    fn insert(items: &Mutex<Items>, digest: &str, latent: Vec<f32>, watermarked: bool) {
        let mut items = items.lock().unwrap();
        items.retain(|(d, _, _)| d != digest);
        items.push_back((digest.to_string(), latent, watermarked));
        while items.len() > LIMIT {
            items.pop_front();
        }
    }

    /// `put` with the `fast_key` of `pcm` (the WAV's data bytes) computed on another thread, off the response path.
    /// Lookups (`get`, `alias`) wait for it, so the next line still finds this latent.
    pub fn put_deferred(&self, pcm: Vec<u8>, latent: Vec<f32>, watermarked: bool) {
        let items = self.items.clone();
        let handle = std::thread::spawn(move || {
            let digest = fast_key(&pcm);
            Self::insert(&items, &digest, latent, watermarked);
        });
        let mut pending = self.pending.lock().unwrap();
        pending.retain(|h| !h.is_finished());
        pending.push(handle);
    }

    fn wait_pending(&self) {
        let handles: Vec<_> = self.pending.lock().unwrap().drain(..).collect();
        for h in handles {
            let _ = h.join();
        }
    }

    pub fn alias(&self, digest: &str, other: &str) {
        if digest == other {
            return;
        }
        let found = self.get(digest);
        if let Some((latent, wm)) = found {
            self.put(other, latent, wm);
        }
    }

    pub fn get(&self, digest: &str) -> Option<(Vec<f32>, bool)> {
        self.wait_pending();
        let mut items = self.items.lock().unwrap();
        let pos = items.iter().position(|(d, _, _)| d == digest)?;
        let item = items.remove(pos).unwrap();
        let out = (item.1.clone(), item.2);
        items.push_back(item);
        Some(out)
    }
}

/// {"dataUrl": "data:audio/...;base64,..."} -> bytes (context_latents.decode_data_url)
pub fn decode_data_url(value: &serde_json::Value, label: &str) -> Result<Vec<u8>> {
    let url = value.get("dataUrl").and_then(|v| v.as_str()).unwrap_or("");
    if !url.starts_with("data:audio/") || !url.contains(";base64,") {
        bail!("{label} must be a base64 audio data URL");
    }
    let encoded = url.split_once(',').unwrap().1;
    if encoded.len() > MAX_CONTEXT_BYTES * 4 / 3 + 4 {
        bail!("{label} is too large");
    }
    let raw = base64::engine::general_purpose::STANDARD.decode(encoded)
        .map_err(|_| anyhow::anyhow!("invalid {label} data URL"))?;
    if raw.len() > MAX_CONTEXT_BYTES {
        bail!("{label} is too large");
    }
    Ok(raw)
}

/// Key of the context store: a 128-bit hash of the PCM bytes (and their length). Only this engine run
/// reads it, so it need not be SHA-256 (about 4 ms for a 4-second line on a CPU without SHA instructions);
/// this one takes well under 0.5 ms.
pub fn fast_key(pcm: &[u8]) -> String {
    const K1: u64 = 0x9E37_79B9_7F4A_7C15;
    const K2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    fn fmix(mut h: u64) -> u64 {
        h ^= h >> 33;
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 33;
        h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        h ^ (h >> 33)
    }
    let mut a = 0x243F_6A88_85A3_08D3u64 ^ pcm.len() as u64;
    let mut b = 0x1319_8A2E_0370_7344u64;
    let mut step = |x: u64, y: u64| {
        a = (a ^ x).wrapping_mul(K1).rotate_left(31).wrapping_add(b);
        b = (b ^ y).wrapping_mul(K2).rotate_left(29).wrapping_add(a);
    };
    let mut chunks = pcm.chunks_exact(16);
    for c in &mut chunks {
        step(u64::from_le_bytes(c[..8].try_into().unwrap()), u64::from_le_bytes(c[8..].try_into().unwrap()));
    }
    let mut tail = [0u8; 16];
    tail[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
    step(u64::from_le_bytes(tail[..8].try_into().unwrap()), u64::from_le_bytes(tail[8..].try_into().unwrap()));
    let (x, y) = (fmix(a ^ b.rotate_left(17)), fmix(b ^ a.rotate_left(41)));
    format!("{x:016x}{y:016x}")
}

/// The data bytes and rate of a mono 16-bit PCM WAV (what this engine and the editor write), without
/// going through hound sample by sample; None for any other layout (read_pcm16 then uses hound).
fn mono_pcm16_data(wav: &[u8]) -> Option<(&[u8], u32)> {
    if wav.len() < 12 || &wav[..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return None;
    }
    let (mut pos, mut format) = (12usize, None);
    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = pos + 8;
        if id == b"fmt " {
            let f = wav.get(body..body + 16)?;
            let tag = u16::from_le_bytes([f[0], f[1]]);
            let channels = u16::from_le_bytes([f[2], f[3]]);
            let rate = u32::from_le_bytes(f[4..8].try_into().unwrap());
            let bits = u16::from_le_bytes([f[14], f[15]]);
            if tag != 1 || channels != 1 || bits != 16 {
                return None;
            }
            format = Some(rate);
        } else if id == b"data" {
            let rate = format?;
            let end = body.checked_add(size)?.min(wav.len());
            let data = &wav[body..end];
            return Some((&data[..data.len() & !1], rate));
        }
        pos = body.checked_add(size + (size & 1))?;
    }
    None
}

/// First channel of a WAV as int16 samples and the rate (soundfile.read(dtype="int16")).
pub fn read_pcm16(wav: &[u8]) -> Option<(Vec<i16>, u32)> {
    if let Some((data, rate)) = mono_pcm16_data(wav) {
        return Some((data.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect(), rate));
    }
    let mut r = hound::WavReader::new(std::io::Cursor::new(wav)).ok()?;
    let spec = r.spec();
    let ch = spec.channels.max(1) as usize;
    let samples: Vec<i16> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => r.samples::<i16>().step_by(ch).collect::<Result<_, _>>().ok()?,
        (hound::SampleFormat::Int, b) => r.samples::<i32>().step_by(ch)
            .map(|s| s.map(|v| (v >> (b - 16)) as i16)).collect::<Result<_, _>>().ok()?,
        (hound::SampleFormat::Float, _) => r.samples::<f32>().step_by(ch)
            .map(|s| s.map(|v| (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16)).collect::<Result<_, _>>().ok()?,
    };
    Some((samples, spec.sample_rate))
}

pub fn pcm_digest_of_samples(samples: &[i16]) -> String {
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    fast_key(&bytes)
}

pub fn pcm_digest(wav: &[u8]) -> Option<String> {
    if let Some((data, _)) = mono_pcm16_data(wav) {
        return Some(fast_key(data));
    }
    read_pcm16(wav).map(|(s, _)| pcm_digest_of_samples(&s))
}

/// context_latents.trailing_silence_seconds
pub fn trailing_silence_seconds(wav: &[u8]) -> f64 {
    let Some((samples, rate)) = read_pcm16(wav) else { return 0.0 };
    let window = ((rate as f64 * 0.01) as usize).max(1);
    let count = samples.len() / window;
    if count == 0 {
        return 0.0;
    }
    let rms: Vec<f32> = (0..count).map(|w| {
        let s = &samples[w * window..(w + 1) * window];
        (s.iter().map(|&v| (v as f32) * (v as f32)).sum::<f32>() / window as f32).sqrt()
    }).collect();
    let max = rms.iter().cloned().fold(f32::MIN, f32::max);
    let thr = max * 10f32.powf(-40.0 / 20.0);
    let last = rms.iter().rposition(|&r| r > thr);
    (match last { Some(l) => count - 1 - l, None => count }) as f64 * window as f64 / rate as f64
}
