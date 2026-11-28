//! SilentCipher watermark (irodori_tts.watermark, 44.1 kHz model, payload "IRDTS"):
//! resample to 44.1 kHz, energy normalisation, STFT, the network (watermark.plan), ISTFT, back to
//! 48 kHz. Same steps as silentcipher Model.encode_wav for one channel.
use crate::audio::{istft, resample, stft};
use crate::gpu::{Gpu, Pool, as_bytes, from_bytes};
use crate::model::Model;
use anyhow::{Context, Result};
use realfft::num_complex::Complex32;
use serde_json::Value;
use std::path::Path;

pub struct Watermarker {
    plan: Model,
    pool: Pool,
    sr: u32,
    n_fft: usize,
    hop: usize,
    average_energy: f32,
    message_dim: usize,
    message_len: usize,
    payload: Vec<u8>,
}

impl Watermarker {
    pub fn load(plans: &Path) -> Result<Self> {
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(plans.join("watermark.json"))
            .context("watermark.json (tools/export_watermark.py)")?)?;
        let g = |k: &str| meta[k].as_f64().with_context(|| k.to_string());
        Ok(Watermarker {
            plan: Model::load_stem(plans, "watermark")?,
            pool: Pool::default(),
            sr: g("sr")? as u32,
            n_fft: g("n_fft")? as usize,
            hop: g("hop")? as usize,
            average_energy: g("average_energy")? as f32,
            message_dim: g("message_dim")? as usize,
            message_len: g("message_len")? as usize,
            payload: meta["payload"].as_array().context("payload")?.iter().map(|v| v.as_u64().unwrap() as u8).collect(),
        })
    }

    /// letters_encoding: one-hot (message_dim, message_len) of [msg + 1, 0], tiled over `frames`.
    fn message(&self, frames: usize) -> Vec<f32> {
        let bits: String = self.payload.iter().map(|b| format!("{b:08b}")).collect();
        let symbols: Vec<usize> = (0..bits.len() / 2).map(|i| usize::from_str_radix(&bits[i * 2..i * 2 + 2], 2).unwrap() + 1)
            .chain(std::iter::once(0)).collect();
        assert_eq!(symbols.len(), self.message_len);
        let mut out = vec![0f32; self.message_dim * frames];
        for t in 0..frames {
            let s = symbols[t % self.message_len];
            out[s * frames + t] = 1.0;
        }
        out
    }

    /// Watermark a 48 kHz waveform (encode_one). Silent input is returned unchanged.
    pub fn encode(&mut self, gpu: &Gpu, audio: &[f32], rate: u32, scratch: &mut Pool) -> Result<Vec<f32>> {
        let y = resample(audio, rate, self.sr);
        let power = y.iter().map(|v| v * v).sum::<f32>() / y.len().max(1) as f32;
        if power == 0.0 {
            return Ok(audio.to_vec());
        }
        let gain = (self.average_energy / power).sqrt();
        let mut yn: Vec<f32> = y.iter().map(|v| v * gain).collect();
        let n = yn.len();
        let padding = self.n_fft - n % self.n_fft;
        yn.extend(std::iter::repeat_n(0.0, padding));
        let (spec, frames) = stft(&yn, self.n_fft, self.hop);
        let bins = self.n_fft / 2 + 1;
        let mut carrier = vec![0f32; bins * frames];
        let mut phase = vec![0f32; bins * frames];
        // per bin rows (k, all frames); rows are independent, so long inputs use a few threads
        let polar_rows = |k0: usize, carrier: &mut [f32], phase: &mut [f32]| {
            for (i, (crow, prow)) in carrier.chunks_exact_mut(frames).zip(phase.chunks_exact_mut(frames)).enumerate() {
                for (t, f) in spec.iter().enumerate() {
                    let c = f[k0 + i];
                    let sq = c.re * c.re + c.im * c.im;
                    let eps = if sq == 0.0 { 1e-24f32 } else { 0.0 };
                    crow[t] = (sq + eps).sqrt() - eps.sqrt();
                    prow[t] = c.im.atan2(c.re);
                }
            }
        };
        let threads = worker_threads(bins * frames);
        if threads <= 1 {
            polar_rows(0, &mut carrier, &mut phase);
        } else {
            let per = bins.div_ceil(threads);
            std::thread::scope(|sc| {
                for (i, (c, p)) in carrier.chunks_mut(per * frames).zip(phase.chunks_mut(per * frames)).enumerate() {
                    let polar_rows = &polar_rows;
                    sc.spawn(move || polar_rows(i * per, c, p));
                }
            });
        }
        let msg = self.message(frames);
        // network
        let cb = self.pool.get(gpu, "carrier", carrier.len() * 4)?;
        gpu.write(cb, as_bytes(&carrier))?;
        let cp = cb.ptr(gpu);
        let mb = self.pool.get(gpu, "msg", msg.len() * 4)?;
        gpu.write(mb, as_bytes(&msg))?;
        let mp = mb.ptr(gpu);
        let outs = self.plan.run(gpu, &[("carrier", vec![1, 1, bins as i64, frames as i64], cp),
                                        ("msg", vec![1, 1, self.message_dim as i64, frames as i64], mp)],
                                 &mut self.pool, "", scratch)?;
        let reconst: Vec<f32> = from_bytes(&gpu.read_raw(outs[0].2, carrier.len() * 4)?);
        // back to the time domain with the original phase
        let frame_c = |t: usize| -> Vec<Complex32> {
            (0..bins).map(|k| {
                let m = reconst[k * frames + t];
                let p = phase[k * frames + t];
                Complex32::new(m * p.cos(), m * p.sin())
            }).collect()
        };
        let threads = worker_threads(bins * frames);
        let frames_c: Vec<Vec<Complex32>> = if threads <= 1 {
            (0..frames).map(frame_c).collect()
        } else {
            let per = frames.div_ceil(threads);
            std::thread::scope(|sc| {
                let parts: Vec<_> = (0..frames).step_by(per).map(|t0| {
                    let frame_c = &frame_c;
                    sc.spawn(move || (t0..(t0 + per).min(frames)).map(frame_c).collect::<Vec<_>>())
                }).collect();
                parts.into_iter().flat_map(|h| h.join().unwrap()).collect()
            })
        };
        let mut y_wm = istft(&frames_c, self.n_fft, self.hop);
        y_wm.truncate(y_wm.len() - padding);
        let back = (power / self.average_energy).sqrt();
        for v in y_wm.iter_mut() {
            *v *= back;
        }
        let mut out = resample(&y_wm, self.sr, rate);
        out.truncate(audio.len());
        Ok(out)
    }

    pub fn release(&mut self) {
        self.pool.clear();
    }
}

/// Threads for the per-bin loops (atan2 / sin / cos dominate): a few for long audio, none for short.
fn worker_threads(work: usize) -> usize {
    if work < 200_000 {
        return 1;
    }
    crate::audio::cpu_threads()
}
