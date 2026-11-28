//! Reference audio -> latent (DACVAECodec.encode_waveform with deterministic_encode), for reference
//! audio (normalize -16 LUFS, ensure_max) and for re-encoding a previous line this run did not make
//! (context_latents.context_latent: last ENCODE_TAIL_SECONDS, no normalisation).
use crate::audio::{normalize_loudness, resample};
use crate::gpu::{Gpu, Pool, as_bytes, from_bytes};
use crate::model::Model;
use anyhow::{Result, bail};
use std::path::Path;

pub const SAMPLE_RATE: u32 = 48000;
pub const HOP: usize = 1920;

pub struct CodecEncoder {
    plan: Model,
    pool: Pool,
}

impl CodecEncoder {
    pub fn load(plans: &Path) -> Result<Self> {
        Ok(CodecEncoder { plan: Model::load_stem(plans, "codec_encoder")?, pool: Pool::default() })
    }

    /// channels at `rate` -> latent (frames, 32) as f32
    pub fn encode(&mut self, gpu: &Gpu, channels: &[Vec<f32>], rate: u32, normalize_db: Option<f32>, ensure_max: bool,
                  scratch: &mut Pool) -> Result<Vec<f32>> {
        let n = channels[0].len();
        let mono: Vec<f32> = if channels.len() == 1 {
            channels[0].clone()
        } else {
            (0..n).map(|i| channels.iter().map(|c| c[i]).sum::<f32>() / channels.len() as f32).collect()
        };
        crate::audio::check_rate(rate)?;
        let mut wav = if rate != SAMPLE_RATE { resample(&mono, rate, SAMPLE_RATE) } else { mono };
        if let Some(db) = normalize_db {
            wav = normalize_loudness(&wav, SAMPLE_RATE, db);
        } else if ensure_max {
            let peak = wav.iter().fold(0f32, |m, v| m.max(v.abs()));
            if peak.is_finite() && peak > 1.0 {
                for v in wav.iter_mut() {
                    *v /= peak;
                }
            }
        }
        if wav.is_empty() {
            bail!("reference audio is empty");
        }
        // DACVAE._pad: reflect-pad the end to a multiple of the hop
        let rem = wav.len() % HOP;
        if rem != 0 {
            let need = HOP - rem;
            let len = wav.len();
            if need >= len {
                bail!("reference audio is too short");
            }
            for k in 0..need {
                wav.push(wav[len - 2 - k]);
            }
        }
        let ib = self.pool.get(gpu, "wav", wav.len() * 4)?;
        gpu.write(ib, as_bytes(&wav))?;
        let ip = ib.ptr(gpu);
        let outs = self.plan.run(gpu, &[("wav", vec![1, 1, wav.len() as i64], ip)], &mut self.pool, "", scratch)?;
        let (_, shape, op) = &outs[0];
        let bytes = shape.iter().product::<i64>() as usize * 4;
        Ok(from_bytes(&gpu.read_raw(*op, bytes)?))
    }

    pub fn release(&mut self) {
        self.pool.clear();
    }
}
