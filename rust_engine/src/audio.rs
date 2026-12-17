//! Signal processing that the Python path does with torch/torchaudio: sinc resampling
//! (torchaudio.functional.resample, sinc_interp_hann, width 6, rolloff 0.99, float32 kernel),
//! and torch.stft / torch.istft (hann window, center=True with reflect padding, onesided).
use realfft::RealFftPlanner;
use realfft::num_complex::Complex32;

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// torchaudio.functional.resample(x, orig, new) for one channel.
pub fn resample(x: &[f32], orig: u32, new: u32) -> Vec<f32> {
    if orig == new {
        return x.to_vec();
    }
    let g = gcd(orig, new);
    let (of, nf) = ((orig / g) as i64, (new / g) as i64);
    let lowpass_width = 6.0f32;
    let base = (of.min(nf) as f32) * 0.99f32;
    let width = ((lowpass_width as f64) * of as f64 / base as f64).ceil() as i64;
    // kernel (nf, 2*width + of) in float32, as _get_sinc_resample_kernel with dtype=float32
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
    // pad (width, width + of), conv1d with stride `of`
    let len = x.len() as i64;
    let padded_len = len + 2 * width + of;
    let frames = ((padded_len - taps as i64) / of + 1).max(0) as usize;
    let target = ((nf as f64 * len as f64) / of as f64).ceil() as usize;
    let mut padded = vec![0f32; padded_len as usize];
    padded[width as usize..(width + len) as usize].copy_from_slice(x);
    // All nf output phases of one frame at once, each accumulated over k in the same order as the plain
    // loop `acc += w * x[k]` (separate multiply and add, no FMA), so every sample is bit-identical; the
    // phases are independent, which lets the compiler vectorise across them instead of waiting on one sum.
    let nf = nf as usize;
    let mut kernel_t = vec![0f32; taps * nf];
    for j in 0..nf {
        for k in 0..taps {
            kernel_t[k * nf + j] = kernel[j * taps + k];
        }
    }
    let of = of as usize;
    let mut out = vec![0f32; frames * nf];
    let run = |first: usize, dst: &mut [f32]| {
        for (fi, acc) in dst.chunks_exact_mut(nf).enumerate() {
            let window = &padded[(first + fi) * of..(first + fi) * of + taps];
            for (row, &xv) in kernel_t.chunks_exact(nf).zip(window) {
                for (a, &w) in acc.iter_mut().zip(row) {
                    *a += w * xv;
                }
            }
        }
    };
    // long inputs: split the frames over a few threads (each sample is computed the same way)
    let threads = if frames * nf * taps > 4_000_000 { cpu_threads() } else { 1 };
    if threads <= 1 {
        run(0, &mut out);
    } else {
        let per = frames.div_ceil(threads);
        std::thread::scope(|sc| {
            for (i, dst) in out.chunks_mut(per * nf).enumerate() {
                let run = &run;
                sc.spawn(move || run(i * per, dst));
            }
        });
    }
    out.truncate(target);
    out
}

/// Threads for the CPU signal processing of long audio (resampling, the watermark's per-bin loops):
/// up to 4, or KATARIBE_CPU_THREADS. Each sample is computed the same way whatever the count.
pub fn cpu_threads() -> usize {
    let n = std::env::var("KATARIBE_CPU_THREADS").ok().and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(4));
    n.max(1)
}

fn hann_periodic(n: usize) -> Vec<f32> {
    // torch.hann_window(n) (periodic): 0.5 - 0.5 cos(2 pi k / n)
    (0..n).map(|k| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / n as f64).cos()) as f32).collect()
}

/// torch.stft(x, n_fft, hop, n_fft, hann, center=True, pad_mode="reflect", return_complex) -> (F, T) frames
pub fn stft(x: &[f32], n_fft: usize, hop: usize) -> (Vec<Vec<Complex32>>, usize) {
    let pad = n_fft / 2;
    let n = x.len();
    let reflect = |i: i64| -> f32 {
        let mut i = i - pad as i64;
        if i < 0 {
            i = -i;
        }
        if i >= n as i64 {
            i = 2 * (n as i64 - 1) - i;
        }
        x[i as usize]
    };
    let total = n + 2 * pad;
    let frames = 1 + (total - n_fft) / hop;
    let window = hann_periodic(n_fft);
    let mut planner = RealFftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut input = fft.make_input_vec();
    let mut spectrum = fft.make_output_vec();
    let mut out = Vec::with_capacity(frames);
    for t in 0..frames {
        for k in 0..n_fft {
            input[k] = reflect((t * hop + k) as i64) * window[k];
        }
        fft.process(&mut input, &mut spectrum).unwrap();
        out.push(spectrum.clone());
    }
    (out, frames)
}

/// torch.istft(spec, n_fft, hop, n_fft, hann, center=True) with length None: hop * (T - 1) samples.
pub fn istft(frames: &[Vec<Complex32>], n_fft: usize, hop: usize) -> Vec<f32> {
    let t = frames.len();
    let window = hann_periodic(n_fft);
    let total = n_fft + hop * (t - 1);
    let mut y = vec![0f32; total];
    let mut env = vec![0f32; total];
    let mut planner = RealFftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(n_fft);
    let mut spec = ifft.make_input_vec();
    let mut out = ifft.make_output_vec();
    for (i, f) in frames.iter().enumerate() {
        spec.copy_from_slice(f);
        // irfft ignores the imaginary parts of the DC and Nyquist bins
        spec[0].im = 0.0;
        let last = spec.len() - 1;
        spec[last].im = 0.0;
        ifft.process(&mut spec, &mut out).unwrap();
        for k in 0..n_fft {
            let v = out[k] / n_fft as f32; // irfft "backward" normalisation
            y[i * hop + k] += v * window[k];
            env[i * hop + k] += window[k] * window[k];
        }
    }
    let pad = n_fft / 2;
    (pad..total - pad).map(|i| if env[i] > 1e-11 { y[i] / env[i] } else { y[i] }).collect()
}

// ------------------------------------------------------------------ loudness (audiotools / pyloudnorm)

/// pyloudnorm's K-weighting stages (high shelf 1500 Hz +4 dB, high pass 38 Hz), normalised by a0.
pub fn k_weighting(rate: f64) -> [([f64; 3], [f64; 3]); 2] {
    let shelf = {
        let (g, q, fc) = (4.0f64, 1.0 / 2f64.sqrt(), 1500.0f64);
        let a = 10f64.powf(g / 40.0);
        let w0 = 2.0 * std::f64::consts::PI * (fc / rate);
        let alpha = w0.sin() / (2.0 * q);
        let c = w0.cos();
        let b0 = a * ((a + 1.0) + (a - 1.0) * c + 2.0 * a.sqrt() * alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * c);
        let b2 = a * ((a + 1.0) + (a - 1.0) * c - 2.0 * a.sqrt() * alpha);
        let a0 = (a + 1.0) - (a - 1.0) * c + 2.0 * a.sqrt() * alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * c);
        let a2 = (a + 1.0) - (a - 1.0) * c - 2.0 * a.sqrt() * alpha;
        ([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0])
    };
    let high_pass = {
        let (q, fc) = (0.5f64, 38.0f64);
        let w0 = 2.0 * std::f64::consts::PI * (fc / rate);
        let alpha = w0.sin() / (2.0 * q);
        let c = w0.cos();
        let (b0, b1, b2) = ((1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0);
        let (a0, a1, a2) = (1.0 + alpha, -2.0 * c, 1.0 - alpha);
        ([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0])
    };
    [shelf, high_pass]
}

/// torchaudio.functional.lfilter(clamp=False) for a biquad in float32.
fn lfilter(x: &[f32], b: [f64; 3], a: [f64; 3]) -> Vec<f32> {
    let (b0, b1, b2) = (b[0] as f32, b[1] as f32, b[2] as f32);
    let (a1, a2) = (a[1] as f32, a[2] as f32);
    let mut y = vec![0f32; x.len()];
    for i in 0..x.len() {
        let xm1 = if i >= 1 { x[i - 1] } else { 0.0 };
        let xm2 = if i >= 2 { x[i - 2] } else { 0.0 };
        let ym1 = if i >= 1 { y[i - 1] } else { 0.0 };
        let ym2 = if i >= 2 { y[i - 2] } else { 0.0 };
        let fir = b2 * xm2 + b1 * xm1 + b0 * x[i];
        y[i] = fir - (a2 * ym2 + a1 * ym1);
    }
    y
}

/// audiotools AudioSignal.loudness(): integrated loudness (BS.1770, 400 ms blocks, 75 % overlap,
/// -70 LUFS absolute and -10 LU relative gates), padded to 0.5 s, floored at -70.
pub fn loudness(x: &[f32], rate: u32) -> f32 {
    let mut data = x.to_vec();
    let min_len = (0.5 * rate as f64) as usize;
    if data.len() < min_len {
        data.resize(min_len, 0.0);
    }
    for (b, a) in k_weighting(rate as f64) {
        data = lfilter(&data, b, a); // passband gain 1.0 for both stages
    }
    let kernel = (0.4 * rate as f64) as usize;
    let stride = (0.4 * rate as f64 * 0.25) as usize;
    let n_frames = ((data.len().max(kernel) - kernel) as f64 / stride as f64).ceil() as usize + 1;
    let tgt = (n_frames - 1) * stride + kernel;
    data.resize(tgt, 0.0);
    let z: Vec<f32> = (0..n_frames).map(|f| {
        let s: f32 = data[f * stride..f * stride + kernel].iter().map(|v| v * v).sum();
        (1.0 / (0.4 * rate as f32)) * s
    }).collect();
    let l: Vec<f32> = z.iter().map(|&v| -0.691 + 10.0 * v.log10()).collect();
    let gated = |thr: &dyn Fn(f32) -> bool| -> f32 {
        let (mut sum, mut n) = (0f32, 0usize);
        for (zi, li) in z.iter().zip(&l) {
            if thr(*li) {
                sum += zi;
                n += 1;
            }
        }
        sum / n as f32
    };
    let abs_avg = gated(&|li| li > -70.0);
    let gamma_r = -0.691 + 10.0 * abs_avg.log10() - 10.0;
    let mut avg = gated(&|li| li > -70.0 && li > gamma_r);
    if avg.is_nan() {
        avg = 0.0;
    }
    let lufs = -0.691 + 10.0 * avg.log10();
    lufs.max(-70.0)
}

/// codec._normalize_loudness(target) + ensure_max_of_audio()
pub fn normalize_loudness(x: &[f32], rate: u32, target_db: f32) -> Vec<f32> {
    let gain_factor = (10f32).ln() / 20.0;
    let gain = ((target_db - loudness(x, rate)) * gain_factor).exp();
    let mut y: Vec<f32> = x.iter().map(|v| v * gain).collect();
    let peak = y.iter().fold(0f32, |m, v| m.max(v.abs()));
    if peak > 1.0 {
        let g = 1.0 / peak;
        for v in y.iter_mut() {
            *v *= g;
        }
    }
    y
}

/// Decode an audio file (wav, flac, mp3, ogg/vorbis, m4a/aac) to (channels of f32 samples, rate).
/// Input sample rates the resampler takes: not 0 (symphonia panics, resample divides by it) and not one whose
/// polyphase kernel with 48 kHz is huge ((48000/g) x (rate/g) floats: 47,999 Hz would need 9.2 GB).
pub fn check_rate(rate: u32) -> anyhow::Result<()> {
    fn gcd(a: u64, b: u64) -> u64 { if b == 0 { a } else { gcd(b, a % b) } }
    let g = gcd(rate as u64, 48000).max(1);
    if rate == 0 || rate > 384_000 || (48000 / g) * (rate as u64 / g) > 20_000_000 {
        anyhow::bail!("対応していないサンプリングレートです（{rate} Hz）");
    }
    Ok(())
}

/// The fmt chunk's sample rate of a RIFF/WAVE file (walks the chunks), if it is one.
fn wav_header_rate(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        if &bytes[pos..pos + 4] == b"fmt " {
            return bytes.get(pos + 12..pos + 16).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        }
        pos = pos.checked_add(8 + size + (size & 1))?;
    }
    None
}

pub fn decode_audio(bytes: &[u8]) -> anyhow::Result<(Vec<Vec<f32>>, u32)> {
    // symphonia 0.5 panics on a WAV whose fmt chunk says 0 Hz (TimeBase::new(1, 0)): refuse it before probing
    if let Some(rate) = wav_header_rate(bytes) {
        check_rate(rate)?;
    }
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::DecoderOptions;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;
    let mss = MediaSourceStream::new(Box::new(std::io::Cursor::new(bytes.to_vec())), Default::default());
    let probed = symphonia::default::get_probe().format(&Hint::new(), mss, &FormatOptions::default(), &MetadataOptions::default())?;
    let mut format = probed.format;
    let track = format.default_track().ok_or_else(|| anyhow::anyhow!("no audio track"))?.clone();
    let rate = track.codec_params.sample_rate.ok_or_else(|| anyhow::anyhow!("unknown sample rate"))?;
    let mut decoder = symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;
    let mut channels: Vec<Vec<f32>> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(_)) => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != track.id {
            continue;
        }
        let decoded = decoder.decode(&packet)?;
        let spec = *decoded.spec();
        let ch = spec.channels.count();
        if channels.is_empty() {
            channels = vec![Vec::new(); ch];
        }
        let mut buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        buf.copy_interleaved_ref(decoded);
        for (i, v) in buf.samples().iter().enumerate() {
            channels[i % ch].push(*v);
        }
    }
    if channels.is_empty() || channels[0].is_empty() {
        anyhow::bail!("the audio has no samples");
    }
    Ok((channels, rate))
}

// ------------------------------------------------------------------ fast PCM-16 WAV (libsndfile exact)

/// Convert one float32 sample to int16 matching libsndfile / soundfile PCM_16 bit-for-bit
/// (mirrors Python wrapper/tts_cli.py::float_to_pcm16).
#[inline]
pub fn float_to_pcm16_sample(s: f32) -> i16 {
    let v = ((s * 2_147_483_648.0f32).round_ties_even() * (1.0f32 / 65536.0f32)).floor();
    if v.is_nan() {
        i16::MIN
    } else {
        v.clamp(-32768.0, 32767.0) as i16
    }
}

/// Convert float32 waveform to PCM-16 samples (libsndfile exact).
pub fn pcm16(audio: &[f32]) -> Vec<i16> {
    audio.iter().map(|&s| float_to_pcm16_sample(s)).collect()
}

fn push_mono_wav_header(out: &mut Vec<u8>, data_len: u32, rate: u32) {
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32.wrapping_add(data_len)).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
}

/// Mono 16-bit PCM WAV bytes from already-quantized int16 samples (single bulk copy on little-endian).
pub fn wav_from_pcm(pcm: &[i16], rate: u32) -> Vec<u8> {
    let data_len = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + pcm.len() * 2);
    push_mono_wav_header(&mut out, data_len, rate);
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe { std::slice::from_raw_parts(pcm.as_ptr() as *const u8, pcm.len() * 2) };
        out.extend_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in pcm {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Mono 16-bit PCM WAV bytes directly from float32 audio without an intermediate Vec<i16>.
pub fn pcm16_wav_bytes(audio: &[f32], rate: u32) -> Vec<u8> {
    let data_len = (audio.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + audio.len() * 2);
    push_mono_wav_header(&mut out, data_len, rate);
    for &s in audio {
        out.extend_from_slice(&float_to_pcm16_sample(s).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod fast_wav_tests {
    use super::*;

    #[test]
    fn float_to_pcm16_matches_libsndfile_edges() {
        assert_eq!(float_to_pcm16_sample(0.0), 0);
        assert_eq!(float_to_pcm16_sample(-0.0), 0);
        assert_eq!(float_to_pcm16_sample(1.0), 32767);
        assert_eq!(float_to_pcm16_sample(1.5), 32767);
        assert_eq!(float_to_pcm16_sample(-1.0), -32768);
        assert_eq!(float_to_pcm16_sample(-1.5), -32768);
        assert_eq!(float_to_pcm16_sample(f32::NAN), -32768);
        assert_eq!(float_to_pcm16_sample(f32::INFINITY), 32767);
        assert_eq!(float_to_pcm16_sample(f32::NEG_INFINITY), -32768);
        assert_eq!(float_to_pcm16_sample(32767.0 / 32768.0), 32767);
        assert_eq!(float_to_pcm16_sample(-0.5 / 32768.0), -1);
    }

    #[test]
    fn wav_bytes_matches_wav_from_pcm_and_header() {
        let x: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.03).sin() * 0.8).collect();
        let a = pcm16_wav_bytes(&x, 48000);
        let b = wav_from_pcm(&pcm16(&x), 48000);
        assert_eq!(a, b);
        assert_eq!(a.len(), 44 + x.len() * 2);
        assert_eq!(&a[0..4], b"RIFF");
        assert_eq!(&a[8..16], b"WAVEfmt ");
        assert_eq!(&a[36..40], b"data");
    }
}
