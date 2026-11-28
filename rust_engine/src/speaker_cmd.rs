//! Command line for speaker_make:
//!   kataribe-rs make-speaker <plans> <out.speaker.safetensors> [--tokens N] [--seconds S] [--no-trim]
//!                            [--watermark 0|1] [--dump-state <file.safetensors>] (<audio file> | <folder> | @list.txt)...
//!   kataribe-rs mix <job.json> <out.speaker.safetensors>     (checks against speaker_mix.py / tts_cli.py)
use crate::pipeline::Pipeline;
use crate::speaker_make::{self, MakeOptions, SPEAKER_DIM};
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

const AUDIO_EXTS: [&str; 6] = ["wav", "flac", "ogg", "mp3", "m4a", "opus"];

fn read_embedding(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let st = safetensors::SafeTensors::deserialize(&bytes)?;
    let t = st.tensor("speaker_embedding")?;
    let d = t.data();
    Ok(match t.dtype() {
        safetensors::Dtype::BF16 => d.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        safetensors::Dtype::F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        x => bail!("unsupported dtype {x:?}"),
    })
}

fn audio_files(arg: &str, out: &mut Vec<PathBuf>) -> Result<()> {
    if let Some(list) = arg.strip_prefix('@') {
        for line in std::fs::read_to_string(list)?.lines().map(str::trim).filter(|l| !l.is_empty()) {
            out.push(PathBuf::from(line));
        }
        return Ok(());
    }
    let p = PathBuf::from(arg);
    if p.is_dir() {
        // a folder: every audio file below it, in a stable order spread over the folder
        let mut found = Vec::new();
        let mut stack = vec![p];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d)?.flatten() {
                let q = e.path();
                if q.is_dir() {
                    stack.push(q);
                } else if q.extension().map(|x| AUDIO_EXTS.contains(&x.to_string_lossy().to_lowercase().as_str())).unwrap_or(false) {
                    found.push(q);
                }
            }
        }
        found.sort();
        let names: Vec<String> = found.iter().map(|q| q.file_name().unwrap().to_string_lossy().into_owned()).collect();
        for i in speaker_make::spread_order(&names) {
            out.push(found[i].clone());
        }
    } else {
        out.push(p);
    }
    Ok(())
}

pub fn run(args: &[String], dit: &Path, codec: &Path) -> Result<()> {
    match args[0].as_str() {
        "make-speaker" => {
            let plans = PathBuf::from(args.get(1).context("make-speaker <plans> <out> [options] <audio>...")?);
            let out = PathBuf::from(args.get(2).context("output .speaker.safetensors")?);
            let mut opt = MakeOptions::default();
            let mut watermark = true;
            let mut dump: Option<PathBuf> = None;
            let mut files = Vec::new();
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--tokens" => { opt.tokens = args[i + 1].parse()?; i += 1; }
                    "--seconds" => { opt.max_seconds = args[i + 1].parse()?; i += 1; }
                    "--no-trim" => opt.trim = false,
                    "--watermark" => { watermark = args[i + 1] != "0"; i += 1; }
                    "--dump-state" => { dump = Some(PathBuf::from(&args[i + 1])); i += 1; }
                    a => audio_files(a, &mut files)?,
                }
                i += 1;
            }
            if files.is_empty() {
                bail!("no audio given");
            }
            let t = Instant::now();
            let mut p = Pipeline::load(&plans, dit, codec)?;
            let load_s = t.elapsed().as_secs_f64();
            // read only as many files as the seconds need (about 3 s each is plenty for the estimate below)
            let t = Instant::now();
            let mut clips = Vec::new();
            let mut approx = 0f64;
            for f in &files {
                if approx >= opt.max_seconds * 1.5 + 10.0 {
                    break;
                }
                let raw = std::fs::read(f).with_context(|| format!("reading {}", f.display()))?;
                approx += (raw.len() as f64 / 96_000.0).max(0.5); // ~48k 16-bit mono
                clips.push((f.to_string_lossy().into_owned(), raw));
            }
            let read_ms = t.elapsed().as_secs_f64() * 1e3;
            let made = speaker_make::make_from_clips(&mut p, &clips, &opt)?;
            // a second run of the same clips: the speed without the plans' first-use cost
            let t = Instant::now();
            let again = speaker_make::make_from_clips(&mut p, &clips, &opt)?;
            let warm_ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(again.embedding.len(), made.embedding.len());
            let mut meta: HashMap<String, String> = [
                ("trainer", "kataribe-rs speaker_make v1".to_string()), ("init", "zeroshot".into()), ("steps", "0".into()),
                ("tokens", made.tokens.to_string()), ("source", "audio".into()), ("seconds", format!("{:.2}", made.seconds)),
                ("watermark", if watermark { "1" } else { "0" }.into()),
            ].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
            meta.retain(|_, v| !v.is_empty());
            speaker_make::save_speaker(&out, &made.embedding, false, meta)?;
            if let Some(d) = dump {
                // the whole state (1 + frames/4 tokens) of the same audio, for comparing with PyTorch
                let mut lat = Vec::new();
                for (_, raw) in &clips {
                    let (ch, rate) = crate::audio::decode_audio(raw)?;
                    let n = ch[0].len();
                    let mono: Vec<f32> = (0..n).map(|k| ch.iter().map(|c| c[k]).sum::<f32>() / ch.len() as f32).collect();
                    let (a, b) = if opt.trim { speaker_make::trim_silence(&mono, rate, 0.05, -40.0) } else { (0, n) };
                    if ((b - a) as f64) < 0.5 * rate as f64 {
                        continue;
                    }
                    lat.extend(p.encode_audio(&[mono[a..b].to_vec()], rate)?);
                    if lat.len() / 32 >= (opt.max_seconds * 25.0).ceil() as usize {
                        break;
                    }
                }
                let state = p.speaker_state(&lat, if opt.tokens == 0 { (speaker_make::MAX_TOKENS - 1) * p.speaker_patch() } else { usize::MAX })?;
                let lb: Vec<u8> = lat.iter().flat_map(|v| v.to_le_bytes()).collect();
                let sb: Vec<u8> = state.iter().flat_map(|v| v.to_le_bytes()).collect();
                safetensors::serialize_to_file([
                    ("latent", safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![lat.len() / 32, 32], &lb)?),
                    ("state", safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![state.len() / SPEAKER_DIM, SPEAKER_DIM], &sb)?),
                ], None, &d)?;
            }
            let used: Vec<&String> = clips.iter().map(|(n, _)| n).collect();
            let record = serde_json::json!({
                "out": out, "tokens": made.tokens, "seconds": made.seconds, "clips_used": made.clips_used,
                "clips_skipped": made.clips_skipped, "clips_read": used, "max_seconds": opt.max_seconds, "trim": opt.trim,
                "load_s": load_s, "read_ms": read_ms, "first": {"encode_ms": made.encode_ms, "speaker_ms": made.speaker_ms},
                "warm": {"encode_ms": again.encode_ms, "speaker_ms": again.speaker_ms, "total_ms": warm_ms},
                "same_twice": again.embedding == made.embedding,
            });
            std::fs::write(out.with_extension("json"), serde_json::to_vec_pretty(&record)?)?;
            println!("{}", serde_json::to_string(&record)?);
        }
        "mix" => {
            // job: {"kind": "tokens", "tokens": [[{"speaker", "strength"}] x16], "files": {name: path}}
            //   or {"kind": "line", "base": path|null, "base_strength": s, "additional": [[path, s], ...]}
            let job: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&args[1])?)?;
            let out = PathBuf::from(&args[2]);
            let (tensor, bf16) = if job["kind"] == "tokens" {
                let files: HashMap<String, PathBuf> = serde_json::from_value(job["files"].clone())?;
                let tokens: Vec<Vec<(String, f64)>> = job["tokens"].as_array().unwrap().iter().map(|t| {
                    t.as_array().unwrap().iter().map(|e| (e["speaker"].as_str().unwrap().to_string(), e["strength"].as_f64().unwrap())).collect()
                }).collect();
                (speaker_make::compose_mix(&tokens, &mut |n: &str| read_embedding(files.get(n).context("unknown speaker")?))?, false)
            } else {
                let base = match job["base"].as_str() {
                    Some(p) => Some((read_embedding(Path::new(p))?, job["base_strength"].as_f64().unwrap())),
                    None => None,
                };
                let mut add = Vec::new();
                for a in job["additional"].as_array().unwrap() {
                    add.push((read_embedding(Path::new(a[0].as_str().unwrap()))?, a[1].as_f64().unwrap()));
                }
                (speaker_make::line_mix(base, &add).context("all strengths are 0")?, true)
            };
            speaker_make::save_speaker(&out, &tensor, bf16, HashMap::new())?;
            println!("wrote {} ({} tokens, {})", out.display(), tensor.len() / SPEAKER_DIM, if bf16 { "bf16" } else { "f32" });
        }
        _ => bail!("unknown speaker command"),
    }
    Ok(())
}
