mod asr_timeline;
mod audio;
mod backend;
mod bench;
mod build;
mod engine;
mod fetch_trt;
mod gpu;
mod length_check;
mod model;
mod ort_backend;
mod pipeline;
mod reference;
mod replay;
mod rng;
mod speaker_cmd;
mod speaker_make;
pub mod synth_cmd;
mod tensors;
mod trt;
mod v5;
mod v5_check;
mod watermark;
#[cfg(feature = "server")]
mod server;
#[cfg(feature = "server")]
mod v5_front;

use anyhow::Result;
use std::path::PathBuf;

/// The kataribe folder (venv, model caches, speakers, irodori-tts): KATARIBE_HOME, else the nearest folder
/// holding irodori-tts/ above the exe, else above this crate (work/rust_engine or a checkout's rust_engine/).
pub fn kataribe_home() -> PathBuf {
    if let Some(p) = std::env::var_os("KATARIBE_HOME") {
        return PathBuf::from(p);
    }
    let starts = [std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())),
                  Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")))];
    for mut d in starts.into_iter().flatten() {
        loop {
            if d.join("irodori-tts").is_dir() {
                return d;
            }
            if !d.pop() {
                break;
            }
        }
    }
    PathBuf::from(".")
}

/// Engine version (the editor reads it from /irodori/backend and from `version`).
pub const ENGINE_VERSION: &str = "0.1.3";
/// Compatibility with main's editor / text preprocessing / API (GET /irodori/backend "compat").
/// Raise it by hand whenever this engine catches up with a change in main.
pub const ENGINE_COMPAT: u32 = 1;
/// Format of the plans: input/output binding names and the model.json layout (`plan_format` in model.json and the
/// plans' common json). Raise it whenever a change makes older plans unusable; a missing value counts as 1.
pub const PLAN_FORMAT: u32 = 1;

/// Where nvinfer_11.dll is looked for, in order: KATARIBE_NVINFER, the Python side's TensorRT (shared, so it is
/// not kept twice), the engine's own copy (`fetch-trt` puts it there), and `trt\` next to the exe.
pub fn nvinfer_candidates() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(p) = std::env::var_os("KATARIBE_NVINFER") {
        v.push(PathBuf::from(p));
    }
    let home = kataribe_home();
    v.push(home.join(r".local\venv\Lib\site-packages\tensorrt_libs\nvinfer_11.dll"));
    v.push(home.join(r".local\rust-engine\trt\nvinfer_11.dll"));
    if let Some(d) = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())) {
        v.push(d.join("trt").join("nvinfer_11.dll"));
    }
    let mut seen = Vec::new();
    v.retain(|p| { let k = p.to_string_lossy().to_lowercase(); let new = !seen.contains(&k); seen.push(k); new });
    v
}

/// The first existing candidate (the first candidate when none exists; `trt::init` then explains).
pub fn nvinfer_dll() -> PathBuf {
    let c = nvinfer_candidates();
    c.iter().find(|p| p.exists()).or(c.first()).cloned().unwrap_or_default()
}

/// Debug console (like the Python editor engine's debug mode): KATARIBE_DEBUG=1 or IRODORI_DEBUG=1.
/// Prints per-line timings, the access log and VRAM use; nothing changes when it is off.
pub fn debug_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| ["KATARIBE_DEBUG", "IRODORI_DEBUG"].iter().any(|k| {
        std::env::var(k).map(|v| !matches!(v.trim().to_lowercase().as_str(), "" | "0" | "false" | "no")).unwrap_or(false)
    }))
}

/// Where check commands write their WAVs: KATARIBE_OUT_DIR if set (keeps capture folders read-only), else `default`.
pub fn out_dir(default: &std::path::Path) -> PathBuf {
    match std::env::var_os("KATARIBE_OUT_DIR") {
        Some(d) => {
            let d = PathBuf::from(d);
            let _ = std::fs::create_dir_all(&d);
            d
        }
        None => default.to_path_buf(),
    }
}

fn default_dit() -> PathBuf {
    if let Some(p) = std::env::var_os("KATARIBE_DIT_PLAN") {
        return PathBuf::from(p);
    }
    kataribe_home().join(r".cache\trt\638b83788e4bc84becf6f8cefafc2c809346af10f487a7ff1660d54b5c1e9a63\fallback_adaln.plan")
}

/// `<box>\.local\rust-engine`: where the engine's own exe, plans, trt and tokenizer live.
pub fn rust_dir() -> PathBuf {
    kataribe_home().join(r".local\rust-engine")
}

/// Default 48 kHz DACVAE decoder variant (matches Python wrapper/codec_decoder.py): the full one, since the
/// distilled ones lose the top band on high voices.
pub const DEFAULT_CODEC_DECODER: &str = "full";
pub const CODEC_DECODER_CHOICES: [&str; 3] = ["w768-48k", "w384-48k", "full"];

/// Validate and normalize a codec decoder variant name ("w768-48k", "w384-48k", "full", or "orig" -> "full").
pub fn normalize_codec_decoder(raw: Option<&str>) -> Result<&'static str> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(DEFAULT_CODEC_DECODER);
    };
    match s.to_lowercase().as_str() {
        "w768-48k" => Ok("w768-48k"),
        "w384-48k" => Ok("w384-48k"),
        "full" | "orig" => Ok("full"),
        _ => anyhow::bail!(
            "codec_decoder は {} のいずれかを指定してください（受け取った値: {:?}）",
            CODEC_DECODER_CHOICES.join(", "),
            s
        ),
    }
}

/// Active codec decoder variant from environment (KATARIBE_CODEC_DECODER / IRODORI_CODEC_DECODER), else default.
pub fn codec_decoder_env() -> String {
    for key in ["KATARIBE_CODEC_DECODER", "IRODORI_CODEC_DECODER"] {
        if let Ok(v) = std::env::var(key) {
            if let Ok(norm) = normalize_codec_decoder(Some(&v)) {
                return norm.to_string();
            }
        }
    }
    DEFAULT_CODEC_DECODER.to_string()
}

/// Plan/ONNX filename stem for a normalized codec decoder variant.
pub fn codec_plan_stem(variant: &str) -> &'static str {
    match variant {
        "w768-48k" => "codec_decoder_w768_48k",
        "w384-48k" => "codec_decoder_w384_48k",
        _ => "codec_decoder",
    }
}

/// Inspect `<cache>/trt-codec/*/ready.json` and return the best cached `codec_fp16.plan` for `variant`.
/// Prefers `precision == "fp16_2d_o5"` (the 2-D level-5 export) over the older 1-D plans, then newest mtime.
/// Plans of another TensorRT version than this engine's are skipped.
fn search_python_trt_codec_cache(cache_dir: &std::path::Path, variant: &str) -> Option<PathBuf> {
    search_python_trt_codec_cache_ranked(cache_dir, variant).map(|(_, p)| p)
}

/// `search_python_trt_codec_cache` with the rank of the plan found (2 = the 2-D level-5 export).
fn search_python_trt_codec_cache_ranked(cache_dir: &std::path::Path, variant: &str) -> Option<(u8, PathBuf)> {
    let rd = std::fs::read_dir(cache_dir).ok()?;
    let mut best: Option<(u8, std::time::SystemTime, PathBuf)> = None;
    for entry in rd.flatten() {
        let dir = entry.path();
        let plan = dir.join("codec_fp16.plan");
        if !plan.is_file() {
            continue;
        }
        let ready = dir.join("ready.json");
        let Ok(raw) = std::fs::read_to_string(&ready) else { continue };
        let Ok(meta) = serde_json::from_str::<serde_json::Value>(&raw) else { continue };
        let id = meta.get("identity").unwrap_or(&meta);
        let entry_variant = id.get("variant").and_then(|v| v.as_str()).unwrap_or("full");
        let entry_variant = if entry_variant.is_empty() { "full" } else { entry_variant };
        if entry_variant != variant {
            continue;
        }
        if id.get("trt").and_then(|v| v.as_str()).is_some_and(|t| t != fetch_trt::TRT_VERSION) {
            continue; // a plan of another TensorRT does not load here
        }
        let precision = id.get("precision").and_then(|v| v.as_str()).unwrap_or("");
        let rank: u8 = if precision == "fp16_2d_o5" { 2 } else { 1 };
        let mtime = std::fs::metadata(&plan).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
        let better = match &best {
            None => true,
            Some((r, t, _)) => (rank, mtime) > (*r, *t),
        };
        if better {
            best = Some((rank, mtime, plan));
        }
    }
    best.map(|(r, _, p)| (r, p))
}

/// The codec decoder plan for `variant` ("w768-48k" | "w384-48k" | "full"):
/// 1. KATARIBE_CODEC_PLAN (explicit override)
/// 2. `<plans>/<stem>.plan`, `<box>\.local\rust-engine\plans\<stem>.plan`
/// 3. Python engine cache (`.cache\trt-codec\*\codec_fp16.plan`) matching `variant` (preferring `fp16_2d_o5`)
/// 4. If `variant != "full"` has no local plan/ONNX/cache, falls back to existing full `codec_decoder.plan` / cache.
pub fn codec_search_variant(plans: Option<&std::path::Path>, variant: &str) -> PathBuf {
    if let Some(p) = std::env::var_os("KATARIBE_CODEC_PLAN") {
        return PathBuf::from(p);
    }
    let variant = normalize_codec_decoder(Some(variant)).unwrap_or(DEFAULT_CODEC_DECODER);
    let stem = codec_plan_stem(variant);
    let cache = std::env::var_os("KATARIBE_CACHE_DIR").map(PathBuf::from).unwrap_or_else(|| kataribe_home().join(".cache")).join("trt-codec");
    // The full codec plan of an install made before the 2-D export (trt_codec.FULL_PRECISION) is 1-D and ~1.3x
    // slower; the 2-D one the Python engine built for this GPU gives the same audio, so it goes first.
    if variant == "full" {
        if let Some((2, found)) = search_python_trt_codec_cache_ranked(&cache, variant) {
            return found;
        }
    }
    let mut c: Vec<PathBuf> = Vec::new();
    if let Some(p) = plans {
        c.push(p.join(format!("{stem}.plan")));
    }
    c.push(rust_dir().join("plans").join(format!("{stem}.plan")));
    if let Some(found) = c.iter().find(|p| p.exists()) {
        return found.clone();
    }
    if let Some(found) = search_python_trt_codec_cache(&cache, variant) {
        return found;
    }
    // If ONNX for this variant exists locally, return its target plan path so ensure_codec_variant builds it.
    let onnx_name = format!("{stem}.onnx");
    let has_onnx = plans.map(|p| p.join(&onnx_name).exists()).unwrap_or(false)
        || rust_dir().join("plans").join(&onnx_name).exists();
    if has_onnx {
        return c.swap_remove(0);
    }
    // Otherwise fall back to full codec if available (keeps older installs working out of the box).
    if variant != "full" {
        if let Some(p) = plans {
            let full = p.join("codec_decoder.plan");
            if full.exists() {
                return full;
            }
        }
        let full = rust_dir().join("plans").join("codec_decoder.plan");
        if full.exists() {
            return full;
        }
        if let Some(found) = search_python_trt_codec_cache(&cache, "full") {
            return found;
        }
    }
    if let Ok(rd) = std::fs::read_dir(&cache) {
        let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path().join("codec_fp16.plan")).filter(|p| p.exists()).collect();
        dirs.sort();
        if let Some(p) = dirs.pop() {
            return p;
        }
    }
    c.swap_remove(0)
}

/// The codec decoder plan for the active environment variant.
pub fn codec_search(plans: Option<&std::path::Path>) -> PathBuf {
    codec_search_variant(plans, &codec_decoder_env())
}

fn default_codec() -> PathBuf {
    codec_search(None)
}

/// The text tokenizer (tokenizer.json). First existing of: KATARIBE_TOKENIZER, `<plans>\tokenizer`,
/// `<plans>\models\<id>\tokenizer`, `<box>\.local\rust-engine\tokenizer`, `tokenizer` next to the exe, then the
/// Hugging Face cache (the pinned snapshot first, else any snapshot of the model). A folder counts when it holds
/// tokenizer.json directly or in a `tokenizer` subfolder (what snapshot_download(local_dir=...) writes).
pub fn tokenizer_search(plans: &std::path::Path) -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("KATARIBE_TOKENIZER") {
        return Ok(PathBuf::from(p));
    }
    let mut dirs: Vec<PathBuf> = vec![plans.join("tokenizer")];
    if let Ok(rd) = std::fs::read_dir(plans.join("models")) {
        let mut ids: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        ids.sort();
        dirs.extend(ids.into_iter().map(|p| p.join("tokenizer")));
    }
    dirs.push(rust_dir().join("tokenizer"));
    if let Some(d) = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())) {
        dirs.push(d.join("tokenizer"));
    }
    let hf = std::env::var_os("IRODORI_HF_HOME").map(PathBuf::from).unwrap_or_else(|| {
        std::env::var_os("KATARIBE_CACHE_DIR").map(PathBuf::from).unwrap_or_else(|| kataribe_home().join(".cache")).join("huggingface")
    });
    let snaps = hf.join("hub").join("models--rose3--Irodori-TTS-v4.1-Small-Blockwise").join("snapshots");
    dirs.push(snaps.join("4bf7635c28a4f0da34e011e0ef8990a748904304"));
    if let Ok(rd) = std::fs::read_dir(&snaps) {
        let mut others: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        others.sort();
        dirs.extend(others);
    }
    let mut tried = Vec::new();
    for d in &dirs {
        for f in [d.join("tokenizer.json"), d.join("tokenizer").join("tokenizer.json")] {
            if f.is_file() {
                return Ok(f);
            }
        }
        tried.push(d.display().to_string());
    }
    anyhow::bail!("トークナイザー（tokenizer.json）が見つかりません。次のどれかに置いてください（Hugging Face の rose3/Irodori-TTS-v4.1-Small-Blockwise の tokenizer/）：{}", tried.join(" / "))
}

/// The DiT / codec model for `models` (a plans dir, or an ONNX dir with an ONNX Runtime backend).
fn dit_for(models: &std::path::Path) -> PathBuf {
    match std::env::var_os("KATARIBE_DIT_PLAN") {
        Some(p) => PathBuf::from(p),
        None if backend::current().is_ort() => models.join("dit.onnx"),
        None => default_dit(),
    }
}

fn codec_for(models: &std::path::Path) -> PathBuf {
    match std::env::var_os("KATARIBE_CODEC_PLAN") {
        Some(p) => PathBuf::from(p),
        None if backend::current().is_ort() => models.join("codec_decoder.onnx"),
        None => codec_search(Some(models)),
    }
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().collect();
    // --backend trt|cpu|dml anywhere on the line (same as KATARIBE_BACKEND)
    if let Some(i) = args.iter().position(|a| a == "--backend") {
        let name = args.get(i + 1).cloned().unwrap_or_default();
        let b = backend::Backend::parse(&name).ok_or_else(|| anyhow::anyhow!("unknown backend {name} (trt, cpu, dml)"))?;
        backend::set(b);
        args.drain(i..(i + 2).min(args.len()));
    }
    match args.get(1).map(String::as_str) {
        Some("version" | "--version") => {
            println!("{}", serde_json::json!({"version": ENGINE_VERSION, "trt": fetch_trt::TRT_VERSION, "plan_format": PLAN_FORMAT, "compat": ENGINE_COMPAT}));
        }
        Some("fetch-trt") => std::process::exit(fetch_trt::run(&args[2..])),
        Some("probe") => {
            let _gpu = gpu::Gpu::new()?;
            trt::init(&nvinfer_dll(), 2)?;
            for p in &args[2..] {
                let t = std::time::Instant::now();
                let e = trt::Engine::load(PathBuf::from(p).as_path(), false)?;
                println!("== {p} (load {:.0} ms, scratch max {:.1} MB)", t.elapsed().as_secs_f64() * 1e3, e.scratch_max() as f64 / 1048576.0);
                for io in &e.ios {
                    println!("  {} {:14} {:?} {:?} {:?}", if io.input { "IN " } else { "OUT" }, io.name, io.dtype, io.engine_shape, io.profile);
                }
            }
        }
        Some("dit-bench") => {
            let dir = PathBuf::from(&args[2]);
            let lines: Vec<usize> = args[3..].iter().filter_map(|s| s.parse().ok()).collect();
            bench::run(&dir, &default_dit(), if lines.is_empty() { &[0, 1, 2] } else { &lines })?;
        }
        Some("replay") => {
            let dir = PathBuf::from(args.get(2).expect("replay <capture_dir> [repeat]"));
            let repeat = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(1);
            replay::run(&dir, &default_dit(), &default_codec(), repeat)?;
        }
        #[cfg(feature = "server")]
        Some("v5-front") => {
            // kataribe-rs v5-front <model_dir> <texts.txt> [out.jsonl]: the v5 text front end, line by line
            let model_dir = PathBuf::from(args.get(2).expect("v5-front <model_dir> <texts.txt> [out.jsonl]"));
            let texts = PathBuf::from(args.get(3).expect("texts file"));
            let plans = model_dir.parent().and_then(|p| p.parent()).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("plans"));
            v5_front::run(&model_dir, &texts, args.get(4).map(PathBuf::from).as_deref(), tokenizer_search(&plans)?)?;
        }
        Some("asr-timeline") => {
            // kataribe-rs asr-timeline <list.tsv> [model_folder]: the lip-sync timeline of each "wav<TAB>text" line, as JSON lines
            asr_timeline::run_cli(&args[2..])?;
        }
        Some("v5-check") => {
            let dir = PathBuf::from(args.get(2).expect("v5-check <capture_dir> <model_dir> [--replay]"));
            let model_dir = PathBuf::from(args.get(3).expect("v5 model dir"));
            v5_check::run(&dir, &model_dir, args.iter().any(|a| a == "--replay"))?;
        }
        Some("synth") => {
            let dir = PathBuf::from(args.get(2).expect("synth <capture_dir> <plans_dir> [repeat] [--chain]"));
            let plans = PathBuf::from(args.get(3).expect("plans dir"));
            let repeat = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(6);
            let chain = args.iter().any(|a| a == "--chain");
            synth_cmd::run(&dir, &plans, &dit_for(&plans), &codec_for(&plans), repeat, chain)?;
        }
        Some("watermark-check") => {
            // compare with tools/export_watermark.py's reference, write the result for the Python decoder
            let gpu = gpu::Gpu::new()?;
            trt::init(&nvinfer_dll(), 2)?;
            let plans = PathBuf::from(&args[2]);
            let r = tensors::Capture::open(&plans.join("watermark_ref.safetensors"))?;
            let audio = r.get("audio48")?.f32s();
            let rel = |a: &[f32], b: &[f32]| synth_cmd::rel(a, b);
            let y44 = audio::resample(&audio, 48000, 44100);
            println!("resample 48k->44.1k: {} vs {} samples, rel {:.2e}", y44.len(), r.get("y44")?.numel(), rel(&y44, &r.get("y44")?.f32s()));
            let mut wm = watermark::Watermarker::load(&plans)?;
            let mut scratch = gpu::Pool::default();
            let t = std::time::Instant::now();
            let out = wm.encode(&gpu, &audio, 48000, &mut scratch)?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let t = std::time::Instant::now();
            let _ = wm.encode(&gpu, &audio, 48000, &mut scratch)?;
            let ms2 = t.elapsed().as_secs_f64() * 1e3;
            let want = r.get("out48")?.f32s();
            let diff: Vec<f32> = out.iter().zip(&audio).map(|(a, b)| a - b).collect();
            let wdiff: Vec<f32> = want.iter().zip(&audio).map(|(a, b)| a - b).collect();
            println!("watermarked: {} vs {} samples, rel to python {:.2e}; mark itself rel {:.3} (first {ms:.0} ms, then {ms2:.0} ms for {:.1}s)",
                     out.len(), want.len(), rel(&out, &want), rel(&diff, &wdiff), audio.len() as f64 / 48000.0);
            engine::write_wav(&out_dir(&plans).join("watermark_rust.wav"), &out, 48000)?;
            if let Some(tile) = args.get(3).and_then(|s| s.parse::<usize>().ok()) {
                // a longer line: the reference audio repeated `tile` times
                let long: Vec<f32> = audio.iter().cycle().take(audio.len() * tile).cloned().collect();
                let mut v = Vec::new();
                for _ in 0..5 {
                    let t = std::time::Instant::now();
                    wm.encode(&gpu, &long, 48000, &mut scratch)?;
                    v.push(t.elapsed().as_secs_f64() * 1e3);
                }
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                println!("watermark of {:.1}s: median {:.0} ms", long.len() as f64 / 48000.0, v[2]);
                let out = wm.encode(&gpu, &long, 48000, &mut scratch)?;
                std::fs::write(out_dir(&plans).join(format!("watermark_tile{tile}.f32")), crate::gpu::as_bytes(&out))?;
            }
        }
        Some("reference-check") => {
            // compare reference encoding with tools/export_codec_encoder.py's reference data
            let plans = PathBuf::from(&args[2]);
            let r = tensors::Capture::open(&plans.join("codec_encoder_ref.safetensors"))?;
            let input = r.get("input")?;
            let rate: u32 = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(plans.join("codec_encoder.json"))?)?
                ["input_rate"].as_u64().unwrap() as u32;
            let ch = input.shape[0];
            let all = input.f32s();
            let n = all.len() / ch;
            let channels: Vec<Vec<f32>> = (0..ch).map(|c| all[c * n..(c + 1) * n].to_vec()).collect();
            let w48 = if rate != 48000 { audio::resample(&channels[0], rate, 48000) } else { channels[0].clone() };
            println!("resample to 48k: rel {:.2e}", synth_cmd::rel(&w48, &r.get("w48")?.f32s()));
            for (i, (b, a)) in audio::k_weighting(48000.0).iter().enumerate() {
                let name = ["high_shelf", "high_pass"][i];
                let want_b = r.get(&format!("{name}_b"))?;
                let wb: Vec<f64> = crate::gpu::from_bytes(&want_b.data);
                let wa: Vec<f64> = crate::gpu::from_bytes(&r.get(&format!("{name}_a"))?.data);
                let db = b.iter().zip(&wb).map(|(x, y)| (x - y).abs()).fold(0f64, f64::max);
                let da = a.iter().zip(&wa).map(|(x, y)| (x - y).abs()).fold(0f64, f64::max);
                println!("{name}: max |coef diff| b {db:.1e} a {da:.1e}");
            }
            let loud = audio::loudness(&w48, 48000);
            println!("loudness: rust {loud:.4} python {:.4}", r.get("loudness")?.f32s()[0]);
            let norm = audio::normalize_loudness(&w48, 48000, -16.0);
            println!("normalized: rel {:.2e}", synth_cmd::rel(&norm, &r.get("normalized")?.f32s()));
            let gpu = gpu::Gpu::new()?;
            trt::init(&nvinfer_dll(), 2)?;
            let mut enc = reference::CodecEncoder::load(&plans)?;
            let mut scratch = gpu::Pool::default();
            let t = std::time::Instant::now();
            let lat = enc.encode(&gpu, &channels, rate, Some(-16.0), true, &mut scratch)?;
            println!("latent: {} frames, rel to python (bf16 runtime) {:.4} in {:.0} ms", lat.len() / 32,
                     synth_cmd::rel(&lat, &r.get("latent")?.f32s()), t.elapsed().as_secs_f64() * 1e3);
        }
        #[cfg(feature = "server")]
        Some("serve") => {
            // kataribe-rs serve [plans_dir] [port]: the editor's engine API (VOICEVOX-compatible + /irodori/*)
            let box_dir = kataribe_home();
            let plans = args.get(2).map(PathBuf::from).unwrap_or_else(|| {
                let own = rust_dir().join("plans");
                if own.is_dir() { own } else { PathBuf::from("plans") }
            });
            let port = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(50125);
            let tokenizer_json = tokenizer_search(&plans)?;
            server::run(server::ServerConfig {
                host: std::env::var("KATARIBE_HOST").unwrap_or_else(|_| "127.0.0.1".into()),
                port,
                box_dir,
                dit: dit_for(&plans),
                codec: codec_for(&plans),
                plans,
                tokenizer_json,
            })?;
        }
        Some("make-speaker") | Some("mix") => speaker_cmd::run(&args[1..], &default_dit(), &default_codec())?,
        Some("build-plans") => {
            let only = args.get(4).map(|s| s.as_str());
            build::run(PathBuf::from(&args[2]).as_path(), PathBuf::from(&args[3]).as_path(), only)?;
        }
        Some("decode-check") => {
            // windowed decode (streaming windows, low-VRAM 150-frame windows) vs one decode
            let gpu = gpu::Gpu::new()?;
            trt::init(&nvinfer_dll(), 2)?;
            let mut codec = engine::Codec::load(&default_codec(), 1920)?;
            let mut scratch = gpu::Pool::default();
            let cap = tensors::Capture::open(PathBuf::from(&args[2]).as_path())?;
            let z = cap.get("z")?.f32s();
            let frames = z.len() / engine::LATENT_DIM;
            let full = codec.decode(&gpu, &z, frames, &mut scratch)?;
            let mut sent = 0usize;
            let streamed = codec.decode_windows(&gpu, &z, frames,
                &engine::windows(frames, engine::STREAM_FIRST, &engine::STREAM_NEXT), &mut scratch,
                Some(&mut |piece: &[f32]| sent += piece.len()))?;
            let chunked = codec.decode_windows(&gpu, &z, frames, &engine::windows(frames, 150, &[150]), &mut scratch, None)?;
            let same = |a: &[f32]| a.len() == full.len() && a.iter().zip(&full).all(|(x, y)| x.to_bits() == y.to_bits());
            println!("frames {frames}: streamed windows identical {}, sent before the end {} samples; 150-frame windows identical {}",
                     same(&streamed), sent, same(&chunked));
            // time: one decode, the streaming windows, and the earlier 12/24/48/48... windows (median of 7)
            let mut time = |spans: Option<Vec<(usize, usize)>>| -> Result<f64> {
                let mut v = Vec::new();
                for _ in 0..7 {
                    let t = std::time::Instant::now();
                    match &spans {
                        Some(s) => { codec.decode_windows(&gpu, &z, frames, s, &mut scratch, None)?; }
                        None => { codec.decode(&gpu, &z, frames, &mut scratch)?; }
                    }
                    v.push(t.elapsed().as_secs_f64() * 1e3);
                }
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                Ok(v[3])
            };
            let one = time(None)?;
            let now = engine::windows(frames, engine::STREAM_FIRST, &engine::STREAM_NEXT);
            let n_now = now.len();
            let t_now = time(Some(now))?;
            let before = engine::windows(frames, engine::STREAM_FIRST, &[24, 48]);
            let n_before = before.len();
            let t_before = time(Some(before))?;
            println!("  one decode {one:.1} ms; streaming windows {t_now:.1} ms ({n_now} windows); 12/24/48 windows {t_before:.1} ms ({n_before} windows)");
        }
        Some("resample-check") => bench::resample_check(),
        Some("codec-bench") => bench::codec_bench(PathBuf::from(&args[2]).as_path(), &default_codec())?,
        Some("margin-check") => {
            // SegmentDecoder (one decode + edge windows) vs decoding each segment on its own, bit for bit
            let gpu = gpu::Gpu::new()?;
            trt::init(&nvinfer_dll(), 2)?;
            let mut codec = engine::Codec::load(&default_codec(), 1920)?;
            let mut scratch = gpu::Pool::default();
            let (mut same, mut checked) = (0usize, 0usize);
            for path in &args[2..] {
                let cap = tensors::Capture::open(PathBuf::from(path).as_path())?;
                let z = cap.get("z")?.f32s();
                let total = z.len() / engine::LATENT_DIM;
                for chunk in [None, Some(150usize)] {
                    let seg = engine::SegmentDecoder::new(&gpu, &mut codec, z.clone(), chunk, &mut scratch)?;
                    let mut spans: Vec<(usize, usize)> = vec![(0, total), (total.saturating_sub(50), total), (0, total.min(50))];
                    for cut in [1usize, 3, 9, 10, 11, 17, 25, 40] {
                        if cut + 1 < total {
                            spans.push((0, total - cut));
                            spans.push((cut, total));
                            spans.push(((total - cut).saturating_sub(50), total - cut));
                            if 2 * cut + 1 < total {
                                spans.push((cut, total - cut));
                            }
                        }
                    }
                    for (a, b) in spans {
                        if b <= a {
                            continue;
                        }
                        let want = codec.decode(&gpu, &z[a * engine::LATENT_DIM..b * engine::LATENT_DIM], b - a, &mut scratch)?;
                        let got = seg.segment(&gpu, &mut codec, a, b, &mut scratch)?;
                        let ok = got.len() == want.len() && got.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits());
                        checked += 1;
                        if ok {
                            same += 1;
                        } else {
                            let bad = got.iter().zip(&want).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                            println!("{path} frames {total} chunk {chunk:?} [{a}, {b}): DIFFERENT ({bad} samples, len {} vs {})", got.len(), want.len());
                        }
                    }
                }
                println!("{path}: {total} frames checked");
            }
            println!("margin-check: {same}/{checked} segments identical");
        }
        Some("randn-check") => {
            // compare with tools/randn_ref.py output (--backend cpu: the host port)
            let gpu = if backend::current().is_ort() { gpu::Gpu::host() } else { gpu::Gpu::new()? };
            let rng = rng::TorchRandn::new(&gpu)?;
            let (mut total, mut f32_diff, mut bf_diff, mut max_abs) = (0usize, 0usize, 0usize, 0f32);
            let cap = tensors::Capture::open(PathBuf::from(&args[2]).as_path())?;
            for seed in [11u64, 1001, 4763674, 123456789012345] {
                for frames in [13usize, 24, 96, 338, 750] {
                    let want = cap.get(&format!("f32_{seed}_{frames}"))?.f32s();
                    let want_bf = cap.get(&format!("bf16_{seed}_{frames}"))?.u16s();
                    let n = frames * engine::LATENT_DIM;
                    for fast in [true, false] {
                        if gpu.is_host() && !fast {
                            continue; // torch uses the fast (__sincosf) variant; the host port has only that one
                        }
                        let got = rng.randn_f32(&gpu, n, seed, 0, fast)?;
                        let diff = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                        let bf: Vec<u16> = got.iter().map(|&v| engine::to_bf(v)).collect();
                        let bdiff = bf.iter().zip(&want_bf).filter(|(a, b)| a != b).count();
                        if fast {
                            total += n;
                            f32_diff += diff;
                            bf_diff += bdiff;
                            max_abs = got.iter().zip(&want).fold(max_abs, |m, (a, b)| m.max((a - b).abs()));
                            if let Some(dir) = std::env::var_os("KATARIBE_RANDN_DUMP") {
                                // pairs for offline analysis of the sin approximation
                                let mut bytes = Vec::new();
                                for (a, b) in got.iter().zip(&want) {
                                    bytes.extend_from_slice(&a.to_le_bytes());
                                    bytes.extend_from_slice(&b.to_le_bytes());
                                }
                                std::fs::write(PathBuf::from(dir).join(format!("randn_{seed}_{frames}.bin")), bytes)?;
                            }
                        }
                        println!("seed {seed:>15} frames {frames:>3} {}: f32 differs {diff:>5}/{n}, bf16 differs {bdiff}/{n}",
                                 if fast { "fast    " } else { "accurate" });
                    }
                }
            }
            println!("fast variant overall: f32 differs {f32_diff}/{total} ({:.3}%), max |diff| {max_abs:.2e}; bf16 differs {bf_diff}/{total} ({:.3}%)",
                     100.0 * f32_diff as f64 / total as f64, 100.0 * bf_diff as f64 / total as f64);
        }
        _ => eprintln!("usage: kataribe-rs probe <plan>... | replay <capture_dir> [repeat] | synth <capture_dir> <plans_dir> [repeat] [--own-noise]"),
    }
    Ok(())
}

#[cfg(test)]
mod codec_decoder_tests {
    use super::*;

    #[test]
    fn normalize_and_stem_match_python() {
        assert_eq!(normalize_codec_decoder(None).unwrap(), "full");
        assert_eq!(normalize_codec_decoder(Some("")).unwrap(), "full");
        assert_eq!(normalize_codec_decoder(Some("W768-48K")).unwrap(), "w768-48k");
        assert_eq!(normalize_codec_decoder(Some("w384-48k")).unwrap(), "w384-48k");
        assert_eq!(normalize_codec_decoder(Some("orig")).unwrap(), "full");
        assert_eq!(normalize_codec_decoder(Some("full")).unwrap(), "full");
        assert!(normalize_codec_decoder(Some("unknown")).is_err());

        assert_eq!(codec_plan_stem("w768-48k"), "codec_decoder_w768_48k");
        assert_eq!(codec_plan_stem("w384-48k"), "codec_decoder_w384_48k");
        assert_eq!(codec_plan_stem("full"), "codec_decoder");
    }

    #[test]
    fn python_cache_search_prefers_2d_fp16_o5() {
        let root = std::env::temp_dir().join(format!("kataribe_codec_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let d_1d = root.join("aaaa");
        let d_2d = root.join("bbbb");
        let d_full = root.join("cccc");
        std::fs::create_dir_all(&d_1d).unwrap();
        std::fs::create_dir_all(&d_2d).unwrap();
        std::fs::create_dir_all(&d_full).unwrap();
        std::fs::write(d_1d.join("codec_fp16.plan"), b"1d").unwrap();
        std::fs::write(d_1d.join("ready.json"), r#"{"identity":{"variant":"w768-48k","precision":"fp16_snake_fp32"}}"#).unwrap();
        std::fs::write(d_2d.join("codec_fp16.plan"), b"2d").unwrap();
        std::fs::write(d_2d.join("ready.json"), r#"{"identity":{"variant":"w768-48k","precision":"fp16_2d_o5"}}"#).unwrap();
        std::fs::write(d_full.join("codec_fp16.plan"), b"full").unwrap();
        std::fs::write(d_full.join("ready.json"), r#"{"identity":{"precision":"fp16"}}"#).unwrap();

        assert_eq!(search_python_trt_codec_cache(&root, "w768-48k"), Some(d_2d.join("codec_fp16.plan")));
        assert_eq!(search_python_trt_codec_cache(&root, "full"), Some(d_full.join("codec_fp16.plan")));
        assert_eq!(search_python_trt_codec_cache(&root, "w384-48k"), None);

        // the full codec: the 2-D level-5 plan ranks above the older 1-D one; another TensorRT's plan is skipped
        let d_full2d = root.join("dddd");
        let d_other_trt = root.join("eeee");
        std::fs::create_dir_all(&d_full2d).unwrap();
        std::fs::create_dir_all(&d_other_trt).unwrap();
        std::fs::write(d_full2d.join("codec_fp16.plan"), b"full2d").unwrap();
        std::fs::write(d_full2d.join("ready.json"),
                       format!(r#"{{"identity":{{"precision":"fp16_2d_o5","trt":"{}"}}}}"#, fetch_trt::TRT_VERSION)).unwrap();
        std::fs::write(d_other_trt.join("codec_fp16.plan"), b"other").unwrap();
        std::fs::write(d_other_trt.join("ready.json"), r#"{"identity":{"variant":"w384-48k","precision":"fp16_2d_o5","trt":"10.0.0"}}"#).unwrap();
        assert_eq!(search_python_trt_codec_cache_ranked(&root, "full"), Some((2, d_full2d.join("codec_fp16.plan"))));
        assert_eq!(search_python_trt_codec_cache(&root, "w384-48k"), None);
        let _ = std::fs::remove_dir_all(&root);
    }
}
