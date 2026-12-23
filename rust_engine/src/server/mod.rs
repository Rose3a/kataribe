//! VOICEVOX-compatible HTTP engine (the subset kataribe's editor uses for synthesis), mirroring
//! wrapper/voicevox_engine.py + the synthesis parts of tts_cli.py / editor_engine.py.
//! Not ported: model download/storage, speaker training (gradient steps), voice design
//! recording. Speakers without Python: /irodori/mix/*, /irodori/line-mix/save and /irodori/speaker/from-audio
//! (speaker_make.rs).
pub mod catalog;
pub mod context;
pub mod models;
pub mod storage;
pub mod v5_split_dict;
mod v5_synth;
mod voices;
pub use v5_synth::v5_line_tokens;

use crate::engine::to_bf;
use crate::pipeline::{Caption, Pipeline, Prefix, Request as SynthRequest, Speaker, Tokens};
use anyhow::{Context as _, Result, anyhow, bail};
use base64::Engine as _;
use catalog::{Catalog, ENGINE_VERSION, NO_SPEAKER, TINY_PNG};
use context::ContextStore;
use kataribe_frontend::{Frontend, FrontendConfig, ReadingOptions, SplitOptions};
use serde_json::{Value, json};
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tiny_http::{Header, Method, Response, Server, StatusCode};

const MAX_TEXT_CHARS: usize = 256;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_CONNECT_BODY_BYTES: usize = 1024 * 1024 * 1024;
const DEFAULT_CFG_SPEAKER: f64 = 3.0;
const CONTINUATION_CFG_SPEAKER: f64 = 2.0;
const BLOCKWISE_TAIL_SILENCE_MAX: f64 = 0.3;
const BLOCKWISE_EDGE_CAP_FRAMES: f32 = 12.0;
const BLOCKWISE_LEAD_AFTER_STOP: usize = 20;
const BLOCKWISE_LEAD_CONTINUING: usize = 2;
const BLOCKWISE_STOP_CHARS: &str = "。！？!?…」』）)";
const ALLOWED_ORIGINS: [&str; 4] = ["http://127.0.0.1:5173", "http://localhost:5173", "app://.", "file://"];
const IDLE_RELEASE: Duration = Duration::from_secs(5);
const LOW_VRAM_UNLOAD: Duration = Duration::from_secs(30);

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub box_dir: PathBuf,
    pub plans: PathBuf,
    pub dit: PathBuf,
    pub codec: PathBuf,
    pub tokenizer_json: PathBuf,
}

struct EngineState {
    pipeline: Option<Pipeline>,
    /// the Irodori-TTS v5 pipeline when a v5 model is selected (only one of the two is loaded)
    v5: Option<crate::v5::V5Pipeline>,
    /// the model the pipeline was loaded for (its id)
    model: String,
    last_used: Instant,
    released: bool,
}

pub struct App {
    cfg: ServerConfig,
    token: String,
    catalog: RwLock<Catalog>,
    front: Frontend,
    engine: Mutex<EngineState>,
    context: ContextStore,
    settings: Mutex<Value>,
    settings_path: PathBuf,
    logs: Mutex<Vec<String>>,
    /// the models of the plans folder, and the one the editor selected
    registry: RwLock<models::Registry>,
    /// id of the selected model
    current: RwLock<String>,
    roots: storage::StorageRoots,
    storage: storage::Storage,
    /// the codec plan every model shares (switchable via settings.codec_decoder)
    codec: RwLock<PathBuf>,
    /// recent results of this engine that a voice can be saved from (voice_design.TakeStore), newest last
    takes: Mutex<Vec<(String, voices::Take)>>,
    /// the words v5 lines are cut at, kept up to date from their own repository
    v5_dict: Arc<v5_split_dict::Dictionary>,
    /// the v5 model's tokenizer: (model folder, the split dictionary it was made with, tokenizer)
    v5_tok: Mutex<Option<(PathBuf, Arc<kataribe_frontend::v5::Splits>, Arc<kataribe_frontend::v5::V5Tokenizer>)>>,
    /// the inspect dialog's speed view: (last id, the newest lines first), as editor_engine keeps them
    timings: Mutex<(u64, std::collections::VecDeque<Value>)>,
    /// the lip-sync timeline (POST /irodori/timeline): Haas on the CPU, loaded on first use
    asr: crate::asr_timeline::Timeline,
}

/// The editor's name of the backend this process runs (trt / cpu / radeon for DirectML).
fn editor_backend() -> &'static str {
    match crate::backend::current() {
        crate::backend::Backend::Trt => "trt",
        crate::backend::Backend::Cpu => "cpu",
        crate::backend::Backend::Dml => "radeon",
    }
}

fn default_settings() -> Value {
    json!({
        "backend": "trt", "model": "rose3/Irodori-TTS-v4.1-Small-Blockwise/w8a8",
        "codec_decoder": crate::DEFAULT_CODEC_DECODER, "seed": 4763674,
        "sway_coeff": -1.0, "token_split_threshold": "-13", "token_split_bunsetsu": true,
        "stream_playback": true, "blockwise": true, "blockwise_lookahead": false, "default_steps": 16,
        "audio_cache_mb": 25, "low_vram": false, "acting_tags": true,
        "asr_threads": 0, "asr_idle_minutes": crate::asr_timeline::DEFAULT_IDLE_MINUTES,
    })
}

/// The settings asr_threads (0: automatic) and asr_idle_minutes (0: keep the model), as the editor sends them.
fn asr_knobs(settings: &Value) -> (usize, u64) {
    let threads = settings.get("asr_threads").and_then(|v| v.as_u64()).unwrap_or(0).min(64) as usize;
    let idle = settings.get("asr_idle_minutes").and_then(|v| v.as_u64())
        .unwrap_or(crate::asr_timeline::DEFAULT_IDLE_MINUTES).min(1440);
    (threads, idle)
}

fn random_token() -> String {
    let mut b = [0u8; 32];
    getrandom::fill(&mut b).expect("os random");
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(b)
}

/// tts_cli.blockwise_lead_frames
fn blockwise_lead_frames(prev_text: Option<&str>) -> usize {
    let last = prev_text.unwrap_or("").trim_end().chars().last();
    match last {
        None => BLOCKWISE_LEAD_AFTER_STOP,
        Some(c) if BLOCKWISE_STOP_CHARS.contains(c) => BLOCKWISE_LEAD_AFTER_STOP,
        _ => BLOCKWISE_LEAD_CONTINUING,
    }
}

fn num(query: &Value, key: &str, default: f64, lo: f64, hi: f64, msg: &str) -> Result<f64> {
    let v = match query.get(key) {
        None | Some(Value::Null) => default,
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        Some(Value::String(s)) => s.parse::<f64>().map_err(|_| anyhow!("{key} must be a number"))?,
        Some(_) => bail!("{key} must be a number"),
    };
    if !v.is_finite() || !(lo..=hi).contains(&v) {
        bail!("{key} must be between {msg}");
    }
    Ok(v)
}

/// A request body that fails the query schema: answered 422 with FastAPI-style `detail` entries, as Python does.
#[derive(Debug)]
pub struct Invalid(pub Vec<Value>);

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msgs: Vec<String> = self.0.iter().map(|e| format!("{}: {}", e["loc"], e["msg"].as_str().unwrap_or(""))).collect();
        write!(f, "{}", msgs.join("; "))
    }
}

impl std::error::Error for Invalid {}

/// Largest step count the TensorRT adaLN plan takes (tools/export_encoders.py builds it with t <= 64).
pub const TRT_MAX_STEPS: i64 = 64;
pub const SPEED_SCALE_MIN: f64 = 0.25;
pub const SPEED_SCALE_MAX: f64 = 4.0;

/// voicevox_engine.IRODORI_QUERY_FIELDS (+ irodori_watermark, Rust only): name -> schema
fn query_schema(key: &str) -> Option<Value> {
    let strength = json!({"type": "number", "minimum": 0.0, "maximum": 1.0});
    let cfg = json!({"type": "number", "minimum": 0.0, "maximum": 20.0});
    let audio = json!({"type": "object", "nullable": true, "required": ["dataUrl"]});
    Some(match key {
        "irodori_text" => json!({"type": "string"}),
        "irodori_seed" => json!({"type": "integer", "nullable": true, "minimum": 0, "maximum": 9223372036854775807u64}),
        "irodori_steps" => json!({"type": "integer", "minimum": 1, "maximum": 80}),
        "irodori_schedule" => json!({"type": "string", "enum": ["sway", "linear"]}),
        "irodori_seconds" => json!({"type": "number", "nullable": true, "minimum": 0.1, "maximum": 60.0}),
        "irodori_caption" | "irodori_voice_caption" | "irodori_style_caption" => json!({"type": "string", "nullable": true, "maxLength": 2000}),
        "irodori_caption_strength" | "irodori_reference_strength" | "irodori_speaker_strength"
        | "irodori_secondary_speaker_strength" => strength,
        "irodori_cfg_text" | "irodori_cfg_caption" | "irodori_cfg_speaker"
        | "irodori_cfg_voice" | "irodori_cfg_style" | "irodori_cfg_tag" => cfg,
        "irodori_cfg_min_t_voice" | "irodori_cfg_min_t_style" | "irodori_cfg_min_t_tag" => json!({"type": "number", "minimum": 0.0, "maximum": 1.0}),
        "irodori_cfg_range" => json!({"type": "number", "minimum": 0.0, "maximum": 1.0}),
        "irodori_additional_speakers" => json!({"type": "array", "nullable": true, "maxItems": 3}),
        "irodori_reference_audio" | "irodori_context_audio" => audio,
        "irodori_next_text" | "irodori_prev_text" => json!({"type": "string", "nullable": true}),
        "irodori_sway_coeff" => json!({"type": "number"}),
        "irodori_english_reading" => json!({"type": "string", "enum": ["off", "katakana", "hiragana"]}),
        "irodori_english_spacing" => json!({"type": "string", "enum": ["keep", "join"]}),
        "irodori_kana_style" => json!({"type": "string", "enum": ["katakana", "hiragana"]}),
        "irodori_token_split" | "irodori_length_check" => json!({"type": "string", "enum": ["on", "off"]}),
        "irodori_secondary_speaker_style_id" => json!({"type": "integer", "nullable": true}),
        "irodori_watermark" => json!({"type": "boolean", "nullable": true}),
        _ => return None,
    })
}

/// The editor's feature flags (GET /irodori/backend) say these are missing; a client that asks anyway gets 501.
fn unsupported_message(path: &str) -> String {
    let _ = path;
    "話者学習は、この Rust 版エンジンでは未対応です（GET /irodori/backend の features を確認してください）".to_string()
}

fn field_error(loc: &str, msg: String, kind: &str, input: Option<&Value>) -> Value {
    json!({"type": kind, "loc": ["body", loc], "msg": msg, "input": input.cloned().unwrap_or(Value::Null)})
}

/// voicevox_engine._check_value for the schema subset above.
fn check_value(key: &str, v: &Value, s: &Value) -> Option<Value> {
    if v.is_null() {
        return if s["nullable"].as_bool().unwrap_or(false) { None } else {
            Some(field_error(key, "null は指定できません".into(), "none_forbidden", Some(v)))
        };
    }
    let num = match s["type"].as_str().unwrap_or("") {
        "integer" => match v.as_i64().map(|i| i as f64).or_else(|| v.as_u64().map(|u| u as f64)) {
            Some(n) if v.is_i64() || v.is_u64() => Some(n),
            _ => return Some(field_error(key, "整数を指定してください".into(), "int_type", Some(v))),
        },
        "number" => match v.as_f64() {
            Some(n) if n.is_finite() => Some(n),
            _ => return Some(field_error(key, "数値を指定してください".into(), "float_type", Some(v))),
        },
        "string" => {
            let Some(t) = v.as_str() else {
                return Some(field_error(key, "文字列を指定してください".into(), "string_type", Some(v)));
            };
            if let Some(e) = s["enum"].as_array() {
                if !e.iter().any(|x| x.as_str() == Some(t)) {
                    let names: Vec<&str> = e.iter().filter_map(|x| x.as_str()).collect();
                    return Some(field_error(key, format!("{} のいずれかを指定してください", names.join(" / ")), "enum", Some(v)));
                }
            }
            if let Some(m) = s["maxLength"].as_u64() {
                if t.chars().count() as u64 > m {
                    return Some(field_error(key, format!("{m}文字以内にしてください"), "string_too_long", None));
                }
            }
            None
        }
        "boolean" => {
            if !v.is_boolean() {
                return Some(field_error(key, "true か false を指定してください".into(), "bool_type", Some(v)));
            }
            None
        }
        "array" => {
            let Some(a) = v.as_array() else {
                return Some(field_error(key, "配列を指定してください".into(), "list_type", Some(v)));
            };
            if let Some(m) = s["maxItems"].as_u64() {
                if a.len() as u64 > m {
                    return Some(field_error(key, format!("最大{m}件までです"), "too_long", None));
                }
            }
            None
        }
        "object" => {
            let Some(o) = v.as_object() else {
                return Some(field_error(key, "オブジェクトを指定してください".into(), "dict_type", Some(v)));
            };
            for r in s["required"].as_array().into_iter().flatten().filter_map(|r| r.as_str()) {
                if !o.get(r).map(|x| x.is_string()).unwrap_or(false) {
                    return Some(field_error(key, format!("{r} を文字列で指定してください"), "missing", None));
                }
            }
            None
        }
        _ => None,
    };
    if let Some(n) = num {
        let (lo, hi) = (s["minimum"].as_f64(), s["maximum"].as_f64());
        if lo.map(|l| n < l).unwrap_or(false) || hi.map(|h| n > h).unwrap_or(false) {
            let fmt = |x: Option<f64>| x.map(|x| if x.fract() == 0.0 { format!("{}", x as i64) } else { format!("{x}") }).unwrap_or_default();
            return Some(field_error(key, format!("{}〜{}の範囲で指定してください", fmt(lo), fmt(hi)), "range", Some(v)));
        }
    }
    None
}

/// Reject invalid fields before synthesis instead of ignoring them (voicevox_engine._validate_query):
/// unknown `irodori*` keys (typos), wrong types, out-of-range values, and speedScale outside 0.25-4.
pub fn validate_query(query: &Value) -> Result<()> {
    let Some(obj) = query.as_object() else {
        return Err(Invalid(vec![json!({"type": "dict_type", "loc": ["body"], "msg": "オブジェクトを指定してください", "input": query})]).into());
    };
    let mut errors = Vec::new();
    for (k, v) in obj {
        if !k.to_lowercase().starts_with("irodori") {
            continue;
        }
        match query_schema(k) {
            None => {
                // camelCase -> snake_case hint, like Python's _snake_case
                let mut snake = String::new();
                for (i, c) in k.chars().enumerate() {
                    if c.is_uppercase() {
                        if i > 0 { snake.push('_'); }
                        snake.extend(c.to_lowercase());
                    } else {
                        snake.push(c);
                    }
                }
                let hint = if snake != *k && query_schema(&snake).is_some() { format!("。{snake} のことですか？") } else { String::new() };
                errors.push(field_error(k, format!("未知のフィールドです{hint}"), "extra_forbidden", Some(v)));
            }
            Some(s) => errors.extend(check_value(k, v, &s)),
        }
    }
    let speed = obj.get("speedScale").cloned().unwrap_or(json!(1.0));
    errors.extend(check_value("speedScale", &speed,
                              &json!({"type": "number", "minimum": SPEED_SCALE_MIN, "maximum": SPEED_SCALE_MAX})));
    if errors.is_empty() { Ok(()) } else { Err(Invalid(errors).into()) }
}

/// float waveform -> 16-bit PCM (libsndfile exact)
fn pcm16(audio: &[f32]) -> Vec<i16> {
    crate::audio::pcm16(audio)
}

/// mono 16-bit WAV: fast bulk write matching libsndfile / soundfile
fn wav_from_pcm(pcm: &[i16], rate: u32) -> Vec<u8> {
    crate::audio::wav_from_pcm(pcm, rate)
}

fn wav_bytes(audio: &[f32], rate: u32) -> Vec<u8> {
    crate::audio::pcm16_wav_bytes(audio, rate)
}

/// stream_decode.to_pcm16
/// Where speakers are listed from (tts_cli.resolve_embed_dirs): <box>/speakers, then KATARIBE_EXTRA_SPEAKER_DIRS
/// (';'-separated), then the folder new speakers are saved to. Speaker ids are uuid5 of the name, so an
/// extra folder does not move the existing ids.
pub fn speaker_dirs(box_dir: &std::path::Path) -> Vec<PathBuf> {
    let mut dirs = vec![box_dir.join("speakers")];
    if let Some(extra) = std::env::var_os("KATARIBE_EXTRA_SPEAKER_DIRS") {
        dirs.extend(extra.to_string_lossy().split(';').filter(|s| !s.trim().is_empty()).map(|s| PathBuf::from(s.trim())));
    }
    if let Ok(root) = save_root() {
        dirs.push(root);
    }
    let mut seen = std::collections::HashSet::new();
    dirs.retain(|d| seen.insert(std::fs::canonicalize(d).unwrap_or_else(|_| d.clone()).to_string_lossy().to_lowercase()));
    dirs
}

/// Where this prototype saves speakers (made from audio, mixes). The editor engine saves to <box>/speakers;
/// here it must be named (KATARIBE_SPEAKER_SAVE_DIR) so a test never adds files to the user's speaker list.
fn save_root() -> Result<PathBuf> {
    std::env::var_os("KATARIBE_SPEAKER_SAVE_DIR").map(PathBuf::from)
        .ok_or_else(|| anyhow!("話者の保存先（KATARIBE_SPEAKER_SAVE_DIR）が設定されていません"))
}

const WINDOWS_RESERVED: [&str; 4] = ["CON", "PRN", "AUX", "NUL"];

/// editor_engine.line_mix_save / speaker_train.validate_name: 1-32 characters, no \ / : * ? " < > | . or control.
fn check_speaker_name(name: &str) -> Result<String> {
    let name = name.trim().to_string();
    let first = name.split(' ').next().unwrap_or("").to_uppercase();
    let reserved = WINDOWS_RESERVED.contains(&first.as_str())
        || ((first.starts_with("COM") || first.starts_with("LPT")) && first.len() == 4 && first.as_bytes()[3].is_ascii_digit() && first.as_bytes()[3] != b'0');
    if !(1..=32).contains(&name.chars().count()) || name.chars().any(|c| "\\/:*?\"<>|.".contains(c) || (c as u32) < 0x20) || reserved {
        bail!("名前は1〜32文字で、\\ / : * ? \" < > | . は使えません");
    }
    Ok(name)
}

fn strength_of(v: Option<&Value>) -> Result<f64> {
    match v {
        Some(Value::Number(n)) => n.as_f64().filter(|x| x.is_finite() && (0.0..=1.0).contains(x)),
        _ => None,
    }.ok_or_else(|| anyhow!("強度は0〜1の数値だけ指定できます"))
}

/// The 16-token recipe of /irodori/mix/*: [[{speaker, strength}, ...] x 16]
fn mix_tokens(payload: &Value) -> Result<Vec<Vec<(String, f64)>>> {
    let tokens = payload.get("tokens").and_then(|v| v.as_array()).filter(|t| t.len() == 16)
        .ok_or_else(|| anyhow!("tokens must contain exactly 16 entries"))?;
    tokens.iter().enumerate().map(|(i, entries)| {
        let list = entries.as_array().ok_or_else(|| anyhow!("token {} must contain a speaker list (max 32)", i + 1))?;
        list.iter().map(|e| {
            let name = e.get("speaker").and_then(|v| v.as_str()).ok_or_else(|| anyhow!("token {} has an invalid contribution", i + 1))?;
            let s = match e.get("strength") {
                Some(Value::Number(n)) => n.as_f64().ok_or_else(|| anyhow!("strength must be a number between 0 and 1"))?,
                _ => bail!("strength must be a number between 0 and 1"),
            };
            Ok((name.to_string(), s))
        }).collect()
    }).collect()
}

fn to_pcm16(piece: &[f32]) -> Vec<u8> {
    let pcm = crate::audio::pcm16(piece);
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe { std::slice::from_raw_parts(pcm.as_ptr() as *const u8, pcm.len() * 2) };
        bytes.to_vec()
    }
    #[cfg(not(target_endian = "little"))]
    {
        pcm.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}

/// Downloads and generated files, shared with the Python engine. KATARIBE_CACHE_DIR: tests use their own folder.
pub fn cache_dir(box_dir: &std::path::Path) -> PathBuf {
    std::env::var_os("KATARIBE_CACHE_DIR").map(PathBuf::from).unwrap_or_else(|| box_dir.join(".cache"))
}

/// Resolve the codec decoder plan/ONNX path for `variant`, building the TRT plan from ONNX once if needed.
fn resolve_codec_path(plans: &std::path::Path, fallback: &std::path::Path, variant: &str) -> Result<PathBuf> {
    if crate::backend::current().is_ort() {
        let stem = crate::codec_plan_stem(variant);
        let candidate = plans.join(format!("{stem}.{}", crate::backend::current().ext()));
        if candidate.exists() {
            return Ok(candidate);
        }
        let generic = plans.join(format!("codec_decoder.{}", crate::backend::current().ext()));
        if generic.exists() {
            return Ok(generic);
        }
        return Ok(fallback.to_path_buf());
    }
    let candidate = crate::codec_search_variant(Some(plans), variant);
    let chosen = if candidate.exists() { candidate } else if fallback.exists() { fallback.to_path_buf() } else { candidate };
    crate::build::ensure_codec_variant(plans, &chosen, variant)
}

impl App {
    pub fn new(cfg: ServerConfig) -> Result<Arc<Self>> {
        let front = Frontend::load(&FrontendConfig {
            tokenizer_json: cfg.tokenizer_json.clone(),
            data_dir: cfg.box_dir.join(r"irodori-tts\wrapper\data"),
            // KATARIBE_USER_DICT: tests use their own file instead of the user's dictionary
            user_dictionary: Some(std::env::var_os("KATARIBE_USER_DICT").map(PathBuf::from)
                .unwrap_or_else(|| cfg.box_dir.join("user_dictionary.json"))),
            mecab_dll: std::fs::read_dir(cfg.box_dir.join(r".local\venv\Lib\site-packages\fugashi.libs")).ok()
                .and_then(|mut d| d.find_map(|e| e.ok().map(|e| e.path()).filter(|p| p.extension().map(|x| x == "dll").unwrap_or(false)))),
            mecab_dicdir: Some(cfg.box_dir.join(r".local\venv\Lib\site-packages\unidic_lite\dicdir")).filter(|p| p.exists()),
        })?;
        let catalog = Catalog::scan(&speaker_dirs(&cfg.box_dir), &cfg.box_dir.join(r"speakers\thumbnails\default-speaker.png"), 768)?;
        // KATARIBE_SETTINGS: tests use their own settings file
        let settings_path = std::env::var_os("KATARIBE_SETTINGS").map(PathBuf::from)
            .unwrap_or_else(|| {
                // the dev checkout keeps it in work/rust_engine; an installed engine keeps it next to its exe's folder
                let dev = cfg.box_dir.join("work").join("rust_engine").join("rust-settings.json");
                let own = crate::rust_dir();
                if !dev.exists() && own.is_dir() { own.join("rust-settings.json") } else { dev }
            });
        let mut settings = default_settings();
        // first run: carry over the Python editor's settings (seed, split, steps ...); later runs keep our own file
        let source = if settings_path.exists() { settings_path.clone() } else { cfg.box_dir.join(r"irodori-tts\editor-settings.json") };
        if let Ok(text) = std::fs::read_to_string(&source) {
            if let Ok(Value::Object(saved)) = serde_json::from_str::<Value>(&text) {
                for (k, v) in saved {
                    settings[k] = v;
                }
            }
        }
        // the backend is the one chosen at start (KATARIBE_BACKEND / --backend)
        settings["backend"] = json!(editor_backend());
        let cache_dir = cache_dir(&cfg.box_dir);
        let v5_dict = Arc::new(v5_split_dict::Dictionary::new(&cache_dir));
        let roots = storage::StorageRoots {
            box_dir: cfg.box_dir.clone(),
            models_dir: std::env::var_os("IRODORI_MODEL_DIR").map(PathBuf::from).unwrap_or_else(|| cfg.box_dir.join("models")),
            hf_home: std::env::var_os("IRODORI_HF_HOME").map(PathBuf::from).unwrap_or_else(|| cache_dir.join("huggingface")),
            cache_dir,
            plans_root: cfg.plans.clone(),
        };
        let registry = models::Registry::scan(&cfg.plans, &cfg.dit);
        if !registry.outdated_common.is_empty() {
            bail!("{}", registry.outdated_common.join(" / "));
        }
        for m in &registry.outdated {
            eprintln!("[rust-engine] {m}");
        }
        if registry.entries.is_empty() && !registry.outdated.is_empty() {
            bail!("{}", registry.outdated.join(" / "));
        }
        if registry.entries.is_empty() {
            bail!("{} にモデルの plan がありません（plans/models/<id>/model.json か、text.plan などを直接置いてください）", cfg.plans.display());
        }
        // the saved model if this engine has its plans, else the default model, else the first one
        let saved = settings.get("model").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let found = registry.find(&saved, &roots.models_dir);
        let current = found.or_else(|| registry.find(models::LEGACY_SOURCE, &roots.models_dir)).unwrap_or(0);
        if found != Some(current) {
            eprintln!("[rust-engine] model {saved:?} has no plans here: using {}", registry.entries[current].label);
            settings["model"] = json!(registry.entries[current].sources.first().cloned().unwrap_or_else(|| registry.entries[current].id.clone()));
        }
        let mut catalog = catalog;
        catalog.preferred_generation = registry.entries[current].generation.clone();
        let current = registry.entries[current].id.clone();
        let codec_variant = crate::normalize_codec_decoder(
            settings.get("codec_decoder").and_then(|v| v.as_str()),
        ).unwrap_or(crate::DEFAULT_CODEC_DECODER);
        settings["codec_decoder"] = json!(codec_variant);
        let codec = resolve_codec_path(&cfg.plans, &cfg.codec, codec_variant)?;
        let asr = crate::asr_timeline::Timeline::new(&cfg.box_dir);
        let (threads, idle) = asr_knobs(&settings);
        asr.configure(threads, idle);
        Ok(Arc::new(App {
            cfg,
            token: random_token(),
            catalog: RwLock::new(catalog),
            front,
            engine: Mutex::new(EngineState { pipeline: None, v5: None, model: current.clone(), last_used: Instant::now(), released: true }),
            context: ContextStore::default(),
            settings: Mutex::new(settings),
            settings_path,
            logs: Mutex::new(Vec::new()),
            registry: RwLock::new(registry),
            current: RwLock::new(current),
            roots,
            storage: storage::Storage::default(),
            codec: RwLock::new(codec),
            takes: Mutex::new(Vec::new()),
            v5_dict,
            v5_tok: Mutex::new(None),
            timings: Mutex::new((0, std::collections::VecDeque::new())),
            asr,
        }))
    }

    /// Load the selected model's plans (v4 or v5).
    fn preload(&self) -> Result<()> {
        if self.current_model().is_v5() { self.with_v5(|_| Ok(())) } else { self.with_pipeline(|_| Ok(())) }
    }

    /// Whether the selected model's lines are cut at the words of the v5 split dictionary (token_split_state's `listed`).
    fn v5_splitting(&self) -> bool {
        let on = self.settings.lock().unwrap().get("token_split_threshold").and_then(|v| v.as_str()) != Some("none");
        on && self.current_model().is_v5()
    }

    /// The selected model is about to be loaded: see in the background whether a newer split dictionary is published.
    fn look_for_v5_dictionary(self: &Arc<Self>) {
        if self.v5_splitting() {
            let app = self.clone();
            self.v5_dict.look(move |m| app.log(m));
        }
    }

    /// Speakers with several model variants use the one of the selected model's generation (name.v5.speaker...).
    fn sync_catalog_generation(&self) {
        let generation = self.current_model().generation.clone();
        let mut cat = self.catalog.write().unwrap();
        cat.preferred_generation = generation;
    }

    /// The model the editor selected.
    fn current_model(&self) -> models::ModelEntry {
        let reg = self.registry.read().unwrap();
        let id = self.current.read().unwrap().clone();
        reg.entries.iter().find(|m| m.id == id).unwrap_or(&reg.entries[0]).clone()
    }

    /// Look at the plans folder again (a model was deleted or added).
    fn rescan_models(&self) {
        let fresh = models::Registry::scan(&self.cfg.plans, &self.cfg.dit);
        if !fresh.entries.is_empty() {
            *self.registry.write().unwrap() = fresh;
        }
    }

    /// third_party_licenses.dependency_licenses: licenses.json + runtime-licenses(.local).json of the editor
    fn dependency_licenses(&self) -> Value {
        let public = self.cfg.box_dir.join(r"voicevox-editor\public");
        let runtime = if public.join("runtime-licenses.local.json").is_file() { "runtime-licenses.local.json" } else { "runtime-licenses.json" };
        let mut out = Vec::new();
        for name in ["licenses.json", runtime] {
            if let Some(Value::Array(v)) = std::fs::read_to_string(public.join(name)).ok().and_then(|t| serde_json::from_str(&t).ok()) {
                out.extend(v);
            }
        }
        Value::Array(out)
    }

    /// editor_engine._report_synthesis: the newest 12 lines for the inspect dialog's speed view.
    fn record_timing(&self, line: TimingLine) {
        let (backend, model, codec) = {
            let s = self.settings.lock().unwrap();
            (s.get("backend").and_then(|v| v.as_str()).unwrap_or("trt").to_string(),
             s.get("model").cloned().unwrap_or(Value::Null), s.get("codec_decoder").cloned().unwrap_or(Value::Null))
        };
        let text = ["irodori_text", "kana"].iter()
            .find_map(|k| line.query.get(*k).and_then(|v| v.as_str()).filter(|s| !s.is_empty())).unwrap_or("").to_string();
        let phases: Vec<(&str, f64)> = line.phases.into_iter().filter(|(_, v)| *v >= 0.05).collect();
        let audio = (line.audio_sec > 0.0).then_some(line.audio_sec);
        let timestamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
        let mut t = self.timings.lock().unwrap();
        t.0 += 1;
        let item = json!({
            "id": t.0, "timestamp": timestamp, "text": text,
            "speaker": if line.speaker.is_empty() { NO_SPEAKER } else { line.speaker },
            "backend": format!("rust-{backend}"), "model": model, "codecDecoder": codec, "steps": line.steps,
            "continuation": line.continuation, "totalMs": (line.total_ms * 10.0).round() / 10.0,
            "audioSec": audio.map(|a| (a * 1000.0).round() / 1000.0),
            "rtf": audio.map(|a| (line.total_ms / 1e3 / a * 1e4).round() / 1e4),
            "groups": group_phase_ms(&phases, line.total_ms),
            "rawPhases": phases.iter().map(|(n, v)| json!({"name": n, "ms": (v * 10.0).round() / 10.0})).collect::<Vec<_>>(),
            "vram": vram_snapshot(line.pools, line.peak),
            "cudaGraph": line.cuda_graph,
        });
        t.1.push_front(item);
        t.1.truncate(12);
    }

    /// editor_engine.timings: the speed view's history and the current VRAM.
    fn timings(&self) -> Value {
        let items: Vec<Value> = self.timings.lock().unwrap().1.iter().cloned().collect();
        let s = self.settings.lock().unwrap();
        json!({"items": items, "backend": s.get("backend").and_then(|v| v.as_str()).map(|b| format!("rust-{b}")),
               "model": s.get("model"), "codecDecoder": s.get("codec_decoder"), "vram": vram_snapshot(None, None)})
    }

    fn log(&self, msg: impl Into<String>) {
        let msg = msg.into();
        eprintln!("[rust-engine] {msg}");
        let mut l = self.logs.lock().unwrap();
        l.push(msg);
        let n = l.len();
        if n > 80 {
            l.drain(..n - 80);
        }
    }

    fn setting_bool(&self, key: &str) -> bool {
        self.settings.lock().unwrap().get(key).and_then(|v| v.as_bool()).unwrap_or(false)
    }

    /// Load the plans on first use (and after a low-VRAM unload).
    fn with_pipeline<T>(&self, f: impl FnOnce(&mut Pipeline) -> Result<T>) -> Result<T> {
        let mut st = self.engine.lock().unwrap_or_else(|e| {
            self.engine.clear_poison();
            e.into_inner()
        });
        let m = self.current_model();
        if m.is_v5() {
            bail!("この操作は v5 のモデル（{}）にはまだ対応していません", m.label);
        }
        if st.pipeline.is_some() && st.model != m.id {
            st.pipeline = None; // another model was selected since the plans were loaded
        }
        if st.pipeline.is_none() {
            st.v5 = None;
            let t = Instant::now();
            let codec_path = self.codec.read().unwrap().clone();
            let mut p = Pipeline::load_with(&m.dir, &self.cfg.plans, &m.dit, &codec_path)
                .with_context(|| format!("モデル {} の plan を読み込めませんでした", m.label))?;
            st.model = m.id.clone();
            if self.setting_bool("low_vram") {
                p.chunk_frames = Some(150);
            }
            self.log(format!("plans loaded in {:.2}s ({})", t.elapsed().as_secs_f64(), m.id));
            vram_line("loaded", Some((p.bufs.bytes(), p.scratch.bytes())), None);
            st.pipeline = Some(p);
        }
        let out = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(st.pipeline.as_mut().unwrap()))) {
            Ok(out) => out,
            Err(p) => {
                // the pipeline may be half-way through a request: drop it, the next line reloads it (~2 s)
                st.pipeline = None;
                let msg = p.downcast_ref::<&str>().map(|s| s.to_string())
                    .or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "panic".into());
                self.log(format!("engine panic: {msg}"));
                Err(anyhow!("internal error: {msg}"))
            }
        };
        st.last_used = Instant::now();
        st.released = false;
        out
    }

    /// IdleRelease: return the scratch and per-request buffers after IDLE_RELEASE; with low VRAM,
    /// drop every plan after LOW_VRAM_UNLOAD (the next line reloads them, about 2 s).
    fn idle_loop(self: Arc<Self>) {
        loop {
            std::thread::sleep(Duration::from_millis(500));
            if self.asr.release_if_idle() {
                self.log(format!("idle: released the ASR model after {} idle minutes", self.asr.idle_minutes()));
            }
            let low = self.setting_bool("low_vram");
            let Ok(mut st) = self.engine.try_lock() else { continue };
            let idle = st.last_used.elapsed();
            if low && (st.pipeline.is_some() || st.v5.is_some()) && idle >= LOW_VRAM_UNLOAD {
                st.pipeline = None;
                st.v5 = None;
                st.released = true;
                drop(st);
                self.log("idle: unloaded the plans (low VRAM)");
                vram_line("unloaded", None, None);
                continue;
            }
            if !st.released && idle >= (if low { Duration::from_secs(1) } else { IDLE_RELEASE }) {
                if let Some(p) = st.pipeline.as_mut() {
                    p.release();
                    vram_line("idle-release", Some((p.bufs.bytes(), p.scratch.bytes())), None);
                }
                if let Some(p) = st.v5.as_mut() {
                    p.release();
                    vram_line("idle-release", Some((p.bufs.bytes(), p.scratch.bytes())), None);
                }
                st.released = true;
            }
        }
    }

    fn split_options(&self, on: bool) -> SplitOptions {
        let s = self.settings.lock().unwrap();
        let threshold = match s.get("token_split_threshold").and_then(|v| v.as_str()).unwrap_or("-13") {
            "none" => None,
            t => t.parse::<f32>().ok(),
        };
        SplitOptions {
            threshold: if on { threshold } else { None },
            bunsetsu: on && s.get("token_split_bunsetsu").and_then(|v| v.as_bool()).unwrap_or(false),
        }
    }

    /// voicevox_engine.VoicevoxAdapter.synthesize + _synthesize + tts_cli.IrodoriTTS.synthesize.
    /// Returns the WAV and, when streaming, hands decoded windows to `sink`.
    fn synthesize(&self, query: &Value, speaker_id: i64, sink: Option<&mut dyn FnMut(&[f32])>) -> Result<(Vec<u8>, Vec<f32>)> {
        let out = self.synthesize_with(query, speaker_id, sink, None)?;
        self.remember_take(query, speaker_id, &out.0);
        Ok(out)
    }

    /// `override_embedding`: a speaker embedding instead of the style's speaker (the mix preview,
    /// tts_cli's speaker_tensor_override); the style must be 話者なし.
    fn synthesize_with(&self, query: &Value, speaker_id: i64, sink: Option<&mut dyn FnMut(&[f32])>,
                       override_embedding: Option<Vec<f32>>) -> Result<(Vec<u8>, Vec<f32>)> {
        if self.current_model().is_v5() {
            return self.synthesize_v5(query, speaker_id, sink, override_embedding);
        }
        let t_request = Instant::now();
        let mut marks: Vec<(&str, f64)> = Vec::new(); // prepare breakdown for the debug log
        let mut mark = |name: &'static str| marks.push((name, t_request.elapsed().as_secs_f64() * 1e3));
        let mut audio_in_ms = 0.0; // decoding / encoding reference or context audio (codec encoder)
        let english = query.get("irodori_english_reading").and_then(|v| v.as_str()).unwrap_or("katakana");
        let kana_style = query.get("irodori_kana_style").and_then(|v| v.as_str()).unwrap_or("katakana");
        let spacing = query.get("irodori_english_spacing").and_then(|v| v.as_str()).unwrap_or("keep");
        let token_split = query.get("irodori_token_split").and_then(|v| v.as_str()).unwrap_or("on");
        if !["katakana", "hiragana", "off"].contains(&english) {
            bail!("irodori_english_reading must be one of katakana, hiragana, off");
        }
        if !["katakana", "hiragana"].contains(&kana_style) {
            bail!("irodori_kana_style must be one of katakana, hiragana");
        }
        if !["keep", "join"].contains(&spacing) {
            bail!("irodori_english_spacing must be one of keep, join");
        }
        if !["on", "off"].contains(&token_split) {
            bail!("irodori_token_split must be one of on, off");
        }
        let reading = ReadingOptions { english: english.into(), kana_style: kana_style.into(), spacing: spacing.into() };
        let split = self.split_options(token_split == "on");
        mark("options");
        let acting = self.setting_bool("acting_tags");
        let raw = query.get("irodori_text").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
            .or_else(|| query.get("kana").and_then(|v| v.as_str())).unwrap_or("");
        let text = self.front.engine_text(raw, acting, &reading);
        mark("engine_text");
        if text.is_empty() {
            bail!("audio query does not contain text (irodori_text/kana)");
        }
        if self.front.normalized(&text).is_empty() {
            bail!("text became empty after normalization.");
        }
        let model = self.current_model();
        let supports_prefix = model.blockwise;
        let prefix_seconds = model.prefix_seconds;
        // editor_engine: 「前のセリフから続けて生成」(blockwise) off -> no context audio;
        // 「次のセリフも読んで生成」(blockwise_lookahead) off -> no next text
        let blockwise = self.setting_bool("blockwise");
        let lookahead_on = blockwise && self.setting_bool("blockwise_lookahead");
        let next_text = match query.get("irodori_next_text").and_then(|v| v.as_str()).filter(|_| lookahead_on) {
            Some(n) if !n.is_empty() && supports_prefix => {
                let t = self.front.engine_next_text(n, acting, &reading);
                if t.is_empty() || self.front.normalized(&t).is_empty() { None } else { Some(t) }
            }
            _ => None,
        };
        let chars = text.chars().count();
        mark("next_text");
        if chars > MAX_TEXT_CHARS {
            bail!("セリフが長すぎます（{chars}文字 / 上限{MAX_TEXT_CHARS}文字）。句読点の位置で分割してください");
        }
        let catalog = self.catalog.read().unwrap();
        let name = catalog.id_to_name.get(&speaker_id).cloned().ok_or_else(|| anyhow!("unknown speaker style id: {speaker_id}"))?;
        let speaker_name = if name == NO_SPEAKER { String::new() } else { name };
        mark("catalog_lock");

        let default_steps = self.settings.lock().unwrap().get("default_steps").and_then(|v| v.as_u64()).unwrap_or(16) as f64;
        let steps = num(query, "irodori_steps", default_steps, 1.0, 80.0, "1 and 80")?;
        if steps.fract() != 0.0 {
            bail!("irodori_steps must be an integer between 1 and 80");
        }
        if !crate::backend::current().is_ort() && steps as i64 > TRT_MAX_STEPS {
            bail!("ステップ数は {TRT_MAX_STEPS} までです（TensorRT の adaLN plan が {TRT_MAX_STEPS} ステップまでで作られています）");
        }
        let steps = steps as usize;
        let cfg_text = num(query, "irodori_cfg_text", 3.0, 0.0, 20.0, "0 and 20")?;
        let mut cfg_speaker = num(query, "irodori_cfg_speaker", DEFAULT_CFG_SPEAKER, 0.0, 20.0, "0 and 20")?;
        let cfg_caption = num(query, "irodori_cfg_caption", 3.0, 0.0, 20.0, "0 and 20")?;
        let cfg_range = num(query, "irodori_cfg_range", 0.75, 0.0, 1.0, "0 and 1")?;
        let cfg_min_t = if cfg_range > 0.0 { 1.0 - 0.5 * cfg_range } else { 2.0 };
        let schedule = match query.get("irodori_schedule") {
            None | Some(Value::Null) => "sway",
            Some(v) => match v.as_str() {
                Some(s @ ("sway" | "linear")) => s,
                _ => bail!("irodori_schedule must be linear or sway"),
            },
        };
        // editor_engine always takes sway_coeff from the settings
        let sway = self.settings.lock().unwrap().get("sway_coeff").and_then(|v| v.as_f64()).unwrap_or(-1.0);
        let sway = if schedule == "linear" { 0.0 } else { sway } as f32;
        let caption_strength = num(query, "irodori_caption_strength", 1.0, 0.0, 1.0, "0 and 1")? as f32;
        let speaker_strength = num(query, "irodori_speaker_strength", 1.0, 0.0, 1.0, "0 and 1")?;
        // reference audio: encoded by the codec encoder; its output is always watermarked
        let reference_raw = match query.get("irodori_reference_audio").filter(|v| !v.is_null()) {
            Some(r) => {
                let url = r.get("dataUrl").and_then(|v| v.as_str()).unwrap_or("");
                if !url.starts_with("data:audio/") || !url.contains(";base64,") {
                    bail!("irodori reference audio must be a base64 audio data URL");
                }
                let encoded = url.split_once(',').unwrap().1;
                if encoded.len() > 14_000_000 {
                    bail!("irodori reference audio is too large");
                }
                let raw = base64::engine::general_purpose::STANDARD.decode(encoded)
                    .map_err(|_| anyhow!("invalid irodori reference audio data URL"))?;
                if raw.len() > 10 * 1024 * 1024 {
                    bail!("irodori reference audio is too large");
                }
                Some(raw)
            }
            None => None,
        };
        let reference_strength_q = num(query, "irodori_reference_strength", 1.0, 0.0, 1.0, "0 and 1")? as f32;
        let additions: Vec<(String, f64)> = match query.get("irodori_additional_speakers") {
            Some(Value::Array(list)) => {
                if list.len() > 3 {
                    bail!("追加話者は最大3人までです");
                }
                let mut out = Vec::new();
                let mut seen = std::collections::HashSet::new();
                for e in list {
                    let sid = e.get("style_id").and_then(|v| v.as_i64()).ok_or_else(|| anyhow!("追加話者の指定が正しくありません"))?;
                    let n = catalog.id_to_name.get(&sid).cloned().ok_or_else(|| anyhow!("追加話者が見つかりません"))?;
                    if n == NO_SPEAKER || n == speaker_name || !seen.insert(n.clone()) {
                        bail!("追加話者が重複しているか、話者なしが指定されています");
                    }
                    out.push((n, num(e, "strength", 0.5, 0.0, 1.0, "0 and 1")?));
                }
                out
            }
            _ => Vec::new(),
        };

        // blockwise: continue from the previous line's latent
        let mut prefix = None;
        mark("query");
        // irodori_watermark: mark this output too (tts_cli.synthesize(watermark=True))
        let mut watermark = reference_raw.is_some() || query.get("irodori_watermark").and_then(|v| v.as_bool()).unwrap_or(false);
        if let Some(ctx) = query.get("irodori_context_audio").filter(|v| !v.is_null() && blockwise) {
            if supports_prefix {
                let raw = context::decode_data_url(ctx, "irodori context audio")?;
                let found = match context::pcm_digest(&raw).and_then(|d| self.context.get(&d)) {
                    Some(hit) => Some(hit),
                    None => {
                        // not made by this run: encode its tail again; such audio is watermarked like a reference
                        self.log("previous line was not generated by this engine run; encoded it again (watermarked)");
                        let tail = prefix_seconds + 0.5;
                        let t = Instant::now();
                        let latent = self.with_pipeline(|p| p.encode_context(&raw, tail))?;
                        audio_in_ms += t.elapsed().as_secs_f64() * 1e3;
                        Some((latent, true))
                    }
                };
                match found {
                    Some((latent, watermarked)) => {
                        watermark |= watermarked;
                        let prev = query.get("irodori_prev_text").and_then(|v| v.as_str())
                            .map(|t| self.front.engine_text(t, acting, &reading));
                        prefix = Some(Prefix {
                            latent,
                            tail_seconds: context::trailing_silence_seconds(&raw),
                            lead_frames: blockwise_lead_frames(prev.as_deref()),
                            seconds: prefix_seconds,
                            gap_scale: 1.0,
                            gap_max: None,
                        });
                        cfg_speaker = if cfg_speaker == DEFAULT_CFG_SPEAKER { CONTINUATION_CFG_SPEAKER } else { cfg_speaker };
                    }
                    None => {}
                }
            }
        }

        // speaker: cassette embedding * strength (+ additional speakers), or a voice-design latent
        mark("context");
        let is_voice = !speaker_name.is_empty() && catalog.speakers.iter().any(|s| s.name == speaker_name && s.is_voice);
        if is_voice && !additions.is_empty() {
            bail!("声づくりの声と追加話者は同時に使えません");
        }
        let mut reference_strength = 1.0f32;
        if reference_raw.is_some() && !additions.is_empty() {
            bail!("音声リファレンスと追加話者は同時に使えません");
        }
        let speaker = if let Some(raw) = &reference_raw {
            reference_strength = reference_strength_q;
            let t = Instant::now();
            let latent = self.with_pipeline(|p| p.encode_reference(raw))?;
            audio_in_ms += t.elapsed().as_secs_f64() * 1e3;
            Some(Speaker::Latent(latent))
        } else if is_voice {
            if speaker_strength > 0.0 {
                reference_strength = speaker_strength as f32;
                Some(Speaker::Latent(catalog.voice_latent(&speaker_name, &self.cfg.plans.join("voice_latents"))?))
            } else {
                None
            }
        } else if let Some(t) = override_embedding {
            Some(Speaker::Embedding(t.iter().map(|&v| to_bf(v)).collect()))
        } else {
            // tts_cli.mix_line_speakers on the cassette's bf16 values (speaker_make::line_mix)
            let base = if !speaker_name.is_empty() && speaker_strength > 0.0 {
                Some((catalog.embedding(&speaker_name)?, speaker_strength))
            } else {
                None
            };
            let mut added = Vec::new();
            for (n, st) in &additions {
                if *st > 0.0 {
                    added.push((catalog.embedding(n)?, *st));
                }
            }
            // a speaker made from audio (speaker_make) carries watermark=1: mark its output like reference audio
            let used: Vec<&String> = base.as_ref().map(|_| &speaker_name).into_iter()
                .chain(additions.iter().filter(|(_, st)| *st > 0.0).map(|(n, _)| n)).collect();
            if used.iter().any(|n| catalog.metadata(n).get("watermark").map(|v| v == "1").unwrap_or(false)) {
                watermark = true;
            }
            crate::speaker_make::line_mix(base, &added).map(|t| Speaker::Embedding(t.iter().map(|&v| to_bf(v)).collect()))
        };
        drop(catalog);
        mark("speaker");

        let seed = match query.get("irodori_seed") {
            Some(Value::Null) => { let mut b = [0u8; 8]; getrandom::fill(&mut b).ok(); u64::from_le_bytes(b) >> 1 }
            Some(v) => v.as_i64().ok_or_else(|| anyhow!("irodori_seed must be an integer"))? as u64,
            None => self.settings.lock().unwrap().get("seed").and_then(|v| v.as_u64()).unwrap_or(4763674),
        };
        let seconds = match query.get("irodori_seconds") {
            None | Some(Value::Null) => None,
            Some(_) => Some(num(query, "irodori_seconds", 0.0, 0.1, 60.0, "0.1 and 60")?),
        };
        let speed = num(query, "speedScale", 1.0, SPEED_SCALE_MIN, SPEED_SCALE_MAX, "0.25 and 4")?;
        let caption_text = query.get("irodori_caption").and_then(|v| v.as_str()).map(|s| s.trim()).unwrap_or("");
        let caption = if caption_text.is_empty() {
            None
        } else {
            let (ids, mask) = self.front.caption_tokens(caption_text)?;
            Some(Caption { ids, mask, strength: caption_strength })
        };
        let length_check = query.get("irodori_length_check").and_then(|v| v.as_str()).unwrap_or("on") == "on";
        mark("caption");

        let (tokens, lookahead_line): (Tokens, Option<Tokens>) = match &next_text {
            Some(next) => (to_tokens(self.front.tokens_joined(&text, next, &split)?), Some(to_tokens(self.front.tokens(&text, &split)?))),
            None => (to_tokens(self.front.tokens(&text, &split)?), None),
        };
        let last_punct = tokens_last_punct(&self.front, &text, &next_text, &split)?;
        mark("tokens");
        let req = SynthRequest {
            tokens,
            lookahead_line,
            last_token_is_punct: last_punct,
            duration_features: Vec::new(),
            edge_cap_frames: if supports_prefix { Some(BLOCKWISE_EDGE_CAP_FRAMES) } else { None },
            speaker,
            reference_strength,
            caption,
            cfg_caption: cfg_caption as f32,
            steps,
            cfg_text: cfg_text as f32,
            cfg_speaker: cfg_speaker as f32,
            cfg_min_t,
            cfg_max_t: 1.0,
            sway,
            duration_scale: 1.0 / speed.max(0.1),
            seconds,
            seed,
            noise: None,
            tail_silence_max: if supports_prefix { Some(BLOCKWISE_TAIL_SILENCE_MAX) } else { None },
            prefix,
            length_check,
            watermark,
        };
        let prefix_frames = req.prefix.as_ref().map(|pf| pf.latent.len() / crate::engine::LATENT_DIM);
        let prepare_ms = t_request.elapsed().as_secs_f64() * 1e3 - audio_in_ms;
        if crate::debug_on() {
            let mut last = 0.0;
            let parts: Vec<String> = marks.iter().map(|(n, t)| { let d = t - last; last = *t; format!("{n}={d:.2}") }).collect();
            self.log(format!("prepare detail: {}", parts.join(" ")));
        }
        let t_synth = Instant::now();
        let lookahead = req.lookahead_line.is_some();
        // the peak for every line: the speed view shows it, not only debug mode
        let sampler = Some(crate::gpu::VramSampler::start());
        let mut pools = None;
        let mut cuda_graph = Value::Null;
        let out = self.with_pipeline(|p| {
            let counters = |d: &crate::engine::Dit| (d.calls, d.graph_launches, d.graph_captures);
            let before = counters(&p.dit);
            let r = match sink {
                Some(s) => p.synth_stream(&req, s),
                None => p.synth(&req),
            };
            pools = Some((p.bufs.bytes(), p.scratch.bytes()));
            cuda_graph = dit_cuda_graph(p.dit.graphs_enabled(), before, counters(&p.dit));
            r
        });
        let peak = sampler.map(|s| s.finish());
        let out = out?;
        self.log(format!("synth done: frames={} audio={:.2}s total={:.0}ms passes={} length_check={} prefix={} lookahead={} speaker={}",
                         out.latent_steps, out.audio.len() as f64 / 48000.0, out.times.total, out.times.passes,
                         out.length_check, prefix_frames.map(|f| format!("{f} frames")).unwrap_or_else(|| "none".into()), lookahead,
                         if speaker_name.is_empty() { NO_SPEAKER } else { &speaker_name }));
        let synth_wall_ms = t_synth.elapsed().as_secs_f64() * 1e3;
        let t_wav = Instant::now();
        let pcm = pcm16(&out.audio);
        let wav = wav_from_pcm(&pcm, 48000);
        if supports_prefix {
            // the digest of the samples just written (no need to parse the WAV back)
            // hashed on another thread; the next line's lookup waits for it
            self.context.put_deferred(wav[44..].to_vec(), out.kept_latent.clone(), watermark);
        }
        let tm = &out.times;
        // one line per request for tools/speed_bench.py (ms)
        self.log(format!("stages: prepare={prepare_ms:.2} audio_in={audio_in_ms:.2} text={:.2} dur={:.2} kv={:.2} adaln={:.2} sample={:.2} plan={:.2}                           trim={:.2} decode={:.2} watermark={:.2} pipeline={:.2} wait={:.2} wav={:.2} passes={} total={:.2}",
                         tm.text, tm.dur, tm.kv, tm.adaln, tm.sample, tm.plan, tm.trim, tm.decode, tm.watermark, tm.total,
                         (synth_wall_ms - tm.total).max(0.0), t_wav.elapsed().as_secs_f64() * 1e3, tm.passes,
                         t_request.elapsed().as_secs_f64() * 1e3));
        let wav_ms = t_wav.elapsed().as_secs_f64() * 1e3;
        self.record_timing(TimingLine {
            query, speaker: &speaker_name, steps, continuation: prefix_frames.is_some(),
            total_ms: t_request.elapsed().as_secs_f64() * 1e3, audio_sec: out.audio.len() as f64 / 48000.0,
            phases: vec![("prepare", prepare_ms), ("audio_in", audio_in_ms), ("text_encode", tm.text), ("predict_duration", tm.dur),
                         ("context_kv", tm.kv), ("adaln", tm.adaln), ("sample_rf", tm.sample), ("trim", tm.trim),
                         ("decode_latent", tm.decode), ("watermark", tm.watermark), ("load_wait", (synth_wall_ms - tm.total).max(0.0)),
                         ("wav", wav_ms)],
            pools: pools.map(|(a, b)| a + b), peak, cuda_graph,
        });
        if crate::debug_on() {
            let (backend, model, default_steps) = {
                let s = self.settings.lock().unwrap();
                (py_repr(s.get("backend")), py_repr(s.get("model")), py_repr(s.get("default_steps")))
            };
            let q = |k: &str| py_repr(query.get(k));
            let total = t_request.elapsed().as_secs_f64();
            let audio_s = out.audio.len() as f64 / 48000.0;
            let rtf = if audio_s > 0.0 { format!("{:.2}x", total / audio_s) } else { "-".into() };
            let speaker_label = if speaker_name.is_empty() { "話者なし".to_string() } else { speaker_name.clone() };
            let s = |ms: f64| format!("{:.2}s", ms / 1e3);
            let phases = format!("prepare={} text={} dur={} kv={} adaln={} sample_rf={} trim={} decode_latent={} watermark={} wav={}",
                                 s(prepare_ms), s(tm.text), s(tm.dur), s(tm.kv), s(tm.adaln), s(tm.sample), s(tm.trim), s(tm.decode),
                                 s(tm.watermark), s(t_wav.elapsed().as_secs_f64() * 1e3));
            // docs/DEBUG_CONSOLE.md (main): one [timing] line, then the old synth done line, then [vram]
            static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let word = |v: &str| v.split_whitespace().collect::<Vec<_>>().join("_");
            let sec = |ms: f64| format!("{:.3}", ms / 1e3);
            let mut timing = format!("[timing] seq={seq} total={total:.3} audio={} rtf={} chars={} steps={} speaker={} backend=rust model={}",
                                     if audio_s > 0.0 { format!("{audio_s:.3}") } else { "-".into() },
                                     if audio_s > 0.0 { format!("{:.2}", total / audio_s) } else { "-".into() },
                                     raw.chars().count(), word(&match query.get("irodori_steps") { None | Some(Value::Null) => default_steps.clone(), v => py_repr(v) }), word(&speaker_label), word(&model));
            for (name, ms) in [("prepare", prepare_ms), ("text_encode", tm.text), ("predict_duration", tm.dur), ("kv", tm.kv),
                               ("adaln", tm.adaln), ("sample_rf", tm.sample), ("trim", tm.trim), ("decode_latent", tm.decode),
                               ("watermark", tm.watermark), ("wav", t_wav.elapsed().as_secs_f64() * 1e3)] {
                if ms >= 10.0 {
                    timing += &format!(" phase.{name}={}", sec(ms));
                }
            }
            println!("{timing}");
            println!("[irodori] synth done: total={total:.2}s audio={audio_s:.2}s rtf={rtf} wav={}B speaker={speaker_label} text={}chars steps={} schedule={} seconds={} seed={} cfg={}/{}/{} cfg_range={} backend={backend} model={model} | phases: {phases}",
                     wav.len(), raw.chars().count(), q("irodori_steps"), q("irodori_schedule"), q("irodori_seconds"), q("irodori_seed"),
                     q("irodori_cfg_text"), q("irodori_cfg_caption"), q("irodori_cfg_speaker"), q("irodori_cfg_range"));
            vram_line("synth", pools, peak);
        }
        Ok((wav, out.audio))
    }
}

/// Python's str() of a JSON value (None / True / [a, b] ...), for the debug lines.
fn py_repr(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "None".into(),
        Some(Value::Bool(b)) => if *b { "True".into() } else { "False".into() },
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) => format!("[{}]", a.iter().map(|x| py_repr(Some(x))).collect::<Vec<_>>().join(", ")),
        Some(other) => other.to_string(),
    }
}

/// One generated line for the inspect dialog's speed view (editor_engine._report_synthesis).
struct TimingLine<'a> {
    query: &'a Value,
    speaker: &'a str,
    steps: usize,
    continuation: bool,
    total_ms: f64,
    audio_sec: f64,
    /// (stage, ms) as measured; stages under 0.05 ms are left out
    phases: Vec<(&'static str, f64)>,
    /// bytes of this engine's own buffers
    pools: Option<usize>,
    /// the highest whole-GPU use while the line was generated (bytes)
    peak: Option<usize>,
    /// how the line used CUDA graph replay (editor_engine._cuda_graph_report)
    cuda_graph: Value,
}

/// The speed view's CUDA graph entry for the DiT plan calls of one line: counters before and after
/// (calls, launches, captures) and whether graphs are on.
fn dit_cuda_graph(enabled: bool, before: (usize, usize, usize), after: (usize, usize, usize)) -> Value {
    if !enabled {
        return json!({"enabled": false, "reason": "既定でオフ（KATARIBE_CUDA_GRAPH=1 で DiT に使う）", "parts": []});
    }
    let calls = after.0.saturating_sub(before.0);
    let launches = after.1.saturating_sub(before.1);
    let captures = after.2.saturating_sub(before.2);
    let parts = if calls > 0 {
        vec![json!({"name": "dit", "label": "DiT", "replays": launches.saturating_sub(captures), "captures": captures,
                    "eager": calls.saturating_sub(launches)})]
    } else {
        Vec::new()
    };
    json!({"enabled": true, "reason": null, "parts": parts})
}

/// editor_engine._group_phase_ms: 前処理 / 言語予測 / 生成 / デコード. What the stages leave of the total
/// (the request around them) goes to 前処理 as "overhead".
fn group_phase_ms(phases: &[(&str, f64)], total_ms: f64) -> Value {
    const GROUPS: [(&str, &str); 4] = [("preprocess", "前処理"), ("duration", "言語予測"), ("generate", "生成"), ("decode", "デコード")];
    let round = |v: f64| (v * 10.0).round() / 10.0;
    let mut ms = [0.0f64; 4];
    let mut details: [Vec<Value>; 4] = Default::default();
    for &(name, v) in phases {
        let g = match name {
            "predict_duration" => 1,
            "sample_rf" | "sample_pdd" | "sample_meanflow" | "trim" => 2,
            "decode_latent" | "watermark" | "wav" => 3,
            _ => 0,
        };
        ms[g] += v;
        details[g].push(json!({"name": name, "ms": round(v)}));
    }
    let summed: f64 = ms.iter().sum();
    if total_ms > summed + 0.5 {
        ms[0] += total_ms - summed;
        details[0].push(json!({"name": "overhead", "ms": round(total_ms - summed)}));
    }
    Value::Array(GROUPS.iter().enumerate()
        .map(|(i, (key, label))| json!({"key": key, "label": label, "ms": round(ms[i]), "details": details[i]}))
        .collect())
}

/// The whole-GPU use when the engine started (the CUDA context and other apps); what the engine adds counts from it.
fn vram_base() -> Option<usize> {
    static BASE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *BASE.get_or_init(|| crate::gpu::vram_info().map(|v| v.0))
}

/// The speed view's VRAM: usedMb / totalMb the whole GPU, reservedMb what the engine added since it started
/// (plans, workspaces, TensorRT's own memory), allocMb its own buffers, peakMb the engine's share at the line's peak.
fn vram_snapshot(pools: Option<usize>, peak: Option<usize>) -> Value {
    let Some((used, total)) = crate::gpu::vram_info() else { return Value::Null };
    let base = vram_base().unwrap_or(0);
    let mb = |b: usize| b / 1048576;
    json!({"usedMb": mb(used), "totalMb": mb(total), "reservedMb": mb(used.saturating_sub(base)),
           "peakMb": mb(peak.unwrap_or(used).max(used).saturating_sub(base)), "allocMb": mb(pools.unwrap_or(0))})
}

/// Debug mode: one VRAM line. used/total/free are the whole GPU (cuMemGetInfo); engine is the growth since the
/// first reading in this process (plans, workspaces, TensorRT's own memory), buffers/scratch the pools this
/// engine allocated, peak the highest whole-GPU use while the line was generated.
fn vram_line(event: &str, pools: Option<(usize, usize)>, peak: Option<usize>) {
    if !crate::debug_on() {
        return;
    }
    let Some((used, total)) = crate::gpu::vram_info() else { return };
    let base = vram_base().unwrap_or(used);
    if event == "startup" {
        return; // only takes the baseline (the CUDA context and other apps), no line
    }
    let mb = |b: usize| b / 1048576;
    // docs/DEBUG_CONSOLE.md: synth / loaded / idle (plus unloaded for the low-VRAM unload)
    let event = match event { "idle-release" => "idle", e => e };
    // self = growth since startup (plans, workspaces, TensorRT's own memory, our pools)
    let mut line = format!("[vram] event={event} used_mb={} total_mb={} self_mb={}", mb(used), mb(total), mb(used.saturating_sub(base)));
    if let Some(p) = peak {
        line += &format!(" peak_mb={}", mb(p.saturating_sub(base)));
    }
    if let Some((bufs, scratch)) = pools {
        line += &format!(" buffers_mb={} scratch_mb={}", mb(bufs), mb(scratch));
    }
    println!("{line}");
}

fn to_tokens(t: kataribe_frontend::Tokens) -> Tokens {
    Tokens { ids: t.ids, mask: t.mask, edge_mask: t.edge_mask }
}

fn tokens_last_punct(front: &Frontend, text: &str, next: &Option<String>, split: &SplitOptions) -> Result<bool> {
    Ok(match next {
        Some(n) => front.tokens_joined(text, n, split)?.last_token_is_punct,
        None => front.tokens(text, split)?.last_token_is_punct,
    })
}

// ---------------------------------------------------------------------------------------- HTTP

fn header<'a>(req: &'a tiny_http::Request, name: &str) -> Option<&'a str> {
    req.headers().iter().find(|h| h.field.as_str().as_str().eq_ignore_ascii_case(name)).map(|h| h.value.as_str())
}

fn loopback_host(req: &tiny_http::Request) -> bool {
    let host = header(req, "Host").unwrap_or("");
    let hostname = if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host.rsplit_once(':').map(|(h, _)| h).unwrap_or(host)
    };
    matches!(hostname, "127.0.0.1" | "localhost" | "::1")
}

fn bootstrap_allowed(req: &tiny_http::Request) -> bool {
    loopback_host(req) && header(req, "Origin").map(|o| ALLOWED_ORIGINS.contains(&o)).unwrap_or(false)
}

fn native_client(req: &tiny_http::Request) -> bool {
    if header(req, "Origin").is_some() {
        return false;
    }
    if !matches!(header(req, "Sec-Fetch-Site").unwrap_or("none"), "none" | "same-origin") {
        return false;
    }
    req.remote_addr().map(|a| a.ip().is_loopback()).unwrap_or(false) && loopback_host(req)
}

fn hdr(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).unwrap()
}

fn cors(req: &tiny_http::Request) -> Vec<Header> {
    let mut h = vec![hdr("Access-Control-Allow-Headers", "Content-Type, X-Irodori-Session"),
                     hdr("Access-Control-Allow-Methods", "GET,POST,PUT,DELETE,OPTIONS")];
    if let Some(o) = header(req, "Origin").filter(|o| ALLOWED_ORIGINS.contains(o)) {
        h.push(hdr("Access-Control-Allow-Origin", o));
        h.push(hdr("Vary", "Origin"));
    }
    h
}

/// Debug mode: the access log in the Python engine's form (BaseHTTPRequestHandler: "METHOD target HTTP/1.1" status -),
/// so the launcher's LOG_SKIP_PATTERNS drop the same lines.
fn access_log(req: &tiny_http::Request, status: u16) {
    if crate::debug_on() {
        eprintln!("[voicevox] \"{} {} HTTP/1.1\" {status} -", req.method(), req.url());
    }
}

fn respond(req: tiny_http::Request, status: u16, body: Vec<u8>, ctype: &str, extra: Vec<Header>) {
    access_log(&req, status);
    let mut r = Response::from_data(body).with_status_code(StatusCode(status)).with_header(hdr("Content-Type", ctype));
    for h in cors(&req).into_iter().chain(extra) {
        r = r.with_header(h);
    }
    let _ = req.respond(r);
}

enum Reply {
    Data(u16, Vec<u8>, String, Vec<Header>),
    Stream(Value, i64),
}

impl Reply {
    fn json(status: u16, v: &Value) -> Reply {
        Reply::Data(status, serde_json::to_vec(v).unwrap(), "application/json; charset=utf-8".into(), vec![])
    }
    fn data(status: u16, body: Vec<u8>, ctype: &str, extra: Vec<Header>) -> Reply {
        Reply::Data(status, body, ctype.into(), extra)
    }
}

fn json_resp(req: tiny_http::Request, status: u16, v: &Value) {
    respond(req, status, serde_json::to_vec(v).unwrap(), "application/json; charset=utf-8", vec![]);
}

fn read_body(req: &mut tiny_http::Request, limit: usize) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    req.as_reader().take(limit as u64 + 1).read_to_end(&mut buf)?;
    if buf.len() > limit {
        bail!("request body is too large");
    }
    Ok(buf)
}

fn query_params(url: &str) -> Vec<(String, String)> {
    url.split_once('?').map(|(_, q)| q).unwrap_or("").split('&').filter(|s| !s.is_empty()).map(|kv| {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        let dec = |s: &str| urlencoding_decode(&s.replace('+', " "));
        (dec(k), dec(v))
    }).collect()
}

fn urlencoding_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() + 0 && i + 2 <= b.len() - 1 {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn param<'a>(params: &'a [(String, String)], key: &str) -> Option<&'a str> {
    params.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

fn connect_waves(waves: &Value) -> Result<Vec<u8>> {
    let list = waves.as_array().filter(|l| !l.is_empty()).ok_or_else(|| anyhow!("WAV の配列が必要です"))?;
    let mut rate = None;
    let mut samples: Vec<f32> = Vec::new();
    for item in list {
        let s = item.as_str().ok_or_else(|| anyhow!("WAV は base64 の文字列で指定してください"))?;
        let raw = base64::engine::general_purpose::STANDARD.decode(s).map_err(|e| anyhow!("WAV を読めません: {e}"))?;
        let mut r = hound::WavReader::new(std::io::Cursor::new(raw)).map_err(|e| anyhow!("WAV を読めません: {e}"))?;
        let spec = r.spec();
        if spec.channels != 1 {
            bail!("サンプリングレートかチャンネル数が揃っていません");
        }
        match rate {
            None => rate = Some(spec.sample_rate),
            Some(x) if x != spec.sample_rate => bail!("サンプリングレートかチャンネル数が揃っていません"),
            _ => {}
        }
        match (spec.sample_format, spec.bits_per_sample) {
            (hound::SampleFormat::Int, 16) => samples.extend(r.samples::<i16>().map_while(|v| v.ok()).map(|v| v as f32 / 32768.0)),
            (hound::SampleFormat::Float, _) => samples.extend(r.samples::<f32>().map_while(|v| v.ok())),
            (hound::SampleFormat::Int, b) => samples.extend(r.samples::<i32>().map_while(|v| v.ok()).map(|v| v as f32 / (1i64 << (b - 1)) as f32)),
        }
    }
    Ok(wav_bytes(&samples, rate.unwrap()))
}

// ---- speakers without Python: from audio, mixes (editor_engine.mix_* / line_mix_save)
impl App {
    fn refresh_catalog(&self) -> Result<()> {
        let fresh = Catalog::scan(&speaker_dirs(&self.cfg.box_dir), &self.cfg.box_dir.join(r"speakers\thumbnails\default-speaker.png"), 768)?;
        *self.catalog.write().unwrap() = fresh;
        self.sync_catalog_generation();
        Ok(())
    }

    fn speaker_ids_of(&self, name: &str) -> Value {
        let cat = self.catalog.read().unwrap();
        let style = cat.speakers.iter().find(|s| s.name == name);
        json!({"speakerUuid": catalog::uuid5(name), "styleId": style.map(|s| s.style_id)})
    }

    /// editor_engine.mix_speakers: speakers with an embedding of the model's width (no voices)
    fn mix_speakers(&self) -> Value {
        let cat = self.catalog.read().unwrap();
        Value::Array(cat.speakers.iter().filter(|s| s.path.is_some() && !s.is_voice)
            .map(|s| json!({"id": s.name, "name": s.display_name})).collect())
    }

    /// editor_engine.mix_recipes: *.mix.json (version 1, 16 tokens) below the speaker folders
    fn mix_recipes(&self) -> Value {
        let mut files = Vec::new();
        for d in speaker_dirs(&self.cfg.box_dir) {
            let mut stack = vec![d];
            while let Some(dir) = stack.pop() {
                let Ok(entries) = std::fs::read_dir(&dir) else { continue };
                for e in entries.flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if p.to_string_lossy().ends_with(".mix.json") {
                        files.push(p);
                    }
                }
            }
        }
        files.sort();
        let mut out = Vec::new();
        for p in files {
            if out.len() >= 100 {
                break;
            }
            if std::fs::metadata(&p).map(|m| m.len() > 128_000).unwrap_or(true) {
                continue;
            }
            let Some(v) = std::fs::read_to_string(&p).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) else { continue };
            if v.get("version").and_then(|x| x.as_i64()) != Some(1) || v.get("tokens").and_then(|t| t.as_array()).map(|t| t.len()) != Some(16) {
                continue;
            }
            let name = p.file_name().unwrap().to_string_lossy().trim_end_matches(".mix.json").to_string();
            out.push(json!({"name": name, "tokens": v["tokens"]}));
        }
        Value::Array(out)
    }

    fn mix_tensor(&self, payload: &Value) -> Result<Vec<f32>> {
        let tokens = mix_tokens(payload)?;
        let cat = self.catalog.read().unwrap();
        crate::speaker_make::compose_mix(&tokens, &mut |name: &str| {
            if !cat.has(name) || cat.speakers.iter().any(|s| s.name == name && s.is_voice) {
                bail!("invalid or duplicate speaker: {name}");
            }
            cat.embedding(name)
        })
    }

    fn mix_preview(&self, payload: &Value) -> Result<Vec<u8>> {
        let text = payload.get("text").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty() && s.chars().count() <= MAX_TEXT_CHARS)
            .ok_or_else(|| anyhow!("text must contain 1 to {MAX_TEXT_CHARS} characters"))?;
        let tensor = self.mix_tensor(payload)?;
        let (seed, steps) = {
            let s = self.settings.lock().unwrap();
            (s.get("seed").cloned().unwrap_or(json!(4763674)), s.get("default_steps").cloned().unwrap_or(json!(16)))
        };
        let query = json!({"irodori_text": text, "irodori_seed": seed, "irodori_steps": steps,
                           "irodori_cfg_text": 3.0, "irodori_cfg_speaker": 3.0, "irodori_cfg_caption": 3.0});
        Ok(self.synthesize_with(&query, 0, None, Some(tensor))?.0)
    }

    fn mix_save(&self, payload: &Value) -> Result<Value> {
        let name = payload.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if !(1..=48).contains(&name.len()) || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
            bail!("name must be 1-48 ASCII letters, digits, _ or -");
        }
        let tensor = self.mix_tensor(payload)?;
        if tensor.iter().all(|&v| v == 0.0) {
            bail!("at least one token must contain a speaker");
        }
        let folder = save_root()?.join(name);
        // a v5 model's mix is a v5 speaker (name.v5.speaker.safetensors, irodori_generation in the header)
        let generation = self.current_model().generation;
        let gen_tag = if generation == "v5" { ".v5" } else { "" };
        let target = folder.join(format!("{name}{gen_tag}.speaker.safetensors"));
        if target.exists() || self.catalog.read().unwrap().has(name) {
            bail!("speaker name already exists");
        }
        let meta = std::collections::HashMap::from([("irodori_generation".to_string(), generation)]);
        crate::speaker_make::save_speaker(&target, &tensor, false, meta)?;
        std::fs::write(folder.join(format!("{name}.mix.json")),
                       serde_json::to_vec_pretty(&json!({"version": 1, "tokens": payload["tokens"]}))?)?;
        self.refresh_catalog()?;
        Ok(json!({"name": name}))
    }

    /// editor_engine.line_mix_save: the base speaker + additional speakers as one bf16 embedding, the same values
    /// the synthesis uses (so the saved speaker at strength 1 is the same voice).
    fn line_mix_save(&self, payload: &Value) -> Result<Value> {
        let name = check_speaker_name(payload.get("name").and_then(|v| v.as_str()).unwrap_or(""))?;
        let cat = self.catalog.read().unwrap();
        let speaker_for = |v: Option<&Value>| -> Result<String> {
            v.and_then(|x| if x.is_boolean() { None } else { x.as_i64() }).and_then(|id| cat.id_to_name.get(&id).cloned())
                .ok_or_else(|| anyhow!("話者が見つかりません。話者一覧を更新してください"))
        };
        let base = speaker_for(payload.get("speakerStyleId"))?;
        let base_strength = strength_of(payload.get("speakerStrength"))?;
        let additions = payload.get("additionalSpeakers").and_then(|v| v.as_array()).filter(|l| !l.is_empty() && l.len() <= 3)
            .ok_or_else(|| anyhow!("追加話者を1〜3人選んでから保存してください"))?;
        let mut added: Vec<(String, f64)> = Vec::new();
        for e in additions {
            let n = speaker_for(e.get("styleId"))?;
            if n == NO_SPEAKER || n == base || added.iter().any(|(a, _)| *a == n) {
                bail!("追加話者が重複しているか、話者なしが指定されています");
            }
            added.push((n, strength_of(e.get("strength"))?));
        }
        if cat.has(&name) {
            bail!("「{name}」という話者はもうあります。別の名前にしてください");
        }
        let base_emb = if base != NO_SPEAKER && base_strength > 0.0 { Some((cat.embedding(&base)?, base_strength)) } else { None };
        let mut embs = Vec::new();
        for (n, s) in &added {
            embs.push((if *s > 0.0 { cat.embedding(n)? } else { Vec::new() }, *s));
        }
        let marked = std::iter::once(&base).chain(added.iter().map(|(n, _)| n))
            .any(|n| cat.metadata(n).get("watermark").map(|v| v == "1").unwrap_or(false));
        drop(cat);
        let tensor = crate::speaker_make::line_mix(base_emb, &embs)
            .filter(|t| t.iter().any(|&v| v != 0.0)).ok_or_else(|| anyhow!("強度がすべて0なので保存できません"))?;
        let folder = save_root()?.join("組み合わせた話者");
        let generation = self.current_model().generation;
        let gen_tag = if generation == "v5" { ".v5" } else { "" };
        let target = folder.join(format!("{name}{gen_tag}.768.speaker.safetensors"));
        let recipe = folder.join(format!("{name}.line-mix.json"));
        if target.exists() || recipe.exists() {
            bail!("「{name}」という話者はもうあります。別の名前にしてください");
        }
        let mut meta = std::collections::HashMap::from([("irodori_generation".to_string(), generation)]);
        if marked {
            meta.insert("watermark".to_string(), "1".to_string()); // made from a speaker made from audio
        }
        crate::speaker_make::save_speaker(&target, &tensor, true, meta)?;
        std::fs::write(&recipe, serde_json::to_vec_pretty(&json!({
            "version": 1, "speaker": base, "speakerStrength": base_strength,
            "additionalSpeakers": added.iter().map(|(n, s)| json!({"speaker": n, "strength": s})).collect::<Vec<_>>(),
            "speakerDim": 768,
        }))?)?;
        self.refresh_catalog()?;
        Ok(json!({"name": name, "speakerUuid": catalog::uuid5(&name)}))
    }

    /// New: a speaker from audio clips (speaker_make). Body {name, audio: [{dataUrl, name?}] | dataUrl,
    /// tokens? (16; 0 = all, up to 64), maxSeconds? (60), watermark? (true)}.
    fn speaker_from_audio(&self, payload: &Value) -> Result<Value> {
        let name = check_speaker_name(payload.get("name").and_then(|v| v.as_str()).unwrap_or(""))?;
        if self.catalog.read().unwrap().has(&name) {
            bail!("「{name}」という話者はもうあります。別の名前にしてください");
        }
        let items: Vec<Value> = match payload.get("audio") {
            Some(Value::Array(l)) => l.clone(),
            Some(v @ Value::String(_)) => vec![json!({"dataUrl": v})],
            Some(v @ Value::Object(_)) => vec![v.clone()],
            _ => bail!("audio に音声（data URL）を1つ以上指定してください"),
        };
        if items.is_empty() || items.len() > 2000 {
            bail!("audio は1〜2000件で指定してください");
        }
        let mut clips = Vec::new();
        for (i, it) in items.iter().enumerate() {
            let raw = context::decode_data_url(it, "speaker audio")?;
            let label = it.get("name").and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| format!("clip{i}"));
            clips.push((label, raw));
        }
        let tokens = payload.get("tokens").and_then(|v| v.as_u64()).unwrap_or(crate::speaker_make::DEFAULT_TOKENS as u64) as usize;
        let max_seconds = num(payload, "maxSeconds", crate::speaker_make::DEFAULT_SECONDS, 1.0, 81.0, "1 and 81")?;
        let watermark = payload.get("watermark").and_then(|v| v.as_bool()).unwrap_or(true);
        let opt = crate::speaker_make::MakeOptions { tokens, max_seconds, trim: true };
        let made = self.with_pipeline(|p| crate::speaker_make::make_from_clips(p, &clips, &opt))?;
        let folder = save_root()?.join("音声から作った話者").join(&name);
        let target = folder.join(format!("{name}.speaker.safetensors"));
        if target.exists() {
            bail!("「{name}」という話者はもうあります。別の名前にしてください");
        }
        let meta: std::collections::HashMap<String, String> = [
            ("trainer", "kataribe-rs speaker_make v1".to_string()), ("init", "zeroshot".into()), ("steps", "0".into()),
            ("tokens", made.tokens.to_string()), ("source", "audio".into()), ("seconds", format!("{:.2}", made.seconds)),
            ("watermark", if watermark { "1" } else { "0" }.into()),
        ].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        crate::speaker_make::save_speaker(&target, &made.embedding, false, meta)?;
        let sha = |b: &[u8]| catalog::sha256_hex(b);
        std::fs::write(folder.join(format!("{name}.from-audio.json")), serde_json::to_vec_pretty(&json!({
            "version": 1, "name": name, "engine": "kataribe-rs",
            "tokens": made.tokens, "seconds": made.seconds, "maxSeconds": max_seconds, "watermark": watermark,
            "clipsUsed": made.clips_used, "clipsSkipped": made.clips_skipped,
            "clips": clips.iter().map(|(n, b)| json!({"name": n, "sha256": sha(b)})).collect::<Vec<_>>(),
        }))?)?;
        self.refresh_catalog()?;
        self.log(format!("speaker from audio: {name} ({} tokens, {:.1}s of {} clips, encode {:.0} ms, speaker {:.0} ms)",
                         made.tokens, made.seconds, made.clips_used, made.encode_ms, made.speaker_ms));
        let mut out = json!({"name": name, "tokens": made.tokens, "seconds": made.seconds, "clipsUsed": made.clips_used,
                             "clipsSkipped": made.clips_skipped, "encodeMs": made.encode_ms, "speakerMs": made.speaker_ms,
                             "watermark": watermark});
        let ids = self.speaker_ids_of(&name);
        out["speakerUuid"] = ids["speakerUuid"].clone();
        out["styleId"] = ids["styleId"].clone();
        Ok(out)
    }
}

// ---- voice design: save the engine's own takes as voices (editor_engine.voice_* / _line_take)
const TAKE_LIMIT: usize = 24;

impl App {
    /// speakers/声づくり/ of every speaker folder the catalog reads (the first one a voice is found in wins)
    fn voice_roots(&self) -> Vec<PathBuf> {
        speaker_dirs(&self.cfg.box_dir)
    }

    /// where a new voice is written (the speaker folder: the save folder if one is named, else <box>/speakers)
    fn voice_save_root(&self) -> PathBuf {
        self.speaker_folder()
    }

    fn take_key(query: &Value, speaker_id: i64) -> String {
        // json.dumps(sort_keys=True): serde_json maps are sorted too
        context::fast_key(serde_json::to_string(&json!({"speaker": speaker_id, "query": query})).unwrap_or_default().as_bytes())
    }

    /// _remember_take: a result made without reference audio can be saved as a voice later
    fn remember_take(&self, query: &Value, speaker_id: i64, wav: &[u8]) {
        if query.get("irodori_reference_audio").map(|v| !v.is_null()).unwrap_or(false) {
            return;
        }
        let text = query.get("irodori_text").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
            .or_else(|| query.get("kana").and_then(|v| v.as_str())).unwrap_or("").to_string();
        let take = voices::Take {
            wav: wav.to_vec(), text,
            caption: query.get("irodori_caption").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            seed: query.get("irodori_seed").cloned().unwrap_or(Value::Null),
            steps: query.get("irodori_steps").cloned().unwrap_or(Value::Null),
            model: self.settings.lock().unwrap().get("model").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            speaker: self.catalog.read().unwrap().id_to_name.get(&speaker_id).cloned().unwrap_or_default(),
        };
        let key = Self::take_key(query, speaker_id);
        let mut takes = self.takes.lock().unwrap();
        takes.retain(|(k, _)| *k != key);
        takes.push((key, take));
        let n = takes.len();
        if n > TAKE_LIMIT {
            takes.drain(..n - TAKE_LIMIT);
        }
    }

    /// _line_take: the take of a line from its conditions (the engine's last result, or made again from a fixed seed)
    fn line_take(&self, payload: &Value) -> Result<voices::Take> {
        let query = payload.get("query").filter(|q| q.is_object());
        let speaker = payload.get("speaker").filter(|s| !s.is_boolean()).and_then(|s| s.as_i64());
        let (Some(query), Some(speaker)) = (query, speaker) else { bail!("セリフの合成条件（query と speaker）を指定してください") };
        if query.get("irodori_reference_audio").map(|v| !v.is_null()).unwrap_or(false) {
            bail!("音声参照を使ったセリフの声は保存できません");
        }
        let key = Self::take_key(query, speaker);
        let find = || self.takes.lock().unwrap().iter().find(|(k, _)| *k == key).map(|(_, t)| t.clone());
        if let Some(t) = find() {
            return Ok(t);
        }
        if query.get("irodori_seed").map(|v| v.is_null()).unwrap_or(true) {
            bail!("このセリフで生成した音声が見つかりません。もう一度生成してから保存してください（シードを固定しておくと、エンジンを再起動した後でも保存できます）");
        }
        validate_query(query)?;
        self.synthesize(query, speaker, None)?;
        find().ok_or_else(|| anyhow!("このセリフで生成した音声が見つかりません。もう一度生成してください"))
    }

    /// the voice's latent with the loaded model's codec (GPU)
    fn encode_voice(&self, wav: &[u8]) -> Result<Vec<f32>> {
        let (channels, rate) = crate::audio::decode_audio(wav)?;
        if self.current_model().is_v5() {
            return self.with_v5(|p| p.encode_audio(&channels, rate));
        }
        self.with_pipeline(|p| p.encode_audio(&channels, rate))
    }

    fn latent_dir(&self) -> PathBuf {
        self.cfg.plans.join("voice_latents")
    }

    fn voice_save(&self, payload: &Value) -> Result<Value> {
        let payload = payload.as_object().map(|_| payload).ok_or_else(|| anyhow!("request must be an object"))?;
        let take = self.line_take(payload)?;
        let id = voices::create(&self.voice_save_root(), &self.voice_roots(), &self.latent_dir(), &take, payload.get("name"), payload.get("icon"),
                                &mut |wav| self.encode_voice(wav))?;
        self.refresh_catalog()?;
        self.log(format!("voice saved: {id}"));
        Ok(json!({"id": id, "speakerUuid": catalog::uuid5(&id)}))
    }

    fn voice_update(&self, payload: &Value) -> Result<Value> {
        let payload = payload.as_object().map(|_| payload).ok_or_else(|| anyhow!("request must be an object"))?;
        let take = if payload.get("query").map(|q| !q.is_null()).unwrap_or(false) { Some(self.line_take(payload)?) } else { None };
        let id = voices::update(&self.voice_roots(), &self.latent_dir(), payload.get("id").and_then(|v| v.as_str()).unwrap_or(""),
                                payload.get("name"), take.as_ref(), payload.get("icon"), &mut |wav| self.encode_voice(wav))?;
        self.refresh_catalog()?;
        Ok(json!({"id": id}))
    }

    fn voice_delete(&self, payload: &Value) -> Result<Value> {
        let payload = payload.as_object().map(|_| payload).ok_or_else(|| anyhow!("request must be an object"))?;
        voices::delete(&self.voice_roots(), &self.latent_dir(), payload.get("id").and_then(|v| v.as_str()).unwrap_or(""))?;
        self.refresh_catalog()?;
        Ok(json!({"deleted": true}))
    }
}

impl App {
    /// The .safetensors under the models folder that this engine has plans for (relative paths, like Python's list).
    fn local_models(&self) -> Vec<String> {
        let dir = &self.roots.models_dir;
        let reg = self.registry.read().unwrap();
        let mut out: Vec<String> = reg.entries.iter().flat_map(|m| m.sources.iter())
            .filter(|src| dir.join(src.as_str()).is_file()).cloned().collect();
        out.sort();
        out.dedup();
        out
    }

    fn status(&self) -> Value {
        let settings = self.settings.lock().unwrap().clone();
        // busy (a line or the start-up preload holds the engine): answer at once instead of waiting for it
        let loaded = self.engine.try_lock().map(|s| s.pipeline.is_some() || s.v5.is_some()).unwrap_or(true);
        let threshold = settings.get("token_split_threshold").and_then(|v| v.as_str()).unwrap_or("-13").to_string();
        let model = self.current_model();
        let source = settings.get("model").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let info = model.info(&source, settings.get("default_steps").cloned().unwrap_or(json!(16)));
        let listed = self.v5_splitting();
        json!({
            "settings": settings, "loaded": loaded,
            "models": self.local_models(), "modelFolder": self.roots.models_dir.to_string_lossy(),
            "speakerFolder": self.speaker_folder().to_string_lossy(),
            // this engine's own list: every model it has plans for, and the strings that select each
            "engineModels": self.registry.read().unwrap().entries.iter().map(|m| m.summary()).collect::<Vec<_>>(),
            "asr": self.asr.status(),
            "modelInfo": info,
            // v5 has no score threshold: only the words of its split dictionary are cut
            "tokenSplit": {"threshold": threshold, "applies": threshold != "none" && !model.is_v5(), "modelTokenizer": model.tokenizer_repo,
                           "listed": listed, "listedWords": if listed { self.v5_dict.words() } else { 0 },
                           "bunsetsu": settings.get("token_split_bunsetsu").cloned().unwrap_or(json!(false)),
                           "bunsetsuAvailable": self.front.bunsetsu_available()},
            "availableBackends": {"trt": editor_backend() == "trt", "cpu": editor_backend() == "cpu", "cuda": false,
                                  "radeon": editor_backend() == "radeon"},
            "progress": {"active": false, "percent": 100, "stage": if loaded { "ready" } else { "idle" }},
            "logs": self.logs.lock().unwrap().clone(),
        })
    }

    /// GET /irodori/storage
    /// POST /irodori/timeline, as editor_engine.asr_timeline: {text, wav (base64), speaker} -> the time of each
    /// character; {available: false, ...} while the model is missing or downloading (the first use fetches it)
    fn timeline_reply(&self, body: &Value) -> Reply {
        let text = body.get("text").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        if text.is_empty() {
            return Reply::json(400, &json!({"detail": "text is required"}));
        }
        let chars = text.chars().count();
        if chars > MAX_TEXT_CHARS {
            return Reply::json(400, &json!({"detail": format!("text is too long: {chars} > {MAX_TEXT_CHARS}")}));
        }
        let folder = self.asr.folder.to_string_lossy().to_string();
        if !self.asr.available() {
            if std::env::var("IRODORI_ASR_AUTO_DOWNLOAD").ok().as_deref() == Some("0") {
                return Reply::json(200, &json!({"available": false, "reason": "ASR model is not installed", "modelFolder": folder, "text": text}));
            }
            let wait = std::env::var("IRODORI_ASR_WAIT_SECONDS").ok().and_then(|s| s.parse::<f64>().ok()).unwrap_or(45.0).max(0.0);
            let logs = self.logs_handle();
            let state = self.asr.fetcher.ensure(&self.asr.folder, std::time::Duration::from_secs_f64(wait),
                                                std::sync::Arc::new(move |m: String| logs(m)));
            if !state.ready {
                let reason = if state.pending {
                    self.log("asr timeline: waiting for the ASR model download");
                    "ASR model is downloading".to_string()
                } else {
                    format!("ASR model is not installed ({})", state.error.as_deref().unwrap_or("download failed"))
                };
                return Reply::json(200, &json!({"available": false, "reason": reason, "downloading": state.pending,
                                                "modelFolder": folder, "text": text}));
            }
        }
        let Some(payload) = body.get("wav").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
            return Reply::json(409, &json!({"detail": "no cached audio for this text; send the line's audio as wav"}));
        };
        let raw = match base64::engine::general_purpose::STANDARD.decode(payload.trim()) {
            Ok(b) => b,
            Err(e) => return Reply::json(400, &json!({"detail": format!("wav is not base64: {e}")})),
        };
        let samples = match crate::asr_timeline::decode_wav(&raw) {
            Ok(s) => s,
            Err(e) => return Reply::json(400, &json!({"detail": format!("{e:#}")})),
        };
        let result = self.asr.anchors(&text, &samples);
        match result {
            Ok(mut v) => {
                v["available"] = json!(true);
                v["speaker"] = body.get("speaker").cloned().unwrap_or(Value::Null);
                v["source"] = json!("request");
                let n = v["anchors"].as_array().map(|a| a.len()).unwrap_or(0);
                self.log(format!("asr timeline: {n} chars audio={}s asr={}s", v["audioSeconds"], v["asrSeconds"]));
                Reply::json(200, &v)
            }
            Err(e) => {
                self.log(format!("asr timeline failed: {e:#}"));
                Reply::json(500, &json!({"detail": format!("{e:#}")}))
            }
        }
    }

    /// a log function for threads that outlive the request (the model download)
    fn logs_handle(&self) -> impl Fn(String) + Send + Sync + 'static {
        |msg: String| eprintln!("[rust-engine] {msg}")
    }

    fn storage_status(&self) -> Value {
        let busy = matches!(self.engine.try_lock(), Err(std::sync::TryLockError::WouldBlock));
        let source = self.settings.lock().unwrap().get("model").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let model = self.current_model();
        let codec_path = self.codec.read().unwrap().clone();
        let usage = storage::Usage { selected_model: &source, current: Some(&model), active_plans: vec![&model.dit, &codec_path], busy,
                                     asr_loaded: self.asr.loaded(), asr_folder: &self.asr.folder };
        let reg = self.registry.read().unwrap();
        self.storage.scan(&self.roots, &reg.entries, &usage)
    }

    /// POST /irodori/storage/delete: Err(409) while a line is being made, Err(400) for a bad request or a failed delete
    fn storage_delete(&self, payload: &Value) -> std::result::Result<Value, (u16, String)> {
        let ids: Option<Vec<String>> = payload.get("ids").and_then(|v| v.as_array())
            .filter(|a| !a.is_empty()).and_then(|a| a.iter().map(|x| x.as_str().map(str::to_string)).collect());
        let Some(ids) = ids else { return Err((400, "削除する項目を指定してください".into())) };
        if matches!(self.engine.try_lock(), Err(std::sync::TryLockError::WouldBlock)) {
            return Err((409, "生成やモデルの読み込み中です。終わってから削除してください".into()));
        }
        // the list is made again right before deleting, so "in use" is judged on the current state
        self.storage_status();
        let deleted = self.storage.delete(&self.roots, &ids);
        self.rescan_models();
        let freed = deleted.map_err(|m| (400, m))?;
        self.log(format!("storage: deleted {} item(s), {freed} bytes", ids.len()));
        let mut out = self.storage_status();
        out["freedBytes"] = json!(freed);
        Ok(out)
    }

    /// POST /irodori/open-models | open-speakers: show the folder in Explorer
    fn open_folder(&self, speakers: bool) -> std::result::Result<Value, String> {
        let folder = if speakers { self.speaker_folder() } else { self.roots.models_dir.clone() };
        std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
        // KATARIBE_NO_OPEN=1: answer without opening a window (tests)
        if std::env::var_os("KATARIBE_NO_OPEN").is_none() {
            std::process::Command::new("explorer").arg(&folder).spawn().map_err(|e| e.to_string())?;
        }
        Ok(json!({"opened": folder.to_string_lossy()}))
    }

    /// POST /irodori/shutdown: answer, return the GPU memory and leave the process
    fn shutdown_soon(self: &Arc<Self>) {
        let app = self.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300)); // the answer is on its way out
            app.log("shutdown requested");
            let mut st = app.engine.lock().unwrap_or_else(|e| e.into_inner());
            st.pipeline = None; // frees the plans, buffers and the CUDA context's allocations
            st.v5 = None;
            drop(st);
            std::process::exit(0);
        });
    }

    /// Where speakers live: the folder new speakers are saved to if one is named, else <box>/speakers.
    fn speaker_folder(&self) -> PathBuf {
        save_root().unwrap_or_else(|_| self.cfg.box_dir.join("speakers"))
    }

    /// POST /irodori/settings: check everything first, then apply (a bad value changes nothing).
    fn configure(self: &Arc<Self>, value: &Value) -> Result<()> {
        let obj = value.as_object().ok_or_else(|| anyhow!("設定はオブジェクトで指定してください"))?;
        let mut next = self.settings.lock().unwrap().clone();
        let before_low = next.get("low_vram").and_then(|v| v.as_bool()).unwrap_or(false);
        let splitting = |s: &Value| s.get("token_split_threshold").and_then(|v| v.as_str()) != Some("none");
        let was_splitting = splitting(&next);
        let before_codec = crate::normalize_codec_decoder(
            next.get("codec_decoder").and_then(|v| v.as_str()),
        ).unwrap_or(crate::DEFAULT_CODEC_DECODER).to_string();
        let mut chosen: Option<String> = None;
        for (k, v) in obj {
            if ["caption", "cfg", "steps", "t_schedule_mode", "seconds", "token_split_scope"].contains(&k.as_str()) {
                continue;
            }
            if k == "backend" && v.as_str() != Some(editor_backend()) {
                bail!("Rust 版のエンジンは起動時に選んだエンジン（{}）だけに対応しています", editor_backend());
            }
            if k == "codec_decoder" {
                let norm = crate::normalize_codec_decoder(v.as_str())?;
                next[k.as_str()] = json!(norm);
                continue;
            }
            if k == "model" {
                let source = v.as_str().map(str::trim).filter(|t| !t.is_empty())
                    .ok_or_else(|| anyhow!("モデルを指定してください"))?;
                let reg = self.registry.read().unwrap();
                match reg.find(source, &self.roots.models_dir) {
                    Some(i) => chosen = Some(reg.entries[i].id.clone()),
                    None => {
                        let known: Vec<String> = reg.entries.iter().flat_map(|m| m.sources.iter().cloned()).collect();
                        bail!("この Rust 版エンジンには「{source}」の plan がありません。使えるモデル: {}", known.join(" / "));
                    }
                }
            }
            if k == "token_split_threshold" && !["-10", "-11", "-12", "-13", "none"].contains(&v.as_str().unwrap_or("")) {
                bail!("token_split_threshold must be one of -10, -11, -12, -13, none");
            }
            if k == "default_steps" {
                let max = if crate::backend::current().is_ort() { 80 } else { TRT_MAX_STEPS };
                if !v.as_i64().map(|n| (1..=max).contains(&n)).unwrap_or(false) || v.is_f64() {
                    bail!("default_steps は1〜{max}の整数で指定してください");
                }
            }
            if k == "seed" && !v.as_i64().map(|n| (0..1i64 << 31).contains(&n)).unwrap_or(false) {
                bail!("seed は 0 以上 2^31 未満の整数で指定してください");
            }
            if k == "asr_threads" && !v.as_u64().map(|n| n <= 64).unwrap_or(false) {
                bail!("asr_threads は0〜64の整数で指定してください（0 は自動）");
            }
            if k == "asr_idle_minutes" && !v.as_u64().map(|n| n <= 1440).unwrap_or(false) {
                bail!("asr_idle_minutes は0〜1440の整数で指定してください（0 は手放さない）");
            }
            next[k.as_str()] = v.clone();
        }
        let low = next.get("low_vram").and_then(|v| v.as_bool()).unwrap_or(false);
        let after_codec = crate::normalize_codec_decoder(
            next.get("codec_decoder").and_then(|v| v.as_str()),
        ).unwrap_or(crate::DEFAULT_CODEC_DECODER).to_string();
        let changed_codec = after_codec != before_codec;
        let new_codec_path = if changed_codec {
            Some(resolve_codec_path(&self.cfg.plans, &self.cfg.codec, &after_codec)?)
        } else {
            None
        };
        let changed_model = chosen.as_ref().map(|i| *i != *self.current.read().unwrap()).unwrap_or(false);
        let split_turned_on = splitting(&next) && !was_splitting;
        // a running synthesis holds the engine: wait for it, then drop the plans of the old model / decode windows
        let mut st = self.engine.lock().unwrap_or_else(|e| {
            self.engine.clear_poison();
            e.into_inner()
        });
        if let Some(dir) = self.settings_path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = self.settings_path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&next)?)?;
        std::fs::rename(&tmp, &self.settings_path)?;
        let (threads, idle) = asr_knobs(&next);
        *self.settings.lock().unwrap() = next;
        if self.asr.configure(threads, idle) {
            self.log(format!("asr timeline: released the ASR model (threads -> {threads})"));
        }
        if let Some(path) = new_codec_path {
            *self.codec.write().unwrap() = path;
            st.pipeline = None;
            st.v5 = None;
            st.released = true;
            self.log(format!("codec_decoder: {after_codec}"));
        }
        if let (true, Some(i)) = (changed_model, chosen) {
            *self.current.write().unwrap() = i;
            st.pipeline = None;
            st.v5 = None;
            st.released = true;
            drop(st);
            self.sync_catalog_generation();
            self.log(format!("model: {}", self.current_model().label));
        } else {
            if low != before_low {
                st.pipeline = None; // reload with the new decode windows
                st.v5 = None;
            }
            drop(st);
        }
        if changed_model || changed_codec || low != before_low || split_turned_on {
            self.look_for_v5_dictionary();
        }
        if split_turned_on {
            self.v5_dict.current(|m| self.log(m)); // the reply tells how many words are in use
        }
        Ok(())
    }

    fn route(self: &Arc<Self>, req: &mut tiny_http::Request) -> Result<Reply> {
        let url = req.url().to_string();
        let path = url.split('?').next().unwrap_or("").to_string();
        let params = query_params(&url);
        let method = req.method().clone();
        let authorized = native_client(req) || (bootstrap_allowed(req) && header(req, "X-Irodori-Session") == Some(self.token.as_str()));
        Ok(match (&method, path.as_str()) {
                (Method::Options, _) => {
                    if bootstrap_allowed(req) { Reply::data(204, vec![], "text/plain", vec![]) } else { Reply::data(403, b"forbidden".to_vec(), "text/plain", vec![]) }
                }
                (Method::Get, "/irodori/session") => {
                    if bootstrap_allowed(req) { Reply::json(200, &json!({"token": self.token})) } else { Reply::json(403, &json!({"detail": "invalid local origin/host"})) }
                }
                (Method::Get, "/version") => Reply::json(200, &json!(ENGINE_VERSION)),
                (Method::Get, "/core_versions") => Reply::json(200, &json!([ENGINE_VERSION])),
                // voicevox_engine._openapi_document(), written out once (the schema table is the same as validate_query's)
                (Method::Get, "/openapi.json") => Reply::data(200, include_bytes!("openapi.json").to_vec(), "application/json; charset=utf-8", vec![]),
                (Method::Get, "/speakers") => Reply::json(200, &self.catalog.read().unwrap().speakers_payload()),
                (Method::Get, "/irodori/speaker_bundle") => {
                    if !authorized { return Ok(Reply::json(403, &json!({"detail": "invalid local origin/session"}))); }
                    let host = header(req, "Host").unwrap_or("127.0.0.1").to_string();
                    let cat = self.catalog.read().unwrap();
                    let infos: serde_json::Map<String, Value> = cat.speakers.iter().map(|s| (s.uuid.clone(), cat.info_payload(s, Some(&host)))).collect();
                    let body = json!({"speakers": cat.speakers_payload(), "speaker_infos": infos});
                    drop(cat);
                    Reply::json(200, &body)
                }
                (Method::Get, "/engine_manifest") | (Method::Get, "/engine_manifest.json") => {
                    let steps = self.settings.lock().unwrap().get("default_steps").cloned().unwrap_or(json!(16));
                    Reply::json(200, &json!({
                        "manifest_version": "0.13.1", "name": "Irodori (editor)", "brand_name": "Irodori-TTS",
                        "irodori_checkpoint": self.current_model().label, "uuid": catalog::uuid5("editor"),
                        "url": "https://github.com/Rose3a/kataribe", "icon": TINY_PNG, "default_sampling_rate": 48000,
                        "frame_rate": 93.75, "terms_of_service": "", "update_infos": [], "dependency_licenses": self.dependency_licenses(),
                        "supported_features": {"adjust_mora_pitch": false, "adjust_phoneme_length": false, "adjust_speed_scale": true,
                            "adjust_pitch_scale": false, "adjust_intonation_scale": false, "adjust_volume_scale": false,
                            "adjust_pause_length": false, "interrogative_upspeak": false, "synthesis_morphing": false, "sing": false,
                            "manage_library": false, "return_resource_url": true, "apply_katakana_english": false},
                        "irodori_flow_parameterization": "rf_velocity", "irodori_flow_parameterization_source": "default",
                        "irodori_default_steps": steps, "irodori_engine": "rust",
                    }))
                }
                // the editor engine reports its own backend name "editor" here, so every flag is false
                (Method::Get, "/supported_devices") => Reply::json(200, &json!({"cpu": editor_backend() == "cpu", "cuda": false,
                                                                                "dml": editor_backend() == "radeon"})),
                (Method::Get, "/speaker_info") => {
                    let uuid = param(&params, "speaker_uuid").unwrap_or("").to_string();
                    let url_form = param(&params, "resource_format") == Some("url");
                    let host = header(req, "Host").unwrap_or("127.0.0.1").to_string();
                    let cat = self.catalog.read().unwrap();
                    let body = cat.by_uuid.get(&uuid).map(|&i| cat.info_payload(&cat.speakers[i], if url_form { Some(&host) } else { None }));
                    drop(cat);
                    match body { Some(b) => Reply::json(200, &b), None => Reply::json(404, &json!({"detail": "speaker not found"})) }
                }
                (Method::Get, p) if p.starts_with("/irodori/resource/") => {
                    if !req.remote_addr().map(|a| a.ip().is_loopback()).unwrap_or(false) {
                        return Ok(Reply::json(403, &json!({"detail": "resource access is local-only"})));
                    }
                    let digest = p.trim_start_matches("/irodori/resource/");
                    let value = self.catalog.read().unwrap().resources.get(digest).cloned();
                    match value.and_then(|v| base64::engine::general_purpose::STANDARD.decode(v).ok()) {
                        Some(data) => {
                            let mime = if data.starts_with(b"\x89PNG") { "image/png" } else if data.starts_with(b"\xff\xd8\xff") { "image/jpeg" }
                                else if data.len() > 12 && &data[8..12] == b"WEBP" { "image/webp" } else { "application/octet-stream" };
                            Reply::data(200, data, mime, vec![hdr("Cache-Control", "private, max-age=31536000, immutable")])
                        }
                        None => Reply::json(404, &json!({"detail": "speaker resource not found"})),
                    }
                }
                (Method::Get, "/is_initialized_speaker") => Reply::json(200, &json!(true)),
                (Method::Get, "/user_dict") => Reply::json(200, &self.front.user_dict_snapshot()),
                (Method::Get, "/refresh") => {
                    if !authorized { return Ok(Reply::json(403, &json!({"detail": "invalid local origin/session"}))); }
                    self.refresh_catalog()?;
                    Reply::json(200, &self.catalog.read().unwrap().speakers_payload())
                }
                (Method::Get, "/irodori/voices") | (Method::Get, "/irodori/voices/audio") | (Method::Get, "/irodori/voices/icon") => {
                    if !authorized { return Ok(Reply::json(403, &json!({"detail": "invalid local origin/session"}))); }
                    let dir = self.voice_roots();
                    if path == "/irodori/voices" {
                        return Ok(Reply::json(200, &voices::list(&dir)));
                    }
                    let id = param(&params, "id").unwrap_or("").to_string();
                    let found = if path.ends_with("/audio") {
                        voices::audio(&dir, &id).map(|b| Some((b, "audio/wav")))
                    } else {
                        voices::icon(&dir, &id).map(|b| b.map(|b| (b, "image/png")))
                    };
                    match found {
                        Ok(Some((bytes, mime))) => Reply::data(200, bytes, mime, vec![]),
                        Ok(None) => Reply::json(404, &json!({"detail": "icon not found"})),
                        Err(e) => Reply::json(404, &json!({"detail": format!("{e}")})),
                    }
                }
                (Method::Get, "/irodori/settings") => {
                    if !authorized { return Ok(Reply::json(403, &json!({"detail": "invalid local origin/session"}))); }
                    Reply::json(200, &self.status())
                }
                (Method::Get, "/irodori/timings") => {
                    if !authorized { return Ok(Reply::json(403, &json!({"detail": "invalid local origin/session"}))); }
                    Reply::json(200, &self.timings())
                }
                (Method::Get, "/irodori/mix/speakers") | (Method::Get, "/irodori/mix/recipes") => {
                    if !authorized { return Ok(Reply::json(403, &json!({"detail": "invalid local origin/session"}))); }
                    Reply::json(200, &if path.ends_with("/speakers") { self.mix_speakers() } else { self.mix_recipes() })
                }
                (Method::Get, "/irodori/backend") => Reply::json(200, &json!({
                    "backend": "rust", "version": ENGINE_VERSION, "compat": crate::ENGINE_COMPAT,
                    "features": {"speaker_train": false, "timeline": true, "model_storage": true, "model_switch": true},
                })),
                (Method::Get, "/irodori/storage") => {
                    if !authorized { return Ok(Reply::json(403, &json!({"detail": "invalid local origin/session"}))); }
                    Reply::json(200, &self.storage_status())
                }
                (Method::Get, "/irodori/speaker-train") | (Method::Get, "/irodori/speaker-train/options")
                | (Method::Get, "/irodori/speaker-train/record") => {
                    if !authorized { return Ok(Reply::json(403, &json!({"detail": "invalid local origin/session"}))); }
                    Reply::json(501, &json!({"detail": unsupported_message(&path)}))
                }
                (Method::Get, "/irodori/timeline") => {
                    // as editor_engine: GET only names the text (no audio), so it reports the model state or 409
                    if !authorized { return Ok(Reply::json(403, &json!({"detail": "invalid local origin/session"}))); }
                    self.timeline_reply(&json!({"text": param(&params, "text").unwrap_or("")}))
                }
                (Method::Get, _) => Reply::json(404, &json!({"detail": "Not Found"})),
                (_, _) if !authorized => Reply::json(403, &json!({"detail": "invalid local origin/session"})),
                (Method::Post, "/irodori/mix/preview") | (Method::Post, "/irodori/mix/save") | (Method::Post, "/irodori/line-mix/save")
                | (Method::Post, "/irodori/speaker/from-audio") => {
                    let limit = if path.ends_with("/from-audio") { 256 * 1024 * 1024 } else { MAX_BODY_BYTES };
                    let body: Value = serde_json::from_slice(&read_body(req, limit)?)?;
                    let result = match path.as_str() {
                        "/irodori/mix/preview" => self.mix_preview(&body).map(|w| Reply::data(200, w, "audio/wav", vec![])),
                        "/irodori/mix/save" => self.mix_save(&body).map(|v| Reply::json(200, &v)),
                        "/irodori/line-mix/save" => self.line_mix_save(&body).map(|v| Reply::json(200, &v)),
                        _ => self.speaker_from_audio(&body).map(|v| Reply::json(200, &v)),
                    };
                    match result {
                        Ok(r) => r,
                        Err(e) => Reply::json(400, &json!({"detail": format!("{e:#}")})),
                    }
                }
                (Method::Post, "/irodori/voices/save") | (Method::Post, "/irodori/voices/update") | (Method::Post, "/irodori/voices/delete") => {
                    let body: Value = serde_json::from_slice(&read_body(req, MAX_BODY_BYTES)?)?;
                    let result = match path.as_str() {
                        "/irodori/voices/save" => self.voice_save(&body),
                        "/irodori/voices/update" => self.voice_update(&body),
                        _ => self.voice_delete(&body),
                    };
                    match result {
                        Ok(v) => Reply::json(200, &v),
                        Err(e) => Reply::json(400, &json!({"detail": format!("{e:#}")})),
                    }
                }
                (Method::Post, "/irodori/storage/delete") => {
                    let body: Value = serde_json::from_slice(&read_body(req, MAX_BODY_BYTES)?)?;
                    match self.storage_delete(&body) {
                        Ok(v) => Reply::json(200, &v),
                        Err((status, msg)) => Reply::json(status, &json!({"detail": msg})),
                    }
                }
                (Method::Post, "/irodori/open-models") | (Method::Post, "/irodori/open-speakers") => {
                    match self.open_folder(path.ends_with("-speakers")) {
                        Ok(v) => Reply::json(200, &v),
                        Err(m) => Reply::json(500, &json!({"detail": m})),
                    }
                }
                (Method::Post, "/irodori/shutdown") => {
                    if !req.remote_addr().map(|a| a.ip().is_loopback()).unwrap_or(false) {
                        return Ok(Reply::json(403, &json!({"detail": "shutdown is local-only"})));
                    }
                    self.shutdown_soon();
                    Reply::json(200, &json!({"shutdown": true}))
                }
                (Method::Post, "/irodori/speaker-train/start") | (Method::Post, "/irodori/speaker-train/cancel")
                | (Method::Post, "/irodori/speaker-train/stop") | (Method::Post, "/irodori/pick-folder") => {
                    Reply::json(501, &json!({"detail": unsupported_message(&path)}))
                }
                (Method::Post, "/irodori/timeline") => {
                    let body: Value = serde_json::from_slice(&read_body(req, 256 * 1024 * 1024)?)?;
                    self.timeline_reply(&body)
                }
                (Method::Post, "/irodori/settings") => {
                    let body: Value = serde_json::from_slice(&read_body(req, MAX_BODY_BYTES)?)?;
                    self.configure(&body)?;
                    Reply::json(200, &self.status())
                }
                (Method::Post, "/audio_query") => {
                    let Some(text) = param(&params, "text").map(|s| s.to_string()) else {
                        return Ok(Reply::json(422, &json!({"detail": [{"loc": ["query", "text"], "msg": "必須です", "type": "missing"}]})));
                    };
                    Reply::json(200, &json!({
                        "accent_phrases": [], "speedScale": 1.0, "pitchScale": 0.0, "intonationScale": 1.0, "volumeScale": 1.0,
                        "prePhonemeLength": 0.1, "postPhonemeLength": 0.1, "outputSamplingRate": 48000, "outputStereo": false,
                        "kana": if self.current_model().is_v5() { self.front.engine_text_v5(&text, &ReadingOptions { english: "off".into(), ..Default::default() }) } else { self.front.kana(&text) },
                        "irodori_text": text,
                    }))
                }
                (Method::Post, "/synthesis") => {
                    let speaker: i64 = param(&params, "speaker").and_then(|s| s.parse().ok()).ok_or_else(|| anyhow!("speaker is required"))?;
                    let query: Value = serde_json::from_slice(&read_body(req, MAX_BODY_BYTES)?)?;
                    validate_query(&query)?;
                    let (wav, _) = self.synthesize(&query, speaker, None)?;
                    Reply::data(200, wav, "audio/wav", vec![])
                }
                (Method::Post, "/irodori/synthesis_stream") => {
                    let speaker: i64 = param(&params, "speaker").and_then(|s| s.parse().ok()).ok_or_else(|| anyhow!("speaker is required"))?;
                    let query: Value = serde_json::from_slice(&read_body(req, MAX_BODY_BYTES)?)?;
                    validate_query(&query)?;
                    Reply::Stream(query, speaker)
                }
                (Method::Post, "/connect_waves") => {
                    let body: Value = serde_json::from_slice(&read_body(req, MAX_CONNECT_BODY_BYTES)?)?;
                    Reply::data(200, connect_waves(&body)?, "audio/wav", vec![])
                }
                (Method::Post, "/initialize_speaker") => Reply::data(204, vec![], "text/plain", vec![]),
                (Method::Post, "/irodori/tokenize") if self.current_model().is_v5() => {
                    let body: Value = serde_json::from_slice(&read_body(req, MAX_BODY_BYTES)?)?;
                    Reply::json(200, &self.describe_tokens_v5(&body)?)
                }
                (Method::Post, "/irodori/tokenize") => {
                    let body: Value = serde_json::from_slice(&read_body(req, MAX_BODY_BYTES)?)?;
                    let texts: Vec<String> = body.get("texts").and_then(|v| v.as_array())
                        .filter(|l| l.len() <= 20)
                        .and_then(|l| l.iter().map(|t| t.as_str().filter(|s| s.chars().count() <= MAX_TEXT_CHARS).map(|s| s.to_string())).collect())
                        .ok_or_else(|| anyhow!("texts は {MAX_TEXT_CHARS} 文字以内の文字列の配列（20件まで）で指定してください"))?;
                    let split = self.split_options(true);
                    let mut body = self.front.describe_tokens(&texts, &split);
                    // Python says "fallback" until the model is loaded (same tokenizer file either way)
                    if self.engine.try_lock().map(|st| st.pipeline.is_none() && st.v5.is_none()).unwrap_or(false) {
                        body["source"] = json!("fallback");
                    }
                    Reply::json(200, &body)
                }
                (Method::Post, "/user_dict_word") => {
                    let word = Frontend::make_word(param(&params, "surface").unwrap_or(""), param(&params, "pronunciation").unwrap_or(""),
                                                   param(&params, "accent_type").unwrap_or("0"), param(&params, "priority").unwrap_or("5"))?;
                    Reply::json(200, &json!(self.front.user_dict_put(&word, None)?))
                }
                (Method::Post, "/import_user_dict") => {
                    let body: Value = serde_json::from_slice(&read_body(req, MAX_BODY_BYTES)?)?;
                    self.front.user_dict_import(&body, param(&params, "override").map(|v| v.eq_ignore_ascii_case("true")).unwrap_or(false))?;
                    Reply::data(204, vec![], "text/plain", vec![])
                }
                (Method::Put, p) if p.starts_with("/user_dict_word/") => {
                    let key = p.trim_start_matches("/user_dict_word/").to_string();
                    let word = Frontend::make_word(param(&params, "surface").unwrap_or(""), param(&params, "pronunciation").unwrap_or(""),
                                                   param(&params, "accent_type").unwrap_or("0"), param(&params, "priority").unwrap_or("5"))?;
                    self.front.user_dict_put(&word, Some(&key))?;
                    Reply::data(204, vec![], "text/plain", vec![])
                }
                (Method::Delete, p) if p.starts_with("/user_dict_word/") => {
                    self.front.user_dict_delete(p.trim_start_matches("/user_dict_word/"))?;
                    Reply::data(204, vec![], "text/plain", vec![])
                }
                _ => Reply::json(404, &json!({"detail": "Not Found"})),
        })
    }

    fn handle(self: &Arc<Self>, mut req: tiny_http::Request) {
        let path = req.url().split('?').next().unwrap_or("").to_string();
        match self.route(&mut req) {
            Ok(Reply::Data(status, body, ctype, extra)) => respond(req, status, body, &ctype, extra),
            Ok(Reply::Stream(query, speaker)) => self.stream_synthesis(req, &query, speaker),
            Err(e) => {
                self.log(format!("request failed: {path}: {e:#}"));
                match e.downcast_ref::<Invalid>() {
                    Some(inv) => json_resp(req, 422, &json!({"detail": inv.0})),
                    None => json_resp(req, 400, &json!({"detail": format!("{e:#}")})),
                }
            }
        }
    }

    /// POST /irodori/synthesis_stream: length-prefixed frames (u32 LE): JSON header, PCM s16le
    /// windows while decoding, the remainder from the final WAV, then an empty frame.
    fn stream_synthesis(self: &Arc<Self>, req: tiny_http::Request, query: &Value, speaker: i64) {
        let extra = cors(&req);
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(64);
        let frame = |payload: &[u8], flag: u32| -> Vec<u8> {
            let mut v = ((payload.len() as u32) | flag).to_le_bytes().to_vec();
            v.extend_from_slice(payload);
            v
        };
        let app = self.clone();
        let query = query.clone();
        let worker = std::thread::spawn(move || {
            let header = serde_json::to_vec(&json!({"sampleRate": 48000, "channels": 1, "format": "s16le"})).unwrap();
            let _ = tx.send(frame(&header, 0));
            let mut sent: Vec<u8> = Vec::new();
            let mut sent_samples = 0usize;
            let mut sink = |piece: &[f32]| {
                let pcm = to_pcm16(piece);
                sent_samples += piece.len();
                sent.extend_from_slice(&pcm);
                let _ = tx.send(frame(&pcm, 0));
            };
            match app.synthesize(&query, speaker, Some(&mut sink)) {
                Ok((wav, _)) => {
                    if let Some((samples, _)) = context::read_pcm16(&wav) {
                        let rest: Vec<u8> = samples[sent_samples.min(samples.len())..].iter().flat_map(|s| s.to_le_bytes()).collect();
                        if !rest.is_empty() {
                            sent.extend_from_slice(&rest);
                            let _ = tx.send(frame(&rest, 0));
                        }
                    }
                    let _ = tx.send(frame(&[], 0));
                    if let Some(d) = context::pcm_digest(&wav) {
                        app.context.alias(&d, &context::fast_key(&sent));
                    }
                }
                Err(e) => {
                    app.log(format!("stream failed: {e:#}"));
                    let _ = tx.send(frame(format!("{e:#}").as_bytes(), 0x8000_0000));
                }
            }
        });
        struct ChanReader { rx: std::sync::mpsc::Receiver<Vec<u8>>, buf: Vec<u8>, pos: usize }
        impl Read for ChanReader {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                while self.pos >= self.buf.len() {
                    match self.rx.recv() {
                        Ok(b) => { self.buf = b; self.pos = 0; }
                        Err(_) => return Ok(0),
                    }
                }
                let n = out.len().min(self.buf.len() - self.pos);
                out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
        }
        let mut headers = vec![hdr("Content-Type", "application/x-irodori-pcm-stream"), hdr("Cache-Control", "no-store")];
        headers.extend(extra);
        access_log(&req, 200);
        let resp = Response::new(StatusCode(200), headers, ChanReader { rx, buf: Vec::new(), pos: 0 }, None, None);
        let _ = req.respond(resp);
        let _ = worker.join();
    }
}

fn serve_one(app: &Arc<App>, req: tiny_http::Request) {
    app.handle(req);
}

pub fn run(cfg: ServerConfig) -> Result<()> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let app = App::new(cfg)?;
    let server = Arc::new(Server::http(&addr).map_err(|e| anyhow!("listen {addr}: {e}"))?);
    app.log(format!("listening on http://{addr} ({} speakers)", app.catalog.read().unwrap().speakers.len()));
    {
        let app = app.clone();
        std::thread::spawn(move || app.idle_loop());
    }
    {
        // the first tokenization builds MeCab/tokenizer state (~0.4 s): do it before the first request
        let app = app.clone();
        std::thread::spawn(move || {
            let split = app.split_options(true);
            if let Err(e) = app.front.warm_up(&split) {
                app.log(format!("front-end warm-up failed: {e:#}"));
            }
        });
    }
    app.look_for_v5_dictionary(); // while the plans load
    vram_base(); // before the plans load: the speed view counts the engine's VRAM from here
    if crate::debug_on() {
        println!("[irodori] debug mode: per-line timings, access log and VRAM are shown (KATARIBE_DEBUG / IRODORI_DEBUG)");
        vram_line("startup", None, None);
    }
    // Load the plans right away so the first line does not wait for them (~2 s). KATARIBE_PRELOAD=1 loads them
    // before accepting requests, =0 waits for the first line; with low VRAM they are loaded on demand.
    match std::env::var("KATARIBE_PRELOAD").ok().as_deref() {
        Some("0") => {}
        Some(_) => {
            app.preload().context("preload")?;
        }
        None if app.setting_bool("low_vram") => {}
        None => {
            let app = app.clone();
            std::thread::spawn(move || {
                if let Err(e) = app.preload() {
                    app.log(format!("preload failed (the first line loads the plans again): {e:#}"));
                }
            });
        }
    }
    while let Ok(req) = server.recv() {
        let app = app.clone();
        std::thread::spawn(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| serve_one(&app, req)));
        });
    }
    Ok(())
}

#[cfg(test)]
mod cuda_graph_tests {
    use super::dit_cuda_graph;

    #[test]
    fn dit_cuda_graph_counts_replays_captures_and_plain_calls() {
        // 16 steps: 1 plain call (first time these bindings are seen), 1 capture, 14 replays
        let v = dit_cuda_graph(true, (10, 5, 1), (26, 20, 2));
        let part = &v["parts"][0];
        assert_eq!(v["enabled"], true);
        assert_eq!((part["replays"].as_u64(), part["captures"].as_u64(), part["eager"].as_u64()), (Some(14), Some(1), Some(1)));
        assert_eq!(dit_cuda_graph(true, (3, 3, 1), (3, 3, 1))["parts"].as_array().map(|a| a.len()), Some(0));
        let off = dit_cuda_graph(false, (0, 0, 0), (16, 0, 0));
        assert_eq!(off["enabled"], false);
        assert!(off["reason"].as_str().is_some_and(|r| r.contains("KATARIBE_CUDA_GRAPH")));
    }
}
