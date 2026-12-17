//! The models this engine can run: one folder of plans per model, found by `model.json`.
//!
//! ```text
//! plans/                       shared by every model: codec_encoder.*, watermark.*, voice_latents/, codec_decoder.plan
//!   models/<id>/               one model (v4.1 Small family): model.json + the plans made from its weights
//!     model.json               who it is: id, label, the editor `model` strings it answers to, precision, blockwise ...
//!     text.plan dur.plan kv.plan adaln.plan dit.plan caption.plan speaker.plan assets.safetensors
//!     prefix.plan              only for a blockwise model (continue from the previous line)
//! ```
//! A folder with `text.<plan|onnx>` straight in the plans folder (the layout before per-model folders) is one more
//! model: the W8A8 blockwise model, with the DiT/codec plans from the Python engine's cache unless given.
//! The editor chooses a model by the string in its `model` setting (a Hugging Face repo id with an optional
//! subfolder, or a path under `models/`); `sources` lists the strings a folder answers to.
use crate::backend::model_file;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub const LEGACY_ID: &str = "blockwise-w8a8";
pub const LEGACY_SOURCE: &str = "rose3/Irodori-TTS-v4.1-Small-Blockwise/w8a8";
const BLOCKWISE_V2_PREFIX_SECONDS: f64 = 15.0;
const DEFAULT_TOKENIZER_REPO: &str = "sbintuitions/modernbert-ja-310m";
/// default steps of a rectified-flow model (editor_engine.DEFAULT_STEPS_RF)
pub const DEFAULT_STEPS_RF: u64 = 8;

#[derive(Clone, Debug)]
pub struct ModelEntry {
    pub id: String,
    pub label: String,
    /// the folder of this model's plans
    pub dir: PathBuf,
    pub sources: Vec<String>,
    /// "bf16", "w8a8", or "fp8"
    pub precision: String,
    /// the checkpoint's quantization_type (null for bf16)
    pub quantization: Option<String>,
    pub blockwise: bool,
    pub prefix_seconds: f64,
    pub flow: String,
    pub tokenizer_repo: String,
    pub license: Option<String>,
    pub license_url: Option<String>,
    pub dit: PathBuf,
    /// the plans are straight in the plans folder (no model.json)
    pub legacy: bool,
    /// "v4" (v4.1 Small family) or "v5" (Irodori-TTS v5: separate captions, inline tags, continuation)
    pub generation: String,
    /// steps of a PDD-distilled v5 checkpoint
    pub pdd_steps: Option<u64>,
}

/// voicevox_engine.MAX_TEXT_CHARS / MAX_TEXT_CHARS_V5
pub const MAX_TEXT_CHARS_V4: usize = 256;
pub const MAX_TEXT_CHARS_V5: usize = 1024;
/// what a v5 model folder must hold (tools/export_v5_model.py)
const V5_REQUIRED: [&str; 3] = ["v5_text", "v5_kv_text", "v5_kv_speaker"];

pub struct Registry {
    pub root: PathBuf,
    pub entries: Vec<ModelEntry>,
    /// models skipped because their plans are of another plan_format (a message each)
    pub outdated: Vec<String>,
    /// the plans' common json (codec_encoder.json, watermark.json) is of another plan_format
    pub outdated_common: Vec<String>,
}

/// `plan_format` of a json file next to plans (missing counts as 1); an error message in Japanese when it is not ours.
pub fn plan_format_error(path: &Path) -> Option<String> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    let found = v.get("plan_format").and_then(|x| x.as_u64()).unwrap_or(1) as u32;
    (found != crate::PLAN_FORMAT).then(|| format!("plan の形式が古いため再生成が必要です (plan_format {found} → {}): {}", crate::PLAN_FORMAT, path.display()))
}

fn hf_url(repo: &str) -> String {
    format!("https://huggingface.co/{repo}")
}

fn s(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(|x| x.as_str()).filter(|x| !x.is_empty()).map(str::to_string)
}

impl Registry {
    /// Look for models under `root` (the plans folder). `default_dit` is the DiT plan of the legacy layout.
    pub fn scan(root: &Path, default_dit: &Path) -> Registry {
        let mut entries = Vec::new();
        let (mut outdated, mut outdated_common) = (Vec::new(), Vec::new());
        for f in ["codec_encoder.json", "watermark.json"] {
            outdated_common.extend(plan_format_error(&root.join(f)));
        }
        // a model.json straight in the plans folder: the folder is one model
        if let Some(msg) = plan_format_error(&root.join("model.json")) {
            outdated.push(msg);
        } else if let Some(mut e) = Self::read_dir(root, root, false) {
            if !e.dit.exists() {
                e.dit = default_dit.to_path_buf();
            }
            entries.push(e);
        } else if model_file(root, "text").exists() {
            let precision = "w8a8";
            entries.push(ModelEntry {
                id: LEGACY_ID.into(), label: "Irodori-TTS v4.1 Small Blockwise（W8A8）".into(), dir: root.to_path_buf(),
                sources: vec![LEGACY_SOURCE.into()], precision: precision.into(),
                quantization: Some("int8_dynamic_activation_int8_weight".into()),
                blockwise: model_file(root, "prefix").exists(), prefix_seconds: BLOCKWISE_V2_PREFIX_SECONDS,
                flow: "rf_velocity".into(), tokenizer_repo: DEFAULT_TOKENIZER_REPO.into(),
                license: Some("MIT".into()), license_url: Some(hf_url("rose3/Irodori-TTS-v4.1-Small-Blockwise")),
                dit: Self::dit_of(root, default_dit), legacy: true, generation: "v4".into(), pdd_steps: None,
            });
        }
        if let Ok(rd) = std::fs::read_dir(root.join("models")) {
            let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            dirs.sort();
            for d in dirs {
                if let Some(msg) = plan_format_error(&d.join("model.json")) {
                    outdated.push(msg);
                    continue;
                }
                if let Some(e) = Self::read_dir(&d, root, true) {
                    if !entries.iter().any(|x: &ModelEntry| x.id == e.id) {
                        entries.push(e);
                    }
                }
            }
        }
        Registry { root: root.to_path_buf(), entries, outdated, outdated_common }
    }

    fn dit_of(dir: &Path, default_dit: &Path) -> PathBuf {
        let own = model_file(dir, "dit");
        if own.exists() { own } else { default_dit.to_path_buf() }
    }

    /// A folder with a readable model.json and the plans it needs (text, dur, kv, adaln, dit).
    fn read_dir(dir: &Path, _root: &Path, require_complete: bool) -> Option<ModelEntry> {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("model.json")).ok()?).ok()?;
        let id = s(&v, "id").or_else(|| dir.file_name().map(|n| n.to_string_lossy().into_owned()))?;
        let generation = s(&v, "generation").unwrap_or_else(|| "v4".into());
        if generation == "v5" {
            let complete = V5_REQUIRED.iter().all(|n| model_file(dir, n).exists())
                && ["dit.plan", "v5_assets.safetensors", "tokenizer.json", "tokenizer_meta.json"].iter().all(|f| dir.join(f).exists());
            if !complete {
                return None;
            }
        } else if require_complete && !["text", "dur", "kv", "adaln", "dit"].iter().all(|n| model_file(dir, n).exists()) {
            return None;
        }
        let precision = s(&v, "precision").unwrap_or_else(|| "bf16".into());
        let blockwise = v.get("blockwise").and_then(|b| b.as_bool()).unwrap_or(false);
        Some(ModelEntry {
            label: s(&v, "label").unwrap_or_else(|| id.clone()),
            sources: v.get("sources").and_then(|a| a.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default(),
            quantization: s(&v, "quantization").or_else(|| match precision.as_str() {
                "w8a8" => Some("int8_dynamic_activation_int8_weight".to_string()),
                "fp8" => Some("fp8_e4m3fn".to_string()),
                _ => None,
            }),
            precision,
            blockwise,
            prefix_seconds: if blockwise { v.get("prefix_seconds").and_then(|x| x.as_f64()).unwrap_or(BLOCKWISE_V2_PREFIX_SECONDS) } else { 0.0 },
            flow: s(&v, "flow_parameterization").unwrap_or_else(|| "rf_velocity".into()),
            tokenizer_repo: s(&v, "text_tokenizer_repo").unwrap_or_else(|| DEFAULT_TOKENIZER_REPO.into()),
            license: s(&v, "license"),
            license_url: s(&v, "license_url"),
            dit: model_file(dir, "dit"),
            dir: dir.to_path_buf(),
            legacy: false,
            pdd_steps: v.get("pdd_steps").and_then(|x| x.as_u64()).filter(|&n| n > 0),
            generation,
            id,
        })
    }

    /// The model the editor's `model` string names: a repo id (any case) or a path under the models folder.
    /// The Python engine saves a local model as its checkpoint file ("Irodori-TTS-v5-Small-W8A8\\model.safetensors"),
    /// while an exported folder answers to the folder: a `.safetensors` path also matches the folder it is in.
    pub fn find(&self, source: &str, models_dir: &Path) -> Option<usize> {
        let want = normalize_source(source, models_dir);
        let found = |w: &str| self.entries.iter().position(|e| e.sources.iter().any(|x| normalize_source(x, models_dir) == w));
        found(&want).or_else(|| {
            let (folder, file) = want.rsplit_once('/')?;
            if file.ends_with(".safetensors") { found(folder) } else { None }
        })
    }
}

/// "./a\\b/" -> "a/b"; an absolute path inside `models_dir` becomes relative to it; lower-cased for comparison.
pub fn normalize_source(source: &str, models_dir: &Path) -> String {
    let mut t = source.trim().replace('\\', "/");
    let base = models_dir.to_string_lossy().replace('\\', "/");
    let base = base.trim_end_matches('/').to_lowercase();
    if !base.is_empty() && t.to_lowercase().starts_with(&format!("{base}/")) {
        t = t[base.len() + 1..].to_string();
    }
    while let Some(r) = t.strip_prefix("./") {
        t = r.to_string();
    }
    t.trim_matches('/').to_lowercase()
}

/// editor_engine.HF_MODEL_PATTERN: repo id with optional subfolders, no "." / ".." parts
pub fn is_hf_source(source: &str) -> bool {
    let t = source.trim();
    let ok = |p: &str| !p.is_empty() && p.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c));
    let parts: Vec<&str> = t.split('/').collect();
    parts.len() >= 2 && parts.iter().all(|p| ok(p) && *p != "." && *p != "..")
}

impl ModelEntry {
    /// The model's description for the editor (`modelInfo` of GET /irodori/settings and the `engineModels` list).
    pub fn info(&self, source: &str, default_steps: Value) -> Value {
        let meanflow = self.flow == "meanflow";
        let v5 = self.is_v5();
        let model_steps = match self.pdd_steps { Some(n) => n, None if meanflow => 4, None => DEFAULT_STEPS_RF };
        json!({
            "source": source, "kind": if is_hf_source(source) { "hf" } else { "local" }, "resolved": Value::Null,
            // this engine never downloads weights: the plans are all it needs
            "downloaded": true, "flowParameterization": self.flow, "meanflow": meanflow,
            // the editor's 既定ステップ数 is the shared setting; the model's own default is modelDefaultSteps
            "defaultSteps": default_steps,
            "modelDefaultSteps": model_steps, "metadataAvailable": true, "speakerDim": 768,
            "quantization": self.quantization, "trtActivationScales": self.quantization.is_some(),
            "textTokenizerRepo": self.tokenizer_repo, "blockwise": self.blockwise || v5,
            "generation": self.generation, "v5": v5, "separateCaptions": v5, "inlineTags": v5, "continuation": v5,
            "pdd": self.pdd_steps.is_some(), "pddSteps": self.pdd_steps,
            "blockwiseLookahead": self.blockwise && !v5,
            "maxTextChars": if v5 { MAX_TEXT_CHARS_V5 } else { MAX_TEXT_CHARS_V4 },
            "license": self.license, "licenseUrl": self.license_url,
        })
    }

    pub fn is_v5(&self) -> bool {
        self.generation == "v5"
    }

    /// One row of `engineModels`.
    pub fn summary(&self) -> Value {
        json!({"id": self.id, "label": self.label, "sources": self.sources, "precision": self.precision,
               "quantization": self.quantization, "blockwise": self.blockwise, "prefixSeconds": self.prefix_seconds,
               "flowParameterization": self.flow, "generation": self.generation, "pddSteps": self.pdd_steps,
               "planFolder": self.dir.to_string_lossy()})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str, sources: &[&str]) -> ModelEntry {
        ModelEntry {
            id: id.into(), label: id.into(), dir: PathBuf::new(), sources: sources.iter().map(|s| s.to_string()).collect(),
            precision: "bf16".into(), quantization: None, blockwise: false, prefix_seconds: 0.0, flow: "rf_velocity".into(),
            tokenizer_repo: DEFAULT_TOKENIZER_REPO.into(), license: None, license_url: None, dit: PathBuf::new(), legacy: false,
            generation: "v5".into(), pdd_steps: None,
        }
    }

    #[test]
    fn find_accepts_the_python_engines_checkpoint_path() {
        let reg = Registry {
            root: PathBuf::new(),
            entries: vec![entry("v41", &["rose3/Irodori-TTS-v4.1-Small-Blockwise/w8a8"]), entry("w8a8", &["Irodori-TTS-v5-Small-W8A8"])],
            outdated: Vec::new(),
            outdated_common: Vec::new(),
        };
        let models = Path::new(r"C:\box\models");
        assert_eq!(reg.find("Irodori-TTS-v5-Small-W8A8", models), Some(1));
        // editor-settings.json written by the Python engine
        assert_eq!(reg.find(r"Irodori-TTS-v5-Small-W8A8\model.safetensors", models), Some(1));
        assert_eq!(reg.find(r"C:\box\models\Irodori-TTS-v5-Small-W8A8\model.safetensors", models), Some(1));
        assert_eq!(reg.find("rose3/irodori-tts-v4.1-small-blockwise/w8a8", models), Some(0));
        // only a checkpoint file falls back to its folder
        assert_eq!(reg.find(r"Irodori-TTS-v5-Small-W8A8\config.json", models), None);
        assert_eq!(reg.find(r"Other\model.safetensors", models), None);
    }
}
