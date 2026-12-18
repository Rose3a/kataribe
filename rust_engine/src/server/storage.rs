//! GET /irodori/storage and POST /irodori/storage/delete: what is on disk (downloaded models, TensorRT plans)
//! and what can be deleted. Same entries, ids and wording as wrapper/model_storage.py; the plans folders of this
//! engine (plans/models/<id>) are listed as TensorRT plans of their model.
//! Deletion only touches entries produced by the latest scan and marked deletable, never an arbitrary path.
use super::models::{ModelEntry, normalize_source};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const KNOWN_REPOS: [(&str, &str); 8] = [
    ("Aratako/Irodori-TTS-v4.1-Small", "Irodori-TTS v4.1 Small"),
    ("Aratako/Irodori-TTS-v4.1-Small-MF", "Irodori-TTS v4.1 Small MF（MeanFlow）"),
    ("j-llm/Irodori-TTS-v4.1-Small-Yomi-Tech-tuned", "Irodori-TTS v4.1 Small Yomi Tech"),
    ("phasefield-audio/Irodori-TTS-v4.1-Anime", "Irodori-TTS v4.1 Anime"),
    ("rose3/Irodori-TTS-v4.1-Small-Blockwise", "Irodori-TTS v4.1 Small Blockwise（bf16 / W8A8）"),
    ("Aratako/Irodori-TTS-v4-Large", "Irodori-TTS v4 Large（bf16）"),
    ("Aratako/Irodori-TTS-v4-Large-Quantized", "Irodori-TTS v4 Large 量子化版"),
    ("Aratako/Irodori-TTS-500M-v3", "Irodori-TTS 500M v3（旧版）"),
];
const REQUIRED_REPOS: [(&str, &str); 2] = [
    ("Aratako/Semantic-DACVAE-Japanese-32dim", "音声コーデック（DACVAE）"),
    ("Sony/SilentCipher", "透かし（SilentCipher、参照音声での生成に使用）"),
];

/// Where things are kept. `box_dir` is the kataribe folder; the others default to folders inside it.
pub struct StorageRoots {
    pub box_dir: PathBuf,
    pub models_dir: PathBuf,
    /// the Hugging Face cache (hub/ inside)
    pub hf_home: PathBuf,
    /// .cache: trt/ and trt-codec/ of the Python engine
    pub cache_dir: PathBuf,
    /// the plans folder of this engine
    pub plans_root: PathBuf,
}

/// What the engine is doing / using right now (the caller reads it just before the scan).
pub struct Usage<'a> {
    pub selected_model: &'a str,
    pub current: Option<&'a ModelEntry>,
    /// plan files the selected model reads from outside its own folder (DiT, codec)
    pub active_plans: Vec<&'a Path>,
    pub busy: bool,
    /// the lip-sync timeline's model is loaded (its files are open)
    pub asr_loaded: bool,
    /// the lip-sync timeline's model folder (models\asr, or IRODORI_ASR_DIR)
    pub asr_folder: &'a Path,
}

#[derive(Default)]
pub struct Storage {
    last: Mutex<HashMap<String, Value>>,
}

fn dir_size(path: &Path) -> u64 {
    let mut total = 0;
    let Ok(rd) = std::fs::read_dir(path) else { return 0 };
    for e in rd.flatten() {
        let Ok(t) = e.file_type() else { continue };
        if t.is_symlink() {
            continue; // HF snapshots link into blobs/, which are counted once
        }
        if t.is_dir() {
            total += dir_size(&e.path());
        } else if let Ok(m) = e.metadata() {
            total += m.len();
        }
    }
    total
}

fn size_of(path: &Path) -> u64 {
    if path.is_dir() { dir_size(path) } else { std::fs::metadata(path).map(|m| m.len()).unwrap_or(0) }
}

fn mtime(path: &Path) -> Value {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| json!(d.as_secs_f64())).unwrap_or(Value::Null)
}

fn rel(path: &Path, box_dir: &Path) -> String {
    let p = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let b = std::fs::canonicalize(box_dir).unwrap_or_else(|_| box_dir.to_path_buf());
    match p.strip_prefix(&b) {
        Ok(r) => r.to_string_lossy().replace('\\', "/"),
        Err(_) => path.to_string_lossy().into_owned(),
    }
}

/// safetensors header: the `__metadata__` map (empty when unreadable)
fn safetensors_metadata(path: &Path) -> HashMap<String, String> {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else { return HashMap::new() };
    let mut len = [0u8; 8];
    if f.read_exact(&mut len).is_err() {
        return HashMap::new();
    }
    let n = u64::from_le_bytes(len);
    if n == 0 || n > 64 * 1024 * 1024 {
        return HashMap::new();
    }
    let mut buf = vec![0u8; n as usize];
    if f.read_exact(&mut buf).is_err() {
        return HashMap::new();
    }
    let v: Value = serde_json::from_slice(&buf).unwrap_or(Value::Null);
    v.get("__metadata__").and_then(|m| m.as_object())
        .map(|m| m.iter().filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string()))).collect()).unwrap_or_default()
}

/// model_storage._describe_config
fn describe_config(path: &Path) -> String {
    let meta = safetensors_metadata(path);
    let cfg: Value = meta.get("config_json").and_then(|t| serde_json::from_str(t).ok()).unwrap_or(json!({}));
    let quant = meta.get("irodori_quantization_json").and_then(|t| serde_json::from_str::<Value>(t).ok())
        .map(|q| q.get("quantization_type").and_then(|x| x.as_str()).unwrap_or("unknown").to_string());
    let mut parts = Vec::new();
    if cfg.get("flow_parameterization").and_then(|x| x.as_str()) == Some("meanflow") {
        parts.push("MeanFlow".to_string());
    } else if cfg.as_object().map(|o| !o.is_empty()).unwrap_or(false) {
        parts.push("RF".to_string());
    }
    if let Some(q) = quant {
        parts.push(format!("量子化 {q}"));
    }
    if let Some(d) = cfg.get("speaker_dim").and_then(|x| x.as_u64()).filter(|d| *d > 0) {
        parts.push(format!("話者 {d} 次元"));
    }
    parts.join(" · ")
}

/// models--owner--name -> owner/name
fn hf_repo_of(path: &Path) -> Option<String> {
    path.components().filter_map(|c| c.as_os_str().to_str()).find_map(|p| p.strip_prefix("models--").map(|r| r.replace("--", "/")))
}

fn known_label(repo: &str) -> String {
    KNOWN_REPOS.iter().find(|(r, _)| *r == repo).map(|(_, l)| l.to_string()).unwrap_or_else(|| repo.to_string())
}

/// model_storage.checkpoint_label (HF cache snapshot; quantized repos keep each variant in a subfolder)
fn checkpoint_label(path: &Path, box_dir: &Path) -> String {
    if let Some(repo) = hf_repo_of(path) {
        let parts: Vec<String> = path.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        let sub = parts.iter().position(|p| p == "snapshots")
            .map(|i| parts[(i + 2).min(parts.len())..parts.len().saturating_sub(1)].join("/")).unwrap_or_default();
        let label = known_label(&repo);
        return if sub.is_empty() { label } else { format!("{label}（{sub}）") };
    }
    rel(path, box_dir)
}

fn find_files(root: &Path, name_ok: &dyn Fn(&str) -> bool, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(root) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            find_files(&p, name_ok, out);
        } else if p.file_name().map(|n| name_ok(&n.to_string_lossy())).unwrap_or(false) {
            out.push(p);
        }
    }
}

fn entry(box_dir: &Path, kind: &str, path: &Path, label: &str, detail: &str, status: &str, deletable: bool, note: &str) -> Value {
    json!({"id": format!("{kind}:{}", rel(path, box_dir)), "kind": kind, "path": path.to_string_lossy(), "label": label,
           "detail": detail, "status": status, "deletable": deletable, "note": note, "bytes": size_of(path), "modified": mtime(path)})
}

fn sorted_dirs(root: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(root).map(|rd| rd.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    v.sort();
    v
}

impl Storage {
    pub fn scan(&self, roots: &StorageRoots, models: &[ModelEntry], usage: &Usage) -> Value {
        let mut entries: Vec<Value> = Vec::new();
        entries.extend(self.hf_entries(roots, usage));
        entries.extend(self.local_entries(roots, usage));
        entries.extend(self.asr_entries(roots, usage));
        entries.extend(self.plan_entries(roots, models, usage));
        entries.extend(self.python_plan_entries(roots, usage));
        entries.extend(self.legacy_entries(roots));
        let total: u64 = entries.iter().filter_map(|e| e["bytes"].as_u64()).sum();
        *self.last.lock().unwrap() = entries.iter().map(|e| (e["id"].as_str().unwrap_or("").to_string(), e.clone())).collect();
        json!({"entries": entries, "totalBytes": total, "identifying": false,
               "scannedAt": SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)})
    }

    fn hf_entries(&self, roots: &StorageRoots, usage: &Usage) -> Vec<Value> {
        let hub = roots.hf_home.join("hub");
        if !hub.is_dir() {
            return vec![];
        }
        let b = &roots.box_dir;
        let selected_repo = usage.selected_model.trim().trim_matches('/').split('/').take(2).collect::<Vec<_>>().join("/");
        let mut out = Vec::new();
        for folder in sorted_dirs(&hub) {
            if !folder.file_name().map(|n| n.to_string_lossy().starts_with("models--")).unwrap_or(false) {
                continue;
            }
            let Some(repo) = hf_repo_of(&folder) else { continue };
            if let Some((_, label)) = REQUIRED_REPOS.iter().find(|(r, _)| *r == repo) {
                out.push(entry(b, "hf", &folder, label, &repo, "required", false, "常に必要なコンポーネントです"));
                continue;
            }
            let is_tts = KNOWN_REPOS.iter().any(|(r, _)| *r == repo) || repo.to_lowercase().contains("irodori-tts");
            if !is_tts {
                out.push(entry(b, "hf", &folder, &repo, "モデルが使う補助ファイル（トークナイザなど）", "required", false, "モデルの読み込みに使います"));
                continue;
            }
            let mut checkpoints = Vec::new();
            find_files(&folder.join("snapshots"), &|n| n == "model.safetensors", &mut checkpoints);
            checkpoints.sort();
            let described = checkpoints.first().map(|p| describe_config(p)).unwrap_or_default();
            let detail = [repo.clone(), described].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" / ");
            let mut variants: Vec<String> = checkpoints.iter().map(|p| checkpoint_label(p, b)).collect();
            variants.sort();
            variants.dedup();
            let note = if variants.len() > 1 { format!("含まれる版: {}", variants.join("、")) } else { String::new() };
            let in_use = repo.to_lowercase() == selected_repo.to_lowercase();
            let note = if !note.is_empty() { note } else if in_use { "選択中のモデルです".into() } else { "再び選ぶと自動でダウンロードし直します".into() };
            out.push(entry(b, "hf", &folder, &known_label(&repo), &detail, if in_use { "in_use" } else { "unused" }, !in_use, &note));
        }
        out
    }

    fn local_entries(&self, roots: &StorageRoots, usage: &Usage) -> Vec<Value> {
        if !roots.models_dir.is_dir() {
            return vec![];
        }
        let b = &roots.box_dir;
        let mut files = Vec::new();
        find_files(&roots.models_dir, &|n| n.ends_with(".safetensors") && !n.ends_with(".speaker.safetensors"), &mut files);
        files.sort();
        let mut current_sources: Vec<String> = usage.current.map(|m| m.sources.iter().map(|s| normalize_source(s, &roots.models_dir)).collect()).unwrap_or_default();
        // the editor's own string too: the Python engine saves a local model as "<folder>\\model.safetensors"
        current_sources.push(normalize_source(usage.selected_model, &roots.models_dir));
        let top = roots.models_dir.join("model.safetensors");
        files.iter().map(|path| {
            // a checkpoint counts as in use when it, or the folder it is in, is what the current model answers to
            let in_use = path.strip_prefix(&roots.models_dir).ok().map(|r| {
                let file = normalize_source(&r.to_string_lossy(), &roots.models_dir);
                let folder = file.rsplit_once('/').map(|(d, _)| d.to_string());
                current_sources.contains(&file) || folder.is_some_and(|d| current_sources.contains(&d))
            }).unwrap_or(false);
            let note = if path == &top {
                "セットアップで取得した v4.1 Small。エディタは Hugging Face 版を使うため、旧 CLI（run.bat など）や Radeon の codec 変換を使わなければ不要です"
            } else if in_use { "選択中のモデルです" } else { "" };
            entry(b, "local", path, &rel(path, b), &describe_config(path), if in_use { "in_use" } else { "unused" }, !in_use, note)
        }).collect()
    }

    fn asr_entries(&self, roots: &StorageRoots, usage: &Usage) -> Vec<Value> {
        let asr = usage.asr_folder;
        if !asr.is_dir() {
            return vec![];
        }
        vec![entry(&roots.box_dir, "asr", asr, "口パク用 音声認識（ASR）", &rel(asr, &roots.box_dir),
                   if usage.asr_loaded { "in_use" } else { "unused" }, !usage.asr_loaded,
                   "削除しても口パクを使うと自動で再取得します")]
    }

    /// plans/models/<id>: the TensorRT plans of one model of this engine
    fn plan_entries(&self, roots: &StorageRoots, models: &[ModelEntry], usage: &Usage) -> Vec<Value> {
        let b = &roots.box_dir;
        let mut out = Vec::new();
        for m in models.iter().filter(|m| !m.legacy) {
            let in_use = usage.current.map(|c| c.id == m.id).unwrap_or(false);
            let (status, note) = if in_use {
                ("in_use", "選択中のモデルの plan です")
            } else {
                ("unused", "このモデルを選ぶと使用します（削除すると利用できなくなります。再生成には build-plans が必要です）")
            };
            out.push(entry(b, "trt", &m.dir, &format!("TensorRT plan: {}", m.label), &format!("{} · {}", m.id, m.precision), status,
                           !in_use && !usage.busy, note));
        }
        out
    }

    /// .cache/trt and .cache/trt-codec: the Python engine's plans (this engine reads the legacy layout's DiT/codec from them)
    fn python_plan_entries(&self, roots: &StorageRoots, usage: &Usage) -> Vec<Value> {
        let b = &roots.box_dir;
        let mut out = Vec::new();
        for (sub, kind, label, build_kind) in [("trt", "trt", "TensorRT plan（Python 版エンジンが作ったもの）", "trt-build"),
                                               ("trt-codec", "codec", "TensorRT codec plan（全モデル共通）", "codec-build")] {
            let root = roots.cache_dir.join(sub);
            for folder in sorted_dirs(&root).into_iter().filter(|p| p.is_dir()) {
                let name = folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                if name.starts_with("build-") {
                    out.push(entry(b, build_kind, &folder, "TensorRT 変換の作業フォルダ（失敗・中断の残り）", &rel(&folder, b),
                                   "stale", !usage.busy, "変換が終わると通常は自動で削除されます。残っているものは不要です"));
                    continue;
                }
                let identity: Value = std::fs::read_to_string(folder.join("ready.json")).ok()
                    .and_then(|t| serde_json::from_str::<Value>(&t).ok()).map(|v| v["identity"].clone()).unwrap_or(Value::Null);
                let detail = if identity.is_object() {
                    format!("{} · TensorRT {}", identity["gpu"].as_str().unwrap_or("?"), identity["trt"].as_str().unwrap_or("?"))
                } else { rel(&folder, b) };
                let active = usage.active_plans.iter().any(|d| d.starts_with(&folder));
                let (status, note) = if active {
                    ("in_use", "読み込み中のモデルが使っています")
                } else {
                    ("unused", "Python 版エンジンで再利用します（削除すると次回再変換されます）")
                };
                out.push(entry(b, kind, &folder, label, &detail, status, !active && !usage.busy, note));
            }
        }
        out
    }

    fn legacy_entries(&self, roots: &StorageRoots) -> Vec<Value> {
        let plan = roots.box_dir.join("irodori-tts").join("bf16-fallback").join("fallback_bf16.plan");
        if !plan.is_file() {
            return vec![];
        }
        vec![entry(&roots.box_dir, "legacy", &plan, "旧セットアップの TensorRT plan", &rel(&plan, &roots.box_dir), "stale", true,
                   "エディタでは使いません（旧 CLI の run.bat などの TensorRT 用）")]
    }

    /// Delete entries of the latest scan; returns the freed bytes, or the error text (one line per problem).
    pub fn delete(&self, roots: &StorageRoots, ids: &[String]) -> Result<u64, String> {
        let allowed: Vec<PathBuf> = [&roots.box_dir, &roots.models_dir, &roots.cache_dir, &roots.hf_home, &roots.plans_root].iter()
            .filter_map(|p| std::fs::canonicalize(p).ok()).collect();
        let (mut freed, mut errors) = (0u64, Vec::new());
        for id in ids {
            let found = self.last.lock().unwrap().get(id).cloned();
            let Some(e) = found else {
                errors.push(format!("{id}: 一覧を更新してから削除してください"));
                continue;
            };
            let label = e["label"].as_str().unwrap_or("").to_string();
            if e["deletable"].as_bool() != Some(true) {
                errors.push(format!("{label}: 使用中または必須のため削除できません"));
                continue;
            }
            let Ok(path) = std::fs::canonicalize(e["path"].as_str().unwrap_or("")) else {
                // already gone: nothing to free
                self.last.lock().unwrap().remove(id);
                continue;
            };
            // never the root itself, only something inside one of the roots
            if !allowed.iter().any(|root| path.starts_with(root) && path != *root) {
                errors.push(format!("{label}: アプリのフォルダ外なので削除しません"));
                continue;
            }
            let was_dir = path.is_dir();
            let result = if was_dir { std::fs::remove_dir_all(&path) } else { std::fs::remove_file(&path) };
            match result {
                Ok(()) => {
                    if let (false, Some(parent)) = (was_dir, path.parent()) {
                        remove_empty_model_folder(&roots.models_dir, parent);
                    }
                    freed += e["bytes"].as_u64().unwrap_or(0);
                    self.last.lock().unwrap().remove(id);
                }
                Err(err) => errors.push(format!("{label}: {err}")),
            }
        }
        if errors.is_empty() {
            Ok(freed)
        } else {
            let tail = if freed > 0 { format!("\n（{freed} バイトは削除済み）") } else { String::new() };
            Err(format!("{}{tail}", errors.join("\n")))
        }
    }
}

/// A model subfolder without checkpoints only holds its tokenizer etc.
fn remove_empty_model_folder(models_dir: &Path, folder: &Path) {
    let (Ok(models), Ok(folder)) = (std::fs::canonicalize(models_dir), std::fs::canonicalize(folder)) else { return };
    if folder == models || !folder.starts_with(&models) {
        return;
    }
    let mut left = Vec::new();
    find_files(&folder, &|n| n.ends_with(".safetensors"), &mut left);
    if left.is_empty() {
        let _ = std::fs::remove_dir_all(&folder);
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_local_checkpoint_selected_by_the_python_engine_is_in_use() {
        let box_dir = std::env::temp_dir().join(format!("kataribe-storage-test-{}", std::process::id()));
        let models_dir = box_dir.join("models");
        for name in ["Irodori-TTS-v5-Small-W8A8", "Other"] {
            std::fs::create_dir_all(models_dir.join(name)).unwrap();
            std::fs::write(models_dir.join(name).join("model.safetensors"), b"x").unwrap();
        }
        let roots = StorageRoots { box_dir: box_dir.clone(), models_dir: models_dir.clone(), hf_home: box_dir.join("hf"),
                                   cache_dir: box_dir.join(".cache"), plans_root: box_dir.join("plans") };
        let model = ModelEntry {
            id: "irodori-tts-v5-small-w8a8".into(), label: "W8A8".into(), dir: PathBuf::new(),
            sources: vec!["Irodori-TTS-v5-Small-W8A8".into()], precision: "w8a8".into(), quantization: None, blockwise: false,
            prefix_seconds: 0.0, flow: "rf_velocity".into(), tokenizer_repo: String::new(), license: None, license_url: None,
            dit: PathBuf::new(), legacy: false, generation: "v5".into(), pdd_steps: None,
        };
        let asr_folder = models_dir.join("asr");
        let usage = Usage { selected_model: r"Irodori-TTS-v5-Small-W8A8\model.safetensors", current: Some(&model), active_plans: vec![], busy: false,
                            asr_loaded: false, asr_folder: &asr_folder };
        let found = Storage::default().local_entries(&roots, &usage);
        let status = |name: &str| found.iter().find(|e| e.to_string().contains(name)).map(|e| (e["status"].clone(), e["deletable"].clone()));
        assert_eq!(status("Irodori-TTS-v5-Small-W8A8"), Some((json!("in_use"), json!(false))));
        assert_eq!(status("Other"), Some((json!("unused"), json!(true))));
        let _ = std::fs::remove_dir_all(&box_dir);
    }
}
