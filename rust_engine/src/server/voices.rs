//! Read-only part of voice_design.VoiceLibrary (speakers/声づくり/): the list the editor shows, and each
//! voice's take audio and icon. Making and editing voices still needs the Python engine.
use anyhow::{Result, anyhow};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const VOICE_FOLDER: &str = "声づくり";
const VOICE_SUFFIX: &str = ".voice.json";

fn is_voice_id(id: &str) -> bool {
    // VOICE_ID = r"voice-[0-9a-f]{10}"
    id.len() == 16 && id.starts_with("voice-") && id[6..].chars().all(|c| matches!(c, '0'..='9' | 'a'..='f'))
}

fn read_meta(path: &Path) -> Option<serde_json::Map<String, Value>> {
    match serde_json::from_str::<Value>(&std::fs::read_to_string(path).ok()?).ok()? {
        Value::Object(m) if m.get("version").and_then(|v| v.as_i64()) == Some(1) => Some(m),
        _ => None,
    }
}

fn file(root: &Path, id: &str) -> Result<PathBuf> {
    if !is_voice_id(id) {
        return Err(anyhow!("声の ID が正しくありません"));
    }
    let path = root.join(VOICE_FOLDER).join(id).join(format!("{id}{VOICE_SUFFIX}"));
    if !path.is_file() {
        return Err(anyhow!("声が見つかりません。一覧を更新してください"));
    }
    Ok(path)
}

/// EditorAdapter.voice_list: VoiceLibrary.list() plus the speaker uuid of each voice
pub fn list(speaker_dir: &Path) -> Value {
    let root = speaker_dir.join(VOICE_FOLDER);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&root).into_iter().flatten().flatten()
        .filter(|e| e.path().is_dir())
        .flat_map(|d| std::fs::read_dir(d.path()).into_iter().flatten().flatten().map(|e| e.path()))
        .filter(|p| p.file_name().map(|n| n.to_string_lossy().ends_with(VOICE_SUFFIX)).unwrap_or(false))
        .collect();
    // sorted(root.glob(...)) on Windows compares the lower-cased path parts
    files.sort_by_key(|p| p.components().map(|c| c.as_os_str().to_string_lossy().to_lowercase()).collect::<Vec<_>>());
    let mut voices = Vec::new();
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy();
        let stem = name[..name.len() - VOICE_SUFFIX.len()].to_string();
        if !is_voice_id(&stem) {
            continue;
        }
        let Some(meta) = read_meta(&path) else { continue };
        let display = meta.get("name").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()).map(str::to_string)
            .unwrap_or_else(|| stem.clone());
        let get = |k: &str| meta.get(k).cloned().unwrap_or(Value::Null);
        voices.push(json!({
            "id": stem, "name": display,
            "caption": meta.get("caption").cloned().unwrap_or(json!("")), "text": meta.get("text").cloned().unwrap_or(json!("")),
            "seed": get("seed"), "steps": get("steps"), "model": get("model"),
            "created": get("created"), "updated": get("updated"),
            "hasIcon": path.with_file_name(format!("{stem}.png")).is_file(),
            "speakerUuid": super::catalog::uuid5(&stem),
        }));
    }
    // voices.sort(key=lambda v: v.get("created") or 0): stable, numbers compare as numbers
    voices.sort_by(|a, b| {
        let k = |v: &Value| v.get("created").and_then(|c| c.as_f64()).filter(|c| *c != 0.0).unwrap_or(0.0);
        k(a).partial_cmp(&k(b)).unwrap_or(std::cmp::Ordering::Equal)
    });
    Value::Array(voices)
}

pub fn audio(speaker_dir: &Path, id: &str) -> Result<Vec<u8>> {
    let path = file(speaker_dir, id)?;
    Ok(std::fs::read(path.with_file_name(format!("{id}.wav")))?)
}

pub fn icon(speaker_dir: &Path, id: &str) -> Result<Option<Vec<u8>>> {
    let path = file(speaker_dir, id)?;
    Ok(std::fs::read(path.with_file_name(format!("{id}.png"))).ok())
}
