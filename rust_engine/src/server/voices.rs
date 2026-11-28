//! voice_design.VoiceLibrary (speakers/声づくり/<ID>/): the list the editor shows, each voice's take audio and icon,
//! and saving / renaming / replacing / deleting a voice. The voice's latent is kept as a safetensors copy outside
//! the speakers folder (where every *.safetensors would become a speaker): <plans>/voice_latents/<ID>.<codec tag>.latent.safetensors.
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

fn file(roots: &[PathBuf], id: &str) -> Result<PathBuf> {
    if !is_voice_id(id) {
        return Err(anyhow!("声の ID が正しくありません"));
    }
    roots.iter().map(|root| root.join(VOICE_FOLDER).join(id).join(format!("{id}{VOICE_SUFFIX}"))).find(|p| p.is_file())
        .ok_or_else(|| anyhow!("声が見つかりません。一覧を更新してください"))
}

/// EditorAdapter.voice_list: VoiceLibrary.list() plus the speaker uuid of each voice
pub fn list(roots: &[PathBuf]) -> Value {
    let mut files: Vec<PathBuf> = roots.iter().flat_map(|r| std::fs::read_dir(r.join(VOICE_FOLDER)).into_iter().flatten().flatten())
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

pub fn audio(roots: &[PathBuf], id: &str) -> Result<Vec<u8>> {
    let path = file(roots, id)?;
    Ok(std::fs::read(path.with_file_name(format!("{id}.wav")))?)
}

pub fn icon(roots: &[PathBuf], id: &str) -> Result<Option<Vec<u8>>> {
    let path = file(roots, id)?;
    Ok(std::fs::read(path.with_file_name(format!("{id}.png"))).ok())
}

// ---------------------------------------------------------------------------------- saving (voice_design.VoiceLibrary)

const MAX_NAME_CHARS: usize = 32;
const MAX_ICON_BYTES: usize = 2_000_000;
/// voice_design._codec_tag(DEFAULT_CODEC_REPO) = sha1("Aratako/Semantic-DACVAE-Japanese-32dim")[:8]
pub const CODEC_TAG: &str = "e4cc643a";

/// the take a voice is made from (the engine's own synthesis result and the conditions that made it)
#[derive(Clone)]
pub struct Take {
    pub wav: Vec<u8>,
    pub text: String,
    pub caption: String,
    pub seed: Value,
    pub steps: Value,
    pub model: String,
    pub speaker: String,
}

impl Take {
    fn meta(&self) -> serde_json::Map<String, Value> {
        let mut m = serde_json::Map::new();
        m.insert("caption".into(), json!(self.caption));
        m.insert("text".into(), json!(self.text));
        m.insert("seed".into(), self.seed.clone());
        m.insert("steps".into(), self.steps.clone());
        m.insert("model".into(), json!(self.model));
        m.insert("speaker".into(), json!(self.speaker));
        m
    }
}

fn clean_name(name: Option<&Value>) -> Result<String> {
    let Some(Value::String(n)) = name else { return Err(anyhow!("名前を入力してください")) };
    let n: String = n.chars().filter(|c| !matches!(*c as u32, 0..=0x1f | 0x7f)).collect();
    let n = n.trim().to_string();
    if !(1..=MAX_NAME_CHARS).contains(&n.chars().count()) {
        return Err(anyhow!("名前は1〜{MAX_NAME_CHARS}文字で入力してください"));
    }
    Ok(n)
}

/// data:image/(png|jpeg|webp);base64,... -> PNG, at most 512 px on a side (voice_design._decode_icon)
fn decode_icon(data_url: Option<&Value>) -> Result<Option<Vec<u8>>> {
    use base64::Engine as _;
    let Some(v) = data_url.filter(|v| !v.is_null()) else { return Ok(None) };
    let text = v.as_str().filter(|t| ["png", "jpeg", "webp"].iter().any(|k| t.starts_with(&format!("data:image/{k};base64,"))))
        .ok_or_else(|| anyhow!("アイコンは PNG・JPEG・WebP の画像を選んでください"))?;
    let raw = base64::engine::general_purpose::STANDARD.decode(text.split_once(',').map(|x| x.1).unwrap_or(""))
        .map_err(|_| anyhow!("アイコンの画像を読めませんでした"))?;
    if raw.len() > MAX_ICON_BYTES {
        return Err(anyhow!("アイコンの画像は2MB以下にしてください"));
    }
    let img = image::load_from_memory(&raw).map_err(|_| anyhow!("アイコンの画像を読めませんでした"))?;
    // PIL's thumbnail((512, 512)): only ever smaller, aspect kept
    let img = if img.width() > 512 || img.height() > 512 { img.thumbnail(512, 512) } else { img };
    let img = image::DynamicImage::ImageRgba8(img.to_rgba8());
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png).map_err(|_| anyhow!("アイコンの画像を読めませんでした"))?;
    Ok(Some(out.into_inner()))
}

fn names(roots: &[PathBuf]) -> Vec<(String, String)> {
    list(roots).as_array().into_iter().flatten()
        .map(|v| (v["id"].as_str().unwrap_or("").to_string(), v["name"].as_str().unwrap_or("").to_string())).collect()
}

fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn write_meta(path: &Path, meta: &serde_json::Map<String, Value>) -> Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(meta)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Latent files of one voice outside the speakers folder.
fn latent_files(latent_dir: &Path, id: &str) -> Vec<PathBuf> {
    std::fs::read_dir(latent_dir).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| p.file_name().map(|n| { let n = n.to_string_lossy(); n.starts_with(&format!("{id}.")) && n.ends_with(".latent.safetensors") }).unwrap_or(false))
        .collect()
}

pub fn write_latent(latent_dir: &Path, id: &str, latent: &[f32]) -> Result<()> {
    std::fs::create_dir_all(latent_dir)?;
    let bytes: Vec<u8> = latent.iter().flat_map(|v| v.to_le_bytes()).collect();
    let frames = latent.len() / crate::engine::LATENT_DIM;
    if frames == 0 {
        return Err(anyhow!("声のエンコードに失敗しました（音声が短すぎます）"));
    }
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![frames, crate::engine::LATENT_DIM], &bytes)?;
    let target = latent_dir.join(format!("{id}.{CODEC_TAG}.latent.safetensors"));
    let tmp = target.with_extension("tmp");
    safetensors::serialize_to_file([("latent", view)], None, &tmp)?;
    std::fs::rename(&tmp, target)?;
    Ok(())
}

/// VoiceLibrary.create: `encode` makes the latent from the take's audio (GPU). Returns the new id.
pub fn create(root: &Path, all_roots: &[PathBuf], latent_dir: &Path, take: &Take, name: Option<&Value>, icon: Option<&Value>,
              encode: &mut dyn FnMut(&[u8]) -> Result<Vec<f32>>) -> Result<String> {
    let name = clean_name(name)?;
    let icon_png = decode_icon(icon)?;
    if names(all_roots).iter().any(|(_, n)| *n == name) {
        return Err(anyhow!("同じ名前の声があります。別の名前にしてください"));
    }
    let mut b = [0u8; 5];
    getrandom::fill(&mut b).map_err(|e| anyhow!("{e}"))?;
    let id = format!("voice-{}", b.iter().map(|x| format!("{x:02x}")).collect::<String>());
    let folder = root.join(VOICE_FOLDER).join(&id);
    std::fs::create_dir_all(&folder)?;
    let result = (|| -> Result<()> {
        let path = folder.join(format!("{id}{VOICE_SUFFIX}"));
        std::fs::write(folder.join(format!("{id}.wav")), &take.wav)?;
        if let Some(png) = &icon_png {
            std::fs::write(folder.join(format!("{id}.png")), png)?;
        }
        let t = now();
        let mut meta = serde_json::Map::new();
        meta.insert("version".into(), json!(1));
        meta.insert("name".into(), json!(name));
        meta.extend(take.meta());
        meta.insert("created".into(), json!(t));
        meta.insert("updated".into(), json!(t));
        write_latent(latent_dir, &id, &encode(&take.wav)?)?;
        write_meta(&path, &meta)
    })();
    if let Err(e) = result {
        let _ = std::fs::remove_dir_all(&folder);
        for f in latent_files(latent_dir, &id) {
            let _ = std::fs::remove_file(f);
        }
        return Err(e);
    }
    Ok(id)
}

/// VoiceLibrary.update: a new name / icon, and with `take` a new voice (the old latent goes, a new one is made).
pub fn update(roots: &[PathBuf], latent_dir: &Path, id: &str, name: Option<&Value>, take: Option<&Take>, icon: Option<&Value>,
              encode: &mut dyn FnMut(&[u8]) -> Result<Vec<f32>>) -> Result<String> {
    let path = file(roots, id)?;
    let icon_png = decode_icon(icon)?;
    let mut meta = read_meta(&path).ok_or_else(|| anyhow!("unsupported voice file: {}", path.display()))?;
    if let Some(n) = name.filter(|n| !n.is_null()) {
        let n = clean_name(Some(n))?;
        if meta.get("name").and_then(|v| v.as_str()) != Some(n.as_str()) && names(roots).iter().any(|(_, x)| *x == n) {
            return Err(anyhow!("同じ名前の声があります。別の名前にしてください"));
        }
        meta.insert("name".into(), json!(n));
    }
    let dir = path.parent().unwrap().to_path_buf();
    if let Some(take) = take {
        let latent = encode(&take.wav)?;
        for old in latent_files(latent_dir, id) {
            let _ = std::fs::remove_file(old);
        }
        std::fs::write(dir.join(format!("{id}.wav")), &take.wav)?;
        meta.extend(take.meta());
        write_latent(latent_dir, id, &latent)?;
    }
    if let Some(png) = icon_png {
        std::fs::write(dir.join(format!("{id}.png")), png)?;
    }
    meta.insert("updated".into(), json!(now()));
    write_meta(&path, &meta)?;
    Ok(id.to_string())
}

pub fn delete(roots: &[PathBuf], latent_dir: &Path, id: &str) -> Result<()> {
    let path = file(roots, id)?;
    std::fs::remove_dir_all(path.parent().unwrap())?;
    for f in latent_files(latent_dir, id) {
        let _ = std::fs::remove_file(f);
    }
    Ok(())
}
