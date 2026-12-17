//! Speaker catalog: the same speaker names, style ids, uuids, images and credits as
//! wrapper/tts_cli.SpeakerCassette + voicevox_engine._speaker_table + speaker_catalog.py,
//! so existing projects keep their style ids.
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

pub use crate::ENGINE_VERSION;
pub const NO_SPEAKER: &str = "話者なし";
/// editor_engine.refresh writes version="0.2.0" into each speaker
const SPEAKER_VERSION: &str = "0.2.0";
const DEFAULT_SPEAKER_NAME: &str = "tsukuyomi";
const IMAGE_EXTS: [&str; 4] = [".png", ".jpg", ".jpeg", ".webp"];
const MOUTH_SHAPES: [&str; 6] = ["n", "a", "i", "u", "e", "o"];
pub const TINY_PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/7jS7WQAAAABJRU5ErkJggg==";

fn engine_uuid_namespace() -> uuid::Uuid {
    uuid::Uuid::parse_str("1d9f9d29-5a2a-4a4d-81e9-bb5f78a89d4b").unwrap()
}

pub fn uuid5(name: &str) -> String {
    uuid::Uuid::new_v5(&engine_uuid_namespace(), name.as_bytes()).to_string()
}

/// editor_engine.refresh: uuid5(namespace, name or "no-speaker"); style id = uuid.int % (2**31 - 1), 0 for 話者なし
fn speaker_ids(name: &str) -> (String, i64) {
    if name == NO_SPEAKER {
        return (uuid5("no-speaker"), 0);
    }
    let u = uuid::Uuid::new_v5(&engine_uuid_namespace(), name.as_bytes());
    (u.to_string(), (u.as_u128() % ((1u128 << 31) - 1)) as i64)
}

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

fn has_dim_tag(stem: &str) -> bool {
    // speaker_catalog._DIM_TAG = r"\.\d{2,5}$"
    match stem.rfind('.') {
        Some(i) => {
            let digits = &stem[i + 1..];
            (2..=5).contains(&digits.len()) && digits.chars().all(|c| c.is_ascii_digit())
        }
        None => false,
    }
}

/// speaker_catalog.speaker_stem
pub fn speaker_stem(path: &Path) -> String {
    let name = file_name(path);
    if let Some(s) = name.strip_suffix(".voice.json") {
        return s.to_string();
    }
    // speaker_catalog._VARIANT_TAG = r"(?:\.v5)?(?:\.\d{2,5})?$": every model variant is the same speaker
    match name.strip_suffix(".speaker.safetensors") {
        Some(s) => {
            let s = if has_dim_tag(s) { &s[..s.rfind('.').unwrap()] } else { s };
            s.strip_suffix(".v5").unwrap_or(s).to_string()
        }
        None => path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
    }
}

/// speaker_catalog.speaker_generation_from_name: "v5" for name.v5[.width].speaker.safetensors
fn generation_tag(path: &Path) -> Option<&'static str> {
    let name = file_name(path);
    let base = name.strip_suffix(".speaker.safetensors")?;
    let base = if has_dim_tag(base) { &base[..base.rfind('.').unwrap()] } else { base };
    base.ends_with(".v5").then_some("v5")
}

/// speaker_catalog.has_variant_tag: a generation- or width-specific file
fn has_variant_tag(path: &Path) -> bool {
    has_width_tag(path) || generation_tag(path).is_some()
}

/// (width, generation) from the safetensors header (irodori_generation metadata, else the file name, else v4).
fn embedding_meta(path: &Path) -> (Option<usize>, String) {
    let (w, g, _) = embedding_info(path);
    (w, g)
}

/// tts_cli._embedding_header_info: (width, generation, token count)
fn embedding_info(path: &Path) -> (Option<usize>, String, Option<usize>) {
    let tag = generation_tag(path).unwrap_or("v4").to_string();
    let read = || -> Option<serde_json::Value> {
        use std::io::Read;
        let mut f = std::fs::File::open(path).ok()?;
        let mut len = [0u8; 8];
        f.read_exact(&mut len).ok()?;
        let n = u64::from_le_bytes(len) as usize;
        if n > 64 * 1024 * 1024 {
            return None;
        }
        let mut buf = vec![0u8; n];
        f.read_exact(&mut buf).ok()?;
        serde_json::from_slice(&buf).ok()
    };
    let Some(h) = read() else { return (None, tag, None) };
    let shape = h["speaker_embedding"]["shape"].as_array().cloned().unwrap_or_default();
    let width = shape.last().and_then(|v| v.as_u64()).map(|v| v as usize);
    let tokens = (shape.len() >= 2).then(|| shape[shape.len() - 2].as_u64().map(|v| v as usize)).flatten();
    let generation = h["__metadata__"]["irodori_generation"].as_str().map(|g| g.trim().to_lowercase())
        .filter(|g| g == "v4" || g == "v5").unwrap_or(tag);
    (width, generation, tokens)
}

fn has_width_tag(path: &Path) -> bool {
    file_name(path).strip_suffix(".speaker.safetensors").map(has_dim_tag).unwrap_or(false)
}

/// Python's sorted() on WindowsPath: compares the lower-cased path parts.
fn py_path_key(p: &Path) -> Vec<String> {
    p.components().map(|c| c.as_os_str().to_string_lossy().to_lowercase()).collect()
}

fn rglob(root: &Path, suffix: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else { return };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            rglob(&p, suffix, out);
        } else if file_name(&p).ends_with(suffix) {
            out.push(p);
        }
    }
}

fn sorted_glob(root: &Path, suffix: &str) -> Vec<PathBuf> {
    let mut v = Vec::new();
    rglob(root, suffix, &mut v);
    v.sort_by_key(|p| py_path_key(p));
    v
}

#[derive(Clone)]
pub struct SpeakerEntry {
    pub name: String,
    pub display_name: String,
    pub style_id: i64,
    pub uuid: String,
    pub folder: Option<String>,
    /// embedding / voice file of the chosen variant (None for 話者なし)
    pub path: Option<PathBuf>,
    pub is_voice: bool,
    pub icon: String,
    pub portrait: String,
    pub mouth_open: Option<String>,
    pub blink: Option<String>,
    pub mouth_parts: Option<BTreeMap<String, String>>,
    pub credit: Option<String>,
    pub policy: Option<String>,
}

pub struct Catalog {
    pub speakers: Vec<SpeakerEntry>,
    pub id_to_name: HashMap<i64, String>,
    pub by_uuid: HashMap<String, usize>,
    pub resources: HashMap<String, String>,
    variants: HashMap<String, Vec<(PathBuf, PathBuf)>>,
    pub preferred_dim: usize,
    /// the model's generation ("v4" / "v5"): the variant of that generation is used when a speaker has several
    pub preferred_generation: String,
}

fn embedding_width(path: &Path) -> Option<usize> {
    let bytes = std::fs::read(path).ok()?;
    let st = safetensors::SafeTensors::deserialize(&bytes).ok()?;
    let t = st.tensor("speaker_embedding").ok()?;
    t.shape().last().copied()
}

impl Catalog {
    pub fn scan(embed_dirs: &[PathBuf], fallback_icon: &Path, preferred_dim: usize) -> Result<Self> {
        // SpeakerCassette._scan: insertion order = first sighting, per dir, embeddings then voices
        let mut order: Vec<String> = Vec::new();
        let mut variants: HashMap<String, Vec<(PathBuf, PathBuf)>> = HashMap::new();
        let mut push = |name: String, p: PathBuf, d: PathBuf, order: &mut Vec<String>| {
            if !variants.contains_key(&name) {
                order.push(name.clone());
            }
            variants.entry(name).or_default().push((p, d));
        };
        for d in embed_dirs {
            let d = std::fs::canonicalize(d).unwrap_or_else(|_| d.clone());
            if !d.exists() {
                continue;
            }
            for p in sorted_glob(&d, ".safetensors") {
                push(speaker_stem(&p), p, d.clone(), &mut order);
            }
            for p in sorted_glob(&d, ".voice.json") {
                push(speaker_stem(&p), p, d.clone(), &mut order);
            }
        }
        for v in variants.values_mut() {
            v.sort_by_key(|(p, _)| has_variant_tag(p)); // stable, like list.sort(key=...)
        }
        let aliases: Vec<(String, Vec<(PathBuf, PathBuf)>)> = order.iter()
            .filter_map(|n| n.strip_suffix(".speaker").map(|a| (a.to_string(), variants[n].clone())))
            .collect();
        for (alias, v) in aliases {
            if !variants.contains_key(&alias) {
                order.push(alias.clone());
                variants.insert(alias, v);
            }
        }
        // editor_engine._usable_speakers: drop "<x>.speaker" when "<x>" exists
        let names: std::collections::HashSet<&String> = order.iter().collect();
        let mut unique = Vec::new();
        for n in &order {
            if let Some(base) = n.strip_suffix(".speaker") {
                if names.contains(&base.to_string()) {
                    continue;
                }
            }
            if !unique.contains(n) {
                unique.push(n.clone());
            }
        }
        let fallback = std::fs::read(fallback_icon).ok().filter(|b| b.len() <= 8_000_000).map(|b| b64(&b));
        let fallback_payload = fallback.clone().unwrap_or_else(|| TINY_PNG.to_string());
        let mut cat = Catalog { speakers: Vec::new(), id_to_name: HashMap::new(), by_uuid: HashMap::new(),
                                resources: HashMap::new(), variants, preferred_dim, preferred_generation: "v4".into() };
        // ... and only the speakers whose embedding width fits the model (voices fit every model)
        let unique: Vec<String> = unique.into_iter().filter(|n| {
            let Ok(p) = cat.path_for(n) else { return true };
            file_name(&p).ends_with(".voice.json") || embedding_width(&p).map(|w| w == preferred_dim).unwrap_or(true)
        }).collect();
        let mut styles = vec![NO_SPEAKER.to_string()];
        styles.extend(unique);
        let mut out = Vec::new();
        for name in styles.iter() {
            let (speaker_uuid, style_id) = speaker_ids(name);
            if cat.id_to_name.contains_key(&style_id) {
                bail!("話者IDが衝突しました。話者ファイルの名前を変更してください");
            }
            cat.id_to_name.insert(style_id, name.clone());
            let path = if name == NO_SPEAKER { None } else { Some(cat.path_for(name)?) };
            let is_voice = path.as_ref().map(|p| file_name(p).ends_with(".voice.json")).unwrap_or(false);
            let display_name = if name == NO_SPEAKER {
                name.clone()
            } else if is_voice {
                voice_display_name(path.as_ref().unwrap())
            } else if name == DEFAULT_SPEAKER_NAME {
                "つくよみちゃん".to_string()
            } else {
                name.clone()
            };
            let mut icon = fallback_payload.clone();
            let mut portrait = fallback_payload.clone();
            let (mut mouth_open, mut blink, mut mouth_parts, mut credit, mut policy) = (None, None, None, None, None);
            if let Some(p) = &path {
                if let Some(t) = thumbnail_for(p).or_else(|| fallback.clone()) {
                    icon = t.clone();
                    portrait = t;
                }
                mouth_open = sidecar(p, &["_open", ".open", ".mouth-open", "_mouth"]);
                blink = sidecar(p, &["_blink", ".blink", "_eyes-closed", ".eyes-closed", "_eye-close", ".eye-close", "_close", "_me"]);
                mouth_parts = mouth_parts_for(p);
                credit = read_credit(p, &["credit.txt"]);
                policy = read_credit(p, &["credit.txt", "credits.json"]);
                if let Some(orig) = portrait_for(p).or_else(|| fallback.clone()) {
                    portrait = orig;
                }
            }
            let folder = match &path {
                Some(_) => cat.folder_for(name),
                None => None,
            };
            out.push(SpeakerEntry { name: name.clone(), display_name, style_id, uuid: speaker_uuid, folder, path,
                                    is_voice, icon, portrait, mouth_open, blink, mouth_parts, credit, policy });
        }
        // ids stay in scan order; the list shows つくよみちゃん first (stable sort, like Python)
        out.sort_by_key(|s| s.display_name != "つくよみちゃん");
        for (i, s) in out.iter().enumerate() {
            cat.by_uuid.insert(s.uuid.clone(), i);
            for v in [Some(&s.icon), Some(&s.portrait), s.mouth_open.as_ref(), s.blink.as_ref()].into_iter().flatten() {
                cat.resources.entry(sha256_hex(v.as_bytes())).or_insert_with(|| v.clone());
            }
            if let Some(m) = &s.mouth_parts {
                for v in m.values() {
                    cat.resources.entry(sha256_hex(v.as_bytes())).or_insert_with(|| v.clone());
                }
            }
        }
        cat.speakers = out;
        Ok(cat)
    }

    /// SpeakerCassette._select: the variant of the model's width and generation, else of its width, else the first
    pub fn path_for(&self, name: &str) -> Result<PathBuf> {
        let v = self.variants.get(name).with_context(|| format!("speaker embedding not found: {name}"))?;
        if v.len() > 1 {
            let metas: Vec<(Option<usize>, String)> = v.iter().map(|(p, _)| embedding_meta(p)).collect();
            if let Some(i) = metas.iter().position(|(w, g)| *w == Some(self.preferred_dim) && *g == self.preferred_generation) {
                return Ok(v[i].0.clone());
            }
            if let Some(i) = metas.iter().position(|(w, _)| *w == Some(self.preferred_dim)) {
                return Ok(v[i].0.clone());
            }
        }
        Ok(v[0].0.clone())
    }

    /// The generation of the variant a speaker uses ("v4" / "v5"; None for a voice design).
    pub fn generation_of(&self, name: &str) -> Option<String> {
        let p = self.path_for(name).ok()?;
        if file_name(&p).ends_with(".voice.json") { None } else { Some(embedding_meta(&p).1) }
    }

    /// editor_engine's irodori_speaker_generation / irodori_generation_match / irodori_speaker_tokens of a speaker
    /// (SpeakerCassette.generation_for, generation_match_for, tokens_for).
    fn generation_fields(&self, name: &str) -> (Value, Value, Value) {
        let Ok(p) = self.path_for(name) else { return (Value::Null, Value::Null, Value::Null) };
        if file_name(&p).ends_with(".voice.json") {
            return (json!("voice"), json!("universal"), Value::Null);
        }
        let (_, generation, tokens) = embedding_info(&p);
        let matched = if self.preferred_generation.is_empty() || generation == self.preferred_generation { "exact" } else { "fallback" };
        (json!(generation), json!(matched), tokens.map(|t| json!(t)).unwrap_or(Value::Null))
    }

    fn folder_for(&self, name: &str) -> Option<String> {
        let v = self.variants.get(name)?;
        let (path, root) = &v[0];
        let path = self.path_for(name).unwrap_or_else(|_| path.clone());
        let rel = path.strip_prefix(root).ok()?;
        let parent = rel.parent()?;
        parent.components().next().map(|c| c.as_os_str().to_string_lossy().into_owned())
    }

    /// The (n, 768) speaker embedding as f32 (cassette.get; bf16 in the file).
    pub fn embedding(&self, name: &str) -> Result<Vec<f32>> {
        let path = self.path_for(name)?;
        if file_name(&path).ends_with(".voice.json") {
            bail!("「{name}」は声づくりの声なので、追加話者や話者マージには使えません");
        }
        let bytes = std::fs::read(&path)?;
        let st = safetensors::SafeTensors::deserialize(&bytes)?;
        let t = st.tensor("speaker_embedding")?;
        let shape = t.shape().to_vec();
        if !(shape.len() == 2 || shape.len() == 3) || !(1..=64).contains(&shape[shape.len() - 2]) {
            bail!("unsupported speaker shape {shape:?} from {}", path.display());
        }
        let width = *shape.last().unwrap();
        if width != self.preferred_dim {
            bail!("話者「{name}」の埋め込みの幅（{width}）がモデル（{}）と合いません", self.preferred_dim);
        }
        let data = t.data();
        Ok(match t.dtype() {
            safetensors::Dtype::BF16 => data.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            safetensors::Dtype::F16 => data.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            safetensors::Dtype::F32 => data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            d => bail!("unsupported embedding dtype {d:?}"),
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.variants.contains_key(name)
    }

    /// The speaker file's safetensors metadata (trainer, init, steps, watermark ...); empty for voices.
    pub fn metadata(&self, name: &str) -> HashMap<String, String> {
        let Ok(path) = self.path_for(name) else { return HashMap::new() };
        if file_name(&path).ends_with(".voice.json") {
            return HashMap::new();
        }
        std::fs::read(&path).ok()
            .and_then(|b| safetensors::SafeTensors::read_metadata(&b).ok().and_then(|(_, m)| m.metadata().clone()))
            .unwrap_or_default()
    }

    /// A voice-design voice's saved latent (frames, 32): the safetensors copy that export_encoders.py writes
    /// to <plans>/voice_latents (kept outside speakers/, where every *.safetensors would become a speaker).
    pub fn voice_latent(&self, name: &str, latent_dir: &Path) -> Result<Vec<f32>> {
        let path = self.path_for(name)?;
        let stem = speaker_stem(&path);
        if let Ok(entries) = std::fs::read_dir(latent_dir) {
            for e in entries.flatten() {
                let n = file_name(&e.path());
                if n.starts_with(&format!("{stem}.")) && n.ends_with(".latent.safetensors") {
                    let cap = crate::tensors::Capture::open(&e.path())?;
                    return Ok(cap.get("latent")?.f32s());
                }
            }
        }
        bail!("声づくりの声「{stem}」の latent がありません。export_encoders.py で変換してください")
    }

    pub fn speakers_payload(&self) -> Value {
        Value::Array(self.speakers.iter().map(|s| {
            let (generation, matched, tokens) = if s.path.is_some() { self.generation_fields(&s.name) } else { (Value::Null, Value::Null, Value::Null) };
            json!({
                "name": s.display_name, "speaker_uuid": s.uuid,
                "styles": [{"name": "ノーマル", "id": s.style_id, "type": "talk"}],
                "version": SPEAKER_VERSION, "irodori_folder": s.folder,
                "irodori_speaker_generation": generation, "irodori_generation_match": matched,
                "irodori_speaker_tokens": tokens,
            })
        }).collect())
    }

    pub fn info_payload(&self, s: &SpeakerEntry, url: Option<&str>) -> Value {
        let res = |v: &String| -> Value {
            match url {
                Some(host) => Value::String(format!("http://{host}/irodori/resource/{}", sha256_hex(v.as_bytes()))),
                None => Value::String(v.clone()),
            }
        };
        let opt = |v: &Option<String>| v.as_ref().map(&res).unwrap_or(Value::Null);
        json!({
            "policy": s.policy.clone().unwrap_or_default().replace('\n', "  \n"),
            "credit": s.credit,
            "portrait": res(&s.portrait),
            "style_infos": [{
                "id": s.style_id, "icon": res(&s.icon), "portrait": res(&s.portrait), "voice_samples": [],
                "mouth_open": opt(&s.mouth_open), "blink": opt(&s.blink),
                "mouth_parts": s.mouth_parts.as_ref().map(|m| Value::Object(m.iter().map(|(k, v)| (k.clone(), res(v))).collect())).unwrap_or(Value::Null),
            }],
        })
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn voice_display_name(path: &Path) -> String {
    std::fs::read_to_string(path).ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .filter(|v| v.get("version").and_then(|x| x.as_i64()) == Some(1))
        .and_then(|v| v.get("name").and_then(|n| n.as_str()).map(|s| s.to_string()))
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| speaker_stem(path))
}

fn small_file(p: &Path, limit: u64) -> Option<Vec<u8>> {
    let meta = std::fs::metadata(p).ok()?;
    if meta.is_file() && meta.len() <= limit { std::fs::read(p).ok() } else { None }
}

fn with_name(p: &Path, name: &str) -> PathBuf {
    p.with_file_name(name)
}

/// speaker_catalog.thumbnail_for: first matching image, cropped around the face to 512x512 PNG.
fn thumbnail_for(path: &Path) -> Option<String> {
    let stem = speaker_stem(path);
    let parent = path.parent()?.to_path_buf();
    let icon_dirs = [parent.join("icon"), parent.join(&stem).join("icon")];
    let mut c: Vec<PathBuf> = IMAGE_EXTS.iter().map(|e| parent.join("thumbnails").join(format!("{stem}{e}"))).collect();
    c.extend(IMAGE_EXTS.iter().map(|e| with_name(path, &format!("icon{e}"))));
    for d in &icon_dirs {
        c.extend(IMAGE_EXTS.iter().map(|e| d.join(format!("{stem}{e}"))));
    }
    for d in &icon_dirs {
        c.extend(IMAGE_EXTS.iter().map(|e| d.join(format!("icon{e}"))));
    }
    c.extend(IMAGE_EXTS.iter().map(|e| with_name(path, &format!("{stem}{e}"))));
    c.extend(IMAGE_EXTS.iter().map(|e| path.with_extension(e.trim_start_matches('.'))));
    for p in c {
        if let Some(raw) = small_file(&p, 2_000_000) {
            return Some(b64(&crop_icon(&raw).unwrap_or(raw)));
        }
    }
    None
}

fn crop_icon(raw: &[u8]) -> Option<Vec<u8>> {
    use image::{GenericImageView, RgbaImage, imageops};
    let img = image::load_from_memory(raw).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    let (mut l, mut t, mut r, mut b) = (w, h, 0u32, 0u32);
    for (x, y, px) in img.enumerate_pixels() {
        if px[3] != 0 {
            l = l.min(x);
            t = t.min(y);
            r = r.max(x + 1);
            b = b.max(y + 1);
        }
    }
    let mut src = image::DynamicImage::ImageRgba8(img);
    if r > l && b > t {
        let (bw, bh) = (r - l, b - t);
        let side = bw.max((bh as f64 * 0.72) as u32);
        let cx = (l + r) / 2;
        let cy = t + (bh as f64 * 0.36) as u32;
        let left = (cx as i64 - side as i64 / 2).clamp(0, (w as i64 - side as i64).max(0)) as u32;
        let top = (cy as i64 - side as i64 / 2).clamp(0, (h as i64 - side as i64).max(0)) as u32;
        src = src.crop_imm(left, top, side.min(w), side.min(h));
    }
    let (sw, sh) = src.dimensions();
    let scale = (512.0 / sw as f64).min(512.0 / sh as f64).min(1.0);
    let (nw, nh) = (((sw as f64 * scale).round() as u32).max(1), ((sh as f64 * scale).round() as u32).max(1));
    let small = src.resize_exact(nw, nh, imageops::FilterType::Lanczos3).to_rgba8();
    let mut canvas = RgbaImage::new(512, 512);
    imageops::overlay(&mut canvas, &small, ((512 - nw) / 2) as i64, ((512 - nh) / 2) as i64);
    let mut out = std::io::Cursor::new(Vec::new());
    canvas.write_to(&mut out, image::ImageFormat::Png).ok()?;
    Some(out.into_inner())
}

fn sidecar(path: &Path, suffixes: &[&str]) -> Option<String> {
    let stem = speaker_stem(path);
    let parent = path.parent()?;
    let mut c: Vec<PathBuf> = Vec::new();
    for s in suffixes {
        for e in IMAGE_EXTS {
            c.push(parent.join("thumbnails").join(format!("{stem}{s}{e}")));
        }
    }
    for s in suffixes {
        for e in IMAGE_EXTS {
            c.push(with_name(path, &format!("{stem}{s}{e}")));
        }
    }
    c.into_iter().find_map(|p| small_file(&p, 2_000_000)).map(|b| b64(&b))
}

fn mouth_parts_for(path: &Path) -> Option<BTreeMap<String, String>> {
    let mut parts = BTreeMap::new();
    for shape in MOUTH_SHAPES {
        let suffixes = [format!("_mouth_{shape}"), format!(".mouth-{shape}"), format!("_mouth{shape}")];
        let refs: Vec<&str> = suffixes.iter().map(|s| s.as_str()).collect();
        if let Some(v) = sidecar(path, &refs) {
            parts.insert(shape.to_string(), v);
        }
    }
    if parts.is_empty() { None } else { Some(parts) }
}

fn portrait_for(path: &Path) -> Option<String> {
    let stem = speaker_stem(path);
    IMAGE_EXTS.iter().map(|e| with_name(path, &format!("{stem}{e}")))
        .find_map(|p| small_file(&p, 8_000_000)).map(|b| b64(&b))
}

fn read_credit(path: &Path, names: &[&str]) -> Option<String> {
    for n in names {
        let p = with_name(path, n);
        let Some(raw) = small_file(&p, 64_000) else { continue };
        let Ok(text) = String::from_utf8(raw) else { continue };
        let text = text.replace("\r\n", "\n").replace('\r', "\n"); // read_text: universal newlines
        let credit = if n.ends_with(".json") {
            match serde_json::from_str::<Value>(&text) {
                Ok(Value::String(s)) => s.trim().to_string(),
                Ok(Value::Object(m)) => ["credit", "text", "illustrator", "artist"].iter()
                    .filter_map(|k| m.get(*k).filter(|v| !v.is_null() && v.as_str() != Some("")).map(|v| match v {
                        Value::String(s) => s.trim().to_string(),
                        other => other.to_string(),
                    }))
                    .collect::<Vec<_>>().join("\n"),
                _ => String::new(),
            }
        } else {
            text.trim().to_string()
        };
        if !credit.is_empty() {
            return Some(credit);
        }
    }
    None
}
