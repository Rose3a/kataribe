//! wrapper/reading_dictionary.py: user dictionary, built-in readings, ReadingDictionary.convert.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use serde_json::{Map, Value, json};

use crate::english::{English, to_hiragana};
use crate::normalize::normalize_width;
use crate::pyre;
use crate::text_cleanup::clean_pasted_text;

/// Errors of the user dictionary, shaped like the Python exceptions the engine turns into HTTP errors:
/// `NotFound` is a KeyError (404), `Invalid` a ValueError/TypeError (400), `Io` anything else (500).
/// `to_string()` is Python's `str(exc)` (a KeyError's text is quoted: `'単語が見つかりません'`);
/// `message()` is the bare text.
#[derive(Debug, Clone, PartialEq)]
pub enum DictError {
    NotFound(String),
    Invalid(String),
    Io(String),
}

impl DictError {
    pub fn message(&self) -> &str {
        match self {
            DictError::NotFound(m) | DictError::Invalid(m) | DictError::Io(m) => m,
        }
    }

    /// HTTP status the Python engine answers with
    pub fn status(&self) -> u16 {
        match self {
            DictError::NotFound(_) => 404,
            DictError::Invalid(_) => 400,
            DictError::Io(_) => 500,
        }
    }
}

impl fmt::Display for DictError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DictError::NotFound(m) => write!(f, "{}", pyre::py_repr(m)),
            DictError::Invalid(m) | DictError::Io(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for DictError {}

fn invalid(m: &str) -> DictError {
    DictError::Invalid(m.to_string())
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python `int(v)` for a JSON value
fn py_int(v: &Value) -> Result<i64, DictError> {
    match v {
        Value::Bool(b) => Ok(*b as i64),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i)
            } else if n.as_u64().is_some() {
                Ok(i64::MAX)
            } else {
                Ok(n.as_f64().unwrap().trunc().clamp(i64::MIN as f64, i64::MAX as f64) as i64)
            }
        }
        Value::String(s) => pyre::py_int_str(s).map_err(DictError::Invalid),
        other => Err(DictError::Invalid(format!(
            "int() argument must be a string, a bytes-like object or a real number, not '{}'",
            type_name(other)
        ))),
    }
}

fn is_kana_reading(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| ('ァ'..='ヴ').contains(&c) || c == 'ー')
}

/// len(re.findall(r"[ァ-ヴー][ァィゥェォャュョヮ]?", pronunciation)) on an all-kana reading
fn mora_count(s: &str) -> i64 {
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut n = 0;
    while i < chars.len() {
        n += 1;
        i += 1;
        if i < chars.len() && "ァィゥェォャュョヮ".contains(chars[i]) {
            i += 1;
        }
    }
    n
}

/// reading_dictionary.make_word on JSON values (what _validate passes)
pub fn make_word_value(surface: &Value, pronunciation: &Value, accent_type: &Value, priority: &Value) -> Result<Map<String, Value>, DictError> {
    let surface = match surface {
        Value::String(s) if !pyre::strip(s).is_empty() => s,
        _ => return Err(invalid("単語は必須です")),
    };
    let Value::String(pronunciation) = pronunciation else {
        return Err(invalid("読みはカタカナで入力してください"));
    };
    let pronunciation: String = pyre::nfkc(pronunciation)
        .chars()
        .map(|c| if ('ぁ'..='ゖ').contains(&c) { char::from_u32(c as u32 + 0x60).unwrap() } else { c })
        .collect();
    if !is_kana_reading(&pronunciation) {
        return Err(invalid("読みはひらがな・カタカナで入力してください"));
    }
    let count = mora_count(&pronunciation);
    let accent_type = py_int(accent_type)?;
    let priority = py_int(priority)?;
    if !(0..=10).contains(&priority) || !(0..=count).contains(&accent_type) {
        return Err(invalid("優先度またはアクセントの範囲が不正です"));
    }
    let word = json!({
        "surface": normalize_width(surface),
        "pronunciation": pronunciation,
        "yomi": pronunciation,
        "accent_type": accent_type,
        "priority": priority,
        "mora_count": count,
        "part_of_speech": "名詞",
        "part_of_speech_detail_1": "固有名詞",
        "part_of_speech_detail_2": "一般",
        "part_of_speech_detail_3": "*",
        "inflectional_type": "*",
        "inflectional_form": "*",
        "stem": "*",
        "accent_associative_rule": "*",
    });
    match word {
        Value::Object(m) => Ok(m),
        _ => unreachable!(),
    }
}

/// uuid.UUID(key): only checks that the key parses
fn check_uuid(key: &str) -> Result<(), DictError> {
    let hex = key.replace("urn:", "").replace("uuid:", "");
    let hex = hex.trim_matches(|c| c == '{' || c == '}').replace('-', "");
    if hex.chars().count() != 32 {
        return Err(invalid("badly formed hexadecimal UUID string"));
    }
    if !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(DictError::Invalid(format!("invalid literal for int() with base 16: {}", pyre::py_repr(&hex))));
    }
    Ok(())
}

/// ReadingDictionary._validate
pub fn validate(words: &Value) -> Result<Map<String, Value>, DictError> {
    let Value::Object(words) = words else {
        return Err(invalid("辞書はオブジェクトで指定してください"));
    };
    let mut result = Map::new();
    for (key, word) in words {
        check_uuid(key)?;
        let Value::Object(word) = word else {
            return Err(invalid("辞書の単語が不正です"));
        };
        let null = Value::Null;
        let made = make_word_value(
            word.get("surface").unwrap_or(&null),
            word.get("pronunciation").unwrap_or(&null),
            word.get("accent_type").unwrap_or(&json!(0)),
            word.get("priority").unwrap_or(&json!(5)),
        )?;
        result.insert(key.clone(), Value::Object(made));
    }
    Ok(result)
}

// ---------------------------------------------------------------- built-in readings

struct BuiltinTables {
    words: Option<(regex::Regex, HashMap<String, String>)>,
    units: Option<(fancy_regex::Regex, HashMap<String, String>)>,
}

/// BuiltinReadings: data/builtin_readings.json, re-read when its mtime changes.
pub struct BuiltinReadings {
    path: PathBuf,
    state: Mutex<(Option<Option<SystemTime>>, Arc<BuiltinTables>)>,
}

fn ascii_word(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || ".+/&' -".contains(c))
}

fn is_kanji(c: char) -> bool {
    ('一'..='龯').contains(&c) || c == '々' || c == '〆' || c == 'ヶ'
}

impl BuiltinReadings {
    pub fn new(path: PathBuf) -> Self {
        BuiltinReadings {
            path,
            state: Mutex::new((None, Arc::new(BuiltinTables { words: None, units: None }))),
        }
    }

    fn load(path: &Path) -> anyhow::Result<BuiltinTables> {
        let data: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let mut words: Vec<(String, String)> = Vec::new();
        let mut table = HashMap::new();
        for e in data.get("entries").and_then(|v| v.as_array()).into_iter().flatten() {
            let surface = normalize_width(e["surface"].as_str().unwrap_or_default());
            let reading = e["reading"].as_str().unwrap_or_default().to_string();
            if !table.contains_key(&surface) {
                table.insert(surface.clone(), reading.clone());
                words.push((surface, reading));
            }
        }
        // keep: forms left as written (a kanji-final headword must not match inside a word with okurigana)
        for k in data.get("keep").and_then(|v| v.as_array()).into_iter().flatten() {
            let surface = normalize_width(k.as_str().unwrap_or_default());
            if !surface.is_empty() && !table.contains_key(&surface) {
                table.insert(surface.clone(), surface.clone());
                words.push((surface.clone(), surface));
            }
        }
        let mut units: Vec<String> = Vec::new();
        let mut unit_table = HashMap::new();
        for e in data.get("units").and_then(|v| v.as_array()).into_iter().flatten() {
            let surface = normalize_width(e["surface"].as_str().unwrap_or_default());
            let reading = e["reading"].as_str().unwrap_or_default().to_string();
            if unit_table.insert(surface.clone(), reading).is_none() {
                units.push(surface);
            }
        }
        let mut ordered: Vec<&String> = words.iter().map(|(s, _)| s).collect();
        ordered.sort_by_key(|s| std::cmp::Reverse(s.chars().count()));
        let words = (!ordered.is_empty()).then(|| {
            let alt: Vec<String> = ordered.iter().map(|s| regex::escape(s)).collect();
            (regex::Regex::new(&alt.join("|")).unwrap(), table)
        });
        let mut ordered: Vec<&String> = units.iter().collect();
        ordered.sort_by_key(|s| std::cmp::Reverse(s.chars().count()));
        let units = (!ordered.is_empty()).then(|| {
            let alt: Vec<String> = ordered.iter().map(|s| regex::escape(s)).collect();
            (pyre::fancy(&format!("(?<=[0-9]) ?({})(?![A-Za-z])", alt.join("|"))), unit_table)
        });
        Ok(BuiltinTables { words, units })
    }

    fn tables(&self) -> Arc<BuiltinTables> {
        let mtime = std::fs::metadata(&self.path).and_then(|m| m.modified()).ok();
        let mut state = self.state.lock().unwrap();
        if state.0 != Some(mtime) {
            let tables = if mtime.is_some() {
                match Self::load(&self.path) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!("[irodori] builtin readings unreadable ({}): {e}", self.path.display());
                        return state.1.clone();
                    }
                }
            } else {
                BuiltinTables { words: None, units: None }
            };
            *state = (Some(mtime), Arc::new(tables));
        }
        state.1.clone()
    }

    pub fn apply(&self, text: &str) -> String {
        let tables = self.tables();
        let mut text = text.to_string();
        if let Some((re, table)) = &tables.words {
            let src = text.clone();
            text = pyre::sub_plain(re, &src, |caps| {
                let m = caps.get(0).unwrap();
                if bounded(&src, m.start(), m.end()) { table[m.as_str()].clone() } else { m.as_str().to_string() }
            });
        }
        if let Some((re, table)) = &tables.units {
            text = pyre::sub_fancy(re, &text, |caps| table[pyre::group(caps, 1).unwrap()].clone());
        }
        text
    }
}

/// _bounded: ASCII words need non-alphanumeric neighbours, kanji words non-kanji neighbours.
fn bounded(text: &str, start: usize, end: usize) -> bool {
    let word = &text[start..end];
    let before = pyre::char_before(text, start);
    let after = pyre::char_at(text, end);
    let alnum = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
    if ascii_word(word) {
        return !(alnum(before) || alnum(after));
    }
    if is_kanji(word.chars().next().unwrap()) && before.is_some_and(is_kanji) {
        return false;
    }
    !(is_kanji(word.chars().last().unwrap()) && after.is_some_and(is_kanji))
}

// ---------------------------------------------------------------- user dictionary

struct Compiled {
    /// (pattern, join pattern, readings)
    plain: regex::Regex,
    joined: regex::Regex,
    readings: HashMap<String, String>,
}

struct UserState {
    words: Map<String, Value>,
    compiled: Option<Arc<Compiled>>,
}

pub struct ReadingDictionary {
    path: Option<PathBuf>,
    state: Mutex<UserState>,
    pub builtin: BuiltinReadings,
    pub english: English,
}

#[derive(Clone, Copy, PartialEq)]
pub enum EnglishMode {
    Off,
    Katakana,
    Hiragana,
}

impl ReadingDictionary {
    pub fn new(path: Option<PathBuf>, builtin: BuiltinReadings, english: English) -> anyhow::Result<Self> {
        let d = ReadingDictionary { path, state: Mutex::new(UserState { words: Map::new(), compiled: None }), builtin, english };
        d.reload()?;
        Ok(d)
    }

    /// Re-read the user dictionary file (Python reads it once at start; edits go through put/delete/import).
    pub fn reload(&self) -> anyhow::Result<()> {
        let words = match &self.path {
            Some(p) if p.exists() => validate(&serde_json::from_str(&std::fs::read_to_string(p)?)?)?,
            _ => Map::new(),
        };
        let mut state = self.state.lock().unwrap();
        state.words = words;
        state.compiled = None;
        Ok(())
    }

    pub fn snapshot(&self) -> Map<String, Value> {
        self.state.lock().unwrap().words.clone()
    }

    fn save(&self, state: &mut UserState, words: Map<String, Value>) -> Result<(), DictError> {
        if let Some(path) = &self.path {
            let io = |e: std::io::Error| DictError::Io(e.to_string());
            let dir = path.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
            std::fs::create_dir_all(&dir).map_err(io)?;
            let tmp = dir.join(format!(".{}.{}.tmp", path.file_name().unwrap_or_default().to_string_lossy(), uuid::Uuid::new_v4().simple()));
            let text = serde_json::to_string_pretty(&Value::Object(words.clone())).unwrap();
            let result = std::fs::write(&tmp, text.as_bytes()).and_then(|_| std::fs::rename(&tmp, path));
            if result.is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
            result.map_err(io)?;
        }
        state.words = words;
        state.compiled = None;
        Ok(())
    }

    /// put(word, key): key None -> new uuid4
    pub fn put(&self, word: &Value, key: Option<&str>) -> Result<String, DictError> {
        let mut state = self.state.lock().unwrap();
        if let Some(k) = key {
            if !state.words.contains_key(k) {
                return Err(DictError::NotFound("単語が見つかりません".to_string()));
            }
        }
        let key = match key {
            Some(k) if !k.is_empty() => k.to_string(),
            _ => uuid::Uuid::new_v4().to_string(),
        };
        let mut one = Map::new();
        one.insert(key.clone(), word.clone());
        let incoming = validate(&Value::Object(one))?;
        let mut words = state.words.clone();
        for (k, v) in incoming {
            words.insert(k, v);
        }
        self.save(&mut state, words)?;
        Ok(key)
    }

    pub fn delete(&self, key: &str) -> Result<(), DictError> {
        let mut state = self.state.lock().unwrap();
        let mut words = state.words.clone();
        if words.shift_remove(key).is_none() {
            return Err(DictError::NotFound(key.to_string()));
        }
        self.save(&mut state, words)
    }

    pub fn import_words(&self, words: &Value, override_: bool) -> Result<(), DictError> {
        let incoming = validate(words)?;
        let mut state = self.state.lock().unwrap();
        let merged = if override_ {
            let mut m = state.words.clone();
            for (k, v) in incoming {
                m.insert(k, v);
            }
            m
        } else {
            let mut m = incoming;
            for (k, v) in &state.words {
                m.insert(k.clone(), v.clone());
            }
            m
        };
        self.save(&mut state, merged)
    }

    fn compiled(&self) -> Option<Arc<Compiled>> {
        let mut state = self.state.lock().unwrap();
        if state.words.is_empty() {
            return None;
        }
        if let Some(c) = &state.compiled {
            return Some(c.clone());
        }
        // sorted by (-len(surface), -priority), stable
        let mut words: Vec<&Map<String, Value>> = state.words.values().filter_map(|v| v.as_object()).collect();
        words.sort_by_key(|w| {
            let s = w["surface"].as_str().unwrap_or_default().chars().count() as i64;
            let p = w["priority"].as_i64().unwrap_or(0);
            (-s, -p)
        });
        let mut readings: HashMap<String, String> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        for w in words {
            let surface = normalize_width(w["surface"].as_str().unwrap_or_default());
            let cleaned = clean_pasted_text(&surface, true);
            let surface = if cleaned.is_empty() { surface } else { cleaned };
            let mut variants = vec![surface.clone()];
            if surface.is_ascii() && surface == surface.to_lowercase() && surface.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
                let mut v = surface[..1].to_uppercase();
                v.push_str(&surface[1..]);
                variants.push(v);
            }
            for v in variants {
                if !readings.contains_key(&v) {
                    readings.insert(v.clone(), w["pronunciation"].as_str().unwrap_or_default().to_string());
                    order.push(v);
                }
            }
        }
        order.sort_by_key(|s| std::cmp::Reverse(s.chars().count()));
        let alt: Vec<String> = order.iter().map(|s| regex::escape(s)).collect();
        let body = format!("({})", alt.join("|"));
        let compiled = Arc::new(Compiled {
            plain: regex::Regex::new(&body).unwrap(),
            joined: regex::Regex::new(&format!("[ \t　]*{body}[ \t　]*")).unwrap(),
            readings,
        });
        state.compiled = Some(compiled.clone());
        Some(compiled)
    }

    /// ReadingDictionary.convert
    pub fn convert(&self, text: &str, english: EnglishMode, hiragana_style: bool, join_spacing: bool) -> String {
        let join = english != EnglishMode::Off && join_spacing;
        let rest = |part: &str| -> String {
            let part = self.builtin.apply(part);
            match english {
                EnglishMode::Off => part,
                mode => self.english.convert(&part, mode == EnglishMode::Hiragana, join),
            }
        };
        let text = normalize_width(text);
        let parts: Vec<String> = match self.compiled() {
            None => vec![rest(&text)],
            Some(c) => {
                let re = if join { &c.joined } else { &c.plain };
                let mut parts = Vec::new();
                let mut start = 0;
                for caps in re.captures_iter(&text) {
                    let m0 = caps.get(0).unwrap();
                    let m1 = caps.get(1).unwrap();
                    let word = m1.as_str();
                    if ascii_word(word) {
                        let alnum = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
                        if alnum(pyre::char_before(&text, m1.start())) || alnum(pyre::char_at(&text, m1.end())) {
                            continue;
                        }
                    }
                    parts.push(rest(&text[start..m0.start()]));
                    parts.push(c.readings[word].clone());
                    start = m0.end();
                }
                parts.push(rest(&text[start..]));
                parts
            }
        };
        let mut out = String::new();
        for part in parts {
            if hiragana_style {
                out.push_str(&to_hiragana(&part));
            } else {
                out.push_str(&part);
            }
        }
        out
    }
}

