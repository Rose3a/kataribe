//! wrapper/bunsetsu.py: split at bunsetsu heads (a content word after a particle / auxiliary verb).
//!
//! MeCab is the same libmecab.dll fugashi ships (loaded at run time through its C API) with the
//! unidic-lite dictionary, so the nodes are the ones `fugashi.Tagger()` returns. If the DLL or the
//! dictionary is missing, `available()` is false and nothing is split (as in Python).

use std::ffi::{CStr, CString, c_char, c_int};
use std::path::Path;
use std::sync::Mutex;

pub const SPLIT_MARK: char = '\u{2063}';
const FUZOKU: [&str; 2] = ["助詞", "助動詞"];
const NOT_HEAD: [&str; 5] = ["助詞", "助動詞", "接尾辞", "補助記号", "空白"];

/// struct mecab_node_t (mecab.h). `long` is 32-bit on Windows (LLP64).
#[repr(C)]
struct MecabNode {
    prev: *mut MecabNode,
    next: *mut MecabNode,
    enext: *mut MecabNode,
    bnext: *mut MecabNode,
    rpath: *mut std::ffi::c_void,
    lpath: *mut std::ffi::c_void,
    surface: *const c_char,
    feature: *const c_char,
    id: u32,
    length: u16,
    rlength: u16,
    rc_attr: u16,
    lc_attr: u16,
    posid: u16,
    char_type: u8,
    stat: u8,
    isbest: u8,
    alpha: f32,
    beta: f32,
    prob: f32,
    wcost: i16,
    cost: std::ffi::c_long,
}

const MECAB_BOS_NODE: u8 = 2;
const MECAB_EOS_NODE: u8 = 3;

type MecabNew = unsafe extern "C" fn(c_int, *mut *mut c_char) -> *mut std::ffi::c_void;
type MecabSparseToNode = unsafe extern "C" fn(*mut std::ffi::c_void, *const c_char) -> *const MecabNode;
type MecabStrError = unsafe extern "C" fn(*mut std::ffi::c_void) -> *const c_char;
type MecabDestroy = unsafe extern "C" fn(*mut std::ffi::c_void);

struct Tagger {
    _lib: libloading::Library,
    mecab: *mut std::ffi::c_void,
    sparse_tonode: MecabSparseToNode,
    destroy: MecabDestroy,
}

// The tagger is only used behind the Mutex (MeCab's Tagger is not used from two threads at once).
unsafe impl Send for Tagger {}

impl Drop for Tagger {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.mecab) };
    }
}

pub struct Bunsetsu {
    tagger: Option<Mutex<Tagger>>,
    error: Option<String>,
}

impl Bunsetsu {
    pub fn unavailable(reason: &str) -> Self {
        Bunsetsu { tagger: None, error: Some(reason.to_string()) }
    }

    /// Load libmecab and open the dictionary like fugashi.Tagger() with unidic-lite
    /// (`-r <dicdir>/mecabrc -d <dicdir>`).
    pub fn load(dll: &Path, dicdir: &Path) -> Self {
        match Self::open(dll, dicdir) {
            Ok(t) => Bunsetsu { tagger: Some(Mutex::new(t)), error: None },
            Err(e) => Bunsetsu { tagger: None, error: Some(format!("{e:#}")) },
        }
    }

    fn open(dll: &Path, dicdir: &Path) -> anyhow::Result<Tagger> {
        unsafe {
            let lib = libloading::Library::new(dll)?;
            let new: MecabNew = *lib.get::<MecabNew>(b"mecab_new\0")?;
            let sparse_tonode: MecabSparseToNode = *lib.get::<MecabSparseToNode>(b"mecab_sparse_tonode\0")?;
            let strerror: MecabStrError = *lib.get::<MecabStrError>(b"mecab_strerror\0")?;
            let destroy: MecabDestroy = *lib.get::<MecabDestroy>(b"mecab_destroy\0")?;
            let rc = dicdir.join("mecabrc");
            let args: Vec<String> = vec![
                "fugashi".into(),
                "-C".into(),
                "-r".into(),
                rc.to_string_lossy().into_owned(),
                "-d".into(),
                dicdir.to_string_lossy().into_owned(),
            ];
            let cargs: Vec<CString> = args.iter().map(|a| CString::new(a.as_str()).unwrap()).collect();
            let mut argv: Vec<*mut c_char> = cargs.iter().map(|a| a.as_ptr() as *mut c_char).collect();
            let mecab = new(argv.len() as c_int, argv.as_mut_ptr());
            if mecab.is_null() {
                let msg = strerror(std::ptr::null_mut());
                let msg = if msg.is_null() { String::new() } else { CStr::from_ptr(msg).to_string_lossy().into_owned() };
                anyhow::bail!("mecab_new failed: {msg}");
            }
            Ok(Tagger { _lib: lib, mecab, sparse_tonode, destroy })
        }
    }

    pub fn available(&self) -> bool {
        self.tagger.is_some()
    }

    pub fn unavailable_reason(&self) -> Option<&str> {
        self.error.as_deref()
    }

    /// (surface, pos1) of each node, as fugashi gives them. MeCab reads a C string, so the text ends at a NUL.
    pub fn words(&self, text: &str) -> Vec<(String, String)> {
        let Some(tagger) = &self.tagger else { return vec![] };
        let text = text.split('\0').next().unwrap_or("");
        let c = CString::new(text).unwrap();
        let tagger = tagger.lock().unwrap();
        let mut out = Vec::new();
        unsafe {
            let mut node = (tagger.sparse_tonode)(tagger.mecab, c.as_ptr());
            if node.is_null() {
                return out;
            }
            // skip BOS; stop before EOS (fugashi: `while node.next`)
            node = (*node).next;
            while !node.is_null() && !(*node).next.is_null() {
                let n = &*node;
                if n.stat != MECAB_BOS_NODE && n.stat != MECAB_EOS_NODE {
                    let bytes = std::slice::from_raw_parts(n.surface as *const u8, n.length as usize);
                    let surface = String::from_utf8_lossy(bytes).into_owned();
                    let feature = CStr::from_ptr(n.feature).to_string_lossy();
                    let pos1 = feature.split(',').next().unwrap_or("").to_string();
                    out.push((surface, pos1));
                }
                node = n.next;
            }
        }
        out
    }

    /// boundaries(): positions (in characters) of bunsetsu heads, not counting the start.
    pub fn boundaries(&self, text: &str) -> Vec<usize> {
        if self.tagger.is_none() || text.is_empty() {
            return vec![];
        }
        let words = self.words(text);
        let chars: Vec<char> = text.chars().collect();
        let mut spans: Vec<(usize, &str)> = Vec::new();
        let mut pos = 0;
        for (surface, pos1) in &words {
            // text.find(surface, pos): MeCab drops spaces, so map back onto the original string
            let sc: Vec<char> = surface.chars().collect();
            let Some(start) = find_chars(&chars, &sc, pos) else { continue };
            spans.push((start, pos1.as_str()));
            pos = start + sc.len();
        }
        spans
            .windows(2)
            .filter(|w| FUZOKU.contains(&w[0].1) && !NOT_HEAD.contains(&w[1].1))
            .map(|w| w[1].0)
            .collect()
    }

    /// mark(): insert U+2063 at bunsetsu heads; existing marks stay.
    pub fn mark(&self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        let mut out: Vec<String> = Vec::new();
        for part in text.split(SPLIT_MARK) {
            let chars: Vec<char> = part.chars().collect();
            let cuts: Vec<usize> = self.boundaries(part).into_iter().filter(|&b| 0 < b && b < chars.len()).collect();
            let mut pieces: Vec<String> = Vec::new();
            let mut last = 0;
            for b in cuts {
                // Python slices with the cut even if it goes backwards (it never does)
                pieces.push(slice(&chars, last, b));
                last = b;
            }
            pieces.push(slice(&chars, last, chars.len()));
            out.push(pieces.join(&SPLIT_MARK.to_string()));
        }
        out.join(&SPLIT_MARK.to_string())
    }
}

fn slice(chars: &[char], a: usize, b: usize) -> String {
    if a >= b { String::new() } else { chars[a..b].iter().collect() }
}

/// str.find(sub, start) on character arrays
fn find_chars(hay: &[char], needle: &[char], start: usize) -> Option<usize> {
    if start > hay.len() {
        return None;
    }
    if needle.is_empty() {
        return Some(start);
    }
    if needle.len() > hay.len() {
        return None;
    }
    (start..=hay.len() - needle.len()).find(|&i| hay[i..i + needle.len()] == *needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// MeCab from the project's Python venv (or KATARIBE_MECAB_DLL / KATARIBE_MECAB_DICDIR); skipped if absent.
    fn mecab() -> Option<Bunsetsu> {
        let site = PathBuf::from(env!("CARGO_MANIFEST_DIR")).ancestors().nth(4)?.join(".local/venv/Lib/site-packages");
        let dll = std::env::var_os("KATARIBE_MECAB_DLL").map(PathBuf::from).or_else(|| {
            std::fs::read_dir(site.join("fugashi.libs")).ok()?.find_map(|e| e.ok().map(|e| e.path()))
        })?;
        let dicdir = std::env::var_os("KATARIBE_MECAB_DICDIR").map(PathBuf::from).unwrap_or(site.join("unidic_lite/dicdir"));
        let b = Bunsetsu::load(&dll, &dicdir);
        assert!(b.available(), "{:?}", b.unavailable_reason());
        Some(b)
    }

    #[test]
    fn marks_bunsetsu_heads() {
        let Some(b) = mecab() else { return };
        // = Python bunsetsu.mark
        assert_eq!(b.mark("電車に乗ったら雨が降ってきた。"), "電車に\u{2063}乗ったら\u{2063}雨が\u{2063}降って\u{2063}きた。");
        assert_eq!(b.words("東京　タワー")[1], ("\u{3000}".to_string(), "空白".to_string()));
        assert_eq!(b.words("あ\0い").len(), 1);
    }
}
