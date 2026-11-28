//! wrapper/acting_tags.py: other TTS engines' acting tags ([laughing], <sigh>, (laughs) ...) to emoji.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::pyre::{self, group};
use crate::wrapper_tables as t;

use crate::wrapper_tables::{MARK_CLOSE, MARK_OPEN};

const DROP: &str = "";

struct Tables {
    words: HashMap<&'static str, &'static str>,
    phrases: HashMap<&'static str, &'static str>,
    japanese: HashMap<&'static str, &'static str>,
    brk: fancy_regex::Regex,
    strict: regex::Regex,
    loose: fancy_regex::Regex,
    word: regex::Regex,
    marked: regex::Regex,
}

/// a pattern letter as Python's re.IGNORECASE matches it
fn ci(word: &str) -> String {
    word.chars()
        .map(|c| match c {
            'i' => "[iI\\x{130}\\x{131}]".to_string(),
            'k' => "[kK\\x{212A}]".to_string(),
            's' => "[sS\\x{17F}]".to_string(),
            c if c.is_ascii_lowercase() => format!("[{c}{}]", c.to_ascii_uppercase()),
            c => c.to_string(),
        })
        .collect()
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let content = r"[^\[\]<>()（）［］＜＞|*\n]{1,40}";
        let w = pyre::word_class();
        // \b next to a word letter: break\b -> (?![\w]), \btime -> (?<![\w])
        let brk = format!(
            r#"[<＜]\s*{}(?![{w}])(?:[^>＞]*?(?<![{w}]){}\s*=\s*["']?\s*([0-9]+(?:\.[0-9]+)?)\s*({}|{})?\s*["']?)?[^>＞]*[>＞]"#,
            ci("break"),
            ci("time"),
            ci("ms"),
            ci("s")
        );
        let strict = format!(r"[<＜]\|?\s*(/)?\s*({content}?)\s*/?\s*\|?[>＞]|[\[［]\s*({content})\s*[\]］]");
        let loose = format!(
            r"[(（]\s*({content})\s*[)）]|\*({content})\*|(?<![|｜])\|([A-Za-z][A-Za-z \-']{{0,24}})\|"
        );
        Tables {
            words: t::ACTING_WORDS.iter().copied().collect(),
            phrases: t::ACTING_PHRASES.iter().copied().collect(),
            japanese: t::ACTING_JAPANESE.iter().copied().collect(),
            brk: pyre::fancy(&brk),
            strict: pyre::plain(&strict),
            loose: pyre::fancy(&loose),
            word: pyre::plain("[a-z0-9]+"),
            marked: pyre::plain(&format!("[ \t　]*{MARK_OPEN}([^{MARK_CLOSE}]*){MARK_CLOSE}[ \t　]*")),
        }
    })
}

fn stems(word: &str) -> Vec<String> {
    let mut out = vec![word.to_string()];
    for (suffix, repl) in [
        ("ally", ""),
        ("ily", "y"),
        ("ly", ""),
        ("ing", ""),
        ("ing", "e"),
        ("ed", ""),
        ("ed", "e"),
        ("es", ""),
        ("s", ""),
        ("ies", "y"),
        ("ied", "y"),
    ] {
        // words are [a-z0-9]+ (ASCII), so byte lengths are character counts
        if word.ends_with(suffix) && word.len() > suffix.len() + 1 {
            let stem = format!("{}{}", &word[..word.len() - suffix.len()], repl);
            let b = stem.as_bytes();
            let doubled = (suffix == "ing" || suffix == "ed") && b.len() > 2 && b[b.len() - 1] == b[b.len() - 2];
            let short = stem[..stem.len() - 1].to_string();
            out.push(stem);
            if doubled {
                out.push(short);
            }
        }
    }
    out
}

fn lookup_word(word: &str) -> Option<&'static str> {
    let t = tables();
    stems(word).iter().find_map(|s| t.words.get(s.as_str()).copied())
}

/// acting_tags.lookup: tag content -> emoji ("" = drop); None if not in the tables.
pub fn lookup(content: &str, loose: bool) -> Option<&'static str> {
    let t = tables();
    let text = pyre::strip_chars(pyre::strip(content), ".,!?:;。、");
    if text.is_empty() {
        return None;
    }
    if let Some(v) = t.japanese.get(text) {
        return Some(v);
    }
    let lowered = text.to_lowercase().replace('_', " ").replace('-', " ");
    let words: Vec<&str> = t.word.find_iter(&lowered).map(|m| m.as_str()).collect();
    if words.is_empty() {
        return None;
    }
    let phrase = words.join(" ");
    if let Some(v) = t.phrases.get(phrase.as_str()) {
        return Some(v);
    }
    if loose && words.len() > 1 {
        return None;
    }
    let found: Vec<Option<&'static str>> = words.iter().map(|w| lookup_word(w)).collect();
    if found.contains(&Some(DROP)) {
        return Some(DROP);
    }
    found.into_iter().flatten().find(|v| !v.is_empty())
}

fn pauses(seconds: f64) -> String {
    let n = pyre::round_half_even(seconds / 0.4);
    let n = n.clamp(1.0, 5.0) as usize; // max(1, min(5, round(...)))
    t::PAUSE.repeat(n)
}

fn brk(caps: &fancy_regex::Captures) -> String {
    let Some(value) = group(caps, 1) else {
        return t::PAUSE.to_string();
    };
    let unit = group(caps, 2).unwrap_or("").to_lowercase();
    let seconds: f64 = value.parse::<f64>().unwrap() / if unit == "ms" { 1000.0 } else { 1.0 };
    pauses(seconds)
}

fn strict(caps: &regex::Captures) -> String {
    let whole = caps.get(0).unwrap().as_str();
    if let Some(name) = caps.get(2) {
        if whole.starts_with('<') || whole.starts_with('＜') {
            let lowered = pyre::strip(name.as_str()).to_lowercase();
            if lowered == "br" || lowered == "p" {
                return whole.to_string();
            }
            if caps.get(1).is_some() {
                return String::new();
            }
            return lookup(name.as_str(), false).unwrap_or("").to_string();
        }
    }
    let content = caps.get(3).unwrap().as_str();
    if content.trim_start_matches(pyre::is_space).starts_with('/') {
        return String::new();
    }
    lookup(content, false).unwrap_or("").to_string()
}

fn loose(caps: &fancy_regex::Captures) -> String {
    let whole = group(caps, 0).unwrap();
    let content = group(caps, 1).filter(|s| !s.is_empty()).or(group(caps, 2));
    if let Some(content) = content {
        return match lookup(content, true) {
            None => whole.to_string(),
            Some(v) => v.to_string(),
        };
    }
    match lookup(group(caps, 3).unwrap(), false) {
        None => t::NOD.to_string(),
        Some(v) => v.to_string(),
    }
}

fn marked(out: String, whole: &str, changed: &mut bool) -> String {
    if out == whole {
        return out;
    }
    *changed = true;
    format!("{MARK_OPEN}{out}{MARK_CLOSE}")
}

fn join(text: &str) -> String {
    let t = tables();
    pyre::sub_plain(&t.marked, text, |caps| {
        let m = caps.get(0).unwrap();
        let before = pyre::char_before(text, m.start());
        let after = pyre::char_at(text, m.end());
        let body = caps.get(1).unwrap().as_str();
        let alnum = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
        if alnum(before) && alnum(after) {
            return if body.is_empty() { " ".to_string() } else { format!(" {body} ") };
        }
        let whole = m.as_str();
        if body.is_empty() && before.is_some() && after.is_some() && whole != pyre::strip(whole) {
            return " ".to_string();
        }
        body.to_string()
    })
}

/// acting_tags.replace_acting_tags
pub fn replace_acting_tags(text: &str) -> String {
    if !text.chars().any(|c| "[]<>()（）［］＜＞|*".contains(c)) {
        return text.to_string();
    }
    let t = tables();
    let mut changed = false;
    let text = pyre::sub_fancy(&t.brk, text, |caps| marked(brk(caps), group(caps, 0).unwrap(), &mut changed));
    let text = pyre::sub_plain(&t.strict, &text, |caps| marked(strict(caps), caps.get(0).unwrap().as_str(), &mut changed));
    let text = pyre::sub_fancy(&t.loose, &text, |caps| marked(loose(caps), group(caps, 0).unwrap(), &mut changed));
    if changed { join(&text) } else { text }
}
