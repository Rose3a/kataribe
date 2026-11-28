//! Python (3.11, Unicode 14.0) behaviour the port depends on: `str.isspace` / re `\s`,
//! re `\w`, `str.strip`, `int()`, `round()`, `html.unescape`, and NFKC.

use std::sync::OnceLock;

use unicode_normalization::UnicodeNormalization;

use crate::py_tables;

fn in_ranges(table: &[(u32, u32)], c: char) -> bool {
    let cp = c as u32;
    table
        .binary_search_by(|&(a, b)| {
            if b < cp {
                std::cmp::Ordering::Less
            } else if a > cp {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// `str.isspace()` (also what re `\s` and `str.strip()` use)
pub fn is_space(c: char) -> bool {
    (c as u32) < 0x80 && matches!(c, '\t'..='\r' | '\x1c'..=' ') || (c as u32 >= 0x80 && in_ranges(py_tables::SPACE, c))
}

/// re `\w`: `str.isalnum()` or `_`
pub fn is_word(c: char) -> bool {
    in_ranges(py_tables::WORD, c)
}

fn unassigned(c: char) -> bool {
    in_ranges(py_tables::UNASSIGNED, c)
}

/// `str.strip()`
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `str.strip(chars)`
pub fn strip_chars<'a>(s: &'a str, chars: &str) -> &'a str {
    s.trim_matches(|c| chars.contains(c))
}

fn class_of(table: &[(u32, u32)]) -> String {
    let mut out = String::new();
    for &(a, b) in table {
        if a == b {
            out.push_str(&format!("\\x{{{a:X}}}"));
        } else {
            out.push_str(&format!("\\x{{{a:X}}}-\\x{{{b:X}}}"));
        }
    }
    out
}

/// Contents (without brackets) of a regex character class equal to Python's `\s`.
pub fn space_class() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| class_of(py_tables::SPACE))
}

/// Contents (without brackets) of a regex character class equal to Python's `\w`.
pub fn word_class() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| class_of(py_tables::WORD))
}

/// Rewrite a pattern written with Python's `\s` into one the Rust engines read the same way.
/// (`\s` inside a class becomes the ranges, outside it becomes a class.)
pub fn py(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len() + 64);
    let mut chars = pattern.chars().peekable();
    let mut in_class = false;
    let mut class_start = false;
    while let Some(c) = chars.next() {
        if c == '\\' {
            let n = chars.next().expect("dangling backslash");
            if n == 's' {
                if in_class {
                    out.push_str(space_class());
                } else {
                    out.push('[');
                    out.push_str(space_class());
                    out.push(']');
                }
            } else {
                out.push('\\');
                out.push(n);
            }
            class_start = false;
            continue;
        }
        if !in_class && c == '[' {
            in_class = true;
            class_start = true;
            out.push(c);
            if chars.peek() == Some(&'^') {
                out.push(chars.next().unwrap());
            }
            continue;
        }
        if in_class && c == ']' && !class_start {
            in_class = false;
        }
        class_start = false;
        out.push(c);
    }
    out
}

pub fn fancy(pattern: &str) -> fancy_regex::Regex {
    fancy_regex::RegexBuilder::new(&py(pattern))
        .backtrack_limit(10_000_000)
        .build()
        .unwrap_or_else(|e| panic!("bad pattern {pattern}: {e}"))
}

pub fn plain(pattern: &str) -> regex::Regex {
    regex::Regex::new(&py(pattern)).unwrap_or_else(|e| panic!("bad pattern {pattern}: {e}"))
}

/// Python's `re.sub` with a function, on a fancy-regex pattern.
pub fn sub_fancy(re: &fancy_regex::Regex, text: &str, mut f: impl FnMut(&fancy_regex::Captures) -> String) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut pos = 0;
    while pos <= text.len() {
        let caps = match re.captures_from_pos(text, pos) {
            Ok(Some(c)) => c,
            Ok(None) => break,
            Err(e) => panic!("regex error: {e}"),
        };
        let m = caps.get(0).unwrap();
        out.push_str(&text[last..m.start()]);
        out.push_str(&f(&caps));
        last = m.end();
        if m.end() == m.start() {
            // empty match: step one character (Python also allows an empty match right after a match;
            // none of the ported patterns can match empty)
            match text[m.end()..].chars().next() {
                Some(c) => {
                    out.push(c);
                    last = m.end() + c.len_utf8();
                    pos = last;
                }
                None => break,
            }
        } else {
            pos = m.end();
        }
    }
    out.push_str(&text[last..]);
    out
}

/// Python's `re.sub` with a function, on a regex-crate pattern (no pattern here matches empty).
pub fn sub_plain(re: &regex::Regex, text: &str, mut f: impl FnMut(&regex::Captures) -> String) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for caps in re.captures_iter(text) {
        let m = caps.get(0).unwrap();
        debug_assert!(m.start() != m.end());
        out.push_str(&text[last..m.start()]);
        out.push_str(&f(&caps));
        last = m.end();
    }
    out.push_str(&text[last..]);
    out
}

pub fn group<'a>(caps: &'a fancy_regex::Captures, i: usize) -> Option<&'a str> {
    caps.get(i).map(|m| m.as_str())
}

/// The character before byte offset `i` (Python `text[i-1]`), if any.
pub fn char_before(text: &str, i: usize) -> Option<char> {
    text[..i].chars().next_back()
}

pub fn char_at(text: &str, i: usize) -> Option<char> {
    text[i..].chars().next()
}

/// `unicodedata.normalize("NFKC", s)` as Python 3.11 (Unicode 14.0) does it.
///
/// Code points unassigned in Unicode 14.0 are left untouched by Python (a starter with no
/// decomposition that never composes), so the text is normalized in pieces around them; for
/// assigned characters normalization is stable across Unicode versions.
pub fn nfkc(s: &str) -> String {
    if s.is_ascii() {
        return s.to_string();
    }
    if !s.chars().any(unassigned) {
        return s.nfkc().collect();
    }
    let mut out = String::with_capacity(s.len());
    let mut start = 0;
    for (i, c) in s.char_indices() {
        if unassigned(c) {
            out.extend(s[start..i].nfkc());
            out.push(c);
            start = i + c.len_utf8();
        }
    }
    out.extend(s[start..].nfkc());
    out
}

/// `round(x)` (half to even) for f64
pub fn round_half_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// `round(x, 2)`: correctly rounded to 2 decimals (Python rounds the exact binary value half to even).
pub fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().unwrap()
}

fn decimal_value(c: char) -> Option<u32> {
    let cp = c as u32;
    if c.is_ascii_digit() {
        return Some(cp - '0' as u32);
    }
    let zeros = py_tables::DECIMAL_ZEROS;
    let i = zeros.partition_point(|&z| z <= cp);
    if i == 0 {
        return None;
    }
    let z = zeros[i - 1];
    (cp - z < 10).then_some(cp - z)
}

/// Python `int(s)` for a str (base 10): whitespace around, sign, Unicode decimal digits,
/// single underscores between digits. Error text as Python's ValueError.
pub fn py_int_str(s: &str) -> Result<i64, String> {
    let err = || format!("invalid literal for int() with base 10: {}", py_repr(s));
    let t = strip(s);
    let (neg, body) = match t.chars().next() {
        Some('-') => (true, &t[1..]),
        Some('+') => (false, &t[1..]),
        _ => (false, t),
    };
    if body.is_empty() {
        return Err(err());
    }
    let mut value: i128 = 0;
    let mut prev_underscore = true; // no leading underscore
    for c in body.chars() {
        if c == '_' {
            if prev_underscore {
                return Err(err());
            }
            prev_underscore = true;
            continue;
        }
        let d = decimal_value(c).ok_or_else(err)?;
        value = (value * 10 + d as i128).min(i64::MAX as i128 + 1);
        prev_underscore = false;
    }
    if prev_underscore {
        return Err(err());
    }
    let v = if neg { -value } else { value };
    Ok(v.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
}

/// Python `repr(str)`.
pub fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
            c if (0x80..0xa0).contains(&(c as u32)) => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `html.unescape` of one `&...;` reference (what text_cleanup feeds it).
pub fn html_unescape(s: &str) -> String {
    // html._charref: &(#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[^\t\n\f <&#;]{1,32};?)
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        match charref(after) {
            Some((len, rep)) => {
                out.push_str(&rep);
                rest = &after[len..];
            }
            None => {
                out.push('&');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

fn charref(s: &str) -> Option<(usize, String)> {
    let b = s.as_bytes();
    if b.first() == Some(&b'#') {
        let (hex, start) = if matches!(b.get(1), Some(b'x' | b'X')) { (true, 2) } else { (false, 1) };
        let mut end = start;
        while end < b.len() && (if hex { b[end].is_ascii_hexdigit() } else { b[end].is_ascii_digit() }) {
            end += 1;
        }
        if end == start {
            return None;
        }
        let digits = &s[start..end];
        let len = if b.get(end) == Some(&b';') { end + 1 } else { end };
        // big numbers: Python ints never overflow; anything past 0x10FFFF is U+FFFD
        let trimmed = digits.trim_start_matches('0');
        let num: u64 = if trimmed.is_empty() {
            0
        } else if trimmed.len() > 12 {
            u64::MAX
        } else {
            u64::from_str_radix(trimmed, if hex { 16 } else { 10 }).unwrap()
        };
        if num <= u32::MAX as u64 {
            if let Ok(i) = py_tables::INVALID_CHARREFS.binary_search_by_key(&(num as u32), |&(k, _)| k) {
                return Some((len, py_tables::INVALID_CHARREFS[i].1.to_string()));
            }
        }
        if (0xD800..=0xDFFF).contains(&num) || num > 0x10FFFF {
            return Some((len, "\u{FFFD}".to_string()));
        }
        if py_tables::INVALID_CODEPOINTS.binary_search(&(num as u32)).is_ok() {
            return Some((len, String::new()));
        }
        return Some((len, char::from_u32(num as u32).unwrap().to_string()));
    }
    // named: [^\t\n\f <&#;]{1,32};?
    let mut end = 0;
    let mut n = 0;
    for (i, c) in s.char_indices() {
        if n == 32 || matches!(c, '\t' | '\n' | '\x0c' | ' ' | '<' | '&' | '#' | ';') {
            end = i;
            break;
        }
        n += 1;
        end = i + c.len_utf8();
    }
    if n == 0 {
        return None;
    }
    let len = if s[end..].starts_with(';') { end + 1 } else { end };
    let name = &s[..len];
    if let Some(v) = html5(name) {
        return Some((len, v.to_string()));
    }
    // longest prefix that is an entity: for x in range(len(s)-1, 1, -1)
    let idx: Vec<usize> = name.char_indices().map(|(i, _)| i).collect();
    for x in (2..idx.len()).rev() {
        let prefix = &name[..idx[x]];
        if let Some(v) = html5(prefix) {
            return Some((len, format!("{v}{}", &name[idx[x]..])));
        }
    }
    Some((len, format!("&{name}")))
}

fn html5(name: &str) -> Option<&'static str> {
    py_tables::HTML5
        .binary_search_by(|&(k, _)| k.cmp(name))
        .ok()
        .map(|i| py_tables::HTML5[i].1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unescape() {
        assert_eq!(html_unescape("&amp;"), "&");
        assert_eq!(html_unescape("&ampx;"), "&x;");
        assert_eq!(html_unescape("&#x41;"), "A");
        assert_eq!(html_unescape("&#128;"), "\u{20ac}");
        assert_eq!(html_unescape("&#0;"), "\u{fffd}");
        assert_eq!(html_unescape("&zzzz;"), "&zzzz;");
    }

    #[test]
    fn nfkc_is_unicode_14() {
        // code points assigned after Unicode 14.0 stay as they are (Python 3.11)
        for (src, want) in [
            ("\u{1E030}", "\u{1E030}"),
            ("\u{1CCF0}", "\u{1CCF0}"),
            ("\u{1E030}\u{301}", "\u{1E030}\u{301}"),
            ("e\u{301}\u{1E030}", "\u{e9}\u{1E030}"),
            ("ｶﾞ", "ガ"),
            ("\u{1100}\u{1161}", "\u{AC00}"),
        ] {
            assert_eq!(nfkc(src), want, "{src:?}");
        }
        assert_ne!(src_nfkc_rust("\u{1CCF0}"), "\u{1CCF0}", "the Rust tables are newer: the split is needed");
    }

    fn src_nfkc_rust(s: &str) -> String {
        s.nfkc().collect()
    }

    #[test]
    fn ints() {
        assert_eq!(py_int_str(" 12 "), Ok(12));
        assert_eq!(py_int_str("１２"), Ok(12));
        assert_eq!(py_int_str("1_0"), Ok(10));
        assert!(py_int_str("1__0").is_err());
        assert!(py_int_str("").is_err());
        assert_eq!(py_int_str("-3"), Ok(-3));
    }
}
