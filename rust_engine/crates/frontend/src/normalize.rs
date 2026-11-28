//! irodori_tts/text_normalization.py (normalize_text) and reading_dictionary.normalize_width.

use std::sync::OnceLock;

use crate::pyre;

/// reading_dictionary.normalize_width: full-width ASCII (U+FF01..U+FF5E) to ASCII, U+3000 to space.
pub fn normalize_width(text: &str) -> String {
    text.chars()
        .map(|c| match c as u32 {
            0xFF01..=0xFF5E => char::from_u32(c as u32 - 0xFEE0).unwrap(),
            0x3000 => ' ',
            _ => c,
        })
        .collect()
}

pub fn strip_outer_brackets(text: &str) -> String {
    let pairs = [('「', '」'), ('『', '』'), ('（', '）'), ('【', '】'), ('(', ')')];
    let mut chars: Vec<char> = text.chars().collect();
    loop {
        if chars.len() < 2 {
            break;
        }
        let start = chars[0];
        let end = *chars.last().unwrap();
        if pairs.iter().any(|&(a, b)| a == start && b == end) {
            let mut depth: i64 = 0;
            let mut enclosing = true;
            let n = chars.len();
            for (i, &c) in chars.iter().enumerate() {
                if c == start {
                    depth += 1;
                } else if c == end {
                    depth -= 1;
                }
                if depth == 0 && i < n - 1 {
                    enclosing = false;
                    break;
                }
            }
            if enclosing && depth == 0 {
                chars = chars[1..n - 1].to_vec();
                continue;
            }
        }
        break;
    }
    chars.into_iter().collect()
}

struct Patterns {
    drop: regex::Regex,
    dashes: regex::Regex,
    wave: regex::Regex,
    dots: regex::Regex,
}

fn patterns() -> &'static Patterns {
    static P: OnceLock<Patterns> = OnceLock::new();
    P.get_or_init(|| Patterns {
        drop: pyre::plain("[;▼♀♂《》≪≫①②③④⑤⑥]"),
        dashes: pyre::plain(r"[\x{2d7}\x{2010}-\x{2015}\x{2043}\x{2212}\x{23af}\x{23e4}\x{2500}\x{2501}\x{2e3a}\x{2e3b}]"),
        wave: pyre::plain(r"[\x{ff5e}\x{301C}]"),
        dots: pyre::plain("…{3,}"),
    })
}

/// text_normalization.normalize_text
pub fn normalize_text(text: &str) -> String {
    let mut text = text.to_string();
    for (old, new) in [
        ("\t", ""),
        ("[n]", ""),
        (r"\[n\]", ""),
        ("　", ""),
        ("？", "?"),
        ("！", "!"),
        ("♥", "♡"),
        ("●", "○"),
        ("◯", "○"),
        ("〇", "○"),
    ] {
        if text.contains(old) {
            text = text.replace(old, new);
        }
    }
    let p = patterns();
    text = p.drop.replace_all(&text, "").into_owned();
    text = p.dashes.replace_all(&text, "").into_owned();
    text = p.wave.replace_all(&text, "ー").into_owned();
    text = p.dots.replace_all(&text, "……").into_owned();
    text = strip_outer_brackets(&text);
    text = pyre::nfkc(&text);
    text = text.replace("...", "…");
    text.replace("..", "…")
}
