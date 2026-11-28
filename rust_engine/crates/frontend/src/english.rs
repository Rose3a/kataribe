//! wrapper/english_reading.py: English words to katakana (CMUdict + rules).

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use crate::pyre;
use crate::wrapper_tables as t;

struct Tables {
    loanwords: HashMap<&'static str, &'static str>,
    capital_words: HashSet<&'static str>,
    letters: HashMap<char, &'static str>,
    letter_phones: HashMap<char, &'static str>,
    rows: HashMap<&'static str, [&'static str; 5]>,
    alone: HashMap<&'static str, &'static str>,
    palatal: HashMap<&'static str, &'static str>,
    small_y: HashMap<char, &'static str>,
    after_w: HashMap<char, &'static str>,
    vowels: HashSet<&'static str>,
    short: HashSet<&'static str>,
    geminate: HashSet<&'static str>,
    doubled: HashMap<&'static str, regex::Regex>,
    romaji: HashMap<&'static str, &'static str>,
    romaji_loose: HashMap<&'static str, &'static str>,
    loose_alone: HashMap<char, &'static str>,
    le_end: regex::Regex,
    silent_e: regex::Regex,
    silent_es: regex::Regex,
    long_ao: regex::Regex,
    long_bar: regex::Regex,
    stress: regex::Regex,
    word: regex::Regex,
    word_spaces: regex::Regex,
}

fn char_map(items: &[(&'static str, &'static str)]) -> HashMap<char, &'static str> {
    items.iter().map(|&(k, v)| (k.chars().next().unwrap(), v)).collect()
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| Tables {
        loanwords: t::LOANWORDS.iter().copied().collect(),
        capital_words: t::CAPITAL_WORDS.iter().copied().collect(),
        letters: char_map(t::LETTERS),
        letter_phones: char_map(t::LETTER_PHONES),
        rows: t::ROWS.iter().copied().collect(),
        alone: t::ALONE.iter().copied().collect(),
        palatal: t::PALATAL.iter().copied().collect(),
        small_y: char_map(t::SMALL_Y),
        after_w: char_map(t::AFTER_W),
        vowels: t::VOWELS.iter().copied().collect(),
        short: t::SHORT.iter().copied().collect(),
        geminate: t::GEMINATE.iter().copied().collect(),
        doubled: t::DOUBLED.iter().map(|&(k, v)| (k, regex::Regex::new(v).unwrap())).collect(),
        romaji: t::ROMAJI.iter().copied().collect(),
        romaji_loose: t::ROMAJI.iter().chain(t::ROMAJI_LOOSE.iter()).copied().collect(),
        loose_alone: char_map(t::LOOSE_ALONE),
        le_end: regex::Regex::new(r"[^aeiou]le$").unwrap(),
        silent_e: regex::Regex::new(r"[^aeiouy]e$").unwrap(),
        silent_es: regex::Regex::new(r"[^aeiousxz]es$|[^aeioutd]ed$").unwrap(),
        long_ao: regex::Regex::new(r"aw|au|al|ough|oa").unwrap(),
        long_bar: regex::Regex::new(r"ー+").unwrap(),
        stress: regex::Regex::new(r"[0-2]").unwrap(),
        word: regex::Regex::new(r"[A-Za-z]+(?:[-'’][A-Za-z]+)*").unwrap(),
        word_spaces: regex::Regex::new(r"[ \t　]*([A-Za-z]+(?:[-'’][A-Za-z]+)*)[ \t　]*").unwrap(),
    })
}

fn is_vowel(p: &str) -> bool {
    tables().vowels.contains(p)
}

/// re.finditer(r"[aeiou]+(?:y(?![aeiou]))?|y(?![aeiou])", word)
fn spelling_matches(word: &str) -> Vec<String> {
    let b = word.as_bytes();
    let is_v = |c: u8| b"aeiou".contains(&c);
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if is_v(b[i]) {
            let mut j = i;
            while j < b.len() && is_v(b[j]) {
                j += 1;
            }
            // optional y not followed by a vowel
            if j < b.len() && b[j] == b'y' && !(j + 1 < b.len() && is_v(b[j + 1])) {
                j += 1;
            }
            out.push(word[i..j].to_string());
            i = j;
        } else if b[i] == b'y' && !(i + 1 < b.len() && is_v(b[i + 1])) {
            out.push("y".to_string());
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

fn spelling_groups(word: &str) -> Vec<String> {
    let t = tables();
    let mut groups = spelling_matches(word);
    if groups.len() > 1 {
        if t.le_end.is_match(word) {
            *groups.last_mut().unwrap() = String::new();
        } else if t.silent_e.is_match(word) || t.silent_es.is_match(word) {
            groups.pop();
        }
    }
    groups
}

fn group_vowel(group: &str) -> Option<char> {
    if group.is_empty() {
        return None;
    }
    if group == "ai" || group == "ay" {
        return Some('e');
    }
    let last = group.chars().last().unwrap();
    Some(match last {
        'u' => 'a',
        'y' => 'i',
        c => c,
    })
}

type Phone = (String, u32);

/// (vowel or None, tail) per vowel index
fn resolve_vowels(word: &str, phones: &[Phone]) -> HashMap<usize, (Option<char>, &'static str)> {
    let t = tables();
    let groups = spelling_groups(word);
    let indexes: Vec<usize> = phones.iter().enumerate().filter(|(_, p)| is_vowel(&p.0)).map(|(i, _)| i).collect();
    let count = indexes.len();
    let mut result = HashMap::new();
    let n = phones.len();
    for (order, &i) in indexes.iter().enumerate() {
        let (base, stress) = (&phones[i].0, phones[i].1);
        let group: String = if !groups.is_empty() {
            if count == groups.len() {
                groups[order].clone()
            } else {
                let g = groups.len() as f64;
                let idx = pyre::round_half_even(order as f64 * (g - 1.0) / ((count as i64 - 1).max(1) as f64)) as usize;
                groups[(groups.len() - 1).min(idx)].clone()
            }
        } else {
            "a".to_string()
        };
        let after = phones.get(i + 1).map(|p| p.0.as_str());
        let after2 = phones.get(i + 2).map(|p| p.0.as_str());
        let before = if i > 0 { Some(phones[i - 1].0.as_str()) } else { None };
        let fin = i == n - 1;
        let open_next = after.is_some_and(is_vowel) || (after == Some("R") && !after2.is_some_and(is_vowel));
        let value: (Option<char>, &'static str) = match base.as_str() {
            "AA" => {
                let v = if group.contains('o') || before == Some("W") { 'o' } else { 'a' };
                (Some(v), "")
            }
            "AE" => (Some('a'), ""),
            "AH" => {
                if stress != 0 {
                    (Some('a'), "")
                } else {
                    let mut vowel = group_vowel(&group);
                    if vowel == Some('a') && group == "u" && before == Some("F") && after == Some("L") {
                        vowel = Some('u');
                    } else if word.ends_with("dom") && i + 2 == n {
                        vowel = Some('a');
                    }
                    if vowel == Some('e') && after == Some("N") && i + 2 == n && !matches!(before, Some("D") | Some("T")) {
                        vowel = None;
                    }
                    (vowel, "")
                }
            }
            "AO" => {
                let long = matches!(after, Some("L") | Some("R"))
                    || after.is_none()
                    || before == Some("W")
                    || t.long_ao.is_match(word);
                (Some('o'), if long { "ー" } else { "" })
            }
            "AW" => (Some('a'), if after == Some("ER") { "" } else { "ウ" }),
            "AY" => (Some('a'), "イ"),
            "EH" => (Some('e'), ""),
            "ER" => (Some('a'), "ー"),
            "EY" => {
                let tail = if after == Some("N") && after2 == Some("JH") {
                    ""
                } else if fin
                    || after.is_some_and(is_vowel)
                    || (matches!(after, Some("Z") | Some("D")) && i + 2 == n)
                    || (after == Some("N") && !after2.is_some_and(is_vowel))
                {
                    "イ"
                } else {
                    "ー"
                };
                (Some('e'), tail)
            }
            "IH" => (Some(if stress == 0 && group == "e" { 'e' } else { 'i' }), ""),
            "IY" => (Some('i'), if open_next || (stress == 0 && !fin) { "" } else { "ー" }),
            "OW" => {
                let short = stress != 1 && (!fin || !word.ends_with("ow"));
                (Some('o'), if short { "" } else { "ー" })
            }
            "OY" => (Some('o'), "イ"),
            "UH" => (Some('u'), ""),
            _ => (Some('u'), if open_next || (stress != 1 && !fin) { "" } else { "ー" }),
        };
        result.insert(i, value);
    }
    result
}

fn row(consonant: &str, vowel: char) -> &'static str {
    let r = tables().rows[consonant];
    r["aiueo".find(vowel).unwrap()]
}

fn syllable(consonant: &str, vowel: char, base: &str) -> &'static str {
    if base == "AE" && (consonant == "K" || consonant == "G") {
        return if consonant == "K" { "キャ" } else { "ギャ" };
    }
    row(consonant, vowel)
}

pub fn phones_to_kana(word: &str, pronunciation: &str) -> String {
    let t = tables();
    let mut phones: Vec<Phone> = Vec::new();
    for p in pronunciation.split_ascii_whitespace() {
        let base = p.trim_end_matches(['0', '1', '2']).to_string();
        let last = p.chars().last().unwrap();
        let stress = if last.is_ascii_digit() { last.to_digit(10).unwrap() } else { 0 };
        if phones.last().is_some_and(|l| l.0 == "ER") && is_vowel(&base) {
            phones.pop();
            phones.push(("AH".to_string(), 1));
            phones.push(("R".to_string(), 0));
        }
        phones.push((base, stress));
    }
    let vowels = resolve_vowels(word, &phones);
    let names: Vec<&str> = phones.iter().map(|p| p.0.as_str()).collect();
    let n = phones.len();
    let mut out = String::new();
    let vowel_at = |j: usize| j < n && is_vowel(names[j]) && vowels[&j].0.is_some();
    let mut i = 0;
    while i < n {
        let name = names[i];
        if is_vowel(name) {
            let (vowel, tail) = vowels[&i];
            if let Some(vowel) = vowel {
                let previous = if i > 0 { Some(names[i - 1]) } else { None };
                if name == "ER" && matches!(previous, Some("AY" | "EY" | "OY" | "IY")) {
                    out.push_str("ヤー");
                } else if name == "ER" && matches!(previous, Some("AW" | "OW" | "UW")) {
                    out.push_str("ワー");
                } else {
                    out.push_str(row("", vowel));
                    out.push_str(tail);
                }
            }
            i += 1;
            continue;
        }
        let nxt = names.get(i + 1).copied();
        if name == "NG" {
            out.push('ン');
            if vowel_at(i + 1) {
                let (v, tail) = vowels[&(i + 1)];
                out.push_str(row("G", v.unwrap()));
                out.push_str(tail);
                i += 2;
                continue;
            }
            if !matches!(nxt, Some("K" | "G")) {
                out.push('グ');
            }
            i += 1;
            continue;
        }
        if nxt == Some("Y") && vowel_at(i + 2) && t.palatal.contains_key(name) && t.small_y.contains_key(&vowels[&(i + 2)].0.unwrap()) {
            let (v, tail) = vowels[&(i + 2)];
            out.push_str(t.palatal[name]);
            out.push_str(t.small_y[&v.unwrap()]);
            out.push_str(tail);
            i += 3;
            continue;
        }
        if nxt == Some("W") && vowel_at(i + 2) && (matches!(name, "K" | "G" | "S" | "TH") || (name == "T" && i == 0)) {
            let (v, tail) = vowels[&(i + 2)];
            out.push_str(if name == "T" { "トゥ" } else { t.alone[name] });
            out.push_str(t.after_w[&v.unwrap()]);
            out.push_str(tail);
            i += 3;
            continue;
        }
        let previous = if i > 0 { Some(names[i - 1]) } else { None };
        if i + 1 < n
            && previous.is_some_and(|p| t.short.contains(p))
            && phones[i - 1].1 == 1
            && vowels[&(i - 1)].1.is_empty()
            && t.doubled.get(name).is_some_and(|re| re.is_match(word))
        {
            out.push('ッ');
        }
        if vowel_at(i + 1) {
            let (v, tail) = vowels[&(i + 1)];
            out.push_str(syllable(name, v.unwrap(), names[i + 1]));
            out.push_str(tail);
            i += 2;
            continue;
        }
        let previous_vowel = previous.is_some_and(is_vowel) && vowels[&(i - 1)].0.is_some();
        if name == "R" && previous_vowel {
            if previous == Some("AA") {
                out.push('ー');
            } else if !matches!(previous, Some("AO" | "ER" | "OW")) {
                out.push('ア');
            }
            i += 1;
            continue;
        }
        let rest = &names[i + 1..];
        if t.geminate.contains(name)
            && previous.is_some_and(|p| t.short.contains(p))
            && previous_vowel
            && vowels[&(i - 1)].1.is_empty()
            && (rest.is_empty() || rest == ["S"] || rest == ["Z"] || (rest == ["T"] && word.ends_with("ed")))
        {
            out.push('ッ');
        }
        if name == "T" && nxt == Some("S") && !vowel_at(i + 2) {
            out.push('ツ');
            i += 2;
            continue;
        }
        if name == "D" && nxt == Some("Z") && !vowel_at(i + 2) {
            out.push('ズ');
            i += 2;
            continue;
        }
        if matches!(name, "M" | "N") && matches!(nxt, Some("P" | "B" | "M")) {
            out.push('ン');
        } else {
            out.push_str(t.alone[name]);
        }
        i += 1;
    }
    t.long_bar.replace_all(&out, "ー").into_owned()
}

/// romaji_to_kana: None if a spelling is not romaji (loose=false)
pub fn romaji_to_kana(word: &str, loose: bool) -> Option<String> {
    let t = tables();
    let word: Vec<char> = word.to_lowercase().chars().collect();
    let table = if loose { &t.romaji_loose } else { &t.romaji };
    let mut out = String::new();
    let mut i = 0;
    while i < word.len() {
        let mut found = false;
        for size in [3usize, 2, 1] {
            let end = (i + size).min(word.len());
            let piece: String = word[i..end].iter().collect();
            if let Some(k) = table.get(piece.as_str()) {
                out.push_str(k);
                i += end - i;
                found = true;
                break;
            }
        }
        if found {
            continue;
        }
        let c = word[i];
        let nxt = word.get(i + 1).copied();
        // Python: nxt is "" at the end, and `"" in "abc"` is True
        let nxt_in = |set: &str| nxt.is_none_or(|x| set.contains(x));
        if c == 'n' && !nxt_in("aiueoy") {
            out.push('ン');
            if nxt == Some('\'') {
                i += 1;
            }
        } else if Some(c) == nxt && !"aiueon".contains(c) {
            out.push('ッ');
        } else if c == 'm' && nxt_in("bpm") && !loose {
            out.push('ン');
        } else if loose && t.loose_alone.contains_key(&c) {
            if c == 'c' && nxt == Some('k') {
                out.push('ッ');
            } else {
                out.push_str(t.loose_alone[&c]);
            }
        } else if loose {
        } else {
            return None;
        }
        i += 1;
    }
    if out.is_empty() { None } else { Some(out) }
}

pub fn spell(word: &str) -> String {
    let t = tables();
    word.to_lowercase().chars().filter_map(|c| t.letters.get(&c).copied()).collect()
}

fn split_compound(word: &str, words: &HashMap<String, String>) -> Option<Vec<String>> {
    let chars: Vec<char> = word.chars().collect();
    let n = chars.len();
    let mut best: HashMap<usize, Vec<String>> = HashMap::new();
    best.insert(0, vec![]);
    for end in 3..=n {
        for start in 0..end - 2 {
            let part: String = chars[start..end].iter().collect();
            if let Some(b) = best.get(&start) {
                if words.contains_key(&part) && b.len() < 3 {
                    let mut candidate = b.clone();
                    candidate.push(part);
                    if best.get(&end).is_none_or(|e| candidate.len() < e.len()) {
                        best.insert(end, candidate);
                    }
                }
            }
        }
    }
    best.remove(&n)
}

fn is_upper(word: &str) -> bool {
    // str.isupper() on [A-Za-z'-]: at least one cased letter and no lowercase letters
    word.chars().any(|c| c.is_ascii_alphabetic()) && !word.chars().any(|c| c.is_ascii_lowercase())
}

pub struct English {
    path: PathBuf,
    words: OnceLock<HashMap<String, String>>,
    cache: Mutex<HashMap<String, String>>,
}

impl English {
    pub fn new(path: PathBuf) -> Self {
        English { path, words: OnceLock::new(), cache: Mutex::new(HashMap::new()) }
    }

    /// CMUdict (word -> phones), read on first use
    fn dictionary(&self) -> &HashMap<String, String> {
        self.words.get_or_init(|| {
            let mut words = HashMap::new();
            match std::fs::File::open(&self.path) {
                Ok(f) => {
                    let reader = BufReader::new(flate2::read::GzDecoder::new(f));
                    for line in reader.lines() {
                        let Ok(line) = line else { break };
                        let (w, phones) = line.split_once(' ').unwrap_or((line.as_str(), ""));
                        words.insert(w.to_string(), phones.to_string());
                    }
                }
                Err(e) => eprintln!("[irodori] english reading dictionary unavailable: {e}"),
            }
            words
        })
    }

    fn cmu(&self, lower: &str) -> Option<String> {
        let t = tables();
        let phones = self.dictionary().get(lower)?;
        let plain = t.stress.replace_all(phones, "");
        let plain: Vec<&str> = plain.split_ascii_whitespace().collect();
        if lower.chars().count() > 1 {
            let joined = lower
                .chars()
                .map(|c| t.letter_phones.get(&c).copied().unwrap_or("?"))
                .collect::<Vec<_>>()
                .join(" ");
            let letters: Vec<&str> = joined.split_ascii_whitespace().collect();
            if plain == letters {
                return Some(spell(lower));
            }
        }
        Some(phones_to_kana(lower, phones))
    }

    /// word_to_kana (lru_cache'd in Python; a pure function)
    pub fn word_to_kana(&self, word: &str) -> String {
        if let Some(v) = self.cache.lock().unwrap().get(word) {
            return v.clone();
        }
        let v = self.word_to_kana_uncached(word);
        let mut cache = self.cache.lock().unwrap();
        if cache.len() > 65536 {
            cache.clear();
        }
        cache.insert(word.to_string(), v.clone());
        v
    }

    fn word_to_kana_uncached(&self, word: &str) -> String {
        let t = tables();
        let word = word.replace('’', "'");
        if word.contains('-') {
            return word.split('-').filter(|p| !p.is_empty()).map(|p| self.word_to_kana(p)).collect();
        }
        let lower = word.to_lowercase();
        let words = self.dictionary();
        let len = word.chars().count();
        if let Some(v) = t.loanwords.get(lower.as_str()) {
            if !(is_upper(&word) && len <= 2 && !t.capital_words.contains(word.as_str())) {
                return v.to_string();
            }
        }
        if len == 1 {
            return if lower == "i" {
                "アイ".to_string()
            } else if word == "a" {
                "ア".to_string()
            } else {
                t.letters[&lower.chars().next().unwrap()].to_string()
            };
        }
        if is_upper(&word) && !word.contains('\'') {
            if len <= 2 && !t.capital_words.contains(word.as_str()) {
                return spell(&word);
            }
            if !t.loanwords.contains_key(lower.as_str())
                && (!words.contains_key(&lower) || !word.chars().any(|c| "AEIOUY".contains(c)))
            {
                return spell(&word);
            }
        }
        if let Some(kana) = self.cmu(&lower) {
            if !kana.is_empty() {
                return kana;
            }
        }
        let parts = find_parts(&word);
        if parts.len() > 1 {
            return parts
                .iter()
                .map(|p| p.trim_start_matches('\''))
                .filter(|p| !p.is_empty())
                .map(|p| self.word_to_kana(p))
                .collect();
        }
        if lower.contains('\'') {
            return lower.split('\'').filter(|p| !p.is_empty()).map(|p| self.word_to_kana(p)).collect();
        }
        if let Some(kana) = romaji_to_kana(&lower, false) {
            return kana;
        }
        if let Some(parts) = split_compound(&lower, words).filter(|p| !p.is_empty()) {
            return parts.iter().map(|p| self.word_to_kana(p)).collect();
        }
        if lower.chars().any(|c| "aeiou".contains(c)) && lower.chars().count() >= 5 {
            return romaji_to_kana(&lower, true).unwrap_or_default();
        }
        spell(&word)
    }

    /// convert_english
    pub fn convert(&self, text: &str, hiragana: bool, join: bool) -> String {
        let t = tables();
        let (re, group) = if join { (&t.word_spaces, 1) } else { (&t.word, 0) };
        pyre::sub_plain(re, text, |caps| {
            let kana = self.word_to_kana(caps.get(group).unwrap().as_str());
            if hiragana { to_hiragana(&kana) } else { kana }
        })
    }
}

/// re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|'[a-z]+", word)
fn find_parts(word: &str) -> Vec<String> {
    let b = word.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        // alternative 1: [A-Z]+(?![a-z]) with backtracking over the run of capitals
        if b[i].is_ascii_uppercase() {
            let mut j = i;
            while j < b.len() && b[j].is_ascii_uppercase() {
                j += 1;
            }
            let mut k = j;
            let mut matched = None;
            while k > i {
                if !(k < b.len() && b[k].is_ascii_lowercase()) {
                    matched = Some(k);
                    break;
                }
                k -= 1;
            }
            if let Some(k) = matched {
                out.push(word[i..k].to_string());
                i = k;
                continue;
            }
        }
        // alternative 2: [A-Z]?[a-z]+
        {
            let mut j = i;
            if j < b.len() && b[j].is_ascii_uppercase() {
                j += 1;
            }
            let start_lower = j;
            while j < b.len() && b[j].is_ascii_lowercase() {
                j += 1;
            }
            if j > start_lower {
                out.push(word[i..j].to_string());
                i = j;
                continue;
            }
            // [A-Z]? may also match empty: retry without the capital
            if start_lower > i {
                let mut j = i;
                while j < b.len() && b[j].is_ascii_lowercase() {
                    j += 1;
                }
                if j > i {
                    out.push(word[i..j].to_string());
                    i = j;
                    continue;
                }
            }
        }
        // alternative 3: '[a-z]+
        if b[i] == b'\'' {
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_lowercase() {
                j += 1;
            }
            if j > i + 1 {
                out.push(word[i..j].to_string());
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out
}

static KATAKANA_SHIFT: (u32, u32) = (0x30A1, 0x30F6);

/// to_hiragana: katakana to hiragana (long vowel mark kept); half-width kana are NFKC'd first.
pub fn to_hiragana(text: &str) -> String {
    let is_half = |c: char| ('ｦ'..='ﾟ').contains(&c);
    let text = if text.chars().any(is_half) {
        let mut out = String::with_capacity(text.len());
        let mut run = String::new();
        for c in text.chars() {
            if is_half(c) {
                run.push(c);
            } else {
                if !run.is_empty() {
                    out.push_str(&pyre::nfkc(&run));
                    run.clear();
                }
                out.push(c);
            }
        }
        if !run.is_empty() {
            out.push_str(&pyre::nfkc(&run));
        }
        out
    } else {
        text.to_string()
    };
    text.chars()
        .map(|c| {
            let cp = c as u32;
            if (KATAKANA_SHIFT.0..=KATAKANA_SHIFT.1).contains(&cp) { char::from_u32(cp - 0x60).unwrap() } else { c }
        })
        .collect()
}
