//! wrapper/text_cleanup.py (clean_pasted_text): tidy pasted text before the reading dictionary.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::acting_tags::replace_acting_tags;
use crate::normalize::normalize_width;
use crate::pyre::{self, group};
use crate::wrapper_tables as t;

type Rule = (fancy_regex::Regex, Box<dyn Fn(&fancy_regex::Captures) -> String + Send + Sync>);

struct Patterns {
    invisible: regex::Regex,
    stray_zwj: fancy_regex::Regex,
    ruby_bar: regex::Regex,
    ruby_kanji: regex::Regex,
    compat_first: HashMap<char, &'static str>,
    roman: regex::Regex,
    circled: HashMap<char, &'static str>,
    other_breaks: regex::Regex,
    html_break: regex::Regex,
    html_break_full: regex::Regex,
    html_entity: regex::Regex,
    line_breaks: regex::Regex,
    line_head: fancy_regex::Regex,
    decoration: regex::Regex,
    arrows: regex::Regex,
    rules: Vec<Rule>,
    commas: regex::Regex,
    head_commas: regex::Regex,
}

const PAUSE_BEFORE: &str = "。、，,．.！!？?…‥:：";
const DIGIT_READINGS: [&str; 10] = ["ゼロ", "イチ", "ニー", "サン", "ヨン", "ゴー", "ロク", "ナナ", "ハチ", "キュー"];

fn roman_value(c: char) -> usize {
    let cp = c as u32;
    if (0x2160..0x2160 + 12).contains(&cp) { (cp - 0x2160 + 1) as usize } else { (cp - 0x2170 + 1) as usize }
}

fn digits(number: &str) -> String {
    number.chars().map(|d| DIGIT_READINGS[d.to_digit(10).unwrap() as usize]).collect()
}

/// int(s) of an ASCII digit string, formatted back (no leading zeros)
fn int_str(s: &str) -> String {
    let t = s.trim_start_matches('0');
    if t.is_empty() { "0".to_string() } else { t.to_string() }
}

/// _man: split into 万・億・兆 (n // unit % 10000 on the decimal digits, so any length works like Python)
fn man(number: &str) -> String {
    let d: String = number.chars().filter(|&c| c != ',').collect();
    let d = int_str(&d);
    let n = d.len();
    // digits [n-k-4, n-k) = n // 10**k % 10000
    let chunk = |k: usize| -> String {
        if n <= k {
            return "0".to_string();
        }
        let end = n - k;
        let start = end.saturating_sub(4);
        int_str(&d[start..end])
    };
    let mut out = String::new();
    for (k, name) in [(12, "兆"), (8, "億"), (4, "万")] {
        let c = chunk(k);
        if c != "0" {
            out.push_str(&c);
            out.push_str(name);
        }
    }
    let last = chunk(0);
    if last != "0" {
        out.push_str(&last);
    }
    out
}

fn ordinal(caps: &fancy_regex::Captures) -> String {
    let n: usize = int_str(group(caps, 1).unwrap()).parse().unwrap();
    if (1..=t::ORDINALS.len()).contains(&n) { t::ORDINALS[n - 1].to_string() } else { format!("{n}番目") }
}

fn rule(pattern: &str, f: impl Fn(&fancy_regex::Captures) -> String + Send + Sync + 'static) -> Rule {
    (pyre::fancy(pattern), Box::new(f))
}

fn lit(s: &'static str) -> impl Fn(&fancy_regex::Captures) -> String + Send + Sync + 'static {
    move |_| s.to_string()
}

fn g<'a>(caps: &'a fancy_regex::Captures, i: usize) -> &'a str {
    group(caps, i).unwrap_or("")
}

fn patterns() -> &'static Patterns {
    static P: OnceLock<Patterns> = OnceLock::new();
    P.get_or_init(|| {
        let pict = t::PICTOGRAPH;
        let bullets: String = t::BULLETS.chars().map(|c| if c == '*' { "\\*".to_string() } else { c.to_string() }).collect();
        let num = r"[0-9][0-9,]*(?:\.[0-9]+)?";
        let counters = t::COUNTERS;
        let mut rules: Vec<Rule> = Vec::new();
        // currency
        for (sym, unit) in [("[¥￥]", "円"), (r"\$", "ドル"), ("€", "ユーロ"), ("£", "ポンド")] {
            rules.push(rule(&format!(r"{sym}\s?({num})(万|億|兆)?"), move |c| format!("{}{}{unit}", g(c, 1), g(c, 2))));
        }
        // time
        rules.push(rule(r"(?<![0-9:])([01]?[0-9]|2[0-4]):([0-5][0-9])(?![0-9:])", |c| {
            let h = int_str(g(c, 1));
            if g(c, 2) == "00" { format!("{h}時") } else { format!("{h}時{}分", int_str(g(c, 2))) }
        }));
        // date
        rules.push(rule(r"(?<![0-9])((?:19|20)[0-9]{2})[/\-.]([01]?[0-9])[/\-.]([0-3]?[0-9])(?![0-9])", |c| {
            format!("{}年{}月{}日", g(c, 1), int_str(g(c, 2)), int_str(g(c, 3)))
        }));
        // postal code
        rules.push(rule(r"〒\s?([0-9]{3})-?([0-9]{4})", |c| format!("郵便番号、{}の{}、", digits(g(c, 1)), digits(g(c, 2)))));
        rules.push(rule("〒", lit("郵便番号")));
        // number / version
        rules.push(rule(r"(?<![A-Za-z])(?:No|NO|no)\.\s?(?=[0-9])", lit("ナンバー")));
        rules.push(rule(r"(?<![A-Za-z])(?:ver|Ver|VER)\.\s?([0-9]{3,})(?![0-9.])", |c| format!("バージョン{}", digits(g(c, 1)))));
        rules.push(rule(r"(?<![A-Za-z])(?:ver|Ver|VER)\.\s?(?=[0-9])", lit("バージョン")));
        // AM / PM
        rules.push(rule(r"(?<![A-Za-z])(?:AM|am|A\.M\.|a\.m\.)\s?(?=[0-9]{1,2}時)", lit("午前")));
        rules.push(rule(r"(?<![A-Za-z])(?:PM|pm|P\.M\.|p\.m\.)\s?(?=[0-9]{1,2}時)", lit("午後")));
        rules.push(rule(r"([0-9]{1,2}時(?:[0-9]{1,2}分)?)\s?(?:AM|am|A\.M\.|a\.m\.)(?![A-Za-z])", |c| format!("午前{}", g(c, 1))));
        rules.push(rule(r"([0-9]{1,2}時(?:[0-9]{1,2}分)?)\s?(?:PM|pm|P\.M\.|p\.m\.)(?![A-Za-z])", |c| format!("午後{}", g(c, 1))));
        // ordinals
        rules.push(rule(r"(?<![0-9A-Za-z])([0-9]{1,3})(?:st|nd|rd|th|ST|ND|RD|TH)(?![A-Za-z])", ordinal));
        // titles, pages, volumes
        rules.push(rule(r"(?<![A-Za-z])Dr\.\s?(?=[A-Za-z])", lit("ドクター ")));
        rules.push(rule(r"(?<![A-Za-z])Mr\.\s?(?=[A-Za-z])", lit("ミスター ")));
        rules.push(rule(r"(?<![A-Za-z])Mrs\.\s?(?=[A-Za-z])", lit("ミセス ")));
        rules.push(rule(r"(?<![A-Za-z])Ms\.\s?(?=[A-Za-z])", lit("ミズ ")));
        rules.push(rule(r"(?<![A-Za-z])pp?\.\s?([0-9]+)(?:\s?[-〜~]\s?([0-9]+))?", |c| match group(c, 2) {
            Some(to) => format!("{}ページから{to}ページ", g(c, 1)),
            None => format!("{}ページ", g(c, 1)),
        }));
        rules.push(rule(r"(?<![A-Za-z])(?:vol|Vol|VOL)\.\s?(?=[0-9])", lit("ボリューム")));
        rules.push(rule(r"(?<![A-Za-z])(?:ch|Ch|CH)\.\s?(?=[0-9])", lit("チャプター")));
        // ranges and negative numbers
        rules.push(rule(r"(?<=[0-9][時分秒人個件円日月年歳点名回本枚])\s?[-−]\s?(?=[0-9])", lit("から")));
        rules.push(rule(
            r"(?<![0-9\-])([0-9]{1,4})\s?[-−]\s?([0-9]{1,4})(?=\s?(?:[分秒時人個件円日月年歳点名回本枚%]|時間|ページ))",
            |c| format!("{}から{}", g(c, 1), g(c, 2)),
        ));
        rules.push(rule(r"(?<![0-9A-Za-z.])[-−](?=[0-9.]+\s?(?:°C|°F|度))", lit("マイナス")));
        rules.push(rule(r"(?<![0-9A-Za-z.\-−])−(?=[0-9])", lit("マイナス")));
        rules.push(rule(r"(?:^|(?<=[\s(（「『【\[=:：、。,はがもをにで]))-(?=[0-9])", lit("マイナス")));
        // operators
        rules.push(rule(r"(?<=[A-Za-z]{2})\s?[×✕]\s?(?=[A-Za-z]{2})", lit(" ")));
        rules.push(rule(r"(?<![○◯〇])\s?[×✕]\s?", lit("かける")));
        rules.push(rule(r"\s?÷\s?", lit("わる")));
        rules.push(rule(r"±\s?", lit("プラスマイナス")));
        rules.push(rule(r"\s?≒\s?(?=[0-9])", lit("約")));
        rules.push(rule(r"\s?[≒≈]\s?", lit("ニアリーイコール")));
        rules.push(rule(r"\s?≠\s?", lit("ノットイコール")));
        rules.push(rule(r"\s?[≧≥]\s?", lit("ダイナリイコール")));
        rules.push(rule(r"\s?[≦≤]\s?", lit("ショウナリイコール")));
        rules.push(rule(r"(?<=[0-9万億兆円人個件時分秒歳日月年点名])[〜～~](?![0-9〜～~])", lit("から")));
        // laughing w
        rules.push(rule(r"(?<=[^\x00-\x7f])[wW]+(?![A-Za-z0-9])", lit("")));
        // URL heads
        rules.push(rule(r"https?://(?:www\.)?", lit("")));
        // quantities of 5+ digits
        rules.push(rule(
            &format!(
                r"(?<![0-9A-Za-z.,\-])([1-9][0-9]{{4,15}}|[1-9][0-9]{{0,2}}(?:,[0-9]{{3}})+)(?![0-9]|[.,\-][0-9])(?=\s?(?:{counters})|(?<=[0-9],[0-9]{{3}}))"
            ),
            |c| {
                let n = g(c, 1);
                if n.chars().filter(|&ch| ch != ',').count() >= 5 { man(n) } else { g(c, 0).to_string() }
            },
        ));
        Patterns {
            invisible: pyre::plain(
                r"[\x{ad}\x{34f}\x{61c}\x{180e}\x{200b}\x{200c}\x{200e}\x{200f}\x{202a}-\x{202e}\x{2060}-\x{2062}\x{2064}\x{2066}-\x{2069}\x{feff}]",
            ),
            stray_zwj: pyre::fancy(&format!(
                "(?<![{pict}\u{fe0f}\u{1F3FB}-\u{1F3FF}])\u{200d}|\u{200d}(?![{pict}])"
            )),
            ruby_bar: pyre::plain(r"[|｜]([^|｜《》\n]{1,30})《([^《》\n]{1,40})》"),
            ruby_kanji: pyre::plain(r"[一-龯々〆ヶ]+《([^《》\n]{1,40})》"),
            compat_first: t::COMPAT_FIRST.iter().map(|&(k, v)| (k.chars().next().unwrap(), v)).collect(),
            roman: pyre::plain("(第)?([\u{2160}-\u{216b}\u{2170}-\u{217b}])([章巻部期世代編条話幕回号]|番目)?"),
            circled: t::CIRCLED.iter().map(|&(k, v)| (k.chars().next().unwrap(), v)).collect(),
            other_breaks: pyre::plain("[\u{b}\u{c}\u{85}\u{2028}\u{2029}]"),
            html_break: pyre::plain(r"<\s*(?:[bB][rR]|/?[pP])\s*/?\s*>"),
            html_break_full: pyre::plain(r"^<\s*(?:[bB][rR]|/?[pP])\s*/?\s*>$"),
            html_entity: pyre::plain(r"&(?:[A-Za-z]{2,8}|#[0-9]{1,6}|#x[0-9A-Fa-f]{1,5});"),
            line_breaks: pyre::plain("[ \t\u{3000}]*(?:\r\n|[\r\n])[\\s\u{3000}]*"),
            line_head: pyre::fancy(&format!("(^|\n)[ \t\u{3000}]*(?:[{bullets}](?![×✕])[ \t\u{3000}]*)+")),
            decoration: pyre::plain("※[0-9]*|[■□◆◇★✓✔✅▶►▷▸•∙‧▪]"),
            arrows: pyre::plain("[→⇒➡➔]"),
            rules,
            commas: pyre::plain("、[ 、]*"),
            head_commas: pyre::plain("(^|[。!?])、+"),
        }
    })
}

fn line_breaks_to_pauses(text: &str, extra_no_pause: Option<char>) -> String {
    let p = patterns();
    pyre::sub_plain(&p.line_breaks, text, |caps| {
        let start = caps.get(0).unwrap().start();
        match pyre::char_before(text, start) {
            None => String::new(),
            Some(c) if PAUSE_BEFORE.contains(c) || Some(c) == extra_no_pause => String::new(),
            Some(_) => "、".to_string(),
        }
    })
}

fn compat(text: &str) -> String {
    let p = patterns();
    let text: String = text
        .chars()
        .map(|c| match p.compat_first.get(&c) {
            Some(v) => v.to_string(),
            None => c.to_string(),
        })
        .collect();
    let text = pyre::sub_plain(&p.roman, &text, |caps| {
        let prefix = caps.get(1).map_or("", |m| m.as_str());
        let numeral = caps.get(2).unwrap().as_str().chars().next().unwrap();
        let counter = caps.get(3).map_or("", |m| m.as_str());
        let n = roman_value(numeral);
        if !prefix.is_empty() || !counter.is_empty() {
            format!("{prefix}{n}{counter}")
        } else {
            t::ROMAN_ENGLISH[n - 1].to_string()
        }
    });
    let text: String = text
        .chars()
        .map(|c| match p.circled.get(&c) {
            Some(v) => v.to_string(),
            None => match c {
                '…' => "\u{e000}".to_string(),
                '‥' => "\u{e001}".to_string(),
                c => c.to_string(),
            },
        })
        .collect();
    pyre::nfkc(&text)
        .chars()
        .map(|c| match c {
            '\u{e000}' => '…',
            '\u{e001}' => '‥',
            c => c,
        })
        .collect()
}

/// text_cleanup.clean_pasted_text
pub fn clean_pasted_text(text: &str, acting_tags: bool) -> String {
    clean_pasted_text_tags(text, acting_tags, false)
}

/// clean_pasted_text(text, acting_tags, preserve_tags): with `preserve_tags` (Irodori-TTS v5) the inline tags
/// [...] / <...> are kept verbatim (hidden behind private-use markers meanwhile) instead of becoming emoji.
pub fn clean_pasted_text_tags(text: &str, acting_tags: bool, preserve_tags: bool) -> String {
    let p = patterns();
    let text = p.invisible.replace_all(text, "");
    let mut text = pyre::sub_fancy(&p.stray_zwj, &text, |_| String::new());
    text = p.ruby_bar.replace_all(&text, "${2}").into_owned();
    text = p.ruby_kanji.replace_all(&text, "${1}").into_owned();
    let mut tags: Vec<String> = Vec::new();
    let mut markers: Option<(char, char)> = None;
    if preserve_tags && (text.contains('[') || text.contains('<')) {
        let mut code = 0xE200u32;
        while text.contains(char::from_u32(code).unwrap()) || text.contains(char::from_u32(code + 1).unwrap()) {
            code += 2;
        }
        let (mo, mc) = (char::from_u32(code).unwrap(), char::from_u32(code + 1).unwrap());
        markers = Some((mo, mc));
        text = pyre::sub_plain(crate::v5::tag_pattern(), &text, |caps| {
            let token = caps.get(0).unwrap().as_str();
            if p.html_break_full.is_match(token) {
                return token.to_string();
            }
            tags.push(token.to_string());
            format!("{mo}{}{mc}", tags.len() - 1)
        });
    } else if acting_tags {
        text = replace_acting_tags(&text);
    }
    text = normalize_width(&compat(&text));
    text = p.other_breaks.replace_all(&text, "\n").into_owned();
    text = p.html_break.replace_all(&text, "\n").into_owned();
    if text.contains('&') {
        text = pyre::sub_plain(&p.html_entity, &text, |caps| pyre::html_unescape(caps.get(0).unwrap().as_str()))
            .replace('\u{a0}', " ");
    }
    text = text.replace("\r\n", "\n").replace('\r', "\n");
    text = p.decoration.replace_all(&text, "").into_owned();
    text = pyre::sub_fancy(&p.line_head, &text, |caps| g(caps, 1).to_string());
    for (re, f) in &p.rules {
        text = pyre::sub_fancy(re, &text, |caps| f(caps));
    }
    text = p.arrows.replace_all(&text, "、").into_owned();
    text = line_breaks_to_pauses(pyre::strip(&text), markers.map(|m| m.1));
    text = p.commas.replace_all(&text, "、").into_owned();
    text = p.head_commas.replace_all(&text, "${1}").into_owned();
    let mut text = pyre::strip_chars(&text, " 、").to_string();
    if let Some((mo, mc)) = markers {
        for (i, token) in tags.iter().enumerate() {
            text = text.replace(&format!("{mo}{i}{mc}"), token);
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke() {
        for (src, want) in [
            ("料金は¥1,000です。", "料金は1,000円です。"),
            ("12:30に集合", "12時30分に集合"),
            ("[laughing] そうなの", "🤭そうなの"),
            ("一行目\n二行目", "一行目、二行目"),
        ] {
            assert_eq!(clean_pasted_text(src, true), want, "{src}");
        }
    }
}
