//! The Irodori-TTS v5 side of the front end: what voicevox_engine / tts_cli / irodori_tts_v5 do to a line for a v5
//! model. Inline tags ([description] / <scope>...</scope>) stay as written (text_cleanup and the reading
//! dictionary leave them alone, irodori_tts_v5.text_normalization protects them), the transcript is tokenized
//! with the model's own tokenizer.json (which holds its control tokens), and only the words of the v5 split
//! dictionary (v5_token_splits.tsv, token_split._encode_listed) are cut into pieces.
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, anyhow};
use tokenizers::Tokenizer;

use crate::{SPLIT_MARK, pyre};

/// text_normalization.ANNOTATION_TAG_PATTERN (also text_cleanup._V5_ANNOTATION_TAG)
pub fn tag_pattern() -> &'static regex::Regex {
    static P: OnceLock<regex::Regex> = OnceLock::new();
    P.get_or_init(|| regex::Regex::new(r"\[[^\[\]]*\]|<[^<>]*>").unwrap())
}

/// text_normalization.tag_dropout_text: the text without its tags, only when tags were removed and spoken text
/// remains.
pub fn tag_dropout_text(text: &str) -> Option<String> {
    let stripped = tag_pattern().replace_all(text, "").into_owned();
    (stripped != text && !pyre::strip(&stripped).is_empty()).then_some(stripped)
}

struct Patterns {
    drop: regex::Regex,
    hyphen: regex::Regex,
    dash: regex::Regex,
    rule: regex::Regex,
    wave: regex::Regex,
    dots: regex::Regex,
}

fn patterns() -> &'static Patterns {
    static P: OnceLock<Patterns> = OnceLock::new();
    P.get_or_init(|| Patterns {
        drop: pyre::plain("[▼♀♂《》≪≫①②③④⑤⑥]"),
        hyphen: pyre::plain(r"[\x{2d7}\x{2010}-\x{2012}\x{2043}\x{2212}]"),
        dash: pyre::plain(r"[\x{2015}\x{2e3a}\x{2e3b}]"),
        rule: pyre::plain(r"[\x{23af}\x{23e4}\x{2500}\x{2501}]"),
        wave: pyre::plain(r"[\x{ff5e}\x{301C}]"),
        dots: pyre::plain("…{3,}"),
    })
}

/// irodori_tts_v5.text_normalization.normalize_text(text, preserve_tags=...)
pub fn normalize_text(text: &str, preserve_tags: bool) -> String {
    let mut tags: Vec<String> = Vec::new();
    let mut marker = '\u{e000}';
    let mut text = text.to_string();
    if preserve_tags {
        while text.contains(marker) {
            marker = char::from_u32(marker as u32 + 1).unwrap();
        }
        text = tag_pattern().replace_all(&text, |caps: &regex::Captures| {
            tags.push(caps[0].to_string());
            format!("{marker}{}{marker}", tags.len() - 1)
        }).into_owned();
    }
    for (old, new) in [("\t", " "), (r"\[n\]", ""), ("[n]", ""), ("　", " "), ("？", "?"), ("！", "!"), ("♥", "♡"),
                       ("●", "○"), ("◯", "○"), ("〇", "○")] {
        if text.contains(old) {
            text = text.replace(old, new);
        }
    }
    let p = patterns();
    text = p.drop.replace_all(&text, "").into_owned();
    text = p.hyphen.replace_all(&text, "-").into_owned();
    text = p.dash.replace_all(&text, "—").into_owned();
    text = p.rule.replace_all(&text, "").into_owned();
    text = p.wave.replace_all(&text, "ー").into_owned();
    text = p.dots.replace_all(&text, "……").into_owned();
    text = crate::normalize::strip_outer_brackets(&text);
    text = pyre::nfkc(&text);
    text = text.replace("...", "…").replace("..", "…");
    for (i, tag) in tags.iter().enumerate() {
        text = text.replace(&format!("{marker}{i}{marker}"), tag);
    }
    text
}

/// The v5 split dictionary: word -> pieces.
pub type Splits = Vec<(String, Vec<String>)>;

/// token_split.load_v5_splits: the dictionary in a file; empty when there is no file.
pub fn load_splits(path: &Path) -> anyhow::Result<Splits> {
    if !path.exists() {
        return Ok(Splits::new());
    }
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    parse_splits(&text, &path.display().to_string())
}

/// token_split.parse_v5_splits: lines "word<TAB>piece|piece|...", # comments. A line whose pieces do not make up
/// the word and a dictionary without a word are errors.
pub fn parse_splits(text: &str, name: &str) -> anyhow::Result<Splits> {
    let mut out = Splits::new();
    for (number, line) in text.lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let word = cols[0].trim().to_string();
        let pieces: Vec<String> = cols.get(1).map(|c| c.trim().split('|').filter(|p| !p.is_empty()).map(str::to_string).collect())
            .unwrap_or_default();
        if pieces.len() < 2 || pieces.concat() != word {
            anyhow::bail!("{name} の {} 行目: 片をつなげると「{word}」になる 2 つ以上の片を | で区切って書いてください", number + 1);
        }
        out.push((word, pieces));
    }
    if out.is_empty() {
        anyhow::bail!("{name} に語が 1 つもありません");
    }
    Ok(out)
}

/// The tokenizer of a v5 model folder (tokenizer.json + tokenizer_meta.json) with the v5 split dictionary.
pub struct V5Tokenizer {
    tok: Tokenizer,
    /// Unigram scores by id (0 for the control tokens), for the token view
    scores: Vec<f64>,
    bos: Option<i64>,
    /// token id of a dictionary word -> (piece id, characters)
    pieces: HashMap<u32, Vec<(u32, usize)>>,
    /// any dictionary word (longest first), to see whether a text mentions one (token_split._mentions_v5_split)
    mention: Option<regex::Regex>,
}

impl V5Tokenizer {
    pub fn load(dir: &Path, splits: &Splits) -> anyhow::Result<Self> {
        let path = dir.join("tokenizer.json");
        let mut tok = Tokenizer::from_file(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        tok.with_padding(None);
        tok.with_truncation(None).map_err(|e| anyhow!("{e}"))?;
        let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer_meta.json"))
            .with_context(|| format!("{} に tokenizer_meta.json がありません", dir.display()))?)?;
        let bos = if meta["add_bos"].as_bool().unwrap_or(true) { meta["bos_token_id"].as_i64() } else { None };
        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        let scores: Vec<f64> = json["model"]["vocab"].as_array()
            .map(|v| v.iter().map(|x| x[1].as_f64().unwrap_or(0.0)).collect()).unwrap_or_default();
        let mut pieces = HashMap::new();
        for (word, parts) in splits {
            let Some(word_id) = tok.token_to_id(word) else { continue };
            let mut out = Vec::new();
            for part in parts {
                if let Some(id) = tok.token_to_id(part) {
                    out.push((id, part.chars().count()));
                    continue;
                }
                let enc = tok.encode_char_offsets(part.as_str(), false).map_err(|e| anyhow!("{e}"))?;
                out.extend(enc.get_ids().iter().zip(enc.get_offsets()).filter(|(_, (a, b))| a != b).map(|(&i, &(a, b))| (i, b - a)));
            }
            if out.iter().map(|x| x.1).sum::<usize>() == word.chars().count() {
                pieces.insert(word_id, out);
            }
        }
        let mention = if splits.is_empty() {
            None
        } else {
            // a leading ▁ stands for the space before the word ("▁HashMap" in the middle of an English line)
            let mut words: Vec<&str> = splits.iter().map(|(w, _)| w.strip_prefix('\u{2581}').unwrap_or(w)).collect();
            words.sort_by_key(|w| std::cmp::Reverse(w.chars().count()));
            Some(regex::Regex::new(&words.iter().map(|w| regex::escape(w)).collect::<Vec<_>>().join("|"))?)
        };
        Ok(V5Tokenizer { tok, scores, bos, pieces, mention })
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.tok.id_to_token(id)
    }

    /// token_split._encode_listed: cut only the dictionary words' tokens into pieces, never inside a tag.
    fn encode_listed(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        Ok(self.listed_spans(text)?.into_iter().map(|s| s.0).collect())
    }

    /// (id, start, end) in characters of the plain encoding (no split)
    fn plain_spans(&self, text: &str) -> anyhow::Result<Vec<(u32, usize, usize)>> {
        let enc = self.tok.encode_char_offsets(text, false).map_err(|e| anyhow!("{e}"))?;
        Ok(enc.get_ids().iter().zip(enc.get_offsets()).map(|(&i, &(a, b))| (i, a, b)).collect())
    }

    /// (id, start, end) in characters with the dictionary words cut into their pieces (token_split._encode_listed)
    fn listed_spans(&self, text: &str) -> anyhow::Result<Vec<(u32, usize, usize)>> {
        let in_tag: Option<Vec<bool>> = if (text.contains('[') || text.contains('<')) && tag_pattern().is_match(text) {
            let chars: Vec<(usize, char)> = text.char_indices().collect();
            let mut mask = vec![false; chars.len() + 1];
            for m in tag_pattern().find_iter(text) {
                let a = chars.partition_point(|&(b, _)| b < m.start());
                let b = chars.partition_point(|&(b, _)| b < m.end());
                mask[a..b].fill(true);
            }
            Some(mask)
        } else {
            None
        };
        let mut out = Vec::new();
        for (id, start, end) in self.plain_spans(text)? {
            let tagged = in_tag.as_ref().map(|m| m[start..end].iter().any(|&x| x)).unwrap_or(false);
            match self.pieces.get(&id) {
                Some(parts) if parts.iter().map(|x| x.1).sum::<usize>() == end - start && !tagged => {
                    let mut at = start;
                    for &(pid, n) in parts {
                        out.push((pid, at, at + n));
                        at += n;
                    }
                }
                _ => out.push((id, start, end)),
            }
        }
        Ok(out)
    }

    /// token_split.describe_tokens for a v5 model (/irodori/tokenize): per text the plain tokens ("original",
    /// the dictionary words marked low) and, when the dictionary applies, the tokens with those words cut.
    /// `|` and `[ZW]` in the texts are the split / zero-width-space notation.
    pub fn describe(&self, texts: &[String], threshold: Option<f64>, listed: bool) -> serde_json::Value {
        use serde_json::json;
        let listed = listed && !self.pieces.is_empty();
        let tag_mask = |s: &str| -> Option<Vec<bool>> {
            if !(s.contains('[') || s.contains('<')) || !tag_pattern().is_match(s) {
                return None;
            }
            let chars: Vec<(usize, char)> = s.char_indices().collect();
            let mut mask = vec![false; chars.len() + 1];
            for m in tag_pattern().find_iter(s) {
                let a = chars.partition_point(|&(b, _)| b < m.start());
                let b = chars.partition_point(|&(b, _)| b < m.end());
                mask[a..b].fill(true);
            }
            Some(mask)
        };
        // (token json, span) per piece; {"split": true} between the U+2063 parts
        let pieces = |text: &str, cut: bool| -> Vec<(serde_json::Value, Option<(usize, usize)>)> {
            let mut out = Vec::new();
            let mut cursor = 0;
            for (index, part) in text.split(SPLIT_MARK).enumerate() {
                if index > 0 {
                    out.push((json!({"split": true}), None));
                }
                if part.is_empty() {
                    continue;
                }
                let chars: Vec<char> = part.chars().collect();
                let in_tag = tag_mask(part);
                let spans = if cut { self.listed_spans(part) } else { self.plain_spans(part) }.unwrap_or_default();
                for (id, start, end) in spans {
                    if start == end {
                        continue;
                    }
                    let piece: String = chars[start..end].iter().collect();
                    let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    let tagged = in_tag.as_ref().map(|m| m[start..end].iter().any(|&x| x)).unwrap_or(false);
                    let low = listed && !tagged && self.pieces.contains_key(&id);
                    out.push((json!({"text": piece, "id": id, "score": (score * 100.0).round() / 100.0, "low": low,
                                     "tag": tagged}), Some((cursor + start, cursor + end))));
                }
                cursor += chars.len();
            }
            out
        };
        let mut results = Vec::new();
        for t in texts {
            let decoded = t.replace('|', &SPLIT_MARK.to_string()).replace("[ZW]", "\u{200b}");
            let text = pyre::strip(&normalize_text(&decoded, true)).to_string();
            let original = pieces(&text, false);
            let tokens = if listed {
                let exact: std::collections::HashSet<(usize, usize)> = original.iter().filter_map(|p| p.1).collect();
                let ranges: Vec<(usize, usize, String)> = original.iter()
                    .filter_map(|(v, s)| s.map(|(a, b)| (a, b, v["text"].as_str().unwrap_or("").to_string()))).collect();
                pieces(&text, true).into_iter().map(|(mut v, span)| {
                    if let Some((s, e)) = span.filter(|sp| !exact.contains(sp)) {
                        v["changed"] = json!(true);
                        if let Some((_, _, from)) = ranges.iter().find(|(a, b, _)| *a <= s && e <= *b) {
                            v["from"] = json!(from);
                        }
                    }
                    v
                }).collect::<Vec<_>>()
            } else {
                original.iter().map(|p| p.0.clone()).collect()
            };
            let original: Vec<serde_json::Value> = original.into_iter().map(|p| p.0).collect();
            results.push(json!({"text": text, "original": original, "tokens": tokens}));
        }
        json!({"available": true, "source": "model", "threshold": threshold, "applies": listed, "listed": listed,
               "bunsetsu": false, "results": results})
    }

    /// The ids of a transcript (BOS first), as the patched PretrainedTextTokenizer.encode makes them:
    /// with `listed`, the split dictionary applies to a text that mentions one of its words; U+2063 marks
    /// split the text into parts encoded on their own.
    pub fn encode(&self, text: &str, listed: bool) -> anyhow::Result<Vec<i64>> {
        let use_listed = listed && self.mention.as_ref().map(|m| m.is_match(text)).unwrap_or(false);
        let mut ids: Vec<i64> = self.bos.into_iter().collect();
        if !use_listed && !text.contains(SPLIT_MARK) {
            let enc = self.tok.encode(text, false).map_err(|e| anyhow!("{e}"))?;
            ids.extend(enc.get_ids().iter().map(|&i| i as i64));
            return Ok(ids);
        }
        for part in text.split(SPLIT_MARK).filter(|p| !p.is_empty()) {
            if use_listed {
                ids.extend(self.encode_listed(part)?.into_iter().map(|i| i as i64));
            } else {
                let enc = self.tok.encode(part, false).map_err(|e| anyhow!("{e}"))?;
                ids.extend(enc.get_ids().iter().map(|&i| i as i64));
            }
        }
        Ok(ids)
    }

    /// A caption row (tokenizer.encode_text_conditions): "Voice: " / "Style: " + caption; None when the caption
    /// is empty (its mask row is all False, so the model never sees it).
    pub fn caption(&self, kind: &str, caption: &str, listed: bool) -> anyhow::Result<Option<Vec<i64>>> {
        if pyre::strip(caption).is_empty() {
            return Ok(None);
        }
        self.encode(&format!("{kind}: {caption}"), listed).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const DICTIONARY: &str = "# 語\t分け方\n源泉徴収票\t源泉|徴収|票\n\u{2581}HashMap\t\u{2581}Hash|Map\n";

    /// A tokenizer set up like the real one (Unigram behind a Metaspace that adds nothing), with a few words.
    fn tokenizer(splits: &Splits) -> V5Tokenizer {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!("kataribe-v5-tok-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&dir).unwrap();
        let vocab: Vec<(&str, f64)> = ["<unk>", "<s>", "源泉徴収票", "源泉", "徴収", "票", "が届く", "[", "]", "This", "\u{2581}is",
                                       "\u{2581}HashMap", "HashMap", "\u{2581}Hash", "Map", "\u{2581}here", "."]
            .iter().map(|&w| (w, -1.0 - w.chars().count() as f64 / 100.0)).collect();
        let json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
            "pre_tokenizer": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "never", "split": false},
            "post_processor": null, "decoder": null,
            "model": {"type": "Unigram", "unk_id": 0, "vocab": vocab, "byte_fallback": false},
        });
        std::fs::write(dir.join("tokenizer.json"), json.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer_meta.json"), r#"{"bos_token_id": 1, "add_bos": true}"#).unwrap();
        let tok = V5Tokenizer::load(&dir, splits).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        tok
    }

    fn tokens(tok: &V5Tokenizer, text: &str, listed: bool) -> Vec<String> {
        tok.encode(text, listed).unwrap().iter().skip(1).map(|&i| tok.id_to_token(i as u32).unwrap()).collect()
    }

    #[test]
    fn dictionary_words_are_cut_only_when_asked_and_never_inside_a_tag() {
        let tok = tokenizer(&parse_splits(DICTIONARY, "test").unwrap());
        assert_eq!(tokens(&tok, "源泉徴収票が届く", true), ["源泉", "徴収", "票", "が届く"]);
        assert_eq!(tokens(&tok, "源泉徴収票が届く", false), ["源泉徴収票", "が届く"]);
        assert_eq!(tokens(&tok, "[源泉徴収票]源泉徴収票", true), ["[", "源泉徴収票", "]", "源泉", "徴収", "票"]);
        assert_eq!(tokens(&tokenizer(&Splits::new()), "源泉徴収票が届く", true), ["源泉徴収票", "が届く"]);
    }

    #[test]
    fn a_word_listed_with_the_space_before_it_is_found_in_the_text() {
        // the text holds a space, not the ▁ of the token
        let tok = tokenizer(&parse_splits("\u{2581}HashMap\t\u{2581}Hash|Map\n", "test").unwrap());
        assert_eq!(tokens(&tok, "This is HashMap here.", true), ["This", "\u{2581}is", "\u{2581}Hash", "Map", "\u{2581}here", "."]);
        assert_eq!(tokens(&tok, "HashMap is here.", true), ["HashMap", "\u{2581}is", "\u{2581}here", "."]);
    }

    #[test]
    fn a_dictionary_with_a_bad_line_or_no_word_is_refused() {
        assert_eq!(parse_splits(DICTIONARY, "test").unwrap().len(), 2);
        assert_eq!(parse_splits(&DICTIONARY.replace('\n', "\r\n"), "test").unwrap(), parse_splits(DICTIONARY, "test").unwrap());
        for (bad, why) in [("源泉徴収票\t源泉|票\n", "1 行目"), ("源泉徴収票\t源泉徴収票\n", "1 行目"), ("# 語\n源泉徴収票\n", "2 行目"),
                           ("<html>404</html>\n", "1 行目"), ("", "語が 1 つもありません"), ("# だけ\n\n", "語が 1 つもありません")] {
            let error = parse_splits(bad, "test").unwrap_err().to_string();
            assert!(error.contains(why), "{bad:?}: {error}");
        }
        assert_eq!(load_splits(Path::new("no-such-dictionary.tsv")).unwrap(), Splits::new());
    }
}
