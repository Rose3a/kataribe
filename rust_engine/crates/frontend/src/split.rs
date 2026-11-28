//! wrapper/token_split.py (vocabulary split, U+2063 marks, describe_tokens) and the text tokenizer
//! as irodori_tts.tokenizer.PretrainedTextTokenizer + install_split_encoding use it.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use anyhow::{Context, anyhow};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::bunsetsu::{Bunsetsu, SPLIT_MARK};
use crate::pyre;
use crate::wrapper_tables as t;

const LOWERED_SCORE: f64 = -1e9;
/// inference_runtime.DURATION_EDGE_PUNCT
const DURATION_EDGE_PUNCT: &str = "。．.！!？?…、,〜~‥";
/// length_check.FINAL_PUNCT
const FINAL_PUNCT: &str = "。．.！!？?…‥、,〜~」』）)";

fn hiragana_only(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| ('ぁ'..='ゖ').contains(&c) || matches!(c, 'ゝ' | 'ゞ' | 'ー'))
}

fn is_keep(s: &str) -> bool {
    t::KEEP_TOKENS.binary_search(&s).is_ok()
}

fn is_forced(s: &str) -> bool {
    t::FORCE_SPLITS.iter().any(|(w, _)| *w == s)
}

/// _avoids: a token the low-score copy does not use
fn avoids(piece: &str, score: f64, threshold: f64) -> bool {
    let text = piece.replace('▁', "");
    score <= threshold
        && text.chars().count() >= t::MIN_SPLIT_CHARS
        && !is_keep(&text)
        && !is_forced(&text)
        && !hiragana_only(&text)
}

/// _splits: split by the vocabulary split (avoided or forced)
fn splits(piece: &str, score: f64, threshold: f64) -> bool {
    is_forced(&piece.replace('▁', "")) || avoids(piece, score, threshold)
}

/// length_check.is_punct_token
pub fn is_punct_token(token: Option<&str>) -> bool {
    let t = token.unwrap_or("").replace('▁', "");
    !t.is_empty() && t.chars().all(|c| FINAL_PUNCT.contains(c))
}

struct Low {
    tok: Tokenizer,
    /// token id -> ((piece id, length in chars), ...)
    forced: HashMap<u32, Vec<(u32, usize)>>,
}

/// (id, start, end) with character offsets
type Span = (u32, usize, usize);

pub struct TextTokenizer {
    base: Tokenizer,
    json: Value,
    scores: Vec<f64>,
    lows: Mutex<HashMap<u64, Arc<Low>>>,
    punct_ids: HashSet<u32>,
    pub bos: u32,
    pub pad: u32,
}

fn encode_spans(tok: &Tokenizer, text: &str) -> anyhow::Result<Vec<Span>> {
    let enc = tok.encode_char_offsets(text, false).map_err(|e| anyhow!("{e}"))?;
    Ok(enc.get_ids().iter().zip(enc.get_offsets()).map(|(&id, &(a, b))| (id, a, b)).collect())
}

impl TextTokenizer {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let json: Value = serde_json::from_str(&text)?;
        let mut base = Tokenizer::from_str(&text).map_err(|e| anyhow!("{e}"))?;
        base.with_padding(None);
        base.with_truncation(None).map_err(|e| anyhow!("{e}"))?;
        let model = &json["model"];
        let scores: Vec<f64> = if model["type"] == "Unigram" {
            model["vocab"].as_array().map(|v| v.iter().map(|x| x[1].as_f64().unwrap_or(0.0)).collect()).unwrap_or_default()
        } else {
            vec![]
        };
        let punct_ids = base
            .get_vocab(true)
            .into_iter()
            .filter(|(tok, _)| {
                let s = tok.replace('▁', "");
                !s.is_empty() && s.chars().all(|c| DURATION_EDGE_PUNCT.contains(c))
            })
            .map(|(_, id)| id)
            .collect();
        let bos = base.token_to_id("<s>").ok_or_else(|| anyhow!("tokenizer has no <s>"))?;
        let pad = base.token_to_id("<pad>").ok_or_else(|| anyhow!("tokenizer has no <pad>"))?;
        Ok(TextTokenizer { base, json, scores, lows: Mutex::new(HashMap::new()), punct_ids, bos, pad })
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.base.id_to_token(id)
    }

    fn score(&self, id: u32) -> f64 {
        self.scores.get(id as usize).copied().unwrap_or(0.0)
    }

    /// low_score_tokenizer (cached per threshold); None if the model is not Unigram
    fn low(&self, threshold: f64) -> anyhow::Result<Option<Arc<Low>>> {
        if self.json["model"]["type"] != "Unigram" || self.scores.is_empty() {
            return Ok(None);
        }
        let key = threshold.to_bits();
        if let Some(l) = self.lows.lock().unwrap().get(&key) {
            return Ok(Some(l.clone()));
        }
        let mut data = self.json.clone();
        for item in data["model"]["vocab"].as_array_mut().unwrap() {
            let piece = item[0].as_str().unwrap_or("").to_string();
            let score = item[1].as_f64().unwrap_or(0.0);
            if avoids(&piece, score, threshold) {
                item[1] = json!(LOWERED_SCORE);
            }
        }
        let mut tok = Tokenizer::from_str(&serde_json::to_string(&data)?).map_err(|e| anyhow!("{e}"))?;
        tok.with_padding(None);
        tok.with_truncation(None).map_err(|e| anyhow!("{e}"))?;
        let mut forced = HashMap::new();
        for (word, pieces) in t::FORCE_SPLITS {
            let Some(word_id) = tok.token_to_id(word) else { continue };
            let mut parts: Vec<(u32, usize)> = Vec::new();
            for piece in pieces.iter() {
                if let Some(pid) = tok.token_to_id(piece) {
                    parts.push((pid, piece.chars().count()));
                    continue;
                }
                for (id, a, b) in encode_spans(&tok, piece)? {
                    if a != b {
                        parts.push((id, b - a));
                    }
                }
            }
            if parts.iter().map(|p| p.1).sum::<usize>() == word.chars().count() {
                forced.insert(word_id, parts);
            }
        }
        let low = Arc::new(Low { tok, forced });
        self.lows.lock().unwrap().insert(key, low.clone());
        Ok(Some(low))
    }

    /// _encode_low
    fn encode_low(low: &Low, text: &str) -> anyhow::Result<Vec<Span>> {
        let mut out = Vec::new();
        for (id, mut start, end) in encode_spans(&low.tok, text)? {
            match low.forced.get(&id) {
                Some(pieces) if pieces.iter().map(|p| p.1).sum::<usize>() == end - start => {
                    for &(pid, len) in pieces {
                        out.push((pid, start, start + len));
                        start += len;
                    }
                }
                _ => out.push((id, start, end)),
            }
        }
        Ok(out)
    }

    /// ids of one line (no BOS): install_split_encoding's encode / the plain HF encode
    fn body_ids(&self, text: &str, threshold: Option<f64>, bunsetsu: Option<&Bunsetsu>) -> anyhow::Result<Vec<u32>> {
        let low = match threshold {
            Some(th) => self.low(th)?,
            None => None,
        };
        let plain = !text.contains(SPLIT_MARK) && bunsetsu.is_none() && low.is_none();
        if plain {
            return Ok(encode_spans(&self.base, text)?.into_iter().map(|s| s.0).collect());
        }
        let marked;
        let text = match bunsetsu {
            Some(b) => {
                marked = b.mark(text);
                marked.as_str()
            }
            None => text,
        };
        let mut ids = Vec::new();
        for part in text.split(SPLIT_MARK) {
            if part.is_empty() {
                continue;
            }
            match &low {
                Some(low) => ids.extend(Self::encode_low(low, part)?.into_iter().map(|s| s.0)),
                None => ids.extend(encode_spans(&self.base, part)?.into_iter().map(|s| s.0)),
            }
        }
        Ok(ids)
    }

    /// batch_encode([text], max_length) with BOS, right padding; plus the duration edge mask.
    pub fn encode_padded(
        &self,
        text: &str,
        max_length: usize,
        threshold: Option<f64>,
        bunsetsu: Option<&Bunsetsu>,
    ) -> anyhow::Result<(Vec<i64>, Vec<u8>, Vec<u8>, usize)> {
        let body = self.body_ids(text, threshold, bunsetsu)?;
        Ok(self.pad_row(&body, max_length))
    }

    /// BOS + body[:max_length-1], right-padded with <pad>; mask; duration edge mask; valid length
    fn pad_row(&self, body: &[u32], max_length: usize) -> (Vec<i64>, Vec<u8>, Vec<u8>, usize) {
        let mut ids: Vec<i64> = vec![self.pad as i64; max_length];
        let mut mask = vec![0u8; max_length];
        let n = (1 + body.len()).min(max_length);
        ids[0] = self.bos as i64;
        for (i, &id) in body.iter().take(n.saturating_sub(1)).enumerate() {
            ids[i + 1] = id as i64;
        }
        mask[..n].fill(1);
        let mut edge = vec![0u8; max_length];
        if n > 0 {
            edge[0] = 1;
            let mut j = n - 1;
            while j > 0 && self.punct_ids.contains(&(ids[j] as u32)) {
                edge[j] = 1;
                j -= 1;
            }
        }
        (ids, mask, edge, n)
    }

    /// The caption tokenizer path: plain batch_encode (a separate tokenizer without the split
    /// encoding, so U+2063 is encoded as a character, not a split point).
    pub fn encode_plain_padded(&self, text: &str, max_length: usize) -> anyhow::Result<(Vec<i64>, Vec<u8>)> {
        let body: Vec<u32> = encode_spans(&self.base, text)?.into_iter().map(|s| s.0).collect();
        let (ids, mask, _, _) = self.pad_row(&body, max_length);
        Ok((ids, mask))
    }

    /// describe_tokens (the /irodori/tokenize payload) with the model's tokenizer.
    pub fn describe(&self, texts: &[String], threshold: Option<f64>, bunsetsu: Option<&Bunsetsu>, normalize: impl Fn(&str) -> String) -> anyhow::Result<Value> {
        let low = match threshold {
            Some(th) => self.low(th)?,
            None => None,
        };
        let by_bunsetsu = bunsetsu.filter(|b| b.available());
        let pieces = |text: &str, use_low: bool, bun: Option<&Bunsetsu>| -> anyhow::Result<Vec<Value>> {
            let chars_of = |s: &str| s.chars().collect::<Vec<char>>();
            let mut tokens = Vec::new();
            for (index, part) in text.split(SPLIT_MARK).enumerate() {
                if index > 0 {
                    tokens.push(json!({"split": true}));
                }
                let marked;
                let subparts: Vec<&str> = match bun {
                    Some(b) => {
                        marked = b.mark(part);
                        marked.split(SPLIT_MARK).collect()
                    }
                    None => vec![part],
                };
                for sub in subparts {
                    if sub.is_empty() {
                        continue;
                    }
                    let spans = match (&low, use_low) {
                        (Some(low), true) => Self::encode_low(low, sub)?,
                        _ => encode_spans(&self.base, sub)?,
                    };
                    let chars = chars_of(sub);
                    for (id, start, end) in spans {
                        if start == end {
                            continue;
                        }
                        let piece: String = chars[start..end].iter().collect();
                        let score = self.score(id);
                        let is_low = low.is_some() && splits(&piece, score, threshold.unwrap());
                        tokens.push(json!({"text": piece, "id": id, "score": pyre::round2(score), "low": is_low}));
                    }
                }
            }
            Ok(tokens)
        };
        let mut results = Vec::new();
        for text in texts {
            let decoded = text.replace('|', &SPLIT_MARK.to_string()).replace("[ZW]", "\u{200b}");
            let text = pyre::strip(&normalize(&decoded)).to_string();
            let original = pieces(&text, false, None)?;
            let split = low.is_some() || by_bunsetsu.is_some();
            let tokens = if split { pieces(&text, low.is_some(), by_bunsetsu)? } else { original.clone() };
            results.push(json!({"text": text, "original": original, "tokens": tokens}));
        }
        Ok(json!({
            "available": true,
            "source": "model",
            "threshold": threshold,
            "applies": low.is_some(),
            "bunsetsu": by_bunsetsu.is_some(),
            "results": results,
        }))
    }
}
