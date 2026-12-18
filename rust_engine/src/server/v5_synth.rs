//! An Irodori-TTS v5 line: voicevox_engine._synthesize (is_v5) + tts_cli.IrodoriTTS.synthesize (v5 branch)
//! on the Rust v5 pipeline (crate::v5). Inline tags stay in the text, captions are split into voice / style,
//! a continuation conditions on the previous line's transcript and latent.
use super::*;
use crate::v5::{V5Guidance, V5Pipeline, V5Request, V5Speaker};
use kataribe_frontend::v5::{V5Tokenizer, normalize_text, tag_dropout_text};

/// tts_cli.V5_CONT_GAP_MAX: a continuation's leading silence is trimmed to this gap
const V5_CONT_GAP_MAX: f64 = 0.35;
/// context_latents.ENCODE_TAIL_SECONDS: how much of an unknown previous line is encoded again
const ENCODE_TAIL_SECONDS: f64 = 10.5;
/// voicevox_engine.DEFAULT_CFG_SPEAKER_V5 / DEFAULT_CFG_RANGE_V5
const DEFAULT_CFG_SPEAKER_V5: f64 = 5.0;
const DEFAULT_CFG_RANGE_V5: f64 = 1.0;

/// The model input of a v5 line.
pub struct V5LineTokens {
    /// the conditioning transcript: the previous line's text + this line's (request.conditioning_text)
    pub text_ids: Vec<i64>,
    /// this line alone, when it differs (a continuation): the Duration Predictor reads it
    pub new_text_ids: Option<Vec<i64>>,
    /// the conditioning transcript without its tags (tag-drop branch), when asked for and it has tags
    pub untagged_ids: Option<Vec<i64>>,
    /// normalize_text(text, preserve_tags=True).strip()
    pub normalized: String,
}

/// request.normalize_request_text + conditioning_text + tokenizer.encode_text_conditions for one row.
pub fn v5_line_tokens(tok: &V5Tokenizer, text: &str, original: Option<&str>, listed: bool, want_untagged: bool)
                      -> Result<V5LineTokens> {
    let normalized = normalize_text(text, true);
    let new = kataribe_frontend::pyre::strip(&normalized).to_string();
    if new.is_empty() {
        bail!("text became empty after normalization.");
    }
    let full = match original.filter(|o| !kataribe_frontend::pyre::strip(o).is_empty()) {
        Some(o) => kataribe_frontend::pyre::strip(&(normalize_text(o, true) + &normalized)).to_string(),
        None => new.clone(),
    };
    let text_ids = tok.encode(&full, listed)?;
    let new_text_ids = if full != new { Some(tok.encode(&new, listed)?) } else { None };
    let untagged_ids = if want_untagged {
        match tag_dropout_text(&full) {
            Some(u) => Some(tok.encode(&u, listed)?),
            None => None,
        }
    } else {
        None
    };
    Ok(V5LineTokens { text_ids, new_text_ids, untagged_ids, normalized: new })
}

/// voicevox_engine._optional_min_t_value
fn optional_min_t(query: &Value, key: &str) -> Result<Option<f64>> {
    match query.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(_) => Ok(Some(num(query, key, 0.0, 0.0, 1.0, "0 and 1")?)),
    }
}

impl App {
    /// The v5 tokenizer of the selected model (its tokenizer.json + the v5 split dictionary), loaded once per model.
    fn v5_tokenizer(&self, model: &models::ModelEntry) -> Result<Arc<V5Tokenizer>> {
        let dict = self.cfg.box_dir.join(r"irodori-tts\wrapper\data\v5_token_splits.tsv");
        let stamp = std::fs::metadata(&dict).and_then(|m| m.modified()).ok();
        let mut slot = self.v5_tok.lock().unwrap();
        if let Some((dir, when, tok)) = slot.as_ref() {
            if *dir == model.dir && *when == stamp {
                return Ok(tok.clone());
            }
        }
        let splits = kataribe_frontend::v5::load_splits(&dict)?;
        let tok = Arc::new(V5Tokenizer::load(&model.dir, &splits)?);
        *slot = Some((model.dir.clone(), stamp, tok.clone()));
        Ok(tok)
    }

    /// POST /irodori/tokenize for a v5 model (voicevox_engine: is_v5 branch + describe_tokens).
    pub(super) fn describe_tokens_v5(&self, body: &Value) -> Result<Value> {
        let max = models::MAX_TEXT_CHARS_V5;
        let texts: Vec<String> = body.get("texts").and_then(|v| v.as_array())
            .filter(|l| l.len() <= 20)
            .and_then(|l| l.iter().map(|t| t.as_str().filter(|s| s.chars().count() <= max).map(|s| s.to_string())).collect())
            .ok_or_else(|| anyhow!("texts は {max} 文字以内の文字列の配列（20件まで）で指定してください"))?;
        let apply_reading = body.get("apply_reading").and_then(|v| v.as_bool()).unwrap_or(false);
        let effective: Vec<String> = if apply_reading {
            let opt = |k: &str, d: &str| body.get(k).and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or(d).to_string();
            let reading = ReadingOptions { english: opt("english_reading", "off"), spacing: opt("english_spacing", "keep"),
                                           kana_style: opt("kana_style", "katakana") };
            texts.iter().map(|t| self.front.engine_text_v5(t, &reading)).collect()
        } else {
            texts.clone()
        };
        let setting = self.settings.lock().unwrap().get("token_split_threshold").and_then(|v| v.as_str()).unwrap_or("-13").to_string();
        let threshold = if setting == "none" { None } else { setting.parse::<f64>().ok() };
        let on = body.get("token_split").and_then(|v| v.as_str()).unwrap_or("on") != "off";
        let tok = self.v5_tokenizer(&self.current_model())?;
        let mut out = tok.describe(&effective, if on { threshold } else { None }, on && threshold.is_some());
        if apply_reading {
            out["preparedTexts"] = json!(effective);
        }
        Ok(out)
    }

    /// Load the v5 plans on first use (dropping a v4 pipeline: one model on the GPU at a time).
    pub(super) fn with_v5<T>(&self, f: impl FnOnce(&mut V5Pipeline) -> Result<T>) -> Result<T> {
        let mut st = self.engine.lock().unwrap_or_else(|e| {
            self.engine.clear_poison();
            e.into_inner()
        });
        let m = self.current_model();
        if !m.is_v5() {
            bail!("いまのモデル（{}）は v5 ではありません", m.label);
        }
        if st.v5.is_some() && st.model != m.id {
            st.v5 = None;
        }
        if st.v5.is_none() {
            st.pipeline = None;
            let t = Instant::now();
            let codec_path = self.codec.read().unwrap().clone();
            let mut p = V5Pipeline::load(&m.dir, &codec_path)
                .with_context(|| format!("モデル {} の plan を読み込めませんでした", m.label))?;
            p.shared_dir = self.cfg.plans.clone();
            st.model = m.id.clone();
            self.log(format!("plans loaded in {:.2}s ({}, v5)", t.elapsed().as_secs_f64(), m.id));
            vram_line("loaded", Some((p.bufs.bytes(), p.scratch.bytes())), None);
            st.v5 = Some(p);
        }
        let out = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(st.v5.as_mut().unwrap()))) {
            Ok(out) => out,
            Err(p) => {
                st.v5 = None;
                let msg = p.downcast_ref::<&str>().map(|s| s.to_string())
                    .or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "panic".into());
                self.log(format!("engine panic: {msg}"));
                Err(anyhow!("internal error: {msg}"))
            }
        };
        st.last_used = Instant::now();
        st.released = false;
        out
    }

    /// voicevox_engine._synthesize with is_v5, then tts_cli.IrodoriTTS.synthesize's v5 branch.
    pub(super) fn synthesize_v5(&self, query: &Value, speaker_id: i64, sink: Option<&mut dyn FnMut(&[f32])>,
                                override_embedding: Option<Vec<f32>>) -> Result<(Vec<u8>, Vec<f32>)> {
        let t_request = Instant::now();
        let mut audio_in_ms = 0.0;
        let model = self.current_model();
        // _reading_options(is_v5=True): English is read as written unless the line asks for kana
        let english = query.get("irodori_english_reading").and_then(|v| v.as_str()).unwrap_or("off");
        let kana_style = query.get("irodori_kana_style").and_then(|v| v.as_str()).unwrap_or("katakana");
        let spacing = query.get("irodori_english_spacing").and_then(|v| v.as_str()).unwrap_or("keep");
        let token_split = query.get("irodori_token_split").and_then(|v| v.as_str()).unwrap_or("on");
        let reading = ReadingOptions { english: english.into(), kana_style: kana_style.into(), spacing: spacing.into() };
        Frontend::check_reading_options(&reading)?;
        if !["on", "off"].contains(&token_split) {
            bail!("irodori_token_split must be one of on, off");
        }
        // split_listed: the v5 split dictionary, when the line's split is on and the global threshold is not none
        let listed = token_split == "on"
            && self.settings.lock().unwrap().get("token_split_threshold").and_then(|v| v.as_str()).unwrap_or("-13") != "none";
        let raw = query.get("irodori_text").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
            .or_else(|| query.get("kana").and_then(|v| v.as_str())).unwrap_or("");
        let text = self.front.engine_text_v5(raw, &reading);
        if text.is_empty() {
            bail!("audio query does not contain text (irodori_text/kana)");
        }
        let chars = text.chars().count();
        if chars > models::MAX_TEXT_CHARS_V5 {
            bail!("セリフが長すぎます（{chars}文字 / 上限{}文字）。句読点の位置で分割してください", models::MAX_TEXT_CHARS_V5);
        }
        let catalog = self.catalog.read().unwrap();
        let name = catalog.id_to_name.get(&speaker_id).cloned().ok_or_else(|| anyhow!("unknown speaker style id: {speaker_id}"))?;
        let speaker_name = if name == NO_SPEAKER { String::new() } else { name };

        // _sampling_settings(is_v5=True)
        let pdd = model.pdd_steps;
        let meanflow = model.flow == "meanflow";
        let default_steps = self.settings.lock().unwrap().get("default_steps").and_then(|v| v.as_u64()).unwrap_or(16) as f64;
        let steps = num(query, "irodori_steps", default_steps, 1.0, 80.0, "1 and 80")?;
        if steps.fract() != 0.0 {
            bail!("irodori_steps must be an integer between 1 and 80");
        }
        let steps = match pdd { Some(n) => n as usize, None => steps as usize };
        if pdd.is_none() && steps as i64 > TRT_MAX_STEPS {
            bail!("ステップ数は {TRT_MAX_STEPS} までです");
        }
        // PDD and MeanFlow are guidance-free (cfg 0)
        let cfg_free = pdd.is_some() || meanflow;
        let cfg = |key: &str, default: f64| -> Result<f64> {
            if cfg_free { Ok(0.0) } else { num(query, key, default, 0.0, 20.0, "0 and 20") }
        };
        let cfg_text = cfg("irodori_cfg_text", 3.0)?;
        let cfg_speaker = cfg("irodori_cfg_speaker", DEFAULT_CFG_SPEAKER_V5)?;
        let cfg_voice = cfg("irodori_cfg_voice", 3.0)?;
        let cfg_style = cfg("irodori_cfg_style", 5.0)?;
        let cfg_tag = cfg("irodori_cfg_tag", 5.0)?;
        let cfg_range = num(query, "irodori_cfg_range", DEFAULT_CFG_RANGE_V5, 0.0, 1.0, "0 and 1")?;
        let cfg_min_t = if cfg_free { 0.5 } else if cfg_range > 0.0 { 1.0 - 0.5 * cfg_range } else { 2.0 };
        let (min_t_voice_q, min_t_style_q, min_t_tag_q) = if cfg_free { (None, None, None) } else {
            (optional_min_t(query, "irodori_cfg_min_t_voice")?, optional_min_t(query, "irodori_cfg_min_t_style")?,
             optional_min_t(query, "irodori_cfg_min_t_tag")?)
        };
        // tts_cli: a per-condition min_t may not lower guidance below the line's range when the range is off (> 1)
        let floor = if cfg_min_t > 1.0 { cfg_min_t } else { 0.0 };
        let min_t_voice = match min_t_voice_q { None => cfg_min_t.max(0.7), Some(v) => v.max(floor) };
        let min_t_style = match min_t_style_q { None => cfg_min_t.max(0.7), Some(v) => v.max(floor) };
        let min_t_tag = min_t_tag_q.unwrap_or(0.7);
        let schedule = match query.get("irodori_schedule") {
            None | Some(Value::Null) => "sway",
            Some(v) => match v.as_str() {
                Some(s @ ("sway" | "linear")) => s,
                _ => bail!("irodori_schedule must be linear or sway"),
            },
        };
        // editor_engine takes sway_coeff from the settings
        let sway_coeff = self.settings.lock().unwrap().get("sway_coeff").and_then(|v| v.as_f64()).unwrap_or(-1.0);
        let sway = if schedule == "linear" { None } else { Some(sway_coeff) };
        let speaker_strength = num(query, "irodori_speaker_strength", 1.0, 0.0, 1.0, "0 and 1")?;

        // reference audio (always watermarked)
        let reference_raw = match query.get("irodori_reference_audio").filter(|v| !v.is_null()) {
            Some(r) => {
                let url = r.get("dataUrl").and_then(|v| v.as_str()).unwrap_or("");
                if !url.starts_with("data:audio/") || !url.contains(";base64,") {
                    bail!("irodori reference audio must be a base64 audio data URL");
                }
                let encoded = url.split_once(',').unwrap().1;
                if encoded.len() > 14_000_000 {
                    bail!("irodori reference audio is too large");
                }
                let raw = base64::engine::general_purpose::STANDARD.decode(encoded)
                    .map_err(|_| anyhow!("invalid irodori reference audio data URL"))?;
                if raw.len() > 10 * 1024 * 1024 {
                    bail!("irodori reference audio is too large");
                }
                Some(raw)
            }
            None => None,
        };
        let additions: Vec<(String, f64)> = match query.get("irodori_additional_speakers") {
            Some(Value::Array(list)) => {
                if list.len() > 3 {
                    bail!("追加話者は最大3人までです");
                }
                let mut out = Vec::new();
                let mut seen = std::collections::HashSet::new();
                for e in list {
                    let sid = e.get("style_id").and_then(|v| v.as_i64()).ok_or_else(|| anyhow!("追加話者の指定が正しくありません"))?;
                    let n = catalog.id_to_name.get(&sid).cloned().ok_or_else(|| anyhow!("追加話者が見つかりません"))?;
                    if n == NO_SPEAKER || n == speaker_name || !seen.insert(n.clone()) {
                        bail!("追加話者が重複しているか、話者なしが指定されています");
                    }
                    out.push((n, num(e, "strength", 0.5, 0.0, 1.0, "0 and 1")?));
                }
                out
            }
            _ => Vec::new(),
        };
        let mut watermark = reference_raw.is_some() || query.get("irodori_watermark").and_then(|v| v.as_bool()).unwrap_or(false);

        // speaker: reference audio, a voice design's latent, or the cassette embeddings mixed by strength
        let is_voice = !speaker_name.is_empty() && reference_raw.is_none() && override_embedding.is_none()
            && catalog.speakers.iter().any(|s| s.name == speaker_name && s.is_voice);
        if is_voice && !additions.is_empty() {
            bail!("声づくりの声と追加話者は同時に使えません");
        }
        if reference_raw.is_some() && !additions.is_empty() {
            bail!("音声リファレンスと追加話者は同時に使えません");
        }
        let speaker = if let Some(raw) = &reference_raw {
            let t = Instant::now();
            let lat = self.with_v5(|p| p.encode_reference(raw))?;
            audio_in_ms += t.elapsed().as_secs_f64() * 1e3;
            V5Speaker::Latent(lat)
        } else if is_voice {
            if speaker_strength > 0.0 {
                V5Speaker::Latent(catalog.voice_latent(&speaker_name, &self.cfg.plans.join("voice_latents"))?)
            } else {
                V5Speaker::None
            }
        } else if let Some(t) = override_embedding {
            V5Speaker::Embedding(t.iter().map(|&v| to_bf(v)).collect())
        } else {
            let base = if !speaker_name.is_empty() && speaker_strength > 0.0 {
                Some((catalog.embedding(&speaker_name)?, speaker_strength))
            } else {
                None
            };
            let mut added = Vec::new();
            for (n, st) in &additions {
                if *st > 0.0 {
                    added.push((catalog.embedding(n)?, *st));
                }
            }
            let used: Vec<&String> = base.as_ref().map(|_| &speaker_name).into_iter()
                .chain(additions.iter().filter(|(_, st)| *st > 0.0).map(|(n, _)| n)).collect();
            if used.iter().any(|n| catalog.metadata(n).get("watermark").map(|v| v == "1").unwrap_or(false)) {
                watermark = true;
            }
            match crate::speaker_make::line_mix(base, &added) {
                Some(t) => V5Speaker::Embedding(t.iter().map(|&v| to_bf(v)).collect()),
                None => V5Speaker::None,
            }
        };
        drop(catalog);
        let has_speaker = !matches!(speaker, V5Speaker::None);

        // captions: the legacy caption is the style with a speaker (or MeanFlow), else the voice
        let cap = |key: &str| query.get(key).and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        let (mut voice_caption, mut style_caption) = (cap("irodori_voice_caption"), cap("irodori_style_caption"));
        if let (Some(legacy), None, None) = (cap("irodori_caption"), &voice_caption, &style_caption) {
            if has_speaker || meanflow { style_caption = Some(legacy) } else { voice_caption = Some(legacy) }
        }
        if meanflow {
            voice_caption = None;
        }
        if voice_caption.is_some() && has_speaker {
            bail!("Irodori-TTS v5 では、話者・音声参照と声質キャプション（voice_caption）は同時に指定できません。\
                   スタイルキャプション（style_caption）を使うか、話者を「話者なし」にしてください");
        }

        // continuation: the previous line's latent and transcript (前のセリフから続けて生成)
        let blockwise = self.setting_bool("blockwise");
        let mut history = Vec::new();
        let mut tail_seconds = 0.0;
        let mut original_text: Option<String> = None;
        if let Some(ctx) = query.get("irodori_context_audio").filter(|v| !v.is_null() && blockwise) {
            let prev = query.get("irodori_prev_text").and_then(|v| v.as_str()).unwrap_or("");
            let prev = self.front.engine_text_v5(prev, &reading);
            if kataribe_frontend::pyre::strip(&prev).is_empty() {
                self.log("v5 continuation requires the previous line's text; generating it on its own");
            } else {
                let raw = context::decode_data_url(ctx, "irodori context audio")?;
                let found = match context::pcm_digest(&raw).and_then(|d| self.context.get(&d)) {
                    Some(hit) => Some(hit),
                    None => {
                        self.log("previous line was not generated by this engine run; encoded it again (watermarked)");
                        let t = Instant::now();
                        let latent = self.with_v5(|p| p.encode_context(&raw, ENCODE_TAIL_SECONDS))?;
                        audio_in_ms += t.elapsed().as_secs_f64() * 1e3;
                        Some((latent, true))
                    }
                };
                if let Some((latent, marked)) = found.filter(|(l, _)| !l.is_empty()) {
                    watermark |= marked;
                    history = latent;
                    tail_seconds = context::trailing_silence_seconds(&raw);
                    original_text = Some(kataribe_frontend::pyre::strip(&prev).to_string());
                }
            }
        }

        let seed = match query.get("irodori_seed") {
            Some(Value::Null) => { let mut b = [0u8; 8]; getrandom::fill(&mut b).ok(); u64::from_le_bytes(b) >> 1 }
            Some(v) => v.as_i64().ok_or_else(|| anyhow!("irodori_seed must be an integer"))? as u64,
            None => self.settings.lock().unwrap().get("seed").and_then(|v| v.as_u64()).unwrap_or(4763674),
        };
        let seconds = match query.get("irodori_seconds") {
            None | Some(Value::Null) => None,
            Some(_) => Some(num(query, "irodori_seconds", 0.0, 0.1, 60.0, "0.1 and 60")?),
        };
        let speed = num(query, "speedScale", 1.0, SPEED_SCALE_MIN, SPEED_SCALE_MAX, "0.25 and 4")?;

        let guidance = V5Guidance {
            text: cfg_text, speaker: cfg_speaker, voice: cfg_voice, style: cfg_style, tag: cfg_tag,
            min_t: cfg_min_t, max_t: 1.0, min_t_voice, min_t_style, min_t_tag,
        };
        let tok = self.v5_tokenizer(&model)?;
        // shared_tag_scale: the untagged transcript is needed only for a tag branch (RF; not PDD / MeanFlow)
        let want_untagged = pdd.is_none() && !meanflow && guidance.needs_tag_branch();
        let line = v5_line_tokens(&tok, &text, original_text.as_deref(), listed, want_untagged)?;
        let voice_ids = match &voice_caption { Some(c) => tok.caption("Voice", c, listed)?, None => None };
        let style_ids = match &style_caption { Some(c) => tok.caption("Style", c, listed)?, None => None };
        if crate::debug_on() {
            let view: Vec<String> = line.text_ids.iter().skip(1).take(64)
                .map(|&i| tok.id_to_token(i as u32).unwrap_or_default()).collect();
            self.log(format!("tokens: {}", view.join("|")));
        }
        let continuation = !history.is_empty();
        let req = V5Request {
            text_ids: line.text_ids,
            new_text_ids: line.new_text_ids,
            untagged_ids: line.untagged_ids,
            voice_ids,
            style_ids,
            speaker,
            history,
            tail_seconds,
            gap_max: continuation.then_some(V5_CONT_GAP_MAX),
            retry_on_cutoff: continuation,
            seed,
            steps,
            guidance,
            sway: if cfg_free { None } else { sway },
            duration_scale: 1.0 / speed.max(0.1),
            seconds,
            min_seconds: 0.5,
            max_seconds: f64::INFINITY,
            watermark,
        };
        let prepare_ms = t_request.elapsed().as_secs_f64() * 1e3 - audio_in_ms;
        let t_synth = Instant::now();
        let sampler = crate::gpu::VramSampler::start();
        let mut pools = None;
        let out = self.with_v5(|p| {
            let mut req = req;
            req.max_seconds = (p.info.max_clip_frames * p.info.hop) as f64 / p.info.sample_rate as f64;
            let r = p.synthesize(&req);
            pools = Some(p.bufs.bytes() + p.scratch.bytes());
            r
        });
        let peak = sampler.finish();
        let out = out?;
        let synth_wall_ms = t_synth.elapsed().as_secs_f64() * 1e3;
        self.log(format!("synth done (v5): frames={} audio={:.2}s total={:.0}ms calls={} retried={} continuation={} speaker={} steps={steps}",
                         out.target_frames, out.audio.len() as f64 / 48000.0, out.times.total, out.times.dit_calls, out.retried,
                         continuation, if speaker_name.is_empty() { NO_SPEAKER } else { &speaker_name }));
        let t_wav = Instant::now();
        let pcm = pcm16(&out.audio);
        let wav = wav_from_pcm(&pcm, 48000);
        // the next line can continue from this one (v5 continuation)
        self.context.put_deferred(wav[44..].to_vec(), out.kept_latent.clone(), watermark);
        if let Some(s) = sink {
            // not streamed window by window (a continuation decodes with its history first): hand over the whole line
            s(&out.audio);
        }
        let tm = &out.times;
        self.log(format!("stages: prepare={prepare_ms:.2} audio_in={audio_in_ms:.2} text={:.2} caption={:.2} speaker={:.2} dur={:.2} kv={:.2} \
                          sample={:.2} decode={:.2} watermark={:.2} pipeline={:.2} wait={:.2} wav={:.2} total={:.2}",
                         tm.text, tm.caption, tm.speaker, tm.dur, tm.kv, tm.sample, tm.decode, tm.watermark, tm.total,
                         (synth_wall_ms - tm.total).max(0.0), t_wav.elapsed().as_secs_f64() * 1e3,
                         t_request.elapsed().as_secs_f64() * 1e3));
        let sample = if pdd.is_some() { "sample_pdd" } else if meanflow { "sample_meanflow" } else { "sample_rf" };
        let wav_ms = t_wav.elapsed().as_secs_f64() * 1e3;
        self.record_timing(TimingLine {
            query, speaker: &speaker_name, steps, continuation,
            total_ms: t_request.elapsed().as_secs_f64() * 1e3, audio_sec: out.audio.len() as f64 / 48000.0,
            phases: vec![("prepare", prepare_ms), ("audio_in", audio_in_ms), ("text_encode", tm.text), ("caption", tm.caption),
                         ("speaker", tm.speaker), ("predict_duration", tm.dur), ("context_kv", tm.kv), (sample, tm.sample),
                         ("decode_latent", tm.decode), ("watermark", tm.watermark), ("load_wait", (synth_wall_ms - tm.total).max(0.0)),
                         ("wav", wav_ms)],
            pools, peak: Some(peak),
            // the v5 path runs its TensorRT plans as they are (no CUDA graph capture)
            cuda_graph: json!({"enabled": false, "reason": "Rust 版の v5 では使わない", "parts": []}),
        });
        Ok((wav, out.audio))
    }
}
