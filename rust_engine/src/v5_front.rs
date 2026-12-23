//! `v5-front <model_dir> <texts.txt> [out.jsonl]`: the v5 text front end of the engine for each line of a file
//! (engine text, normalized text, token ids, untagged ids), to compare with tools/check_v5_front.py.
use crate::server::v5_line_tokens;
use anyhow::Result;
use kataribe_frontend::{Frontend, FrontendConfig, ReadingOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

pub fn frontend_config(box_dir: &Path, tokenizer_json: PathBuf) -> FrontendConfig {
    FrontendConfig {
        tokenizer_json,
        data_dir: box_dir.join(r"irodori-tts\wrapper\data"),
        user_dictionary: Some(std::env::var_os("KATARIBE_USER_DICT").map(PathBuf::from)
            .unwrap_or_else(|| box_dir.join("user_dictionary.json"))),
        mecab_dll: std::fs::read_dir(box_dir.join(r".local\venv\Lib\site-packages\fugashi.libs")).ok()
            .and_then(|mut d| d.find_map(|e| e.ok().map(|e| e.path()).filter(|p| p.extension().map(|x| x == "dll").unwrap_or(false)))),
        mecab_dicdir: Some(box_dir.join(r".local\venv\Lib\site-packages\unidic_lite\dicdir")).filter(|p| p.exists()),
    }
}

pub fn run(model_dir: &Path, texts: &Path, out: Option<&Path>, tokenizer_json: PathBuf) -> Result<()> {
    let box_dir = crate::kataribe_home();
    let front = Frontend::load(&frontend_config(&box_dir, tokenizer_json))?;
    let dictionary = crate::server::v5_split_dict::copy_path(&crate::server::cache_dir(&box_dir));
    let splits = kataribe_frontend::v5::load_splits(&dictionary)?;
    eprintln!("{} words in {}", splits.len(), dictionary.display());
    let tok = kataribe_frontend::v5::V5Tokenizer::load(model_dir, &splits)?;
    let reading = ReadingOptions { english: "off".into(), ..Default::default() };
    let mut w: Box<dyn Write> = match out {
        Some(p) => Box::new(std::io::BufWriter::new(std::fs::File::create(p)?)),
        None => Box::new(std::io::stdout()),
    };
    for line in std::fs::read_to_string(texts)?.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let text = line.replace("\\n", "\n");
        let engine = front.engine_text_v5(&text, &reading);
        let line = v5_line_tokens(&tok, &engine, None, true, true);
        let row = match line {
            Ok(l) => serde_json::json!({"text": text, "engine": engine, "normalized": l.normalized, "ids": l.text_ids,
                                        "untagged": l.untagged_ids}),
            Err(e) => serde_json::json!({"text": text, "engine": engine, "error": e.to_string()}),
        };
        writeln!(w, "{row}")?;
    }
    Ok(())
}
