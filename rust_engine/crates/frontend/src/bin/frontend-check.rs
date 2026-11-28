//! Compare the Rust front-end with the Python reference outputs (tools/make_refs.py).
//!
//!     frontend-check [--refs tools/refs/refs.jsonl] [--show 5] [--root <kataribe>]
//!
//! Prints exact-match counts per field and the first mismatches with both values.

use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Context;
use kataribe_frontend::{DictError, Frontend, FrontendConfig, ReadingOptions, SplitOptions, Tokens};
use serde_json::Value;

#[derive(Default)]
struct Field {
    ok: usize,
    total: usize,
    shown: Vec<String>,
}

struct Stats {
    fields: BTreeMap<String, Field>,
    show: usize,
}

impl Stats {
    fn check(&mut self, field: &str, ok: bool, detail: impl FnOnce() -> String) {
        let f = self.fields.entry(field.to_string()).or_default();
        f.total += 1;
        if ok {
            f.ok += 1;
        } else if f.shown.len() < self.show {
            f.shown.push(detail());
        }
    }
}

fn esc(s: &str) -> String {
    s.escape_debug().to_string()
}

fn args() -> (PathBuf, usize, PathBuf) {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut refs = manifest.join("tools").join("refs").join("refs.jsonl");
    let mut show = 5;
    let mut root = manifest.ancestors().nth(4).unwrap().to_path_buf();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--refs" => refs = PathBuf::from(it.next().expect("--refs PATH")),
            "--show" => show = it.next().expect("--show N").parse().unwrap(),
            "--root" => root = PathBuf::from(it.next().expect("--root DIR")),
            _ => panic!("unknown argument {a}"),
        }
    }
    (refs, show, root)
}

fn config(root: &Path, user_dictionary: Option<PathBuf>) -> FrontendConfig {
    let site = root.join(".local").join("venv").join("Lib").join("site-packages");
    let dll = std::fs::read_dir(site.join("fugashi.libs"))
        .ok()
        .and_then(|mut d| d.find_map(|e| e.ok().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "dll"))));
    FrontendConfig {
        tokenizer_json: root
            .join(".cache/huggingface/hub/models--rose3--Irodori-TTS-v4.1-Small-Blockwise/snapshots/4bf7635c28a4f0da34e011e0ef8990a748904304/tokenizer/tokenizer.json"),
        data_dir: root.join("irodori-tts").join("wrapper").join("data"),
        user_dictionary,
        mecab_dll: dll,
        mecab_dicdir: Some(site.join("unidic_lite").join("dicdir")),
    }
}

fn reading(opts: &Value) -> (bool, ReadingOptions) {
    let a = opts.as_array().unwrap();
    (
        a[0].as_bool().unwrap(),
        ReadingOptions {
            english: a[1].as_str().unwrap().into(),
            kana_style: a[2].as_str().unwrap().into(),
            spacing: a[3].as_str().unwrap().into(),
        },
    )
}

fn split_of(v: &Value) -> SplitOptions {
    let a = v.as_array().unwrap();
    SplitOptions { threshold: a[0].as_f64().map(|x| x as f32), bunsetsu: a[1].as_bool().unwrap() }
}

fn fmt_ids(fe: &Frontend, ids: &[i64], at: usize) -> String {
    let lo = at.saturating_sub(3);
    let hi = (at + 4).min(ids.len());
    ids[lo..hi]
        .iter()
        .enumerate()
        .map(|(k, &i)| {
            let mark = if lo + k == at { "*" } else { "" };
            format!("{mark}{i}:{}", esc(&fe.token_str(i as u32).unwrap_or_default()))
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// compare Rust tokens with a Python model_input record (None = Python raised for an empty text)
fn check_tokens(st: &mut Stats, fe: &Frontend, name: &str, text: &str, expect: &Value, got: Option<Tokens>) {
    let Some(got) = got else {
        st.check(&format!("{name}.empty"), expect.is_null(), || format!("{:?}: Rust empty, Python not", esc(text)));
        return;
    };
    if expect.is_null() {
        st.check(&format!("{name}.empty"), false, || format!("{:?}: Python empty, Rust not", esc(text)));
        return;
    }
    let n = expect["n"].as_u64().unwrap() as usize;
    let want: Vec<i64> = expect["ids"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
    let rn = got.len();
    let rids = &got.ids[..rn];
    let first = want.iter().zip(rids).position(|(a, b)| a != b).unwrap_or(want.len().min(rn));
    st.check(&format!("{name}.ids"), rids == want.as_slice(), || {
        format!(
            "{:?}\n      python n={} {}\n      rust   n={} {}",
            esc(text),
            want.len(),
            fmt_ids(fe, &want, first),
            rn,
            fmt_ids(fe, rids, first)
        )
    });
    let pad_ok = expect["pad_ok"].as_bool().unwrap();
    let rust_pad = got.ids.len() == 256
        && got.mask.len() == 256
        && got.mask[..rn].iter().all(|&m| m == 1)
        && got.mask[rn..].iter().all(|&m| m == 0)
        && got.ids[rn..].iter().all(|&i| i == 3);
    st.check(&format!("{name}.mask"), n == rn && pad_ok && rust_pad, || format!("{:?}: n {n} vs {rn}", esc(text)));
    let want_edge: Vec<usize> = expect["edge"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let edge: Vec<usize> = got.edge_mask.iter().enumerate().filter(|(_, v)| **v != 0).map(|(i, _)| i).collect();
    st.check(&format!("{name}.edge_mask"), edge == want_edge, || format!("{:?}: {want_edge:?} vs {edge:?}", esc(text)));
    let want_last = expect["last_token"].as_str().map(str::to_string);
    st.check(&format!("{name}.last_token"), got.last_token == want_last, || {
        format!("{:?}: {want_last:?} vs {:?}", esc(text), got.last_token)
    });
    let want_punct = expect["punct"].as_bool().unwrap();
    st.check(&format!("{name}.last_token_is_punct"), got.last_token_is_punct == want_punct, || {
        format!("{:?}: {want_punct} vs {}", esc(text), got.last_token_is_punct)
    });
}

fn json_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| json_eq(p, q)),
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|((k1, v1), (k2, v2))| k1 == k2 && json_eq(v1, v2))
        }
        _ => a == b,
    }
}

fn first_json_diff(a: &Value, b: &Value, path: &str) -> String {
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => {
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                if !json_eq(p, q) {
                    return first_json_diff(p, q, &format!("{path}[{i}]"));
                }
            }
            format!("{path}: len {} vs {}", x.len(), y.len())
        }
        (Value::Object(x), Value::Object(y)) => {
            for ((k1, v1), (k2, v2)) in x.iter().zip(y) {
                if k1 != k2 {
                    return format!("{path}: key {k1} vs {k2}");
                }
                if !json_eq(v1, v2) {
                    return first_json_diff(v1, v2, &format!("{path}.{k1}"));
                }
            }
            format!("{path}: {} keys vs {}", x.len(), y.len())
        }
        _ => format!("{path}: python {a} vs rust {b}"),
    }
}

fn dict_err_json(e: &anyhow::Error) -> (String, String) {
    match e.downcast_ref::<DictError>() {
        Some(DictError::NotFound(_)) => ("KeyError".into(), e.to_string()),
        Some(DictError::Invalid(m)) => {
            let kind = if m.starts_with("int() argument") { "TypeError" } else { "ValueError" };
            (kind.into(), e.to_string())
        }
        _ => ("Other".into(), e.to_string()),
    }
}

fn main() -> anyhow::Result<()> {
    let (refs, show, root) = args();
    let t_load = Instant::now();
    let fe = Frontend::load(&config(&root, Some(root.join("user_dictionary.json"))))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let t_warm = Instant::now();
    fe.warm_up(&SplitOptions { threshold: Some(-13.0), bunsetsu: true })?;
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    let test_dict = refs.parent().unwrap().join("test_user_dictionary.json");
    let fe_ud = Frontend::load(&config(&root, Some(test_dict)))?;
    let mut st = Stats { fields: BTreeMap::new(), show };
    let file = std::fs::File::open(&refs).with_context(|| format!("open {}", refs.display()))?;
    // (a line that does not parse is skipped: lets the checker run on a file still being written)
    let lines: Vec<Value> = std::io::BufReader::new(file).lines().filter_map(|l| serde_json::from_str(&l.ok()?).ok()).collect();
    let meta = lines.iter().find(|r| r["kind"] == "meta").expect("meta record");
    let splits: Vec<(String, SplitOptions)> =
        meta["splits"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), split_of(v))).collect();
    let engine_opts: Vec<(String, (bool, ReadingOptions))> =
        meta["engine_options"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), reading(v))).collect();
    st.check("bunsetsu_available", meta["bunsetsu_available"].as_bool() == Some(fe.bunsetsu_available()), || {
        format!("python {} rust {} ({:?})", meta["bunsetsu_available"], fe.bunsetsu_available(), fe.bunsetsu_unavailable_reason())
    });
    let texts: Vec<&Value> = lines.iter().filter(|r| r["kind"] == "text").collect();
    let mut t_engine = 0.0;
    let mut t_tokens = 0.0;
    let mut timed = 0usize;
    for rec in &texts {
        let raw = rec["text"].as_str().unwrap();
        for (name, (acting, opts)) in &engine_opts {
            let t0 = Instant::now();
            let got = fe.engine_text(raw, *acting, opts);
            t_engine += t0.elapsed().as_secs_f64();
            let want = rec["engine"][name].as_str().unwrap();
            st.check(&format!("engine_text.{name}"), got == want, || {
                format!("{:?}\n      python {:?}\n      rust   {:?}", esc(raw), esc(want), esc(&got))
            });
        }
        let got = fe.engine_next_text(raw, true, &ReadingOptions::default());
        let want = rec["next_engine"].as_str().unwrap();
        st.check("engine_next_text", got == want, || format!("{:?}\n      python {:?}\n      rust   {:?}", esc(raw), esc(want), esc(&got)));
        let got = fe.kana(raw);
        let want = rec["kana"].as_str().unwrap();
        st.check("kana", got == want, || format!("{:?}\n      python {:?}\n      rust   {:?}", esc(raw), esc(want), esc(&got)));
        // the model input is built from Python's engine text so a mismatch upstream does not count twice
        let engine_d = rec["engine"]["d"].as_str().unwrap();
        let got = fe.normalized(engine_d);
        let want = rec["normalized"].as_str().unwrap_or("");
        st.check("normalized", got == want, || format!("{:?}\n      python {:?}\n      rust   {:?}", esc(engine_d), esc(want), esc(&got)));
        for (input_name, input) in [("tok", engine_d), ("tok_raw", raw)] {
            let empty = fe.normalized(input).is_empty();
            for (name, split) in &splits {
                let t0 = Instant::now();
                let got = if empty { None } else { Some(fe.tokens(input, split)?) };
                if input_name == "tok" {
                    t_tokens += t0.elapsed().as_secs_f64();
                }
                check_tokens(&mut st, &fe, &format!("{input_name}.{name}"), input, &rec[input_name][name], got);
            }
        }
        timed += 1;
        let next_i = rec["joined_next"].as_u64().unwrap() as usize;
        let Some(next) = texts.get(next_i).and_then(|t| t["next_engine"].as_str()) else { continue };
        let split13 = SplitOptions { threshold: Some(-13.0), bunsetsu: true };
        let got = if fe.normalized(engine_d).is_empty() { None } else { Some(fe.tokens_joined(engine_d, next, &split13)?) };
        check_tokens(&mut st, &fe, "joined.b13", &format!("{engine_d}|{next}"), &rec["joined"], got);
        for (field, texts_in, split) in [
            ("describe", vec![raw.to_string(), engine_d.to_string()], split13.clone()),
            ("describe_n13", vec![raw.to_string()], SplitOptions { threshold: Some(-13.0), bunsetsu: false }),
            ("describe_none", vec![raw.to_string()], SplitOptions { threshold: None, bunsetsu: false }),
        ] {
            if rec.get(field).is_none() {
                continue;
            }
            let got = fe.describe_tokens(&texts_in, &split);
            let want = &rec[field];
            st.check(field, json_eq(want, &got), || format!("{:?}: {}", esc(raw), first_json_diff(want, &got, "")));
        }
        for (name, (acting, opts)) in &engine_opts {
            if let Some(want) = rec["ud"].get(name) {
                let got = fe_ud.engine_text(raw, *acting, opts);
                let want = want.as_str().unwrap();
                st.check(&format!("user_dict.engine_text.{name}"), got == want, || {
                    format!("{:?}\n      python {:?}\n      rust   {:?}", esc(raw), esc(want), esc(&got))
                });
            }
        }
    }
    for rec in lines.iter().filter(|r| r["kind"] == "caption") {
        let text = rec["text"].as_str().unwrap();
        let (ids, mask) = fe.caption_tokens(text)?;
        let want_ids: Vec<i64> = rec["ids"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
        let want_mask: Vec<u8> = rec["mask"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u8).collect();
        st.check("caption.ids", ids == want_ids, || format!("{:?}", esc(text)));
        st.check("caption.mask", mask == want_mask, || format!("{:?}", esc(text)));
    }
    check_dict_ops(&mut st, &lines)?;
    // report
    println!("frontend-check: {} texts from {}", texts.len(), refs.display());
    let mut all_ok = true;
    for (name, f) in &st.fields {
        let mark = if f.ok == f.total { "ok " } else { "NG " };
        all_ok &= f.ok == f.total;
        println!("  {mark} {name:<34} {:>6} / {:<6}", f.ok, f.total);
    }
    for (name, f) in &st.fields {
        for s in &f.shown {
            println!("\n[{name}] {s}");
        }
    }
    let py = lines.iter().find(|r| r["kind"] == "timing");
    println!(
        "\ntiming (this build): load {load_ms:.0} ms, warm_up {warm_ms:.0} ms, engine_text {:.3} ms/line, tokens {:.3} ms/line (avg over the {} split configs)",
        1000.0 * t_engine / (timed * engine_opts.len()) as f64,
        1000.0 * t_tokens / (timed * splits.len()) as f64,
        splits.len()
    );
    if let Some(py) = py {
        println!(
            "timing (python):     engine_text {:.3} ms/line, tokens {:.3} ms/line",
            py["engine_text_ms"].as_f64().unwrap_or(0.0),
            py["tokens_ms"].as_f64().unwrap_or(0.0)
        );
    }
    println!("{}", if all_ok { "ALL IDENTICAL" } else { "MISMATCHES FOUND" });
    std::process::exit(if all_ok { 0 } else { 1 });
}

/// Replay the user dictionary API sequence on a fresh file and compare results, snapshots and file text.
fn check_dict_ops(st: &mut Stats, lines: &[Value]) -> anyhow::Result<()> {
    let ops: Vec<&Value> = lines.iter().filter(|r| r["kind"] == "dict_op").collect();
    if ops.is_empty() {
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("frontend-check-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("ops_dictionary.json");
    let _ = std::fs::remove_file(&path);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).ancestors().nth(4).unwrap().to_path_buf();
    let fe = Frontend::load(&config(&root, Some(path.clone())))?;
    // keys made by uuid4 differ: map Python's to Rust's
    let mut key_map: Vec<(String, String)> = Vec::new();
    let remap = |s: &str, map: &[(String, String)]| map.iter().fold(s.to_string(), |acc, (p, r)| acc.replace(p, r));
    for op in ops {
        let args = op["args"].as_array().unwrap();
        let kind = op["op"].as_str().unwrap();
        let result: anyhow::Result<Value> = match kind {
            "make_word" => {
                let s: Vec<&str> = args.iter().map(|a| a.as_str().unwrap()).collect();
                Frontend::make_word(s[0], s[1], s[2], s[3])
            }
            "put" => fe.user_dict_put(&args[0], args[1].as_str()).map(Value::String),
            "delete" => fe.user_dict_delete(args[0].as_str().unwrap()).map(|_| Value::Null),
            "import" => fe.user_dict_import(&args[0], args[1].as_bool().unwrap()).map(|_| Value::Null),
            _ => unreachable!(),
        };
        let label = format!("{kind} {}", serde_json::to_string(args)?);
        match (&result, op.get("ok")) {
            (Ok(got), Some(want)) => {
                if kind == "put" && args[1].is_null() {
                    key_map.push((want.as_str().unwrap().to_string(), got.as_str().unwrap().to_string()));
                    st.check("user_dict.result", got.as_str().is_some_and(|k| uuid::Uuid::parse_str(k).is_ok()), || label.clone());
                } else {
                    st.check("user_dict.result", json_eq(want, got), || format!("{label}: python {want} rust {got}"));
                }
            }
            (Err(e), None) => {
                let (kind_r, msg) = dict_err_json(e);
                let ok = op["err"].as_str() == Some(kind_r.as_str()) && op["msg"].as_str() == Some(msg.as_str());
                st.check("user_dict.result", ok, || format!("{label}: python {} {} rust {kind_r} {msg}", op["err"], op["msg"]));
            }
            (Ok(got), None) => st.check("user_dict.result", false, || format!("{label}: python {} {} rust ok {got}", op["err"], op["msg"])),
            (Err(e), Some(want)) => st.check("user_dict.result", false, || format!("{label}: python ok {want} rust error {e}")),
        }
        let want_snap: Value = serde_json::from_str(&remap(&op["snapshot"].to_string(), &key_map))?;
        let got_snap = fe.user_dict_snapshot();
        st.check("user_dict.snapshot", json_eq(&want_snap, &got_snap), || format!("{label}: {}", first_json_diff(&want_snap, &got_snap, "")));
        let want_file = op["file"].as_str().map(|s| remap(s, &key_map));
        let got_file = std::fs::read_to_string(&path).ok();
        st.check("user_dict.file", want_file == got_file, || format!("{label}:\n      python {want_file:?}\n      rust   {got_file:?}"));
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
