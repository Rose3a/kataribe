//! The v5 split dictionary, fetched from its own repository into .cache (wrapper/v5_split_dict.py).
//!
//! The main branch of https://github.com/Rose3a/irodori-v5-split-dict is the version being handed out. This engine
//! and the Python one share one copy: `.cache/irodori-v5-split-dict/` holds the file as received and state.json
//! (its ETag and sha256).
//!
//! - Whenever a v5 model is about to be loaded with the split on (engine start, a model or decoder switch, the split
//!   turned on), `look` asks in the background whether the published file differs from the copy. If it does, the file
//!   is received, checked and stored, and used by every line made from then on. An unchanged file is not sent.
//! - A line made in the meantime waits for the answer, up to `WAIT` from the start of the lookup (a server that does
//!   not answer must not hold up the engine). A dictionary that arrives later is used from the next lookup on.
//! - Without an answer the copy stays in use; without a copy nothing is split.
//! - HF_HUB_OFFLINE=1: no network access.
use super::catalog::sha256_hex;
use anyhow::{Context as _, Result, bail};
use kataribe_frontend::v5::{Splits, load_splits, parse_splits};
use serde_json::{Value, json};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const DICT_URL: &str = "https://raw.githubusercontent.com/Rose3a/irodori-v5-split-dict/main/v5_token_splits.tsv";
/// how long lines wait for a lookup, from its start
const WAIT: Duration = Duration::from_secs(5);
/// how long a lookup itself may take (a slow download still reaches .cache)
const TIMEOUT: Duration = Duration::from_secs(30);
const MAX_BYTES: u64 = 8 << 20;

/// The local copy under a cache folder.
pub fn copy_path(cache_dir: &Path) -> PathBuf {
    cache_dir.join("irodori-v5-split-dict").join("v5_token_splits.tsv")
}

pub struct Dictionary {
    path: PathBuf,
    url: String,
    wait: Duration,
    state: Mutex<State>,
    settled: Condvar,
}

#[derive(Default)]
struct State {
    /// what lines are cut with (None: the copy has not been read yet)
    in_use: Option<Arc<Splits>>,
    /// until when lines wait for the lookup that is running (None: nothing to wait for)
    pending: Option<Instant>,
    /// number of the newest lookup: an older one may no longer change `in_use`
    lookup: u64,
}

impl Dictionary {
    pub fn new(cache_dir: &Path) -> Self {
        Dictionary { path: copy_path(cache_dir), url: DICT_URL.into(), wait: WAIT, state: Mutex::default(), settled: Condvar::new() }
    }

    /// Ask in the background whether a newer dictionary is published.
    pub fn look(self: &Arc<Self>, log: impl Fn(String) + Send + 'static) {
        self.look_unless(offline(std::env::var("HF_HUB_OFFLINE").ok().as_deref()), log);
    }

    fn look_unless(self: &Arc<Self>, offline: bool, log: impl Fn(String) + Send + 'static) {
        let copy = self.read_copy(&log); // also picks up what an earlier lookup or the Python engine stored
        let number = {
            let mut st = self.state();
            if st.in_use.as_deref() != Some(&copy) {
                st.in_use = Some(Arc::new(copy.clone())); // the same words keep their Arc: the tokenizer made from it stays
            }
            st.lookup += 1;
            st.pending = (!offline).then(|| Instant::now() + self.wait);
            st.lookup
        };
        if offline {
            self.settled.notify_all();
            if copy.is_empty() {
                log(NO_DICTIONARY.into());
            }
            return;
        }
        let dict = self.clone();
        std::thread::spawn(move || {
            let newer = dict.update(&copy, &log);
            let mut st = dict.state();
            if st.lookup != number || st.pending.is_none() {
                return; // a newer lookup took over, or the lines gave up waiting: .cache has it for the next lookup
            }
            st.pending = None;
            let note = match newer.filter(|new| *new != copy) {
                Some(new) => {
                    let done = if copy.is_empty() { "取得" } else { "更新" };
                    let note = format!("v5 の分け方辞書を{done}しました（{} 語）", new.len());
                    st.in_use = Some(Arc::new(new));
                    note
                }
                None if copy.is_empty() => NO_DICTIONARY.into(),
                None => String::new(),
            };
            drop(st);
            dict.settled.notify_all();
            if !note.is_empty() {
                log(note);
            }
        });
    }

    /// The dictionary to cut the next line with. Waits for a lookup that is still running.
    pub fn current(&self, log: impl Fn(String)) -> Arc<Splits> {
        let mut st = self.state();
        while let Some(give_up_at) = st.pending {
            let left = give_up_at.saturating_duration_since(Instant::now());
            if left.is_zero() {
                st.pending = None;
                log(format!("v5 の分け方辞書の確認に {} 秒たっても返事がないので、待たずに続けます", self.wait.as_secs()));
                if st.in_use.as_ref().is_none_or(|s| s.is_empty()) {
                    log(NO_DICTIONARY.into());
                }
                break;
            }
            st = self.settled.wait_timeout(st, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        st.in_use.get_or_insert_with(|| Arc::new(self.read_copy(&log))).clone()
    }

    /// How many words are in use, for the settings screen. Does not wait.
    pub fn words(&self) -> usize {
        self.state().in_use.get_or_insert_with(|| Arc::new(self.read_copy(&|_| {}))).len()
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The words of the copy; none when it is missing or cannot be read.
    fn read_copy(&self, log: &impl Fn(String)) -> Splits {
        load_splits(&self.path).unwrap_or_else(|e| {
            log(format!("手元の v5 の分け方辞書を読めません: {e:#}"));
            Splits::new()
        })
    }

    /// Receive the published dictionary into .cache. None when it is the copy, or when that failed.
    fn update(&self, copy: &Splits, log: &impl Fn(String)) -> Option<Splits> {
        let mut newer = None;
        if let Err(e) = self.receive(copy, &mut newer) {
            log(format!("v5 の分け方辞書を更新できませんでした: {e:#}")); // the model loads and lines are made all the same
        }
        newer
    }

    /// `newer` is set as soon as the file is known to be good: lines can use it even if storing it fails.
    fn receive(&self, copy: &Splits, newer: &mut Option<Splits>) -> Result<()> {
        let state_path = self.path.with_file_name("state.json");
        let state: Value = std::fs::read(&state_path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        // ask "has it changed?" only about a file still as received; a lost, broken or edited one is fetched again
        let intact = !copy.is_empty() && std::fs::read(&self.path).is_ok_and(|b| state["sha256"] == sha256_hex(&b));
        let Some((body, etag)) = fetch(&self.url, state["etag"].as_str().filter(|_| intact))? else { return Ok(()) };
        let text = std::str::from_utf8(&body).context("UTF-8 で読めません")?;
        *newer = Some(parse_splits(text, "v5_token_splits.tsv")?);
        write(&self.path, &body)?;
        write(&state_path, &serde_json::to_vec_pretty(&json!({"etag": etag, "sha256": sha256_hex(&body)}))?)
    }
}

const NO_DICTIONARY: &str = "v5 の分け方辞書がありません。語を分けずに合成します";

/// huggingface_hub's reading of HF_HUB_OFFLINE
fn offline(value: Option<&str>) -> bool {
    matches!(value.unwrap_or("").trim().to_ascii_uppercase().as_str(), "1" | "ON" | "YES" | "TRUE")
}

/// (the file, its ETag), or None while the version with `etag` is still the published one.
fn fetch(url: &str, etag: Option<&str>) -> Result<Option<(Vec<u8>, Option<String>)>> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(ureq::tls::TlsConfig::builder().provider(ureq::tls::TlsProvider::NativeTls).build())
        .timeout_global(Some(TIMEOUT))
        .user_agent("kataribe")
        .build()
        .into();
    let mut request = agent.get(url).header("Accept-Encoding", "gzip");
    if let Some(etag) = etag {
        request = request.header("If-None-Match", etag);
    }
    let response = request.call()?; // 4xx and 5xx are errors
    match response.status().as_u16() {
        200 => {}
        304 if etag.is_some() => return Ok(None),
        status => bail!("HTTP {status}"),
    }
    let header = |name: &str| response.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_string);
    let (new_etag, encoding) = (header("etag"), header("content-encoding"));
    let mut body = response.into_body().into_with_config().limit(MAX_BYTES).read_to_vec()?;
    if encoding.is_some_and(|e| e.eq_ignore_ascii_case("gzip")) {
        let mut plain = Vec::new();
        flate2::read::GzDecoder::new(&body[..]).take(MAX_BYTES + 1).read_to_end(&mut plain)?;
        if plain.len() as u64 > MAX_BYTES {
            bail!("大きすぎます");
        }
        body = plain;
    }
    Ok(Some((body, new_etag)))
}

/// Replace the file in one step: another process may be reading it, and this one may end half-way.
fn write(path: &Path, data: &[u8]) -> Result<()> {
    static WRITES: AtomicU64 = AtomicU64::new(0);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let part = path.with_file_name(format!("{name}.{}-{}.tmp", std::process::id(), WRITES.fetch_add(1, Ordering::Relaxed)));
    std::fs::write(&part, data).and_then(|()| std::fs::rename(&part, path)).map_err(|e| {
        let _ = std::fs::remove_file(&part);
        anyhow::Error::from(e).context(format!("{} に書けません", path.display()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    const OLD: &str = "# 語\t分け方\n源泉徴収票\t源泉|徴収|票\n松本人志\t松本|人|志\n";
    const NEW: &str = "# 語\t分け方\n源泉徴収票\t源泉|徴収|票\n松本人志\t松本|人|志\n事業年度\t事業|年度\n";

    /// A web site on this PC. `asked` lists the If-None-Match of each request ("" when it had none).
    struct Site {
        url: String,
        asked: Arc<Mutex<Vec<String>>>,
    }

    /// `answer(n)` makes the raw reply to the n-th request.
    fn site(answer: impl Fn(usize) -> Vec<u8> + Send + Sync + 'static) -> Site {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v5_token_splits.tsv", listener.local_addr().unwrap());
        let (asked, answer) = (Arc::new(Mutex::new(Vec::new())), Arc::new(answer));
        let seen = asked.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let (seen, answer) = (seen.clone(), answer.clone());
                std::thread::spawn(move || {
                    let mut stream = stream.unwrap();
                    let (mut reader, mut etag) = (BufReader::new(stream.try_clone().unwrap()), String::new());
                    for line in reader.by_ref().lines().map_while(Result::ok).take_while(|l| !l.is_empty()) {
                        if let Some((_, value)) = line.split_once(": ").filter(|(name, _)| name.eq_ignore_ascii_case("if-none-match")) {
                            etag = value.into();
                        }
                    }
                    let n = {
                        let mut seen = seen.lock().unwrap();
                        seen.push(etag);
                        seen.len() - 1
                    };
                    let _ = stream.write_all(&answer(n));
                });
            }
        });
        Site { url, asked }
    }

    fn reply(status: &str, headers: &str, body: &[u8]) -> Vec<u8> {
        [format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\n{headers}\r\n", body.len()).as_bytes(), body].concat()
    }

    fn gzip(body: &[u8]) -> Vec<u8> {
        let mut w = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        w.write_all(body).unwrap();
        w.finish().unwrap()
    }

    /// A dictionary in a folder of its own, and what it logged.
    struct Case {
        dict: Arc<Dictionary>,
        log: Arc<Mutex<Vec<String>>>,
    }

    impl Case {
        fn new(url: &str, wait: Duration) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!("kataribe-v5-dict-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
            Case { dict: Arc::new(Dictionary { url: url.into(), wait, ..Dictionary::new(&dir) }), log: Arc::default() }
        }

        fn look(&self) {
            let log = self.log.clone();
            self.dict.look_unless(false, move |m| log.lock().unwrap().push(m));
        }

        fn current(&self) -> Arc<Splits> {
            self.dict.current(|m| self.log.lock().unwrap().push(m))
        }

        /// The log since the last call. The lookup writes its line just after it lets the lines go on.
        fn logged(&self) -> String {
            std::thread::sleep(Duration::from_millis(50));
            std::mem::take(&mut *self.log.lock().unwrap()).join(" / ")
        }

        fn stored(&self) -> (String, Value) {
            let state = std::fs::read(self.dict.path.with_file_name("state.json")).unwrap();
            (std::fs::read_to_string(&self.dict.path).unwrap(), serde_json::from_slice(&state).unwrap())
        }
    }

    impl Drop for Case {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(self.dict.path.parent().unwrap().parent().unwrap());
        }
    }

    fn words(text: &str) -> Splits {
        parse_splits(text, "test").unwrap()
    }

    #[test]
    fn lines_wait_for_the_first_dictionary_and_an_unchanged_one_is_not_sent_again() {
        let site = site(|n| {
            std::thread::sleep(Duration::from_millis(150));
            if n == 0 { reply("200 OK", "ETag: \"v1\"\r\n", OLD.as_bytes()) } else { b"HTTP/1.1 304 Not Modified\r\nETag: \"v1\"\r\n\r\n".to_vec() }
        });
        let case = Case::new(&site.url, WAIT);
        case.look();
        let first = std::thread::scope(|s| {
            let lines: Vec<_> = (0..3).map(|_| s.spawn(|| case.current())).collect();
            lines.into_iter().map(|l| l.join().unwrap()).collect::<Vec<_>>()
        });
        assert!(first.iter().all(|d| **d == words(OLD)));
        assert_eq!((case.dict.words(), case.logged().as_str()), (2, "v5 の分け方辞書を取得しました（2 語）"));
        assert_eq!(case.stored(), (OLD.into(), json!({"etag": "\"v1\"", "sha256": sha256_hex(OLD.as_bytes())})));

        case.look();
        assert!(Arc::ptr_eq(&case.current(), &first[0])); // the tokenizer made with it can stay
        assert_eq!(case.logged(), "");
        assert_eq!(*site.asked.lock().unwrap(), ["", "\"v1\""]);
    }

    #[test]
    fn a_newer_dictionary_is_used_from_the_lookup_that_finds_it() {
        let site = site(|n| if n == 0 { reply("200 OK", "ETag: \"v1\"\r\n", OLD.as_bytes()) } else {
            reply("200 OK", "ETag: W/\"v2\"\r\nContent-Encoding: gzip\r\n", &gzip(NEW.as_bytes()))
        });
        let case = Case::new(&site.url, WAIT);
        case.look();
        let old = case.current();
        case.logged();
        case.look();
        assert_eq!(*case.current(), words(NEW));
        assert_eq!(*old, words(OLD)); // a line that is being made keeps the one it took
        assert_eq!((case.dict.words(), case.logged().as_str()), (3, "v5 の分け方辞書を更新しました（3 語）"));
        assert_eq!(case.stored(), (NEW.into(), json!({"etag": "W/\"v2\"", "sha256": sha256_hex(NEW.as_bytes())})));
    }

    #[test]
    fn a_copy_that_is_not_as_received_is_fetched_again() {
        let site = site(|_| reply("200 OK", "ETag: \"v1\"\r\n", OLD.as_bytes()));
        let case = Case::new(&site.url, WAIT);
        case.look();
        case.current();
        for damage in ["源泉徴収票\t源泉徴収|票\n", "壊れた\n", ""] {
            std::fs::write(&case.dict.path, damage).unwrap();
            case.look();
            assert_eq!(*case.current(), words(OLD), "{damage:?}");
            assert_eq!(case.stored().0, OLD);
        }
        std::fs::remove_file(&case.dict.path).unwrap();
        case.look();
        assert_eq!(*case.current(), words(OLD));
        assert_eq!(*site.asked.lock().unwrap(), ["", "", "", "", ""]);
    }

    #[test]
    fn an_answer_that_is_no_dictionary_leaves_the_copy_in_use() {
        let whole = reply("200 OK", "", NEW.as_bytes());
        let zipped = reply("200 OK", "Content-Encoding: gzip\r\n", &gzip(NEW.as_bytes()));
        let short = gzip(NEW.as_bytes());
        let bad = [
            reply("404 Not Found", "", b"404: Not Found"),
            reply("500 Internal Server Error", "", b""),
            b"HTTP/1.1 304 Not Modified\r\n\r\n".to_vec(), // the copy below has no ETag: nothing was asked about
            reply("200 OK", "", b"<html>sign in</html>"),
            reply("200 OK", "", b""),
            reply("200 OK", "", "# だけ\n".as_bytes()),
            reply("200 OK", "", &[NEW.as_bytes(), b"\xff\xfe\t\xff|\xfe\n"].concat()),
            whole[..whole.len() - 20].to_vec(),
            zipped[..zipped.len() - 20].to_vec(),
            reply("200 OK", "Content-Encoding: gzip\r\n", &short[..short.len() - 9]),
            reply("200 OK", "Content-Encoding: gzip\r\n", NEW.as_bytes()),
            Vec::new(),
        ];
        let count = bad.len();
        let site = site(move |n| bad[n].clone());
        let case = Case::new(&site.url, WAIT);
        std::fs::create_dir_all(case.dict.path.parent().unwrap()).unwrap();
        std::fs::write(&case.dict.path, OLD).unwrap();
        for n in 0..count {
            case.look();
            assert_eq!(*case.current(), words(OLD), "answer {n}");
            let log = case.logged();
            assert!(log.starts_with("v5 の分け方辞書を更新できませんでした: ") && !log.contains(" / "), "answer {n}: {log}");
            assert_eq!(std::fs::read_to_string(&case.dict.path).unwrap(), OLD, "answer {n}");
        }
        assert_eq!(std::fs::read_dir(case.dict.path.parent().unwrap()).unwrap().count(), 1); // no leftovers
    }

    #[test]
    fn a_site_that_does_not_answer_does_not_hold_up_the_lines() {
        let site = site(|_| {
            std::thread::sleep(Duration::from_millis(700));
            reply("200 OK", "ETag: \"v2\"\r\n", NEW.as_bytes())
        });
        let case = Case::new(&site.url, Duration::from_millis(200));
        std::fs::create_dir_all(case.dict.path.parent().unwrap()).unwrap();
        std::fs::write(&case.dict.path, OLD).unwrap();
        let started = Instant::now();
        case.look();
        assert!(started.elapsed() < Duration::from_millis(100));
        assert_eq!(*case.current(), words(OLD));
        assert!((200..600).contains(&started.elapsed().as_millis()), "{:?}", started.elapsed());
        assert!(case.logged().contains("待たずに続けます"));
        // it arrives in the end: not used now, but by the next lookup, whatever that one finds
        while std::fs::read_to_string(&case.dict.path).unwrap() != NEW {
            assert!(started.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!((case.logged().as_str(), &*case.current()), ("", &words(OLD)));
        case.dict.look_unless(true, |_| {});
        assert_eq!(*case.current(), words(NEW));
    }

    #[test]
    fn of_two_lookups_at_once_the_newer_one_counts() {
        // the older one is answered first, then last
        for (older, newer) in [(200, 500), (500, 0)] {
            let site = site(move |n| {
                std::thread::sleep(Duration::from_millis(if n == 0 { older } else { newer }));
                reply("200 OK", "", if n == 0 { OLD } else { NEW }.as_bytes())
            });
            let case = Case::new(&site.url, WAIT);
            case.look();
            while site.asked.lock().unwrap().is_empty() {
                std::thread::sleep(Duration::from_millis(5));
            }
            case.look();
            assert_eq!(*case.current(), words(NEW), "answers after {older} and {newer} ms");
            std::thread::sleep(Duration::from_millis(600));
            assert_eq!(*case.current(), words(NEW), "answers after {older} and {newer} ms");
            assert_eq!(case.logged(), "v5 の分け方辞書を取得しました（3 語）");
        }
    }

    #[test]
    fn without_a_dictionary_the_lines_go_on_uncut() {
        let nobody = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap(); // closed again
        let case = Case::new(&format!("http://{nobody}/"), WAIT);
        case.look();
        assert!(case.current().is_empty());
        let log = case.logged();
        assert!(log.contains("更新できませんでした") && log.ends_with(NO_DICTIONARY), "{log}");
        assert_eq!(case.dict.words(), 0);
    }

    #[test]
    fn offline_asks_nobody() {
        let site = site(|_| reply("200 OK", "", NEW.as_bytes()));
        let case = Case::new(&site.url, WAIT);
        let log = case.log.clone();
        case.dict.look_unless(true, move |m| log.lock().unwrap().push(m));
        assert!(case.current().is_empty());
        assert_eq!(case.logged(), NO_DICTIONARY);
        assert!(site.asked.lock().unwrap().is_empty());
        for (value, expected) in [(None, false), (Some(""), false), (Some("0"), false), (Some("1"), true), (Some(" true "), true), (Some("on"), true)] {
            assert_eq!(offline(value), expected, "{value:?}");
        }
    }

    #[test]
    fn before_any_lookup_the_copy_is_used() {
        let case = Case::new("http://127.0.0.1:9/", WAIT);
        std::fs::create_dir_all(case.dict.path.parent().unwrap()).unwrap();
        std::fs::write(&case.dict.path, OLD).unwrap();
        assert_eq!(case.dict.words(), 2);
        assert_eq!(*case.current(), words(OLD));
        assert_eq!(case.logged(), "");
    }
}
