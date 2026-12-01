//! `fetch-trt <dir>`: download the TensorRT DLLs this engine needs, without pip and without keeping the wheel.
//!
//! NVIDIA publishes the Windows DLLs as the wheel `tensorrt_cu13_libs` on its own package index
//! (pypi.nvidia.com; the copy on pypi.org is only a stub that points there). The wheel is ~1.9 GB because it
//! holds every GPU generation, so the zip's directory is read with HTTP range requests and only the entries
//! this PC needs are downloaded and inflated straight into `<dir>`.
//! Each file is checked (size, crc32 from the zip, and a pinned sha256) before it replaces the target.
//!
//! Output (stdout, one line each): `PROGRESS <0-100> <text>`, then `DONE <total bytes>`; on failure
//! `ERROR <reason>` and a non-zero exit code.
use anyhow::{Context, Result, anyhow, bail};
use base64::Engine as _;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// The TensorRT release the headers in third_party and the plans are built for.
pub const TRT_VERSION: &str = "11.3.0.99";
const INDEX_URL: &str = "https://pypi.nvidia.com/tensorrt-cu13-libs/";
const WHEEL: &str = "tensorrt_cu13_libs-11.3.0.99-py3-none-win_amd64.whl";
/// sha256 (urlsafe base64, no padding) of each file as it is in the wheel. (The wheel's own RECORD is stale:
/// it lists the hashes from before NVIDIA signed the DLLs, so these were taken from the installed files.)
const HASHES: &[(&str, &str)] = &[
    ("nvinfer_11.dll", "-K86bQ6__jouHXo_aKI9Se4QhwhfMOFRB8FSQiheNYA"),
    ("nvinfer_builder_resource_ptx_11.dll", "TpK2qNC_0HveYMtgmtwoN_JO_qqM1yTecezFpjpjCOk"),
    ("nvinfer_builder_resource_sm100_11.dll", "bo8gewgfBE5IRPvIOVz-mfuT93GaHBqcUmH23eU-7-Q"),
    ("nvinfer_builder_resource_sm120_11.dll", "kJYR4C8XfFw572mQld2l7QOp0DMUpR_x6ZEbHjXwYHM"),
    ("nvinfer_builder_resource_sm75_11.dll", "sX6Vmt5SmTwU0BDHFL5b9i4mYAoRFIEHluq20Dy2m74"),
    ("nvinfer_builder_resource_sm80_11.dll", "Qex98CeOS75xrFkoyNu_MKpZ11tSQFyOEPXqn3XZChY"),
    ("nvinfer_builder_resource_sm86_11.dll", "Kml4Mgb9uDbXKmEmvYYi-JPFNz7F5TpBhWsESBxy3Pw"),
    ("nvinfer_builder_resource_sm89_11.dll", "77uqF2YGZo8EAsisxv_-YebLunzmhRVVCcDRd2ZAHXM"),
    ("nvinfer_builder_resource_sm90_11.dll", "RN_sKLIQCdI2GKQf-yD7iOVbFbjiY7EfKTlhvZoB150"),
    ("nvonnxparser_11.dll", "FQwILAkdo4hQKxWt9jAQJfIFUgCMyC2h1YZG9HEV4Ck"),
];

fn progress(pct: u64, text: &str) {
    println!("PROGRESS {} {}", pct.min(100), text);
    let _ = std::io::stdout().flush();
}

pub fn run(args: &[String]) -> i32 {
    match run_inner(args) {
        Ok(total) => {
            println!("DONE {total}");
            0
        }
        Err(e) => {
            let msg = format!("{e:#}").replace(['\r', '\n'], " ");
            println!("ERROR {msg}");
            1
        }
    }
}

fn agent() -> ureq::Agent {
    use std::time::Duration;
    ureq::Agent::config_builder()
        .tls_config(ureq::tls::TlsConfig::builder().provider(ureq::tls::TlsProvider::NativeTls).build())
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .user_agent("kataribe-rs fetch-trt")
        .build()
        .into()
}

/// Compute capability of GPU 0 through the CUDA driver; None when there is no usable GPU.
fn gpu_sm() -> Option<(i32, i32)> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let ctx = cudarc::driver::CudaContext::new(0).ok()?;
    Some((ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).ok()?,
          ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).ok()?))
}

/// The wheel's URL from the package index page (the link may carry #sha256=...).
fn wheel_url(agent: &ureq::Agent) -> Result<String> {
    let html = agent.get(INDEX_URL).call().map_err(|e| anyhow!("パッケージ一覧を取得できません（{e}）"))?
        .into_body().read_to_string().context("パッケージ一覧の読み込み")?;
    let pos = html.find(&format!("href=\"{WHEEL}")).ok_or_else(|| anyhow!("TensorRT {TRT_VERSION} の Windows 用ファイルが一覧にありません"))?;
    let rest = &html[pos + 6..];
    let href = &rest[..rest.find('"').unwrap_or(rest.len())];
    let file = href.split('#').next().unwrap_or(href);
    let base = INDEX_URL.trim_end_matches('/');
    Ok(if file.starts_with("http") { file.to_string() } else { format!("{base}/{file}") })
}

/// A byte range of the URL (`spec` like "100-199" or "-65536"), and the total size from Content-Range.
fn range(agent: &ureq::Agent, url: &str, spec: &str) -> Result<(Box<dyn Read>, Option<u64>)> {
    let resp = agent.get(url).header("Range", &format!("bytes={spec}")).call()
        .map_err(|e| anyhow!("ダウンロードに失敗しました（{e}）"))?;
    if resp.status().as_u16() != 206 {
        bail!("サーバーが部分取得に対応していません（HTTP {}）", resp.status().as_u16());
    }
    let total = resp.headers().get("content-range").and_then(|v| v.to_str().ok())
        .and_then(|s| s.rsplit('/').next()).and_then(|n| n.parse::<u64>().ok());
    Ok((Box::new(resp.into_body().into_reader()), total))
}

fn le16(b: &[u8], o: usize) -> usize { u16::from_le_bytes([b[o], b[o + 1]]) as usize }
fn le32(b: &[u8], o: usize) -> u64 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as u64 }

struct Entry {
    name: String,
    method: usize,
    comp: u64,
    size: u64,
    crc: u32,
    offset: u64,
}

fn read_directory(agent: &ureq::Agent, url: &str) -> Result<Vec<Entry>> {
    let (mut r, total) = range(agent, url, "-65536")?;
    let total = total.ok_or_else(|| anyhow!("ファイルの大きさが分かりません"))?;
    let mut tail = Vec::new();
    r.read_to_end(&mut tail)?;
    let eocd = tail.windows(4).rposition(|w| w == b"PK\x05\x06").ok_or_else(|| anyhow!("zip の終端が見つかりません"))?;
    let (n, cd_size, cd_off) = (le16(&tail, eocd + 10), le32(&tail, eocd + 12), le32(&tail, eocd + 16));
    if cd_size == 0xFFFF_FFFF || cd_off == 0xFFFF_FFFF || n == 0xFFFF {
        bail!("zip64 形式には未対応です");
    }
    let tail_start = total - tail.len() as u64;
    let cd = if cd_off >= tail_start {
        let s = (cd_off - tail_start) as usize;
        tail[s..s + cd_size as usize].to_vec()
    } else {
        let (mut r, _) = range(agent, url, &format!("{}-{}", cd_off, cd_off + cd_size - 1))?;
        let mut v = Vec::new();
        r.read_to_end(&mut v)?;
        v
    };
    let (mut o, mut out) = (0usize, Vec::new());
    for _ in 0..n {
        if cd.len() < o + 46 || &cd[o..o + 4] != b"PK\x01\x02" {
            bail!("zip アーカイブのファイル一覧が壊れています");
        }
        let (nl, el, cl) = (le16(&cd, o + 28), le16(&cd, o + 30), le16(&cd, o + 32));
        out.push(Entry {
            name: String::from_utf8_lossy(&cd[o + 46..o + 46 + nl]).into_owned(),
            method: le16(&cd, o + 10),
            crc: le32(&cd, o + 16) as u32,
            comp: le32(&cd, o + 20),
            size: le32(&cd, o + 24),
            offset: le32(&cd, o + 42),
        });
        o += 46 + nl + el + cl;
    }
    Ok(out)
}

struct Counting<R> {
    inner: R,
    n: u64,
}
impl<R: Read> Read for Counting<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let k = self.inner.read(buf)?;
        self.n += k as u64;
        Ok(k)
    }
}

/// Download one entry into `dest`, checking size, crc32 and sha256. `report` gets compressed bytes read so far.
fn extract(agent: &ureq::Agent, url: &str, e: &Entry, want_sha: &str, dest: &Path, report: &mut dyn FnMut(u64)) -> Result<()> {
    let (mut head, _) = range(agent, url, &format!("{}-{}", e.offset, e.offset + 29))?;
    let mut h = [0u8; 30];
    head.read_exact(&mut h)?;
    if &h[..4] != b"PK\x03\x04" {
        bail!("zip の中身の位置が不正です");
    }
    drop(head);
    let data = e.offset + 30 + le16(&h, 26) as u64 + le16(&h, 28) as u64;
    let (body, _) = range(agent, url, &format!("{}-{}", data, data + e.comp - 1))?;
    let mut counted = Counting { inner: body, n: 0 };
    let part = PathBuf::from(format!("{}.part", dest.display()));
    let mut file = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&part).with_context(|| part.display().to_string())?);
    let mut sha = Sha256::new();
    let mut crc = flate2::Crc::new();
    let mut written = 0u64;
    let mut buf = vec![0u8; 1 << 20];
    {
        let mut src: Box<dyn Read + '_> = match e.method {
            0 => Box::new((&mut counted).take(e.comp)),
            8 => Box::new(flate2::read::DeflateDecoder::new((&mut counted).take(e.comp))),
            m => bail!("未対応の圧縮方式です（{m}）"),
        };
        let mut last = 0u64;
        loop {
            let k = src.read(&mut buf).map_err(|e| anyhow!("通信が途切れました（{e}）"))?;
            if k == 0 {
                break;
            }
            sha.update(&buf[..k]);
            crc.update(&buf[..k]);
            file.write_all(&buf[..k])?;
            written += k as u64;
            if written - last >= 4 << 20 {
                last = written;
                report(written * e.comp / e.size.max(1));
            }
        }
    }
    file.flush()?;
    drop(file);
    let got = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(sha.finalize());
    if written != e.size || crc.sum() != e.crc || got != want_sha {
        if std::env::var_os("KATARIBE_DEBUG").is_some() {
            eprintln!("debug: written {written} size {} crc {:08x} want {:08x} sha {got} want {want_sha}", e.size, crc.sum(), e.crc);
        }
        let _ = std::fs::remove_file(&part);
        bail!("{} の検証に失敗しました（途中で切れたか、内容が違います）", e.name);
    }
    if dest.exists() {
        std::fs::remove_file(dest)?;
    }
    std::fs::rename(&part, dest)?;
    report(e.comp);
    Ok(())
}

fn file_matches(path: &Path, want_sha: &str) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else { return false };
    let mut sha = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    while let Ok(k) = f.read(&mut buf) {
        if k == 0 {
            return base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(sha.finalize()) == want_sha;
        }
        sha.update(&buf[..k]);
    }
    false
}

fn run_inner(args: &[String]) -> Result<u64> {
    let mut out: Option<PathBuf> = None;
    let mut sm_override: Option<String> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--sm" => sm_override = it.next().cloned(),
            _ => out = Some(PathBuf::from(a)),
        }
    }
    let out = out.ok_or_else(|| anyhow!("使い方: kataribe-rs fetch-trt <出力フォルダ> [--sm 86]"))?;
    std::fs::create_dir_all(&out).with_context(|| format!("{} を作れません", out.display()))?;

    progress(0, "GPU を調べています");
    let sm = sm_override.or_else(|| gpu_sm().map(|(a, b)| format!("{a}{b}")));
    let mut names = vec!["nvinfer_11.dll".to_string(), "nvonnxparser_11.dll".to_string(), "nvinfer_builder_resource_ptx_11.dll".to_string()];
    match &sm {
        Some(s) => progress(1, &format!("GPU は sm{s} です")),
        None => progress(1, "GPU を確認できないため、汎用ビルド用ファイルのみ取得します"),
    }

    let agent = agent();
    progress(2, "NVIDIA のパッケージ一覧を確認しています");
    let url = wheel_url(&agent)?;
    progress(3, "パッケージ内のファイル一覧を取得しています");
    let dir = read_directory(&agent, &url)?;
    if let Some(s) = &sm {
        let n = format!("nvinfer_builder_resource_sm{s}_11.dll");
        if dir.iter().any(|e| e.name.ends_with(&format!("/{n}"))) {
            names.push(n);
        } else {
            progress(3, &format!("sm{s} 専用のビルド用ファイルがないため、汎用ファイルを使用します"));
        }
    }
    let mut jobs = Vec::new();
    for n in &names {
        let e = dir.iter().find(|e| e.name.ends_with(&format!("/{n}"))).ok_or_else(|| anyhow!("{n} がパッケージに含まれていません"))?;
        let sha = HASHES.iter().find(|(k, _)| k == n).map(|(_, v)| *v).ok_or_else(|| anyhow!("{n} の検証値がありません"))?;
        jobs.push((e, sha, out.join(n)));
    }
    let all: u64 = jobs.iter().map(|(e, ..)| e.comp).sum();
    let mut before = 0u64;
    let mut total_bytes = 0u64;
    for (e, sha, dest) in &jobs {
        let file = dest.file_name().unwrap().to_string_lossy().into_owned();
        let pct = |bytes: u64| 5 + (90 * bytes / all.max(1));
        if file_matches(dest, sha) {
            progress(pct(before + e.comp), &format!("{file} は取得済みです"));
        } else {
            let mb = e.comp as f64 / 1048576.0;
            progress(pct(before), &format!("{file} を取得しています（約 {mb:.0} MB）"));
            let mut last_pct = 0u64;
            let mut attempt = 0;
            loop {
                attempt += 1;
                let r = extract(&agent, &url, e, sha, dest, &mut |done| {
                    let p = pct(before + done);
                    if p != last_pct {
                        last_pct = p;
                        progress(p, &format!("{file} を取得しています"));
                    }
                });
                match r {
                    Ok(()) => break,
                    Err(err) if attempt < 3 => progress(pct(before), &format!("{file} の取得を再試行しています（{err:#}）")),
                    Err(err) => return Err(err),
                }
            }
        }
        total_bytes += e.size;
        before += e.comp;
    }
    progress(100, "TensorRT の取得が終わりました");
    Ok(total_bytes)
}
