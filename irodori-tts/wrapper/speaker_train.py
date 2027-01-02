"""話者学習: 音声（とセリフのテキスト）から、話者埋め込み（.speaker.safetensors、既定 64 トークン）を作る。

調べたことと数字は work/speaker_ft/NOTES.md（git 管理外）。要点:
- ベースモデル（v4.1 Small / v5 Small）は全部凍結し、話者埋め込みトークンだけを学習する。成果物は話者ファイル 1 個で、
  PyTorch でも TensorRT でもそのまま使える（plan の作り直し不要）。
- 初期値は話者エンコーダ（ゼロショット）の出力から作る。
  - kmeans（既定）: 参照音声ごとの speaker_norm 出力から Token #0 = 全体平均、残りをノルム保存 K-Means で抽出
    （重心平均によるノルム縮小を speaker_norm 本来の L2 スケールへ復元）。既定 64 トークン・lr=1e-3・80 ステップで安定収束。
  - avg（従来方式）: 最大 60 秒を連結して区間平均（adaptive_avg_pool1d）。16 トークンと組み合わせると平均化されて抑揚が控えめになる。
- 時間予測器（= 話速）が見る話者の情報は 1 個目のトークンだけ。speed=learn（既定）では時間予測の誤差も
  話者トークンに流して、キャラの話速を覚えさせる。speed=keep は 1 個目を初期値のまま固定（話速はゼロショット相当）。
  何もしない（元の話者学習）と、1 個目が RF の誤差だけで動いて話速が崩れる（ゆっくりのキャラが速くなる）。
- VRAM: 重みは bf16、テキストエンコーダは前計算して GPU から下ろし、勾配チェックポイントを使う。バッチ 16 でも約 2GB。
  マスク付き attention はアプリの cuDNN 優先だと逆伝播が 7 倍遅いので、学習では efficient attention にする。
- CPU でも動く（fp32。bf16 命令の無い CPU で bf16 は極端に遅い）。

流れ: 音声を集める → テキストが無いものを Haas-ja-v1.5 で書き起こす（asr_timeline.py、win-triton が使えれば GPU・それ以外は CPU、結果はキャッシュ）→ 前後の無音を詰めて
DACVAE で符号化 → 学習 → 話者フォルダに保存。進捗は標準出力に JSON 1 行ずつ（エンジンの speaker_train_job.py が読む）。

    python speaker_train.py --name <話者の名前> --data <音声のフォルダ> [--base <モデル>] [--tokens 64] [--init-mode kmeans|avg] [--steps 80]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOX_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3"}
FPS = 25.0
MAX_TEXT_LEN = 256
MIN_SECONDS = 1.0
MAX_FRAMES = 750  # 30 秒（ベースの学習と同じ上限）
TRIM_PAD_SECONDS = 0.05
DEFAULT_BASE_REPO = "Aratako/Irodori-TTS-v5-Small"  # ベースモデルの既定
DEFAULT_STEPS = 80
DEFAULT_LR = 0.001
DEFAULT_LR_SCHEDULE = "cosine"
DEFAULT_WARMUP = 8
DEFAULT_KEEP = "best"
DEFAULT_DUR_WEIGHT = 1.0
DEFAULT_TOKENS = 64
DEFAULT_INIT_MODE = "kmeans"
LR_SCHEDULES = ("constant", "cosine")
INIT_MODES = ("kmeans", "avg")
# 検証: 学習に使わない音声を少し取り分け、決まった t と雑音で loss を測る（学習の loss は t が毎回違うので揺れが大きい）。
# 本数が少ないときは取り分けない（学習の音声を減らさない）
DEFAULT_VAL_FRAC = 0.05
VAL_MIN_CLIPS = 4
VAL_MAX_CLIPS = 32  # 32 本 × 4 点で 1 回およそ 1 秒（GPU）。500 ステップ・20 回で学習時間の 1 割ほど
VAL_MIN_TOTAL = 24
VAL_T_POINTS = 4  # 学習の t の分布（logit-normal）を 4 等分した各区間の真ん中
KEEP_CHOICES = ("last", "best")
INIT_REF_SECONDS = 60.0
INIT_KMEANS_SECONDS_GPU = 7200.0  # GPU 時は最大 120 分まで全クリップから K-Means クラスタを作る
INIT_KMEANS_SECONDS_CPU = 180.0   # CPU 時はエンコード負荷を抑えるため最大 3 分
KMEANS_ITERS = 45
TOKENS = DEFAULT_TOKENS
SPEAKER_SUBDIR = "学習した話者"
TRAIN_META_SUFFIX = ".train.json"
CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"
# 付属テキストと書き起こしの読みがこれ以上違えば、付属テキストは音声と合っていないとみなして書き起こしを使う。
# 短い相槌（「はあ」「えぇ…」）は書き起こしの方が当てにならないので、付属テキストがこの文字数未満なら置き換えない
MISMATCH_THRESHOLD = 0.35
MISMATCH_MIN_CHARS = 6
ASR_MAX_WORKERS = 8  # 書き起こしを同時に読む本数の上限（既定は論理 CPU の半分）
GB = 2 ** 30

TAG_RE = re.compile(r"<[^>]{1,80}>")
BRANCH_RE = re.compile(r"\{[A-Za-z]#")
WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def emit(event: str, **payload) -> None:
    print(json.dumps({"event": event, **payload}, ensure_ascii=False), flush=True)


def progress(stage: str, percent: float, message: str = "", **extra) -> None:
    emit("progress", stage=stage, percent=round(float(percent), 1), message=message, **extra)


class TrainError(RuntimeError):
    """利用者に見せるエラー（日本語の説明）。"""


# ---------------------------------------------------------------- 名前・パス

def validate_name(name: str) -> str:
    name = (name or "").strip()
    if (not 1 <= len(name) <= 32 or re.search(r'[\\/:*?"<>|.\x00-\x1f]', name)
            or name.upper().split(" ")[0] in WINDOWS_RESERVED):
        raise TrainError('名前は1〜32文字で、\\ / : * ? " < > | . は使えません')
    return name


# 学習の設定で選べる範囲（エディタの入力欄とエンジンの確かめにも使う）。(下限, 上限, 名前)
LIMITS = {
    "tokens": (1, 64, "トークン数"),
    "steps": (0, 5000, "ステップ数"),
    "lr": (1e-5, 1.0, "学習率"),
    "warmup": (0, 2000, "ウォームアップ"),
    "batch": (0, 64, "バッチ"),
    "dur_weight": (0.0, 10.0, "時間予測の重み"),
    "val_frac": (0.0, 0.3, "検証に回す割合"),
    "val_every": (0, 5000, "検証の間隔"),
    "seed": (0, 2 ** 31 - 1, "シード"),
}


def check_settings(args) -> None:
    """学習の設定が範囲内か。外れていれば TrainError（日本語の説明）。"""
    for key, (lo, hi, label) in LIMITS.items():
        if not hasattr(args, key):
            if key == "tokens":
                value = DEFAULT_TOKENS
            else:
                raise TrainError(f"{label}が指定されていません")
        else:
            value = getattr(args, key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise TrainError(f"{label}が数ではありません: {value!r}")
        if isinstance(lo, int) and not isinstance(value, int):
            raise TrainError(f"{label}は整数です: {value!r}")
        if not lo <= value <= hi:
            raise TrainError(f"{label}は {lo:g}〜{hi:g} です（{value:g}）")
    if args.steps > 0 and args.warmup >= args.steps:
        raise TrainError(f"ウォームアップ（{args.warmup}）はステップ数（{args.steps}）より小さくしてください")
    if args.lr_schedule not in LR_SCHEDULES:
        raise TrainError(f"学習率の変え方は {' / '.join(LR_SCHEDULES)} です")
    if args.keep not in KEEP_CHOICES:
        raise TrainError(f"保存する話者は {' / '.join(KEEP_CHOICES)} です")
    init_mode = getattr(args, "init_mode", DEFAULT_INIT_MODE)
    if init_mode not in INIT_MODES:
        raise TrainError(f"初期値の作り方は {' / '.join(INIT_MODES)} です")


def speaker_root() -> Path:
    return Path(os.environ.get("IRODORI_EMBED_DIR", str(BOX_ROOT / "speakers")))


def output_paths(name: str, generation: str = "v4") -> tuple[Path, Path]:
    folder = speaker_root() / SPEAKER_SUBDIR / name
    gen_tag = ".v5" if generation == "v5" else ""
    return folder / f"{name}{gen_tag}.speaker.safetensors", folder / f"{name}{gen_tag}{TRAIN_META_SUFFIX}"


def is_v5_checkpoint_config(config: dict | None) -> bool:
    return isinstance(config, dict) and "prefix_dim" in config


def default_base_model() -> str:
    """ベースモデルを指定しないときに使うもの（v5 Small）。手元にあればそのファイル、無ければ取得する repo id。"""
    return next((m["path"] for m in list_base_models() if m["label"] == DEFAULT_BASE_REPO), DEFAULT_BASE_REPO)


def checkpoint_generation_for_spec(spec: str | None) -> str:
    """ベースモデル指定（ローカルパスまたは HF repo id）から世代 ('v5'/'v4') を推定する。"""
    if not spec:
        return "v5"  # default_base_model
    path = Path(spec).expanduser()
    if path.is_file():
        try:
            return "v5" if is_v5_checkpoint_config(checkpoint_config(path)) else "v4"
        except (OSError, ValueError):
            pass
    if "v5" in str(spec).lower():
        return "v5"
    return "v4"


# ---------------------------------------------------------------- テキスト

def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp932"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def clean_text(text: str) -> tuple[str, bool]:
    """(整えた文, 信用できるか)。色などのタグを外し、改行はつなぐ。{M#…}{F#…} のような分岐の書式は信用しない。"""
    unreliable = bool(BRANCH_RE.search(text))
    text = TAG_RE.sub("", text)
    text = "".join(line.strip() for line in text.splitlines() if line.strip())
    text = re.sub(r"\s+", " ", text).strip()
    return text, not unreliable


def has_words(text: str) -> bool:
    return len(re.sub(r"[\W_…ー〜~]", "", text)) >= 2


_TAGGER = None


def reading_key(text: str) -> str:
    """比べるための読み。fugashi（unidic-lite）があれば読み（カナ）、無ければ表記をひらがなにそろえたもの。"""
    global _TAGGER
    text = unicodedata.normalize("NFKC", text)
    if _TAGGER is None:
        try:
            import fugashi
            _TAGGER = fugashi.Tagger()
        except Exception:  # noqa: BLE001 - 無ければ表記で比べる
            _TAGGER = False
    if _TAGGER:
        parts = []
        for w in _TAGGER(text):
            kana = getattr(w.feature, "kana", None)
            parts.append(kana if kana and kana != "*" else w.surface)
        text = "".join(parts)
    text = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)
    return re.sub(r"[\W_ー]", "", text).lower()


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def mismatch(ref: str, hyp: str) -> float:
    a, b = reading_key(ref), reading_key(hyp)
    if not a:
        return 1.0
    return edit_distance(a, b) / len(a)


# ---------------------------------------------------------------- 音声を集める

def parse_list_files(folder: Path) -> dict[str, str]:
    """Style-Bert-VITS2 の esd.list のような「ファイル|...|テキスト」の一覧（*.list）を、ファイル名（拡張子なし）→ 文に。"""
    texts: dict[str, str] = {}
    for lst in folder.rglob("*.list"):
        for line in read_text(lst).splitlines():
            parts = line.strip().split("|")
            if len(parts) >= 2 and parts[0]:
                texts[Path(parts[0].replace("\\", "/")).stem] = parts[-1]
    return texts


def scan(folder: Path) -> list[dict]:
    import soundfile as sf

    if not folder.is_dir():
        raise TrainError(f"フォルダが見つかりません: {folder}")
    listed = parse_list_files(folder)
    items = []
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in AUDIO_EXTS and p.is_file()):
        try:
            info = sf.info(str(path))
            seconds = float(info.frames) / float(info.samplerate)
        except Exception:  # noqa: BLE001 - 読めない音声は飛ばす
            items.append({"wav": str(path), "skip": "unreadable"})
            continue
        txt = path.with_suffix(".txt")
        raw = read_text(txt) if txt.is_file() else listed.get(path.stem)
        item = {"wav": str(path), "seconds": seconds, "text": None, "text_source": None}
        if raw is not None:
            text, reliable = clean_text(raw)
            if text and has_words(text):
                item.update(text=text, text_source="file" if reliable else "file_unreliable")
        items.append(item)
    if not items:
        raise TrainError(f"音声ファイル（{', '.join(sorted(AUDIO_EXTS))}）が見つかりません: {folder}")
    return items


# ---------------------------------------------------------------- 書き起こし（Haas-ja）

def asr_model(pct: float, device: str = "auto"):
    """Haas-ja-v1.5（CUDA + win-triton、使えなければ ONNX int8 CPU）。無ければ取得する（約 682MB、初回だけ）。"""
    import asr_timeline

    want_triton = False
    if device == "cuda":
        try:
            import triton_asr
            want_triton = triton_asr.supported()
        except Exception:  # noqa: BLE001
            want_triton = False
    if not want_triton:
        try:
            import onnxruntime  # noqa: F401
        except ImportError as exc:
            raise TrainError(asr_timeline.asr_package_error()) from exc
    if not asr_timeline.model_ready():
        progress("transcribe", pct, "書き起こしのモデル（Haas-ja-v1.5、約 682MB）を取得しています")
        try:
            asr_timeline._fetch(asr_timeline.MODEL_DIR, asr_timeline.ASR_FILES)
        except Exception as exc:  # noqa: BLE001 - 通信・容量など。理由を添えて見せる
            raise TrainError(f"書き起こしのモデル（Haas-ja-v1.5）を取得できませんでした: {exc}") from exc
    # 1 本を速くするより、CPU では 1 スレッドずつで何本も並べて読む方が全体では速い
    return asr_timeline.AsrTimeline(threads=1, use_triton=True if want_triton else False)


def read_asr_audio(path: str):
    """音声ファイル → 16kHz モノラル float32。"""
    import asr_timeline
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    return asr_timeline.resample(wav.mean(axis=1), sr, asr_timeline.SAMPLE_RATE)


def transcribe(items: list[dict], pct: tuple[float, float], device: str = "auto",
               work: Path | None = None) -> None:
    """各音声の書き起こしを it["hyp"] に入れる。読めない音声は空にして続ける。"""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache_path = (work / "asr_cache.json") if work is not None else None
    asr_cache: dict[str, str] = {}
    if cache_path is not None and cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                asr_cache = {str(k): str(v) for k, v in loaded.items()}
        except (OSError, ValueError):
            asr_cache = {}
    item_keys: dict[int, str | None] = {}
    missing = []
    for it in items:
        k = None
        if cache_path is not None:
            try:
                k = file_key(it["wav"])
            except OSError:
                k = None
        item_keys[id(it)] = k
        if k is not None and k in asr_cache:
            it["hyp"] = asr_cache[k]
        else:
            missing.append(it)
    if not missing:
        progress("transcribe", pct[1], f"書き起こしキャッシュを再利用（{len(items)} 本）")
        return

    asr = asr_model(pct[0], device=device)
    progress("transcribe", pct[0], "書き起こしのモデルを読み込んでいます")
    asr._ensure()

    def load_audio(item: dict):
        try:
            return read_asr_audio(item["wav"])
        except Exception:  # noqa: BLE001
            return None

    def save_cache() -> None:
        if cache_path is None:
            return
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(asr_cache, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, cache_path)
        except OSError:
            pass

    try:
        if getattr(asr, "using_triton", False):
            progress("transcribe", pct[0], "書き起こし（win-triton / GPU）")
            total = len(missing)
            prefetch = 12
            with ThreadPoolExecutor(max_workers=2) as loader:
                window = deque()
                it_iter = iter(missing)
                for _ in range(min(prefetch, total)):
                    nxt = next(it_iter)
                    window.append((nxt, loader.submit(load_audio, nxt)))
                done = 0
                while window:
                    item, fut = window.popleft()
                    nxt = next(it_iter, None)
                    if nxt is not None:
                        window.append((nxt, loader.submit(load_audio, nxt)))
                    audio = fut.result()
                    hyp = "" if audio is None else asr.transcribe(audio)["text"]
                    item["hyp"] = hyp
                    key = item_keys.get(id(item))
                    if key is not None:
                        asr_cache[key] = hyp
                    done += 1
                    if done % 10 == 0 or done == total:
                        progress("transcribe", pct[0] + (pct[1] - pct[0]) * done / total,
                                 f"書き起こし {done}/{total}")
            return

        def one(item: dict) -> str:
            audio = load_audio(item)
            return "" if audio is None else asr.transcribe(audio)["text"]

        workers = min(ASR_MAX_WORKERS, max(1, (os.cpu_count() or 4) // 2))
        with ThreadPoolExecutor(workers) as pool:
            jobs = {pool.submit(one, it): it for it in missing}
            try:
                for done, job in enumerate(as_completed(jobs), 1):
                    it = jobs[job]
                    hyp = job.result()
                    it["hyp"] = hyp
                    key = item_keys.get(id(it))
                    if key is not None:
                        asr_cache[key] = hyp
                    if done % 10 == 0 or done == len(missing):
                        progress("transcribe", pct[0] + (pct[1] - pct[0]) * done / len(missing),
                                 f"書き起こし {done}/{len(missing)}")
            except Exception as exc:
                pool.shutdown(wait=False, cancel_futures=True)
                raise TrainError(f"書き起こし（Haas-ja-v1.5）に失敗しました: {type(exc).__name__}: {exc}") from exc
    except TrainError:
        raise
    except Exception as exc:
        raise TrainError(f"書き起こし（Haas-ja-v1.5）に失敗しました: {type(exc).__name__}: {exc}") from exc
    finally:
        save_cache()
        release = getattr(asr, "release", None)
        if release is not None:
            release()


# ---------------------------------------------------------------- 無音の詰めと符号化

def trim_silence(wav, sr: int, pad: float = TRIM_PAD_SECONDS, thresh_db: float = -40.0):
    import numpy as np

    mono = np.abs(wav if wav.ndim == 1 else wav.mean(axis=1))
    peak = float(mono.max()) if mono.size else 0.0
    hop = max(1, int(sr * 0.01))
    n = len(mono) // hop
    if peak <= 0 or n == 0:
        return wav
    env = mono[: n * hop].reshape(n, hop).max(axis=1)
    loud = np.flatnonzero(env >= peak * 10 ** (thresh_db / 20))
    if loud.size == 0:
        return wav
    start, end = int(loud[0] * hop), int(min(len(mono), (loud[-1] + 1) * hop))
    return wav[max(0, start - int(sr * pad)): min(len(wav), end + int(sr * pad))]


def file_key(path: str) -> str:
    st = os.stat(path)
    return hashlib.sha1(f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:20]


def encode(items: list[dict], device: str, work: Path, pct: tuple[float, float],
           generation: str = "v4") -> None:
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    import soundfile as sf
    import torch
    from tts_cli import _import_runtime
    _import_runtime(generation)
    if generation == "v5":
        from irodori_tts_v5.codec import DACVAECodec
    else:
        from irodori_tts.codec import DACVAECodec

    lat_dir = work / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)
    index_path = lat_dir / "index.json"
    frame_index: dict[str, int] = {}
    if index_path.is_file():
        try:
            loaded = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                frame_index = {str(k): int(v) for k, v in loaded.items()}
        except (OSError, ValueError, TypeError):
            frame_index = {}

    keys = {id(it): file_key(it["wav"]) for it in items}
    todo = [it for it in items if not (lat_dir / f"{keys[id(it)]}.pt").is_file()]
    codec = None
    if todo:
        progress("encode", pct[0], "音声を符号化するモデルを読み込んでいます")
        codec = DACVAECodec.load(repo_id=CODEC_REPO, device=device)
        if str(device).startswith("cuda"):
            try:
                import codec_fp16
                codec_fp16._install_encoder(codec, codec.model.encoder, codec.model.quantizer.in_proj)
            except Exception:  # noqa: BLE001 - fall back to FP32 encoder if unavailable
                pass

    def _load_clip(it: dict):
        wav, sr = sf.read(it["wav"], dtype="float32", always_2d=True)
        wav = trim_silence(wav, sr)
        return torch.from_numpy(wav.mean(axis=1, keepdims=True).T.copy()), sr

    done = 0
    if todo:
        with ThreadPoolExecutor(max_workers=2) as loader:
            window = deque()
            todo_iter = iter(todo)
            for _ in range(min(8, len(todo))):
                nxt = next(todo_iter)
                window.append((nxt, loader.submit(_load_clip, nxt)))
            while window:
                it, fut = window.popleft()
                nxt = next(todo_iter, None)
                if nxt is not None:
                    window.append((nxt, loader.submit(_load_clip, nxt)))
                key = keys[id(it)]
                path = lat_dir / f"{key}.pt"
                x, sr = fut.result()
                with torch.no_grad():
                    latent = codec.encode_waveform(x, sample_rate=sr)[0].cpu()
                torch.save(latent, path)
                frames = int(latent.shape[0])
                it["frames"] = frames
                it["latent"] = str(path)
                frame_index[key] = frames
                done += 1
                if done % 20 == 0 or done == len(todo):
                    progress("encode", pct[0] + (pct[1] - pct[0]) * done / max(len(todo), 1),
                             f"音声の符号化 {done}/{len(todo)}")
        try:
            tmp_idx = index_path.with_suffix(".tmp")
            tmp_idx.write_text(json.dumps(frame_index), encoding="utf-8")
            os.replace(tmp_idx, index_path)
        except OSError:
            pass
    for it in items:
        if "frames" in it:
            continue
        key = keys[id(it)]
        path = lat_dir / f"{key}.pt"
        frames = frame_index.get(key)
        if frames is None:
            frames = int(torch.load(path, map_location="cpu", weights_only=True).shape[0])
            frame_index[key] = frames
        it["frames"] = frames
        it["latent"] = str(path)
    del codec
    if device == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- モデル

def resolve_checkpoint(spec: str | None) -> Path:
    """ローカルの .safetensors か、Hugging Face の repo id（owner/repo[/subfolder]）。"""
    spec = spec or default_base_model()
    path = Path(spec).expanduser()
    if path.is_file():
        return path.resolve()
    from tts_cli import _import_runtime
    _import_runtime("v5")
    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "0")
        from irodori_tts_v5.checkpoint import download_hf_checkpoint
        try:
            return Path(download_hf_checkpoint(spec))
        except ValueError:
            _import_runtime("v4")
            from irodori_tts import inference_runtime as ir
            return Path(ir.download_hf_checkpoint(spec))
    except Exception as exc:  # noqa: BLE001
        hint = ("。ネットワークを確かめるか、手元にある別のモデルをベースモデルに選んでください"
                if spec == DEFAULT_BASE_REPO else "")
        raise TrainError(f"ベースモデルが見つかりません: {spec}{hint}（{exc}）") from exc


def checkpoint_config(path: Path) -> dict:
    import struct

    with path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        meta = json.loads(handle.read(header_len).decode("utf-8", "replace")).get("__metadata__") or {}
    config = json.loads(meta.get("config_json") or "{}")
    config["_quantized"] = bool(meta.get("irodori_quantization_json"))
    return config


def compatible(config: dict) -> str | None:
    """話者学習に使えないなら理由。v4.1 Small / v5 Small（RF・幅 1280・12 層・話者 768・時間予測付き）に対応。"""
    if not config:
        return "設定（config_json）の無いモデルです"
    if config.get("_quantized"):
        return "量子化したモデルでは学習できません（bf16 / fp32 の版を選んでください）"
    if config.get("flow_parameterization") == "meanflow":
        return "MeanFlow のモデルでは学習できません"
    want = {"model_dim": 1280, "num_layers": 12, "speaker_dim": 768}
    if is_v5_checkpoint_config(config):
        for key, value in want.items():
            if config.get(key) != value:
                return f"v5 Small と構造が違います（{key}={config.get(key)}）"
        if not config.get("use_duration_predictor", True):
            return "時間予測の無いモデルです"
        return None
    for key, value in want.items():
        if config.get(key) != value:
            return f"v4.1 Small と構造が違います（{key}={config.get(key)}）"
    if not config.get("use_speaker_condition", True) or not config.get("use_duration_predictor", True):
        return "話者の条件か時間予測の無いモデルです"
    if not str(config.get("duration_architecture", "")).startswith("token_sum"):
        return "時間予測の形が v4.1 Small と違います"
    return None


def hf_hub_dirs() -> list[Path]:
    dirs = []
    for base in (os.environ.get("HF_HOME"), str(BOX_ROOT / ".cache" / "huggingface"),
                 str(Path.home() / ".cache" / "huggingface")):
        if base and (Path(base) / "hub").is_dir() and Path(base, "hub").resolve() not in dirs:
            dirs.append(Path(base, "hub").resolve())
    return dirs


def list_base_models(model_dir: Path | None = None) -> list[dict]:
    """ベースに選べるモデル（手元にある .safetensors のうち、v4.1 Small と同じ構造のもの）。
    {"path", "label", "source"}。HF のキャッシュは repo id（とサブフォルダ）で表す。"""
    found: list[dict] = []
    seen: set[str] = set()

    def add(path: Path, label: str, source: str) -> None:
        key = str(path.resolve()).lower()
        if key in seen or path.name.endswith(".speaker.safetensors"):
            return
        seen.add(key)
        try:
            cfg = checkpoint_config(path)
            why = compatible(cfg)
        except (OSError, ValueError):
            return
        if why is None:
            gen = "v5" if is_v5_checkpoint_config(cfg) else "v4"
            found.append({"path": str(path), "label": label, "source": source, "generation": gen})

    model_dir = model_dir or (BOX_ROOT / "models")
    if model_dir.is_dir():
        for path in sorted(model_dir.rglob("*.safetensors")):
            add(path, str(path.relative_to(model_dir)).replace("\\", "/"), "local")
    labels: set[str] = set()  # 同じモデルが複数のキャッシュにあっても 1 つだけ
    for hub in hf_hub_dirs():
        for repo_dir in sorted(hub.glob("models--*")):
            repo = repo_dir.name[len("models--"):].replace("--", "/")
            ref = repo_dir / "refs" / "main"
            main = ref.read_text(encoding="utf-8").strip() if ref.is_file() else ""
            # 同じ repo の古いスナップショットは出さない（refs/main の版を先に、無ければ新しい順）
            paths = sorted(repo_dir.glob("snapshots/*/**/model.safetensors"),
                           key=lambda p: (p.relative_to(repo_dir).parts[1] != main, -p.stat().st_mtime))
            for path in paths:
                sub = path.parent.relative_to(next(p for p in path.parents if p.parent.name == "snapshots"))
                label = repo if str(sub) == "." else f"{repo}/{sub.as_posix()}"
                if label not in labels:
                    labels.add(label)
                    add(path, label, "huggingface")
    return found


def load_model(ckpt: Path, dtype):
    from tts_cli import _import_runtime
    cfg_raw = checkpoint_config(ckpt)
    if is_v5_checkpoint_config(cfg_raw):
        _import_runtime("v5")
        from irodori_tts_v5.checkpoint import build_model, load_checkpoint, load_tokenizer
        loaded = load_checkpoint(ckpt)
        model = build_model(loaded)
        move(model, "cpu", dtype=dtype)
        for p in model.parameters():
            p.requires_grad_(False)
        tok = load_tokenizer(ckpt, model.cfg)
        if model.duration_predictor is not None and not bool(model.duration_predictor.bracket_codes.any()):
            model.duration_predictor.set_bracket_codes(tok.tokenizer)
        return model, model.cfg, tok, "v5"

    _import_runtime("v4")
    from irodori_tts import inference_runtime as ir
    from irodori_tts.config import ModelConfig, merge_dataclass_overrides
    from irodori_tts.model import TextToLatentRFDiT
    from irodori_tts.tokenizer import PretrainedTextTokenizer

    state, cfg_dict, _, te_cfg = ir._load_checkpoint_for_inference(ckpt, load_dtype=dtype)
    cfg = merge_dataclass_overrides(ModelConfig(), cfg_dict, section="checkpoint model_config")
    with ir._meta_parameters():
        model = TextToLatentRFDiT(cfg, pretrained_backbone_config=te_cfg,
                                  load_pretrained_backbone_weights=not cfg.use_pretrained_text_encoder)
    model.load_state_dict(state, assign=True)
    del state
    for p in model.parameters():
        p.requires_grad_(False)
    src, local = ir._resolve_tokenizer_source(ckpt, cfg.text_tokenizer_repo)
    tok = PretrainedTextTokenizer.from_pretrained(repo_id=src, add_bos=bool(cfg.text_add_bos), local_files_only=local,
                                                  revision=None if local else cfg.text_encoder_revision)
    return model, cfg, tok, "v4"


def move(module, device, dtype=None) -> None:
    import torch

    if module is None:
        return
    with torch.no_grad():
        for p in module.parameters():
            p.data = p.data.to(device=device, dtype=dtype if (dtype is not None and p.is_floating_point()) else p.dtype)
        for m in module.modules():
            for k, b in m._buffers.items():
                if b is not None:
                    m._buffers[k] = b.to(device=device)


def use_efficient_attention(generation: str = "v4") -> None:
    """マスク付き attention を efficient attention にする（cuDNN 優先のままだと学習の逆伝播が 7 倍遅い）。"""
    from torch.nn.attention import SDPBackend
    if generation == "v5":
        import irodori_tts_v5.attention as attn_mod
    else:
        import irodori_tts.attention as attn_mod

    attn_mod._SDPA_PRIORITY = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


# ---------------------------------------------------------------- 学習

def lr_factor(step: int, total: int, schedule: str = "constant", warmup: int = 0) -> float:
    """step（1 始まり）での学習率の倍率。ウォームアップは 0 から直線で上げ、cosine は残りの区間で 0 近くまで下げる。"""
    if warmup > 0 and step <= warmup:
        return step / warmup
    if schedule == "cosine":
        span = max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warmup - 1) / span)))
    return 1.0


def val_count(total: int, frac: float) -> int:
    """検証に回す本数。割合 0 か、音声が少ないときは 0（取り分けない）。"""
    if frac <= 0 or total < VAL_MIN_TOTAL:
        return 0
    return int(min(VAL_MAX_CLIPS, max(VAL_MIN_CLIPS, round(total * frac)), total - 8))


def split_rows(total: int, frac: float, seed: int) -> tuple[list[int], list[int]]:
    """(学習の番号, 検証の番号)。同じシードなら同じ分け方。"""
    order = list(range(total))
    random.Random(seed + 1).shuffle(order)
    n = val_count(total, frac)
    return sorted(order[n:]), sorted(order[:n])


def auto_val_every(steps: int, cuda: bool) -> int:
    """検証の間隔の既定。GPU は全体で約 20 回、CPU は重いので約 10 回。"""
    if steps <= 0:
        return 1
    target = steps / (20 if cuda else 10)
    return max(5, int(round(target / 5.0)) * 5)


def norm_preserving_kmeans(X, k: int, *, n_iter: int = KMEANS_ITERS, seed: int = 0, device=None):
    """speaker_norm の出力 (N, D) から k 個の代表クラスタを作り、重心平均で縮んだ L2 ノルムを元のスケールへ戻す。"""
    import torch

    X = X.to(device=device if device is not None else X.device, dtype=torch.float32)
    n_samples, dim = X.shape
    if k <= 0:
        return X.new_empty((0, dim))
    target_norm = float(X.norm(dim=-1).mean().item())
    if n_samples <= k:
        # 足りないぶんはそのまま並べ、先頭から折り返して k 個にそろえる
        reps = [X]
        rem = k - n_samples
        while rem > 0:
            take = min(rem, n_samples)
            reps.append(X[:take])
            rem -= take
        out = torch.cat(reps, dim=0)
        return out * (target_norm / out.norm(dim=-1, keepdim=True).clamp_min(1e-8))

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 42)
    x_norm2 = (X * X).sum(dim=1)
    centers = torch.empty((k, dim), device=X.device, dtype=torch.float32)
    centers[0] = X[int(torch.randint(0, n_samples, (1,), generator=gen).item())]
    min_dists = (x_norm2 + (centers[0] * centers[0]).sum() - 2.0 * (X @ centers[0])).clamp_min(0.0)
    for c in range(1, k):
        total_d = float(min_dists.sum().item())
        if total_d <= 1e-12:
            idx = int(torch.randint(0, n_samples, (1,), generator=gen).item())
        else:
            probs = (min_dists / total_d).cpu()
            idx = int(torch.multinomial(probs, 1, generator=gen).item())
        centers[c] = X[idx]
        d_new = (x_norm2 + (centers[c] * centers[c]).sum() - 2.0 * (X @ centers[c])).clamp_min(0.0)
        min_dists = torch.minimum(min_dists, d_new)

    for _ in range(n_iter):
        c_norm2 = (centers * centers).sum(dim=1)
        dists = (x_norm2[:, None] + c_norm2[None, :] - 2.0 * (X @ centers.T)).clamp_min(0.0)
        labels = dists.argmin(dim=1)
        new_centers = centers.clone()
        counts = torch.bincount(labels, minlength=k)
        sums = torch.zeros_like(centers)
        sums.index_add_(0, labels, X)
        non_empty = counts > 0
        new_centers[non_empty] = sums[non_empty] / counts[non_empty].unsqueeze(1).float()
        if torch.allclose(new_centers, centers, atol=1e-5):
            centers = new_centers
            break
        centers = new_centers

    return centers * (target_norm / centers.norm(dim=-1, keepdim=True).clamp_min(1e-8))


def train(rows: list[dict], ckpt: Path, args, pct: tuple[float, float],
          val_ids: list[int] | None = None) -> tuple:
    import torch
    import torch.nn.functional as F

    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    dtype = torch.bfloat16 if cuda else torch.float32
    batch = args.batch or (16 if cuda else 4)
    if args.grad_ckpt is not None:
        ckpt_every = args.grad_ckpt
    elif cuda:
        try:
            free_bytes, _ = torch.cuda.mem_get_info(dev)
            free_gib = free_bytes / (1024 ** 3)
            ckpt_every = 0 if free_gib >= 8.0 else (2 if free_gib >= 5.0 else 1)
        except Exception:  # noqa: BLE001
            ckpt_every = 1
    else:
        ckpt_every = 0
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    val_ids = sorted(val_ids or [])
    val_set = set(val_ids)
    train_ids = [i for i in range(len(rows)) if i not in val_set]
    stop_file = Path(args.stop_file) if getattr(args, "stop_file", None) else None

    progress("load", pct[0], "ベースモデルを読み込んでいます")
    lat = [torch.load(r["latent"], map_location="cpu", weights_only=True).float() for r in rows]
    model, cfg, tok, generation = load_model(ckpt, dtype)
    is_v5 = generation == "v5"
    if cuda:
        use_efficient_attention(generation)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if is_v5:
        from irodori_tts_v5.conditions import Conditions
        from irodori_tts_v5.layers import patch_sequence_with_mask
        from irodori_tts_v5.model import _prepend_masked_mean_token as v5_prepend_mean
    else:
        from irodori_tts.duration import build_duration_features
        from irodori_tts.model import patch_sequence_with_mask
    model.train()

    # 初期値（ゼロショット）: 話者エンコーダだけ載せて計算し、下ろす（検証の音声は使わない）
    tokens = int(getattr(args, "tokens", DEFAULT_TOKENS))
    init_mode = getattr(args, "init_mode", DEFAULT_INIT_MODE)
    order = list(train_ids)
    random.Random(args.seed).shuffle(order)
    move(model.speaker_encoder, dev)
    move(model.speaker_norm, dev)
    model.speaker_encoder.eval()
    if init_mode == "kmeans":
        progress("load", pct[0] + 0.5, f"話者エンコーダから {tokens} トークンの初期値（K-Means）を作っています")
        max_sec = INIT_KMEANS_SECONDS_GPU if cuda else INIT_KMEANS_SECONDS_CPU
        chosen, total = [], 0
        for i in order:
            chosen.append(i)
            total += rows[i]["frames"]
            if total >= max_sec * FPS:
                break
        tok_chunks = []
        chosen_sorted = sorted(chosen, key=lambda idx: rows[idx]["frames"])
        km_batch = 16 if cuda else 4
        with torch.no_grad():
            for start in range(0, len(chosen_sorted), km_batch):
                group = chosen_sorted[start : start + km_batch]
                max_t = max(rows[i]["frames"] for i in group)
                refs = torch.zeros((len(group), max_t, cfg.latent_dim), dtype=dtype, device=dev)
                rmask = torch.zeros((len(group), max_t), dtype=torch.bool, device=dev)
                for j, i in enumerate(group):
                    n = rows[i]["frames"]
                    refs[j, :n] = lat[i][:n].to(dev, dtype)
                    rmask[j, :n] = True
                rl, rm = patch_sequence_with_mask(seq=refs, mask=rmask, patch_size=cfg.speaker_patch_size)
                out_spk = model.speaker_norm(model.speaker_encoder(rl, rm)).float()
                for j in range(len(group)):
                    valid_n = int(rm[j].sum().item())
                    if valid_n > 0:
                        tok_chunks.append(out_spk[j, :valid_n].cpu())
        X_all = torch.cat(tok_chunks, dim=0)
        del tok_chunks
        token0 = X_all.mean(dim=0, keepdim=True)
        if tokens == 1:
            init = token0.contiguous()
        else:
            protos = norm_preserving_kmeans(X_all, k=tokens - 1, n_iter=KMEANS_ITERS, seed=args.seed, device=dev)
            init = torch.cat([token0, protos.cpu()], dim=0).contiguous()
            del protos
        del X_all
    else:
        pieces, total = [], 0
        for i in order:
            pieces.append(lat[i])
            total += rows[i]["frames"]
            if total >= INIT_REF_SECONDS * FPS:
                break
        ref = torch.cat(pieces)[None].to(dev, dtype)
        with torch.no_grad():
            rl, rm = patch_sequence_with_mask(seq=ref, mask=torch.ones(ref.shape[:2], dtype=torch.bool, device=dev),
                                              patch_size=cfg.speaker_patch_size)
            st = model.speaker_norm(model.speaker_encoder(rl, rm))
            st, _ = v5_prepend_mean(st, rm) if is_v5 else model._prepend_masked_mean_token(st, rm)
        st = st[0].float()
        if tokens == 1:
            init = st[:1].cpu().contiguous()
        else:
            init = torch.cat([st[:1], F.adaptive_avg_pool1d(st[1:].T[None], tokens - 1)[0].T]).cpu().contiguous()
        del ref, rl, rm, st
    move(model.speaker_encoder, "cpu")
    model.speaker_encoder = None
    if cuda:
        torch.cuda.empty_cache()

    # テキストを前計算して modernbert を下ろす（v5 は text_ids も保持し、caption/prefix バックボーンも外す）
    progress("load", pct[0] + 1, "セリフのテキストを前計算しています")
    texts = sorted({r["text"] for r in rows})
    cache: dict[str, torch.Tensor] = {}
    id_cache: dict[str, torch.Tensor] = {}
    move(model.pretrained_text_backbone, dev)
    move(model.text_encoder, dev)
    move(model.text_norm, dev)
    model.pretrained_text_backbone.eval()
    with torch.no_grad():
        for k in range(0, len(texts), 32):
            part = texts[k:k + 32]
            if is_v5:
                from torch.nn.utils.rnn import pad_sequence
                encoded = [tok.encode(t)[:1024] for t in part]
                ids = pad_sequence(encoded, batch_first=True, padding_value=tok.pad_token_id)
                mask = torch.arange(ids.shape[1])[None] < torch.tensor([len(x) for x in encoded])[:, None]
            else:
                ids, mask = tok.batch_encode(part, max_length=MAX_TEXT_LEN)
            ids, mask = ids.to(dev), mask.to(dev)
            ts = model.text_norm(model.text_encoder(model.pretrained_text_backbone, ids, mask))
            for j, t in enumerate(part):
                length = int(mask[j].sum())
                cache[t] = ts[j, :length].to("cpu", torch.bfloat16 if cuda else torch.float32)
                if is_v5:
                    id_cache[t] = ids[j, :length].to("cpu", torch.long)
    model.set_gradient_checkpointing(ckpt_every > 0, store_every=ckpt_every if ckpt_every > 1 else 0)
    move(model.pretrained_text_backbone, "cpu")
    model.pretrained_text_backbone = None
    if is_v5:
        move(getattr(model, "pretrained_caption_backbone", None), "cpu")
        model.pretrained_caption_backbone = None
        move(getattr(model, "prefix_encoder", None), "cpu")
        model.prefix_encoder = None
    skip_children = {"speaker_encoder", "pretrained_text_backbone", "pretrained_caption_backbone", "prefix_encoder"}
    for name, child in model.named_children():
        if child is not None and name not in skip_children:
            move(child, dev)
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    spk = torch.nn.Parameter(init.to(dev))
    init_dev = init.to(dev)
    init_norm = float(init_dev.norm().clamp_min(1e-8))
    if args.speed == "keep":
        keep_mask = torch.ones_like(spk)
        keep_mask[0] = 0
        spk.register_hook(lambda g: g * keep_mask)
    dur_weight = args.dur_weight if args.speed == "learn" else 0.0
    schedule = getattr(args, "lr_schedule", DEFAULT_LR_SCHEDULE)
    warmup = max(0, min(int(getattr(args, "warmup", 0)), max(0, args.steps - 1)))
    opt = torch.optim.AdamW([spk], lr=args.lr * lr_factor(1, max(1, args.steps), schedule, warmup),
                            betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=cuda)
    cap_dim = int(cfg.caption_dim) if is_v5 else cfg.caption_dim_resolved
    pad_id = tok.pad_token_id if is_v5 else 0
    # Preallocate static zero/ones condition buffers to avoid per-step allocations.
    max_bsz = max(batch, 1)
    _ones_sm = torch.ones((max_bsz, spk.shape[0]), dtype=torch.bool, device=dev)
    _zeros_cs = torch.zeros((max_bsz, 1, cap_dim), dtype=dtype, device=dev)
    _zeros_cm = torch.zeros((max_bsz, 1), dtype=torch.bool, device=dev)
    _zeros_cap_vec = torch.zeros((max_bsz, cap_dim), dtype=dtype, device=dev)
    _ones_has_spk = torch.ones((max_bsz,), dtype=torch.bool, device=dev)
    _zeros_has_spk = torch.zeros((max_bsz,), dtype=torch.bool, device=dev)
    _zeros_prefix = torch.zeros((max_bsz, 1, cfg.prefix_dim), dtype=dtype, device=dev) if is_v5 else None
    _zeros_prefix_m = torch.zeros((max_bsz, 1), dtype=torch.bool, device=dev) if is_v5 else None
    _zeros_prefix_pos = torch.zeros((max_bsz, 1), dtype=torch.long, device=dev) if is_v5 else None
    _zeros_tstart = torch.zeros((max_bsz,), dtype=torch.long, device=dev) if is_v5 else None
    # Keep small datasets directly on GPU to eliminate per-step H2D copies.
    data_bytes = (
        sum(t.numel() * t.element_size() for t in lat)
        + sum(t.numel() * t.element_size() for t in cache.values())
    )
    if cuda and data_bytes < 256 * 1024 * 1024:
        lat = [t.to(dev) for t in lat]
        cache = {k: v.to(dev) for k, v in cache.items()}
        if is_v5:
            id_cache = {k: v.to(dev) for k, v in id_cache.items()}
        _on_gpu_data = True
    else:
        _on_gpu_data = False

    def batch_tensors(ids_):
        bsz = len(ids_)
        T = max(rows[i]["frames"] for i in ids_)
        data_dev = dev if _on_gpu_data else "cpu"
        x0 = torch.zeros((bsz, T, cfg.latent_dim), device=data_dev)
        valid = torch.zeros((bsz, T), dtype=torch.bool, device=data_dev)
        btexts = [rows[i]["text"] for i in ids_]
        sample_ts = cache[btexts[0]]
        L = max(cache[t].shape[0] for t in btexts)
        ts = torch.zeros((bsz, L, sample_ts.shape[-1]), dtype=sample_ts.dtype, device=data_dev)
        tm = torch.zeros((bsz, L), dtype=torch.bool, device=data_dev)
        tids = torch.full((bsz, L), pad_id, dtype=torch.long, device=data_dev) if is_v5 else None
        for j, i in enumerate(ids_):
            n = rows[i]["frames"]
            x0[j, :n] = lat[i][:n]
            valid[j, :n] = True
            m = cache[btexts[j]].shape[0]
            ts[j, :m] = cache[btexts[j]]
            tm[j, :m] = True
            if is_v5:
                tids[j, :m] = id_cache[btexts[j]]
        feats = (tids.to(dev) if is_v5 else build_duration_features(
            btexts, token_counts=tm.sum(dim=1).cpu(), max_text_len=MAX_TEXT_LEN,
            has_speaker=torch.ones(bsz, dtype=torch.bool)).to(dev))
        frames = torch.tensor([rows[i]["frames"] for i in ids_], dtype=torch.float32, device=dev)
        return (x0.to(dev, non_blocking=True), valid.to(dev, non_blocking=True),
                ts.to(dev, dtype, non_blocking=True), tm.to(dev, non_blocking=True), feats, frames)

    def conditions(bsz):
        st_ = spk.to(dtype)[None].expand(bsz, -1, -1)
        return st_, _ones_sm[:bsz], _zeros_cs[:bsz], _zeros_cm[:bsz]

    def forward_velocity(x_t, t_val, ts, tm, st_, sm_, cs_, cm_, valid):
        if is_v5:
            bsz = x_t.shape[0]
            conds = Conditions(
                text=ts, text_mask=tm,
                speaker=st_, speaker_mask=sm_,
                voice=cs_, voice_mask=cm_,
                style=cs_, style_mask=cm_,
                prefix=_zeros_prefix[:bsz],
                prefix_mask=_zeros_prefix_m[:bsz],
                prefix_positions=_zeros_prefix_pos[:bsz],
                target_start=_zeros_tstart[:bsz],
            )
            return model.velocity(x_t=x_t, t=t_val, conditions=conds, latent_mask=valid)
        return model.forward_with_encoded_conditions(
            x_t=x_t, t=t_val, text_state=ts, text_mask=tm,
            speaker_state=st_, speaker_mask=sm_, caption_state=cs_,
            caption_mask=cm_, latent_mask=valid)

    def predict_log_frames(ts, tm, feats, st_, sm_, cs_, cm_, has_speaker=True, detach=True):
        bsz = ts.shape[0]
        hs = _ones_has_spk[:bsz] if has_speaker else _zeros_has_spk[:bsz]
        if is_v5:
            spk_in = (torch.zeros((bsz, 1, cfg.speaker_dim), dtype=dtype, device=dev)
                      if st_ is None else (st_.detach() if detach else st_))
            zero_cap = _zeros_cap_vec[:bsz]
            return model.duration_predictor(
                ts.detach(),
                text_mask=tm,
                text_ids=feats,
                speaker_state=spk_in,
                has_speaker=hs,
                voice_vec=zero_cap,
                style_vec=zero_cap,
            ).float()
        return model.predict_duration_log_frames(
            text_state=ts, text_mask=tm, speaker_state=st_, speaker_mask=sm_, caption_state=cs_, caption_mask=cm_,
            duration_features=feats, has_speaker=hs,
            has_caption=_zeros_has_spk[:bsz], detach_condition=detach)

    def make_batches():
        idx = list(train_ids)
        rng.shuffle(idx)
        out, win = [], batch * 64
        for s in range(0, len(idx), win):
            chunk = sorted(idx[s:s + win], key=lambda i: rows[i]["frames"])
            out += [chunk[k:k + batch] for k in range(0, len(chunk), batch)]
        out = [b for b in out if len(b) == batch] or out
        rng.shuffle(out)
        return out

    # 検証: 音声ごとに決まった t（VAL_T_POINTS 個）と決まった雑音で loss を測る。雑音は最初に作って CPU に置く
    val_t = torch.sigmoid(torch.erfinv(2.0 * (torch.arange(VAL_T_POINTS) + 0.5) / VAL_T_POINTS - 1.0) * (2.0 ** 0.5)).tolist()
    gen = torch.Generator().manual_seed(args.seed + 7919)
    val_pairs = sorted(((i, k) for i in val_ids for k in range(VAL_T_POINTS)), key=lambda p: rows[p[0]]["frames"])
    val_noise = {p: torch.randn((rows[p[0]]["frames"], cfg.latent_dim), generator=gen) for p in val_pairs}
    val_every = int(getattr(args, "val_every", 0) or 0) or auto_val_every(args.steps, cuda)
    report_every = max(1, int(round(args.steps / 250)))

    def evaluate() -> dict:
        """検証の loss（RF）と時間予測の誤差（秒）。dropout を止めて測る。"""
        model.eval()
        total, count, errs = 0.0, 0, []
        with torch.no_grad():
            st_all = conditions(batch)
            for k in range(0, len(val_pairs), batch):
                chunk = val_pairs[k:k + batch]
                x0, valid, ts, tm, _, _ = batch_tensors([i for i, _ in chunk])
                noise = torch.zeros_like(x0)
                for j, p in enumerate(chunk):
                    nz = val_noise[p]
                    noise[j, :nz.shape[0]] = nz.to(dev)
                t = torch.tensor([val_t[q] for _, q in chunk], device=dev, dtype=torch.float32)
                x_t = ((1 - t[:, None, None]) * x0 + t[:, None, None] * noise).to(dtype)
                st_, sm_, cs_, cm_ = (c[: len(chunk)] for c in st_all)
                v = forward_velocity(x_t, t.to(dtype), ts, tm, st_, sm_, cs_, cm_, valid)
                diff = ((v.float() - (noise - x0)) ** 2).mean(dim=-1)
                w = valid.float()
                total += float(((diff * w).sum(-1) / w.sum(-1).clamp_min(1)).sum())
                count += len(chunk)
            for k in range(0, len(val_ids), batch):
                ids_ = val_ids[k:k + batch]
                _, _, ts, tm, feats, frames = batch_tensors(ids_)
                st_, sm_, cs_, cm_ = (c[: len(ids_)] for c in st_all)
                logf = predict_log_frames(ts, tm, feats, st_, sm_, cs_, cm_)
                errs += (torch.expm1(logf.float()).clamp_min(0) - frames).abs().tolist()
        model.train()
        return {"loss": round(total / max(count, 1), 5), "dur_mae_sec": round(sum(errs) / max(len(errs), 1) / FPS, 3)}

    emit("config", batch=batch, grad_ckpt=ckpt_every, dtype=str(dtype).replace("torch.", ""),
         train_clips=len(train_ids), val_clips=len(val_ids), val_points=len(val_pairs), val_every=val_every if val_ids else 0,
         report_every=report_every, lr=args.lr, lr_schedule=schedule, warmup=warmup, steps=args.steps,
         dur_weight=dur_weight, params=int(spk.numel()), tokens=tokens, init_mode=init_mode,
         keep=getattr(args, "keep", DEFAULT_KEEP), seed=args.seed)

    history: dict[str, list] = {"train": [], "val": []}
    best = {"loss": math.inf, "step": 0, "spk": None}

    def record_val(step: int) -> None:
        point = {"step": step, **evaluate()}
        if point["loss"] < best["loss"]:
            best.update(loss=point["loss"], step=step, spk=spk.detach().clone())
            point["best"] = True
        history["val"].append(point)
        emit("metrics", kind="val", **point)

    t0 = time.time()
    if val_ids:
        progress("train", pct[0] + 2, "検証の基準（学習前のゼロショット）を測っています")
        record_val(0)
    batches: list[list[int]] = []
    hist = {"rf": 0.0, "dur": 0.0, "mae": 0.0, "grad": 0.0, "n": 0}
    step_losses: list[float] = []
    span = pct[1] - pct[0] - 2
    window_t = time.time()
    t_train = time.time()
    done_steps = 0
    stopped_at = None
    for step in range(1, args.steps + 1):
        if stop_file is not None and stop_file.exists():
            stopped_at = done_steps
            break
        lr_now = args.lr * lr_factor(step, args.steps, schedule, warmup)
        for group in opt.param_groups:
            group["lr"] = lr_now
        if not batches:
            batches = make_batches()
        x0, valid, ts, tm, feats, frames = batch_tensors(batches.pop())
        bsz = x0.shape[0]
        u = ((torch.arange(bsz, device=dev, dtype=torch.float32) + torch.rand(bsz, device=dev)) / bsz).clamp(1e-6, 1 - 1e-6)
        t = torch.sigmoid(torch.erfinv(2.0 * u - 1.0) * (2.0 ** 0.5))[torch.randperm(bsz, device=dev)].clamp(0.001, 0.999)
        noise = torch.randn_like(x0)
        x_t = ((1 - t[:, None, None]) * x0 + t[:, None, None] * noise).to(dtype)
        st_, sm_, cs_, cm_ = conditions(bsz)
        v = forward_velocity(x_t, t.to(dtype), ts, tm, st_, sm_, cs_, cm_, valid)
        diff = ((v.float() - (noise - x0)) ** 2).mean(dim=-1)
        w = valid.float()
        rf = ((diff * w).sum(-1) / w.sum(-1).clamp_min(1)).mean()
        logf = predict_log_frames(ts, tm, feats, st_, sm_, cs_, cm_, detach=dur_weight <= 0)
        dur = F.huber_loss(logf.float(), torch.log1p(frames), delta=0.1)
        loss = rf + dur_weight * dur
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = spk.grad.detach().float().norm() if spk.grad is not None else torch.zeros((), device=dev)
        opt.step()
        done_steps = step
        step_losses.append(rf.detach())
        hist["rf"] = hist["rf"] + rf.detach()
        hist["dur"] = hist["dur"] + dur.detach()
        hist["mae"] = hist["mae"] + (torch.expm1(logf.detach().float()).clamp_min(0) - frames).abs().mean()
        hist["grad"] = hist["grad"] + grad
        hist["n"] += 1
        if step % report_every == 0 or step == args.steps:
            now = time.time()
            n = max(hist["n"], 1)
            point = {"step": step, "loss": round(float(hist["rf"]) / n, 5), "dur": round(float(hist["dur"]) / n, 5),
                     "dur_mae_sec": round(float(hist["mae"]) / n / FPS, 3), "lr": float(f"{lr_now:.6g}"),
                     "grad": round(float(hist["grad"]) / n, 5),
                     "drift": round(float((spk.detach() - init_dev).norm()) / init_norm, 5),
                     "steps_per_sec": round(n / max(now - window_t, 1e-6), 3), "elapsed_sec": round(now - t0, 1)}
            history["train"].append(point)
            emit("metrics", kind="train", **point)
            window_t = now
            hist = {"rf": 0.0, "dur": 0.0, "mae": 0.0, "grad": 0.0, "n": 0}
        if val_ids and step % val_every == 0 and step != args.steps:
            t_eval = time.time()
            record_val(step)
            window_t += time.time() - t_eval  # 速さ（step/秒）に検証の時間を混ぜない
        if step % report_every == 0 or step == args.steps:
            el = time.time() - t_train
            eta = round(el / step * (args.steps - step))
            extra = {"step": step, "steps": args.steps, "eta_sec": eta, "rf": point["loss"],
                     "dur_mae_sec": point["dur_mae_sec"]}
            if cuda:
                extra["vram_gb"] = round(torch.cuda.max_memory_allocated(dev) / GB, 2)
            progress("train", pct[0] + 2 + span * step / args.steps,
                     f"学習 {step}/{args.steps}（残り約 {max(0, eta) // 60} 分 {max(0, eta) % 60} 秒）", **extra)

    if val_ids and (not history["val"] or history["val"][-1]["step"] != done_steps):
        progress("train", pct[1] - 1, "最後の検証をしています")
        record_val(done_steps)
    keep = getattr(args, "keep", "last")
    saved_step = done_steps
    if keep == "best" and best["spk"] is not None:
        with torch.no_grad():
            spk.copy_(best["spk"])
        saved_step = best["step"]

    # 話速の記録: 保存する話者で「実際 ÷ 予測」（補正の候補）と「この話者 ÷ 話者なし」（ベースと比べた遅さ）
    metrics = {}
    model.eval()
    with torch.no_grad():
        sample = list(train_ids)
        rng.shuffle(sample)
        ratios, paces = [], []
        for k in range(0, min(len(sample), 320), batch):
            ids_ = sample[k:k + batch]
            _, _, ts, tm, feats, frames = batch_tensors(ids_)
            st_, sm_, cs_, cm_ = conditions(len(ids_))
            learned = torch.expm1(predict_log_frames(ts, tm, feats, st_, sm_, cs_, cm_).float())
            none = torch.expm1(predict_log_frames(ts, tm, feats, None, None, cs_, cm_, has_speaker=False).float())
            ratios += (frames / learned.clamp_min(1)).tolist()
            paces += (learned / none.clamp_min(1)).tolist()
        ratios.sort()
        paces.sort()
        tail = [float(x) for x in step_losses[-max(1, len(step_losses) // 10):]] if step_losses else []
        metrics = {"actual_over_predicted": round(ratios[len(ratios) // 2], 3),
                   "pace_vs_base": round(paces[len(paces) // 2], 3),
                   "train_seconds": round(time.time() - t0, 1),
                   "steps_done": done_steps, "saved_step": saved_step,
                   "final_train_loss": round(sum(tail) / len(tail), 5) if tail else None,
                   "drift": round(float((spk.detach() - init_dev).norm()) / init_norm, 5)}
        if stopped_at is not None:
            metrics["stopped_at"] = stopped_at
        if history["val"]:
            first, last = history["val"][0], history["val"][-1]
            saved = next((p for p in history["val"] if p["step"] == saved_step), last)
            metrics.update(val_loss_init=first["loss"], val_loss_final=last["loss"], val_loss_best=best["loss"],
                           best_step=best["step"], val_loss_saved=saved["loss"],
                           val_dur_mae_sec_init=first["dur_mae_sec"], val_dur_mae_sec_saved=saved["dur_mae_sec"])
        if cuda:
            metrics["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(dev) / GB, 2)
    return spk.detach().float().cpu().contiguous(), metrics, {
        "batch": batch, "grad_ckpt": ckpt_every, "dtype": str(dtype).replace("torch.", ""),
        "tokens": tokens, "init_mode": init_mode,
        "train_clips": len(train_ids), "val_clips": len(val_ids), "val_every": val_every if val_ids else 0,
        "report_every": report_every, "history": history}


# ---------------------------------------------------------------- 本体

def run(args) -> dict:
    import torch

    name = validate_name(args.name)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise TrainError("CUDA の GPU が見つかりません。CPU を選んでください")
    check_settings(args)

    data_dir = Path(args.data).expanduser().resolve()
    spec = args.base or default_base_model()
    if spec == DEFAULT_BASE_REPO:
        progress("scan", 0, "ベースモデル（v5 Small、約 4.7GB）を取得しています")
    ckpt = resolve_checkpoint(spec)
    ckpt_cfg = checkpoint_config(ckpt)
    why = compatible(ckpt_cfg)
    if why:
        raise TrainError(f"このモデルは話者学習のベースにできません: {why}")
    generation = "v5" if is_v5_checkpoint_config(ckpt_cfg) else "v4"
    target, meta_path = output_paths(name, generation)
    if target.exists() and not args.overwrite:
        raise TrainError(f"「{name}」という学習した話者（{generation}）はもうあります。別の名前にするか、上書きを選んでください")

    work = Path(args.work_dir).resolve() if args.work_dir else (
        BOX_ROOT / ".cache" / "speaker-train" / hashlib.sha1(str(data_dir).lower().encode("utf-8")).hexdigest()[:16])
    work.mkdir(parents=True, exist_ok=True)

    progress("scan", 0, "音声を集めています")
    items = scan(data_dir)
    readable = [it for it in items if "skip" not in it]
    stats = {"files": len(items), "unreadable": len(items) - len(readable)}
    short = [it for it in readable if it["seconds"] < MIN_SECONDS]
    usable = [it for it in readable if it["seconds"] >= MIN_SECONDS]
    stats["too_short"] = len(short)

    need = [it for it in usable if it["text"] is None or it["text_source"] == "file_unreliable"]
    check = bool(args.verify_text)
    targets = usable if check else need
    stats["transcribed"] = 0
    if targets:
        try:
            transcribe(targets, (2, 25), device=args.device, work=work)
            stats["transcribed"] = len(targets)
        except TrainError as exc:
            if need:
                raise
            # 付属テキストの確かめだけなら、書き起こせなくても学習はできる
            check = False
            progress("transcribe", 25, f"テキストの確認を飛ばします（{exc}）")
    replaced = 0
    for it in usable:
        hyp = (it.get("hyp") or "").strip()
        if it["text"] is None or it["text_source"] == "file_unreliable":
            it["text"], it["text_source"] = (hyp, "asr") if has_words(hyp) else (None, None)
        elif (check and hyp and len(reading_key(it["text"])) >= MISMATCH_MIN_CHARS
              and mismatch(it["text"], hyp) > MISMATCH_THRESHOLD):
            it["text"], it["text_source"] = hyp, "asr_replaced"
            replaced += 1
    stats["text_replaced_by_asr"] = replaced
    from tts_cli import _import_runtime
    _import_runtime(generation)
    if generation == "v5":
        from irodori_tts_v5.text_normalization import normalize_text as _v5_norm
        for it in usable:
            if it["text"]:
                it["text"] = _v5_norm(it["text"], preserve_tags=True).strip()
    else:
        from irodori_tts.text_normalization import normalize_text
        for it in usable:
            if it["text"]:
                it["text"] = normalize_text(it["text"]).strip()
    with_text = [it for it in usable if it["text"] and has_words(it["text"])]
    stats["no_text"] = len(usable) - len(with_text)

    encode(with_text, args.device, work, (25 if targets else 5, 45), generation=generation)
    rows = [it for it in with_text if it["frames"] <= MAX_FRAMES]
    stats["too_long"] = len(with_text) - len(rows)
    stats["used"] = len(rows)
    stats["used_minutes"] = round(sum(r["frames"] for r in rows) / FPS / 60, 1)
    if len(rows) < 8:
        raise TrainError(f"学習に使える音声が {len(rows)} 本しかありません（1〜30 秒でテキストのあるもの）。"
                         "もっと音声を入れてください（合計 10 分以上がおすすめ）")
    train_ids, val_ids = split_rows(len(rows), args.val_frac, args.seed)
    stats["val"] = len(val_ids)
    val_set = set(val_ids)
    (work / "manifest.jsonl").write_text("".join(json.dumps(
        {**{k: r[k] for k in ("wav", "text", "text_source", "frames", "latent")}, "split": "val" if i in val_set else "train"},
        ensure_ascii=False) + "\n" for i, r in enumerate(rows)), encoding="utf-8")
    split_note = f"（うち検証 {len(val_ids)} 本）" if val_ids else ""
    progress("prepare", 45, f"{len(rows)} 本・{stats['used_minutes']} 分で学習します{split_note}", stats=stats)

    embedding, metrics, run_cfg = train(rows, ckpt, args, (45, 97), val_ids=val_ids)
    history = run_cfg.pop("history")

    progress("save", 98, "話者を保存しています")
    from safetensors.torch import save_file
    target.parent.mkdir(parents=True, exist_ok=True)
    tokens = int(getattr(args, "tokens", DEFAULT_TOKENS))
    init_mode = getattr(args, "init_mode", DEFAULT_INIT_MODE)
    with ckpt.open("rb") as _ckpt_fh:
        _base_sha1 = hashlib.sha1(_ckpt_fh.read(1 << 20)).hexdigest()[:16]
    meta = {
        "trainer": "kataribe speaker_train v2",
        "irodori_generation": generation,
        "base_checkpoint": str(ckpt),
        "base_sha1_head": _base_sha1,
        "speed": args.speed, "steps": str(metrics["saved_step"]), "tokens": str(tokens),
        "init": "norm_preserving_kmeans" if init_mode == "kmeans" else "zeroshot",
        "lr": str(args.lr), "lr_schedule": args.lr_schedule,
        "actual_over_predicted": str(metrics["actual_over_predicted"]),
        "pace_vs_base": str(metrics["pace_vs_base"]),
    }
    tmp = target.with_suffix(".tmp")
    save_file({"speaker_embedding": embedding}, str(tmp), metadata=meta)
    os.replace(tmp, target)
    settings = {"tokens": tokens, "init_mode": init_mode,
                "steps": args.steps, "lr": args.lr, "lr_schedule": args.lr_schedule, "warmup": args.warmup,
                "batch": args.batch, "dur_weight": args.dur_weight, "speed": args.speed, "val_frac": args.val_frac,
                "val_every": args.val_every, "keep": args.keep, "seed": args.seed, "device": args.device,
                "verify_text": bool(args.verify_text)}
    record = {
        "version": 2, "name": name, "generation": generation, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data_dir": str(data_dir), "base_checkpoint": str(ckpt), "speed": args.speed, "steps": args.steps,
        "lr": args.lr, "dur_weight": args.dur_weight if args.speed == "learn" else 0.0, "device": args.device,
        **run_cfg, "settings": settings, "data": stats, "metrics": metrics, "history": history,
        "text_sources": {s: sum(1 for r in rows if r["text_source"] == s) for s in {r["text_source"] for r in rows}},
    }
    meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    progress("done", 100, "完了しました")
    return {"name": name, "speaker_file": str(target), "record": str(meta_path), "data": stats, "metrics": metrics}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="音声から話者（話者埋め込み）を学習する")
    ap.add_argument("--name", required=True, help="話者の名前（speakers/学習した話者/<名前>/ に保存）")
    ap.add_argument("--data", required=True, help="音声のフォルダ（同じ名前の .txt があればセリフとして使う。無ければ Haas-ja で書き起こす）")
    ap.add_argument("--base", default=None, help=f"ベースモデル（.safetensors か HF の repo id）。既定 {DEFAULT_BASE_REPO}（無ければ取得）")
    ap.add_argument("--tokens", type=int, default=DEFAULT_TOKENS,
                    help=f"話者埋め込みのトークン数（1〜64、既定 {DEFAULT_TOKENS}）")
    ap.add_argument("--init-mode", choices=INIT_MODES, default=DEFAULT_INIT_MODE,
                    help="初期値の作り方: kmeans = ノルム保存 K-Means（既定） / avg = 区間平均（従来方式）")
    ap.add_argument("--speed", choices=["learn", "keep"], default="learn",
                    help="learn = キャラの話速も学習する / keep = 話速は学習しない（ゼロショット相当）")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--batch", type=int, default=0, help="0 = 自動（GPU 16 / CPU 4）")
    ap.add_argument("--grad-ckpt", type=int, default=None, help="勾配チェックポイント（既定 GPU 1 / CPU 0）")
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--lr-schedule", choices=LR_SCHEDULES, default=DEFAULT_LR_SCHEDULE,
                    help="学習率の変え方: constant = 一定 / cosine = 最後に向けて 0 近くまで下げる")
    ap.add_argument("--warmup", type=int, default=DEFAULT_WARMUP, help="学習率を 0 から上げていくステップ数")
    ap.add_argument("--dur-weight", type=float, default=DEFAULT_DUR_WEIGHT)
    ap.add_argument("--val-frac", type=float, default=DEFAULT_VAL_FRAC,
                    help=f"検証に回す音声の割合（0 で検証しない。{VAL_MIN_TOTAL} 本未満のときも検証しない）")
    ap.add_argument("--val-every", type=int, default=0, help="検証の間隔（ステップ）。0 = 自動（GPU 約 20 回・CPU 約 10 回）")
    ap.add_argument("--keep", choices=KEEP_CHOICES, default=DEFAULT_KEEP,
                    help="保存する話者: last = 最後 / best = 検証 loss が一番低かったとき（検証が無ければ最後）")
    ap.add_argument("--stop-file", default=None, help="このファイルができたら、その時点の話者を保存して終える")
    ap.add_argument("--verify-text", type=int, default=1,
                    help="付属テキストも Haas-ja で確かめ、大きく違うものは書き起こしに置き換える（0 で確かめない）")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    # コマンドから直接動かしたときも、エディタと同じ所にモデルを置く
    os.environ.setdefault("HF_HOME", str(BOX_ROOT / ".cache" / "huggingface"))
    try:
        result = run(args)
    except TrainError as exc:
        emit("error", message=str(exc))
        return 2
    except Exception as exc:  # noqa: BLE001 - エンジンに理由を返す
        import traceback
        emit("error", message=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-4000:])
        return 1
    emit("done", result=result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
