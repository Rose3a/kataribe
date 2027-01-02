"""ASR のトークン時刻から、セリフ文字ごとの時間アンカーを作る。

口パクのタイムラインは、セリフの文字数から比例配分すると数十ミリ秒ずれる。
ここでは生成音声を ASR（Haas-ja-v1.5 の ONNX int8 版を onnxruntime の CPU で）へ通し、
「どの文字がいつ発話されたか」を実測してタイムラインの基準にする。

- ASR はあくまで時刻の取得用。文字の対応は入力セリフ（既知）を正とする。
- Haas（TDT）はトークンを声より遅れて出す。遅れはほぼ一定（合成音声 80 本で中央値 0.55 秒、
  8 割が 0.46〜0.65 秒）なので、一律に TIME_SHIFT_SECONDS だけ前へずらす。
  ずらした後は、声の始まりと「、」の後の間の終わりに、前の Parakeet より合った
  （0.1 秒以内 88%・0.2 秒以内 92%。kataribe/work/haas_v15/offset_check.py）。
- モデルが無いときは初回利用時に自動で取得する（`ensure_asr_model`）。
  取得に失敗した場合だけ available=False を返し、呼び出し側は推定へ戻す。
"""
from __future__ import annotations

import base64
import functools
import io
import json
import os
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent  # irodori-tts
REPO_ROOT = ROOT.parent
VENDOR_DIR = Path(__file__).resolve().parent / "vendor"  # 同梱の haas_onnx（Apache-2.0）
MODEL_DIR = Path(os.environ.get("IRODORI_ASR_DIR", str(REPO_ROOT / "models" / "asr")))
MODEL_NAME = "Haas-ja-v1.5-int8"

# 初回利用時に取得するモデル（third-intelligence/Haas-ja-v1.5-ONNX の int8 版、Apache-2.0）。
# 使うファイルだけ取る（ストリーミング用 encoder・ONNX 版の decoder・話者の網は使わない）。
# 取得元はリビジョン固定。差し替えたいときは環境変数で上書きする。
ASR_REPO = os.environ.get("IRODORI_ASR_REPO", "third-intelligence/Haas-ja-v1.5-ONNX")
ASR_REVISION = os.environ.get(
    "IRODORI_ASR_REVISION",
    "c456bae7792f550169e40c6141ce311f112795c7")
ASR_FILES = {
    f"{MODEL_NAME}/config.json": 829,
    f"{MODEL_NAME}/decoder.bin": 25_019_004,
    f"{MODEL_NAME}/encoder.onnx": 1_046_376,
    f"{MODEL_NAME}/encoder_weights.bin": 655_100_928,
    f"{MODEL_NAME}/mel_filterbank.f32": 131_584,
    f"{MODEL_NAME}/mel_window.f32": 1_600,
    f"{MODEL_NAME}/tokenizer.json": 405_686,
    f"{MODEL_NAME}/vocab.json": 23_661,
}
# トークンの時刻を前へずらす秒数（上の説明）。0 未満にはしない。
TIME_SHIFT_SECONDS = float(os.environ.get("IRODORI_ASR_TIME_SHIFT", "0.56"))
# 音声の前後に足す無音（秒）。Haas は声より遅れてトークンを出すので、音声が声の直後で終わると
# 最後の数文字を終わりぎわにまとめて出し、文末の時刻が詰まって早くなる。後ろに無音を足して余裕を持たせる。
HEAD_PAD_SECONDS = float(os.environ.get("IRODORI_ASR_HEAD_PAD", "0"))
TAIL_PAD_SECONDS = float(os.environ.get("IRODORI_ASR_TAIL_PAD", "1.0"))
# 使わない時間がこれ（分）を超えたらモデルを手放す（RAM 約 1GB）。0 なら手放さない。設定 asr_idle_minutes。
DEFAULT_IDLE_MINUTES = 10
# これより長い音声は、静かな所で分けて読む（Haas の 1 回の上限は 30 秒）
CHUNK_SECONDS = 30.0

_download_lock = threading.Lock()
_download_thread: threading.Thread | None = None
_download_error: str | None = None
_UNSET = object()


def model_ready(folder: Path | None = None, files: dict | None = None) -> bool:
    """必要なファイルが想定サイズで揃っているか。"""
    folder = Path(folder or MODEL_DIR)
    files = files or ASR_FILES
    for name, size in files.items():
        target = folder / name
        if not target.is_file() or target.stat().st_size != size:
            return False
    return True


def _fetch(folder: Path, files: dict, progress=None, log=None) -> None:
    from huggingface_hub import hf_hub_download

    folder.mkdir(parents=True, exist_ok=True)
    total = len(files)
    for index, (name, size) in enumerate(files.items(), start=1):
        target = folder / name
        if target.is_file() and target.stat().st_size == size:
            continue
        percent = int(5 + 80 * (index - 1) / max(total, 1))
        if progress:
            progress(f"ASRモデルを取得中: {name}", percent)
        if log:
            log(f"ASR model download: {name} ({size} bytes) from {ASR_REPO}@{ASR_REVISION[:12]}")
        hf_hub_download(ASR_REPO, name, revision=ASR_REVISION, local_dir=str(folder))
        actual = target.stat().st_size if target.is_file() else 0
        if actual != size:
            raise RuntimeError(
                f"{name} のサイズが想定と違います（{actual} != {size}）。取得をやり直してください")
    if progress:
        progress("ASRモデルの取得完了", 90)


def ensure_asr_model(progress=None, log=None, wait_seconds: float = 0.0,
                     folder: Path | None = None, files: dict | None = None) -> dict:
    """モデルが無ければ取得する。

    ダウンロードは専用スレッドで走らせ、`wait_seconds` 秒だけ待って状態を返す。
    待ち切れなくても取得は続くので、次の呼び出しで揃っていれば使える。
    """
    global _download_thread, _download_error

    folder = Path(folder or MODEL_DIR)
    files = files or ASR_FILES
    if model_ready(folder, files):
        return {"ready": True, "pending": False, "error": None, "folder": str(folder)}

    with _download_lock:
        if _download_thread is None or not _download_thread.is_alive():
            _download_error = None

            def run():
                global _download_error
                try:
                    _fetch(folder, files, progress, log)
                except Exception as exc:  # noqa: BLE001
                    _download_error = str(exc)
                    if log:
                        log(f"ASR model download failed: {exc}")
                    if progress:
                        progress("ASRモデルの取得に失敗", 0, False)

            _download_thread = threading.Thread(target=run, name="asr-model-fetch", daemon=True)
            _download_thread.start()
        thread = _download_thread

    if wait_seconds:
        thread.join(timeout=float(wait_seconds))
    ready = model_ready(folder, files)
    if ready and progress:
        progress("ASRモデルの取得完了", 100, False)
    return {"ready": ready, "pending": thread.is_alive(), "error": _download_error,
            "folder": str(folder)}


def asr_package_error() -> str:
    """onnxruntime 未導入時に出す案内（通常はセットアップで入っている）。"""
    return ("onnxruntime が入っていません。"
            "uv pip install --python .local\\venv\\Scripts\\python.exe --no-deps -r tools\\requirements-asr.txt "
            "を実行してから、もう一度読み込んでください")


SAMPLE_RATE = 16000
FRAME_SECONDS = 0.08  # FastConformer の 8x サブサンプリング（10ms hop）

# 時刻を持たない文字（句読点・記号）は前後の文字から補間する
_PUNCTUATION = set(" 　、。，．！？!?,.・:;；「」『』（）()[]{}〈〉《》…‥~〜ー-―—’‘“”\"'+=*/\\|｜@#$%^&_`")


# 声の切れ目になる記号（伸ばす「ー」「〜」は切れ目にしない）
_PAUSE_MARKS = set(" 　、。，．！？!?,.…‥")
# 聞き取れた文字がこれより少ない行（驚き・息・泣きなど）は ASR を使わず、声のある所へ並べる
MIN_MATCHED_RATIO = 0.5


def pause_groups(text: str) -> list[int]:
    """セリフを声の切れ目になる記号で区切った、まとまりごとの文字数（normalize 後の数え方）。"""
    groups, count = [], 0
    for char in text:
        if char in _PAUSE_MARKS or char.isspace():
            if count:
                groups.append(count)
            count = 0
        elif normalize(char):
            count += 1
    if count:
        groups.append(count)
    return groups


def to_hiragana(char: str) -> str:
    code = ord(char)
    if 0x30A1 <= code <= 0x30F6:
        return chr(code - 0x60)
    if char == "ン":
        return "ん"
    if char == "ッ":
        return "っ"
    return char


def normalize(text: str) -> str:
    out = []
    for char in text:
        if char in _PUNCTUATION or char.isspace():
            continue
        out.append(to_hiragana(char))
    return "".join(out)


def _align(reference: str, hypothesis: str) -> list[int | None]:
    """文字列の単調アラインメント。reference[i] に対応する hypothesis の位置を返す。"""
    import difflib
    n, m = len(reference), len(hypothesis)
    mapping: list[int | None] = [None] * n
    if n == 0 or m == 0:
        return mapping
    matcher = difflib.SequenceMatcher(None, reference, hypothesis, autojunk=False)
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            mapping[a + k] = b + k
    return mapping


def decode_wav(payload: bytes) -> np.ndarray:
    """WAV(bytes) を 16kHz モノラルの float32 へ。

    Python の wave モジュールは float32 WAV（この箱の生成音声）を読めないので、
    RIFF チャンクを自前で走査する。
    """
    if payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE payload")
    offset = 12
    fmt: dict | None = None
    data: bytes | None = None
    while offset + 8 <= len(payload):
        chunk_id = payload[offset : offset + 4]
        size = int.from_bytes(payload[offset + 4 : offset + 8], "little")
        body = payload[offset + 8 : offset + 8 + size]
        if chunk_id == b"fmt ":
            fmt = {
                "format": int.from_bytes(body[0:2], "little"),
                "channels": int.from_bytes(body[2:4], "little"),
                "rate": int.from_bytes(body[4:8], "little"),
                "bits": int.from_bytes(body[14:16], "little"),
            }
        elif chunk_id == b"data":
            data = body
        offset += 8 + size + (size % 2)
    if fmt is None or data is None:
        raise ValueError("WAV is missing fmt/data chunk")

    channels = max(1, fmt["channels"])
    bits = fmt["bits"]
    audio_format = fmt["format"]
    if audio_format == 3 or (audio_format == 0xFFFE and bits == 32):
        samples = np.frombuffer(data, dtype="<f4").astype(np.float32)
    elif bits == 16:
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif bits == 32:
        samples = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
    elif bits == 8:
        samples = (np.frombuffer(data, dtype="u1").astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV format: {audio_format} / {bits} bit")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    rate = fmt["rate"]
    if rate != SAMPLE_RATE:
        samples = resample(samples, rate, SAMPLE_RATE)
    return np.ascontiguousarray(samples, dtype=np.float32)


def resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """整数比は間引き＋平均、それ以外は線形補間。ASR の入力用なので十分。"""
    if source_rate == target_rate:
        return samples
    try:
        from scipy.signal import resample_poly  # type: ignore

        from math import gcd

        divisor = gcd(int(source_rate), int(target_rate))
        return resample_poly(
            samples, target_rate // divisor, source_rate // divisor
        ).astype(np.float32)
    except Exception:
        length = int(round(samples.size * target_rate / source_rate))
        if length <= 0:
            return np.zeros(0, dtype=np.float32)
        source_positions = np.linspace(0.0, samples.size - 1, num=samples.size)
        target_positions = np.linspace(0.0, samples.size - 1, num=length)
        return np.interp(target_positions, source_positions, samples).astype(np.float32)


def pieces_with_times(detokenize, records: list[tuple[int, float]]) -> tuple[str, list[str], list[float]]:
    """[(トークン id, 秒)] を、トークンごとの文字列と秒に直す（O(T)）。"""
    pending: list[int] = []
    out_parts: list[str] = []
    tokens: list[str] = []
    stamps: list[float] = []
    for token, seconds in records:
        pending.append(token)
        added = detokenize(pending)
        if not added or added.endswith("\ufffd"):
            continue  # 文字になりきっていないバイト（続くトークンで 1 文字になる）
        pending.clear()
        out_parts.append(added)
        tokens.append(added)
        stamps.append(seconds)
    if pending:
        tail = detokenize(pending)
        if tail:
            out_parts.append(tail)
    return "".join(out_parts), tokens, stamps


def log_mel(frontend, audio: np.ndarray) -> np.ndarray:
    """同梱の MelFrontend（runtime.py）と同じ特徴量を、FFT・パワー・フィルタバンク・log だけ float64 で計算する。

    同梱版は float32 の FFT と行列積で、その丸めが実装ごとに違う（numpy と Rust でずれ、encoder の int8 化で
    大きくなる）。float64 で計算して最後に float32 へ丸めると、Rust 版（src/asr_timeline.rs）と同じ値になる。"""
    config = frontend.config
    x = np.asarray(audio, dtype=np.float32).ravel()
    frames = x.size // config.hop
    if frames == 0:
        return np.zeros((config.n_mels, 0), dtype=np.float32)
    half = config.n_fft // 2
    sig = np.zeros(x.size + 2 * half, dtype=np.float32)
    sig[half] = x[0]
    if x.size > 1:
        sig[half + 1 : half + x.size] = x[1:] - np.float32(config.preemph) * x[:-1]
    index = np.arange(config.n_fft)[None, :] + config.hop * np.arange(frames)[:, None]
    windowed = (sig[index] * frontend.window).astype(np.float64)
    spectrum = np.fft.rfft(windowed, n=config.n_fft, axis=1)
    power = spectrum.real ** 2 + spectrum.imag ** 2
    mel = np.log(frontend.filterbank.astype(np.float64) @ power.T + float(np.float32(config.log_guard)))
    mel64 = mel.astype(np.float32).astype(np.float64)
    mean = mel64.mean(axis=1, keepdims=True)
    if frames > 1:
        std = np.sqrt(((mel64 - mean) ** 2).sum(axis=1, keepdims=True) / (frames - 1))
    else:
        std = np.zeros_like(mean)
    return ((mel64 - mean) / (std + config.std_eps)).astype(np.float32)


def voiced_segments(samples: np.ndarray, gap_seconds: float = 0.12, floor_db: float = 35.0) -> list[tuple[float, float]]:
    """音量で見た「声のある所」の [(始まり, 終わり)]（秒）。gap_seconds より短い切れ目はつなぐ。"""
    hop = SAMPLE_RATE // 100
    x = np.asarray(samples, dtype=np.float64).ravel()
    if x.size < 400:
        return []
    rms = np.sqrt(np.convolve(x * x, np.ones(400) / 400, "same")[::hop])
    db = 20 * np.log10(rms + 1e-9)
    voiced = db > max(float(db.max()) - floor_db, -60.0)
    segments: list[tuple[float, float]] = []
    start = None
    for i, on in enumerate(np.append(voiced, False)):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if segments and (start - segments[-1][1] * 100) * 0.01 < gap_seconds:
                segments[-1] = (segments[-1][0], i * 0.01)
            else:
                segments.append((start * 0.01, i * 0.01))
            start = None
    return segments


def spread_over_voice(segments: list[tuple[float, float]], begin: float, end: float, count: int) -> list[float]:
    """[begin, end] のうち声のある所だけを使って、count 文字の始まりを等間隔に置く（間の無音は飛ばす）。"""
    parts = [(max(a, begin), min(b, end)) for a, b in segments if min(b, end) > max(a, begin)]
    total = sum(b - a for a, b in parts)
    if count <= 0:
        return []
    if total <= 0:
        return [begin + (end - begin) * i / count for i in range(count)]
    starts = []
    for i in range(count):
        rest = total * i / count
        for a, b in parts:
            if rest < b - a:
                starts.append(a + rest)
                break
            rest -= b - a
    return starts


class AsrTimeline:
    """Haas-ja-v1.5（ONNX int8）を遅延ロードして使い回す。

    win-triton が使える環境では triton_asr（CUDA + Triton）で GPU 実行し、
    使えない・VRAM 不足・エラー時は onnxruntime（CPU）+ haas_onnx（numpy）へ自動で戻す。"""

    def __init__(self, folder: Path = MODEL_DIR, threads: int = 0, files: dict | None = None,
                 time_shift: float = TIME_SHIFT_SECONDS, head_pad: float = HEAD_PAD_SECONDS,
                 tail_pad: float = TAIL_PAD_SECONDS, use_triton: bool | None = None):
        self.folder = Path(folder)
        self.files = files or ASR_FILES
        self.directory = self.folder / MODEL_NAME
        self.threads = int(threads) or self.auto_threads()
        self.idle_seconds = DEFAULT_IDLE_MINUTES * 60.0
        self.last_used = time.monotonic()
        self._busy = 0
        self._watcher: threading.Thread | None = None
        self.log = None  # 手放したときなどの記録先（エンジンが渡す）
        self.time_shift = float(time_shift)
        self.head_pad = max(0.0, float(head_pad))
        self.tail_pad = max(0.0, float(tail_pad))
        self._use_triton: bool | None = use_triton
        self._backend: str | None = None
        self._model = None
        self._lock = threading.Lock()
        self._reload_needed = False
        self._error: str | None = None
        self.last_seconds: float | None = None

    @property
    def available(self) -> bool:
        return model_ready(self.folder, self.files)

    @property
    def using_triton(self) -> bool:
        return self._backend == "triton"

    @staticmethod
    def auto_threads() -> int:
        """スレッド数の自動の値: 論理 CPU の 1/4（最低 2）。"""
        return max(2, (os.cpu_count() or 4) // 4)

    def _release_locked(self) -> bool:
        model = self._model
        if model is None:
            self._backend = None
            return False
        self._model = None
        self._backend = None
        triton_model = model.get("triton") if isinstance(model, dict) else None
        if triton_model is not None:
            try:
                triton_model.close()
            except Exception:  # noqa: BLE001
                pass
        return True

    def release(self) -> bool:
        """読み込み済みのモデルを手放す（GPU 経路なら VRAM も返す）。処理中は終了後に手放す。"""
        with self._lock:
            if self._busy > 0:
                self._reload_needed = self._model is not None
                return False
            self._reload_needed = False
            released = self._release_locked()
        if released:
            import gc

            gc.collect()
        return released

    def configure(self, threads: int | None = None, idle_minutes: float | None = None,
                  use_triton: bool | None = _UNSET) -> None:
        """設定 asr_threads（0 は自動）・asr_idle_minutes（0 は手放さない）・use_triton を反映する。

        onnxruntime のスレッド数や実行先は読み込むときに決まるので、変わったら読み込み済みのモデルを
        手放し、次に使うときに新しい設定で読み直す。処理中は終了後に手放す。"""
        with self._lock:
            if threads is not None:
                wanted = int(threads) or self.auto_threads()
                if wanted != self.threads:
                    self.threads = wanted
                    if self._model is not None:
                        if self._busy > 0:
                            self._reload_needed = True
                        else:
                            self._release_locked()
                            self._note(f"asr timeline: released the ASR model (threads -> {wanted})")
            if idle_minutes is not None:
                self.idle_seconds = max(0.0, float(idle_minutes)) * 60.0
            if use_triton is not _UNSET and use_triton != self._use_triton:
                self._use_triton = use_triton
                if self._model is not None:
                    if self._busy > 0:
                        self._reload_needed = True
                    else:
                        self._release_locked()
                        self._note(f"asr timeline: released the ASR model (use_triton -> {use_triton})")

    def release_if_idle(self, now: float | None = None) -> bool:
        """使わない時間が idle_seconds を超えていたらモデルを手放す（測っている途中は手放さない）。"""
        with self._lock:
            if self._model is None or self._busy or self.idle_seconds <= 0:
                return False
            if (time.monotonic() if now is None else now) - self.last_used < self.idle_seconds:
                return False
            self._release_locked()
        self._note(f"asr timeline: released the ASR model after {self.idle_seconds / 60:g} idle minutes")
        import gc

        gc.collect()
        return True

    def _note(self, message: str) -> None:
        if self.log is not None:
            try:
                self.log(message)
            except Exception:  # noqa: BLE001
                pass

    def _watch_idle(self) -> None:
        while True:
            time.sleep(15.0)
            self.release_if_idle()

    def status(self) -> dict:
        return {
            "available": self.available,
            "loaded": self._model is not None,
            "backend": self._backend,
            "threads": self.threads,
            "idleMinutes": self.idle_seconds / 60.0,
            "model": MODEL_NAME,
            "sampleRate": SAMPLE_RATE,
            "resolution": FRAME_SECONDS,
            "timeShift": self.time_shift,
            "error": self._error,
            "lastSeconds": self.last_seconds,
        }

    def _ensure_cpu_locked(self):
        import onnxruntime as ort

        if str(VENDOR_DIR) not in sys.path:
            sys.path.append(str(VENDOR_DIR))
        from haas_onnx.decoder import NativeDecoderSession, NativeDecoderWeights
        from haas_onnx.runtime import (QUIET_WINDOW_SECONDS, SEARCH_SECONDS, MelConfig, MelFrontend,
                                       Tokenizer, split_at_quiet_points)

        config = json.loads((self.directory / "config.json").read_text(encoding="utf-8"))
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = max(1, int(self.threads))
        options.inter_op_num_threads = 1
        self._model = {
            "config": config,
            "frontend": functools.partial(log_mel, MelFrontend(self.directory, MelConfig(**config["mel"]))),
            "tokenizer": Tokenizer(self.directory, config["punctuation"]),
            "weights": NativeDecoderWeights(self.directory / "decoder.bin"),
            "encoder": ort.InferenceSession(str(self.directory / "encoder.onnx"), options,
                                            providers=["CPUExecutionProvider"]),
            "session": NativeDecoderSession,
            "split": split_at_quiet_points,
            "search": SEARCH_SECONDS,
            "quiet": QUIET_WINDOW_SECONDS,
        }
        self._backend = "cpu"
        return self._model

    def _try_ensure_triton_locked(self):
        try:
            import triton_asr
        except Exception:  # noqa: BLE001
            return None
        if not triton_asr.supported():
            return None
        if not triton_asr.enough_vram():
            self._note("asr timeline: not enough free VRAM for win-triton, falling back to CPU")
            return None
        try:
            config = json.loads((self.directory / "config.json").read_text(encoding="utf-8"))
            triton_model = triton_asr.TritonHaasModel(self.directory, config=config)
            self._model = {
                "config": config,
                "triton": triton_model,
                "tokenizer": triton_model.tokenizer,
                "split": triton_model.split,
                "search": triton_model.search,
                "quiet": triton_model.quiet,
            }
            self._backend = "triton"
            return self._model
        except Exception as exc:  # noqa: BLE001
            self._note(f"asr timeline: win-triton load failed, falling back to CPU ({type(exc).__name__}: {exc})")
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            return None

    def _ensure(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            if not self.available:
                raise RuntimeError(f"ASR model not found: {self.directory}")
            if self._use_triton is not False:
                loaded = self._try_ensure_triton_locked()
            else:
                loaded = None
            if loaded is None:
                loaded = self._ensure_cpu_locked()
            self.last_used = time.monotonic()
            if self._watcher is None:
                self._watcher = threading.Thread(target=self._watch_idle, name="asr-idle-release", daemon=True)
                self._watcher.start()
            return loaded

    def _encode(self, model: dict, mel: np.ndarray) -> np.ndarray:
        """メル [n_mels, T] → joint へ入れる encoder 出力 [T', joint_hidden]（話者の条件付けなし）。"""
        config = model["config"]
        feeds = {"mel": mel[None].astype(np.float32)}
        dim = config.get("speaker_embedding_dim")
        if dim:
            feeds["speaker_embedding"] = np.zeros((1, dim), dtype=np.float32)
            feeds["speaker_weight"] = np.zeros((1,), dtype=np.float32)
        projected, length = model["encoder"].run(None, feeds)
        return np.ascontiguousarray(projected[0, : int(length[0])], dtype=np.float32)

    def _transcribe_triton(self, model: dict, triton_model, samples: np.ndarray) -> dict:
        config = model["config"]
        x = np.ascontiguousarray(samples, dtype=np.float32).ravel()
        hop = int(config["mel"]["hop"])
        head = np.zeros(int(self.head_pad * SAMPLE_RATE), dtype=np.float32)
        tail = np.zeros(int(self.tail_pad * SAMPLE_RATE), dtype=np.float32)
        limit = int((CHUNK_SECONDS - self.head_pad - self.tail_pad) * SAMPLE_RATE)
        ranges = [(0, x.size)] if x.size <= limit else model["split"](
            x, limit, int(model["search"] * SAMPLE_RATE), int(model["quiet"] * SAMPLE_RATE))
        frame = hop * int(config["subsampling"]) / SAMPLE_RATE
        text, tokens, stamps = "", [], []
        for start, stop in ranges:
            if stop - start < 2 * hop:
                continue
            chunk = np.concatenate([head, x[start:stop], tail])
            records = triton_model.transcribe_chunk(
                chunk, start / SAMPLE_RATE - self.head_pad, frame)
            piece_text, piece_tokens, piece_stamps = pieces_with_times(model["tokenizer"].text, records)
            text += piece_text
            tokens += piece_tokens
            end = stop / SAMPLE_RATE  # 足した無音の中には置かない
            stamps += [min(end, max(start / SAMPLE_RATE, s - self.time_shift)) for s in piece_stamps]
        return {"text": text, "tokens": tokens, "timestamps": stamps}

    def transcribe(self, samples: np.ndarray) -> dict:
        model = self._ensure()
        triton_model = model.get("triton")
        if triton_model is not None:
            try:
                return self._transcribe_triton(model, triton_model, samples)
            except Exception as exc:  # noqa: BLE001
                is_oom = False
                try:
                    import torch
                    is_oom = isinstance(exc, torch.cuda.OutOfMemoryError)
                except Exception:  # noqa: BLE001
                    pass
                if not is_oom:
                    raise
                self._note("asr timeline: GPU out of memory, falling back to CPU")
                with self._lock:
                    if self._busy <= 1:
                        self._release_locked()
                        try:
                            import torch
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:  # noqa: BLE001
                            pass
                    else:
                        self._reload_needed = True
                    model = self._ensure_cpu_locked()
        config = model["config"]
        x = np.ascontiguousarray(samples, dtype=np.float32).ravel()
        hop = int(config["mel"]["hop"])
        head = np.zeros(int(self.head_pad * SAMPLE_RATE), dtype=np.float32)
        tail = np.zeros(int(self.tail_pad * SAMPLE_RATE), dtype=np.float32)
        limit = int((CHUNK_SECONDS - self.head_pad - self.tail_pad) * SAMPLE_RATE)
        ranges = [(0, x.size)] if x.size <= limit else model["split"](
            x, limit, int(model["search"] * SAMPLE_RATE), int(model["quiet"] * SAMPLE_RATE))
        frame = hop * int(config["subsampling"]) / SAMPLE_RATE
        text, tokens, stamps = "", [], []
        for start, stop in ranges:
            if stop - start < 2 * hop:
                continue
            mel = model["frontend"](np.concatenate([head, x[start:stop], tail]))
            if mel.shape[1] == 0:
                continue
            projected = self._encode(model, mel)
            records: list[tuple[int, float]] = []
            session = model["session"](model["weights"], config["durations"], config["max_symbols"], mode=0)
            emit = session._emit

            def record(token, t, emit=emit, records=records, offset=start / SAMPLE_RATE - self.head_pad):
                records.append((int(token), offset + int(t) * frame))
                emit(token, t)

            session._emit = record  # 出したトークンのフレームを拾う（同梱コードは変えない）
            session.decode_chunk(projected, [])
            piece_text, piece_tokens, piece_stamps = pieces_with_times(model["tokenizer"].text, records)
            text += piece_text
            tokens += piece_tokens
            end = stop / SAMPLE_RATE  # 足した無音の中には置かない
            stamps += [min(end, max(start / SAMPLE_RATE, s - self.time_shift)) for s in piece_stamps]
        return {"text": text, "tokens": tokens, "timestamps": stamps}

    @staticmethod
    def _spread_by_voice(text: str, reference: str, samples: np.ndarray) -> list[dict]:
        """ASR を使わずに、文字を音量で見た声のある所へ並べる。

        「……」などで区切ったまとまりごとに、声のかたまりへ置く（かたまりの方が多いときは、切れ目の
        短いものからつないで数を合わせる。「ひっく」の「っ」の無音などで切れるため）。まとまりの方が多いときは、
        声のある所全体に等間隔に置く。どちらも間の無音は飛ばす。"""
        segments = voiced_segments(samples)
        duration = samples.size / SAMPLE_RATE
        groups = pause_groups(text)
        windows = list(segments)
        while groups and len(windows) > len(groups):
            k = min(range(len(windows) - 1), key=lambda i: windows[i + 1][0] - windows[i][1])
            windows[k:k + 2] = [(windows[k][0], windows[k + 1][1])]
        starts: list[float] = []
        ends: list[float] = []
        if segments and len(groups) == len(windows) and sum(groups) == len(reference):
            for count, (begin, finish) in zip(groups, windows):
                part = spread_over_voice(segments, begin, finish, count)
                starts += part
                ends += part[1:] + [finish]
        else:
            begin = segments[0][0] if segments else 0.0
            finish = segments[-1][1] if segments else duration
            starts = spread_over_voice(segments, begin, finish, len(reference))
            ends = starts[1:] + [finish]
        return [{"char": char, "start": round(start, 3), "end": round(end, 3)}
                for char, start, end in zip(reference, starts, ends)]

    @staticmethod
    def _fill_unmatched(reference: str, anchors: list, samples: np.ndarray) -> None:
        """ASR が聞き取れなかった文字（驚き・息・泣きなど）に時刻を付ける。

        続けて抜けた文字は、前後の聞き取れた文字の間（文頭・文末なら声の始まり・終わりまで）の、
        音量で見て声のある所に等間隔で置く。間に声のある所が無いときは前の文字のすぐ後ろへ置く。"""
        if all(anchor is not None for anchor in anchors):
            return
        segments = voiced_segments(samples)
        voice_on = segments[0][0] if segments else 0.0
        voice_off = segments[-1][1] if segments else samples.size / SAMPLE_RATE
        index = 0
        while index < len(anchors):
            if anchors[index] is not None:
                index += 1
                continue
            stop = index
            while stop < len(anchors) and anchors[stop] is None:
                stop += 1
            count = stop - index
            begin = anchors[index - 1]["end"] if index > 0 else voice_on
            finish = anchors[stop]["start"] if stop < len(anchors) else voice_off
            if finish - begin >= FRAME_SECONDS * count * 0.5:
                starts = spread_over_voice(segments, begin, finish, count)
                ends = starts[1:] + [finish]
            elif index == 0:
                starts = [max(0.0, finish - FRAME_SECONDS)] * count
                ends = [finish] * count
            else:
                starts = [begin] * count
                ends = [max(begin, finish) if stop < len(anchors) else begin + FRAME_SECONDS] * count
            for offset in range(count):
                anchors[index + offset] = {"char": reference[index + offset], "start": round(starts[offset], 3),
                                           "end": round(ends[offset], 3)}
            index = stop

    def anchors(self, text: str, samples: np.ndarray) -> dict:
        """入力セリフの文字ごとに (char, start, end) を返す。"""
        with self._lock:
            self._busy += 1
        try:
            started = time.perf_counter()
            asr = self.transcribe(samples)
            self.last_seconds = round(time.perf_counter() - started, 2)
        finally:
            released = False
            with self._lock:
                self._busy -= 1
                self.last_used = time.monotonic()
                if self._busy == 0 and self._reload_needed:
                    self._reload_needed = False
                    released = self._release_locked()
            if released:
                import gc

                gc.collect()

        reference = normalize(text)
        # ASR トークンは複数文字を含むことがあるので、文字単位へ展開する
        hypothesis_chars: list[str] = []
        hypothesis_times: list[float] = []
        for token, timestamp in zip(asr["tokens"], asr["timestamps"]):
            for char in normalize(token):
                hypothesis_chars.append(char)
                hypothesis_times.append(float(timestamp))
        if hypothesis_chars:
            # 最後の文字の終端はトークンの次の時刻（無ければ +1フレーム）
            hypothesis_times.append(hypothesis_times[-1] + FRAME_SECONDS)

        mapping = _align(reference, "".join(hypothesis_chars))
        if reference and sum(p is not None for p in mapping) < MIN_MATCHED_RATIO * len(reference):
            return self._result(text, asr, self._spread_by_voice(text, reference, samples), samples)
        anchors: list[dict | None] = []
        for index in range(len(reference)):
            position = mapping[index]
            if position is None:
                anchors.append(None)
                continue
            start = hypothesis_times[position]
            end = hypothesis_times[position + 1] if position + 1 < len(hypothesis_times) else start + FRAME_SECONDS
            anchors.append({"char": reference[index], "start": round(start, 3), "end": round(end, 3)})
        self._fill_unmatched(reference, anchors, samples)
        return self._result(text, asr, anchors, samples)

    def _result(self, text: str, asr: dict, anchors: list, samples: np.ndarray) -> dict:
        return {
            "text": text,
            "asrText": asr["text"],
            "anchors": anchors,
            "resolution": FRAME_SECONDS,
            "audioSeconds": round(samples.size / SAMPLE_RATE, 3),
            "asrSeconds": self.last_seconds,
        }


_DEFAULT: AsrTimeline | None = None


def default_timeline() -> AsrTimeline:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = AsrTimeline()
    return _DEFAULT
