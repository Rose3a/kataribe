"""BF16 TensorRT Irodori-TTS wrapper with speaker cassette and HTTP server.

Single-process resident engine; switching speakers reuses the GPU plan and
reloads only the .speaker.safetensors embedding. Falls back to PyTorch when
CUDA is unavailable, the fallback plan cannot be loaded, or the user opts
in via IRODORI_BACKEND=torch.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import struct
import sys
import time
import threading
from pathlib import Path
from typing import Iterable, Optional

import torch
import adaln_pre
import console_ui
import long_text
from stream_decode import StreamingDecode, current_sink

# ---------------------------------------------------------------- defaults
# 既定値はこのリポジトリからの相対で決める。開発機の絶対パスは置かない。
# 別の場所に置いた資産を使うときは IRODORI_* 環境変数で明示する。
BOX_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EMBED_DIRS: tuple[Path, ...] = (
    BOX_ROOT / "speakers",
    Path(__file__).resolve().parents[1] / "embeddings",
)
DEFAULT_PLAN_PATH = BOX_ROOT / "irodori-tts" / "bf16-fallback" / "fallback_bf16.plan"
DEFAULT_CHECKPOINT = BOX_ROOT / "models" / "model.safetensors"
DEFAULT_HF_HOME = BOX_ROOT / ".cache" / "huggingface"
DEFAULT_RUNTIME_DIR = BOX_ROOT / "runtime"
DEFAULT_PYTHON = BOX_ROOT / ".local" / "venv" / "Scripts" / "python.exe"
DEFAULT_CACHE_DIR = BOX_ROOT / ".cache" / "irodori-tts-cache"
MAX_HTTP_BODY = 16 * 1024 * 1024
# blockwise 対応モデルで、セリフの末尾に残す無音の上限（秒）
BLOCKWISE_TAIL_SILENCE_MAX = 0.3
# blockwise 対応モデルで、長さの予測のうち文頭 <s> と文末の記号のトークンが足すフレーム数の合計の上限
# （25 フレーム/秒）。時間予測はトークンごとの長さの和で、<s> が毎回約 0.85 秒、短い言い切りの文では文末の「。」も
# 1〜1.7 秒を足し、短い文ほど長さが余って繰り返しや余計な発言で埋めていた。中身の言葉の長さはそのまま使う。
# 一律に長さを縮める（以前の ×0.91）より短い文だけが縮む。8・12・16 を聞き比べ、12 が自然という判断。
BLOCKWISE_EDGE_CAP_FRAMES = 12.0
# 続きの行の先頭に足す余白（フレーム、仮）。前のセリフが言い切って終わるなら長く、読点や句読点なしで続く形なら短く
BLOCKWISE_LEAD_AFTER_STOP = 20
BLOCKWISE_LEAD_CONTINUING = 2
BLOCKWISE_STOP_CHARS = "。！？!?…」』）)"
# v5 continuation: 時間予測は新しい文の分だけで、続きの行の頭に入る間（0.7〜1.0 秒）を数えない。
# その分を足して作り、まだ途中で切れた行だけ、読み終わるまで約 1.2 倍ずつ長くして作り直す
# （work/v5_cont_cutoff で遅めの 4 話者 504 行の途切れが 117 → 10 行）。
V5_CONT_LEAD_FRAMES = 20  # 0.8 秒
V5_CONT_MAX_RETRIES = 3
V5_CONT_TAIL_MAX = 0.3  # 余った末尾の無音はこの秒数まで
# 生成後の先頭の余剰無音は前の行の末尾無音と合わせて V5_CONT_GAP_MAX 秒までに整える。
V5_CONT_GAP_MAX = 0.35
_TRAILING_TAGS_RE = re.compile(r"(?:\s*(?:</?[a-zA-Z0-9_-]+>|\[[^\[\]]*\]))+\s*$")


def blockwise_lead_frames(prev_text: Optional[str]) -> int:
    """前のセリフの終わり方から余白を決める。文が分からないときは言い切りの扱い（従来どおり）。"""
    cleaned = _TRAILING_TAGS_RE.sub("", (prev_text or "").rstrip()).rstrip()
    last = cleaned[-1:]
    if not last or last in BLOCKWISE_STOP_CHARS:
        return BLOCKWISE_LEAD_AFTER_STOP
    return BLOCKWISE_LEAD_CONTINUING


# v2 は prefix を 20 秒まで学習したが、10 秒を超える例は少ないので 15 秒までにする
BLOCKWISE_V2_PREFIX_SECONDS = 15.0
_prefix_seconds_cache: dict[str, Optional[float]] = {}


def blockwise_prefix_seconds(checkpoint: str) -> Optional[float]:
    """前の行から見せる長さの上限（秒）をモデルが持っていれば返す。無ければ None（ランタイムの既定）。

    HF の rose3/Irodori-TTS-v4.1-Small-Blockwise は v1 を v2 で上書きしたので、名前では見分けられない。
    v2 のチェックポイント（FP32・bf16・W8A8）はメタデータ blockwise_prefix_seconds を持つ。上書きの前に
    手元に置いた v2（Irodori-TTS-v4.1-Small-Blockwise-v2、メタデータ無し）はフォルダ名で見分ける。"""
    if checkpoint not in _prefix_seconds_cache:
        value = None
        path = Path(checkpoint)
        if path.suffix == ".safetensors" and path.is_file():
            from safetensors import safe_open
            with safe_open(str(path), "pt") as f:
                value = (f.metadata() or {}).get("blockwise_prefix_seconds")
        if value is not None:
            _prefix_seconds_cache[checkpoint] = float(value)
        elif "blockwise-v2" in checkpoint.replace("\\", "/").lower():
            _prefix_seconds_cache[checkpoint] = BLOCKWISE_V2_PREFIX_SECONDS
        else:
            _prefix_seconds_cache[checkpoint] = None
    return _prefix_seconds_cache[checkpoint]


def parse_radeon_precision(value: str | None = None) -> str:
    """Return the opt-in Radeon precision, defaulting safely to FP32."""
    value = (value if value is not None else os.environ.get(
        "IRODORI_RADEON_PRECISION", "fp32")).strip().lower()
    if value not in {"fp32", "fp16"}:
        raise ValueError(
            "Invalid IRODORI_RADEON_PRECISION={!r}; expected fp32 or fp16. "
            "Unset it to use the default FP32 Radeon path.".format(value))
    return value


# ---------------------------------------------------------------- helpers
def env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


def env_path_list(name: str) -> list[Path]:
    """Parse a path list env var. Accepts ';' or ',' as separator."""
    raw = os.environ.get(name)
    if not raw:
        return []
    sep = ";" if ";" in raw else ("," if "," in raw else None)
    if sep:
        return [Path(p).expanduser() for p in raw.split(sep) if p.strip()]
    return [Path(raw).expanduser()]


def is_v5_config(config: dict | None) -> bool:
    """Return True if a checkpoint model_config dict belongs to Irodori-TTS v5."""
    return isinstance(config, dict) and "prefix_dim" in config


def checkpoint_generation(path: str | Path | None) -> str:
    """Detect checkpoint generation ('v5' or 'v4') from safetensors metadata or .pt config."""
    if not path:
        return "v4"
    p = Path(path)
    if not p.is_file():
        return "v4"
    try:
        suffix = p.suffix.lower()
        if suffix == ".safetensors":
            from safetensors import safe_open
            with safe_open(str(p), framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
            raw = meta.get("config_json")
            if raw:
                return "v5" if is_v5_config(json.loads(raw)) else "v4"
        elif suffix == ".pt":
            payload = torch.load(str(p), map_location="cpu", weights_only=True)
            if isinstance(payload, dict) and is_v5_config(payload.get("model_config")):
                return "v5"
    except Exception:  # noqa: BLE001 - unreadable/unknown defaults to v4
        pass
    return "v4"


def _import_runtime(generation: str = "v4"):
    """Wire sys.path so the selected runtime generation ('v4' or 'v5') is importable.

    v4 lives under IRODORI_RUNTIME_DIR (default: <repo>/runtime): irodori_tts/ in
    trt-lab/repo/ or Irodori-TTS-Aratako/. v5 lives in <runtime>/irodori-v5/irodori_tts_v5/.
    """
    runtime_dir = env_path("IRODORI_RUNTIME_DIR", DEFAULT_RUNTIME_DIR)
    local_runtime = Path(__file__).resolve().parents[2] / "runtime"
    if generation == "v5":
        for candidate in (runtime_dir / "irodori-v5", local_runtime / "irodori-v5"):
            if (candidate / "irodori_tts_v5").is_dir() and str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
        from irodori_tts_v5.inference_runtime import (
            InferenceRuntime, RuntimeKey, SamplingRequest, save_wav,
        )
        return runtime_dir, InferenceRuntime, RuntimeKey, SamplingRequest, save_wav
    candidates = (
        runtime_dir / "Irodori-TTS-Aratako",
        runtime_dir / "Irodori-TTS-Aratako" / "source",
        runtime_dir / "trt-lab-20260905",
        runtime_dir / "trt-lab" / "repo",
        runtime_dir / "trt-lab",
    )
    # A launcher from an older installation may leave IRODORI_RUNTIME_DIR set
    # to a path that no longer exists. Always keep this checkout self-contained.
    candidates += (
        local_runtime / "trt-lab" / "repo",
        local_runtime / "trt-lab",
    )
    for candidate in candidates:
        # Called on every request; do not grow sys.path each time.
        if (candidate / "irodori_tts").is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    from irodori_tts.inference_runtime import (
        InferenceRuntime, RuntimeKey, SamplingRequest, save_wav,
    )
    return runtime_dir, InferenceRuntime, RuntimeKey, SamplingRequest, save_wav


def write_wav(target, audio: torch.Tensor, sample_rate: int) -> None:
    """Write a waveform to a path, or to a binary file object such as BytesIO.

    The in-memory form writes the same bytes as the runtime's ``save_wav``
    (its torchaudio attempt fails here and falls back to soundfile), without
    touching the disk.
    """
    audio = scale_to_full_scale(audio)
    if isinstance(target, (str, os.PathLike)):
        _import_runtime()[4](str(target), audio, sample_rate)
        return
    audio_cpu = audio.detach().to(device="cpu", dtype=torch.float32)
    if audio_cpu.ndim == 2 and audio_cpu.shape[0] in (1, 2):
        # soundfile と同じバイト列を自前で作る（17 秒の音声で soundfile は約 6ms）。
        header, samples = _pcm16_wav_parts(audio_cpu, sample_rate)
        target.write(header)
        target.write(memoryview(samples))
        return
    import soundfile as sf
    audio_np = audio_cpu.squeeze(0).numpy() if audio_cpu.shape[0] == 1 else audio_cpu.T.numpy()
    sf.write(target, audio_np, sample_rate, format="WAV")


def scale_to_full_scale(audio: torch.Tensor) -> torch.Tensor:
    """ピークが ±1 を超えたときだけ、全体をピークで割る（16bit にするときの音割れを防ぐ。本家 #92 と同じ）。

    今のデコーダの出力はどれも ±1 に収まる（48kHz は tanh、24kHz は fast_decoder.soft_limit）ので、普段は
    何もしない。そのため、窓ごとに送るストリーミング（stream_decode.to_pcm16）には同じ処理を入れていない。
    """
    peak = audio.abs().amax().item() if audio.numel() else 0.0
    return audio.detach().to(torch.float32) / peak if 1.0 < peak < float("inf") else audio


def float_to_pcm16(audio: torch.Tensor) -> torch.Tensor:
    """float の波形を、soundfile（libsndfile 1.2）の WAV 書き出しと同じ int16 にする。

    libsndfile は 2^31 倍して最も近い整数に丸め（偶数丸め・範囲外は端に、NaN は最小値）、
    32bit の上位 16bit を取る（＝ 2^16 で割って切り捨て）。2 の累乗倍・割りなので float32 のままで誤差は出ない。
    """
    v = audio.to(torch.float32) * 2147483648.0
    v.round_().mul_(1.0 / 65536.0).floor_()
    return v.nan_to_num_(nan=-32768.0).clamp_(-32768.0, 32767.0).to(torch.int16)


def _pcm16_wav_parts(audio: torch.Tensor, sample_rate: int):
    """(channels, samples) の float 波形（1ch か 2ch）を、soundfile と同じ 44 バイトのヘッダと、
    little-endian の int16 を並べた配列にする。"""
    channels = int(audio.shape[0])
    samples = float_to_pcm16(audio).T.contiguous().numpy().astype("<i2", copy=False)
    size = samples.nbytes
    header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + size, b"WAVE", b"fmt ", 16, 1, channels,
                         int(sample_rate), int(sample_rate) * channels * 2, channels * 2, 16, b"data", size)
    return header, samples


def pcm16_wav_bytes(audio: torch.Tensor, sample_rate: int) -> bytes:
    """(channels, samples) の float 波形（1ch か 2ch）を、soundfile と同じ PCM 16bit WAV のバイト列にする。"""
    header, samples = _pcm16_wav_parts(audio, sample_rate)
    return header + samples.tobytes()


def _import_engine():
    runtime_dir = env_path("IRODORI_RUNTIME_DIR", DEFAULT_RUNTIME_DIR)
    for candidate in (runtime_dir / "trt-lab-20260905", runtime_dir / "trt-lab"):
        if candidate.exists():
            sys.path.insert(0, str(candidate))
    from run_engine import Engine, Adapter
    return Engine, Adapter


def resolve_embed_dirs(extra: Iterable[Path] = ()) -> list[Path]:
    """Search order for *.speaker.safetensors:

    1. Any paths passed via the CLI (relative paths resolve against cwd).
    2. IRODORI_EMBED_DIRS / IRODORI_EMBED_DIR environment variables.
    3. The built-in defaults, relative to this repository:
       <repo>/speakers and <repo>/irodori-tts/embeddings.
    """
    seen: list[Path] = []
    seen_resolved: set[str] = set()
    candidates: list[Path] = []
    candidates.extend(Path(p).expanduser() for p in extra)
    candidates.extend(env_path_list("IRODORI_EMBED_DIRS"))
    candidates.extend(env_path_list("IRODORI_EMBED_DIR"))
    for raw in candidates:
        p = Path(raw)
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        else:
            p = p.resolve()
        key = str(p).lower()
        if key in seen_resolved:
            continue
        seen_resolved.add(key)
        seen.append(p)
    for d in DEFAULT_EMBED_DIRS:
        p = d.resolve()
        key = str(p).lower()
        if key not in seen_resolved:
            seen_resolved.add(key)
            seen.append(p)
    return seen


# ---------------------------------------------------------------- cassette
# (path, mtime, size) -> (speaker embedding width, generation)
_SPEAKER_META_CACHE: dict[tuple[str, int, int], tuple[Optional[int], str]] = {}


class SpeakerCassette:
    """Lazy GPU cache of *.speaker.safetensors. Validates shape and dtype.

    One speaker may have an embedding per model generation/width, e.g.
    ``tsukuyomi.speaker.safetensors`` (768, v4.1 Small),
    ``tsukuyomi.v5.speaker.safetensors`` (768, v5 Small), and
    ``tsukuyomi.1280.speaker.safetensors`` (1280, v4-Large).  All are the
    speaker ``tsukuyomi``; lookups prefer the variant matching
    ``preferred_dim`` and ``preferred_generation`` (falling back to a
    same-width embedding from another generation when no generation-specific
    file exists), so speaker IDs, images and credits stay the same when the
    model changes.
    """

    def __init__(self, embed_dirs: Iterable[Path], preferred_dim: Optional[int] = None,
                 preferred_generation: Optional[str] = None):
        self.embed_dirs = [Path(d).expanduser().resolve() for d in embed_dirs]
        self.preferred_dim = preferred_dim
        self.preferred_generation = preferred_generation
        self._cache: dict[Path, torch.Tensor] = {}
        # name -> [(path, root), ...] in scan order; the first is the default.
        self._variants: dict[str, list[tuple[Path, Path]]] = {}
        self._scan()

    def _scan(self) -> None:
        from speaker_catalog import has_variant_tag, speaker_stem
        for d in self.embed_dirs:
            if not d.exists():
                continue
            for p in sorted(d.rglob("*.safetensors")):
                if not _readable_speaker_file(p):
                    continue
                self._variants.setdefault(speaker_stem(p), []).append((p, d))
            # 声づくりで保存した声（参照音声＋エンコード結果。voice_design.py）
            for p in sorted(d.rglob("*.voice.json")):
                self._variants.setdefault(speaker_stem(p), []).append((p, d))
        # Without a known model generation/width, the untagged file (the original
        # v4.1 Small embedding) stays the default, not ``name.1280`` or ``name.v5``.
        for variants in self._variants.values():
            variants.sort(key=lambda item: has_variant_tag(item[0]))
        # Convenience aliases: also expose each embedding under its
        # bare "fairy" name so callers can pass either "fairy" or
        # "fairy.speaker". The first one wins.
        aliases = {}
        for name, variants in self._variants.items():
            if name.endswith(".speaker"):
                aliases.setdefault(name[: -len(".speaker")], variants)
        for alias, variants in aliases.items():
            self._variants.setdefault(alias, variants)

    def _select(self, name: str, dim: Optional[int] = None,
                generation: Optional[str] = None) -> tuple[Path, Path]:
        if name not in self._variants:
            raise FileNotFoundError(
                f"speaker embedding not found: {name}\n"
                f"searched in: {[str(d) for d in self.embed_dirs]}\n"
                f"available: {self.speakers}"
            )
        variants = self._variants[name]
        want_dim = dim if dim is not None else self.preferred_dim
        want_gen = generation if generation is not None else self.preferred_generation
        if len(variants) > 1 and (want_dim is not None or want_gen is not None):
            if want_dim is not None:
                if want_gen is not None:
                    for variant in variants:
                        v_dim, v_gen = _embedding_meta(variant[0])
                        if v_dim == want_dim and v_gen == want_gen:
                            return variant
                for variant in variants:
                    if _embedding_width(variant[0]) == want_dim:
                        return variant
            elif want_gen is not None:
                for variant in variants:
                    if _embedding_generation(variant[0]) == want_gen:
                        return variant
        return variants[0]

    @property
    def speakers(self) -> list[str]:
        return list(self._variants.keys())

    @property
    def dirs(self) -> list[Path]:
        return list(self.embed_dirs)

    def path_for(self, name: str, dim: Optional[int] = None,
                 generation: Optional[str] = None) -> Path:
        return self._select(name, dim, generation)[0]

    def folder_for(self, name: str) -> str | None:
        """Return the speaker's path below its configured root, if any.

        This is presentation metadata only: a file directly below ``speakers``
        has no folder, while every nested file below ``speakers/idolmaster`` is
        reported as ``idolmaster``.  The embedding lookup name remains flat so
        existing projects and API clients stay compatible.
        """
        path, root = self._select(name)
        try:
            parent = path.relative_to(root).parent
        except ValueError:
            return None
        # Speaker assets commonly live one level deeper, for example
        # ``speakers/idolmaster/haruka/haruka.speaker.safetensors``.  The
        # first path component is the user-facing series/group tab; the
        # per-speaker asset directory must not split that series into tabs.
        return parent.parts[0] if parent.parts else None

    def is_voice(self, name: str) -> bool:
        """声づくりの声（埋め込みではなく参照音声で表す話者）か。"""
        variants = self._variants.get(name)
        return bool(variants) and variants[0][0].name.endswith(".voice.json")

    def display_name(self, name: str) -> str:
        from speaker_catalog import display_name_for
        if self.is_voice(name):
            import voice_design
            return voice_design.display_name(self.path_for(name))
        return display_name_for(name)

    def get(self, name: str, dim: Optional[int] = None,
            generation: Optional[str] = None) -> torch.Tensor:
        if self.is_voice(name):
            raise ValueError(
                f"「{self.display_name(name)}」は声づくりの声なので、追加話者や話者マージには使えません")
        path = self.path_for(name, dim, generation)
        cached = self._cache.get(path)
        if cached is not None:
            return cached
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as f:
            shape = f.get_slice("speaker_embedding").get_shape()
            # 768 wide for the v4/v4.1 Small family; other models use their
            # own speaker width (checked against the model at synthesis).
            if len(shape) not in (2, 3) or not 1 <= shape[-2] <= 64:
                raise ValueError(f"unsupported speaker shape {shape} from {path}")
            tensor = f.get_tensor("speaker_embedding").to(torch.bfloat16).contiguous()
        self._cache[path] = tensor
        return tensor

    def has(self, name: str) -> bool:
        return name in self._variants

    def dim_for(self, name: str) -> Optional[int]:
        """Embedding width of the variant in use (768 for v4.1/v5 Small speakers)."""
        if self.is_voice(name):
            return None  # 参照音声なので、どのモデルでも使える
        try:
            return _embedding_width(self.path_for(name))
        except FileNotFoundError:
            return None

    def tokens_for(self, name: str) -> Optional[int]:
        """Speaker token count of the variant in use (e.g. 64 or 16), or None for voice designs."""
        if self.is_voice(name):
            return None
        try:
            return _embedding_tokens(self.path_for(name))
        except FileNotFoundError:
            return None

    def generation_for(self, name: str) -> Optional[str]:
        """Generation of the selected speaker variant ('v5', 'v4', 'voice', or None)."""
        if self.is_voice(name):
            return "voice"
        try:
            return _embedding_generation(self.path_for(name))
        except FileNotFoundError:
            return None

    def generation_match_for(self, name: str, target_generation: Optional[str] = None) -> Optional[str]:
        """Compatibility status against target_generation: 'universal', 'exact', or 'fallback'."""
        if self.is_voice(name):
            return "universal"
        gen = self.generation_for(name)
        if gen is None:
            return None
        target = target_generation if target_generation is not None else self.preferred_generation
        if not target or gen == target:
            return "exact"
        return "fallback"

    def refresh(self) -> None:
        """Re-scan the search paths and drop the GPU cache."""
        self._cache.clear()
        self._variants.clear()
        self._scan()


_BROKEN_SPEAKERS: set[tuple[str, int, int]] = set()


def _readable_speaker_file(path: Path) -> bool:
    """書きかけや壊れたファイルを一覧に出さない（ヘッダの長さだけを見る）。見つけたら一度だけ知らせる。"""
    try:
        stat = path.stat()
        with path.open("rb") as handle:
            head = handle.read(9)
        length = int.from_bytes(head[:8], "little")
        if len(head) == 9 and head[8:9] == b"{" and 8 + length <= stat.st_size:
            return True
        key = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return False
    if key not in _BROKEN_SPEAKERS:
        _BROKEN_SPEAKERS.add(key)
        print(f"[speaker] 壊れているため読み飛ばしました: {path}", file=sys.stderr, flush=True)
    return False


def save_speaker_file(tensor: torch.Tensor, target: Path, metadata: Optional[dict] = None) -> None:
    """話者ファイルを保存する。途中で落ちても、書きかけが話者として残らないようにする。"""
    from safetensors.torch import save_file
    tmp = target.with_name(target.name + ".tmp")
    try:
        save_file({"speaker_embedding": tensor.contiguous()}, str(tmp), metadata=metadata)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _embedding_header_info(path: Path) -> tuple[Optional[int], str, Optional[int]]:
    """(embedding width, generation 'v4'/'v5', token count) from the file header and name."""
    from safetensors import safe_open
    from speaker_catalog import speaker_generation_from_name
    try:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if key not in _SPEAKER_META_CACHE:
            with safe_open(str(path), framework="pt", device="cpu") as f:
                shape = f.get_slice("speaker_embedding").get_shape()
                width = int(shape[-1])
                tokens = int(shape[-2]) if len(shape) >= 2 else None
                meta = f.metadata() or {}
            gen = str(meta.get("irodori_generation") or "").strip().lower()
            if gen not in ("v4", "v5"):
                gen = speaker_generation_from_name(path) or "v4"
            _SPEAKER_META_CACHE[key] = (width, gen, tokens)
        return _SPEAKER_META_CACHE[key]
    except Exception:  # noqa: BLE001 - unreadable files are rejected at synthesis
        return None, speaker_generation_from_name(path) or "v4", None


def _embedding_meta(path: Path) -> tuple[Optional[int], str]:
    """(embedding width, generation 'v4'/'v5') from the file header and name."""
    width, gen, _ = _embedding_header_info(path)
    return width, gen


def _embedding_width(path: Path) -> Optional[int]:
    """Embedding width from the file header; None if it cannot be read."""
    return _embedding_header_info(path)[0]


def _embedding_generation(path: Path) -> str:
    """Embedding generation ('v4' or 'v5') from safetensors metadata or filename."""
    return _embedding_header_info(path)[1]


def _embedding_tokens(path: Path) -> Optional[int]:
    """Speaker token count from the file header; None if it cannot be read."""
    return _embedding_header_info(path)[2]


def _plan_max_ref_seconds(engine, runtime) -> Optional[float]:
    """TensorRT plan が受け付ける参照の長さ（秒）。分からなければ None（切らない）。"""
    try:
        tokens = int(engine.engine.get_tensor_profile_shape("speaker_mask", 0)[2][1])
        frames_per_token = (max(1, int(runtime.model_cfg.speaker_patch_size))
                            * max(1, int(runtime.model_cfg.latent_patch_size)))
        hop = int(runtime.codec.model.hop_length)
        rate = float(runtime.codec.sample_rate)
    except Exception as exc:  # noqa: BLE001 - 古い plan やモデルでは今までどおり
        print(f"[trt] reference length limit unknown: {exc}", file=sys.stderr, flush=True)
        return None
    # 話者エンコーダは「フレーム数 / patch」に1トークン足した長さを作る（376フレーム → 95）。
    # runtime は秒をフレーム数に切り上げて切るので、半フレーム手前にしてはみ出さないようにする。
    return ((tokens - 1) * frames_per_token - 0.5) * hop / rate


def _cap_reference_seconds(request, runtime, limit: Optional[float]) -> None:
    """参照の長さの上限（request.max_ref_seconds）を limit 以下にする。"""
    if limit is None:
        return
    current = request.max_ref_seconds
    if current is None:
        current = float(getattr(runtime, "default_max_ref_seconds", 0.0) or 0.0)
    if current <= 0 or current > limit:
        request.max_ref_seconds = limit


# ---------------------------------------------------------------- engines
class _PrefixToCaption:
    """blockwise の prefix を TensorRT の plan に渡す（plan の作り直しは要らない）。

    plan に prefix 用の入力は無いが、DiT の attention は条件の K/V をつないだ列を
    マスク付きで見るだけで、並び順にはよらない。prefix の K/V（RoPE をかけた後のもの、
    context_kv_cache の末尾）とマスクを caption の K/V・マスクの後ろにつなげば、
    PyTorch の prefix 付き forward と同じ計算になる。caption 枠の長さの上限（plan の
    profile、通常 512）を超える分は、prefix の古い側から捨てる。
    """

    def __init__(self, adapter, model, max_caption: Optional[int]):
        self.adapter = adapter
        self.model = model
        self.max_caption = max_caption
        # Adapter は context_kv_cache の id で入力を使い回すので、同じ cache には同じ
        # つないだ cache を返す（元の cache も持ち、id の再利用で取り違えないようにする）。
        # rf.py は prefix のマスクをステップごとに作り直すが、中身は1回の合成で変わらない。
        self._merged = None

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def _merge(self, cache, caption_mask, prefix_mask):
        held = self._merged
        if (held is not None and held[0] is cache and held[1] == tuple(prefix_mask.shape)
                and held[4] == tuple(caption_mask.shape)):
            return held[2], held[3]
        base = int(self.model.blocks[0].attention.num_static_context_kv)
        if base != 6:
            raise ValueError("prefix on TensorRT needs a model with caption conditioning")
        # caption はトークナイザの最大長（512）まで詰め物付きで来る。有効な位置まで
        # （どの行にも無ければ1つ）に詰めてから prefix をつなぐ。
        valid = caption_mask.any(dim=0).nonzero()
        cap_len = int(valid[-1].item()) + 1 if valid.numel() else 1
        keep = prefix_mask.shape[1]
        if self.max_caption is not None:
            keep = min(keep, max(0, self.max_caption - cap_len))
        start = prefix_mask.shape[1] - keep
        merged = [tuple(layer[:4]) + (torch.cat([layer[4][:, :cap_len], layer[6][:, start:]], dim=1),
                                      torch.cat([layer[5][:, :cap_len], layer[7][:, start:]], dim=1))
                  for layer in cache]
        mask = torch.cat([caption_mask[:, :cap_len], prefix_mask[:, start:]], dim=1)
        self._merged = (cache, tuple(prefix_mask.shape), merged, mask, tuple(caption_mask.shape))
        return merged, mask

    def __call__(self, **kw):
        prefix_mask = kw.pop("prefix_mask", None)
        kw.pop("prefix_freqs", None)
        kw.pop("prefix_state", None)
        if prefix_mask is not None:
            if kw.get("context_kv_cache") is None or kw.get("caption_mask") is None:
                raise ValueError("prefix on TensorRT needs the context KV cache and a caption mask")
            kw["context_kv_cache"], kw["caption_mask"] = self._merge(
                kw["context_kv_cache"], kw["caption_mask"], prefix_mask)
        return self.adapter(**kw)


def _avoid_cudnn_attention(generation: str = "v4") -> None:
    """PyTorch 側の attention（irodori_tts / irodori_tts_v5）で cuDNN の SDPA を使わない。

    cuDNN は形が変わるたびに実行計画を作り直し、そのたびに約0.8秒かかる（RTX 3060・Windows）。
    セリフの長さ・前のセリフ（prefix）の長さは毎回違うので、ほぼ毎回これを払っていた:
    CUDA の 16 ステップで sample_rf が 2.4〜3.0秒 → 約0.9秒、prefix のエンコードが
    約0.8秒 → 約25ms（同じ長さの2回目の速さは cuDNN と変わらない）。
    IRODORI_CUDNN_ATTENTION=1 で元の優先順（cuDNN → efficient → math）に戻す。
    """
    if os.environ.get("IRODORI_CUDNN_ATTENTION") == "1":
        return
    from torch.nn.attention import SDPBackend
    if generation == "v5":
        from irodori_tts_v5 import attention
    else:
        from irodori_tts import attention
    attention._SDPA_PRIORITY[:] = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def _plan_max_caption(engine) -> Optional[int]:
    """plan の caption 枠の長さの上限。caption の入力が無い plan（v3 など）は None。"""
    if "caption_mask" not in getattr(engine, "names", ()):
        return None
    try:
        return int(engine.engine.get_tensor_profile_shape("caption_mask", 0)[2][1])
    except Exception:  # noqa: BLE001 - 分からなければ上限なしで渡し、plan 側の検証に任せる
        return None


class TorchBackend:
    """CPU/GPU PyTorch reference backend. Always available."""

    name = "torch"

    def __init__(self, device: Optional[str] = None):
        os.environ.setdefault("HF_HOME", str(env_path("IRODORI_HF_HOME", DEFAULT_HF_HOME)))
        checkpoint = env_path("IRODORI_CHECKPOINT", DEFAULT_CHECKPOINT)
        self.generation = checkpoint_generation(checkpoint)
        _, InferenceRuntime, RuntimeKey, _, _ = _import_runtime(self.generation)
        if device not in (None, "cpu", "cuda"):
            raise ValueError(f"unsupported torch device: {device}")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA backend requested, but torch.cuda.is_available() is False")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            _avoid_cudnn_attention(self.generation)
        import codec_fp16
        codec_plan = os.environ.get("IRODORI_TRT_CODEC_PLAN")
        want_trt_codec = bool(
            self.device == "cuda"
            and codec_plan
            and os.environ.get("IRODORI_TRT_CODEC", "1") != "0"
        )
        # フル版デコーダと、v5 の参照音声のエンコーダは FP16 にする（重みを丸めないよう FP32 で読む）
        fp16_decoder = self.device == "cuda" and not want_trt_codec and codec_fp16.wanted()
        fp16_encoder = self.device == "cuda" and codec_fp16.encoder_wanted(self.generation)
        codec_precision = "bf16" if self.device == "cuda" and not (fp16_decoder or fp16_encoder or want_trt_codec) else "fp32"
        if self.generation == "v5":
            self.runtime = InferenceRuntime.from_key(RuntimeKey(
                checkpoint=str(checkpoint),
                model_device=self.device,
                model_precision="bf16" if self.device == "cuda" else "fp32",
                codec_device=self.device,
                codec_precision=codec_precision,
                codec_deterministic_encode=True,
                codec_deterministic_decode=True,
                split_rare_tokens=False,
            ))
            if self.device == "cuda":
                self._restore_w8a8()
        else:
            self.runtime = InferenceRuntime.from_key(RuntimeKey(
                checkpoint=str(checkpoint),
                model_device=self.device,
                model_precision="bf16" if self.device == "cuda" else "fp32",
                codec_device=self.device,
                codec_precision=codec_precision,
                codec_deterministic_encode=True,
                codec_deterministic_decode=True,
                compile_model=False,
                compile_dynamic=False,
            ))
        self.codec = None
        self.codec_plan_path = None
        self.codec_stream = None
        if want_trt_codec:
            import codec_decoder
            try:
                self.codec_stream = torch.cuda.Stream()
                self.codec_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.codec_stream):
                    self.codec = codec_decoder.install_selected_plan(self.runtime, Path(codec_plan))
                    self.codec_plan_path = Path(codec_plan)
                torch.cuda.current_stream().wait_stream(self.codec_stream)
                print(f"[torch] TensorRT codec installed: {codec_plan}", file=sys.stderr, flush=True)
            except Exception as exc:  # noqa: BLE001 - fall back to PyTorch codec
                self.codec = None
                self.codec_plan_path = None
                self.codec_stream = None
                fp16_decoder = codec_fp16.wanted()
                print(f"[torch] TensorRT codec unavailable, using PyTorch codec: {exc}",
                      file=sys.stderr, flush=True)
        if fp16_decoder or fp16_encoder:
            # 蒸留版と 24kHz はこのあと入れ替えるので、フル版の Triton カーネルはコンパイルしない
            codec_fp16.install(self.runtime, decoder=fp16_decoder, encoder=fp16_encoder,
                               triton=os.environ.get("IRODORI_CODEC_DECODER", "full") in ("", "full"))
        if self.codec is not None:
            # codec_fp16.install のウォームアップ完了後に予備の PyTorch デコーダを CPU へ退避する
            import vram_trim
            decoder_mod = self.runtime.codec.model.decoder
            decoder_mod.to("cpu")
            self.codec.fallback = vram_trim.OnDemand(decoder_mod, self.codec.fallback, "cuda")
        decoder_variant = os.environ.get("IRODORI_CODEC_DECODER", "full")
        if self.codec is None and decoder_variant and decoder_variant != "full":
            import codec_decoder
            try:
                installed_distilled = False
                if self.device == "cuda" and codec_decoder.is_distilled_decoder(decoder_variant):
                    try:
                        import triton_codec
                        installed_distilled = triton_codec.install_distilled(self.runtime, decoder_variant)
                    except Exception:  # noqa: BLE001
                        installed_distilled = False
                    if not installed_distilled and codec_fp16.install_distilled(self.runtime, decoder_variant):
                        installed_distilled = True
                        print(f"[torch] codec decoder (FP16 fused): {decoder_variant}", file=sys.stderr, flush=True)
                if not installed_distilled and codec_decoder.install_torch_decoder(self.runtime, decoder_variant, triton=True):
                    print(f"[torch] codec decoder: {decoder_variant}", file=sys.stderr, flush=True)
            except Exception as exc:  # noqa: BLE001 - fall back to the full PyTorch codec
                print(f"[torch] distilled codec decoder ({decoder_variant}) unavailable, using full codec: {exc}",
                      file=sys.stderr, flush=True)
        self.stream_decoder = StreamingDecode.install(self.runtime)
        # TrtBackend と同じく常駐の1スレッドで合成する（cuDNN などはスレッドごとに初回コストがある）。
        self._worker = _ResidentWorker()
        self.busy = threading.Lock()
        self.idle_release = None
        if self.device == "cuda":
            self._trim_vram()
            if self.generation == "v5":
                self._install_graphs()
            import vram_trim
            low_vram = os.environ.get("IRODORI_LOW_VRAM") == "1"
            if self.generation == "v5" and not low_vram:
                if not vram_trim.text_on_cpu_enabled(low_vram):
                    vram_trim.host_token_embedding(self.runtime.model)
                vram_trim.park_speaker_encoder(self.runtime.model, "cuda")
                self.idle_release.excess += vram_trim.WORK_BYTES
                velocity = self.graphs.get("velocity")
                if velocity is not None:  # デコードでは文脈の K/V はもう使わない
                    self.stream_decoder.before = velocity.release
            vram_trim.repack_storages(self.runtime.model, self.runtime.codec.model, self.stream_decoder,
                                      (getattr(self, "graphs", None) or {}).get("velocity"))
            if (self.generation == "v5"
                    and getattr(self, "graphs", None)
                    and os.environ.get("IRODORI_CUDA_GRAPH_PREWARM", "1") != "0"):
                import cuda_graphs
                try:
                    self._worker.run(lambda: cuda_graphs.prewarm_v5(self.runtime.model, buckets=(32,), log=None))
                except Exception:  # noqa: BLE001
                    pass

    def _graphs_wanted(self) -> bool:
        choice = os.environ.get("IRODORI_CUDA_GRAPHS")
        if choice is None:
            import vram_trim
            low_vram = os.environ.get("IRODORI_LOW_VRAM") == "1"
            return not (low_vram or vram_trim.text_on_cpu_enabled(low_vram)
                        or vram_trim.low_vram_flag("IRODORI_KV_ON_DEMAND", low_vram)
                        or vram_trim.has_quantized_weights_outside_plan(self.runtime.model))
        return choice != "0"

    def _restore_w8a8(self):
        """W8A8 の v5 で、torchao の INT8 計算（Windows では 1 行に数秒）を通る層を BF16 に戻す。

        DiT の主な 96 層は、Triton の INT8 で流せるときだけ INT8 のまま残す。
        """
        import v5_w8a8
        restored = v5_w8a8.restore(self.runtime.model)
        if v5_w8a8.has_int8_core(self.runtime.model):
            import triton_v5
            if not (self._graphs_wanted() and triton_v5.w8a8_supported(self.runtime.model)):
                restored += v5_w8a8.restore(self.runtime.model, core=True)
        if restored:
            print(f"[torch] W8A8: restored {restored} INT8 layers to BF16", file=sys.stderr, flush=True)

    def _install_graphs(self):
        """v5 の条件エンコーダ・時間予測・文脈 K/V と DiT を CUDA Graph で流す（IRODORI_CUDA_GRAPHS=0 で止める）。

        省VRAM では重みを CPU と行き来させる（グラフは記録時の置き場所を直接読む）ので使わない。
        """
        self.graphs = {}
        import vram_trim
        if not self._graphs_wanted():
            return
        import cuda_graphs
        import velocity_graphs
        self.graphs = cuda_graphs.install(self.runtime.model)
        # 非量子化の DiT、または Triton W8A8 で扱える W8A8 DiT を高速化
        try:
            import triton_v5
            w8a8_ok = triton_v5.w8a8_supported(self.runtime.model)
        except Exception:  # noqa: BLE001
            w8a8_ok = False
        if all(vram_trim._is_plain(p) for p in self.runtime.model.blocks.parameters()) or w8a8_ok:
            self.graphs["velocity"] = velocity_graphs.install(self.runtime.model, checkpoint=self.runtime.key.checkpoint)

    def _trim_vram(self):
        """CUDA の VRAM を抑える。

        いつも: 使っていない VRAM を、待機して数秒たったら返す（返さないと長文や参照音声の後の
        5GB 前後を持ったままになる。v4.1 Small・RTX 3060）。
        省VRAM（IRODORI_LOW_VRAM=1）: 参照音声のときしか使わない話者エンコーダと codec の
        エンコーダを CPU に置き（使うときだけ GPU へ、往復約0.1秒）、テキストエンコーダ（−約0.6GB）と
        prefix エンコーダ（−約0.12GB）も CPU に置き、長い音声は 6 秒の窓で
        デコードし（長文のピーク −0.6〜0.9GB。PyTorch の codec では一度にデコードした結果と
        SNR 約47dB で、ビット一致はしない）、待機1秒で VRAM を返す。
        v5 は通常時も、9.6 秒（240 フレーム。vram_trim.WORK_BYTES に収まる長さ）の窓でデコードする。
        一度にデコードすると長さに比例して増え、55 秒の行で 2GB 近く余分に使う（一度にデコードした音と
        SNR 66dB）。重みの詰め直し（repack_storages）と 1 塊の作業領域（reserve_block）も使う。
        """
        import vram_trim
        low_vram = os.environ.get("IRODORI_LOW_VRAM") == "1"
        if low_vram:
            model = self.runtime.model
            moved = 0
            if getattr(model, "speaker_encoder", None) is not None:
                moved += vram_trim.park_on_demand(model.speaker_encoder, "cuda")
            moved += vram_trim.park_on_demand(self.runtime.codec.model.encoder, "cuda")
            if vram_trim.text_on_cpu_enabled(low_vram):
                moved += vram_trim.park_text_backbone(model, "cuda")
                if getattr(self, "generation", "v4") == "v5":
                    moved += vram_trim.park_caption_backbone(model, "cuda")
            if vram_trim.low_vram_flag("IRODORI_PREFIX_ON_DEMAND", low_vram):
                moved += vram_trim.park_prefix_encoder(model, "cuda")
            self.stream_decoder.chunk_frames = int(os.environ.get("IRODORI_CODEC_CHUNK_FRAMES", "150")) or None
            torch.cuda.empty_cache()
            print(f"[torch] low VRAM: moved {moved / 2**20:.0f} MB of reference-only weights to CPU RAM",
                  file=sys.stderr, flush=True)
        elif (
            getattr(self, "generation", "v4") == "v5"
            and os.environ.get("IRODORI_CAPTION_ON_GPU", "0") != "1"
        ):
            moved = vram_trim.park_caption_backbone_swapped(self.runtime.model, "cuda")
            if moved:
                torch.cuda.empty_cache()
                print(f"[torch] v5: parked {moved / 2**20:.0f} MB caption backbone on pinned CPU RAM",
                      file=sys.stderr, flush=True)
        if not low_vram and getattr(self, "generation", "v4") == "v5":
            if getattr(self, "codec", None) is not None:
                window = str(vram_trim.codec_window(self.codec.engine))
            else:
                import codec_fp16
                # 蒸留版と 24kHz のデコーダは作業領域が小さい。triton_fast_decoder は O(T) なので分割しない
                inner = self.stream_decoder.inner
                if type(inner).__module__ == "triton_fast_decoder":
                    window = "0"
                elif isinstance(inner, (codec_fp16.Decoder, codec_fp16.DistilledDecoderFp16)):
                    window = "240"
                else:
                    window = "300"
            self.stream_decoder.chunk_frames = int(os.environ.get("IRODORI_CODEC_CHUNK_FRAMES", window)) or None
        self.idle_release = vram_trim.IdleRelease(self.busy, delay=vram_trim.idle_delay(low_vram))

    def synthesize(self, request, speaker_tensor: torch.Tensor, out_wav, log_fn=None,
                   length_check: str = "off") -> dict:
        # IrodoriTTS.synthesize has already put the speaker tensor on the request.
        velocity = (getattr(self, "graphs", None) or {}).get("velocity")

        def run():
            if velocity is not None:
                import vram_trim
                vram_trim.reserve_block()
            return self.runtime.synthesize(request, log_fn=log_fn)

        try:
            with self.busy:
                if length_check == "on" and getattr(self, "generation", "v4") != "v5":
                    # 長さの測り直し（2 パス）。TensorRT には無い（中の注意を取り出せない）
                    import length_check as lc
                    result, info = self._worker.run(lambda: lc.synthesize(
                        self.runtime, request, log_fn=log_fn, stream_decoder=self.stream_decoder))
                else:
                    result, info = self._worker.run(run), {}
                if velocity is not None:
                    velocity.release()
                    if self.idle_release is not None:
                        self.idle_release.trim()
        finally:
            if velocity is not None:
                velocity.release()
            if self.idle_release is not None:
                self.idle_release.touch()
        write_wav(out_wav, result.audio, result.sample_rate)
        return {"backend": self.name, "wall_s": result.total_to_decode,
                "audio_s": result.audio.shape[-1] / result.sample_rate,
                "latent": result.latents[0] if result.latents else None, **info}

    def close(self) -> None:
        if self.idle_release is not None:
            self.idle_release.close()
            self.idle_release = None
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.close()
            self._worker = None
        graphs = getattr(self, "graphs", None)
        if graphs:
            for wrap in graphs.values():
                wrap.clear()
            graphs.clear()
        codec = getattr(self, "codec", None)
        if codec is not None:
            codec.close()
            self.codec = None
        self.codec_plan_path = None
        self.codec_stream = None
        self.stream_decoder = None
        self.runtime = None


class _ResidentWorker:
    """関数を常駐の1スレッドで実行する。呼び出し側の contextvars（ストリーミングの sink など）は引き継ぐ。"""

    def __init__(self):
        import contextvars, queue
        self._contextvars, self._queue = contextvars, queue
        self._jobs = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(target=self._loop, name="irodori-synth", daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
            ctx, fn, args, box, done = job
            try:
                box.append((True, ctx.run(fn, *args)))
            except BaseException as exc:  # noqa: BLE001 - 呼び出し側スレッドへそのまま渡す
                box.append((False, exc))
            finally:
                # 次のジョブを待つ間に直前のクロージャやテンソルへの参照をスタックフレームに残さない。
                job = ctx = fn = args = box = None
                done.set()
                done = None

    def run(self, fn, *args):
        if self._closed:
            raise RuntimeError("resident worker is closed")
        box, done = [], threading.Event()
        self._jobs.put((self._contextvars.copy_context(), fn, args, box, done))
        done.wait()
        ok, value = box[0]
        if not ok:
            raise value
        return value

    def close(self, timeout: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._jobs.put(None)
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=timeout)


class TrtBackend:
    """Resident bf16 TensorRT engine, single plan, batch1 only."""

    name = "trt"

    def __init__(self, plan_path: Path):
        checkpoint = env_path("IRODORI_CHECKPOINT", DEFAULT_CHECKPOINT)
        self.generation = checkpoint_generation(checkpoint)
        if not torch.cuda.is_available():
            raise RuntimeError(
                "TrtBackend requires CUDA, but torch.cuda.is_available() is False "
                f"(torch={torch.__version__}, torch CUDA={torch.version.cuda!r}). "
                "Run setup_venv.bat again on the RTX machine, or install a "
                "CUDA-enabled PyTorch build and update the NVIDIA driver."
            )
        if not plan_path.exists():
            raise FileNotFoundError(plan_path)
        from tensorrt import __version__ as trt_version
        os.environ.setdefault("HF_HOME", str(env_path("IRODORI_HF_HOME", DEFAULT_HF_HOME)))
        self.plan_path = plan_path
        low_vram = os.environ.get("IRODORI_LOW_VRAM") == "1"

        if self.generation == "v5":
            import codec_fp16
            import trt_v5
            _, InferenceRuntime, RuntimeKey, _, _ = _import_runtime("v5")
            _avoid_cudnn_attention("v5")
            codec_plan_env = os.environ.get("IRODORI_TRT_CODEC_PLAN")
            want_trt_codec = bool(codec_plan_env and os.environ.get("IRODORI_TRT_CODEC", "1") != "0")
            fp16_encoder = codec_fp16.encoder_wanted("v5")
            need_fp32_codec = fp16_encoder or (not want_trt_codec and codec_fp16.wanted())
            self.engine = trt_v5.V5Engine(plan_path)
            self.runtime = InferenceRuntime.from_key(RuntimeKey(
                checkpoint=str(checkpoint),
                model_device="cuda", model_precision="bf16",
                codec_device="cuda", codec_precision="fp32" if need_fp32_codec else "bf16",
                codec_deterministic_encode=True,
                codec_deterministic_decode=True,
                split_rare_tokens=False,
            ))
            import v5_w8a8
            restored = v5_w8a8.restore(self.runtime.model)  # 主な 96 層は plan が受け持つので INT8 のまま
            if restored:
                print(f"[trt] W8A8: restored {restored} INT8 layers to BF16", file=sys.stderr, flush=True)
            self.original_forward = self.runtime.model.velocity
            self.adaln = None
            if self.engine.takes_mod:
                # 表は覚えておくので、重み（約 80MB）は CPU に置いても遅くならない
                on_cpu = low_vram or os.environ.get("IRODORI_TRT_LOW_VRAM", "1") != "0"
                self.adaln = trt_v5.V5AdalnPrecompute(
                    self.runtime.model, low_vram=on_cpu,
                    checkpoint=checkpoint if self.engine.fp16 else None,
                    target_dtype=torch.float16 if self.engine.fp16 else None,
                )
                trt_v5.install_v5_sample_hook(self.runtime.model, self.adaln)
                print(f"[trt] v5 adaLN precompute: {self.adaln.bytes / 2**20:.0f} MB of weights on "
                      f"{'CPU' if self.adaln.low_vram else 'GPU'}", file=sys.stderr, flush=True)
            self.adapter = trt_v5.V5TrtAdapter(self.runtime.model, self.engine, adaln=self.adaln)
            self.runtime.model.velocity = self.adapter
            self.prefix_capable = True
            # 60s = 376 speaker tokens; leaves >= 1160 context tokens inside MAX_CTX=1536.
            self.max_ref_seconds = 60.0
        else:
            _, InferenceRuntime, RuntimeKey, _, _ = _import_runtime("v4")
            Engine, Adapter = _import_engine()
            # DiT は plan だが、参照・prefix のエンコーダは PyTorch の attention を通る
            _avoid_cudnn_attention("v4")
            self.engine = Engine(plan_path)
            self.runtime = InferenceRuntime.from_key(RuntimeKey(
                checkpoint=str(checkpoint),
                model_device="cuda", model_precision="bf16",
                codec_device="cuda", codec_precision="bf16",
                codec_deterministic_encode=True,
                codec_deterministic_decode=True,
                compile_model=False,
                compile_dynamic=False,
            ))
            self.original_forward = self.runtime.model.forward_with_encoded_conditions
            self.adapter = Adapter(self.runtime.model, self.engine, compact=True)
            # adaLN を事前計算にした plan（t が mod）なら、全ステップ分の表を合成の前に作って渡す。
            # 重みは vram_trim が plan 用として捨てる前に、ここで持っておく。
            self.adaln = None
            if adaln_pre.plan_takes_mod(self.engine):
                self.adaln = adaln_pre.AdalnPrecompute(self.runtime.model, low_vram=low_vram)
                self.adapter = adaln_pre.AdalnAdapter(self.adapter, self.adaln)
                adaln_pre.install_sample_hook(self.adaln)
                print(f"[trt] adaLN precompute: {self.adaln.bytes / 2**20:.0f} MB of weights on "
                      f"{'CPU' if self.adaln.low_vram else 'GPU'}", file=sys.stderr, flush=True)
            # blockwise 対応モデルは、prefix を caption 枠に足して同じ plan で動かす
            self.prefix_capable = (bool(getattr(self.runtime, "supports_prefix", False))
                                   and _plan_max_caption(self.engine) is not None)
            if self.prefix_capable:
                self.adapter = _PrefixToCaption(self.adapter, self.runtime.model,
                                                _plan_max_caption(self.engine))
            self.runtime.model.forward_with_encoded_conditions = self.adapter
            # plan の話者トークン数には上限がある（profile の speaker 軸。192 = 参照 約30秒。古い plan は 64 = 約10秒）。
            # 長い参照（音声参照・声づくりの声）は、合成のときにこの長さまでで切る。
            self.max_ref_seconds = _plan_max_ref_seconds(self.engine, self.runtime)
            if self.max_ref_seconds is not None:
                print(f"[trt] reference audio is cut to {self.max_ref_seconds:.2f} s for this plan",
                      file=sys.stderr, flush=True)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.trt_version = trt_version
        # Both accelerations below keep or improve numerics and can be turned
        # off for comparison: IRODORI_CUDA_GRAPHS=0, IRODORI_TRT_CODEC=0.
        # CUDA graphs are off by default when torchao-quantized weights run in PyTorch (v4-Large
        # INT4) or when low-VRAM on-demand module swapping is enabled. v5 buckets token lengths
        # to (32, 64, 128, 256, 512, 1024) so ModernBERT, DurationPredictor and 12-layer KV
        # projections replay from a small fixed set of captured graphs.
        import vram_trim
        graphs = os.environ.get("IRODORI_CUDA_GRAPHS")
        if graphs is None:
            graphs = (
                "0"
                if (
                    low_vram
                    or vram_trim.text_on_cpu_enabled(low_vram)
                    or vram_trim.low_vram_flag("IRODORI_KV_ON_DEMAND", low_vram)
                    or vram_trim.has_quantized_weights_outside_plan(self.runtime.model)
                )
                else "1"
            )
        self.graphs = {}
        if graphs != "0":
            import cuda_graphs
            self.graphs = cuda_graphs.install(self.runtime.model)
        self.codec = None
        codec_plan = os.environ.get("IRODORI_TRT_CODEC_PLAN")
        if codec_plan and os.environ.get("IRODORI_TRT_CODEC", "1") != "0":
            import codec_decoder
            try:
                with torch.cuda.stream(self.stream):
                    self.codec = codec_decoder.install_selected_plan(self.runtime, Path(codec_plan))
                    self.codec_plan_path = Path(codec_plan)
            except Exception as exc:  # noqa: BLE001 - the PyTorch codec still works
                print(f"[trt] codec plan unusable, using the PyTorch codec: {exc}",
                      file=sys.stderr, flush=True)
        decoder_variant = os.environ.get("IRODORI_CODEC_DECODER", "full")
        if self.generation == "v5":
            import codec_fp16
            if self.codec is not None:
                if fp16_encoder:
                    codec_fp16.install(self.runtime, decoder=False, encoder=True)
            elif decoder_variant in ("", "full"):
                use_fp16_dec = codec_fp16.wanted()
                if use_fp16_dec or fp16_encoder:
                    installed_dec = codec_fp16.install(
                        self.runtime, decoder=use_fp16_dec, encoder=fp16_encoder
                    )
                    if installed_dec:
                        print("[trt] codec decoder (PyTorch FP16 fused): full",
                              file=sys.stderr, flush=True)
            elif decoder_variant and decoder_variant != "full":
                if fp16_encoder:
                    codec_fp16.install(self.runtime, decoder=False, encoder=True)
                import codec_decoder
                try:
                    if (codec_decoder.is_distilled_decoder(decoder_variant)
                            and codec_fp16.install_distilled(self.runtime, decoder_variant)):
                        print(f"[trt] codec decoder (PyTorch FP16 fused): {decoder_variant}",
                              file=sys.stderr, flush=True)
                    elif codec_decoder.install_torch_decoder(self.runtime, decoder_variant):
                        print(f"[trt] codec fallback: PyTorch distilled decoder ({decoder_variant})",
                              file=sys.stderr, flush=True)
                except Exception as exc:  # noqa: BLE001 - keep the full PyTorch codec
                    print(f"[trt] distilled codec fallback ({decoder_variant}) unavailable, using full codec: {exc}",
                          file=sys.stderr, flush=True)
        elif self.codec is None and decoder_variant and decoder_variant != "full":
            import codec_decoder
            try:
                if codec_decoder.install_torch_decoder(self.runtime, decoder_variant):
                    print(f"[trt] codec fallback: PyTorch distilled decoder ({decoder_variant})",
                          file=sys.stderr, flush=True)
            except Exception as exc:  # noqa: BLE001 - keep the full PyTorch codec
                print(f"[trt] distilled codec fallback ({decoder_variant}) unavailable, using full codec: {exc}",
                      file=sys.stderr, flush=True)
        # Windowed decoding for streaming playback; a pass-through until a sink is set.
        self.stream_decoder = StreamingDecode.install(self.runtime)
        if self.codec is not None:
            # TensorRT の codec では前後に余白（MARGIN=10）を付けた窓デコードが一度にデコードした結果と
            # ビット単位で一致する。さらに codec plan の上限は 750 フレーム（30秒）なのに対し v5 は最大
            # 1500 フレーム（60秒）まで生成するため、通常時も窓（省VRAM 時は 150 フレーム = 6秒）に分けて
            # 30秒超の PyTorch フォールバックを防ぐ。窓の長さは vram_trim.codec_window。
            import vram_trim
            default_chunk = "150" if low_vram else (
                str(vram_trim.codec_window(self.codec.engine)) if self.generation == "v5" else "0")
            chunk = os.environ.get("IRODORI_CODEC_CHUNK_FRAMES", default_chunk)
            self.stream_decoder.chunk_frames = int(chunk) or None
        elif self.generation == "v5":
            import codec_fp16
            # PyTorch デコーダ時も長文の VRAM スパイクを防ぐため窓（FP16 融合版は 240 フレーム）でデコードする
            window = "240" if isinstance(self.stream_decoder.inner, (codec_fp16.Decoder, codec_fp16.DistilledDecoderFp16)) else "300"
            default_chunk = "150" if low_vram else window
            chunk = os.environ.get("IRODORI_CODEC_CHUNK_FRAMES", default_chunk)
            self.stream_decoder.chunk_frames = int(chunk) or None
        if self.generation == "v5":  # デコードでは DiT の入力（約 0.1GB）はもう使わない
            self.stream_decoder.before = self._drop_step_inputs
        # Weights only the plans use go to CPU RAM, and idle cache goes back
        # to the driver (IRODORI_TRT_LOW_VRAM=0 keeps everything resident).
        self.busy = threading.Lock()
        self._worker = _ResidentWorker()
        self.idle_release = None
        if os.environ.get("IRODORI_TRT_LOW_VRAM", "1") != "0":
            import vram_trim
            moved = vram_trim.install(self, text_on_cpu=vram_trim.text_on_cpu_enabled(low_vram),
                                      prefix_on_demand=vram_trim.low_vram_flag("IRODORI_PREFIX_ON_DEMAND", low_vram),
                                      kv_on_demand=vram_trim.low_vram_flag("IRODORI_KV_ON_DEMAND", low_vram),
                                      unloadable_plans=bool(vram_trim.unload_after_seconds(low_vram)))
            self.idle_release = vram_trim.IdleRelease(
                self.busy, delay=vram_trim.idle_delay(low_vram),
                unload=getattr(self, "unload_plans", None),
                unload_after=vram_trim.unload_after_seconds(low_vram) or None,
                on_release=self.arena.drop if getattr(self, "arena", None) is not None else None)
            print(f"[trt] moved {moved / 2**20:.0f} MB of plan-duplicated weights to CPU RAM",
                  file=sys.stderr, flush=True)
        if (
            self.generation == "v5"
            and self.graphs
            and os.environ.get("IRODORI_CUDA_GRAPH_PREWARM", "1") != "0"
        ):
            import cuda_graphs
            def _prewarm():
                with torch.cuda.stream(self.stream):
                    return cuda_graphs.prewarm_v5(self.runtime.model)
            try:
                prewarm_ms = self._worker.run(_prewarm)
                print(f"[trt] v5 CUDA graph prewarm: {prewarm_ms:.0f} ms",
                      file=sys.stderr, flush=True)
            except Exception as exc:  # noqa: BLE001 - lazy capture still works
                print(f"[trt] v5 CUDA graph prewarm skipped: {exc}",
                      file=sys.stderr, flush=True)

    def _synthesize_on_stream(self, request, log_fn, length_check="off"):
        with torch.cuda.stream(self.stream):
            try:
                if length_check == "on" and getattr(self, "generation", "v4") != "v5":
                    # 長さの測り直し（2 パス）。ポインタ出力のある plan だけ（無ければ 1 回で済ませる）
                    import length_check as lc
                    result, info = lc.synthesize(self.runtime, request, log_fn=log_fn,
                                                 stream_decoder=self.stream_decoder, engine=self.engine)
                else:
                    result, info = self.runtime.synthesize(request, log_fn=log_fn), {}
                torch.cuda.synchronize()
            finally:
                self._drop_step_inputs()
                if getattr(self, "arena", None) is not None and self.idle_release is not None:
                    self.idle_release.trim()
        return result, info

    def _drop_step_inputs(self):
        """1回の合成の中だけで使い回す plan の入力（文脈 K/V など）を捨てる。

        Adapter は直近2回分の context_kv_cache と、それを plan 用に並べた入力を持ち続け、
        _PrefixToCaption も prefix をつないだ K/V を持つ。合わせて 0.4〜0.5GB（16 ステップ・長文・
        話者あり）が合成後も残り、それが載った塊ごと IdleRelease の empty_cache で返せなくなっていた
        （待機中の専用 VRAM 3.3GB のうち約 1.4GB）。次の合成は別の cache なので、捨てても速さは同じ。
        """
        adapter = self.adapter
        while adapter is not None:
            if hasattr(adapter, "drop_buffers"):
                adapter.drop_buffers()
            prepared = getattr(adapter, "prepared", None)
            if prepared is not None and "prepared" in vars(adapter):
                prepared.clear()
            if "_merged" in vars(adapter):
                adapter._merged = None
            adapter = vars(adapter).get("adapter")

    def synthesize(self, request, speaker_tensor: torch.Tensor, out_wav, log_fn=None,
                   length_check: str = "off") -> dict:
        _cap_reference_seconds(request, self.runtime, getattr(self, "max_ref_seconds", None))
        try:
            with self.busy:
                # 合成は常駐ワーカー1本で動かす。HTTP のリクエストごとの新スレッドで走らせると、
                # 参照ありの speaker_encoder などが毎回スレッドの初回コスト（約0.8秒）を払う。
                result, info = self._worker.run(self._synthesize_on_stream, request, log_fn, length_check)
        finally:
            # 失敗（VRAM 不足など）で抜けたときも、待機中の VRAM を返すタイマーを掛け直す。
            if self.idle_release is not None:
                self.idle_release.touch()
        write_wav(out_wav, result.audio, result.sample_rate)
        return {"backend": self.name, "wall_s": result.total_to_decode,
                "audio_s": result.audio.shape[-1] / result.sample_rate,
                "latent": result.latents[0] if result.latents else None, **info}

    def close(self) -> None:
        """TensorRT エンジン・CUDA Graph・常駐ワーカー・adaLN 重みを明示的に解放する。"""
        if self.idle_release is not None:
            self.idle_release.close()
            self.idle_release = None
        if hasattr(self, "unload_plans"):
            self.unload_plans = None
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.close()
            self._worker = None
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
        for wrap in list(getattr(self, "graphs", {}).values()):
            if hasattr(wrap, "clear"):
                wrap.clear()
        if hasattr(self, "graphs"):
            self.graphs.clear()
        self._drop_step_inputs()
        runtime = getattr(self, "runtime", None)
        model = getattr(runtime, "model", None) if runtime is not None else None
        if self.generation == "v5":
            try:
                import trt_v5
                trt_v5.uninstall_v5_sample_hook(model)
            except Exception:  # noqa: BLE001
                pass
        elif self.adaln is not None:
            try:
                adaln_pre.uninstall_sample_hook(self.adaln)
            except Exception:  # noqa: BLE001
                pass
        if self.adaln is not None:
            if hasattr(self.adaln, "close"):
                self.adaln.close()
            self.adaln = None
        if model is not None:
            for attr in (
                "velocity",
                "forward_with_encoded_conditions",
                "project_context",
                "_encode_text_bucketed",
                "_project_context_static",
                "build_context_kv_cache",
            ):
                if attr in getattr(model, "__dict__", {}):
                    delattr(model, attr)
            dp = getattr(model, "duration_predictor", None)
            if dp is not None and "_encode_duration_tokens" in getattr(dp, "__dict__", {}):
                delattr(dp, "_encode_duration_tokens")
        if runtime is not None and getattr(runtime, "codec", None) is not None:
            if "decode_latent" in getattr(runtime.codec, "__dict__", {}):
                delattr(runtime.codec, "decode_latent")
        if self.codec is not None:
            if hasattr(self.codec, "close"):
                self.codec.close()
            self.codec = None
        if getattr(self, "arena", None) is not None:
            self.arena.drop()
            self.arena = None
        if self.engine is not None:
            if hasattr(self.engine, "close"):
                self.engine.close()
            else:
                for attr in ("context", "engine", "runtime", "outputs", "scratch"):
                    if hasattr(self.engine, attr):
                        try:
                            setattr(self.engine, attr, None)
                        except Exception:  # noqa: BLE001
                            pass
            self.engine = None
        self.adapter = None
        self.original_forward = None
        self.stream_decoder = None
        self.stream = None
        self.runtime = None


class RadeonBackend:
    """Resident DirectML diffusion + ONNX codec backend for AMD Radeon."""

    name = "radeon"

    def __init__(self, project_root: Optional[Path] = None,
                 worker_python: Optional[Path] = None,
                 codec_path: Optional[Path] = None):
        # The wrapper lives in <box>\irodori-tts\wrapper; the worker needs the
        # box root so it can see runtime/, models/, work/ and speakers/.
        root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
        self.precision = parse_radeon_precision()
        worker_python = worker_python or Path(os.environ.get(
            "IRODORI_RADEON_PYTHON",
            str(root / "work" / "amd-dml-venv" / "Scripts" / "python.exe")))
        if codec_path is None:
            codec_name = ("IRODORI_RADEON_CODEC_FP16" if self.precision == "fp16"
                          else "IRODORI_RADEON_CODEC")
            codec_default = (root / "work" / "codec_decoder_fp16.onnx"
                             if self.precision == "fp16"
                             else root / "work" / "codec_decoder.onnx")
            codec_path = Path(os.environ.get(codec_name, str(codec_default)))
        if not worker_python.exists():
            raise FileNotFoundError(
                f"Radeon DirectML Python not found: {worker_python}. "
                "Set IRODORI_RADEON_PYTHON to the amd-dml-venv interpreter.")
        if not codec_path.exists():
            hint = ("Set IRODORI_RADEON_CODEC_FP16 to a validated FP16 ONNX codec, "
                    "or export one with tools/export_radeon_codec.py --precision fp16."
                    if self.precision == "fp16" else
                    "Set IRODORI_RADEON_CODEC to codec_decoder.onnx.")
            raise FileNotFoundError(
                f"Radeon ONNX codec not found: {codec_path}. "
                + hint)
        os.environ.setdefault("HF_HOME", str(env_path("IRODORI_HF_HOME", DEFAULT_HF_HOME)))
        checkpoint = env_path("IRODORI_CHECKPOINT", DEFAULT_CHECKPOINT)
        if checkpoint_generation(checkpoint) == "v5":
            raise ValueError(
                "Irodori-TTS v5 モデルは現在 Radeon (DirectML) エンジンに未対応です。"
                "CPU を選んでください"
            )
        self.generation = "v4"
        _, InferenceRuntime, RuntimeKey, _, _ = _import_runtime()
        self.runtime = InferenceRuntime.from_key(RuntimeKey(
            checkpoint=str(checkpoint), model_device="cpu", model_precision="fp32",
            codec_device="cpu", codec_precision="fp32",
            codec_deterministic_encode=True, codec_deterministic_decode=True,
            compile_model=False, compile_dynamic=False,
        ))
        from radeon_bridge import Bridge
        self.bridge = Bridge(worker_python, root, self.runtime, compact=True,
                             precision=self.precision, checkpoint=checkpoint)
        try:
            self.codec_info = self.bridge.load_codec(codec_path)
            if self.codec_info.get("precision") != self.precision:
                raise ValueError(
                    f"Radeon {self.precision} requires a matching ONNX codec; "
                    f"got {self.codec_info.get('precision')!r} from {codec_path}")
            if (self.codec_info["sample_rate"] != self.runtime.codec.sample_rate
                    or self.codec_info["hop_length"] != int(self.runtime.codec.model.hop_length)):
                raise ValueError("Radeon ONNX codec sample rate/hop length does not match the runtime")
        except Exception:
            self.bridge.close()
            raise
        self.runtime.model.forward_with_encoded_conditions = self.bridge.forward
        # Reference audio encoding remains on CPU; waveform reconstruction
        # uses the resident variable-length ONNX decoder on the Radeon GPU.
        self.runtime.codec.decode_latent = self.bridge.decode

        # Reduce padding transferred over the CPU/DirectML pipe.
        seen = set()
        for tokenizer in (self.runtime.tokenizer, self.runtime.caption_tokenizer):
            if tokenizer is None or id(tokenizer) in seen:
                continue
            seen.add(id(tokenizer))
            original_encode = tokenizer.batch_encode
            def compact_encode(*pos, _original=original_encode, **kw):
                ids, mask = _original(*pos, **kw)
                positions = mask.any(dim=0).nonzero()
                length = int(positions[-1].item()) + 1 if positions.numel() else 1
                return ids[:, :length].contiguous(), mask[:, :length].contiguous()
            tokenizer.batch_encode = compact_encode

    def synthesize(self, request, speaker_tensor: torch.Tensor, out_wav, log_fn=None) -> dict:
        self.bridge.reset_stats()
        result = self.runtime.synthesize(request, log_fn=log_fn)
        write_wav(out_wav, result.audio, result.sample_rate)
        return {"backend": self.name, "wall_s": result.total_to_decode,
                "audio_s": result.audio.shape[-1] / result.sample_rate,
                "bridge": self.bridge.stats}

    def close(self):
        self.bridge.close()


# ---------------------------------------------------------------- wrapper
SPLIT_OPEN, SPLIT_CLOSE = "{", "}"  # 語彙分割で生まれたトークンの目印（コンソールでは色に変える）
_TOKEN_MARKS = {"▁": "␣", "​": "[ZW]"}


def token_view(runtime, text: str) -> Optional[str]:
    """ランタイムと同じ正規化・トークナイザで分けた結果を「今日は|ねぇ|…」の形で返す。

    半角スペースは ␣、ゼロ幅スペースは [ZW] で見えるようにする。
    トークナイザが無いバックエンドでは None。
    """
    tokenizer = getattr(getattr(runtime, "tokenizer", None), "tokenizer", None)
    if tokenizer is None:
        return None
    from token_split import split_token_groups, split_token_ids
    if getattr(runtime, "model_generation", "v4") == "v5":
        from irodori_tts_v5.text_normalization import normalize_text as _norm_v5
        normalized = _norm_v5(text, preserve_tags=True).strip()
    else:
        from irodori_tts.text_normalization import normalize_text
        normalized = normalize_text(text).strip()

    # 見えない区切りと語彙分割は、合成時と同じく split_token_ids でエンコードする
    ids = split_token_ids(tokenizer, normalized)
    groups = split_token_groups(tokenizer, normalized)
    pieces = []
    for piece in tokenizer.convert_ids_to_tokens(ids):
        for raw, mark in _TOKEN_MARKS.items():
            piece = piece.replace(raw, mark)
        pieces.append(piece)
    count = len(pieces)
    # 語彙分割で 1 つのトークンが分かれた範囲を { } で囲む（ゼルダの伝説 → {ゼルダ|の|伝説}）
    parts, index = [], 0
    while index < count:
        end = index + 1
        if groups[index] is not None:
            while end < count and groups[end] == groups[index]:
                end += 1
            parts.append(SPLIT_OPEN + "|".join(pieces[index:end]) + SPLIT_CLOSE)
        else:
            parts.append(pieces[index])
        index = end
    pieces = parts
    return f"tokens ({count}): " + "|".join(pieces)


def _speaker_dim_message(name: Optional[str], dim: int, model_dim: int) -> str:
    label = f"話者「{name}」" if name else "話者ミックス"
    return (f"{label}の埋め込みは {dim} 次元で、選択中のモデル（{model_dim} 次元）では使えません。"
            "話者ファイルは作成に使ったモデル専用です（既存の話者は v4.1 Small 系用の 768 次元）。"
            "このモデルでは「話者なし」か参照音声を使うか、このモデル用の話者ファイルを用意してください")


def _token_rows(tensor: torch.Tensor, model_dim: Optional[int],
                name: Optional[str] = None) -> torch.Tensor:
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise ValueError("speaker cassette has an unsupported shape")
    if model_dim is not None and tensor.shape[1] != model_dim:
        raise ValueError(_speaker_dim_message(name, tensor.shape[1], model_dim))
    return tensor


_SPEAKER_MIX_SOFT_NN_TEMP = 0.05


def _unit_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _restore_row_norms(x: torch.Tensor, target_norms: torch.Tensor) -> torch.Tensor:
    norms = x.norm(dim=-1, keepdim=True)
    safe = norms > 1e-8
    rescaled = (x / norms.clamp_min(1e-8)) * target_norms.unsqueeze(-1)
    return torch.where(safe, rescaled, x)


def _blend_speakers(sources: list[tuple[torch.Tensor, float, Optional[str]]],
                    model_dim: Optional[int]) -> Optional[torch.Tensor]:
    """複数の話者埋め込みをソフト最近傍対応＋L2ノルム復元で合成する。

    - K-Means の 64 トークン話者は話者ごとにクラスタ順が異なるため、基準話者の各トークンに
      近いトークンをソフト対応（softmax(cos / temp)）で引き当ててから重み付き平均する。
    - 合成後に L2 ノルムを元話者の重み付き平均スケールへ戻し、全体ゲインは max(strength) に
      そろえる（単純足し算によるノルム過大や、異クラスタ平均によるノルム縮小・荒れを防ぐ）。
    - 単一話者のときは元のテンソル × 強度をそのまま返す（強度 1.0 なら無変換）。
    """
    active: list[tuple[torch.Tensor, float]] = []
    for raw_tensor, raw_strength, name in sources:
        strength = float(raw_strength)
        if not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("speaker strength must be between 0 and 1")
        if strength == 0:
            continue
        rows = _token_rows(raw_tensor, model_dim, name)
        active.append((rows, strength))

    if not active:
        return None
    if len(active) == 1:
        tensor, strength = active[0]
        return tensor if strength == 1.0 else (tensor.float() * strength).to(tensor.dtype)

    out_dtype = active[0][0].dtype
    out_device = active[0][0].device
    total_strength = sum(s for _, s in active)
    gain = max(s for _, s in active)
    weights = [s / total_strength for _, s in active]
    tensors = [t.to(device=out_device, dtype=torch.float32) for t, _ in active]

    # 基準話者はトークン数が最大のものを優先（64+16 混在でも 64 トークンを保持）、同数なら重み最大
    anchor_idx = max(
        range(len(tensors)),
        key=lambda i: (tensors[i].shape[0], weights[i], -i),
    )
    anchor = tensors[anchor_idx]

    # Token #0（全体平均・話速用）
    t0_mix = torch.zeros_like(anchor[0])
    target_t0_norm = 0.0
    for t, w in zip(tensors, weights):
        t0_mix += t[0] * w
        target_t0_norm += float(t[0].norm().item()) * w
    t0_out = _restore_row_norms(t0_mix.unsqueeze(0), torch.tensor([target_t0_norm], device=out_device))[0]

    if anchor.shape[0] == 1:
        combined = t0_out.unsqueeze(0)
    else:
        anchor_rest = anchor[1:]
        anchor_unit = _unit_rows(anchor_rest)
        k_tokens = anchor_rest.shape[0]
        rest_mix = torch.zeros_like(anchor_rest)
        target_rest_norm = torch.zeros(k_tokens, device=out_device, dtype=torch.float32)

        for idx, (t, w) in enumerate(zip(tensors, weights)):
            if idx == anchor_idx:
                aligned = anchor_rest
                norms = anchor_rest.norm(dim=-1)
            elif t.shape[0] > 1:
                cand = t[1:]
                sim = anchor_unit @ _unit_rows(cand).T
                attn = torch.softmax(sim / _SPEAKER_MIX_SOFT_NN_TEMP, dim=-1)
                matched = attn @ cand
                norms = attn @ cand.norm(dim=-1)
                aligned = _restore_row_norms(matched, norms)
            else:
                aligned = t[0:1].expand(k_tokens, -1)
                norms = t[0].norm().expand(k_tokens)
            rest_mix += aligned * w
            target_rest_norm += norms * w

        rest_out = _restore_row_norms(rest_mix, target_rest_norm)
        combined = torch.cat([t0_out.unsqueeze(0), rest_out], dim=0)

    return (combined * gain).to(dtype=out_dtype)


def _add_speakers(speaker_tensor: Optional[torch.Tensor], additional_speakers, cassette,
                  model_dim: Optional[int],
                  speaker_strength: float = 1.0,
                  speaker_name: Optional[str] = None) -> Optional[torch.Tensor]:
    """基本話者と追加話者を合成する。合成と「組み合わせを話者として保存」で同じ値にするため共通にしている。"""
    sources: list[tuple[torch.Tensor, float, Optional[str]]] = []
    if speaker_tensor is not None:
        sources.append((speaker_tensor, float(speaker_strength), speaker_name))
    for additional_name, raw_strength in additional_speakers:
        strength = float(raw_strength)
        if not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("additional speaker strength must be between 0 and 1")
        if strength == 0:
            continue
        sources.append((cassette.get(additional_name), strength, additional_name))
    return _blend_speakers(sources, model_dim)


def mix_line_speakers(cassette, speaker_name: str, speaker_strength: float,
                      additional_speakers, model_dim: Optional[int] = None) -> Optional[torch.Tensor]:
    """セリフ設定の「基本の話者＋追加話者」を1本の埋め込みにする。
    synthesize が ref_embed として渡す値と同じになる（保存した話者を強度1で使えば同じ声）。"""
    if len(additional_speakers) > 3:
        raise ValueError("追加話者は最大3人までです")
    speaker_strength = float(speaker_strength)
    if not math.isfinite(speaker_strength) or not 0 <= speaker_strength <= 1:
        raise ValueError("speaker strength must be between 0 and 1")
    speaker_tensor = None
    if speaker_name and speaker_strength > 0:
        speaker_tensor = cassette.get(speaker_name)
        _token_rows(speaker_tensor, model_dim, speaker_name)
    return _add_speakers(
        speaker_tensor,
        additional_speakers,
        cassette,
        model_dim,
        speaker_strength=speaker_strength,
        speaker_name=speaker_name,
    )


def _pick_default_speaker(cassette: "SpeakerCassette") -> Optional[str]:
    for preferred in ("tsukuyomi", "ureshun", "unleashguang", "fairy", "kugimiya"):
        if cassette.has(preferred):
            return preferred
    return cassette.speakers[0] if cassette.speakers else None


class IrodoriTTS:
    """Top-level wrapper. Resolves backend at construction time."""

    def __init__(self,
                 backend: str = "auto",
                 embed_dirs: Optional[Iterable[Path]] = None,
                 plan_path: Optional[Path] = None,
                 allow_no_speaker: bool = False):
        self.embed_dirs = list(embed_dirs) if embed_dirs is not None else resolve_embed_dirs()
        self.cassette = SpeakerCassette(self.embed_dirs)
        if not self.cassette.speakers and not allow_no_speaker:
            raise FileNotFoundError(
                f"no *.speaker.safetensors in {self.embed_dirs}"
            )
        if backend == "auto":
            backend = self._select_backend(plan_path)
        if backend == "trt":
            self.backend: object = TrtBackend(plan_path or DEFAULT_PLAN_PATH)
        elif backend == "cpu":
            self.backend = TorchBackend(device="cpu")
        elif backend == "cuda":
            self.backend = TorchBackend(device="cuda")
        elif backend == "triton":
            os.environ["IRODORI_TRITON"] = "1"
            self.backend = TorchBackend(device="cuda")
        elif backend == "radeon":
            self.backend = RadeonBackend(project_root=Path(__file__).resolve().parents[2])
        else:
            self.backend = TorchBackend()
        # 語彙分割（出現度の低い長いトークンを避ける）と見えない区切り（U+2063）に対応させる
        from token_split import install_split_encoding
        self.split_encoding = False
        runtime = getattr(self.backend, "runtime", None)
        tokenizer = getattr(runtime, "tokenizer", None)
        if tokenizer is not None:
            # v5 は tokenizer と caption_tokenizer が同一インスタンスを共有している。
            # 語彙分割フックがキャプション側に波及しないよう、浅いコピーに装着する。
            if getattr(runtime, "caption_tokenizer", None) is tokenizer:
                tokenizer = copy.copy(tokenizer)
                runtime.tokenizer = tokenizer
            install_split_encoding(tokenizer)
            self.split_encoding = True
        # 同じ参照音声を毎回エンコードし直さない（v4/v5 ともに内容の SHA-256 でキャッシュする）
        if runtime is not None and (
            hasattr(runtime, "_reference_wavs") or hasattr(runtime, "_load_reference_latent")
        ):
            import reference_cache
            reference_cache.install(runtime)
        # Pick each speaker's embedding made for this model's width and generation.
        self.cassette.preferred_dim = self.speaker_dim()
        self.cassette.preferred_generation = self.generation
        self.default_speaker = self._pick_default_speaker()

    @staticmethod
    def _select_backend(plan_path: Optional[Path]) -> str:
        if os.environ.get("IRODORI_BACKEND") == "torch":
            return "torch"
        if os.environ.get("IRODORI_BACKEND") == "trt":
            return "trt"
        if checkpoint_generation(env_path("IRODORI_CHECKPOINT", DEFAULT_CHECKPOINT)) == "v5":
            return "torch"
        if not torch.cuda.is_available():
            return "torch"
        if plan_path is None:
            plan_path = DEFAULT_PLAN_PATH
        if not plan_path.exists():
            return "torch"
        return "trt"

    @property
    def generation(self) -> str:
        """Loaded model generation ('v5' or 'v4')."""
        gen = getattr(self.backend, "generation", None)
        if gen in ("v4", "v5"):
            return gen
        runtime = getattr(self.backend, "runtime", None)
        gen = getattr(runtime, "model_generation", None)
        return gen if gen in ("v4", "v5") else "v4"

    def _pick_default_speaker(self) -> Optional[str]:
        return _pick_default_speaker(self.cassette)

    def speakers(self) -> list[str]:
        return self.cassette.speakers

    @property
    def supports_prefix(self) -> bool:
        """前のセリフから続けて生成（blockwise）できるか。対応モデルを PyTorch か TensorRT で動かすときだけ。

        TensorRT は prefix を caption 枠に足して渡す（_PrefixToCaption）。Radeon の DirectML 側の
        DiT は prefix の入力を持たない。
        """
        runtime = getattr(self.backend, "runtime", None)
        name = getattr(self.backend, "name", "")
        if name == "trt":
            return getattr(self.backend, "prefix_capable", False) is True
        return name == "torch" and bool(getattr(runtime, "supports_prefix", False))

    def _apply_blockwise_defaults(self, request) -> None:
        """前のセリフから続けて生成できるモデルでは、末尾に残った長い無音を切り（次の行との間がそろう）、
        長さの予測で文頭・文末の記号が足す長さを BLOCKWISE_EDGE_CAP_FRAMES までにする（速さの指定はそのまま）。"""
        if not self.supports_prefix or self.generation == "v5":
            return
        request.tail_silence_max = BLOCKWISE_TAIL_SILENCE_MAX
        request.duration_edge_cap_frames = BLOCKWISE_EDGE_CAP_FRAMES
        prefix_seconds = blockwise_prefix_seconds(os.environ.get("IRODORI_CHECKPOINT", ""))
        if prefix_seconds is not None:
            import context_latents
            request.prefix_seconds = prefix_seconds
            context_latents.ENCODE_TAIL_SECONDS = prefix_seconds + 0.5

    def speaker_dim(self) -> Optional[int]:
        """Speaker embedding width of the loaded model (768 for v4.1 Small)."""
        runtime = getattr(self.backend, "runtime", None)
        dim = getattr(getattr(runtime, "model_cfg", None), "speaker_dim", None)
        return int(dim) if dim else None

    def search_dirs(self) -> list[str]:
        return [str(d) for d in self.cassette.dirs]

    def voice_latent(self, name: str) -> Path:
        """声づくりの声の latent（読み込み中のモデルの codec 用）。無ければ保存した音声から作る。"""
        import voice_design
        return voice_design.ensure_latent(self.cassette.path_for(name),
                                          getattr(self.backend, "runtime", None))

    def refresh_cassette(self) -> None:
        self.cassette.refresh()

    def synthesize(self,
                   text: str,
                   speaker: Optional[str] = None,
                   out_wav: Optional[Path] = None,
                   seed: Optional[int] = 1001,
                   num_steps: int = 8,
                   seconds: Optional[float] = None,
                   duration_scale: float = 1.0,
                   cfg_scale_text: float = 3.0,
                   cfg_scale_speaker: float = 5.0,
                   cfg_scale_caption: float = 3.0,
                   cfg_min_t: float = 0.5,
                   caption: Optional[str] = None,
                   caption_strength: float = 1.0,
                   reference_strength: float = 1.0,
                   speaker_strength: float = 1.0,
                   secondary_speaker: Optional[str] = None,
                   secondary_speaker_strength: float = 0.5,
                   additional_speakers: Optional[list[tuple[str, float]]] = None,
                   ref_wav: Optional[str] = None,
                   t_schedule_mode: str = "sway",
                   sway_coeff: float = -1.0,
                   log_fn=None,
                   speaker_tensor_override: Optional[torch.Tensor] = None,
                   prefix_latent: Optional[torch.Tensor] = None,
                   prefix_tail_seconds: float = 0.0,
                   prefix_prev_text: Optional[str] = None,
                   lookahead_text: Optional[str] = None,
                   watermark: bool = False,
                   length_check: str = "off",
                   voice_caption: Optional[str] = None,
                   style_caption: Optional[str] = None,
                   cfg_scale_voice: Optional[float] = None,
                   cfg_scale_style: Optional[float] = None,
                   cfg_scale_tag: Optional[float] = None,
                   cfg_min_t_voice: Optional[float] = None,
                   cfg_min_t_style: Optional[float] = None,
                   cfg_min_t_tag: Optional[float] = None) -> dict:
        """prefix_latent: 前のセリフの latent（blockwise / v5 continuation 対応モデルのときだけ使う）。
        prefix_tail_seconds: 前のセリフの末尾の無音の秒数（v4 blockwise で行の間をそろえるのに使う）。
        prefix_prev_text: 前のセリフの文。v4 blockwise では余白判定に、v5 では original_text として使う。
        lookahead_text: 次のセリフの文（v4 blockwise 対応モデルだけ）。
        watermark: 出力に透かしを入れる（参照音声を使うときは指定が無くても入れる）。"""
        if not text.strip():
            raise ValueError("text must not be empty")
        if not getattr(self, "split_encoding", False):
            from token_split import strip_marks
            text = strip_marks(text)
            if lookahead_text:
                lookahead_text = strip_marks(lookahead_text)
            if prefix_prev_text:
                prefix_prev_text = strip_marks(prefix_prev_text)
        speaker_name = self.default_speaker if speaker is None else speaker
        if ref_wav is not None and speaker_tensor_override is not None:
            raise ValueError("reference audio and speaker mix cannot be combined")
        if additional_speakers is None:
            additional_speakers = ([] if secondary_speaker is None else
                                   [(secondary_speaker, secondary_speaker_strength)])
        if len(additional_speakers) > 3:
            raise ValueError("追加話者は最大3人までです")
        if ref_wav is not None and additional_speakers:
            raise ValueError("音声リファレンスと追加話者は同時に使えません")
        # 声づくりの声は、保存した参照音声のエンコード結果（latent）で表す。
        # セリフに参照音声が付いていればそちらを優先する（埋め込みの話者と同じ扱い）。
        voice_latent = None
        voice = bool(ref_wav is None and speaker_tensor_override is None and speaker_name
                     and getattr(self.cassette, "is_voice", lambda _name: False)(speaker_name))
        if voice and additional_speakers:
            raise ValueError("声づくりの声と追加話者は同時に使えません")
        speaker_strength = float(speaker_strength)
        if not math.isfinite(speaker_strength) or not 0 <= speaker_strength <= 1:
            raise ValueError("speaker strength must be between 0 and 1")
        is_v5 = self.generation == "v5"
        model_dim = self.speaker_dim()
        if model_dim is not None:
            # Use each speaker's embedding for this model's width.
            self.cassette.preferred_dim = model_dim
        self.cassette.preferred_generation = self.generation
        if voice and speaker_strength > 0:
            voice_latent = self.voice_latent(speaker_name)
        speaker_tensor = (speaker_tensor_override if speaker_tensor_override is not None
                          else None if ref_wav or speaker_strength == 0 or voice
                          else (self.cassette.get(speaker_name) if speaker_name else None))

        if speaker_tensor is not None:
            _token_rows(speaker_tensor, model_dim,
                        None if speaker_tensor_override is not None else speaker_name)

        speaker_tensor = _add_speakers(
            speaker_tensor,
            additional_speakers,
            self.cassette,
            model_dim,
            speaker_strength=speaker_strength,
            speaker_name=None if speaker_tensor_override is not None else speaker_name,
        )
        # out_wav may also be a binary file object (io.BytesIO) to keep the
        # resident engine off the disk.
        if out_wav is None or isinstance(out_wav, (str, os.PathLike)):
            out_wav = Path(out_wav) if out_wav else Path(f"outputs/{speaker_name}_{seed}.wav")
            out_wav.parent.mkdir(parents=True, exist_ok=True)
        if is_v5:
            has_speaker_source = bool(
                ref_wav is not None or voice_latent is not None or speaker_tensor is not None)
            v_cap = str(voice_caption).strip() if voice_caption else None
            s_cap = str(style_caption).strip() if style_caption else None
            legacy_cap = str(caption).strip() if caption else None
            runtime = getattr(self.backend, "runtime", None)
            is_mf = bool(getattr(runtime, "is_meanflow", False))
            if legacy_cap and v_cap is None and s_cap is None:
                if has_speaker_source or is_mf:
                    s_cap = legacy_cap
                else:
                    v_cap = legacy_cap
            if is_mf and v_cap:
                v_cap = None
            if v_cap and has_speaker_source:
                raise ValueError(
                    "Irodori-TTS v5 では、話者・音声参照と声質キャプション（voice_caption）は"
                    "同時に指定できません。スタイルキャプション（style_caption）を使うか、"
                    "話者を「話者なし」にしてください"
                )
            _, _, _, SamplingRequest, _ = _import_runtime("v5")
            cfg_min_t_val = float(cfg_min_t)
            min_t_voice_val = (max(0.7, cfg_min_t_val) if cfg_min_t_voice is None
                               else max(float(cfg_min_t_voice), cfg_min_t_val if cfg_min_t_val > 1.0 else 0.0))
            min_t_style_val = (max(0.7, cfg_min_t_val) if cfg_min_t_style is None
                               else max(float(cfg_min_t_style), cfg_min_t_val if cfg_min_t_val > 1.0 else 0.0))
            min_t_tag_val = 0.7 if cfg_min_t_tag is None else float(cfg_min_t_tag)
            request = SamplingRequest(
                text=text,
                voice_caption=v_cap,
                style_caption=s_cap,
                ref_wav=ref_wav,
                ref_latent=str(voice_latent) if (ref_wav is None and voice_latent is not None) else None,
                ref_embed=(speaker_tensor.detach().contiguous()
                           if (ref_wav is None and voice_latent is None and speaker_tensor is not None) else None),
                num_candidates=1, decode_mode="batch",
                seconds=seconds, duration_scale=float(duration_scale), raise_if_too_long=True,
                num_steps=num_steps, t_schedule_mode=t_schedule_mode, sway_coeff=float(sway_coeff),
                cfg_scale_text=float(cfg_scale_text),
                cfg_scale_speaker=float(cfg_scale_speaker),
                cfg_scale_voice=3.0 if cfg_scale_voice is None else float(cfg_scale_voice),
                cfg_scale_style=5.0 if cfg_scale_style is None else float(cfg_scale_style),
                cfg_scale_tag=5.0 if cfg_scale_tag is None else float(cfg_scale_tag),
                cfg_min_t=cfg_min_t_val,
                cfg_min_t_voice=min_t_voice_val,
                cfg_min_t_style=min_t_style_val,
                cfg_min_t_tag=min_t_tag_val,
                seed=seed,
                watermark=bool(ref_wav is not None or watermark),
            )
            if prefix_latent is not None:
                orig_text = (prefix_prev_text or "").strip()
                if orig_text:
                    request.continuation_latent = prefix_latent
                    request.original_text = orig_text
                    request.continuation_tail_seconds = float(prefix_tail_seconds)
                    request.continuation_gap_max = V5_CONT_GAP_MAX
                    request.continuation_lead_frames = V5_CONT_LEAD_FRAMES
                    request.continuation_tail_max = V5_CONT_TAIL_MAX
                    request.continuation_retry_on_cutoff = True
                    request.continuation_max_retries = V5_CONT_MAX_RETRIES
                else:
                    print("[irodori] v5 continuation requires original_text (prefix_prev_text); "
                          "generating it on its own", file=sys.stderr, flush=True)
        else:
            _, _, _, SamplingRequest, _ = _import_runtime("v4")
            request = SamplingRequest(
                text=text, caption=caption,
                caption_strength=float(caption_strength),
                reference_strength=float(reference_strength),
                # Empty string is not the same as an omitted embedding to the
                # runtime; use None until a cassette is actually staged below.
                ref_wav=ref_wav, ref_embed=None, no_ref=False,
                num_candidates=1, decode_mode="batch",
                seconds=seconds, duration_scale=float(duration_scale),
                num_steps=num_steps, t_schedule_mode=t_schedule_mode, sway_coeff=float(sway_coeff),
                cfg_scale_text=float(cfg_scale_text),
                cfg_scale_speaker=float(cfg_scale_speaker), cfg_scale_caption=float(cfg_scale_caption),
                cfg_min_t=float(cfg_min_t),
                seed=seed,
            )
            if ref_wav is not None:
                # Reference audio can clone anyone's voice, so mark that output even
                # when its strength is 0.  Registered speakers stay unmarked.
                request.watermark = True
            elif voice_latent is not None:
                # 声づくりの声は kataribe で生成した音声だけから作るので、登録話者と同じく透かしは入れない。
                # 話者の強さのスライダーは、参照の強さ（話者条件の強さ）に当てる。
                request.ref_latent = str(voice_latent)
                request.reference_strength = speaker_strength
            elif speaker_tensor is not None:
                # Hand the tensor over directly instead of a .speaker.safetensors
                # round trip; the runtime receives identical values.
                request.ref_embed = speaker_tensor.detach().contiguous()
            else:
                request.no_ref = True
            if watermark:
                request.watermark = True
            self._apply_blockwise_defaults(request)
            if self.supports_prefix and lookahead_text and lookahead_text.strip():
                request.lookahead_text = lookahead_text
            if prefix_latent is not None:
                if self.supports_prefix:
                    request.prefix_latent = prefix_latent
                    request.prefix_tail_seconds = float(prefix_tail_seconds)
                    request.prefix_lead_frames = blockwise_lead_frames(prefix_prev_text)
                else:
                    print("[irodori] this model/backend cannot continue from the previous line; "
                          "generating it on its own", file=sys.stderr, flush=True)
        if os.environ.get("IRODORI_SHOW_TOKENS", "1") != "0":
            # 読めない語の確認用に、モデルに渡るトークンの分け方をコンソールに出す
            try:
                view = token_view(getattr(self.backend, "runtime", None), text)
            except Exception as exc:  # noqa: BLE001 - 表示の失敗で合成を止めない
                view = f"tokens: 表示できませんでした（{exc}）"
            if view:
                console_ui.notice("irodori", view, stderr=True, style="dim")
        start = time.perf_counter()
        # A sink set by the HTTP layer (stream_decode.stream_to) receives the first windows
        # of the audio while the rest is still being decoded.  Reference audio is
        # watermarked as a whole, so it is never streamed; v5 continuation prepends 1s of
        # history before decoding and slices it off afterward, so skip streaming there too.
        stream = current_sink()
        decoder = getattr(self.backend, "stream_decoder", None)
        v5_continuation = is_v5 and getattr(request, "continuation_latent", None) is not None
        if stream is not None and decoder is not None and ref_wav is None and not v5_continuation:
            decoder.begin(stream)
        # 長さの測り直し（2 パス）は PyTorch の CUDA / CPU と、ポインタ出力のある TensorRT の plan（length_check.py）
        extra = ({"length_check": "on"}
                 if length_check == "on" and not is_v5
                 and isinstance(self.backend, (TorchBackend, TrtBackend)) else {})
        try:
            try:
                result = self.backend.synthesize(request, speaker_tensor, out_wav, log_fn=log_fn, **extra)
            except Exception as exc:  # noqa: BLE001 - 長すぎる行と、先読みの境目が見つからないときだけ作り直す
                if is_v5 and long_text.too_long(exc):
                    result = self._synthesize_long(request, speaker_tensor, out_wav, log_fn, stream, decoder)
                elif not getattr(exc, "lookahead_no_gap", False):
                    raise
                else:
                    result = None
            if result is None:
                # 次の行と間を置かずにつながった（笑い声など）。先読みをやめて、この行だけで作る
                console_ui.notice("irodori", "次のセリフとの切れ目がはっきりしないので、このセリフだけで作り直します",
                                  stderr=True, style="dim")
                request.lookahead_text = None
                result = self.backend.synthesize(request, speaker_tensor, out_wav, log_fn=log_fn, **extra)
        finally:
            if decoder is not None:
                decoder.end()
        wall = time.perf_counter() - start
        return {
            "backend": result["backend"],
            "wall_s": wall,
            "engine_wall_s": result["wall_s"],
            "audio_s": result["audio_s"],
            "speaker": speaker_name,
            "seed": seed,
            "out_wav": str(out_wav) if isinstance(out_wav, Path) else None,
            # 返した音声の latent（PyTorch・TensorRT のバックエンド）。次のセリフの prefix に使う。
            "latent": result.get("latent"),
            "watermarked": bool(request.watermark),
            # 60 秒を超えて分けて作った行なら、latent にあたる最後の塊の文
            "tail_text": result.get("tail_text"),
            "length_check": result.get("length_check", "off"),
        }

    def _synthesize_long(self, request, speaker_tensor, out_wav, log_fn, stream, decoder) -> dict:
        """1 回の上限（60 秒）を超える v5 の行を、分けて作ってつなぐ（long_text.py）。"""
        import io
        import soundfile as sf
        from irodori_tts_v5.text_normalization import normalize_text

        def run(part):
            # 続きの行と参照音声の行は、作り終わるまで音が決まらない（窓ごとには送らない）
            windowed = (stream is not None and decoder is not None
                        and part.continuation_latent is None and not part.watermark)
            if decoder is not None:
                decoder.end()
                if windowed:
                    decoder.begin(stream)
            wav = io.BytesIO()
            result = self.backend.synthesize(part, speaker_tensor, wav, log_fn=log_fn)
            wav.seek(0)
            pcm, rate = sf.read(wav, dtype="int16", always_2d=True)
            return pcm[:, 0], rate, decoder.sent_samples if windowed else 0, result

        pcm, rate, tail_text, results = long_text.synthesize_parts(
            request, normalize_text(request.text, preserve_tags=True), run, emit=stream,
            notice=lambda message: console_ui.notice("irodori", message, stderr=True, style="dim"))
        sf.write(out_wav, pcm, rate, format="WAV", subtype="PCM_16")
        return {**results[-1], "wall_s": sum(r["wall_s"] for r in results),
                "audio_s": len(pcm) / rate, "tail_text": tail_text}

    def close(self) -> None:
        backend = getattr(self, "backend", None)
        self.backend = None
        close = getattr(backend, "close", None)
        if close is not None:
            close()
        cassette = getattr(self, "cassette", None)
        if cassette is not None and hasattr(cassette, "_cache"):
            cassette._cache.clear()


# ---------------------------------------------------------------- CLI / serve
_DESCRIPTION = "Irodori-TTS をコマンドラインから使います（1 回生成して終了／HTTP サーバー）。"

_EXAMPLES = [
    ("話者の一覧", 'tts_cli --list-speakers'),
    ("1 行生成して、そのまま再生", 'tts_cli --speaker tsukuyomi --text "こんにちは" --play'),
    ("ファイルの各行をまとめて生成", 'tts_cli --speaker tsukuyomi --text-file lines.txt --out-dir out'),
    ("AI・スクリプトから（結果は 1 行 1 件の JSON）", 'tts_cli --json --speaker tsukuyomi --text-file lines.txt'),
    ("ステップ数・シード・音声の長さを指定", 'tts_cli --speaker tsukuyomi --text "ありがとう" --num-steps 16 --seed 7 --seconds 3'),
    ("HTTP サーバーとして起動", 'tts_cli --mode serve --port 8765'),
]

_ENVIRONMENT = [
    ("IRODORI_BACKEND", "--backend auto のときの選び方（trt か torch）"),
    ("IRODORI_EMBED_DIR / IRODORI_EMBED_DIRS", "話者ファイル（*.speaker.safetensors）の探し先"),
    ("IRODORI_CHECKPOINT", "モデルの重み（.safetensors）"),
    ("IRODORI_HF_HOME", "Hugging Face のキャッシュ先"),
    ("NO_COLOR / IRODORI_PLAIN_CONSOLE", "1 にすると色・枠・スピナーを使わず、従来の 1 行表示にする"),
]


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """既定値を日本語で help の末尾に足す（既定が無い・フラグのものは足さない）。"""

    def _get_help_string(self, action):
        text = action.help or ""
        if action.default not in (None, False, [], argparse.SUPPRESS) and action.option_strings:
            text += f"（既定: {action.default}）"
        return text


class _HelpAction(argparse.Action):
    """-h / --help。端末では rich の見やすいページ、パイプ・ファイルでは通常の argparse のヘルプ。"""

    def __init__(self, option_strings, dest=argparse.SUPPRESS, default=argparse.SUPPRESS, help=None):
        super().__init__(option_strings, dest=dest, default=default, nargs=0, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        if console_ui.fancy():
            groups = []
            for group in parser._action_groups:  # noqa: SLF001 - argparse に公開 API が無い
                rows = []
                for action in group._group_actions:  # noqa: SLF001
                    if not action.option_strings:
                        continue
                    flags = ", ".join(action.option_strings)
                    if action.nargs != 0:
                        flags += f" {action.metavar or action.dest.upper()}"
                    text = action.help or ""
                    if (action.default not in (None, False, [], argparse.SUPPRESS)
                            and action.option_strings and action.nargs != 0):
                        text += f"  [既定: {action.default}]"
                    rows.append((flags, text))
                if rows:
                    groups.append((group.title, rows))
            console_ui.help_page(parser.prog, _DESCRIPTION, groups, _EXAMPLES, _ENVIRONMENT)
        else:
            parser.print_help()
        parser.exit()


def _build_argparser() -> argparse.ArgumentParser:
    epilog = "使用例:\n" + "\n".join(f"  # {text}\n  {cmd}" for text, cmd in _EXAMPLES)
    epilog += "\n\n環境変数:\n" + "\n".join(f"  {name:<36}  {text}" for name, text in _ENVIRONMENT)
    ap = argparse.ArgumentParser(prog="tts_cli", description=_DESCRIPTION, epilog=epilog,
                                 formatter_class=_HelpFormatter, add_help=False)
    gen = ap.add_argument_group("生成")
    gen.add_argument("--speaker", help="話者の名前（--list-speakers で確認）。cli モードでは必須")
    gen.add_argument("--text", help="生成するセリフ。cli モードでは --text か --text-file のどちらかが必須")
    gen.add_argument("--text-file", type=Path, help="セリフのファイル（UTF-8、空でない 1 行が 1 セリフ）")
    gen.add_argument("--seed", type=int, default=1001, help="乱数のシード。同じ値なら同じ声になる")
    gen.add_argument("--num-steps", type=int, default=8,
                     help="サンプリングのステップ数。多いほど高品質で遅い")
    gen.add_argument("--seconds", type=float, default=None, help="音声の長さ（秒）。指定しないと自動")
    gen.add_argument("--voice-caption", default=None, help="[v5] 声質のキャプション（話者指定とは併用不可）")
    gen.add_argument("--style-caption", default=None, help="[v5] 話し方・感情・場面のキャプション")
    out = ap.add_argument_group("出力")
    out.add_argument("--out", type=Path, help="出力 WAV のパス（指定しないと <out-dir>/<話者>_<seed>.wav）")
    out.add_argument("--out-dir", type=Path, default=Path("outputs"), help="出力 WAV を置くフォルダ")
    out.add_argument("--play", action="store_true", help="生成するたびにその WAV を再生する（Windows）")
    out.add_argument("--json", action="store_true",
                     help="[AI・スクリプト向け] 結果を 1 行 1 件の JSON で stdout に出す。色やスピナーは使わず、"
                          "エラーも JSON。終了コード: 0 成功 / 2 引数の誤り / 3 話者なし / 4 モデル・環境 / 5 生成失敗")
    eng = ap.add_argument_group("エンジン")
    eng.add_argument("--backend", choices=("auto", "trt", "torch", "cpu", "cuda", "radeon"), default="auto",
                     help="推論方式。auto=TensorRT の plan があれば trt、なければ torch / trt=TensorRT（NVIDIA）"
                          " / torch=PyTorch（CUDA があれば GPU）/ cuda=CUDA の PyTorch / cpu=CPU の PyTorch"
                          " / radeon=DirectML（AMD）")
    eng.add_argument("--mode", choices=("cli", "serve"), default="cli",
                     help="cli=生成して終了 / serve=HTTP サーバーとして待ち受ける")
    eng.add_argument("--port", type=int, default=8765, help="serve モードの待ち受けポート")
    spk = ap.add_argument_group("話者")
    spk.add_argument("--list-speakers", action="store_true", help="使える話者を表示して終了")
    spk.add_argument("--list-search-dirs", action="store_true", help="話者ファイルの探し先を表示して終了")
    spk.add_argument("--embed-dir", action="append", type=Path, default=[],
                     help="話者ファイル（*.speaker.safetensors）の探し先を足す。相対パスは今のフォルダ基準。複数回指定できる")
    spk.add_argument("--refresh-cassette", action="store_true",
                     help="話者フォルダを読み直し、GPU のキャッシュを捨ててから始める")
    other = ap.add_argument_group("その他")
    other.add_argument("-h", "--help", action=_HelpAction, help="このヘルプを表示して終了")
    return ap


# 終了コード（スクリプト・AI が結果を判断できるように）
EXIT_OK = 0
EXIT_USAGE = 2      # 引数の誤り（話者・セリフの指定漏れ、ファイルが無いなど）
EXIT_SPEAKER = 3    # 指定した話者が見つからない
EXIT_ENVIRONMENT = 4  # モデル・環境が使えない（読み込みの失敗）
EXIT_FAILED = 5     # 生成に失敗した


def _build_tts(args: argparse.Namespace) -> IrodoriTTS:
    embed_dirs = resolve_embed_dirs(args.embed_dir) if args.embed_dir else None
    tts = IrodoriTTS(backend=args.backend, embed_dirs=embed_dirs)
    if args.refresh_cassette:
        tts.refresh_cassette()
    return tts


def _fail(as_json: bool, code: int, kind: str, message: str, *,
          suggestions: Optional[list[str]] = None, hint: Optional[str] = None,
          **extra) -> int:
    """エラーを出して終了コードを返す。JSON のときは stdout に 1 行、端末では顔文字つきのカード（stderr）。"""
    if as_json:
        error = {"code": kind, "message": message, **extra}
        if suggestions:
            error["suggestions"] = suggestions
        if hint:
            error["hint"] = hint
        print(json.dumps({"ok": False, "error": error}, ensure_ascii=False), flush=True)
    else:
        console_ui.error_card(message, suggestions, hint)
    return code


def _run_cli(args: argparse.Namespace, as_json: bool) -> int:
    # 話者の一覧・検索先・指定の確認はモデルを読み込まずにできる（速い）
    embed_dirs = resolve_embed_dirs(args.embed_dir)
    cassette = SpeakerCassette(embed_dirs)
    speakers = cassette.speakers
    search_dirs = [str(d) for d in cassette.dirs]
    if args.list_search_dirs:
        if as_json:
            print(json.dumps({"search_dirs": search_dirs}, ensure_ascii=False), flush=True)
        else:
            console_ui.speaker_table(search_dirs, [], None)
        return EXIT_OK
    if args.list_speakers or (not args.speaker and not args.text and not args.text_file):
        default = _pick_default_speaker(cassette)
        if as_json:
            print(json.dumps({"speakers": speakers, "default": default, "search_dirs": search_dirs},
                             ensure_ascii=False), flush=True)
        else:
            console_ui.speaker_table(search_dirs, speakers, default)
        return EXIT_OK
    if not args.speaker and not args.voice_caption:
        return _fail(as_json, EXIT_USAGE, "missing_speaker", "--speaker を指定してください",
                     hint="話者の一覧: tts_cli --list-speakers")
    if not args.text and not args.text_file:
        return _fail(as_json, EXIT_USAGE, "missing_text", "--text か --text-file を指定してください")
    if args.speaker and not cassette.has(args.speaker):
        import difflib
        near = difflib.get_close_matches(args.speaker, speakers, n=3, cutoff=0.5)
        return _fail(as_json, EXIT_SPEAKER, "speaker_not_found",
                     f"話者「{args.speaker}」が見つかりません", suggestions=near,
                     hint="話者の一覧: tts_cli --list-speakers")
    if args.text_file:
        try:
            texts = [t for t in args.text_file.read_text(encoding="utf-8-sig").splitlines()
                     if t.strip()]
        except OSError as exc:
            return _fail(as_json, EXIT_USAGE, "text_file_unreadable",
                         f"--text-file を読めません: {exc}")
        if not texts:
            return _fail(as_json, EXIT_USAGE, "text_file_empty", "--text-file にセリフがありません")
    else:
        texts = [args.text]

    try:
        with console_ui.working("モデルを読み込み中..."):
            tts = _build_tts(args)
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        return _fail(as_json, EXIT_ENVIRONMENT, "environment", f"モデルを読み込めません: {exc}",
                     hint="setup.bat を実行したか、--backend の指定を確認してください")
    try:
        speaker_label = args.speaker or "voice"
        console_ui.run_header(tts.backend.name, speaker_label, args.num_steps, args.seed, len(texts))
        total_audio = total_wall = 0.0
        for index, text in enumerate(texts):
            if args.out is not None:
                out_wav = args.out
            elif len(texts) > 1:
                out_wav = args.out_dir / f"{speaker_label}_{args.seed}_{index:03}.wav"
            else:
                out_wav = args.out_dir / f"{speaker_label}_{args.seed}.wav"
            try:
                with console_ui.working(f"生成中 ({index + 1}/{len(texts)})"):
                    result = tts.synthesize(
                        text=text, speaker=args.speaker or "", out_wav=out_wav,
                        seed=args.seed, num_steps=args.num_steps, seconds=args.seconds,
                        voice_caption=args.voice_caption, style_caption=args.style_caption,
                    )
            except Exception as exc:  # noqa: BLE001 - 失敗は終了コードと JSON で伝える
                return _fail(as_json, EXIT_FAILED, "synthesis_failed",
                             f"{index + 1} 件目の生成に失敗しました: {exc}", index=index + 1)
            audio = float(result.get("audio_s") or 0.0)
            wall = float(result.get("wall_s") or 0.0)
            total_audio += audio
            total_wall += wall
            if as_json:
                # latent（次のセリフの prefix 用の Tensor）は含めない
                print(json.dumps({
                    "ok": True, "index": index + 1, "total": len(texts), "text": text,
                    "speaker": args.speaker, "wav": str(out_wav), "audio_s": round(audio, 3),
                    "wall_s": round(wall, 3), "rtf": round(wall / audio, 3) if audio else None,
                    "backend": result.get("backend"), "seed": args.seed, "steps": args.num_steps,
                }, ensure_ascii=False), flush=True)
            else:
                console_ui.line_done(index + 1, len(texts), text, audio, wall)
            if args.play:
                console_ui.play_wav(out_wav, wait=True)
        if not as_json:
            console_ui.run_summary(len(texts), total_audio, total_wall,
                                   Path(args.out).parent if args.out is not None else args.out_dir)
        return EXIT_OK
    finally:
        tts.close()


def _run_serve(args: argparse.Namespace, tts: IrodoriTTS) -> int:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        slots = threading.BoundedSemaphore(1)
        timeout = 15
        def log_message(self, fmt, *a):
            sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % a))

        def do_GET(self):
            if self.path == "/speakers":
                payload = json.dumps({
                    "speakers": tts.speakers(),
                    "default": tts.default_speaker,
                    "backend": tts.backend.name,
                    "search_dirs": tts.search_dirs(),
                }, ensure_ascii=False).encode("utf-8")
                self._send(200, payload)
                return
            if self.path == "/refresh":
                tts.refresh_cassette()
                payload = json.dumps({"speakers": tts.speakers()},
                                     ensure_ascii=False).encode("utf-8")
                self._send(200, payload)
                return
            self._send(404, json.dumps({"error": "not found"}, ensure_ascii=False).encode("utf-8"))

        def do_POST(self):
            length_header = self.headers.get("Content-Length")
            if not length_header:
                self._send(411, json.dumps({"error": "Content-Length required"},
                                           ensure_ascii=False).encode("utf-8"))
                return
            try:
                length = int(length_header)
            except ValueError:
                self._send(400, json.dumps({"error": "invalid Content-Length"},
                                           ensure_ascii=False).encode("utf-8"))
                return
            if length < 0 or length > MAX_HTTP_BODY:
                self._send(413, json.dumps({"error": "request body is too large"},
                                           ensure_ascii=False).encode("utf-8"))
                return
            try:
                body = self.rfile.read(length).decode("utf-8")
            except UnicodeDecodeError as e:
                self._send(400, json.dumps({"error": f"body is not valid utf-8: {e}"},
                                           ensure_ascii=False).encode("utf-8"))
                return
            try:
                req = json.loads(body)
            except json.JSONDecodeError as e:
                self._send(400, json.dumps({"error": f"invalid json: {e}"},
                                           ensure_ascii=False).encode("utf-8"))
                return
            try:
                if not self.slots.acquire(timeout=0.1):
                    self._send(429, json.dumps({"error": "synthesis queue is full"},
                                               ensure_ascii=False).encode("utf-8"))
                    return
                try:
                    result = tts.synthesize(
                    text=req["text"],
                    speaker=req.get("speaker"),
                    out_wav=Path(req["out_wav"]) if req.get("out_wav") else None,
                    seed=req.get("seed", 1001),
                    num_steps=req.get("num_steps", 8),
                    seconds=req.get("seconds"),
                    )
                finally:
                    self.slots.release()
            except (KeyError, ValueError, FileNotFoundError) as e:
                self._send(400, json.dumps({"error": str(e)},
                                           ensure_ascii=False).encode("utf-8"))
                return
            payload = json.dumps({k: v for k, v in result.items() if k != "latent"}, ensure_ascii=False).encode("utf-8")
            self._send(200, payload)

        def _send(self, code: int, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    console_ui.banner("Irodori TTS server",
                      [("url", f"http://127.0.0.1:{args.port}"), ("backend", tts.backend.name)],
                      f"serving on http://127.0.0.1:{args.port}  backend={tts.backend.name}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_argparser().parse_args(argv)
    # --json のとき、または端末に直接出していないときは、結果を 1 行 1 件の JSON で出す
    if args.json:
        console_ui.force_plain()
    as_json = args.json or not console_ui.fancy()
    if args.mode == "serve":
        tts = _build_tts(args)
        try:
            return _run_serve(args, tts)
        finally:
            tts.close()
    return _run_cli(args, as_json)


if __name__ == "__main__":
    sys.exit(main())
