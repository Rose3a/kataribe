"""Single VOICEVOX fork endpoint with lazy, exclusive Irodori backends."""
import argparse
import base64
import copy
import gc
import hashlib
import io
import json
import math
import os
import re
import secrets
import shutil
import struct
import sys
import tempfile
import threading
import time
import unicodedata
import uuid
from collections import deque
from pathlib import Path
from http.server import ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import console_ui
import debug_metrics
from voicevox_engine import (ALLOWED_ORIGINS, Handler, VoicevoxAdapter, ROOT, ENGINE_UUID_NAMESPACE,
                              TINY_PNG, SESSION_TOKEN, MAX_BODY_BYTES, MAX_TEXT_CHARS,
                              MAX_TEXT_CHARS_V5, DEFAULT_SPEAKER_NAME, ENGINE_VERSION, _speaker_resource_index,
                              _speaker_uuid_index)
from speaker_catalog import (
    _fallback_icon,
    credit_for,
    policy_for,
    display_name_for,
    blink_thumbnail_for,
    mouth_open_thumbnail_for,
    mouth_parts_for,
    portrait_for,
    speaker_catalog,
    thumbnail_for,
)
from asr_timeline import (AsrTimeline, decode_wav, ensure_asr_model, asr_package_error,
                          MODEL_DIR as ASR_MODEL_DIR, DEFAULT_IDLE_MINUTES as ASR_DEFAULT_IDLE_MINUTES)
from tts_cli import SpeakerCassette, mix_line_speakers, resolve_embed_dirs, save_speaker_file
from speaker_mix import compose_speaker_mix
from presets import PresetStore
from synthesis_queue import SynthesisQueue
import tachie_store
import voice_design
from speaker_train_job import SpeakerTrainJob
import warmup as warmup_mod
from process_job import open_folder, tie_children_to_this_process
from model_storage import ModelStorage
from token_split import (DEFAULT_TOKEN_SPLIT_THRESHOLD, TOKEN_SPLIT_THRESHOLDS,
                         token_split_applies, v5_list_applies, v5_splits)

# 初回のASRモデル取得でリクエストを待たせる上限（秒）。待ち切れなくても
# ダウンロードは続くので、次の要求で揃っていれば使える。
ASR_DOWNLOAD_WAIT_SECONDS = float(os.environ.get("IRODORI_ASR_WAIT_SECONDS", "45"))

REPO_ROOT = ROOT.parent
MODEL_DIR = Path(os.environ.get("IRODORI_MODEL_DIR", str(REPO_ROOT / "models")))
SPEAKER_DIR = Path(os.environ.get("IRODORI_EMBED_DIR", str(REPO_ROOT / "speakers")))
# セリフ設定で組み合わせた話者の保存先（SPEAKER_DIR の下）
LINE_MIX_FOLDER = "組み合わせた話者"
WINDOWS_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL",
                          *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}

# Hugging Face のリポジトリID。model.safetensors を含むリポジトリを指定する。
HF_MODEL_PATTERN = re.compile(
    r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*")
# 既定ステップ数: RF は 8、MeanFlow（蒸留モデル）は 4。
DEFAULT_STEPS_RF = 8
DEFAULT_STEPS_MEANFLOW = 4
# モデル追加ダウンロードも既存のランタイムと同じキャッシュへ置く。
os.environ.setdefault("IRODORI_HF_HOME", str(REPO_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HOME", os.environ["IRODORI_HF_HOME"])

def _wav_seconds(data):
    """WAVバイト列から音声長（秒）を求める。読めなければ None。"""
    try:
        if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            return None
        offset = 12
        byte_rate = None
        while offset + 8 <= len(data):
            chunk_id = data[offset:offset + 4]
            size = int.from_bytes(data[offset + 4:offset + 8], "little")
            body = data[offset + 8:offset + 8 + size]
            if chunk_id == b"fmt " and len(body) >= 16:
                channels = int.from_bytes(body[2:4], "little")
                sample_rate = int.from_bytes(body[4:8], "little")
                bits = int.from_bytes(body[14:16], "little")
                if channels and sample_rate and bits:
                    byte_rate = sample_rate * channels * (bits // 8)
            elif chunk_id == b"data" and byte_rate:
                return size / byte_rate
            offset += 8 + size + (size & 1)
        return None
    except Exception:
        return None


from codec_decoder import (
    CODEC_DECODER_CHOICES,
    DEFAULT_CODEC_DECODER,
    normalize_codec_decoder,
)
# エディタが生成済みの音声をメモリに持っておく量（MB）。0 なら持たない。
DEFAULT_AUDIO_CACHE_MB = 25


CODEC_BACKEND_CHOICES = ("auto", "pytorch", "trt")


# 変えてもモデルを読み込み直さない設定。生成中でもすぐ保存できる
LIGHT_SETTINGS = frozenset({"audio_cache_mb", "auto_warmup", "asr_threads", "asr_idle_minutes", "allow_origins"})


class EditorAdapter:
    # 既定モデル: DeNA PDD 2-step 蒸留版 v5 Small + 蒸留 48kHz 768ch ボコーダ
    DEFAULT_SETTINGS = dict(backend="cpu", model="dena-ai/Irodori-TTS-v5-Small-PDD-2step",
                            codec_decoder=DEFAULT_CODEC_DECODER, codec_backend="auto", seed=4763674,
                            sway_coeff=-1.0, token_split_threshold=DEFAULT_TOKEN_SPLIT_THRESHOLD,
                            token_split_bunsetsu=False,
                            stream_playback=False, blockwise=False, blockwise_lookahead=False,
                            default_steps=DEFAULT_STEPS_RF,
                            audio_cache_mb=DEFAULT_AUDIO_CACHE_MB, low_vram=False, acting_tags=True,
                            keep_vram=False, auto_warmup=True, asr_threads=0, asr_idle_minutes=ASR_DEFAULT_IDLE_MINUTES)

    @property
    def delegate(self):
        return getattr(self, "_delegate", None)

    @delegate.setter
    def delegate(self, value):
        # 読み込んだモデルの番号。モデルを入れ替えるたびに増え、エディタはこれが変わったら
        # 読み込み直後として自動ウォーミングアップを始める（入れ替えの合間に「読み込み前」が
        # 見えないことがあるため）。ウォーミングアップの済んだ範囲もこの番号で分ける。
        if value is not None and value is not getattr(self, "_delegate", None):
            self.load_serial = getattr(self, "load_serial", 0) + 1
        self._delegate = value

    def __init__(self):
        self.backend_name = "editor"
        self.operation_lock = threading.RLock()
        # 話者一覧の作り直し用。モデルの読み込み（operation_lock を数十秒握る）を
        # 待たずに一覧を返せるよう、別のロックにしている。
        self.speaker_lock = threading.Lock()
        self.state_lock = threading.RLock()
        self.progress_lock = threading.Lock()
        self.synthesis_queue = SynthesisQueue()
        # 声づくり: 試聴したテイクと、保存した声の一覧（speakers/声づくり/）
        self.voice_takes = voice_design.TakeStore()
        self.voices = voice_design.VoiceLibrary(SPEAKER_DIR)
        # 話者学習（speakers/学習した話者/）。終わったら話者一覧を作り直す
        self.speaker_train = SpeakerTrainJob(on_finished=self._speaker_train_finished)
        # CUDA Graph のウォーミングアップ（warmup.py）。合成が来たら段の合間で止める
        self.warmup = warmup_mod.WarmupJob()
        self._warmup_quiet = False
        self.progress = dict(active=False, percent=0, stage="idle")
        self._progress_percent = 0
        self._prewarm_lock = threading.Lock()
        self._prewarm_scheduled = False
        self.logs = deque(maxlen=80)
        self._phase_marks = []
        self._runtime_phase_ms = []
        self._timing_history = deque(maxlen=12)
        self._timing_seq = 0
        # 口パクのタイムラインを ASR で作るための生成音声キャッシュ（直近数件）
        self._wav_cache = deque(maxlen=6)
        self.timeline_reader = AsrTimeline()
        self.delegate = None
        # 読み込み中のモデルと TensorRT plan。ストレージ一覧で「使用中」を示す。
        self._active_checkpoint = None
        self._active_plan = None
        self.storage = ModelStorage(MODEL_DIR, Path(os.environ["IRODORI_HF_HOME"]), ASR_MODEL_DIR)
        # モデルごとの flow_parameterization / 既定ステップ数の判定結果。
        self._model_info_cache = {}
        self.config_path = ROOT / "editor-settings.json"
        self.presets = PresetStore(ROOT / "presets.json")
        self.settings = dict(self.DEFAULT_SETTINGS)
        try:
            saved = json.loads(self.config_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                saved.pop("caption", None)
                saved.pop("cfg", None)
                # 旧バージョンの共通設定。現在はセリフごとのクエリから受け取る。
                saved.pop("steps", None)
                saved.pop("t_schedule_mode", None)
                saved.pop("seconds", None)
                # 読み方は開発版では共通設定だったが、今はセリフごとの設定。
                saved.pop("english_reading", None)
                saved.pop("kana_style", None)
                # 語彙分割辞書の対象（small / all / none）は、出現度の境目に置き換えた。
                # 「使わない」にしていたなら、境目も「使わない」にする。
                if saved.pop("token_split_scope", None) == "none":
                    saved.setdefault("token_split_threshold", "none")
                # セットアップ（tools/prepare.py）は固定リビジョンの既定モデルを
                # models/model.safetensors に置く。それがあるなら使い続ける。
                # HF の repo_id に置き換えると、同じ約3GBを最新リビジョンで取り直す。
                if (saved.get("model") == "model.safetensors"
                        and not (MODEL_DIR / "model.safetensors").is_file()):
                    saved["model"] = self.DEFAULT_SETTINGS["model"]
            saved = self._usable_engine({**self.DEFAULT_SETTINGS, **saved})
            self.validate(saved)
            self.settings = saved
        except (OSError, ValueError, TypeError, KeyError):
            pass
        self.resource_index = {}
        self.resource_digests = {}
        self._apply_asr_settings(self.settings)
        self.refresh()

    @staticmethod
    def _fallback_backend(available):
        """選んだエンジンが使えなくなったときに代わりに使うもの。"""
        return "cuda" if available.get("cuda", False) else "cpu"

    def _usable_engine(self, value):
        """保存した設定のうち、いまの環境で使えなくなったエンジンの指定だけを置き換えて返す。

        triton-windows や TensorRT を消したあとなどに validate が失敗すると、モデルや話し方まで
        全部初期値に戻ってしまう。置き換えるのは読み込んだ値だけで、設定ファイルは書き換えない
        （入れ直して起動すれば元のエンジンに戻る。次に「設定を適用」したときに保存される）。
        """
        available = self.available_backends()
        value = dict(value)
        backend = value["backend"]
        if backend in available and not available[backend]:
            value["backend"] = self._fallback_backend(available)
            console_ui.notice("editor", f"{backend} が使えないため {value['backend']} で動かします（ほかの設定はそのまま）")
        if value.get("codec_backend") == "trt" and (
                not available.get("trt", False) or value["backend"] not in ("trt", "triton", "cuda")):
            value["codec_backend"] = "auto"
            console_ui.notice("editor", "TensorRT が使えないため、ボコーダの実行方式を auto にします")
        return value

    @property
    def allow_origins(self):
        """VOICEVOX 互換の入口を使わせる Origin（この PC のページのほかに足したもの）。"""
        return self.settings.get("allow_origins") or ()

    def available_backends(self):
        result = {"cpu": True, "cuda": False, "triton": False, "trt": False, "radeon": False}
        cuda_ver = None
        try:
            import torch
            result["cuda"] = bool(torch.cuda.is_available())
            cuda_ver = getattr(torch.version, "cuda", None)
        except ImportError:
            pass
        key = (result["cuda"], cuda_ver)
        cached = getattr(self, "_cached_gpu_caps", None)
        if cached is not None and cached[0] == key:
            result["triton"], result["trt"] = cached[1], cached[2]
        else:
            import importlib.util
            triton_ok = (
                result["cuda"]
                and importlib.util.find_spec("triton") is not None
                and bool(cuda_ver)  # ROCm 版でも is_available は True。カーネルは NVIDIA 専用
                and torch.cuda.get_device_capability()[0] >= 8
            )
            trt_ok = (
                result["cuda"]
                and importlib.util.find_spec("tensorrt") is not None
                and torch.cuda.is_bf16_supported()
                and (ROOT / 'bf16-fallback/fallback_bf16.py').is_file()
            )
            self._cached_gpu_caps = (key, triton_ok, trt_ok)
            result["triton"], result["trt"] = triton_ok, trt_ok
        result["radeon"] = (REPO_ROOT / "work" / "amd-dml-venv").is_dir() and (REPO_ROOT / "work" / "codec_decoder.onnx").is_file()
        return result

    def models(self):
        MODEL_DIR.mkdir(exist_ok=True)
        return sorted(str(p.relative_to(MODEL_DIR)) for p in MODEL_DIR.rglob("*.safetensors")
                      if not p.name.endswith(".speaker.safetensors"))

    @staticmethod
    def _plan_path():
        return REPO_ROOT / "irodori-tts" / "bf16-fallback" / "fallback_bf16.plan"

    @staticmethod
    def _is_hf_model_source(source):
        """Hugging Face の repo_id（任意でサブフォルダ）だけを受け付ける。"""
        source = str(source).strip()
        # "../.." のような相対パスの要素は repo_id にもサブフォルダにもならない。
        return (bool(HF_MODEL_PATTERN.fullmatch(source))
                and all(part not in (".", "..") for part in source.split("/")))

    def _resolve_local_model(self, source):
        """models フォルダ内のローカル .safetensors を返す。無ければ None。"""
        model = str(source).strip()
        if not model:
            return None
        try:
            candidate = Path(model).expanduser().resolve() if Path(model).is_absolute() else (MODEL_DIR.resolve() / model).resolve()
        except OSError:
            return None
        if (candidate.is_dir() and candidate != MODEL_DIR.resolve()
                and (candidate / "model.safetensors").is_file()):
            candidate = candidate / "model.safetensors"  # フォルダを指定したら中の model.safetensors
        if not candidate.is_file() or candidate.suffix != ".safetensors":
            return None
        if not Path(model).is_absolute() and MODEL_DIR.resolve() not in candidate.parents:
            return None
        return candidate

    def _validate_model_source(self, source):
        """ローカルの .safetensors か Hugging Face の repo_id であることを確かめる。"""
        model = str(source).strip()
        if not model:
            raise ValueError("モデルを指定してください")
        if self._resolve_local_model(model) is not None or self._is_hf_model_source(model):
            return model
        raise ValueError(
            "モデルは .safetensors のパスか Hugging Face の repo_id を指定してください")

    def _resolve_model(self, source):
        """読み込みに使うローカルパスを返す。HF はキャッシュ済みのときだけ解決できる。"""
        model = str(source).strip()
        local = self._resolve_local_model(model)
        if local is not None:
            return local
        if self._is_hf_model_source(model):
            cached = self._hf_checkpoint_from_cache(model)
            if cached is not None:
                return cached
            raise ValueError(
                "Hugging Face モデルはまだダウンロードされていません。設定を適用すると取得します")
        raise ValueError(
            "モデルは .safetensors のパスか Hugging Face の repo_id を指定してください")

    @staticmethod
    def _split_hf_source(source):
        parts = str(source).strip().strip("/").split("/")
        return "/".join(parts[:2]), ("/".join(parts[2:]) or None)

    @staticmethod
    def _hf_checkpoint_from_cache(source):
        """ダウンロード済みの HF 重みをキャッシュから探す（取得はしない）。"""
        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError:
            return None
        repo_id, subfolder = EditorAdapter._split_hf_source(source)
        filename = "model.safetensors" if subfolder is None else f"{subfolder}/model.safetensors"
        try:
            cached = try_to_load_from_cache(repo_id, filename)
        except Exception:
            return None
        if isinstance(cached, str) and Path(cached).is_file():
            return Path(cached)
        return None

    def _download_hf_model(self, source):
        """Hugging Face の重み（と v5 の同梱 tokenizer/*）をキャッシュへ取得してローカルパスを返す。"""
        self._set_progress("downloading model from Hugging Face", 15)
        self._runtime_log(f"downloading hugging face model: {source}")
        from tts_cli import _import_runtime
        _import_runtime("v5")
        try:
            from irodori_tts_v5.checkpoint import download_hf_checkpoint
            path = Path(download_hf_checkpoint(source))
        except ValueError:
            _import_runtime("v4")
            from irodori_tts.inference_runtime import download_hf_checkpoint
            path = Path(download_hf_checkpoint(source))
        self._runtime_log(f"downloaded hugging face model: {path}")
        return path

    @staticmethod
    def _config_from_metadata(metadata):
        config = json.loads(metadata.get("config_json") or "{}")
        quantization = metadata.get("irodori_quantization_json")
        if quantization:
            # 量子化の種類（int8_weight_only など）。TensorRT で使えるのは INT4 と、活性スケール付きの W8A8 だけ。
            payload = json.loads(quantization)
            config["_quantization"] = payload.get("quantization_type") or "unknown"
            config["_trt_activation_scales"] = bool(payload.get("trt_activation_amax"))
        return config

    @staticmethod
    def _config_from_header(header):
        config = EditorAdapter._config_from_metadata(header.get("__metadata__") or {})
        latent_dim = int(config.get("latent_dim") or 32)
        out_proj = header.get("out_proj.weight")
        if isinstance(out_proj, dict) and out_proj.get("shape") and latent_dim > 0:
            out_features = int(out_proj["shape"][0])
            if out_features > latent_dim and out_features % latent_dim == 0:
                config["_pdd_steps"] = out_features // latent_dim
        return config

    @staticmethod
    def _read_safetensors_config(path):
        """safetensors ヘッダの config_json だけを読む（重みは読まない）。"""
        with open(path, "rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                return {}
            header_len = struct.unpack("<Q", raw)[0]
            if not 0 < header_len <= 64 * 1024 * 1024:
                return {}
            header = json.loads(handle.read(header_len).decode("utf-8", "replace"))
        return EditorAdapter._config_from_header(header)

    @staticmethod
    def _read_hf_config(source):
        """HF 上のヘッダだけを Range で読む（数GBの重みは取得しない）。"""
        from huggingface_hub import hf_hub_url
        from urllib.request import Request, urlopen

        repo_id, subfolder = EditorAdapter._split_hf_source(source)
        filename = "model.safetensors" if subfolder is None else f"{subfolder}/model.safetensors"
        url = hf_hub_url(repo_id=repo_id, filename=filename)

        def fetch(start, end=None):
            header = {"Range": f"bytes={start}-{end}" if end is not None else f"bytes={start}-"}
            with urlopen(Request(url, headers=header), timeout=5) as response:
                return response.read()

        header_len = struct.unpack("<Q", fetch(0, 7))[0]
        if not 0 < header_len <= 64 * 1024 * 1024:
            return {}
        header = json.loads(fetch(8, 8 + header_len - 1).decode("utf-8", "replace"))
        return EditorAdapter._config_from_header(header)

    def model_info(self, source=None, refresh=False):
        """選択中モデルの種類と既定ステップ数（MeanFlow は4ステップ）。"""
        with self.state_lock:
            model = str(self.settings.get("model") if source is None else source).strip()
            cached = self._model_info_cache.get(model)
        now = time.time()
        if cached is not None and not refresh:
            info, stamped = cached
            # 判定できなかった結果は短時間だけ使い回し、次回のポーリングで取り直す。
            if info.get("metadataAvailable") or now - stamped < 60:
                return info
        import v5_w8a8
        config = {}
        resolved = None
        try:
            local = self._resolve_local_model(model)
            if local is None and self._is_hf_model_source(model):
                local = self._hf_checkpoint_from_cache(model)
                if local is None:
                    config = self._read_hf_config(model)
            if local is not None:
                resolved = str(local)
                config = self._read_safetensors_config(local)
                if config.get("_quantization") and not config.get("_trt_activation_scales"):
                    config["_trt_activation_scales"] = v5_w8a8.uses_bundled_scales(local)
            elif config and model == v5_w8a8.OFFICIAL_SOURCE:
                config["_trt_activation_scales"] = True  # 目盛りはアプリに同梱（v5_w8a8.py。取得後に重みの指紋で確かめる）
            elif not config and not self._is_hf_model_source(model):
                raise ValueError("unrecognized model source")
        except Exception as exc:
            self._runtime_log(f"model metadata unavailable: {exc}")
            config = {}
        known_pdd = {
            "dena-ai/Irodori-TTS-v5-Small-PDD-2step": 2,
            "dena-ai/Irodori-TTS-v5-Small-PDD-4step": 4,
        }
        repo_key = self._split_hf_source(model)[0] if self._is_hf_model_source(model) else model
        pdd_steps = config.get("_pdd_steps") or known_pdd.get(repo_key)
        flow = str(config.get("flow_parameterization") or "rf_velocity").strip().lower()
        if pdd_steps:
            flow = f"pdd_{int(pdd_steps)}step"
        is_v5 = ("prefix_dim" in config) or (repo_key in known_pdd)
        use_latent_prefix = bool(config.get("use_latent_prefix"))
        model_default_steps = (
            int(pdd_steps) if pdd_steps
            else (DEFAULT_STEPS_MEANFLOW if flow == "meanflow" else DEFAULT_STEPS_RF)
        )
        info = dict(
            source=model,
            kind="hf" if self._is_hf_model_source(model) else "local",
            resolved=resolved,
            downloaded=bool(resolved),
            generation="v5" if is_v5 else "v4",
            v5=is_v5,
            separateCaptions=is_v5,
            inlineTags=is_v5,
            continuation=is_v5,
            flowParameterization=flow,
            meanflow=flow == "meanflow",
            pdd=bool(pdd_steps),
            pddSteps=int(pdd_steps) if pdd_steps else None,
            defaultSteps=model_default_steps,
            metadataAvailable=bool(config),
            speakerDim=int(config["speaker_dim"]) if config.get("speaker_dim") else None,
            quantization=config.get("_quantization"),
            trtActivationScales=bool(config.get("_trt_activation_scales")),
            textTokenizerRepo=config.get("text_tokenizer_repo"),
            # 前のセリフから続けて生成（blockwise / v5 continuation）できるモデルか
            blockwise=bool(use_latent_prefix or is_v5),
            blockwiseLookahead=use_latent_prefix,
            maxTextChars=MAX_TEXT_CHARS_V5 if is_v5 else MAX_TEXT_CHARS,
        )
        known = {
            "dena-ai/Irodori-TTS-v5-Small-PDD-2step": ("MIT", "https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step"),
            "dena-ai/Irodori-TTS-v5-Small-PDD-4step": ("MIT", "https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step"),
            "Aratako/Irodori-TTS-v5-Small": ("MIT", "https://huggingface.co/Aratako/Irodori-TTS-v5-Small"),
            "Aratako/Irodori-TTS-v5-Small-Quantized": ("MIT", "https://huggingface.co/Aratako/Irodori-TTS-v5-Small-Quantized"),
            "Aratako/Irodori-TTS-v5-Small-MF": ("MIT", "https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF"),
            "Aratako/Irodori-TTS-v4.1-Small": ("MIT", "https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small"),
            "Aratako/Irodori-TTS-v4.1-Small-MF": ("MIT", "https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF"),
            # 重み・コードは MIT。埋め込みの読み辞書は JMdict 由来で CC BY-SA 4.0（© EDRDG）。
            "j-llm/Irodori-TTS-v4.1-Small-Yomi-Tech-tuned": ("MIT（重み・コード）/ CC BY-SA 4.0（読み辞書: JMdict © EDRDG）", "https://huggingface.co/j-llm/Irodori-TTS-v4.1-Small-Yomi-Tech-tuned"),
            "phasefield-audio/Irodori-TTS-v4.1-Anime": ("MIT", "https://huggingface.co/phasefield-audio/Irodori-TTS-v4.1-Anime"),
            "rose3/Irodori-TTS-v4.1-Small-Blockwise": ("MIT", "https://huggingface.co/rose3/Irodori-TTS-v4.1-Small-Blockwise"),
            "Aratako/Irodori-TTS-500M-v3": ("MIT", "https://huggingface.co/Aratako/Irodori-TTS-500M-v3"),
            # テキストエンコーダが T5Gemma 2 由来のため Gemma の規約が掛かる。
            "Aratako/Irodori-TTS-v4-Large": ("Gemma Terms of Use", "https://huggingface.co/Aratako/Irodori-TTS-v4-Large/blob/main/GEMMA_TERMS_OF_USE.md"),
            "Aratako/Irodori-TTS-v4-Large-Quantized": ("Gemma Terms of Use", "https://huggingface.co/Aratako/Irodori-TTS-v4-Large-Quantized/blob/main/GEMMA_TERMS_OF_USE.md"),
        }
        # サブフォルダ付き（repo/int8-weight-only など）はリポジトリ単位で引く。
        repo_id = self._split_hf_source(model)[0] if self._is_hf_model_source(model) else model
        license_name, license_url = known.get(repo_id, (None, f"https://huggingface.co/{model}" if self._is_hf_model_source(model) else None))
        info["license"] = license_name
        info["licenseUrl"] = license_url
        with self.state_lock:
            self._model_info_cache[model] = (info, now)
        return info

    def _default_steps(self):
        """全行共通の既定ステップ数（設定。既定は MeanFlow も含めて8）。"""
        with self.state_lock:
            value = self.settings.get("default_steps", DEFAULT_STEPS_RF)
        return value if isinstance(value, int) and not isinstance(value, bool) else DEFAULT_STEPS_RF

    def _resolve_codec_backend(self, settings=None):
        """ボコーダの実行方式（auto / pytorch / trt）を実効の 'pytorch' / 'trt' に解決する。

        auto は選んだエンジンにそろえ、TensorRT のときだけ 'trt' にする。win-triton は 'pytorch' の中で、
        通常 48kHz と 24kHz なら Triton のデコーダを使う（codec_fp16.install・triton_fast_decoder）。
        """
        current = settings if settings is not None else self.settings
        choice = str(current.get("codec_backend", "auto") or "auto").strip().lower()
        backend = current.get("backend", "cpu")
        if choice == "pytorch":
            return "pytorch"
        trt_avail = bool(self.available_backends().get("trt", False))
        if choice == "trt":
            return "trt" if (trt_avail and backend in ("trt", "triton", "cuda")) else "pytorch"
        if os.environ.get("IRODORI_TRT_CODEC") == "0" or not trt_avail:
            return "pytorch"
        return "trt" if backend == "trt" else "pytorch"

    def validate(self, value):
        if value["backend"] not in ("cpu", "cuda", "triton", "trt", "radeon"):
            raise ValueError("未対応のエンジンです")
        if not self.available_backends().get(value["backend"], False):
            raise ValueError(f"{value['backend']} はこのPCでは利用できません")
        codec_backend = str(value.get("codec_backend", "auto") or "auto").strip().lower()
        if codec_backend not in CODEC_BACKEND_CHOICES:
            raise ValueError("codec_backend は auto / pytorch / trt のいずれかを指定してください")
        if codec_backend == "trt":
            if value["backend"] not in ("trt", "triton", "cuda"):
                raise ValueError("ボコーダの TensorRT 実行は NVIDIA（TensorRT / win-triton / CUDA）でのみ利用できます")
            if not self.available_backends().get("trt", False):
                raise ValueError("TensorRT が未導入のため、ボコーダの TensorRT 実行は利用できません。auto または pytorch を選んでください")
        model = str(value.get("model", "")).strip()
        self._validate_model_source(model)
        if value["backend"] == "trt":
            try:
                info = self.model_info(model)
            except Exception:  # noqa: BLE001 - 判定できなければ変換時のエラーに任せる
                info = {}
            quantization = info.get("quantization")
            # INT4（torchao int4-weight-only）は INT4 の DequantizeLinear に組み直して plan にする
            # （trt_int4.py / trt_v5.py）。W8A8 は活性スケールがメタデータにあるものだけ Q/DQ にできる（trt_int8.py）。
            # それ以外の INT8・FP8 は変換先が無いので CUDA で使う。
            trt_ready = quantization == "int4_weight_only" or (
                quantization == "int8_dynamic_activation_int8_weight" and info.get("trtActivationScales"))
            if quantization and not trt_ready:
                raise ValueError(
                    "TensorRT で使える量子化モデルは INT4（int4-weight-only）と、TensorRT 用の活性スケール付きの"
                    " W8A8 だけです。それ以外は NVIDIA / CUDA を選んでください")
        if value["backend"] == "radeon":
            try:
                info = self.model_info(model)
            except Exception:  # noqa: BLE001 - 判定できなければ読み込み時のエラーに任せる
                info = {}
            if info.get("generation") == "v5" or info.get("v5"):
                raise ValueError(
                    "Irodori-TTS v5 モデルは現在 Radeon (DirectML) エンジンに未対応です。"
                    "CPU を選んでください")
            # DirectML の作業プロセスは通常の重み（FP32 / bf16）だけを読める。量子化モデルは読み込みで落ちる。
            if info.get("quantization"):
                raise ValueError(
                    "Radeon（DirectML）では量子化モデル（INT4・W8A8 など）を使えません。"
                    "bf16 か FP32 のモデルを選ぶか、CPU を選んでください")
        normalize_codec_decoder(value.get("codec_decoder", DEFAULT_CODEC_DECODER))
        if value.get("token_split_threshold", DEFAULT_TOKEN_SPLIT_THRESHOLD) not in TOKEN_SPLIT_THRESHOLDS:
            raise ValueError("token_split_threshold は -10、-11、-12、-13、none のどれかを指定してください")
        if not isinstance(value.get("token_split_bunsetsu", False), bool):
            raise ValueError("token_split_bunsetsu は true か false を指定してください")
        steps = value.get("default_steps", DEFAULT_STEPS_RF)
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 80:
            raise ValueError("default_steps は1〜80の整数で指定してください")
        if not isinstance(value.get("stream_playback", False), bool):
            raise ValueError("stream_playback は true か false を指定してください")
        if not isinstance(value.get("blockwise", False), bool):
            raise ValueError("blockwise は true か false を指定してください")
        if not isinstance(value.get("blockwise_lookahead", False), bool):
            raise ValueError("blockwise_lookahead は true か false を指定してください")
        if not isinstance(value.get("low_vram", False), bool):
            raise ValueError("low_vram は true か false を指定してください")
        if not isinstance(value.get("keep_vram", False), bool):
            raise ValueError("keep_vram は true か false を指定してください")
        if not isinstance(value.get("acting_tags", True), bool):
            raise ValueError("acting_tags は true か false を指定してください")
        if not isinstance(value.get("auto_warmup", True), bool):
            raise ValueError("auto_warmup は true か false を指定してください")
        threads = value.get("asr_threads", 0)
        if isinstance(threads, bool) or not isinstance(threads, int) or not 0 <= threads <= 64:
            raise ValueError("asr_threads は0〜64の整数で指定してください（0 は自動）")
        idle = value.get("asr_idle_minutes", ASR_DEFAULT_IDLE_MINUTES)
        if isinstance(idle, bool) or not isinstance(idle, int) or not 0 <= idle <= 1440:
            raise ValueError("asr_idle_minutes は0〜1440の整数で指定してください（0 は手放さない）")
        origins = value.get("allow_origins", [])
        if not isinstance(origins, list) or len(origins) > 50 or not all(
                isinstance(origin, str) and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9+\-.]*://[^/\s*]+", origin)
                for origin in origins):
            raise ValueError("allow_origins は https://example.com の形の配列で指定してください")
        cache_mb = value.get("audio_cache_mb", DEFAULT_AUDIO_CACHE_MB)
        if isinstance(cache_mb, bool) or not isinstance(cache_mb, int) or not 0 <= cache_mb <= 1024:
            raise ValueError("audio_cache_mb は0〜1024の整数で指定してください")
        if isinstance(value["seed"], bool) or not isinstance(value["seed"], int) or not 0 <= value["seed"] < 2**31:
            raise ValueError("seedは0〜2147483647です")
        try:
            sway_coeff = float(value.get("sway_coeff", -1.0))
        except (TypeError, ValueError) as exc:
            raise ValueError("sway_coeff must be a finite number") from exc
        if not math.isfinite(sway_coeff):
            raise ValueError("sway_coeff must be a finite number")

    @staticmethod
    def _line_cfg(query, key, default):
        raw = query.get(key, default)
        try:
            value = float(default if raw is None else raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be a number") from exc
        if not math.isfinite(value) or not 0.0 <= value <= 20.0:
            raise ValueError(f"{key} must be between 0 and 20")
        return value

    @staticmethod
    def _line_cfg_range(query, default=0.75):
        """CFG をかける範囲（0〜1。v4 既定 0.75、v5 既定 1.0）。cfg_min_t への換算は voicevox_engine._cfg_min_t。"""
        raw = query.get("irodori_cfg_range", default)
        try:
            value = float(default if raw is None else raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("irodori_cfg_range must be a number") from exc
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("irodori_cfg_range must be between 0 and 1")
        return value

    def _line_steps(self, query):
        """セリフごとのステップ数。未指定なら全行共通の既定（設定の default_steps）。"""
        raw = query.get("irodori_steps", self._default_steps())
        if isinstance(raw, bool) or not isinstance(raw, int) or not 1 <= raw <= 80:
            raise ValueError("irodori_steps must be an integer between 1 and 80")
        return raw

    @staticmethod
    def _line_schedule(query):
        value = query.get("irodori_schedule", "sway")
        if value not in ("linear", "sway"):
            raise ValueError("irodori_schedule must be linear or sway")
        return value

    @staticmethod
    def _line_seconds(query):
        raw = query.get("irodori_seconds")
        if raw is None:
            return None
        if isinstance(raw, bool):
            raise ValueError("irodori_seconds must be a number or null")
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("irodori_seconds must be a number or null") from exc
        if not math.isfinite(value) or not 0.1 <= value <= 60:
            raise ValueError("irodori_seconds must be between 0.1 and 60")
        return value

    def _set_progress(self, stage, percent, active=True):
        with self.progress_lock:
            percent = min(100, int(percent))
            if percent != 0:
                percent = max(self.progress["percent"], percent)
            self._progress_percent = percent
            self.progress = dict(active=active, percent=percent, stage=str(stage))

    def _progress_event(self, message, percent=None):
        if getattr(self, "_warmup_quiet", False):
            return
        if percent is not None:
            self._runtime_log(message)
            self._set_progress(message, percent)
            return
        self._runtime_log(message)

    def _apply_asr_settings(self, settings):
        """口パク用 ASR のスレッド数・手放すまでの分・win-triton 使用可否を反映する（モデルの読み直しは次に使うとき）。"""
        reader = getattr(self, "timeline_reader", None)
        if not hasattr(reader, "configure"):
            return
        reader.log = self._runtime_log
        use_triton = (settings.get("backend", "cpu") in ("triton", "trt")
                      and not bool(settings.get("low_vram", False)))
        reader.configure(threads=int(settings.get("asr_threads", 0)),
                         idle_minutes=int(settings.get("asr_idle_minutes", ASR_DEFAULT_IDLE_MINUTES)),
                         use_triton=use_triton)

    def _apply_keep_vram(self, settings):
        """速度優先（合成のあと VRAM を返さない）を、読み込み済みのエンジンにそのまま反映する。"""
        tts = getattr(self.delegate, "tts", None)
        release = getattr(getattr(tts, "backend", None), "idle_release", None)
        if release is not None:
            import vram_trim
            release.set_delay(vram_trim.idle_delay(settings.get("low_vram", False), settings.get("keep_vram", False)))

    def _runtime_log(self, message):
        message = str(message).strip()
        if not message or getattr(self, "_warmup_quiet", False):
            return
        if not hasattr(self, "logs"):
            self.logs = deque(maxlen=80)
        if not hasattr(self, "_phase_marks"):
            self._phase_marks = []
        if not hasattr(self, "_runtime_phase_ms"):
            self._runtime_phase_ms = []
        phase_percent = {
            "start synthesize": 76,
            "prepare_lora": 77,
            "tokenize_text": 80,
            "tokenize": 80,
            "prepare_reference": 82,
            "prepare_continuation": 84,
            "predict_duration": 85,
            "encode_prefix": 87,
            "sample_rf": 90,
            "sample_meanflow": 90,
            "unpatchify_latent": 93,
            "decode_latent": 96,
            "silentcipher_watermark": 98,
            "done synthesize": 99,
        }
        stamped = time.perf_counter()
        matched = next((phase for phase in phase_percent if phase in message), None)
        if matched is None and "total_to_decode" in message:
            matched = "total_to_decode"
        rt_match = re.search(r"\[runtime\]\s+([a-z_]+)(?:\s*\([^)]*\))?:\s*([0-9.]+)\s*(ms|s)\b", message)
        with self.progress_lock:
            self.logs.append(message)
            current = self.progress["percent"]
            self._phase_marks.append((matched, stamped))
            if rt_match:
                stage_name = rt_match.group(1)
                stage_val = float(rt_match.group(2)) * (1000.0 if rt_match.group(3) == "s" else 1.0)
                if stage_name != "total_to_decode":
                    self._runtime_phase_ms.append((stage_name, stage_val))
        percent = next((value for phase, value in phase_percent.items() if phase in message), current)
        console_ui.stage(message)
        self._set_progress(message, percent)

    @staticmethod
    def _vram_snapshot():
        torch = sys.modules.get("torch")
        try:
            if torch is None or not torch.cuda.is_available():
                return None
            free, total = torch.cuda.mem_get_info()
            mb = 1024 * 1024
            return {
                "usedMb": int((total - free) // mb),
                "totalMb": int(total // mb),
                "reservedMb": int(torch.cuda.memory_reserved() // mb),
                "peakMb": int(torch.cuda.max_memory_allocated() // mb),
                "allocMb": int(torch.cuda.memory_allocated() // mb),
            }
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _group_phase_ms(raw_phases, total_ms):
        """フェーズ計測を 前処理 / 言語予測 / 生成 / デコード の4カテゴリに集約する。"""
        buckets = {
            "preprocess": {"key": "preprocess", "label": "前処理", "ms": 0.0, "details": []},
            "duration": {"key": "duration", "label": "言語予測", "ms": 0.0, "details": []},
            "generate": {"key": "generate", "label": "生成", "ms": 0.0, "details": []},
            "decode": {"key": "decode", "label": "デコード", "ms": 0.0, "details": []},
        }
        mapping = {
            "start synthesize": "preprocess",
            "start_synthesize": "preprocess",
            "prepare_lora": "preprocess",
            "tokenize_text": "preprocess",
            "tokenize": "preprocess",
            "prepare_reference": "preprocess",
            "prepare_continuation": "preprocess",
            "encode_prefix": "preprocess",
            "predict_duration": "duration",
            "sample_rf": "generate",
            "sample_meanflow": "generate",
            "sample_pdd": "generate",
            "unpatchify_latent": "generate",
            "decode_latent": "decode",
            "silentcipher_watermark": "decode",
            "done synthesize": "decode",
            "done_synthesize": "decode",
        }
        for name, ms in raw_phases:
            if name in ("total_to_decode",):
                continue
            key = mapping.get(name, "preprocess")
            buckets[key]["ms"] += float(ms)
            buckets[key]["details"].append({"name": name, "ms": round(float(ms), 1)})
        # ランタイム計測合計と壁時計合計の差（WAV書出・前後処理など）は前処理へ補正する
        summed = sum(b["ms"] for b in buckets.values())
        if total_ms > summed + 0.5:
            diff = total_ms - summed
            buckets["preprocess"]["ms"] += diff
            buckets["preprocess"]["details"].append({"name": "overhead", "ms": round(diff, 1)})
        result = []
        for key in ("preprocess", "duration", "generate", "decode"):
            entry = buckets[key]
            result.append({
                "key": entry["key"],
                "label": entry["label"],
                "ms": round(entry["ms"], 1),
                "details": entry["details"],
            })
        return result

    # CUDA Graph でリプレイする処理の表示名（cuda_graphs.install の戻り値のキー）
    CUDA_GRAPH_LABELS = {
        "text_encoder": "テキスト",
        "caption_encoder": "キャプション",
        "duration_predictor": "時間予測",
        "duration_tail": "時間予測（合計）",
        "context_kv": "文脈 K/V",
        "prefix_kv": "前の行 K/V",
        "prefix_encoder": "前の行の符号化",
        "velocity": "DiT",
    }

    def _cuda_graph_counters(self):
        """いま読み込まれている backend の CUDA Graph の回数（リプレイ・撮影・通常実行）。"""
        backend = getattr(getattr(getattr(self, "delegate", None), "tts", None), "backend", None)
        graphs = getattr(backend, "graphs", None)
        counters = {}
        for name, wrapper in (graphs or {}).items():
            if hasattr(wrapper, "replays"):
                counters[name] = (id(wrapper), wrapper.replays, wrapper.captures, wrapper.eager)
        return {"backend": backend, "has_graphs": graphs is not None, "counters": counters}

    def _cuda_graph_report(self, before):
        """この 1 行で CUDA Graph をどう使ったか（速度検証パネル用）。

        parts の replays は撮影済みのグラフを流した回数（撮影した回の 1 回は captures に数える）、
        eager は撮れない・CPU 入力などで普通に実行した回数。
        """
        after = self._cuda_graph_counters()
        if after["backend"] is None:
            return {"enabled": False, "reason": "エンジン未読み込み", "parts": []}
        if not after["has_graphs"]:
            return {"enabled": False, "reason": "このバックエンドでは使わない（TensorRT 版と、CUDA の v5 のみ）", "parts": []}
        if not after["counters"]:
            with self.state_lock:
                low_vram = bool(self.settings.get("low_vram", False))
            reason = "省VRAM のため無効" if low_vram else "無効（量子化の重みなど）"
            return {"enabled": False, "reason": reason, "parts": []}
        previous = (before or {}).get("counters", {})
        parts = []
        for name, (ident, replays, captures, eager) in after["counters"].items():
            old = previous.get(name)
            if old is None or old[0] != ident:  # 生成中に読み込み直した
                old = (ident, 0, 0, 0)
            d_replays, d_captures, d_eager = replays - old[1], captures - old[2], eager - old[3]
            if d_replays or d_captures or d_eager:
                parts.append({"name": name, "label": self.CUDA_GRAPH_LABELS.get(name, name),
                              "replays": max(0, d_replays - d_captures), "captures": d_captures, "eager": d_eager})
        return {"enabled": True, "reason": None, "parts": parts}

    def _report_synthesis(self, speaker_name, query, wav, started, graph_before=None):
        """生成の計測値を1行にまとめる（デバッグ時はコンソールにも流れる）。"""
        elapsed = max(0.0, time.perf_counter() - started)
        audio_seconds = _wav_seconds(wav)
        with self.progress_lock:
            marks = list(self._phase_marks)
            runtime_ms = list(getattr(self, "_runtime_phase_ms", []))
        phases = []
        wall_phase_ms = []
        previous = started
        for label, stamped in marks:
            if label is None:
                continue
            delta_s = max(0.0, stamped - previous)
            phases.append(f"{label}={delta_s:.2f}s")
            wall_phase_ms.append((label, delta_s * 1000.0))
            previous = stamped
        text = str(query.get("irodori_text") or query.get("kana") or "")
        if wav:
            self._cache_wav(text, speaker_name, wav)
        with self.state_lock:
            backend = self.settings.get("backend")
            model = self.settings.get("model")
            codec_decoder = self.settings.get("codec_decoder")
        audio_text = f"{audio_seconds:.2f}s" if audio_seconds else "unknown"
        rtf = f"{elapsed / audio_seconds:.2f}x" if audio_seconds else "-"
        speaker_label = speaker_name or "話者なし"
        parts = [
            f"total={elapsed:.2f}s",
            f"audio={audio_text}",
            f"rtf={rtf}",
            f"wav={len(wav)}B",
            f"speaker={speaker_label}",
            f"text={len(text)}chars",
            f"steps={query.get('irodori_steps')}",
            f"schedule={query.get('irodori_schedule')}",
            f"seconds={query.get('irodori_seconds')}",
            f"seed={query.get('irodori_seed')}",
            f"cfg={query.get('irodori_cfg_text')}/{query.get('irodori_cfg_caption')}/{query.get('irodori_cfg_speaker')}",
            f"cfg_range={query.get('irodori_cfg_range')}",
            f"backend={backend}",
            f"model={model}",
        ]
        line = "synth done: " + " ".join(parts)
        if phases:
            line += " | phases: " + " ".join(phases)
        # デバッグコンソール用の計測行（docs/DEBUG_CONSOLE.md）。IRODORI_DEBUG=1 のときだけ
        debug_metrics.emit_timing(total=elapsed, audio=audio_seconds or None, chars=len(text),
                                  steps=query.get("irodori_steps"), speaker=speaker_label,
                                  backend=backend, model=model, phases=phases)
        console_ui.synth_done(
            f"[irodori] {line}", speaker=speaker_label, total=elapsed,
            audio=audio_seconds or None, rtf=(elapsed / audio_seconds if audio_seconds else None),
            chars=len(text), steps=query.get("irodori_steps"), backend=backend, model=model,
            seed=query.get("irodori_seed"), phases=phases)
        total_ms = round(elapsed * 1000.0, 1)
        try:
            cuda_graph = self._cuda_graph_report(graph_before)
        except Exception:  # noqa: BLE001 - 表示用なので生成は止めない
            cuda_graph = None
        raw_phases = runtime_ms if runtime_ms else wall_phase_ms
        groups = self._group_phase_ms(raw_phases, total_ms)
        with self.progress_lock:
            self.logs.append(line)
            if not hasattr(self, "_timing_history"):
                self._timing_history = deque(maxlen=12)
                self._timing_seq = 0
            self._timing_seq += 1
            self._timing_history.appendleft({
                "id": self._timing_seq,
                "timestamp": time.time(),
                "text": text,
                "speaker": speaker_label,
                "backend": backend,
                "model": model,
                "codecDecoder": codec_decoder,
                "steps": query.get("irodori_steps"),
                "continuation": bool(query.get("irodori_context_audio")),
                "totalMs": total_ms,
                "audioSec": round(audio_seconds, 3) if audio_seconds else None,
                "rtf": round(elapsed / audio_seconds, 4) if audio_seconds else None,
                "groups": groups,
                "rawPhases": [{"name": n, "ms": round(float(m), 1)} for n, m in raw_phases],
                "vram": self._vram_snapshot(),
                "cudaGraph": cuda_graph,
            })

    def timings(self):
        """直近の生成計測履歴（速度検証パネル用）。"""
        with self.progress_lock:
            items = list(getattr(self, "_timing_history", ()))
        with self.state_lock:
            settings = dict(self.settings)
        return {
            "items": items,
            "backend": settings.get("backend"),
            "model": settings.get("model"),
            "codecDecoder": settings.get("codec_decoder"),
            "vram": self._vram_snapshot(),
        }

    # ------------------------------------------------------------------
    # 口パク用タイムライン（ASR）
    # ------------------------------------------------------------------
    @staticmethod
    def _wav_key(text):
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _cache_wav(self, text, speaker_name, wav):
        """直近に生成した音声を、セリフをキーにして保持する。"""
        if not text or not wav:
            return
        entry = (self._wav_key(text), text, speaker_name, bytes(wav))
        with self.state_lock:
            for existing in list(self._wav_cache):
                if existing[0] == entry[0]:
                    self._wav_cache.remove(existing)
            self._wav_cache.append(entry)

    def _cached_wav(self, text):
        key = self._wav_key(text)
        with self.state_lock:
            for entry in reversed(self._wav_cache):
                if entry[0] == key:
                    return entry
        return None

    def asr_timeline(self, value):
        """セリフの文字ごとの発話時刻を返す。ASRモデルが無いときは available=False。"""
        if not isinstance(value, dict):
            raise ValueError("body must be an object")
        text = str(value.get("text") or "").strip()
        if not text:
            raise ValueError("text is required")
        max_chars = MAX_TEXT_CHARS_V5 if self._model_generation() == "v5" else MAX_TEXT_CHARS
        if max_chars and len(text) > max_chars:
            raise ValueError(f"text is too long: {len(text)} > {max_chars}")
        if not self.timeline_reader.available:
            # 初回利用時にモデルを取得する。待ち切れなくても取得は続くので、
            # 次の要求（もう一度読み込む等）で揃っていれば使える。
            if os.environ.get("IRODORI_ASR_AUTO_DOWNLOAD", "1") != "0":
                state = ensure_asr_model(progress=self._set_progress, log=self._runtime_log,
                                         wait_seconds=ASR_DOWNLOAD_WAIT_SECONDS)
                if not state["ready"]:
                    if state["pending"]:
                        reason = "ASR model is downloading"
                        self._runtime_log("asr timeline: waiting for the ASR model download")
                    else:
                        reason = f"ASR model is not installed ({state['error'] or 'download failed'})"
                    return {"available": False, "reason": reason, "downloading": state["pending"],
                            "modelFolder": str(ASR_MODEL_DIR), "text": text}
            else:
                return {"available": False, "reason": "ASR model is not installed",
                        "modelFolder": str(ASR_MODEL_DIR), "text": text}
        payload = value.get("wav")
        speaker_name = value.get("speaker")
        if payload:
            raw = base64.b64decode(payload)
        else:
            cached = self._cached_wav(text)
            if cached is None:
                raise KeyError("no cached audio for this text; generate the line first")
            speaker_name = speaker_name or cached[2]
            raw = cached[3]
        samples = decode_wav(raw)
        try:
            result = self.timeline_reader.anchors(text, samples)
        except ImportError as exc:
            raise ValueError(asr_package_error()) from exc
        result["available"] = True
        result["speaker"] = speaker_name
        result["source"] = "cached" if not payload else "request"
        asr_backend = self.timeline_reader.status().get("backend") or "cpu"
        print(f"[irodori] asr timeline: {len(result['anchors'])} chars "
              f"backend={asr_backend} audio={result['audioSeconds']}s asr={result['asrSeconds']}s "
              f"text={text[:24]!r}", flush=True)
        with self.progress_lock:
            self.logs.append(
                f"asr timeline: backend={asr_backend} chars={len(result['anchors'])} "
                f"audio={result['audioSeconds']}s asr={result['asrSeconds']}s")
        return result

    def text_tokenizer(self):
        """読み込み中のモデルのトークナイザ。未読み込みなら None（既定のもので代わりに分ける）。"""
        with self.state_lock:
            delegate = self.delegate
        return delegate.text_tokenizer() if delegate is not None else None

    @property
    def token_split_threshold(self):
        """語彙分割の境目（全体の設定）。/irodori/tokenize も合成と同じ値で分ける。"""
        with self.state_lock:
            return self.settings.get("token_split_threshold", DEFAULT_TOKEN_SPLIT_THRESHOLD)

    @property
    def token_split_bunsetsu(self):
        """文節の頭でも分けるか（全体の設定）。/irodori/tokenize も合成と同じに分ける。"""
        with self.state_lock:
            return bool(self.settings.get("token_split_bunsetsu", False))

    @property
    def text_tokenizer_repo(self):
        """読み込み中のモデルのトークナイザ。未読み込みなら None。"""
        with self.state_lock:
            delegate = self.delegate
        return getattr(delegate, "text_tokenizer_repo", None) if delegate is not None else None

    @property
    def model_generation(self):
        """読み込み中または選択中モデルの世代（'v5' / 'v4' / None）。"""
        if hasattr(self, "state_lock"):
            with self.state_lock:
                delegate = getattr(self, "delegate", None)
        else:
            delegate = getattr(self, "delegate", None)
        if delegate is not None:
            return getattr(delegate, "model_generation", "v4")
        return self._model_generation()

    def token_split_state(self, settings, model_info):
        """語彙分割が選択中のモデルに効くか（画面の表示用）。読み込み前はメタデータから判定する。"""
        threshold = settings.get("token_split_threshold", DEFAULT_TOKEN_SPLIT_THRESHOLD)
        with self.state_lock:
            delegate = self.delegate
        repo = (getattr(delegate, "text_tokenizer_repo", None) if delegate is not None
                else model_info.get("textTokenizerRepo"))
        generation = (getattr(delegate, "model_generation", None) if delegate is not None
                      else model_info.get("generation"))
        import bunsetsu
        listed = v5_list_applies(repo, generation) and threshold != "none"
        return {"threshold": threshold,
                "applies": token_split_applies(repo, model_generation=generation),
                "listed": listed,
                "listedWords": len(v5_splits()) if listed else 0,
                "modelTokenizer": repo,
                "bunsetsu": bool(settings.get("token_split_bunsetsu", False)),
                "bunsetsuAvailable": bunsetsu.available()}

    def status(self):
        available = self.available_backends()
        with self.state_lock:
            if not available.get(self.settings["backend"], False):
                self.settings["backend"] = self._fallback_backend(available)
            settings = {**self.DEFAULT_SETTINGS, **self.settings}
            loaded = self.delegate is not None
        with self.progress_lock:
            progress = dict(self.progress)
            logs = list(self.logs)
        model_info = self.model_info(settings.get("model", ""))
        # 画面の「既定ステップ数」は共通設定に従う（MeanFlow / PDD のモデル本来の推奨は modelDefaultSteps に残す）。
        model_info = dict(model_info, modelDefaultSteps=model_info.get("defaultSteps"),
                          defaultSteps=settings["default_steps"])
        return dict(settings=settings, models=self.models(), loaded=loaded,
                    asr=self.timeline_reader.status(),
                    modelInfo=model_info,
                    tokenSplit=self.token_split_state(settings, model_info),
                    availableBackends=available, progress=progress, logs=logs,
                    modelFolder=str(MODEL_DIR), speakerFolder=str(SPEAKER_DIR))

    def _write_settings(self, value):
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.config_path)

    def _save_light_settings(self, value):
        """モデルに触らない項目だけが変わったなら、生成や読み込みの終わりを待たずに保存する。"""
        with self.state_lock:
            now = {**self.DEFAULT_SETTINGS, **self.settings}
            changed = {key for key, item in value.items() if now.get(key) != item}
            if not changed or not changed <= LIGHT_SETTINGS or getattr(self, "_trt_failure", None) is not None:
                return False
            self._write_settings(value)
            self.settings = value
        self._apply_asr_settings(value)
        return True

    def configure(self, value):
        if not isinstance(value, dict):
            raise ValueError("設定はオブジェクトで指定してください")
        # 送られなかった項目は今の設定を引き継ぐ。既定値で埋めると、
        # {"seed": 1} だけ送った外部クライアントの backend が cpu に戻ってしまう。
        sent = set(value)
        with self.state_lock:
            current = dict(self.settings)
        if any(key not in ("auto_warmup", "asr_threads", "asr_idle_minutes", "keep_vram", "allow_origins") and current.get(key) != item
               for key, item in value.items()):
            self._cancel_warmup()
        value = {**self.DEFAULT_SETTINGS, **current, **value}
        value.pop("caption", None)
        value.pop("cfg", None)
        # 旧クライアントから送られる共通値も保存しない。
        value.pop("steps", None)
        value.pop("t_schedule_mode", None)
        value.pop("seconds", None)
        value.pop("token_split_scope", None)
        value["codec_decoder"] = normalize_codec_decoder(value.get("codec_decoder", DEFAULT_CODEC_DECODER))
        value["codec_backend"] = str(value.get("codec_backend", "auto") or "auto").strip().lower()
        self.validate(value)
        changed_backend = False
        retry_trt = False
        if self._save_light_settings(value):
            return self.status()
        with self.operation_lock:
            with self.state_lock:
                # 待っている間に保存された軽い設定を、古い値で戻さない
                value.update({key: self.settings[key] for key in LIGHT_SETTINGS
                              if key not in sent and key in self.settings})
                self._write_settings(value)
                # 省VRAM は NVIDIA（TensorRT・CUDA）のエンジンを作るときに効く（CUDA Graph の有無など）ので、読み込み直す
                changed_backend = (any(value[k] != self.settings[k] for k in ("backend", "model"))
                                   or (normalize_codec_decoder(value.get("codec_decoder"))
                                       != normalize_codec_decoder(self.settings.get("codec_decoder")))
                                   or (value.get("codec_backend", "auto")
                                       != self.settings.get("codec_backend", "auto"))
                                   or (value["backend"] in ("trt", "cuda", "triton")
                                       and value.get("low_vram", False) != self.settings.get("low_vram", False)))
            with self.state_lock:
                changed_model = value["model"] != self.settings["model"]
            if changed_backend:
                self._close_locked()
            splitting_was_off = self.token_split_threshold == "none"
            with self.state_lock:
                self.settings = value
            if splitting_was_off and self.delegate is not None:
                # 語彙分割を使わない設定で読み込んだモデルは、v5 の分け方辞書を確かめていない。オンにしたらここで確かめる
                dictionary_lookup = self._start_dictionary_lookup()
                if dictionary_lookup is not None:
                    dictionary_lookup.finish()
            self._apply_asr_settings(value)
            self._apply_keep_vram(value)
            if changed_model:
                # モデルごとに使える話者（埋め込み次元）が違うので一覧を作り直す。
                self.refresh()
            retry_trt = value['backend'] == 'trt' and getattr(self, '_trt_failure', None) is not None
            self._trt_failure = None
        if changed_backend or retry_trt:
            self.schedule_prewarm()
        return self.status()

    def _build_delegate(self, prewarm=False):
        key = (self.settings['backend'], str(self.settings['model']).strip())
        failure = getattr(self, '_trt_failure', None)
        if key[0] == 'trt' and failure and failure[0] == key:
            raise RuntimeError(f'{failure[1]}\n自動再試行は停止しています。原因を解消後に「設定を適用」で再試行するか、CUDA を選んでください')
        try:
            return self._build_delegate_impl(prewarm)
        except Exception as exc:
            if key[0] == 'trt':
                self._trt_failure = (key, str(exc))
            raise

    def _build_delegate_impl(self, prewarm=False):
        self._set_progress("preloading model/backend" if prewarm else "initializing model/backend", 15)
        model_source = str(self.settings["model"]).strip()
        local_model = self._resolve_local_model(model_source)
        if local_model is None and self._is_hf_model_source(model_source):
            # HF の重みは初回だけ取得する（キャッシュ済みなら即返る）。
            local_model = self._hf_checkpoint_from_cache(model_source)
            if local_model is None:
                local_model = self._download_hf_model(model_source)
        elif local_model is None:
            raise ValueError(
            "モデルは .safetensors のパスか Hugging Face の repo_id を指定してください")
        os.environ["IRODORI_CHECKPOINT"] = str(local_model)
        os.environ["IRODORI_CODEC_DECODER"] = normalize_codec_decoder(
            self.settings.get("codec_decoder", DEFAULT_CODEC_DECODER)
        )
        # 省VRAM（TensorRT・CUDA。中身は tts_cli.TrtBackend / TorchBackend）
        if self.settings.get("low_vram", False):
            os.environ["IRODORI_LOW_VRAM"] = "1"
        else:
            os.environ.pop("IRODORI_LOW_VRAM", None)
        os.environ["IRODORI_KEEP_VRAM"] = "1" if self.settings.get("keep_vram", False) else "0"
        if self.settings["backend"] == "triton":
            os.environ["IRODORI_TRITON"] = "1"
        elif self.settings["backend"] == "cuda":
            os.environ["IRODORI_TRITON"] = "0"
        self._active_checkpoint = Path(local_model)
        # 判定結果をローカルパス付きで更新しておく（次回のポーリング用）。
        # メタデータの更新は付随処理なので、失敗しても読み込みは続ける。
        try:
            self.model_info(model_source, refresh=True)
        except Exception as exc:  # noqa: BLE001
            self._runtime_log(f"model metadata refresh skipped: {exc}")
        dictionary_lookup = self._start_dictionary_lookup()
        plan = self._plan_path()
        if self.settings['backend'] == 'trt':
            from trt_v5 import is_v5_checkpoint
            if is_v5_checkpoint(local_model):
                from trt_v5 import ensure_plan as ensure_v5_plan
                plan = ensure_v5_plan(local_model, self._set_progress, self._runtime_log)
            else:
                from trt_int4 import is_int4_checkpoint
                from trt_int8 import is_w8a8_checkpoint
                if is_int4_checkpoint(local_model):
                    from trt_int4 import ensure_plan
                elif is_w8a8_checkpoint(local_model):
                    from trt_int8 import ensure_plan
                else:
                    from trt_cache import ensure_plan
                import trt_adaln
                if trt_adaln.usable(local_model):
                    # adaLN を事前計算にした plan（DiT 1回 約16%、sample_rf −6〜14%）。作れなければ従来の plan。
                    plan, _ = trt_adaln.ensure_plan_or_fallback(
                        local_model, self._set_progress, self._runtime_log, ensure_plan)
                else:
                    plan = ensure_plan(local_model, self._set_progress, self._runtime_log)
            self._active_plan = Path(plan)
        effective_codec = self._resolve_codec_backend()
        prev_trt_codec = os.environ.get("IRODORI_TRT_CODEC")
        try:
            if effective_codec == "trt":
                os.environ["IRODORI_TRT_CODEC"] = "1"
                self._prepare_trt_codec()
            else:
                os.environ.pop("IRODORI_TRT_CODEC_PLAN", None)
                os.environ["IRODORI_TRT_CODEC"] = "0"
            delegate = VoicevoxAdapter(self.settings["backend"], 50125, resolve_embed_dirs(),
                                       plan, self._progress_event, build_catalog=False)
        finally:
            if prev_trt_codec is None:
                os.environ.pop("IRODORI_TRT_CODEC", None)
            else:
                os.environ["IRODORI_TRT_CODEC"] = prev_trt_codec
        if dictionary_lookup is not None:
            dictionary_lookup.finish()  # 新しい辞書が届いていれば、この読み込みから使う
        return delegate

    def _start_dictionary_lookup(self):
        """v5 の分け方辞書を使うモデルなら、新しい辞書があるかを裏で確かめ始める（v5_split_dict.Lookup）。使わないなら None。"""
        try:
            info = self.model_info()
            if (v5_list_applies(info.get("textTokenizerRepo"), info.get("generation"))
                    and self.token_split_threshold != "none"):
                import v5_split_dict
                # 裏からも書くので、進捗を動かす _runtime_log は渡さない
                return v5_split_dict.Lookup(console_ui.stage)
        except Exception as exc:  # noqa: BLE001 - 付随処理なので、失敗しても読み込みは続ける
            self._runtime_log(f"v5 split dictionary check skipped: {exc}")
        return None

    def _prepare_trt_codec(self):
        """Build/reuse the FP16 TensorRT codec; TrtBackend reads it from the env.

        Optional: on any failure the backend keeps the PyTorch codec.
        """
        os.environ.pop("IRODORI_TRT_CODEC_PLAN", None)
        if os.environ.get("IRODORI_TRT_CODEC", "1") == "0":
            return
        try:
            from codec_decoder import ensure_selected_plan
            codec_plan = ensure_selected_plan(self._set_progress, self._runtime_log)
        except Exception as exc:  # noqa: BLE001
            self._runtime_log(f"TensorRT codec unavailable, using PyTorch codec: {exc}")
            return
        os.environ["IRODORI_TRT_CODEC_PLAN"] = str(codec_plan)

    def schedule_prewarm(self):
        with self._prewarm_lock:
            if self._prewarm_scheduled:
                return False
            self._prewarm_scheduled = True
        # Reset completed synthesis progress before background work reports its phases.
        self._set_progress("preloading model/backend", 0)
        thread = threading.Thread(target=self._prewarm, name="irodori-model-prewarm", daemon=True)
        thread.start()
        return True

    def _prewarm(self):
        try:
            with self.operation_lock:
                with self.state_lock:
                    delegate = self.delegate
                if delegate is None:
                    delegate = self._build_delegate(prewarm=True)
                    with self.state_lock:
                        self.delegate = delegate
                self._set_progress("complete", 100, active=False)
                debug_metrics.emit_vram("loaded")
        except Exception as exc:
            self._runtime_log(f"preload failed: {exc}")
            self._set_progress("preload failed", 100, active=False)
        finally:
            with self._prewarm_lock:
                self._prewarm_scheduled = False

    def _model_speaker_dim(self):
        """選択中モデルの話者埋め込み次元。判定できなければ None（絞り込まない）。"""
        try:
            return self.model_info().get("speakerDim")
        except Exception:  # noqa: BLE001
            return None

    def _model_generation(self):
        """選択中モデルの世代（'v5' / 'v4'）。判定できなければ None。"""
        try:
            return self.model_info().get("generation")
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _usable_speakers(cassette, speaker_dim):
        """話者ファイルは作成したモデル専用なので、次元が合う話者だけを出す。"""
        names = cassette.speakers
        names = [n for n in names if not (n.endswith(".speaker") and n[:-8] in names)]
        if speaker_dim is None:
            return names
        return [n for n in names if cassette.dim_for(n) in (None, speaker_dim)]

    def refresh(self):
        speaker_dim = self._model_speaker_dim()
        model_gen = self._model_generation()
        with self.speaker_lock:
            cassette = SpeakerCassette(resolve_embed_dirs(), preferred_dim=speaker_dim,
                                       preferred_generation=model_gen)
            names = self._usable_speakers(cassette, speaker_dim)
            id_to_name = {0: ""}
            speakers_json = []
            catalog = dict(speaker_catalog(
                cassette.dirs,
                ((name, cassette.path_for(name)) for name in names),
            ))
            fallback = _fallback_icon()
            fallback_payload = fallback[1] if fallback else TINY_PNG
            speaker_sources = {}
            dir_cache: dict[Path, set[str]] = {}
            for name in [""] + names:
                uid = uuid.uuid5(ENGINE_UUID_NAMESPACE, name or "no-speaker")
                sid = (uid.int % (2**31 - 1)) if name else 0
                if sid in id_to_name and name:
                    raise ValueError("話者IDが衝突しました。話者ファイルの名前を変更してください")
                id_to_name[sid] = name
                label = (getattr(cassette, "display_name", display_name_for)(name)
                         if name else "話者なし")
                image = catalog.get(name)
                encoded = image[1] if image else fallback_payload
                source = cassette.path_for(name) if name else None
                if source:
                    speaker_sources[str(uid)] = Path(source)
                portrait = portrait_for(source, dir_cache=dir_cache) if source else None
                mouth = mouth_open_thumbnail_for(source, dir_cache=dir_cache) if source else None
                blink = blink_thumbnail_for(source, dir_cache=dir_cache) if source else None
                mouth_parts = mouth_parts_for(source, dir_cache=dir_cache) if source else None
                credit = credit_for(source) if source else None
                policy = policy_for(source) if source else None
                folder = cassette.folder_for(name) if name else None
                gen_fn = getattr(cassette, "generation_for", None)
                match_fn = getattr(cassette, "generation_match_for", None)
                tokens_fn = getattr(cassette, "tokens_for", None)
                speaker_gen = gen_fn(name) if (name and gen_fn) else None
                gen_match = match_fn(name, model_gen) if (name and match_fn) else None
                speaker_tokens = tokens_fn(name) if (name and tokens_fn) else None
                speakers_json.append(dict(name=label, speaker_uuid=str(uid),
                    styles=[dict(name="ノーマル", id=sid, type="talk")], version=ENGINE_VERSION,
                    icon=encoded, portrait=portrait[1] if portrait else encoded,
                    mouth_open=mouth[1] if mouth else None,
                    blink=blink[1] if blink else None,
                    mouth_parts=mouth_parts, credit=credit, policy=policy,
                    irodori_folder=folder,
                    irodori_speaker_generation=speaker_gen,
                    irodori_generation_match=gen_match,
                    irodori_speaker_tokens=speaker_tokens))
            # エディタはここで話者一覧を独自に組み立てる。話者IDは保ったまま
            # 表示順だけを入れ替え、初回の既定話者をつくよみちゃんにする。
            speakers_json.sort(
                key=lambda speaker: speaker["name"]
                != display_name_for(DEFAULT_SPEAKER_NAME)
            )
            resource_index = _speaker_resource_index(speakers_json)
            resource_digests = {value: digest for digest, value in resource_index.items()}
            speaker_index = _speaker_uuid_index(speakers_json)
            with self.state_lock:
                self.id_to_name = id_to_name
                self.speakers_json = speakers_json
                self.speaker_sources = speaker_sources
                self.resource_index = resource_index
                self.resource_digests = resource_digests
                self.speaker_index = speaker_index
                delegate = self.delegate
        if delegate:
            delegate.refresh()

    def mix_speakers(self):
        speaker_dim = self._model_speaker_dim()
        cassette = SpeakerCassette(resolve_embed_dirs(), preferred_dim=speaker_dim,
                                   preferred_generation=self._model_generation())
        # 声づくりの声は埋め込みを持たないので、マージには使えない。
        # compose_speaker_mix は 16x768 固定のため、非互換の話者（64トークンの v5 や 1280 次元）を除く。
        tokens_fn = getattr(cassette, "tokens_for", lambda _name: None)
        return [dict(id=name, name=display_name_for(name))
                for name in self._usable_speakers(cassette, speaker_dim)
                if not getattr(cassette, "is_voice", lambda _name: False)(name)
                and cassette.dim_for(name) in (None, 768)
                and tokens_fn(name) in (None, 16)]

    def mix_recipes(self):
        recipes = []
        if not SPEAKER_DIR.exists():
            return recipes
        for path in sorted(SPEAKER_DIR.rglob("*.mix.json")):
            if len(recipes) >= 100:
                break
            if path.stat().st_size > 128_000:
                continue
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                if value.get("version") != 1 or not isinstance(value.get("tokens"), list) or len(value["tokens"]) != 16:
                    continue
                recipes.append({"name": path.name[:-len(".mix.json")], "tokens": value["tokens"]})
            except (OSError, UnicodeError, ValueError, TypeError, AttributeError):
                continue
        return recipes

    def _mix_tensor(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("配合の形式が正しくありません")
        return compose_speaker_mix(
            payload.get("tokens"),
            SpeakerCassette(resolve_embed_dirs(), preferred_dim=self._model_speaker_dim(),
                            preferred_generation=self._model_generation()))

    def mix_preview(self, payload):
        text = payload.get("text") if isinstance(payload, dict) else None
        max_chars = MAX_TEXT_CHARS_V5 if self._model_generation() == "v5" else MAX_TEXT_CHARS
        if not isinstance(text, str) or not text.strip() or len(text) > max_chars:
            raise ValueError(f"試聴するセリフは1〜{max_chars}文字で入力してください")
        tensor = self._mix_tensor(payload)
        with self.operation_lock:
            if self.delegate is None:
                self.delegate = self._build_delegate()
            with self.delegate.lock:
                output = io.BytesIO()
                is_v5 = getattr(self.delegate, "model_generation", "v4") == "v5"
                # 読み辞書・記号の整形・語彙分割は、ふつうのセリフと同じにする
                with self.delegate.prepared_text(text) as prepared:
                    self.delegate.tts.synthesize(
                        text=prepared, speaker="", out_wav=output,
                        seed=int(self.settings["seed"]),
                        num_steps=self._default_steps(),
                        cfg_scale_text=3.0, cfg_scale_speaker=(5.0 if is_v5 else 3.0),
                        cfg_scale_caption=3.0,
                        cfg_min_t=(0.5 if is_v5 else 0.625),
                        speaker_tensor_override=tensor,
                    )
                return output.getvalue()

    def mix_save(self, payload):
        name = payload.get("name") if isinstance(payload, dict) else None
        name = unicodedata.normalize("NFC", name).strip() if isinstance(name, str) else ""
        # フォルダ名とファイル名になるので、文字と数字・_・- だけにする（日本語は可、記号と空白は不可）
        if not re.fullmatch(r"[\w-]{1,48}", name) or name.upper() in WINDOWS_RESERVED_NAMES:
            raise ValueError("名前に使えるのは、日本語・英数字・_・- で48文字までです（空白と記号は使えません）")
        tensor = self._mix_tensor(payload)
        if not tensor.any():
            raise ValueError("話者が1人も配置されていません。どれかの列に話者を置いてから保存してください")
        generation = self._model_generation()
        gen_tag = ".v5" if generation == "v5" else ""
        folder = SPEAKER_DIR / name
        target = folder / f"{name}{gen_tag}.speaker.safetensors"
        # ほかのフォルダにある同じ名前の話者も見る。両方あると、一覧には片方しか出ない
        taken = SpeakerCassette(resolve_embed_dirs())
        if target.exists() or taken.has(name):
            raise ValueError(f"「{name}」という話者はもうあります。別の名前にしてください")
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"irodori_generation": generation} if generation in ("v4", "v5") else None
        save_speaker_file(tensor, target, meta)
        (folder / f"{name}.mix.json").write_text(
            json.dumps({"version": 1, "tokens": payload["tokens"]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.refresh()
        return {"name": name}

    def line_mix_save(self, payload):
        """セリフ設定の「基本の話者＋追加話者」を足し合わせた埋め込みと、組み合わせの値を保存する。
        合成時と同じ計算（tts_cli.mix_line_speakers）なので、保存した話者を強度1で使えば同じ声になる。"""
        if not isinstance(payload, dict):
            raise ValueError("request must be an object")
        name = payload.get("name")
        name = name.strip() if isinstance(name, str) else ""
        if (not 1 <= len(name) <= 32 or re.search(r'[\\/:*?"<>|.\x00-\x1f]', name)
                or name.upper().split(" ")[0] in WINDOWS_RESERVED_NAMES):
            raise ValueError("名前は1〜32文字で、\\ / : * ? \" < > | . は使えません")

        def speaker_for(style_id):
            if (isinstance(style_id, bool) or not isinstance(style_id, int)
                    or style_id not in self.id_to_name):
                raise ValueError("話者が見つかりません。話者一覧を更新してください")
            return self.id_to_name[style_id]

        def strength_of(value):
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("強度は0〜1の数値だけ指定できます")
            return float(value)

        base = speaker_for(payload.get("speakerStyleId"))
        base_strength = strength_of(payload.get("speakerStrength"))
        additions = payload.get("additionalSpeakers")
        if not isinstance(additions, list) or not additions or len(additions) > 3:
            raise ValueError("追加話者を1〜3人選んでから保存してください")
        additional = []
        for entry in additions:
            if not isinstance(entry, dict):
                raise ValueError("追加話者の指定が正しくありません")
            added = speaker_for(entry.get("styleId"))
            if not added or added == base or added in (n for n, _ in additional):
                raise ValueError("追加話者が重複しているか、話者なしが指定されています")
            additional.append((added, strength_of(entry.get("strength"))))

        speaker_dim = self._model_speaker_dim()
        generation = self._model_generation()
        cassette = SpeakerCassette(resolve_embed_dirs(), preferred_dim=speaker_dim,
                                   preferred_generation=generation)
        if cassette.has(name):
            raise ValueError(f"「{name}」という話者はもうあります。別の名前にしてください")
        tensor = mix_line_speakers(cassette, base, base_strength, additional, speaker_dim)
        if tensor is None or not tensor.any():
            raise ValueError("強度がすべて0なので保存できません")
        if tensor.ndim == 3 and tensor.shape[0] == 1:
            tensor = tensor[0]
        folder = SPEAKER_DIR / LINE_MIX_FOLDER
        gen_tag = ".v5" if generation == "v5" else ""
        width = f".{tensor.shape[-1]}" if speaker_dim else ""
        target = folder / f"{name}{gen_tag}{width}.speaker.safetensors"
        recipe = folder / f"{name}.line-mix.json"
        if target.exists() or recipe.exists():
            raise ValueError(f"「{name}」という話者はもうあります。別の名前にしてください")
        folder.mkdir(parents=True, exist_ok=True)
        # dtype もそのまま（bf16）で保存する。読み込んだ値が合成時の値と1ビットも違わないように
        meta = {"irodori_generation": generation} if generation in ("v4", "v5") else None
        save_speaker_file(tensor, target, meta)
        recipe.write_text(json.dumps({
            "version": 1,
            "speaker": base,
            "speakerStrength": base_strength,
            "additionalSpeakers": [{"speaker": n, "strength": s} for n, s in additional],
            "speakerDim": int(tensor.shape[-1]),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        self.refresh()
        return {"name": name, "speakerUuid": str(uuid.uuid5(ENGINE_UUID_NAMESPACE, name))}

    # ---- 声づくり（voice_design.py）
    def _remember_take(self, key, query, speaker_id, wav):
        """参照音声を使わない合成の結果を、声として保存できるよう覚えておく。"""
        if key is None or query.get("irodori_reference_audio") or not hasattr(self, "voice_takes"):
            return
        try:
            with self.state_lock:
                model = str(self.settings.get("model", ""))
                speaker = self.id_to_name.get(speaker_id) or ""
            self.voice_takes.put(wav, dict(
                text=str(query.get("irodori_text") or query.get("kana") or ""),
                caption=str(query.get("irodori_caption") or ""),
                voice_caption=str(query.get("irodori_voice_caption") or ""),
                style_caption=str(query.get("irodori_style_caption") or ""),
                seed=query.get("irodori_seed"), steps=query.get("irodori_steps"),
                model=model, speaker=speaker), key=key)
        except Exception as exc:  # noqa: BLE001 - 覚えておけなくても合成は失敗させない
            print(f"[irodori] voice take not kept: {exc}", flush=True)

    def _line_take(self, payload):
        """セリフの合成条件（エディタが合成に送るのと同じ query と話者）から、そのセリフの音声を取る。

        直近に合成したものがあればそれを使う。無くてもシードが決まっていれば、同じ条件で
        作り直す（合成は決定的なので同じ音になる）。どちらも、このエンジンが合成した音声だけ。
        """
        query, speaker_id = payload.get("query"), payload.get("speaker")
        if not isinstance(query, dict) or isinstance(speaker_id, bool) or not isinstance(speaker_id, int):
            raise ValueError("セリフの合成条件（query と speaker）を指定してください")
        if query.get("irodori_reference_audio"):
            raise ValueError("音声参照を使ったセリフの声は保存できません")
        key = voice_design.take_key(query, speaker_id)
        try:
            return self.voice_takes.get(key)
        except ValueError:
            if query.get("irodori_seed") is None:
                raise ValueError("このセリフで生成した音声が見つかりません。もう一度生成してから保存してください"
                                 "（シードを固定しておくと、エンジンを再起動した後でも保存できます）") from None
        self.synthesize(copy.deepcopy(query), speaker_id)
        return self.voice_takes.get(key)

    def _encode_voice(self, voice_file):
        """保存した声の latent を、読み込み中のモデルの codec で作る（GPU を使う）。"""
        with self.operation_lock:
            if self.delegate is None:
                self.delegate = self._build_delegate()
            with self.delegate.lock:
                voice_design.ensure_latent(
                    voice_file, getattr(self.delegate.tts.backend, "runtime", None))

    def voice_list(self):
        """保存した声の一覧。speakerUuid でエディタの話者と結び付ける。"""
        return [{**voice, "speakerUuid": str(uuid.uuid5(ENGINE_UUID_NAMESPACE, voice["id"]))}
                for voice in self.voices.list()]

    def voice_save(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("request must be an object")
        take = self._line_take(payload)
        voice_id = self.voices.create(take, payload.get("name"), payload.get("icon"),
                                      encode=self._encode_voice)
        self.refresh()
        return {"id": voice_id, "speakerUuid": str(uuid.uuid5(ENGINE_UUID_NAMESPACE, voice_id))}

    def voice_update(self, payload):
        """名前・アイコンの変更。query を付ければ、そのセリフの音声で声を差し替える。"""
        if not isinstance(payload, dict):
            raise ValueError("request must be an object")
        take = self._line_take(payload) if payload.get("query") is not None else None
        voice_id = self.voices.update(payload.get("id"), name=payload.get("name"), take=take,
                                      icon=payload.get("icon"), encode=self._encode_voice)
        self.refresh()
        return {"id": voice_id}

    def voice_delete(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("request must be an object")
        self.voices.delete(payload.get("id"))
        self.refresh()
        return {"deleted": True}

    def tachie_source(self, speaker_uuid) -> Path:
        """立ち絵を置く話者ファイル。場所は話者一覧から引くだけで、パスは受け取らない。"""
        with self.state_lock:
            source = self.speaker_sources.get(str(speaker_uuid))
        if source is None:
            raise FileNotFoundError("この話者には立ち絵を付けられません")
        return source

    def refresh_icon(self, speaker_uuid) -> None:
        """1 人分のアイコンだけを話者一覧に反映する。全員を作り直すと、話者が 100 人で数秒かかる。"""
        image = thumbnail_for(self.tachie_source(speaker_uuid))
        icon = image[1] if image else TINY_PNG
        with self.speaker_lock, self.state_lock:
            speakers = [dict(s, icon=icon) if s["speaker_uuid"] == speaker_uuid else s for s in self.speakers_json]
            resource_index = getattr(self, "resource_index", None)
            resource_digests = getattr(self, "resource_digests", None)
            if resource_index is None:
                resource_index = {}
                self.resource_index = resource_index
            if resource_digests is None:
                resource_digests = {value: d for d, value in resource_index.items()}
                self.resource_digests = resource_digests
            digest = resource_digests.get(icon)
            if digest is None:
                import hashlib
                digest = hashlib.sha256(icon.encode("ascii")).hexdigest()
                resource_index[digest] = icon
                resource_digests[icon] = digest
            self.speakers_json = speakers
            self.speaker_index = _speaker_uuid_index(speakers)

    def tachie_save(self, payload):
        return tachie_store.save(self.tachie_source(payload.get("speaker")), payload)

    def tachie_icon(self, payload):
        source = self.tachie_source(payload.get("speaker"))
        tachie_store.save_icon(source, voice_design._decode_icon(payload.get("icon")))
        self.refresh_icon(payload.get("speaker"))
        return tachie_store.describe(source)

    def tachie_delete(self, payload):
        source = self.tachie_source(payload.get("speaker"))
        tachie_store.delete(source)
        self.refresh_icon(payload.get("speaker"))  # 切り抜いたアイコンも消えるので、元のアイコンに戻す
        return tachie_store.describe(source)

    def remember_stream_alias(self, wav, sent_digest):
        """ストリーミングで送った PCM でも前のセリフの latent を引けるようにする（voicevox_engine 側）。"""
        with self.state_lock:
            delegate = self.delegate
        alias = getattr(delegate, "remember_stream_alias", None)
        if alias is not None:
            alias(wav, sent_digest)

    def synthesize(self, query, speaker_id):
        # ウォーミングアップ中なら、いまの段が終わったところで止めて合成を先にする
        self._cancel_warmup()
        # 声づくりで「このセリフの声」を保存するときの照合キー（合成で書き換わる前の条件から作る）
        try:
            take_key = voice_design.take_key(query, speaker_id) if isinstance(query, dict) else None
        except (TypeError, ValueError):
            take_key = None
        try:
            with self.operation_lock:
                with self.progress_lock:
                    if not hasattr(self, "logs"):
                        self.logs = deque(maxlen=80)
                    self.logs.clear()
                    self._phase_marks = []
                    self._runtime_phase_ms = []
                self._set_progress("validating synthesis", 0)
                debug_metrics.vram_begin()
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and torch_mod.cuda.is_available():
                    try:
                        torch_mod.cuda.reset_peak_memory_stats()
                    except Exception:  # noqa: BLE001
                        pass
                wav = self._synthesize(query, speaker_id)
                self._remember_take(take_key, query, speaker_id, wav)
                return wav
        except Exception as exc:
            # DirectML\u30ef\u30fc\u30ab\u30fc\u304c\u843d\u3061\u305f\u3068\u304d\u306f\u30c7\u30ea\u30b2\u30fc\u30c8\u3092\u6368\u3066\u3066\u3001\u6b21\u306e\u751f\u6210\u3067
            # \u4f5c\u308a\u76f4\u3059\u3002\u6368\u3066\u306a\u3044\u3068\u518d\u8d77\u52d5\u3059\u308b\u307e\u3067\u5168\u8a71\u8005\u304c500\u306e\u307e\u307e\u306b\u306a\u308b\u3002
            if self._is_worker_failure(exc):
                self._runtime_log("radeon worker stopped; rebuilding on the next request")
                self._close_locked()
            self._set_progress("error", 100, active=False)
            raise

    @staticmethod
    def _is_worker_failure(exc):
        text = str(exc)
        markers = (
            "Radeon worker pipe failed",
            "Radeon worker failed during startup",
            "Radeon worker pipe closed",
            "Radeon worker checkpoint identity",
            "Radeon worker precision mismatch",
            "NoneType' object has no attribute 'stdin'",
            "UnicodeDecodeError",
        )
        return any(marker in text for marker in markers)

    def _prepare_line(self, query, speaker_id):
        """合成の前に、話者を引き、セリフの既定値（ステップ数・CFG など）と語彙分割を当てる。

        query を書き換え、(話者名, エンジン内の話者 ID) を返す。ウォーミングアップも同じ形で合成するために使う。
        """
        name = self.id_to_name[speaker_id] or "話者なし"
        sid = self.delegate.name_to_id.get(name)
        if sid is None:
            raise ValueError("話者一覧を更新してください")
        def delegate_style_id(style_id):
            if (isinstance(style_id, bool) or not isinstance(style_id, int)
                    or style_id not in self.id_to_name):
                raise ValueError("追加話者が見つかりません。話者一覧を更新してください")
            secondary_name = self.id_to_name[style_id]
            if not secondary_name:
                raise ValueError("追加話者に『話者なし』は選べません")
            delegate_id = self.delegate.name_to_id.get(secondary_name)
            if delegate_id is None:
                raise ValueError("追加話者が見つかりません。話者一覧を更新してください")
            return delegate_id

        additions = query.get("irodori_additional_speakers")
        if additions is not None:
            if not isinstance(additions, list) or len(additions) > 3:
                raise ValueError("追加話者は最大3人までです")
            translated = []
            for entry in additions:
                if not isinstance(entry, dict):
                    raise ValueError("追加話者の指定が正しくありません")
                translated.append({**entry, "style_id": delegate_style_id(entry.get("style_id"))})
            query["irodori_additional_speakers"] = translated
        else:
            secondary_style_id = query.get("irodori_secondary_speaker_style_id")
            if secondary_style_id is not None:
                query["irodori_secondary_speaker_style_id"] = delegate_style_id(secondary_style_id)
        pdd_steps = self.model_info().get("pddSteps")
        line_steps = int(pdd_steps) if pdd_steps else self._line_steps(query)
        line_schedule = self._line_schedule(query)
        line_seconds = self._line_seconds(query)
        is_v5 = getattr(self.delegate, "model_generation", "v4") == "v5"
        query.update(irodori_steps=line_steps,
                     irodori_seconds=line_seconds,
                     irodori_cfg_text=self._line_cfg(query, "irodori_cfg_text", 3.0),
                     irodori_cfg_speaker=self._line_cfg(query, "irodori_cfg_speaker", 5.0 if is_v5 else 3.0),
                     irodori_cfg_caption=self._line_cfg(query, "irodori_cfg_caption", 3.0),
                     irodori_cfg_range=self._line_cfg_range(query, default=(1.0 if is_v5 else 0.75)),
                     irodori_schedule=line_schedule,
                     irodori_sway_coeff=float(self.settings["sway_coeff"]))
        if "irodori_seed" not in query:
            query["irodori_seed"] = self.settings["seed"]
        if not self.settings.get("blockwise", False):
            # 「前のセリフから続けて生成」がオフなら、前のセリフの音声は使わない
            query.pop("irodori_context_audio", None)
        if not (self.settings.get("blockwise", False) and self.settings.get("blockwise_lookahead", False)):
            # 「次のセリフも読んで生成」がオフなら、次のセリフの文は使わない
            query.pop("irodori_next_text", None)
        self.delegate.token_split_threshold = self.settings.get(
            "token_split_threshold", DEFAULT_TOKEN_SPLIT_THRESHOLD)
        self.delegate.token_split_bunsetsu = bool(self.settings.get("token_split_bunsetsu", False))
        # 他の TTS の演技タグ（[laughing] など）を絵文字にするか（acting_tags.py）
        self.delegate.acting_tags = bool(self.settings.get("acting_tags", True))
        return name, sid

    def _synthesize(self, query, speaker_id):
        if True:
            if speaker_id not in self.id_to_name:
                raise ValueError("話者が見つかりません。話者一覧を更新してください")
            if self.delegate is None:
                try:
                    self.delegate = self._build_delegate()
                except Exception:
                    self._set_progress("error", 100, active=False)
                    raise
            self._set_progress("generating audio", 76)
            name, sid = self._prepare_line(query, speaker_id)
            graph_before = self._cuda_graph_counters()
            started = time.perf_counter()
            try:
                result = self.delegate.synthesize(query, sid)
            except Exception:
                self._set_progress("error", 100, active=False)
                raise
            self._report_synthesis(name, query, result, started, graph_before=graph_before)
        self._set_progress("complete", 100, active=False)
        return result

    # ---- CUDA Graph のウォーミングアップ ----
    def _warmup_support(self):
        """(使えるか, 使えない理由)。CUDA Graph を使っている TensorRT 版と、CUDA の v5 が対象。"""
        delegate = self.delegate
        if delegate is None:
            return False, "モデルの読み込み前"
        backend = getattr(getattr(delegate, "tts", None), "backend", None)
        graphs = getattr(backend, "graphs", None)
        if graphs is None:
            return False, "このバックエンドでは使わない（TensorRT 版と、CUDA の v5 のみ）"
        if not graphs:
            return False, "CUDA Graph を使っていない（省VRAM など）"
        if self.speaker_train.running():
            return False, "話者学習中"
        return True, None

    def _graphs(self):
        backend = getattr(getattr(self.delegate, "tts", None), "backend", None)
        return getattr(backend, "graphs", None) or {}

    def _graph_captures(self):
        return sum(int(getattr(w, "captures", 0)) for w in self._graphs().values())

    def _context_kv_recorded(self, key):
        """その形の文脈 K/V のグラフが記録済みか（話者ごとに変わるのはここだけ）。"""
        wrap = self._graphs().get("context_kv")
        return wrap is not None and key in getattr(wrap, "graphs", {})

    def _warmup_continuation(self):
        return (bool(self.settings.get("blockwise", False))
                and bool(getattr(self.delegate, "supports_prefix", False)))

    def warmup_status(self):
        supported, reason = self._warmup_support()
        # 待てば始められる理由（読み込みが済めば・学習が終われば）。それ以外はこのバックエンドでは使えない
        waiting = reason in ("モデルの読み込み前", "話者学習中")
        return dict(self.warmup.status(), supported=supported, reason=reason, waiting=waiting,
                    autoEnabled=bool(self.settings.get("auto_warmup", True)),
                    loadId=getattr(self, "load_serial", 0))

    def warmup_start(self, payload):
        """{"speakers": [style_id, ...], "auto": bool} の話者で、済んでいない段を始める。"""
        payload = payload if isinstance(payload, dict) else {}
        auto = bool(payload.get("auto", False))
        status = self.warmup_status()
        if auto and not status["autoEnabled"]:
            return dict(status, started=False, skipped="自動ウォーミングアップはオフ")
        if not status["supported"]:
            return dict(status, started=False, skipped=status["reason"])
        raw = payload.get("speakers") or []
        if not isinstance(raw, list):
            raise ValueError("speakers は話者 ID の配列で指定してください")
        speakers, seen = [], set()
        for style_id in raw:
            if isinstance(style_id, bool) or not isinstance(style_id, int) or style_id in seen:
                continue
            if style_id not in self.id_to_name:
                continue
            seen.add(style_id)
            speakers.append((style_id, self.id_to_name[style_id] or "話者なし"))
        if not speakers:
            return dict(status, started=False, skipped="ウォーミングアップする話者がいません")
        steps = warmup_mod.plan_steps(speakers, self._warmup_continuation())
        # id(delegate) だと、作り直したモデルが同じ番地に来たとき「済み」と取り違える
        scope = (getattr(self, "load_serial", 0), self.settings.get("token_split_threshold"),
                 bool(self.settings.get("token_split_bunsetsu", False)))
        started = self.warmup.start(scope, steps, self._warmup_step, auto=auto,
                                    log=lambda message: console_ui.stage(message),
                                    has_graph=self._context_kv_recorded,
                                    vram_mb=self._warmup_vram_mb)
        return dict(self.warmup_status(), started=started)

    def _cancel_warmup(self, reason="preempted"):
        """合成・設定の変更・モデルを外すときに、ウォーミングアップを段の合間で止める。"""
        job = getattr(self, "warmup", None)
        if job is not None:
            job.cancel(reason)

    def warmup_cancel(self, _payload=None):
        self.warmup.cancel("cancelled")
        return self.warmup_status()

    def _warmup_vram_mb(self):
        """エンジン（PyTorch）が確保している VRAM（MB）。使い終わった一時的な分は返してから測るので、
        前後の差は記録したグラフ（とその置き場）の分になる。"""
        torch = sys.modules.get("torch")
        if torch is None or not torch.cuda.is_available():
            return None
        with self.operation_lock:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            return torch.cuda.memory_reserved() / 2**20

    def _warmup_step(self, step, context_wav):
        """1 段分を合成する。(音声, 新しく記録した数, 文脈 K/V の形の鍵)。止められていたら (None, 0, None)。"""
        with self.operation_lock:
            if self.warmup.cancelled() or self.delegate is None:
                return None, 0, None
            text = warmup_mod.text_of(step.text_key)
            query = {
                "accent_phrases": [], "speedScale": 1.0, "pitchScale": 0.0, "intonationScale": 1.0,
                "volumeScale": 1.0, "prePhonemeLength": 0.1, "postPhonemeLength": 0.1,
                "outputSamplingRate": 48000, "outputStereo": False,
                "kana": text, "irodori_text": text,
                # グラフの形はステップ数によらない。4 ステップなら CFG あり・なしの両方の DiT を通る
                "irodori_steps": min(4, int(self.settings.get("default_steps", DEFAULT_STEPS_RF))),
            }
            if context_wav is not None:
                query["irodori_context_audio"] = warmup_mod.wav_data_url(context_wav)
                # v5 の続き生成は前の行の文も要る（無いと続きにならず、ふつうの生成になる）
                query["irodori_prev_text"] = warmup_mod.text_of(step.context_key)
            if not self.settings.get("blockwise", False):
                query.pop("irodori_context_audio", None)
            _, sid = self._prepare_line(query, step.speaker_id)
            before = self._graph_captures()
            kv = self._graphs().get("context_kv")
            if kv is not None:
                kv.last_key = None
            self._warmup_quiet = True
            try:
                wav = self.delegate.synthesize(query, sid)
            finally:
                self._warmup_quiet = False
            return wav, self._graph_captures() - before, getattr(kv, "last_key", None)

    def storage_status(self):
        """ダウンロード済みモデルと TensorRT キャッシュの一覧。"""
        # 生成・読み込み・変換中は operation_lock が取られている。
        busy = not self.operation_lock.acquire(blocking=False)
        if not busy:
            self.operation_lock.release()
        with self.state_lock:
            selected = str(self.settings.get("model", ""))
            loaded = self.delegate is not None
            checkpoint = self._active_checkpoint if loaded else None
            plan = self._active_plan if loaded else None
        if checkpoint is None:
            # 未読み込みでも、選択中のローカルモデルは消させない。
            checkpoint = self._resolve_local_model(selected)
        codec_plan = os.environ.get("IRODORI_TRT_CODEC_PLAN") if plan is not None else None
        return self.storage.scan(
            selected_model=selected, active_checkpoint=checkpoint, active_plan=plan,
            active_codec_plan=Path(codec_plan) if codec_plan else None,
            asr_loaded=bool(self.timeline_reader.status().get("loaded")), busy=busy)

    def storage_delete(self, payload):
        ids = payload.get("ids") if isinstance(payload, dict) else None
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids) or not ids:
            raise ValueError("削除する項目を指定してください")
        if not self.operation_lock.acquire(blocking=False):
            raise RuntimeError("生成やモデルの読み込み中です。終わってから削除してください")
        try:
            # 使用中かどうかを削除直前の状態で判定し直す（RLock なので再取得できる）。
            self.storage_status()
            try:
                freed = self.storage.delete(ids)
                print(f"[irodori] storage: deleted {len(ids)} item(s), {freed} bytes", flush=True)
            finally:
                # 削除したモデルは「未ダウンロード」として判定し直す。
                with self.state_lock:
                    self._model_info_cache.clear()
        finally:
            self.operation_lock.release()
        return dict(self.storage_status(), freedBytes=freed)

    # ------------------------------------------------------------ 話者学習
    def speaker_train_options(self):
        return self.speaker_train.options()

    def speaker_train_status(self):
        return self.speaker_train.status()

    def speaker_train_start(self, payload):
        def before_start(device):
            # GPU で学習するときは、合成用のモデルを下ろして VRAM を空ける（次の合成でまた読み込む）
            if device == "cpu":
                return
            if self.close(timeout=30):
                self._runtime_log("[speaker-train] 学習のため合成用のモデルを解放しました")
        return self.speaker_train.start(payload, before_start=before_start)

    def speaker_train_cancel(self, _payload=None):
        return self.speaker_train.cancel()

    def speaker_train_stop(self, _payload=None):
        return self.speaker_train.stop()

    def speaker_train_record(self, name):
        return self.speaker_train.record(name)

    def pick_folder(self, payload):
        import speaker_train_job
        initial = payload.get("initial", "") if isinstance(payload, dict) else ""
        return speaker_train_job.pick_folder(initial if isinstance(initial, str) else "")

    def _speaker_train_finished(self, state):
        if state.get("state") == "done":
            self.refresh()

    def close(self, timeout=None):
        """モデルを解放する。timeout 秒以内に生成・読み込みが終わらなければ False。"""
        if not self.operation_lock.acquire(timeout=-1 if timeout is None else timeout):
            return False
        try:
            self._close_locked()
        finally:
            self.operation_lock.release()
        return True

    def _close_locked(self):
        self._cancel_warmup()
        with self.state_lock:
            delegate = self.delegate
            self.delegate = None
            self._active_checkpoint = None
            self._active_plan = None
        if delegate is not None:
            try:
                delegate.tts.close()
            finally:
                delegate = None
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()


class EditorHandler(Handler):
    # エディタが数秒ごとに読む口。アクセスログに出すと埋まるので出さない
    QUIET_PATHS = ("/irodori/warmup",)

    def log_message(self, fmt, *args):
        message = fmt % args
        request = message.split('"')[1] if message.count('"') >= 2 else ""
        method, _, rest = request.partition(" ")
        path = rest.split(" ", 1)[0].split("?", 1)[0]
        status = message.rsplit('" ', 1)[-1].split(" ", 1)[0] if '" ' in message else ""
        if (method in ("GET", "OPTIONS") and path in self.QUIET_PATHS
                and status.startswith("2")):
            return
        super().log_message(fmt, *args)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/irodori/backend":
            if not self._authorized():
                return self._json(403, {"detail": "invalid local origin/session"})
            # エディタが UI を出し分けるための、エンジン種別と機能の約束。
            return self._json(200, {"backend": "python", "version": "python", "compat": 2, "features": {
                "speaker_train": True, "timeline": True, "model_storage": True, "model_switch": True,
                "warmup": True}})
        if path == "/irodori/mix/speakers":
            if not self._authorized():
                return self._json(403, {"detail": "invalid local origin/session"})
            return self._json(200, self.adapter.mix_speakers())
        if path == "/irodori/mix/recipes":
            if not self._authorized():
                return self._json(403, {"detail": "invalid local origin/session"})
            return self._json(200, self.adapter.mix_recipes())
        if path in ("/irodori/voices", "/irodori/voices/audio", "/irodori/voices/icon"):
            if not self._authorized():
                return self._json(403, {"detail": "invalid local origin/session"})
            try:
                if path == "/irodori/voices":
                    return self._json(200, self.adapter.voice_list())
                voice_id = parse_qs(urlparse(self.path).query).get("id", [""])[0]
                if path.endswith("/audio"):
                    return self._send(200, self.adapter.voices.audio(voice_id), "audio/wav")
                icon = self.adapter.voices.icon(voice_id)
                if icon is None:
                    return self._json(404, {"detail": "icon not found"})
                return self._send(200, icon, "image/png")
            except (ValueError, FileNotFoundError) as exc:
                return self._json(404, {"detail": str(exc)})
        if path in ("/irodori/tachie", "/irodori/tachie/psd"):
            if not self._authorized():
                return self._json(403, {"detail": "invalid local origin/session"})
            try:
                parsed_q = parse_qs(urlparse(self.path).query)
                source = self.adapter.tachie_source(parsed_q.get("speaker", [""])[0])
                if path == "/irodori/tachie":
                    return self._json(200, tachie_store.describe(source))
                psd = tachie_store.find_psd(source)
                if psd is None:
                    return self._json(404, {"detail": "PSD の立ち絵がありません"})
                stat = psd.stat()
                version = f"{stat.st_mtime_ns}-{stat.st_size}"
                etag = f'"{version}"'
                if self.headers.get("If-None-Match") == etag:
                    self.send_response(304)
                    origin = self.headers.get("Origin")
                    self.send_header("Vary", "Origin")
                    if origin in ALLOWED_ORIGINS or self._compat_origin():
                        self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("ETag", etag)
                    self.end_headers()
                    return None
                self.send_response(200)
                origin = self.headers.get("Origin")
                self.send_header("Vary", "Origin")
                if origin in ALLOWED_ORIGINS or self._compat_origin():
                    self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Content-Type", "image/vnd.adobe.photoshop")
                self.send_header("Content-Length", str(stat.st_size))
                self.send_header("ETag", etag)
                if parsed_q.get("v", [""])[0] == version:
                    self.send_header("Cache-Control", "private, max-age=31536000, immutable")
                else:
                    self.send_header("Cache-Control", "private, no-cache")
                self.end_headers()
                with psd.open("rb") as fh:
                    shutil.copyfileobj(fh, self.wfile, length=1 << 20)
                return None
            except FileNotFoundError as exc:
                return self._json(404, {"detail": str(exc)})
        if path in ("/irodori/speaker-train", "/irodori/speaker-train/options", "/irodori/speaker-train/record"):
            if not self._authorized():
                return self._json(403, {"detail": "invalid local origin/session"})
            try:
                if path.endswith("/options"):
                    return self._json(200, self.adapter.speaker_train_options())
                if path.endswith("/record"):
                    name = parse_qs(urlparse(self.path).query).get("name", [""])[0]
                    return self._json(200, self.adapter.speaker_train_record(name))
                return self._json(200, self.adapter.speaker_train_status())
            except (ValueError, FileNotFoundError) as exc:
                return self._json(404, {"detail": str(exc)})
            except Exception as exc:
                return self._json(500, {"detail": str(exc)})
        if path == "/irodori/settings":
            if not self._authorized():
                return self._json(403, {"detail": "invalid local origin/session"})
            self._json(200, self.adapter.status())
        elif path == "/irodori/warmup":
            if not self._authorized():
                return self._json(403, {"detail": "invalid local origin/session"})
            self._json(200, self.adapter.warmup_status())
        elif path == "/irodori/timings":
            if not self._authorized():
                return self._json(403, {"detail": "invalid local origin/session"})
            self._json(200, self.adapter.timings())
        elif path == "/irodori/storage":
            if not self._authorized():
                return self._json(403, {"detail": "invalid local origin/session"})
            try:
                self._json(200, self.adapter.storage_status())
            except Exception as exc:
                self._json(500, {"detail": str(exc)})
        elif path == "/irodori/timeline":
            if not self._authorized():
                return self._json(403, {"detail": "invalid local origin/session"})
            # GET でも使えるように（デバッグ用に ?text= と ?wav= は無し）
            try:
                self._json(200, self.adapter.asr_timeline({"text": parse_qs(urlparse(self.path).query).get("text", [""])[0]}))
            except KeyError as exc:
                self._json(409, {"detail": str(exc)})
            except ValueError as exc:
                self._json(400, {"detail": str(exc)})
            except Exception as exc:
                self._json(500, {"detail": str(exc)})
        else:
            super().do_GET()

    def _tachie_upload(self):
        """PSD（か PSD の入った ZIP）を、そのままの本文で受け取る。JSON にすると大きな PSD で重くなる。"""
        query = parse_qs(urlparse(self.path).query)
        try:
            source = self.adapter.tachie_source(query.get("speaker", [""])[0])
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                raise ValueError("ファイルが空です")
            if length > tachie_store.MAX_UPLOAD_BYTES:
                return self._json(413, {"detail": "ファイルが大きすぎます（512MB まで）"})
            handle = tempfile.NamedTemporaryFile(dir=source.parent, prefix=".tachie-", suffix=".partial", delete=False)
            uploaded = Path(handle.name)
            try:
                self._body_taken = True
                prev_timeout = self.connection.gettimeout()
                self.connection.settimeout(60.0)
                try:
                    with handle:
                        while length > 0 and (chunk := self.rfile.read(min(1 << 20, length))):
                            handle.write(chunk)
                            length -= len(chunk)
                finally:
                    self.connection.settimeout(prev_timeout)
                if length:
                    raise ValueError("ファイルを最後まで受け取れませんでした")
                result = tachie_store.install(source, uploaded, query.get("name", [""])[0],
                                              query.get("entry", [None])[0])
                if "choices" not in result:  # 前の絵から切り抜いたアイコンは消えている
                    self.adapter.refresh_icon(query["speaker"][0])
            finally:
                uploaded.unlink(missing_ok=True)
            return self._json(200, result)
        except FileNotFoundError as exc:
            return self._json(404, {"detail": str(exc)})
        except ValueError as exc:
            return self._json(400, {"detail": str(exc)})
        except OSError as exc:
            return self._json(500, {"detail": f"立ち絵を保存できませんでした: {exc}"})

    def do_POST(self):
        if not self._authorized():
            return self._json(403, {"detail": "invalid local origin/session"})
        path = urlparse(self.path).path
        if path == "/irodori/tachie/psd":
            return self._tachie_upload()
        voice_actions = {"/irodori/line-mix/save": self.adapter.line_mix_save,
                         "/irodori/voices/save": self.adapter.voice_save,
                         "/irodori/voices/update": self.adapter.voice_update,
                         "/irodori/voices/delete": self.adapter.voice_delete,
                         "/irodori/tachie/save": self.adapter.tachie_save,
                         "/irodori/tachie/icon": self.adapter.tachie_icon,
                         "/irodori/tachie/delete": self.adapter.tachie_delete}
        action = voice_actions.get(path)
        if action is not None:
            try:
                return self._json(200, action(self._body_json()))
            except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
                return self._json(400, {"detail": str(exc)})
            except Exception as exc:
                return self._json(500, {"detail": str(exc)})
        train_actions = {"/irodori/speaker-train/start": self.adapter.speaker_train_start,
                         "/irodori/speaker-train/cancel": self.adapter.speaker_train_cancel,
                         "/irodori/speaker-train/stop": self.adapter.speaker_train_stop,
                         "/irodori/pick-folder": self.adapter.pick_folder,
                         "/irodori/warmup": self.adapter.warmup_start,
                         "/irodori/warmup/cancel": self.adapter.warmup_cancel}
        action = train_actions.get(path)
        if action is not None:
            try:
                return self._json(200, action(self._body_json()))
            except (ValueError, TypeError) as exc:
                return self._json(400, {"detail": str(exc)})
            except RuntimeError as exc:
                return self._json(409, {"detail": str(exc)})
            except Exception as exc:
                return self._json(500, {"detail": str(exc)})
        if path in ("/irodori/mix/preview", "/irodori/mix/save"):
            try:
                payload = self._body_json()
                if path.endswith("/preview"):
                    return self._send(200, self.adapter.mix_preview(payload), "audio/wav")
                return self._json(200, self.adapter.mix_save(payload))
            except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
                return self._json(400, {"detail": str(exc)})
            except Exception as exc:
                return self._json(500, {"detail": str(exc)})
        if path == "/irodori/timeline":
            try:
                return self._json(200, self.adapter.asr_timeline(self._body_json()))
            except KeyError as exc:
                return self._json(409, {"detail": str(exc)})
            except ValueError as exc:
                return self._json(400, {"detail": str(exc)})
            except Exception as exc:
                return self._json(500, {"detail": str(exc)})
        if path == "/irodori/storage/delete":
            try:
                return self._json(200, self.adapter.storage_delete(self._body_json()))
            except ValueError as exc:
                return self._json(400, {"detail": str(exc)})
            except RuntimeError as exc:
                return self._json(409, {"detail": str(exc)})
            except Exception as exc:
                return self._json(500, {"detail": str(exc)})
        if path == "/irodori/shutdown":
            # The server is bound to loopback, but keep this endpoint explicitly
            # local-only in case the bind configuration is changed later.
            if self.client_address[0] not in ("127.0.0.1", "::1", "localhost"):
                return self._json(403, {"detail": "shutdown is local-only"})
            self._json(200, {"shutdown": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if path in ("/irodori/open-models", "/irodori/open-speakers"):
            folder = MODEL_DIR if path.endswith("open-models") else SPEAKER_DIR
            try:
                folder.mkdir(exist_ok=True)
                open_folder(folder)
                return self._json(200, {"opened": str(folder)})
            except OSError as exc:
                return self._json(500, {"detail": str(exc)})
        if urlparse(self.path).path != "/irodori/settings":
            return super().do_POST()
        try:
            self._json(200, self.adapter.configure(self._body_json()))
        except (ValueError, KeyError, TypeError) as exc:
            self._json(400, {"detail": str(exc)})
        except Exception as exc:
            self._json(500, {"detail": str(exc)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost"])
    parser.add_argument("--port", default=50125, type=int)
    parser.add_argument("--use_gpu", action="store_true")
    args = parser.parse_args()
    # TensorRT 変換や Radeon の作業プロセスを、エンジンの終了（強制終了も含む）と一緒に止める。
    tie_children_to_this_process()
    for key, folder in dict(IRODORI_RUNTIME_DIR="runtime", IRODORI_HF_HOME=".cache/huggingface",
                            IRODORI_CACHE_DIR=".cache/irodori-tts-cache").items():
        os.environ.setdefault(key, str(REPO_ROOT / folder))
    os.environ.setdefault("IRODORI_EMBED_DIR", str(SPEAKER_DIR))
    os.environ.pop("IRODORI_BACKEND", None)
    EditorHandler.adapter = EditorAdapter()
    server = ThreadingHTTPServer((args.host, args.port), EditorHandler)
    if os.environ.get("IRODORI_NO_PREWARM") == "1":
        print("[irodori] prewarm skipped (IRODORI_NO_PREWARM=1)", flush=True)
    else:
        EditorHandler.adapter.schedule_prewarm()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        # 先読み（モデルのダウンロードや TensorRT 変換）が operation_lock を握った
        # ままだと、/irodori/shutdown 後もプロセスが終わらない。待ち切れなければ
        # 解放を諦めて終了する（先読みスレッドは daemon なので一緒に止まる）。
        if not EditorHandler.adapter.close(timeout=5):
            print("[irodori] shutdown: model work still running; exiting without unloading",
                  flush=True)
