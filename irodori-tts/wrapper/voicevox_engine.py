"""VOICEVOX Engine compatible HTTP adapter for Irodori-TTS.

The official VOICEVOX editor talks to an engine through a small HTTP API.
This adapter exposes the endpoints the editor needs while keeping Irodori's
speaker cassette and backend selection in the resident process.

Run one process per backend/port, for example::

    python wrapper/voicevox_engine.py --backend cpu --port 50021
    python wrapper/voicevox_engine.py --backend cuda --port 50022
    python wrapper/voicevox_engine.py --backend trt --port 50023

Radeon uses the resident DirectML worker when the benchmark environment and
ONNX codec are available on this machine.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import hashlib
import math
import mimetypes
import os
import re
import struct
import sys
import tempfile
import threading
import uuid
import base64
import binascii
import secrets
import time
import zipfile
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tts_cli import IrodoriTTS, resolve_embed_dirs  # noqa: E402
from reading_dictionary import (ENGLISH_READINGS, ENGLISH_SPACINGS, KANA_STYLES,
                                READING_DICTIONARY, make_word)
from process_job import tie_children_to_this_process  # noqa: E402
from synthesis_queue import ClientGone, QueueFull, SynthesisQueue, connection_closed  # noqa: E402
from length_check import LENGTH_CHECKS
from token_split import (DEFAULT_TOKEN_SPLIT_THRESHOLD, TOKEN_SPLITS, active_threshold,
                         describe_tokens, encode_notation, threshold_value, token_split_applies,
                         v5_list_applies)
from text_cleanup import clean_pasted_text
from output_format import DEFAULT_RATE, OUTPUT_QUERY_FIELDS, OutputFormat, wav_header
import presets as preset_store
from presets import PresetNotFound, PresetStore
import console_ui  # noqa: E402
from context_latents import (ContextLatentStore, context_latent, decode_data_url, new_pcm_hasher, pcm_digest,  # noqa: E402
                             trailing_silence_seconds)
from third_party_licenses import dependency_licenses
from speaker_catalog import blink_thumbnail_for, credit_for, display_name_for, policy_for, mouth_open_thumbnail_for, mouth_parts_for, portrait_for, speaker_catalog, _fallback_icon  # noqa: E402


ENGINE_VERSION = "0.2.1"
# /version で返す版。ほかのソフトはこれで「使える VOICEVOX か」を判断する（0.20.0 以上を求めるものがある）ので、
# 合わせている VOICEVOX ENGINE の版を返す。kataribe の版は /engine_manifest の irodori_engine_version。
VOICEVOX_COMPAT_VERSION = "0.27.0"
ENGINE_UUID_NAMESPACE = uuid.UUID("1d9f9d29-5a2a-4a4d-81e9-bb5f78a89d4b")
DEFAULT_SPEAKER_NAME = "tsukuyomi"
MAX_BODY_BYTES = 64 * 1024 * 1024  # 続き生成では前のセリフの音声（最大 40MB の WAV を base64 で）が付く
# /connect_waves は全セリフの WAV を base64 で受けるので、長い作品でも通るよう大きくとる。
MAX_CONNECT_BODY_BYTES = 1024 * 1024 * 1024


def _connect_waves(waves) -> bytes:
    """base64 の WAV を並べた配列を、1本の 16bit WAV につなげる。"""
    import io
    from context_latents import _plain_pcm16_span

    if not isinstance(waves, list) or not waves:
        raise ValueError("WAV の配列が必要です")
    rate = None
    channels = 1
    pcm_chunks: list[bytes] = []
    float_parts = []
    all_plain_pcm16 = True
    for i in range(len(waves)):
        item = waves[i]
        waves[i] = None  # Free base64 strings as we go to keep peak RAM low.
        if not isinstance(item, str):
            raise ValueError("WAV は base64 の文字列で指定してください")
        try:
            raw = base64.b64decode(item, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError(f"WAV を読めません: {exc}") from exc
        span = _plain_pcm16_span(raw) if all_plain_pcm16 else None
        if span is not None:
            sample_count, file_rate = span
            if rate is None:
                rate, channels = file_rate, 1
            elif file_rate != rate or channels != 1:
                raise ValueError("サンプリングレートかチャンネル数が揃っていません")
            pcm_chunks.append(raw[44 : 44 + sample_count * 2])
            continue
        if all_plain_pcm16 and pcm_chunks:
            import numpy as np
            all_plain_pcm16 = False
            for chunk in pcm_chunks:
                float_parts.append((np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0).reshape(-1, 1))
            pcm_chunks.clear()
        else:
            all_plain_pcm16 = False
        import soundfile as sf
        try:
            data, file_rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"WAV を読めません: {exc}") from exc
        if rate is None:
            rate, channels = file_rate, data.shape[1]
        elif file_rate != rate or data.shape[1] != channels:
            raise ValueError("サンプリングレートかチャンネル数が揃っていません")
        float_parts.append(data)
    if all_plain_pcm16:
        total = sum(len(c) for c in pcm_chunks)
        buf = bytearray(44 + total)
        buf[:44] = wav_header(rate, 1, total)
        offset = 44
        for chunk in pcm_chunks:
            buf[offset : offset + len(chunk)] = chunk
            offset += len(chunk)
        return bytes(buf)
    import numpy as np
    import soundfile as sf
    out = io.BytesIO()
    sf.write(out, np.concatenate(float_parts), rate, format="WAV", subtype="PCM_16")
    return out.getvalue()
# 30秒前後の日本語音声（目安180〜240文字）を収めつつ、
# DirectMLワーカーのメモリ使用量が急増する長文を防ぐ。
MAX_TEXT_CHARS = 256
# v5 モデルは最大 60 秒（max_text_len=1024）まで 1 パスで生成できる。超える行は分けて作る（long_text.py）。
MAX_TEXT_CHARS_V5 = 1024
SESSION_TOKEN = secrets.token_urlsafe(32)
ALLOWED_ORIGINS = frozenset({
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "app://.",
    "file://",
})
# VOICEVOX ENGINE の既定（localapps）と同じ範囲。VOICEVOX 互換の入口だけを、トークンなしで使わせる。
LOCAL_ORIGIN = re.compile(r"[a-zA-Z+\-.]+://(([^/]+\.)?localhost|127\.0\.0\.1|\[::1\])(:[0-9]+)?")
EXTENSION_ORIGINS = ("chrome-extension://", "moz-extension://", "ms-browser-extension://",
                     "safari-extension://", "safari-web-extension://")
# A valid 1x1 PNG keeps the official editor's character cards lightweight.
TINY_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAF"
    "gAI/7jS7WQAAAABJRU5ErkJggg=="
)


def _speaker_list_payload(speakers: list[dict]) -> list[dict]:
    """Build the lightweight ``/speakers`` response.

    Portraits and icons belong to ``/speaker_info``.  Sending them in this
    list made the initial response grow by one base64 image per speaker (and
    then sent the same data again from ``/speaker_info``), which is prohibitive
    for large local speaker collections.
    """
    fields = (
        "name",
        "speaker_uuid",
        "styles",
        "version",
        "supported_features",
        "irodori_folder",
        "irodori_speaker_generation",
        "irodori_generation_match",
    )
    return [
        {field: speaker[field] for field in fields if field in speaker}
        for speaker in speakers
    ]


def _speaker_resource_index(speakers: list[dict]) -> dict[str, str]:
    """Index unique base64 resources once when the speaker catalog is built."""
    resources: dict[str, str] = {}
    digests_by_value: dict[str, str] = {}
    for speaker in speakers:
        values = [
            speaker.get("icon"),
            speaker.get("portrait"),
            speaker.get("mouth_open"),
            speaker.get("blink"),
        ]
        mouth_parts = speaker.get("mouth_parts")
        if isinstance(mouth_parts, dict):
            values.extend(mouth_parts.values())
        for value in values:
            if not isinstance(value, str):
                continue
            digest = digests_by_value.get(value)
            if digest is None:
                digest = hashlib.sha256(value.encode("ascii")).hexdigest()
                digests_by_value[value] = digest
            resources.setdefault(digest, value)
    return resources


def _speaker_uuid_index(speakers: list[dict]) -> dict[str, dict]:
    """Index speaker records so /speaker_info stays fast for large libraries."""
    index = {}
    for speaker in speakers:
        speaker_uuid = speaker.get("speaker_uuid")
        if isinstance(speaker_uuid, str):
            index.setdefault(speaker_uuid, speaker)
    return index


class RequestBodyError(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class RequestValidationError(ValueError):
    """Invalid request parameters, reported like VOICEVOX (FastAPI) as HTTP 422.

    ``errors`` uses the FastAPI shape ``{"type", "loc", "msg", "input"}`` so that
    VOICEVOX clients that already understand 422 responses can read it as is.
    """

    def __init__(self, errors: list[dict]):
        super().__init__("; ".join(error["msg"] for error in errors))
        self.errors = errors


def _field_error(loc: list, msg: str, kind: str, value=None) -> dict:
    return {"type": kind, "loc": loc, "msg": msg, "input": value}


# 話速。0 などを受け付けると、何も言わずに極端に長い音声が返るため範囲を決める。
SPEED_SCALE_MIN = 0.25
SPEED_SCALE_MAX = 4.0

_STRENGTH = {"type": "number", "minimum": 0.0, "maximum": 1.0}

# モデルの世代で既定が違う値。v5 は本家の既定（cfg_scale_speaker=5.0, cfg_min_t=0.5）で、英語をそのまま読める。
DEFAULT_CFG_SPEAKER = 3.0
DEFAULT_CFG_SPEAKER_V5 = 5.0
DEFAULT_CFG_RANGE = 0.75
DEFAULT_CFG_RANGE_V5 = 1.0
DEFAULT_ENGLISH_READING = "katakana"
DEFAULT_ENGLISH_READING_V5 = "off"


def _by_model(v4, v5) -> dict:
    """モデルで既定が変わる項目の仕様。1 つの値に決まらないので default は書かない（default を書くと、
    仕様から作ったクライアントがその値をいつも送り、もう一方のモデルで既定と違う音声になる）。"""
    return {"x-irodori-default-by-model": {"v4": v4, "v5": v5}}


# 音声クエリで受け付ける Irodori 拡張フィールド。入力チェック（_validate_query）と
# /openapi.json の両方がこの表を参照するので、仕様と実装がずれない。
IRODORI_QUERY_FIELDS: dict[str, dict] = {
    "irodori_text": {
        "type": "string",
        "description": "元の文章。合成時に読み辞書を再適用する。省略時は kana を使う",
    },
    "irodori_seed": {
        # ランタイムがランダム時に選ぶシード（secrets.randbits(63)）と同じ範囲。
        # ログに出たシードをそのまま渡して再現できるようにしつつ、負の値や
        # torch が受け取れない大きさ（Overflow の 400）は入口で 422 にする。
        "type": "integer", "nullable": True, "default": 4763674,
        "minimum": 0, "maximum": 2**63 - 1,
        "description": "シード（0〜2^63-1）。null でランダム。省略時はエディタの共通設定 seed（初期値 4763674）",
    },
    "irodori_steps": {
        "type": "integer", "minimum": 1, "maximum": 80,
        "description": "ステップ数。省略時はエディタの共通設定 default_steps（初期値 8。MeanFlow も同じ）。"
                       "PDD モデルでは指定によらずモデルのステップ数（2 か 4）",
    },
    "irodori_schedule": {
        "type": "string", "enum": ["sway", "linear"], "default": "sway",
        "description": "ステップの刻み方。MeanFlow モデルでは無視される",
    },
    "irodori_seconds": {
        "type": "number", "nullable": True, "minimum": 0.1, "maximum": 60.0,
        "description": "音声長（秒）。null で自動",
    },
    "irodori_caption": {
        "type": "string", "nullable": True, "maxLength": 2000,
        "description": "場面・話し方・感情などの指示（v5 では話者あり・MeanFlow 時は style_caption、話者なし時は voice_caption として解釈）",
    },
    "irodori_voice_caption": {
        "type": "string", "nullable": True, "maxLength": 2000,
        "description": "[v5] 声質の指示（話者・音声参照とは併用不可。MeanFlow では無効）",
    },
    "irodori_style_caption": {
        "type": "string", "nullable": True, "maxLength": 2000,
        "description": "[v5] 話し方・感情・場面の指示（任意の話者・声質キャプションと併用可能）",
    },
    "irodori_caption_strength": {**_STRENGTH, "default": 1.0},
    "irodori_reference_strength": {**_STRENGTH, "default": 1.0},
    "irodori_speaker_strength": {**_STRENGTH, "default": 1.0},
    "irodori_cfg_text": {
        "type": "number", "minimum": 0.0, "maximum": 20.0, "default": 3.0,
        "description": "MeanFlow モデルでは無視される",
    },
    "irodori_cfg_caption": {
        "type": "number", "minimum": 0.0, "maximum": 20.0, "default": 3.0,
        "description": "MeanFlow モデルでは無視される",
    },
    "irodori_cfg_voice": {
        "type": "number", "minimum": 0.0, "maximum": 20.0, "default": 3.0,
        "description": "[v5] 声質キャプションの CFG。MeanFlow モデルでは無視される",
    },
    "irodori_cfg_style": {
        "type": "number", "minimum": 0.0, "maximum": 20.0, "default": 5.0,
        "description": "[v5] スタイルキャプションの CFG。MeanFlow モデルでは無視される",
    },
    "irodori_cfg_tag": {
        "type": "number", "minimum": 0.0, "maximum": 20.0, "default": 5.0,
        "description": "[v5] インライン演技タグ（[...] / <...>）の CFG。MeanFlow モデルでは無視される",
    },
    "irodori_cfg_min_t_voice": {
        "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.7,
        "description": "[v5] 声質キャプション CFG をかける下限 t",
    },
    "irodori_cfg_min_t_style": {
        "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.7,
        "description": "[v5] スタイルキャプション CFG をかける下限 t",
    },
    "irodori_cfg_min_t_tag": {
        "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.7,
        "description": "[v5] タグ CFG をかける下限 t",
    },
    "irodori_cfg_speaker": {
        "type": "number", "minimum": 0.0, "maximum": 20.0,
        **_by_model(DEFAULT_CFG_SPEAKER, DEFAULT_CFG_SPEAKER_V5),
        "description": "省略時は選択中のモデルで変わる（v4 系は 3、v5 は 5）。v4 系では、前のセリフの続きとして作る行"
                       "（irodori_context_audio が使われたとき）は、3 なら 2 にする（3 以外を指定すればその値）。"
                       "MeanFlow・PDD モデルでは無視される",
    },
    "irodori_cfg_range": {
        "type": "number", "minimum": 0.0, "maximum": 1.0,
        **_by_model(DEFAULT_CFG_RANGE, DEFAULT_CFG_RANGE_V5),
        "description": "CFG をかけるステップの範囲。省略時は選択中のモデルで変わる（v4 系は 0.75、v5 は 1）。"
                       "下げるとノイズ側の数ステップだけになり、0 で CFG なし。MeanFlow・PDD モデルでは無視される",
    },
    "irodori_additional_speakers": {
        "type": "array", "nullable": True, "maxItems": 3,
        "items": {
            "type": "object", "required": ["style_id"],
            "properties": {
                "style_id": {"type": "integer"},
                "strength": {**_STRENGTH, "default": 0.5},
            },
        },
        "description": "混ぜる話者（最大3人）。音声参照とは同時に使えない",
    },
    "irodori_reference_audio": {
        "type": "object", "nullable": True, "required": ["dataUrl"],
        "properties": {
            "dataUrl": {"type": "string", "description": "data:audio/...;base64,...（最大10MB）"},
            "mime": {"type": "string"},
            "name": {"type": "string"},
        },
        "description": "話者・声質の参考音声",
    },
    "irodori_context_audio": {
        "type": "object", "nullable": True, "required": ["dataUrl"],
        "properties": {
            "dataUrl": {"type": "string", "description": "data:audio/wav;base64,...（最大10MB）"},
        },
        "description": "前のセリフの音声（このエンジンが返した WAV）。blockwise 対応モデル"
                       "（use_latent_prefix）を PyTorch か TensorRT で動かしているときだけ、その続きとして生成する。"
                       "それ以外のモデル・エンジンでは無視する",
    },
    "irodori_next_text": {
        "type": "string", "nullable": True,
        "description": "次のセリフの文（同じ話者）。blockwise 対応モデルでは「この行＋次の行」をまとめて作り、"
                       "この行の話し終わりで切って返す（行末が言い切りにならない）。それ以外のモデル・エンジンでは無視する",
    },
    "irodori_prev_text": {
        "type": "string", "nullable": True,
        "description": "前のセリフの文。blockwise 対応モデルで、前のセリフが句点などで言い切っていれば行頭の余白を長く、"
                       "言い切らず続く形（読点や句読点なし）で終わっていれば短くする。それ以外のモデル・エンジンでは無視する",
    },
    "irodori_sway_coeff": {
        "type": "number",
        "description": "エディタ経由では共通設定の値が優先される",
    },
    "irodori_english_reading": {
        "type": "string", "enum": list(ENGLISH_READINGS),
        **_by_model(DEFAULT_ENGLISH_READING, DEFAULT_ENGLISH_READING_V5),
        "description": "英単語・英文の読み（セリフごと）。省略時は選択中のモデルで変わる（v4 系は katakana、v5 は off）。off は変換しない、katakana / hiragana はその表記に変換してから合成する",
    },
    "irodori_english_spacing": {
        "type": "string", "enum": list(ENGLISH_SPACINGS), "default": "keep",
        "description": "変換した英語の前後の空白（セリフごと）。keep は残して語ごとに区切り、join は詰めてつなげて読む",
    },
    "irodori_kana_style": {
        "type": "string", "enum": list(KANA_STYLES), "default": "katakana",
        "description": "hiragana なら文中のカタカナをひらがなにして読ませる（セリフごと）",
    },
    "irodori_token_split": {
        "type": "string", "enum": list(TOKEN_SPLITS), "default": "on",
        "description": "語彙分割（セリフごと）。on なら、4文字以上で出現度が境目以下のまとまりトークン（浦和レッズ など）を使わず、細かいトークンに分けて読ませる。境目は全体の設定（token_split_threshold、既定 -13。none ならどのセリフにも当たらない）。v4 Small 系（modernbert-ja のトークナイザ）のモデルにだけ当たる。v5 には境目を当てず（分けなくても言える語が多く、分けると読みが変わる語があるため。環境変数 IRODORI_V5_TOKEN_SPLIT=1 で当てる）、1 トークンのままでは言えないと確かめた語（v5 の分け方辞書。モデルを読み込むたびに新しい版を確かめる）だけを割る",
    },
    "irodori_length_check": {
        "type": "string", "enum": list(LENGTH_CHECKS), "default": "on",
        "description": "長さの測り直し（セリフごと）。on なら、時間予測が長すぎたとき（末尾の余計な発話・ループの原因）に、"
                       "1 回目の合成の注意から読み終えた位置を測って短く作り直す。v4.1 Small 系の RF モデルのときだけ効く"
                       "（PyTorch の CUDA / CPU と、TensorRT の adaLN 版の plan。v5・MeanFlow・Large では何もしない）。"
                       "音声長（irodori_seconds）を指定したときも何もしない",
    },
    "irodori_secondary_speaker_style_id": {
        "type": "integer", "nullable": True, "deprecated": True,
        "description": "旧形式。irodori_additional_speakers を使う",
    },
    "irodori_secondary_speaker_strength": {**_STRENGTH, "deprecated": True},
}


def _snake_case(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _check_value(value, schema: dict, loc: list) -> list[dict]:
    """Check one value against a small subset of JSON Schema used above."""
    if value is None:
        return [] if schema.get("nullable") else [
            _field_error(loc, "null は指定できません", "none_forbidden", value)]
    kind = schema.get("type")
    if kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return [_field_error(loc, "整数を指定してください", "int_type", value)]
    elif kind == "number":
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            return [_field_error(loc, "数値を指定してください", "float_type", value)]
    elif kind == "boolean":
        if not isinstance(value, bool):
            return [_field_error(loc, "true か false を指定してください", "bool_type", value)]
    elif kind == "string":
        if not isinstance(value, str):
            return [_field_error(loc, "文字列を指定してください", "string_type", value)]
        if "enum" in schema and value not in schema["enum"]:
            return [_field_error(
                loc, f"{' / '.join(schema['enum'])} のいずれかを指定してください", "enum", value)]
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            return [_field_error(
                loc, f"{schema['maxLength']}文字以内にしてください", "string_too_long", None)]
    elif kind == "array":
        if not isinstance(value, list):
            return [_field_error(loc, "配列を指定してください", "list_type", value)]
        if len(value) > schema.get("maxItems", len(value)):
            return [_field_error(
                loc, f"最大{schema['maxItems']}件までです", "too_long", None)]
        errors = []
        for index, item in enumerate(value):
            errors += _check_value(item, schema["items"], [*loc, index])
        return errors
    elif kind == "object":
        if not isinstance(value, dict):
            return [_field_error(loc, "オブジェクトを指定してください", "dict_type", value)]
        errors = [
            _field_error([*loc, name], "必須です", "missing")
            for name in schema.get("required", []) if name not in value
        ]
        for name, child in schema.get("properties", {}).items():
            if name in value:
                errors += _check_value(value[name], child, [*loc, name])
        return errors
    if "minimum" in schema and not schema["minimum"] <= value <= schema["maximum"]:
        return [_field_error(
            loc, f"{schema['minimum']}〜{schema['maximum']}の範囲で指定してください",
            "range", value)]
    return []


def _validate_query(query: dict) -> None:
    """Reject invalid Irodori fields before synthesis instead of ignoring them.

    VOICEVOX clients never send ``irodori*`` keys, so unknown keys with that
    prefix are almost always a typo or a camelCase name, which would otherwise
    silently fall back to defaults.
    """
    errors = []
    for key, value in query.items():
        if not key.lower().startswith("irodori"):
            continue
        schema = IRODORI_QUERY_FIELDS.get(key)
        if schema is None:
            suggestion = _snake_case(key)
            hint = (f"。{suggestion} のことですか？"
                    if suggestion in IRODORI_QUERY_FIELDS else "")
            errors.append(_field_error(
                ["body", key], f"未知のフィールドです{hint}", "extra_forbidden", value))
            continue
        errors += _check_value(value, schema, ["body", key])
    errors += _check_value(
        query.get("speedScale", 1.0),
        {"type": "number", "minimum": SPEED_SCALE_MIN, "maximum": SPEED_SCALE_MAX},
        ["body", "speedScale"])
    for key, schema in OUTPUT_QUERY_FIELDS.items():
        if key in query:
            errors += _check_value(query[key], schema, ["body", key])
    if errors:
        raise RequestValidationError(errors)


def _url_irodori_fields(params: dict) -> dict:
    """URL に付けた irodori_* を、JSON の項目と同じ型に直して検査する。

    送る JSON を変えられないソフトのための渡し方。配列とオブジェクトは JSON の文字列で受ける。
    """
    fields, errors = {}, []
    for key, values in params.items():
        if not key.lower().startswith("irodori"):
            continue
        schema = IRODORI_QUERY_FIELDS.get(key)
        if schema is None:
            suggestion = _snake_case(key)
            hint = f"。{suggestion} のことですか？" if suggestion in IRODORI_QUERY_FIELDS else ""
            errors.append(_field_error(["query", key], f"未知のフィールドです{hint}", "extra_forbidden", values[-1]))
            continue
        value = values[-1]
        kind = schema.get("type")
        if schema.get("nullable") and value in ("", "null"):
            value = None
        elif kind != "string":
            try:
                value = {"integer": int, "number": float}.get(kind, json.loads)(value)
            except ValueError:
                pass  # 型の違いは、下の検査が場所付きで知らせる
        errors += _check_value(value, schema, ["query", key])
        fields[key] = value
    if errors:
        raise RequestValidationError(errors)
    return fields


def _check_preset(preset: dict) -> dict:
    """プリセットを検査し、知っている項目だけにして返す。"""
    errors = [_field_error(["body", key], "必須です", "missing")
              for key in preset_store.REQUIRED_FIELDS if key not in preset]
    cleaned = {}
    for key, value in preset.items():
        if key == preset_store.STYLE_ID:
            continue  # 番号はエンジンが決める
        if key == preset_store.STYLE_FLAG:
            schema = {"type": "boolean"}
        elif key in preset_store.LINE_ONLY_FIELDS:
            errors.append(_field_error(["body", key], "セリフごとの項目なので、プリセットには入れられません",
                                       "extra_forbidden"))
            continue
        elif key.lower().startswith("irodori") and key not in IRODORI_QUERY_FIELDS:
            errors.append(_field_error(["body", key], "未知のフィールドです", "extra_forbidden", value))
            continue
        else:
            schema = preset_store.PRESET_FIELDS.get(key) or IRODORI_QUERY_FIELDS.get(key)
        if schema is None:
            continue
        errors += _check_value(value, schema, ["body", key])
        cleaned[key] = value
    if preset.get(preset_store.STYLE_FLAG) and not str(preset.get("name") or "").strip():
        errors.append(_field_error(["body", "name"], "名前を入力してください", "string_too_short", preset.get("name")))
    if errors:
        raise RequestValidationError(errors)
    return cleaned


def _float_query_param(params: dict, name: str, default: float, *, above_zero: bool) -> float:
    raw = (params.get(name) or [None])[0]
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0 or (above_zero and value == 0):
        raise RequestValidationError([_field_error(
            ["query", name], "0 より大きい数を指定してください" if above_zero else "0 以上の数を指定してください",
            "float_parsing", raw)])
    return value


def _int_query_param(params: dict, name: str) -> int:
    """Read a required integer query parameter (VOICEVOX's ``speaker`` etc.)."""
    values = params.get(name)
    if not values:
        raise RequestValidationError([_field_error(["query", name], "必須です", "missing")])
    try:
        return int(values[0])
    except ValueError:
        raise RequestValidationError([_field_error(
            ["query", name], "整数を指定してください", "int_parsing", values[0])]) from None


def _reference_audio_extension(reference: dict) -> str:
    """Return a safe extension for a materialized reference-audio file."""
    name_suffix = Path(str(reference.get("name", ""))).suffix.lower()
    if re.fullmatch(r"\.[a-z0-9]{1,10}", name_suffix):
        return name_suffix
    mime = str(reference.get("mime", "")).split(";", 1)[0].strip().lower()
    mime_suffix = mimetypes.guess_extension(mime) or ""
    if re.fullmatch(r"\.[a-z0-9]{1,10}", mime_suffix):
        return mime_suffix
    return ".wav"


def _cfg_value(query: dict, key: str, default: float) -> float:
    """Read one per-line CFG value while keeping old queries compatible."""
    raw = query.get(key, default)
    try:
        value = float(default if raw is None else raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 20.0:
        raise ValueError(f"{key} must be between 0 and 20")
    return value


def _cfg_min_t(query: dict, *, default_range: float = 0.75) -> float:
    """CFG の範囲（0〜1）を rf.sample の cfg_min_t に直す。

    t は 1（ノイズ）→0 へ進み、cfg_min_t 以上の t だけ CFG がかかる。範囲 1 を従来の 0.5、
    0.5 を 0.75 に当てる。0 は CFG なしにするため、どのステップの t（最大 1.0）よりも大きくする。
    """
    raw = query.get("irodori_cfg_range", default_range)
    try:
        value = float(default_range if raw is None else raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("irodori_cfg_range must be a number") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("irodori_cfg_range must be between 0 and 1")
    return 1.0 - 0.5 * value if value > 0.0 else 2.0


def _strength_value(query: dict, key: str, default: float = 1.0) -> float:
    """Read one per-line condition strength in the inclusive 0..1 range."""
    raw = query.get(key, default)
    try:
        value = float(default if raw is None else raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{key} must be between 0 and 1")
    return value


# 既定ステップ数はモデル種別で決まる。RF はエンジン既定の8、MeanFlow（蒸留
# モデル）は蒸留時の4。エディタ側の /irodori/settings と同じ規則に揃える。
DEFAULT_STEPS_RF = 8
DEFAULT_STEPS_MEANFLOW = 4


def _read_safetensors_config(path: str | Path) -> dict:
    """safetensors ヘッダの ``config_json`` だけを読む（重みは読まない）。"""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        metadata = handle.metadata() or {}
    return json.loads(metadata.get("config_json") or "{}")


def _pdd_steps_from_safetensors(path: Path) -> int | None:
    """Return PDD step count if ``out_proj.weight`` holds multiple velocity heads, else None."""
    try:
        with path.open("rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                return None
            header_len = int.from_bytes(raw, "little")
            if not 0 < header_len <= 64 * 1024 * 1024:
                return None
            header = json.loads(handle.read(header_len).decode("utf-8", "replace"))
    except (OSError, ValueError, TypeError):
        return None
    meta = header.get("__metadata__") or {}
    try:
        cfg = json.loads(meta.get("config_json") or "{}")
    except (ValueError, TypeError):
        cfg = {}
    latent_dim = int(cfg.get("latent_dim") or 32)
    entry = header.get("out_proj.weight")
    if not isinstance(entry, dict) or not entry.get("shape") or latent_dim <= 0:
        return None
    out_features = int(entry["shape"][0])
    if out_features > latent_dim and out_features % latent_dim == 0:
        return out_features // latent_dim
    return None


def _pdd_steps_from_flow(flow_parameterization: str) -> int | None:
    raw = str(flow_parameterization or "").strip().lower()
    if raw.startswith("pdd_") and raw.endswith("step"):
        body = raw[len("pdd_") : -len("step")]
        if body.isdigit() and int(body) > 0:
            return int(body)
    return None


def _resolve_flow_parameterization(checkpoint: str | Path | None) -> tuple[str, str]:
    """(flow_parameterization, 判定元) を返す。

    1. 環境変数 ``IRODORI_FLOW_PARAMETERIZATION`` の明示指定
    2. チェックポイントの safetensors ヘッダ（PDD 多頭 out_proj / ``config_json``）
    3. 判定できない場合は RF とみなす
    """
    override = os.environ.get("IRODORI_FLOW_PARAMETERIZATION", "").strip().lower()
    if override in {"meanflow", "rf_velocity"} or _pdd_steps_from_flow(override):
        return override, "env"
    if checkpoint:
        path = Path(checkpoint)
        if path.is_file():
            pdd_steps = _pdd_steps_from_safetensors(path)
            if pdd_steps:
                return f"pdd_{pdd_steps}step", "metadata"
            try:
                config = _read_safetensors_config(path)
            except Exception:
                config = {}
            value = str(config.get("flow_parameterization") or "").strip().lower()
            if value in {"meanflow", "rf_velocity"}:
                return value, "metadata"
    return "rf_velocity", "default"


# 続きの行（前のセリフの latent を prefix にして作る blockwise の行）で使うスピーカーCFG。
# 続きの行は前のセリフの音声が話者の手がかりになるので、話者の条件を既定より弱くかける（v4 blockwise）。
CONTINUATION_CFG_SPEAKER = 2.0


def _continuation_cfg_speaker(cfg_scale_speaker: float) -> float:
    """続きの行のスピーカーCFG。既定（3）のままなら CONTINUATION_CFG_SPEAKER にし、
    行ごとに別の値を入れていればそれを使う。エディタは値を変えていない行にも既定の 3 を送るので、
    3 は「変えていない」とみなす。MeanFlow（CFG を使わないので 0）もそのまま。"""
    return CONTINUATION_CFG_SPEAKER if cfg_scale_speaker == DEFAULT_CFG_SPEAKER else cfg_scale_speaker


def _optional_min_t_value(query: dict, key: str) -> float | None:
    """Read an optional v5 per-condition min_t value in [0, 1], or None if omitted."""
    if key not in query or query.get(key) is None:
        return None
    raw = query.get(key)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{key} must be between 0 and 1")
    return value


def _sampling_settings(
    flow_parameterization: str, default_steps: int, query: dict, *, is_v5: bool = False
) -> dict:
    """1リクエスト分のサンプリング設定を決める。

    MeanFlow は蒸留時に教師の軌跡へ CFG を融合してあるので、推論は1ステップ
    あたり条件付き1回の評価で済む。RF 用の CFG スケールと Sway Sampling は
    効かないため、0 と linear を渡して「効いているように見える」リクエストを
    作らない。ステップ数だけは品質と速度を直接動かすので明示指定を受け付ける。
    """
    raw_steps = query.get("irodori_steps")
    if isinstance(raw_steps, bool) or raw_steps in ("", None):
        num_steps = int(default_steps)
    else:
        try:
            num_steps = int(raw_steps)
        except (TypeError, ValueError) as exc:
            raise ValueError("irodori_steps must be an integer") from exc
    if num_steps <= 0:
        raise ValueError("irodori_steps must be >= 1")
    pdd_steps = _pdd_steps_from_flow(flow_parameterization)
    if pdd_steps is not None:
        return {
            "num_steps": pdd_steps,
            "cfg_scale_text": 0.0,
            "cfg_scale_speaker": 0.0,
            "cfg_scale_caption": 0.0,
            "cfg_scale_voice": 0.0,
            "cfg_scale_style": 0.0,
            "cfg_scale_tag": 0.0,
            "t_schedule_mode": "cosine",
            "sway_coeff": -1.0,
        }
    if str(flow_parameterization).strip().lower() == "meanflow":
        return {
            "num_steps": num_steps,
            "cfg_scale_text": 0.0,
            "cfg_scale_speaker": 0.0,
            "cfg_scale_caption": 0.0,
            "cfg_scale_voice": 0.0,
            "cfg_scale_style": 0.0,
            "cfg_scale_tag": 0.0,
            "t_schedule_mode": "linear",
            "sway_coeff": -1.0,
        }
    default_speaker = DEFAULT_CFG_SPEAKER_V5 if is_v5 else DEFAULT_CFG_SPEAKER
    default_range = DEFAULT_CFG_RANGE_V5 if is_v5 else DEFAULT_CFG_RANGE
    return {
        "num_steps": num_steps,
        "cfg_scale_text": _cfg_value(query, "irodori_cfg_text", 3.0),
        "cfg_scale_speaker": _cfg_value(query, "irodori_cfg_speaker", default_speaker),
        "cfg_scale_caption": _cfg_value(query, "irodori_cfg_caption", 3.0),
        "cfg_scale_voice": _cfg_value(query, "irodori_cfg_voice", 3.0),
        "cfg_scale_style": _cfg_value(query, "irodori_cfg_style", 5.0),
        "cfg_scale_tag": _cfg_value(query, "irodori_cfg_tag", 5.0),
        "cfg_min_t": _cfg_min_t(query, default_range=default_range),
        "cfg_min_t_voice": _optional_min_t_value(query, "irodori_cfg_min_t_voice"),
        "cfg_min_t_style": _optional_min_t_value(query, "irodori_cfg_min_t_style"),
        "cfg_min_t_tag": _optional_min_t_value(query, "irodori_cfg_min_t_tag"),
        "t_schedule_mode": str(query.get("irodori_schedule", "sway")),
        "sway_coeff": float(query.get("irodori_sway_coeff", -1.0)),
    }


_OPENAPI_BYTES: bytes | None = None


def _openapi_bytes() -> bytes:
    global _OPENAPI_BYTES
    if _OPENAPI_BYTES is None:
        _OPENAPI_BYTES = json.dumps(_openapi_document(), ensure_ascii=False).encode("utf-8")
    return _OPENAPI_BYTES


def _manifest_sampling_fields(adapter) -> dict:
    """Return manifest fields for both the direct and editor-backed adapters.

    EditorAdapter lazily creates its VoicevoxAdapter delegate, so it does not
    expose the delegate's sampling attributes before the first synthesis.
    Keep the public manifest available during editor startup.
    """
    flow = str(getattr(adapter, "flow_parameterization", "rf_velocity"))
    if flow not in {"rf_velocity", "meanflow"} and not flow.startswith("pdd_"):
        flow = "rf_velocity"
    return {
        "irodori_flow_parameterization": flow,
        "irodori_flow_parameterization_source": str(
            getattr(adapter, "flow_parameterization_source", "default")),
        "irodori_default_steps": int(getattr(
            adapter, "default_steps",
            DEFAULT_STEPS_MEANFLOW if flow == "meanflow" else DEFAULT_STEPS_RF)),
    }


def _openapi_document() -> dict:
    """Describe the VOICEVOX-compatible subset and the Irodori extensions.

    The Irodori fields come from IRODORI_QUERY_FIELDS, the same table the
    request validation uses.
    """
    speaker = {"name": "speaker", "in": "query", "required": True,
               "schema": {"type": "integer"}, "description": "/speakers の styles[].id"}
    json_ok = {"description": "OK", "content": {"application/json": {}}}
    invalid = {"description": "入力エラー（VOICEVOX と同じ FastAPI 形式）",
               "content": {"application/json": {
                   "schema": {"$ref": "#/components/schemas/HTTPValidationError"}}}}
    query_body = {"required": True, "content": {"application/json": {
        "schema": {"$ref": "#/components/schemas/AudioQuery"}}}}
    preset_body = {"required": True, "content": {"application/json": {
        "schema": {"$ref": "#/components/schemas/Preset"}}}}
    wav = {"description": "WAV", "content": {"audio/wav": {}}}
    return {
        "openapi": "3.0.3",
        "info": {
            "title": "Irodori-TTS VOICEVOX compatible engine",
            "version": ENGINE_VERSION,
            "description": (
                f"VOICEVOX ENGINE {VOICEVOX_COMPAT_VERSION} 互換の API。互換の入口は、この PC のプログラムと"
                "localhost のページからトークン不要で使える。/irodori/ で始まる入口をブラウザから使うには、"
                "許可された Origin と /irodori/session のトークン（X-Irodori-Session）が必要。"
                "/audio_query と /synthesis では、irodori_* を URL に付けても渡せる（同じ項目は JSON が優先）。"
            ),
        },
        "paths": {
            "/version": {"get": {"responses": {"200": json_ok}}},
            "/core_versions": {"get": {"responses": {"200": json_ok}}},
            "/speakers": {"get": {"responses": {"200": json_ok}}},
            "/speaker_info": {"get": {
                "parameters": [{"name": "speaker_uuid", "in": "query", "required": True,
                                "schema": {"type": "string"}}],
                "responses": {"200": json_ok, "404": json_ok}}},
            "/engine_manifest": {"get": {"responses": {"200": json_ok}}},
            "/user_dict": {"get": {"responses": {"200": json_ok}}},
            "/audio_query": {"post": {
                "parameters": [
                    {"name": "text", "in": "query", "required": True,
                     "schema": {"type": "string"}, "description": "最大256文字"},
                    speaker,
                ],
                "responses": {
                    "200": {"description": "OK", "content": {"application/json": {
                        "schema": {"$ref": "#/components/schemas/AudioQuery"}}}},
                    "422": invalid,
                }}},
            "/synthesis": {"post": {
                "parameters": [speaker],
                "requestBody": {"required": True, "content": {"application/json": {
                    "schema": {"$ref": "#/components/schemas/AudioQuery"}}}},
                "responses": {
                    "200": {"description": "WAV", "content": {"audio/wav": {}}},
                    "400": json_ok,
                    "422": invalid,
                    "429": {"description": "合成の待ち行列が一杯。Retry-After 秒後に再試行"},
                }}},
            "/cancellable_synthesis": {"post": {
                "parameters": [speaker], "requestBody": query_body,
                "responses": {"200": wav, "422": invalid}}},
            "/streaming_synthesis": {"post": {
                "parameters": [speaker, {"name": "start_offset", "in": "query", "schema": {"type": "number", "default": 0}},
                               {"name": "segment_length", "in": "query", "schema": {"type": "number", "default": 0.3},
                                "description": "使わない"}],
                "requestBody": query_body, "responses": {"200": wav, "422": invalid}}},
            "/multi_synthesis": {"post": {
                "parameters": [speaker],
                "requestBody": {"required": True, "content": {"application/json": {"schema": {
                    "type": "array", "items": {"$ref": "#/components/schemas/AudioQuery"}}}}},
                "responses": {"200": {"description": "001.wav… の ZIP", "content": {"application/zip": {}}},
                              "422": invalid}}},
            "/audio_query_from_preset": {"post": {
                "parameters": [{"name": "text", "in": "query", "required": True, "schema": {"type": "string"}},
                               {"name": "preset_id", "in": "query", "required": True, "schema": {"type": "integer"}}],
                "responses": {"200": {"description": "OK", "content": {"application/json": {
                    "schema": {"$ref": "#/components/schemas/AudioQuery"}}}}, "422": invalid}}},
            "/presets": {"get": {"responses": {"200": json_ok}}},
            "/add_preset": {"post": {"requestBody": preset_body, "responses": {"200": json_ok, "422": invalid}}},
            "/update_preset": {"post": {"requestBody": preset_body, "responses": {"200": json_ok, "422": invalid}}},
            "/delete_preset": {"post": {
                "parameters": [{"name": "id", "in": "query", "required": True, "schema": {"type": "integer"}}],
                "responses": {"204": {"description": "OK"}, "422": invalid}}},
        },
        "components": {"schemas": {
            "AudioQuery": {
                "type": "object",
                "description": "VOICEVOX の AudioQuery。accent_phrases などの韻律フィールドは互換のため"
                               "受け付けるが、Irodori は文章から直接合成するため使わない",
                "properties": {
                    "accent_phrases": {"type": "array", "items": {"type": "object"}},
                    "speedScale": {"type": "number", "minimum": SPEED_SCALE_MIN,
                                   "maximum": SPEED_SCALE_MAX, "default": 1.0},
                    "pitchScale": {"type": "number", "description": "使わない"},
                    "intonationScale": {"type": "number", "description": "使わない"},
                    "pauseLength": {"type": "number", "nullable": True, "description": "使わない"},
                    "pauseLengthScale": {"type": "number", "description": "使わない"},
                    **OUTPUT_QUERY_FIELDS,
                    "kana": {"type": "string"},
                    **IRODORI_QUERY_FIELDS,
                },
            },
            "Preset": {
                "type": "object", "required": list(preset_store.REQUIRED_FIELDS),
                "properties": {
                    **preset_store.PRESET_FIELDS,
                    preset_store.STYLE_FLAG: {
                        "type": "boolean", "default": False,
                        "description": "true なら、この設定を話者のスタイルとして /speakers に並べる"},
                    **{key: value for key, value in IRODORI_QUERY_FIELDS.items()
                       if key not in preset_store.LINE_ONLY_FIELDS},
                },
            },
            "HTTPValidationError": {"type": "object", "properties": {"detail": {
                "type": "array", "items": {"type": "object", "properties": {
                    "type": {"type": "string"},
                    "loc": {"type": "array", "items": {}},
                    "msg": {"type": "string"},
                    "input": {},
                }}}}},
        }},
    }


def _stderr_progress(message: str, percent: int | None = None) -> None:
    """進捗と実行時ログを同じ 1 行形式で stderr に出す。

    アダプタは進捗コールバック（``message``, ``percent``）としても、
    ``tts_cli`` の ``log_fn``（``message`` のみ）としても同じ関数を渡す。
    ランタイムの ``sample_meanflow`` / ``sample_rf`` 段がここに出るので、
    どのサンプラーとステップ数で動いたかを後から確認できる。
    """
    suffix = "" if percent is None else f" ({percent}%)"
    console_ui.notice("voicevox", f"{message}{suffix}", stderr=True)


def _unique_speakers(tts: IrodoriTTS) -> list[str]:
    """Hide the convenience ``name`` alias when ``name.speaker`` exists."""
    names = set(tts.speakers())
    result: list[str] = []
    added: set[str] = set()
    for name in tts.speakers():
        if name.endswith(".speaker") and name[: -len(".speaker")] in names:
            continue
        if name not in added:
            result.append(name)
            added.add(name)
    return result


def _speaker_table(tts: IrodoriTTS, progress_callback=None) -> tuple[list[dict], dict[int, str]]:
    if progress_callback:
        progress_callback("preparing speaker table", 65)
    styles = ["話者なし"] + _unique_speakers(tts)
    catalog = dict(speaker_catalog(
        tts.embed_dirs,
        ((name, tts.cassette.path_for(name)) for name in styles[1:]),
    ))
    id_to_name: dict[int, str] = {}
    output: list[dict] = []
    fallback = _fallback_icon()
    fallback_payload = fallback[1] if fallback else TINY_PNG
    for index, name in enumerate(styles, start=1):
        style_id = index
        id_to_name[style_id] = name
        display_name = (getattr(tts.cassette, "display_name", display_name_for)(name)
                        if name != "話者なし" else display_name_for(name))
        speaker_uuid = str(uuid.uuid5(ENGINE_UUID_NAMESPACE, name))
        folder = (
            tts.cassette.folder_for(name)
            if name and name != "話者なし"
            else None
        )
        # 「話者なし」も赤い空画像ではなく、話者一覧と同じ汎用SVGを表示する。
        icon = portrait = fallback_payload
        thumb = catalog.get(name)
        if thumb:
            mime, encoded = thumb
            # VOICEVOX expects the raw base64 payload in these fields.
            icon = portrait = encoded
        # "話者なし" is a UI choice, not an embedding filename.
        source = tts.cassette.path_for(name) if name != "話者なし" else None
        open_mouth = mouth_open_thumbnail_for(source) if source else None
        blink = blink_thumbnail_for(source) if source else None
        mouth_parts = mouth_parts_for(source) if source else None
        credit = credit_for(source) if source else None
        policy = policy_for(source) if source else None
        original = portrait_for(source) if source else None
        if original:
            portrait = original[1]
        generation_fn = getattr(tts.cassette, "generation_for", None)
        match_fn = getattr(tts.cassette, "generation_match_for", None)
        tokens_fn = getattr(tts.cassette, "tokens_for", None)
        target_gen = getattr(tts, "generation", None)
        speaker_gen = generation_fn(name) if (name != "話者なし" and generation_fn) else None
        gen_match = match_fn(name, target_gen) if (name != "話者なし" and match_fn) else None
        speaker_tokens = tokens_fn(name) if (name != "話者なし" and tokens_fn) else None
        output.append({
            "name": display_name,
            "speaker_uuid": speaker_uuid,
            "styles": [{"name": "ノーマル", "id": style_id, "type": "talk"}],
            "version": ENGINE_VERSION,
            "icon": icon,
            "portrait": portrait,
            "mouth_open": open_mouth[1] if open_mouth else None,
            "blink": blink[1] if blink else None,
            # 母音ごとの口パーツ（任意）
            "mouth_parts": mouth_parts,
            "credit": credit,
            "policy": policy,
            "irodori_folder": folder,
            "irodori_speaker_generation": speaker_gen,
            "irodori_generation_match": gen_match,
            "irodori_speaker_tokens": speaker_tokens,
        })
    # 話者 ID は既存プロジェクトとの互換性のため生成順のまま維持し、
    # 表示順だけを変えて初回起動時の既定話者をつくよみちゃんにする。
    output.sort(
        key=lambda speaker: speaker["name"]
        != display_name_for(DEFAULT_SPEAKER_NAME)
    )
    if progress_callback:
        progress_callback("speaker table ready", 75)
    return output, id_to_name


def _reading_options(query: dict, *, is_v5: bool = False) -> tuple[dict, bool]:
    """英単語の読み変換とカナ表記の指定（セリフごとの設定）。v5 は英語をそのまま読めるため既定オフ。"""
    default_english = DEFAULT_ENGLISH_READING_V5 if is_v5 else DEFAULT_ENGLISH_READING
    english = query.get("irodori_english_reading")
    if english is None:
        english = default_english
    kana_style = query.get("irodori_kana_style", "katakana")
    spacing = query.get("irodori_english_spacing", "keep")
    token_split = query.get("irodori_token_split", "on")
    if english not in ENGLISH_READINGS:
        raise ValueError(
            f"irodori_english_reading must be one of {', '.join(ENGLISH_READINGS)}")
    if kana_style not in KANA_STYLES:
        raise ValueError(f"irodori_kana_style must be one of {', '.join(KANA_STYLES)}")
    if spacing not in ENGLISH_SPACINGS:
        raise ValueError(
            f"irodori_english_spacing must be one of {', '.join(ENGLISH_SPACINGS)}")
    if token_split not in TOKEN_SPLITS:
        raise ValueError(f"irodori_token_split must be one of {', '.join(TOKEN_SPLITS)}")
    return dict(english=english, kana_style=kana_style, spacing=spacing), token_split == "on"


def _query(text: str, *, is_v5: bool = False) -> dict:
    # Irodori accepts text directly and does not currently expose VOICEVOX's
    # accent-phrase/mora editor.  Keep a valid empty phrase list and preserve
    # the original text in an extension field for /synthesis.
    cleaned = clean_pasted_text(text, acting_tags=not is_v5, preserve_tags=is_v5)
    kana = (
        READING_DICTIONARY.convert(cleaned, english="off", preserve_tags=True)
        if is_v5
        else READING_DICTIONARY.convert(cleaned)
    )
    return {
        "accent_phrases": [],
        "speedScale": 1.0,
        "pitchScale": 0.0,
        "intonationScale": 1.0,
        "volumeScale": 1.0,
        "prePhonemeLength": 0.1,
        "postPhonemeLength": 0.1,
        "outputSamplingRate": 48000,
        "outputStereo": False,
        # 語彙分割はセリフごとの設定（irodori_token_split）で合成時（エンコード時）に当てる。
        "kana": kana,
        "irodori_text": text,
    }


class VoicevoxAdapter:
    def __init__(self, backend: str, port: int, embed_dirs: list[Path], plan: Path | None,
                 progress_callback=None, build_catalog: bool = True):
        self.backend_name = backend
        self.port = port
        self.progress_callback = progress_callback
        self.build_catalog = bool(build_catalog)
        if progress_callback:
            progress_callback("initializing model/backend", 15)
        self.tts = IrodoriTTS(backend=backend, embed_dirs=embed_dirs, plan_path=plan, allow_no_speaker=True)
        if progress_callback:
            progress_callback("preparing speaker table", 65)
        if self.build_catalog:
            self.speakers_json, self.id_to_name = _speaker_table(self.tts, progress_callback)
            self.resource_index = _speaker_resource_index(self.speakers_json)
            self.resource_digests = {value: digest for digest, value in self.resource_index.items()}
            self.speaker_index = _speaker_uuid_index(self.speakers_json)
        else:
            id_to_name = {0: ""}
            for name in sorted(self.tts.cassette.speakers):
                uid = uuid.uuid5(ENGINE_UUID_NAMESPACE, name or "no-speaker")
                sid = (uid.int % (2**31 - 1)) if name else 0
                id_to_name[sid] = name
            self.speakers_json = []
            self.id_to_name = id_to_name
            self.resource_index = {}
            self.resource_digests = {}
            self.speaker_index = {}
        self.name_to_id = {name: sid for sid, name in self.id_to_name.items()}
        self.lock = threading.Lock()
        self.synthesis_queue = SynthesisQueue()
        # サンプリング既定はモデル種別で決まる。MeanFlow 蒸留モデルなら4ステップ・
        # CFG/スケジュール無効、RF なら従来どおり8ステップ＋CFG＋sway。
        self.checkpoint = os.environ.get("IRODORI_CHECKPOINT", "")
        self.flow_parameterization, self.flow_parameterization_source = (
            _resolve_flow_parameterization(self.checkpoint))
        self.pdd_steps = _pdd_steps_from_flow(self.flow_parameterization)
        self.is_meanflow = self.flow_parameterization == "meanflow"
        self.default_steps = (
            self.pdd_steps if self.pdd_steps
            else (DEFAULT_STEPS_MEANFLOW if self.is_meanflow else DEFAULT_STEPS_RF))
        # 語彙分割の境目（全体の設定。エディタが合成のたびに渡す）と、読み込み中のモデルの
        # トークナイザ（境目の尺度の modernbert-ja と同じか比べる）。
        self.token_split_threshold = DEFAULT_TOKEN_SPLIT_THRESHOLD
        # 文節の頭でも分けるか（全体の設定 token_split_bunsetsu。bunsetsu.py）
        self.token_split_bunsetsu = False
        # 他の TTS の演技タグ（[laughing] など）を絵文字にするか（全体の設定 acting_tags。acting_tags.py）
        self.acting_tags = True
        model_cfg = getattr(getattr(self.tts.backend, "runtime", None), "model_cfg", None)
        self.text_tokenizer_repo = getattr(model_cfg, "text_tokenizer_repo", None)
        self.model_generation = getattr(self.tts, "generation", "v4")
        self.max_text_chars = MAX_TEXT_CHARS_V5 if self.model_generation == "v5" else MAX_TEXT_CHARS
        # 前のセリフから続けて生成（blockwise / v5 continuation）するための、返した音声の latent（context_latents.py）
        self.context_latents = ContextLatentStore()
        self.presets = PresetStore(ROOT / "presets.json")

    @property
    def supports_prefix(self) -> bool:
        return getattr(self.tts, "supports_prefix", False) is True

    def _context_store(self) -> ContextLatentStore:
        # 古い経路で組まれたアダプタ（__init__ を通らないもの）にも後から持たせる
        store = getattr(self, "context_latents", None)
        if store is None:
            store = self.context_latents = ContextLatentStore()
        return store

    def _context_prefix(self, value, *, raw: bytes | None = None):
        """irodori_context_audio から prefix の latent を得る。
        返り値: (latent か None, 透かしが要るか, 前のセリフの末尾の無音の秒数, 分割行の末尾テキスト)。"""
        if not value:
            return None, False, 0.0, None
        if not self.supports_prefix:
            console_ui.notice("voicevox", "irodori_context_audio is ignored (model/backend has no prefix support)",
                              stderr=True, style="yellow")
            return None, False, 0.0, None
        if raw is None:
            raw = decode_data_url(value, "irodori context audio")
        store = self._context_store()
        digest = pcm_digest(raw)
        found = context_latent(store, raw, self.tts.backend.runtime,
                               log=lambda message: console_ui.notice("voicevox", message, stderr=True),
                               digest=digest)
        if found is None:
            return None, False, 0.0, None
        tail_text = store.tail_text_for_digest(digest)
        return found[0], found[1], trailing_silence_seconds(raw), tail_text

    def remember_stream_alias(self, wav: bytes, sent_digest: str) -> None:
        """ストリーミングで送った PCM（エディタはそれで WAV を組み直す）のハッシュでも latent を引けるようにする。"""
        if self.supports_prefix:
            digest = pcm_digest(wav)
            if digest is not None:
                self._context_store().alias(digest, sent_digest)

    def split_threshold(self) -> float | None:
        """いまのモデルに当てる語彙分割の境目。当てないなら None。"""
        if not token_split_applies(
            getattr(self, "text_tokenizer_repo", None),
            model_generation=getattr(self, "model_generation", None),
        ):
            return None
        return threshold_value(getattr(self, "token_split_threshold", DEFAULT_TOKEN_SPLIT_THRESHOLD))

    def split_listed(self) -> bool:
        """いまのモデルに v5 の分け方辞書を当てるか（v5 で、全体の境目が none でないとき）。"""
        return (v5_list_applies(getattr(self, "text_tokenizer_repo", None),
                                getattr(self, "model_generation", None))
                and threshold_value(getattr(self, "token_split_threshold", DEFAULT_TOKEN_SPLIT_THRESHOLD)) is not None)

    def split_bunsetsu(self) -> bool:
        """いまのモデルに文節の区切りを当てるか（語彙分割と同じく modernbert-ja のモデルだけ）。"""
        return (bool(getattr(self, "token_split_bunsetsu", False))
                and token_split_applies(
                    getattr(self, "text_tokenizer_repo", None),
                    model_generation=getattr(self, "model_generation", None),
                ))

    def text_tokenizer(self):
        """モデルに文を渡すトークナイザ（/irodori/tokenize 用）。"""
        return getattr(getattr(self.tts.backend, "runtime", None), "tokenizer", None)

    def refresh(self) -> None:
        with self.lock:
            self.tts.refresh_cassette()
            if getattr(self, "build_catalog", True):
                self.speakers_json, self.id_to_name = _speaker_table(self.tts)
                self.resource_index = _speaker_resource_index(self.speakers_json)
                self.resource_digests = {value: digest for digest, value in self.resource_index.items()}
                self.speaker_index = _speaker_uuid_index(self.speakers_json)
            else:
                id_to_name = {0: ""}
                for name in sorted(self.tts.cassette.speakers):
                    uid = uuid.uuid5(ENGINE_UUID_NAMESPACE, name or "no-speaker")
                    sid = (uid.int % (2**31 - 1)) if name else 0
                    id_to_name[sid] = name
                self.id_to_name = id_to_name
            self.name_to_id = {name: sid for sid, name in self.id_to_name.items()}

    @contextlib.contextmanager
    def prepared_text(self, text: str):
        """話者マージの試聴用。既定の設定のセリフと同じ整形・読み辞書・語彙分割をかけた文を渡す。"""
        is_v5 = getattr(self, "model_generation", "v4") == "v5"
        options, token_split = _reading_options({}, is_v5=is_v5)
        acting_tags = bool(getattr(self, "acting_tags", True)) and not is_v5
        if is_v5:
            options = {**options, "preserve_tags": True}
        prepared = READING_DICTIONARY.convert(
            clean_pasted_text(text, acting_tags, preserve_tags=is_v5), **options)
        if not prepared:
            raise ValueError("試聴するセリフに読める文字がありません")
        with active_threshold(self.split_threshold() if token_split else None,
                              bunsetsu=token_split and self.split_bunsetsu(),
                              listed=token_split and self.split_listed()):
            yield prepared

    def synthesize(self, query: dict, speaker_id: int) -> bytes:
        is_v5 = getattr(self, "model_generation", "v4") == "v5"
        options, token_split = _reading_options(query, is_v5=is_v5)
        # 語彙分割はエンコード時に当てる（文字列は書き換えない）
        with active_threshold(self.split_threshold() if token_split else None,
                              bunsetsu=token_split and self.split_bunsetsu(),
                              listed=token_split and self.split_listed()):
            return self._synthesize(query, speaker_id, options)

    def _synthesize(self, query: dict, speaker_id: int, options: dict) -> bytes:
        is_v5 = getattr(self, "model_generation", "v4") == "v5"
        max_chars = MAX_TEXT_CHARS_V5 if is_v5 else MAX_TEXT_CHARS
        # コピーした文の改行・見えない文字・記号を整えてから読み辞書へ（text_cleanup.py）
        # v5 ではインライン演技タグ（[...] / <...>）をそのままモデルへ渡すため、絵文字変換は行わずタグを保護する。
        acting_tags = bool(getattr(self, "acting_tags", True)) and not is_v5
        raw_text = str(query.get("irodori_text") or query.get("kana") or "")
        text = clean_pasted_text(raw_text, acting_tags, preserve_tags=is_v5)
        convert_kwargs = {**options, "preserve_tags": True} if is_v5 else options
        text = READING_DICTIONARY.convert(text, **convert_kwargs)
        if not text:
            raise ValueError("audio query does not contain text (irodori_text/kana)")
        # 次のセリフも読んで生成する（v4 blockwise 対応モデルだけ）。この行と同じ前処理をかける
        next_text = None
        if not is_v5 and query.get("irodori_next_text") and self.supports_prefix:
            next_text = READING_DICTIONARY.convert(
                clean_pasted_text(str(query["irodori_next_text"]), acting_tags)[:max_chars],
                **options) or None
        if len(text) > max_chars:
            raise ValueError(
                f"セリフが長すぎます（{len(text)}文字 / 上限{max_chars}文字）。"
                "句読点の位置で分割してください"
            )
        if speaker_id not in self.id_to_name:
            raise ValueError(f"unknown speaker style id: {speaker_id}")
        speaker_name = (
            "" if self.id_to_name[speaker_id] == "話者なし"
            else self.id_to_name[speaker_id])
        # VOICEVOX's prosody fields are retained in the query for compatibility;
        # text-to-audio controls will be added when the runtime exposes them.
        # サンプリングはモデル種別で決まる（MeanFlow は4ステップ・CFG/スケジュール無効）。
        # 古い経路で組まれたアダプタはRF既定にフォールバックする。
        flow = getattr(self, "flow_parameterization", "rf_velocity")
        sampling = _sampling_settings(
            flow, getattr(self, "default_steps", DEFAULT_STEPS_RF), query, is_v5=is_v5)
        caption_strength = _strength_value(
            query, "irodori_caption_strength")
        reference_strength = _strength_value(
            query, "irodori_reference_strength")
        speaker_strength = _strength_value(
            query, "irodori_speaker_strength")
        additions = query.get("irodori_additional_speakers")
        if additions is None:
            legacy_id = query.get("irodori_secondary_speaker_style_id")
            additions = ([] if legacy_id is None else [{
                "style_id": legacy_id,
                "strength": _strength_value(query, "irodori_secondary_speaker_strength", 0.5),
            }])
        if not isinstance(additions, list) or len(additions) > 3:
            raise ValueError("追加話者は最大3人までです")
        additional_speakers = []
        seen_speakers = set()
        for entry in additions:
            if not isinstance(entry, dict):
                raise ValueError("追加話者の指定が正しくありません")
            style_id = entry.get("style_id")
            if (isinstance(style_id, bool) or not isinstance(style_id, int)
                    or style_id not in self.id_to_name):
                raise ValueError("追加話者が見つかりません")
            name = self.id_to_name[style_id]
            if name == "話者なし" or name == speaker_name or name in seen_speakers:
                raise ValueError("追加話者が重複しているか、話者なしが指定されています")
            seen_speakers.add(name)
            strength = _strength_value(entry, "strength", 0.5)
            additional_speakers.append((name, strength))
        # The slider controls the optional user-provided reference audio. If no
        # such file is attached, preserve the normal speaker condition.
        if not query.get("irodori_reference_audio"):
            reference_strength = 1.0
        reference = query.get("irodori_reference_audio")
        ref_raw = None
        if reference:
            data_url = str(reference.get("dataUrl", ""))
            if not data_url.startswith("data:audio/") or ";base64," not in data_url:
                raise ValueError("irodori reference audio must be a base64 audio data URL")
            encoded = data_url.split(",", 1)[1]
            if len(encoded) > 14_000_000:
                raise ValueError("irodori reference audio is too large")
            try:
                ref_raw = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ValueError("invalid irodori reference audio data URL") from exc
            if len(ref_raw) > 10 * 1024 * 1024:
                raise ValueError("irodori reference audio is too large")
        ctx_raw = None
        if query.get("irodori_context_audio") and self.supports_prefix:
            ctx_raw = decode_data_url(query.get("irodori_context_audio"), "irodori context audio")
        with self.lock:
            if getattr(self._context_prefix, "__func__", None) is VoicevoxAdapter._context_prefix:
                prefix_latent, context_watermark, prefix_tail, prefix_tail_text = self._context_prefix(
                    query.get("irodori_context_audio"), raw=ctx_raw
                )
            else:
                ctx_res = self._context_prefix(query.get("irodori_context_audio"))
                if len(ctx_res) == 4:
                    prefix_latent, context_watermark, prefix_tail, prefix_tail_text = ctx_res
                else:
                    prefix_latent, context_watermark, prefix_tail = ctx_res
                    prefix_tail_text = None
            if prefix_latent is not None and not is_v5:
                # 前のセリフの続きとして作る行だけ、スピーカーCFG を弱める（v4 blockwise）。エディタのログ
                # （editor_engine の synth done）にも実際に使った値が出るよう、変えたときは query にも書き戻す
                used = _continuation_cfg_speaker(sampling["cfg_scale_speaker"])
                if used != sampling["cfg_scale_speaker"]:
                    sampling["cfg_scale_speaker"] = query["irodori_cfg_speaker"] = used
            if is_v5:
                print(
                    f"[voicevox] synth (v5): flow={flow} steps={sampling['num_steps']} "
                    f"cfg=text:{sampling['cfg_scale_text']}/spk:{sampling['cfg_scale_speaker']}"
                    f"/voice:{sampling.get('cfg_scale_voice', 3.0)}/style:{sampling.get('cfg_scale_style', 5.0)}"
                    f"/tag:{sampling.get('cfg_scale_tag', 5.0)} cfg_min_t={sampling.get('cfg_min_t', 0.5)} "
                    f"schedule={sampling['t_schedule_mode']} "
                    f"speaker={speaker_name or '(none)'}" + (" continuation" if prefix_latent is not None else ""),
                    file=sys.stderr, flush=True,
                )
            else:
                print(
                    f"[voicevox] synth: flow={flow} steps={sampling['num_steps']} "
                    f"cfg={sampling['cfg_scale_text']}/{sampling['cfg_scale_caption']}"
                    f"/{sampling['cfg_scale_speaker']} cfg_min_t={sampling.get('cfg_min_t', 0.5)} schedule={sampling['t_schedule_mode']} "
                    f"speaker={speaker_name or '(none)'}" + (" continuation" if prefix_latent is not None else ""),
                    file=sys.stderr, flush=True,
                )
            v5_kwargs = ({
                "voice_caption": str(query.get("irodori_voice_caption") or "").strip() or None,
                "style_caption": str(query.get("irodori_style_caption") or "").strip() or None,
                "cfg_scale_voice": sampling.get("cfg_scale_voice"),
                "cfg_scale_style": sampling.get("cfg_scale_style"),
                "cfg_scale_tag": sampling.get("cfg_scale_tag"),
                "cfg_min_t_voice": sampling.get("cfg_min_t_voice"),
                "cfg_min_t_style": sampling.get("cfg_min_t_style"),
                "cfg_min_t_tag": sampling.get("cfg_min_t_tag"),
            } if is_v5 else {})
            prev_text = clean_pasted_text(
                str(query.get("irodori_prev_text") or ""), acting_tags, preserve_tags=is_v5)
            if is_v5 and prev_text:
                prev_text = READING_DICTIONARY.convert(prev_text, **convert_kwargs)
            if is_v5 and prefix_latent is not None and prefix_tail_text:
                # 前のセリフが分けて作った長い行なら、覚えている latent は最後の塊だけ。文もそこに合わせる
                prev_text = prefix_tail_text
            # The runtime reads reference audio from a file, so only that case
            # needs a temporary folder; the output WAV stays in memory.
            with (tempfile.TemporaryDirectory(prefix="irodori-vv-", dir=str(ROOT / "wrapper"))
                  if ref_raw is not None else contextlib.nullcontext()) as tmp:
                wav = io.BytesIO()
                ref_wav = None
                if ref_raw is not None:
                    ref_wav = str(Path(tmp) / f"reference-audio{_reference_audio_extension(reference)}")
                    Path(ref_wav).write_bytes(ref_raw)
                seed_value = query.get("irodori_seed", 4763674)
                try:
                    info = self.tts.synthesize(
                        text=text,
                        speaker=speaker_name,
                        out_wav=wav,
                        seed=(None if seed_value is None else int(seed_value)),
                        num_steps=sampling["num_steps"],
                        seconds=query.get("irodori_seconds"),
                        caption=str(query.get("irodori_caption") or "").strip() or None,
                        caption_strength=caption_strength,
                        reference_strength=reference_strength,
                        speaker_strength=speaker_strength,
                        additional_speakers=additional_speakers,
                        duration_scale=1.0 / max(0.1, float(query.get("speedScale", 1.0))),
                        cfg_scale_text=sampling["cfg_scale_text"],
                        cfg_scale_speaker=sampling["cfg_scale_speaker"],
                        cfg_scale_caption=sampling["cfg_scale_caption"],
                        cfg_min_t=sampling.get("cfg_min_t", 0.5),
                        t_schedule_mode=sampling["t_schedule_mode"],
                        sway_coeff=sampling["sway_coeff"],
                        ref_wav=ref_wav,
                        log_fn=self.progress_callback,
                        prefix_latent=prefix_latent,
                        prefix_tail_seconds=prefix_tail,
                        prefix_prev_text=prev_text or None,
                        lookahead_text=next_text,
                        watermark=context_watermark,
                        length_check=("off" if is_v5 else query.get("irodori_length_check", "on")),
                        **v5_kwargs,
                    )
                except RuntimeError as exc:
                    # 読めない音声は soundfile が「Error opening '<一時ファイルの場所>'」で断る。場所は見せない
                    if ref_wav is None or type(exc).__module__ != "soundfile":
                        raise
                    raise ValueError("参照音声を読み込めませんでした。壊れているか、対応していない形式です。"
                                     "WAV・MP3・FLAC などの別のファイルを選び直してください") from exc
                data = wav.getvalue()
                if self.supports_prefix:
                    # 次のセリフがこの音声の続きとして作れるよう、latent を覚えておく
                    self._context_store().put(pcm_digest(data), (info or {}).get("latent"),
                                             (info or {}).get("watermarked", bool(ref_wav)),
                                             tail_text=(info or {}).get("tail_text"))
                return data


class Handler(BaseHTTPRequestHandler):
    adapter: VoicevoxAdapter
    protocol_version = "HTTP/1.1"
    timeout = 15
    _body_taken = False  # 本文を読み始めたか

    def parse_request(self):
        self._body_taken = False
        return super().parse_request()

    def log_message(self, fmt, *args):
        message = fmt % args
        if message.startswith(("request rejected", "request failed", "stream failed")):
            console_ui.notice("voicevox", message, stderr=True, style="red")
        else:
            console_ui.http_log(message)

    def _send(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8",
              cache_control: str | None = None, retry_after: int | None = None):
        if status >= 400:
            self._drain_body()
            self.close_connection = True
        self.send_response(status)
        if retry_after is not None:
            self.send_header("Retry-After", str(retry_after))
        origin = self.headers.get("Origin")
        # Origin の無い要求（<img>）への返事にも付ける。付けないと、ブラウザがそのキャッシュを
        # Origin 付きの要求（立ち絵の canvas）に使い回し、CORS で読めなくなる。
        self.send_header("Vary", "Origin")
        allow_headers = "Content-Type, X-Irodori-Session"
        if origin in ALLOWED_ORIGINS or self._compat_origin():
            self.send_header("Access-Control-Allow-Origin", origin)
            if origin not in ALLOWED_ORIGINS:  # VOICEVOX と同じく、どのヘッダーでも許す
                allow_headers = self.headers.get("Access-Control-Request-Headers") or allow_headers
            if self.headers.get("Access-Control-Request-Private-Network") == "true":
                self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Allow-Headers", allow_headers)
        self.send_header("Access-Control-Allow-Methods", "GET,POST,PUT,DELETE,OPTIONS")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if cache_control:
            self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(body)

    def _drain_body(self) -> None:
        """本文を読む前にエラーを返すとき、届いている本文を読み捨てる。

        読み残したまま接続を閉じると、Linux では RST が飛び、相手は応答を受け取れずに切断になる。"""
        if self._body_taken:
            return
        self._body_taken = True
        try:
            left = min(int(self.headers.get("Content-Length") or 0), MAX_BODY_BYTES)
        except ValueError:
            return
        previous_timeout = self.connection.gettimeout()
        deadline = time.monotonic() + 1.0
        try:
            while left > 0 and (wait := deadline - time.monotonic()) > 0:
                self.connection.settimeout(wait)
                chunk = self.rfile.read1(min(left, 65536))
                if not chunk:
                    break
                left -= len(chunk)
        except OSError:
            pass
        finally:
            self.connection.settimeout(previous_timeout)

    @contextlib.contextmanager
    def _synthesis_turn(self):
        """合成の順番を待つ。順番が来たら True。待ちが一杯なら 429 を返して False、
        待っている間に接続が切れたら何も返さず False。"""
        priority = "low" if (self.headers.get("X-Irodori-Priority") or "").strip().lower() == "low" else "high"
        try:
            with self.adapter.synthesis_queue.turn(
                lambda: connection_closed(self.connection), priority=priority
            ):
                yield True
        except QueueFull:
            self._json(429, {"detail": "synthesis queue is full"}, retry_after=1)
            yield False
        except ClientGone:
            self.close_connection = True
            yield False

    def _json(self, status: int, value: object, retry_after: int | None = None):
        self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"),
                   retry_after=retry_after)

    def _body_json(self, max_bytes: int = MAX_BODY_BYTES, allow_list: bool = False):
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length) if raw_length is not None else 0
        except ValueError as exc:
            raise RequestBodyError(400, "Content-Length must be an integer") from exc
        if length <= 0:
            raise RequestBodyError(400, "request body is required")
        if length > max_bytes:
            raise RequestBodyError(413, f"request body exceeds {max_bytes} bytes")
        self._body_taken = True
        previous_timeout = self.connection.gettimeout()
        # 大きな本文（音声の連結）は10秒では読み切れないことがある。
        self.connection.settimeout(10.0 if max_bytes <= MAX_BODY_BYTES else 120.0)
        try:
            payload = self.rfile.read(length)
        except TimeoutError as exc:
            raise RequestBodyError(400, "request body read timed out") from exc
        finally:
            self.connection.settimeout(previous_timeout)
        if len(payload) != length:
            raise RequestBodyError(400, "request body is incomplete")
        try:
            value = json.loads(payload.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RequestBodyError(400, "request body must be valid JSON") from exc
        if not isinstance(value, (dict, list) if allow_list else dict):
            raise RequestBodyError(400, "request body must be a JSON object")
        return value

    def _bootstrap_allowed(self) -> bool:
        origin = self.headers.get("Origin")
        return self._loopback_host() and origin in ALLOWED_ORIGINS

    def _loopback_host(self) -> bool:
        # Host の確認は DNS rebinding 対策。
        host = self.headers.get("Host", "")
        hostname = host.rsplit(":", 1)[0] if ":" in host and not host.startswith("[") else host
        if host.startswith("["):
            hostname = host[1:].split("]", 1)[0]
        return hostname in ("127.0.0.1", "localhost", "::1")

    def _native_client(self) -> bool:
        """VOICEVOX と同じく、ブラウザ以外のローカルクライアントはトークンなしで通す。

        ブラウザは POST や CORS の要求に必ず Origin を付け、no-cors の GET
        （img タグなど）にも Sec-Fetch-Site を付ける。どちらも無い要求は同じ PC の
        プログラムからのもの。そうしたプログラムは Origin を偽装すればトークンも
        取れるので、トークンを求めても防御にはならない。
        """
        if "Origin" in self.headers:
            return False
        if self.headers.get("Sec-Fetch-Site", "none") not in ("none", "same-origin"):
            return False
        return self.client_address[0] in ("127.0.0.1", "::1") and self._loopback_host()

    def _compat_origin(self) -> bool:
        """VOICEVOX 互換の入口を、トークンなしで使ってよい Origin か。

        VOICEVOX ENGINE の既定と同じく、この PC で開いているページ（localhost）・VOICEVOX のエディタ・
        ブラウザの拡張機能と、設定の allow_origins に足したものを許す。kataribe 独自の入口（/irodori/…）は
        設定やファイルに触れるので、これまでどおりトークンが要る（話者の画像だけは別）。
        """
        origin = self.headers.get("Origin")
        path = urlparse(self.path).path
        if not origin or not self._loopback_host() or path == "/refresh" or (
                path.startswith("/irodori/") and not path.startswith("/irodori/resource/")):
            return False
        return (origin in ALLOWED_ORIGINS or LOCAL_ORIGIN.fullmatch(origin) is not None
                or origin.startswith(EXTENSION_ORIGINS)
                or origin in getattr(getattr(self, "adapter", None), "allow_origins", ()))

    def _authorized(self) -> bool:
        if self._native_client():
            return True
        # 古いトークンを付けた要求は通さない（kataribe の画面は 403 を見て取り直す）
        if "X-Irodori-Session" not in self.headers and self._compat_origin():
            return True
        return self._bootstrap_allowed() and self.headers.get("X-Irodori-Session") == SESSION_TOKEN

    def _resource_url(self, value: str) -> str:
        """Create a content-addressed, loopback-only URL for a speaker image."""
        digests = getattr(self.adapter, "resource_digests", None)
        digest = digests.get(value) if isinstance(digests, dict) else None
        if digest is None:
            digest = hashlib.sha256(value.encode("ascii")).hexdigest()
        host = self.headers.get("Host", "127.0.0.1")
        # v=2: Vary の無い返事を 1 年間覚えているブラウザに、取り直させる
        return f"http://{host}/irodori/resource/{digest}?v=2"

    def _resource_value(self, digest: str) -> str | None:
        """Find a cached catalog resource by its content digest."""
        resource_index = getattr(self.adapter, "resource_index", None)
        if isinstance(resource_index, dict):
            return resource_index.get(digest)

        # Compatibility fallback for adapters that have not built the index.
        for speaker in self.adapter.speakers_json:
            values = [
                speaker.get("icon"),
                speaker.get("portrait"),
                speaker.get("mouth_open"),
                speaker.get("blink"),
            ]
            mouth_parts = speaker.get("mouth_parts")
            if isinstance(mouth_parts, dict):
                values.extend(mouth_parts.values())
            for value in values:
                if isinstance(value, str) and hashlib.sha256(
                    value.encode("ascii")
                ).hexdigest() == digest:
                    return value
        return None

    @staticmethod
    def _image_mime(data: bytes) -> str:
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if data.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if data.startswith((b"GIF87a", b"GIF89a")):
            return "image/gif"
        if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            return "image/webp"
        if data.lstrip().startswith((b"<svg", b"<?xml")):
            return "image/svg+xml"
        return "application/octet-stream"

    def _send_resource(self, digest: str) -> None:
        # Image requests cannot attach the session header.  The engine binds to
        # loopback, and resources were already available from /speaker_info.
        if self.client_address[0] not in ("127.0.0.1", "::1"):
            self._json(403, {"detail": "resource access is local-only"})
            return
        value = self._resource_value(digest)
        if value is None:
            self._json(404, {"detail": "speaker resource not found"})
            return
        try:
            data = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error):
            self._json(500, {"detail": "invalid speaker resource"})
            return
        self._send(200, data, self._image_mime(data),
                   "private, max-age=31536000, immutable")

    def _presets(self) -> PresetStore:
        store = getattr(self.adapter, "presets", None)
        return store if isinstance(store, PresetStore) else PresetStore(None)

    def _with_preset_styles(self, speakers: list[dict]) -> list[dict]:
        """スタイルとして並べるプリセットを、その話者のスタイルの後ろに足す。

        kataribe の画面には足さない（セリフごとの設定を画面が持っていて、二重になる）。
        """
        if self.headers.get("X-Irodori-Session") == SESSION_TOKEN:
            return speakers
        extra: dict[int, list[dict]] = {}
        for item in self._presets().styles():
            extra.setdefault(item.get("style_id"), []).append(
                {"name": item["name"], "id": item[preset_store.STYLE_ID], "type": "talk"})
        if not extra:
            return speakers
        return [{**speaker, "styles": [*speaker.get("styles", []),
                                       *(style for base in speaker.get("styles", []) for style in extra.get(base["id"], []))]}
                for speaker in speakers]

    def _line(self, params: dict, query: dict) -> tuple[dict, int, OutputFormat]:
        """合成に渡す (query, 話者, 出力の形)。同じ項目は JSON、URL、スタイルの順に優先する。"""
        speaker = _int_query_param(params, "speaker")
        _validate_query(query)
        fields = _url_irodori_fields(params)
        style = self._presets().style(speaker)
        if style is not None:
            speaker = style["style_id"]
            fields = {**{key: value for key, value in style.items() if key in IRODORI_QUERY_FIELDS}, **fields}
        if fields:
            query = {**fields, **query}
        return query, speaker, OutputFormat.from_query(query)

    def _speech(self, query: dict, speaker: int, output: OutputFormat) -> bytes:
        wav = self.adapter.synthesize(query, speaker)
        return self._finish_wav(wav, output)

    def _finish_wav(self, wav: bytes, output: OutputFormat) -> bytes:
        if output.unchanged:
            return wav
        data = output.apply(wav)
        alias = getattr(self.adapter, "remember_stream_alias", None)
        digest = pcm_digest(data) if alias is not None and not output.stereo else None
        if digest is not None:  # 音量などを変えた音声を渡しても、前のセリフの続きとして作れるように
            alias(wav, digest)
        return data

    def _speaker_info_payload(self, speaker: dict, use_resource_url: bool) -> dict:
        def resource(value):
            if not isinstance(value, str):
                return value
            return self._resource_url(value) if use_resource_url else value

        mouth_parts = speaker.get("mouth_parts")
        return {
            "policy": (speaker.get("policy") or "").replace("\n", "  \n"),
            "credit": speaker.get("credit"),
            "portrait": resource(speaker.get("portrait", TINY_PNG)),
            "style_infos": [
                {
                    "id": style["id"],
                    "icon": resource(speaker.get("icon", TINY_PNG)),
                    "portrait": resource(speaker.get("portrait", TINY_PNG)),
                    "voice_samples": [],
                    "mouth_open": resource(speaker.get("mouth_open")),
                    "blink": resource(speaker.get("blink")),
                    "mouth_parts": (
                        {shape: resource(value) for shape, value in mouth_parts.items()}
                        if isinstance(mouth_parts, dict) else None
                    ),
                }
                for style in speaker.get("styles", [])
            ],
        }

    def do_OPTIONS(self):
        if not (self._bootstrap_allowed() or self._compat_origin()):
            self._send(403, b"forbidden")
            return
        self._send(204, b"")

    def do_GET(self):
        if not self._loopback_host():  # DNS rebinding 対策。話者名やモデルの場所も、よそのサイトには見せない
            return self._json(403, {"detail": "invalid local host"})
        parsed = urlparse(self.path)
        if parsed.path == "/irodori/session":
            if not self._bootstrap_allowed():
                self._json(403, {"detail": "invalid local origin/host"})
                return
            self._json(200, {"token": SESSION_TOKEN})
        elif parsed.path == "/refresh" and not self._authorized():
            self._json(403, {"detail": "invalid local origin/session"})
            return
        elif parsed.path.startswith("/irodori/resource/"):
            self._send_resource(parsed.path.removeprefix("/irodori/resource/"))
        elif parsed.path == "/version":
            self._json(200, VOICEVOX_COMPAT_VERSION)
        elif parsed.path == "/core_versions":
            self._json(200, [ENGINE_VERSION])
        elif parsed.path == "/openapi.json":
            self._send(200, _openapi_bytes())
        elif parsed.path == "/speakers":
            self._json(200, _speaker_list_payload(self._with_preset_styles(self.adapter.speakers_json)))
        elif parsed.path == "/presets":
            try:
                self._json(200, self._presets().all())
            except (OSError, ValueError) as exc:
                self._json(500, {"detail": str(exc)})
        elif parsed.path == "/irodori/speaker_bundle":
            if not self._authorized():
                self._json(403, {"detail": "invalid local origin/session"})
                return
            speakers = self.adapter.speakers_json
            self._json(200, {
                "speakers": _speaker_list_payload(speakers),
                "speaker_infos": {
                    speaker["speaker_uuid"]: self._speaker_info_payload(speaker, True)
                    for speaker in speakers
                },
            })
        elif parsed.path in ("/engine_manifest", "/engine_manifest.json"):
            manifest = {
                "manifest_version": "0.13.1",
                "name": f"Irodori ({self.adapter.backend_name})",
                "brand_name": "Irodori-TTS",
                "irodori_engine_version": ENGINE_VERSION,
                "irodori_checkpoint": os.environ.get("IRODORI_CHECKPOINT", ""),
                "uuid": str(uuid.uuid5(ENGINE_UUID_NAMESPACE, self.adapter.backend_name)),
                "url": "https://github.com/Rose3a/kataribe",
                "icon": TINY_PNG,
                "default_sampling_rate": 48000,
                "frame_rate": 93.75,
                "terms_of_service": "",
                "update_infos": [],
                "dependency_licenses": dependency_licenses(),
                "supported_features": {
                    "adjust_mora_pitch": False,
                    "adjust_phoneme_length": False,
                    "adjust_speed_scale": True,
                    "adjust_pitch_scale": False,
                    "adjust_intonation_scale": False,
                    "adjust_volume_scale": True,
                    "adjust_pause_length": False,
                    "interrogative_upspeak": False,
                    "synthesis_morphing": False,
                    "sing": False,
                    "manage_library": False,
                    "return_resource_url": True,
                    "streaming_synthesis": True,
                    "apply_katakana_english": False,
                },
            }
            # MeanFlow 判定とサンプリング既定をクライアントから確認できるようにする。
            manifest.update(_manifest_sampling_fields(self.adapter))
            self._json(200, manifest)
        elif parsed.path == "/supported_devices":
            backend = self.adapter.backend_name
            self._json(200, {
                "cpu": backend in ("cpu", "radeon"),
                "cuda": backend in ("cuda", "trt"),
                "dml": backend == "radeon",
            })
        elif parsed.path == "/speaker_info":
            speaker_uuid = (parse_qs(parsed.query).get("speaker_uuid") or [""])[0]
            speaker_index = getattr(self.adapter, "speaker_index", None)
            if isinstance(speaker_index, dict):
                speaker = speaker_index.get(speaker_uuid)
            else:
                # Compatibility for adapters created before the index existed.
                speaker = next(
                    (item for item in self.adapter.speakers_json
                     if item.get("speaker_uuid") == speaker_uuid),
                    None,
                )
            if speaker is None:
                self._json(404, {"detail": "speaker not found"})
                return
            use_resource_url = (
                (parse_qs(parsed.query).get("resource_format") or [""])[0]
                == "url"
            )
            speaker = self._with_preset_styles([speaker])[0]
            self._json(200, self._speaker_info_payload(speaker, use_resource_url))
        elif parsed.path == "/is_initialized_speaker":
            self._json(200, True)
        elif parsed.path == "/user_dict":
            self._json(200, READING_DICTIONARY.snapshot())
        elif parsed.path == "/refresh":
            self.adapter.refresh()
            self._json(200, _speaker_list_payload(self.adapter.speakers_json))
        else:
            self._json(404, {"detail": "Not Found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        if not self._authorized():
            self._json(403, {"detail": "invalid local origin/session"})
            return
        try:
            if parsed.path == "/user_dict_word":
                params = parse_qs(parsed.query)
                word = make_word(params.get("surface", [""])[0],
                                 params.get("pronunciation", [""])[0],
                                 params.get("accent_type", ["0"])[0],
                                 params.get("priority", ["5"])[0])
                self._json(200, READING_DICTIONARY.put(word))
                return
            if parsed.path == "/import_user_dict":
                params = parse_qs(parsed.query)
                READING_DICTIONARY.import_words(self._body_json(),
                    params.get("override", ["false"])[0].lower() == "true")
                self._send(204, b"")
                return
            if parsed.path == "/audio_query":
                # VOICEVOX と同じく text と speaker は必須。空の text は許す。
                params = parse_qs(parsed.query, keep_blank_values=True)
                if "text" not in params:
                    raise RequestValidationError(
                        [_field_error(["query", "text"], "必須です", "missing")])
                _int_query_param(params, "speaker")
                is_v5 = getattr(getattr(self, "adapter", None), "model_generation", "v4") == "v5"
                query = {**_query(params["text"][0], is_v5=is_v5), **_url_irodori_fields(params)}
                query["irodori_text"] = params["text"][0]
                style = self._presets().style(_int_query_param(params, "speaker"))
                if style is not None:
                    # irodori_* は合成のときに話者（スタイル）から当てる。ここでは VOICEVOX にもある項目だけ写す
                    query.update({key: style[key] for key in preset_store.QUERY_FIELDS if key in style})
                self._json(200, query)
                return
            if parsed.path == "/audio_query_from_preset":
                params = parse_qs(parsed.query, keep_blank_values=True)
                if "text" not in params:
                    raise RequestValidationError(
                        [_field_error(["query", "text"], "必須です", "missing")])
                preset = self._presets().get(_int_query_param(params, "preset_id"))
                if preset is None:
                    self._json(422, {"detail": "該当するプリセットIDが見つかりません"})
                    return
                is_v5 = getattr(getattr(self, "adapter", None), "model_generation", "v4") == "v5"
                self._json(200, {
                    **_query(params["text"][0], is_v5=is_v5), "pauseLength": None, "pauseLengthScale": 1,
                    **{key: value for key, value in preset.items()
                       if key in preset_store.QUERY_FIELDS or key in IRODORI_QUERY_FIELDS},
                    **_url_irodori_fields(params), "irodori_text": params["text"][0]})
                return
            if parsed.path in ("/add_preset", "/update_preset"):
                preset = _check_preset(self._body_json())
                store = self._presets()
                used = [style["id"] for speaker in self.adapter.speakers_json for style in speaker.get("styles", [])]
                change = store.add if parsed.path == "/add_preset" else store.update
                self._json(200, change(preset, used))
                return
            if parsed.path == "/delete_preset":
                self._presets().delete(_int_query_param(parse_qs(parsed.query), "id"))
                self._drain_body()
                self._send(204, b"")
                return
            if parsed.path in ("/synthesis", "/cancellable_synthesis"):
                params = parse_qs(parsed.query)
                query, speaker, output = self._line(params, self._body_json())
                raw_wav = None
                with self._synthesis_turn() as ok:
                    if ok:
                        with (self._cancel_when_gone() if parsed.path == "/cancellable_synthesis"
                              else contextlib.nullcontext()):
                            raw_wav = self.adapter.synthesize(query, speaker)
                if ok and raw_wav is not None:
                    # Run CPU resampling / output formatting outside the GPU synthesis lock.
                    data = self._finish_wav(raw_wav, output)
                    self._send(200, data, "audio/wav")
                return
            if parsed.path == "/multi_synthesis":
                self._multi_synthesis(parse_qs(parsed.query), self._body_json(allow_list=True))
                return
            if parsed.path == "/streaming_synthesis":
                params = parse_qs(parsed.query)
                query, speaker, output = self._line(params, self._body_json())
                offset = _float_query_param(params, "start_offset", 0.0, above_zero=False)
                # 区切りの長さはエンジンが決める。形だけ確かめる
                _float_query_param(params, "segment_length", 0.3, above_zero=True)
                with self._synthesis_turn() as ok:
                    if ok:
                        self._stream_wav(query, speaker, output, offset)
                return
            if parsed.path == "/connect_waves":
                # VOICEVOX 互換: base64 の WAV の配列を、1本の WAV につなげて返す。
                waves = self._body_json(MAX_CONNECT_BODY_BYTES, allow_list=True)
                self._send(200, _connect_waves(waves), "audio/wav")
                return
            if parsed.path == "/irodori/synthesis_stream":
                params = parse_qs(parsed.query)
                speaker = _int_query_param(params, "speaker")
                query = self._body_json()
                _validate_query(query)
                with self._synthesis_turn() as ok:
                    if ok:
                        self._stream_synthesis(query, speaker)
                return
            if parsed.path == "/initialize_speaker":
                self._send(204, b"")
                return
            if parsed.path == "/irodori/tokenize":
                body = self._body_json()
                texts = body.get("texts") if isinstance(body, dict) else None
                adapter = getattr(self, "adapter", None)
                model_gen = getattr(adapter, "model_generation", None)
                is_v5 = model_gen == "v5"
                max_chars = MAX_TEXT_CHARS_V5 if is_v5 else MAX_TEXT_CHARS
                if (not isinstance(texts, list) or len(texts) > 20
                        or not all(isinstance(t, str) and len(t) <= max_chars for t in texts)):
                    raise ValueError(f"texts は {max_chars} 文字以内の文字列の配列（20件まで）で指定してください")
                apply_reading = bool(body.get("apply_reading", False)) if isinstance(body, dict) else False
                effective_texts = list(texts)
                if apply_reading:
                    default_eng = "off" if is_v5 else "katakana"
                    reading_opts = {
                        "english": str(body.get("english_reading") or default_eng),
                        "spacing": str(body.get("english_spacing") or "keep"),
                        "kana_style": str(body.get("kana_style") or "katakana"),
                    }
                    acting_flag = bool(body.get("acting_tags", getattr(adapter, "acting_tags", True))) and not is_v5
                    convert_kwargs = {**reading_opts, "preserve_tags": True} if is_v5 else reading_opts
                    effective_texts = [
                        READING_DICTIONARY.convert(
                            clean_pasted_text(str(t), acting_flag, preserve_tags=is_v5),
                            **convert_kwargs,
                        )
                        for t in texts
                    ]
                # アダプタが無い（テストなど）・モデル未読み込みなら既定のトークナイザで分ける
                tokenizer = getattr(adapter, "text_tokenizer", lambda: None)()
                # 合成と同じ境目で分ける（モデル未読み込みなら既定のトークナイザで表示する）
                line_token_split = str(body.get("token_split") or "on") if isinstance(body, dict) else "on"
                if line_token_split == "off":
                    threshold = None
                    bunsetsu = False
                else:
                    threshold = threshold_value(getattr(adapter, "token_split_threshold",
                                                        DEFAULT_TOKEN_SPLIT_THRESHOLD))
                    bunsetsu = bool(getattr(adapter, "token_split_bunsetsu", False))
                repo = getattr(adapter, "text_tokenizer_repo", None) if tokenizer is not None else None
                payload = describe_tokens(effective_texts, tokenizer, threshold, repo,
                                          bunsetsu=bunsetsu, model_generation=model_gen)
                if apply_reading:
                    payload["preparedTexts"] = [encode_notation(t) for t in effective_texts]
                self._json(200, payload)
                return
            self._json(404, {"detail": "Not Found"})
        except ClientGone:
            self.log_message("client went away; synthesis cancelled")
            self.close_connection = True
        except PresetNotFound as exc:
            self._json(422, {"detail": str(exc)})
        except RequestBodyError as exc:
            self.log_message("request rejected (%s): %s", exc.status, exc)
            self._json(exc.status, {"detail": str(exc)})
        except RequestValidationError as exc:
            self.log_message("request rejected (422): %s", exc)
            self._json(422, {"detail": exc.errors})
        except (ValueError, KeyError) as exc:
            self.log_message("request rejected (400): %s", exc)
            self._json(400, {"detail": str(exc)})
        except Exception as exc:
            self.log_message("request failed (500): %s", exc)
            self._json(500, {"detail": str(exc)})

    def _stream_synthesis(self, query: dict, speaker: int) -> None:
        """POST /irodori/synthesis_stream: /synthesis, but audio is sent as it is decoded.

        The body is a sequence of frames, each a little-endian uint32 length and a payload:
        a JSON header ({"sampleRate", "channels", "format": "s16le"}), then raw PCM frames,
        then a zero-length frame.  A length with the top bit set carries an error message
        instead (synthesis failed after the header went out).  The body is delimited by the
        connection closing (HTTP/1.0), so no Content-Length is sent.
        """
        started = False
        # 送った PCM。エディタはこれで WAV を組み直すので、前のセリフの latent を引くときの鍵になる。
        sent = new_pcm_hasher()

        def frame(payload: bytes, flag: int = 0) -> bytes:
            return struct.pack("<I", len(payload) | flag) + payload

        def start(rate: int) -> None:
            nonlocal started
            started = True
            self._start_stream("application/x-irodori-pcm-stream")
            header = {"sampleRate": rate, "channels": 1, "format": "s16le"}
            self.wfile.write(frame(json.dumps(header).encode("utf-8")))

        def send(data: bytes) -> None:
            self.wfile.write(frame(data))
            self.wfile.flush()
            sent.update(data)

        self.close_connection = True
        try:
            wav = self._synthesize_in_pieces(query, speaker, start, send)
            self.wfile.write(frame(b""))
            self.wfile.flush()
            alias = getattr(self.adapter, "remember_stream_alias", None)
            if alias is not None:
                alias(wav, sent.hexdigest())
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.log_message("stream client went away; synthesis cancelled")
        except Exception as exc:
            if not started:
                raise
            self.log_message("stream failed after the header was sent: %s", exc)
            try:
                self.wfile.write(frame(str(exc).encode("utf-8"), 0x80000000))
                self.wfile.flush()
            except OSError:
                pass

    def _start_stream(self, content_type: str) -> None:
        """長さを決めずに送り始める（終わりは接続を閉じて知らせる）。"""
        self.send_response(200)
        origin = self.headers.get("Origin")
        self.send_header("Vary", "Origin")
        if origin in ALLOWED_ORIGINS or self._compat_origin():
            self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

    def _synthesize_in_pieces(self, query: dict, speaker: int, start, send) -> bytes:
        """合成しながら、出来た所から 1ch の int16 を send へ渡す。start は最初の音の前に 1 回だけ呼ぶ。"""
        import numpy as np
        import soundfile as sf
        from stream_decode import stream_to

        samples = None

        def sink(data: bytes, rate: int) -> None:
            nonlocal samples
            if samples is None:
                start(rate)
                samples = 0
            send(data)
            samples += len(data) // 2

        with stream_to(sink):
            wav = self.adapter.synthesize(query, speaker)
        # The WAV is the authoritative result (tail trimmed, watermarked, ...).  Send
        # whatever the streamed windows did not already cover.
        from context_latents import _plain_pcm16_span
        span = _plain_pcm16_span(wav)
        if span is not None:
            total_samples, rate = span
            start_sample = min(samples or 0, total_samples)
            if samples is None:
                start(rate)
            if start_sample < total_samples:
                send(wav[44 + start_sample * 2 : 44 + total_samples * 2])
            return wav
        audio, rate = sf.read(io.BytesIO(wav), dtype="int16", always_2d=True)
        if samples is None:
            start(rate)
        rest = np.ascontiguousarray(audio[:, 0][samples or 0:])
        if rest.size:
            send(rest.tobytes())
        return wav

    def _stream_wav(self, query: dict, speaker: int, output: OutputFormat, offset: float) -> None:
        """POST /streaming_synthesis: 出来た所から送る WAV。

        全体の長さは作り終わるまで決まらないので、ヘッダーには大きな長さを書き、接続を閉じて終わりを知らせる。
        周波数の変換と途中からの再生は全体が要るので、作り終えてから普通の WAV で返す。
        """
        if output.resamples or offset > 0:
            data = self._speech(query, speaker, output)
            # 44 バイトのヘッダーは _speech の WAV のもの（手を加えない WAV も同じ形）
            rate = struct.unpack_from("<I", data, 24)[0]
            skip = min(int(offset * rate) * output.channels * 2, len(data) - 44)
            self._send(200, wav_header(rate, output.channels, len(data) - 44 - skip) + data[44 + skip:], "audio/wav")
            return
        out_rate = DEFAULT_RATE
        started = False

        def start(rate: int) -> None:
            nonlocal started, out_rate
            started, out_rate = True, rate
            self._start_stream("audio/wav")
            self.wfile.write(wav_header(rate, output.channels, 0x7FFFFFFC - 36) + output.silence(output.pre, rate))

        def send(data: bytes) -> None:
            self.wfile.write(output.chunk(data))
            self.wfile.flush()

        self.close_connection = True
        try:
            self._synthesize_in_pieces(query, speaker, start, send)
            self.wfile.write(output.silence(output.post, out_rate))
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.log_message("stream client went away; synthesis cancelled")
        except Exception as exc:
            if not started:
                raise
            self.log_message("stream failed after the header was sent: %s", exc)

    @contextlib.contextmanager
    def _cancel_when_gone(self):
        """合成中に接続が切れたら、音声に直している途中でも止める（/cancellable_synthesis）。"""
        from stream_decode import stream_to

        def sink(_data: bytes, _rate: int) -> None:
            if connection_closed(self.connection):
                raise ClientGone()

        with stream_to(sink):
            yield

    def _multi_synthesis(self, params: dict, queries) -> None:
        """POST /multi_synthesis: 複数の query をまとめて合成し、001.wav… の ZIP で返す。"""
        if not isinstance(queries, list) or not queries:
            raise RequestValidationError([_field_error(["body"], "音声クエリの配列を指定してください", "list_type")])
        lines = []
        for query in queries:
            if not isinstance(query, dict):
                raise RequestValidationError([_field_error(["body"], "音声クエリの配列を指定してください", "dict_type")])
            lines.append(self._line(params, query))
        if len({output.rate for _, _, output in lines}) > 1:
            self._json(422, {"detail": "サンプリングレートが異なるクエリがあります"})
            return
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as files:
            for number, (query, speaker, output) in enumerate(lines, start=1):
                raw_wav = None
                with self._synthesis_turn() as ok:  # 1 行ごとに順番を譲る
                    if not ok:
                        return
                    raw_wav = self.adapter.synthesize(query, speaker)
                files.writestr(f"{number:03d}.wav", self._finish_wav(raw_wav, output))
        self._send(200, archive.getbuffer(), "application/zip")

    def _change_dictionary(self, delete=False):
        if not self._authorized():
            return self._json(403, {"detail": "invalid local origin/session"})
        parsed = urlparse(self.path)
        if not parsed.path.startswith("/user_dict_word/"):
            return self._json(404, {"detail": "Not Found"})
        try:
            key = parsed.path.removeprefix("/user_dict_word/")
            if delete:
                READING_DICTIONARY.delete(key)
            else:
                params = parse_qs(parsed.query)
                word = make_word(params.get("surface", [""])[0],
                                 params.get("pronunciation", [""])[0],
                                 params.get("accent_type", ["0"])[0],
                                 params.get("priority", ["5"])[0])
                READING_DICTIONARY.put(word, key)
            self._send(204, b"")
        except KeyError as exc:
            self._json(404, {"detail": str(exc)})
        except (ValueError, TypeError) as exc:
            self._json(400, {"detail": str(exc)})
        except Exception as exc:
            self._json(500, {"detail": str(exc)})

    def do_PUT(self):
        self._change_dictionary()

    def do_DELETE(self):
        self._change_dictionary(delete=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda", "trt", "radeon"), default="cpu")
    parser.add_argument("--port", type=int, default=50021)
    parser.add_argument("--embed-dir", action="append", type=Path, default=[])
    parser.add_argument("--plan", type=Path, default=None)
    args = parser.parse_args(argv)
    tie_children_to_this_process()
    # Make the adapter self-contained when launched from the official editor
    # (which does not inherit the project's batch-file environment).
    os.environ.setdefault("IRODORI_RUNTIME_DIR", str(ROOT / "runtime"))
    os.environ.setdefault("IRODORI_CHECKPOINT", str(ROOT / "models" / "model.safetensors"))
    os.environ.setdefault("IRODORI_HF_HOME", str(ROOT / ".cache" / "huggingface"))
    os.environ.setdefault("IRODORI_CACHE_DIR", str(ROOT / ".cache" / "irodori-tts-cache"))
    adapter = VoicevoxAdapter(args.backend, args.port,
                              resolve_embed_dirs(args.embed_dir), args.plan,
                              progress_callback=_stderr_progress)
    if adapter.split_listed():
        import v5_split_dict
        v5_split_dict.Lookup(lambda message: print(message, file=sys.stderr, flush=True)).finish()
    Handler.adapter = adapter
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    console_ui.banner(
        "Irodori VOICEVOX engine",
        [("url", f"http://127.0.0.1:{args.port}"), ("backend", args.backend),
         ("checkpoint", str(adapter.checkpoint or "(unset)")),
         ("flow", f"{adapter.flow_parameterization} ({adapter.flow_parameterization_source})"),
         ("default steps", str(adapter.default_steps))],
        f"Irodori VOICEVOX engine: http://127.0.0.1:{args.port} backend={args.backend} "
        f"checkpoint={adapter.checkpoint or '(unset)'} "
        f"flow={adapter.flow_parameterization}({adapter.flow_parameterization_source}) "
        f"default_steps={adapter.default_steps}",
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
        adapter.tts.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
