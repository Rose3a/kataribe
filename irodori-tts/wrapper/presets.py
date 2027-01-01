"""プリセット（VOICEVOX 互換）と、ほかのソフト向けのスタイル。

VOICEVOX のプリセットの項目に加えて、irodori_* の合成設定も入れられる。
irodori_as_style が true のプリセットは、その話者のスタイルとして /speakers に並ぶ。
話者を選ぶことしかできないソフトでも、保存した指示文やステップ数で読み上げられる。
"""
from __future__ import annotations

import json
import secrets
import threading
from pathlib import Path

MAX_PRESETS = 200
MAX_NAME_CHARS = 64
STYLE_FLAG = "irodori_as_style"
STYLE_ID = "irodori_style_id"

_SCALE = {"type": "number", "minimum": 0.0, "maximum": 100.0}
# VOICEVOX の Preset。required は本家と同じ
PRESET_FIELDS = {
    "id": {"type": "integer", "minimum": -(2**31), "maximum": 2**31 - 1},
    "name": {"type": "string", "maxLength": MAX_NAME_CHARS},
    "speaker_uuid": {"type": "string", "maxLength": 64},
    "style_id": {"type": "integer", "minimum": 0, "maximum": 2**31 - 1},
    "speedScale": {"type": "number", "minimum": 0.25, "maximum": 4.0},
    "pitchScale": {"type": "number"},
    "intonationScale": _SCALE,
    "volumeScale": _SCALE,
    "prePhonemeLength": {"type": "number", "minimum": 0.0, "maximum": 60.0},
    "postPhonemeLength": {"type": "number", "minimum": 0.0, "maximum": 60.0},
    "pauseLength": {**_SCALE, "nullable": True},
    "pauseLengthScale": _SCALE,
}
OPTIONAL_FIELDS = ("pauseLength", "pauseLengthScale")
REQUIRED_FIELDS = tuple(key for key in PRESET_FIELDS if key not in OPTIONAL_FIELDS)
# プリセットから /audio_query の応答へ写す項目
QUERY_FIELDS = tuple(key for key in PRESET_FIELDS if key not in ("id", "name", "speaker_uuid", "style_id"))
# セリフごとに変わるものと、音声そのもの（大きい）は入れられない
LINE_ONLY_FIELDS = frozenset({
    "irodori_text", "irodori_context_audio", "irodori_next_text", "irodori_prev_text",
    "irodori_reference_audio", "irodori_reference_strength", "irodori_seconds"})


class PresetNotFound(ValueError):
    pass


class PresetStore:
    def __init__(self, path: Path | None):
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._items: list[dict] | None = None

    def _load(self) -> list[dict]:
        if self._items is None:
            items = []
            if self.path is not None and self.path.exists():
                value = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
                    raise ValueError(f"プリセットのファイルを読めません: {self.path.name}")
                items = value
            self._items = items
        return self._items

    def _save(self, items: list[dict]) -> None:
        if self.path is None:
            raise ValueError("このエンジンではプリセットを保存できません")
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
        self._items = items

    def all(self) -> list[dict]:
        with self._lock:
            return [dict(item) for item in self._load()]

    def get(self, preset_id: int) -> dict | None:
        return next((item for item in self.all() if item.get("id") == preset_id), None)

    def style(self, style_id: int) -> dict | None:
        """スタイルとして並べたプリセットを、そのスタイル ID で探す。"""
        return next((item for item in self.styles() if item[STYLE_ID] == style_id), None)

    def styles(self) -> list[dict]:
        try:
            items = self.all()
        except (OSError, ValueError):  # ファイルが壊れていても、話者一覧と合成は止めない
            return []
        return [item for item in items if item.get(STYLE_FLAG) and isinstance(item.get(STYLE_ID), int)]

    def _with_style_id(self, preset: dict, kept: int | None, used: set[int]) -> dict:
        preset = {key: value for key, value in preset.items() if key != STYLE_ID}
        if preset.get(STYLE_FLAG):
            # 番号はほかのソフトに保存されるので、名前や中身を変えても変えず、消した番号も使い回さない
            while kept is None or kept in used:
                kept = secrets.randbelow(2**31 - 2) + 1
            preset[STYLE_ID] = kept
        return preset

    def add(self, preset: dict, used_style_ids=()) -> int:
        with self._lock:
            items = list(self._load())
            if len(items) >= MAX_PRESETS:
                raise ValueError(f"プリセットは最大{MAX_PRESETS}件までです")
            ids = {item.get("id") for item in items}
            if preset["id"] < 0 or preset["id"] in ids:
                preset = {**preset, "id": max([i for i in ids if isinstance(i, int)], default=-1) + 1}
            used = {*used_style_ids, *(item.get(STYLE_ID) for item in items)}
            items.append(self._with_style_id(preset, None, used))
            self._save(items)
            return preset["id"]

    def update(self, preset: dict, used_style_ids=()) -> int:
        with self._lock:
            items = list(self._load())
            for index, item in enumerate(items):
                if item.get("id") == preset["id"]:
                    others = {other.get(STYLE_ID) for other in items if other is not item}
                    items[index] = self._with_style_id(preset, item.get(STYLE_ID), {*used_style_ids, *others})
                    self._save(items)
                    return preset["id"]
            raise PresetNotFound("更新先のプリセットが存在しません")

    def delete(self, preset_id: int) -> None:
        with self._lock:
            items = list(self._load())
            left = [item for item in items if item.get("id") != preset_id]
            if len(left) == len(items):
                raise PresetNotFound("削除対象のプリセットが存在しません")
            self._save(left)
