"""Shared speaker metadata for torch, TensorRT and the VOICEVOX adapter."""
from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import re
from functools import lru_cache
from pathlib import Path


FALLBACK_ICON_PATH = (
    Path(__file__).resolve().parents[2] / "speakers" / "thumbnails" / "default-speaker.png"
)

# Stable ASCII identifiers are retained in filenames, API IDs, and saved
# projects. The editor must use the approved name for any user-facing label.
SPEAKER_DISPLAY_NAMES = {
    "tsukuyomi": "つくよみちゃん",
}


def display_name_for(speaker_name: str) -> str:
    """Return the user-facing name for a stable internal speaker identifier."""
    return SPEAKER_DISPLAY_NAMES.get(speaker_name, speaker_name)


def speaker_stem(path: Path) -> str:
    """Speaker name of an embedding file, shared by all of its model variants.

    ``tsukuyomi.1280.speaker.safetensors`` (v4-Large) and
    ``tsukuyomi.v5.speaker.safetensors`` (v5-Small) are variants of ``tsukuyomi``:
    the generation/width tags are dropped so all variants share the speaker ID,
    images (``tsukuyomi.png`` ...) and credits.
    """
    name = path.name
    if name.endswith(".voice.json"):
        # 声づくりの声（voice_design.py）。ID がそのまま話者名になる
        return name[: -len(".voice.json")]
    if not name.endswith(".speaker.safetensors"):
        return path.stem
    return _VARIANT_TAG.sub("", name[: -len(".speaker.safetensors")])


def speaker_generation_from_name(path: Path) -> str | None:
    """Generation tag before ``.speaker.safetensors`` (e.g. ``'v5'``), or None."""
    name = path.name
    if not name.endswith(".speaker.safetensors"):
        return None
    match = _GEN_TAG.search(name[: -len(".speaker.safetensors")])
    return match.group(1) if match else None


def has_width_tag(path: Path) -> bool:
    """True for a width-specific variant such as ``tsukuyomi.1280.speaker.safetensors``."""
    name = path.name
    return (name.endswith(".speaker.safetensors")
            and bool(_DIM_TAG.search(name[: -len(".speaker.safetensors")])))


def has_variant_tag(path: Path) -> bool:
    """True for a generation- or width-specific variant (e.g. ``.v5`` or ``.1280``)."""
    name = path.name
    if not name.endswith(".speaker.safetensors"):
        return False
    base = name[: -len(".speaker.safetensors")]
    return bool(_DIM_TAG.search(base) or _GEN_TAG.search(base))


# Optional generation tag (e.g. ".v5") and/or embedding-width tag (".1280")
# before ".speaker.safetensors".
_GEN_TAG = re.compile(r"\.(v5)(?=(?:\.\d{2,5})?$)")
_DIM_TAG = re.compile(r"\.\d{2,5}$")
_VARIANT_TAG = re.compile(r"(?:\.v5)?(?:\.\d{2,5})?$")


_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def _existing(candidates, max_bytes: int, dir_cache: dict[Path, set[str]] | None = None):
    """(フォルダ, ファイル名) の候補のうち、実際にある画像を順に返す。

    候補は 1 人あたり 200 個以上あり、1 つずつ有無を聞くと話者 100 人で数秒かかる。
    フォルダの一覧を 1 回だけ読み、名前があるものだけを確かめる。
    """
    fold = str.lower if os.name == "nt" else str  # Windows は大文字と小文字を区別しない
    listed: dict[Path, set[str]] = dir_cache if dir_cache is not None else {}
    for folder, name in candidates:
        names = listed.get(folder)
        if names is None:
            try:
                names = set(fold("/".join(os.listdir(folder))).split("/"))
            except OSError:
                names = set()
            listed[folder] = names
        if fold(name) in names:
            image = folder / name
            if image.is_file() and image.stat().st_size <= max_bytes:
                yield image


def _sidecars(path: Path, suffixes):
    """話者名に ``suffixes`` を付けた画像の候補。``thumbnails`` フォルダを先に見る。"""
    stem = speaker_stem(path)
    return [(folder, stem + suffix + ext)
            for folder in (path.parent / "thumbnails", path.parent)
            for suffix in suffixes for ext in _IMAGE_EXTENSIONS]


@lru_cache(maxsize=64)
def _encoded_cached(path_str: str, _mtime_ns: int, _size: int) -> tuple[str, str]:
    image = Path(path_str)
    mime = mimetypes.guess_type(image.name)[0] or "image/png"
    return mime, base64.b64encode(image.read_bytes()).decode("ascii")


def _encoded(image: Path) -> tuple[str, str]:
    try:
        st = image.stat()
        return _encoded_cached(str(image), st.st_mtime_ns, st.st_size)
    except OSError:
        mime = mimetypes.guess_type(image.name)[0] or "image/png"
        return mime, base64.b64encode(image.read_bytes()).decode("ascii")


def icon_file_for(path: Path, dir_cache: dict[Path, set[str]] | None = None) -> Path | None:
    """話者のアイコンにする画像。無ければ None（同梱の絵を使う）。"""
    stem, here = speaker_stem(path), path.parent
    # A speaker may provide its UI icon in an ``icon`` directory.  Prefer it
    # over legacy sidecars so custom icons are used when both are present.
    icon_dirs = (here / "icon", here / stem / "icon")
    places = [(here / "thumbnails", stem),
              (here, "icon"),  # The common layout keeps ``icon.png`` beside the speaker embedding.
              *((directory, stem) for directory in icon_dirs),
              *((directory, "icon") for directory in icon_dirs),
              (here, stem),
              (here, path.stem)]
    # 画面で切り抜いたアイコン（tachie_store.py）があれば、それを使う
    candidates = [(here, stem + ".icon.png")]
    candidates += [(folder, name + ext) for folder, name in places for ext in _IMAGE_EXTENSIONS]
    return next(_existing(candidates, 2_000_000, dir_cache=dir_cache), None)


@lru_cache(maxsize=256)
def _square_icon(image: str, _mtime_ns: int, _size: int) -> str:
    """アイコン用に切り抜いた PNG（base64）。画像が変わらない限り、作ったものを使い回す。"""
    raw = Path(image).read_bytes()
    try:
        from PIL import Image
        source = Image.open(io.BytesIO(raw)).convert("RGBA")
        alpha = source.getchannel("A")
        bbox = alpha.getbbox()
        if bbox:
            left, top, right, bottom = bbox
            width, height = right - left, bottom - top
            # Prefer the face/upper body for the square UI thumbnail.
            side = max(width, int(height * 0.72))
            center_x = (left + right) // 2
            center_y = top + int(height * 0.36)
            crop_left = max(0, min(source.width - side, center_x - side // 2))
            crop_top = max(0, min(source.height - side, center_y - side // 2))
            source = source.crop((crop_left, crop_top, crop_left + side, crop_top + side))
        source.thumbnail((512, 512), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
        canvas.alpha_composite(source, ((512 - source.width) // 2, (512 - source.height) // 2))
        output = io.BytesIO()
        canvas.save(output, format="PNG", optimize=True)
        raw = output.getvalue()
    except Exception:
        pass
    return base64.b64encode(raw).decode("ascii")


def thumbnail_for(path: Path, dir_cache: dict[Path, set[str]] | None = None) -> tuple[str, str] | None:
    """Find a raster icon/sidecar, falling back to the bundled default."""
    image = icon_file_for(path, dir_cache=dir_cache)
    if image is not None:
        if image.name == speaker_stem(path) + ".icon.png":
            return "image/png", base64.b64encode(image.read_bytes()).decode("ascii")
        stat = image.stat()
        return "image/png", _square_icon(str(image), stat.st_mtime_ns, stat.st_size)
    return _fallback_icon()


# 母音ごとの口パーツ（あいうえお）。ファイル名は <stem>_mouth_<vowel>.png など。
MOUTH_SHAPES = ("n", "a", "i", "u", "e", "o")


def mouth_parts_for(path: Path, dir_cache: dict[Path, set[str]] | None = None) -> dict[str, str] | None:
    """Find optional per-vowel mouth parts beside the portrait.

    Returns a shape -> base64 payload map, or None when nothing matches, so the
    editor can fall back to the single open-mouth image.
    """
    wanted = {shape: _sidecars(path, (f"_mouth_{shape}", f".mouth-{shape}", f"_mouth{shape}"))
              for shape in MOUTH_SHAPES}
    found = set(_existing([c for candidates in wanted.values() for c in candidates], 2_000_000, dir_cache=dir_cache))
    if not found:
        return None
    parts: dict[str, str] = {}
    for shape, candidates in wanted.items():
        image = next((folder / name for folder, name in candidates if folder / name in found), None)
        if image is not None:
            parts[shape] = _encoded(image)[1]
    return parts


def mouth_open_thumbnail_for(path: Path, dir_cache: dict[Path, set[str]] | None = None) -> tuple[str, str] | None:
    """Find an optional open-mouth sidecar using simple, portable names."""
    image = next(_existing(_sidecars(path, ("_open", ".open", ".mouth-open", "_mouth")), 2_000_000, dir_cache=dir_cache), None)
    return _encoded(image) if image is not None else None


def blink_thumbnail_for(path: Path, dir_cache: dict[Path, set[str]] | None = None) -> tuple[str, str] | None:
    """Find an optional blink/eyes-closed sidecar."""
    suffixes = ("_blink", ".blink", "_eyes-closed", ".eyes-closed", "_eye-close", ".eye-close", "_close", "_me")
    image = next(_existing(_sidecars(path, suffixes), 2_000_000, dir_cache=dir_cache), None)
    return _encoded(image) if image is not None else None


def portrait_file_for(path: Path, dir_cache: dict[Path, set[str]] | None = None) -> Path | None:
    """話者の立ち絵にする画像。無ければ None（同梱の絵を使う）。"""
    stem = speaker_stem(path)
    return next(_existing([(path.parent, stem + ext) for ext in _IMAGE_EXTENSIONS], 8_000_000, dir_cache=dir_cache), None)


def portrait_for(path: Path, dir_cache: dict[Path, set[str]] | None = None) -> tuple[str, str] | None:
    """Return the original portrait, or the bundled SVG icon when absent."""
    image = portrait_file_for(path, dir_cache=dir_cache)
    if image is None:
        return _fallback_icon()
    return _encoded(image)


def credit_for(path: Path) -> str | None:
    """Show a speaker's credit.txt below its portrait when provided."""
    return _read_credit(path, ("credit.txt",))


def policy_for(path: Path) -> str | None:
    """Prefer the full credit notice over abbreviated JSON artwork metadata."""
    return _read_credit(path, ("credit.txt", "credits.json"))


def _read_credit(path: Path, filenames: tuple[str, ...]) -> str | None:
    candidates = (path.parent / filename for filename in filenames)
    for metadata in candidates:
        if not metadata.is_file() or metadata.stat().st_size > 64_000:
            continue
        try:
            if metadata.suffix.lower() == ".json":
                value = json.loads(metadata.read_text(encoding="utf-8"))
                if isinstance(value, str):
                    credit = value.strip()
                elif isinstance(value, dict):
                    fields = ("credit", "text", "illustrator", "artist")
                    values = [str(value[key]).strip() for key in fields
                              if value.get(key)]
                    credit = "\n".join(values)
                else:
                    credit = ""
            else:
                credit = metadata.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
            continue
        if credit:
            return credit
    return None


def _fallback_icon() -> tuple[str, str] | None:
    """Return the bundled default portrait for speakers without artwork."""
    if not FALLBACK_ICON_PATH.is_file() or FALLBACK_ICON_PATH.stat().st_size > 8_000_000:
        return None
    stat = FALLBACK_ICON_PATH.stat()
    return _cached_fallback_icon(stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=2)
def _cached_fallback_icon(_mtime_ns: int, _size: int) -> tuple[str, str]:
    return "image/png", base64.b64encode(FALLBACK_ICON_PATH.read_bytes()).decode("ascii")


def speaker_catalog(embed_dirs, speaker_paths=None):
    """Return deduplicated speakers with optional VOICEVOX image data."""
    result = []
    seen = set()
    if speaker_paths is None:
        speaker_paths = (
            (speaker_stem(path), path)
            for directory in embed_dirs
            for path in sorted(Path(directory).rglob("*.safetensors"))
        )
    for name, path in speaker_paths:
        if name in seen:
            continue
        seen.add(name)
        result.append((name, thumbnail_for(path)))
    return result
