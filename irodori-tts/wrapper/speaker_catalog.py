"""Shared speaker metadata for torch, TensorRT and the VOICEVOX adapter."""
from __future__ import annotations

import base64
import io
import json
import mimetypes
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


def icon_file_for(path: Path) -> Path | None:
    """話者のアイコンにする画像。無ければ None（同梱の絵を使う）。"""
    stem = speaker_stem(path)
    # 画面で切り抜いたアイコン（tachie_store.py）は、もう一度切り抜かずにそのまま使う
    chosen = path.with_name(stem + ".icon.png")
    if chosen.is_file() and chosen.stat().st_size <= 2_000_000:
        return chosen
    extensions = (".png", ".jpg", ".jpeg", ".webp")
    # A speaker may provide its UI icon in an ``icon`` directory.  Prefer it
    # over legacy sidecars so custom icons are used when both are present.
    icon_dirs = (path.parent / "icon", path.parent / stem / "icon")
    # The common layout keeps ``icon.png`` beside the speaker embedding.
    candidates = [path.with_name("icon" + ext) for ext in extensions]
    candidates += [directory / (stem + ext) for directory in icon_dirs for ext in extensions]
    candidates += [directory / ("icon" + ext) for directory in icon_dirs for ext in extensions]
    candidates += [path.with_name(stem + ext) for ext in extensions]
    candidates = [path.parent / "thumbnails" / (stem + ext) for ext in extensions] + candidates
    candidates += [path.with_suffix(ext) for ext in extensions]
    return next((i for i in candidates if i.is_file() and i.stat().st_size <= 2_000_000), None)


def thumbnail_for(path: Path) -> tuple[str, str] | None:
    """Find a raster icon/sidecar, falling back to the bundled default."""
    image = icon_file_for(path)
    if image is not None:
        if image.name == speaker_stem(path) + ".icon.png":
            return "image/png", base64.b64encode(image.read_bytes()).decode("ascii")
        mime = "image/png"
        raw = image.read_bytes()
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
        encoded = base64.b64encode(raw).decode("ascii")
        return mime, encoded
    return _fallback_icon()


# 母音ごとの口パーツ（あいうえお）。ファイル名は <stem>_mouth_<vowel>.png など。
MOUTH_SHAPES = ("n", "a", "i", "u", "e", "o")


def mouth_parts_for(path: Path) -> dict[str, str] | None:
    """Find optional per-vowel mouth parts beside the portrait.

    Returns a shape -> base64 payload map, or None when nothing matches, so the
    editor can fall back to the single open-mouth image.
    """
    stem = speaker_stem(path)
    extensions = (".png", ".jpg", ".jpeg", ".webp")
    parts: dict[str, str] = {}
    for shape in MOUTH_SHAPES:
        suffixes = (f"_mouth_{shape}", f".mouth-{shape}", f"_mouth{shape}")
        candidates = [path.parent / "thumbnails" / f"{stem}{suffix}{ext}"
                      for suffix in suffixes for ext in extensions]
        candidates += [path.with_name(f"{stem}{suffix}{ext}")
                       for suffix in suffixes for ext in extensions]
        for image in candidates:
            if image.is_file() and image.stat().st_size <= 2_000_000:
                mime = mimetypes.guess_type(image.name)[0] or "image/png"
                parts[shape] = base64.b64encode(image.read_bytes()).decode("ascii")
                break
    return parts or None


def mouth_open_thumbnail_for(path: Path) -> tuple[str, str] | None:
    """Find an optional open-mouth sidecar using simple, portable names."""
    stem = speaker_stem(path)
    suffixes = ("_open", ".open", ".mouth-open", "_mouth")
    extensions = (".png", ".jpg", ".jpeg", ".webp")
    candidates = [path.parent / "thumbnails" / f"{stem}{suffix}{ext}"
                  for suffix in suffixes for ext in extensions]
    candidates += [path.with_name(f"{stem}{suffix}{ext}")
                   for suffix in suffixes for ext in extensions]
    for image in candidates:
        if image.is_file() and image.stat().st_size <= 2_000_000:
            mime = mimetypes.guess_type(image.name)[0] or "image/png"
            return mime, base64.b64encode(image.read_bytes()).decode("ascii")
    return None


def blink_thumbnail_for(path: Path) -> tuple[str, str] | None:
    """Find an optional blink/eyes-closed sidecar."""
    stem = speaker_stem(path)
    suffixes = ("_blink", ".blink", "_eyes-closed", ".eyes-closed", "_eye-close", ".eye-close", "_close", "_me")
    extensions = (".png", ".jpg", ".jpeg", ".webp")
    candidates = [path.parent / "thumbnails" / f"{stem}{suffix}{ext}"
                  for suffix in suffixes for ext in extensions]
    candidates += [path.with_name(f"{stem}{suffix}{ext}")
                   for suffix in suffixes for ext in extensions]
    for image in candidates:
        if image.is_file() and image.stat().st_size <= 2_000_000:
            raw = image.read_bytes()
            mime = mimetypes.guess_type(image.name)[0] or "image/png"
            return mime, base64.b64encode(raw).decode("ascii")
    return None


def portrait_file_for(path: Path) -> Path | None:
    """話者の立ち絵にする画像。無ければ None（同梱の絵を使う）。"""
    images = [path.with_name(speaker_stem(path) + ext) for ext in (".png", ".jpg", ".jpeg", ".webp")]
    return next((i for i in images if i.is_file() and i.stat().st_size <= 8_000_000), None)


def portrait_for(path: Path) -> tuple[str, str] | None:
    """Return the original portrait, or the bundled SVG icon when absent."""
    image = portrait_file_for(path)
    if image is None:
        return _fallback_icon()
    mime = "image/png" if image.suffix.lower() == ".png" else (mimetypes.guess_type(image.name)[0] or "image/png")
    return mime, base64.b64encode(image.read_bytes()).decode("ascii")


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
