"""話者に付ける PSD の立ち絵。話者ファイルの隣に、ふつうの名前のファイルとして置く。

    <話者>.psd          配られている PSD そのまま（手で置いてもよい）
    <話者>.pfv          表情の組み合わせ。PSDTool のお気に入りと同じ書式
    <話者>.tachie.txt   ZIP に入っていた説明・利用条件
    <話者>.tachie.json  いまの着せ替えと、口・目に使うレイヤー（画面で直した分だけ）
    <話者>.icon.png     画面で切り抜いたアイコン

PSD の中身はエディタが読む。ここでは絵を描かない。
"""
from __future__ import annotations

import json
import os
import struct
import zipfile
import zlib
from pathlib import Path

from speaker_catalog import icon_file_for, portrait_file_for, speaker_stem

MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_TEXT_BYTES = 1024 * 1024
MAX_CONFIG_BYTES = 256 * 1024
PSD_EXTENSIONS = (".psd", ".psb")
PFV_HEADER = "[PSDToolFavorites-v1]"
# 画面に出す大きさには十分な高さ。同じ絵の大小が入った ZIP では、これを満たすいちばん小さいものを勧める
ENOUGH_HEIGHT = 1000


def _side(speaker_file: Path, suffix: str) -> Path:
    return speaker_file.with_name(speaker_stem(speaker_file) + suffix)


def _psd_size(head: bytes) -> tuple[int, int]:
    """先頭 26 バイトから (幅, 高さ)。表示できない種類なら ValueError。"""
    if len(head) < 26 or head[:4] != b"8BPS":
        raise ValueError("PSD（.psd / .psb）か、PSD の入った ZIP を選んでください")
    height, width, _depth, mode = struct.unpack(">IIHH", head[14:26])
    if mode not in (1, 2, 3, 4):  # グレー・インデックス・RGB・CMYK
        raise ValueError("この PSD のカラーモードには対応していません。RGB カラーで保存し直してください")
    return width, height


def _decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "cp932", "utf-16"):
        try:
            return raw.decode(encoding)
        except UnicodeError:
            continue
    return raw.decode("utf-8", "replace")


def _zip_name(info: zipfile.ZipInfo) -> str:
    """日本語 Windows で作った ZIP の文字化けを直す。"""
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("cp932")
    except UnicodeError:
        return info.filename


def _write(path: Path, data: bytes) -> None:
    import threading
    partial = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.partial")
    try:
        partial.write_bytes(data)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def _read_zip_bounded(archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    with archive.open(info) as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError("ZIP 内のテキストが大きすぎます")
    return data


def find_psd(speaker_file: Path) -> Path | None:
    return next((p for p in (_side(speaker_file, ext) for ext in PSD_EXTENSIONS) if p.is_file()), None)


def _read_text(path: Path, limit: int) -> str | None:
    if not path.is_file() or path.stat().st_size > limit:
        return None
    return _decode_text(path.read_bytes())


def describe(speaker_file: Path) -> dict:
    """エディタに渡す立ち絵の情報。PSD が無ければ psd は None。"""
    psd = find_psd(speaker_file)
    config = None
    raw = _read_text(_side(speaker_file, ".tachie.json"), MAX_CONFIG_BYTES)
    if raw is not None:
        try:
            value = json.loads(raw)
            config = value if isinstance(value, dict) else None
        except ValueError:
            pass  # 手で直して壊れた設定は、無いものとして扱う
    stat = psd.stat() if psd else None
    return {
        "psd": {"version": f"{stat.st_mtime_ns}-{stat.st_size}", "bytes": stat.st_size,
                "name": (config or {}).get("sourceName") or psd.name} if psd and stat else None,
        "config": config,
        "pfv": _read_text(_side(speaker_file, ".pfv"), MAX_TEXT_BYTES),
        "readme": _read_text(_side(speaker_file, ".tachie.txt"), MAX_TEXT_BYTES),
        "hasIcon": icon_file_for(speaker_file) is not None,
        "hasPortrait": portrait_file_for(speaker_file) is not None,
    }


def _zip_choices(archive: zipfile.ZipFile) -> list[dict]:
    choices = []
    for info in archive.infolist():
        name = _zip_name(info)
        if info.is_dir() or name.startswith("__MACOSX/") or not name.lower().endswith(PSD_EXTENSIONS):
            continue
        with archive.open(info) as source:
            try:
                width, height = _psd_size(source.read(26))
            except ValueError:
                continue
        choices.append({"entry": info.filename, "name": name, "width": width, "height": height,
                        "bytes": info.file_size})
    # 勧めるものを先頭に
    choices.sort(key=lambda c: (c["height"] < ENOUGH_HEIGHT, c["bytes"] if c["height"] >= ENOUGH_HEIGHT else -c["height"]))
    return choices


def install(speaker_file: Path, uploaded: Path, name: str = "", entry: str | None = None) -> dict:
    """受け取ったファイル（PSD か ZIP）を話者の立ち絵にする。uploaded は同じフォルダの一時ファイル。

    ZIP に PSD が 2 つ以上あって entry が無ければ、何も変えずに {"choices": [...]} を返す。"""
    name = Path(str(name).replace("\\", "/")).name[:200]
    pfv = readme = None
    extracted = None
    try:
        if zipfile.is_zipfile(uploaded):
            with zipfile.ZipFile(uploaded) as archive:
                choices = _zip_choices(archive)
                if not choices:
                    raise ValueError("ZIP の中に使える PSD が見つかりません")
                if entry is None and len(choices) > 1:
                    return {"choices": choices}
                chosen = next((c for c in choices if entry is None or c["entry"] == entry), None)
                if chosen is None:
                    raise ValueError("選んだ PSD が ZIP の中にありません")
                if chosen["bytes"] > MAX_UPLOAD_BYTES:
                    raise ValueError("PSD が大きすぎます（512MB まで）")
                extracted = uploaded.with_name(uploaded.name + ".psd")
                with archive.open(chosen["entry"]) as source, extracted.open("wb") as target:
                    left = MAX_UPLOAD_BYTES  # 申告より大きく膨らむ ZIP はここで止める
                    while chunk := source.read(min(1 << 20, left + 1)):
                        left -= len(chunk)
                        if left < 0:
                            raise ValueError("PSD が大きすぎます（512MB まで）")
                        target.write(chunk)
                texts = [i for i in archive.infolist() if not i.is_dir() and i.file_size <= MAX_TEXT_BYTES]
                readme_bytes = 0
                for info in texts:
                    lower = _zip_name(info).lower()
                    if lower.endswith(".pfv") and pfv is None:
                        try:
                            pfv = _decode_text(_read_zip_bounded(archive, info, MAX_TEXT_BYTES))
                        except ValueError:
                            continue
                    elif lower.endswith(".txt") and readme_bytes < MAX_TEXT_BYTES:
                        try:
                            raw_txt = _read_zip_bounded(archive, info, MAX_TEXT_BYTES - readme_bytes)
                        except ValueError:
                            continue
                        readme_bytes += len(raw_txt)
                        piece = _decode_text(raw_txt).strip()
                        if piece:
                            readme = (readme + "\n\n" if readme else "") + piece
                name = Path(chosen["name"]).name
        source = extracted or uploaded
        with source.open("rb") as handle:
            head = handle.read(26)
        _psd_size(head)
        extension = ".psb" if head[4:6] == b"\x00\x02" else ".psd"
        # 前の絵の着せ替え・表情・説明・切り抜いたアイコンは、別の絵のものなので残さない。
        # 初めて PSD を付けるときは、前から選んであったアイコンを残す
        delete(speaker_file, keep_icon=find_psd(speaker_file) is None)
        os.replace(source, _side(speaker_file, extension))
        _write(_side(speaker_file, ".tachie.json"),
               json.dumps({"sourceName": name} if name else {}, ensure_ascii=False).encode("utf-8"))
        if pfv and pfv.startswith(PFV_HEADER):
            _write(_side(speaker_file, ".pfv"), pfv.encode("utf-8"))
        if readme:
            _write(_side(speaker_file, ".tachie.txt"), readme.encode("utf-8"))
        return describe(speaker_file)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as exc:  # 壊れた・パスワード付きの ZIP
        raise ValueError(f"ZIP を開けませんでした（{exc}）") from exc
    finally:
        uploaded.unlink(missing_ok=True)
        if extracted is not None:
            extracted.unlink(missing_ok=True)


def save(speaker_file: Path, payload: dict) -> dict:
    """着せ替え・口と目の割り当て（config）と、表情（pfv）を保存する。送られた項目だけ書く。"""
    if find_psd(speaker_file) is None:
        raise ValueError("この話者には PSD の立ち絵がありません")
    writes = []
    if payload.get("config") is not None:
        if not isinstance(payload["config"], dict):
            raise ValueError("config はオブジェクトで指定してください")
        body = json.dumps(payload["config"], ensure_ascii=False, indent=1).encode("utf-8")
        if len(body) > MAX_CONFIG_BYTES:
            raise ValueError("立ち絵の設定が大きすぎます")
        writes.append((_side(speaker_file, ".tachie.json"), body))
    if payload.get("pfv") is not None:
        text = payload["pfv"]
        if not isinstance(text, str) or not text.startswith(PFV_HEADER):
            raise ValueError("表情のファイル（.pfv）の形式が違います")
        body = text.encode("utf-8")
        if len(body) > MAX_TEXT_BYTES:
            raise ValueError("表情のファイルが大きすぎます")
        writes.append((_side(speaker_file, ".pfv"), body))
    for path, body in writes:
        _write(path, body)
    return describe(speaker_file)


def save_icon(speaker_file: Path, png: bytes | None) -> None:
    path = _side(speaker_file, ".icon.png")
    if png is None:
        path.unlink(missing_ok=True)
    else:
        _write(path, png)


def delete(speaker_file: Path, keep_icon: bool = False) -> None:
    for suffix in (*PSD_EXTENSIONS, ".pfv", ".tachie.txt", ".tachie.json", *(() if keep_icon else (".icon.png",))):
        _side(speaker_file, suffix).unlink(missing_ok=True)
