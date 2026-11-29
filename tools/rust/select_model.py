"""Which checkpoint the Python engine has selected (editor-settings.json `model`), as JSON for the Rust installer:
{"checkpoint": path, "id": plan folder name, "label": text, "source": the `model` string}.
Run with the venv's Python:  python -I -X utf8 tools/rust/select_model.py"""
import json
import os
import re
import sys
from pathlib import Path

BOX = Path(os.environ["KATARIBE_HOME"]) if os.environ.get("KATARIBE_HOME") else Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(BOX / ".cache" / "huggingface"))
DEFAULT = "rose3/Irodori-TTS-v4.1-Small-Blockwise/bf16"

source = DEFAULT
try:
    source = str(json.loads((BOX / "irodori-tts" / "editor-settings.json").read_text(encoding="utf-8")).get("model") or DEFAULT).strip()
except (OSError, ValueError):
    pass

models = BOX / "models"
candidate = Path(source) if Path(source).is_absolute() else models / source
if candidate.is_dir() and (candidate / "model.safetensors").is_file():
    candidate = candidate / "model.safetensors"
if candidate.is_file() and candidate.suffix == ".safetensors":
    checkpoint = candidate
    label = candidate.parent.name if candidate.name == "model.safetensors" else candidate.stem
else:
    parts = source.strip("/").split("/")
    repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
    filename = (sub + "/" if sub else "") + "model.safetensors"
    from huggingface_hub import hf_hub_download
    try:
        checkpoint = Path(hf_hub_download(repo, filename, local_files_only=True))
    except Exception:  # not cached yet: download it (the Python engine would do the same on first use)
        checkpoint = Path(hf_hub_download(repo, filename))
    label = repo.split("/")[-1] + (f" ({sub})" if sub else "")
slug = re.sub(r"[^a-z0-9]+", "-", source.lower().replace("irodori-tts-", "")).strip("-") or "model"
print(json.dumps({"checkpoint": str(checkpoint), "id": slug, "label": label, "source": source}, ensure_ascii=False))
