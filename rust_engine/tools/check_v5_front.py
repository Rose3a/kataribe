"""Compare the Rust v5 text front end (kataribe-rs v5-front) with the Python engine on many lines.

Python side, as voicevox_engine._synthesize does it for a v5 model (english off, split on, threshold not none):
  text = READING_DICTIONARY.convert(clean_pasted_text(raw, False, preserve_tags=True), english="off", preserve_tags=True)
  ids  = tokenizer.encode(normalize_text(text, preserve_tags=True).strip())  under active_threshold(listed=True)
  untagged = tokenizer.encode(tag_dropout_text(normalized))

usage: python tools/check_v5_front.py <texts.txt> <model_dir> [--repo Aratako/Irodori-TTS-v5-Small]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BOX = Path(os.environ.get("KATARIBE_HOME", ROOT.parent.parent / "kataribe"))
sys.path.insert(0, str(BOX / "irodori-tts" / "wrapper"))
sys.path.insert(0, str(BOX / "runtime" / "irodori-v5"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("texts")
    ap.add_argument("model_dir")
    ap.add_argument("--repo", default="Aratako/Irodori-TTS-v5-Small")
    ap.add_argument("--exe", default=str(ROOT / "target" / "release" / "kataribe-rs.exe"))
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from irodori_tts_v5 import checkpoint as ck
    from irodori_tts_v5.text_normalization import normalize_text, tag_dropout_text
    from reading_dictionary import READING_DICTIONARY
    from text_cleanup import clean_pasted_text
    from token_split import active_threshold, install_split_encoding

    path = hf_hub_download(args.repo, "model.safetensors")
    _, flat, _ = ck.read_export_header(path)
    model_cfg, _ = ck.split_export_config(flat)
    cfg = ck.read_v5_model_config(model_cfg)
    tok = ck.load_tokenizer(path, cfg)
    install_split_encoding(tok)

    lines = [l.replace("\\n", "\n") for l in Path(args.texts).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = ROOT / "capture_v5ref" / "front_rust.jsonl"
    subprocess.run([args.exe, "v5-front", args.model_dir, args.texts, str(out)], check=True,
                   env={**os.environ, "KATARIBE_HOME": str(BOX)})
    rust = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(rust) == len(lines), (len(rust), len(lines))
    bad = {"engine": 0, "normalized": 0, "ids": 0, "untagged": 0}
    shown = 0
    for raw, r in zip(lines, rust):
        engine = READING_DICTIONARY.convert(clean_pasted_text(raw, False, preserve_tags=True), english="off",
                                            kana_style="katakana", spacing="keep", preserve_tags=True)
        norm = normalize_text(engine, preserve_tags=True).strip()
        with active_threshold(None, bunsetsu=False, listed=True):
            ids = tok.encode(norm).tolist() if norm else None
            untag = tag_dropout_text(norm) if norm else None
            uids = tok.encode(untag).tolist() if untag is not None else None
        diffs = []
        if engine != r["engine"]:
            diffs.append(("engine", engine, r["engine"]))
        if norm and norm != r.get("normalized"):
            diffs.append(("normalized", norm, r.get("normalized")))
        if ids is not None and ids != r.get("ids"):
            diffs.append(("ids", ids, r.get("ids")))
        if uids != r.get("untagged") and ids is not None:
            diffs.append(("untagged", uids, r.get("untagged")))
        for k, *_ in diffs:
            bad[k] += 1
        if diffs and shown < 12:
            shown += 1
            print(f"--- {raw!r}")
            for k, py, rs in diffs:
                print(f"  {k}: py={py!r}\n  {' ' * len(k)}  rs={rs!r}")
    print(f"{len(lines)} lines; differ: {bad}")


if __name__ == "__main__":
    main()
