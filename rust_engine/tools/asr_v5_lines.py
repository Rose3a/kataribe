"""Transcribe the WAVs of tools/synth_v5_lines.py with Haas-ASR (TRT encoder) and score them with jacer.

Run with the haas_asr venv (work/haas_asr/.venv):
  .venv/Scripts/python.exe <this> <texts.txt> <dir> [<dir> ...]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# HAAS_DIR, else <KATARIBE_HOME>/work/haas_asr (KATARIBE_HOME defaults to the kataribe folder next to kataribe-rust)
_HOME = Path(os.environ.get("KATARIBE_HOME") or Path(__file__).resolve().parents[3] / "kataribe")
HAAS = Path(os.environ.get("HAAS_DIR") or _HOME / "work" / "haas_asr")
sys.path.insert(0, str(HAAS))
os.chdir(HAAS)


def main() -> None:
    texts = [t for t in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if t.strip()]
    dirs = [Path(d) for d in sys.argv[2:]]
    import kda_torch
    kda_torch.install()
    import haas_asr
    import jacer
    import trt_encoder
    model = haas_asr.load_model("third-intelligence/Haas-ja-v1.0")
    trt_encoder.install(model)
    for d in dirs:
        wavs = [d / f"{i:03d}.wav" for i in range(len(texts))]
        audio = [haas_asr.load_audio(str(p)) for p in wavs]
        hyps = [h.text.strip() for h in model.transcribe(audio, batch_size=16, verbose=False)]
        scores = jacer.cer(texts, hyps, jacer.METRICS)
        per = [jacer.cer([r], [h], ["cer_kana"])["cer_kana"] for r, h in zip(texts, hyps)]
        bad = sum(1 for x in per if x > 0.1)
        (d / "asr.jsonl").write_text("\n".join(json.dumps({"i": i, "ref": r, "hyp": h, "cer_kana": c}, ensure_ascii=False)
                                               for i, (r, h, c) in enumerate(zip(texts, hyps, per))) + "\n", encoding="utf-8")
        print(f"{d.name}: " + " ".join(f"{k}={v * 100:.2f}%" for k, v in scores.items()) + f"  lines>10%: {bad}")


if __name__ == "__main__":
    main()
