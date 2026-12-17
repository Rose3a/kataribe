"""Synthesize the lines of a text file with the Python engine (in process) or a running Rust engine (HTTP),
with the same queries (speaker, seed = base + line index, steps), to compare their readings (tools/asr_v5_lines.py).

  python tools/synth_v5_lines.py --engine py   --model dena-ai/Irodori-TTS-v5-Small-PDD-4step --texts t.txt --out d/py
  python tools/synth_v5_lines.py --engine rust --url http://127.0.0.1:50199 --model ... --texts t.txt --out d/rust
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=("py", "rust"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--texts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--speaker", default="remielle")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--url", default="http://127.0.0.1:50199")
    ap.add_argument("--codec-decoder", default="w768-48k")
    args = ap.parse_args()
    texts = [t for t in args.texts.read_text(encoding="utf-8").splitlines() if t.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    if args.engine == "py":
        sys.path.insert(0, str(HERE))
        from capture_v5_ref import setup_env
        setup_env(args.model, args.codec_decoder)
        import editor_engine
        import os
        adapter = editor_engine.EditorAdapter()
        adapter.settings.update(backend="trt", model=args.model, codec_decoder=args.codec_decoder,
                                blockwise=True, blockwise_lookahead=False, low_vram=False)
        adapter.config_path = Path(os.devnull)
        sid = next(i for i, n in adapter.id_to_name.items() if n == args.speaker)

        def synth(query):
            return adapter.synthesize(query, sid)
    else:
        def call(method, path, body=None):
            data = None if body is None else json.dumps(body).encode()
            req = urllib.request.Request(args.url + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"} if data else {})
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.read()
        call("POST", "/irodori/settings", {"model": args.model, "codec_decoder": args.codec_decoder})
        sid = next(s["styles"][0]["id"] for s in json.loads(call("GET", "/speakers")) if s["name"] == args.speaker)

        def synth(query):
            return call("POST", f"/synthesis?speaker={sid}", query)

    t0 = time.perf_counter()
    for i, text in enumerate(texts):
        query = {"irodori_text": text, "kana": text, "irodori_seed": args.seed + i, "speedScale": 1.0}
        if args.steps is not None:
            query["irodori_steps"] = args.steps
        (args.out / f"{i:03d}.wav").write_bytes(synth(query))
    print(f"{args.engine}: {len(texts)} lines in {time.perf_counter() - t0:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
