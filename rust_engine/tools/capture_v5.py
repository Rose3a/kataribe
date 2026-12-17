"""Capture Python reference inputs, outputs, and timings for Irodori-TTS v5 PDD 4-step W8A8
with a 64-token speaker (`remielle_warm64`) and distilled 48 kHz `w768-48k` 2D FP16 codec.

Outputs `capture_v5/line{i}.safetensors` and `line{i}.json` for `kataribe-rs synth-v5`.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE_DIR = HERE.parent
KATARIBE_HOME = Path(os.environ.get("KATARIBE_HOME") or ENGINE_DIR.parent.parent / "kataribe")
V5_RUNTIME_DIR = KATARIBE_HOME / "runtime" / "irodori-v5"
WRAPPER_DIR = KATARIBE_HOME / "irodori-tts" / "wrapper"

TEXTS = [
    ("short", "おはようございます。", False),
    ("medium", "こんにちは、私はAIです。これは音声合成のテストです。聞こえますか？", False),
    (
        "long",
        "今日はとても良い天気ですね。朝から散歩に出かけて、近所の公園でコーヒーを"
        "飲みました。帰り道に本屋へ寄って、前から気になっていた小説を買いました。"
        "夜はゆっくり読書をして過ごそうと思います。",
        False,
    ),
    ("chain0", "昨日の夜に買ったばかりのコーヒーメーカーなんだけど", False),
    ("chain1", "今朝さっそく使ってみたら、めちゃくちゃ美味しかったんだよね。", True),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=KATARIBE_HOME / "work/pdd_eval/w8a8/Irodori-TTS-v5-Small-PDD-4step-W8A8/model.safetensors",
    )
    ap.add_argument(
        "--dit-plan",
        type=Path,
        default=KATARIBE_HOME / "work/pdd_eval/plans/Irodori-TTS-v5-Small-PDD-4step-W8A8/v5_w8a8.plan",
    )
    ap.add_argument(
        "--codec-plan",
        type=Path,
        default=KATARIBE_HOME / ".cache/trt-codec/733302480a8b331e281c37961bd60c29ea883ad4fdc977d6fb018ac3a1bc9f00/codec_fp16.plan",
    )
    ap.add_argument(
        "--speaker-file",
        type=Path,
        default=KATARIBE_HOME / "speakers/学習した話者/remielle_warm64/remielle_warm64.v5.speaker.safetensors",
    )
    ap.add_argument("--out", type=Path, default=ENGINE_DIR / "capture_v5")
    ap.add_argument("--seed", type=int, default=4763674)
    ap.add_argument("--repeat", type=int, default=5)
    args = ap.parse_args()

    os.environ.setdefault("HF_HOME", str(KATARIBE_HOME / ".cache" / "huggingface"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["IRODORI_CHECKPOINT"] = str(args.checkpoint)
    os.environ["IRODORI_TRT_CODEC_PLAN"] = str(args.codec_plan)
    os.environ["IRODORI_CODEC_DECODER"] = "w768-48k"
    for p in (str(V5_RUNTIME_DIR), str(WRAPPER_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import io
    import soundfile as sf
    import torch
    from safetensors.torch import load_file, save_file
    import tts_cli

    args.out.mkdir(parents=True, exist_ok=True)
    spk_state = load_file(str(args.speaker_file))["speaker_embedding"].to(torch.bfloat16)  # (64, 768)
    spk_name = args.speaker_file.parent.name
    print(f"[capture_v5] speaker {args.speaker_file.name}: {tuple(spk_state.shape)}", flush=True)

    t_load = time.perf_counter()
    tts = tts_cli.IrodoriTTS(backend="trt", embed_dirs=[args.speaker_file.parent], plan_path=args.dit_plan)
    load_s = time.perf_counter() - t_load
    rt = tts.backend.runtime
    print(f"[capture_v5] Python TrtBackend loaded in {load_s:.2f}s", flush=True)

    prev_latent = None
    summary = {"load_s": round(load_s, 3), "speaker_tokens": int(spk_state.shape[0]), "lines": []}

    for idx, (label, text, use_prev) in enumerate(TEXTS):
        prefix_lat = prev_latent if use_prev else None
        def _call():
            buf = io.BytesIO()
            res = tts.synthesize(
                text=text,
                speaker=spk_name,
                out_wav=buf,
                seed=args.seed + idx,
                num_steps=4,
                prefix_latent=prefix_lat,
            )
            return res, buf.getvalue()

        # Warmup once
        res, wav_bytes = _call()
        times_ms = []
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            res, wav_bytes = _call()
            times_ms.append((time.perf_counter() - t0) * 1e3)
        med_ms = statistics.median(times_ms)

        # Tokenize using the exact runtime tokenizer
        from irodori_tts_v5.tokenizer import encode_text_conditions
        tok_batch = encode_text_conditions(
            rt.tokenizer, [text], [""], [""],
            max_text_len=rt.defaults.max_text_len,
            max_voice_len=rt.defaults.max_voice_len,
            max_style_len=rt.defaults.max_style_len,
            caption_tokenizer=rt.caption_tokenizer,
            include_untagged_text=False,
        )
        ids, mask = tok_batch["text_ids"], tok_batch["text_mask"]
        audio_np, _sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        audio = torch.from_numpy(audio_np)
        latent = res["latent"]  # (T, 32)
        prev_latent = latent.detach().cpu()

        tensors = {
            "text_ids": ids[0].to(torch.int64).cpu().contiguous(),
            "text_mask": mask[0].to(torch.uint8).cpu().contiguous(),
            "speaker_embedding": spk_state.to(torch.bfloat16).cpu().contiguous(),
            "z": latent.float().cpu().contiguous(),
            "audio": audio.float().cpu().contiguous(),
        }
        if prefix_lat is not None:
            tensors["prefix_latent"] = prefix_lat.float().cpu().contiguous()

        save_file(tensors, str(args.out / f"line{idx}.safetensors"))
        meta = {
            "line": idx,
            "label": label,
            "text": text,
            "seed": args.seed + idx,
            "steps": 4,
            "speaker_tokens": int(spk_state.shape[0]),
            "has_prefix": prefix_lat is not None,
            "frames": int(latent.shape[0]),
            "audio_samples": int(audio.shape[0]),
            "audio_s": round(float(audio.shape[0]) / 48000.0, 3),
            "python_wall_median_ms": round(med_ms, 2),
        }
        (args.out / f"line{idx}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["lines"].append(meta)
        print(
            f"  line{idx} ({label:6s}): frames={meta['frames']:3d} ({meta['audio_s']:5.2f}s) "
            f"py_median={med_ms:6.1f} ms prefix={meta['has_prefix']}",
            flush=True,
        )

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tts.close()
    print(f"[capture_v5] saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
