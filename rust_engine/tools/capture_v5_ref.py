"""Record what the Python engine does for Irodori-TTS v5, stage by stage, as the reference
for the Rust v5 path (`kataribe-rs v5-check`).

It drives the editor's own engine object (editor_engine.EditorAdapter, TensorRT backend) with
editor-style queries, so text cleanup, reading dictionary, token splitting, speaker handling,
sampling defaults and decoding are exactly what the editor does. Hooks record, per line:

  meta.json          the query, speaker, request fields, target length, timings
  line.safetensors   token ids/masks, speaker embedding, text states, duration inputs/outputs,
                     prefix encoder outputs, initial noise, every DiT call (inputs + output, the
                     context K/V once per packed set), latents before/after trimming, audio

Usage (kataribe's venv; GPU must be free of other jobs):
    python -X utf8 tools/capture_v5_ref.py --model dena-ai/Irodori-TTS-v5-Small-PDD-4step --out capture_v5ref/pdd4
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE_DIR = HERE.parent
BOX = Path(os.environ.get("KATARIBE_HOME") or ENGINE_DIR.parent.parent / "kataribe").resolve()
WRAPPER = BOX / "irodori-tts" / "wrapper"

# The default case list: plain lines, tags, captions, no speaker, a continuation chain.
CASES = [
    {"label": "short", "text": "おはようございます。", "speaker": "remielle"},
    {"label": "medium", "text": "こんにちは、私はAIです。これは音声合成のテストです。聞こえますか？", "speaker": "remielle"},
    {"label": "long", "text": "今日はとても良い天気ですね。朝から散歩に出かけて、近所の公園でコーヒーを飲みました。"
                               "帰り道に本屋へ寄って、前から気になっていた小説を買いました。", "speaker": "remielle"},
    {"label": "tok64", "text": "ねえ、ちょっと聞いてよ。昨日すごく面白いことがあったんだ。", "speaker": "remielle_warm64"},
    {"label": "tags", "text": "[laughing]もう、やめてよ！<whisper>ここだけの話だからね。</whisper>", "speaker": "remielle"},
    {"label": "style", "text": "本当にありがとう。ずっと待ってたんだよ。", "speaker": "remielle",
     "query": {"irodori_style_caption": "嬉しそうに、少し涙ぐみながら"}},
    {"label": "voice", "text": "皆さん、本日はお集まりいただきありがとうございます。", "speaker": "",
     "query": {"irodori_voice_caption": "落ち着いた低い声の男性"}},
    {"label": "nospk", "text": "それでは始めましょう。", "speaker": ""},
    {"label": "chain0", "text": "昨日の夜に買ったばかりのコーヒーメーカーなんだけど、", "speaker": "remielle"},
    {"label": "chain1", "text": "今朝さっそく使ってみたら、めちゃくちゃ美味しかったんだよね。", "speaker": "remielle",
     "continue": True},
    {"label": "chain2", "text": "明日も早起きして淹れてみようかな。", "speaker": "remielle", "continue": True},
]


def setup_env(model: str, codec_decoder: str) -> None:
    env = {
        "PYTHONIOENCODING": "utf-8",
        "KATARIBE_HOME": str(BOX),
        "IRODORI_RUNTIME_DIR": str(BOX / "runtime"),
        "IRODORI_HF_HOME": str(BOX / ".cache" / "huggingface"),
        "HF_HOME": str(BOX / ".cache" / "huggingface"),
        "IRODORI_CACHE_DIR": str(BOX / ".cache" / "irodori-tts-cache"),
        "IRODORI_MODEL_DIR": str(BOX / "models"),
        "IRODORI_EMBED_DIR": str(BOX / "speakers"),
        "IRODORI_OUT_DIR": str(BOX / "outputs"),
        "HF_HUB_OFFLINE": "1",
        "IRODORI_SHOW_TOKENS": "0",
    }
    for k, v in env.items():
        os.environ.setdefault(k, v)
    if str(WRAPPER) not in sys.path:
        sys.path.insert(0, str(WRAPPER))


class Recorder:
    """Collects tensors of the current line; hooks append to it."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.t = {}          # name -> tensor (CPU)
        self.meta = {}
        self.counts = {}
        self.ctx_seen = {}   # id of the prepared ctx tuple -> index

    def put(self, name, tensor):
        import torch

        if tensor is None:
            return
        if isinstance(tensor, torch.Tensor):
            t = tensor.detach()
            if t.dtype == torch.bool:
                t = t.to(torch.uint8)
            self.t[name] = t.contiguous().cpu().clone()
        else:
            self.t[name] = torch.as_tensor(tensor)

    def next(self, kind):
        n = self.counts.get(kind, 0)
        self.counts[kind] = n + 1
        return n


REC = Recorder()


def install_hooks():
    import torch
    import trt_v5
    from tts_cli import _import_runtime

    _import_runtime("v5")
    from irodori_tts_v5 import generation as gen
    from irodori_tts_v5 import inference_runtime as ir
    from irodori_tts_v5.model import TextToLatentRFDiT

    # --- DiT calls (TensorRT adapter): every input and the output
    orig_call = trt_v5.V5TrtAdapter.__call__

    def dit_call(self, x_t, t, conditions, latent_mask, delta_t=None, context_kv=None):
        result = out = orig_call(self, x_t, t, conditions, latent_mask, delta_t=delta_t, context_kv=context_kv)
        i = REC.next("dit")
        # the packed context (mask, k, v, rope) that _run received: the newest prepared entry
        cached = next(reversed(self.prepared.values()))
        _, ctx_mask, rope_cos, rope_sin, ctx_k, ctx_v = cached
        key = id(cached[0]), int(x_t.shape[1]), int(x_t.shape[0]), int(ctx_mask.shape[1])
        if key not in REC.ctx_seen:
            j = len(REC.ctx_seen)
            REC.ctx_seen[key] = j
            REC.put(f"ctx{j}.mask", ctx_mask)
            REC.put(f"ctx{j}.k", ctx_k)
            REC.put(f"ctx{j}.v", ctx_v)
            REC.put(f"ctx{j}.rope_cos", rope_cos)
            REC.put(f"ctx{j}.rope_sin", rope_sin)
        REC.meta.setdefault("dit_ctx", []).append(REC.ctx_seen[key])
        # what the plan saw: a FP16 plan (trt_v5.FP16_BASE) gets x and the adaLN rows cast, and its FP16 output comes
        # back as FP32 (so .half() here is exact)
        f16 = getattr(self.engine, "fp16", False)
        plan_in = (lambda n, v: v.to(self.engine.input_dtypes[n])) if f16 else (lambda n, v: v)
        out = out.half() if f16 else out
        REC.meta["dit_f16"] = bool(f16)
        REC.put(f"dit{i}.x", plan_in("x", x_t))
        if delta_t is not None:
            REC.put(f"dit{i}.delta_t", delta_t)
        REC.put(f"dit{i}.t", t)
        REC.put(f"dit{i}.latent_mask", latent_mask)
        REC.put(f"dit{i}.out", out)
        if self.adaln is not None:
            state = self.adaln.state
            if state is not None:
                # the mod the plan saw: mod_for advanced n by one
                idx = state["n"] - 1
                wide = state["by_batch"].get(int(t.shape[0]))
                if wide is not None and idx >= 0:
                    REC.put(f"dit{i}.mod", plan_in("t", wide[idx]))
        return result

    trt_v5.V5TrtAdapter.__call__ = dit_call

    # --- text encoder (bucketed and plain)
    orig_encode_text = TextToLatentRFDiT.encode_text

    def encode_text(self, ids, mask):
        out = orig_encode_text(self, ids, mask)
        i = REC.next("text")
        REC.put(f"text{i}.ids", ids)
        REC.put(f"text{i}.mask", mask)
        REC.put(f"text{i}.state", out)
        return out

    TextToLatentRFDiT.encode_text = encode_text

    # --- duration predictor
    orig_dur = TextToLatentRFDiT.duration_log_frames

    def duration_log_frames(self, conditions, text_ids):
        out = orig_dur(self, conditions, text_ids)
        REC.put("dur.text", conditions.text)
        REC.put("dur.text_mask", conditions.text_mask)
        REC.put("dur.text_ids", text_ids)
        REC.put("dur.speaker", conditions.speaker)
        REC.put("dur.speaker_mask", conditions.speaker_mask)
        REC.put("dur.voice", conditions.voice)
        REC.put("dur.voice_mask", conditions.voice_mask)
        REC.put("dur.style", conditions.style)
        REC.put("dur.style_mask", conditions.style_mask)
        REC.put("dur.log_frames", out)
        return out

    TextToLatentRFDiT.duration_log_frames = duration_log_frames

    # --- prefix encoder (continuation)
    orig_prefix = TextToLatentRFDiT.encode_prefix

    def encode_prefix(self, latent, mask):
        out = TextToLatentRFDiT._prefix_impl(self, latent, mask)
        REC.put("prefix.latent", latent)
        REC.put("prefix.mask", mask)
        REC.put("prefix.state", out[0])
        REC.put("prefix.state_mask", out[1])
        REC.put("prefix.positions", out[2])
        REC.put("prefix.target_start", out[3])
        return out

    TextToLatentRFDiT._prefix_impl = orig_prefix
    TextToLatentRFDiT.encode_prefix = encode_prefix

    # --- initial noise
    orig_noise = gen.draw_initial_noise

    def draw_initial_noise(seed, shape, *, device, dtype):
        out = orig_noise(seed, shape, device=device, dtype=dtype)
        i = REC.next("noise")
        REC.put(f"noise{i}", out[0])
        REC.meta.setdefault("noise_seeds", []).append(int(seed))
        return out

    gen.draw_initial_noise = draw_initial_noise

    # --- request, condition batch, target length, latents, decode
    orig_synth_batch = ir.InferenceRuntime.synthesize_batch

    def synthesize_batch(self, requests, *, log_fn=None, step_callback=None):
        req = requests[0]
        r = {}
        for k, v in vars(req).items():
            if isinstance(v, torch.Tensor):
                REC.put(f"req.{k}", v)
                r[k] = f"<tensor {tuple(v.shape)}>"
            elif isinstance(v, (str, int, float, bool)) or v is None:
                r[k] = v
            else:
                r[k] = repr(v)
        REC.meta.setdefault("requests", []).append(r)
        return orig_synth_batch(self, requests, log_fn=log_fn, step_callback=step_callback)

    ir.InferenceRuntime.synthesize_batch = synthesize_batch

    orig_tok_new = ir.InferenceRuntime._tokenize_new_text

    def tokenize_new_text(self, plan, *, log_fn):
        ids, mask = orig_tok_new(self, plan, log_fn=log_fn)
        REC.put("new_text_ids", ids)
        REC.put("new_text_mask", mask)
        REC.meta["normalized_text"] = plan.normalized_text
        return ids, mask

    ir.InferenceRuntime._tokenize_new_text = tokenize_new_text

    orig_build = ir.InferenceRuntime._build_condition_batch

    def build_condition_batch(self, plan, speaker, *, elapsed_frames, include_untagged_text):
        batch = orig_build(self, plan, speaker, elapsed_frames=elapsed_frames,
                           include_untagged_text=include_untagged_text)
        for k, v in batch.items():
            REC.put(f"batch.{k}", v)
        REC.meta["elapsed_frames"] = int(elapsed_frames)
        REC.meta["include_untagged_text"] = bool(include_untagged_text)
        if plan.history_latent is not None:
            REC.put("history_latent", plan.history_latent)
        return batch

    ir.InferenceRuntime._build_condition_batch = build_condition_batch

    orig_target = ir.InferenceRuntime._resolve_target_length

    def resolve_target_length(self, plan, new_text_ids, new_text_mask, *, log_fn):
        frames, samples = orig_target(self, plan, new_text_ids, new_text_mask, log_fn=log_fn)
        REC.meta.setdefault("target", []).append([int(frames), int(samples)])
        REC.meta["guidance"] = {k: getattr(plan.guidance, k) for k in vars(plan.guidance)}
        REC.meta["rf_options"] = {k: (v if isinstance(v, (str, int, float, bool)) or v is None else repr(v))
                                  for k, v in plan.rf_options.items()}
        REC.meta["num_steps"] = int(plan.num_steps)
        REC.meta["used_seed"] = int(plan.used_seed)
        REC.meta["min_seconds"] = float(plan.min_seconds)
        REC.meta["max_seconds"] = float(plan.max_seconds)
        REC.meta["duration_scale"] = float(plan.duration_scale)
        return frames, samples

    ir.InferenceRuntime._resolve_target_length = resolve_target_length

    orig_dec = ir.InferenceRuntime._decode_candidates

    def decode_candidates(self, plan, latents):
        out = orig_dec(self, plan, latents)
        i = REC.next("decode")
        REC.put(f"decode{i}.latents", latents)
        REC.put(f"decode{i}.audio", out[0][0])
        REC.put(f"decode{i}.kept_latent", out[1][0])
        REC.meta.setdefault("decode", []).append({"hit_cutoff": bool(out[2]), "tail_sil": float(out[3]),
                                                  "target_frames": int(plan.target_frames),
                                                  "target_samples": int(plan.target_samples)})
        return out

    ir.InferenceRuntime._decode_candidates = decode_candidates


def wav_data_url(wav: bytes) -> dict:
    return {"dataUrl": "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dena-ai/Irodori-TTS-v5-Small-PDD-4step")
    ap.add_argument("--codec-decoder", default="w768-48k")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=None, help="irodori_steps for RF models")
    ap.add_argument("--seed", type=int, default=4763674)
    ap.add_argument("--only", default="", help="comma-separated labels")
    ap.add_argument("--no-tensors", action="store_true", help="record meta and audio only")
    args = ap.parse_args()

    setup_env(args.model, args.codec_decoder)
    import torch
    from safetensors.torch import save_file
    import editor_engine

    install_hooks()
    adapter = editor_engine.EditorAdapter()
    adapter.settings.update(backend="trt", model=args.model, codec_decoder=args.codec_decoder,
                            blockwise=True, blockwise_lookahead=False, low_vram=False)
    adapter.config_path = Path(os.devnull)  # never write the user's editor settings
    name_to_id = {n: i for i, n in adapter.id_to_name.items()}

    def speaker_id(name: str) -> int:
        if not name:
            for i, n in adapter.id_to_name.items():
                if not n or n == "話者なし":
                    return i
            raise SystemExit("no 話者なし entry")
        if name in name_to_id:
            return name_to_id[name]
        for n, i in name_to_id.items():
            if n and (n.split("/")[-1] == name or n.endswith(name)):
                return i
        raise SystemExit(f"speaker {name!r} not found; have {sorted(n for n in name_to_id if n)[:40]}")

    args.out.mkdir(parents=True, exist_ok=True)
    only = {s for s in args.only.split(",") if s}
    prev = None  # (text, wav)
    summary = []
    for idx, case in enumerate(CASES):
        if only and case["label"] not in only:
            continue
        query = {"irodori_text": case["text"], "kana": case["text"], "irodori_seed": args.seed + idx,
                 "speedScale": 1.0}
        if args.steps is not None:
            query["irodori_steps"] = args.steps
        query.update(case.get("query", {}))
        if case.get("continue") and prev is not None:
            query["irodori_context_audio"] = wav_data_url(prev[1])
            query["irodori_prev_text"] = prev[0]
        sid = speaker_id(case.get("speaker", ""))
        sent_query = json.loads(json.dumps(query))
        REC.reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        wav = adapter.synthesize(query, sid)
        wall = time.perf_counter() - t0
        # the second run (warm) for the time only; the recorded tensors are from the first
        saved_t, saved_meta = REC.t, REC.meta
        REC.reset()
        t1 = time.perf_counter()
        wav2 = adapter.synthesize(json.loads(json.dumps(sent_query)), sid)
        warm = time.perf_counter() - t1
        REC.t, REC.meta = saved_t, saved_meta
        same = wav == wav2
        meta = {"label": case["label"], "index": idx, "model": args.model, "speaker": case.get("speaker", ""),
                "speaker_id": sid, "query": {k: v for k, v in sent_query.items() if k != "irodori_context_audio"},
                "has_context": "irodori_context_audio" in sent_query, "wall_first_s": wall, "wall_warm_s": warm,
                "deterministic": same, "final_query": {k: v for k, v in query.items()
                                                        if k not in ("irodori_context_audio",)}, **REC.meta}
        stem = f"{idx:02d}_{case['label']}"
        (args.out / f"{stem}.wav").write_bytes(wav)
        if "irodori_context_audio" in sent_query:
            (args.out / f"{stem}.context.wav").write_bytes(prev[1])
        (args.out / f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str),
                                               encoding="utf-8")
        if not args.no_tensors:
            tensors = {k: v for k, v in REC.t.items()}
            # safetensors needs contiguous, non-shared tensors
            save_file({k: v.contiguous() for k, v in tensors.items()}, str(args.out / f"{stem}.safetensors"))
        prev = (case["text"], wav)
        print(f"[capture] {stem}: {len(wav) / 96000:.2f}s audio, first {wall * 1e3:.0f} ms, warm {warm * 1e3:.0f} ms, "
              f"deterministic={same}, dit calls={REC.counts.get('dit', 0)}", flush=True)
        summary.append({"stem": stem, "warm_ms": warm * 1e3, "audio_s": (len(wav) - 44) / 96000})
    (args.out / "summary.json").write_text(json.dumps({"model": args.model, "lines": summary,
                                                      "dit_plan": str(getattr(adapter, "_active_plan", "")),
                                                      "checkpoint": str(getattr(adapter, "_active_checkpoint", "")),
                                                      "codec_plan": os.environ.get("IRODORI_TRT_CODEC_PLAN", ""),
                                                      "codec_decoder": args.codec_decoder}, ensure_ascii=False,
                                                      indent=1), encoding="utf-8")
    adapter.close() if hasattr(adapter, "close") else None


if __name__ == "__main__":
    main()
