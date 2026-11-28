"""Run the real Python TRT path (tts_cli.TrtBackend) and dump what the Rust prototype needs to replay it.

    python -I capture.py OUT_DIR [--seed 11]

For each line i, OUT_DIR/line{i}.safetensors holds
  - plan inputs per batch size b: b{b}.{text_mask,speaker_mask,caption_mask,rope_cos,rope_sin,kv_0..kv_5}
  - per DiT call k: call{k}.x (plan input x), call{k}.v (plan output)
  - adaln_table (steps, 12, 2, 3, 1280), t_schedule (steps+1, f32 as computed on the GPU)
  - z (sampler output), audio (float waveform written to the wav)
  - codec{j}.latent / codec{j}.audio for every codec call (edge-trim probes and the final decode)
  - encoder intermediates for stage 2: text_ids, text_mask_ids, enc.* (encode_conditions outputs),
    dur.* (duration predictor inputs/outputs)
and OUT_DIR/line{i}.json the scalars (cfg, steps, lengths, trims, timings from the runtime log).
"""
import argparse
import io
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.setup_env()

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--items", type=Path, help="CSV with a 文 column (e.g. work/bench_cer/items.csv) instead of common.LINES")
ap.add_argument("--limit", type=int, default=100)
ap.add_argument("--stride", type=int, default=50, help="take every n-th row of --items")
ap.add_argument("--light", action="store_true", help="keep only what the Rust pipeline and the comparison need")
ap.add_argument("--length-check", default="off", choices=("on", "off"))
ap.add_argument("--lookahead", action="store_true", help="also read the next line (blockwise lookahead)")
ap.add_argument("--caption", help="style caption for every line")
ap.add_argument("--reference", type=Path, help="reference audio file for every line (voice cloning; watermarked)")
ap.add_argument("--speaker", default=common.SPEAKER, help="speaker name (a voice-design voice uses its saved latent)")
ap.add_argument("--lines", nargs="*", help="texts to use instead of common.LINES")
ap.add_argument("--chain", action="store_true",
                help="blockwise: each line continues from the previous one, as the editor sends them")
args = ap.parse_args()
LIGHT = {"prefix_latent", "text_ids", "text_mask_ids", "dur.in.duration_features", "dur.in.edge_mask", "dur.in.edge_cap_frames",
         "enc.speaker_override", "enc.text_state", "call0.x", "z", "audio", "t_schedule"}
args.out.mkdir(parents=True, exist_ok=True)

import tts_cli  # noqa: E402

REC = None


def put(name, tensor):
    if REC is not None and (not args.light or name in LIGHT):
        if args.light and name == "call0.x":
            tensor = tensor[:1]  # the initial noise (every CFG row starts from it)
        REC["t"][name] = tensor.detach().contiguous().cpu().clone()


t0 = time.perf_counter()
tts = tts_cli.IrodoriTTS(backend="trt", plan_path=common.PLAN, allow_no_speaker=True)
print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)
backend = tts.backend
runtime = backend.runtime
model = runtime.model

# innermost run_engine.Adapter (_PrefixToCaption -> AdalnAdapter -> Adapter)
inner = backend.adapter
while "adapter" in vars(inner):
    inner = vars(inner)["adapter"]
orig_run = inner.run
names = list(inner.engine.input_names)


def run(xs):
    out = orig_run(xs)
    if REC is not None:
        k = len(REC["calls"])
        b = int(xs[0].shape[0])
        REC["calls"].append(b)
        put(f"call{k}.x", xs[0])
        put(f"call{k}.v", out)
        put(f"call{k}.mod0", xs[1][0])
        if f"b{b}.kv_0" not in REC["t"]:
            for name, x in zip(names[2:], xs[2:]):
                put(f"b{b}.{name}", x)
    return out


inner.run = run

orig_begin = backend.adaln.begin


def begin(num_steps, mode="linear", sway_coeff=-1.0, independent=True):
    orig_begin(num_steps, mode, sway_coeff, independent)
    if REC is not None:
        import adaln_pre
        put("adaln_table", backend.adaln.state["table"])
        put("t_schedule", adaln_pre.t_schedule(int(num_steps), mode, sway_coeff, backend.adaln.device))


backend.adaln.begin = begin

import irodori_tts.inference_runtime as ir  # noqa: E402

orig_sample = ir.sample_euler_rf_cfg


def sample(*a, **kw):
    z = orig_sample(*a, **kw)
    if REC is not None:
        put("z", z)
        REC["meta"].update({k: kw[k] for k in (
            "num_steps", "cfg_scale_text", "cfg_scale_speaker", "cfg_scale_caption", "cfg_min_t",
            "cfg_max_t", "sequence_length", "t_schedule_mode", "sway_coeff", "seed", "cfg_guidance_mode")
            if k in kw})
    return z


ir.sample_euler_rf_cfg = sample

orig_encode = model.encode_conditions


def encode_conditions(*a, **kw):
    out = orig_encode(*a, **kw)
    if REC is not None and "enc.text_state" in REC["t"] and "line_ids" not in REC["t"]:
        put("line_ids", kw["text_input_ids"])  # lookahead: this line alone (the second encode)
        put("line_mask", kw["text_mask"])
    if REC is not None and "enc.text_state" not in REC["t"]:
        if kw.get("ref_latent") is not None:
            put("ref_latent", kw["ref_latent"])
            put("ref_mask", kw["ref_mask"])
        put("text_ids", kw["text_input_ids"])
        put("text_mask_ids", kw["text_mask"])
        for name, x in zip(("text_state", "text_mask", "speaker_state", "speaker_mask", "caption_state",
                            "caption_mask"), out):
            if x is not None:
                put(f"enc.{name}", x)
        if kw.get("speaker_state_override") is not None:
            put("enc.speaker_override", kw["speaker_state_override"])
        if kw.get("caption_input_ids") is not None:
            put("caption_ids", kw["caption_input_ids"])
            put("caption_mask_ids", kw["caption_mask"])
    return out


model.encode_conditions = encode_conditions

orig_dur = model.predict_duration_log_frames


def predict_duration_log_frames(*a, **kw):
    out = orig_dur(*a, **kw)
    if REC is not None and "dur.out" in REC["t"] and "line_edge_mask" not in REC["t"] and "edge_mask" in kw:
        put("line_edge_mask", kw["edge_mask"])
    if REC is not None and "dur.out" not in REC["t"]:
        for k, v in kw.items():
            if isinstance(v, torch.Tensor):
                put(f"dur.in.{k}", v)
        if isinstance(out, tuple):
            put("dur.out", out[0])
            put("dur.token_frames", out[1])
        else:
            put("dur.out", out)
    return out


model.predict_duration_log_frames = predict_duration_log_frames

orig_keep = runtime._keep_duration_tokens


def keep_duration_tokens(ids, mask, token_frames):
    orig_keep(ids, mask, token_frames)
    if REC is not None and "duration_tokens" not in REC["meta"]:
        REC["meta"]["duration_tokens"] = runtime.last_duration_tokens


runtime._keep_duration_tokens = keep_duration_tokens

import trt_codec  # noqa: E402

orig_codec_call = trt_codec.CodecEngine.__call__


def codec_call(self, latent):
    audio = orig_codec_call(self, latent)
    if REC is not None:
        j = REC["codec_calls"]
        REC["codec_calls"] += 1
        put(f"codec{j}.latent", latent)
        put(f"codec{j}.audio", audio)
    return audio


trt_codec.CodecEngine.__call__ = codec_call

orig_write = tts_cli.write_wav


def write_wav(target, audio, sample_rate):
    if REC is not None:
        put("audio", audio.float())
        REC["meta"]["sample_rate"] = int(sample_rate)
    return orig_write(target, audio, sample_rate)


tts_cli.write_wav = write_wav

lines = args.lines or common.LINES
if args.items:
    import csv
    rows = list(csv.DictReader(open(args.items, encoding="utf-8-sig")))
    lines = [r["文"] for r in rows[::args.stride]][:args.limit]
    (args.out / "lines.json").write_text(json.dumps(lines, ensure_ascii=False, indent=0), encoding="utf-8")
prev = None  # (latent, wav bytes, text) of the previous line for --chain
for i, line in enumerate(lines):
    text = common.engine_text(line)
    logs = []
    REC = {"t": {}, "calls": [], "codec_calls": 0, "meta": {"line": line, "text": text}}
    wav = io.BytesIO()
    sampling = dict(common.SAMPLING)
    extra = {}
    if args.chain and prev is not None and prev[0] is not None:
        # what voicevox_engine._synthesize does for irodori_context_audio
        from context_latents import trailing_silence_seconds
        from voicevox_engine import _continuation_cfg_speaker
        sampling["cfg_scale_speaker"] = _continuation_cfg_speaker(sampling["cfg_scale_speaker"])
        extra = dict(prefix_latent=prev[0], prefix_tail_seconds=trailing_silence_seconds(prev[1]),
                     prefix_prev_text=prev[2])
        put("prefix_latent", prev[0].float())
        REC["meta"].update(prefix_tail_seconds=extra["prefix_tail_seconds"], prefix_prev_text=prev[2],
                           prefix_lead_frames=tts_cli.blockwise_lead_frames(prev[2]),
                           prefix_seconds=tts_cli.blockwise_prefix_seconds(str(common.CKPT)))
    if args.lookahead and i + 1 < len(lines):
        extra["lookahead_text"] = common.engine_text(lines[i + 1])
    if args.caption:
        extra["caption"] = args.caption
    if args.reference:
        extra["ref_wav"] = str(args.reference)
        REC["meta"]["reference_wav"] = str(args.reference)
    info = tts.synthesize(text=text, speaker=args.speaker, out_wav=wav, seed=args.seed,
                          log_fn=logs.append, length_check=args.length_check, **sampling, **extra)
    prev = (info.get("latent"), wav.getvalue(), text)
    meta = REC["meta"]
    meta["calls"] = REC["calls"]
    meta["codec_calls"] = REC["codec_calls"]
    meta["hop_length"] = int(runtime.codec.model.hop_length)
    meta["latent_patch_size"] = int(runtime.model_cfg.latent_patch_size)
    meta["max_batch"] = int(inner.engine.max_batch)
    meta["wall_s"] = info["wall_s"]
    meta["audio_s"] = info["audio_s"]
    meta["log"] = logs
    meta["lookahead"] = [m for m in logs if "lookahead" in m]
    import length_check as lc
    tokens = meta.get("duration_tokens") or {}
    meta["last_token"] = tokens.get("last_token")
    meta["last_token_is_punct"] = lc.last_token_is_punct(text, tokens or None)
    meta["length_check"] = info.get("length_check")
    meta["length_check_log"] = [m for m in logs if m.startswith("[length_check]")]
    for msg in logs:
        if m := re.search(r"using_frames=(\d+)", msg):
            meta["latent_steps"] = int(m.group(1))
        if m := re.search(r"predicted duration frames=([\d.]+)", msg):
            meta["pred_frames"] = float(m.group(1))
        if m := re.search(r"edge_trim: head (\d+) / tail (\d+)", msg):
            meta["edge_head"], meta["edge_tail"] = int(m.group(1)), int(m.group(2))
    tensors = {k: (v.to(torch.uint8) if v.dtype == torch.bool else v) for k, v in REC["t"].items()}
    meta["bool_tensors"] = sorted(k for k, v in REC["t"].items() if v.dtype == torch.bool)
    save_file(tensors, str(args.out / f"line{i}.safetensors"))
    (args.out / f"line{i}.wav").write_bytes(wav.getvalue())
    (args.out / f"line{i}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(i, f"calls={REC['calls']}", f"codec_calls={REC['codec_calls']}", f"steps={meta.get('latent_steps')}",
          f"trim={meta.get('edge_head')}/{meta.get('edge_tail')}", f"audio={info['audio_s']:.2f}s", flush=True)
REC = None
print("done", flush=True)
