"""Calibrate activations and build an Irodori-TTS v5 W8A8 mixed-precision checkpoint.

Matches the v4.1 Blockwise W8A8 architecture:
- Quantizes the 96 DiT-core linear layers (blocks.*.attention.{wq,wk,wv,gate,wo} and
  blocks.*.mlp.{w1,w2,w3}) with torchao Int8DynamicActivationInt8WeightConfig(version=2).
- Leaves context KV projections, adaLN, in/out projections, text/caption/speaker/prefix
  encoders, and Duration Predictor in BF16.
- Collects p99.99 activation amax across a diverse v5 synthesis suite (short/long,
  registered speakers, voice/style captions, bracket/scoped tags, continuations) and
  embeds trt_activation_amax + trt_bf16_activation (blocks.*.mlp.w2) into
  irodori_quantization_json for TensorRT INT8 Q/DQ plan construction.

Usage:
    python irodori-tts/bf16-fallback/v5_quantize_w8a8.py \
        --source <v5_bf16_model.safetensors> \
        --output models/Irodori-TTS-v5-Small-W8A8/model.safetensors
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
BOX = SCRIPT_DIR.parents[1]
V5_RUNTIME_DIR = BOX / "runtime" / "irodori-v5"
WRAPPER_DIR = BOX / "irodori-tts" / "wrapper"

DIT_CORE_ATTN_LEAF = frozenset({"wq", "wk", "wv", "gate", "wo"})
DIT_CORE_MLP_LEAF = frozenset({"w1", "w2", "w3"})

HIST_BINS = 8192
HIST_MAX = 64.0


def _ensure_paths() -> None:
    os.environ.setdefault("HF_HOME", str(BOX / ".cache" / "huggingface"))
    for p in (str(V5_RUNTIME_DIR), str(WRAPPER_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def is_dit_core_linear(module: torch.nn.Module, fqn: str) -> bool:
    """True for the 96 DiT-block self-attention & MLP projections (excluding context K/V)."""
    if not isinstance(module, torch.nn.Linear):
        return False
    parts = fqn.split(".")
    if len(parts) != 4 or parts[0] != "blocks" or not parts[1].isdigit():
        return False
    if parts[2] == "attention":
        return parts[3] in DIT_CORE_ATTN_LEAF
    if parts[2] == "mlp":
        return parts[3] in DIT_CORE_MLP_LEAF
    return False


class _ActivationStats:
    """Exact-tail streaming histogram on GPU for global p99/p999/p9999 & RMS."""

    def __init__(self, device: torch.device):
        self.hist = torch.zeros(HIST_BINS, dtype=torch.int64, device=device)
        self.overflow: list[torch.Tensor] = []
        self.total = 0
        self.sum_sq = 0.0
        self.max_abs = 0.0

    def update(self, x: torch.Tensor) -> None:
        v = x.detach().float().abs().reshape(-1)
        n = int(v.numel())
        if n == 0:
            return
        self.total += n
        self.sum_sq += float((v * v).sum().item())
        cur_max = float(v.max().item())
        if cur_max > self.max_abs:
            self.max_abs = cur_max
        if cur_max >= HIST_MAX:
            over = v[v >= HIST_MAX]
            if over.numel() > 0:
                self.overflow.append(over.cpu())
            v = v[v < HIST_MAX]
        if v.numel() > 0:
            idx = torch.clamp((v * (HIST_BINS / HIST_MAX)).to(torch.int64), 0, HIST_BINS - 1)
            self.hist.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.int64))

    def quantile(self, q: float) -> float:
        if self.total == 0:
            return 0.0
        target = int(np.ceil(q * self.total))
        over = (
            torch.cat(self.overflow).numpy()
            if self.overflow
            else np.empty((0,), dtype=np.float32)
        )
        in_hist = self.total - len(over)
        if target > in_hist and len(over) > 0:
            over.sort()
            return float(over[min(len(over) - 1, target - in_hist - 1)])
        csum = self.hist.cpu().numpy().cumsum()
        pos = int(np.searchsorted(csum, min(target, in_hist), side="left"))
        pos = min(pos, HIST_BINS - 1)
        return float((pos + 1) * (HIST_MAX / HIST_BINS))

    @property
    def rms(self) -> float:
        return float(np.sqrt(self.sum_sq / max(1, self.total)))


def _calibration_requests(cassette) -> list[dict]:
    """Diverse v5 workload covering speakers, captions, tags, lengths, and continuations."""
    spk_rem = cassette.get("remielle") if cassette.has("remielle") else None
    spk_tsuku = cassette.get("tsukuyomi") if cassette.has("tsukuyomi") else None
    spk_lind = cassette.get("リンドヴェル") if cassette.has("リンドヴェル") else None
    primary = spk_rem if spk_rem is not None else spk_tsuku

    return [
        # 1-3: Registered speakers (short, medium, long with numbers/katakana)
        dict(text="こんにちは、今日もいい天気ですね。", ref_embed=primary, steps=16, seed=101),
        dict(
            text="1000円から3000円ぐらいで投げ売られてる型落ちユーティーエムをオープンダブリューアールティールータにして使うのおすすめやで。",
            ref_embed=primary, steps=16, seed=102,
        ),
        dict(
            text="エックスジー135とか中身はただのエックス64 ピーシーだからな。アールジェー45が8ポートあるだけの。",
            ref_embed=primary, steps=16, seed=103,
        ),
        # 4-6: Bracket + scoped tags with registered speakers
        dict(
            text="[giggle] 俺も死んだらセフちゃんから産まれ直すわ。",
            ref_embed=spk_tsuku if spk_tsuku is not None else primary, steps=16, seed=104,
        ),
        dict(
            text="[excited] 最近よくいうこと。<emphasis>まじでおすすめ</emphasis>なんだよね！",
            ref_embed=primary, steps=16, seed=105,
        ),
        dict(
            text="[sigh] <whisper>ねえ、ここだけの秘密なんだけど</whisper>、本当に大丈夫かな？",
            ref_embed=spk_lind if spk_lind is not None else primary, steps=16, seed=106,
        ),
        # 7-8: Speaker + style_caption
        dict(
            text="[angry] ちょっと、いい加減にしてよね！何回言えばわかるの？",
            ref_embed=spk_lind if spk_lind is not None else primary,
            style_caption="怒り気味で早口に話す", steps=16, seed=107,
        ),
        dict(
            text="おやすみなさい。明日も素敵な一日になりますように。",
            ref_embed=spk_tsuku if spk_tsuku is not None else primary,
            style_caption="穏やかで優しくささやくようにゆっくり話す", steps=16, seed=108,
        ),
        # 9-11: Voice caption + style caption (no speaker)
        dict(
            text="本日のニュースをお伝えします。東京都心では朝から晴れ間が広がり、穏やかな陽気となっています。",
            voice_caption="落ち着いた知的な男性アナウンサーの声、低めで聞き取りやすい",
            style_caption="ニュース原稿を丁寧に明瞭に読む", steps=16, seed=109,
        ),
        dict(
            text="[laughing] わあ、すっごく美味しい！<fast>これもう一個食べてもいい？</fast>",
            voice_caption="明るく元気な若い女性の声、高めで弾むトーン",
            style_caption="楽しそうに弾んだ声で話す", steps=16, seed=110,
        ),
        dict(
            text="<slow>静かな森の奥で、古い時計がゆっくりと時を刻んでいた。</slow>",
            voice_caption="深みのある穏やかな中年の語り手の声",
            style_caption="物語を落ち着いて語りかけるように", steps=16, seed=111,
        ),
        # 12: No speaker and no captions (unconditional voice path)
        dict(
            text="人工知能と音声合成の技術は、ここ数年で劇的な進歩を遂げました。",
            steps=16, seed=112,
        ),
        # 13-14: Continuation pair (activates prefix encoder + non-zero target_start RoPE)
        dict(
            text="昨日の夜に買ったばかりのコーヒーメーカーなんだけど、",
            ref_embed=primary, steps=16, seed=113, save_as="cont1",
        ),
        dict(
            text="今朝さっそく使ってみたらめちゃくちゃ美味しかったんだよね。もう毎朝の楽しみになったよ。",
            ref_embed=primary, steps=16, seed=114, continue_from="cont1",
        ),
        # 15-16: Second continuation pair with sentence-ending stop
        dict(
            text="一般家庭にはオーバースペックすぎてぎゃくに困る。",
            ref_embed=primary, steps=16, seed=115, save_as="cont2",
        ),
        dict(
            text="エックスジー135とか中身はただのエックス64 ピーシーだからな。",
            ref_embed=primary, steps=16, seed=116, continue_from="cont2",
        ),
    ]


def calibrate_and_quantize(
    source: Path,
    output: Path,
    *,
    percentile: float = 0.9999,
    bf16_act_leaves: tuple[str, ...] = ("mlp.w2",),
    stats_out: Path | None = None,
) -> dict:
    _ensure_paths()
    from irodori_tts_v5.checkpoint import find_bundled_tokenizer
    from irodori_tts_v5.inference_runtime import InferenceRuntime, RuntimeKey
    from irodori_tts_v5.quantization import (
        QUANTIZATION_METADATA_KEY,
        QUANTIZATION_TYPE_INT8_DYNAMIC,
        flatten_quantized_state_dict,
    )
    from irodori_tts_v5.request import SamplingRequest
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
    from tts_cli import SpeakerCassette, resolve_embed_dirs

    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)

    print(f"[w8a8] loading source BF16 runtime: {source}", flush=True)
    rt = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=str(source),
            model_device="cuda",
            model_precision="bf16",
            codec_device="cuda",
            codec_precision="bf16",
            codec_deterministic_encode=True,
            codec_deterministic_decode=True,
            split_rare_tokens=False,
        )
    )
    cassette = SpeakerCassette(resolve_embed_dirs(), preferred_dim=rt.model_cfg.speaker_dim, preferred_generation="v5")

    target_layers = [
        (fqn, mod)
        for fqn, mod in rt.model.named_modules()
        if fqn and is_dit_core_linear(mod, fqn)
    ]
    print(f"[w8a8] selected {len(target_layers)} dit-core linear layers", flush=True)
    if len(target_layers) != len(rt.model.blocks) * 8:
        raise RuntimeError(f"Expected {len(rt.model.blocks) * 8} dit-core layers, got {len(target_layers)}")

    stats: dict[str, _ActivationStats] = {fqn: _ActivationStats(rt.model_device) for fqn, _ in target_layers}
    hooks = []
    for fqn, mod in target_layers:
        def _make_hook(layer_name: str):
            def _hook(_module, inputs):
                if inputs and isinstance(inputs[0], torch.Tensor):
                    stats[layer_name].update(inputs[0])
            return _hook
        hooks.append(mod.register_forward_pre_hook(_make_hook(fqn)))

    saved_cont: dict[str, tuple[torch.Tensor, str]] = {}
    cases = _calibration_requests(cassette)
    print(f"[w8a8] running {len(cases)} calibration utterances...", flush=True)
    try:
        for idx, case in enumerate(cases, 1):
            cont_lat, orig_txt = None, None
            if "continue_from" in case:
                cont_lat, orig_txt = saved_cont[case["continue_from"]]
            req = SamplingRequest(
                text=case["text"],
                ref_embed=case.get("ref_embed"),
                voice_caption=case.get("voice_caption"),
                style_caption=case.get("style_caption"),
                continuation_latent=cont_lat,
                original_text=orig_txt,
                num_steps=int(case.get("steps", 16)),
                t_schedule_mode="sway",
                sway_coeff=-1.0,
                cfg_scale_text=3.0,
                cfg_scale_speaker=5.0,
                cfg_scale_voice=3.0,
                cfg_scale_style=5.0,
                cfg_scale_tag=5.0,
                cfg_min_t=0.5,
                seed=int(case.get("seed", 100 + idx)),
                watermark=False,
            )
            res = rt.synthesize(req)
            if "save_as" in case and res.latents:
                saved_cont[case["save_as"]] = (res.latents[0], case["text"])
            dur = res.audio.shape[-1] / float(res.sample_rate)
            print(f"  [{idx:2d}/{len(cases)}] {dur:.2f}s  {case['text'][:36]}", flush=True)
    finally:
        for h in hooks:
            h.remove()

    # Collect activation calibration summary
    amax_map: dict[str, float] = {}
    layer_report: dict[str, dict] = {}
    print("\n[w8a8] per-layer activation summary (p99 / p999 / p9999 / max / crest=p9999/rms):", flush=True)
    for fqn, _ in sorted(target_layers):
        st = stats[fqn]
        p99 = st.quantile(0.99)
        p999 = st.quantile(0.999)
        p9999 = st.quantile(percentile)
        rms = st.rms
        crest = p9999 / max(rms, 1e-6)
        amax_map[fqn] = float(p9999)
        layer_report[fqn] = {
            "p99": round(p99, 4),
            "p999": round(p999, 4),
            "p9999": round(p9999, 4),
            "max": round(st.max_abs, 4),
            "rms": round(rms, 4),
            "crest": round(crest, 2),
            "samples": st.total,
        }
        leaf = ".".join(fqn.split(".")[2:])
        if leaf in ("attention.wq", "attention.wo", "mlp.w1", "mlp.w2"):
            print(
                f"  {fqn:24s} p99={p99:6.3f} p999={p999:6.3f} p9999={p9999:6.3f} "
                f"max={st.max_abs:7.3f} rms={rms:5.3f} crest={crest:5.1f}",
                flush=True,
            )

    bf16_activation = sorted(
        fqn for fqn, _ in target_layers if any(fqn.endswith("." + leaf) for leaf in bf16_act_leaves)
    )
    print(f"\n[w8a8] trt_bf16_activation ({len(bf16_activation)} layers): {bf16_activation}", flush=True)

    # Read base metadata from source checkpoint
    with safe_open(str(source), framework="pt", device="cpu") as f:
        base_metadata = dict(f.metadata() or {})

    # Quantize ONLY the 96 dit-core linear layers in BF16 on CUDA, then move state_dict to CPU
    print("[w8a8] applying torchao Int8DynamicActivationInt8WeightConfig(version=2) to dit-core...", flush=True)
    model = rt.model
    # Free codec VRAM before quantizing
    del rt.codec
    torch.cuda.empty_cache()

    with torch.inference_mode(False):
        quantize_(
            model,
            Int8DynamicActivationInt8WeightConfig(version=2),
            filter_fn=is_dit_core_linear,
        )

    quantized_names = [
        fqn
        for fqn, mod in model.named_modules()
        if fqn and isinstance(mod, torch.nn.Linear) and type(mod.weight).__module__.startswith("torchao.")
    ]
    print(f"[w8a8] quantized {len(quantized_names)} modules", flush=True)
    if len(quantized_names) != len(target_layers):
        raise RuntimeError(f"Expected {len(target_layers)} quantized modules, got {len(quantized_names)}")

    # Move state_dict to CPU (preserving torchao tensors & integer buffers; floats already BF16)
    cpu_state: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if type(v).__module__.startswith("torchao."):
            cpu_state[k] = v.detach().to("cpu")
        elif v.is_floating_point():
            cpu_state[k] = v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        else:
            cpu_state[k] = v.detach().to("cpu").contiguous()

    flattened, metadata = flatten_quantized_state_dict(
        cpu_state,
        base_metadata=base_metadata,
        quantization_type=QUANTIZATION_TYPE_INT8_DYNAMIC,
        profile="dit-core",
        compute_dtype=torch.bfloat16,
        quantized_modules=len(quantized_names),
    )
    # Inject TensorRT static activation calibration metadata (same schema as v4.1 W8A8)
    payload = json.loads(metadata[QUANTIZATION_METADATA_KEY])
    payload["trt_activation_percentile"] = "p9999"
    payload["trt_activation_amax"] = amax_map
    payload["trt_bf16_activation"] = bf16_activation
    metadata[QUANTIZATION_METADATA_KEY] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output.with_suffix(".safetensors.tmp")
    print(f"[w8a8] saving {len(flattened)} tensors -> {output}", flush=True)
    save_file(flattened, str(tmp_out), metadata=metadata)
    tmp_out.replace(output)

    # Copy bundled tokenizer/ if source has one so the quantized model works completely offline
    src_tok = find_bundled_tokenizer(source, search_parent_dir=False)
    if src_tok is not None:
        dst_tok = output.parent / "tokenizer"
        if dst_tok.exists():
            shutil.rmtree(dst_tok)
        shutil.copytree(src_tok, dst_tok)
        print(f"[w8a8] copied bundled tokenizer -> {dst_tok}", flush=True)

    elapsed = time.perf_counter() - t0
    size_mb = output.stat().st_size / (1024 * 1024)
    summary = {
        "source": str(source),
        "output": str(output),
        "bytes": output.stat().st_size,
        "size_mb": round(size_mb, 1),
        "quantized_modules": len(quantized_names),
        "bf16_activation_layers": len(bf16_activation),
        "elapsed_s": round(elapsed, 1),
        "layers": layer_report,
    }
    if stats_out is not None:
        stats_out.parent.mkdir(parents=True, exist_ok=True)
        stats_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[w8a8] DONE: {output} ({size_mb:.1f} MB) in {elapsed:.1f}s", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source",
        type=Path,
        default=BOX
        / ".cache/huggingface/hub/models--Aratako--Irodori-TTS-v5-Small/snapshots"
        / "c3d7e80b0a139367c55c366b1b66106fed10ba06/model.safetensors",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=BOX / "models/Irodori-TTS-v5-Small-W8A8/model.safetensors",
    )
    ap.add_argument("--stats-out", type=Path, default=None)
    args = ap.parse_args()
    calibrate_and_quantize(args.source, args.output, stats_out=args.stats_out)


if __name__ == "__main__":
    main()
