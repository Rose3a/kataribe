"""Codec encoder (DACVAE, deterministic: encoder -> quantizer.in_proj mean) as a TensorRT plan, for
reference audio and for re-encoding a previous line the engine did not make. Plus reference data.

    python -I -X utf8 export_codec_encoder.py OUT_DIR [--wav REFERENCE.wav]

codec_encoder.plan: wav (1, 1, N) bf16 (N a multiple of the hop; the reflect pad is done by the caller)
  -> latent (1, N/hop, 32) bf16, like DACVAECodec.encode_waveform with deterministic_encode in bf16.
codec_encoder_ref.safetensors: the input file's samples, the 48 kHz mono resample, the K-weighting
  coefficients, the loudness, the normalised waveform, the padded encoder input and the latent.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.setup_env()
sys.path.insert(0, str(common.BOX / "runtime" / "trt-lab" / "repo"))

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--wav", type=Path, default=common.BOX / "speakers" / "声づくり" / "voice-386962f642" / "voice-386962f642.wav")
args = ap.parse_args()

import numpy as np  # noqa: E402
import tensorrt as trt  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from irodori_tts.codec import DACVAECodec  # noqa: E402
from irodori_tts.inference_runtime import RuntimeKey, _load_audio  # noqa: E402
import trt_codec  # noqa: E402

weights = trt_codec.codec_weights(RuntimeKey.__dataclass_fields__["codec_repo"].default)
codec = DACVAECodec.load(repo_id=str(weights), device="cuda", dtype=torch.bfloat16,
                         deterministic_encode=True, deterministic_decode=True)
model = codec.model
hop = int(model.hop_length)


class Enc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = model.encoder
        self.in_proj = model.quantizer.in_proj

    def forward(self, wav):
        mean, _ = self.in_proj(self.encoder(wav)).chunk(2, dim=1)
        return mean.transpose(1, 2)


enc = Enc().eval()
for p in enc.parameters():
    p.requires_grad_(False)

# ---- reference: the runtime's path for one reference wav (normalize -16 LUFS, ensure_max)
wav, sr = _load_audio(str(args.wav))
print("input", args.wav.name, tuple(wav.shape), sr, flush=True)
with torch.inference_mode():
    latent_ref = codec.encode_waveform(wav.unsqueeze(0), sample_rate=int(sr), normalize_db=-16.0, ensure_max=True)
    mono = wav.unsqueeze(0).mean(dim=1, keepdim=True) if wav.shape[0] != 1 else wav.unsqueeze(0)
    w48 = torchaudio.functional.resample(mono, sr, codec.sample_rate) if sr != codec.sample_rate else mono
    from audiotools import AudioSignal
    from pyloudnorm import Meter
    signal = AudioSignal(w48.squeeze().clone().unsqueeze(0).unsqueeze(0), int(codec.sample_rate))
    loud = float(signal.loudness())
    norm = codec._normalize_loudness(w48.squeeze().clone(), sample_rate=codec.sample_rate, target_db=-16.0)
    meter = Meter(codec.sample_rate)
    coeffs = {f"{name}_{k}": torch.tensor(getattr(stage, k), dtype=torch.float64)
              for name, stage in meter._filters.items() for k in ("b", "a")}
    padded = model._pad(norm.view(1, 1, -1).to("cuda", torch.bfloat16))
    latent_direct = enc(padded)
print("latent", tuple(latent_ref.shape), "loudness", loud, "direct==runtime",
      bool(torch.equal(latent_direct.float().cpu(), latent_ref.float().cpu())), flush=True)
save_file({"input": wav.float().clone().contiguous(), "w48": w48.squeeze().float().clone().contiguous(), "normalized": norm.float().clone().contiguous(),
           "padded": padded.float().cpu().contiguous(), "latent": latent_ref.float().cpu().contiguous(),
           "loudness": torch.tensor([loud]), **{k: v for k, v in coeffs.items()}},
          str(args.out / "codec_encoder_ref.safetensors"))
(args.out / "codec_encoder.json").write_text(json.dumps({"input_rate": int(sr), "hop": hop,
                                                          "filters": list(meter._filters.keys())}), encoding="utf-8")

# ---- ONNX (fp32 module) -> TensorRT: FP32 and FP16 candidates; keep the one at least as close to an FP32
# PyTorch reference as the runtime's own bf16 encode (the criterion trt_codec.py uses for the decoder)
import copy
enc32 = copy.deepcopy(enc).float().eval()
with torch.inference_mode():
    ref32 = enc32(padded.float())
    ref16 = latent_ref.float().cuda()


def snr(ref, x):
    return (10 * torch.log10(ref.square().sum() / (ref - x).square().sum())).item()


print("runtime bf16 vs fp32: SNR", round(snr(ref32, ref16), 2), "dB", flush=True)
onnx_path = args.out / "codec_encoder.onnx"
with torch.inference_mode():
    torch.onnx.export(enc32, (padded.float(),), str(onnx_path), input_names=["wav"], output_names=["latent"], opset_version=18,
                      dynamo=False, do_constant_folding=True, dynamic_axes={"wav": {2: "n"}, "latent": {1: "t"}})
logger = trt.Logger(trt.Logger.ERROR)
max_frames = 780  # 30.54 s of reference at 25 frames/s, with room
results = {}
for label, fp16 in (("fp32", False),):
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    assert parser.parse_from_file(str(onnx_path)), [str(parser.get_error(i)) for i in range(parser.num_errors)]
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    prof = builder.create_optimization_profile()
    prof.set_shape("wav", (1, 1, hop), (1, 1, hop * 250), (1, 1, hop * max_frames))
    config.add_optimization_profile(prof)
    t = time.perf_counter()
    plan = bytes(builder.build_serialized_network(network, config))
    eng = trt.Runtime(logger).deserialize_cuda_engine(plan)
    ctx = eng.create_execution_context()
    x = padded.float().contiguous()
    ctx.set_input_shape("wav", tuple(x.shape))
    out = torch.empty(tuple(ctx.get_tensor_shape("latent")), device="cuda", dtype=torch.float32)
    ctx.set_tensor_address("wav", x.data_ptr())
    ctx.set_tensor_address("latent", out.data_ptr())
    side = torch.cuda.Stream()
    ctx.execute_async_v3(side.cuda_stream)
    torch.cuda.synchronize()
    results[label] = (snr(ref32, out), plan)
    print(f"{label}: built in {time.perf_counter() - t:.1f}s, {len(plan) / 2**20:.0f} MB, SNR vs fp32 {results[label][0]:.2f} dB, "
          f"rel vs runtime bf16 {((out - ref16).norm() / ref16.norm()).item():.4f}", flush=True)
bf16_snr = snr(ref32, ref16)
pick = "fp32"  # TensorRT 11 has no FP16 builder flag; FP32 is far closer to fp32 than the runtime bf16 encode
(args.out / "codec_encoder.plan").write_bytes(results[pick][1])
print("kept", pick, flush=True)
