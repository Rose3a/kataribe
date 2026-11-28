"""SilentCipher (44.1 kHz) watermark for the Rust engine: the network part as a TensorRT plan, and
reference data to check the Rust signal processing (resample, STFT/ISTFT, message layout).

    python -I -X utf8 export_watermark.py OUT_DIR [--audio WAV]

watermark.plan: carrier (1, 1, F, T) f32, msg (1, 1, 5, T) f32 -> carrier_reconst (1, 1, F, T) f32
  (enc_c, transform_message, dec_c with |h|, band mask and SDR normalisation, utterance-level
   normalisation, ensure_negative_message -> relu(carrier - h)), FP32 like the checkpoint.
watermark_ref.safetensors: input audio (48 kHz), the 44.1 kHz resample, carrier/phase, msg, reconst,
  the 44.1 kHz watermarked signal and the final 48 kHz output of SilentCipherWatermarker.encode_one.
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
ap.add_argument("--audio", type=Path, default=common.HERE / "capture" / "line1.wav")
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import tensorrt as trt  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from irodori_tts.watermark import IRODORI_WATERMARK_PAYLOAD, SilentCipherWatermarker  # noqa: E402

wm = SilentCipherWatermarker(device="cuda")
assert wm.ready, "SilentCipher is not available"
m = wm.model
cfg = m.config
print("config: N_FFT", cfg.N_FFT, "HOP", cfg.HOP_LENGTH, "SR", m.sr, "message_dim", m.message_dim, "message_len", m.message_len,
      "band", cfg.message_band_size, "sdr", cfg.message_sdr, "negative", cfg.ensure_negative_message,
      "utt_norm", cfg.utterance_level_normalization, "frame_norm", cfg.frame_level_normalization, flush=True)
assert cfg.ensure_negative_message and cfg.utterance_level_normalization and not cfg.frame_level_normalization


class WmCore(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = m.enc_c.eval()
        self.dec = m.dec_c.eval()
        self.band = int(cfg.message_band_size)
        self.scale = 10 ** (float(cfg.message_sdr) / 20)

    def forward(self, carrier, msg):
        carrier_enc = self.enc(carrier)
        msg_enc = self.enc.transform_message(msg)
        merged = torch.cat((carrier_enc, carrier.repeat(1, 32, 1, 1), msg_enc.repeat(1, 32, 1, 1)), dim=1)
        h = torch.abs(self.dec.main(merged))
        h = torch.cat([h[:, :, :self.band], torch.zeros_like(h[:, :, self.band:])], dim=2)
        h = h / torch.mean(h ** 2, dim=2, keepdim=True) ** 0.5 / self.scale
        h = h * (torch.mean(carrier ** 2, dim=(2, 3), keepdim=True) ** 0.5)
        return torch.nn.functional.relu(carrier - h)


core = WmCore()
audio, rate = sf.read(str(args.audio), dtype="float32")
audio = torch.from_numpy(audio)
assert rate == 48000

with torch.no_grad():
    # the same steps as silentcipher Model.encode_wav (single channel), keeping the intermediates
    y48 = audio.to("cuda")
    y = torchaudio.functional.resample(y48.view(1, -1), orig_freq=48000, new_freq=m.sr).squeeze()
    power = torch.mean(y ** 2)
    yn = y * torch.sqrt(torch.tensor(m.average_energy_VCTK, device="cuda") / power)
    yb = yn.unsqueeze(0).unsqueeze(0)
    carrier, phase = m.stft.transform(yb.squeeze(1))
    carrier, phase = carrier[:, None], phase[:, None]

    def binary_encode(mes):
        bits = "".join("{0:08b}".format(x) for x in mes)
        return [int(bits[i * 2:i * 2 + 2], 2) for i in range(len(bits) // 2)]

    msgs, _ = m.letters_encoding(carrier.shape[3], [binary_encode(IRODORI_WATERMARK_PAYLOAD)])
    msg = torch.tensor(msgs, device="cuda", dtype=torch.float32).unsqueeze(0)
    reconst = core(carrier, msg)
    m.stft.num_samples = yb.shape[2]
    y_wm = m.stft.inverse(reconst.squeeze(1), phase.squeeze(1))[0, 0]
    y_wm = y_wm * torch.sqrt(power / torch.tensor(m.average_energy_VCTK, device="cuda"))
    out = torchaudio.functional.resample(y_wm.view(1, -1), orig_freq=m.sr, new_freq=48000).squeeze()[: audio.shape[0]]
    official = wm.encode_one(audio, sample_rate=48000)
    same = (out.cpu() - official).abs().max().item()
    print("replicated pipeline vs encode_one: max |diff|", same, flush=True)

save_file({"audio48": audio.contiguous(), "y44": y.cpu().contiguous(), "carrier": carrier.cpu().contiguous(),
           "phase": phase.cpu().contiguous(), "msg": msg.cpu().contiguous(), "reconst": reconst.cpu().contiguous(),
           "y_wm44": y_wm.cpu().contiguous(), "out48": official.contiguous()},
          str(args.out / "watermark_ref.safetensors"))
(args.out / "watermark.json").write_text(json.dumps({
    "sr": int(m.sr), "n_fft": int(cfg.N_FFT), "hop": int(cfg.HOP_LENGTH), "average_energy": float(m.average_energy_VCTK),
    "message_dim": int(m.message_dim), "message_len": int(m.message_len), "payload": list(IRODORI_WATERMARK_PAYLOAD),
}), encoding="utf-8")

# ---- ONNX -> TensorRT (FP32)
onnx_path = args.out / "watermark.onnx"
with torch.no_grad():
    torch.onnx.export(core, (carrier, msg), str(onnx_path), input_names=["carrier", "msg"], output_names=["reconst"],
                      opset_version=18, dynamo=False, do_constant_folding=True,
                      dynamic_axes={"carrier": {3: "t"}, "msg": {3: "t"}, "reconst": {3: "t"}})
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
parser = trt.OnnxParser(network, logger)
assert parser.parse_from_file(str(onnx_path)), [str(parser.get_error(i)) for i in range(parser.num_errors)]
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
F = carrier.shape[2]
prof = builder.create_optimization_profile()
prof.set_shape("carrier", (1, 1, F, 1), (1, 1, F, 220), (1, 1, F, 700))
prof.set_shape("msg", (1, 1, 5, 1), (1, 1, 5, 220), (1, 1, 5, 700))
config.add_optimization_profile(prof)
t = time.perf_counter()
plan = builder.build_serialized_network(network, config)
(args.out / "watermark.plan").write_bytes(bytes(plan))
print(f"watermark.plan built in {time.perf_counter() - t:.1f}s, {len(bytes(plan)) / 2**20:.1f} MB", flush=True)

eng = trt.Runtime(logger).deserialize_cuda_engine((args.out / "watermark.plan").read_bytes())
ctx = eng.create_execution_context()
ctx.set_input_shape("carrier", tuple(carrier.shape))
ctx.set_input_shape("msg", tuple(msg.shape))
got = torch.empty_like(reconst)
c, mm = carrier.contiguous(), msg.contiguous()
ctx.set_tensor_address("carrier", c.data_ptr())
ctx.set_tensor_address("msg", mm.data_ptr())
ctx.set_tensor_address("reconst", got.data_ptr())
side = torch.cuda.Stream()
ctx.execute_async_v3(side.cuda_stream)
torch.cuda.synchronize()
e = (got - reconst)
print("plan vs torch: rel", (e.norm() / reconst.norm()).item(), "max", e.abs().max().item(), flush=True)

# ---- the decoder must find the payload in the official output
res = m.decode_wav(official.to("cuda"), 48000, phase_shift_decoding=False)
print("decode official:", res, flush=True)
