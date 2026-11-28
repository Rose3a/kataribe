"""Developer step: the ONNX files of the DiT (adaLN precompute, W8A8) and the codec decoder, so the
Rust build can make every plan on the user's PC (`kataribe-rs build-plans`). Uses the same export
code as the Python TensorRT setup (bf16-fallback/adaln_builder.py, wrapper/trt_codec.py).

    [KATARIBE_CKPT=<model.safetensors>] python -I -X utf8 export_main_onnx.py OUT_DIR [--dit-only]

--dit-only: the DiT of one checkpoint (bf16 or W8A8, blockwise or not) without the codec decoder, which every
model shares (make it once). KATARIBE_CKPT picks the checkpoint (default: the Blockwise W8A8 one).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.setup_env()
out = Path([a for a in sys.argv[1:] if not a.startswith("--")][0]).resolve()
out.mkdir(parents=True, exist_ok=True)
box = common.BOX
work = out / "dit_work"
work.mkdir(exist_ok=True)
label = "fallback_adaln"
env = os.environ.copy()
env.update(IRODORI_CHECKPOINT=str(common.CKPT), IRODORI_TRT_LAB_DIR=str(box / "runtime/trt-lab"),
           IRODORI_TRT_WORK_DIR=str(work), IRODORI_TRT_OUTPUT_DIR=str(work), PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
folder = box / "irodori-tts/bf16-fallback"
for args in ([str(folder / "adaln_builder.py"), "capture"], [str(folder / "adaln_builder.py"), "export", "--label", label]):
    print("run", " ".join(Path(a).name for a in args), flush=True)
    subprocess.run([sys.executable, *args], env=env, cwd=box, check=True)
onnx_files = sorted(work.glob(f"{label}*"))
print("dit outputs:", [p.name for p in onnx_files], flush=True)
src = work / f"{label}.onnx"
shutil.copy2(src, out / "dit.onnx")
for extra in work.glob(f"{label}.onnx.*"):  # external weight data keeps its referenced name
    shutil.copy2(extra, out / extra.name)
for data in work.glob("*.data"):
    shutil.copy2(data, out / data.name)

if "--dit-only" in sys.argv:
    sys.exit(0)

# codec decoder, as trt_codec.build exports it (FP16 module, weight norm removed)
sys.path.insert(0, str(box / "irodori-tts" / "wrapper"))
import torch  # noqa: E402
import trt_codec  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
weights = trt_codec.codec_weights()
codec = trt_codec._load_codec(weights, None)
for module in codec.model.modules():
    if hasattr(module, "weight_g"):
        torch.nn.utils.remove_weight_norm(module)
model = codec.model.half()
with torch.inference_mode():
    torch.onnx.export(trt_codec._decoder_module(model), torch.zeros(1, 64, codec.latent_dim, device="cuda", dtype=torch.float16),
                      str(out / "codec_decoder.onnx"), dynamo=False, input_names=["latent"], output_names=["audio"],
                      opset_version=18, do_constant_folding=True,
                      dynamic_axes={"latent": {1: "frames"}, "audio": {2: "samples"}})
print("codec_decoder.onnx written", flush=True)
