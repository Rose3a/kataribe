"""指定した wav を 1 本ずつ（バッチなし）書き起こす。haas_asr の .venv で。"""
import os, sys
from pathlib import Path
WORK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORK / "haas_asr"))
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import kda_torch
kda_torch.install()
import haas_asr, trt_encoder
model = haas_asr.load_model("third-intelligence/Haas-ja-v1.0")
trt_encoder.install(model)
for p in sys.argv[1:]:
    print(p, "->", model.transcribe([haas_asr.load_audio(p)], verbose=False)[0].text.strip(), flush=True)
