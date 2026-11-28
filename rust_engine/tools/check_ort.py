"""Check the ONNX Runtime variants against the Python (TensorRT path) capture, model by model.

    python -I -X utf8 check_ort.py MODEL_DIR [--ep cpu|dml] [--only text,dur,...] [--capture DIR] [--line 1]
           [--ort-dir third_party/ort-dml-1.24.4]   # an onnxruntime build other than the venv's

Prints the relative RMS error of each output and the time of one run (after a warm-up run).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("models", type=Path)
ap.add_argument("--ep", default="cpu")
ap.add_argument("--only", default="text,dur,kv,adaln,dit,codec_decoder")
ap.add_argument("--capture", type=Path, default=Path(__file__).resolve().parents[1] / "capture")
ap.add_argument("--line", type=int, default=1)
ap.add_argument("--ort-dir", type=Path)
ap.add_argument("--dit-name", default="dit")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--repeat", type=int, default=1)
args = ap.parse_args()
if args.ort_dir:
    sys.path.insert(0, str(args.ort_dir.resolve()))
import onnxruntime as ort  # noqa: E402


def load_file(path):
    """safetensors -> numpy; BF16 / F16 come back as float32, U8/BOOL as uint8."""
    raw = Path(path).read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    dt = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32, "U8": np.uint8, "BOOL": np.uint8,
          "BF16": np.uint16, "F64": np.float64}
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        x = np.frombuffer(raw[base + a:base + b], dt[v["dtype"]]).reshape(v["shape"])
        if v["dtype"] == "BF16":
            x = (x.astype(np.uint32) << 16).view(np.float32)
        elif v["dtype"] == "F16":
            x = x.astype(np.float32)
        out[k] = x
    return out


print("onnxruntime", ort.__version__, ort.__file__, ort.get_available_providers(), flush=True)
cap = load_file(str(args.capture / f"line{args.line}.safetensors"))
meta = json.loads((args.capture / f"line{args.line}.json").read_text(encoding="utf-8"))


def f32(x):
    if x.dtype == np.uint16:  # safetensors numpy loads bf16 as ... (handled below)
        return (x.astype(np.uint32) << 16).view(np.float32)
    return x.astype(np.float32)


def get(name):
    x = cap[name]
    return x


def session(name):
    path = args.models / f"{name}.onnx"
    so = ort.SessionOptions()
    if args.threads:
        so.intra_op_num_threads = args.threads
    if args.ep == "dml":
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = [("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    t = time.perf_counter()
    s = ort.InferenceSession(str(path), so, providers=providers)
    print(f"  load {name}: {time.perf_counter() - t:.2f}s", flush=True)
    return s


def feed(s, values):
    out = {}
    types = {i.name: i.type for i in s.get_inputs()}
    for k, v in values.items():
        if k not in types:
            continue
        t = types[k]
        if t == "tensor(float)":
            out[k] = np.ascontiguousarray(v, dtype=np.float32)
        elif t == "tensor(float16)":
            out[k] = np.ascontiguousarray(v, dtype=np.float16)
        elif t == "tensor(bool)":
            out[k] = np.ascontiguousarray(v).astype(bool)
        elif t == "tensor(int64)":
            out[k] = np.ascontiguousarray(v, dtype=np.int64)
        else:
            out[k] = v
    return out


def run(s, values):
    f = feed(s, values)
    s.run(None, f)
    best = 1e9
    for _ in range(max(1, args.repeat)):
        t = time.perf_counter()
        outs = s.run(None, f)
        best = min(best, time.perf_counter() - t)
    return {o.name: v for o, v in zip(s.get_outputs(), outs)}, best * 1e3


def rel(ref, got):
    ref = np.asarray(ref, np.float64).ravel()
    got = np.asarray(got, np.float64).ravel()
    n = min(ref.size, got.size)
    e = ref[:n] - got[:n]
    return float(np.sqrt((e * e).sum() / max((ref[:n] * ref[:n]).sum(), 1e-30))), float(np.abs(e).max())


only = args.only.split(",")
F = lambda k: cap[k].astype(np.float32)  # noqa: E731  (bf16 tensors come back as float via safetensors? see below)

if "text" in only:
    s = session("text")
    o, ms = run(s, {"ids": cap["text_ids"], "mask": cap["text_mask_ids"]})
    valid = int(cap["text_mask_ids"].sum())
    r = rel(F("enc.text_state")[:, :valid], o["text_state"][:, :valid])
    print(f"text: rel {r[0]:.4f} max {r[1]:.3f} (valid {valid}) {ms:.1f} ms", flush=True)

if "dur" in only:
    s = session("dur")
    names = ["text_state", "text_mask", "speaker_state", "speaker_mask", "caption_state", "caption_mask",
             "duration_features", "has_speaker", "has_caption", "edge_mask", "edge_cap_frames"]
    o, ms = run(s, {n: cap[f"dur.in.{n}"] for n in names})
    print(f"dur: log_frames {o['log_frames']} vs {cap['dur.out']}, frames {np.expm1(o['log_frames'])} vs "
          f"{np.expm1(cap['dur.out'])}, token rel {rel(cap['dur.token_frames'], o['token_frames'])[0]:.2e} {ms:.1f} ms",
          flush=True)

if "kv" in only:
    s = session("kv")
    lt = cap["b1.text_mask"].shape[1]
    for b in (1, 3):
        ts = F("enc.text_state")[:, :lt]
        ss = F("enc.speaker_state")
        if b == 3:
            ts = np.concatenate([ts, np.zeros_like(ts), ts])
            ss = np.concatenate([ss, ss, np.zeros_like(ss)])
        cs = np.zeros((b, 1, 512), np.float32)
        o, ms = run(s, {"text_state": ts, "speaker_state": ss, "caption_state": cs})
        errs = [rel(F(f"b{b}.kv_{i}"), o[f"kv_{i}"])[0] for i in range(6)]
        print(f"kv b{b}: rel {['%.4f' % e for e in errs]} {ms:.1f} ms", flush=True)

if "adaln" in only:
    s = session("adaln")
    ts = cap["t_schedule"][:-1]
    tb = ts.astype(np.float32)
    # the plan input is bf16: round t to bf16 first
    tb = ((tb.view(np.uint32) + 0x7FFF + ((tb.view(np.uint32) >> 16) & 1)) & 0xFFFF0000).view(np.float32)
    o, ms = run(s, {"t": tb})
    print(f"adaln: rel {rel(F('adaln_table'), o['table'])[0]:.4f} {ms:.1f} ms", flush=True)

if "dit" in only:
    s = session(args.dit_name)
    times = []
    for call in range(len(meta["calls"])):
        x = F(f"call{call}.x")
        b = x.shape[0]
        mod = np.broadcast_to(F(f"call{call}.mod0")[None], (b, 12, 2, 3, 1280))
        feeds = {"x": x, "t": mod}
        for k in ("text_mask", "speaker_mask", "caption_mask", "rope_cos", "rope_sin",
                  "kv_0", "kv_1", "kv_2", "kv_3", "kv_4", "kv_5"):
            feeds[k] = cap[f"b{b}.{k}"] if cap[f"b{b}.{k}"].dtype != np.float32 or "rope" in k else F(f"b{b}.{k}")
            if "kv" in k:
                feeds[k] = F(f"b{b}.{k}")
        o, ms = run(s, feeds)
        times.append(ms)
        if call in (0, 5, 9, 10, 15):
            r = rel(F(f"call{call}.v"), o["v"])
            print(f"dit call{call} (b{b}): v rel {r[0]:.4f} max {r[1]:.3f}  {ms:.1f} ms", flush=True)
    print(f"dit: {sum(times):.0f} ms for {len(times)} calls", flush=True)

if "codec_decoder" in only:
    s = session("codec_decoder")
    for i in range(meta.get("codec_calls", 1)):
        lat = F(f"codec{i}.latent")
        o, ms = run(s, {"latent": lat})
        r = rel(F(f"codec{i}.audio"), o["audio"])
        print(f"codec{i} ({lat.shape[1]} frames): rel {r[0]:.4f} max {r[1]:.4f} {ms:.1f} ms", flush=True)
