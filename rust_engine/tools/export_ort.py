"""ONNX Runtime variants (CPU / DirectML) of the ONNX files the TensorRT build uses.

No PyTorch: the TensorRT ONNX graphs (bf16, W8A8 Q/DQ, FP16 codec) are rewritten with the onnx package.

    python -I -X utf8 export_ort.py --target cpu OUT_DIR [--only dit,text] [--dit-mode q|f|fa]
    python -I -X utf8 export_ort.py --target dml OUT_DIR

What changes:
- every BFLOAT16 tensor (initializers, Constant / ConstantOfShape values, Cast targets, graph I/O,
  value_info) becomes FLOAT (cpu) or FLOAT16 (dml). Neither the CPU EP nor DirectML computes in bf16.
- FLOAT16 graphs (the codec decoder) become FLOAT on cpu (the x86 CPU EP has no fp16 Conv); dml keeps fp16.
- W8A8 DiT (int8 weights with per-column scale, int8 activations with a static per-tensor scale):
    q  : keep the Q/DQ nodes (scales in fp32); ORT may fuse them into int8 kernels. 268 MB of weights.
    f  : weights dequantized offline (w = q * s) to the target float type, activation Q/DQ dropped.
    fa : weights dequantized offline, activation fake-quant (Q/DQ in fp32) kept: the same math as TensorRT.
  default: cpu -> q, dml -> f.
- metadata "kataribe_wire_dtypes": the dtype the Rust pipeline hands over / expects for each graph I/O
  (the TensorRT plan's dtype). The Rust ORT runner converts at the boundary.
Small files the pipeline reads next to the models (assets.safetensors, *.json, voice_latents/) are copied.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SRC = Path(__file__).resolve().parents[1]
PLANS = SRC / "plans"
MAIN = SRC / "onnx_main"
SOURCES = {
    "text": PLANS / "text.onnx", "dur": PLANS / "dur.onnx", "kv": PLANS / "kv.onnx", "adaln": PLANS / "adaln.onnx",
    "prefix": PLANS / "prefix.onnx", "speaker": PLANS / "speaker.onnx", "caption": PLANS / "caption.onnx",
    "codec_encoder": PLANS / "codec_encoder.onnx", "watermark": PLANS / "watermark.onnx",
    "dit": MAIN / "dit.onnx", "codec_decoder": MAIN / "codec_decoder.onnx",
}
# DirectML crashes inside these (adaln: the batched Einsum); computed once per step setting, so the CPU is fine
CPU_ON_DML = {"adaln"}
# src/build.rs profiles: prefix / speaker latents come in multiples of speaker_patch_size (4)
PROFILE_MIN = {"prefix": {"latent": [1, 4, 32]}, "speaker": {"latent": [1, 4, 32]}}
BF16, F16, F32 = TensorProto.BFLOAT16, TensorProto.FLOAT16, TensorProto.FLOAT
DNAME = {v: k for k, v in TensorProto.DataType.items()}


def tensor_float(t):
    """bf16 / fp16 / fp32 TensorProto -> float32 numpy array."""
    if t.data_type == BF16:
        if t.raw_data:
            bits = np.frombuffer(t.raw_data, np.uint16)
        else:
            bits = np.array(t.int32_data, dtype=np.uint32).astype(np.uint16)
        return (bits.astype(np.uint32) << 16).view(np.float32).reshape(tuple(t.dims))
    if t.data_type == F16:
        if t.raw_data:
            return np.frombuffer(t.raw_data, np.float16).astype(np.float32).reshape(tuple(t.dims))
        return np.array(t.int32_data, dtype=np.uint16).view(np.float16).astype(np.float32).reshape(tuple(t.dims))
    return numpy_helper.to_array(t).astype(np.float32)


def float_tensor(arr, name, target):
    if target == F16:
        finite = np.isfinite(arr)
        arr = np.where(finite, np.clip(arr, -65504.0, 65504.0), arr)
        out = numpy_helper.from_array(arr.astype(np.float16), name)
    else:
        out = numpy_helper.from_array(arr.astype(np.float32), name)
    return out


def convert_tensor(t, src_types, target):
    if t.data_type in src_types and t.data_type != target:
        t.CopyFrom(float_tensor(tensor_float(t), t.name, target))
        return True
    return False


def retype_value_info(vi, src_types, target):
    tt = vi.type.tensor_type
    if tt.elem_type in src_types:
        tt.elem_type = target


def fold_qdq(g, mode, target):
    """Rewrite the W8A8 Q/DQ pairs (see the module doc)."""
    init = {t.name: t for t in g.initializer}
    consumers = {}
    for n in g.node:
        for x in n.input:
            consumers.setdefault(x, []).append(n)
    remove = set()
    new_inits = []
    rename = {}
    drop = set()
    for n in g.node:
        if n.op_type == "DequantizeLinear" and n.input[0] in init:
            # weight: int8 (K, N), per-axis scale
            q = numpy_helper.to_array(init[n.input[0]]).astype(np.float32)
            s = tensor_float(init[n.input[1]])
            axis = next((a.i for a in n.attribute if a.name == "axis"), 1)
            shape = [1] * q.ndim
            shape[axis] = -1
            zp = 0.0
            if len(n.input) > 2 and n.input[2] in init:
                zp = numpy_helper.to_array(init[n.input[2]]).astype(np.float32).reshape(shape)
            w = (q - zp) * s.reshape(shape)
            new_inits.append(float_tensor(w, n.output[0], target))
            remove.add(id(n))
            drop.update(x for x in n.input if x in init)
        elif n.op_type == "QuantizeLinear" and mode == "f":
            dq = consumers.get(n.output[0], [])
            assert len(dq) == 1 and dq[0].op_type == "DequantizeLinear", n.name
            rename[dq[0].output[0]] = n.input[0]
            remove.add(id(n))
            remove.add(id(dq[0]))
    keep_nodes = [n for n in g.node if id(n) not in remove]
    for n in keep_nodes:
        for i, x in enumerate(n.input):
            if x in rename:
                n.input[i] = rename[x]
    for o in g.output:
        assert o.name not in rename
    del g.node[:]
    g.node.extend(keep_nodes)
    still = {x for n in g.node for x in n.input}
    kept = [t for t in g.initializer if not (t.name in drop and t.name not in still)]
    del g.initializer[:]
    g.initializer.extend(kept)
    g.initializer.extend(new_inits)


def qdq_scales_fp32(g, target):
    """Keep Q/DQ: scales to fp32. With an fp16 graph, cast around them (Q/DQ run in fp32)."""
    init = {t.name: t for t in g.initializer}
    for n in g.node:
        if n.op_type in ("QuantizeLinear", "DequantizeLinear"):
            t = init[n.input[1]]
            if t.data_type != F32:
                t.CopyFrom(numpy_helper.from_array(tensor_float(t), t.name))
    if target == F16:
        extra = []
        for n in list(g.node):
            if n.op_type == "QuantizeLinear":
                c = n.input[0] + "_f32"
                extra.append((n, helper.make_node("Cast", [n.input[0]], [c], to=F32, name=n.name + "_tof32"), "before"))
                n.input[0] = c
            elif n.op_type == "DequantizeLinear":
                o = n.output[0]
                n.output[0] = o + "_f32"
                extra.append((n, helper.make_node("Cast", [o + "_f32"], [o], to=F16, name=n.name + "_tof16"), "after"))
        nodes = list(g.node)
        out = []
        before = {id(n): c for n, c, w in extra if w == "before"}
        after = {id(n): c for n, c, w in extra if w == "after"}
        for n in nodes:
            if id(n) in before:
                out.append(before[id(n)])
            out.append(n)
            if id(n) in after:
                out.append(after[id(n)])
        del g.node[:]
        g.node.extend(out)


def fold_constant_casts(g):
    """Cast(initializer) -> a new initializer of the target type (weights cast bf16 -> fp32 in the graph).
    DirectML failed to create graphs where such a folded fp32 weight fed the graph's last node."""
    init = {t.name: t for t in g.initializer}
    consts = {n.output[0]: n for n in g.node if n.op_type == "Constant"}
    keep = []
    added = []
    for n in g.node:
        src = n.input[0] if n.op_type == "Cast" else None
        t = init.get(src) if src else None
        if t is None and src in consts:
            a = consts[src].attribute[0]
            t = a.t if a.type == onnx.AttributeProto.TENSOR else None
        to = next((a.i for a in n.attribute if a.name == "to"), None) if src else None
        if t is not None and to in (F32, F16) and t.data_type in (F32, F16, BF16):
            arr = tensor_float(t)
            added.append(float_tensor(arr, n.output[0], to))
            continue
        keep.append(n)
    del g.node[:]
    g.node.extend(keep)
    g.initializer.extend(added)
    used = {x for n in g.node for x in n.input} | {o.name for o in g.output}
    kept = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(kept)
    print(f"  folded {len(added)} constant casts", flush=True)


def drop_output_casts(m):
    """DirectML fails to create a graph whose output is Cast(fp32 -> fp16) (E_INVALIDARG at session
    creation, found by tools/dml_bisect.py). Output the fp32 tensor instead; the Rust side converts."""
    g = m.graph
    known = {vi.name: vi.type.tensor_type.elem_type for vi in list(g.input) + list(g.value_info)}
    known.update({t.name: t.data_type for t in g.initializer})
    producers = {o: n for n in g.node for o in n.output}
    users = {x for n in g.node for x in n.input}
    for vi in g.output:
        n = producers.get(vi.name)
        if n is None or n.op_type != "Cast" or vi.name in users:
            continue
        to = next(a.i for a in n.attribute if a.name == "to")
        if to != F16:
            continue
        src = n.input[0]
        src_type = known.get(src)
        if src_type is None:
            # one shape-inference pass for the cast input's type
            inferred = onnx.shape_inference.infer_shapes(m)
            known.update({vi.name: vi.type.tensor_type.elem_type for vi in inferred.graph.value_info})
            src_type = known.get(src, F32)
        g.node.remove(n)
        for m in g.node:
            for i, o in enumerate(m.output):
                if o == src:
                    m.output[i] = vi.name
            for i, x in enumerate(m.input):
                if x == src:
                    m.input[i] = vi.name
        vi.type.tensor_type.elem_type = src_type


def identity_gathernd_to_reshape(g):
    """GatherND(x[1, N], indices = (0, j) for j < N) is a reshape. DirectML fails to create this GatherND
    (E_INVALIDARG; the text encoder gathers its attention mask this way), so write it as Reshape."""
    init = {t.name: t for t in g.initializer}
    count = 0
    for n in g.node:
        if n.op_type != "GatherND" or n.input[1] not in init:
            continue
        idx = numpy_helper.to_array(init[n.input[1]])
        if idx.shape[-1] != 2:
            continue
        flat = idx.reshape(-1, 2)
        if not ((flat[:, 0] == 0).all() and (flat[:, 1] == np.arange(len(flat))).all()):
            continue
        shape_name = n.name + "_shape"
        g.initializer.append(numpy_helper.from_array(np.array(idx.shape[:-1], np.int64), shape_name))
        n.op_type = "Reshape"
        del n.attribute[:]
        n.input[1] = shape_name
        count += 1
    if count:
        print(f"  {count} identity GatherND -> Reshape", flush=True)


def reshape_allowzero_off(g):
    """DirectML rejects Reshape with allowzero=1 (E_INVALIDARG at session creation). With a constant
    target shape that has no 0, allowzero makes no difference: turn it off."""
    init = {t.name: t for t in g.initializer}
    consts = {n.output[0]: n.attribute[0].t for n in g.node if n.op_type == "Constant" and n.attribute[0].type == 4}
    count = 0
    for n in g.node:
        if n.op_type != "Reshape":
            continue
        az = next((a for a in n.attribute if a.name == "allowzero"), None)
        if az is None or az.i == 0:
            continue
        t = init.get(n.input[1]) or consts.get(n.input[1])
        if t is not None and (numpy_helper.to_array(t) != 0).all():
            az.i = 0
            count += 1
    if count:
        print(f"  {count} Reshape allowzero -> 0", flush=True)


def convert(name, src, dst, target_kind, dit_mode):
    t0 = time.perf_counter()
    m = onnx.load(str(src))
    g = m.graph
    wire = {}
    for vi in list(g.input) + list(g.output):
        wire[vi.name] = DNAME[vi.type.tensor_type.elem_type].lower()
    if target_kind == "cpu":
        src_types, target = {BF16, F16}, F32
    else:
        src_types, target = {BF16}, F16
    if name == "dit":
        if dit_mode in ("f", "fa"):
            fold_qdq(g, dit_mode, target)
        if dit_mode in ("q", "fa"):
            qdq_scales_fp32(g, target)
    for t in g.initializer:
        convert_tensor(t, src_types, target)
    for n in g.node:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.TENSOR:
                convert_tensor(a.t, src_types, target)
            elif a.type == onnx.AttributeProto.TENSORS:
                for t in a.tensors:
                    convert_tensor(t, src_types, target)
            if n.op_type == "Cast" and a.name == "to" and a.i in src_types:
                a.i = target
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        retype_value_info(vi, src_types, target)
    if target_kind == "dml":
        fold_constant_casts(g)
        drop_output_casts(m)
        identity_gathernd_to_reshape(g)
        reshape_allowzero_off(g)
    meta = {p.key: p.value for p in m.metadata_props}
    meta["kataribe_wire_dtypes"] = json.dumps(wire)
    meta["kataribe_variant"] = f"{target_kind}" + (f"-{dit_mode}" if name == "dit" else "")
    if name in PROFILE_MIN:
        # the TensorRT build's smallest shapes the pipeline reads (speaker_patch_size = smallest latent length)
        meta["kataribe_profile_min"] = json.dumps(PROFILE_MIN[name])
    del m.metadata_props[:]
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v)
    size = sum(len(t.raw_data) for t in g.initializer)
    if size > 1.8e9:
        onnx.save(m, str(dst), save_as_external_data=True, all_tensors_to_one_file=True, location=dst.name + ".data")
    else:
        onnx.save(m, str(dst))
    print(f"{name}: {DNAME[target]} -> {dst.name} {dst.stat().st_size / 2**20:.0f} MB in {time.perf_counter() - t0:.1f}s",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--target", choices=["cpu", "dml"], required=True)
    ap.add_argument("--only", default=",".join(SOURCES))
    ap.add_argument("--dit-mode", choices=["q", "f", "fa"])
    ap.add_argument("--dit-name", default="dit")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    dit_mode = args.dit_mode or ("q" if args.target == "cpu" else "f")
    for name in args.only.split(","):
        src = SOURCES[name]
        dst = out / (f"{args.dit_name}.onnx" if name == "dit" else f"{name}.onnx")
        if args.target == "dml" and name in CPU_ON_DML:
            # DirectML crashes on it: an fp32 copy for the CPU execution provider (<stem>.cpu.onnx)
            dst.unlink(missing_ok=True)
            convert(name, src, out / f"{name}.cpu.onnx", "cpu", dit_mode)
            continue
        convert(name, src, dst, args.target, dit_mode)
    for f in ("assets.safetensors", "codec_encoder.json", "watermark.json"):
        if (PLANS / f).exists() and not (out / f).exists():
            shutil.copy2(PLANS / f, out / f)
    if (PLANS / "voice_latents").is_dir() and not (out / "voice_latents").exists():
        shutil.copytree(PLANS / "voice_latents", out / "voice_latents")


if __name__ == "__main__":
    sys.exit(main())
