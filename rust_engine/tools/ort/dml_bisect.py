"""Find the first node DirectML refuses to create (session falls back to CPU) by cutting the graph.

    python -I -X utf8 dml_bisect.py MODEL.onnx WORK_DIR
"""
import subprocess
import sys
from pathlib import Path

import onnx
from onnx import helper, shape_inference

src, work = Path(sys.argv[1]), Path(sys.argv[2])
work.mkdir(parents=True, exist_ok=True)
base = work / "base.onnx"
m = onnx.load(str(src)) if not base.exists() else onnx.load(str(base))
m = shape_inference.infer_shapes(m)
types = {vi.name: vi for vi in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input)}
onnx.save(m, str(base), save_as_external_data=True, all_tensors_to_one_file=True, location="base.data", size_threshold=1024)
m = onnx.load(str(base), load_external_data=False)
nodes = list(m.graph.node)
print("nodes", len(nodes), flush=True)
TEST = Path(__file__).with_name("dml_probe.py")


def ok_upto(k):
    g = m.graph
    cut = onnx.ModelProto()
    cut.CopyFrom(m)
    del cut.graph.node[k + 1:]
    outs = [o for o in nodes[k].output if o in types]
    if not outs:
        return None
    del cut.graph.output[:]
    for o in outs:
        vi = types[o]
        if vi.type.tensor_type.elem_type == onnx.TensorProto.BOOL:
            # a bool partition output confuses the test: hand out a float copy instead
            cut.graph.node.append(helper.make_node("Cast", [o], [o + "_f"], to=onnx.TensorProto.FLOAT))
            cut.graph.output.append(helper.make_tensor_value_info(o + "_f", onnx.TensorProto.FLOAT, None))
        else:
            cut.graph.output.append(vi)
    # keep only the nodes the outputs need (dead nodes make DirectML fail on their own)
    need = {o.name for o in cut.graph.output}
    keep = []
    for n in reversed(list(cut.graph.node)):
        if any(o in need for o in n.output):
            keep.append(n)
            need.update(n.input)
    del cut.graph.node[:]
    cut.graph.node.extend(reversed(keep))
    path = work / "cut.onnx"
    onnx.save(cut, str(path))
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(TEST), str(path)], capture_output=True)
    out = r.stdout.decode("utf-8", "replace")
    return "providers ['DmlExecutionProvider'" in out


if "--at" in sys.argv:
    for k in map(int, sys.argv[sys.argv.index("--at") + 1].split(",")):
        print(k, nodes[k].op_type, nodes[k].name, ok_upto(k), flush=True)
    sys.exit(0)
lo, hi = -1, len(nodes) - 1  # ok(lo) (nothing) True, ok(hi) False
while hi - lo > 1:
    mid = (lo + hi) // 2
    k = mid
    res = ok_upto(k)
    while res is None and k < hi:
        k += 1
        res = ok_upto(k)
    print(f"cut at {k} ({nodes[k].op_type} {nodes[k].name}): {'ok' if res else 'FAIL'}", flush=True)
    if res:
        lo = k
    else:
        hi = k
n = nodes[hi]
print("first failing node:", hi, n.op_type, n.name, list(n.input), list(n.output),
      {a.name: helper.get_attribute_value(a) for a in n.attribute}, flush=True)
for x in n.input:
    if x in types:
        t = types[x].type.tensor_type
        print("  in", x, t.elem_type, [d.dim_value or d.dim_param for d in t.shape.dim])
