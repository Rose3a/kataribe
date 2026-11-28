"""Summarise ONNX graphs: inputs/outputs (dtype, shape), op histogram, initializer dtypes.

    python -I -X utf8 inspect_onnx.py FILE.onnx ...
"""
import collections
import sys

import onnx
from onnx import TensorProto

names = {v: k for k, v in TensorProto.DataType.items()}


def shape(vi):
    return [d.dim_param or d.dim_value for d in vi.type.tensor_type.shape.dim]


for path in sys.argv[1:]:
    m = onnx.load(path, load_external_data=False)
    g = m.graph
    print(f"== {path}  opset {[ (o.domain, o.version) for o in m.opset_import]}")
    for vi in g.input:
        print("  IN ", vi.name, names[vi.type.tensor_type.elem_type], shape(vi))
    for vi in g.output:
        print("  OUT", vi.name, names[vi.type.tensor_type.elem_type], shape(vi))
    ops = collections.Counter((n.domain or "") + ":" + n.op_type for n in g.node)
    print("  ops:", dict(sorted(ops.items(), key=lambda x: -x[1])))
    init = collections.Counter()
    init_bytes = collections.Counter()
    for t in g.initializer:
        init[names[t.data_type]] += 1
        n = 1
        for d in t.dims:
            n *= d
        init_bytes[names[t.data_type]] += n
    print("  initializers:", dict(init), "elements:", {k: v for k, v in init_bytes.items()})
    casts = collections.Counter()
    for n in g.node:
        if n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to":
                    casts[names[a.i]] += 1
    print("  casts to:", dict(casts))
    # Q/DQ details
    q = [n for n in g.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")]
    if q:
        print("  Q/DQ nodes:", len(q))
