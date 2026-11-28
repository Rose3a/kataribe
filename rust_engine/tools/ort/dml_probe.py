"""Load one ONNX model with the DirectML EP and run it on random inputs, with verbose logging,
to find which node DirectML rejects or crashes on.

    python -I -X utf8 dml_probe.py MODEL.onnx [dim=value ...] [--sev 1] [--cpu-nodes Name1,Name2]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "ort-dml-1.24.4"))
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = args[0]
dims = dict(a.split("=") for a in args[1:] if "=" in a)
sev = int(sys.argv[sys.argv.index("--sev") + 1]) if "--sev" in sys.argv else 3
so = ort.SessionOptions()
so.enable_mem_pattern = False
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
so.log_severity_level = sev
if "--nofuse" in sys.argv:
    so.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
if "--noopt" in sys.argv:
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
if "--basic" in sys.argv:
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
if "--opt" in sys.argv:
    so.optimized_model_filepath = sys.argv[sys.argv.index("--opt") + 1]
s = ort.InferenceSession(path, so, providers=[("DmlExecutionProvider", {"device_id": 0})])
print("providers", s.get_providers(), flush=True)
feeds = {}
types = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(int64)": np.int64,
         "tensor(bool)": bool, "tensor(int32)": np.int32}
for i in s.get_inputs():
    shape = [int(dims.get(str(d), 1)) if not isinstance(d, int) else d for d in i.shape]
    t = types[i.type]
    if t is bool:
        feeds[i.name] = np.ones(shape, bool)
    elif t is np.int64:
        feeds[i.name] = np.ones(shape, np.int64)
    else:
        feeds[i.name] = (np.random.rand(*shape) * 0.5).astype(t)
    print("in", i.name, shape, i.type, flush=True)
out = s.run(None, feeds)
for o, v in zip(s.get_outputs(), out):
    print("out", o.name, v.shape, v.dtype, float(np.abs(v.astype(np.float32)).mean()), flush=True)
