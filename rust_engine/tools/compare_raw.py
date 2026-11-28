"""Compare the raw outputs (KATARIBE_OUT_DIR of `synth`) of two builds bit for bit.

    python -I tools/compare_raw.py DIR_A DIR_B
"""
import sys
from pathlib import Path

import numpy as np

a, b = Path(sys.argv[1]), Path(sys.argv[2])
ok = True
for fa in sorted(a.glob("*.f32")) + sorted(a.glob("*.bf16")):
    fb = b / fa.name
    if not fb.exists():
        print(f"{fa.name}: missing in {b}")
        ok = False
        continue
    dt = np.uint16 if fa.suffix == ".bf16" else np.float32
    x, y = np.fromfile(fa, dtype=dt), np.fromfile(fb, dtype=dt)
    if x.shape != y.shape:
        print(f"{fa.name}: length {x.size} vs {y.size}")
        ok = False
        continue
    same = np.array_equal(x.view(np.uint8), y.view(np.uint8))
    if same:
        print(f"{fa.name}: identical ({x.size})")
    else:
        if dt == np.uint16:
            xf = (x.astype(np.uint32) << 16).view(np.float32)
            yf = (y.astype(np.uint32) << 16).view(np.float32)
        else:
            xf, yf = x, y
        d = np.abs(xf - yf)
        print(f"{fa.name}: DIFFERENT {np.count_nonzero(x != y)}/{x.size}, max |d| {d.max():.3e}")
        ok = False
print("ALL IDENTICAL" if ok else "DIFFERENCES FOUND")
