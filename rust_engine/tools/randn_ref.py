"""torch.randn references for the Rust RNG check: OUT.safetensors with f32 and bf16 draws.

    python -I randn_ref.py OUT.safetensors
"""
import sys

import torch
from safetensors.torch import save_file

out = {}
for seed in (11, 1001, 4763674, 123456789012345):
    for frames in (13, 24, 96, 338, 750):
        g = torch.Generator(device="cuda").manual_seed(seed)
        out[f"f32_{seed}_{frames}"] = torch.randn((1, frames, 32), device="cuda", dtype=torch.float32, generator=g).cpu()
        g = torch.Generator(device="cuda").manual_seed(seed)
        out[f"bf16_{seed}_{frames}"] = torch.randn((1, frames, 32), device="cuda", dtype=torch.bfloat16, generator=g).cpu()
save_file(out, sys.argv[1])
print(len(out), "tensors")
