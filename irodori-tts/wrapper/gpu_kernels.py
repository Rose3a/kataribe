"""小さな CUDA カーネルを、torch に同梱の NVRTC でその場で作って呼ぶ（nvcc も Triton も要らない）。

FP16 の DiT（velocity_graphs.py）とデコーダ（codec_fp16.py）が使う。いくつもの細かい演算を 1 つのカーネルに
まとめる考え方は、本家 Irodori-TTS の #77（Yuan Tong 氏）による。カーネルはここで書き直したもの。

対象は RTX 30 系（SM 8.0）以降。それより前の GPU では今までの BF16 のまま動かす。
IRODORI_FP16=0 で止められる（比較用）。
"""
from __future__ import annotations

import contextlib
import ctypes as ct
import os
import sys
from pathlib import Path

import torch

# FP16 の読み書き。CUDA のヘッダ（cuda_fp16.h）は torch に付いてこないので PTX を直接書く。
PRELUDE = r'''
typedef unsigned short half_t;
__device__ __forceinline__ float h2f(half_t h){ float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ half_t f2h(float f){ half_t h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
'''
_CACHE: dict = {}


def supported() -> bool:
    """FP16 の経路を使ってよい GPU・torch か。"""
    if os.environ.get("IRODORI_FP16", "1") == "0" or not torch.cuda.is_available() or not torch.version.cuda:
        return False
    return (torch.cuda.get_device_capability()[0] >= 8
            and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"))


@contextlib.contextmanager
def fp16_accumulation():
    """この中の FP16 の行列積は、途中の足し算も FP16 で行う（GeForce では約 1.5 倍速い）。"""
    flags = torch.backends.cuda.matmul
    before, flags.allow_fp16_accumulation = flags.allow_fp16_accumulation, True
    try:
        yield
    finally:
        flags.allow_fp16_accumulation = before


def _library(windows: str, linux: str):
    if sys.platform != "win32":
        return ct.CDLL(linux)
    bundled = Path(torch.__file__).parent / "lib" / windows
    return ct.WinDLL(str(bundled) if bundled.is_file() else windows)


def _driver():
    lib = _library("nvcuda.dll", "libcuda.so.1")
    lib.cuModuleLoadData.argtypes = [ct.c_void_p, ct.c_char_p]
    lib.cuModuleGetFunction.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_char_p]
    lib.cuLaunchKernel.argtypes = [ct.c_void_p, *[ct.c_uint] * 7, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    return lib


def _check(code: int, what: str) -> None:
    if code:
        raise RuntimeError(f"{what} failed (CUDA error {code})")


def _ptx(source: str) -> bytes:
    major = torch.version.cuda.split(".")[0]
    rtc = _library(f"nvrtc64_{major}0_0.dll", f"libnvrtc.so.{major}")
    program = ct.c_void_p()
    _check(rtc.nvrtcCreateProgram(ct.byref(program), source.encode(), b"kataribe.cu", 0, None, None), "nvrtcCreateProgram")
    try:
        sm = "".join(map(str, torch.cuda.get_device_capability()))
        options = (ct.c_char_p * 2)(f"--gpu-architecture=sm_{sm}".encode(), b"--std=c++17")
        failed = rtc.nvrtcCompileProgram(program, len(options), options)
        size = ct.c_size_t()
        if failed:
            rtc.nvrtcGetProgramLogSize(program, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(f"NVRTC: {log.value.decode(errors='replace')}")
        _check(rtc.nvrtcGetPTXSize(program, ct.byref(size)), "nvrtcGetPTXSize")
        ptx = ct.create_string_buffer(size.value)
        _check(rtc.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
        return ptx.raw
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(program))


class Kernel:
    """extern "C" のカーネル 1 つ。Tensor はポインタ、int は int、float は float として渡す。"""

    def __init__(self, driver, module, name: str):
        self.driver, self.name, self.function = driver, name, ct.c_void_p()
        _check(driver.cuModuleGetFunction(ct.byref(self.function), module, name.encode()), f"cuModuleGetFunction({name})")

    def __call__(self, grid, block: int, *args) -> None:
        values = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                if not arg.is_cuda:
                    raise ValueError(f"{self.name}: CUDA の Tensor だけを渡せます")
                values.append(ct.c_void_p(arg.data_ptr()))
            else:
                values.append(ct.c_float(arg) if isinstance(arg, float) else ct.c_int(arg))
        pointers = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
        x, y = grid if isinstance(grid, tuple) else (grid, 1)
        _check(self.driver.cuLaunchKernel(self.function, x, y, 1, block, 1, 1, 0,
                                          torch.cuda.current_stream().cuda_stream, pointers, None), self.name)


def build(source: str, *names: str) -> tuple[Kernel, ...]:
    """source（PRELUDE は自動で付く）をコンパイルし、names の順に返す。同じ source は 1 回だけ作る。"""
    key = (torch.cuda.current_device(), source)
    if key not in _CACHE:
        torch.zeros(1, device="cuda")  # このスレッドに CUDA の context を付ける
        driver, module = _driver(), ct.c_void_p()
        _check(driver.cuModuleLoadData(ct.byref(module), _ptx(PRELUDE + source)), "cuModuleLoadData")
        _CACHE[key] = driver, module
    return tuple(Kernel(*_CACHE[key], name) for name in names)
