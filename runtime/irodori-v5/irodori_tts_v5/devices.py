"""Devices and precisions for inference: which are available, moving a module onto one,
and timing work that a device may still have queued."""

from __future__ import annotations

import gc
import time

import torch


def _is_mps_available() -> bool:
    backends = getattr(torch, "backends", None)
    if backends is None or not hasattr(backends, "mps"):
        return False
    return bool(torch.backends.mps.is_available())


def _is_xpu_available() -> bool:
    try:
        return bool(torch.xpu.is_available())
    except AttributeError:
        return False


def resolve_runtime_device(device: str | torch.device) -> torch.device:
    """Parse a device name and check that this machine has it.

    CPU, CUDA (with an optional index), MPS and XPU are supported.
    """
    resolved = torch.device(device)
    if resolved.type == "cpu":
        return resolved
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA device requested but torch.cuda.is_available() is False.")
        return resolved
    if resolved.type == "mps":
        if resolved.index is not None:
            raise ValueError("MPS device index is not supported. Use 'mps'.")
        if not _is_mps_available():
            raise ValueError("MPS device requested but torch.backends.mps.is_available() is False.")
        return torch.device("mps")
    if resolved.type == "xpu":
        if resolved.index is not None:
            raise ValueError("XPU device index is not supported. Use 'xpu'.")
        if not _is_xpu_available():
            raise ValueError("XPU device requested but torch.xpu.is_available() is False.")
        return torch.device("xpu")
    raise ValueError(
        f"Unsupported inference device={resolved!s}. Expected one of: cpu, cuda, mps, xpu."
    )


def list_available_runtime_devices() -> list[str]:
    """Device names usable on this machine, the preferred one first."""
    devices: list[str] = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if _is_mps_available():
        devices.append("mps")
    if _is_xpu_available():
        devices.append("xpu")
    devices.append("cpu")
    return devices


def default_runtime_device() -> str:
    """The preferred device of this machine: an accelerator if there is one, else the CPU."""
    return list_available_runtime_devices()[0]


def list_available_runtime_precisions(device: str | torch.device) -> list[str]:
    """Precision names usable on ``device``."""
    resolved = resolve_runtime_device(device)
    if resolved.type in ("cuda", "xpu"):
        return ["fp32", "bf16"]
    return ["fp32"]


def resolve_runtime_dtype(*, precision: str, device: torch.device) -> torch.dtype:
    """The floating-point dtype of a precision name (``fp32`` or ``bf16``) on ``device``."""
    mode = str(precision).strip().lower()
    if mode == "fp32":
        return torch.float32
    if mode == "bf16":
        if device.type not in ("cuda", "xpu"):
            raise ValueError("precision='bf16' currently requires CUDA or XPU device.")
        return torch.bfloat16
    raise ValueError(f"Unsupported precision={precision!r}. Expected one of: fp32, bf16.")


def move_module(
    module: torch.nn.Module, *, device: torch.device, dtype: torch.dtype
) -> torch.nn.Module:
    """Move ``module`` to ``device`` and cast its floating-point parameters and buffers to
    ``dtype``. Tensors of other dtypes (token ids, masks, packed integer weights of a
    quantized model) keep theirs, and the ``Parameter`` objects stay the same."""
    module.to(device=device)
    with torch.no_grad():
        for param in module.parameters():
            if param.is_floating_point() and param.dtype != dtype:
                param.data = param.data.to(device=device, dtype=dtype)
                if param.grad is not None:
                    param.grad.data = param.grad.data.to(device=device, dtype=dtype)
        for child in module.modules():
            for name, buffer in child._buffers.items():
                if buffer is None:
                    continue
                if buffer.is_floating_point() and buffer.dtype != dtype:
                    child._buffers[name] = buffer.to(device=device, dtype=dtype)
                elif buffer.device != device:
                    child._buffers[name] = buffer.to(device=device)
    return module


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "synchronize"):
            mps.synchronize()
    elif device.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and hasattr(xpu, "synchronize"):
            xpu.synchronize()


def _synchronize_each(devices: tuple[torch.device, ...]) -> None:
    seen: set[tuple[str, int | None]] = set()
    for device in devices:
        key = (device.type, device.index)
        if key not in seen:
            _synchronize(device)
            seen.add(key)


def start_timer(*devices: torch.device, sync: bool = True) -> float:
    """Start timing a stage. The devices finish their queued work first, so the stage is
    not charged for what was launched before it."""
    if sync:
        _synchronize_each(devices)
    return time.perf_counter()


def elapsed_seconds(start: float, *devices: torch.device, sync: bool = True) -> float:
    """Seconds since ``start_timer`` returned ``start``, once the devices have finished the
    work of the stage."""
    if sync:
        _synchronize_each(devices)
    return time.perf_counter() - start


class AsyncTimer:
    """Non-blocking stage timer using CUDA Events on single-GPU pipelines.

    Falls back to wall-clock timing on CPU or multi-device pipelines without
    calling ``torch.cuda.synchronize()`` between stages.
    """

    def __init__(self, *devices: torch.device):
        cuda_indices = {d.index if d.index is not None else 0 for d in devices if d.type == "cuda"}
        self.use_cuda_events = (
            len(cuda_indices) == 1
            and all(d.type in ("cuda", "cpu") for d in devices)
            and torch.cuda.is_available()
        )
        self.device = next((d for d in devices if d.type == "cuda"), None)
        self._start_ev = None
        self._end_ev = None
        self._start_wall = time.perf_counter()
        self._end_wall: float | None = None
        if self.use_cuda_events:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self._start_ev = ev

    def stop(self) -> AsyncTimer:
        if self.use_cuda_events and self._end_ev is None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self._end_ev = ev
        elif self._end_wall is None:
            self._end_wall = time.perf_counter()
        return self

    def elapsed(self) -> float:
        self.stop()
        if self.use_cuda_events and self._start_ev is not None and self._end_ev is not None:
            self._end_ev.synchronize()
            return self._start_ev.elapsed_time(self._end_ev) / 1000.0
        end = self._end_wall if self._end_wall is not None else time.perf_counter()
        return end - self._start_wall


def release_device_memory(*devices: torch.device) -> None:
    """Collect garbage and return the cached memory of the devices to the system."""
    gc.collect()
    for device in devices:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            mps = getattr(torch, "mps", None)
            if mps is not None and hasattr(mps, "empty_cache"):
                mps.empty_cache()
        elif device.type == "xpu":
            xpu = getattr(torch, "xpu", None)
            if xpu is not None and hasattr(xpu, "empty_cache"):
                xpu.empty_cache()
