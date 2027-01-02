"""Irodori-TTS v5 向けの TensorRT plan 構築・キャッシュ管理・推論アダプタ。

既存の v4 系（trt_cache.py / trt_adaln.py / trt_int4.py / runtime/trt-lab/*）とは完全に独立した
キャッシュ identity と実行エンジンを持つため、v4 の TensorRT plan キャッシュを一切無効化しない。

- 実行コンテキストに ``USER_MANAGED`` を採用し、実際の (B, S, C) に必要な scratch だけを一時確保する
  （最大 60 秒・最大 batch 5 のプロファイルでも待機・通常発話時の VRAM を圧迫しない）。
- RF モデルでは既定で adaLN 事前計算（mod: (B, L, 2, 3, D)）を使う（IRODORI_ADALN=0 で無効化可）。
- 5 系統の文脈 K/V（text / speaker / voice / style / prefix）を連結・圧縮した 1 組の
  (ctx_mask, ctx_k, ctx_v) として plan へ渡し、speaker_kv_scale の in-place 書き換えも
  tensor._version の変化で自動追従する。
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from trt_cache import BOX, cache_key, digest, model_digest
from trt_int4 import INT4_QUANTIZATION, checkpoint_quantization

W8A8_QUANTIZATION = "int8_dynamic_activation_int8_weight"

V5_RUNTIME_DIR = BOX / "runtime" / "irodori-v5"
BUILDER_DIR = BOX / "irodori-tts" / "bf16-fallback"
OFFICIAL_W8A8_BUILDER = BUILDER_DIR / "v5_official_w8a8_builder.py"
PLAN_SCHEMA_VERSION = 1
MAX_RELATIVE_RMSE = 0.1
MAX_RELATIVE_RMSE_INT4 = 0.05
PARTS = ("shift", "scale", "gate")
# BF16 で計算する所を FP16 にした plan（v5_fp16_builder.py）→ 作れなかったときに戻る今までの方式
FP16_BASE = {"adaln_fp16": "adaln", "fp16": "bf16", "w8a8_fp16": "w8a8", "w8a8_noadaln_fp16": "w8a8_bf16"}
CHECK_ENV = "IRODORI_ADALN_CHECK"
LOGGER = None
_KV_MUTATION_EPOCH: dict[int, int] = {}


def _read_metadata(checkpoint: Path | str) -> dict:
    try:
        with open(checkpoint, "rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                return {}
            header_len = struct.unpack("<Q", raw)[0]
            if not 0 < header_len <= 64 * 1024 * 1024:
                return {}
            header = json.loads(handle.read(header_len).decode("utf-8", "replace"))
        return header.get("__metadata__") or {}
    except (OSError, ValueError, TypeError, AttributeError, struct.error):
        return {}


def _read_config_json(checkpoint: Path | str) -> dict:
    try:
        return json.loads(_read_metadata(checkpoint).get("config_json") or "{}")
    except (ValueError, TypeError, AttributeError):
        return {}


def _has_trt_activation_scales(checkpoint: Path | str) -> bool:
    """W8A8 の plan に要る活性の目盛りがあるか（メタデータか、本家の W8A8 用に同梱したもの）。"""
    import v5_w8a8
    return bool(v5_w8a8.quantization_payload(checkpoint)[0].get("trt_activation_amax"))


def is_v5_checkpoint(checkpoint: Path | str) -> bool:
    return "prefix_dim" in _read_config_json(checkpoint)


def _gpu_supports_fp8() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        return (major, minor) >= (8, 9)
    except Exception:  # noqa: BLE001
        return False


def fp8_mode() -> str:
    """'auto'（既定: SM 8.9+ の W8A8 モデルで FP8 自動利用）/ '1'（BF16・MeanFlow も FP8 化）/ '0'（無効）。"""
    return os.environ.get("IRODORI_FP8", "auto").strip().lower()


def plan_mode(checkpoint: Path | str, *, allow_adaln: bool = True) -> str:
    """この v5 チェックポイントに対して使う plan 方式。

    BF16 と W8A8 は、BF16 の計算を FP16 にした方式（FP16_BASE）を使う（IRODORI_FP16=0 で今までの方式）。
    """
    mode = _base_plan_mode(checkpoint, allow_adaln=allow_adaln)
    if os.environ.get("IRODORI_FP16", "1") == "0":
        return mode
    return next((fp16 for fp16, base in FP16_BASE.items() if base == mode), mode)


def _base_plan_mode(checkpoint: Path | str, *, allow_adaln: bool = True) -> str:
    """'adaln' / 'bf16' / 'fp8' / 'fp8_bf16' / 'int4' / 'w8a8' / 'w8a8_bf16'。"""
    quant = checkpoint_quantization(checkpoint)
    cfg = _read_config_json(checkpoint)
    flow = str(cfg.get("flow_parameterization") or "rf_velocity").strip().lower()
    use_adaln = bool(
        allow_adaln and flow != "meanflow" and os.environ.get("IRODORI_ADALN", "1") != "0"
    )
    fp8 = fp8_mode()
    fp8_hw = fp8 != "0" and _gpu_supports_fp8()
    if quant == INT4_QUANTIZATION:
        return "int4"
    if quant == W8A8_QUANTIZATION and _has_trt_activation_scales(checkpoint):
        if fp8_hw:
            return "fp8" if use_adaln else "fp8_bf16"
        return "w8a8" if use_adaln else "w8a8_bf16"
    if quant is not None:
        raise RuntimeError(
            f"v5 の量子化形式 {quant!r} は TensorRT に対応していません（BF16・活性スケール付き W8A8・INT4 のみ対応）。"
            "NVIDIA (CUDA) を選んでください"
        )
    if fp8_hw and fp8 == "1":
        return "fp8" if use_adaln else "fp8_bf16"
    return "adaln" if use_adaln else "bf16"


def v5_sources(mode: str | None = None) -> dict[str, str]:
    if mode in FP16_BASE:
        path = BUILDER_DIR / "v5_fp16_builder.py"
        return {**v5_sources(FP16_BASE[mode]), str(path.relative_to(BOX)): digest(path)}
    files = [
        BUILDER_DIR / "v5_builder.py",
        V5_RUNTIME_DIR / "irodori_tts_v5" / "model.py",
        V5_RUNTIME_DIR / "irodori_tts_v5" / "layers.py",
        V5_RUNTIME_DIR / "irodori_tts_v5" / "conditions.py",
        V5_RUNTIME_DIR / "irodori_tts_v5" / "config.py",
    ]
    if mode == "int4":
        files.append(BUILDER_DIR / "int4_builder.py")
    elif mode in ("w8a8", "w8a8_bf16"):
        files.append(BUILDER_DIR / "v5_int8_builder.py")
        files.append(BUILDER_DIR / "int8_builder.py")
    elif mode in ("fp8", "fp8_bf16"):
        files.append(BUILDER_DIR / "fp8_builder.py")
        files.append(BUILDER_DIR / "int8_builder.py")
    return {str(p.relative_to(BOX)): digest(p) for p in files if p.exists()}


def v5_env_identity(mode: str) -> dict:
    import tensorrt as trt
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("この TensorRT 変換には BF16 対応 CUDA GPU が必要です")
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    return dict(
        generation="v5",
        schema=PLAN_SCHEMA_VERSION,
        variant=f"v5_{mode}",
        mode=mode,
        gpu=gpu.name,
        capability=[gpu.major, gpu.minor],
        device=str(getattr(gpu, "uuid", "")),
        trt=trt.__version__,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        v5_sources=v5_sources(mode),
    )


def cache_identity(checkpoint: Path | str, mode: str | None = None) -> dict:
    resolved_mode = mode or plan_mode(checkpoint)
    return dict(model=model_digest(checkpoint), **v5_env_identity(resolved_mode), **bundled_scales_identity(checkpoint))


def bundled_scales_identity(checkpoint: Path | str | None = None) -> dict:
    """同梱の目盛りで作る plan だけに足す鍵（ほかのモデルの plan の鍵は変えない）。None なら今の値。"""
    import v5_w8a8
    if checkpoint is not None and not v5_w8a8.uses_bundled_scales(checkpoint):
        return {}
    return dict(bundled_scales={p.name: digest(p) for p in (v5_w8a8.BUNDLED, OFFICIAL_W8A8_BUILDER)})


def plan_filename(mode: str) -> str:
    return f"v5_{mode}.plan"


def valid_cache(folder: Path, identity: dict) -> bool:
    try:
        record = json.loads((folder / "ready.json").read_text(encoding="utf-8"))
        plan = folder / plan_filename(identity["mode"])
        return (
            record["identity"] == identity
            and plan.stat().st_size > 0
            and record["plan_sha256"] == digest(plan)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _ensure_plan_mode(checkpoint: Path | str, mode: str, progress, log) -> Path:
    progress("TensorRT (v5): モデルと GPU を確認中", 18)
    identity = cache_identity(checkpoint, mode=mode)
    label = f"v5_{mode}"
    plan_name = plan_filename(mode)
    cache = BOX / ".cache" / "trt" / cache_key(identity)
    if valid_cache(cache, identity):
        log(f"TensorRT (v5): 対応する {label} plan を再利用")
        return cache / plan_name

    cache.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="build-", dir=cache.parent))
    builder = BUILDER_DIR / "v5_builder.py"
    int8_builder = BUILDER_DIR / "v5_int8_builder.py"
    env = os.environ.copy()
    env.update(
        IRODORI_CHECKPOINT=str(checkpoint),
        IRODORI_TRT_WORK_DIR=str(work),
        IRODORI_TRT_OUTPUT_DIR=str(work),
        PYTHONIOENCODING="utf-8",
        PYTHONUTF8="1",
        PYTHONUNBUFFERED="1",
    )
    base = FP16_BASE.get(mode)
    if base is not None:
        fp16_builder = str(BUILDER_DIR / "v5_fp16_builder.py")
        capture_args = [fp16_builder, "capture", "--base", base]
        export_args = [fp16_builder, "export", "--base", base, "--label", label]
    elif mode in ("w8a8", "w8a8_bf16"):
        use_adaln = mode == "w8a8"
        capture_args = [str(int8_builder), "capture"] + (["--adaln"] if use_adaln else [])
        export_args = [str(int8_builder), "export", "--label", label] + (["--adaln"] if use_adaln else [])
    else:
        capture_args = [str(builder), "capture", "--mode", mode]
        if mode in ("adaln", "fp8"):
            capture_args.append("--adaln")
        export_args = [str(builder), "export", "--label", label, "--mode", mode]
    if "bundled_scales" in identity:
        capture_args.insert(0, str(OFFICIAL_W8A8_BUILDER))
        export_args.insert(0, str(OFFICIAL_W8A8_BUILDER))
    stage_export = {
        "adaln": "v5 adaLN 事前計算の ONNX 変換",
        "fp8": "v5 adaLN 事前計算の FP8 ONNX 変換",
        "fp8_bf16": "v5 FP8 ONNX 変換",
        "int4": "v5 INT4 ONNX 変換",
        "w8a8": "v5 adaLN 事前計算の W8A8 INT8 ONNX 変換",
        "w8a8_bf16": "v5 W8A8 INT8 ONNX 変換",
        "bf16": "v5 BF16 ONNX 変換",
        "adaln_fp16": "v5 adaLN 事前計算の FP16 ONNX 変換",
        "fp16": "v5 FP16 ONNX 変換",
        "w8a8_fp16": "v5 adaLN 事前計算の W8A8＋FP16 ONNX 変換",
        "w8a8_noadaln_fp16": "v5 W8A8＋FP16 ONNX 変換",
    }[mode]
    steps = [
        ("v5 変換用の入力を準備", 22, capture_args),
        (stage_export, 35, export_args),
        ("v5 plan 構築（初回は時間がかかります）", 48, [str(builder), "build", "--label", label]),
        ("v5 推論検証", 75, [str(Path(__file__)), "--verify", str(work), label]),
    ]
    logfile = work / "build.log"
    log(f"TensorRT v5 build log: {logfile}")
    with logfile.open("w", encoding="utf-8") as output:
        for stage, percent, args in steps:
            progress("TensorRT: " + stage, percent)
            output.write(stage + "\n")
            output.flush()
            result = subprocess.run(
                [sys.executable, *args],
                env=env,
                cwd=BOX,
                stdout=output,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode:
                output.flush()
                with logfile.open("rb") as detail:
                    detail.seek(0, os.SEEK_END)
                    detail.seek(max(0, detail.tell() - 12000))
                    tail = detail.read().decode("utf-8", errors="replace")
                log("TensorRT v5 child process failed:\n" + tail)
                lines = [line.strip() for line in tail.splitlines() if line.strip()]
                reason = lines[-1][:1000] if lines else f"exit code {result.returncode}"
                raise RuntimeError(
                    f"TensorRT {stage}に失敗しました: {reason}\nログ: {logfile}。CUDA に切り替えて利用できます"
                )

    if model_digest(checkpoint) != identity["model"]:
        raise RuntimeError("変換中にモデルが変更されました。設定を再適用してください")

    cache.mkdir(exist_ok=True)
    plan = work / plan_name
    verify_info = json.loads((work / "verify.json").read_text(encoding="utf-8"))
    record = dict(identity=identity, plan_sha256=digest(plan), verify=verify_info)
    log(f"TensorRT (v5): {label} plan の検証 relative RMSE {verify_info['relative_rmse']:.4f}")
    plan.replace(cache / plan_name)
    marker = work / "ready.json"
    marker.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    marker.replace(cache / "ready.json")
    shutil.rmtree(work, ignore_errors=True)
    return cache / plan_name


def ensure_plan(checkpoint: Path | str, progress, log) -> Path:
    """v5 用の TensorRT plan を返す（無ければ構築）。FP16 / FP8 / adaLN 失敗時は下位方式へ段階的にフォールバック。"""
    mode = plan_mode(checkpoint, allow_adaln=True)
    if mode in FP16_BASE:
        try:
            return _ensure_plan_mode(checkpoint, mode, progress, log)
        except Exception as exc:  # noqa: BLE001
            log(f"v5 {mode} plan の構築に失敗したため {FP16_BASE[mode]} plan で再試行します: {exc}")
            mode = FP16_BASE[mode]
    is_w8a8 = (
        checkpoint_quantization(checkpoint) == W8A8_QUANTIZATION
        and _has_trt_activation_scales(checkpoint)
    )
    try:
        return _ensure_plan_mode(checkpoint, mode, progress, log)
    except Exception as exc:  # noqa: BLE001
        if mode == "fp8":
            next_mode = "w8a8" if is_w8a8 else "adaln"
            log(f"v5 fp8 plan の構築に失敗したため {next_mode} plan で再試行します: {exc}")
            try:
                return _ensure_plan_mode(checkpoint, next_mode, progress, log)
            except Exception as exc2:  # noqa: BLE001
                last_mode = "w8a8_bf16" if is_w8a8 else "bf16"
                log(f"v5 {next_mode} plan の構築にも失敗したため {last_mode} plan で再試行します: {exc2}")
                return _ensure_plan_mode(checkpoint, last_mode, progress, log)
        if mode == "fp8_bf16":
            next_mode = "w8a8_bf16" if is_w8a8 else "bf16"
            log(f"v5 fp8_bf16 plan の構築に失敗したため {next_mode} plan で再試行します: {exc}")
            return _ensure_plan_mode(checkpoint, next_mode, progress, log)
        if mode == "adaln":
            log(f"v5 adaln plan の構築に失敗したため BF16 plan で再試行します: {exc}")
            return _ensure_plan_mode(checkpoint, "bf16", progress, log)
        if mode == "w8a8":
            log(f"v5 w8a8 (adaLN) plan の構築に失敗したため adaLN なし W8A8 plan で再試行します: {exc}")
            return _ensure_plan_mode(checkpoint, "w8a8_bf16", progress, log)
        raise


# ------------------------------------------------------------------ runtime
def _v5_logger():
    global LOGGER
    import tensorrt as trt

    existing = getattr(sys.modules.get("run_engine"), "LOGGER", None)
    if existing is not None:
        return existing
    if LOGGER is None:
        LOGGER = trt.Logger(trt.Logger.WARNING)
    return LOGGER


class V5Engine:
    """v5 DiT 向け TensorRT 実行器。USER_MANAGED で現在の (B, S, C) 分だけ scratch を確保する。"""

    def __init__(self, plan_path: Path | str):
        import tensorrt as trt
        import torch

        self.torch = torch
        self.trt = trt
        self.plan_path = Path(plan_path)
        self.logger = _v5_logger()
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(self.plan_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"v5 TensorRT plan deserialization failed: {plan_path}")
        self.context = self.engine.create_execution_context(
            trt.ExecutionContextAllocationStrategy.USER_MANAGED
        )
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.input_names = [
            name for name in self.names if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
        ]
        self.output_name = "v"
        self.outputs: dict[tuple[int, ...], torch.Tensor] = {}
        self.scratch: torch.Tensor | None = None
        self.arena = None  # vram_trim.ScratchArena。あれば codec と作業領域を分け合う
        self.takes_mod = len(self.engine.get_tensor_shape("t")) == 5
        self.has_delta_t = "delta_t" in self.input_names
        _, _, x_high = self.engine.get_tensor_profile_shape("x", 0)
        _, _, ctx_high = self.engine.get_tensor_profile_shape("ctx_mask", 0)
        self.max_batch = int(x_high[0])
        self.max_frames = int(x_high[1])
        self.max_ctx = int(ctx_high[1])
        self.dtype_map = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.bfloat16: torch.bfloat16,
            trt.bool: torch.bool,
            trt.int32: torch.int32,
            trt.int64: torch.int64,
        }
        # FP16 の plan には、BF16 のエンコーダとサンプラーが作った入力をこの型に直して渡す
        self.input_dtypes = {name: self.dtype_map[self.engine.get_tensor_dtype(name)] for name in self.input_names}
        self.output_dtype = self.dtype_map[self.engine.get_tensor_dtype(self.output_name)]
        self.fp16 = self.input_dtypes["x"] == torch.float16
        self._last_shapes = None

    def drop_buffers(self) -> None:
        self.outputs.clear()
        self.scratch = None
        self._last_shapes = None

    def close(self) -> None:
        self.drop_buffers()
        self.context = None
        self.engine = None
        self.runtime = None

    def __call__(self, xs: tuple) -> "torch.Tensor":
        torch = self.torch
        if len(xs) != len(self.input_names):
            raise ValueError(f"v5 engine expects {len(self.input_names)} inputs, got {len(xs)}")
        context = self.context
        engine = self.engine
        shapes = tuple(tuple(t.shape) for t in xs)
        shapes_changed = shapes != self._last_shapes
        for name, tensor, shape in zip(self.input_names, xs, shapes):
            expected = self.input_dtypes[name]
            if not tensor.is_cuda or not tensor.is_contiguous() or tensor.dtype != expected:
                raise ValueError(f"{name} must be contiguous CUDA {expected}, got {tensor.device}/{tensor.dtype}")
            if shapes_changed and not context.set_input_shape(name, shape):
                low, _, high = engine.get_tensor_profile_shape(name, 0)
                raise ValueError(f"{name} shape {shape} outside profile {low}..{high}")
            if not context.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError(f"Binding failed for {name}")

        if shapes_changed:
            out_shape = tuple(context.get_tensor_shape(self.output_name))
            if min(out_shape) < 0:
                raise ValueError(f"Unresolved v5 output shape: {out_shape}")
            output = self.outputs.get(out_shape)
            if output is None:
                output = torch.empty(out_shape, device="cuda", dtype=self.output_dtype)
                self.outputs[out_shape] = output
            self._last_output = output
            need = max(1, int(context.update_device_memory_size_for_shapes()))
            if self.arena is not None:
                self.scratch = self.arena.take(need)
            elif self.scratch is None or self.scratch.numel() < need:
                self.scratch = torch.empty(need, device="cuda", dtype=torch.uint8)
            context.set_device_memory(self.scratch.data_ptr(), self.scratch.numel())
            self._last_shapes = shapes
        output = self._last_output
        context.set_tensor_address(self.output_name, output.data_ptr())

        if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("v5 TensorRT execution failed")
        return output


# ------------------------------------------------------------------ adaLN precompute
def v5_t_schedule(num_steps: int, mode: str, sway_coeff: float, device, init_scale: float = 0.999):
    import torch

    u = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
    if str(mode).strip().lower() == "sway":
        u = u + float(sway_coeff) * (torch.cos(0.5 * math.pi * u) + u - 1.0)
        u = u.clamp(0.0, 1.0)
    return (1.0 - u) * init_scale


def v5_cfg_zero_skip_steps(
    num_steps: int,
    mode: str = "linear",
    sway_coeff: float = -1.0,
    use_cfg_zero_star: bool = True,
    cfg_zero_init_steps: int = 1,
    max_dt: float = 0.05,
) -> int:
    """irodori_tts_v5.rf.cfg_zero_skip_steps と同じ条件で先頭の Zero-Init スキップ段数を返す。"""
    if not use_cfg_zero_star:
        return 0
    n = int(num_steps)
    want = max(0, int(cfg_zero_init_steps))
    if want <= 0 or n <= want:
        return 0
    schedule = v5_t_schedule(n, mode, sway_coeff, "cpu")
    skip = 0
    for i in range(want):
        if float((schedule[i] - schedule[i + 1]).item()) < max_dt:
            skip += 1
        else:
            break
    return skip


def stack_v5_adaln_weights(model):
    import torch

    def per(attr, getter):
        return torch.stack(
            [
                torch.stack(
                    [
                        torch.stack([getter(getattr(ad, f"{n}_{attr}")) for n in PARTS])
                        for ad in (b.attention_adaln, b.mlp_adaln)
                    ]
                )
                for b in model.blocks
            ]
        )

    with torch.no_grad():
        wd = per("down", lambda m: m.weight.detach())
        wu = per("up", lambda m: m.weight.detach())
        bu = per("up", lambda m: m.bias.detach())
    return wd.contiguous(), wu.contiguous(), bu.contiguous()


def compute_v5_adaln_table(cond_module, wd, wu, bu, time_dim: int, t_values):
    import torch
    import torch.nn.functional as F

    if str(V5_RUNTIME_DIR) not in sys.path:
        sys.path.insert(0, str(V5_RUNTIME_DIR))
    from irodori_tts_v5.layers import get_timestep_embedding

    with torch.no_grad():
        emb = get_timestep_embedding(t_values, time_dim).to(wd.dtype)
        c = torch.stack(cond_module(emb).chunk(3, dim=-1), dim=1)  # (S, 3, D)
        h = torch.einsum("spd,lapkd->slapk", F.silu(c), wd)  # (S, L, 2, 3, R)
        return (torch.einsum("slapk,lapdk->slapd", h, wu) + bu + c[:, None, None]).contiguous()


def _exact_adaln_weights(cond, weights, checkpoint):
    """(cond_module, 積んだ重み) を、チェックポイントの FP32 から作った FP16 に替える。FP32 で入っていなければそのまま。"""
    import torch
    from safetensors import safe_open

    layers = weights[0].shape[0]
    stacked = [[f"blocks.{i}.{ada}.{part}_{kind}" for i in range(layers)
                for ada in ("attention_adaln", "mlp_adaln") for part in PARTS]
               for kind in ("down.weight", "up.weight", "up.bias")]
    with safe_open(str(checkpoint), "pt") as handle:
        names = set(handle.keys())
        wanted = [f"cond_module.{k}" for k in cond.state_dict()] + [n for group in stacked for n in group]
        if any(n not in names or handle.get_slice(n).get_dtype() != "F32" for n in wanted):
            return cond, weights
        cond.load_state_dict({k: handle.get_tensor(f"cond_module.{k}") for k in cond.state_dict()}, assign=True)
        exact = tuple(torch.stack([handle.get_tensor(n) for n in group]).view(w.shape).half().to(w.device)
                      for group, w in zip(stacked, weights))
    return cond.half().to(weights[0].device), exact


class V5AdalnPrecompute:
    """v5 DiT 用の adaLN 事前計算器（plan へ渡す mod: (B, L, 2, 3, D) を一括生成）。"""

    def __init__(self, model, low_vram: bool = False, checkpoint: Path | str | None = None,
                 target_dtype=None):
        """checkpoint を渡すと、読み込み済みの BF16 ではなく FP32 の重みから FP16 で計算する（FP16 の plan 用）。"""
        import torch

        if getattr(model, "delta_cond_module", None) is not None:
            raise RuntimeError("MeanFlow v5 モデルは adaLN 事前計算に対応しません")
        self.device = next(model.parameters()).device
        self.dtype = target_dtype if target_dtype is not None else next(model.cond_module.parameters()).dtype
        self.time_dim = int(model.cfg.timestep_embed_dim)
        self.low_vram = bool(low_vram)
        with torch.inference_mode(False):
            cond = copy.deepcopy(model.cond_module).eval()
            weights = stack_v5_adaln_weights(model)
            if checkpoint is not None:
                cond, weights = _exact_adaln_weights(cond, weights, checkpoint)
            if target_dtype is not None:
                cond = cond.to(dtype=target_dtype)
                weights = tuple(w.to(dtype=target_dtype) for w in weights)
            for p in cond.parameters():
                p.requires_grad_(False)
            if self.low_vram:
                cond = cond.to("cpu")
                weights = tuple(
                    w.to("cpu").pin_memory() if self.device.type == "cuda" else w.to("cpu")
                    for w in weights
                )
            else:
                cond = cond.to(self.device)
        self._cond, self._weights = cond, weights
        self.bytes = sum(w.numel() * w.element_size() for w in weights)
        self.state = None
        self.check = os.environ.get(CHECK_ENV) == "1"
        self._tables: OrderedDict = OrderedDict()  # ステップの刻み方 → 表（16 ステップで約 3MB）

    def _on_device(self):
        import torch

        if not self.low_vram:
            return self._cond, self._weights
        with torch.inference_mode(False):
            return (copy.deepcopy(self._cond).to(self.device),
                    [w.to(self.device, non_blocking=True) for w in self._weights])

    def table(self, t_values, loaded=None):
        cond, weights = loaded or self._on_device()
        return compute_v5_adaln_table(cond, *weights, self.time_dim, t_values)

    def _cached_table(self, key, steps):
        """表は刻み方だけで決まり、行ごとに同じ。覚えておけば、重みを GPU に置かなくても遅くならない。"""
        table = self._tables.get(key)
        if table is None:
            table = self._tables[key] = self.table(steps)
            if len(self._tables) > 4:
                self._tables.popitem(last=False)
        else:
            self._tables.move_to_end(key)
        return table

    def begin(
        self,
        num_steps: int,
        mode: str = "linear",
        sway_coeff: float = -1.0,
        independent: bool = True,
        skip_steps: int = 0,
    ):
        steps = v5_t_schedule(int(num_steps), mode, sway_coeff, self.device)[int(skip_steps) : -1].to(
            self.dtype
        )
        table = self._cached_table((int(num_steps), mode, float(sway_coeff), int(skip_steps)), steps)
        self.state = {
            "table": table,
            "steps": steps if self.check else None,
            "by_batch": {},
            "n": 0,
            "independent": bool(independent),
            "count": int(table.shape[0]),
        }

    def begin_times(self, t_values, *, independent: bool = True, key=None):
        """key: 同じ刻みなら同じになる値。渡すと表を覚えておく。"""
        steps = t_values.to(device=self.device, dtype=self.dtype)
        table = self.table(steps) if key is None else self._cached_table(key, steps)
        self.state = {
            "table": table,
            "steps": steps if self.check else None,
            "by_batch": {},
            "n": 0,
            "independent": bool(independent),
            "count": int(table.shape[0]),
        }

    def end(self):
        self.state = None

    def close(self):
        self.state = None
        self._cond = None
        self._weights = None
        self._tables.clear()

    def mod_for(self, t):
        state, batch = self.state, int(t.shape[0])
        if state is not None and state["independent"] and state["n"] < state["count"]:
            idx = state["n"]
            state["n"] += 1
            if self.check and not bool((t.to(state["steps"].dtype) == state["steps"][idx]).all()):
                raise RuntimeError(f"v5 adaLN の表と t が合いません (step {idx}: t={t.tolist()})")
            table = state["table"]
            return table[idx : idx + 1].expand(batch, *table.shape[1:]).contiguous()
        # 表を使えない合成（independent 以外の CFG など）は毎ステップ計算する。重みは合成のあいだ載せておく
        loaded = None
        if state is not None:
            loaded = state.get("loaded")
            if loaded is None:
                loaded = state["loaded"] = self._on_device()
        return self.table(t.to(self.dtype), loaded)


_V5_PRECOMPUTES: dict[int, V5AdalnPrecompute] = {}


def uninstall_v5_sample_hook(model) -> None:
    """Remove the model's adaLN precompute entry so closing a backend releases GPU weights."""
    if model is not None:
        _V5_PRECOMPUTES.pop(id(model), None)


def _install_scale_kv_hook() -> None:
    if str(V5_RUNTIME_DIR) not in sys.path:
        sys.path.insert(0, str(V5_RUNTIME_DIR))
    from irodori_tts_v5 import rf as v5_rf

    if getattr(v5_rf.scale_speaker_kv, "_v5_trt_hooked", False):
        return
    orig_scale = v5_rf.scale_speaker_kv

    def tracked_scale(context_kv, scale, max_layers=None):
        orig_scale(context_kv, scale, max_layers)
        key = id(context_kv)
        _KV_MUTATION_EPOCH[key] = _KV_MUTATION_EPOCH.get(key, 0) + 1
        if len(_KV_MUTATION_EPOCH) > 64:
            _KV_MUTATION_EPOCH.clear()

    tracked_scale._v5_trt_hooked = True  # type: ignore[attr-defined]
    v5_rf.scale_speaker_kv = tracked_scale


def install_v5_sample_hook(model, precompute: V5AdalnPrecompute) -> None:
    """irodori_tts_v5.rf / pdd / generation のサンプラーをフックし、合成ごとに adaLN 表を作る。"""
    if str(V5_RUNTIME_DIR) not in sys.path:
        sys.path.insert(0, str(V5_RUNTIME_DIR))
    from irodori_tts_v5 import generation as v5_gen
    from irodori_tts_v5 import pdd as v5_pdd
    from irodori_tts_v5 import rf as v5_rf

    _install_scale_kv_hook()
    _V5_PRECOMPUTES[id(model)] = precompute
    if not getattr(v5_pdd.sample_pdd, "_v5_adaln_hooked", False):
        orig_pdd = v5_pdd.sample_pdd

        def hooked_pdd(m, *args, **kwargs):
            pre = _V5_PRECOMPUTES.get(id(m))
            if pre is None:
                return orig_pdd(m, *args, **kwargs)
            pdd_steps = int(kwargs.get("steps") or getattr(m, "pdd_steps", 0) or 0)
            if pdd_steps <= 0:
                return orig_pdd(m, *args, **kwargs)
            t_all = v5_pdd.pdd_schedule(pdd_steps, device=pre.device)[:-1].to(m.dtype)
            pre.begin_times(t_all, independent=True, key=("pdd", pdd_steps))
            try:
                return orig_pdd(m, *args, **kwargs)
            finally:
                pre.end()

        hooked_pdd._v5_adaln_hooked = True  # type: ignore[attr-defined]
        hooked_pdd._original = orig_pdd  # type: ignore[attr-defined]
        v5_pdd.sample_pdd = hooked_pdd
        v5_gen.sample_pdd = hooked_pdd

    if getattr(v5_rf.sample_euler_rf_cfg, "_v5_adaln_hooked", False):
        return
    original = v5_rf.sample_euler_rf_cfg

    def hooked(m, *args, **kwargs):
        pre = _V5_PRECOMPUTES.get(id(m))
        if pre is None:
            return original(m, *args, **kwargs)
        num_steps = kwargs.get("num_steps", 40)
        mode = kwargs.get("t_schedule_mode", "linear")
        sway = kwargs.get("sway_coeff", -1.0)
        cfg_mode = str(kwargs.get("cfg_guidance_mode", "independent")).strip().lower()
        raw_solver = kwargs.get("rf_solver")
        solver = (
            os.environ.get("IRODORI_RF_SOLVER", "euler") if raw_solver is None else str(raw_solver)
        ).strip().lower()
        skip_steps = v5_cfg_zero_skip_steps(
            num_steps,
            mode=mode,
            sway_coeff=sway,
            use_cfg_zero_star=bool(kwargs.get("use_cfg_zero_star", True)),
            cfg_zero_init_steps=int(kwargs.get("cfg_zero_init_steps", 1)),
        )
        pre.begin(
            num_steps,
            mode=mode,
            sway_coeff=sway,
            independent=(cfg_mode == "independent" and solver in ("euler", "ab2")),
            skip_steps=skip_steps,
        )
        try:
            return original(m, *args, **kwargs)
        finally:
            pre.end()

    hooked._v5_adaln_hooked = True  # type: ignore[attr-defined]
    hooked._original = original  # type: ignore[attr-defined]
    v5_rf.sample_euler_rf_cfg = hooked
    v5_gen.sample_euler_rf_cfg = hooked


def _compute_rope(target_start, seq_len: int, head_dim: int):
    import torch

    device = target_start.device
    positions = target_start[:, None] + torch.arange(seq_len, device=device)[None]
    inv = 10000.0 ** (-torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    angle = positions.float()[:, :, None] * inv
    return angle.cos().contiguous(), angle.sin().contiguous()


def _pack_context(conditions, context_kv, *, unique_kv: bool = False):
    import torch

    ctx_mask = torch.cat(
        (
            conditions.text_mask,
            conditions.speaker_mask,
            conditions.voice_mask,
            conditions.style_mask,
            conditions.prefix_mask,
        ),
        dim=1,
    )
    if unique_kv:
        ctx_k = torch.stack([torch.cat(tuple(t[:1] for t in layer[0::2]), dim=1) for layer in context_kv], dim=0)
        ctx_v = torch.stack([torch.cat(tuple(t[:1] for t in layer[1::2]), dim=1) for layer in context_kv], dim=0)
    else:
        ctx_k = torch.stack([torch.cat(layer[0::2], dim=1) for layer in context_kv], dim=0)
        ctx_v = torch.stack([torch.cat(layer[1::2], dim=1) for layer in context_kv], dim=0)
    valid = ctx_mask.any(dim=0)
    idx = valid.nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        ctx_mask = ctx_mask[:, :1]
        ctx_k = ctx_k[:, :, :1]
        ctx_v = ctx_v[:, :, :1]
    elif idx.numel() < ctx_mask.shape[1]:
        ctx_mask = ctx_mask.index_select(1, idx)
        ctx_k = ctx_k.index_select(2, idx)
        ctx_v = ctx_v.index_select(2, idx)
    return ctx_mask.contiguous(), ctx_k.contiguous(), ctx_v.contiguous()


class V5TrtAdapter:
    """TextToLatentRFDiT.velocity の差し替えアダプタ。文脈 K/V と RoPE を合成内で再利用する。"""

    def __init__(self, model, engine: V5Engine, adaln: V5AdalnPrecompute | None = None):
        self.model = model
        self.engine = engine
        self.adaln = adaln
        self.head_dim = int(model.blocks[0].attention.head_dim)
        self.prepared: OrderedDict = OrderedDict()
        self.calls = 0
        _install_scale_kv_hook()

    def drop_buffers(self) -> None:
        self.prepared.clear()
        self.engine.drop_buffers()

    def __call__(self, x_t, t, conditions, latent_mask, delta_t=None, context_kv=None):
        if context_kv is None:
            context_kv = self.model.project_context(conditions)
        # speaker_kv_scale の in-place 変更をフック経由のエポック値（ホスト同期なし）で検知する
        kv_epoch = _KV_MUTATION_EPOCH.get(id(context_kv), 0)
        seq_len = int(x_t.shape[1])
        key = (id(context_kv), seq_len, kv_epoch)
        cached = self.prepared.get(key)
        if cached is None:
            ctx_mask, ctx_k, ctx_v = _pack_context(conditions, context_kv)
            if self.engine.fp16:
                ctx_k, ctx_v = (x.to(self.engine.input_dtypes["ctx_k"]) for x in (ctx_k, ctx_v))
            rope_cos, rope_sin = _compute_rope(conditions.target_start, seq_len, self.head_dim)
            cached = (context_kv, ctx_mask, rope_cos, rope_sin, ctx_k, ctx_v)
            self.prepared[key] = cached
            if len(self.prepared) > 4:
                self.prepared.popitem(last=False)
        else:
            self.prepared.move_to_end(key)

        _, ctx_mask, rope_cos, rope_sin, ctx_k, ctx_v = cached
        self.calls += 1
        t_in = self.adaln.mod_for(t) if self.adaln is not None else t.contiguous()
        xs = [
            x_t.contiguous(),
            t_in.contiguous(),
            latent_mask.bool().contiguous(),
            ctx_mask,
            rope_cos,
            rope_sin,
            ctx_k,
            ctx_v,
        ]
        if self.engine.has_delta_t:
            if delta_t is None:
                raise ValueError("MeanFlow v5 TensorRT plan requires delta_t")
            xs.append(delta_t.contiguous())
        if self.engine.fp16:  # 返りは FP32 にして、サンプラーの足し算を丸めない
            xs = [x.to(self.engine.input_dtypes[name]) for name, x in zip(self.engine.input_names, xs)]
            return self._run(tuple(xs), seq_len).float()
        return self._run(tuple(xs), seq_len)

    def _run(self, xs: tuple, seq_len: int):
        import torch

        batch = int(xs[0].shape[0])
        limit = self.engine.max_batch
        # 30 秒超（750 フレーム超）の長尺生成時はバッチを 3 以下に分割して scratch VRAM を抑える
        if seq_len > 750 and limit > 3:
            limit = 3
        if batch <= limit:
            return self.engine(xs)
        parts = []
        for start in range(0, batch, limit):
            end = start + limit
            piece = []
            for name, tensor in zip(self.engine.input_names, xs):
                if name in ("ctx_k", "ctx_v"):
                    piece.append(tensor[:, start:end].contiguous())
                else:
                    piece.append(tensor[start:end].contiguous())
            parts.append(self.engine(tuple(piece)).clone())
        return torch.cat(parts, dim=0)


# ------------------------------------------------------------------ verification CLI
def verify(work: Path, label: str) -> None:
    import torch

    inputs = sorted(work.glob("inputs_b*.pt"), key=lambda p: int(p.stem.split("_b")[-1]))
    xs = torch.load(inputs[-1], weights_only=True, map_location="cuda")
    expected = torch.load(work / "export_expected.pt", weights_only=True, map_location="cuda").float()
    engine = V5Engine(work / f"{label}.plan")
    actual = engine(xs).float()
    torch.cuda.synchronize()
    if (
        actual.shape != expected.shape
        or not torch.isfinite(actual).all()
        or not torch.isfinite(expected).all()
    ):
        raise RuntimeError("v5 TensorRT output shape or finiteness check failed")
    diff = actual - expected
    relative = (diff.square().mean().sqrt() / expected.square().mean().sqrt().clamp_min(1e-6)).item()
    max_abs = diff.abs().max().item()
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0).item()
    threshold = MAX_RELATIVE_RMSE_INT4 if "int4" in label else MAX_RELATIVE_RMSE
    result = {"relative_rmse": relative, "max_abs": max_abs, "cosine": cosine, "label": label}
    print("V5 TRT VERIFY:", json.dumps(result), flush=True)
    (work / "verify.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if relative > threshold:
        raise RuntimeError(f"v5 TensorRT output differs from PyTorch (relative RMSE {relative:.4f} > {threshold})")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--verify":
        raise SystemExit("usage: trt_v5.py --verify WORK_DIR LABEL")
    verify(Path(sys.argv[2]), sys.argv[3])
