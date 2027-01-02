"""The inference runtime: a loaded model, tokenizer and codec that turn requests into audio.

    runtime = InferenceRuntime.from_key(RuntimeKey(checkpoint=path, model_device="cuda"))
    result = runtime.synthesize(SamplingRequest(text="..."))
    save_wav("out.wav", result.audio, result.sample_rate)

A call goes through four steps (:meth:`InferenceRuntime.synthesize_batch`):

1. plan: check each request and resolve its defaults (``request.RequestPlan``);
2. prepare: tokenize, load the speaker reference and the continuation audio, and fix the
   target length, from the request or from the Duration Predictor;
3. generate: one sampler run for all rows of the batch (``generation.generate_latents``);
4. finish: decode each candidate, trim its tail and watermark it.

Lengths are counted in three units: seconds of audio, codec latent frames
(``codec.FRAMES_PER_SECOND`` per second) and audio samples (``hop_length`` per frame).
"""

from __future__ import annotations

import hashlib
import math
import secrets
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from .audio_io import (
    find_flattening_point,
    leading_silence_seconds,
    save_wav,
    trailing_silence_seconds,
)
from .checkpoint import (
    InferenceDefaults,
    build_model,
    download_hf_checkpoint,
    load_checkpoint,
    load_tokenizer,
    meanflow_supports_voice_caption,
)
from .codec import FRAMES_PER_SECOND, DACVAECodec
from .config import ModelConfig
from .dataset import pad_latents
from .devices import (
    default_runtime_device,
    AsyncTimer,
    elapsed_seconds,
    list_available_runtime_devices,
    list_available_runtime_precisions,
    move_module,
    release_device_memory,
    resolve_runtime_device,
    resolve_runtime_dtype,
    start_timer,
)
from .generation import generate_latents
from .guidance import DEFAULT_TAG_SCALE
from .lora import is_lora_adapter_dir, load_lora_adapter
from .model import TextToLatentRFDiT
from .reference import (
    ReferenceWavCache,
    load_continuation_latent,
    load_reference_latents,
    max_reference_frames,
    reference_paths,
)
from .request import (
    RequestPlan,
    SamplingRequest,
    SamplingResult,
    batch_compatibility_key,
    check_batch_compatible,
    check_condition_inputs,
    conditioning_text,
    resolve_decode_options,
    resolve_duration_bounds,
    resolve_guidance,
    resolve_noise_options,
    resolve_num_steps,
    resolve_speaker_kv_options,
    resolve_text,
    resolve_token_limits,
    shared_tag_scale,
)
from .speaker_inversion import (
    load_speaker_inversion_payload,
    normalize_speaker_embedding_tensor,
    speaker_inversion_batch_tensors,
)
from .token_split import SPLIT_TOKENIZER_REPO
from .tokenizer import (
    PretrainedTextTokenizer,
    TextTooLong,
    encode_strict,
    encode_text_conditions,
)
from .watermark import SilentCipherWatermarker

__all__ = [
    "InferenceRuntime",
    "RuntimeKey",
    "SamplingRequest",
    "SamplingResult",
    "batch_compatibility_key",
    "clear_cached_runtime",
    "default_runtime_device",
    "download_hf_checkpoint",
    "get_cached_runtime",
    "list_available_runtime_devices",
    "list_available_runtime_precisions",
    "save_wav",
]

LogFn = Callable[[str], None]


@dataclass(frozen=True)
class RuntimeKey:
    """Everything that decides what a runtime loads; equal keys can share one runtime.

    ``checkpoint`` is a local ``.safetensors`` or ``.pt`` path (see
    :func:`download_hf_checkpoint` for a Hugging Face source). Devices are names such as
    ``cuda``, ``cuda:1``, ``mps``, ``xpu`` or ``cpu``; precisions are ``fp32`` or ``bf16``.
    """

    checkpoint: str
    model_device: str
    codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim"
    model_precision: str = "fp32"
    codec_device: str = "cpu"
    codec_precision: str = "fp32"
    codec_deterministic_encode: bool = True
    codec_deterministic_decode: bool = True
    # Encode reading text without rare long tokens (see token_split.py). The rule was tuned
    # on v4.1 Small and is not evaluated on v5 yet.
    split_rare_tokens: bool = False


def _right_pad_cat(tensors: list[torch.Tensor | None]) -> torch.Tensor | None:
    """Right-pad along dim 1 with zeros (False for masks) and concatenate along dim 0."""
    if tensors[0] is None:
        return None
    if tensors[0].ndim < 2:
        return torch.cat(tensors, dim=0)
    width = max(t.shape[1] for t in tensors)
    return torch.cat(
        [
            torch.cat([t, t.new_zeros((t.shape[0], width - t.shape[1], *t.shape[2:]))], dim=1)
            for t in tensors
        ]
    )


def _record_stage(
    plans: Sequence[RequestPlan], name: str, seconds: float, log_fn: LogFn, *, detail: str = ""
) -> None:
    """Add a finished stage to the timings of every plan it served, and log it once."""
    for plan in plans:
        plan.stage_timings.append((name, seconds))
    log_fn(f"[runtime] {name}{detail}: {seconds * 1000.0:.1f} ms")


class InferenceRuntime:
    """A model, its tokenizer and a codec on their devices, ready to synthesize.

    Build one with :meth:`from_key` (or share one through :func:`get_cached_runtime`) and
    call :meth:`synthesize` or :meth:`synthesize_batch`. Calls are serialized by a lock, so
    a runtime can be used from several threads.
    """

    def __init__(
        self,
        *,
        key: RuntimeKey,
        model_cfg: ModelConfig,
        train_cfg: dict | None,
        model: TextToLatentRFDiT,
        tokenizer: PretrainedTextTokenizer,
        codec: DACVAECodec,
    ) -> None:
        """``train_cfg`` is the ``train_config`` of ``checkpoint.load_checkpoint``; the
        limits of requests default to its values (``checkpoint.InferenceDefaults``)."""
        self.key = key
        self.model_device = resolve_runtime_device(key.model_device)
        self.codec_device = resolve_runtime_device(key.codec_device)
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.model = model
        # Captions always use the tokenizer as trained; reading text can avoid rare tokens.
        self.caption_tokenizer = tokenizer
        self.tokenizer = tokenizer
        if key.split_rare_tokens:
            if model_cfg.text_tokenizer_repo != SPLIT_TOKENIZER_REPO:
                raise ValueError(
                    "split_rare_tokens is only available for checkpoints that use the "
                    f"{SPLIT_TOKENIZER_REPO} tokenizer (its thresholds are on that tokenizer's "
                    f"score scale); this checkpoint uses {model_cfg.text_tokenizer_repo}."
                )
            self.tokenizer = tokenizer.with_rare_token_split()
        self.codec = codec
        self.defaults = InferenceDefaults.from_train_config(train_cfg)
        self.model_generation = "v5"
        self.supports_prefix = True
        self.watermarker: SilentCipherWatermarker | None = None
        self._watermarker_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._model_dtype = next(self.model.parameters()).dtype
        # Adapter directory -> name of the adapter once it is loaded into the model.
        self._lora_adapter_names: dict[str, str] = {}
        self._reference_wavs = ReferenceWavCache()

    # ------------------------------------------------------------------------ loading

    @classmethod
    def from_key(cls, key: RuntimeKey) -> InferenceRuntime:
        """Load the checkpoint, its tokenizer and the codec that ``key`` names."""
        model_device = resolve_runtime_device(key.model_device)
        codec_device = resolve_runtime_device(key.codec_device)
        model_dtype = resolve_runtime_dtype(precision=key.model_precision, device=model_device)
        codec_dtype = resolve_runtime_dtype(precision=key.codec_precision, device=codec_device)

        checkpoint = load_checkpoint(key.checkpoint)
        model = move_module(build_model(checkpoint), device=model_device, dtype=model_dtype)
        model.eval()
        model_cfg = model.cfg
        tokenizer = load_tokenizer(key.checkpoint, model_cfg)
        codec = DACVAECodec.load(
            repo_id=key.codec_repo,
            device=str(codec_device),
            dtype=codec_dtype,
            deterministic_encode=bool(key.codec_deterministic_encode),
            deterministic_decode=bool(key.codec_deterministic_decode),
        )
        if model_cfg.latent_dim != codec.latent_dim:
            raise ValueError(
                f"Latent dimension mismatch: checkpoint latent_dim={model_cfg.latent_dim} but codec latent_dim={codec.latent_dim}. "
                "Use a compatible codec/checkpoint pair."
            )
        return cls(
            key=key,
            model_cfg=model_cfg,
            train_cfg=checkpoint.train_config,
            model=model,
            tokenizer=tokenizer,
            codec=codec,
        )

    def unload(self) -> None:
        """Drop the model, tokenizer and codec and release their device memory. The runtime
        cannot be used afterwards."""
        del self.model
        del self.tokenizer
        del self.caption_tokenizer
        del self.codec
        release_device_memory(self.model_device, self.codec_device)

    # ------------------------------------------------------------------ small helpers

    @property
    def is_meanflow(self) -> bool:
        """Whether the model is a MeanFlow model (few steps, no guidance at inference)."""
        return self.model_cfg.flow_parameterization == "meanflow"

    @property
    def _hop_length(self) -> int:
        """Audio samples per latent frame."""
        return int(self.codec.model.hop_length)

    def _frames_to_seconds(self, frames: int) -> float:
        return frames * self._hop_length / float(self.codec.sample_rate)

    # ---------------------------------------------------------------------------- LoRA

    @staticmethod
    def _resolve_lora_adapter_path(adapter_dir: str | None) -> str | None:
        """The checked, absolute path of the adapter directory a request names
        (``SamplingRequest.lora_adapter_dir``); None stays None, the base model."""
        if adapter_dir is None:
            return None
        path = Path(adapter_dir).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"LoRA adapter directory not found: {path}")
        if not is_lora_adapter_dir(path):
            raise ValueError(
                f"LoRA adapter directory must contain adapter_config.json and adapter weights: {path}"
            )
        return str(path.resolve())

    def _select_lora_adapter(
        self,
        req: SamplingRequest,
        *,
        messages: list[str],
        stage_timings: list[tuple[str, float]],
        log_fn: LogFn,
    ) -> AbstractContextManager:
        """Make the model run with the adapter that ``req`` names, or without one.

        Adapters stay loaded once used, and a later request switches between them. The
        result is a context manager to hold while sampling: it suspends the loaded adapters
        for a request that wants the base model.
        """
        timed = req.lora_adapter is not None and str(req.lora_adapter).strip() != ""
        start = start_timer(self.model_device) if timed else None
        try:
            resolved_path = self._resolve_lora_adapter_path(req.lora_adapter_dir)
            if resolved_path is None:
                return self._without_lora_adapter(messages=messages, log_fn=log_fn)
            self._activate_lora_adapter(resolved_path, messages=messages, log_fn=log_fn)
            return nullcontext()
        finally:
            if start is not None:
                seconds = elapsed_seconds(start, self.model_device)
                stage_timings.append(("prepare_lora", seconds))
                log_fn(f"[runtime] prepare_lora: {seconds * 1000.0:.1f} ms")

    def _without_lora_adapter(
        self, *, messages: list[str], log_fn: LogFn
    ) -> AbstractContextManager:
        # Only a model that an adapter was loaded into has something to switch off.
        disable_adapter = getattr(self.model, "disable_adapter", None)
        if not callable(disable_adapter):
            return nullcontext()
        msg = "info: dynamic LoRA disabled for this request; using base model."
        messages.append(msg)
        log_fn(msg)
        return disable_adapter()

    def _activate_lora_adapter(
        self, resolved_path: str, *, messages: list[str], log_fn: LogFn
    ) -> None:
        adapter_name = self._lora_adapter_names.get(resolved_path)
        if adapter_name is None:
            digest = hashlib.sha1(resolved_path.encode("utf-8")).hexdigest()[:16]
            adapter_name = f"runtime_{digest}"
            msg = f"info: loading LoRA adapter: {resolved_path}"
        else:
            msg = f"info: using cached LoRA adapter: {resolved_path}"
        messages.append(msg)
        log_fn(msg)
        self.model = load_lora_adapter(
            self.model,
            resolved_path,
            is_trainable=False,
            adapter_name=adapter_name,
            torch_device=str(self.model_device),
        )
        self._lora_adapter_names[resolved_path] = adapter_name
        # Bring the weights of a newly loaded adapter to the model's device and dtype.
        self.model = move_module(self.model, device=self.model_device, dtype=self._model_dtype)
        self.model.eval()

    # ----------------------------------------------------------------------- synthesis

    def synthesize(
        self,
        req: SamplingRequest,
        *,
        log_fn: LogFn | None = None,
        step_callback: Callable[[int, int], None] | None = None,
    ) -> SamplingResult:
        """Synthesize one request; see :meth:`synthesize_batch`."""
        return self.synthesize_batch([req], log_fn=log_fn, step_callback=step_callback)[0]

    def synthesize_batch(
        self,
        requests: Sequence[SamplingRequest],
        *,
        log_fn: LogFn | None = None,
        step_callback: Callable[[int, int], None] | None = None,
    ) -> list[SamplingResult]:
        """Synthesize several requests in one sampler run; one result per request, in order.

        The requests must agree on everything the sampler shares between rows (equal
        :func:`batch_compatibility_key`); text, captions, reference, length, seed and
        candidate count may differ. Each candidate of each request is one row of the batch.

        ``log_fn`` receives progress lines, ``step_callback(done, total)`` is called before
        the first sampling step and after each step.
        """

        def log(msg: str) -> None:
            if log_fn is not None:
                log_fn(msg)

        if not requests:
            raise ValueError("synthesize_batch requires at least one request.")
        tag_scale = shared_tag_scale(requests)
        check_batch_compatible(requests, tag_scale=tag_scale)

        plans = [self._plan_request(req, log_fn=log) for req in requests]
        started = time.perf_counter()
        lora_messages: list[str] = []
        lora_timings: list[tuple[str, float]] = []
        with (
            self._infer_lock,
            self._select_lora_adapter(
                requests[0],
                messages=lora_messages,
                stage_timings=lora_timings,
                log_fn=log,
            ),
            torch.inference_mode(),
        ):
            for plan in plans:
                plan.messages.extend(lora_messages)
                plan.stage_timings.extend(lora_timings)
            for plan in plans:
                self._prepare_request(plan, include_untagged_text=tag_scale is not None, log_fn=log)
            latents = self._generate(
                plans, tag_scale=tag_scale, step_callback=step_callback, log_fn=log
            )
            results = [
                self._finish_request(
                    plan, rows, started=started, tag_scale=tag_scale, log_fn=log
                )
                for plan, rows in zip(
                    plans, latents.split([plan.num_candidates for plan in plans]), strict=True
                )
            ]

        log("[runtime] done synthesize")
        return results

    # ---------------------------------------------------------------------- 1. planning

    def _plan_request(self, req: SamplingRequest, *, log_fn: LogFn) -> RequestPlan:
        """Check ``req`` against this model and resolve everything it leaves open."""
        check_condition_inputs(req)
        if (req.voice_caption or "").strip() and not meanflow_supports_voice_caption(
            self.model_cfg, self.train_cfg
        ):
            raise ValueError(
                "This MeanFlow model was distilled without voice captions; "
                "use a speaker reference or no speaker condition"
            )
        uses_speaker = req.uses_speaker
        num_steps = resolve_num_steps(req, is_meanflow=self.is_meanflow)
        log_fn(self._start_line(req, num_steps))

        manual_seconds, duration_scale, min_seconds, max_seconds = resolve_duration_bounds(
            req, clip_seconds=self._frames_to_seconds(self.defaults.max_clip_frames)
        )
        num_candidates, decode_mode = resolve_decode_options(req)
        normalized_text = resolve_text(req)
        max_text_len, max_voice_len, max_style_len = resolve_token_limits(
            req,
            default_text=self.defaults.max_text_len,
            default_voice=self.defaults.max_voice_len,
            default_style=self.defaults.max_style_len,
        )
        noise_options = resolve_noise_options(req)
        speaker_kv_options, messages = resolve_speaker_kv_options(req, uses_speaker=uses_speaker)
        guidance, guidance_mode, guidance_messages = resolve_guidance(
            req, is_meanflow=self.is_meanflow, uses_speaker=uses_speaker, num_steps=num_steps
        )
        messages.extend(guidance_messages)
        for msg in guidance_messages:
            log_fn(msg)

        if req.seed is None:
            used_seed = int(secrets.randbits(63))
            msg = f"info: seed not specified; using random seed {used_seed}."
            messages.append(msg)
            log_fn(msg)
        else:
            used_seed = int(req.seed)
            log_fn(f"[runtime] using seed: {used_seed}")
        return RequestPlan(
            req=req,
            messages=messages,
            stage_timings=[],
            uses_speaker=uses_speaker,
            num_steps=num_steps,
            manual_seconds=manual_seconds,
            duration_scale=duration_scale,
            min_seconds=min_seconds,
            max_seconds=max_seconds,
            num_candidates=num_candidates,
            decode_mode=decode_mode,
            normalized_text=normalized_text,
            max_text_len=max_text_len,
            max_voice_len=max_voice_len,
            max_style_len=max_style_len,
            guidance=guidance,
            rf_options={
                "cfg_guidance_mode": guidance_mode,
                **noise_options,
                **speaker_kv_options,
                "t_schedule_mode": str(req.t_schedule_mode),
                "sway_coeff": float(req.sway_coeff),
                "use_cfg_zero_star": bool(req.use_cfg_zero_star),
                "cfg_zero_init_steps": int(req.cfg_zero_init_steps),
                "rf_solver": req.rf_solver,
            },
            used_seed=used_seed,
        )

    def _ensure_watermarker(self) -> SilentCipherWatermarker:
        with self._watermarker_lock:
            if self.watermarker is None or not self.watermarker.ready:
                self.watermarker = SilentCipherWatermarker(device=str(self.codec_device))
            return self.watermarker

    def _start_line(self, req: SamplingRequest, num_steps: int) -> str:
        return (
            "[runtime] start synthesize "
            "model_device={} model_precision={} codec_device={} codec_precision={} "
            "silentcipher_watermark={} mode={} seconds={} steps={} seed={} candidates={} decode_mode={}"
        ).format(
            self.key.model_device,
            self.key.model_precision,
            self.key.codec_device,
            self.key.codec_precision,
            bool(req.watermark),
            req.cfg_guidance_mode,
            req.seconds,
            num_steps,
            "random" if req.seed is None else int(req.seed),
            req.num_candidates,
            req.decode_mode,
        )

    # --------------------------------------------------------------------- 2. preparing

    def _prepare_request(
        self, plan: RequestPlan, *, include_untagged_text: bool, log_fn: LogFn
    ) -> None:
        """Load what the request refers to and fill in the plan's condition batch,
        continuation history and target length.

        ``include_untagged_text`` also encodes the transcript without its annotation tags,
        for the tag-drop branch of the batch's guidance.
        """
        new_text_ids, new_text_mask = self._tokenize_new_text(plan, log_fn=log_fn)
        speaker = self._load_speaker(plan, log_fn=log_fn)
        plan.history_latent, elapsed_frames = self._load_history(plan)
        plan.condition_batch = self._build_condition_batch(
            plan,
            speaker,
            elapsed_frames=elapsed_frames,
            include_untagged_text=include_untagged_text,
        )
        plan.target_frames, plan.target_samples = self._resolve_target_length(
            plan, new_text_ids, new_text_mask, log_fn=log_fn
        )

    def _tokenize_new_text(
        self, plan: RequestPlan, *, log_fn: LogFn
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Token ids and mask, (candidates, tokens), of the new text alone. The Duration
        Predictor reads them: the model is conditioned on ``original_text + text``, but
        only the new part is generated."""
        start = time.perf_counter()
        text_ids, text_mask = encode_strict(
            self.tokenizer,
            [plan.normalized_text.strip()] * plan.num_candidates,
            plan.max_text_len,
            "text",
        )
        _record_stage([plan], "tokenize_text", time.perf_counter() - start, log_fn)
        return text_ids.to(self.model_device), text_mask.to(self.model_device)

    def _load_speaker(self, plan: RequestPlan, *, log_fn: LogFn) -> dict[str, torch.Tensor | None]:
        """The speaker condition of every candidate: a Speaker Inversion embedding
        (``speaker_state`` / ``speaker_mask``) or a reference latent (``ref_latent`` /
        ``ref_mask``, fully masked without a speaker)."""
        start = AsyncTimer(self.model_device, self.codec_device)
        first_new_message = len(plan.messages)
        speaker_state, speaker_mask = self._load_speaker_embedding_condition(
            req=plan.req, batch_size=plan.num_candidates, messages=plan.messages
        )
        ref_latent, ref_mask = None, None
        if speaker_state is None:
            ref_latent, ref_mask = self._load_reference_latent(
                req=plan.req,
                batch_size=plan.num_candidates,
                messages=plan.messages,
                uses_speaker=plan.uses_speaker,
            )
        seconds = start.elapsed()
        plan.stage_timings.append(("prepare_reference", seconds))
        for msg in plan.messages[first_new_message:]:
            log_fn(msg)
        log_fn(f"[runtime] prepare_reference: {seconds * 1000.0:.1f} ms")
        return {
            "speaker_state": speaker_state,
            "speaker_mask": speaker_mask,
            "ref_latent": ref_latent,
            "ref_mask": ref_mask,
        }

    def _load_speaker_embedding_condition(
        self, *, req: SamplingRequest, batch_size: int, messages: list[str]
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The request's Speaker Inversion embedding as ``(states (batch_size, tokens,
        speaker_dim), mask (batch_size, tokens))``, or ``(None, None)`` if it has none."""
        if req.ref_embed is None:
            return None, None
        if req.ref_wav is not None or req.ref_wavs or req.ref_latent is not None or req.ref_latents:
            raise ValueError(
                "ref_embed/--ref-embed cannot be combined with reference inputs. "
                "Use exactly one speaker conditioning source."
            )
        if isinstance(req.ref_embed, torch.Tensor):
            speaker_embedding = normalize_speaker_embedding_tensor(
                req.ref_embed, speaker_dim=self.model_cfg.speaker_dim
            )
        else:
            speaker_embedding = load_speaker_inversion_payload(req.ref_embed)["speaker_embedding"]
        state, mask = speaker_inversion_batch_tensors(
            speaker_embedding,
            batch_size=batch_size,
            device=self.model_device,
            dtype=self._model_dtype,
        )
        messages.append(
            "info: using speaker inversion embedding "
            f"tokens={state.shape[1]} uncond_mode={req.speaker_uncond_mode}."
        )
        return state, mask

    def _load_reference_latent(
        self, *, req: SamplingRequest, batch_size: int, messages: list[str], uses_speaker: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The request's reference audio as ``(latent (batch_size, frames, latent_dim),
        mask (batch_size, frames))`` on the model device, cut to the reference cap. Without
        a speaker it is one masked placeholder patch."""
        wav_paths, latent_paths = reference_paths(req)
        if not uses_speaker:
            frames = max(1, int(self.model_cfg.speaker_patch_size))
            return (
                torch.zeros(
                    (batch_size, frames, self.model_cfg.latent_dim),
                    device=self.model_device,
                    dtype=self._model_dtype,
                ),
                torch.zeros((batch_size, frames), dtype=torch.bool, device=self.model_device),
            )

        max_ref_seconds = (
            self.defaults.max_ref_seconds
            if req.max_ref_seconds is None
            else float(req.max_ref_seconds)
        )
        max_frames = max_reference_frames(max_ref_seconds, self.codec)
        if latent_paths:
            ref_latent, notes = load_reference_latents(
                latent_paths,
                latent_dim=self.model_cfg.latent_dim,
                max_frames=max_frames,
                dtype=self._model_dtype,
            )
        else:
            ref_latent, notes = self._reference_wavs.encode(
                self.codec,
                wav_paths,
                normalize_db=req.ref_normalize_db,
                ensure_max=req.ref_ensure_max,
                max_ref_seconds=max_ref_seconds,
                max_frames=max_frames,
            )
        messages.extend(notes)
        if max_frames is not None and ref_latent.shape[1] > max_frames:
            messages.append(
                f"warning: combined reference latent steps ({ref_latent.shape[1]}) exceed "
                f"max_ref_seconds bound ({max_frames} steps). "
                "Trimming the concatenated reference latent."
            )
            ref_latent = ref_latent[:, :max_frames]

        ref_latent = ref_latent.to(device=self.model_device, dtype=self._model_dtype)
        if batch_size > 1:
            ref_latent = ref_latent.repeat(batch_size, 1, 1)
        ref_mask = torch.ones(
            (batch_size, ref_latent.shape[1]), dtype=torch.bool, device=self.model_device
        )
        return ref_latent, ref_mask

    def _load_history(self, plan: RequestPlan) -> tuple[torch.Tensor, int]:
        """``(history, elapsed frames)`` of a continuation: the most recent
        ``max_prefix_frames`` frames of the preceding audio, (frames, latent_dim) on the
        CPU, and the length of all of it. Both are empty for a request that starts fresh.

        History and target share the clip length, so a continuation also lowers the plan's
        ``max_seconds`` to keep room for some history.
        """
        preceding = load_continuation_latent(
            plan.req, self.codec, latent_dim=self.model_cfg.latent_dim
        )
        history = preceding[-self.defaults.max_prefix_frames :]
        if len(history):
            room = self.defaults.max_clip_frames - self.defaults.min_frames
            plan.max_seconds = min(plan.max_seconds, self._frames_to_seconds(room))
        return history, len(preceding)

    def _build_condition_batch(
        self,
        plan: RequestPlan,
        speaker: dict[str, torch.Tensor | None],
        *,
        elapsed_frames: int,
        include_untagged_text: bool,
    ) -> dict[str, torch.Tensor]:
        """The condition batch of the request as ``model.encode_conditions`` reads it, one
        row per candidate, on the model device: the tokenized text and captions, the
        speaker condition, the continuation history and the frame at which the target
        starts."""
        req = plan.req
        rows = plan.num_candidates
        batch = encode_text_conditions(
            self.tokenizer,
            [conditioning_text(req, plan.normalized_text)] * rows,
            [req.voice_caption or ""] * rows,
            [req.style_caption or ""] * rows,
            max_text_len=plan.max_text_len,
            max_voice_len=plan.max_voice_len,
            max_style_len=plan.max_style_len,
            caption_tokenizer=self.caption_tokenizer,
            include_untagged_text=include_untagged_text and not self.is_meanflow,
        )
        if speaker["speaker_state"] is not None:
            # The embedding replaces the encoded reference, which stays a masked placeholder.
            batch.update(
                speaker_state_override=speaker["speaker_state"],
                speaker_mask_override=speaker["speaker_mask"],
                ref_latent=torch.zeros(rows, 1, self.model_cfg.latent_dim),
                ref_mask=torch.zeros(rows, 1, dtype=torch.bool),
            )
        else:
            batch.update(ref_latent=speaker["ref_latent"], ref_mask=speaker["ref_mask"])
        batch["prefix_latent"], batch["prefix_mask"] = pad_latents([plan.history_latent] * rows)
        batch["target_start"] = torch.full((rows,), elapsed_frames, dtype=torch.long)
        return {
            key: value.to(
                device=self.model_device,
                dtype=self._model_dtype if value.is_floating_point() else value.dtype,
            )
            for key, value in batch.items()
        }

    def _resolve_target_length(
        self,
        plan: RequestPlan,
        new_text_ids: torch.Tensor,
        new_text_mask: torch.Tensor,
        *,
        log_fn: LogFn,
    ) -> tuple[int, int]:
        """``(frames to generate, audio samples to keep)``: the request's ``seconds`` if it
        sets them, else the Duration Predictor's estimate, within the plan's bounds."""
        max_samples = (
            math.floor(plan.max_seconds * self.codec.sample_rate)
            if math.isfinite(plan.max_seconds)
            else None
        )
        if max_samples is not None and max_samples < 1:
            raise ValueError("max_seconds must allow at least one audio sample")
        if plan.manual_seconds is not None:
            return self._manual_target_length(plan, log_fn=log_fn)
        if self.model_cfg.use_duration_predictor:
            return self._predicted_target_length(
                plan, new_text_ids, new_text_mask, max_samples=max_samples, log_fn=log_fn
            )
        raise ValueError("This checkpoint has no Duration Predictor; set seconds (--seconds).")

    def _manual_target_length(self, plan: RequestPlan, *, log_fn: LogFn) -> tuple[int, int]:
        manual_seconds = plan.manual_seconds
        clamped_seconds = min(plan.max_seconds, max(plan.min_seconds, manual_seconds))
        if clamped_seconds != manual_seconds:
            msg = (
                f"warning: manual duration {manual_seconds:.3f}s was clamped to "
                f"{clamped_seconds:.3f}s."
            )
            plan.messages.append(msg)
            log_fn(msg)
        target_samples = max(1, int(clamped_seconds * self.codec.sample_rate))
        target_frames = math.ceil(target_samples / self._hop_length)
        msg = f"info: using manual duration {clamped_seconds:.3f}s."
        plan.messages.append(msg)
        log_fn(msg)
        return target_frames, target_samples

    def _predicted_target_length(
        self,
        plan: RequestPlan,
        new_text_ids: torch.Tensor,
        new_text_mask: torch.Tensor,
        *,
        max_samples: int | None,
        log_fn: LogFn,
    ) -> tuple[int, int]:
        hop_length = self._hop_length
        start = AsyncTimer(self.model_device)
        # Same conditions as for generation, but only the new text.
        cond_batch = plan.condition_batch
        rows = int(new_text_ids.shape[0])
        duration_batch = {
            **cond_batch,
            "text_ids": new_text_ids,
            "text_mask": new_text_mask,
        }
        same_text = (
            new_text_ids is cond_batch["text_ids"]
            and new_text_mask is cond_batch["text_mask"]
        ) or (
            new_text_ids.shape == cond_batch["text_ids"].shape
            and bool(torch.equal(new_text_ids, cond_batch["text_ids"]))
            and bool(torch.equal(new_text_mask, cond_batch["text_mask"]))
        )
        untagged_mask = cond_batch.get("untagged_mask")
        need_untagged = (
            untagged_mask is not None
            and untagged_mask.shape[1] > 0
            and not self.is_meanflow
            and plan.guidance.needs_tag_branch
            and bool(untagged_mask[0].any())
        )
        with torch.inference_mode():
            # Batch unique transcript variants (new_text, optional full continuation text,
            # optional untagged text) into ONE ModernBERT forward pass instead of 2-3 passes,
            # and broadcast across identical candidate rows.
            seq_parts_ids = [new_text_ids[:1]]
            seq_parts_mask = [new_text_mask[:1]]
            full_idx = 0
            if not same_text:
                full_idx = len(seq_parts_ids)
                seq_parts_ids.append(cond_batch["text_ids"][:1])
                seq_parts_mask.append(cond_batch["text_mask"][:1])
            untag_idx = -1
            if need_untagged:
                untag_idx = len(seq_parts_ids)
                seq_parts_ids.append(cond_batch["untagged_ids"][:1])
                seq_parts_mask.append(untagged_mask[:1])

            if len(seq_parts_ids) == 1:
                encoded_all = self.model.encode_text(seq_parts_ids[0], seq_parts_mask[0])
            else:
                max_w = max(t.shape[1] for t in seq_parts_ids)
                pad_id = int(self.tokenizer.pad_token_id)
                cat_ids = torch.cat(
                    [
                        torch.nn.functional.pad(t, (0, max_w - t.shape[1]), value=pad_id)
                        if t.shape[1] < max_w
                        else t
                        for t in seq_parts_ids
                    ],
                    dim=0,
                )
                cat_mask = torch.cat(
                    [
                        torch.nn.functional.pad(m, (0, max_w - m.shape[1]), value=False)
                        if m.shape[1] < max_w
                        else m
                        for m in seq_parts_mask
                    ],
                    dim=0,
                )
                encoded_all = self.model.encode_text(cat_ids, cat_mask)

            def _expand_rows(tensor_1: torch.Tensor, length: int) -> torch.Tensor:
                sliced = tensor_1[:, :length]
                return sliced if rows == 1 else sliced.expand(rows, -1, -1).contiguous()

            new_text_state = _expand_rows(encoded_all[0:1], int(new_text_ids.shape[1]))
            encoded = self.model.encode_conditions(
                duration_batch, include_prefix=False, preencoded_text=new_text_state
            ).drop_rows(duration_batch)
            log_frames = self.model.duration_log_frames(encoded, new_text_ids)

            if not same_text:
                full_text_state = _expand_rows(
                    encoded_all[full_idx : full_idx + 1], int(cond_batch["text_ids"].shape[1])
                )
                encoded = replace(
                    encoded, text=full_text_state, text_mask=cond_batch["text_mask"]
                )

            plan.encoded_untagged_text = None
            if untag_idx >= 0:
                u_len = int(untagged_mask.shape[1])
                u_state = _expand_rows(encoded_all[untag_idx : untag_idx + 1], u_len)
                u_mask = untagged_mask
                pad_diff = u_len - int(encoded.text.shape[1])
                if pad_diff > 0:
                    encoded = replace(
                        encoded,
                        text=torch.nn.functional.pad(encoded.text, (0, 0, 0, pad_diff)),
                        text_mask=torch.nn.functional.pad(encoded.text_mask, (0, pad_diff)),
                    )
                elif pad_diff < 0:
                    u_state = torch.nn.functional.pad(u_state, (0, 0, 0, -pad_diff))
                    u_mask = torch.nn.functional.pad(u_mask, (0, -pad_diff))
                plan.encoded_untagged_text = (u_state, u_mask)

        plan.encoded_conditions = encoded
        plan.encoded_text_matches_conditioning = True
        predicted_frames = torch.expm1(log_frames).float().mean().item()
        min_frames = max(1, math.ceil(plan.min_seconds * self.codec.sample_rate / hop_length))
        max_frames = math.inf if max_samples is None else max(1, max_samples // hop_length)
        target_frames = int(round(predicted_frames * plan.duration_scale))
        if plan.req.raise_if_too_long and target_frames > max_frames:
            raise TextTooLong(
                f"predicted length {self._frames_to_seconds(target_frames):.1f}s exceeds "
                f"{self._frames_to_seconds(max_frames):.1f}s"
            )
        target_frames = max(min_frames, min(max_frames, target_frames))
        lead_frames = 0
        if plan.history_latent is not None and len(plan.history_latent) > 0:
            lead_frames = max(0, int(plan.req.continuation_lead_frames))
            target_frames = min(max_frames, target_frames + lead_frames)
        target_samples = int(target_frames * hop_length)
        # The minimum and maximum can fall inside the same codec frame.
        if max_samples is not None:
            target_samples = min(target_samples, max_samples)
        seconds = start.elapsed()
        plan.stage_timings.append(("predict_duration", seconds))
        msg = (
            f"info: predicted duration frames={predicted_frames:.1f}, "
            f"scale={plan.duration_scale:.3f}, lead={lead_frames}, using_frames={target_frames} "
            f"({target_samples / float(self.codec.sample_rate):.3f}s)."
        )
        plan.messages.append(msg)
        log_fn(msg)
        log_fn(f"[runtime] predict_duration: {seconds * 1000.0:.1f} ms")
        return target_frames, target_samples

    # -------------------------------------------------------------------- 3. generating

    def _generate(
        self,
        plans: Sequence[RequestPlan],
        *,
        tag_scale: float | None,
        step_callback: Callable[[int, int], None] | None,
        log_fn: LogFn,
    ) -> torch.Tensor:
        """Sample the latents of all plans in one batch: (rows, frames, latent_dim), the
        candidates of each plan in consecutive rows, zero beyond a row's length.

        The sampler settings are those of the first plan (the others agree, see
        :func:`batch_compatibility_key`) with the batch's tag scale.
        """
        first = plans[0]
        guidance = replace(
            first.guidance, scale_tag=DEFAULT_TAG_SCALE if tag_scale is None else tag_scale
        )
        start = AsyncTimer(self.model_device)
        batch = {
            key: _right_pad_cat([plan.condition_batch[key] for plan in plans])
            for key in first.condition_batch
        }
        encoded_conditions = None
        preencoded_untagged = None
        if len(plans) == 1 and first.encoded_conditions is not None:
            encoded_conditions = first.encoded_conditions
            preencoded_untagged = first.encoded_untagged_text
            if not first.encoded_text_matches_conditioning:
                # Continuation fallback if encoded_conditions came from an external caller.
                with torch.inference_mode():
                    full_text = self.model.encode_text(batch["text_ids"], batch["text_mask"])
                encoded_conditions = replace(
                    encoded_conditions, text=full_text, text_mask=batch["text_mask"]
                )
                first.encoded_conditions = encoded_conditions
                first.encoded_text_matches_conditioning = True
                preencoded_untagged = None
        latents = generate_latents(
            self.model,
            batch,
            [plan.target_frames for plan in plans for _ in range(plan.num_candidates)],
            max_prefix_frames=self.defaults.max_prefix_frames,
            max_clip_frames=self.defaults.max_clip_frames,
            num_steps=first.num_steps,
            seed=[
                plan.used_seed + candidate * 100000
                for plan in plans
                for candidate in range(plan.num_candidates)
            ],
            use_context_kv_cache=first.req.context_kv_cache,
            guidance=guidance,
            speaker_uncond_mode=first.req.speaker_uncond_mode,
            rf_options=first.rf_options,
            step_callback=step_callback,
            encoded_conditions=encoded_conditions,
            preencoded_untagged=preencoded_untagged,
        )
        stage = "sample_meanflow" if self.is_meanflow else "sample_rf"
        _record_stage(plans, stage, start.elapsed(), log_fn)
        return latents

    # --------------------------------------------------------------------- 4. finishing

    def _finish_request(
        self,
        plan: RequestPlan,
        latents: torch.Tensor,
        *,
        started: float,
        tag_scale: float | None = None,
        log_fn: LogFn,
    ) -> SamplingResult:
        """Turn the generated latents of a plan, (candidates, frames, latent_dim), into its
        result. ``started`` is the ``start_timer`` value of the whole call."""
        start = AsyncTimer(self.model_device, self.codec_device)
        target_latents = latents[:, : plan.target_frames]
        audios, kept_latents, hit_cutoff, tail_sil = self._decode_candidates(plan, target_latents)
        _record_stage(
            [plan],
            "decode_latent",
            start.elapsed(),
            log_fn,
            detail=f" ({plan.decode_mode})",
        )

        retries = 0
        if (
            bool(plan.req.continuation_retry_on_cutoff)
            and plan.manual_seconds is None
            and plan.num_candidates == 1
            and plan.history_latent is not None
            and len(plan.history_latent) > 0
        ):
            retries = max(0, int(plan.req.continuation_max_retries))
        for attempt in range(1, retries + 1):
            if not hit_cutoff:
                break
            retry_frames, retry_samples = self._cutoff_retry_target_length(plan)
            if retry_frames <= plan.target_frames:
                break  # already at the longest clip
            sr = float(self.codec.sample_rate)
            msg = (
                f"info: continuation hit frame ceiling (tail_sil={tail_sil:.2f}s); "
                f"retry {attempt}/{retries} with {retry_frames} frames ({retry_samples / sr:.3f}s)."
            )
            plan.messages.append(msg)
            log_fn(msg)
            plan.target_frames = retry_frames
            plan.target_samples = retry_samples
            retry_latents = self._generate(
                [plan], tag_scale=tag_scale, step_callback=None, log_fn=log_fn
            )
            retry_decode_start = AsyncTimer(self.model_device, self.codec_device)
            audios, kept_latents, hit_cutoff, tail_sil = self._decode_candidates(
                plan, retry_latents[:, : plan.target_frames]
            )
            _record_stage(
                [plan],
                "decode_latent_retry",
                retry_decode_start.elapsed(),
                log_fn,
                detail=f" ({plan.decode_mode})",
            )

        if bool(plan.req.watermark):
            watermarker = self._ensure_watermarker()
            if watermarker.ready:
                wm_start = AsyncTimer(self.codec_device)
                audios = watermarker.encode_batch(audios, sample_rate=int(self.codec.sample_rate))
                _record_stage(
                    [plan],
                    "silentcipher_watermark",
                    wm_start.elapsed(),
                    log_fn,
                )
            else:
                msg = (
                    "warning: SilentCipher watermark is unavailable; generated audio was not "
                    "watermarked."
                )
                plan.messages.append(msg)
                log_fn(msg)

        total_to_decode = time.perf_counter() - started
        log_fn(f"[runtime] total_to_decode: {total_to_decode:.3f} s")
        return SamplingResult(
            audio=audios[0],
            audios=audios,
            sample_rate=int(self.codec.sample_rate),
            stage_timings=plan.stage_timings,
            total_to_decode=total_to_decode,
            used_seed=plan.used_seed,
            messages=plan.messages,
            latents=kept_latents,
        )

    def _cutoff_retry_target_length(self, plan: RequestPlan) -> tuple[int, int]:
        """Expanded ``(target_frames, target_samples)`` for the next cutoff retry, clamped
        to the plan's maximum allowed clip length."""
        hop = self._hop_length
        sr = int(self.codec.sample_rate)
        max_samples = (
            math.floor(plan.max_seconds * sr) if math.isfinite(plan.max_seconds) else None
        )
        max_frames = (
            self.defaults.max_clip_frames
            if max_samples is None
            else max(1, min(self.defaults.max_clip_frames, max_samples // hop))
        )
        scale = max(1.0, float(plan.req.continuation_retry_scale))
        min_extra = max(0, int(plan.req.continuation_retry_min_extra_frames))
        expanded = max(
            int(round(plan.target_frames * scale)),
            plan.target_frames + min_extra,
        )
        retry_frames = min(max_frames, expanded)
        retry_samples = int(retry_frames * hop)
        if max_samples is not None:
            retry_samples = min(retry_samples, max_samples)
        return retry_frames, retry_samples

    def _decode_candidates(
        self, plan: RequestPlan, latents: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], bool, float]:
        """Decode each candidate and cut it to its length: one (1, samples) tensor each,
        plus the corresponding trimmed latent (frames, latent_dim) on CPU, and whether the
        first candidate hit the frame ceiling without flattening while still speaking."""
        sr = int(self.codec.sample_rate)
        hop = self._hop_length
        # Find each candidate's flattening point BEFORE running the vocoder so flat
        # trailing frames are not decoded just to be discarded. Keep a 10-frame right
        # context margin so the waveform at the cut boundary matches a full decode.
        kept_samples_list = [self._kept_samples(plan, latent) for latent in latents]
        margin = 10
        needed_frames_list = [
            max(1, min(int(latent.shape[0]), math.ceil(ks / hop) + margin))
            for latent, ks in zip(latents, kept_samples_list, strict=True)
        ]
        if plan.decode_mode == "batch":
            max_needed = max(needed_frames_list) if needed_frames_list else int(latents.shape[1])
            decoded = iter(self._decode(plan, latents[:, :max_needed]))
        else:
            decoded = (
                self._decode(plan, latents[i : i + 1, : needed_frames_list[i]])[0]
                for i in range(len(latents))
            )
        audios: list[torch.Tensor] = []
        kept_latents: list[torch.Tensor] = []
        gap_max = plan.req.continuation_gap_max
        tail_max = plan.req.continuation_tail_max
        continues = plan.history_latent is not None and len(plan.history_latent) > 0
        trim_cont_lead = gap_max is not None and continues
        trim_cont_tail = tail_max is not None and continues and plan.manual_seconds is None
        fps = sr / float(hop)
        prev_tail = max(0.0, float(plan.req.continuation_tail_seconds))
        tail_threshold = max(0.0, float(plan.req.continuation_retry_tail_threshold))
        hit_cutoff = False
        first_tail_sil = 0.0
        for idx, (audio, latent, kept_samples) in enumerate(
            zip(decoded, latents, kept_samples_list, strict=True)
        ):
            trimmed_early = kept_samples < plan.target_samples
            audio = audio[:, :kept_samples]
            if idx == 0:
                first_tail_sil = trailing_silence_seconds(audio, sr, floor_db=-40.0)
                hit_cutoff = (not trimmed_early) and (first_tail_sil < tail_threshold)
            kept_frames = max(1, min(int(latent.shape[0]), math.ceil(kept_samples / hop)))
            kept_lat = latent[:kept_frames].detach().float().cpu()
            if trim_cont_lead and kept_frames > 1:
                head = leading_silence_seconds(audio, sr, floor_db=-42.0)
                keep = max(0.06, float(gap_max) - prev_tail)
                head_cut_frames = max(0, min(int((head - keep) * fps), kept_frames - 1))
                if head_cut_frames > 0:
                    cut_samples = min(head_cut_frames * hop, max(0, audio.shape[-1] - hop))
                    audio = audio[:, cut_samples:]
                    kept_lat = kept_lat[head_cut_frames:]
            if trim_cont_tail and len(kept_lat) > 1:
                tail = trailing_silence_seconds(audio, sr, floor_db=-40.0)
                tail_cut_frames = min(int((tail - float(tail_max)) * fps), len(kept_lat) - 1)
                if tail_cut_frames > 0:
                    audio = audio[:, : max(hop, audio.shape[-1] - tail_cut_frames * hop)]
                    kept_lat = kept_lat[: len(kept_lat) - tail_cut_frames]
            audios.append(audio)
            kept_latents.append(kept_lat)
        return audios, kept_latents, hit_cutoff, first_tail_sil

    def _decode(self, plan: RequestPlan, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents (B, frames, latent_dim) to audio (B, 1, samples) on the CPU."""
        history = plan.history_latent
        if len(history) == 0:
            return self.codec.decode_latent(latents).cpu()
        # Decode a continuation with one second of its history as left context,
        # then drop that context from the output.
        context = history[-FRAMES_PER_SECOND:].to(latents)[None].expand(latents.shape[0], -1, -1)
        decoded = self.codec.decode_latent(torch.cat((context, latents), 1)).cpu()
        return decoded[:, :, context.shape[1] * self._hop_length :]

    def _kept_samples(self, plan: RequestPlan, latent: torch.Tensor) -> int:
        """How many samples of a candidate to keep: its target length, or less if its
        latent (frames, latent_dim) goes flat before that."""
        req = plan.req
        if not bool(req.trim_tail):
            return plan.target_samples
        flattening_frame = find_flattening_point(
            latent,
            window_size=max(1, int(req.tail_window_size)),
            std_threshold=float(req.tail_std_threshold),
            mean_threshold=float(req.tail_mean_threshold),
        )
        flattening_samples = int(flattening_frame * self._hop_length)
        if flattening_samples > 0:
            return min(plan.target_samples, flattening_samples)
        return plan.target_samples


# One runtime shared by a process, for callers that serve one model at a time.
_RUNTIME_CACHE_LOCK = threading.Lock()
_RUNTIME_CACHE_KEY: RuntimeKey | None = None
_RUNTIME_CACHE_VALUE: InferenceRuntime | None = None


def get_cached_runtime(key: RuntimeKey) -> tuple[InferenceRuntime, bool]:
    """The process-wide runtime for ``key`` and whether this call loaded it.

    A runtime for another key is unloaded once the new one is built.
    """
    global _RUNTIME_CACHE_KEY, _RUNTIME_CACHE_VALUE
    with _RUNTIME_CACHE_LOCK:
        if _RUNTIME_CACHE_VALUE is not None and _RUNTIME_CACHE_KEY == key:
            return _RUNTIME_CACHE_VALUE, False

        old_runtime = _RUNTIME_CACHE_VALUE
        runtime = InferenceRuntime.from_key(key)
        _RUNTIME_CACHE_KEY = key
        _RUNTIME_CACHE_VALUE = runtime

    if old_runtime is not None:
        old_runtime.unload()

    return runtime, True


def clear_cached_runtime() -> None:
    """Unload the process-wide runtime, if there is one."""
    global _RUNTIME_CACHE_KEY, _RUNTIME_CACHE_VALUE
    with _RUNTIME_CACHE_LOCK:
        runtime = _RUNTIME_CACHE_VALUE
        _RUNTIME_CACHE_KEY = None
        _RUNTIME_CACHE_VALUE = None

    if runtime is not None:
        runtime.unload()
