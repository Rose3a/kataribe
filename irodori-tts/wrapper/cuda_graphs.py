"""CUDA Graph replay for the fixed-shape condition encoders.

Per request, the text encoder (a Hugging Face backbone), the duration
predictor and the 12-layer context KV projection launch hundreds of small
kernels; on Windows the launch overhead, not the GPU, dominates them.  The
tokenizer pads to a fixed length, so the shapes repeat and one captured graph
per shape replays the same kernels with the same inputs: the outputs are
bit-identical to eager mode.

A call that synchronises with the host (``.item()``, ``nonzero``, a pageable
copy) cannot be captured; the failed capture is cleaned up and that call then
always runs eagerly.  CPU inputs and autograd also run eagerly.

Capture-aware library code takes its capture branch while recording: the
Hugging Face mask helper skips its ``padding_mask.all()`` shortcut and always
passes the explicit mask, which eager mode drops only when a text fills all
256 tokens.  Both are exact attention masks; every shorter text is identical.
The runtime's own ``_safe_attention_mask`` (used by the duration predictor)
gets the same treatment from ``install``: while capturing it applies its
empty-row fix unconditionally instead of asking the host whether any row is
empty, which gives the same values.
"""
from __future__ import annotations

from collections import OrderedDict
import sys

import torch


def _flatten(value, out):
    """Tensors of a (nested) tuple/list output, in order."""
    if isinstance(value, torch.Tensor):
        out.append(value)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _flatten(item, out)
    elif value is not None:
        raise TypeError(f'unsupported graph output {type(value).__name__}')
    return out


def _rebuild(template, tensors):
    if isinstance(template, torch.Tensor):
        return next(tensors)
    if isinstance(template, (tuple, list)):
        return type(template)(_rebuild(item, tensors) for item in template)
    return template


def _non_tensor_key(value):
    if isinstance(value, (bool, int, float, str, bytes, type(None))):
        return ('val', type(value), value)
    if isinstance(value, tuple):
        try:
            hash(value)
            return ('tuple', tuple(_non_tensor_key(item) for item in value))
        except TypeError:
            pass
    return ('obj', id(value))


class GraphedCall:
    """Replay ``fn(*args)`` from a CUDA graph keyed on the tensor signature.

    Non-tensor arguments are part of the key (by value when hashable, else by
    identity), tensors are copied into static inputs.  Returned tensors are
    clones, so results of earlier calls stay valid while the graph is replayed
    again.
    """

    def __init__(self, fn, name, max_graphs=4, log=None):
        self.fn, self.name, self.max_graphs = fn, name, max_graphs
        self.graphs = OrderedDict()
        self.disabled = False
        self.log = log or (lambda message: print(message, file=sys.stderr, flush=True))
        self.replays = self.captures = self.eager = 0

    @staticmethod
    def _key(names, values):
        return names, tuple((tuple(v.shape), v.dtype, v.device) if isinstance(v, torch.Tensor)
                            else _non_tensor_key(v) for v in values)

    def __call__(self, *args, **kwargs):
        names = tuple(sorted(kwargs))
        values = (*args, *(kwargs[name] for name in names))
        tensors = [v for v in values if isinstance(v, torch.Tensor)]
        if (self.disabled or not tensors or not all(t.is_cuda for t in tensors)
                or torch.is_grad_enabled()):
            self.eager += 1
            return self.fn(*args, **kwargs)
        key = self._key(names, values)
        entry = self.graphs.get(key)
        if entry is None:
            try:
                entry = self._capture(len(args), names, values)
            except Exception as exc:  # noqa: BLE001 - fall back to eager for good
                self.disabled = True
                self.graphs.clear()
                # Expected for some modules (e.g. the T5Gemma 2 text encoder of
                # v4-Large); keep only the first line of CUDA's long message.
                reason = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
                self.log(f'[cuda-graph] {self.name}: not capturable, running eagerly '
                         f'(harmless): {reason}')
                self.eager += 1
                return self.fn(*args, **kwargs)
            self.graphs[key] = entry
            if len(self.graphs) > self.max_graphs:
                self.graphs.popitem(last=False)
        else:
            self.graphs.move_to_end(key)
        static_values, graph, template, outputs = entry
        for dst, src in zip(static_values, values):
            if isinstance(dst, torch.Tensor):
                dst.copy_(src)
        graph.replay()
        self.replays += 1
        return _rebuild(template, iter([t.clone() for t in outputs]))

    def _capture(self, positional, names, values):
        static = tuple(v.clone() if isinstance(v, torch.Tensor) else v for v in values)

        def run():
            return self.fn(*static[:positional], **dict(zip(names, static[positional:])))

        stream = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(stream)
        with torch.cuda.stream(side):
            # Warm up outside the capture: lazy initialisation, cuBLAS handles.
            for _ in range(2):
                run()
        stream.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                template = run()
        except Exception:
            _recover_from_failed_capture(stream)
            raise
        self.captures += 1
        return static, graph, template, _flatten(template, [])

    def clear(self) -> None:
        """Release captured CUDA graphs, static buffers, and target reference."""
        for entry in self.graphs.values():
            _, graph, _, _ = entry
            if hasattr(graph, 'reset'):
                try:
                    graph.reset()
                except Exception:  # noqa: BLE001
                    pass
        self.graphs.clear()
        self.disabled = True
        self.fn = None


def _recover_from_failed_capture(stream):
    """Undo what a failed ``torch.cuda.graph`` leaves behind.

    A host sync inside the capture (``.item()``, ``bool(tensor)``) invalidates
    it, and the context manager then exits without restoring the current
    stream or unregistering the capture from the CUDA RNG: every later CUDA
    call fails.  Restoring the stream and completing one trivial capture puts
    both back (random numbers stay reproducible).
    """
    torch.cuda.set_stream(stream)
    # The invalidation is still pending as CUDA's last error; the next launch
    # reports it once (and clears it).
    for attempt in range(3):
        try:
            probe = torch.zeros(1, device=stream.device)
            break
        except RuntimeError:
            if attempt == 2:
                raise
    reset = torch.cuda.CUDAGraph()
    with torch.cuda.graph(reset):
        probe.add_(1)
    torch.cuda.set_stream(stream)
    torch.cuda.synchronize()


def capturable_safe_attention_mask(original):
    """``_safe_attention_mask`` without its host sync while a graph is captured.

    The original returns early after ``bool(has_any.all())`` when no row is
    empty; otherwise it zeroes the empty rows and unmasks their first token.
    Doing that unconditionally changes nothing for non-empty rows, so the
    values match both branches.  Outside a capture the original runs as is.
    """
    def safe_attention_mask(x, mask):
        if (not torch.cuda.is_current_stream_capturing() or mask.ndim != 2
                or mask.shape[0] != x.shape[0] or mask.shape[1] != x.shape[1]
                or x.shape[1] <= 0):
            return original(x, mask)  # also raises its own shape errors
        mask = mask.to(device=x.device, dtype=torch.bool)
        empty = ~mask.any(dim=1)
        x = x.masked_fill(empty.view(-1, *([1] * (x.ndim - 1))), 0)
        mask = mask.clone()
        mask[:, 0] |= empty
        return x, mask
    safe_attention_mask.original = original
    return safe_attention_mask


def _make_mask_helper_capturable(module):
    runtime_model = sys.modules.get(type(module).__module__)
    original = getattr(runtime_model, '_safe_attention_mask', None)
    if original is not None and not hasattr(original, 'original'):
        runtime_model._safe_attention_mask = capturable_safe_attention_mask(original)


def install(model, log=None):
    """Graph the text/caption encoders, the duration predictor and the context
    KV projection of ``model``.

    Returns the installed wrappers (for statistics and tests).
    """
    wrappers = {}
    if hasattr(model, 'project_context'):
        # Irodori-TTS v5: bucketed text encoder, duration SwiGLU blocks, and 12-layer static KV projections.
        if hasattr(model, '_encode_text_bucketed'):
            text_wrap = GraphedCall(model._encode_text_bucketed, 'v5_text_encoder', max_graphs=12, log=log)
            model._encode_text_bucketed = text_wrap
            wrappers['text_encoder'] = text_wrap
        predictor = getattr(model, 'duration_predictor', None)
        if predictor is not None and hasattr(predictor, '_encode_duration_tokens'):
            dp_wrap = GraphedCall(predictor._encode_duration_tokens, 'v5_duration_tokens', max_graphs=12, log=log)
            predictor._encode_duration_tokens = dp_wrap
            wrappers['duration_predictor'] = dp_wrap
        if hasattr(model, '_project_context_static'):
            kv_wrap = GraphedCall(model._project_context_static, 'v5_context_kv', max_graphs=12, log=log)
            model._project_context_static = kv_wrap
            wrappers['context_kv'] = kv_wrap
        return wrappers

    predictor = getattr(model, 'duration_predictor', None)
    if predictor is not None:
        _make_mask_helper_capturable(predictor)
    for attr in ('text_encoder', 'caption_encoder', 'duration_predictor'):
        module = getattr(model, attr, None)
        if module is None:
            continue
        # Instance attribute: nn.Module.__call__ dispatches to it.
        wrapper = GraphedCall(module.forward, attr, log=log)
        module.forward = wrapper
        wrappers[attr] = wrapper
    eager_kv = model.build_context_kv_cache
    build_kv = GraphedCall(eager_kv, 'context_kv', log=log)

    def build_context_kv_cache(*args, **kwargs):
        # blockwise の prefix 付きは長さが毎回違い、撮り直し（約140ms）が replay の得を上回る。
        # 撮ると prefix なしの graph も押し出すので、eager で計算する。
        if kwargs.get('prefix_state') is not None:
            return eager_kv(*args, **kwargs)
        return build_kv(*args, **kwargs)

    model.build_context_kv_cache = build_context_kv_cache
    wrappers['context_kv'] = build_kv
    return wrappers
