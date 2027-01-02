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

All captures share one memory pool per device (``KATARIBE_CUDA_GRAPH_SHARED_POOL=0``
gives each capture its own pool again).  This is safe because the graphs run one
at a time on one stream, read only their own static inputs, which live outside
the pool, and every replay clones its outputs before the next graph can
overwrite them.  So a capture's output memory is handed back to the pool as
well (the graph keeps views that do not own it): the next capture reuses all of
it, and the pool grows to the largest working set instead of the sum of them.
"""
from __future__ import annotations

from collections import OrderedDict
import contextlib
import os
import sys
import time
import weakref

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


_SLOT = object()  # where a returned tensor goes when the template no longer holds it


def _strip(value):
    """The output structure with its tensors replaced by ``_SLOT``."""
    if isinstance(value, torch.Tensor):
        return _SLOT
    if isinstance(value, (tuple, list)):
        return type(value)(_strip(item) for item in value)
    return value


class _Borrowed:
    """Device memory handed to ``torch.as_tensor`` without owning it."""

    def __init__(self, pointer, nbytes):
        self.__cuda_array_interface__ = {
            'shape': (nbytes,), 'typestr': '|u1', 'data': (pointer, False), 'version': 2}


def _borrow(tensor):
    """A view of ``tensor``'s memory that does not keep that memory allocated."""
    if tensor.numel() == 0:
        return torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype,
                                   device=tensor.device)
    span = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    raw = torch.as_tensor(_Borrowed(tensor.data_ptr(), span * tensor.element_size()))
    return raw.view(tensor.dtype).as_strided(tensor.shape, tensor.stride())


def _rebuild(template, tensors):
    if template is _SLOT or isinstance(template, torch.Tensor):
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


_SHARED_POOL = os.environ.get('KATARIBE_CUDA_GRAPH_SHARED_POOL', '1') != '0'
# device -> [pool id, graphs alive in it].  Once the last graph of a pool is
# gone, torch frees the pool and refuses the id for a new capture (an internal
# assert on its use count), so the next capture starts a new pool.
_POOLS = {}


def _graph_pool():
    """The memory pool shared by every capture on the current device (None: own pool)."""
    if not _SHARED_POOL:
        return None
    device = torch.cuda.current_device()
    entry = _POOLS.get(device)
    if entry is None:
        entry = _POOLS[device] = [torch.cuda.graph_pool_handle(), 0]
    return entry[0]


_WARMUP_STREAMS = {}


def _warmup_stream():
    """The side stream for the eager runs before a capture (one per device).

    cuBLAS keeps a workspace (about 20 MB) for every stream it has run on, for
    the life of the process: a new stream per capture kept 20 MB per graph.
    """
    device = torch.cuda.current_device()
    stream = _WARMUP_STREAMS.get(device)
    if stream is None:
        stream = _WARMUP_STREAMS[device] = torch.cuda.Stream()
    return stream


_keep_pool = None


def persistent():
    """行をまたいで残すテンソル（グラフの入力など）を、行ごとの作業領域とは別の塊に置く。

    同じ塊に入ると、その塊は待機しても driver に返せない。
    """
    global _keep_pool
    if not hasattr(torch.cuda, 'use_mem_pool') or not torch.cuda.is_available():
        return contextlib.nullcontext()
    if _keep_pool is None:
        _keep_pool = torch.cuda.MemPool()
    return torch.cuda.use_mem_pool(_keep_pool)


def _track_graph(graph, pool):
    """Count ``graph`` as alive in ``pool`` until it is garbage."""
    if pool is None:
        return
    device = torch.cuda.current_device()
    entry = _POOLS.get(device)
    if entry is None or entry[0] != pool:
        return
    entry[1] += 1
    weakref.finalize(graph, _untrack_graph, device, pool)


def _untrack_graph(device, pool):
    entry = _POOLS.get(device)
    if entry is not None and entry[0] == pool:
        entry[1] -= 1
        if entry[1] <= 0:
            del _POOLS[device]


def _forget_unused_pool(device, pool):
    entry = _POOLS.get(device)
    if entry is not None and entry[0] == pool and entry[1] <= 0:
        del _POOLS[device]


def _release_failed_capture(pool):
    """Finish what a failed capture into the shared ``pool`` left open.

    The capture never told the allocator that it stopped recording into the
    pool: later captures into it are refused ("already recording to
    mempool_id") and its memory is not reused.  Nor did it drop its use of the
    pool, which would keep the memory of every graph after they are released.
    Graphs captured earlier keep their memory and stay valid.
    """
    if pool is None:
        return
    device = torch.cuda.current_device()
    end = getattr(torch._C, '_cuda_endAllocateToPool', None)
    release = getattr(torch._C, '_cuda_releasePool', None)
    if end is None or release is None:
        _POOLS.pop(device, None)  # older torch: start a new pool instead
        return
    try:
        end(device, pool)
    except RuntimeError:
        # The capture got as far as ending it; torch releases the pool itself.
        _forget_unused_pool(device, pool)
        return
    release(device, pool)
    _forget_unused_pool(device, pool)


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
        # 直近の呼び出しの形の鍵（ウォーミングアップが、話者ごとの形が記録済みかを見るのに使う）
        self.last_key = None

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
            self.last_key = None
            return self.fn(*args, **kwargs)
        key = self._key(names, values)
        self.last_key = key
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
                self.last_key = None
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
        with persistent():
            static = tuple(v.clone() if isinstance(v, torch.Tensor) else v for v in values)

        def run():
            return self.fn(*static[:positional], **dict(zip(names, static[positional:])))

        stream = torch.cuda.current_stream()
        side = _warmup_stream()
        side.wait_stream(stream)
        with torch.cuda.stream(side):
            # Warm up outside the capture: lazy initialisation, cuBLAS handles.
            # After the first capture on this wrapper, a single warmup pass suffices.
            warmup_runs = 2 if self.captures == 0 else 1
            for _ in range(warmup_runs):
                run()
        stream.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        pool = _graph_pool()
        try:
            with torch.cuda.graph(graph, pool=pool):
                template = run()
        except Exception:
            _recover_from_failed_capture(stream)
            _release_failed_capture(pool)
            raise
        self.captures += 1
        _track_graph(graph, pool)
        outputs = _flatten(template, [])
        if _SHARED_POOL:
            # Each replay clones its outputs before any other graph runs, so the
            # next capture may reuse their memory too; keep only views of it.
            outputs = [_borrow(tensor) for tensor in outputs]
            template = _strip(template)
        return static, graph, template, outputs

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


# 続き生成の前の行（prefix）は長さが毎回違う。この長さ（フレーム）の桶まで 0 で埋め（mask は False）、
# 桶ごとに graph を 1 つ撮って使い回す（埋めた所は mask で外れ、最後に切り落とす）。mask・位置・K/V の作りは
# eager と同じ値だが、encode_prefix は埋めた分だけ行列が大きくなり cuBLAS の kernel が変わることがあり、
# そのときは bf16 の丸めで 1〜2 目盛り違う（実測で最大相対 1.5%、多くの長さでは完全一致）。
# v5 の max_prefix_frames は 1500（patch 4 で 375 個）なので 1536 までで足りる。
V5_PREFIX_BUCKET_FRAMES = (64, 128, 256, 512, 1024, 1536)


def _prefix_bucket(frames: int, patch: int) -> int | None:
    for bucket in V5_PREFIX_BUCKET_FRAMES:
        if bucket >= frames and bucket % patch == 0:
            return bucket
    return None


def _pad_time(tensor, length: int):
    """(B, T, ...) を T=length まで 0（bool は False）で埋める。"""
    extra = length - int(tensor.shape[1])
    if extra <= 0:
        return tensor
    return torch.cat((tensor, tensor.new_zeros((tensor.shape[0], extra, *tensor.shape[2:]))), dim=1)


def _install_v5_prefix_encoder(model, log=None) -> GraphedCall | None:
    """``encode_prefix``（前の行の latent を 8 層の LatentEncoder に通す）を桶ごとの graph にする。

    eager では小さい kernel の投入で約 21ms かかっていた（前の行の長さによらない）。graph なら 2〜4ms。
    """
    import math

    from irodori_tts_v5.layers import patch_sequence_with_mask

    original = model.encode_prefix
    if getattr(original, '_v5_prefix_graph_wrapped', False):
        return None
    patch = int(model.cfg.prefix_patch_size)

    def encode_prefix_core(latent, mask):
        patched, patch_mask = patch_sequence_with_mask(latent, mask, patch)
        positions = (torch.arange(patched.shape[1], device=latent.device) * patch)[None].repeat(latent.shape[0], 1)
        state = model.prefix_norm(model.prefix_encoder(patched, patch_mask))
        return state, patch_mask, positions

    wrap = GraphedCall(encode_prefix_core, 'v5_prefix_encoder', max_graphs=len(V5_PREFIX_BUCKET_FRAMES), log=log)

    def encode_prefix(latent, mask):
        frames = int(latent.shape[1])
        bucket = _prefix_bucket(frames, patch)
        if (model.training or wrap.disabled or bucket is None or not latent.is_cuda
                or torch.is_grad_enabled() or getattr(model, 'peft_config', None) is not None
                or not bool(mask.any())):  # 前の行が無いときの置き場は元の関数が作る（同期は元と同じ 1 回）
            return original(latent, mask)
        count = math.ceil(frames / patch)
        state, patch_mask, positions = wrap(_pad_time(latent, bucket), _pad_time(mask, bucket))
        return (state[:, :count].contiguous(), patch_mask[:, :count].contiguous(),
                positions[:, :count].contiguous(), mask.sum(1))

    encode_prefix._v5_prefix_graph_wrapped = True
    encode_prefix._original = original
    model.encode_prefix = encode_prefix
    return wrap


def _install_v5_duration_tail(predictor, log=None) -> GraphedCall | None:
    """時間予測の後処理（トークンの区切りと、トークンごとの長さの合計）を速くする。

    eager では小さい kernel と host との同期（区切りの深さの ``.item()``、真偽マスクでの取り出し）で
    毎行 6〜8ms かかっていた。区切り（DurationTokenLayout）は文のトークン ID だけで決まる整数の計算なので
    CPU で元の関数をそのまま使い、合計（``sum_token_frames``）はトークン数の桶まで「何もしないトークン」
    （``DurationTokenLayout.padded_to`` と同じ、行は batch_size に捨てる）で埋めて桶ごとの graph にする。
    区切りは元と完全に同じ。合計は行列の大きさが変わるぶん bf16 の丸めが変わることがある。
    """
    import torch.nn.functional as F
    from irodori_tts_v5 import duration_predictor as dpm
    from irodori_tts_v5.duration_units import DurationTokenLayout, build_duration_token_layout

    original = predictor._frames
    if getattr(original, '_v5_duration_tail_wrapped', False):
        return None
    cpu_tables = {}

    def cpu_table(name):
        tensor = getattr(predictor, name, None)
        if tensor is None:
            return None
        key = (tensor.data_ptr(), tensor._version, tuple(tensor.shape))
        cached = cpu_tables.get(name)
        if cached is None or cached[0] != key:
            cached = (key, tensor.detach().to('cpu'))
            cpu_tables[name] = cached
        return cached[1]

    def tail(h_all, index, rows, silent, unit, scope_source, batch_size):
        layout = DurationTokenLayout(silent=silent, unit=unit, scope_source=scope_source)
        return predictor.sum_token_frames(h_all.index_select(0, index), rows, batch_size, layout)

    wrap = GraphedCall(tail, 'v5_duration_tail', max_graphs=8, log=log)

    def frames(text_state, *, text_mask, text_ids, speaker_state, has_speaker, voice_vec, style_vec):
        if (predictor.training or wrap.disabled or not text_state.is_cuda or torch.is_grad_enabled()
                or text_state.ndim != 3 or text_state.shape[-1] != predictor.text_dim):
            return original(text_state, text_mask=text_mask, text_ids=text_ids, speaker_state=speaker_state,
                            has_speaker=has_speaker, voice_vec=voice_vec, style_vec=style_vec)
        # ここから bucket までは元の _frames と同じ
        text_state, text_mask = dpm._ensure_nonempty_rows(text_state, text_mask)
        has_speaker = has_speaker.to(device=text_state.device, dtype=torch.bool)
        if has_speaker.ndim != 1 or has_speaker.shape[0] != text_state.shape[0]:
            raise ValueError(f"has_speaker must have shape (B,), got {tuple(has_speaker.shape)}")
        speaker_vec = predictor._speaker_vec(
            batch_size=text_state.shape[0], device=text_state.device, dtype=text_state.dtype,
            speaker_state=speaker_state, has_speaker=has_speaker,
        )
        batch_size, seq_len = text_mask.shape
        bucket = dpm._bucket_seq_len(seq_len)
        pad = bucket - seq_len
        padded_state = F.pad(text_state, (0, 0, 0, pad)) if pad > 0 else text_state
        h = predictor._encode_duration_tokens(padded_state, speaker_vec, voice_vec, style_vec)
        # 区切りは CPU で（host との同期はここの 1 回だけ。元は .item() と真偽マスクで何回も）
        if text_ids.shape != text_mask.shape:
            raise ValueError(
                f"text_ids {tuple(text_ids.shape)} must match text_mask {tuple(text_mask.shape)}")
        mask_cpu = text_mask.to('cpu')
        ids_cpu = text_ids.to('cpu')
        if not predictor._bracket_codes_checked:
            if not bool((cpu_table('bracket_codes') != 0).any()):
                raise RuntimeError("Duration bracket code table is empty; set it with set_bracket_codes().")
            predictor._bracket_codes_checked = True
        layout = build_duration_token_layout(
            ids_cpu, mask_cpu, bracket_codes=cpu_table('bracket_codes'),
            scope_open_ids=cpu_table('scope_open_ids'), scope_close_ids=cpu_table('scope_close_ids'),
        )
        count = int(layout.silent.shape[0])
        size = dpm._bucket_seq_len(count)
        flat = mask_cpu.reshape(-1).nonzero().squeeze(1)
        row = flat // seq_len
        index = torch.zeros(size, dtype=torch.long)
        index[:count] = row * bucket + flat % seq_len
        rows = torch.full((size,), batch_size, dtype=torch.long)
        rows[:count] = row
        layout = layout.padded_to(size)
        device = h.device
        total, token_frames = wrap(
            h.reshape(-1, h.shape[-1]), index.to(device), rows.to(device), layout.silent.to(device),
            layout.unit.to(device), layout.scope_source.to(device), batch_size,
        )
        return total, token_frames[:count], text_mask

    frames._v5_duration_tail_wrapped = True
    frames._original = original
    predictor._frames = frames
    return wrap


def _install_v5_continuation_project_context(model, kv_wrap: GraphedCall, log=None) -> GraphedCall | None:
    """Keep v5's graphed ``_project_context_static`` active even when continuation
    ``prefix`` is present. The ``prefix`` keys/values of the 12 blocks are graphed too,
    one graph per prefix-length bucket (``V5_PREFIX_BUCKET_FRAMES``); eager they took
    ~13 ms of kernel launches whatever the length. Returns that wrapper.
    """
    import torch.nn.functional as F
    from irodori_tts_v5.layers import half_rotary
    from irodori_tts_v5.model import _CAPTION_BUCKETS, _TEXT_BUCKETS, _bucket_len

    original = model.project_context
    if getattr(original, '_v5_cont_graph_wrapped', False):
        return None
    patch = int(getattr(model.cfg, 'prefix_patch_size', 1) or 1)
    attn_first = model.blocks[0].attention if len(model.blocks) else None
    kv_head_shape = (attn_first.heads, attn_first.head_dim) if attn_first is not None else None

    def prefix_kv(prefix_state, prefix_positions):
        out = []
        for block in model.blocks:
            attn = block.attention
            kp = half_rotary(
                attn.k_norm(attn.wk_latent(prefix_state).unflatten(-1, kv_head_shape)),
                prefix_positions,
            )
            vp = attn.wv_latent(prefix_state).unflatten(-1, kv_head_shape)
            out.append((kp, vp))
        return out

    prefix_wrap = GraphedCall(prefix_kv, 'v5_prefix_kv', max_graphs=len(V5_PREFIX_BUCKET_FRAMES), log=log)

    def prefix_layers(prefix_state, prefix_positions):
        count = int(prefix_state.shape[1])
        bucket = _prefix_bucket(count * patch, patch)
        if bucket is None or prefix_wrap.disabled:
            return prefix_kv(prefix_state, prefix_positions)
        size = bucket // patch
        layers = prefix_wrap(_pad_time(prefix_state, size), _pad_time(prefix_positions, size))
        return [(kp[:, :count], vp[:, :count]) for kp, vp in layers]

    def project_context_with_prefix_graph(conditions):
        if (
            model.training
            or kv_wrap.disabled
            or not conditions.text.is_cuda
            or getattr(model, 'peft_config', None) is not None
            or len(model.blocks) == 0
        ):
            return original(conditions)
        flags = torch.stack((
            conditions.text_mask.any(),
            conditions.speaker_mask.any(),
            conditions.voice_mask.any(),
            conditions.style_mask.any(),
            conditions.prefix_mask.any(),
        ))
        present = tuple(bool(v) for v in flags.tolist())
        if not present[4]:
            try:
                return original(conditions, _present=present)
            except TypeError:
                return original(conditions)
        t_len = int(conditions.text.shape[1])
        spk_len = int(conditions.speaker.shape[1])
        v_len = int(conditions.voice.shape[1])
        s_len = int(conditions.style.shape[1])
        t_b = _bucket_len(t_len, _TEXT_BUCKETS)
        spk_b = _bucket_len(spk_len, (16, 64, 128, 256, 384)) if present[1] else 1
        v_b = _bucket_len(v_len, _CAPTION_BUCKETS) if present[2] else 1
        s_b = _bucket_len(s_len, _CAPTION_BUCKETS) if present[3] else 1
        text_in = F.pad(conditions.text, (0, 0, 0, t_b - t_len)) if t_b > t_len else conditions.text
        spk_in = (
            (F.pad(conditions.speaker, (0, 0, 0, spk_b - spk_len)) if spk_b > spk_len else conditions.speaker)
            if present[1] else conditions.speaker[:, :1]
        )
        voice_in = (
            (F.pad(conditions.voice, (0, 0, 0, v_b - v_len)) if v_b > v_len else conditions.voice)
            if present[2] else conditions.voice[:, :1]
        )
        style_in = (
            (F.pad(conditions.style, (0, 0, 0, s_b - s_len)) if s_b > s_len else conditions.style)
            if present[3] else conditions.style[:, :1]
        )
        static_layers = model._project_context_static(
            text_in, spk_in, voice_in, style_in, present[:4]
        )
        attn0 = model.blocks[0].attention
        head_shape = (attn0.heads, attn0.head_dim)
        spk_zeros = (
            conditions.speaker.new_zeros((*conditions.speaker.shape[:2], *head_shape))
            if not present[1] else None
        )
        voice_zeros = (
            conditions.voice.new_zeros((*conditions.voice.shape[:2], *head_shape))
            if not present[2] else None
        )
        style_zeros = (
            conditions.style.new_zeros((*conditions.style.shape[:2], *head_shape))
            if not present[3] else None
        )
        prefix_kvs = prefix_layers(conditions.prefix, conditions.prefix_positions)
        result = []
        for layer, (kp, vp) in zip(static_layers, prefix_kvs):
            kt, vt = layer[0][:, :t_len], layer[1][:, :t_len]
            ks, vs = (
                (layer[2][:, :spk_len], layer[3][:, :spk_len])
                if present[1] else (spk_zeros, spk_zeros)
            )
            kv_c, vv_c = (
                (layer[4][:, :v_len], layer[5][:, :v_len]) if present[2] else (voice_zeros, voice_zeros)
            )
            kst, vst = (
                (layer[6][:, :s_len], layer[7][:, :s_len]) if present[3] else (style_zeros, style_zeros)
            )
            result.append((kt, vt, ks, vs, kv_c, vv_c, kst, vst, kp, vp))
        return result

    project_context_with_prefix_graph._v5_cont_graph_wrapped = True
    project_context_with_prefix_graph._original = original
    model.project_context = project_context_with_prefix_graph
    return prefix_wrap


def prewarm_v5(
    model,
    buckets: tuple[int, ...] = (32,),
    speaker_tokens: tuple[int, ...] = (),
    log=None,
) -> float:
    """Pre-capture lightweight v5 CUDA graphs (speaker-independent text & duration
    encoders for common short/medium text buckets) so the first line skips the main
    capture stall without pinning extra VRAM for unused buckets or speaker widths.
    """
    if not (hasattr(model, '_encode_text_bucketed') and getattr(model, 'device', None) is not None):
        return 0.0
    if model.device.type != 'cuda':
        return 0.0
    from irodori_tts_v5.conditions import Conditions

    t0 = time.perf_counter()
    dev = model.device
    dtype = model.dtype
    cfg = model.cfg
    empty_cap = torch.zeros((1, 1, cfg.caption_dim), device=dev, dtype=dtype)
    empty_mask = torch.zeros((1, 1), dtype=torch.bool, device=dev)
    empty_pref = torch.zeros((1, 1, cfg.prefix_dim), device=dev, dtype=dtype)
    empty_pos = torch.zeros((1, 1), dtype=torch.long, device=dev)
    target_start = torch.zeros((1,), dtype=torch.long, device=dev)
    zero_spk_vec = torch.zeros((1, cfg.speaker_dim), device=dev, dtype=dtype)
    zero_cap_vec = torch.zeros((1, cfg.caption_dim), device=dev, dtype=dtype)
    dp = getattr(model, 'duration_predictor', None)
    speakers = [
        (
            torch.zeros((1, n, cfg.speaker_dim), device=dev, dtype=dtype),
            torch.ones((1, n), dtype=torch.bool, device=dev),
        )
        for n in speaker_tokens
        if n > 0
    ]

    with torch.inference_mode():
        for b in buckets:
            ids = torch.ones((1, b), dtype=torch.long, device=dev)
            mask = torch.ones((1, b), dtype=torch.bool, device=dev)
            text_state = model._encode_text_bucketed(ids, mask)
            if dp is not None and hasattr(dp, '_encode_duration_tokens'):
                dp._encode_duration_tokens(text_state, zero_spk_vec, zero_cap_vec, zero_cap_vec)
            if speakers and hasattr(model, '_project_context_static'):
                for spk, spk_mask in speakers:
                    cond = Conditions(
                        text=text_state, text_mask=mask,
                        speaker=spk, speaker_mask=spk_mask,
                        voice=empty_cap, voice_mask=empty_mask,
                        style=empty_cap, style_mask=empty_mask,
                        prefix=empty_pref, prefix_mask=empty_mask,
                        prefix_positions=empty_pos, target_start=target_start,
                    )
                    model.project_context(cond)
        torch.cuda.synchronize()
    del empty_cap, empty_mask, empty_pref, empty_pos, target_start, zero_spk_vec, zero_cap_vec, speakers
    torch.cuda.empty_cache()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if log is not None:
        log(f'[cuda-graph] prewarmed v5 buckets {buckets} ({elapsed_ms:.0f} ms)')
    return elapsed_ms


def _keep_rotary_tables(model):
    """Keep every rotary table the encoders of ``model`` have handed out.

    An encoder caches its rotary factors (``_freqs_cis_cache``) and replaces the
    cache with a longer one when a longer input arrives.  A graph captured for a
    shorter input keeps reading the old table, so once the old one was freed a
    later allocation could overwrite it: the replay of a continuation line (the
    prefix encoder) changed after a longer previous line had been seen.  The
    tables are small; each module keeps the ones it replaced.
    """
    for module in model.modules() if hasattr(model, 'modules') else ():
        rope = getattr(module, '_rope_freqs', None)
        if (rope is None or not hasattr(module, '_freqs_cis_cache')
                or getattr(rope, '_keeps_tables', False)):
            continue
        replaced = []

        def rope_freqs(seq_len, device, _rope=rope, _module=module, _replaced=replaced):
            previous = _module._freqs_cis_cache
            table = _rope(seq_len, device)
            if _module._freqs_cis_cache is not previous and previous.numel():
                _replaced.append(previous)
            return table

        rope_freqs._keeps_tables = True
        rope_freqs._replaced = replaced
        module._rope_freqs = rope_freqs


def install(model, log=None):
    """Graph the text/caption encoders, the duration predictor and the context
    KV projection of ``model``.

    Returns the installed wrappers (for statistics and tests).
    """
    _keep_rotary_tables(model)
    wrappers = {}
    if hasattr(model, 'project_context'):
        # Irodori-TTS v5: bucketed text encoder, duration SwiGLU blocks, and 12-layer static KV projections.
        if hasattr(model, '_encode_text_bucketed'):
            text_wrap = GraphedCall(model._encode_text_bucketed, 'v5_text_encoder', max_graphs=8, log=log)
            model._encode_text_bucketed = text_wrap
            wrappers['text_encoder'] = text_wrap
        predictor = getattr(model, 'duration_predictor', None)
        if predictor is not None and hasattr(predictor, '_encode_duration_tokens'):
            dp_wrap = GraphedCall(predictor._encode_duration_tokens, 'v5_duration_tokens', max_graphs=8, log=log)
            predictor._encode_duration_tokens = dp_wrap
            wrappers['duration_predictor'] = dp_wrap
            if hasattr(predictor, 'sum_token_frames') and hasattr(predictor, '_frames'):
                tail_wrap = _install_v5_duration_tail(predictor, log=log)
                if tail_wrap is not None:
                    wrappers['duration_tail'] = tail_wrap
        if hasattr(model, '_project_context_static'):
            kv_wrap = GraphedCall(model._project_context_static, 'v5_context_kv', max_graphs=16, log=log)
            model._project_context_static = kv_wrap
            prefix_kv_wrap = _install_v5_continuation_project_context(model, kv_wrap, log=log)
            wrappers['context_kv'] = kv_wrap
            if prefix_kv_wrap is not None:
                wrappers['prefix_kv'] = prefix_kv_wrap
        if hasattr(model, 'encode_prefix') and hasattr(model, 'prefix_encoder'):
            prefix_wrap = _install_v5_prefix_encoder(model, log=log)
            if prefix_wrap is not None:
                wrappers['prefix_encoder'] = prefix_wrap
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
