"""Keep the resident TensorRT engine's VRAM to what it actually uses.

The PyTorch model is loaded whole, but with the TensorRT backend most of it
never runs on the GPU:

- DiT blocks: TensorRT runs them; PyTorch only projects the context K/V
  (``wk_*``/``wv_*``/``k_norm``).  The rest duplicates the plan's weights.
- codec decoder: replaced by the TensorRT codec; kept only as a fallback.
- speaker encoder: used only for user-supplied reference audio.

Unused weights move to CPU RAM (nothing is dropped, nothing is recomputed in
another precision, so outputs stay bit-identical).  torchao INT4 weights (v4-Large
INT4) move the same way; they are left out of ``repack`` (their data_ptr() is 0).  The two occasional users
move their module back to the GPU for the call.  Cached allocator blocks are
returned to the driver once the engine has been idle for a few seconds, so a
game started next to the editor can use them; back-to-back synthesis keeps
the cache and its speed.
"""
from __future__ import annotations
from pathlib import Path

import gc
import os
import sys
import threading
import time

import torch

# Used by build_context_kv_cache / project_context (JointAttention).
KV_PROJECTION = frozenset({"wk_text", "wv_text", "wk_speaker", "wv_speaker",
                           "wk_caption", "wv_caption", "k_norm",
                           # blockwise の prefix の K/V（tts_cli._PrefixToCaption で plan に渡す）
                           "wk_prefix", "wv_prefix",
                           # v5 の Voice / Style / Prefix の K/V
                           "wk_voice", "wv_voice", "wk_style", "wv_style",
                           "wk_latent", "wv_latent"})
# Top-level DiT modules that only the TensorRT plan runs.
PLAN_ONLY = ("cond_module", "delta_cond_module", "in_proj", "out_norm", "out_proj")


def _is_plain(tensor):
    """素の torch.Tensor か。torchao の量子化テンソルなどのサブクラスは data_ptr() が 0 になる。"""
    return type(tensor.data) is torch.Tensor


def has_quantized_weights_outside_plan(model):
    """TensorRT の plan だけが使う DiT の Linear 以外に、torchao の量子化テンソルがあるか。

    W8A8 の Blockwise Small は DiT の Linear だけが INT8 で、PyTorch 側は素の BF16 のまま
    （CUDA Graph を使っても VRAM は増えない）。v4-Large INT4 はテキストエンコーダなども量子化されている。
    """
    for block in model.blocks:
        plan_only = {id(p) for name, child in block.named_children()
                     for sub, mod in ([(n, c) for n, c in child.named_children() if n not in KV_PROJECTION]
                                      if name == "attention" else [("", child)])
                     for p in mod.parameters()}
        if any(not _is_plain(p) and id(p) not in plan_only for p in block.parameters()):
            return True
    blocks = {id(p) for p in model.blocks.parameters()}
    return any(not _is_plain(p) for p in model.parameters() if id(p) not in blocks)


def _param_bytes(param):
    if _is_plain(param):
        return param.numel() * param.element_size()
    # torchao INT4/INT8 など。見かけの要素数ではなく、実際に持っているテンソルの大きさで数える
    data = param.data
    try:
        names, _ = data.__tensor_flatten__()
    except (AttributeError, TypeError):
        return 0
    return sum(getattr(data, name).numel() * getattr(data, name).element_size() for name in names)


def _move(module, device):
    """module.to(device)。torchao の量子化テンソルは inference_mode の中では .to() できないので外す。

    合成は inference_mode で走り、その中で参照音声用の speaker_encoder や codec を GPU に戻す。
    素の Tensor は inference_mode(False) の中で動かしても結果は同じ。
    """
    with torch.inference_mode(False):
        module.to(device)
        if str(device) == "cpu":
            # weight_norm の計算結果（パラメータではない weight）は .to() で動かず GPU に残る。
            # 値は呼ぶたびに作り直されるので、一緒に出してよい（v5 の予備のデコーダで約 126MB）
            for child in module.modules():
                weight = vars(child).get("weight")
                if isinstance(weight, torch.Tensor) and weight.is_cuda:
                    child.weight = weight.to("cpu")
        return module


def _size(module):
    return sum(_param_bytes(p) for p in module.parameters())


def _discard(module):
    """module の重みを捨てる（形は残すので、呼ぶと空のテンソルで失敗する）。"""
    for name, param in list(module.named_parameters(recurse=False)):
        if param is None:
            continue
        if _is_plain(param):
            param.data = torch.empty(0, dtype=param.dtype, device="cpu")
        else:
            # torchao の量子化テンソル（Int8Tensor 等）は param.data 差し替えだと内部の CUDA バッファが
            # 残る場合があるため、パラメータ自体を空の CPU Parameter に置き換えて確実に解放する。
            module._parameters[name] = torch.nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device="cpu"), requires_grad=False
            )
    for child in module.children():
        _discard(child)


def offload_plan_weights(model, discard=True):
    """DiT weights that the TensorRT plan already holds leave the GPU.

    discard=True（既定）: 捨てる。TRT の合成は plan だけが DiT を計算し、PyTorch の DiT 本体は
    呼ばれない（plan に入れられない入力は Adapter が ValueError にする）ので、CPU の RAM にも残さない
    （約 0.6GB）。discard=False: 従来どおり CPU の RAM に退避する（IRODORI_TRT_KEEP_PLAN_WEIGHTS=1）。
    """
    release = _discard if discard else (lambda module: _move(module, "cpu"))
    moved = 0
    first = next(model.parameters())  # model.device follows the first parameter
    for block in model.blocks:
        for name, child in block.named_children():
            children = ([c for n, c in child.named_children() if n not in KV_PROJECTION]
                        if name == "attention" else [child])
            for module in children:
                moved += _size(module)
                release(module)
    for name in PLAN_ONLY:
        module = getattr(model, name, None)
        if module is not None and all(p is not first for p in module.parameters()):
            moved += _size(module)
            release(module)
    return moved


class OnDemand:
    """Keep ``module`` on the CPU and move it to ``device`` around ``fn`` calls."""

    def __init__(self, module, fn, device):
        self.module, self.fn, self.device = module, fn, device

    def __call__(self, *args, **kwargs):
        _move(self.module, self.device)
        try:
            return self.fn(*args, **kwargs)
        finally:
            _move(self.module, "cpu")


def park_on_demand(module, device):
    """Move ``module`` to CPU; calling it brings it to ``device`` for the call."""
    moved = _size(module)
    # Instance attribute: nn.Module.__call__ dispatches to it.
    module.forward = OnDemand(module, module.forward, device)
    _move(module, "cpu")
    return moved


class _Swapped:
    """module の重みを CPU（pinned の連続バッファ）に置き、使うときだけ 1 回の転送で GPU に載せる。

    OnDemand の module.to() は戻すたびに CPU 側を作り直すが、こちらは CPU のコピーを持ち続け、
    戻すときは param.data を差し替えるだけにする（GPU→CPU のコピーが要らない）。
    """

    def __init__(self, modules, device):
        self.device = device
        self.params = [p for m in modules for p in m.parameters() if _is_plain(p)]
        self.host = []
        self._flat_host = None
        self._slices = []
        raw_bytes = sum(p.numel() * p.element_size() for p in self.params)
        total_bytes = sum((p.numel() * p.element_size() + 255) & ~255 for p in self.params)
        self.bytes = raw_bytes
        if not self.params or total_bytes == 0:
            return
        flat = torch.empty(total_bytes, dtype=torch.uint8, device="cpu")
        try:
            flat = flat.pin_memory()
        except RuntimeError:
            pass
        offset = 0
        for p in self.params:
            nbytes = p.numel() * p.element_size()
            aligned = (nbytes + 255) & ~255
            view = flat[offset : offset + nbytes].view(p.dtype).view(p.shape)
            view.copy_(p.data.cpu())
            self.host.append(view)
            self._slices.append((offset, nbytes, p.dtype, p.shape))
            p.data = view
            offset += aligned
        self._flat_host = flat

    def __enter__(self):
        if self._flat_host is None:
            return
        flat_gpu = self._flat_host.to(self.device, non_blocking=True)
        for p, (offset, nbytes, dtype, shape) in zip(self.params, self._slices):
            p.data = flat_gpu[offset : offset + nbytes].view(dtype).view(shape)

    def __exit__(self, *exc):
        for p, h in zip(self.params, self.host):
            p.data = h


def park_speaker_encoder(model, device):
    """v5 の話者エンコーダ（約115MB）を、参照音声を読む行のあいだだけ GPU に載せる（約10ms）。

    話者ファイル（埋め込み）と話者なしの行では使わない。
    """
    encoder = getattr(model, "speaker_encoder", None)
    if encoder is None:
        return 0
    swap = _Swapped([encoder], device)
    original = encoder.forward

    def forward(*args, **kwargs):
        with swap:
            return original(*args, **kwargs)

    encoder.forward = forward
    return swap.bytes


def park_prefix_encoder(model, device):
    """blockwise / v5 の prefix エンコーダ（約115MB）を、prefix を encode するときだけ GPU に載せる。

    入力が直前の行の生成結果なので出力はキャッシュできない。続き生成の行だけ載せ替えが入る。
    """
    encoder = getattr(model, "latent_prefix_encoder", None) or getattr(model, "prefix_encoder", None)
    if encoder is None:
        return 0
    swap = _Swapped([encoder], device)
    original = encoder.forward

    def forward(*args, **kwargs):
        with swap:
            return original(*args, **kwargs)

    encoder.forward = forward
    return swap.bytes


def park_kv_projection(model, device):
    """文脈 K/V の射影（TRT 経路の PyTorch 側に残る DiT の wk/wv/k_norm、約 150MB）を、
    build_context_kv_cache / project_context のあいだだけ GPU に載せる。毎行 1 回呼ばれる。"""
    modules = [m for block in model.blocks for name, m in block.attention.named_children()
               if name in KV_PROJECTION]
    swap = _Swapped(modules, device)
    method_name = "project_context" if hasattr(model, "project_context") else "build_context_kv_cache"
    original = getattr(model, method_name)

    def wrapped(*args, **kwargs):
        with swap:
            return original(*args, **kwargs)

    setattr(model, method_name, wrapped)
    return swap.bytes


class ScratchArena:
    """DiT の plan と codec の plan が同じ場所を順番に使う作業領域。

    別々に確保すると、DiT の分（v5 で 262MB）がデコード中も残り、返した場所に小さなテンソルが
    入って次は新しい塊になる（予約だけで約 0.5GB 増えていた）。2 つは同じ stream で順に走るので
    分け合える。持ったままにし、待機に入ったら IdleRelease が drop() で返す。
    """

    def __init__(self):
        self.buffer = None

    def take(self, size):
        if self.buffer is None or self.buffer.numel() < size:
            self.buffer = None
            self.buffer = torch.empty(size, device="cuda", dtype=torch.uint8)
        return self.buffer

    def drop(self):
        self.buffer = None


def share_scratch(dit_engine, codec_engine=None):
    """v5 の DiT と TensorRT の codec の作業領域を 1 つにまとめる。返り値は ScratchArena。

    trt_codec.py は codec plan の鍵に入る（変えると全員の plan が作り直しになる）ので、
    インスタンスの class を差し替える。24kHz のボコーダは自分の作業領域を持つので触らない。
    """
    from trt_codec import CodecEngine

    arena = dit_engine.arena = ScratchArena()
    if type(codec_engine) is not CodecEngine:
        return arena

    class SharedCodecEngine(CodecEngine):
        def __call__(self, latent):  # CodecEngine.__call__ と同じ。違うのは作業領域の出どころだけ
            latent = latent.to(device="cuda", dtype=torch.float16).contiguous()
            context = self.context
            if not context.set_input_shape("latent", tuple(latent.shape)):
                raise ValueError(f"latent shape {tuple(latent.shape)} outside codec profile")
            audio = torch.empty(tuple(context.get_tensor_shape("audio")), device="cuda", dtype=torch.float16)
            scratch = arena.take(max(1, int(context.update_device_memory_size_for_shapes())))
            context.set_device_memory(scratch.data_ptr(), scratch.numel())
            context.set_tensor_address("latent", latent.data_ptr())
            context.set_tensor_address("audio", audio.data_ptr())
            if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
                raise RuntimeError("TensorRT codec execution failed")
            return audio

    codec_engine.__class__ = SharedCodecEngine
    return arena


DIT_SCRATCH_BYTES = 262 << 20  # v5 の DiT の作業領域。行の長さによらず同じ


def codec_window(engine):
    """v5 で、1 回にデコードするフレーム数。余白（前後 10）込みで DiT の作業領域に収まる長さにする。

    フル版は 1 フレーム約 1.4MB なので 160（6.4秒）、収まる蒸留版は 300（12秒）。どちらも一度にデコード
    した音とビット一致する。24kHz のボコーダは自分の作業領域を持ち、余白 10 では音が少し変わるので 300。
    """
    from trt_codec import CodecEngine

    if type(engine) is not CodecEngine or not engine.context.set_input_shape("latent", (1, 320, 32)):
        return 300
    return 300 if int(engine.context.update_device_memory_size_for_shapes()) <= DIT_SCRATCH_BYTES else 160


def host_token_embedding(model):
    """v5 の読み上げ文のエンコーダの、文字の表（102,414 語 × 768、bf16 で 150MB）を CPU に置く。

    1 行で引くのは数十〜数百行ぶんなので、CPU で引いて結果だけ GPU に送る（値は同じ）。CUDA Graph は
    引いた結果を入力として受け取る。返り値は GPU から外した bytes。
    """
    embedding = model.pretrained_text_backbone.backbone.get_input_embeddings()
    if type(embedding) is not torch.nn.Embedding or not embedding.weight.is_cuda:
        return 0
    table = embedding.weight.data.cpu()
    # model.device はこの重みで決まるので、空のまま GPU に残す
    embedding.weight.data = torch.empty(0, dtype=table.dtype, device=embedding.weight.device)
    current = []
    embedding.forward = lambda _ids: current[0]
    graphed = model._encode_text_bucketed
    is_graph = hasattr(graphed, "fn")
    original = graphed.fn if is_graph else graphed

    def encode(ids, mask, vectors):
        current[:] = [vectors]
        try:
            return original(ids, mask)
        finally:
            current.clear()

    if is_graph:
        graphed.fn = encode
    run = graphed if is_graph else encode
    model._encode_text_bucketed = lambda ids, mask: run(
        ids, mask, torch.nn.functional.embedding(ids.cpu(), table).to(ids.device))
    return table.numel() * table.element_size()


def _park_pretrained_backbone(model, attr, device):
    wrapper = getattr(model, attr, None)
    if wrapper is None:
        return 0
    moved = _size(wrapper)
    # model.device / model.dtype は最初のパラメータで決まり、本体が最初に登録されていることがある。
    # CPU の fp32 に替えると全体が fp32 と見なされるので、登録順を最後に回す。
    if attr in model._modules:
        model._modules[attr] = model._modules.pop(attr)
    with torch.inference_mode(False):
        wrapper.to("cpu", torch.float32)
        if os.environ.get("IRODORI_TEXT_ON_CPU") == "int8":  # 実験: Linear だけ動的 INT8
            torch.ao.quantization.quantize_dynamic(wrapper.backbone, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    original = wrapper.forward

    def forward(input_ids, mask):
        length = max(int(mask.sum(dim=-1).max().item()), 1)
        ids_cpu, mask_cpu = input_ids[:, :length].cpu(), mask[:, :length].cpu()
        with torch.inference_mode():
            state = original(ids_cpu, mask_cpu)
        state = state.to(device=device, non_blocking=False)
        pad = input_ids.shape[1] - length
        if pad:
            state = torch.nn.functional.pad(state, (0, 0, 0, pad))
        return state

    wrapper.forward = forward
    return moved


def park_text_backbone(model, device):
    """テキストエンコーダの本体（ModernBERT 310M、bf16 で約 0.6GB）を CPU の fp32 で動かす。

    省VRAM 用。プロジェクタ以降（小さい）は GPU のまま。トークナイザは 256 トークン固定で
    詰めるので、CPU では有効な長さまで切って計算し、元の長さにゼロで戻す（右詰めの padding は
    有効な位置に影響しないので同じ値）。fp32 なので GPU の bf16 とはビット一致しない
    （bf16 の CPU は fp32 の 4〜8 倍遅い）。短い 1 行で GPU より +70〜90ms 前後、長文ほど差が広がる。
    返り値は GPU から外した bytes（無ければ 0）。
    """
    return _park_pretrained_backbone(model, "pretrained_text_backbone", device)


def park_caption_backbone(model, device):
    """v5 のキャプションエンコーダ本体（ModernBERT 310M、bf16 で約 0.6GB）を CPU の fp32 で動かす。"""
    return _park_pretrained_backbone(model, "pretrained_caption_backbone", device)


def park_caption_backbone_swapped(model, device):
    """v5 のキャプション専用 ModernBERT（bf16 で約 0.6GB）を pinned CPU メモリに退避し、
    未キャッシュのキャプションを符号化する瞬間だけ GPU BF16 に載せる（出力はビット一致）。

    キャプション無しの合成やキャッシュヒット時は転送すら走らず、常駐 VRAM を約 620MB 削減する。
    """
    wrapper = getattr(model, "pretrained_caption_backbone", None)
    if wrapper is None:
        return 0
    if "pretrained_caption_backbone" in model._modules:
        model._modules["pretrained_caption_backbone"] = model._modules.pop(
            "pretrained_caption_backbone"
        )
    swap = _Swapped([wrapper], device)
    original = wrapper.forward

    def forward(*args, **kwargs):
        with swap:
            return original(*args, **kwargs)

    wrapper.forward = forward
    return swap.bytes


def make_unloadable(eng, plan_path, make_context):
    """TensorRT の Engine / CodecEngine を、unload() で plan ごと解放し、次に使うとき読み直せるようにする。

    run_engine.py は plan のキャッシュの identity に入るので触らず、インスタンスの class を差し替える。
    engine / context は遅延読み込みのプロパティにして、解放後に触っても自動で読み直す。
    返り値の unload() は、使っていないときに呼ぶ（合成中は IdleRelease が busy で止める）。
    """
    cls = type(eng)

    def getter(name):
        def get(self):
            if self.__dict__.get("_" + name) is None:
                self._reload()
            return self.__dict__["_" + name]
        return get

    def reload(self):
        t0 = time.perf_counter()
        self.__dict__["_engine"] = self.runtime.deserialize_cuda_engine(Path(plan_path).read_bytes())
        self.__dict__["_context"] = make_context(self.__dict__["_engine"])
        self.reloads = getattr(self, "reloads", 0) + 1
        self.reload_ms = (time.perf_counter() - t0) * 1000

    sub = type("Unloadable" + cls.__name__, (cls,), {
        "engine": property(getter("engine"), lambda self, v: self.__dict__.__setitem__("_engine", v)),
        "context": property(getter("context"), lambda self, v: self.__dict__.__setitem__("_context", v)),
        "_reload": reload,
    })
    eng.__dict__["_engine"] = eng.__dict__.pop("engine")
    eng.__dict__["_context"] = eng.__dict__.pop("context")
    eng.__class__ = sub

    def unload():
        if eng.__dict__.get("_engine") is None:
            return 0
        eng.__dict__["_context"] = None
        eng.__dict__["_engine"] = None
        if hasattr(eng, "drop_buffers"):
            eng.drop_buffers()
        elif hasattr(eng, "outputs"):
            eng.outputs = {}
        return 1

    return unload


# 速度優先（設定 keep_vram）のとき、最後の合成からこの秒数は VRAM を返さない。返すと次の行が確保し直しで
# 5〜15ms 遅れる（RTX 3060）。持っておく量は 24kHz のボコーダで約 0.2GB、フル版で 0.5〜1.2GB。
KEEP_VRAM_SECONDS = 600.0


def idle_delay(low_vram, keep_vram=None):
    """使っていない VRAM を返すまでの秒数。省VRAM が優先。keep_vram の省略時は IRODORI_KEEP_VRAM。"""
    if low_vram:
        return 1.0
    if keep_vram is None:
        keep_vram = os.environ.get("IRODORI_KEEP_VRAM") == "1"
    return KEEP_VRAM_SECONDS if keep_vram else 5.0


# 合成のあと、確保したまま使っていない VRAM がこれより多ければ、待機を待たずに返す（IdleRelease.trim）。
# ふつうの行は約 100MB。CUDA Graph を記録した行や参照音声の行は約 0.5GB 残す。
EXCESS_BYTES = 256 << 20


class IdleRelease:
    """Return cached CUDA blocks to the driver after ``delay`` idle seconds."""

    def __init__(self, lock, delay=5.0, log=None, unload=None, unload_after=None, on_release=None):
        self.lock, self.delay = lock, delay
        self.on_release = on_release  # VRAM を返す直前に呼ぶ（持ったままの作業領域を手放す）
        self._trimmed = False
        self.excess = EXCESS_BYTES
        # 待機が unload_after 秒続いたら unload() を呼ぶ（TensorRT の plan の解放など）
        self.unload, self.unload_after, self._unload_timer = unload, unload_after, None
        self._idle_timer = None
        self._closed = False
        self.log = log or (lambda message: print(message, file=sys.stderr, flush=True))
        self.last = time.monotonic()
        self.pending = False
        self.releases = 0
        self._guard = threading.Lock()

    def close(self):
        """Cancel pending timers and release unload callbacks."""
        with self._guard:
            self._closed = True
            self.pending = False
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            if self._unload_timer is not None:
                self._unload_timer.cancel()
                self._unload_timer = None
            self.unload = None
            self.on_release = None

    def set_delay(self, delay):
        """Change the idle time; a release already waiting is re-timed from the last use."""
        with self._guard:
            self.delay = delay
            if self._closed or not self.pending or self._idle_timer is None:
                return
            self._idle_timer.cancel()
            timer = threading.Timer(max(0.0, self.last + delay - time.monotonic()), self._fire)
            timer.daemon = True
            self._idle_timer = timer
            timer.start()

    def trim(self):
        """1 行の合成のあと（lock を持ったまま）に呼ぶ。使っていない分が多ければ返し、返したら True。

        返した次の行でもまた多ければ、毎行必要な量なので（参照音声の行の透かしなど）返さない。返すと
        次の行が確保し直しで約 15ms 遅れる。速度優先（keep_vram）でも返さない。
        """
        if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() <= self.excess:
            self._trimmed = False
            return False
        if self._trimmed or self.delay >= KEEP_VRAM_SECONDS:
            return False
        torch.cuda.empty_cache()
        self._trimmed = True
        return True

    def _unload_now(self):
        with self._guard:
            if self._closed or self.unload is None:
                return
            unload = self.unload
        if not self.lock.acquire(timeout=0):
            return
        try:
            torch.cuda.synchronize()
            unload()
            gc.collect()
            torch.cuda.empty_cache()
        finally:
            self.lock.release()

    def touch(self):
        """Call after each synthesis; (re)arms the idle timer."""
        with self._guard:
            if self._closed:
                return
            if self.unload is not None and self.unload_after:
                if self._unload_timer is not None:
                    self._unload_timer.cancel()
                self._unload_timer = threading.Timer(self.unload_after, self._unload_now)
                self._unload_timer.daemon = True
                self._unload_timer.start()
            self.last = time.monotonic()
            if self.pending:
                return
            self.pending = True
            timer = threading.Timer(self.delay, self._fire)
            timer.daemon = True
            self._idle_timer = timer
            timer.start()

    def _fire(self):
        with self._guard:
            if self._closed:
                self.pending = False
                return
            wait = self.last + self.delay - time.monotonic()
            if wait > 0.05:  # used again meanwhile: wait for the new idle period
                timer = threading.Timer(wait, self._fire)
                timer.daemon = True
                self._idle_timer = timer
                timer.start()
                return
            self.pending = False
            self._idle_timer = None
        # Never release while a synthesis is running.
        if not self.lock.acquire(timeout=0):
            self.touch()
            return
        try:
            torch.cuda.synchronize()
            on_release = self.on_release
            if on_release is not None:
                on_release()
            torch.cuda.empty_cache()
            self.releases += 1
        finally:
            self.lock.release()


def text_on_cpu_enabled(low_vram):
    """省VRAM のときテキストエンコーダを CPU に置く。IRODORI_TEXT_ON_CPU=0/1 で上書き。"""
    return os.environ.get("IRODORI_TEXT_ON_CPU", "1" if low_vram else "0") in ("1", "int8")


# 省VRAM で、待機がこの秒数続いたら TensorRT の plan（DiT・codec）を解放する。次の合成の最初の 1 行が
# 約 1 秒遅れる（plan の読み直し）。編集中の短い間隔の合成では解放されず、席を離れたりゲームを
# 始めたりしたときに VRAM が約 1.2GB → 0.3GB になる。IRODORI_UNLOAD_AFTER で上書き（0 で無効）。
UNLOAD_AFTER_SECONDS = 30.0


def low_vram_flag(name, low_vram):
    """省VRAM のとき既定でオンの部品。環境変数 name=0/1 で上書き。"""
    return os.environ.get(name, "1" if low_vram else "0") == "1"


def unload_after_seconds(low_vram):
    return float(os.environ.get("IRODORI_UNLOAD_AFTER", str(UNLOAD_AFTER_SECONDS) if low_vram else "0"))


def install(backend, log=None, text_on_cpu=False, prefix_on_demand=False, kv_on_demand=False,
            unloadable_plans=False):
    """Apply to a TrtBackend.  Returns the bytes moved off the GPU."""
    runtime = backend.runtime
    model = runtime.model
    device = next(model.parameters()).device
    moved = offload_plan_weights(model, discard=os.environ.get("IRODORI_TRT_KEEP_PLAN_WEIGHTS") != "1")
    if text_on_cpu:
        moved += park_text_backbone(model, device)
        if getattr(backend, "generation", "v4") == "v5":
            moved += park_caption_backbone(model, device)
    elif (
        getattr(backend, "generation", "v4") == "v5"
        and os.environ.get("IRODORI_CAPTION_ON_GPU", "0") != "1"
    ):
        moved += park_caption_backbone_swapped(model, device)
    if getattr(backend, "generation", "v4") == "v5":
        backend.arena = share_scratch(backend.engine, getattr(backend.codec, "engine", None))
        if not text_on_cpu:
            moved += host_token_embedding(model)
    if prefix_on_demand:
        moved += park_prefix_encoder(model, device)
    if kv_on_demand:
        moved += park_kv_projection(model, device)
    if getattr(model, "speaker_encoder", None) is not None:
        moved += park_on_demand(model.speaker_encoder, device)
    if backend.codec is not None:
        # The TensorRT codec's PyTorch fallback brings the decoder back.
        decoder = runtime.codec.model.decoder
        moved += _size(decoder)
        _move(decoder, "cpu")
        backend.codec.fallback = OnDemand(decoder, backend.codec.fallback, device)
    if unloadable_plans:
        import tensorrt as trt
        is_v5 = getattr(backend, "generation", "v4") == "v5"
        make_dit_ctx = (
            (lambda e: e.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED))
            if is_v5
            else (lambda e: e.create_execution_context())
        )
        unloaders = [make_unloadable(backend.engine, backend.plan_path, make_dit_ctx)]
        if backend.codec is not None:
            codec_engine = backend.codec.engine
            unloaders.append(make_unloadable(
                codec_engine, backend.codec_plan_path,
                lambda e: e.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)))
        backend.unload_plans = lambda: [u() for u in unloaders]
    repack(model, runtime.codec.model)
    return moved


# CUDA 版の v5 が 1 行の合成で使う作業領域。55 秒の行の DiT と、260 フレームのデコードがちょうど収まる。
WORK_BYTES = 320 << 20


def reserve_block(size=WORK_BYTES):
    """作業領域を 1 つの塊で確保して、PyTorch に空きとして持たせる。行の初めに呼ぶ。

    以後の確保はこの塊の中から切り出される。これをしないと、長さの違う行が来るたびに大きさの違う塊が
    増え、使う量は 0.5GB ほどでも予約は 1.4GB まで膨らむ。塊が残っていれば何も起きない。
    """
    torch.empty(size, device="cuda", dtype=torch.uint8)


def _cuda_storages(*roots):
    """roots（モジュール・テンソル・それを持つ物）が GPU に持つ storage。同じ場所を指すものは 1 つ。"""
    found, seen, stack = {}, set(), list(roots)
    while stack:
        item = stack.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, torch.Tensor):
            data = item.data
            if not _is_plain(item):  # torchao の量子化テンソルは中身のテンソルを見る
                try:
                    stack.extend(getattr(data, name) for name in data.__tensor_flatten__()[0])
                except (AttributeError, TypeError):
                    pass
            elif data.is_cuda and data.numel():
                storage = data.untyped_storage()
                found.setdefault(storage.data_ptr(), storage)
        elif isinstance(item, torch.nn.Module):
            for module in item.modules():
                stack.extend((*module._parameters.values(), *module._buffers.values()))
                stack.extend(v for v in vars(module).values() if isinstance(v, torch.Tensor))
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
        elif type(item).__module__ in ("velocity_graphs", "triton_v5", "codec_fp16", "triton_codec",
                                         "triton_fast_decoder", "stream_decode"):
            stack.extend(vars(item).values())
    return list(found.values())


def repack_storages(*roots):
    """GPU に残る重みを詰め直し、読み込みのときにできたすき間を driver に返す（CUDA 版用）。

    FP16 の重みを作り直すあいだに元の BF16・FP32 の重みと混ざって並び、塊の一部だけが使われたままに
    なる（v5 で約 1.3GB。empty_cache では返らない）。repack と違い、storage ごと外して入れ直すので、
    1 枚の重みの一部を指すテンソルもそのまま使える。値は変わらない。CUDA Graph は記録したときの場所を
    読むので、記録より前に呼ぶ。
    """
    gc.collect()  # 入れ替えた元のデコーダは循環参照を持ち、待つと重み（約 0.2GB）が残る
    storages = _cuda_storages(*roots)
    with torch.inference_mode(False):
        torch.cuda.synchronize()
        host = [storage.cpu() for storage in storages]
        for storage in storages:
            storage.resize_(0)
        torch.cuda.empty_cache()
        for storage, data in zip(storages, host):
            storage.resize_(data.nbytes())
            storage.copy_(data)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def repack(*modules):
    """Re-allocate the GPU-resident weights contiguously.

    Loading interleaves weights with temporaries, and the offload above leaves
    holes; a segment is only returned to the driver when it is entirely free.
    Round-tripping the remaining weights through the CPU (same values) lets
    ``empty_cache`` return every loading-time segment.
    """
    tensors = {}
    for module in modules:
        for tensor in (*module.parameters(), *module.buffers()):
            # 量子化テンソルは data_ptr() が全部 0 で1つにまとめられてしまうので、詰め直さない
            if tensor.is_cuda and _is_plain(tensor):
                tensors.setdefault(tensor.data_ptr(), []).append(tensor)
    # Only whole-storage tensors; a view would be split from its base.
    for group in tensors.values():
        data = group[0].data
        if data.storage_offset() or data.untyped_storage().nbytes() != data.nbytes:
            torch.cuda.empty_cache()
            return
    host = {ptr: group[0].data.to("cpu") for ptr, group in tensors.items()}
    for group in tensors.values():
        for tensor in group:
            tensor.data = torch.empty(0, device=tensor.device, dtype=tensor.dtype)
    torch.cuda.empty_cache()
    for ptr, group in tensors.items():
        data = host[ptr].to(group[0].device)
        for tensor in group:  # tied tensors stay tied
            tensor.data = data
    torch.cuda.empty_cache()
