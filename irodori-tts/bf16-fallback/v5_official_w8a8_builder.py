"""本家の W8A8（目盛りの無い int8-dynamic）から v5 の plan 用の ONNX を作る入口。

    v5_official_w8a8_builder.py <v5_fp16_builder.py など> <その引数...>

同梱の目盛りを渡し、DiT の外の INT8 を BF16 に戻してから、指定のビルダーをそのまま動かす。ビルダー本体を書き換えると、
その中身が鍵に入っているほかのモデルの plan まで作り直しになるので、別の入口にしている。
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPT_DIR), str(SCRIPT_DIR.parent / "wrapper")]


def main() -> None:
    import int8_builder
    import v5_builder
    import v5_w8a8

    v5_builder._ensure_paths()
    from irodori_tts_v5.inference_runtime import InferenceRuntime

    payload, bundled = v5_w8a8.quantization_payload(os.environ["IRODORI_CHECKPOINT"])
    if not bundled:
        raise RuntimeError("同梱の活性の目盛りに合う W8A8 ではありません")
    int8_builder._checkpoint_payload = lambda: payload
    load = InferenceRuntime.from_key.__func__

    def from_key(cls, key):
        runtime = load(cls, key)
        v5_w8a8.restore(runtime.model)
        return runtime

    InferenceRuntime.from_key = classmethod(from_key)
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
