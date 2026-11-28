"""Shared setup for the Rust-vs-Python comparison scripts (same env as the editor's TRT engine)."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
# the kataribe folder: KATARIBE_HOME, else the nearest parent that holds irodori-tts/
BOX = Path(os.environ["KATARIBE_HOME"]) if os.environ.get("KATARIBE_HOME") else next(
    (p for p in HERE.parents if (p / "irodori-tts").is_dir()), HERE.parents[1])
# the checkpoint the plans are made from: KATARIBE_CKPT, else the default model (Blockwise W8A8)
CKPT = Path(os.environ["KATARIBE_CKPT"]) if os.environ.get("KATARIBE_CKPT") else (
    BOX / ".cache/huggingface/hub/models--rose3--Irodori-TTS-v4.1-Small-Blockwise/snapshots/"
    "4bf7635c28a4f0da34e011e0ef8990a748904304/w8a8/model.safetensors")
PLAN = BOX / ".cache/trt/638b83788e4bc84becf6f8cefafc2c809346af10f487a7ff1660d54b5c1e9a63/fallback_adaln.plan"
CODEC_PLAN = BOX / ".cache/trt-codec/88dbebc75e11f9c0ba1baa01f9f1f6d0a62fc22389c412d32de6ade46993bbe7/codec_fp16.plan"
SPEAKER = "tsukuyomi"

# Editor defaults for this model (voicevox_engine._sampling_settings, editor-settings.json)
SAMPLING = dict(num_steps=16, cfg_scale_text=3.0, cfg_scale_speaker=3.0, cfg_scale_caption=3.0,
                cfg_min_t=0.625, t_schedule_mode="sway", sway_coeff=-1.0)

LINES = [
    "こんにちは。",
    "今日はいい天気ですね。散歩にでも行きましょうか？",
    "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。何でも薄暗いじめじめした所でニャーニャー泣いていた事だけは記憶している。",
]


def setup_env():
    env = {
        "IRODORI_RUNTIME_DIR": str(BOX / "runtime"),
        "IRODORI_TRT_LAB_DIR": str(BOX / "runtime" / "trt-lab"),
        "IRODORI_CHECKPOINT": str(CKPT),
        "IRODORI_HF_HOME": str(BOX / ".cache" / "huggingface"),
        "HF_HOME": str(BOX / ".cache" / "huggingface"),
        "HF_HUB_OFFLINE": "1",
        "IRODORI_EMBED_DIR": str(BOX / "speakers"),
        "IRODORI_TRT_CODEC_PLAN": str(CODEC_PLAN),
        "IRODORI_SHOW_TOKENS": "0",
    }
    for k, v in env.items():
        os.environ.setdefault(k, v)
    wrapper = str(BOX / "irodori-tts" / "wrapper")
    if wrapper not in sys.path:
        sys.path.insert(0, wrapper)


def engine_text(text):
    """The text preprocessing voicevox_engine._synthesize applies before tts.synthesize."""
    from text_cleanup import clean_pasted_text
    from reading_dictionary import READING_DICTIONARY
    return READING_DICTIONARY.convert(clean_pasted_text(text, True))
