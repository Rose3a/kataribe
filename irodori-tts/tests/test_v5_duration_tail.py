"""時間予測の後処理（cuda_graphs._install_v5_duration_tail）が元の計算と同じ長さを出すか。

実物の v5 Small（HF キャッシュ）と CUDA があるときだけ動く。括弧・入れ子のタグ・閉じていないタグ・
長い文・2 行まとめ（長さ違いで右詰め）で、区切り（CPU で作る）が元（GPU）と完全に同じか、
長さの合計がほぼ同じか（行列の大きさが変わると bf16 の丸めが変わる）、使うフレーム数が同じかを見る。
"""
from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

import torch

BOX = Path(__file__).resolve().parents[2]
for p in (BOX / "irodori-tts" / "wrapper", BOX / "runtime" / "irodori-v5"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cuda_graphs  # noqa: E402

TEXTS = [
    "こんにちは。",
    "昨日の夜に買ったばかりのコーヒーメーカーなんだけど、今朝さっそく使ってみたら、めちゃくちゃ美味しかったんだよね。",
    "[笑い]そんなわけないでしょ。",
    "ちょっと待って[ため息]、またなの？[咳払い]",
    "<whisper>ないしょだよ</whisper>、誰にも言わないでね。",
    "<slow>ゆっくり<fast>はやく</fast>もどる</slow>。",
    "<fast>閉じていないタグ",
    "</slow>閉じるだけのタグ<emphasis>強く</emphasis>[笑]",
    "<soft><stress>重ねた</stress>タグ</soft><forceful>[叫び]</forceful>",
    "長い文を続けます。" * 22,
]


def _v5_checkpoint():
    hub = BOX / ".cache" / "huggingface" / "hub" / "models--Aratako--Irodori-TTS-v5-Small" / "snapshots"
    found = sorted(hub.glob("*/model.safetensors")) if hub.is_dir() else []
    return found[-1] if found else None


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
class DurationTailMatchesEagerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ck = _v5_checkpoint()
        if ck is None:
            raise unittest.SkipTest("Aratako/Irodori-TTS-v5-Small is not cached")
        os.environ.setdefault("HF_HOME", str(BOX / ".cache" / "huggingface"))
        from irodori_tts_v5.inference_runtime import InferenceRuntime, RuntimeKey
        from irodori_tts_v5.tokenizer import encode_strict

        cls.encode_strict = staticmethod(encode_strict)
        cls.rt = InferenceRuntime.from_key(RuntimeKey(
            checkpoint=str(ck), model_device="cuda", model_precision="bf16",
            codec_device="cuda", codec_precision="bf16"))
        cls.model = cls.rt.model
        cls.predictor = cls.model.duration_predictor
        cls.wrappers = cuda_graphs.install(cls.model, log=lambda m: None)
        cls.eager_frames = cls.predictor._frames._original

    @classmethod
    def tearDownClass(cls):
        for wrap in getattr(cls, "wrappers", {}).values():
            wrap.clear()

    def inputs(self, texts):
        model = self.model
        ids, mask = self.encode_strict(self.rt.tokenizer, texts, 256, "text")
        ids, mask = ids.cuda(), mask.cuda()
        rows = len(texts)
        state = model.encode_text(ids, mask)
        return dict(
            text_state=state, text_mask=mask, text_ids=ids,
            speaker_state=torch.zeros(rows, 1, model.cfg.speaker_dim, device="cuda", dtype=state.dtype),
            has_speaker=torch.zeros(rows, dtype=torch.bool, device="cuda"),
            voice_vec=torch.zeros(rows, model.cfg.caption_dim, device="cuda", dtype=state.dtype),
            style_vec=torch.zeros(rows, model.cfg.caption_dim, device="cuda", dtype=state.dtype),
        )

    def test_installed(self):
        self.assertIn("duration_tail", self.wrappers)

    def test_layout_on_cpu_matches_gpu(self):
        from irodori_tts_v5.duration_units import build_duration_token_layout
        p = self.predictor
        units = scopes = 0
        for text in TEXTS:
            ids, mask = self.encode_strict(self.rt.tokenizer, [text], 256, "text")
            gpu = p.token_layout(ids.cuda(), mask.cuda())
            cpu = build_duration_token_layout(
                ids, mask, bracket_codes=p.bracket_codes.cpu(),
                scope_open_ids=p.scope_open_ids.cpu(), scope_close_ids=p.scope_close_ids.cpu())
            for name in ("silent", "unit", "scope_source"):
                self.assertTrue(torch.equal(getattr(gpu, name).cpu(), getattr(cpu, name)), f"{name}: {text}")
            units = units + int((cpu.unit >= 0).any())
            scopes = scopes + int((cpu.scope_source >= 0).any())
        # 括弧の単位とタグの範囲を本当に通っていること
        self.assertGreaterEqual(units, 3)
        self.assertGreaterEqual(scopes, 3)

    def test_frames_match_eager(self):
        batches = [[t] for t in TEXTS] + [[TEXTS[1], TEXTS[5]], [TEXTS[0], TEXTS[9]]]
        worst = 0.0
        with torch.inference_mode():
            for texts in batches:
                kw = self.inputs(texts)
                ref_total, ref_tokens, ref_mask = self.eager_frames(**kw)
                total, tokens, mask = self.predictor._frames(**kw)
                self.assertTrue(torch.equal(ref_mask, mask))
                self.assertEqual(tuple(ref_tokens.shape), tuple(tokens.shape), texts)
                rel = float(((ref_total - total).abs() / ref_total.abs().clamp_min(1.0)).max())
                worst = max(worst, rel)
                self.assertLess(rel, 1e-2, f"{texts}: relative {rel:.2e}")
                tok = float((ref_tokens - tokens).abs().max() / ref_tokens.abs().max().clamp_min(1.0))
                self.assertLess(tok, 2e-2, f"{texts}: token frames relative {tok:.2e}")
                for a, b in zip(ref_total.tolist(), total.tolist()):
                    self.assertLessEqual(abs(round(a) - round(b)), 1, texts)
        print(f"\n[duration tail] worst relative difference of the total: {worst:.2e}")
        self.assertGreater(self.wrappers["duration_tail"].replays, 0)


if __name__ == "__main__":
    unittest.main()
