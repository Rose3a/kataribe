"""契約テスト: セリフ設定の「基本の話者＋追加話者」を保存した話者は、合成時と同じ埋め込みになる。"""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wrapper"))
import editor_engine  # noqa: E402
from tts_cli import IrodoriTTS, SpeakerCassette, mix_line_speakers  # noqa: E402


def embedding(seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((1, 16, 768), generator=generator).to(torch.bfloat16)


class LineMixSaveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        from safetensors.torch import save_file
        for index, name in enumerate(("ドラキナ", "hana", "verina")):
            save_file({"speaker_embedding": embedding(index)},
                      str(self.root / f"{name}.speaker.safetensors"))

    def tearDown(self):
        self.tmp.cleanup()

    def cassette(self):
        return SpeakerCassette([self.root], preferred_dim=768)

    def synthesized_embedding(self, speaker, strength, additional):
        tts = IrodoriTTS.__new__(IrodoriTTS)
        tts.cassette = self.cassette()
        tts.default_speaker = speaker
        runtime = types.SimpleNamespace(model_cfg=types.SimpleNamespace(speaker_dim=768))
        tts.backend = types.SimpleNamespace(
            runtime=runtime,
            synthesize=Mock(return_value={"backend": "fake", "wall_s": 0.0, "audio_s": 1.0}))
        tts.synthesize(text="テスト", speaker=speaker, out_wav=Mock(),
                       speaker_strength=strength, additional_speakers=additional)
        return tts.backend.synthesize.call_args.args[0].ref_embed

    def adapter(self):
        adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
        adapter.id_to_name = {0: "", 1: "ドラキナ", 2: "hana", 3: "verina"}
        adapter._model_speaker_dim = lambda: 768
        adapter.refresh = lambda: None
        return adapter

    def test_mix_matches_what_synthesis_uses(self):
        additional = [("hana", 0.7), ("verina", 0.61)]
        expected = self.synthesized_embedding("ドラキナ", 0.56, additional)
        mixed = mix_line_speakers(self.cassette(), "ドラキナ", 0.56, additional, 768)
        self.assertEqual(mixed.dtype, expected.dtype)
        self.assertTrue(torch.equal(mixed, expected))

    def test_saved_speaker_sounds_the_same_at_strength_one(self):
        additional = [("hana", 0.7), ("verina", 0.61)]
        expected = self.synthesized_embedding("ドラキナ", 0.56, additional)
        with patch.object(editor_engine, "SPEAKER_DIR", self.root), \
             patch.object(editor_engine, "resolve_embed_dirs", lambda: [self.root]):
            result = self.adapter().line_mix_save({
                "name": "お気に入り", "speakerStyleId": 1, "speakerStrength": 0.56,
                "additionalSpeakers": [{"styleId": 2, "strength": 0.7},
                                       {"styleId": 3, "strength": 0.61}]})
        self.assertEqual(result["name"], "お気に入り")
        folder = self.root / editor_engine.LINE_MIX_FOLDER
        self.assertTrue((folder / "お気に入り.768.speaker.safetensors").exists())
        recipe = json.loads((folder / "お気に入り.line-mix.json").read_text(encoding="utf-8"))
        self.assertEqual(recipe["speaker"], "ドラキナ")
        self.assertEqual(recipe["additionalSpeakers"][1], {"speaker": "verina", "strength": 0.61})
        # 保存した話者を強度1・追加話者なしで使うと、合成に渡る値が1ビットも変わらない
        again = self.synthesized_embedding("お気に入り", 1.0, [])
        self.assertTrue(torch.equal(again.reshape(expected.shape), expected))

    def test_mix_save_accepts_japanese_names(self):
        payload = {"tokens": [[{"speaker": "hana", "strength": 1}]] + [[] for _ in range(15)]}
        with patch.object(editor_engine, "SPEAKER_DIR", self.root), \
             patch.object(editor_engine, "resolve_embed_dirs", lambda: [self.root]):
            adapter = self.adapter()
            adapter.mix_save({**payload, "name": "つくよみ_やわらか"})
            self.assertTrue(any((self.root / "つくよみ_やわらか").glob("*.speaker.safetensors")))
            for bad in ("", "a/b", "..", "a b", "x.768", "con", "あ" * 49, None):
                with self.assertRaisesRegex(ValueError, "名前に使えるのは"):
                    adapter.mix_save({**payload, "name": bad})

    def test_bad_names_and_duplicates_are_rejected(self):
        payload = {"speakerStyleId": 1, "speakerStrength": 0.5,
                   "additionalSpeakers": [{"styleId": 2, "strength": 0.5}]}
        with patch.object(editor_engine, "SPEAKER_DIR", self.root), \
             patch.object(editor_engine, "resolve_embed_dirs", lambda: [self.root]):
            adapter = self.adapter()
            for bad in ("", "a/b", "x.768", "CON", "あ" * 33):
                with self.assertRaises(ValueError):
                    adapter.line_mix_save({**payload, "name": bad})
            with self.assertRaisesRegex(ValueError, "もうあります"):
                adapter.line_mix_save({**payload, "name": "hana"})
            with self.assertRaises(ValueError):
                adapter.line_mix_save({**payload, "name": "ok", "additionalSpeakers": []})
            with self.assertRaises(ValueError):
                adapter.line_mix_save({**payload, "name": "ok", "additionalSpeakers": [
                    {"styleId": 1, "strength": 0.5}]})

    def test_soft_nn_mix_preserves_norm_and_gain_for_64_tokens(self):
        from safetensors.torch import save_file
        for idx, name in enumerate(("proto_a", "proto_b")):
            g = torch.Generator().manual_seed(100 + idx)
            t = torch.randn((64, 768), generator=g)
            t = t / t.norm(dim=-1, keepdim=True) * 30.0
            save_file({"speaker_embedding": t.to(torch.bfloat16)},
                      str(self.root / f"{name}.v5.speaker.safetensors"))
        cassette = SpeakerCassette([self.root], preferred_dim=768, preferred_generation="v5")
        self.assertEqual(cassette.tokens_for("proto_a"), 64)
        self.assertEqual(cassette.tokens_for("ドラキナ"), 16)

        # 0.5 + 1.0 -> gain=1.0, L2 norm stays near 30 (not doubled)
        mixed_full = mix_line_speakers(cassette, "proto_a", 0.5, [("proto_b", 1.0)], 768)
        self.assertEqual(tuple(mixed_full.shape), (64, 768))
        norms_full = mixed_full.float().norm(dim=-1)
        self.assertTrue(torch.allclose(norms_full, torch.full_like(norms_full, 30.0), atol=0.6))

        # 0.5 + 0.5 -> gain=0.5, L2 norm stays near 15
        mixed_half = mix_line_speakers(cassette, "proto_a", 0.5, [("proto_b", 0.5)], 768)
        norms_half = mixed_half.float().norm(dim=-1)
        self.assertTrue(torch.allclose(norms_half, torch.full_like(norms_half, 15.0), atol=0.4))

        # 64-token + 16-token -> keeps 64 tokens with uniform norm across all rows
        mixed_hetero = mix_line_speakers(cassette, "ドラキナ", 1.0, [("proto_a", 1.0)], 768)
        self.assertEqual(tuple(mixed_hetero.shape), (64, 768))
        n_first = mixed_hetero[1:16].float().norm(dim=-1).mean().item()
        n_tail = mixed_hetero[16:].float().norm(dim=-1).mean().item()
        self.assertAlmostEqual(n_first, n_tail, delta=1.5)


if __name__ == "__main__":
    unittest.main()
