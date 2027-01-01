"""Unit and contract tests for Irodori-TTS v5 coexistence in kataribe."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

WRAPPER_DIR = Path(__file__).resolve().parents[1] / "wrapper"
if str(WRAPPER_DIR) not in sys.path:
    sys.path.insert(0, str(WRAPPER_DIR))

import editor_engine  # noqa: E402
import model_storage  # noqa: E402
import speaker_catalog  # noqa: E402
import text_cleanup  # noqa: E402
import token_split  # noqa: E402
import tts_cli  # noqa: E402
import voice_design  # noqa: E402
import voicevox_engine  # noqa: E402
import vram_trim  # noqa: E402
from reading_dictionary import ReadingDictionary, make_word  # noqa: E402


def _write_checkpoint(path: Path, config: dict) -> Path:
    from safetensors.torch import save_file
    save_file(
        {"dummy": torch.zeros((1,), dtype=torch.float32)},
        str(path),
        metadata={"config_json": json.dumps(config)},
    )
    return path


def _write_speaker(path: Path, dim: int = 768, generation: str | None = None, seed: int = 0) -> Path:
    from safetensors.torch import save_file
    gen = torch.Generator().manual_seed(seed)
    tensor = torch.randn((1, 16, dim), generator=gen).to(torch.bfloat16)
    meta = {"irodori_generation": generation} if generation else None
    save_file({"speaker_embedding": tensor}, str(path), metadata=meta)
    return path


class CheckpointAndRuntimeTests(unittest.TestCase):
    def test_v5_runtime_imports_cleanly_alongside_v4(self):
        _, rt_v5, key_v5, req_v5, _ = tts_cli._import_runtime("v5")
        _, rt_v4, key_v4, req_v4, _ = tts_cli._import_runtime("v4")
        self.assertIsNot(rt_v5, rt_v4)
        self.assertIsNot(key_v5, key_v4)
        self.assertIsNot(req_v5, req_v4)
        self.assertIn("irodori_tts_v5", rt_v5.__module__)
        self.assertIn("irodori_tts", rt_v4.__module__)

    def test_checkpoint_generation_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v5_path = _write_checkpoint(root / "v5.safetensors", {
                "latent_dim": 32, "speaker_dim": 768, "prefix_dim": 768,
                "text_tokenizer_repo": "sbintuitions/modernbert-ja-130m",
            })
            v4_path = _write_checkpoint(root / "v4.safetensors", {
                "latent_dim": 32, "speaker_dim": 768,
                "text_tokenizer_repo": "sbintuitions/modernbert-ja-130m",
            })
            bw_path = _write_checkpoint(root / "bw.safetensors", {
                "latent_dim": 32, "speaker_dim": 768, "use_latent_prefix": True,
                "text_tokenizer_repo": "sbintuitions/modernbert-ja-130m",
            })
            pt_path = root / "v5.pt"
            torch.save({"model": {}, "model_config": {"prefix_dim": 768}}, pt_path)

            self.assertEqual(tts_cli.checkpoint_generation(v5_path), "v5")
            self.assertEqual(tts_cli.checkpoint_generation(v4_path), "v4")
            self.assertEqual(tts_cli.checkpoint_generation(bw_path), "v4")
            self.assertEqual(tts_cli.checkpoint_generation(pt_path), "v5")

    def test_trt_and_radeon_v5_backend_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v5_path = _write_checkpoint(root / "v5.safetensors", {"prefix_dim": 768})
            plan = root / "dummy.plan"
            plan.write_bytes(b"plan")
            with patch.dict(os.environ, {"IRODORI_CHECKPOINT": str(v5_path)}):
                # auto backend keeps torch unless a v5 TRT plan is explicitly requested
                with patch.object(torch.cuda, "is_available", return_value=True):
                    self.assertEqual(tts_cli.IrodoriTTS._select_backend(plan), "torch")
                # Radeon DirectML still rejects v5 cleanly
                worker = root / "python.exe"
                worker.write_bytes(b"")
                codec = root / "codec.onnx"
                codec.write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "Radeon|v5"):
                    tts_cli.RadeonBackend(project_root=root, worker_python=worker, codec_path=codec)


class SpeakerCoexistenceTests(unittest.TestCase):
    def test_variant_naming_and_generation_helpers(self):
        self.assertEqual(speaker_catalog.speaker_stem(Path("tsukuyomi.speaker.safetensors")), "tsukuyomi")
        self.assertEqual(speaker_catalog.speaker_stem(Path("tsukuyomi.v5.speaker.safetensors")), "tsukuyomi")
        self.assertEqual(speaker_catalog.speaker_stem(Path("tsukuyomi.1280.speaker.safetensors")), "tsukuyomi")
        self.assertEqual(speaker_catalog.speaker_stem(Path("tsukuyomi.v5.768.speaker.safetensors")), "tsukuyomi")
        self.assertEqual(speaker_catalog.speaker_stem(Path("tsukuyomi.v5.1280.speaker.safetensors")), "tsukuyomi")

        self.assertIsNone(speaker_catalog.speaker_generation_from_name(Path("tsukuyomi.speaker.safetensors")))
        self.assertEqual(speaker_catalog.speaker_generation_from_name(Path("tsukuyomi.v5.speaker.safetensors")), "v5")
        self.assertEqual(speaker_catalog.speaker_generation_from_name(Path("tsukuyomi.v5.768.speaker.safetensors")), "v5")

        self.assertFalse(speaker_catalog.has_variant_tag(Path("tsukuyomi.speaker.safetensors")))
        self.assertTrue(speaker_catalog.has_variant_tag(Path("tsukuyomi.v5.speaker.safetensors")))
        self.assertTrue(speaker_catalog.has_variant_tag(Path("tsukuyomi.1280.speaker.safetensors")))

    def test_cassette_coexistence_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_v4 = _write_speaker(root / "hero.speaker.safetensors", dim=768, seed=1)
            p_v5 = _write_speaker(root / "hero.v5.speaker.safetensors", dim=768, generation="v5", seed=2)
            p_large = _write_speaker(root / "hero.1280.speaker.safetensors", dim=1280, seed=3)
            p_legacy = _write_speaker(root / "legacy.speaker.safetensors", dim=768, seed=4)
            p_meta_v5 = _write_speaker(root / "metaonly.speaker.safetensors", dim=768, generation="v5", seed=5)
            voice_file = root / "声づくり" / "voice-0123456789" / "voice-0123456789.voice.json"
            voice_file.parent.mkdir(parents=True)
            voice_file.write_text(json.dumps({"version": 1, "name": "MyVoice"}), encoding="utf-8")

            # Under v5 Small (768, v5)
            c_v5 = tts_cli.SpeakerCassette([root], preferred_dim=768, preferred_generation="v5")
            self.assertEqual(c_v5.path_for("hero"), p_v5.resolve())
            self.assertEqual(c_v5.generation_for("hero"), "v5")
            self.assertEqual(c_v5.generation_match_for("hero"), "exact")

            # v4.1-only speaker falls back cleanly on v5 with "fallback" badge metadata
            self.assertEqual(c_v5.path_for("legacy"), p_legacy.resolve())
            self.assertEqual(c_v5.generation_for("legacy"), "v4")
            self.assertEqual(c_v5.generation_match_for("legacy"), "fallback")

            # Metadata-tagged v5 embedding without .v5 filename suffix is still recognized as v5
            self.assertEqual(c_v5.path_for("metaonly"), p_meta_v5.resolve())
            self.assertEqual(c_v5.generation_for("metaonly"), "v5")
            self.assertEqual(c_v5.generation_match_for("metaonly"), "exact")

            # Voice design speaker is universal across generations
            self.assertEqual(c_v5.generation_for("voice-0123456789"), "voice")
            self.assertEqual(c_v5.generation_match_for("voice-0123456789"), "universal")

            # Under v4.1 Small (768, v4)
            c_v4 = tts_cli.SpeakerCassette([root], preferred_dim=768, preferred_generation="v4")
            self.assertEqual(c_v4.path_for("hero"), p_v4.resolve())
            self.assertEqual(c_v4.generation_for("hero"), "v4")
            self.assertEqual(c_v4.generation_match_for("hero"), "exact")

            # Under v4 Large (1280, v4)
            c_large = tts_cli.SpeakerCassette([root], preferred_dim=1280, preferred_generation="v4")
            self.assertEqual(c_large.path_for("hero"), p_large.resolve())
            self.assertEqual(c_large.dim_for("hero"), 1280)

    def test_line_mix_save_tags_v5_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_speaker(root / "a.v5.speaker.safetensors", dim=768, generation="v5", seed=1)
            _write_speaker(root / "b.v5.speaker.safetensors", dim=768, generation="v5", seed=2)
            adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
            adapter.id_to_name = {0: "", 1: "a", 2: "b"}
            adapter._model_speaker_dim = lambda: 768
            adapter._model_generation = lambda: "v5"
            adapter.refresh = lambda: None
            with patch.object(editor_engine, "SPEAKER_DIR", root), \
                 patch.object(editor_engine, "resolve_embed_dirs", lambda: [root]):
                adapter.line_mix_save({
                    "name": "v5mix",
                    "speakerStyleId": 1,
                    "speakerStrength": 0.6,
                    "additionalSpeakers": [{"styleId": 2, "strength": 0.4}],
                })
            saved = root / editor_engine.LINE_MIX_FOLDER / "v5mix.v5.768.speaker.safetensors"
            self.assertTrue(saved.is_file())
            from safetensors import safe_open
            with safe_open(str(saved), framework="pt", device="cpu") as f:
                self.assertEqual((f.metadata() or {}).get("irodori_generation"), "v5")


class TagProtectionAndTokenSplitTests(unittest.TestCase):
    def test_clean_pasted_text_preserves_v5_tags_and_skips_emoji_rewrite(self):
        raw = "[laughing]\nこんにちは<br><whisper>秘密だよ</whisper>"
        v5_clean = text_cleanup.clean_pasted_text(raw, acting_tags=True, preserve_tags=True)
        self.assertIn("[laughing]", v5_clean)
        self.assertIn("<whisper>", v5_clean)
        self.assertIn("</whisper>", v5_clean)
        self.assertNotIn("😄", v5_clean)
        self.assertNotIn("<br>", v5_clean)
        self.assertNotIn("[laughing]、", v5_clean)

        # v4 path remains unchanged
        v4_clean = text_cleanup.clean_pasted_text("[laughing] こんにちは", acting_tags=True, preserve_tags=False)
        self.assertNotIn("[laughing]", v4_clean)

    def test_reading_dictionary_preserves_v5_tags_across_all_conversions(self):
        with tempfile.TemporaryDirectory() as tmp:
            rd = ReadingDictionary(Path(tmp) / "dict.json")
            rd.put(make_word("whisper", "ウィスパー"))
            rd.put(make_word("秘密", "ヒミツ"))
            text = "[laughing] <whisper>Hello 秘密</whisper>"
            out = rd.convert(text, english="katakana", kana_style="hiragana", preserve_tags=True)
            self.assertTrue(out.startswith("[laughing] "))
            self.assertIn("<whisper>", out)
            self.assertIn("</whisper>", out)
            self.assertIn("ひみつ", out)
            self.assertNotIn("ウィスパー", out)
            self.assertNotIn("うぃすぱー", out)

    def test_token_split_off_by_default_on_v5_and_opt_in_via_env(self):
        # v5 は分けなくても言える語が多く、楽天|市場 のように分けると読みが変わる語があるので既定で当てない
        repo = token_split.DEFAULT_TOKENIZER_REPO
        self.assertTrue(token_split.token_split_applies(repo, model_generation="v4"))
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IRODORI_V5_TOKEN_SPLIT", None)
            self.assertFalse(token_split.token_split_applies(repo, model_generation="v5"))
        with patch.dict(os.environ, {"IRODORI_V5_TOKEN_SPLIT": "0"}):
            self.assertFalse(token_split.token_split_applies(repo, model_generation="v5"))
        with patch.dict(os.environ, {"IRODORI_V5_TOKEN_SPLIT": "1"}):
            self.assertTrue(token_split.token_split_applies(repo, model_generation="v5"))

    def test_v5_describe_tokens_and_groups_preserve_tags_and_split_new_force_words(self):
        import bunsetsu

        # bunsetsu.mark never injects SPLIT_MARK inside [...] or <...> tags
        marked = bunsetsu.mark("[soft_laugh] 今日は<whisper>これは秘密</whisper>だよ")
        self.assertIn("[soft_laugh]", marked)
        self.assertIn("<whisper>", marked)
        self.assertIn("</whisper>", marked)

        tok_path = token_split.find_tokenizer_json(token_split.DEFAULT_TOKENIZER_REPO)
        if tok_path is None:
            return
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tok_path))
        hf = types.SimpleNamespace(
            backend_tokenizer=tok,
            encode=lambda text, add_special_tokens=False: tok.encode(text, add_special_tokens=False).ids,
        )
        sample = "[giggle] <whisper>フィンペシアとランナーは使用可能で新型コロナウィルス対策</whisper>"
        describe = lambda: token_split.describe_tokens(
            [sample],
            text_tokenizer=types.SimpleNamespace(tokenizer=hf),
            threshold=-13.0,
            model_tokenizer_repo=token_split.DEFAULT_TOKENIZER_REPO,
            model_generation="v5",
        )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IRODORI_V5_TOKEN_SPLIT", None)
            default = describe()
        # v5 は既定で境目を当てない（v5 の分け方辞書の語だけを割る。v4 の FORCE_SPLITS だけの語は割らない）
        self.assertTrue(default["listed"])
        default_texts = [t["text"] for t in default["results"][0]["tokens"]]
        self.assertIn("ランナー", default_texts)
        self.assertIn("使用可能", default_texts)
        with patch.dict(os.environ, {"IRODORI_V5_TOKEN_SPLIT": "1"}):
            view = describe()
        self.assertTrue(view["applies"])
        res = view["results"][0]
        tok_texts = [t["text"] for t in res["tokens"]]
        joined = "".join(tok_texts)
        self.assertIn("[giggle]", joined)
        self.assertIn("<whisper>", joined)
        self.assertIn("</whisper>", joined)
        # Newly added v5 FORCE_SPLITS entries are split cleanly
        self.assertNotIn("フィンペシア", tok_texts)
        self.assertNotIn("ランナー", tok_texts)
        self.assertNotIn("使用可能", tok_texts)
        self.assertNotIn("新型コロナウィル", tok_texts)
        self.assertIn("フィン", tok_texts)
        self.assertIn("ラン", tok_texts)
        self.assertIn("使用", tok_texts)
        self.assertIn("可能", tok_texts)
        # split_token_groups stays 1:1 aligned with split_token_ids when tags are present
        with token_split.active_threshold(-13.0):
            ids = token_split.split_token_ids(hf, sample)
            groups = token_split.split_token_groups(hf, sample)
        self.assertEqual(len(groups), len(ids))

    def test_caption_tokenizer_not_mutated_when_shared_with_text_tokenizer(self):
        shared_tok = types.SimpleNamespace(
            tokenizer=types.SimpleNamespace(
                encode=lambda text, add_special_tokens=False: [1, 2],
                bos_token_id=1,
            ),
            add_bos=True,
            encode=lambda text, max_length=None: (torch.tensor([1, 2]), torch.tensor([True, True])),
        )
        runtime = types.SimpleNamespace(
            model_generation="v5",
            model_cfg=types.SimpleNamespace(speaker_dim=768),
            tokenizer=shared_tok,
            caption_tokenizer=shared_tok,
        )
        fake_backend = types.SimpleNamespace(name="torch", generation="v5", runtime=runtime)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(tts_cli, "TorchBackend", return_value=fake_backend):
                tts = tts_cli.IrodoriTTS(backend="cpu", embed_dirs=[Path(tmp)], allow_no_speaker=True)
        self.assertIs(tts.backend.runtime.caption_tokenizer, shared_tok)
        self.assertIsNot(tts.backend.runtime.tokenizer, shared_tok)
        self.assertTrue(tts.split_encoding)


class V5SynthesizeAndApiTests(unittest.TestCase):
    def _make_v5_tts(self, root: Path, is_meanflow: bool = False):
        _write_speaker(root / "tsukuyomi.v5.speaker.safetensors", dim=768, generation="v5", seed=7)
        tts = tts_cli.IrodoriTTS.__new__(tts_cli.IrodoriTTS)
        tts.embed_dirs = [root]
        tts.cassette = tts_cli.SpeakerCassette([root], preferred_dim=768, preferred_generation="v5")
        tts.default_speaker = "tsukuyomi"
        tts.split_encoding = True
        runtime = types.SimpleNamespace(
            model_generation="v5",
            supports_prefix=True,
            is_meanflow=is_meanflow,
            model_cfg=types.SimpleNamespace(speaker_dim=768),
        )
        stream_decoder = Mock()
        backend = types.SimpleNamespace(
            name="torch",
            generation="v5",
            runtime=runtime,
            stream_decoder=stream_decoder,
            synthesize=Mock(return_value={
                "backend": "torch", "wall_s": 0.1, "audio_s": 1.0,
                "latent": torch.zeros((25, 32)),
            }),
        )
        tts.backend = backend
        return tts, backend, stream_decoder

    def test_v5_request_voice_style_mutual_exclusion_and_fallback(self):
        from irodori_tts_v5.request import check_condition_inputs
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tts, backend, _ = self._make_v5_tts(root)

            # 1. voice_caption + speaker -> rejected
            with self.assertRaisesRegex(ValueError, "同時に指定できません"):
                tts.synthesize(
                    text="テスト", speaker="tsukuyomi", out_wav=Mock(),
                    voice_caption="落ち着いた女性",
                )

            # 2. voice_caption without speaker -> valid v5 request
            tts.synthesize(
                text="[happy] こんにちは", speaker="", out_wav=Mock(),
                voice_caption="明るい若い女性", style_caption="楽しそうに",
                cfg_scale_voice=3.5, cfg_scale_style=5.5, cfg_scale_tag=6.0,
            )
            req = backend.synthesize.call_args.args[0]
            check_condition_inputs(req)
            self.assertEqual(req.voice_caption, "明るい若い女性")
            self.assertEqual(req.style_caption, "楽しそうに")
            self.assertIsNone(req.ref_embed)
            self.assertFalse(req.watermark)
            self.assertEqual(req.cfg_scale_voice, 3.5)
            self.assertEqual(req.cfg_scale_style, 5.5)
            self.assertEqual(req.cfg_scale_tag, 6.0)

            # 3. speaker + legacy caption -> mapped to style_caption (compatible with speaker)
            tts.synthesize(
                text="おはよう", speaker="tsukuyomi", out_wav=Mock(),
                caption="ささやくように", length_check="on",
            )
            req = backend.synthesize.call_args.args[0]
            check_condition_inputs(req)
            self.assertIsNone(req.voice_caption)
            self.assertEqual(req.style_caption, "ささやくように")
            self.assertIsInstance(req.ref_embed, torch.Tensor)
            self.assertFalse(req.watermark)
            # length_check is not passed to backend on v5
            self.assertNotIn("length_check", backend.synthesize.call_args.kwargs)

            # 4. no speaker + legacy caption on RF -> mapped to voice_caption
            tts.synthesize(text="おはよう", speaker="", out_wav=Mock(), caption="落ち着いた男性")
            req = backend.synthesize.call_args.args[0]
            self.assertEqual(req.voice_caption, "落ち着いた男性")
            self.assertIsNone(req.style_caption)

            # 5. no speaker + legacy caption on MeanFlow -> mapped to style_caption (MF rejects voice_caption)
            tts_mf, backend_mf, _ = self._make_v5_tts(root, is_meanflow=True)
            tts_mf.synthesize(text="おはよう", speaker="", out_wav=Mock(), caption="落ち着いた口調")
            req_mf = backend_mf.synthesize.call_args.args[0]
            self.assertIsNone(req_mf.voice_caption)
            self.assertEqual(req_mf.style_caption, "落ち着いた口調")

    def test_v5_continuation_sets_original_text_and_skips_streaming_decoder(self):
        from irodori_tts_v5.request import check_condition_inputs
        from stream_decode import stream_to
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tts, backend, stream_decoder = self._make_v5_tts(root)
            prev_latent = torch.zeros((40, 32))
            with stream_to(lambda data, rate: None):
                tts.synthesize(
                    text="続きです", speaker="tsukuyomi", out_wav=Mock(),
                    prefix_latent=prev_latent, prefix_prev_text="前のセリフです。",
                )
            req = backend.synthesize.call_args.args[0]
            check_condition_inputs(req)
            self.assertIs(req.continuation_latent, prev_latent)
            self.assertEqual(req.original_text, "前のセリフです。")
            stream_decoder.begin.assert_not_called()

            # Without original_text, continuation is skipped rather than crashing
            tts.synthesize(
                text="単独です", speaker="tsukuyomi", out_wav=Mock(),
                prefix_latent=prev_latent, prefix_prev_text=None,
            )
            req2 = backend.synthesize.call_args.args[0]
            self.assertIsNone(req2.continuation_latent)
            self.assertIsNone(req2.original_text)

    def test_voicevox_query_validation_and_v5_adapter_forwarding(self):
        voicevox_engine._validate_query({
            "irodori_text": "[laughing] テスト",
            "irodori_voice_caption": "若い女性",
            "irodori_style_caption": "明るく",
            "irodori_cfg_voice": 3.0,
            "irodori_cfg_style": 5.0,
            "irodori_cfg_tag": 5.0,
            "irodori_cfg_min_t_voice": 0.7,
            "irodori_cfg_min_t_style": 0.7,
            "irodori_cfg_min_t_tag": 0.7,
        })
        with self.assertRaises(voicevox_engine.RequestValidationError):
            voicevox_engine._validate_query({"irodori_cfg_tag": 25.0})
        with self.assertRaises(voicevox_engine.RequestValidationError):
            voicevox_engine._validate_query({"irodori_cfg_min_t_style": 1.5})

        captured = {}

        class FakeV5Tts:
            generation = "v5"
            supports_prefix = True

            def synthesize(self, **kwargs):
                captured.update(kwargs)
                kwargs["out_wav"].write(b"RIFFtest")
                return {"latent": torch.zeros((25, 32)), "watermarked": False}

        adapter = voicevox_engine.VoicevoxAdapter.__new__(voicevox_engine.VoicevoxAdapter)
        adapter.tts = FakeV5Tts()
        adapter.model_generation = "v5"
        adapter.lock = threading.Lock()
        adapter.progress_callback = None
        adapter.id_to_name = {1: "話者なし"}
        adapter.flow_parameterization = "rf_velocity"
        adapter.default_steps = 8
        adapter.acting_tags = True
        adapter.text_tokenizer_repo = token_split.DEFAULT_TOKENIZER_REPO

        long_text = "[happy] " + "あ" * 400
        with tempfile.TemporaryDirectory() as tmp:
            rd = ReadingDictionary(Path(tmp) / "dict.json")
            with patch.object(voicevox_engine, "READING_DICTIONARY", rd):
                adapter.synthesize({
                    "irodori_text": long_text,
                    "irodori_voice_caption": "優しい女性",
                    "irodori_style_caption": "ゆっくり",
                    "irodori_cfg_voice": 4.0,
                    "irodori_cfg_style": 6.0,
                    "irodori_cfg_tag": 5.5,
                    "irodori_next_text": "次の行",
                    "irodori_length_check": "on",
                }, 1)
        self.assertTrue(captured["text"].startswith("[happy] "))
        self.assertEqual(captured["voice_caption"], "優しい女性")
        self.assertEqual(captured["style_caption"], "ゆっくり")
        self.assertEqual(captured["cfg_scale_voice"], 4.0)
        self.assertEqual(captured["cfg_scale_style"], 6.0)
        self.assertEqual(captured["cfg_scale_tag"], 5.5)
        self.assertIsNone(captured["lookahead_text"])
        self.assertEqual(captured["length_check"], "off")
        # v5 には語彙分割を既定で当てない（IRODORI_V5_TOKEN_SPLIT=1 で当てる）
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IRODORI_V5_TOKEN_SPLIT", None)
            self.assertIsNone(adapter.split_threshold())
        with patch.dict(os.environ, {"IRODORI_V5_TOKEN_SPLIT": "1"}):
            self.assertEqual(adapter.split_threshold(), -13.0)

    def test_editor_model_info_validation_storage_and_vram_trim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v5_path = _write_checkpoint(root / "v5.safetensors", {
                "latent_dim": 32,
                "speaker_dim": 768,
                "prefix_dim": 768,
                "text_tokenizer_repo": token_split.DEFAULT_TOKENIZER_REPO,
            })
            adapter = editor_engine.EditorAdapter.__new__(editor_engine.EditorAdapter)
            adapter.state_lock = threading.RLock()
            adapter.progress_lock = threading.Lock()
            adapter._model_info_cache = {}
            adapter.delegate = None
            adapter.settings = {**editor_engine.EditorAdapter.DEFAULT_SETTINGS, "model": str(v5_path)}
            adapter.available_backends = lambda: {"cpu": True, "cuda": True, "trt": True, "radeon": True}
            adapter._runtime_log = lambda _msg: None

            info = adapter.model_info()
            self.assertEqual(info["generation"], "v5")
            self.assertTrue(info["v5"])
            self.assertTrue(info["separateCaptions"])
            self.assertTrue(info["inlineTags"])
            self.assertTrue(info["continuation"])
            self.assertTrue(info["blockwise"])
            self.assertFalse(info["blockwiseLookahead"])
            self.assertEqual(info["maxTextChars"], 1024)

            # token_split is OFF by default for v5 (same tokenizer, but v5 says most words unsplit)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("IRODORI_V5_TOKEN_SPLIT", None)
                ts = adapter.token_split_state(adapter.settings, info)
            self.assertFalse(ts["applies"])
            # 境目の代わりに v5 の分け方辞書を当てる
            self.assertTrue(ts["listed"])
            self.assertEqual(ts["listedWords"], len(token_split.v5_splits()))

            # Default model is now v5 Small PDD 2-step + the full 48kHz vocoder
            self.assertEqual(
                editor_engine.EditorAdapter.DEFAULT_SETTINGS["model"],
                "dena-ai/Irodori-TTS-v5-Small-PDD-2step",
            )
            self.assertEqual(
                editor_engine.EditorAdapter.DEFAULT_SETTINGS["codec_decoder"],
                "full",
            )

            # TRT, CUDA, and CPU are accepted for v5 BF16; Radeon is rejected
            with self.assertRaisesRegex(ValueError, "v5"):
                adapter.validate({**adapter.settings, "backend": "radeon"})
            for backend in ("cpu", "cuda", "trt"):
                adapter.validate({**adapter.settings, "backend": backend})

            # v5 INT4 is accepted on TRT; v5 INT8 (without activation scales) is rejected on TRT
            v5_int4 = _write_checkpoint(root / "v5_int4.safetensors", {
                "latent_dim": 32, "speaker_dim": 768, "prefix_dim": 768,
            })
            v5_int8 = _write_checkpoint(root / "v5_int8.safetensors", {
                "latent_dim": 32, "speaker_dim": 768, "prefix_dim": 768,
            })
            adapter._model_info_cache.clear()
            with patch.object(adapter, "model_info", return_value={**info, "quantization": "int4_weight_only"}):
                adapter.validate({**adapter.settings, "model": str(v5_int4), "backend": "trt"})
            with patch.object(adapter, "model_info", return_value={**info, "quantization": "int8_weight_only"}):
                with self.assertRaisesRegex(ValueError, "TensorRT"):
                    adapter.validate({**adapter.settings, "model": str(v5_int8), "backend": "trt"})

            # model_storage labels v5 checkpoints
            self.assertIn("v5", model_storage._describe_config({"prefix_dim": 768, "speaker_dim": 768}))

            # vram_trim detects v5 prefix_encoder and pretrained_caption_backbone
            class FakeV5Model(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.prefix_encoder = torch.nn.Linear(4, 4)
                    self.pretrained_caption_backbone = torch.nn.Linear(4, 4)
                    self.in_proj = torch.nn.Linear(4, 4)

            fake_model = FakeV5Model()
            self.assertGreater(vram_trim.park_prefix_encoder(fake_model, "cpu"), 0)
            self.assertGreater(vram_trim.park_caption_backbone(fake_model, "cpu"), 0)
            # pretrained_caption_backbone was moved to the end of _modules
            self.assertEqual(list(fake_model._modules.keys())[-1], "pretrained_caption_backbone")


class V5SpeakerTrainTests(unittest.TestCase):
    def test_speaker_training_defaults_to_v5_small(self):
        import speaker_train as st
        import speaker_train_job as stj

        repo = "Aratako/Irodori-TTS-v5-Small"
        v4 = {"path": "models/model.safetensors", "label": "model.safetensors", "source": "local", "generation": "v4"}
        pdd = {"path": "pdd", "label": "dena-ai/Irodori-TTS-v5-Small-PDD-4step", "source": "huggingface",
               "generation": "v5"}
        cached = {"path": "cache/v5.safetensors", "label": repo, "source": "huggingface", "generation": "v5"}
        for models, path in (([v4, pdd, cached], cached["path"]), ([v4, pdd], repo), ([], repo)):
            with self.subTest(models=[m["label"] for m in models]), \
                    patch.object(st, "list_base_models", return_value=models):
                self.assertEqual(st.default_base_model(), path)
                opts = stj.SpeakerTrainJob.options()
                self.assertEqual(opts["defaultBaseModel"], path)
                self.assertIn(path, [m["path"] for m in opts["baseModels"]])
                self.assertEqual([m for m in opts["baseModels"] if m is not cached and m.get("download")],
                                 [] if cached in models else [opts["baseModels"][0]])
                for model in models:  # v4.1 も今までどおり選べる
                    self.assertIn(model, opts["baseModels"])
        self.assertEqual(st.checkpoint_generation_for_spec(None), "v5")
        self.assertEqual(st.checkpoint_generation_for_spec(repo), "v5")

    def test_v5_checkpoint_compatibility_and_coexisting_output_paths(self):
        import speaker_train as st
        import speaker_train_job as stj

        v5_cfg = {
            "model_dim": 1280,
            "num_layers": 12,
            "speaker_dim": 768,
            "prefix_dim": 768,
            "use_duration_predictor": True,
            "flow_parameterization": "rf_velocity",
        }
        self.assertIsNone(st.compatible(v5_cfg))
        self.assertIsNotNone(st.compatible({**v5_cfg, "_quantized": True}))
        self.assertIsNotNone(st.compatible({**v5_cfg, "flow_parameterization": "meanflow"}))
        self.assertIsNotNone(st.compatible({**v5_cfg, "use_duration_predictor": False}))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            models_dir.mkdir()
            v5_ckpt = _write_checkpoint(models_dir / "v5-small.safetensors", v5_cfg)
            v4_ckpt = _write_checkpoint(models_dir / "v4-small.safetensors", {
                "model_dim": 1280, "num_layers": 12, "speaker_dim": 768,
                "use_speaker_condition": True, "use_duration_predictor": True,
                "duration_architecture": "token_sum",
            })

            with patch.object(st, "hf_hub_dirs", return_value=[]):
                listed = st.list_base_models(models_dir)
            by_label = {item["label"]: item for item in listed}
            self.assertEqual(by_label["v5-small.safetensors"]["generation"], "v5")
            self.assertEqual(by_label["v4-small.safetensors"]["generation"], "v4")

            self.assertEqual(st.checkpoint_generation_for_spec(str(v5_ckpt)), "v5")
            self.assertEqual(st.checkpoint_generation_for_spec(str(v4_ckpt)), "v4")

            with patch.dict(os.environ, {"IRODORI_EMBED_DIR": str(root / "speakers")}):
                v4_spk, v4_meta = st.output_paths("hana", "v4")
                v5_spk, v5_meta = st.output_paths("hana", "v5")
                self.assertEqual(v4_spk.name, "hana.speaker.safetensors")
                self.assertEqual(v5_spk.name, "hana.v5.speaker.safetensors")
                self.assertEqual(v4_spk.parent, v5_spk.parent)
                self.assertNotEqual(v4_meta, v5_meta)

                # Existing v4 speaker does not block v5 generation in existingByGeneration
                v4_spk.parent.mkdir(parents=True, exist_ok=True)
                _write_speaker(v4_spk, dim=768)
                with patch.object(st, "list_base_models", return_value=[]):
                    opts = stj.SpeakerTrainJob.options()
                self.assertEqual(opts["existingByGeneration"]["v4"], ["hana"])
                self.assertEqual(opts["existingByGeneration"]["v5"], [])

                self.assertEqual(opts["defaultBaseModel"], "Aratako/Irodori-TTS-v5-Small")

        # _query preserves v5 tags in kana when is_v5=True, while converting to emojis on v4
        q_v5 = voicevox_engine._query("[giggle] こんにちは", is_v5=True)
        q_v4 = voicevox_engine._query("[giggle] こんにちは", is_v5=False)
        self.assertIn("[giggle]", q_v5["kana"])
        self.assertNotIn("[giggle]", q_v4["kana"])


class V5TensorRTTests(unittest.TestCase):
    def test_v5_plan_mode_and_storage_classification(self):
        import trt_v5

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v5_rf = _write_checkpoint(root / "v5_rf.safetensors", {
                "prefix_dim": 768, "flow_parameterization": "rf_velocity",
            })
            v5_mf = _write_checkpoint(root / "v5_mf.safetensors", {
                "prefix_dim": 768, "flow_parameterization": "meanflow",
            })
            self.assertTrue(trt_v5.is_v5_checkpoint(v5_rf))
            fp16_env = patch.dict(os.environ, {"IRODORI_FP16": "0"})  # まず元の方式（FP16 は下の別のテスト）
            fp16_env.start()
            self.addCleanup(fp16_env.stop)
            with patch.object(trt_v5, "_gpu_supports_fp8", return_value=False):
                with patch.dict(os.environ, {"IRODORI_ADALN": "1", "IRODORI_FP8": "auto"}):
                    self.assertEqual(trt_v5.plan_mode(v5_rf), "adaln")
                    self.assertEqual(trt_v5.plan_mode(v5_mf), "bf16")
                with patch.dict(os.environ, {"IRODORI_ADALN": "0"}):
                    self.assertEqual(trt_v5.plan_mode(v5_rf), "bf16")
                with patch.object(trt_v5, "checkpoint_quantization", return_value="int4_weight_only"):
                    self.assertEqual(trt_v5.plan_mode(v5_rf), "int4")
                with patch.object(trt_v5, "checkpoint_quantization", return_value="int8_dynamic_activation_int8_weight"):
                    with patch.object(trt_v5, "_has_trt_activation_scales", return_value=True):
                        with patch.dict(os.environ, {"IRODORI_ADALN": "1", "IRODORI_FP8": "auto"}):
                            self.assertEqual(trt_v5.plan_mode(v5_rf), "w8a8")
                            self.assertEqual(trt_v5.plan_mode(v5_mf), "w8a8_bf16")
                        with patch.dict(os.environ, {"IRODORI_ADALN": "0", "IRODORI_FP8": "auto"}):
                            self.assertEqual(trt_v5.plan_mode(v5_rf), "w8a8_bf16")
                    with patch.object(trt_v5, "_has_trt_activation_scales", return_value=False):
                        with self.assertRaisesRegex(RuntimeError, "TensorRT"):
                            trt_v5.plan_mode(v5_rf)
                with patch.object(trt_v5, "checkpoint_quantization", return_value="int8_weight_only"):
                    with self.assertRaisesRegex(RuntimeError, "TensorRT"):
                        trt_v5.plan_mode(v5_rf)

            # SM 8.9+ (Ada/Blackwell): W8A8 auto-promotes to FP8, BF16/MeanFlow promote on IRODORI_FP8=1
            with patch.object(trt_v5, "_gpu_supports_fp8", return_value=True):
                with patch.dict(os.environ, {"IRODORI_ADALN": "1", "IRODORI_FP8": "auto"}):
                    self.assertEqual(trt_v5.plan_mode(v5_rf), "adaln")
                    self.assertEqual(trt_v5.plan_mode(v5_mf), "bf16")
                with patch.dict(os.environ, {"IRODORI_ADALN": "1", "IRODORI_FP8": "1"}):
                    self.assertEqual(trt_v5.plan_mode(v5_rf), "fp8")
                    self.assertEqual(trt_v5.plan_mode(v5_mf), "fp8_bf16")
                with patch.object(trt_v5, "checkpoint_quantization", return_value="int8_dynamic_activation_int8_weight"), \
                     patch.object(trt_v5, "_has_trt_activation_scales", return_value=True):
                    with patch.dict(os.environ, {"IRODORI_ADALN": "1", "IRODORI_FP8": "auto"}):
                        self.assertEqual(trt_v5.plan_mode(v5_rf), "fp8")
                        self.assertEqual(trt_v5.plan_mode(v5_mf), "fp8_bf16")
                    with patch.dict(os.environ, {"IRODORI_ADALN": "0", "IRODORI_FP8": "auto"}):
                        self.assertEqual(trt_v5.plan_mode(v5_rf), "fp8_bf16")
                    with patch.dict(os.environ, {"IRODORI_ADALN": "1", "IRODORI_FP8": "0"}):
                        self.assertEqual(trt_v5.plan_mode(v5_rf), "w8a8")
                        self.assertEqual(trt_v5.plan_mode(v5_mf), "w8a8_bf16")
            # v5_sources("adaln") must not include v5_int8_builder so BF16 plans stay valid
            int8_builder = os.path.join("irodori-tts", "bf16-fallback", "v5_int8_builder.py")
            self.assertNotIn(int8_builder, trt_v5.v5_sources("adaln"))
            self.assertIn(int8_builder, trt_v5.v5_sources("w8a8"))

            # model_storage classifies and labels v5 plans cleanly
            box = root / "box"
            plan_dir = box / ".cache" / "trt" / "v5hash"
            plan_dir.mkdir(parents=True)
            (plan_dir / "v5_adaln.plan").write_bytes(b"plan")
            fake_env = {
                "generation": "v5", "schema": 1, "variant": "v5_adaln", "mode": "adaln",
                "gpu": "RTX", "trt": "11.3", "v5_sources": {},
            }
            (plan_dir / "ready.json").write_text(
                json.dumps({"identity": {**fake_env, "model": "digest_v5"}, "plan_sha256": "x"}),
                encoding="utf-8",
            )
            with patch.object(model_storage, "BOX", box), \
                 patch.object(trt_v5, "v5_env_identity", return_value=fake_env), \
                 patch("trt_cache.known_model_digests", return_value={"digest_v5": "models--Aratako--Irodori-TTS-v5-Small/snapshots/abc/model.safetensors"}), \
                 patch("trt_cache.env_identity", return_value={"gpu": "RTX", "trt": "11.3"}):
                storage = model_storage.ModelStorage(box / "models", box / ".cache/huggingface", box / "models/asr")
                entries = storage._plan_entries(active_plan=None, busy=False)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["status"], "unused")
            self.assertIn("v5・adaLN事前計算", entries[0]["label"])

    def test_v5_fp16_modes_and_fallback(self):
        import trt_v5

        with tempfile.TemporaryDirectory() as tmp:
            rf = _write_checkpoint(Path(tmp) / "rf.safetensors", {"prefix_dim": 768, "flow_parameterization": "rf_velocity"})
            mf = _write_checkpoint(Path(tmp) / "mf.safetensors", {"prefix_dim": 768, "flow_parameterization": "meanflow"})
            env = {"IRODORI_FP16": "1", "IRODORI_ADALN": "1", "IRODORI_FP8": "auto"}
            with patch.dict(os.environ, env), patch.object(trt_v5, "_gpu_supports_fp8", return_value=False):
                self.assertEqual([trt_v5.plan_mode(rf), trt_v5.plan_mode(mf)], ["adaln_fp16", "fp16"])
                with patch.object(trt_v5, "checkpoint_quantization", return_value="int4_weight_only"):
                    self.assertEqual(trt_v5.plan_mode(rf), "int4")
                with patch.object(trt_v5, "checkpoint_quantization", return_value=trt_v5.W8A8_QUANTIZATION), \
                     patch.object(trt_v5, "_has_trt_activation_scales", return_value=True):
                    self.assertEqual([trt_v5.plan_mode(rf), trt_v5.plan_mode(mf)], ["w8a8_fp16", "w8a8_noadaln_fp16"])
                    with patch.object(trt_v5, "_gpu_supports_fp8", return_value=True):  # RTX 40 系以降は今までどおり FP8
                        self.assertEqual(trt_v5.plan_mode(rf), "fp8")

                tried = []

                def build(checkpoint, mode, progress, log):
                    tried.append(mode)
                    if mode != "bf16":
                        raise RuntimeError("no")
                    return Path("ok.plan")

                with patch.object(trt_v5, "_ensure_plan_mode", side_effect=build):
                    self.assertEqual(trt_v5.ensure_plan(rf, lambda *a: None, lambda m: None), Path("ok.plan"))
                self.assertEqual(tried, ["adaln_fp16", "adaln", "bf16"])

        # 今までの plan の identity は変わらない。FP16 の plan だけに新しい builder が加わる
        builder = str(Path("irodori-tts/bf16-fallback/v5_fp16_builder.py"))
        for mode, base in trt_v5.FP16_BASE.items():
            self.assertNotIn(builder, trt_v5.v5_sources(base))
            self.assertEqual(set(trt_v5.v5_sources(mode)) - set(trt_v5.v5_sources(base)), {builder})

    def test_v5_storage_marks_a_plan_replaced_by_fp16(self):
        import trt_v5

        env = lambda mode: {"generation": "v5", "variant": f"v5_{mode}", "mode": mode, "gpu": "RTX", "trt": "11.3"}
        with tempfile.TemporaryDirectory() as tmp:
            box = Path(tmp) / "box"
            for mode, model in (("adaln", "a"), ("adaln_fp16", "a"), ("adaln", "b")):
                folder = box / ".cache" / "trt" / f"{model}-{mode}"
                folder.mkdir(parents=True)
                (folder / "ready.json").write_text(json.dumps({"identity": {**env(mode), "model": model}}), encoding="utf-8")
            with patch.object(model_storage, "BOX", box), patch.object(trt_v5, "v5_env_identity", side_effect=env), \
                 patch("trt_cache.known_model_digests", return_value={"a": "a/model.safetensors", "b": "b/model.safetensors"}), \
                 patch("trt_cache.env_identity", return_value={}), patch.dict(os.environ, {"IRODORI_FP16": "1"}):
                storage = model_storage.ModelStorage(box / "models", box / ".cache/huggingface", box / "models/asr")
                status = [e["status"] for e in storage._plan_entries(active_plan=None, busy=False)]
                self.assertEqual(status, ["stale", "unused", "unused"])  # a の元の plan だけが要らなくなる
                with patch.dict(os.environ, {"IRODORI_FP16": "0"}):
                    status = [e["status"] for e in storage._plan_entries(active_plan=None, busy=False)]
                    self.assertEqual(status[0], "unused")

    def test_v5_adapter_gives_a_fp16_plan_fp16_inputs(self):
        import torch
        import trt_v5

        seen = {}

        class Engine:
            input_names = ["x", "t", "latent_mask", "ctx_mask", "rope_cos", "rope_sin", "ctx_k", "ctx_v", "delta_t"]
            has_delta_t, fp16, max_batch = True, True, 5
            # MeanFlow の plan は時刻（t・delta_t）を FP32 で受け取る
            input_dtypes = {**dict.fromkeys(input_names, torch.float32), "x": torch.float16, "ctx_k": torch.float16,
                            "ctx_v": torch.float16, "latent_mask": torch.bool, "ctx_mask": torch.bool}

            def __call__(self, xs):
                seen.update({n: x.dtype for n, x in zip(self.input_names, xs)})
                return xs[0]

        ones = torch.ones(1, 3, dtype=torch.bool)
        cond = types.SimpleNamespace(text_mask=ones, speaker_mask=ones, voice_mask=ones, style_mask=ones,
                                     prefix_mask=ones, target_start=torch.zeros(1, dtype=torch.long))
        kv = [tuple(torch.ones(1, 3, 2, 4, dtype=torch.bfloat16) for _ in range(10))]
        model = types.SimpleNamespace(blocks=[types.SimpleNamespace(attention=types.SimpleNamespace(head_dim=4))])
        t = torch.ones(1, dtype=torch.bfloat16)
        for x_type in (torch.bfloat16, torch.float32):
            out = trt_v5.V5TrtAdapter(model, Engine())(
                torch.ones(1, 5, 32, dtype=x_type), t, cond, torch.ones(1, 5, dtype=torch.bool), t, kv)
            self.assertEqual(out.dtype, torch.float32)
            self.assertEqual(seen, Engine.input_dtypes)

    def test_v5_adapter_batch_slicing_and_kv_park(self):
        import trt_v5

        class FakeEngine:
            input_names = ["x", "t", "latent_mask", "ctx_mask", "rope_cos", "rope_sin", "ctx_k", "ctx_v"]
            has_delta_t = False
            fp16 = False
            max_batch = 3

            def __init__(self):
                self.seen_batches = []

            def drop_buffers(self):
                pass

            def __call__(self, xs):
                self.seen_batches.append((xs[0].shape[0], xs[6].shape[1]))
                return xs[0] + 1.0

        fake_model = types.SimpleNamespace(
            blocks=[types.SimpleNamespace(attention=types.SimpleNamespace(head_dim=64))],
        )
        engine = FakeEngine()
        adapter = trt_v5.V5TrtAdapter(fake_model, engine)

        B, S, D = 5, 10, 32
        x = torch.zeros(B, S, D)
        t = torch.ones(B)
        lm = torch.ones(B, S, dtype=torch.bool)
        cond = types.SimpleNamespace(
            text_mask=torch.ones(B, 4, dtype=torch.bool),
            speaker_mask=torch.ones(B, 2, dtype=torch.bool),
            voice_mask=torch.zeros(B, 1, dtype=torch.bool),
            style_mask=torch.zeros(B, 1, dtype=torch.bool),
            prefix_mask=torch.zeros(B, 1, dtype=torch.bool),
            target_start=torch.zeros(B, dtype=torch.long),
        )
        kv = [(
            torch.zeros(B, 4, 2, 64), torch.zeros(B, 4, 2, 64),
            torch.zeros(B, 2, 2, 64), torch.zeros(B, 2, 2, 64),
            torch.zeros(B, 1, 2, 64), torch.zeros(B, 1, 2, 64),
            torch.zeros(B, 1, 2, 64), torch.zeros(B, 1, 2, 64),
            torch.zeros(B, 1, 2, 64), torch.zeros(B, 1, 2, 64),
        )]
        out = adapter(x, t, cond, lm, context_kv=kv)
        self.assertEqual(tuple(out.shape), (B, S, D))
        # B=5 sliced into 3 + 2 on both x and ctx_k (axis 1)
        self.assertEqual(engine.seen_batches, [(3, 3), (2, 2)])
        # Compacted ctx dropped the 3 all-False placeholder columns (9 -> 6)
        self.assertEqual(next(iter(adapter.prepared.values()))[1].shape[1], 6)

        # vram_trim.park_kv_projection hooks v5's project_context cleanly
        class FakeKvModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                attn = torch.nn.Module()
                attn.wk_voice = torch.nn.Linear(4, 4, bias=False)
                block = torch.nn.Module()
                block.attention = attn
                self.blocks = torch.nn.ModuleList([block])
                self.called = 0

            def project_context(self, _c):
                self.called += 1
                return "ok"

        kvm = FakeKvModel()
        self.assertGreater(vram_trim.park_kv_projection(kvm, "cpu"), 0)
        self.assertEqual(kvm.project_context(None), "ok")
        self.assertEqual(kvm.called, 1)

    def test_v5_skips_unused_encoders_and_deduplicates_context_kv(self):
        tts_cli._import_runtime("v5")
        from irodori_tts_v5.conditions import Conditions
        from irodori_tts_v5.config import ModelConfig
        from irodori_tts_v5.guidance import CfgGuidance
        from irodori_tts_v5.model import JointAttention, TextToLatentRFDiT
        from irodori_tts_v5.rf import sample_euler_rf_cfg

        cfg = ModelConfig(
            model_dim=32, num_layers=1, num_heads=4,
            text_dim=16, caption_dim=16, speaker_dim=16, prefix_dim=16,
            speaker_layers=1, speaker_heads=2, prefix_layers=1, prefix_heads=2,
            latent_dim=8, timestep_embed_dim=16, adaln_rank=8,
            use_duration_predictor=False,
        )
        m = TextToLatentRFDiT.__new__(TextToLatentRFDiT)
        torch.nn.Module.__init__(m)
        m.cfg = cfg
        m.eval()

        calls = {"text": 0, "caption": 0, "speaker": 0, "prefix": 0}
        m.encode_text = lambda ids, mask: (
            calls.__setitem__("text", calls["text"] + 1)
            or torch.ones(ids.shape[0], ids.shape[1], cfg.text_dim)
        )
        m.pretrained_caption_backbone = lambda *a, **k: calls.__setitem__("caption", calls["caption"] + 1)
        m.caption_encoder = lambda *a, **k: (_ for _ in ()).throw(AssertionError("voice encoder should be skipped"))
        m.style_encoder = lambda *a, **k: (_ for _ in ()).throw(AssertionError("style encoder should be skipped"))
        m.caption_norm = lambda x: x
        m.style_norm = lambda x: x
        m.speaker_encoder = lambda *a, **k: (_ for _ in ()).throw(AssertionError("speaker encoder should be skipped"))
        m.speaker_norm = lambda x: x
        m.prefix_encoder = lambda *a, **k: (_ for _ in ()).throw(AssertionError("prefix encoder should be skipped"))
        m.prefix_norm = lambda x: x

        batch = {
            "text_ids": torch.tensor([[1, 2, 3]]),
            "text_mask": torch.tensor([[True, True, True]]),
            "voice_ids": torch.tensor([[1, 2]]),
            "voice_mask": torch.tensor([[False, False]]),
            "style_ids": torch.tensor([[1, 2]]),
            "style_mask": torch.tensor([[False, False]]),
            "ref_latent": torch.zeros(1, 4, cfg.latent_dim),
            "ref_mask": torch.zeros(1, 4, dtype=torch.bool),
            "prefix_latent": torch.zeros(1, 4, cfg.latent_dim),
            "prefix_mask": torch.zeros(1, 4, dtype=torch.bool),
            "target_start": torch.tensor([0]),
        }
        cond = m.encode_conditions(batch, include_prefix=True)
        self.assertEqual(calls["text"], 1)
        self.assertEqual(calls["caption"], 0)
        self.assertFalse(bool(cond.voice_mask.any()))
        self.assertFalse(bool(cond.style_mask.any()))
        self.assertFalse(bool(cond.speaker_mask.any()))
        self.assertFalse(bool(cond.prefix_mask.any()))
        self.assertEqual(float(cond.voice.abs().max()), 0.0)
        self.assertEqual(float(cond.style.abs().max()), 0.0)
        self.assertEqual(float(cond.speaker.abs().max()), 0.0)
        self.assertEqual(float(cond.prefix.abs().max()), 0.0)

        # JointAttention.project_context skips empty masks in eval mode
        attn = JointAttention(cfg).eval()
        kv_empty = attn.project_context(cond)
        self.assertEqual(len(kv_empty), 10)
        # Voice (4,5), Style (6,7), Speaker (2,3), Prefix (8,9) are all exact zeros
        for idx in (2, 3, 4, 5, 6, 7, 8, 9):
            self.assertEqual(float(kv_empty[idx].abs().max()), 0.0)

        # rf.sample_euler_rf_cfg calls model.project_context ONCE across packed CFG bundles
        proj_batches = []
        active_cond = Conditions(
            text=torch.ones(1, 3, cfg.text_dim),
            text_mask=torch.ones(1, 3, dtype=torch.bool),
            speaker=torch.ones(1, 2, cfg.speaker_dim),
            speaker_mask=torch.ones(1, 2, dtype=torch.bool),
            voice=torch.zeros(1, 1, cfg.caption_dim),
            voice_mask=torch.zeros(1, 1, dtype=torch.bool),
            style=torch.ones(1, 2, cfg.caption_dim),
            style_mask=torch.ones(1, 2, dtype=torch.bool),
            prefix=torch.zeros(1, 1, cfg.prefix_dim),
            prefix_mask=torch.zeros(1, 1, dtype=torch.bool),
            prefix_positions=torch.zeros(1, 1, dtype=torch.long),
            target_start=torch.zeros(1, dtype=torch.long),
        )
        blk = torch.nn.Module()
        blk.attention = attn
        m.blocks = torch.nn.ModuleList([blk])
        orig_project = m.project_context
        m.project_context = lambda c: (proj_batches.append(c.text.shape[0]) or [attn.project_context(c)])
        m.velocity = lambda x_t, t, conditions, latent_mask, delta_t=None, context_kv=None: torch.zeros_like(x_t)
        m.in_proj = torch.nn.Linear(cfg.latent_dim, cfg.model_dim)
        sample_euler_rf_cfg(
            m,
            active_cond,
            torch.ones(1, 4, dtype=torch.bool),
            guidance=CfgGuidance(scale_text=3.0, scale_speaker=5.0, scale_style=5.0, min_t=0.5, min_t_style=0.7),
            num_steps=4,
            seed=0,
        )
        # Previously called 3 times (B=1, B=3, B=4 = 8 rows); now called ONCE with B=1!
        self.assertEqual(proj_batches, [1])
        del orig_project

    def test_v5_cfg_defaults_match_upstream_without_changing_v4(self):
        v5_s = voicevox_engine._sampling_settings("rf_velocity", 8, {}, is_v5=True)
        self.assertEqual(v5_s["cfg_scale_text"], 3.0)
        self.assertEqual(v5_s["cfg_scale_speaker"], 5.0)
        self.assertEqual(v5_s["cfg_scale_voice"], 3.0)
        self.assertEqual(v5_s["cfg_scale_style"], 5.0)
        self.assertEqual(v5_s["cfg_scale_tag"], 5.0)
        self.assertEqual(v5_s["cfg_min_t"], 0.5)

        v4_s = voicevox_engine._sampling_settings("rf_velocity", 8, {}, is_v5=False)
        self.assertEqual(v4_s["cfg_scale_speaker"], 3.0)
        self.assertEqual(v4_s["cfg_min_t"], 0.625)

        self.assertEqual(editor_engine.EditorAdapter._line_cfg_range({}, default=1.0), 1.0)
        self.assertEqual(editor_engine.EditorAdapter._line_cfg_range({}), 0.75)

    def test_v5_continuation_sets_retry_and_gap_trim_and_silence_helpers(self):
        from types import SimpleNamespace
        from irodori_tts_v5.audio_io import leading_silence_seconds, trailing_silence_seconds
        from irodori_tts_v5.inference_runtime import InferenceRuntime
        from irodori_tts_v5.request import RequestPlan, SamplingRequest

        sr = 48000
        wav = torch.cat([torch.zeros(sr // 2), torch.ones(sr // 2) * 0.5])
        self.assertAlmostEqual(leading_silence_seconds(wav, sr), 0.5, places=2)
        self.assertAlmostEqual(trailing_silence_seconds(wav, sr), 0.0, places=2)

        wav_tail = torch.cat([torch.ones(sr // 2) * 0.5, torch.zeros(sr // 4)])
        self.assertAlmostEqual(trailing_silence_seconds(wav_tail, sr), 0.25, places=2)

        # blockwise_lead_frames strips trailing v5 tags before checking sentence-ending punctuation
        self.assertEqual(
            tts_cli.blockwise_lead_frames("<soft>前のセリフです。</soft>"),
            tts_cli.BLOCKWISE_LEAD_AFTER_STOP,
        )
        self.assertEqual(
            tts_cli.blockwise_lead_frames("前のセリフが、[sigh]"),
            tts_cli.BLOCKWISE_LEAD_CONTINUING,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tts, backend, _ = V5SynthesizeAndApiTests()._make_v5_tts(root)
            prev_lat = torch.zeros((40, 32))
            tts.synthesize(
                text="続きです。", speaker="tsukuyomi", out_wav=Mock(),
                prefix_latent=prev_lat, prefix_prev_text="前のセリフです。",
                prefix_tail_seconds=0.12,
            )
            req_cont = backend.synthesize.call_args.args[0]
            self.assertTrue(req_cont.continuation_retry_on_cutoff)
            self.assertAlmostEqual(req_cont.continuation_tail_seconds, 0.12)
            self.assertAlmostEqual(req_cont.continuation_gap_max, tts_cli.V5_CONT_GAP_MAX)
            self.assertEqual(req_cont.continuation_lead_frames, tts_cli.V5_CONT_LEAD_FRAMES)
            self.assertEqual(req_cont.continuation_max_retries, tts_cli.V5_CONT_MAX_RETRIES)
            self.assertAlmostEqual(req_cont.continuation_tail_max, tts_cli.V5_CONT_TAIL_MAX)
            # 続きでない行には効かせない
            tts.synthesize(text="単独です。", speaker="tsukuyomi", out_wav=Mock())
            req_single = backend.synthesize.call_args.args[0]
            self.assertEqual(req_single.continuation_lead_frames, 0)
            self.assertIsNone(req_single.continuation_tail_max)

        # Verify _finish_request retries (once by default) ONLY when frame ceiling is hit with active tail
        hop = 1920
        rt = object.__new__(InferenceRuntime)
        rt.model_device = torch.device("cpu")
        rt.codec_device = torch.device("cpu")
        rt.codec = SimpleNamespace(sample_rate=sr, model=SimpleNamespace(hop_length=hop))
        rt.defaults = SimpleNamespace(max_clip_frames=1500)
        rt._kept_samples = lambda plan, latent: plan.target_samples

        def _make_plan(*, retry_enabled: bool = True, target_frames: int = 40, manual=None, **cont):
            req = SamplingRequest(
                text="続き",
                original_text="前",
                continuation_latent=torch.zeros((25, 32)),
                continuation_retry_on_cutoff=retry_enabled,
                watermark=False,
                **cont,
            )
            return RequestPlan(
                req=req,
                messages=[],
                stage_timings=[],
                uses_speaker=True,
                normalized_text="続き",
                max_text_len=512,
                max_voice_len=256,
                max_style_len=256,
                num_candidates=1,
                decode_mode="batch",
                num_steps=16,
                used_seed=1,
                guidance=req.guidance(),
                rf_options={},
                min_seconds=0.5,
                max_seconds=59.0,
                manual_seconds=manual,
                duration_scale=1.0,
                target_frames=target_frames,
                target_samples=target_frames * hop,
                history_latent=torch.zeros((25, 32)),
            )

        # Case 1: Active speech right up to target_samples -> retries ONCE with >= +15 frames
        calls = []
        plan1 = _make_plan(target_frames=40)
        rt._decode = lambda plan, lat: torch.ones((1, 1, lat.shape[1] * hop)) * 0.5
        def fake_generate(plans, **kwargs):
            calls.append(plans[0].target_frames)
            return torch.ones((1, plans[0].target_frames, 32))
        rt._generate = fake_generate
        res1 = rt._finish_request(
            plan1, torch.ones((1, 40, 32)), started=0.0, tag_scale=None, log_fn=lambda _: None
        )
        self.assertEqual(calls, [55])  # max(round(40*1.22)=49, 40+15=55) -> single retry only
        self.assertEqual(res1.audio.shape[-1], 55 * hop)

        # Case 2: Trailing silence >= 0.06s -> zero retries
        calls.clear()
        plan2 = _make_plan(target_frames=40)
        def decode_with_tail(plan, lat):
            total = lat.shape[1] * hop
            out = torch.ones((1, 1, total)) * 0.5
            out[:, :, -int(sr * 0.15):] = 0.0
            return out
        rt._decode = decode_with_tail
        rt._finish_request(
            plan2, torch.ones((1, 40, 32)), started=0.0, tag_scale=None, log_fn=lambda _: None
        )
        self.assertEqual(calls, [])

        # Case 3: find_flattening_point trimmed early -> zero retries even if tail_sil=0
        calls.clear()
        plan3 = _make_plan(target_frames=40)
        rt._decode = lambda plan, lat: torch.ones((1, 1, lat.shape[1] * hop)) * 0.5
        rt._kept_samples = lambda plan, latent: plan.target_samples - hop
        rt._finish_request(
            plan3, torch.ones((1, 40, 32)), started=0.0, tag_scale=None, log_fn=lambda _: None
        )
        self.assertEqual(calls, [])

        # Case 4: 途切れている間だけ長くし、読み終わったら止める
        rt._kept_samples = lambda plan, latent: plan.target_samples
        finish = lambda plan: rt._finish_request(
            plan, torch.ones((1, plan.target_frames, 32)), started=0.0, tag_scale=None,
            log_fn=lambda _: None)
        rt._decode = lambda plan, lat: (torch.ones((1, 1, lat.shape[1] * hop)) * 0.5
                                        if lat.shape[1] < 70 else decode_with_tail(plan, lat))
        finish(_make_plan(continuation_max_retries=3))
        self.assertEqual(calls, [55, 70])
        # Case 5: 読み終わらなくても 3 回まで。上限の長さに達したらそこで止める
        rt._decode = lambda plan, lat: torch.ones((1, 1, lat.shape[1] * hop)) * 0.5
        calls.clear()
        finish(_make_plan(continuation_max_retries=3))
        self.assertEqual(calls, [55, 70, 85])
        calls.clear()
        finish(_make_plan(target_frames=1400, continuation_max_retries=3))
        self.assertEqual(calls, [1475])  # 59 秒
        calls.clear()
        finish(_make_plan(manual=1.6, continuation_max_retries=3))
        self.assertEqual(calls, [])
        # Case 6: 余った末尾の無音は切り、latent の長さも音に合わせる。秒数を指定した行は切らない
        def decode_long_tail(plan, lat):
            out = torch.ones((1, 1, lat.shape[1] * hop)) * 0.5
            out[:, :, -sr:] = 0.0
            return out
        rt._decode = decode_long_tail
        res = finish(_make_plan(target_frames=100, continuation_tail_max=0.3))
        self.assertEqual(res.audio.shape[-1], (100 - 17) * hop)
        self.assertEqual(len(res.latents[0]), 100 - 17)
        res = finish(_make_plan(target_frames=100, manual=4.0, continuation_tail_max=0.3))
        self.assertEqual(res.audio.shape[-1], 100 * hop)

    def test_v5_cfg_zero_star_solvers_caption_cache_and_cuda_graphs(self):
        import cuda_graphs
        import trt_v5
        from stream_decode import StreamingDecode
        from irodori_tts_v5.conditions import Conditions
        from irodori_tts_v5.config import ModelConfig
        from irodori_tts_v5.duration_units import build_duration_token_layout
        from irodori_tts_v5.guidance import CfgGuidance
        from irodori_tts_v5.model import TextToLatentRFDiT
        from irodori_tts_v5.rf import _time_schedule, cfg_zero_skip_steps, sample_euler_rf_cfg

        # 1. CFG-Zero* Zero-Init skips step 0 on Sway 8/16 steps, keeps 4-step / linear intact
        s8 = _time_schedule(8, "sway", -1.0, torch.device("cpu"))
        self.assertEqual(cfg_zero_skip_steps(s8, True, 1), 1)
        self.assertEqual(cfg_zero_skip_steps(s8, False, 1), 0)
        self.assertEqual(trt_v5.v5_cfg_zero_skip_steps(8, "sway", -1.0), 1)
        self.assertEqual(trt_v5.v5_cfg_zero_skip_steps(4, "sway", -1.0), 0)
        self.assertEqual(trt_v5.v5_cfg_zero_skip_steps(8, "linear", -1.0), 0)

        cfg = ModelConfig(
            model_dim=16, num_layers=1, num_heads=2,
            text_dim=8, caption_dim=8, speaker_dim=8, prefix_dim=8,
            speaker_layers=1, speaker_heads=2, prefix_layers=1, prefix_heads=2,
            latent_dim=4, timestep_embed_dim=8, adaln_rank=4,
            use_duration_predictor=False,
        )
        m = TextToLatentRFDiT.__new__(TextToLatentRFDiT)
        torch.nn.Module.__init__(m)
        m.cfg = cfg
        m.in_proj = torch.nn.Linear(cfg.latent_dim, cfg.model_dim)
        m.blocks = torch.nn.ModuleList()
        m.eval()

        cond = Conditions(
            text=torch.ones(1, 3, cfg.text_dim),
            text_mask=torch.ones(1, 3, dtype=torch.bool),
            speaker=torch.ones(1, 2, cfg.speaker_dim),
            speaker_mask=torch.ones(1, 2, dtype=torch.bool),
            voice=torch.zeros(1, 1, cfg.caption_dim),
            voice_mask=torch.zeros(1, 1, dtype=torch.bool),
            style=torch.zeros(1, 1, cfg.caption_dim),
            style_mask=torch.zeros(1, 1, dtype=torch.bool),
            prefix=torch.zeros(1, 1, cfg.prefix_dim),
            prefix_mask=torch.zeros(1, 1, dtype=torch.bool),
            prefix_positions=torch.zeros(1, 1, dtype=torch.long),
            target_start=torch.zeros(1, dtype=torch.long),
        )
        m.project_context = lambda c: []
        eval_calls = []
        m.velocity = lambda x_t, t, conditions, latent_mask, delta_t=None, context_kv=None: (
            eval_calls.append(float(t[0].item())) or (x_t * 0.1 + 0.05)
        )
        g_cfg = CfgGuidance(scale_text=3.0, scale_speaker=5.0, min_t=0.5)

        eval_calls.clear()
        sample_euler_rf_cfg(
            m, cond, torch.ones(1, 4, dtype=torch.bool),
            guidance=g_cfg, num_steps=8, t_schedule_mode="sway", sway_coeff=-1.0,
            use_cfg_zero_star=True, rf_solver="euler",
        )
        self.assertEqual(len(eval_calls), 7)  # step 0 skipped by Zero-Init

        eval_calls.clear()
        sample_euler_rf_cfg(
            m, cond, torch.ones(1, 4, dtype=torch.bool),
            guidance=g_cfg, num_steps=8, t_schedule_mode="sway", sway_coeff=-1.0,
            use_cfg_zero_star=True, rf_solver="tail_reuse",
        )
        self.assertEqual(len(eval_calls), 6)  # step 0 + 1 redundant unguided tail step skipped

        # Verify tag branch (v_untagged) is NOT scaled by s* (preserving text*(untagged-null) + tag*(full-untagged))
        def branch_velocity(x_t, t, conditions, latent_mask, delta_t=None, context_kv=None):
            # Distinguish full (text=1, spk=1), text-drop (text_mask=False), spk-drop, and tag-drop (text=2)
            out = torch.zeros_like(x_t)
            for r in range(x_t.shape[0]):
                has_txt = bool(conditions.text_mask[r].any())
                has_spk = bool(conditions.speaker_mask[r].any())
                is_untag = has_txt and float(conditions.text[r, 0, 0].item()) == 2.0
                if not has_txt:
                    out[r] = 0.0  # null text
                elif not has_spk:
                    out[r] = 1.0
                elif is_untag:
                    out[r] = 1.0  # pure spoken words
                else:
                    out[r] = 3.0  # full = spoken words (1.0) + loud vocal tag event (+2.0)
            return out

        m.velocity = branch_velocity
        untag_pair = (torch.full_like(cond.text, 2.0), cond.text_mask.clone())
        g_tag = CfgGuidance(scale_text=3.0, scale_speaker=0.0, scale_tag=5.0, min_t=0.0, min_t_tag=0.0)
        x_zero = torch.zeros(1, 4, cfg.latent_dim)
        out_tag = sample_euler_rf_cfg(
            m, cond, torch.ones(1, 4, dtype=torch.bool),
            guidance=g_tag, num_steps=1, t_schedule_mode="linear",
            initial_noise=x_zero, untagged_text=untag_pair,
            use_cfg_zero_star=True, cfg_zero_init_steps=0,
        )
        # v = full(3) + 3*(full(3) - 0) + (5-3)*(full(3) - untag(1)) = 3 + 9 + 4 = 16; x_T = 0 + 16 * (-0.999)
        torch.testing.assert_close(out_tag, torch.full_like(x_zero, -16.0 * 0.999), atol=1e-4, rtol=1e-4)
        m.velocity = lambda x_t, t, conditions, latent_mask, delta_t=None, context_kv=None: (
            eval_calls.append(float(t[0].item())) or (x_t * 0.1 + 0.05)
        )

        for solver_name in ("ab2", "heun"):
            out_s = sample_euler_rf_cfg(
                m, cond, torch.ones(1, 4, dtype=torch.bool),
                guidance=g_cfg, num_steps=6, t_schedule_mode="sway", sway_coeff=-1.0,
                rf_solver=solver_name,
            )
            self.assertEqual(tuple(out_s.shape), (1, 4, cfg.latent_dim))
            self.assertTrue(bool(torch.isfinite(out_s).all()))

        # 2. Caption LRU cache deduplicates candidate rows & repeated utterances, clears on train()
        backbone_calls = []

        class FakeBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Linear(8, 8)

            def forward(self, ids, mask):
                backbone_calls.append(tuple(ids.shape))
                return ids.float().unsqueeze(-1).expand(-1, -1, 8)

        m.pretrained_caption_backbone = FakeBackbone()
        m.caption_encoder = lambda bb, ids, mask: bb(ids, mask)
        m.caption_norm = lambda x: x
        m.style_encoder = lambda bb, ids, mask: bb(ids, mask) * 2.0
        m.style_norm = lambda x: x

        c_ids = torch.tensor([[1, 10, 20], [1, 10, 20]])
        c_mask = torch.tensor([[True, True, True], [True, True, True]])
        y1 = m._encode_caption_cached("style", m.style_encoder, m.style_norm, c_ids, c_mask, torch.float32)
        y2 = m._encode_caption_cached("style", m.style_encoder, m.style_norm, c_ids, c_mask, torch.float32)
        self.assertEqual(backbone_calls, [(1, 3)])  # Deduplicated B=2 -> B=1, and 2nd call hit cache!
        self.assertTrue(torch.equal(y1, y2))
        self.assertEqual(tuple(y1.shape), (2, 3, 8))
        m.train(True)
        self.assertEqual(len(m.__dict__.get("_caption_cache", {})), 0)
        m.eval()

        # park_caption_backbone_swapped moves pretrained_caption_backbone to end of _modules
        self.assertGreater(vram_trim.park_caption_backbone_swapped(m, "cpu"), 0)
        self.assertEqual(list(m._modules.keys())[-1], "pretrained_caption_backbone")

        # 3. Vectorized build_duration_token_layout handles nested scopes identically
        ids_scope = torch.tensor([[100, 5, 102, 6, 103, 7, 101, 0]])
        mask_scope = torch.tensor([[True, True, True, True, True, True, True, False]])
        layout = build_duration_token_layout(
            ids_scope, mask_scope,
            bracket_codes=None,
            scope_open_ids=torch.tensor([100, 102]),
            scope_close_ids=torch.tensor([101, 103]),
        )
        self.assertEqual(layout.silent.tolist(), [True, False, True, False, True, False, True])
        # Token index 3 (id=6) is enclosed by both scope 0 (flat idx 0) and scope 1 (flat idx 2)
        self.assertEqual(layout.scope_source[3].tolist(), [0, 2])

        # 4. cuda_graphs.install installs v5 wrappers cleanly, and StreamingDecode chunks B > 1
        m._encode_text_bucketed = lambda ids, mask: torch.zeros(ids.shape[0], ids.shape[1], 8)
        m._project_context_static = lambda t, s, v, st, p: []
        installed = cuda_graphs.install(m)
        self.assertIn("text_encoder", installed)
        self.assertIn("context_kv", installed)

        sd = StreamingDecode(lambda lat: torch.ones(lat.shape[0], 1, lat.shape[1] * 4), 4, 48000)
        sd.chunk_frames = 20
        batched_audio = sd(torch.zeros(2, 80, 4))
        self.assertEqual(tuple(batched_audio.shape), (2, 1, 320))


if __name__ == "__main__":
    unittest.main()
