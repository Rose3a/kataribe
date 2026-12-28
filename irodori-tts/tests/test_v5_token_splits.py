"""v5 の分け方辞書を当てるエンコード（token_split.py）の契約テスト。

v5 には出現度の境目を当てず、辞書の語のトークンだけを片に割る（前後の区切りは変えない）。
modernbert-ja の tokenizer.json がキャッシュにあれば実物で確かめる。モデルは読まない。
辞書はアプリに同梱していないので、下の小さな辞書で確かめる。この PC に取ってきた辞書があれば、その全語も確かめる。
"""
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wrapper"))
import token_split  # noqa: E402
from token_split import (SPLIT_MARK, active_threshold, describe_tokens, find_tokenizer_json,  # noqa: E402
                         load_v5_respellings, load_v5_splits, split_token_groups, split_token_ids, v5_list_applies,
                         v5_respellings, v5_splits)

REPO = token_split.DEFAULT_TOKENIZER_REPO
RESPELLINGS = "RegExp\tRegEx\narXiv\tarchive\nPCIe\tPCI-E\nGOOGLE\tGoogle\n"
DICTIONARY = """\
対応致します\t対応|致します
キン肉マン\tキン|肉|マン
松本人志\t松本|人|志
飲み放題付\t飲み放題|付
スーパーコピー\tスーパー|コピー
MySQL\tMy|SQL
\u2581MySQL\t\u2581My|SQL
"""


def setUpModule():
    unittest.addModuleCleanup(setattr, token_split, "_V5_SPLITS", token_split._V5_SPLITS)
    token_split.use_v5_splits(token_split.parse_v5_splits(DICTIONARY, "テスト用の辞書"))
    unittest.addModuleCleanup(setattr, token_split, "_V5_RESPELLINGS", token_split._V5_RESPELLINGS)
    token_split.use_v5_respellings(token_split.parse_v5_respellings(RESPELLINGS, "テスト用の置き換え表"))


class DictionaryFileTests(unittest.TestCase):
    @unittest.skipUnless(token_split.V5_SPLITS_PATH.is_file(), "この PC に取ってきた辞書が無い")
    def test_downloaded_dictionary_leaves_out_words_that_get_worse(self):
        splits = load_v5_splits()
        # v4 の FORCE_SPLITS は v5 には当てない（楽天市場は v5 では分けないほうが言える）
        self.assertNotIn("楽天市場", splits)
        # 分けると読みが変わる語は入れない（ホクトノケン → ホクトノコブシ、アヤノゴウ → アヤノツヨシ、ハシモト → ハシシタ）
        for word in ("北斗の拳", "綾野剛", "橋下"):
            self.assertNotIn(word, splits)

    def test_comment_blank_and_bad_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "splits.tsv"
            path.write_text(
                "# メモ\n\nキン肉マン\tキン|肉|マン\t確かめた日\n"
                "GOOGLE\tGoogle\t大文字小文字置換\nSOFTWARE\tSoft|ware\t正規化＋分割\n",
                encoding="utf-8",
            )
            self.assertEqual(
                load_v5_splits(path),
                {
                    "キン肉マン": ("キン", "肉", "マン"),
                    "GOOGLE": ("Google",),
                    "SOFTWARE": ("Soft", "ware"),
                },
            )
            path.write_text("# メモだけ\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "語が 1 つもありません"):
                load_v5_splits(path)
            for bad in ("キン肉マン\tキン|肉\n", "キン肉マン\tキン肉マン\n", "キン肉マン\tキン||肉|マン\n", "キン肉マン\n"):
                path.write_text(bad, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "1 行目"):
                    load_v5_splits(path)
            self.assertEqual(load_v5_splits(Path(tmp) / "none.tsv"), {})

    def test_respellings_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "respell.tsv"
            path.write_text("# メモ\n\narXiv\tarchive\t確かめた日\n", encoding="utf-8")
            self.assertEqual(load_v5_respellings(path), {"arXiv": "archive"})
            for bad in ("arXiv\n", "arXiv\tarXiv\n", "\tarchive\n"):
                path.write_text(bad, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "1 行目"):
                    load_v5_respellings(path)
            self.assertEqual(load_v5_respellings(Path(tmp) / "none.tsv"), {})

    def test_applies_only_to_v5_without_the_threshold_override(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IRODORI_V5_TOKEN_SPLIT", None)
            self.assertTrue(v5_list_applies(REPO, "v5"))
            self.assertTrue(v5_list_applies(None, "v5"))
            self.assertFalse(v5_list_applies(REPO, "v4"))
            self.assertFalse(v5_list_applies(REPO, None))
            self.assertFalse(v5_list_applies("google/t5gemma-2-1b-1b", "v5"))
        with patch.dict(os.environ, {"IRODORI_V5_TOKEN_SPLIT": "1"}):
            self.assertFalse(v5_list_applies(REPO, "v5"))  # 試験用に境目を当てるときは辞書は使わない


@unittest.skipUnless(find_tokenizer_json(REPO), "modernbert-ja の tokenizer.json がキャッシュに無い")
class RealTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer
        cls.tok = Tokenizer.from_file(str(find_tokenizer_json(REPO)))
        tok = cls.tok
        cls.hf = types.SimpleNamespace(
            backend_tokenizer=tok,
            encode=lambda text, add_special_tokens=False: tok.encode(text, add_special_tokens=False).ids)

    def ids(self, text, **kwargs):
        with active_threshold(None, **kwargs):
            return split_token_ids(self.hf, text)

    def tokens(self, ids):
        return [self.tok.id_to_token(i) for i in ids]

    def test_only_listed_tokens_are_split_and_neighbours_stay(self):
        text = "今日は対応致します。キン肉マンが来た"
        plain = self.ids(text)
        self.assertEqual(self.tokens(plain), ["今日は", "対応致します", "。", "キン肉マン", "が来た"])
        listed = self.ids(text, listed=True)
        self.assertEqual(self.tokens(listed), ["今日は", "対応", "致します", "。", "キン", "肉", "マン", "が来た"])
        # 辞書の語が無い文は元のまま（-13 なら分けられる 楽天市場 も分けない）
        for other in ("楽天市場で服を買う", "ランナーがゴールした"):
            self.assertEqual(self.ids(other, listed=True), self.ids(other))
        # 境目を当てているときは辞書ではなく境目で分ける
        with active_threshold(-13.0, listed=True):
            self.assertIn(self.tok.token_to_id("楽天"), split_token_ids(self.hf, "楽天市場"))

    def use(self, splits):
        """このテストのあいだだけ、辞書を替える。"""
        self.addCleanup(token_split.use_v5_splits, v5_splits())
        token_split.use_v5_splits(splits)

    def test_every_dictionary_word_splits_into_its_pieces(self):
        downloaded = load_v5_splits()  # この PC に取ってきた辞書。無ければ空
        for splits in (v5_splits(), downloaded):
            self.use(splits)
            for word, pieces in splits.items():
                self.assertEqual(self.tokens(self.ids(word, listed=True)), list(pieces), word)

    def test_new_dictionary_takes_effect_on_a_loaded_tokenizer(self):
        text = "源泉徴収票が届く"
        self.assertEqual(self.ids(text, listed=True), self.ids(text))
        self.assertFalse(token_split._mentions_v5_split(text))
        self.use({**v5_splits(), "源泉徴収票": ("源泉", "徴収", "票")})
        self.assertEqual(self.tokens(self.ids(text, listed=True))[:3], ["源泉", "徴収", "票"])
        self.assertTrue(token_split._mentions_v5_split(text))

    def test_row_with_a_leading_space_mark_is_found_in_the_text(self):
        # 語の頭の ▁ は、文の中では空白。▁ の付いた行しか無い語も、見落とさずに割る
        text = "This is HashMap here."
        self.use({"\u2581HashMap": ("\u2581Hash", "Map")})
        self.assertTrue(token_split._mentions_v5_split(text))
        self.assertEqual(self.tokens(self.ids(text, listed=True))[2:4], ["\u2581Hash", "Map"])

    def test_case_replacement_and_case_split_in_dictionary(self):
        # 1 トークンの大文字小文字置換と、正規化＋分割の両方が分け方辞書だけで効き、タグ内は保つ
        self.addCleanup(token_split.use_v5_respellings, v5_respellings())
        token_split.use_v5_respellings({})
        self.use({
            "GOOGLE": ("Google",),
            "SOFTWARE": ("Soft", "ware"),
            "\u2581DEFAULT": ("\u2581default",),
        })
        self.assertIn("Google", self.tokens(self.ids("昨日、GOOGLEの話", listed=True)))
        self.assertIn("Google", self.tokens(self.ids("Many search on GOOGLE.", listed=True)))
        soft_tokens = self.tokens(self.ids("昨日、SOFTWAREの話", listed=True))
        self.assertIn("Soft", soft_tokens)
        self.assertIn("ware", soft_tokens)
        self.assertIn("\u2581default", self.tokens(self.ids("The DEFAULT setting", listed=True)))
        tagged = self.tokens(self.ids("[GOOGLE]<whisper>SOFTWARE</whisper>", listed=True))
        self.assertIn("GOOGLE", tagged)
        self.assertIn("Soft", tagged)
        self.assertIn("ware", tagged)

    def test_without_a_dictionary_the_other_rules_still_apply(self):
        # 分け方辞書をまだ取れていなくても、置き換え表と、空白の直後の日本語の切り離しは効く
        self.use({})
        self.assertEqual(self.ids("対応致します", listed=True), self.ids("対応致します"))
        self.assertFalse(token_split._mentions_v5_split("対応致します"))
        self.assertIn("\u2581archive", self.tokens(self.ids("The paper was posted on arXiv.", listed=True)))
        self.assertEqual(self.tokens(self.ids("今日は 送料無料です", listed=True)), ["今日は", "\u2581", "送料無料", "です"])

    def test_tags_and_split_mark(self):
        text = "[laughing] 対応致します<whisper>キン肉マン</whisper>"
        listed = self.tokens(self.ids(text, listed=True))
        self.assertIn("対応", listed)
        self.assertIn("キン", listed)
        joined = "".join(listed)
        self.assertIn("[laughing]", joined)
        self.assertIn("<whisper>", joined)
        self.assertIn("</whisper>", joined)
        # 見えない区切りとも一緒に使える
        marked = self.tokens(self.ids(f"対応致します{SPLIT_MARK}キン肉マン", listed=True))
        self.assertEqual(marked, ["対応", "致します", "キン", "肉", "マン"])

    def test_hand_written_bars_give_the_same_tokens_as_the_dictionary(self):
        from text_cleanup import clean_pasted_text
        for word, line in (("松本人志", "父は{}のファンだ。"), ("飲み放題付", "ビール{}で予約した。")):
            pieces = v5_splits()[word]
            written = clean_pasted_text(line.format("|".join(pieces)), preserve_tags=True)
            self.assertEqual(self.ids(written), self.ids(line.format(word), listed=True), word)
            self.assertNotEqual(self.ids(written), self.ids(line.format(word)), word)

    def test_space_prefixed_token_and_respellings(self):
        # 英語の文の途中の MySQL は「▁MySQL」の 1 トークン。▁ 付きの行で割る（文頭・日本語の中の MySQL は ▁ の無い行で割る）
        self.assertEqual(self.tokens(self.ids("The site stores its data in MySQL.", listed=True))[-3:], ["\u2581My", "SQL", "."])
        self.assertEqual(self.tokens(self.ids("MySQLで管理", listed=True)), ["My", "SQL", "で", "管理"])
        # 置き換えは辞書を当てるときだけ。前後が英数字の所とタグの中は替えない
        self.assertIn("\u2581archive", self.tokens(self.ids("The paper was posted on arXiv.", listed=True)))
        self.assertNotIn("\u2581archive", self.tokens(self.ids("The paper was posted on arXiv.")))
        joined = "".join(self.tokens(self.ids("RegExps と <soft>PCIe</soft>", listed=True)))
        self.assertIn("RegExps", joined)
        self.assertIn("PCI-E", joined)
        self.assertIn("<soft>", joined)
        self.assertIn("RegExp", "".join(self.tokens(self.ids("[RegExp] だけ", listed=True))))
        for word, spelling in v5_respellings().items():
            self.assertEqual("".join(self.tokens(self.ids(f"see {word}.", listed=True))).replace("\u2581", " "), f"see {spelling}.", word)

    def test_respelling_inside_a_joined_word(self):
        # GOOGLEMAP → GOOGLE|MAP のように割れたら、GOOGLE のトークンだけを Google に替える
        self.assertEqual(self.tokens(self.ids("GOOGLEMAP", listed=True)), ["Google", "MAP"])
        self.assertEqual(self.tokens(self.ids("GOOGLEMAP")), ["GOOGLE", "MAP"])
        self.assertEqual(self.tokens(self.ids("RegExps", listed=True)), ["RegExp", "s"])  # 長さが変わる置き換えは単独の語だけ
        self.assertIn("GOOGLE", self.tokens(self.ids("[GOOGLEMAP] だけ", listed=True)))
        with active_threshold(None, listed=True):
            self.assertEqual(split_token_groups(self.hf, "GOOGLEMAP"), [None, None])

    def test_space_before_japanese_is_detached(self):
        # 空白の直後の日本語が 1 つのトークン（▁送料無料）になったら ▁ と残りに切り離す。残りには辞書も効く
        self.assertEqual(self.tokens(self.ids("今日は 送料無料です", listed=True)), ["今日は", "\u2581", "送料無料", "です"])
        self.assertEqual(self.tokens(self.ids("今日は 送料無料です")), ["今日は", "\u2581送料無料", "です"])
        self.assertEqual(self.tokens(self.ids("楽天 スーパーコピー", listed=True))[1:], ["\u2581", "スーパー", "コピー"])
        # 普通の「▁＋語」と英語の ▁ 付きの語、全角空白はそのまま
        self.assertEqual(self.tokens(self.ids("朝は 天気", listed=True)), ["朝は", "\u2581", "天気"])
        self.assertEqual(self.tokens(self.ids("are you sure?", listed=True)), ["are", "\u2581you", "\u2581sure", "?"])
        self.assertEqual(self.tokens(self.ids("今日は\u3000送料無料", listed=True)), ["今日は", "\u3000", "送料無料"])

    def test_groups_follow_the_split_tokens(self):
        text = "対応致します。キン肉マン"
        with active_threshold(None, listed=True):
            ids = split_token_ids(self.hf, text)
            groups = split_token_groups(self.hf, text)
        self.assertEqual(len(groups), len(ids))
        self.assertEqual(groups, [0, 0, None, 1, 1, 1])
        with active_threshold(None):
            self.assertEqual(split_token_groups(self.hf, text), [None] * 3)

    def test_describe_tokens_on_v5(self):
        text_tokenizer = types.SimpleNamespace(tokenizer=self.hf)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IRODORI_V5_TOKEN_SPLIT", None)
            view = describe_tokens(["楽天市場で対応致します"], text_tokenizer, -13.0, REPO, model_generation="v5")
            off = describe_tokens(["対応致します"], text_tokenizer, None, REPO, model_generation="v5")
        self.assertTrue(view["applies"])
        self.assertTrue(view["listed"])
        res = view["results"][0]
        self.assertEqual([t["text"] for t in res["original"]], ["楽天市場", "で", "対応致します"])
        self.assertEqual([t["low"] for t in res["original"]], [False, False, True])
        self.assertEqual([t["text"] for t in res["tokens"]], ["楽天市場", "で", "対応", "致します"])
        # 全体の境目が none なら辞書も当てない
        self.assertFalse(off["applies"])
        self.assertEqual([t["text"] for t in off["results"][0]["tokens"]], ["対応致します"])

    def test_describe_tokens_shows_case_replacements_and_respellings(self):
        text_tokenizer = types.SimpleNamespace(tokenizer=self.hf)
        self.addCleanup(token_split.use_v5_respellings, v5_respellings())
        self.use({
            "GOOGLE": ("Google",),
            "SOFTWARE": ("Soft", "ware"),
            "\u2581DEFAULT": ("\u2581default",),
        })
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IRODORI_V5_TOKEN_SPLIT", None)
            # 1 トークン置換・正規化分割（置き換え表なしでも分け方辞書だけで表示に反映される）
            token_split.use_v5_respellings({})
            view = describe_tokens(
                ["昨日、GOOGLEとSOFTWAREの話", "The DEFAULT setting"],
                text_tokenizer,
                -13.0,
                REPO,
                model_generation="v5",
            )
            jp = view["results"][0]
            jp_tokens = {t["text"]: t for t in jp["tokens"]}
            self.assertIn("Google", jp_tokens)
            self.assertTrue(jp_tokens["Google"].get("changed"))
            self.assertEqual(jp_tokens["Google"].get("from"), "GOOGLE")
            self.assertIn("Soft", jp_tokens)
            self.assertIn("ware", jp_tokens)
            self.assertTrue(jp_tokens["Soft"].get("changed"))
            self.assertEqual(jp_tokens["Soft"].get("from"), "SOFTWARE")
            self.assertTrue(jp_tokens["ware"].get("changed"))
            self.assertEqual(jp_tokens["ware"].get("from"), "SOFTWARE")
            self.assertFalse(jp_tokens["昨日"].get("changed"))

            en = view["results"][1]
            self.assertEqual([t["text"] for t in en["tokens"]], ["The", " default", " setting"])
            self.assertFalse(en["tokens"][0].get("changed"))
            self.assertTrue(en["tokens"][1].get("changed"))
            self.assertEqual(en["tokens"][1].get("from"), " DEFAULT")
            self.assertFalse(en["tokens"][2].get("changed"))

            # 置き換え表（長さが変わる語・つながった語・タグ保護）
            token_split.use_v5_respellings(token_split.parse_v5_respellings(RESPELLINGS, "テスト用の置き換え表"))
            resp = describe_tokens(
                ["The paper was posted on arXiv.", "GOOGLEMAP", "[GOOGLE]<whisper>arXiv</whisper>"],
                text_tokenizer,
                -13.0,
                REPO,
                model_generation="v5",
            )
            arxiv = resp["results"][0]
            self.assertEqual(
                [t["text"] for t in arxiv["tokens"]],
                ["The", " paper", " was", " posted", " on", " archive", "."],
            )
            self.assertTrue(arxiv["tokens"][5].get("changed"))
            self.assertIn("arXiv", arxiv["tokens"][5].get("from", ""))
            # 長さが変わっても後ろの "." や前の語は変更扱いにならない
            self.assertFalse(arxiv["tokens"][0].get("changed"))
            self.assertFalse(arxiv["tokens"][6].get("changed"))
            self.assertTrue(any(t["low"] for t in arxiv["original"] if "ar" in t["text"] or "Xiv" in t["text"]))
            self.assertFalse(arxiv["original"][-1]["low"])

            joined = resp["results"][1]
            self.assertEqual([t["text"] for t in joined["tokens"]], ["Google", "MAP"])
            self.assertTrue(joined["tokens"][0].get("changed"))
            self.assertEqual(joined["tokens"][0].get("from"), "GOOGLE")
            self.assertFalse(joined["tokens"][1].get("changed"))

            tagged = resp["results"][2]
            texts = [t["text"] for t in tagged["tokens"]]
            self.assertIn("GOOGLE", texts)
            self.assertIn("archive", texts)
            google_tok = next(t for t in tagged["tokens"] if t["text"] == "GOOGLE")
            archive_tok = next(t for t in tagged["tokens"] if t["text"] == "archive")
            self.assertTrue(google_tok["tag"])
            self.assertFalse(google_tok.get("changed"))
            self.assertTrue(archive_tok.get("changed"))
            self.assertEqual(archive_tok.get("from"), "arXiv")

    def test_install_split_encoding_keeps_the_original_path_without_listed_words(self):
        import torch

        class Fake:
            add_bos = True
            bos_token_id = 1
            pad_token_id = 0

            def __init__(self, hf):
                self.tokenizer = hf
                self.calls = 0

            def encode(self, text, add_bos=None):
                self.calls += 1
                return torch.tensor([9])

        fake = Fake(self.hf)
        token_split.install_split_encoding(fake)
        with active_threshold(None, listed=True):
            self.assertEqual(fake.encode("こんにちは").tolist(), [9])
            self.assertEqual(fake.calls, 1)
            ids = fake.encode("対応致します").tolist()
        self.assertEqual(fake.calls, 1)
        self.assertEqual(self.tokens(ids[1:]), ["対応", "致します"])
        self.assertEqual(ids[0], 1)


class EngineTests(unittest.TestCase):
    def adapter(self, generation, threshold="-13"):
        import voicevox_engine
        adapter = voicevox_engine.VoicevoxAdapter.__new__(voicevox_engine.VoicevoxAdapter)
        adapter.model_generation = generation
        adapter.text_tokenizer_repo = REPO
        adapter.token_split_threshold = threshold
        adapter.lock = threading.Lock()
        return adapter

    def test_split_listed_follows_the_model_and_the_global_setting(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IRODORI_V5_TOKEN_SPLIT", None)
            self.assertTrue(self.adapter("v5").split_listed())
            self.assertIsNone(self.adapter("v5").split_threshold())
            self.assertFalse(self.adapter("v5", "none").split_listed())
            self.assertFalse(self.adapter("v4").split_listed())
            self.assertEqual(self.adapter("v4").split_threshold(), -13.0)
        with patch.dict(os.environ, {"IRODORI_V5_TOKEN_SPLIT": "1"}):
            self.assertFalse(self.adapter("v5").split_listed())

    def test_synthesize_turns_the_dictionary_on_for_v5_lines(self):
        seen = []
        adapter = self.adapter("v5")
        adapter._synthesize = lambda query, speaker_id, options: seen.append(token_split._LISTED.get()) or b""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IRODORI_V5_TOKEN_SPLIT", None)
            adapter.synthesize({"irodori_text": "対応致します"}, 1)
            adapter.synthesize({"irodori_text": "対応致します", "irodori_token_split": "off"}, 1)
        self.assertEqual(seen, [True, False])


if __name__ == "__main__":
    unittest.main()
