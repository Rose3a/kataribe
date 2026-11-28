"""Reference outputs of the REAL Python front-end, for the Rust checker (frontend-check).

    set CUDA_VISIBLE_DEVICES=
    .local\\venv\\Scripts\\python.exe -I -X utf8 work\\rust_engine\\crates\\frontend\\tools\\make_refs.py

Writes tools/refs/refs.jsonl (one JSON object per line) and tools/refs/test_user_dictionary.json.
Per text: engine text (5 option sets), next-line engine text, kana, normalized text, model input
(ids/mask/edge mask/last token) for split -13+bunsetsu / -13 / none / -10+bunsetsu on the engine text
and on the raw text, lookahead join with the next text, describe_tokens, and engine text with a test
user dictionary. Also caption tokens and a user-dictionary API sequence (make_word/put/delete/import).
Runs on the CPU only.
"""
from __future__ import annotations

import ast
import csv
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
BOX = HERE.parents[4]
WRAPPER = BOX / "irodori-tts" / "wrapper"
REPO = BOX / "runtime" / "trt-lab" / "repo"
TOKENIZER_DIR = (BOX / ".cache" / "huggingface" / "hub" / "models--rose3--Irodori-TTS-v4.1-Small-Blockwise"
                 / "snapshots" / "4bf7635c28a4f0da34e011e0ef8990a748904304" / "tokenizer")
OUT_DIR = HERE / "refs"
sys.path[:0] = [str(WRAPPER), str(REPO)]

import torch  # noqa: E402

from irodori_tts.inference_runtime import LOOKAHEAD_SEPARATOR, InferenceRuntime  # noqa: E402
from irodori_tts.text_normalization import normalize_text  # noqa: E402
from irodori_tts.tokenizer import PretrainedTextTokenizer  # noqa: E402

import bunsetsu  # noqa: E402
import length_check  # noqa: E402
import token_split  # noqa: E402
from reading_dictionary import BUILTIN_READINGS, READING_DICTIONARY, ReadingDictionary, make_word  # noqa: E402
from text_cleanup import clean_pasted_text  # noqa: E402

MAX_TEXT_CHARS = 256  # voicevox_engine.MAX_TEXT_CHARS
REPO_ID = "sbintuitions/modernbert-ja-310m"

# engine text option sets: name -> (acting_tags, english, kana_style, spacing)
ENGINE_OPTIONS = {
    "d": (True, "katakana", "katakana", "keep"),
    "noact": (False, "katakana", "katakana", "keep"),
    "hj": (True, "hiragana", "hiragana", "join"),
    "off": (True, "off", "katakana", "keep"),
    "kj": (True, "katakana", "hiragana", "join"),
}
# split configs: name -> (threshold, bunsetsu)
SPLITS = {"b13": (-13.0, True), "n13": (-13.0, False), "none": (None, False), "b10": (-10.0, True)}


# ------------------------------------------------------------------ corpus
def str_constants(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def csv_column(path: Path, column: str) -> list[str]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [row[column] for row in csv.DictReader(f) if row.get(column) is not None]


ADVERSARIAL = [
    # English / acronyms
    "I love you", "The Legend of Zelda の server", "GitHub Actions を使う", "iPhone15Pro が出た", "ROCK'N ROLL",
    "O'Brien さん", "don't stop", "state-of-the-art", "NASA と JAXA", "HTML5 と CSS3", "AI・IoT・DX", "Wi-Fi",
    "e-mail", "Mr. Smith と Dr. Who", "Ms.Kim", "Mrs. Brown", "p.12-15 を参照", "pp. 3〜5", "vol.3", "ch.12",
    "ver.2.0.1", "ver.200009", "Ver. 10", "No.1", "No. 5", "no.7", "№5", "℡", "Ⅲ世", "第Ⅱ章", "ファイナルファンタジーⅦ",
    "ⅻ", "Ⅻ番目", "ｶﾀｶﾅ", "ｶﾞｷﾞｸﾞ", "ﾊﾟﾋﾟﾌﾟ", "ＡＢＣ１２３！", "Ｈｅｌｌｏ！　world（カタカナ）＋１２３", "zzzxxyy",
    "kataribe", "Irodori github gradio", "A DMM i love you", "OK", "ok", "Okay", "IT企業", "It is", "it", "AM", "am",
    "programming language", "beautiful kingdom", "different player power", "computer quick", "happy fashion",
    "national seven open", "piano window productivity university", "cat bed", "here care car for", "table",
    "SuperCalifragilistic", "xyzzy", "qwrtp", "Pokémon", "naïve café", "smartphone", "YouTuber", "CEO", "GCP",
    "usb", "USB", "api", "I", "a", "A", "x", "MySQL", "PostgreSQL", "JavaScript", "TypeScriptで書く",
    "McDonald's", "rock’n’roll", "it's", "I'm", "you're", "won't", "Tokyo Osaka Kyoto", "pan", "kam", "Hokkaido",
    # numbers, units, dates, times
    "10km", "5 kg", "3cm²", "25℃", "-5℃", "最低気温-5℃", "−3℃", "10時-12時", "5-10分", "03-1234-5678",
    "〒100-0001", "〒1000001", "〒", "2024/10/11", "2024-1-5", "1999.12.31", "12:30", "9:05", "16:9", "24:00",
    "25:00", "AM9:00", "9:00 PM", "a.m.10:00", "10時 pm", "1st", "2nd", "3rd", "4th", "21st", "100th", "0th", "007th",
    "¥1,000", "￥500", "$100", "$ 3.5万", "€30", "£5", "1,000,000円", "12345人", "100000人", "1000000000000人",
    "1234567890123456789", "1,234,567,890,123,456,789,012円", "10000000000000000円", "12,345.67円", "1,0000",
    "3.14", "-3", "(-3)", "x-3", "は-3", "=-3", "100-200円", "1999-2000年", "3×4", "HUNTER×HUNTER", "SPY×FAMILY",
    "○×", "○ ×", "10÷2", "±5", "≒100", "≒", "≈", "≠", "≧", "≦", "≥", "100万円〜", "1〜3", "5人~", "10時～",
    "20240917", "注文番号は20240917です。", "料金は1234円です。", "12345", "１２３４５円",
    # laughing w, URLs
    "草www", "それなw", "wwww", "笑w", "https://www.example.com/path?q=1&r=2", "http://example.org", "www.google.com",
    "user@example.com",
    # emoji
    "😀", "👨‍👩‍👧‍👦", "😮‍💨", "🏳️‍🌈", "👍🏽", "a‍b", "‍", "ZWJ‍😀", "😀‍", "❤️‍🔥",
    "🫨 新しい絵文字", "\U0001FAE8", "😀" * 120,
    # acting tags
    "[laughing]", "[laughs harder] そうなの", "<sigh>", "(laughs)", "（笑）", "(仮)", "（注）", "*giggles*", "|mm-hmm|",
    "|Zelda|", "｜mm｜", '<break time="1.5s"/>', "<break time='500ms'>", '<BREAK TIME="2S"/>', "<break/>",
    "<break>", "<break time=99999s>", '<breaK time="1s">', '<break tİme="1s">', "<break time=1ſ>",
    "[S1] こんにちは [S2] やあ", "</laughter>", "<laughter>ははは</laughter>", "[whispers sweetly]",
    "[strong French accent]", "[/laugh]", "[ laugh ]", "Hello [laugh] world", "Hello[laugh]world", "(sad story)",
    "(sobbing)", "(sighs)", "[crying loudly]", "<|user|>", "<|laugh|>", "［笑い］", "＜ため息＞", "（ため息）",
    "[short pause]", "[long pause]", "<short pause>", "[clears throat]", "[uh huh]", "(gasps)", "[breathing heavily]",
    "[happy]", "[angry]", "[narrator]", "[sfx: door]", "[music]", "[laughing_hard]", "[mm-hmm]", "*sigh*",
    # HTML, ruby, breaks
    "<br>", "<BR/>", "<p>段落</p>", "1行目<br/>2行目", "|漢字《かんじ》", "｜東京《とうきょう》", "漢字《かんじ》を読む",
    "東京《とうきょう》タワー", "《かんじ》",
    "&amp; &lt; &gt; &quot; &#39; &nbsp;x &copy; &#x41; &#128512; &hellip; &notin; &ampx; &zzzz;", "Q&A", "A&B",
    "Tom&Jerry", "&#0;", "&#55296;", "&#128;", "&#x80;", "&#11;", "&#65534;", "&#x10FFF;", "&NotEqualTilde;",
    "a\r\nb", "一行目\n二行目", "一行目。\n\n二行目", "一行目\r二行目", "改行 区切り 段落\x85NEL\x0bVT\x0cFF",
    "■ 項目1\n● 項目2\n・項目3\n※注意", "→次へ", "※1 注記", "★☆", "* 箇条書き", "  ・字下げ",
    "①②③⑩⑳㉑㊿❶", "…", "‥", "......", "...", "..", "。。。", "「」", "「こんにちは」", "（「入れ子」）", "【告知】",
    "『タイトル』", "「a」「b」", "(()", "「「x」」",
    # whitespace / empty
    "", " ", "　", "\t", "　　", "\n", " \n ", "\x1c", "\x1f値", " nbsp", "⁣", "⁣⁣",
    "​", "﻿先頭", "­",
    # split notation
    "浦和|レッズ", "ゼルダ[ZW]の伝説", "浦和⁣レッズ", "|", "[ZW]", "a|b|c",
    # vocabulary split words
    "セブンイレブンで楽天市場を見る。", "代表取締役社長", "東京都港区", "ゼルダの伝説", "浦和レッズ", "リノベーション",
    "イベルメクチン", "ミノキシジル", "フォルダ", "ティック", "ピーター", "市区町村", "一般社団法人", "心筋梗塞",
    "高田馬場", "アーユルヴェーダ", "瀬戸内海", "かならず", "わからず", "ありがとうございます。",
    # unicode
    "\x00", "あ\x00い", "é", "́", "가", "\U0001E030", "\U0001CCF0", "\U00011F00",
    "\U0001D538\U0001D539", "ﬁ", "㍻", "㈱", "™", "®", "©", "℠", "Å", "Ω", "ﾞ", "゛", "ﾟ", "㌔㍍", "㎞", "K", "ſ",
    "x", "\U000F0000", "\U0010FFFF", "�", "￿",
    # long lines (> 255 tokens)
    "あいうえお" * 100, "これは長い文です。" * 60, "The quick brown fox jumps over the lazy dog. " * 30,
    "浦和レッズ" * 120, "ゼルダの伝説、" * 80, ("吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。"
                                           "何でも薄暗いじめじめした所でニャーニャー泣いていた事だけは記憶している。") * 6,
]


def fuzz(count: int, seed: int = 20261127) -> list[str]:
    """Random lines glued from fragments that touch the rules (fixed seed, so the refs are reproducible)."""
    import random
    rng = random.Random(seed)
    builtin = json.loads((WRAPPER / "data" / "builtin_readings.json").read_text(encoding="utf-8"))
    surfaces = [e["surface"] for e in builtin["entries"]] + [e["surface"] for e in builtin["units"]]
    fragments = [
        "東京", "漢字", "浦和レッズ", "ゼルダの伝説", "セブンイレブン", "代表取締役", "です。", "ます", "が", "を", "は", "、", "。",
        "！", "？", "!", "?", "…", "‥", "...", "〜", "～", "~", "ー", "・", "「", "」", "『", "』", "（", "）", "(", ")", "【", "】",
        "[", "]", "<", ">", "＜", "＞", "［", "］", "|", "｜", "*", "&", ";", "#", "x", "/", "\\", ":", "：", "-", "−", "‐", "—",
        "+", "=", "%", "$", "¥", "￥", "€", "£", "°C", "℃", "×", "✕", "÷", "±", "≒", "≈", "≠", "≧", "≦", "○", "●", "◯", "〇",
        "→", "⇒", "■", "※", "★", "•", "①", "⑳", "㊿", "❶", "Ⅲ", "ⅶ", "第", "章", "番目", "№", "™", "©", "〒", "w", "W",
        "www", "http://", "https://www.", ".com", "@", " ", "  ", "　", "\t", "\n", "\r\n", "\r", "\n\n", "\x0b",
        " ", " ", "​", "‍", "⁣", "️", "́", "゙", "ｶ", "ﾞ", "ﾟ", "ｱｲｳ", "ＡＢＣ", "１２３",
        "😀", "😮", "💨", "👍", "🏽", "❤", "🫨", "\U0001E030", "\U0001CCF0", "", "",
        "", "", "laugh", "laughing", "sigh", "sighs", "whispers", "pause", "break", "time=", "\"1.5s\"", "500ms", "/>", "S1",
        "笑", "ため息", "間", "(笑)", "[laughing]", "<sigh>", "(laughs)", "*giggles*", "|mm-hmm|", "<br>", "<p>", "</p>",
        "&amp;", "&lt;", "&#39;", "&#x41;", "&nbsp;", "&notin;", "&ampx;", "&#0;", "《", "》", "|漢字《かんじ》", "東京《とうきょう》",
        "Hello", "world", "I", "a", "AI", "IT", "it", "OK", "iPhone", "GitHub", "ROCK'N", "don't", "e-mail", "state-of-the-art",
        "NASA", "HTML5", "Dr.", "Mr.", "Mrs.", "Ms.", "p.", "pp.", "vol.", "ch.", "No.", "ver.", "Ver.", "AM", "PM", "a.m.",
        "st", "nd", "rd", "th", "km", "kg", "cm²", "m", "L",
    ]
    digits = ["0", "1", "5", "9", "10", "12", "24", "25", "30", "59", "99", "100", "1,000", "12,345", "123456",
              "1234567", "20240917", "2024", "1999", "03", "007", "3.14", "0.5", "10000000000000000"]
    out = []
    for _ in range(count):
        n = rng.randint(1, 14)
        parts = []
        for _ in range(n):
            r = rng.random()
            if r < 0.45:
                parts.append(rng.choice(fragments))
            elif r < 0.75:
                parts.append(rng.choice(digits))
            else:
                parts.append(rng.choice(surfaces))
        out.append("".join(parts))
    return out


def fuzz_chars(count: int, seed: int = 1127) -> list[str]:
    """Random lines of single characters from ranges where Python's Unicode handling matters
    (NFKC incl. code points assigned after Unicode 14, \\s, combining marks, private-use marks)."""
    import random
    rng = random.Random(seed)
    ranges = [(0x20, 0x7E, 30), (0x3041, 0x30FF, 15), (0x4E00, 0x9FFF, 10), (0xFF01, 0xFF9F, 8), (0x2000, 0x206F, 5),
              (0x2100, 0x218F, 4), (0x2190, 0x2BFF, 4), (0x2460, 0x24FF, 3), (0x3000, 0x303F, 4), (0x3200, 0x33FF, 3),
              (0x0300, 0x036F, 2), (0x3099, 0x309C, 2), (0x1F300, 0x1FAFF, 5), (0xFE00, 0xFE0F, 2), (0xE000, 0xE012, 2),
              (0x80, 0x24F, 3), (0x1100, 0x11FF, 1), (0xAC00, 0xD7A3, 1), (0x1D400, 0x1D7FF, 2), (0x1E000, 0x1E0FF, 2),
              (0x1CC00, 0x1CEBF, 2), (0x11F00, 0x11F5F, 1), (0x0, 0x1F, 2), (0x10000, 0x2FFFF, 2)]
    weights = [w for _, _, w in ranges]
    out = []
    for _ in range(count):
        chars = []
        for _ in range(rng.randint(1, 30)):
            lo, hi, _ = rng.choices(ranges, weights)[0]
            chars.append(chr(rng.randint(lo, hi)))
        out.append("".join(chars))
    return out


def corpus() -> list[str]:
    texts: list[str] = []
    texts += csv_column(BOX / "work" / "bench_cer" / "items.csv", "文")
    texts += [s for s in str_constants(BOX / "work" / "special_chars" / "sentences.py")]
    for name in ("manifest.csv", "manifeste2e_.csv", "manifestman_.csv"):
        texts += csv_column(BOX / "work" / "numbers" / name, "文")
    texts += str_constants(BOX / "work" / "numbers" / "run.py")
    texts += str_constants(BOX / "work" / "line_breaks" / "run.py")
    for name in ("test_text_cleanup.py", "test_reading_dictionary.py", "test_english_reading.py",
                 "test_acting_tags.py", "test_bunsetsu.py", "test_token_split.py"):
        texts += str_constants(BOX / "irodori-tts" / "tests" / name)
    texts += ADVERSARIAL
    texts += fuzz(3000)
    texts += fuzz_chars(2500)
    seen, out = set(), []
    for t in texts:
        try:
            t.encode("utf-8")
        except UnicodeEncodeError:
            continue  # lone surrogates cannot go through JSON to Rust
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


# ------------------------------------------------------------------ model input
def make_tokenizer(split_encoding: bool) -> PretrainedTextTokenizer:
    tok = PretrainedTextTokenizer.from_pretrained(str(TOKENIZER_DIR), add_bos=True, local_files_only=True)
    if split_encoding:
        token_split.install_split_encoding(tok)
    return tok


TEXT_TOK = make_tokenizer(True)
CAPTION_TOK = make_tokenizer(False)
DESCRIBE_TOK = make_tokenizer(False)  # never used for padded batch_encode (see the report about truncation)
class FakeRuntime:
    """Just enough of InferenceRuntime to run its real _duration_edge_mask / _keep_duration_tokens."""
    tokenizer = TEXT_TOK
    _duration_edge_mask = InferenceRuntime._duration_edge_mask
    _keep_duration_tokens = InferenceRuntime._keep_duration_tokens


FAKE_RUNTIME = FakeRuntime()
PAD = TEXT_TOK.pad_token_id


def runtime_text(raw: str, lookahead: str | None = None) -> str | None:
    """inference_runtime.synthesize: normalize_text(raw).strip() and the lookahead join. None = Python raises."""
    normalized_text = normalize_text(raw).strip()
    if normalized_text == "":
        return None
    lookahead_raw = "" if lookahead is None else str(lookahead).strip()
    if lookahead_raw:
        next_text = normalize_text(lookahead_raw).strip()
        if next_text:
            normalized_text = f"{normalized_text}{LOOKAHEAD_SEPARATOR}{next_text}"
    return normalized_text


def model_input(text: str, threshold, bunsetsu_on) -> dict:
    with token_split.active_threshold(threshold, bunsetsu=bunsetsu_on):
        ids, mask = TEXT_TOK.batch_encode([text], max_length=256)
    edge = FAKE_RUNTIME._duration_edge_mask(ids, mask)
    FAKE_RUNTIME._keep_duration_tokens(ids, mask, torch.zeros_like(ids, dtype=torch.float32))
    last = FAKE_RUNTIME.last_duration_tokens["last_token"]
    n = int(mask[0].sum())
    row, m, e = ids[0].tolist(), mask[0].tolist(), edge[0].tolist()
    return {
        "ids": row[:n], "n": n,
        "pad_ok": all(x == PAD for x in row[n:]) and m == [True] * n + [False] * (256 - n) and len(row) == 256,
        "edge": [i for i, v in enumerate(e) if v],
        "last_token": last,
        "punct": length_check.last_token_is_punct(text, {"last_token": last}),
    }


def tokens_for(raw: str, lookahead: str | None = None) -> dict:
    text = runtime_text(raw, lookahead)
    if text is None:
        return {name: None for name in SPLITS}
    return {name: model_input(text, th, bun) for name, (th, bun) in SPLITS.items()}


def engine_text(raw: str, options, dictionary=READING_DICTIONARY) -> str:
    acting, english, kana_style, spacing = options
    return dictionary.convert(clean_pasted_text(raw, acting), english=english, kana_style=kana_style, spacing=spacing)


def engine_next(raw: str, dictionary=READING_DICTIONARY) -> str:
    acting, english, kana_style, spacing = ENGINE_OPTIONS["d"]
    return dictionary.convert(clean_pasted_text(raw, acting)[:MAX_TEXT_CHARS], english=english,
                              kana_style=kana_style, spacing=spacing)


def caption(text: str) -> dict:
    caption_text = "" if text is None else str(text).strip()
    ids, mask = CAPTION_TOK.batch_encode([caption_text], max_length=512)
    if caption_text == "":
        mask.zero_()
    return {"ids": ids[0].tolist(), "mask": [int(x) for x in mask[0].tolist()]}


# ------------------------------------------------------------------ user dictionary
TEST_WORDS = [
    ("Zelda", "ぜるだ", 0, 5), ("server", "サーバ", 0, 5), ("ゼルダの伝説", "ぜるだのでんせつ", 0, 5), ("AI", "アイ", 0, 5),
    ("it", "イット", 0, 5), ("HUNTER×HUNTER", "ハンターハンター", 0, 5), ("¥100", "ヒャクエン", 0, 5), ("浦和", "うらわ", 0, 7),
    ("浦和レッズ", "ウラワレッズ", 0, 5), ("ｋａｔａｒｉｂｅ", "カタリベ", 0, 5), ("東京", "トーキョー", 0, 3), ("東京", "ヒガシキョウ", 0, 9),
    ("ver.2", "バージョンツー", 0, 5), ("a b", "エービー", 0, 5), ("Mac", "マック", 1, 5), ("[笑]", "ワラ", 0, 5),
]


def build_test_dictionary(path: Path) -> ReadingDictionary:
    if path.exists():
        path.unlink()
    d = ReadingDictionary(path, builtin=BUILTIN_READINGS)
    for i, (surface, pron, accent, priority) in enumerate(TEST_WORDS):
        d.put(make_word(surface, pron, accent, priority), None)
    # fixed keys so Rust and Python agree on the file
    words = d.snapshot()
    fixed = {f"00000000-0000-4000-8000-{i:012d}": w for i, w in enumerate(words.values())}
    path.write_text(json.dumps(fixed, ensure_ascii=False, indent=2), encoding="utf-8")
    return ReadingDictionary(path, builtin=BUILTIN_READINGS)


def dict_ops(work: Path) -> list[dict]:
    """A sequence of user dictionary API calls on an empty file, with results and the file after each."""
    path = work / "ops_dictionary.json"
    if path.exists():
        path.unlink()
    d = ReadingDictionary(path)
    ops = []

    def run(op, args, fn):
        try:
            out = {"ok": fn()}
        except KeyError as exc:
            out = {"err": "KeyError", "msg": str(exc)}
        except (ValueError, TypeError) as exc:
            out = {"err": type(exc).__name__, "msg": str(exc)}
        ops.append({"op": op, "args": args, **out, "snapshot": d.snapshot(),
                    "file": path.read_text(encoding="utf-8") if path.exists() else None})

    mk = [("ゼルダ", "ぜるだ", "0", "5"), ("  ", "ア", "0", "5"), ("語", "abc", "0", "5"), ("語", "ｶﾀｶﾅ", "0", "5"),
          ("語", "カタカナ", "x", "5"), ("語", "カタカナ", "0", "11"), ("語", "カタカナ", "5", "5"), ("語", "キャット", "2", "5"),
          ("語", "キャット", "3", "5"), ("Ｗｏｒｄ", "わーど", " 1 ", "+5"), ("語", "ヴァイオリン", "1_0", "5"),
          ("語", "", "0", "5"), ("", "ア", "0", "5"), ("語", "ア", "-0", "0"), ("語", "ア", "１", "５"), ("語", "ア", "1.0", "5")]
    for args in mk:
        run("make_word", list(args), lambda a=args: make_word(*a))
    w1 = make_word("ゼルダ", "ぜるだ", "0", "5")
    w2 = make_word("サーバ", "サーバ", "1", "6")
    k1 = "11111111-1111-4111-8111-111111111111"
    run("import", [{k1: w1}, False], lambda: d.import_words({k1: w1}, False))
    run("put", [w2, None], lambda: d.put(w2, None))
    run("put", [w2, k1], lambda: d.put(w2, k1))
    run("put", [w1, "22222222-2222-4222-8222-222222222222"], lambda: d.put(w1, "22222222-2222-4222-8222-222222222222"))
    run("put", [{"surface": "x"}, k1], lambda: d.put({"surface": "x"}, k1))
    run("delete", ["nope"], lambda: d.delete("nope"))
    raw = {"surface": "日本", "pronunciation": "にほん", "accent_type": 1, "priority": 5}
    k3 = "{33333333-3333-4333-8333-333333333333}"
    run("import", [{k3: raw, "bad-key": raw}, True], lambda: d.import_words({k3: raw, "bad-key": raw}, True))
    run("import", [{k3: raw}, True], lambda: d.import_words({k3: raw}, True))
    raw2 = {"surface": "日本", "pronunciation": "ニッポン", "accent_type": 3, "priority": 4}
    run("import", [{k3: raw2, k1: raw}, False], lambda: d.import_words({k3: raw2, k1: raw}, False))
    run("import", [{k3: raw2}, True], lambda: d.import_words({k3: raw2}, True))
    run("import", [[1, 2], True], lambda: d.import_words([1, 2], True))
    run("import", [{k1: "x"}, True], lambda: d.import_words({k1: "x"}, True))
    run("import", [{k1: {"surface": "a", "pronunciation": "ア", "accent_type": None}}, True],
        lambda: d.import_words({k1: {"surface": "a", "pronunciation": "ア", "accent_type": None}}, True))
    run("import", [{k1: {"surface": "a", "pronunciation": "ア", "accent_type": 1.7, "priority": True}}, True],
        lambda: d.import_words({k1: {"surface": "a", "pronunciation": "ア", "accent_type": 1.7, "priority": True}}, True))
    run("delete", [k1], lambda: d.delete(k1))
    run("put", [w1, ""], lambda: d.put(w1, ""))
    return ops


# ------------------------------------------------------------------ main
def main():
    OUT_DIR.mkdir(exist_ok=True)
    texts = corpus()
    print(f"{len(texts)} texts", flush=True)
    test_dict_path = OUT_DIR / "test_user_dictionary.json"
    test_dict = build_test_dictionary(test_dict_path)
    t_engine = t_tokens = 0.0
    n_timed = 0
    with open(OUT_DIR / "refs.jsonl", "w", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps({"kind": "meta", "texts": len(texts), "bunsetsu_available": bunsetsu.available(),
                              "splits": SPLITS, "engine_options": ENGINE_OPTIONS,
                              "test_user_dictionary": test_dict_path.name}, ensure_ascii=False) + "\n")
        next_engine = [engine_next(t) for t in texts]
        for i, raw in enumerate(texts):
            t0 = time.perf_counter()
            engine = {name: engine_text(raw, opts) for name, opts in ENGINE_OPTIONS.items()}
            t1 = time.perf_counter()
            rec = {"kind": "text", "id": i, "text": raw, "engine": engine, "next_engine": next_engine[i],
                   "kana": READING_DICTIONARY.convert(clean_pasted_text(raw)),
                   "normalized": runtime_text(engine["d"])}
            t2 = time.perf_counter()
            rec["tok"] = tokens_for(engine["d"])
            t3 = time.perf_counter()
            rec["tok_raw"] = tokens_for(raw)
            nxt = next_engine[(i + 1) % len(texts)]
            text = runtime_text(engine["d"], nxt)
            rec["joined"] = None if text is None else model_input(text, -13.0, True)
            rec["joined_next"] = (i + 1) % len(texts)
            rec["describe"] = token_split.describe_tokens([raw, engine["d"]], DESCRIBE_TOK, -13.0, REPO_ID, bunsetsu=True)
            if i % 7 == 0:
                rec["describe_n13"] = token_split.describe_tokens([raw], DESCRIBE_TOK, -13.0, REPO_ID, bunsetsu=False)
                rec["describe_none"] = token_split.describe_tokens([raw], DESCRIBE_TOK, None, REPO_ID, bunsetsu=False)
            rec["ud"] = {name: engine_text(raw, ENGINE_OPTIONS[name], test_dict) for name in ("d", "kj", "off")}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            t_engine += (t1 - t0) / len(ENGINE_OPTIONS)
            t_tokens += (t3 - t2) / len(SPLITS)
            n_timed += 1
            if i % 500 == 0:
                print(f"  {i}/{len(texts)}", flush=True)
        for cap in ["", "  ", "明るく元気な女性の声", "落ち着いた男性、ゆっくり話す", "😀 emoji caption",
                    "浦和⁣レッズ", "Bright and energetic", "　全角空白　", "長い説明。" * 150, "[laughing] (sighs)"]:
            out.write(json.dumps({"kind": "caption", "text": cap, **caption(cap)}, ensure_ascii=False) + "\n")
        with tempfile.TemporaryDirectory() as tmp:
            for op in dict_ops(Path(tmp)):
                out.write(json.dumps({"kind": "dict_op", **op}, ensure_ascii=False) + "\n")
        out.write(json.dumps({"kind": "timing", "engine_text_ms": 1000 * t_engine / n_timed,
                              "tokens_ms": 1000 * t_tokens / n_timed, "lines": n_timed}) + "\n")
    print(f"engine_text {1000 * t_engine / n_timed:.3f} ms/line/option, tokens {1000 * t_tokens / n_timed:.3f} ms/line/config")
    print("wrote", OUT_DIR / "refs.jsonl")


if __name__ == "__main__":
    main()
