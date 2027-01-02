"""語彙分割: 学習の少ない「まとまりトークン」を避けて、細かいトークンで読ませる。

トークナイザ（modernbert-ja）は「浦和レッズ」「ゼルダの伝説」のような語句を丸ごと1トークンに
する。こうした出現度の低いトークンは TTS の学習でほとんど見ていないため、別の語に化けたり
詰まったりする。そこで、4文字以上で出現度（Unigram の logp）が境目以下のトークンを使わない
ことにした（スコアを -1e9 にした写しのトークナイザでエンコードする）。トークナイザが
代わりに「浦和|レッ|ズ」のような学習済みのトークンへ分けるので、文字列は書き換えない。

境目より上でも言えない語は、FORCE_SPLITS に割り方を書いて、その場で割る（セブン|イレブン など）。
境目は全体の設定（token_split_threshold: -10 / -11 / -12 / -13、既定 -13）。0 に近いほど
よく出る語なので、境目を上げる（-10 に近づける）ほど分ける語が増える。-13 なら4文字以上の
日本語の語句の約2割（よく出る側）はそのまま残る。スコアの尺度は modernbert-ja のものなので、
このトークナイザを使うモデル（v4 Small 系）に当てる。v5 Small 系は同じトークナイザだが、分けなくても
言える語が多いので境目は当てない（IRODORI_V5_TOKEN_SPLIT=1 で当てる）。v5 では、1 トークンのままでは
言えないと確かめた語だけを v5 の分け方辞書に書き、その語だけを割る（辞書は v5_split_dict.py が取ってくる）。

検証（work/len_split/）: ふつうの文ではトークン +8%・音声の長さ +3%、文の読み誤りは増えない。
読めない語を含む文の OK率は 0.41 → 0.75。生成時間はほとんど変わらない（長さ予測がトークン数を
特徴量に使うので、分けすぎると発話が間延びする。-10 に近いほど伸びる）。

文中の見えない区切り（U+2063）では、その位置で分けてエンコードする（区切り用のトークンは
入れない）。セリフに書いた | と ｜ は、合成の前に text_cleanup がこの区切りに変える（松本|人|志）。
セリフごとの語彙分割が「使わない」でも効く。全体の設定 token_split_bunsetsu がオンなら、文節の頭（助詞・助動詞のあとに自立語が
来る位置）でも分ける（bunsetsu.py。MeCab を使う）。
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import os
import re
import sys
import threading
from pathlib import Path

_ANNOTATION_TAG_PATTERN = re.compile(r"\[[^\[\]]*\]|<[^<>]*>")

SPLIT_MARK = "⁣"  # INVISIBLE SEPARATOR
ZERO_WIDTH_SPACE = "​"
# 語彙分割を 使う / 使わない（セリフごと）
TOKEN_SPLITS = ("on", "off")
# 分けるトークンの出現度の境目（全体の設定）。none ならどのセリフにも当てない。
TOKEN_SPLIT_THRESHOLDS = ("-10", "-11", "-12", "-13", "none")
DEFAULT_TOKEN_SPLIT_THRESHOLD = "-13"
# これより短いトークンは分けない（3文字以下のカタカナ語は分けると悪化しやすい）。
MIN_SPLIT_CHARS = 4
# 境目の尺度を決めたトークナイザ。これを使うモデル（v4 Small 系。v5 は token_split_applies を参照）に当てる。
DEFAULT_TOKENIZER_REPO = "sbintuitions/modernbert-ja-310m"
# 境目以下でも分けないトークン。分けると読めなくなり、まとまりのままなら読める語
# （work/vocab_single: 語だけで 4回中ほぼ毎回言い間違え、分割なしでは言えた。耳でも確認）。
# 4字熟語が1字ずつに割れる・分け方で読みが変わる（瀬戸内|海 → せとうちうみ）など。
KEEP_TOKENS = frozenset({
    "心筋梗塞", "日常茶飯事", "瀬戸内海", "老若男女", "興味津々", "高田馬場", "アクリル板", "年モデル",
    "オフショア", "モスクワ", "テラス席", "缶バッジ", "ジュリー", "ッチャー", "ティーン", "トゥルー",
    "マリッジ", "リフィル", "リベット",
    # 分けても言えるが、1文字の片などに割れて抑揚が崩れるので、耳で聞いて「分けない」と決めた語
    # （work/split_tool の decisions.json）
    "デパート", "カリウム", "タピオカ", "ボーイズ", "フレックス", "フリース", "ファブリック",
    "ユナイテッド", "ブルース", "ミスター", "タイムズ", "ソケット", "コスチューム", "プレビュー",
    "リーズナブル", "プロダクション", "ファイト", "アバター", "産婦人科", "行方不明", "直射日光",
})
# 出現度が境目より上でも、この割り方で必ず分けるトークン（語 → 片）。片は語彙にあればそのトークン
# （出現度が低くても使う）、無ければその片を写しのトークナイザでエンコードした列になる。
# 境目のすぐ上（-13〜-11）には、ウェブの文章に多く音声の学習に少ない語が1トークンのまま残り、
# 文の中で言えない。調べて「分けずに言えず、この割り方なら言えた」語だけを入れる
# （work/near_threshold: 1,342語を文型で読ませ、NG の語を分けた形で読み直した。割り方は
# そのとき言えた形。セブンイレブンは work/mecab_split/seven.py、楽天市場などは compare2.py）。
# 境目を一律に上げると、もとから言えた語（フルート・トランク）まで フ|ルート・ト|ランク と割れて
# 抑揚が崩れるので、語を指定する。元の分け方の中で、このトークンだけをその場で割る（前後の区切りは
# 変えない）。
FORCE_SPLITS = {
    "セブンイレブン": ("セブン", "イレブン"),
    "楽天市場": ("楽天", "市場"),
    "外壁塗装": ("外壁", "塗装"),
    "イベルメクチン": ("イベルメ", "クチン"),
    "ミノキシジル": ("ミノ", "キシ", "ジル"),
    "送料無料": ("送料", "無料"),
    "ヴィンテージ": ("ヴィン", "テージ"),
    "点セット": ("点", "セット"),
    "フォルダ": ("フォル", "ダ"),
    "消費者金融": ("消費者", "金融"),
    "代表取締役": ("代表", "取締役"),
    "本セット": ("本", "セット"),
    "厚生労働省": ("厚生", "労働", "省"),
    "オンラインカジノ": ("オンライン", "カジノ"),
    "当サイト": ("当", "サイト"),
    "プロペシア": ("プロ", "ペ", "シア"),
    "リノベーション": ("リノベ", "ー", "ション"),
    "メール便": ("メール", "便"),
    "不動産投資": ("不動産", "投資"),
    "ティック": ("ティ", "ック"),
    "フジテレビ": ("フジ", "テレビ"),
    "東日本大震災": ("東日本", "大震災"),
    "新品未使用": ("新品", "未使用"),
    "ネクスガード": ("ネ", "クス", "ガード"),
    "全身脱毛": ("全身", "脱毛"),
    "債務整理": ("債務", "整理"),
    "ス感染症": ("ス", "感染症"),
    "代表取締役社長": ("代表", "取締役", "社長"),
    "枚セット": ("枚", "セット"),
    "フィナステリド": ("フィ", "ナス", "テリ", "ド"),
    "クチコミ": ("クチ", "コミ"),
    "ブロガー": ("ブロ", "ガー"),
    "ルイヴィトン": ("ルイ", "ヴィ", "トン"),
    "転職エージェント": ("転職", "エージェント"),
    "数量限定": ("数量", "限定"),
    "ホワイトニング": ("ホワイト", "ニング"),
    "無料ダウンロード": ("無料", "ダウンロード"),
    "スーパーコピー": ("スーパー", "コピー"),
    "一般社団法人": ("一般", "社", "団", "法人"),
    "日本語版": ("日本語", "版"),
    "ペット用品": ("ペット", "用品"),
    "投資信託": ("投資", "信託"),
    "脱毛サロン": ("脱毛", "サロン"),
    "東京都港区": ("東京都", "港区"),
    "注文住宅": ("注文", "住宅"),
    "マイナビ": ("マイ", "ナビ"),
    "行政書士": ("行政", "書", "士"),
    "無料相談": ("無料", "相談"),
    "市区町村": ("市", "区", "町", "村"),
    "ザガーロ": ("ザ", "ガー", "ロ"),
    "リハビリテーショ": ("リハビリ", "テーショ"),
    "株主優待": ("株主", "優待"),
    "オンラインストア": ("オンライン", "ストア"),
    "プレゼンテーショ": ("プレゼン", "テーショ"),
    "個人事業主": ("個人", "事業主"),
    "社会福祉法人": ("社会", "福祉", "法人"),
    "カルティエ": ("カル", "ティエ"),
    "イオンモール": ("イオン", "モール"),
    "ピーター": ("ピー", "ター"),
    "銀行振込": ("銀行", "振込"),
    "スタッフ一同": ("スタッフ", "一同"),
    "即日融資": ("即日", "融資"),
    "プラセンタ": ("プラ", "センタ"),
    "大学大学院": ("大学", "大学院"),
    "モンクレール": ("モン", "ク", "レール"),
    "賃貸物件": ("賃貸", "物件"),
    "協同組合": ("協同", "組合"),
    # 耳で聞いて決めた割り方（work/split_tool の decisions.json）
    "年以上前": ("年", "以上", "前"),
    "土日祝日": ("土日", "祝日"),
    "ウェイト": ("ウェ", "イト"),
    # v5 監査（1,718語 + 840発話 + 耳での確認）で新たに確認した境目付近（-13〜-11）の誤読語
    "フィンペシア": ("フィン", "ペ", "シア"),
    "新型コロナウィル": ("新型", "コロナ", "ウィル"),
    "使用可能": ("使用", "可能"),
    "ランナー": ("ラン", "ナー"),
}
# ひらがな（と長音符・踊り字）だけのトークンは分けない。字のとおりに読むので分けても読みは
# 変わらず、「か|ならず」「わ|からず」のように語の途中で切れて間や抑揚が崩れるだけ
# （work/len_split: 除外しても判定語の OK率は 0.75 → 0.76、音声の長さは +3% → +2.6%）。
_HIRAGANA_ONLY = re.compile(r"[ぁ-ゖゝゞー]+")
_LOWERED_SCORE = -1e9


def decode_notation(text: str) -> str:
    """表示用の表記（|・｜ と [ZW]）を実際に入れる文字へ。"""
    return text.replace("|", SPLIT_MARK).replace("｜", SPLIT_MARK).replace("[ZW]", ZERO_WIDTH_SPACE)


def encode_notation(text: str) -> str:
    return text.replace(SPLIT_MARK, "|").replace(ZERO_WIDTH_SPACE, "[ZW]")


def strip_marks(text: str) -> str:
    return text.replace(SPLIT_MARK, "")


def threshold_value(setting) -> float | None:
    """全体の設定（"-13" など）を数値へ。none なら None。"""
    if setting not in TOKEN_SPLIT_THRESHOLDS:
        raise ValueError(f"token_split_threshold must be one of {', '.join(TOKEN_SPLIT_THRESHOLDS)}")
    return None if setting == "none" else float(setting)


def token_split_applies(model_tokenizer_repo: str | None,
                        model_generation: str | None = None) -> bool:
    """このモデルに語彙分割を当てるか。

    境目の尺度は modernbert-ja の出現度なので、同じトークナイザのモデル（v4 Small 系）に当てる。
    v5 は同じトークナイザだが既定で当てない。v5 はテキストエンコーダの学習が進み、v4 で
    言えなかった語の多くを分けずに言える。分けると読みが変わる語もある
    （楽天|市場 → らくてんしじょう。分けなければ らくてんいちば。2026-12-11 に耳で確認、
    work/v5_split）。境目と例外の語は v4.1 Small で決めたもので、本家の split_rare_tokens も
    v5 では既定オフ。試すときは IRODORI_V5_TOKEN_SPLIT=1。
    モデルのトークナイザが分からないとき（読み込み前・古い経路）は、
    当てる側に倒す（エンコード時に Unigram でなければ何もしない）。
    """
    if model_generation == "v5" and os.environ.get("IRODORI_V5_TOKEN_SPLIT") != "1":
        return False
    return not model_tokenizer_repo or str(model_tokenizer_repo) == DEFAULT_TOKENIZER_REPO


def _avoids(piece: str, score: float, threshold: float) -> bool:
    """写しのトークナイザで使わないトークンか（出現度が境目以下の長いトークン）。"""
    text = piece.replace("▁", "")
    return (score <= threshold and len(text) >= MIN_SPLIT_CHARS and text not in KEEP_TOKENS
            and text not in FORCE_SPLITS and not _HIRAGANA_ONLY.fullmatch(text))


def _splits(piece: str, score: float, threshold: float) -> bool:
    """このトークンを語彙分割で分けるか（使わないトークンと、割り方を指定したトークン）。"""
    return piece.replace("▁", "") in FORCE_SPLITS or _avoids(piece, score, threshold)


# ---------------------------------------------------------------- 写しのトークナイザ
_LOW_LOCK = threading.Lock()
# id(元のトークナイザ) -> (元のトークナイザ, {境目: 写し or None})。元を持っておき id の再利用を防ぐ。
_LOW: dict[int, tuple[object, dict[float, object]]] = {}
# id(写し) -> {割り方を指定したトークンの id: ((片のトークンの id, 文字数), ...)}
_FORCED: dict[int, dict[int, tuple[tuple[int, int], ...]]] = {}


def low_score_tokenizer(tokenizer, threshold: float):
    """4文字以上で出現度が threshold 以下のトークンを使わない、tokenizer の写し。

    KEEP_TOKENS と、ひらがなだけのトークンは除く。

    tokenizer は tokenizers.Tokenizer（HF の backend_tokenizer）。Unigram でなければ None。
    特殊トークンとバイトのトークンは出現度が 0 なので対象にならない。
    """
    key = id(tokenizer)
    with _LOW_LOCK:
        entry = _LOW.get(key)
        if entry is None or entry[0] is not tokenizer:
            entry = (tokenizer, {})
            _LOW[key] = entry
        cache = entry[1]
        if threshold not in cache:
            cache[threshold] = _build_low(tokenizer, threshold)
        return cache[threshold]


def _build_low(tokenizer, threshold: float):
    from tokenizers import Tokenizer
    data = json.loads(tokenizer.to_str())
    model = data.get("model", {})
    if model.get("type") != "Unigram" or not model.get("vocab"):
        return None
    for item in model["vocab"]:
        piece, score = item[0], float(item[1])
        if _avoids(piece, score, threshold):
            item[1] = _LOWERED_SCORE
    low = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
    # 写しは本文のトークン列だけを作る（固定長パディングや BOS は呼び出し側で付ける）
    low.no_padding()
    low.no_truncation()
    forced = {}
    for word, pieces in FORCE_SPLITS.items():
        word_id = low.token_to_id(word)
        if word_id is None:
            continue
        parts = []
        for piece in pieces:
            piece_id = low.token_to_id(piece)  # 語彙にある片は、出現度が低くてもそのまま使う
            if piece_id is not None:
                parts.append((piece_id, len(piece)))
                continue
            encoding = low.encode(piece, add_special_tokens=False)
            parts.extend((i, b - a) for i, (a, b) in zip(encoding.ids, encoding.offsets) if a != b)
        if sum(n for _, n in parts) == len(word):
            forced[word_id] = tuple(parts)
    _FORCED[id(low)] = forced
    return low


def _encode_low(low, text: str) -> list[tuple[int, int, int]]:
    """写しのトークナイザでエンコードし、割り方を指定したトークンをその場で片に割る。

    返り値は (id, 開始, 終わり)。前後のトークンの区切りは変えない。
    """
    forced = _FORCED.get(id(low), {})
    out = []
    encoding = low.encode(text, add_special_tokens=False)
    for token_id, (start, end) in zip(encoding.ids, encoding.offsets):
        pieces = forced.get(token_id)
        if not pieces or sum(n for _, n in pieces) != end - start:
            out.append((token_id, start, end))
            continue
        for piece_id, length in pieces:
            out.append((piece_id, start, start + length))
            start += length
    return out


# ---------------------------------------------------------------- v5 の分け方辞書
# v5 には出現度の境目を当てない（v4 で言えなかった語の多くを分けずに言える。-13 で分ける語を 1 万文で
# 確かめると、分けないと言えなかったのは約 0.5%。2026-12-12、work/v5_broad・v5_review）。
# 1 トークンのままでは言えず、分けると言えると確かめた語だけを辞書に割り方と一緒に書き、その語のトークンだけを
# 片に割る（前後の区切りは変えない）。辞書は専用のリポジトリ（irodori-v5-split-dict）で、確かめながら少しずつ足す。
# アプリには同梱しない。モデルを読み込むたびに、v5_split_dict.py が新しい版を .cache に取ってくる。
V5_SPLITS_PATH = (Path(__file__).resolve().parents[2] / ".cache" / "irodori-v5-split-dict"
                  / "v5_token_splits.tsv")
# 語の頭の ▁ は、前に空白がある形のトークン（英語の文の途中の「▁MySQL」など）を指す
SPACE_MARK = "\u2581"
# 空白の直後の日本語が「▁送料無料」のように 1 つのトークンになると、v5 はほぼ学習していないので崩れる。
# 辞書を当てるときは、こうしたトークンを ▁ と残りに切り離す（普通の「▁＋語」と同じ形。2026-12-21）
_JAPANESE_CHAR = "\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\u3005\u30fc"
_SPACE_JAPANESE = re.compile(rf"\s[{_JAPANESE_CHAR}]")
_V5_SPLITS: dict[str, tuple[str, ...]] | None = None
# 下の 2 つは辞書から作るので、作った元の辞書も一緒に覚えておき、辞書が替わったら作り直す。
_V5_PATTERN: tuple[dict, dict, re.Pattern] | None = None  # (辞書, 置き換え表, その語のどれかに当たる正規表現)
# id(元のトークナイザ) -> (元のトークナイザ, 辞書, 置き換え表, 区切りを付けない写し, {語のトークンの id: ((片の id, 文字数), ...)})
_LISTED_CACHE: dict[int, tuple[object, dict, dict, object, dict[int, tuple[tuple[int, int], ...]]]] = {}


def load_v5_splits(path: Path = V5_SPLITS_PATH) -> dict[str, tuple[str, ...]]:
    """v5 の分け方辞書のファイルを読む。無ければ空。"""
    return parse_v5_splits(path.read_text(encoding="utf-8"), path.name) if path.exists() else {}


def parse_v5_splits(text: str, name: str) -> dict[str, tuple[str, ...]]:
    """v5 の分け方辞書（語 → 片）。# の行と空行は飛ばす。片をつなげて語（大文字小文字の違いは可）にならない行や無変化行、語が 1 つも無い辞書は誤り。"""
    splits: dict[str, tuple[str, ...]] = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        columns = line.split("\t")
        word = columns[0].strip()
        raw_pieces = columns[1].strip().split("|") if len(columns) > 1 else []
        pieces = tuple(raw_pieces) if raw_pieces and all(raw_pieces) else ()
        joined = "".join(pieces)
        if not word or not pieces or len(joined) != len(word) or joined.lower() != word.lower() or pieces == (word,):
            raise ValueError(
                f"{name} の {number} 行目: 片をつなげると「{word}」（大文字小文字の違い可）になる 1 つ以上の片を | で区切って書いてください"
            )
        splits[word] = pieces
    if not splits:
        raise ValueError(f"{name} に語が 1 つもありません")
    return splits


V5_RESPELLINGS_PATH = V5_SPLITS_PATH.with_name("v5_respellings.tsv")
_V5_RESPELLINGS: dict[str, str] | None = None
_V5_RESPELL_PATTERN: tuple[dict, re.Pattern] | None = None  # (置き換え表, その語のどれかに当たる正規表現)


def load_v5_respellings(path: Path = V5_RESPELLINGS_PATH) -> dict[str, str]:
    """v5 の置き換え表のファイルを読む。無ければ空。"""
    return parse_v5_respellings(path.read_text(encoding="utf-8"), path.name) if path.exists() else {}


def parse_v5_respellings(text: str, name: str) -> dict[str, str]:
    """v5 の置き換え表（英字の語 → 読ませるつづり）。分けても言えない英字の語を、英語のまま言えるつづりに替える。"""
    table: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        columns = line.split("\t")
        word, spelling = columns[0].strip(), columns[1].strip() if len(columns) > 1 else ""
        if not word or not spelling or word == spelling:
            raise ValueError(f"{name} の {number} 行目: 語<TAB>読ませるつづり の形で書いてください")
        table[word] = spelling
    if not table:
        raise ValueError(f"{name} に語が 1 つもありません")
    return table


def v5_respellings() -> dict[str, str]:
    """いま使う置き換え表。決まり方は v5_splits と同じ。"""
    return reload_v5_respellings() if _V5_RESPELLINGS is None else _V5_RESPELLINGS


def reload_v5_respellings() -> dict[str, str]:
    """手元（.cache）の置き換え表を読み直して使う。無いか読めなければ空。"""
    table: dict[str, str] = {}
    try:
        table = load_v5_respellings(V5_RESPELLINGS_PATH)
    except (OSError, ValueError) as exc:
        print(f"手元の v5 の置き換え表を読めません: {exc}", file=sys.stderr)
    use_v5_respellings(table)
    return table


def use_v5_respellings(table: dict[str, str]) -> None:
    """使う置き換え表を替える。use_v5_splits と同じく、合成していないときに呼ぶ。"""
    global _V5_RESPELLINGS
    _V5_RESPELLINGS = table


def _respell_with_map(text: str) -> tuple[str, list[tuple[int, int, int, int]]]:
    """_respell と同じ置き換えを行い、(置き換え後の文, [(新開始, 新終わり, 元開始, 元終わり), ...]) を返す。"""
    global _V5_RESPELL_PATTERN
    table = v5_respellings()
    if not table:
        return text, []
    made = _V5_RESPELL_PATTERN
    if made is None or made[0] is not table:
        words = "|".join(re.escape(w) for w in sorted(table, key=len, reverse=True))
        made = _V5_RESPELL_PATTERN = (table, re.compile(rf"(?<![A-Za-z0-9])(?:{words})(?![A-Za-z0-9])"))
    in_tag = _tag_char_mask(text)
    out: list[str] = []
    edits: list[tuple[int, int, int, int]] = []
    pos = 0
    new_pos = 0
    for match in made[1].finditer(text):
        start, end = match.start(), match.end()
        if in_tag and any(in_tag[start:end]):
            continue
        chunk = text[pos:start]
        out.append(chunk)
        new_pos += len(chunk)
        replacement = table[match.group(0)]
        out.append(replacement)
        edits.append((new_pos, new_pos + len(replacement), start, end))
        new_pos += len(replacement)
        pos = end
    if not edits:
        return text, []
    out.append(text[pos:])
    return "".join(out), edits


def _map_respell_span(
    start: int, end: int, edits: list[tuple[int, int, int, int]]
) -> tuple[int, int, bool]:
    """置き換え後の文字位置 (start, end) を元の文の文字位置へ戻し、置き換えに重なったかも返す。"""
    if not edits:
        return start, end, False
    touched = False
    delta_s = 0
    orig_s: int | None = None
    delta_e = 0
    orig_e: int | None = None
    for ns, ne, os_, oe in edits:
        if start < ne and ns < end:
            touched = True
        if orig_s is None:
            if start < ns:
                orig_s = start - delta_s
            elif start < ne:
                orig_s = os_
            else:
                delta_s += (ne - ns) - (oe - os_)
        if orig_e is None:
            if end <= ns:
                orig_e = end - delta_e
            elif end <= ne:
                orig_e = oe
            else:
                delta_e += (ne - ns) - (oe - os_)
    if orig_s is None:
        orig_s = start - delta_s
    if orig_e is None:
        orig_e = end - delta_e
    return orig_s, orig_e, touched


def _respell(text: str) -> str:
    """置き換え表の語を、前後が英数字でない所だけ置き換える。[...] / <...> のタグの中は替えない。

    ほかの字とつながった語の中（GOOGLEMAP）は、エンコードしてからトークンごとに替える（_listed_for）。
    """
    return _respell_with_map(text)[0]


def v5_splits() -> dict[str, tuple[str, ...]]:
    """いま使う辞書。モデルを読み込むときに v5_split_dict.py が決める。それより前なら手元の辞書。"""
    return reload_v5_splits() if _V5_SPLITS is None else _V5_SPLITS


def reload_v5_splits() -> dict[str, tuple[str, ...]]:
    """手元（.cache）の辞書を読み直して使う。無いか読めなければ空。"""
    splits: dict[str, tuple[str, ...]] = {}
    try:
        splits = load_v5_splits(V5_SPLITS_PATH)
    except (OSError, ValueError) as exc:
        print(f"手元の v5 の分け方辞書を読めません: {exc}", file=sys.stderr)
    use_v5_splits(splits)
    return splits


def use_v5_splits(splits: dict[str, tuple[str, ...]]) -> None:
    """使う辞書を替える。1 つのセリフの途中で分け方が変わらないよう、合成していないときに呼ぶ。"""
    global _V5_SPLITS
    _V5_SPLITS = splits


def _mentions_v5_split(text: str) -> bool:
    """文に辞書の語が出てくるか（出てこなければ元の処理のままエンコードする）。"""
    global _V5_PATTERN
    splits, table, made = v5_splits(), v5_respellings(), _V5_PATTERN
    if made is None or made[0] is not splits or made[1] is not table:
        words = {w.removeprefix(SPACE_MARK) for w in splits} | set(table)
        words.discard("")
        pattern = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
        made = _V5_PATTERN = (splits, table, re.compile(pattern or r"(?!)"))  # 語が無ければ、何にも当たらない
    return bool(made[2].search(text)) or bool(_SPACE_JAPANESE.search(text))


def v5_list_applies(model_tokenizer_repo: str | None, model_generation: str | None) -> bool:
    """このモデルに v5 の分け方辞書を当てるか（v5 で、境目を当てないとき）。"""
    return (model_generation == "v5" and os.environ.get("IRODORI_V5_TOKEN_SPLIT") != "1"
            and (not model_tokenizer_repo or str(model_tokenizer_repo) == DEFAULT_TOKENIZER_REPO))


def _listed_for(tokenizer):
    """(区切りを付けない写し, {語のトークンの id: 片}) 。Unigram でなく語彙に辞書の語が無ければ片は空。"""
    key, splits, table = id(tokenizer), v5_splits(), v5_respellings()
    with _LOW_LOCK:
        entry = _LISTED_CACHE.get(key)
        if entry is not None and entry[0] is tokenizer and entry[1] is splits and entry[2] is table:
            return entry[3], entry[4]
        from tokenizers import Tokenizer
        plain = Tokenizer.from_str(tokenizer.to_str())
        # 読み込んだモデルのトークナイザは固定長にパディングすることがあるので、写しは本文だけにする
        plain.no_padding()
        plain.no_truncation()
        pieces: dict[int, tuple[tuple[int, int], ...]] = {}
        for word, parts in splits.items():
            word_id = plain.token_to_id(word)
            if word_id is None:
                continue
            out: list[tuple[int, int]] = []
            for part in parts:
                part_id = plain.token_to_id(part)  # 語彙にある片はそのトークン
                if part_id is not None:
                    out.append((part_id, len(part)))
                    continue
                encoding = plain.encode(part, add_special_tokens=False)
                out.extend((i, b - a) for i, (a, b) in zip(encoding.ids, encoding.offsets) if a != b)
            if sum(n for _, n in out) == len(word):
                pieces[word_id] = tuple(out)
        # 置き換え表の語が、ほかの字とつながった語の中でトークンになったとき（GOOGLEMAP → GOOGLE|MAP）は、
        # そのトークンを替える（Google|MAP）。字の位置がずれないよう、長さの同じ置き換えだけ
        for word, spelling in table.items():
            for head in ("", SPACE_MARK):
                word_id = plain.token_to_id(head + word)
                if word_id is None or word_id in pieces or len(word) != len(spelling):
                    continue
                encoding = plain.encode(head + spelling, add_special_tokens=False)
                out = [(i, b - a) for i, (a, b) in zip(encoding.ids, encoding.offsets) if a != b]
                if sum(n for _, n in out) == len(head + word):
                    pieces[word_id] = tuple(out)
        space_id = plain.token_to_id(SPACE_MARK)
        japanese = re.compile(rf"[{_JAPANESE_CHAR}]")
        for token, token_id in plain.get_vocab().items():
            rest = token[1:]
            if (space_id is None or token_id in pieces or not token.startswith(SPACE_MARK)
                    or not rest or not japanese.match(rest)):
                continue
            rest_id = plain.token_to_id(rest)
            if rest_id is not None:
                tail = pieces.get(rest_id) or ((rest_id, len(rest)),)
            else:
                encoding = plain.encode(rest, add_special_tokens=False)
                tail = tuple(part for i, (a, b) in zip(encoding.ids, encoding.offsets) if a != b
                             for part in (pieces.get(i) or ((i, b - a),)))
            if sum(n for _, n in tail) == len(rest):
                pieces[token_id] = ((space_id, 1),) + tuple(tail)
        _LISTED_CACHE[key] = (tokenizer, splits, table, plain, pieces)
        return plain, pieces


def _active_listed(hf_tokenizer):
    """いまの指定で v5 の分け方辞書を当てるなら (写し, 片)。当てないなら None。"""
    backend = getattr(hf_tokenizer, "backend_tokenizer", None)
    if not _LISTED.get() or backend is None:
        return None
    return _listed_for(backend)


def _encode_listed(listed, text: str) -> list[tuple[int, int, int, int | None]]:
    """辞書の語のトークンだけを片に割り（置き換え表の語なら替え）てエンコードする。返り値は (id, 開始, 終わり, 割った元のトークンの番号 or None)。

    [...] / <...> のタグの中は割らない。
    """
    plain, pieces = listed
    in_tag = _tag_char_mask(text)
    out: list[tuple[int, int, int, int | None]] = []
    encoding = plain.encode(text, add_special_tokens=False)
    for index, (token_id, (start, end)) in enumerate(zip(encoding.ids, encoding.offsets)):
        parts = pieces.get(token_id)
        if not parts or sum(n for _, n in parts) != end - start or (in_tag and any(in_tag[start:end])):
            out.append((token_id, start, end, None))
            continue
        for part_id, length in parts:
            out.append((part_id, start, start + length, index if len(parts) > 1 else None))
            start += length
    return out


# ---------------------------------------------------------------- 合成ごとの指定
# いま合成中のセリフに当てる境目（None なら分けない）。合成はリクエストのスレッドで
# 同期的に進むので、contextvar でエンコードまで届く。
_ACTIVE: contextvars.ContextVar[float | None] = contextvars.ContextVar("token_split_threshold",
                                                                      default=None)
# いま合成中のセリフを、文節の頭でも分けるか（全体の設定 token_split_bunsetsu）。
_BUNSETSU: contextvars.ContextVar[bool] = contextvars.ContextVar("token_split_bunsetsu", default=False)
# いま合成中のセリフに、v5 の分け方辞書を当てるか（境目を当てないときだけ効く）。
_LISTED: contextvars.ContextVar[bool] = contextvars.ContextVar("token_split_listed", default=False)


@contextlib.contextmanager
def active_threshold(threshold: float | None, bunsetsu: bool = False, listed: bool = False):
    """この中でエンコードする文に、境目 threshold の語彙分割を当てる（None なら当てない）。

    bunsetsu なら、文節の頭でも分ける（境目とは別に効く）。
    listed なら、v5 の分け方辞書の語だけを割る（threshold が None のときだけ効く）。
    """
    token = _ACTIVE.set(threshold)
    token_b = _BUNSETSU.set(bool(bunsetsu))
    token_l = _LISTED.set(bool(listed))
    try:
        yield
    finally:
        _LISTED.reset(token_l)
        _BUNSETSU.reset(token_b)
        _ACTIVE.reset(token)


def _with_bunsetsu(text: str) -> str:
    """文節の区切りの指定があれば、文節の頭に見えない区切りを入れる。"""
    if not _BUNSETSU.get():
        return text
    import bunsetsu
    return bunsetsu.mark(text)


def _active_low(hf_tokenizer):
    """いまの指定で使う写しのトークナイザ。分けないなら None。"""
    threshold = _ACTIVE.get()
    backend = getattr(hf_tokenizer, "backend_tokenizer", None)
    if threshold is None or backend is None:
        return None
    return low_score_tokenizer(backend, threshold)


def split_token_ids(hf_tokenizer, text: str) -> list[int]:
    """見えない区切りの位置で分けてエンコードし、つなげた ID 列を返す。

    語彙分割の指定（active_threshold）があれば、写しのトークナイザでエンコードする。
    文節の区切りの指定があれば、文節の頭でも分ける。
    """
    return _encode_parts(hf_tokenizer, _with_bunsetsu(text))


def _tag_char_mask(text: str) -> list[bool] | None:
    if ("[" not in text and "<" not in text) or not _ANNOTATION_TAG_PATTERN.search(text):
        return None
    in_tag = [False] * (len(text) + 1)
    for match in _ANNOTATION_TAG_PATTERN.finditer(text):
        in_tag[match.start():match.end()] = [True] * (match.end() - match.start())
    return in_tag


def _encode_low_spans_preserving_tags(backend, low, text: str) -> list[tuple[int, int, int]]:
    """写しのトークナイザで (id, 開始, 終わり) を返しつつ、[...]/<...> タグ内は元のトークナイザを保つ。"""
    in_tag = _tag_char_mask(text) if backend is not None else None
    if in_tag is None:
        return _encode_low(low, text)
    plain = backend.encode(text, add_special_tokens=False)
    split_spans = _encode_low(low, text)
    shared_ends = sorted({end for _, end in plain.offsets} & {end for _, _, end in split_spans})
    out: list[tuple[int, int, int]] = []
    plain_index = split_index = 0
    for boundary in shared_ends:
        plain_start, split_start = plain_index, split_index
        while plain_index < len(plain.ids) and plain.offsets[plain_index][1] <= boundary:
            plain_index += 1
        while split_index < len(split_spans) and split_spans[split_index][2] <= boundary:
            split_index += 1
        if any(any(in_tag[start:end]) for start, end in plain.offsets[plain_start:plain_index]):
            out.extend((tid, s, e) for tid, (s, e) in zip(
                plain.ids[plain_start:plain_index], plain.offsets[plain_start:plain_index]
            ))
        else:
            out.extend(split_spans[split_start:split_index])
    if plain_index < len(plain.ids) or split_index < len(split_spans):
        return split_spans
    return out


def _encode_low_preserving_tags(hf_tokenizer, low, text: str) -> list[int]:
    """写しのトークナイザでエンコードしつつ、[...]/<...> タグ内は元のトークナイザを保つ。"""
    backend = getattr(hf_tokenizer, "backend_tokenizer", None)
    return [token_id for token_id, _, _ in _encode_low_spans_preserving_tags(backend, low, text)]


def _encode_parts(hf_tokenizer, text: str) -> list[int]:
    low = _active_low(hf_tokenizer)
    listed = _active_listed(hf_tokenizer) if low is None else None
    ids: list[int] = []
    for part in text.split(SPLIT_MARK):
        if not part:
            continue
        if low is not None:
            ids.extend(_encode_low_preserving_tags(hf_tokenizer, low, part))
        elif listed is not None:
            ids.extend(token_id for token_id, _, _, _ in _encode_listed(listed, _respell(part)))
        else:
            ids.extend(hf_tokenizer.encode(part, add_special_tokens=False))
    return ids


def split_token_groups(hf_tokenizer, text: str) -> list[int | None]:
    """split_token_ids と同じ並びで、各トークンが語彙分割で生まれたものなら、元のトークンごとの番号
    （「ゼルダの伝説」→ ゼルダ|の|伝説 の 3 つが同じ番号）。そうでなければ None。"""
    threshold = _ACTIVE.get()
    text = _with_bunsetsu(text)
    low = _active_low(hf_tokenizer)
    if low is None:
        listed = _active_listed(hf_tokenizer)
        if listed is None:
            return [None] * len(_encode_parts(hf_tokenizer, text))
        groups, count = [], 0
        for part in text.split(SPLIT_MARK):
            if not part:
                continue
            spans = _encode_listed(listed, _respell(part))
            origins = sorted({origin for _, _, _, origin in spans if origin is not None})
            number = {origin: count + k for k, origin in enumerate(origins)}
            count += len(origins)
            groups.extend(None if origin is None else number[origin] for _, _, _, origin in spans)
        return groups
    backend = hf_tokenizer.backend_tokenizer
    scores = _scores(backend)
    groups: list[int | None] = []
    count = 0
    for part in text.split(SPLIT_MARK):
        if not part:
            continue
        in_tag = _tag_char_mask(part)
        original = backend.encode(part, add_special_tokens=False)
        spans = [offset for token_id, offset in zip(original.ids, original.offsets)
                 if offset[0] != offset[1]
                 and not (in_tag and any(in_tag[offset[0]:offset[1]]))
                 and _splits(part[offset[0]:offset[1]], scores.get(token_id, 0.0), threshold)]
        base = count
        count += len(spans)
        for _, start, end in _encode_low_spans_preserving_tags(backend, low, part):
            if in_tag and any(in_tag[start:end]):
                groups.append(None)
                continue
            found = [base + i for i, (a, b) in enumerate(spans) if a <= start and end <= b]
            groups.append(found[0] if found and start != end else None)
    return groups


def install_split_encoding(text_tokenizer) -> None:
    """PretrainedTextTokenizer の encode / batch_encode を語彙分割と見えない区切りに対応させる。

    区切りを含まず語彙分割の指定も無い文は元の処理のまま（固定長パディングなどの挙動も変えない）。
    """
    if text_tokenizer is None or getattr(text_tokenizer, "_split_encoding", False):
        return
    import torch

    original_encode = text_tokenizer.encode
    original_batch = getattr(text_tokenizer, "batch_encode", None)

    def plain(text):
        return (SPLIT_MARK not in text and not _BUNSETSU.get()
                and _active_low(text_tokenizer.tokenizer) is None
                and not (_LISTED.get() and _mentions_v5_split(text)))

    def encode(text, add_bos=None):
        if plain(text):
            return original_encode(text, add_bos=add_bos)
        ids = split_token_ids(text_tokenizer.tokenizer, text)
        if text_tokenizer.add_bos if add_bos is None else bool(add_bos):
            ids.insert(0, int(text_tokenizer.bos_token_id))
        return torch.tensor(ids, dtype=torch.long)

    text_tokenizer.encode = encode
    if original_batch is not None:
        def batch_encode(texts, max_length=None):
            texts = list(texts)
            if all(plain(t) for t in texts):
                return original_batch(texts, max_length=max_length)
            rows = [encode(t) for t in texts]
            if max_length is None:
                max_length = max(max(int(r.numel()), 1) for r in rows)
            if max_length <= 0:
                raise ValueError(f"max_length must be > 0, got {max_length}")
            batch = torch.full((len(rows), max_length), text_tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(rows), max_length), dtype=torch.bool)
            for index, row in enumerate(rows):
                n = min(int(row.numel()), max_length)
                if n > 0:
                    batch[index, :n] = row[:n]
                    mask[index, :n] = True
            return batch, mask

        text_tokenizer.batch_encode = batch_encode
    text_tokenizer._split_encoding = True


# ---------------------------------------------------------------- 画面の表示用
def find_tokenizer_json(repo: str) -> Path | None:
    """モデルと同じトークナイザの tokenizer.json（Hugging Face のキャッシュ）を探す。"""
    try:
        from huggingface_hub import try_to_load_from_cache
        found = try_to_load_from_cache(repo, "tokenizer.json")
        if isinstance(found, str):
            return Path(found)
    except Exception:  # noqa: BLE001 - 見つからなければ下の既定の場所を見る
        pass
    hub = Path(__file__).resolve().parents[2] / ".cache" / "huggingface" / "hub"
    snapshots = sorted((hub / f"models--{repo.replace('/', '--')}" / "snapshots").glob("*/tokenizer.json"))
    return snapshots[-1] if snapshots else None


_SCORES: dict[int, dict[int, float]] = {}


def _scores(tokenizer) -> dict[int, float]:
    """Unigram の各トークンの出現度（logp）。Unigram 以外なら空。"""
    key = id(tokenizer)
    with _LOW_LOCK:
        cached = _SCORES.get(key)
        if cached is not None:
            return cached
        model = json.loads(tokenizer.to_str()).get("model", {})
        vocab = model.get("vocab") if model.get("type") == "Unigram" else None
        result = {i: float(v[1]) for i, v in enumerate(vocab or [])}
        _SCORES[key] = result
        return result


_FALLBACK = None


def describe_tokens(texts, text_tokenizer=None, threshold: float | None = None,
                    model_tokenizer_repo: str | None = None, bunsetsu: bool = False,
                    model_generation: str | None = None) -> dict:
    """文ごとに、モデルに渡るトークンの分け方を返す（/irodori/tokenize）。

    text_tokenizer は読み込み中のモデルの PretrainedTextTokenizer。無ければ（モデル未読み込み）
    既定のトークナイザで代わりに分ける。results の各要素は
      original: 語彙分割なしのトークン（low は語彙分割で避けるトークン）
      tokens  : 境目 threshold で語彙分割したトークン（分けないなら original と同じ）
    v5（境目を当てないモデル）では、threshold が None でなければ v5 の分け方辞書の語だけを割る
    （original の low は辞書の語、listed が true）。
    bunsetsu なら tokens は文節の頭でも分ける（その位置には split の印を入れない）。
    | と [ZW] の表記はそのまま区切りとして扱う。
    """
    global _FALLBACK
    hf = getattr(text_tokenizer, "tokenizer", None)
    tokenizer = getattr(hf, "backend_tokenizer", None)
    source = "model"
    if tokenizer is None:
        if _FALLBACK is None:
            from tokenizers import Tokenizer
            path = find_tokenizer_json(DEFAULT_TOKENIZER_REPO)
            _FALLBACK = Tokenizer.from_file(str(path)) if path else False
        tokenizer, source = _FALLBACK or None, "fallback"
        model_tokenizer_repo = DEFAULT_TOKENIZER_REPO
    if tokenizer is None:
        return {"available": False, "source": source, "threshold": threshold, "applies": False,
                "listed": False, "bunsetsu": False, "results": []}
    normalize_text = None
    if model_generation == "v5":
        try:
            from irodori_tts_v5.text_normalization import normalize_text as _v5_norm
        except ImportError:
            v5_root = Path(__file__).resolve().parents[2] / "runtime" / "irodori-v5"
            if (v5_root / "irodori_tts_v5").is_dir() and str(v5_root) not in sys.path:
                sys.path.insert(0, str(v5_root))
            try:
                from irodori_tts_v5.text_normalization import normalize_text as _v5_norm
            except ImportError:
                _v5_norm = None
        if _v5_norm is not None:
            def normalize_text(text):
                return _v5_norm(text, preserve_tags=True)
    if normalize_text is None:
        try:
            from irodori_tts.text_normalization import normalize_text
        except ImportError:
            import unicodedata

            def normalize_text(text):
                return unicodedata.normalize("NFKC", text)
    scores = _scores(tokenizer)
    low = None
    applies = token_split_applies(model_tokenizer_repo, model_generation=model_generation)
    if threshold is not None and applies:
        low = low_score_tokenizer(tokenizer, threshold)
    listed = None
    if low is None and threshold is not None and v5_list_applies(model_tokenizer_repo, model_generation):
        listed = _listed_for(tokenizer)
    if bunsetsu:
        import bunsetsu as bunsetsu_module
        bunsetsu = applies and bunsetsu_module.available()

    def pieces(text, encoder, by_bunsetsu=False):
        tokens = []
        cursor = 0
        for index, part in enumerate(text.split(SPLIT_MARK)):
            if index:
                tokens.append({"split": True})
            subparts = bunsetsu_module.mark(part).split(SPLIT_MARK) if by_bunsetsu else [part]
            for sub in subparts:
                if not sub:
                    continue
                encoded_sub = sub
                respell_edits: list[tuple[int, int, int, int]] = []
                if listed is not None:
                    respelled, respell_edits = _respell_with_map(sub)
                    if encoder == "listed":
                        encoded_sub = respelled
                in_tag = _tag_char_mask(encoded_sub)
                if encoder is low and low is not None:
                    spans = _encode_low_spans_preserving_tags(tokenizer, low, sub)
                elif encoder == "listed":
                    spans = [(i, a, b) for i, a, b, _ in _encode_listed(listed, encoded_sub)]
                else:
                    encoding = encoder.encode(sub, add_special_tokens=False)
                    spans = [(i, a, b) for i, (a, b) in zip(encoding.ids, encoding.offsets)]
                for token_id, start, end in spans:
                    if start == end:
                        continue  # 読み込んだモデルのトークナイザは固定長にパディングすることがある
                    piece = encoded_sub[start:end]
                    if encoder == "listed":
                        token_str = tokenizer.id_to_token(token_id)
                        if token_str is not None:
                            readable = token_str.replace(SPACE_MARK, " ")
                            if readable.lower() == piece.lower():
                                piece = readable
                    score = scores.get(token_id, 0.0)
                    is_tagged = bool(in_tag and any(in_tag[start:end]))
                    if encoder == "listed" and respell_edits:
                        orig_start, orig_end, touched = _map_respell_span(start, end, respell_edits)
                    else:
                        orig_start, orig_end, touched = start, end, False
                    if listed is not None:
                        is_respelled = encoder != "listed" and any(
                            start < oe and os_ < end for _, _, os_, oe in respell_edits
                        )
                        is_low = not is_tagged and (token_id in listed[1] or is_respelled)
                    else:
                        is_low = low is not None and not is_tagged and _splits(piece, score, threshold)
                    entry = {
                        "text": piece,
                        "id": token_id,
                        "score": round(score, 2),
                        "low": is_low,
                        "tag": is_tagged,
                        "_span": (cursor + orig_start, cursor + orig_end),
                    }
                    if touched:
                        entry["_respelled"] = True
                    tokens.append(entry)
                cursor += len(sub)
        return tokens

    def finalize(orig_tokens, split_tokens):
        orig_exact = {}
        orig_ranges = []
        for tok in orig_tokens:
            span = tok.pop("_span", None)
            tok.pop("_respelled", None)
            if span is not None:
                orig_exact[span] = (tok["id"], tok["text"])
                orig_ranges.append((span[0], span[1], tok["text"]))
        if split_tokens is orig_tokens:
            return orig_tokens, orig_tokens
        for tok in split_tokens:
            span = tok.pop("_span", None)
            respelled = tok.pop("_respelled", False)
            if span is None:
                continue
            orig = orig_exact.get(span)
            if respelled or orig is None or orig[0] != tok["id"]:
                tok["changed"] = True
                s, e = span
                if orig is not None:
                    tok["from"] = orig[1]
                else:
                    for os_, oe_, otext in orig_ranges:
                        if os_ <= s and e <= oe_:
                            tok["from"] = otext
                            break
                    else:
                        overlapping = [otext for os_, oe_, otext in orig_ranges if os_ < e and s < oe_]
                        if overlapping:
                            tok["from"] = "".join(overlapping)
        return orig_tokens, split_tokens

    results = []
    for text in texts:
        text = normalize_text(decode_notation(str(text))).strip()
        original = pieces(text, tokenizer)
        split = low is not None or listed is not None or bunsetsu
        encoder = low if low is not None else "listed" if listed is not None else tokenizer
        split_tokens = pieces(text, encoder, bunsetsu) if split else original
        original, split_tokens = finalize(original, split_tokens)
        results.append({"text": text, "original": original, "tokens": split_tokens})
    return {"available": True, "source": source, "threshold": threshold,
            "applies": low is not None or listed is not None, "listed": listed is not None,
            "bunsetsu": bool(bunsetsu), "results": results}
