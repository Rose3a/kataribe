# Editor 経由の Irodori API

この文書は、起動中の kataribe / Irodori Editor エンジンを外部スクリプトから利用し、
Editor と同じ辞書・モデル・バックエンド設定で音声を生成する手順をまとめたものです。

エンジンは **VOICEVOX エンジン互換** です。VOICEVOX に対応したクライアントやライブラリは、
接続先を `http://127.0.0.1:50125` に変えるだけで使えます（VOICEVOX の既定ポートは 50021）。

## 使うエンドポイント

Editor 経由では、`http://127.0.0.1:50125` の API を使います。

| 用途 | メソッド | パス | 備考 |
|---|---:|---|---|
| バージョン | GET | `/version`, `/core_versions` | `/version` は合わせている VOICEVOX ENGINE の版（`0.27.0`）。kataribe の版は `/engine_manifest` の `irodori_engine_version` |
| API 仕様（OpenAPI 3） | GET | `/openapi.json` | Irodori 拡張フィールドの型・範囲・既定値を含む |
| 話者一覧 | GET | `/speakers` | |
| 話者情報 | GET | `/speaker_info?speaker_uuid=...` | |
| 音声クエリ作成 | POST | `/audio_query?text=...&speaker=...` | `text` と `speaker` は必須（VOICEVOX と同じ） |
| 音声合成 | POST | `/synthesis?speaker=...` | `speaker` は必須 |
| まとめて合成 | POST | `/multi_synthesis?speaker=...` | 音声クエリの配列を送ると、`001.wav`… の ZIP が返る |
| 作りながら受け取る | POST | `/streaming_synthesis?speaker=...` | 出来た所から WAV で送る。全体の長さは分からないので、ヘッダーの長さは仮の値で、終わりは接続が閉じて分かる。`start_offset` か 48000 以外の周波数を指定したときは、作り終えてから普通の WAV で返す。`segment_length` は使わない |
| 途中でやめられる合成 | POST | `/cancellable_synthesis?speaker=...` | 接続を切ると、順番待ちか音声に直す段で止まる |
| プリセット | GET/POST | `/presets`, `/add_preset`, `/update_preset`, `/delete_preset`, `/audio_query_from_preset` | VOICEVOX 互換。`irodori_*` も入れられる（下の「ほかのソフトから Irodori の設定を使う」） |
| ユーザー辞書 | GET/POST/PUT/DELETE | `/user_dict`, `/user_dict_word...` | VOICEVOX 互換 |
| トークンの分け方 | POST | `/irodori/tokenize` | `{"texts": [...]}`。読み込み中のモデルのトークナイザで分ける。結果の `original` は語彙分割なし、`tokens` は合成と同じ境目で語彙分割したとき（`docs/TOKEN_SPLIT.md`） |
| 辞書一括取込 | POST | `/import_user_dict?override=...` | |
| 共通設定・状態 | GET/POST | `/irodori/settings` | Irodori 独自 |
| 声づくり | GET/POST | `/irodori/voices...` | 下の「声づくり」を参照 |

エンジンはループバック (`127.0.0.1`) にだけ bind されます。

### 認証

VOICEVOX エンジンと同じ考え方です。

- **ブラウザ以外のローカルクライアント**（PowerShell、Python、各種 VOICEVOX クライアント）は、
  `Origin` ヘッダーを付けなければトークン不要でそのまま使えます。
- **この PC で開いているページ**（`http://localhost:3000` など）と**ブラウザの拡張機能**は、VOICEVOX
  互換の入口（`/irodori/` で始まらないもの。`/refresh` は除く）をトークン不要で使えます。
- **ほかのサイトのページ**から使うときは、`/irodori/settings` へ
  `{"allow_origins": ["https://example.com"]}` を送って足します（画面には設定がありません）。
- `/irodori/` で始まる独自の入口をブラウザから呼ぶときは、Editor の画面の `Origin` と、
  `GET /irodori/session` で得たトークン（`X-Irodori-Session` ヘッダー）が要ります。
  それ以外のサイトからの要求は 403 になります。

`tools/verify_api_auth.py` で、この入口の動作を実物のエンジンに対して確かめられます。

## 設定の引き継ぎ

Editor 経由の `/synthesis` では、次のように設定が適用されます。

| 設定 | 保存場所・入力 | 適用範囲 |
|---|---|---|
| `backend` | Editor の「エンジン」設定、`/irodori/settings` | 全リクエスト。`cpu` / `cuda` / `triton` / `trt` / `radeon`。`triton` は CUDA 版と同じ PyTorch で動き、計算の一部を Triton のカーネルに置き換えて速くする（v5 では音声を作る本体とボコーダ、v4 系ではボコーダだけ。NVIDIA RTX 30 系以降と、Windows では triton-windows が必要）。使えるものは `GET /irodori/settings` の `availableBackends` で分かる。保存したエンジンが起動時に使えなければ、ほかの設定は残して `cuda`（無ければ `cpu`）で動く |
| `codec_backend` | Editor の共通設定、`/irodori/settings` | 計算結果を音声の波形に直す部分（ボコーダ）の実行方式。`auto`（既定）/ `pytorch` / `trt`。`auto` は `backend` にそろえる: `trt` なら TensorRT、`triton` なら通常の 48kHz（`codec_decoder` が `full`）と 24kHz（`fast-24k`）は Triton・ほかは PyTorch、それ以外は PyTorch。`pytorch` は TensorRT を使わない指定で、`backend` が `triton` なら上と同じく Triton を使う。`trt` は `backend` が `trt` / `triton` / `cuda` で、TensorRT を導入してあるときだけ選べる。変えるとモデルを読み込み直す |
| `model` | Editor の「モデル」設定、`/irodori/settings` | 全リクエスト |
| `seed` | Editor の共通設定、`/irodori/settings` | `irodori_seed` が省略された場合の既定値。初期値は画面のセリフの既定と同じ 4763674。古い版でセットアップした環境では 1001 が保存されていることがあり、そのときは省略すると画面と違う音声になる（`GET /irodori/settings` の `settings.seed` で確かめられる） |
| `default_steps` | Editor の共通設定、`/irodori/settings` | `irodori_steps` が省略された場合のステップ数。初期値 8 |
| `sway_coeff` | Editor の共通設定 | 行クエリへ適用。入力側の同名値より優先 |
| `token_split_threshold` | Editor の共通設定、`/irodori/settings` | 語彙分割の境目。`-10` / `-11` / `-12` / `-13`（既定）/ `none`。4文字以上で出現度がこれ以下のトークンを避けて分ける。v4 Small 系（modernbert-ja）のモデルにだけ当たる。変更はモデルの再読み込みなしで次の合成から有効。セリフごとの `irodori_token_split` が `off` なら常に当てない |
| `token_split_bunsetsu` | Editor の共通設定、`/irodori/settings` | 試験中。`true` なら文節の頭（助詞・助動詞のあとに自立語が来る位置）でも分けてエンコードする（`に乗\|ったら` → `に\|乗った\|ら`）。MeCab（fugashi・unidic-lite）を使う。既定 `false`。当たる条件は `token_split_threshold` と同じ（v4 Small 系・セリフの `irodori_token_split` が `on`）で、境目が `none` でも効く。`GET /irodori/settings` の `tokenSplit.bunsetsu` / `bunsetsuAvailable` で状態が分かる |
| CFG / step / Schedule / 音声長 / caption / 話速など | 音声クエリの `irodori_*` / `speedScale` | その1行だけ |
| ユーザー辞書 | プロジェクトルートの `user_dictionary.json` | `/audio_query` と合成時のテキスト変換（`irodori-tts/wrapper/data/builtin_readings.json` は切り離されており、既定では適用しない） |

現在の backend・model・seed・`token_split_threshold` は `GET /irodori/settings` で確認できます。
同じ応答の `tokenSplit`（`threshold` / `applies` / `modelTokenizer`）で、語彙分割が
いまのモデルに効くかが分かり、`modelInfo` には量子化の種類（`quantization`）と
モデルのテキストのトークナイザ（`textTokenizerRepo`）が入ります。Editor のセリフごとの
設定まで同じにしたい場合は、`/audio_query` の応答へ同じ `irodori_*` 値を追加してから
`/synthesis` に渡します。

## PowerShell の最小例

次の例は、起動中の Editor から話者IDを取得し、ユーザー辞書を通した音声クエリを作り、
Editor の現在設定を使って `outputs\editor-api.wav` を生成します。

```powershell
$Base = "http://127.0.0.1:50125"

# 表示名から話者の style ID を解決する。IDを固定値で保存しないこと。
$speakers = Invoke-RestMethod "$Base/speakers"
$speakerInfo = $speakers | Where-Object { $_.name -eq "つくよみちゃん" } | Select-Object -First 1
$speaker = $speakerInfo.styles[0].id

# audio_query が user_dictionary.json を反映した kana を返す。
$text = "辞書を引き継いだテストです。"
$query = Invoke-RestMethod "$Base/audio_query?text=$([uri]::EscapeDataString($text))&speaker=$speaker" `
  -Method Post

# 省略した項目は Editor 側の既定値・共通設定が使われる。
$query | Add-Member -NotePropertyName irodori_steps -NotePropertyValue 8 -Force
$query | Add-Member -NotePropertyName irodori_schedule -NotePropertyValue "sway" -Force
$query | Add-Member -NotePropertyName irodori_caption -NotePropertyValue "落ち着いた読み方" -Force

New-Item -ItemType Directory -Force outputs | Out-Null
Invoke-WebRequest "$Base/synthesis?speaker=$speaker" `
  -Method Post -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes(($query | ConvertTo-Json -Depth 20))) `
  -OutFile "outputs\editor-api.wav"
```

`speaker` は `/speakers` の `styles[].id` を使います。話者ファイルの追加・更新でIDの
一覧が変わることがあるため、アプリケーション側で固定値を埋め込まず毎回解決してください。

## 音声クエリで指定できる Irodori 拡張値

JSON のキーは snake_case で指定します。`irodoriSteps` のような camelCase や綴りの間違いは
**422 で拒否**され、`msg` に正しい名前の候補が入ります（黙って既定値で合成はしません）。
型・範囲・既定値の一覧は `GET /openapi.json` の `components.schemas.AudioQuery` にもあります。
選択中のモデルで既定が変わる項目には `default` が無く、`x-irodori-default-by-model` に
`{"v4": ..., "v5": ...}` の形で入っています。モデルの世代は `GET /irodori/settings` の
`modelInfo.generation` で分かります。既定のままでよい項目は、値を送らずに省略してください。

| キー | 型 | 範囲・既定 | 説明 |
|---|---|---|---|
| `irodori_text` | string | | 元の文章。合成時に辞書を再適用する。省略時は `kana`。`\|`（全角の `｜` も可）を書くと、読まずにその位置でトークンを分ける（`docs/TOKEN_SPLIT.md`） |
| `irodori_seed` | integer / null | 0〜2^63-1（9223372036854775807）、既定は共通設定の `seed`（初期値 4763674） | null でランダム。範囲外は 422 |
| `irodori_steps` | integer | 1〜80、既定は共通設定の `default_steps`（初期値 8） | PDD 蒸留モデルでは指定によらずモデルのステップ数（2 か 4）。MeanFlow は 4 が目安だが、省略時は 4 にならず共通設定の値になる |
| `irodori_schedule` | string | `sway`（既定） / `linear` | MeanFlow では無視 |
| `irodori_seconds` | number / null | 0.1〜60、null で自動 | 音声長 |
| `irodori_caption` | string / null | 2000文字まで | 場面・話し方・感情 |
| `irodori_caption_strength` | number | 0〜1、既定 1 | |
| `irodori_speaker_strength` | number | 0〜1、既定 1 | 基本話者の強さ |
| `irodori_cfg_text` / `irodori_cfg_caption` | number | 0〜20、既定 3 / 3 | MeanFlow・PDD では無視 |
| `irodori_cfg_speaker` | number | 0〜20、**既定はモデルで変わる: v4 系 3 / v5 5** | v4 系で前のセリフの続きとして作る行は、3 なら 2 にする。MeanFlow・PDD では無視 |
| `irodori_cfg_voice` / `irodori_cfg_style` / `irodori_cfg_tag` | number | 0〜20、既定 3 / 5 / 5 | v5 だけ。声質の指示・話し方の指示・演技タグの CFG。MeanFlow・PDD では無視 |
| `irodori_cfg_range` | number | 0〜1、**既定はモデルで変わる: v4 系 0.75 / v5 1** | CFG をかけるステップの範囲。cfg_min_t = 1 − 0.5×値（1 で 0.5、0.75 で 0.625、0.5 で 0.75）、0 で CFG なし。MeanFlow・PDD では無視 |
| `irodori_additional_speakers` | array | 最大3件 | `[{"style_id": 123, "strength": 0.5}]`。音声参照と同時には使えない |
| `irodori_reference_audio` | object / null | 最大10MB | `{"dataUrl": "data:audio/...;base64,...", "mime": "...", "name": "..."}` |
| `irodori_reference_strength` | number | 0〜1、既定 1 | 参照音声の強さ |
| `irodori_english_reading` | string | `off` / `katakana` / `hiragana`、**既定はモデルで変わる: v4 系 `katakana` / v5 `off`** | 英単語・英文の読み。v5 は英語をそのまま読めるので変換しない。`off` は英字のまま、ほかはその表記に変換してから合成する |
| `irodori_english_spacing` | string | `keep`（既定） / `join` | 変換した英語の前後の空白。`join` なら詰めてつなげて読む（`アイ ラブ ユー.` → `アイラブユー.`）。`off` のときは使わない |
| `irodori_kana_style` | string | `katakana`（既定） / `hiragana` | `hiragana` なら文中のカタカナをひらがなにして読ませる |
| `irodori_token_split` | string | `on`（既定） / `off` | 語彙分割。v4 Small 系では、4文字以上で出現度が境目以下のまとまりトークン（`浦和レッズ` など）を避けて、細かいトークンで読ませる。v5 では、そのままでは言えないと確かめた語（分け方辞書）だけを分ける（`docs/TOKEN_SPLIT.md`） |
| `irodori_length_check` | string | `on`（既定） / `off` | 長さの測り直し。v5 では何もしない。時間予測が長すぎたとき（末尾の余計な発話・ループの原因）に、1 回目の合成の注意から最後の語に届いた位置を測り、その語の予測の長さを足した見積もりより 1 回目が 1 割以上長ければ、同じシードで短く作り直す（文の中身の予測の 0.8 倍より短くはしない。作り直しが読み終えなければ少し長くしてもう一度、それでもだめなら 1 回目の長さ）。v4.1 Small 系の RF モデルを PyTorch の CUDA / CPU か、TensorRT の adaLN 版の plan（BF16・W8A8）で動かすときだけ効く（従来の plan・INT4・MeanFlow・Large・`irodori_seconds` 指定時・次のセリフの先読みのときは何もしない。前のセリフからの続きでも効く。ストリーミング再生では、作り直さなかったときも 1 回目の音声は流さず最後にまとめて送る） |
| `speedScale` | number | 0.25〜4.0、既定 1 | 話速（VOICEVOX と同じ名前） |

- `irodori_text` は元の文章として保持してください。`kana` だけを置き換えると、合成時
  に辞書が再適用されず、Editor と同じ結果にならない場合があります。
- `irodori_english_reading`・`irodori_english_spacing`・`irodori_kana_style`・`irodori_token_split`
  はセリフごとの設定です。Editor の「セリフの設定」→「読み方」で選んだ値がそのまま送られます。
- `irodori_english_spacing=join` は、変換した語とユーザー辞書の読みの前後の空白を詰めます。
  空白があると Irodori は語ごとに区切って読むためです。改行は詰めません。
- `irodori_length_check=on` では、モデルが自分の速さで読み終えたあとの余りを削るので、
  `speedScale` を 1 より小さくしても（ゆっくりにしても）音声はほぼ通常の長さになります。
  モデルはもともと長さを伸ばしてもゆっくり話さず、余った時間に台本に無い発話をしていました。
  速くする側（`speedScale` > 1）は変わりません。
- `pitchScale`・`intonationScale`・`pauseLength`・`pauseLengthScale`・`accent_phrases` は、互換のため
  受け付けますが使いません（Irodori は文章から直接合成します）。

出来上がった音声にかける VOICEVOX の項目は使えます。既定値のままなら音声は変わりません。

| キー | 範囲・既定 | 説明 |
|---|---|---|
| `volumeScale` | 0〜100、既定 1 | 音量（倍率） |
| `prePhonemeLength` / `postPhonemeLength` | 0〜60 秒、既定 0.1 | 前後の無音。0.1 はモデルの作った間のままで、それより長くした分だけ無音を足す。短くしても削らない |
| `outputSamplingRate` | 8000〜192000、既定 48000 | 出力の周波数 |
| `outputStereo` | 既定 false | true なら左右に同じ音を入れたステレオ |

`/irodori/synthesis_stream` には、この 4 種類はかかりません。

## ほかのソフトから Irodori の設定を使う

送る JSON を変えられないソフトでも、次の 2 つの方法で `irodori_*` を渡せます。どれも任意で、
付けなければこれまでと同じ音です。同じ項目は **JSON → URL → スタイル** の順に優先します。

1. **URL に付ける**: `/synthesis?speaker=...&irodori_steps=16&irodori_caption=...`。`/audio_query` に付けると、
   返る JSON に入ります。`null` は `irodori_seed=null` のように書き、配列は JSON の文字列で書きます。
   名前や範囲の間違いは 422 です。
2. **話者のスタイルとして選ぶ**: セリフの設定の「ほかのソフト用のスタイル」で、いまの設定に名前を付けると、
   `/speakers` のその話者に `ノーマル` と並んで出ます（kataribe の画面には出ません）。ソフトでは
   話者を読み込み直して、そのスタイルを選ぶだけです。スタイルの番号は、名前や中身を変えても変わりません。

API からスタイルを作るときは、`POST /add_preset` に VOICEVOX のプリセットの項目と `irodori_*`、
`"irodori_as_style": true` を送ります。文章・音声参照・音声長などセリフごとの項目は入れられません（422）。
プリセットは `irodori-tts/presets.json` に保存します。

## ユーザー辞書

Editor の辞書ダイアログで追加した単語は、同じエンジンの API に即時反映されます。
外部APIから登録する場合は、VOICEVOX互換の辞書エンドポイントを使います。

```powershell
$params = @{
  surface = "Irodori"
  pronunciation = "イロドリ"
  accent_type = 0
  priority = 10
}
$encoded = ($params.GetEnumerator() | ForEach-Object {
  "$([uri]::EscapeDataString($_.Key))=$([uri]::EscapeDataString([string]$_.Value))"
}) -join "&"

$wordId = Invoke-RestMethod "$Base/user_dict_word?$encoded" -Method Post
Invoke-RestMethod "$Base/user_dict"
```

辞書の一括取込は、`GET /user_dict` で得たオブジェクトと同じ形式を JSON body にして
`POST /import_user_dict?override=true` へ送ります。`override=false` なら既存項目を優先します。
辞書変更後は音声キャッシュを使い回さず、次の `/audio_query` と `/synthesis` を新しく
実行してください。

## 声づくり

セリフで生成した声を、話者として保存する API です（トーク画面のセリフの設定パネル「声づくり」が使います。
実装は `irodori-tts/wrapper/voice_design.py`）。保存した声は `speakers/声づくり/<ID>/` に置かれ、
`/speakers` に通常の話者と同じように並びます。合成では保存した参照音声のエンコード結果を使い、
透かしは入れません。

| 用途 | メソッド | パス | body / 応答 |
|---|---:|---|---|
| 保存 | POST | `/irodori/voices/save` | `{"name", "speaker": style ID, "query": 合成に送ったのと同じ query, "icon"?: 画像の data URL}` → `{"id", "speakerUuid"}` |
| 名前・アイコンの変更、声の差し替え | POST | `/irodori/voices/update` | `{"id", "name"?, "icon"?, "speaker"?, "query"?}`。query を付けるとそのセリフの声に差し替える。ID（話者 ID）は変わらない |
| 削除 | POST | `/irodori/voices/delete` | `{"id"}` |
| 一覧 | GET | `/irodori/voices` | 名前・キャプション・セリフ・シード・モデル・`speakerUuid` など |
| 保存した音声・アイコン | GET | `/irodori/voices/audio?id=...`, `/irodori/voices/icon?id=...` | WAV / PNG |

- 保存に使う音声は、このエンジンが合成した結果だけです。エンジンは参照音声を使わない合成の結果を、
  合成条件（`query` と話者）をキーにして直近24本覚えておき、保存のときに照合します。外部の音声ファイルからは作れません。
- 覚えていない条件でも、シードが決まっていればエンジンが同じ条件で作り直して保存します（合成は決定的）。
  シードが空欄（ランダム）で覚えていなければ、もう一度生成してから保存してください。
- 音声参照を使ったセリフの声は保存できません。声づくりの声は追加話者・話者マージには使えません。
- 参照音声の latent は codec ごとに保存し、codec の違うモデルでは保存した音声から作り直します。
- キャプションは「落ち着いた男性の声で、低めのトーンでゆっくり読み上げてください。」のような
  「〜の声で、〜読み上げてください」の形が効きやすい（体言止めの説明文は効きにくい）。

## 立ち絵

話者ファイルの隣に `<名前>.psd`・`.pfv`・`.tachie.json`・`.tachie.txt`・`.icon.png` として保存する。`speaker` は `/speakers` の `speaker_uuid`。どれもセッショントークンが要る。話者ファイルの無い話者は 404。

| 用途 | メソッド | パス | 内容 |
| --- | --- | --- | --- |
| 情報 | GET | `/irodori/tachie?speaker=...` | `{"psd": {"version", "bytes", "name"} か null, "config", "pfv", "readme", "hasIcon", "hasPortrait"}` |
| PSD 本体 | GET | `/irodori/tachie/psd?speaker=...` | PSD のバイト列 |
| PSD を付ける | POST | `/irodori/tachie/psd?speaker=...&name=...&entry=...` | 本文は PSD か ZIP のバイト列（512MB まで）。ZIP に PSD が 2 つ以上あり `entry` が無ければ、何も変えずに `{"choices": [...]}` を返す |
| 着せ替え・表情の保存 | POST | `/irodori/tachie/save` | `{"speaker", "config"?, "pfv"?}` |
| アイコン | POST | `/irodori/tachie/icon` | `{"speaker", "icon": PNG の data URL}` |
| 外す | POST | `/irodori/tachie/delete` | `{"speaker"}`。切り抜いたアイコンも消し、元のアイコンに戻す |

## エラー

| ステータス | 意味 | 本文 |
|---:|---|---|
| 400 | 実行できない要求（未知の話者、文章が長すぎる、空の文章など） | `{"detail": "説明"}` |
| 403 | 許可外の `Origin`、またはブラウザからの要求でトークンが無い・古い | `{"detail": "..."}` |
| 422 | 入力エラー（必須パラメータなし、型・範囲違い、未知の `irodori_*` キー） | VOICEVOX（FastAPI）と同じ `{"detail": [{"type", "loc", "msg", "input"}]}` |
| 429 | 合成の待ち行列（32件）が一杯 | `Retry-After` ヘッダーの秒数だけ待って再試行 |

- 同時に届いた合成（`/synthesis`・`/irodori/synthesis_stream`）は断らずに、届いた順に1件ずつ合成します。待っている間に接続を切った要求は合成せずに飛ばします。
- 文章は最大 256 文字（v5 モデルは 1024 文字）です。v5 では、予測した長さが 60 秒を超える行だけを
  約 100 字ずつ文末や読点で分けて作り、0.3 秒の間でつないだ 1 本の音声を返します。
- `/irodori/settings` の POST は Editor 共通設定を変更し、`irodori-tts/editor-settings.json`
  に保存します。通常はEditor画面の「設定を適用」を使い、外部APIから変更する場合は
  他の生成処理と競合しないようにしてください。変更は Editor の画面にすぐには反映されません。
- API はローカル利用を前提にしています。ポート50125を外部ネットワークへ公開しないでください。

## コマンドラインから使う場合

`irodori-tts/wrapper/tts_cli.py` はモデルを自分で読み込んで合成する独立した CLI です。
手軽ですが、Editor の辞書・共通設定・読み込み済みのモデルは使いません。Editor と同じ結果が
必要な場合は、この文書の API を使ってください。

## 関連ファイル

- `irodori-tts/wrapper/editor_engine.py` — Editor 経由のサーバー実装
- `irodori-tts/wrapper/voicevox_engine.py` — VOICEVOX互換エンドポイント、認証、入力チェック（`IRODORI_QUERY_FIELDS`）
- `irodori-tts/wrapper/reading_dictionary.py` — `user_dictionary.json` の読み変換
- `irodori-tts/wrapper/english_reading.py` — 英単語・英文のカタカナ読み（発音データは `tools/build_english_dictionary.py` で再生成）
- `irodori-tts/wrapper/token_split.py` — 語彙分割（出現度の低い長いトークンを避けてエンコードする）
- `irodori-tts/tests/test_voicevox_compat.py` — VOICEVOX 互換 API の契約テスト
- `voicevox-editor/IRODORI_EDITOR.md` — Editor画面とエンジンの設定説明
