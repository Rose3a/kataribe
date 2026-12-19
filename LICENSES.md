# ライセンス一覧

このファイルは、リポジトリ内のコードと、標準設定で取得・利用するモデルについて、
どのライセンスが適用されるかを示す一覧です。個別のライセンステキストまたはモデルカードと
内容が異なる場合は、そちらを優先します。

## ソースコード

| 場所 | 対象 | ライセンス | 主な条件 | ライセンステキスト |
| --- | --- | --- | --- | --- |
| ルートの補助スクリプト、`bat/` | セットアップ・起動用スクリプト | MIT | コピーまたは重要な部分を配布するときは、著作権表示と許諾表示を残します。 | `LICENSE` |
| `irodori-tts/` | Irodori API ラッパー、エンジン連携コード、テスト | MIT | コピーまたは重要な部分を配布するときは、著作権表示と許諾表示を残します。 | `LICENSE` |
| `tools/` | セットアップ・検証用スクリプト | MIT | コピーまたは重要な部分を配布するときは、著作権表示と許諾表示を残します。 | `LICENSE` |
| `voicevox-editor/` | 改変を含む VOICEVOX Editor | LGPL-3.0、または VOICEVOX 上流から別途取得するライセンス | LGPL-3.0 を選ぶ場合は、改変部分を含む対応ソースコードの提供など、同ライセンスの条件に従います。別途取得したライセンスを使う場合は、その条件に従います。 | `voicevox-editor/LICENSE`、`voicevox-editor/LGPL_LICENSE`、`voicevox-editor/GPL_LICENSE` |
| `runtime/trt-lab/repo/` | 改変を含む Irodori-TTS ランタイム | MIT | コピーまたは重要な部分を配布するときは、著作権表示と許諾表示を残します。 | `runtime/trt-lab/repo/LICENSE` |
| `irodori-tts/wrapper/vendor/haas_asr/` | 話者学習の書き起こしに使う Haas-ASR の推論コード（third-intelligence/Haas-ASR を同梱） | Apache-2.0 | 再配布時はライセンスの写しを添え、変更したファイルには変更した旨を示します。 | `licenses/haas-asr.txt` |
| `irodori-tts/wrapper/vendor/haas_onnx/` | 口パクの時刻測りに使う Haas-ASR のオンデバイス推論コード（third-intelligence/Haas-ASR の ondevice/common を変更せずに同梱） | Apache-2.0 | 再配布時はライセンスの写しを添えます。 | `licenses/haas-asr.txt` |
| `irodori-tts/wrapper/vendor/lfm_decoder.py` | Fast Decoder（ボコーダ）の推論コード（Aratako/Irodori-TTS の `irodori_tts/lfm_decoder.py` を変更せずに同梱。層の部分は Hugging Face Transformers 由来） | MIT（Transformers 由来の部分は Apache-2.0） | 再配布時は著作権表示とライセンスの写しを添えます。 | `runtime/trt-lab/repo/LICENSE`、`licenses/haas-asr.txt`（Apache-2.0 の全文） |

`voicevox-editor/` に含まれる Irodori 向けの追加・変更部分は、MIT には切り替わらず
LGPL-3.0 の対象です。
Editor の JavaScript 依存パッケージと実行環境の依存パッケージは、それぞれのパッケージの
ライセンスが適用されます。詳細はアプリの「ヘルプ → ライセンス情報」と
`voicevox-editor/public/licenses.json`、`dependency-licenses.json`、
`runtime-licenses.local.json`（セットアップがこの PC の実行環境から作成します。
未セットアップの場合は `runtime-licenses.json`）を確認してください。

## 標準モデル・データ

| 名前 | 用途 | ライセンス | 主な条件・確認先 |
| --- | --- | --- | --- |
| Irodori-TTS-v4.1-Small | 音声生成モデル | MIT License + モデルカードの Ethical Restrictions | 著作権表示と許諾表示を残して再配布します。なりすましや、誤情報を目的とする音声生成は禁止されています。配布ページ: <https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small> |
| Semantic-DACVAE-Japanese-32dim | 音声コーデックモデル | 配布ページの MIT 表記 | 再配布時は著作権表示と許諾表示を残します。配布ページ: <https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim> |
| Semantic-DACVAE-Japanese-32dim-Fast-Decoder | 読み上げ向けの音声デコーダ（設定で選んだときだけ取得） | MIT | 再配布時は著作権表示と許諾表示を残します。配布ページ: <https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder> |
| ModernBERT-ja-310m | 日本語テキストエンコーダー・トークナイザー | MIT License | 再配布時は著作権表示と許諾表示を残します。配布ページ: <https://huggingface.co/sbintuitions/modernbert-ja-310m> |
| Haas-ja-v1.5（ONNX int8 版） | リップシンク・文字ごとの表示の時刻を測る ASR モデル（初回利用時に取得） | Apache-2.0 | 再配布時はライセンスの写しを添えます。元モデル: <https://huggingface.co/third-intelligence/Haas-ja-v1.5>、取得元（配布元による ONNX / int8 版）: <https://huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX> |
| CMU Pronouncing Dictionary | 英単語の読み変換（`irodori-tts/wrapper/data/cmudict.txt.gz`、英字の見出しと第1発音だけに加工） | BSD 2-Clause License | 再配布時は著作権表示と許諾表示を残します。ライセンステキスト: `licenses/cmudict.txt`、配布元: <https://github.com/cmusphinx/cmudict> |
| 話者埋め込み・参照音声・肖像画像 | 話者の音声・画像データ | 話者ごとに異なる | 話者ごとの `credit.txt` または配布元が示す利用条件に従います。本人または権利者の許可も必要です。 |

## 選んだときだけ取得するモデル

エディタのモデル欄で選ぶと、初回の適用時に Hugging Face から取得します。配布物には含みません。

| 名前 | 用途 | ライセンス | 主な条件・確認先 |
| --- | --- | --- | --- |
| Irodori-TTS-v4.1-Small-Yomi-Tech-tuned | 音声生成モデル（難読漢字・技術用語の読み改善版） | 重み・コード: MIT License + モデルカードの Ethical Restrictions / 埋め込みの読み辞書: CC BY-SA 4.0 | 読み辞書の外来語は JMdict（© EDRDG, CC BY-SA 4.0）由来です。出典の表示を残します。辞書データを取り出して加工・再配布する場合は CC BY-SA 4.0 を適用します。配布ページ: <https://huggingface.co/j-llm/Irodori-TTS-v4.1-Small-Yomi-Tech-tuned>、JMdict のライセンス: <https://www.edrdg.org/edrdg/licence.html> |
| Irodori-TTS-v4-Large | 音声生成モデル（大容量版） | Gemma Terms of Use + モデルカードの Ethical Restrictions | テキストエンコーダーが T5Gemma 2 由来のため、Gemma の利用規約と禁止用途ポリシーに従います。なりすましや、誤情報を目的とする音声生成は禁止されています。配布ページ: <https://huggingface.co/Aratako/Irodori-TTS-v4-Large> |
| Irodori-TTS-v4-Large-Quantized | 音声生成モデル（大容量版の INT8 などの量子化版） | Gemma Terms of Use + モデルカードの Ethical Restrictions | Irodori-TTS-v4-Large と同じ条件です。配布ページ: <https://huggingface.co/Aratako/Irodori-TTS-v4-Large-Quantized> |
| Haas-ja-v1.0 | 話者学習の書き起こし用 ASR モデル（`bat\haas_setup.bat` を実行したときだけ取得） | Apache-2.0 | 再配布時はライセンスの写しを添えます。配布ページ: <https://huggingface.co/third-intelligence/Haas-ja-v1.0> |

モデル重み、トークナイザー、話者データ、参照音声、画像、生成音声は、上のコードライセンスとは
別の配布物です。モデルや話者を追加・差し替えた場合は、その配布元が示すライセンスと利用条件を
確認してください。

## Irodori-TTS 音声生成モデルの用途上の制約

以下は LGPL-3.0 や MIT License の条件ではなく、標準の Irodori-TTS モデルカードで
示されている利用上の制約です。

- 本人の明示的な同意なしに、実在する個人の声を模倣・なりすましする目的で使用しないでください。
- 人を欺いたり、誤情報を広めたりする目的のディープフェイク音声を生成しないでください。
- 参照音声なしの生成でも、実在の人物の声に偶然似ることがあります。特定の人物の声だと断定して扱わないでください。
- 利用する地域・用途に適用される法令とサービス規約を確認してください。

## 上流プロジェクト

- Irodori-TTS: <https://github.com/Aratako/Irodori-TTS>
- VOICEVOX Editor: <https://github.com/VOICEVOX/voicevox>
- VOICEVOX Engine: <https://github.com/VOICEVOX/voicevox_engine>
