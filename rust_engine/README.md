# Rust 版エンジンの試作（記録用ブランチ）

kataribe の音声合成エンジン（Python の `irodori-tts/wrapper/editor_engine.py`）を、PyTorch を使わない Rust＋TensorRT で書き直した試作です。
**main には入れない記録用**のブランチで、2026-11-28 時点のソースと検証結果をそのまま残しています。

- 元にした版：**kataribe 0.1.3**（Python 版。main の `c4af646`「0.1.3 の更新情報に…」の時点）。Rust 版の `/version` も 0.1.3 を返します。
- 開発は git 管理外の `work/rust_engine` で行いました。このフォルダはその写しです。報告書の中の `work/rust_engine_ort` などは、当時の作業フォルダの名前です。
- 対象のモデルは v4.1 Small Blockwise の W8A8（TensorRT）だけです。
- フロントエンド（`voicevox-editor`）はそのまま使います。Rust 版は同じ API（127.0.0.1:50125）を話すエンジンとして差し替えます。

## できていること
- **合成**：テキスト前処理（Python と 12,202 文×74 項目で全件一致）、続き生成（prefix）、先読み、長さの測り直し、ストリーミング、
  キャプション、声のデザイン、参照音声（codec エンコーダ）、透かし、省VRAM モード。
- **エンジンの API**：`/speakers`・`/audio_query`・`/synthesis`・`/irodori/synthesis_stream`・ユーザー辞書・設定・tokenize・声づくりの一覧など、
  エディタが使うものは Python と同じ答え（話者 ID も同じ作り方）。ブラウザ版エディタで 1 行生成・連続再生まで確認。
- **話者**：マージ 2 種類（Python とビット一致）、音声から話者ファイルを作る API（学習の 0 ステップ目と一致）。
- **CPU / DirectML**：onnxruntime で TensorRT なしでも合成できる（`--backend cpu|dml`）。
- **堅牢さ**：問い合わせの検査は Python と同じ（422）。壊れた WAV・止まった通信・大量の同時接続で落ちない・止まらない。

## 結果の要点（RTX 3060、Python 版 0.1.3 との比較）
| | Python | Rust |
|---|---|---|
| 起動から最初の音声 | 27〜61 秒 | 約 5 秒 |
| 1 行（話者あり、中央値） | 235 ms | 184 ms（その後の最適化で短文 81→58 ms など） |
| 1 行（話者なし、中央値） | 296 ms | 152 ms |
| 読みの誤り（JSUT 500 文×5 条件、Kana-CER） | 1.75% | 1.80%（差なし） |
| 4 並列の処理能力 | 2.82 件/秒 | 4.81 件/秒 |
| RAM / VRAM | 3.05 GB / 3.3〜5.4 GB | 0.95 GB / 2.0〜2.9 GB |

詳しくは `RESULTS.md`、各検証は `eval/REPORT.md`（品質）・`load/REPORT.md`（負荷）・`reports/`（CPU/DirectML・最適化・話者埋め込み）、
速さの段階ごとの比較は `bench/speed.html`。

## まだできていないこと
- **エディタ側**：Rust 版エンジンを選ぶ仕組み、話者マージ・音声から話者を作る画面、配布物（bat・インストーラ）への組み込み。
- **話者の学習**：勾配が要るので torch なしでは無理と判断（Python に残す前提）。
- **未移植の機能**：ASR のタイムライン（口パク）、モデルの切り替え（Large・MeanFlow・ほかのチェックポイント）、モデルの保存場所の管理、
  声づくりの試聴・保存（一覧・音声・アイコンの読み出しだけある）。
- **CPU / DirectML の速さ**：DirectML は 1 行 1.6〜3.6 秒、CPU は 4〜30 秒（TensorRT の 10〜100 倍）。DirectML は待機中も VRAM 3.2 GB を持ったまま。
  Radeon の実機では未確認。
- **Python とのずれ**：参照音声を使うと長さが 1〜2% 短い（codec エンコーダが FP32、Python は bf16）。
- **決めていないこと**：音声から作った話者の透かし（今は Rust だけ入れる。Python の版はその印を読まない）。
- **配布の形**：ONNX を作る部分（`tools/export_*.py`）は開発側で torch が要る。利用者の PC では `build-plans` で ONNX から plan を作る。
  TensorRT の DLL（約 400 MB）をどう配るかは未定。
- **設定**：Python 版の設定（`irodori-tts/editor-settings.json`）は初回だけ写す。その後は別々（`work/rust_engine/rust-settings.json`）。

## 含めていないもの
- ツールチェーン（`.toolchain`）、ビルド結果（`target*`）。
- `third_party/`：TensorRT 11.3 のヘッダ（NVIDIA の SDK から `third_party/tensorrt-11.3/include` へ）、
  onnxruntime-directml 1.24.4 の DLL（PyPI の wheel から `third_party/ort-dml-1.24.4/onnxruntime/capi` へ）。
- plan・ONNX・モデルの重み、キャプチャ（音声・テンソル）、評価の音声と書き起こし、ログ。

## ビルドと起動（kataribe のフォルダの下に置いた状態）
```
# Rust は rustup を CARGO_HOME / RUSTUP_HOME をこのフォルダの .toolchain にして入れる（env.sh がその設定）
source env.sh
cargo build --release --features server
# 開発側（torch あり）：plan の材料を作る
../.local/venv/Scripts/python.exe -I -X utf8 tools/export_encoders.py plans
# エンジンとして（Python のエンジンは止めておく）
./target/release/kataribe-rs.exe serve plans 50125
# CPU / DirectML（ONNX は tools/export_ort.py で作る）
./target/release/kataribe-rs.exe serve <onnx のフォルダ> 50125 --backend dml
```
kataribe のフォルダ（venv・モデルのキャッシュ・speakers）は、exe かこのフォルダから上にたどって `irodori-tts/` があるところを使います。
別の場所なら `KATARIBE_HOME` で指定します。

## フォルダ
- `src/`：エンジン本体（`server/` が HTTP、`pipeline.rs` が合成、`engine.rs` が DiT と codec、`model.rs` が TensorRT / onnxruntime の切り替え）
- `crates/frontend/`：テキスト前処理（Python の wrapper と同じ結果）
- `shim/`：TensorRT の C++ API を Rust から呼ぶ薄い層、`kernels/`：torch と同じ乱数（Philox）
- `tools/`：Python との比較・plan の書き出し・速さの測定、`eval/`：品質評価、`load/`：負荷と異常入力、`bench/`：速さの比較
- `merge_check.sh` / `server_check.sh`：取り込み後の確認（出力のビット一致、サーバーの検査）
