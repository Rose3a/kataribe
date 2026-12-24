# Rust 版エンジンの試作（記録用ブランチ）

kataribe の音声合成エンジン（Python の `irodori-tts/wrapper/editor_engine.py`）を、PyTorch を使わない Rust＋TensorRT で書き直した試作です。
**main には入れない記録用**のブランチで、2026-11-28 時点のソースと検証結果をそのまま残しています。

- 元にした版：**kataribe 0.1.3**（Python 版。main の `c4af646`「0.1.3 の更新情報に…」の時点）。Rust 版の `/version` も 0.1.3 を返します。
- 開発は git 管理外の `work/rust_engine` で行いました。このフォルダはその写しです。報告書の中の `work/rust_engine_ort` などは、当時の作業フォルダの名前です。
- 対象のモデルは Irodori-TTS の v4.1 Small 系統（通常の v4.1 Small、Blockwise の bf16 / W8A8）です。モデルごとに plan を作っておけば、エディタの設定からの切り替えで使えます（下の「モデルと plan の置き方」）。
- フロントエンド（`voicevox-editor`）はそのまま使います。Rust 版は同じ API（127.0.0.1:50125）を話すエンジンとして差し替えます。

## できていること
- **合成**：テキスト前処理（Python と 12,202 文×74 項目で全件一致）、続き生成（prefix）、先読み、長さの測り直し、ストリーミング、
  キャプション、声のデザイン、参照音声（codec エンコーダ）、透かし、省VRAM モード。
- **エンジンの API**：`/speakers`・`/audio_query`・`/synthesis`・`/irodori/synthesis_stream`・ユーザー辞書・設定・tokenize・声づくりの一覧など、
  エディタが使うものは Python と同じ答え（話者 ID も同じ作り方）。ブラウザ版エディタで 1 行生成・連続再生まで確認。
- **エンジンの種類と機能**：`GET /irodori/backend` が `{"backend":"rust","version":…,"features":{"speaker_train":false,"timeline":true,"model_storage":true,"model_switch":true}}` を返す。
  エディタはこれで画面の出し分けをする（Python 版は `backend:"python"`、全部 true）。
- **モデルの切り替え・保存場所の管理**：`POST /irodori/settings` の `model` で plan のあるモデルへ切り替え（plan を読み直す）、
  `GET /irodori/storage`・`POST /irodori/storage/delete`（モデル・TensorRT plan の一覧と削除）、`POST /irodori/open-models`・`open-speakers`、
  `POST /irodori/shutdown`（VRAM を返してプロセスを終える）、`GET /openapi.json`。
- **声づくりの保存**：`POST /irodori/voices/save`・`update`・`delete`（エンジンが作った音声から声を保存。latent は plan 側に safetensors で持つ）。
- **使えない機能**：話者の学習（`/irodori/speaker-train*`・`/irodori/pick-folder`）は 501 と理由を返す。
- **口パク・文字ごとの表示の時刻**（`/irodori/timeline`）：Python 版と同じ Haas-ja-v1.5（ONNX int8）を CPU で動かす（`src/asr_timeline.rs`）。モデルは Python 版と同じ `models\asr`（無ければ初回に取得）、onnxruntime は TensorRT 版では Python 版の venv のものを読む。リサンプル・特徴量・TDT 探索・文字の置き方まで Python 版に合わせてあり、同じ音声なら同じ時刻になる（`kataribe-rs asr-timeline <list.tsv>` で確かめられる）。スレッド数（`asr_threads`）と、使わないときに手放すまでの分（`asr_idle_minutes`）も Python 版と同じ設定で効く。
- **v5 の計算の型**：DiT の plan は Python 版と共有で、BF16 で計算していた所を FP16 にしたもの（`v5_adaln_fp16.plan` など）を使う。
  FP16 の plan には x・adaLN の行・文脈の K/V を FP16 で渡し、ガイダンスとステップの足し算は FP32 で行う（Python 版と同じ順番・同じ丸め）。
  plan の入力の型を見て決めるので、BF16 の plan を置いたままのモデルも前と同じ計算で動く。
- **v5 の分け方辞書**：Python 版と同じく、専用のリポジトリ [irodori-v5-split-dict](https://github.com/Rose3a/irodori-v5-split-dict) から取る（`src/server/v5_split_dict.rs`）。
  エンジンの起動、モデル・デコーダ・省VRAM の変更、語彙分割をオンにしたときに、公開中の辞書が手元と違うかを裏で確かめ、違えば受け取ってそこから使う（変わっていなければ中身は送られてこない）。
  置き場所は Python 版と共通の `<kataribe>/.cache/irodori-v5-split-dict/`。セリフが待つのは確かめ始めてから最大 5 秒で、取れないときは手元の辞書のまま、手元にも無ければ分けずに合成する。
  語彙分割が「使わない」のあいだと `HF_HUB_OFFLINE=1` のときは通信しない。本体の `irodori-tts/wrapper/data/v5_token_splits.tsv` は読まない。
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
- **未移植の機能**：v4.1 Small 系統以外のモデル（Large・500M v3・MeanFlow の v4.1 Small MF）。
  モデルの取得（Hugging Face からのダウンロード）はしない（plan だけで動く。重みは plan を作る開発側にだけ要る）。
- **CPU / DirectML の速さ**：DirectML は 1 行 1.6〜3.6 秒、CPU は 4〜30 秒（TensorRT の 10〜100 倍）。DirectML は待機中も VRAM 3.2 GB を持ったまま。
  Radeon の実機では未確認。
- **Python とのずれ**：参照音声を使うと長さが 1〜2% 短い（codec エンコーダが FP32、Python は bf16）。
- **決めていないこと**：音声から作った話者の透かし（今は Rust だけ入れる。Python の版はその印を読まない）。
- **配布の形**：ONNX を作る部分（`tools/export_*.py`）は開発側で torch が要る。利用者の PC では `build-plans` で ONNX から plan を作る。
  TensorRT の DLL は `kataribe-rs fetch-trt <フォルダ>` で NVIDIA のパッケージ置き場から必要な分だけ取得（約 550 MB の通信、展開後 約 830 MB）。
  DLL の探し順：`KATARIBE_NVINFER` → Python 版の venv の `tensorrt_libs`（共有）→ `<kataribe>\.localust-engine	rt` → exe の隣の `trt`。`kataribe-rs version` は `{"version":…,"trt":…}` を出す。
- **Python 版の部品なしで動かすとき**：音声デコーダは `<plans>\codec_decoder.plan`（無ければ同じ場所の `codec_decoder.onnx` から初回起動時に作る。`kataribe-rs build-plans <plans> <plans> codec_decoder` で先に作ってもよい。Python 版の `.cache	rt-codec` は最後の代わり）。トークナイザーは `<plans>	okenizer` → `<plans>\models\<id>	okenizer` → `<box>\.localust-engine	okenizer` → exe 隣の `tokenizer` → HF キャッシュの順（`tokenizer.json` が直下か `tokenizer\` の下にあればよい）。MeCab は `<box>\.localenv` の fugashi・unidic-lite、辞書データは `<box>\irodori-tts\wrapper\data` を読む。
- **版の番号（main.rs の定数、`kataribe-rs version` と `/irodori/backend` に出る）**：
  `ENGINE_COMPAT` は main のエディタ・前処理・API との互換の版。Rust が main の変更に追いついたときに手で上げる。
  `PLAN_FORMAT` は plan の入出力名と model.json の形式の版（model.json などの `plan_format`、無ければ 1）。古い plan が使えなくなる変更で上げ、合わないと「作り直しが必要」と出す。
  `ENGINE_VERSION`（0.1.3）は元にした kataribe の版、`TRT_VERSION` は同梱する TensorRT の版。
- **デバッグ表示**：`KATARIBE_DEBUG=1`（または `IRODORI_DEBUG=1`）で、Python 版の debug と同じ形の `[irodori] synth done: total=… rtf=… | phases: …` と `[voicevox] "POST /… HTTP/1.1" 200 -`（アクセスログ）、`[irodori] vram: …`（GPU 全体の使用量・このエンジンの増分・バッファ・1 行ごとのピーク。読み込み時・合成後・待機で解放したとき）を出す。切っているときの出力は変わらない。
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

## モデルと plan の置き方
```
plans/                         全モデル共通：codec_encoder.*・watermark.*・voice_latents/・（あれば）codec_decoder.plan
  models/<id>/                 モデル 1 つ分。model.json があるフォルダを自動で見つける
    model.json                 id・label・sources（エディタの model 設定の文字列）・precision・blockwise・prefix_seconds ほか
    text dur kv adaln dit caption speaker .plan   重みから作った plan（assets.safetensors も）
    prefix.plan                Blockwise のときだけ（前の行から続けて生成）
  text.plan など直置き          model.json の無い従来の並び。v4.1 Small Blockwise W8A8 の 1 つとして扱う（DiT・codec は Python の .cache から）
```
- エディタの `model` 設定が `sources` のどれかと一致したモデルに切り替わる（Hugging Face の repo id・サブフォルダ付き、または models/ 下の相対パス。
  大文字小文字・`\` と `/` の違いは無視）。無ければ 400 で、使えるモデルの一覧を返す。`GET /irodori/settings` の `engineModels` が一覧。
- Blockwise でないモデルは prefix.plan が無く、続き生成・先読み・末尾の無音処理（Blockwise 専用）を使わない。
- plan の作り方（開発側、torch・TensorRT のある kataribe の venv で。元のフォルダは読むだけ）：
```
../../kataribe/.local/venv/Scripts/python.exe -I -X utf8 tools/export_model.py --checkpoint <model.safetensors> --id <id> --label <表示名> --source <model 設定の文字列>
```
  encoders（text/dur/kv/adaln/caption/speaker/prefix の ONNX と plan）→ dit（adaLN 事前計算の DiT の ONNX）→ build（`kataribe-rs build-plans` で dit.plan）→ json の順。
  checkpoint のメタデータから bf16 / W8A8・Blockwise かどうかを読む。利用者の PC では ONNX から `build-plans <onnx> <plans/models/id>` で plan を作る。

- v5 のモデルは別の道具で書き出す。DiT は Python 版の plan（無ければ作る）をハードリンクで共有する：
```
../../kataribe/.local/venv/Scripts/python.exe -X utf8 tools/export_v5_model.py --model Aratako/Irodori-TTS-v5-Small
```
  FP16 の plan ができる前に書き出したモデルを移すときは、変わる部品だけでよい（`--steps onnx,assets,dit,build,json --only v5_adaln --onnx <空のフォルダ>`）。
  FP16 の plan を扱えない古い `kataribe-rs.exe` に渡すと型を取り違えるので、exe とモデルのフォルダは一緒に入れ替える。

## フォルダ
- `src/`：エンジン本体（`server/` が HTTP、`pipeline.rs` が合成、`engine.rs` が DiT と codec、`model.rs` が TensorRT / onnxruntime の切り替え）
- `crates/frontend/`：テキスト前処理（Python の wrapper と同じ結果）
- `shim/`：TensorRT の C++ API を Rust から呼ぶ薄い層、`kernels/`：torch と同じ乱数（Philox）
- `tools/`：Python との比較・plan の書き出し（`export_model.py` が 1 モデル分）・速さの測定・小規模な読みと長さの確認（`model_eval.py`）・比較用の Python エンジン（`py_engine.py`）、`eval/`：品質評価、`load/`：負荷と異常入力、`bench/`：速さの比較
- `merge_check.sh` / `server_check.sh`：取り込み後の確認（出力のビット一致、サーバーの検査）
