# Rust 化の試作と検証（2026-11-27）

kataribe の TRT 経路（Blockwise w8a8・16 ステップ・CFG 3/3/3・cfg_min_t 0.625・sway −1・話者 tsukuyomi・
長さの測り直しオフ）を、PyTorch なしの Rust＋TensorRT で動かし、今の Python の経路と比べた。RTX 3060。

## 作ったもの

- `src/` … Rust 本体（`kataribe-rs.exe` 0.7MB）。TensorRT 11.3 は `shim/trt_shim.cpp`（C ABI の薄い層）経由で
  venv の `nvinfer_11.dll` を実行時に読み込む。CUDA は cudarc（ドライバ API）。CUDA Toolkit は不要。
  - `replay` … 第1段。Python の書き出し（文脈 K/V・adaLN 表・初期ノイズ）から DiT 16回＋codec＋末尾処理を再現
  - `synth` … 第2段。トークン ID と話者埋め込みから音声まで全部 Rust（テキスト・時間予測・K/V・adaLN も plan）
- `tools/capture.py` … 今の Python 経路を走らせて、plan の入出力・途中の値・音声を書き出す
- `tools/export_encoders.py` … PyTorch に残っていた4部品を plan にする（一度だけの作成。torch が要るのはここだけ）
- `tools/bench_py.py` / `tools/measure.py` … 速さと、外から見たメモリ（プロセスツリーの RAM、GPU カウンタの専用 VRAM）
- `tools/cer.py` … Haas（TRT）＋jacer で読みを比べる（haas_asr の .venv で動かす）
- Rust は `.toolchain` に閉じ込めてある（`source env.sh` で使う。消すときはフォルダごと）

## 結果

### 正しさ
- 第1段：16回の DiT 出力・最終 latent・波形がすべて Python とビット単位で一致（3文）。
  合わせるのに要ったのは、torch が `v * (t_next - t)` の刻み幅を先に bf16 に丸める点だけ。
- 第2段：テキストエンコーダの plan は PyTorch と相対 0.7〜0.9% 違う（bf16 の計算順の差）。K/V・時間予測・adaLN 表は
  ほぼ一致。長さは 100文中 14文で 1フレームずれた。t スケジュールは CPU と GPU の cos の 1ulp 差があるが、bf16 に
  丸めた後は同じ。
- 読み（JSUT 100文、カナ CER）：Python 2.24%（誤りのある文 21）、Rust 1.93%（18）、Rust＋独自乱数 1.87%（21）。
  100文なので差はぶれの範囲。悪くはなっていない。

### 速さ・メモリ・起動（同じ3文、同じ測り方）

| | Python（今） | Rust | 差 |
|---|---|---|---|
| 起動（プロセス開始→準備完了） | 16.4 秒 | 1.8 秒 | −14.6 秒 |
| 起動直後の1行目 | 664 ms | 170 ms | |
| 1行：短文（音声 0.96 秒） | 126.6 ms | 80.6 ms | −46 ms（−36%） |
| 1行：中文（3.84 秒） | 184.2 ms | 138.7 ms | −46 ms（−25%） |
| 1行：長文（13.5 秒） | 380.4 ms | 332.6 ms | −48 ms（−13%） |
| RAM（専用ワーキングセット）読み込み後／合成中 | 2,425 / 2,884 MB | 296 / 360 MB | −2.5 GB |
| RAM（コミット）ピーク | 8,265 MB | 2,450 MB | |
| 専用 VRAM 読み込み後／合成中／待機 | 2,111 / 3,451 / 2,547 MB | 1,435 / 1,979 / 1,499 MB | −1.0〜1.5 GB |
| 実行に要るライブラリ | torch 4.4GB＋TensorRT 一式 2.3GB ほか | exe 0.7MB＋nvinfer_11.dll 400MB | |

1行あたりの内訳（短文、ms）：

| | Python | Rust |
|---|---|---|
| テキストエンコーダ＋時間予測 | 12.4 | 8.1 |
| 文脈 K/V | 14.7 | 1.7 |
| adaLN 表 | 2.2 | 0（steps と sway ごとに使い回し） |
| DiT 16回のループ | 76.9 | 55.2（うち plan 53.8） |
| 末尾の無音の確認＋デコード | 16.6 | 15.5 |

### どこが効いたか（言語の速さではない）
- 1行 −46ms の中身は、K/V を plan にした分（−13ms）、サンプリングの中での2回目の encode_conditions と torch の
  細かい演算・同期をやめた分（約 −22ms）、テキスト・時間予測の plan 化（−4ms）、adaLN 表の使い回し（−2ms）。
  どれも「全部を plan にして二度手間を省いた」効果で、Python のままでも一部は取れる。
- DiT と codec の plan の時間は Rust でも同じ（plan は行列積の上限近く）。長文ほど差の割合は小さい。
- 起動・RAM・VRAM・配布サイズの差は「torch を読み込まない」ことによる。ここは Rust（または torch なしの実行環境）
  でないと取れない。

## 足したもの（配布して使える形にするため、2026-11-27 追加）

| 機能 | 中身 | Python との確認 |
|---|---|---|
| torch と同じ乱数 | Philox4x32-10＋curand の Box-Muller を CUDA カーネルで（PTX を exe に埋め込み、NVRTC は開発時だけ） | f32・bf16 ともビット一致（4シード×5長さ） |
| 続き生成（prefix） | 前の行の latent → prefix plan → K/V をキャプションの後ろにつなぐ。前の行を Rust が作っていないときは codec エンコーダで作り直す | 6行の連続生成で判断・フレーム数が一致 |
| 長さの測り直し（2パス） | plan の pointer 出力から DP で読み終わりを判定（numpy と同じ f32 計算） | 6行で縮める・作り直すの判断と長さが一致 |
| 先読み | 次の行のテキストを `　` でつないで符号化し、行の端で切る | 切る位置のフレームが一致 |
| ストリーミング | codec の窓デコード（12/24/48 フレーム、余白10） | 一括デコードとビット一致 |
| 省VRAM | 待機5秒で作業メモリ解放、30秒で plan も解放（省VRAM 時） | — |
| キャプション（声の説明文） | caption plan＋CFG バッチ4 | 末尾の切り方まで含めフレーム一致 |
| 声のデザイン（ボイス latent） | plans/voice_latents の latent を話者に使う | フレーム一致 |
| 参照音声 | 読み込み（wav/flac/mp3/ogg/m4a）→48kHz→−16 LUFS→codec エンコーダ（FP32 plan） | 前処理一致、エンコードは Python の bf16 より正確 |
| 透かし | SilentCipher 44.1k（plan＋Rust の STFT/リサンプル） | Python の検出器で同じ信頼度で検出。約2秒以下は両方とも検出不可 |
| plan を作る | `build-plans ONNX_DIR OUT_DIR`：配る ONNX から利用者の PC で plan を作る（torch 不要）。DiT 45秒・codec 99秒 | Rust で作った DiT plan は Python 製と同じ latent（6行の差が小数4桁まで同じ）、判断・長さも一致 |
| テキスト前処理 | 貼り付け文の整理・読み辞書・英語の読み・演技タグ・語彙分割（MeCab 文節）・トークン化・ユーザー辞書（crates/frontend） | 12,202文×74項目で全件一致。tokens() 0.10ms/行（Python 0.66ms） |
| エンジン API | `kataribe-rs serve`：VOICEVOX 互換＋/irodori/*（話者一覧・合成・ストリーミング・設定・ユーザー辞書・tokenize・声づくりの一覧） | 下の「エンジンとしての確認」 |

### エンジンとしての確認（editor_engine と同じ問い合わせ、2026-11-27）
- `tools/compare_api.py` で Python の editor_engine と Rust に同じ問い合わせをして比べた。/speakers（89話者・スタイル ID・UUID・
  並び順）、/speaker_info、/audio_query、/irodori/tokenize、/user_dict、/version、/supported_devices、/engine_manifest は一致。
  違うのはつくよみちゃんのアイコンの PNG の大きさだけ（縮小・圧縮の実装差、見た目は同じ）。
- 設定は初回だけ Python の `irodori-tts/editor-settings.json` を引き継ぐ（seed 1001 など）。以後は `rust-settings.json`。
- 合成（同じ seed、2話者×4文）：8件とも長さが一致。波形の差は 0.2〜0.65（テキストエンコーダ plan の bf16 の丸めの差で、
  前に測った CER は同等）。

| | Python editor_engine | Rust |
|---|---|---|
| 起動直後の1回目（読み込み込み） | 39.9 秒 | 2.5 秒 |
| 2回目以降の1行（2.6〜5.5秒の音声） | 192〜398 ms | 112〜207 ms |

- ストリーミング（/irodori/synthesis_stream）：つないだ PCM が /synthesis とサンプル単位で一致。
- 続き生成：自分が作った前の行は保存した latent をそのまま使う。知らない音声は codec エンコーダで作り直して透かしを入れる。
  先読みありのときは Python と同じく長さの測り直しを飛ばす。
- ブラウザ版エディタ（bat/serve_browser.bat）を Rust につないで、話者一覧・利用条件・1行生成・連続再生が動いた。
  連続再生では2行目が1行目の 99 フレームを頭に付けて作られた（作り直しなし）。

## まだ無いもの
- ASR のタイムライン（口パク）、話者の学習（torch が要る。Python に残す）。モデルの切り替え・保存場所の管理・声づくりの保存は 2026-11-29 に追加（下の節）。
- v4.1 Small 系統以外のモデル（Large・500M v3・MeanFlow の v4.1 Small MF）。
- 話者マージ（/irodori/mix/*）と音声から話者を作る API は 2026-11-28 に追加（下の「取り込み」）。エディタの画面はまだ。
- CPU / DirectML は動くが遅い（DirectML 1 行 1.6〜3.6 秒、CPU 4〜30 秒）。Radeon の実機は未確認。
- ONNX を作るのは開発側で一度だけ torch が要る（`tools/export_*.py`）。利用者は ONNX から plan を作るだけ。

## 動かし方
```
source env.sh                                   # Rust（試作フォルダ内）
cargo build --release
../../.local/venv/Scripts/python.exe -I -X utf8 tools/capture.py capture          # Python の書き出し（3文）
../../.local/venv/Scripts/python.exe -I -X utf8 tools/export_encoders.py plans    # 4部品の plan
./target/release/kataribe-rs.exe replay capture 6                                 # 第1段（一致の確認）
./target/release/kataribe-rs.exe synth capture plans 6 [--own-noise]              # 第2段
../../.local/venv/Scripts/python.exe -I tools/measure.py results/x.json -- <コマンド>  # メモリ込みで測る

# 配布の形（torch なし）
../../.local/venv/Scripts/python.exe -I -X utf8 tools/export_main_onnx.py onnx_main   # 開発側：DiT と codec の ONNX
./target/release/kataribe-rs.exe build-plans onnx_main rust_plans dit,codec_decoder  # 利用者の PC：ONNX → plan
KATARIBE_DIT_PLAN=rust_plans/dit.plan KATARIBE_CODEC_PLAN=rust_plans/codec_decoder.plan \
  ./target/release/kataribe-rs.exe synth cap_full rust_plans 1                       # その plan で確認

# エンジンとして（エディタの 127.0.0.1:50125。Python のエンジンは止めておく）
cargo build --release --features server
./target/release/kataribe-rs.exe serve plans 50125
../../.local/venv/Scripts/python.exe -I -X utf8 tools/compare_api.py http://127.0.0.1:50125 results/api_rs --synth 2
../../.local/venv/Scripts/python.exe -I -X utf8 tools/compare_api.py --diff results/api_py results/api_rs
../../.local/venv/Scripts/python.exe -I -X utf8 tools/stream_test.py http://127.0.0.1:50125 results/stream_rs
```

## 速度の詳しい比較（2026-11-27、tools/speed_bench.py）
エディタと同じ HTTP の口で、Python の editor_engine と Rust に同じ問い合わせを送って比べた（各条件 3 周、2〜3 周目の中央値）。
段階ごとの時間は各エンジンのログから取る（Rust は `stages:` 行を追加）。結果のページ: https://claude.ai/artifact/PkjiFChe1QkoTqwKDZXRjF

| 条件 | Python | Rust | 差 |
|---|---|---|---|
| 起動→最初の音声 | 54.5 秒 | 5.6 秒 | −90% |
| 短文（1.3 秒） | 197 ms | 113 ms | −43% |
| 中文（5.1 秒） | 280 ms | 206 ms | −27% |
| 長文（13.3 秒） | 483 ms | 419 ms | −13% |
| 話者なし（中文） | 372 ms | 171 ms | −54% |
| 続き生成 | 299 ms | 201 ms | −33% |
| キャプション | 418 ms | 373 ms | −11% |
| 参照音声 | 603 ms | 469 ms | −22% |
| ストリーミング長文：最初の音／全体 | 492 / 494 ms | 328 / 500 ms | |

- 差の大半はサンプリング（K/V・二度手間・同期）。デコード・末尾処理は同じ。Rust が遅いのは透かし（129 対 69 ms）とストリーミングの窓デコード（長文 155 対 104 ms）。
- Python は話者なしの条件づけに 131 ms かかる（Rust 9 ms）。
- 計測で見つけて直した違い：Rust が「先読み」「続けて生成」の設定を見ていなかった（Python は設定オフなら次の行・前の行の音声を捨てる）、sway は常に設定値。
- 参照音声ありで、Rust だけ長さの測り直しが作り直しになった（152→132 フレーム、Python は 153 のまま）。理由は未調査。

## サブエージェント 5 つの結果と取り込み（2026-11-28）
各報告：`eval/REPORT.md`（品質）、`load/REPORT.md`（負荷）、`../rust_engine_ort/REPORT.md`（CPU/DirectML）、
`../rust_engine_opt/REPORT.md`（最適化）、`../rust_engine_spk/REPORT.md`（話者埋め込み）。

- **品質**：JSUT 500 文 × 5 条件で Kana-CER Python 1.75% / Rust 1.80%（差 +0.06pt、ASR の取りこぼし 4 文を除くと +0.03pt で差なし）。
  続き生成 0.59% / 0.57%、先読み 1.00% / 1.08%（取りこぼし 1 行除く）。1 行の中央値 235→184 ms（話者あり）、296→152 ms（話者なし）。
- **負荷**：1〜16 並列・2,000 件でエラー 0・ハッシュ不一致 0、処理能力は Python の 1.7〜2 倍、RAM 0.95 GB（Python 3.05 GB）。
- **CPU / DirectML**：onnxruntime（DLL 39.7 MB）で両方とも最後まで合成、CER は TensorRT と同水準。
- **最適化**（出力はビット一致のまま）：DiT の CUDA Graph、デコードの組み立て式化、透かしの CPU 処理、ストリーミング窓の倍々化、
  plan の並列読み込み。短文 81→58 ms、中文 137→117 ms、長文 334→318 ms、透かし 95→35 ms。
- **話者埋め込み**：音声から話者ファイルを作る（学習の 0 ステップ目と一致）、マージ 2 種類（Python とビット一致）、API 6 本。

### 取り込んだもの（`src/`、取り込み前は `backup_before_merge_20261128/`）
1. 3 つの差分（ORT → 最適化 → 話者）を git の 3-way マージで合成。ぶつかった engine.rs / pipeline.rs / main.rs は手で解決：
   CUDA Graph は TensorRT のときだけ、ONNX Runtime は Model::run の汎用経路。plan の並列読み込みも TensorRT のときだけ。
   CPU 用の近似デコード（post_process_one_decode）は、正確な組み立て式デコード（post_process_segments）に置き換え。
2. 負荷検証の不具合の修正：
   - B1 サンプルレート 0 の WAV：読み込み前に WAV の fmt を見て 400（chunk を順にたどる）。エンジン内の panic は捕まえて
     パイプラインを捨てる、Mutex の poison も解除。→ 400 が返り、サーバーは動き続ける。
   - B2 待機時の VRAM：release() の最後で同期して、プールのメモリをドライバに返す。
   - B3 data 長が嘘の WAV：`filter_map` → `map_while`（3 か所＋続き用音声）。175 秒止まっていたのが 180 ms。
   - B4/B5：要求ごとにスレッド（合成は Mutex で 1 本のまま）。本文を送り切らない POST が 8 本あっても /version は 18 ms。
   - B6 adaLN 表：4 件で打ち切り、待機時は最後に使ったものだけ残す。40 種類の steps でコミット 6.6→4.8 GB。
   - B8 リサンプラー：0 Hz・384 kHz 超・カーネルが 2,000 万要素を超えるレート（44,105 Hz など）は 400。
   - B9 設定：default_steps は 1〜64（ORT は 80）の整数、seed は 0〜2^31−1 でないと 400。
3. 問い合わせの検査を Python と同じに：irodori_* の型・範囲・選択肢、未知のフィールド（camelCase なら候補つき）、
   speedScale 0.25〜4、irodori_seconds 0.1〜60、steps 1〜80 の整数。違反は 422（Python と同じ detail の形）。
   TensorRT の adaLN plan は 64 ステップまでなので、65〜80 は 400 でその旨を返す。

### 取り込み後の確認（target_merged、`merge_check.log` / `server_check.log`）
- TensorRT：capture・cap_full・cap_caption・cap_ref・cap_voice・capture_chain・cap_look の全 7 組で、最適化版の exe と生の出力がビット一致。
  replay は Python と 16/16 一致。
- CPU / DirectML：capture 3 文が最後まで合成（DirectML 1.5/2.6/3.8 秒、CPU 4.1/9.3/29.0 秒）、フレーム数は Python と一致。
- サーバー（50133）：検査 23/23、壊れた入力 99 件で落ちない（失敗扱いの 3 件は、steps 1000 が 422 になった意図どおりの変化と、
  スクリプト側の 2 件）。API の答えは前回と同じ違い（tokenize の source、サムネイル、manifest のモデル名）だけで、合成の長さは全部一致。
  ストリーミングは /synthesis とビット一致、最初の音 135 ms。待機 5 秒後に VRAM が 1.25 GB 下がる（前は次の要求まで下がらなかった）。

### 残り
- 透かしの方針：音声から作った話者は Rust では透かしが入る（ストリーミングにならない）が、Python はその印を読まない。
- DirectML の速さ（形を固定したセッション、IoBinding など）と待機中の 3.2 GB。
- 参照音声の長さが Python と 1〜2% ずれる（codec エンコーダが FP32、Python は bf16）。
- 話者マージ・音声から話者を作る画面（エディタ側）。

```
# 取り込み後のビルドと確認
source env.sh && cargo build --release --features server
../../.local/venv/Scripts/python.exe -I tools/gpu_lock.py run --who merge --minutes 40 -- bash merge_check.sh
../../.local/venv/Scripts/python.exe -I tools/gpu_lock.py run --who merge --minutes 60 -- bash server_check.sh
./target/release/kataribe-rs.exe synth capture ../rust_engine_ort/onnx_dml 1 --backend dml   # DirectML
```


## モデルの切り替えとエディタとの約束の API（2026-11-29）
エディタが Python 版と Rust 版を見分けて画面を出し分けられるようにし、v4.1 Small 系統のモデルをエディタの設定から切り替えられるようにした。

### 足した API（Python の editor_engine と同じ形・同じメッセージ）
| API | 中身 |
|---|---|
| `GET /irodori/backend` | `{"backend":"rust","version":"0.1.3","features":{"speaker_train":false,"timeline":false,"model_storage":true,"model_switch":true}}`（Python 版は `backend:"python"`・全部 true） |
| `POST /irodori/settings` の `model` | plan のあるモデルへ切り替え（plan を読み直す。設定は検査してから保存。無いモデルは 400 で使えるモデルの一覧）。応答の `models` は plan のある models/ 下の .safetensors、`engineModels` に全モデル、`modelInfo`・`tokenSplit` は選択中のモデルの値 |
| `GET /irodori/storage`・`POST /irodori/storage/delete` | モデル（HF キャッシュ・models/）・ASR・TensorRT plan（Rust のモデルごとの plan、Python 版が作った .cache/trt）の一覧と削除。id・状態（in_use / unused / stale / required）・文言は model_storage.py と同じ。使用中・必須は消せない（400）、生成中は 409、一覧に無い id は 400。削除後はモデルの一覧を取り直す |
| `POST /irodori/open-models`・`open-speakers` | フォルダを Explorer で開き `{"opened": パス}`（`KATARIBE_NO_OPEN=1` で開かずに答えだけ返す、試験用） |
| `POST /irodori/shutdown` | `{"shutdown": true}` を返し、plan を解放して（VRAM を返して）プロセスを終了。ループバック以外は 403 |
| `POST /irodori/voices/save`・`update`・`delete` | 声づくり。エンジンが作った音声（または同じ条件・固定シードで作り直した音声）から保存、名前・アイコン・声の差し替え、削除。latent は plans/voice_latents に safetensors で持つ（Python 版は wav から作り直すので互換） |
| `GET /openapi.json` | Python 版の `_openapi_document()` をそのまま書き出したもの |
| 話者の学習（`/irodori/speaker-train*`・`/irodori/pick-folder`）、`/irodori/timeline` | 501 `{"detail": "…この Rust 版エンジンではまだ使えません…"}` |

### 対応モデルと plan の置き方（README の「モデルと plan の置き方」）
- `plans/models/<id>/model.json` のあるフォルダを自動で見つける。`sources` がエディタの `model` 設定の文字列。model.json の無い従来の並び（plans 直置き）は Blockwise W8A8 として扱う。
- Blockwise でないモデルは prefix.plan が無く、続き生成・先読み・末尾の無音処理を使わない（コードは prefix の有無・model.json の blockwise で分岐）。
- plan は `tools/export_model.py` で 1 モデルずつ作る。checkpoint のメタデータから bf16 / W8A8・Blockwise を読み、encoders → dit（ONNX）→ build（`build-plans`）→ model.json。

| id | model 設定 | 重み | plan を作った / 確認 |
|---|---|---|---|
| blockwise-w8a8（直置き） | rose3/Irodori-TTS-v4.1-Small-Blockwise/w8a8 | W8A8 | 以前から。API の答え・WAV が変更前とビット一致 |
| blockwise-v2-bf16 | rose3/Irodori-TTS-v4.1-Small-Blockwise/bf16 | bf16 | 作った（所要：encoders 約 5 分、DiT ONNX 約 3 分、dit plan 45 秒） |
| small | model.safetensors、Aratako/Irodori-TTS-v4.1-Small | FP32→bf16 | 作った（Blockwise でない。plan は prefix 無し） |

作れなかった・作っていないもの：v4.1 Small MF（MeanFlow：サンプラーが別物）、Yomi Tech・Anime（この PC に重みが無く未確認。同じ構造なので export_model.py で作れるはず）、
Large・500M v3（別の構造）、Blockwise v1（HF の名前は v2 で上書きされ、`model` の文字列で区別できない）。
Blockwise の F32 版（models/Irodori-TTS-v4.1-Small-Blockwise-v2/）は bf16 版と同じ重みのはずだが、plan を共有する宣言はしていない（sources に入れていない）。

### 読みと長さ（tools/model_eval.py、小規模）
JSUT 60 文（80 文おきに同じ文）× 話者なし・つくよみちゃん（seed 1001・16 ステップ）＋続き 20 文×2。Haas-ASR（TRT）＋jacer の Kana-CER。
Python は同じ model 設定で editor_engine（TensorRT、plan は作業フォルダの .cache に作る）。

| モデル | 条件 | CER Python | CER Rust | 同じ長さ（±1 フレーム） | 2% 以内 | 最大の違い |
|---|---|---|---|---|---|---|
| Blockwise bf16 | 話者なし | 1.148% | 1.148% | 53/60 | 60/60 | 1.3% |
| | つくよみ | 1.048% | 0.999% | 52/60 | 59/60 | 10.2% |
| | 続き・話者なし | 0.686% | 0.686% | 17/20 | 19/20 | 11.5% |
| | 続き・つくよみ | 1.544% | 1.029% | 18/20 | 19/20 | 22.2% |
| 通常の v4.1 Small | 話者なし | 0.949% | 0.999% | 56/60 | 60/60 | 0.9% |
| | つくよみ | 1.348% | 1.348% | 51/60 | 60/60 | 1.1% |
| | 続き・話者なし | 0.343% | 0.343% | 19/20 | 20/20 | 0.9% |
| | 続き・つくよみ | 0.858% | 0.686% | 19/20 | 20/20 | 0.6% |
| （参考）Blockwise W8A8、Rust のみ | 全条件 | | 0.967%（全体） | | | |

- 全体の Kana-CER（5,172 文字）は Blockwise bf16 が Python 1.102% / Rust 1.025%、通常の Small は 1.025% / 1.025%。60 文ずつなので差はぶれの範囲。
  Blockwise の続き（2 行目以降）は両エンジンとも前の行の音声を使い、通常の Small は続き用の音声を無視して 1 行ずつ作る。
- 通常の Small は 98〜100% の行が 2% 以内の長さ。Blockwise で 2% を超えて違ったのは 3 行だけ（3.84→4.28 秒、3.92→3.52 秒、4.32→3.36 秒）。
  どれも長さの測り直し（作り直し・縮める）の判断が Python と分かれたもので、その 3 行の読みは同じか、Python 側に末尾の余り（「じゃあ」）が付いたほうだった。
  以前の W8A8 の評価にも同じ種類の違いがあった。
- 速さは Python の側にプラン変換・他の GPU 処理が混ざったので比べない。

### 変更前との確認
- W8A8（直置きの plans）の `tools/compare_api.py` の答え（tokenize の source 以外）と、4 文×2 話者の WAV 8 本が、この変更の前のビルドとバイト単位で一致。
- `load/validation_merged.py` 23/23、`load/robust.py` 99 件でサーバーは落ちない・止まらない。失敗扱いの 3 件は以前と同じ（steps 1000 が意図どおり 422、スクリプト側の 2 件）。
- storage の削除は、models/・HF キャッシュ・.cache/trt・plans/models を模した作業フォルダ（`IRODORI_MODEL_DIR`・`IRODORI_HF_HOME`・`KATARIBE_CACHE_DIR` で向ける）で試した。
  使用中・必須が消えない、一覧に無い id・空の指定が 400、消した後にモデルの一覧が更新されることを確認。
- 声づくり：保存（アイコン付き）→ 一覧・音声・アイコン → 話者一覧に出る → その声で合成 → 名前変更 → 声の差し替え → 削除、同名・不正な名前・不正なアイコン・
  固定シード無しで未生成の文は 400。作業用の話者保存先（`KATARIBE_SPEAKER_SAVE_DIR`）で試し、ユーザーの声には触れていない。

### 環境変数（追加）
`KATARIBE_NO_OPEN=1`（フォルダを開かない）、`IRODORI_MODEL_DIR`・`IRODORI_HF_HOME`・`KATARIBE_CACHE_DIR`（モデル・HF キャッシュ・.cache の場所。
未指定なら KATARIBE_HOME の models・.cache/huggingface・.cache）、`KATARIBE_CKPT`（tools/ が plan を作る checkpoint）。
