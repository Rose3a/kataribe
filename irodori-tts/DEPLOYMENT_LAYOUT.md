# Irodori-TTS 配布レイアウト

配布時はフロントエンドとバックエンドを同じルートに置く。

```text
Irodori-TTS/
  frontend/                 # kataribe の Electron アプリ
    kataribe.exe
    irodori-engine-path.txt
  backend/                  # このプロジェクトの実行環境
    .venv/
    wrapper/
    models/
    embeddings/
    bf16-fallback/
    runtime/
    outputs/
```

`frontend/irodori-engine-path.txt` には `..\backend` を指定する。バックエンドを別の場所に置く場合は絶対パスも指定できる。フロントエンドはモデル・話者ファイルを保持せず、バックエンドのフォルダを読む。

話者埋め込みは `backend/embeddings/<speaker>.speaker.safetensors` に置く。サムネイルは同じ場所に `<speaker>.png`、`<speaker>.jpg`、`<speaker>.webp` のいずれかを置く。VOICEVOX APIの `/speakers` と `/speaker_info` が同じ画像を返すため、Torch・TensorRT・Electron UIで共通になる。

Torchで追加した話者をTensorRT用に変換する作業は不要。TorchとTensorRTは同じsafetensors埋め込みを読む。TensorRTは話者をGPU用の一時キャッシュへコピーしてplanを再ロードせずに切り替える。新しいファイルを置いた後はUIの「一覧を更新」を押す。

TensorRTのplan自体はGPU・TensorRTバージョン依存なので、話者追加では再構築不要だが、モデル本体を交換した場合はplanを作り直す。

## 口パク用のASRモデル（初回利用時に自動取得）

`/irodori/timeline` はセリフ文字ごとの発話時刻を作るために、オフラインASR（Haas-ja-v1.5 の ONNX int8 版、Apache-2.0）を
onnxruntime の CPU で使う。モデルは配布物に含まれず、**初回利用時にエンジンが自動で取得**して次へ置く（使うファイルだけ、約682MB）。

```text
models/asr/Haas-ja-v1.5-int8/config.json
models/asr/Haas-ja-v1.5-int8/encoder.onnx
models/asr/Haas-ja-v1.5-int8/encoder_weights.bin
models/asr/Haas-ja-v1.5-int8/decoder.bin
models/asr/Haas-ja-v1.5-int8/（メルの窓・フィルタバンク、tokenizer.json、vocab.json）
```

- 取得元は `irodori-tts/wrapper/asr_timeline.py` の `ASR_REPO` / `ASR_REVISION`（リビジョン固定）。`IRODORI_ASR_REPO` / `IRODORI_ASR_REVISION` で上書きできる。
- 初回の要求は取得を待って 45 秒で切り上げる（`IRODORI_ASR_WAIT_SECONDS`）。待ち切れても取得は続くので、もう一度読み込むと揃っている。
- 進捗はエンジンの進捗表示とログに出る。手動で置いてもよい（フォルダを変える場合は `IRODORI_ASR_DIR`）。
- 取得を止めたい場合は `IRODORI_ASR_AUTO_DOWNLOAD=0`。
- Haas はトークンを声より約 0.55 秒遅れて出すので、時刻を一律に前へずらす（既定 0.56 秒、`IRODORI_ASR_TIME_SHIFT`）。
- 音声が声の直後で終わると Haas が最後の数文字をまとめて出し、文末が早まるので、後ろに無音を足して読む（既定 1 秒、`IRODORI_ASR_TAIL_PAD`）。
- CPU のスレッド数は設定 `asr_threads`（0 は自動＝論理 CPU の 1/4・最低 2）。変えると読み込み済みのモデルを手放し、次に使うときに新しいスレッド数で読み直す。モデル（RAM 約 1GB）は設定 `asr_idle_minutes`（既定 10 分、0 で手放さない）のあいだ使わなければ手放す。どちらも合成のエンジンは読み込み直さない。
- 聞き取れなかった文字（驚き・息・泣きなど）は、音量で見た声のある所へ並べる。聞き取れた文字が半分未満の行は ASR を使わず、
  「……」などで区切ったまとまりごとに声のかたまりへ置く。
- 推論コードは `irodori-tts/wrapper/vendor/haas_onnx`（Haas-ASR の ondevice/common を変更せずに同梱、numpy だけ）。
  依存は `onnxruntime` だけで、セットアップが ONNX 一式として入れる。入っていない環境では
  `uv pip install --python .local\venv\Scripts\python.exe --no-deps -r tools\requirements-asr.txt` を実行する。
- 以前の版が取得した Parakeet（`models/asr/model.int8.onnx`・`tokens.txt`）は使わなくなった。消してよい。
- 特徴量（メル）は FFT・行列積・log を float64 で計算して float32 に丸める（`log_mel`）。Rust 版エンジン
  （rust-engine-prototype の `rust_engine/src/asr_timeline.rs`）も同じフォルダのモデルを同じ計算で使い、
  同じ音声なら Python 版と同じ時刻を返す（float32 のままだと実装ごとの丸めの差が encoder の int8 化で広がる）。
- モデルが無い場合、この機能は「利用不可」を返すだけで、音声生成そのものは動く。
