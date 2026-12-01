# デバッグコンソール（エンジンログの出力仕様）

設定の「デバッグコンソールを表示」をオンにすると、エンジン起動時に `IRODORI_DEBUG=1`（Rust 版には
`KATARIBE_DEBUG=1` も）を渡し、別のコンソールウィンドウ（`tools/debug_console.py`）にエンジンのログを流す。
ウィンドウを閉じてもエンジンは停止しない。エンジンが停止するとウィンドウは「停止しました」と表示して閉じる。

エンジンは標準出力へ 1 行 1 件で出力する（ブートストラップが `logs\engine-<pid>.log` にも記録する）。
**Python 版と Rust 版は同じ形式で出力する**（コンソール表示は 1 つの実装で共通化）。デバッグ中だけ出力する行は次の 2 種類。

## `[timing]` — 1 行（1 回の合成）ごとの時間と内訳

```
[timing] seq=<n> total=<秒> audio=<秒|-> rtf=<倍|-> chars=<n> steps=<n> speaker=<名前> backend=<名前> model=<名前> phase.<段階>=<秒> ...
```

- 値は空白を含めない（話者名などの空白は `_` にする）。秒は小数 3 桁まで、単位は付けない。
- `seq` は起動してからの合成の通し番号（1 から）。
- `total` は合成要求を受けてから音声ができるまで、`audio` は音声の長さ、`rtf = total / audio`。
- `phase.<段階>` は内訳（秒）。0.01 秒未満は省いてよい。段階の名前は snake_case。Python 版の名前に合わせられるものは合わせる：
  `text_encode`・`predict_duration`・`encode_prefix`・`sample_rf`・`unpatchify_latent`・`decode_latent`・
  `silentcipher_watermark`。Rust 版だけの段階は自由に足してよい（`length_check`・`watermark`・`kv`・`adaln` など）。
- 例：`[timing] seq=3 total=0.412 audio=2.720 rtf=0.15 chars=14 steps=8 speaker=つくよみちゃん backend=trt model=Irodori-TTS-v4.1-Small-Blockwise phase.predict_duration=0.012 phase.sample_rf=0.268 phase.decode_latent=0.071`

## `[vram]` — GPU メモリ

```
[vram] event=<synth|loaded|idle> used_mb=<n> total_mb=<n> [self_mb=<n>] [peak_mb=<n>] [alloc_mb=<n>]
```

- `event=synth`：合成の直後（その行の `[timing]` の次の行）。`loaded`：モデル・plan を読み終えたとき。
  `idle`：最後の合成から数秒たったとき（1 回だけ）。
- `used_mb` / `total_mb`：GPU 全体の使用量と総量（`cudaMemGetInfo`。他のアプリの分も含む）。nvidia-smi は使わない。
- `self_mb`：このエンジンが確保しているメモリ（数えられる範囲。Python 版は PyTorch の予約量、Rust 版は自分で確保した量）。
- `peak_mb`：`event=synth` のとき、その 1 行の間の最大（数えられるときだけ）。
- `alloc_mb`：Python 版の `torch.cuda.memory_allocated`（Rust 版は省いてよい）。
- 数えられない項目は書かない（キーごと省く）。GPU が無い（CPU）ときは `[vram]` 行を出さない。
- 例：`[vram] event=synth used_mb=5230 total_mb=12288 self_mb=1810 peak_mb=1544 alloc_mb=1203`

## ウィンドウ表示

`irodori-tts/wrapper/console_ui.py` の `log_line_markup` が整形する。`[timing]` は 2 行（結果と内訳）、`[vram]` は
使用量と「この行の最大」を色付き（8 割超えで黄、9 割超えで赤）で表示する。`[timing]` の直後に出る従来の
`synth done: ...` 行（Python 版）は重複するためコンソールでは省略する。ログファイルにはすべて残る。

## 設定

`.local\engine-backend.json` に `"debugConsole": true` を書く（`{"backend":"python","debugConsole":true}`）。
ブートストラップ（`irodori-engine.exe`）が読み、エンジンを再起動したときに反映される。
