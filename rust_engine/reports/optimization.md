# Rust エンジン最適化の報告（rust_engine_opt、2026-11-28）

**パッチ:** `patch\rust_opt.patch`
- 今の `work/rust_engine/src` に対する差分 1 本（元のフォルダは作業中に変わっていない）。
- `git apply` で当たり、当てた結果がコピーの `src` と一致することを確認した。
- GNU patch は CRLF のファイル（engine/pipeline/replay/synth_cmd/trt.rs）で失敗するので、`git apply` を使う。
- 変更は重なりが多いため、最適化ごとの .diff には分けていない。

**出力の同一性:** 下の変更はすべて、変更前の Rust と音声・latent・残す latent・長さの判断がビット単位で同じ。出力が変わらないので、読みの評価（CER）は取り直していない。

## 1 行あたりの時間（RTX 3060、他の処理なし）
変更前と変更後を交互に 2 周走らせ、各周の中央値（6 回）の平均。

| 行 | 変更前 | 変更後 | 差 |
|---|---|---|---|
| 短文 24 フレーム（capture / cap_full） | 80.9 / 79.7 ms | 58.5 / 58.2 ms | −22 ms（−28%） |
| 中文 96 / 116 フレーム | 137.4 / 151.7 ms | 117.3 / 131.2 ms | −20 ms（−13〜15%） |
| 長文 338 / 358 フレーム | 333.8 / 359.2 ms | 317.5 / 343.7 ms | −16 ms（−4〜5%） |
| 長さの測り直しで作り直した 3 行（cap_full line3〜5） | 146〜160 ms | 105〜119 ms | −39〜41 ms（−25〜28%） |
| 参照音声＋透かし（cap_ref 2 行） | 228 / 184 ms | 168 / 122 ms | −60 ms |
| 起動（準備完了まで） | 2.02〜2.12 秒 | 1.89 秒 | −0.2 秒 |
| 起動直後の 1 行目 | 156〜183 ms | 141〜156 ms | |

- 区間の内訳: sample が短文で 55→40 ms、trim が 7.7〜13.8→0.1〜7.3 ms。text・codec の時間は変わらない。
- メモリは減っていない。
  - 専用 VRAM の最大: 2,141→2,149 MB（+8 MB、Graph の分）
  - RAM のコミット最大: 2,631→2,652 MB
  - 待機中の VRAM: 1,661→1,669 MB

## 各最適化

**1. DiT の呼び出しを CUDA Graph で再生（engine.rs の Dit）**
- 原因: 短い文では、DiT 1 回の時間が TensorRT の kernel 投入（CPU）で決まっていた。
  - T=24 b=3 で 1 回 3.57 ms のところ、Graph で再生すると 2.58 ms。
  - T=96 は 7.53→6.69 ms、b=1 は 3.1→2.5 ms。
  - 長文（T=338）は GPU 律速で差がない。
  - 同期をやめて非同期に積むだけでは速くならなかった。
- 実装:
  - 呼び出しごとに「署名」（形・全アドレス・作業領域）を作る。直前と同じ署名なら、その回を撮影して再生し、以後は再生だけにする（最大 4 つ保持）。
  - 形が変わった直後の 1 回は、TensorRT の推奨どおり普通に実行する。
  - adaLN の行は、固定バッファへコピーしてから渡す。
  - 待機時の release で Graph を捨てる。撮影に失敗したら以後は通常実行に戻る。
  - `KATARIBE_CUDA_GRAPH=0` で従来どおりに戻せる。
- 効果: 1 行の sample が −10〜−30 ms。
- 確認: replay で DiT 16 回の出力・z・音声が Python とビット一致のまま（16/16）。

**2. 末尾の無音判定と最終デコードを組み立て式に（engine.rs の SegmentDecoder / post_process_segments）**
- 根拠: TRT codec の 1 フレームは、前後 10 フレームの latent にしか依存しない。
  - 新しい `margin-check` で 122 本の latent（24〜363 フレーム）を調べた。一括デコードと 150 フレーム窓の両方で、8,378 区間すべてがビット一致した。
- 実装:
  - 行全体を 1 回だけデコードし、内側の端の 10 フレームだけを 20 フレームの窓で作り直す。
  - これで「最後の 2 秒だけのデコード」と「切った後の行のデコード」を別々に回さずに済む。
  - 2 秒以下の行は追加のデコードがない。
  - 先読みでは、つないだ 2 行のデコードをそのまま使い回す。
  - ストリーミング時は従来どおり。`KATARIBE_SEGMENT_DECODE=0` で従来どおりに戻せる。
- 効果: 1 行 −7〜−10 ms。

**3. 透かしの CPU 処理（audio.rs の resample、watermark.rs）**
- resample は、全位相をまとめて計算する形にした。
  - 和の順番（k の昇順、FMA なし）は元のままなのでビット一致。
  - 長い音声は最大 4 スレッドで処理する（`KATARIBE_CPU_THREADS` で変えられる）。
  - 13.5 秒の 48k→44.1k が 109→5 ms、44.1k→48k が 133→5 ms。
  - `resample-check` で旧実装と 8 通りのレート比を比べ、一致した。
- atan2 と sin/cos のループは、長い音声でスレッドに分けた（1 スレッドと 4 スレッドの出力が同一）。
- 効果: 3.8 秒の透かしが 95→35 ms、15.4 秒で 112 ms。
  - 前に測った「Python 69 ms に対して Rust 129 ms」は解消。
- 残りの大半は透かしネットワークの plan（3.8 秒で 22 ms、15 秒で 78 ms）で、出力を変えずには縮められない。
- 確認: watermark-check の出力 WAV が変更前と同一で、Python との差も同じ（rel 2.98e-4）。

**4. ストリーミングの窓を倍々に（STREAM_NEXT）**
- 窓を 12/24/48/48… から 12/24/48/96/192… に変えた。
- 最初の 0.48 秒の窓は同じなので、再生が始まるまでの時間は変わらない。どう区切っても一括デコードとビット一致（decode-check で確認）。
- 効果: 358 フレームの窓デコードが 137→112 ms（9 窓→5 窓）。4 秒以下の行は変わらない。
- 前に測った「155 ms に対して Python 104 ms」は、およそ 126 ms まで縮む見込み。
  - 残りの差は、ストリーミングでは省けない末尾 2 秒のデコード（約 14 ms）。

**5. plan の読み込みを並列にし、mmap に（pipeline.rs の load、trt.rs）**
- 効果: 起動が −0.2 秒。
- mmap では RAM は減らなかった。害はないので残しているが、要らなければ外してよい。
- `KATARIBE_SERIAL_LOAD=1` で順番に読む。

**その他**
- codec の f16→f32 変換をスライス変換（F16C）にした。値は同じ。
- 確認用に次を足した。
  - `KATARIBE_OUT_DIR`: WAV と生の出力をキャプチャのフォルダに書かず、ここに書く。
  - `tools/compare_raw.py`: 2 つのビルドの出力をビット単位で比べる。
  - サブコマンド `dit-bench`・`codec-bench`・`margin-check`・`resample-check`。
  - `decode-check` に時間の表示、`watermark-check <plans> <倍数>`。

## 確認したこと（すべて最終ビルド）
- **synth:** capture・cap_full（各 2 周）、cap_caption、cap_voice、capture_chain、cap_ref で、変更前と生の出力がすべてビット一致した。
  - Python とのフレーム数・判断も、変更前と同じ。
  - cap_ref の line0/1 で Python と 1 フレーム違う（51 対 52、69 対 70）のは前からで、変更前のビルドも同じ値。
  - cap_ref は参照 wav が元フォルダからの相対パスなので、元フォルダを作業場所にして実行した（読むだけ）。
- **replay:** ビット一致（16/16）。
- **randn-check:** 使っている fast 版が 20/20 一致。
- **decode-check:** 一致。
- **reference-check:** 変更前と同じ値で、411 ms（変更前 585 ms）。
- **ビルド:** `--features server` でもビルドが通る（Graph を Send にする包みを足した）。
- **ストリーミングのサーバー経由:** 未確認（decode-check で窓の一致のみ確認）。

## ファイルごとの変更（マージ用）
- **`src/engine.rs`**
  - Dit に、Graph 用のフィールドと `Graph` の包み、`MAX_GRAPHS`、`from_engine()`、`drop_graphs()`、非公開の `enqueue()` を追加。
  - `Dit::run()` で、adaLN 行の固定バッファへのコピー、署名づくり、作業領域の束縛をその場で行い、v は `read_raw` で読む。
  - Codec に `from_engine()` と `decode_unchecked()` を追加し、`decode()` の f16 変換を変更。
  - 新規: `SegmentDecoder`、`segment_decode_enabled()`、`post_process_segments()`。
  - `post_process()` の先頭で、sink が無ければ `post_process_segments()` に回す（引数は変えていない）。
  - `STREAM_NEXT` を `[24, 48, 96, 192]` に。
- **`src/pipeline.rs`**
  - `Pipeline::load`: plan を並列に読む（`load_times` に `plans (wall)` が増える）。
  - `release()`: 先頭に `self.dit.drop_graphs()`。
  - `finish()`: 先読みのデコードを SegmentDecoder にし、`post_process_segments()` に渡す。
- **`src/trt.rs`**: `Engine::load` を mmap に。
- **`src/audio.rs`**: `resample` の畳み込み部分を変更し、新しく `cpu_threads()`。
- **`src/watermark.rs`**: 振幅・位相と極形式の 2 つのループをスレッド化し、`worker_threads()` を追加。
- **`src/main.rs`**: `out_dir()`、`mod bench`、上記のサブコマンド。
- **`src/synth_cmd.rs`・`src/replay.rs`**: 出力先を `out_dir()` に（`KATARIBE_OUT_DIR` があれば生の出力も書く）。
- **新規**: `src/bench.rs`、`tools/compare_raw.py`。
- Cargo.toml・shim・gpu.rs・server は変更していない。

## 他の 2 つの変更との合わせ方
- **load/proposed_fixes.diff との重なり:** `release()` だけ。両方の行を入れる（`drop_graphs()` は sync の前）。
- **rust_engine_ort/ort_backend.patch との重なり:** engine.rs の Dit/Codec、pipeline.rs の load、gpu.rs の書き方（`gpu.ctx` → `gpu.cuda().ctx`、`gpu.stream` → `gpu.cuda().stream`）。
  - Graph は TRT の Model のときだけ有効にし、ORT では `use_graphs = false` にする。
  - `decode_unchecked()` は `Model::run` 経由にする。
  - 並列読み込みは CUDA のときだけにし、ORT は順番に読むのが安全。
  - ORT 版の CPU 用 `post_process_one_decode`（近似）は、厳密な `post_process_segments` に置き換えられる。

## できなかったこと・やめたこと
- **キャプション plan とテキスト plan のバックボーン共有（600MB）:** plan をまとめるとテキストの出力が変わる恐れがあり、作り直しと全確認に GPU 時間がかかるので見送った。
  - 代わりの案（未実装）: キャプション状態を文字列ごとにキャッシュし、キャプション plan は待機時に解放する。
- **CFG の合成を GPU で:** Graph の後は CPU 側が 1 行 2 ms ほどしか残らないので見送った。
- **codec の Graph 化:** codec は GPU 律速で −1 ms 程度にしかならないので見送った。
- **透かしネットワークの高速化:** plan の精度を変えると出力が変わるので行っていない。
- **未実装:** テキスト状態のキャッシュ（同じ文の作り直しで 8 ms 減）と、起動直後の 1 行目を読み込み直後の空合成で隠す案。
- **起動:** −0.2 秒止まり。並列に読んでも TensorRT 側でほぼ直列になるようだ。
- **VRAM と RAM:** 減らせていない。

計測ログは `out\`（ab/、v/、margin_check.log、verify_all.log）。変更前後の exe は `bench\base.exe` と `bench\final.exe`。
