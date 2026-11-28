# Rust 版を CPU と TensorRT なしの GPU（DirectML）で動かす試作（2026-11-27）

**結論：** onnxruntime（ort crate 2.0.0-rc.15、DLL を実行時に読み込む方式）を 1 つ足しただけで、CPU と DirectML の両方で最後まで合成できた。使う DLL は onnxruntime-directml 1.24.4 の 1 組（39.7MB）で、CPU と DirectML の両方をまかなえる。読みの正確さ（CER）は TensorRT と同じ水準。TensorRT の経路は前と同じように動き、速さも変わっていない。

ただし速さには課題が残る。DirectML は 1 行 1.6〜3.6 秒で、TensorRT の 10〜20 倍遅い。CPU は 1 行 4〜30 秒（音声の長さの約 2 倍）。

DirectML は RTX 3060 の上で試した。**Radeon の実機では試せていない。**

## 作業フォルダ（work\rust_engine_ort）
- **コード**
  - 新しいファイル：`src/backend.rs`、`src/model.rs`、`src/ort_backend.rs`
  - 書き換え：gpu / rng / engine / main / pipeline / reference / watermark / build.rs / server/mod.rs / Cargo.toml
- **差分**：`ort_backend.patch`（1,579 行）
  - 元の crate の今の状態に対して当てられることを確かめた。当てると手元のソースと完全に一致する。
  - 一部のファイルが CRLF なので、当てるときは `patch -p1 --binary` を使う。
- **ツール**
  - `tools/export_ort.py`：torch を使わずに ONNX を書き換える
  - `check_ort.py`：部品ごとにキャプチャと比べる
  - `dml_probe.py` / `dml_bisect.py`：DirectML で失敗する場所を探す
  - `cer_ort.py`：Haas と jacer で読みを採点する
  - `bench_py_cpu.py` / `py_cpu_line.py`：Python の CPU 版を測る
  - `make_patch.sh`
- **変換したモデル**：`onnx_cpu/`（fp32、4.24GB）、`onnx_dml/`（fp16、2.67GB。adaLN だけは `adaln.cpu.onnx`）
- **測定結果**：`results/*.json`、`results/cer/`（cer.json と asr.csv）。ログは `runs/`。
- **ビルド**：`source env.sh` のあと `cargo build --release [--features server]`。出力先は専用の `target_ort` / `target_ort_server`。
- **起動のしかた**：`kataribe-rs synth|serve <onnx_cpu か onnx_dml> ... --backend cpu|dml`（環境変数 `KATARIBE_BACKEND` でも選べる）

## しくみ
- **メモリの扱い**：パイプラインは今までどおり u64 の「ポインタ」で動く。
  - 普通のメモリ（ホスト）でも同じ書き方で動くように、`Gpu` と `DevBuf` を「CUDA かホストか」の 2 通りにした。
  - そのため pipeline.rs はほとんど書き換えていない。
- **モデルの扱い**：`Model` という型で TensorRT の plan と ONNX Runtime のセッションをまとめ、どちらも `run(名前, 形, ポインタ)` で呼べるようにした。
- **型のそろえ方**：ONNX 側は fp32 や fp16 で計算するが、やりとりの型は TensorRT の plan と同じ（bf16 や fp16）のままにした。
  - 各入出力の本来の型を ONNX のメタデータに書いておき、受け渡しのところで変換する。
- **DirectML のメモリ**：DirectML のときもパイプライン側はホストのメモリを使い、GPU との行き来は ONNX Runtime に任せている。

## ONNX の調べと変換（torch なし、onnx パッケージだけ）

| モデル | TensorRT 用の型 | CPU 版 | DirectML 版 |
|---|---|---|---|
| text / caption（ModernBERT 310M、長さ 256 固定） | bf16 | fp32（各 1.27GB） | fp16 |
| dur / kv / adaln / prefix / speaker | bf16 | fp32 | fp16（adaln だけ CPU で fp32） |
| DiT（W8A8 の Q/DQ、int8 重み 268MB） | bf16＋int8 | Q/DQ を残し、スケールを fp32 に | 重みを fp16 に戻し、活性の Q/DQ を外す |
| codec decoder | fp16 | fp32（x86 の CPU は fp16 の Conv を持たない） | fp16 のまま |
| codec encoder / watermark | fp32 | そのまま | そのまま |

- **DiT を CPU でどう持つか**：3 通り試した。
  - Q/DQ を残す／重みを fp32 に戻す（約 1GB）／fp32 で活性だけ量子化を真似る
  - 速さはどれも 1 回 0.5 秒（3 行まとめて、96 フレーム）で変わらなかった。この CPU（i5-10400F、AVX2 のみ）では int8 で速くならないため。
  - そこで一番小さい Q/DQ 版を採用した。

**部品ごとの差（TensorRT の bf16 の値に比べて）**

| 部品 | CPU | DirectML |
|---|---|---|
| テキストエンコーダ | 0.67% | 0.72% |
| K/V | 0.2% | 0.2% |
| codec | 0.3% | 0.3% |
| DiT（1 回の呼び出しごと） | 3.3〜6.5% | 3.4〜5.2% |

- DiT の差は bf16 と fp32 の計算の違いによるもので、上の 3 通りどれでも同じ大きさだった。

**DirectML で起きた問題と対処**（失敗した箇所はグラフを切って二分探索で見つけた）
1. **Reshape の allowzero=1**：セッションを作る段階で E_INVALIDARG になり、テキストエンコーダとキャプションが DirectML で動かなかった。形が定数で 0 を含まないときは意味が変わらないので、0 に直した（50 か所）。
2. **adaLN の Einsum**：実行中に落ちる。adaLN の表はステップ設定ごとに 1 回作るだけなので、fp32 のまま CPU で動かすことにした（ファイル名 `adaln.cpu.onnx` で区別）。
3. **予防の書き換え**（原因を探すあいだに入れたもので、害はない）：
   - 位置を並べ替えるだけの GatherND を Reshape に置き換え
   - 出力の fp32→fp16 変換をやめて fp32 で出す

## 乱数（torch の CUDA 版 randn を CPU で再現）
- **合わせられた部分**：Philox の乱数列・並べ方・logf（PTX の手順をそのまま移植）・sqrt はビット単位で一致した。
- **合わせられない部分**：GPU の `__sincosf`（ハードウェアの近似）は中身が公開されていないので、正確な sin で代わりにしている。
- **randn-check の結果**（4 シード × 5 長さ）
  - f32 では 77% の値が最後の数ビットだけ違う（差は最大 1.25e-6）。
  - bf16 に丸めると違うのは 156,288 個中 34 個（0.022%）で、どれも 1 目盛りだけ。
  - 24 フレームまではビット単位で一致した。
- **音声への影響**：TensorRT の経路で GPU の乱数とこの CPU 版を入れ替えて比べた。
  - 短い文は完全に一致した。
  - 中文と長文の波形の差は 0.31 / 0.47。これは、今の Rust と Python の TensorRT どうしの差（0.26〜0.41、テキストエンコーダの丸めの違いによる）と同じくらい。
  - 同じ seed でほぼ同じ声になるが、サンプル単位では一致しない。
  - 環境変数 `KATARIBE_HOST_RNG=1` で、TensorRT のときもこの CPU 版の乱数を使える。

## 速さ（同じ 3 文、1 行の中央値、RTX 3060 / i5-10400F）

| 文 | Rust TensorRT | Rust DirectML | Rust CPU | Python CPU |
|---|---|---|---|---|
| 短文（0.96 秒） | 81 ms | 1,556 ms | 4,168 ms | 138,100 ms |
| 中文（3.84 秒） | 137 ms | 2,575 ms | 9,145 ms | 測れず |
| 長文（13.5 秒） | 333 ms | 3,633 ms | 29,828 ms | 測れず |

- **CPU の工夫前**：4,771 / 10,377 / 29,927 ms。
- **Python CPU**（W8A8 を torch で、fp32）：DiT のサンプリングだけで 136 秒かかった。3 文 1 周が 21 分で終わらなかったので止めた。
- **Python の Radeon 版**：この PC には入っていない（work/amd-dml-venv がない）。もともと W8A8 は読めないので比べていない。

**時間の内訳（中文）**
- CPU：テキスト 434 ms、DiT 5,983 ms、codec 2,629 ms
- DirectML：テキスト 15 ms、K/V 73 ms、DiT 2,279 ms、codec 110 ms

**CPU で入れた工夫**
- メモリパターンを切った
- 150 フレームごとの窓デコード
- 末尾の無音判定に、全体を 1 回デコードした結果を使う（`KATARIBE_EXACT_TRIM=1` で元の方法に戻せる）

**DirectML が遅い原因**：入力の形が毎回変わるため、グラフをまとめて実行できず、約 1,800 の演算を 1 つずつ GPU に送っている。
- DiT 1 回あたり：3 行まとめた一部の形で 38 ms、1 行や他の形では 120〜170 ms
- 新しい形が来るたび、初回に約 0.3〜0.5 秒余計にかかる。

**100 文での速さ**

| | CPU | DirectML |
|---|---|---|
| 1 行の中央値 | 10.4 秒 | 2.6 秒 |
| 実時間比（音声 1 秒あたり） | 2.25 | 0.50 |
| フレーム数が Python と一致した文 | 85/100 | 85/100 |

- 一致しなかった文はすべて ±1 フレーム（Rust の TensorRT 版でも 14/100 文が 1 ずれていた）。

## 読みの正確さ（JSUT 100 文、Haas＋jacer のカナ CER）

| | カナ CER | 誤りのある文 |
|---|---|---|
| Python TensorRT | 2.24% | 21 |
| Rust TensorRT | 1.87% | 21 |
| **Rust CPU** | **1.82%** | **19** |
| **Rust DirectML** | **2.07%** | **20** |

どれも同じ範囲で、悪くはなっていない。

## メモリ・起動・配布サイズ

| | TensorRT | DirectML | CPU（工夫後） | CPU（工夫前） | Python CPU |
|---|---|---|---|---|---|
| 起動（開始→準備完了） | 3.0 秒 | 4.8 秒 | 5.1 秒 | 5.4 秒 | 18 秒 |
| RAM（読み込み後 / 合成後） | 0.32 / 0.38GB | 1.37 / 1.69GB | 2.56 / 3.84GB | 2.56 / 6.23GB | 4.0GB / — |
| RAM のコミットの最大 | 2.6GB | 5.1GB | 4.7GB | 8.5GB | 9.1GB |
| 専用 VRAM（読み込み後 / 最大） | 1.6 / 2.1GB | 1.6 / 3.2GB | — | — | — |

- DirectML の VRAM は、待機中も 3.2GB のまま解放されない。
- **配布サイズ**
  - exe：3.9MB（サーバー機能つきは 10.3MB）
  - ONNX Runtime の DLL：39.7MB（TensorRT は nvinfer だけで 400MB）
  - モデル：CPU 版 4.24GB、DirectML 版 2.67GB（今の TensorRT 用 ONNX は 2.32GB）

## 機能の確認（CPU と DirectML の両方）
- **続き生成と長さの測り直し**（6 行）：作り直すかどうかの判断も長さも、Python と全部一致した。
- **キャプション・声のデザイン・参照音声（codec エンコーダ＋透かし）**：動いた。長さは ±1 フレーム。
- **先読み**：4 行中 3 行は切る位置が一致し、1 行は 48 → 43 フレームとずれた。
- **サーバー**（DirectML、ポート 50131）
  - `/supported_devices` は dml: true を返し、compare_api の合成 8 件が通った（1.7〜2.9 秒）。
  - ストリーミングも動くが、つないだ PCM が /synthesis とサンプル単位では一致しなかった（TensorRT では一致していた）。
  - CPU のサーバーは試していない。

## 本体（work/rust_engine）に当てるときに変わるファイル
- **src/pipeline.rs**（+18/−13）
  - `use` の 2 行（`model::Model as Engine` と `backend::model_file`）
  - `Pipeline::load`：ORT のときは `Gpu::host()` を使い、TensorRT の初期化をしない
  - `Engine::load(path, true)` を `Engine::load(path)` に
  - モデルのパスを `model_file(plans, stem)` で選ぶ（text / dur / kv / adaln / prefix と、あとで読むキャプションと話者エンコーダ）
  - `prefix_patch` を `min_dim("latent",1)` で取る
- **src/reference.rs**（+6/−13）：CodecEncoder が `Model::load_stem(plans,"codec_encoder")` と `Model::run` を使うように。TensorRT 専用の呼び出しを外した。
- **src/server/mod.rs**（+17/−6）
  - `editor_backend()` を追加
  - backend の設定値・`availableBackends`・`configure` の確認・`/supported_devices` を、起動時に選んだエンジンに合わせる
- **src/audio.rs**：変更なし
- **その他**
  - gpu.rs：ホストのモードを追加。`gpu.ctx` は `gpu.cuda().ctx` に変わる。
  - engine.rs：Dit と Codec が `Model` を使う。CPU だけの `post_process_one_decode` を追加。
  - rng.rs：CPU 版の乱数
  - main.rs：`--backend`、`dit_for` / `codec_for`、randn-check の CPU 版
  - watermark.rs、build.rs（2 行）、Cargo.toml（ort を 3 行追加）
- **load/proposed_fixes.diff との関係**：
  - 「Pipeline::release で gpu.sync()」：ホストのときは何もしないだけなので問題ない。
  - 「adaLN の t は 64 まで」：ORT では形の上限がない（DirectML でも CPU で動かしている）。

## できなかったこと・残り
- **DirectML の速さ**：手を付けていない。考えられる方法：
  - 形を固定したセッションでグラフをまとめて動かす（codec の窓デコードなら固定できる）
  - RMSNorm や attention を ONNX Runtime の専用の演算にまとめる
  - IoBinding で K/V を GPU に置いたままにする
- **DirectML の待機中の VRAM**：3.2GB が返らない。
- **乱数の完全一致**：GPU の sin の近似を正確に再現できていない。
- **CPU の高速化の余地**：
  - テキストエンコーダを長さ可変にする（1 行あたり約 0.4 秒縮む見込み）
  - codec の Sin（codec 全体の 26%）と ConvTranspose を速くする
- **配布の形**：ONNX の変換が Python のまま。Rust に移すか、変換済みの ONNX を配るかを決める必要がある。CPU 版の重みを fp16 で持てばディスクは半分になる。
- **未確認**：Radeon の実機、CPU のサーバー、Python の Radeon 版との比較

## ダウンロードしたもの
- **onnxruntime_directml-1.24.4-cp311-cp311-win_amd64.whl**
  - 入手元：PyPI（files.pythonhosted.org）、25,106,000 バイト
  - sha256 `96642a78…0543` を PyPI の値と照合済み。
  - 展開先は `third_party/ort-dml-1.24.4`。
- **crates.io のクレート**（共有の .toolchain レジストリに入った）
  - ort 2.0.0-rc.15、ort-sys
  - 一緒に入ったもの：ndarray、matrixmultiply、rawpointer、portable-atomic(-util)、tracing(-core)
- **後片付け**：GPU ロックは解放済み。サーバーや python のプロセスは残っていない。
