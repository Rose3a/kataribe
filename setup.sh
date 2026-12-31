#!/usr/bin/env bash
# Ubuntu などの Linux（x86_64）向けのセットアップ。Windows の setup.bat（tools/setup.ps1）と同じ版を入れる。
# Python・uv・Node.js はこのフォルダの .local に入れるので、sudo は要らない。もう一度実行すると、足りないものだけ足す。
set -euo pipefail

usage() {
  cat <<'EOF'
使い方: ./setup.sh [オプション]
  --backend auto|cuda|cpu|rocm   使う計算方法（既定: auto。NVIDIA の GPU があれば cuda）
                            rocm は AMD の GPU 用（試験中。auto では選ばれない）
  --engine-only             画面（Node.js とエディタ）を入れない。コマンドラインだけで使うとき
  --trt                     TensorRT も入れる（NVIDIA の使用許諾への同意が要る）
  --accept-trt-license      TensorRT の使用許諾に同意済みとして、確認を出さない
  -h, --help                この説明を出す
EOF
}

BACKEND=auto ENGINE_ONLY=0 WITH_TRT=0 ACCEPT_TRT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="${2:-}"; shift ;;
    --backend=*) BACKEND="${1#*=}" ;;
    --engine-only) ENGINE_ONLY=1 ;;
    --trt) WITH_TRT=1 ;;
    --accept-trt-license) ACCEPT_TRT=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "わからないオプションです: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

BOX="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE="$BOX/.local"
VENV="$STATE/venv"
PY="$VENV/bin/python"
UV="$STATE/bin/uv"
UV_VERSION=0.9.7
NODE_VERSION=24.11.1
NODE_DIR="$STATE/node/$NODE_VERSION"

step() { printf '\n\033[36m[%s] %s\033[0m\n' "$(date +%H:%M:%S)" "$1"; }
fail() { printf '\033[31mセットアップに失敗しました: %s\033[0m\n' "$1" >&2; exit 1; }
trap 'printf "\033[31mセットアップが途中で止まりました（setup.sh の %s 行目）。直してからもう一度実行すると、続きから進みます。\033[0m\n" "$LINENO" >&2' ERR

[ "$(uname -s)" = Linux ] || fail "Linux 用です。Windows では setup.bat を使ってください"
[ "$(uname -m)" = x86_64 ] || fail "x86_64 だけに対応しています（$(uname -m)）"
for tool in curl tar sha256sum; do
  command -v "$tool" >/dev/null 2>&1 || fail "$tool が要ります。先に sudo apt install -y curl ca-certificates tar coreutils を実行してください"
done
if [ "$BACKEND" = auto ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then BACKEND=cuda; else BACKEND=cpu; fi
fi
case "$BACKEND" in
  cuda) TORCH_INDEX=cu128 ;;
  cpu) TORCH_INDEX=cpu ;;
  rocm)
    TORCH_INDEX=rocm7.0  # ほかと同じ 2.10.0 の torch・torchaudio・torchvision がそろっている版
    [ -e /dev/kfd ] || fail "AMD の GPU（/dev/kfd）が見つかりません。amdgpu のドライバを確かめてください" ;;
  *) fail "--backend は auto / cuda / cpu / rocm のどれかです（$BACKEND）" ;;
esac
[ "$WITH_TRT" = 0 ] || [ "$BACKEND" = cuda ] || fail "TensorRT には NVIDIA の GPU が要ります"

mkdir -p "$STATE/bin" "$BOX/logs"
export UV_PYTHON_INSTALL_DIR="$STATE/python" UV_CACHE_DIR="$STATE/uv-cache"
export HF_HOME="$BOX/.cache/huggingface" PYTHONUTF8=1

# TensorRT は NVIDIA から取得する。版は Windows 版で動作確認しているもの。ダウンロードの前に同意を取り、Windows 版と同じ .local/components.json に残す。
TRT_LICENSE_VERSION=11.3
TRT_LICENSE_URL=https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html
if [ "$WITH_TRT" = 1 ] && [ "$ACCEPT_TRT" = 0 ]; then
  if ! { [ -x "$PY" ] && "$PY" "$BOX/tools/linux/trt_license.py" --check "$TRT_LICENSE_VERSION"; }; then
    echo "TensorRT は NVIDIA から取得します。使うには NVIDIA の使用許諾への同意が必要です:"
    echo "  $TRT_LICENSE_URL"
    [ -t 0 ] || fail "同意を確かめられません。読んで同意したうえで --accept-trt-license を付けてください"
    read -r -p "同意しますか? [y/N] " answer
    case "$answer" in y|Y|yes|YES) ACCEPT_TRT=1 ;; *) fail "同意が無いので TensorRT は入れません" ;; esac
  fi
fi

echo "kataribe のセットアップ（計算方法: $BACKEND）"
echo "Python・ライブラリ・モデルをダウンロードします。空き容量は CUDA 版で 20GB ほど見ておいてください。"

if [ ! -x "$UV" ]; then
  step "uv $UV_VERSION を入れる"
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$STATE/bin" UV_NO_MODIFY_PATH=1 sh
fi

# フォルダを動かすと venv は使えなくなる。消さずに名前を変えて、作り直す。
if [ -e "$VENV" ] && ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)' >/dev/null 2>&1; then
  mv "$VENV" "$VENV.old-$(date +%Y%m%d%H%M%S)"
fi
if [ ! -x "$PY" ]; then
  step "Python 3.11 の環境を作る"
  "$UV" python install 3.11.9
  "$UV" venv --python 3.11.9 "$VENV"
fi

pip_install() { "$UV" pip install --python "$PY" "$@"; }
step "PyTorch（$TORCH_INDEX）を入れる"
pip_install torch==2.10.0 torchaudio==2.10.0 torchvision==0.25.0 --index-url "https://download.pytorch.org/whl/$TORCH_INDEX"
step "そのほかのライブラリを入れる"
pip_install -r "$BOX/tools/requirements-app.txt"
pip_install -r "$BOX/tools/requirements-base.txt"
# descript-audiotools の protobuf の上限と ONNX の要求がぶつかるので、ONNX 系は --no-deps で入れる（tools/components-lib.ps1 と同じ）。
pip_install --upgrade 'protobuf>=4.25.1,<6' 'ml_dtypes>=0.5.4' flatbuffers==25.12.19 coloredlogs packaging sympy
pip_install --no-deps 'onnx>=1.16,<1.23' 'onnxruntime>=1.24,<2' 'onnxscript>=0.2' 'onnx_ir>=0.1'
pip_install --no-deps \
  'dacvae @ https://github.com/facebookresearch/dacvae/archive/414c20785fc3a28373073ea8ef7a1316eeeaca6e.zip' \
  'silentcipher @ https://github.com/SesameAILabs/silentcipher/archive/d46d7d0893a583d8968ab3a6626e2289faec9152.zip'

if [ "$WITH_TRT" = 1 ]; then
  step "TensorRT を入れる"
  [ "$ACCEPT_TRT" = 0 ] || "$PY" "$BOX/tools/linux/trt_license.py" --accept "$TRT_LICENSE_VERSION" "$TRT_LICENSE_URL"
  pip_install "tensorrt==$TRT_LICENSE_VERSION.*"  # 同意した版と、入れる版をそろえる
fi

if [ "$ENGINE_ONLY" = 0 ]; then
  if [ ! -x "$NODE_DIR/bin/node" ]; then
    step "Node.js $NODE_VERSION を入れる"
    archive="node-v$NODE_VERSION-linux-x64.tar.gz"
    base="https://nodejs.org/dist/v$NODE_VERSION"
    mkdir -p "$STATE/downloads" "$NODE_DIR"
    curl -fL --retry 3 -o "$STATE/downloads/$archive" "$base/$archive"
    curl -fsSL --retry 3 -o "$STATE/downloads/SHASUMS256.txt" "$base/SHASUMS256.txt"
    (cd "$STATE/downloads" && grep " $archive\$" SHASUMS256.txt | sha256sum -c -)
    tar -xzf "$STATE/downloads/$archive" -C "$NODE_DIR" --strip-components=1
    rm -f "$STATE/downloads/$archive"
  fi
  step "画面（エディタ）を入れる"
  export PATH="$NODE_DIR/bin:$PATH"
  [ -f "$BOX/voicevox-editor/.env" ] || cp "$BOX/voicevox-editor/.env.example" "$BOX/voicevox-editor/.env"
  # ブラウザ版だけなので、デスクトップ版と開発用の道具（Electron・Playwright など）を取りに行く後処理は動かさない。
  (cd "$BOX/voicevox-editor" && npx --yes pnpm@10.28.2 install --frozen-lockfile --ignore-scripts)
fi

step "モデルを取得して、動くか確かめる"
# ROCm 版の PyTorch は、AMD の GPU を cuda という名前で扱う。kataribe のエンジン名も cuda のまま。
ENGINE="$BACKEND"; [ "$BACKEND" != rocm ] || ENGINE=cuda
"$PY" "$BOX/tools/prepare.py" --backend "$ENGINE"
"$PY" "$BOX/tools/generate_runtime_licenses.py" || echo "（ライブラリのライセンス一覧は作れませんでした。使うのに支障はありません）"

printf '\n\033[32mセットアップが終わりました。\033[0m\n'
[ "$ENGINE_ONLY" = 1 ] || echo "  画面を開く:             ./open_browser.sh"
echo "  コマンドラインで生成:   ./tts_cli.sh --speaker tsukuyomi --text こんにちは。"
