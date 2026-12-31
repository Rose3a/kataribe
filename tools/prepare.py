"""Download assets and verify the actual inference imports before marking setup ready."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BOX = Path(__file__).resolve().parents[1]
os.environ['HF_HOME'] = str(BOX / '.cache' / 'huggingface')
sys.path.insert(0, str(BOX / 'runtime' / 'trt-lab' / 'repo'))

# Pinned so the same setup produces the same checkpoint later. Bump both the
# revision and the note when switching the default model; set the environment
# variables to test another revision without editing this file.
MODEL_REPO = 'Aratako/Irodori-TTS-v4.1-Small'
MODEL_REVISION = os.environ.get('IRODORI_MODEL_REVISION', '2b28324dc263ed5e6638b3cf3dd94c82ead07b4b')
EDITOR_DEFAULT_MODEL = 'Aratako/Irodori-TTS-v5-Small'
# 画面（voicevox-editor の IRODORI_DEFAULT_SEED）・エンジンの初期値と同じ。ここが違うと、
# API で irodori_seed を省略したときだけ画面と別の声になる。
EDITOR_DEFAULT_SEED = 4763674
CODEC_REPO = 'Aratako/Semantic-DACVAE-Japanese-32dim'
CODEC_REVISION = os.environ.get('IRODORI_CODEC_REVISION', '47376ee24834d7a05a48ebabfe3cde29b3c5e214')

def verify_audio_io():
    """Exercise the runtime's WAV export, including its SoundFile fallback."""
    import torch
    from irodori_tts.inference_runtime import save_wav, _load_audio

    with tempfile.TemporaryDirectory(prefix='irodori-audio-check-') as folder:
        for channels in (1, 2):
            samples = torch.linspace(-0.25, 0.25, 3200).repeat(channels, 1)
            path = save_wav(Path(folder) / f'{channels}ch.wav', samples, 32000)
            restored, rate = _load_audio(path)
            if rate != 32000 or restored.shape != samples.shape:
                raise RuntimeError('WAV round-trip changed sample rate or channel layout.')
            if not torch.allclose(restored, samples, atol=1e-4, rtol=0):
                raise RuntimeError('WAV round-trip changed audio samples.')
    print('WAV export and read verified (mono/stereo).', flush=True)

def prepare_watermark(check_only=False):
    """Fetch the pinned SilentCipher weights and make sure they load.

    Reference-audio synthesis refuses to return audio without the watermark,
    so setup verifies it here instead of on the user's first cloned line.
    """
    import silentcipher  # noqa: F401 - installed by setup.ps1 with --no-deps
    import pydub  # noqa: F401 - imported by silentcipher
    from irodori_tts.watermark import SilentCipherWatermarker, silentcipher_checkpoint_dir
    silentcipher_checkpoint_dir(local_files_only=check_only)
    if check_only:
        return
    if not SilentCipherWatermarker(device='cpu').ready:
        raise RuntimeError('SilentCipher model could not be loaded.')
    print('SilentCipher watermark model verified.', flush=True)

def check_triton():
    """Triton の小さな計算を GPU で動かし、答えが合うか確かめる。使えなければ例外。"""
    os.environ['IRODORI_TRITON'] = '1'
    sys.path.insert(0, str(BOX / 'irodori-tts' / 'wrapper'))
    import torch
    import triton_v5
    if not triton_v5.supported():  # RTX 30 系以降（compute capability 8.0 以上）で、triton を読み込めるか
        raise RuntimeError('Triton needs an RTX 30 series or newer GPU and the triton package.')
    triton, tl = triton_v5._import_triton()

    @triton.jit
    def add_one(x, y, n, BLOCK: tl.constexpr):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        inside = index < n
        tl.store(y + index, tl.load(x + index, mask=inside) + 1.0, mask=inside)

    x = torch.arange(1000, dtype=torch.float32, device='cuda')
    y = torch.zeros_like(x)
    add_one[(8,)](x, y, x.numel(), BLOCK=128)
    if not torch.equal(y, x + 1):
        raise RuntimeError('Triton returned a wrong result.')

def triton_works():
    """check_triton を別のプロセスで動かした結果。コンパイラが落ちても止まっても、セットアップは続ける。"""
    try:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--check-triton'],
                                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f'Triton is not available ({exc}). Using CUDA.', flush=True)
        return False
    if result.returncode != 0:
        reason = (result.stderr.strip().splitlines() or ['no message'])[-1]
        print(f'Triton is not available ({reason}). Using CUDA.', flush=True)
        return False
    print('Triton test passed.', flush=True)
    return True

# セットアップした計算方法で、そのまま使い続けられるエンジン
USABLE_BACKENDS = {'cuda': ('cuda', 'triton', 'trt', 'cpu'), 'radeon': ('radeon', 'cpu'), 'cpu': ('cpu',)}

def write_editor_settings(path, backend, triton_check=triton_works):
    """エディタの設定を作る。既にあれば書き換えない（この計算方法では動かないエンジンだけ直す）。"""
    saved = None
    if path.exists():
        try: saved = json.loads(path.read_text(encoding='utf-8-sig'))
        except (ValueError, OSError): pass
    if isinstance(saved, dict):
        if saved.get('backend') in USABLE_BACKENDS[backend]:
            print(f"Keeping the existing editor settings (engine: {saved['backend']}).", flush=True)
            return saved
        value = {**saved, 'backend': backend}
    else:
        # 新しく入れたときのエディタの既定モデル（初回の「設定を適用」で取得する）。models/model.safetensors の
        # v4.1 Small は CLI と TensorRT のセットアップが使う。Radeon（DirectML）では Blockwise の
        # 「前のセリフから続けて生成」が使えない（読み込み・単独の生成はできる）ので、Radeon では v4.1 Small のまま。
        engine = 'triton' if backend == 'cuda' and triton_check() else backend
        value = dict(backend=engine, model='model.safetensors' if backend == 'radeon' else EDITOR_DEFAULT_MODEL,
                     seed=EDITOR_DEFAULT_SEED)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Editor settings written (engine: {value['backend']}).", flush=True)
    return value

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['cuda', 'cpu', 'radeon'])
    parser.add_argument('--check-triton', action='store_true',
                        help='exit 0 if Triton can compile and run on this GPU')
    parser.add_argument('--watermark-only', action='store_true',
                        help='only install-check / download the SilentCipher weights')
    parser.add_argument('--check', action='store_true',
                        help='with --watermark-only: exit 1 if anything is missing, download nothing')
    args = parser.parse_args()
    if args.check_triton:
        check_triton()
        return
    if not args.backend:
        parser.error('--backend is required')
    if args.watermark_only:
        if args.check:
            try:
                prepare_watermark(check_only=True)
            except Exception:
                raise SystemExit(1)
            return
        prepare_watermark()
        return
    import torch
    verify_audio_io()
    if args.backend == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('The GPU is unavailable. Update the NVIDIA (or AMD) driver, then retry setup.')
        print('ROCm test:' if torch.version.hip else 'CUDA test:', torch.cuda.get_device_name(0), flush=True)
        print((torch.ones(4, device='cuda') * 2).cpu(), flush=True)
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from irodori_tts.inference_runtime import InferenceRuntime
    from irodori_tts.tokenizer import PretrainedTextTokenizer
    from dacvae import DACVAE
    checkpoint = BOX / 'models' / 'model.safetensors'
    if not checkpoint.is_file():
        hf_hub_download(MODEL_REPO, 'model.safetensors', revision=MODEL_REVISION,
                        local_dir=str(checkpoint.parent))
    with safe_open(str(checkpoint), framework='pt') as f:
        metadata = f.metadata() or {}
        print('Checkpoint metadata:', list(metadata), flush=True)
    hf_hub_download(CODEC_REPO, 'weights.pth', revision=CODEC_REVISION)
    prepare_watermark()
    config = json.loads(metadata['config_json'])
    for repo in {config['text_tokenizer_repo'], config.get('caption_tokenizer_repo') or config['text_tokenizer_repo']}:
        PretrainedTextTokenizer.from_pretrained(repo, revision=config.get('text_encoder_revision'))
    write_editor_settings(BOX / 'irodori-tts' / 'editor-settings.json', args.backend)
    print('Runtime imports and model download verified.', flush=True)

if __name__ == '__main__':
    main()
