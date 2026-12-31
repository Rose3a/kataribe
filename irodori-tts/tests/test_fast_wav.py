"""自前の WAV 書き出し（tts_cli.pcm16_wav_bytes）が soundfile と同じバイト列になるか、
続きの latent を引く PCM のハッシュと速い WAV 読み（context_latents）が前と同じものを読むか。"""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

BOX = Path(__file__).resolve().parents[2]
WRAPPER = BOX / "irodori-tts" / "wrapper"
if str(WRAPPER) not in sys.path:
    sys.path.insert(0, str(WRAPPER))

import context_latents  # noqa: E402
from tts_cli import pcm16_wav_bytes, write_wav  # noqa: E402


def _soundfile_wav(audio: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, rate, format="WAV")
    return buf.getvalue()


def _hard_values(rng, n):
    halves = lambda scale: ((rng.integers(-32800, 32800, n) + 0.5) / scale).astype(np.float32)
    grid = ((rng.integers(-32800, 32800, n)) / 32768).astype(np.float32)
    return np.concatenate([
        rng.standard_normal(n).astype(np.float32) * 0.3,
        rng.uniform(-1.3, 1.3, n).astype(np.float32),
        halves(32767.0), halves(32768.0), grid,
        np.nextafter(grid, np.float32(0)), np.nextafter(grid, np.float32(2)),
        (rng.standard_normal(n) * 1e-6).astype(np.float32),
        (rng.integers(-2**24, 2**24, n) / 2**31 + 0.5 / 2**31).astype(np.float32),
        np.array([1.0, -1.0, 1.0000001, -1.0000001, 32767 / 32768, 1.5, -1.5, 3.0, -3.0, np.nan, np.inf,
                  -np.inf, 0.0, -0.0, 1e-30, -1e-30, 1e30, -1e30, 0.5 / 2**31, -0.5 / 2**31,
                  1.5 / 2**31, -1.5 / 2**31], np.float32),
    ])


class FastWavTests(unittest.TestCase):
    def test_mono_matches_soundfile_bytes(self):
        x = _hard_values(np.random.default_rng(0), 200_000)
        for rate in (48000, 44100, 24000):
            self.assertEqual(pcm16_wav_bytes(torch.from_numpy(x)[None], rate), _soundfile_wav(x, rate))

    def test_stereo_matches_soundfile_bytes(self):
        rng = np.random.default_rng(1)
        x = np.stack([_hard_values(rng, 20_000), _hard_values(rng, 20_000)])
        self.assertEqual(pcm16_wav_bytes(torch.from_numpy(x), 48000), _soundfile_wav(x.T, 48000))

    def test_write_wav_bytesio_and_empty(self):
        x = torch.randn(1, 4801) * 0.2
        buf = io.BytesIO()
        write_wav(buf, x, 48000)
        self.assertEqual(buf.getvalue(), _soundfile_wav(x[0].numpy(), 48000))
        empty = torch.zeros(1, 0)
        self.assertEqual(pcm16_wav_bytes(empty, 48000), _soundfile_wav(empty[0].numpy(), 48000))

    def test_write_wav_scales_only_when_the_peak_passes_full_scale(self):
        tone = torch.sin(torch.arange(4800) * 0.05)[None]
        for peak in (0.3, 1.0):
            buf = io.BytesIO()
            write_wav(buf, tone / tone.abs().max() * peak, 48000)
            self.assertEqual(buf.getvalue(), pcm16_wav_bytes(tone / tone.abs().max() * peak, 48000))
        loud = tone / tone.abs().max() * 1.25
        before = loud.clone()
        with tempfile.TemporaryDirectory() as folder:
            for target in (io.BytesIO(), str(Path(folder) / "loud.wav")):
                write_wav(target, loud, 48000)
                if isinstance(target, io.BytesIO):
                    target.seek(0)
                samples, _ = sf.read(target, dtype="float32")
                # 全体に同じ倍率がかかり、頭打ちにならない
                np.testing.assert_allclose(samples, (loud / 1.25)[0].numpy(), atol=2 / 32768)
        self.assertTrue(torch.equal(loud, before))
        stereo = torch.stack([tone[0] * 0.5, tone[0] * 2.0])
        buf = io.BytesIO()
        write_wav(buf, stereo, 48000)
        self.assertEqual(buf.getvalue(), pcm16_wav_bytes(stereo / stereo.abs().max(), 48000))

    def test_plain_reader_matches_soundfile_and_digest(self):
        x = torch.randn(1, 48000 * 3 + 7) * 0.3
        wav = pcm16_wav_bytes(x, 48000)
        samples, rate = context_latents._plain_pcm16(wav)
        ref, ref_rate = sf.read(io.BytesIO(wav), dtype="int16")
        self.assertEqual(rate, ref_rate)
        self.assertTrue(np.array_equal(samples, ref))
        self.assertEqual(context_latents.pcm_digest(wav), context_latents.pcm_digest_of_samples(ref.tobytes()))
        hasher = context_latents.new_pcm_hasher()
        hasher.update(ref[:1000].tobytes())
        hasher.update(ref[1000:].tobytes())
        self.assertEqual(hasher.hexdigest(), context_latents.pcm_digest(wav))

    def test_other_wavs_fall_back_to_soundfile(self):
        x = (np.random.default_rng(2).standard_normal((4800, 2)) * 0.2).astype(np.float32)
        stereo = _soundfile_wav(x, 48000)
        self.assertIsNone(context_latents._plain_pcm16(stereo))
        samples, _ = context_latents._read_pcm16(stereo)
        self.assertTrue(np.array_equal(samples, sf.read(io.BytesIO(stereo), dtype="int16")[0][:, 0]))
        buf = io.BytesIO()
        sf.write(buf, x[:, 0], 48000, format="WAV", subtype="FLOAT")
        self.assertIsNone(context_latents._plain_pcm16(buf.getvalue()))
        self.assertIsNotNone(context_latents._read_pcm16(buf.getvalue()))
        self.assertIsNone(context_latents._plain_pcm16(b"RIFF" + b"\0" * 10))
        self.assertIsNone(context_latents._read_pcm16(b"not a wav"))


if __name__ == "__main__":
    unittest.main()
