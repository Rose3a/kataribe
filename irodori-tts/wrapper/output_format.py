"""VOICEVOX の AudioQuery のうち、出来上がった音声に後からかける項目。

音量（volumeScale）・前後の無音（prePhonemeLength / postPhonemeLength）・出力の周波数
（outputSamplingRate）・ステレオ（outputStereo）。モデルの作る音声は変えない。
どれも既定値のままなら、合成した WAV を 1 バイトも変えずに返す。

前後の無音は、/audio_query が返す既定の 0.1 秒を「モデルの作った間のまま」とみなし、
それより長くした分だけ無音を足す。短くしても、モデルの作った間は削らない。
"""
from __future__ import annotations

import io
import struct
from dataclasses import dataclass

DEFAULT_RATE = 48000
DEFAULT_SILENCE = 0.1

# _validate_query と /openapi.json の両方で使う仕様
OUTPUT_QUERY_FIELDS = {
    "volumeScale": {
        "type": "number", "nullable": True, "minimum": 0.0, "maximum": 100.0, "default": 1.0,
        "description": "音量（倍率）。大きくしすぎると音が割れる"},
    "prePhonemeLength": {
        "type": "number", "nullable": True, "minimum": 0.0, "maximum": 60.0, "default": DEFAULT_SILENCE,
        "description": "音声の前の無音（秒）。既定の 0.1 はモデルの作った間のままで、それより長くした分だけ無音を足す"},
    "postPhonemeLength": {
        "type": "number", "nullable": True, "minimum": 0.0, "maximum": 60.0, "default": DEFAULT_SILENCE,
        "description": "音声の後の無音（秒）。数え方は prePhonemeLength と同じ"},
    "outputSamplingRate": {
        "type": "integer", "nullable": True, "minimum": 8000, "maximum": 192000, "default": DEFAULT_RATE,
        "description": "出力の周波数。48000（既定）は変換しない"},
    "outputStereo": {
        "type": "boolean", "nullable": True, "default": False,
        "description": "true なら左右に同じ音を入れたステレオで返す"},
}


def _pcm16(samples):
    import numpy as np
    return np.clip(np.rint(samples), -32768, 32767).astype("<i2")


def wav_header(rate: int, channels: int, data_bytes: int) -> bytes:
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + data_bytes, b"WAVE", b"fmt ", 16, 1, channels,
                       rate, rate * channels * 2, channels * 2, 16, b"data", data_bytes)


@dataclass(frozen=True)
class OutputFormat:
    volume: float = 1.0
    pre: float = 0.0      # 足す無音（秒）
    post: float = 0.0
    rate: int = DEFAULT_RATE
    stereo: bool = False

    @classmethod
    def from_query(cls, query: dict) -> "OutputFormat":
        """検査（_validate_query）を通った query から作る。null と省略は既定値。"""
        def value(key):
            got = query.get(key)
            return OUTPUT_QUERY_FIELDS[key]["default"] if got is None else got
        return cls(volume=float(value("volumeScale")),
                   pre=max(0.0, float(value("prePhonemeLength")) - DEFAULT_SILENCE),
                   post=max(0.0, float(value("postPhonemeLength")) - DEFAULT_SILENCE),
                   rate=int(value("outputSamplingRate")), stereo=bool(value("outputStereo")))

    @property
    def unchanged(self) -> bool:
        return self == OutputFormat()

    @property
    def resamples(self) -> bool:
        return self.rate != DEFAULT_RATE

    @property
    def channels(self) -> int:
        return 2 if self.stereo else 1

    def silence(self, seconds: float, rate: int) -> bytes:
        return bytes(round(seconds * rate) * self.channels * 2)

    def chunk(self, pcm: bytes) -> bytes:
        """1ch の int16 に音量とステレオをかける（前後に依存しないので、区切って流しても同じ）。"""
        import numpy as np
        samples = np.frombuffer(pcm, dtype="<i2")
        if self.volume != 1.0:
            samples = _pcm16(samples.astype(np.float32) * np.float32(self.volume))
        if self.stereo:
            samples = np.repeat(samples, 2)
        return samples.tobytes()

    def apply(self, wav: bytes) -> bytes:
        """合成した WAV（1ch・16bit）に全部の項目をかける。"""
        if self.unchanged:
            return wav
        import numpy as np
        from context_latents import _plain_pcm16_span
        span = _plain_pcm16_span(wav)
        if span is not None:
            samples = np.frombuffer(wav, dtype="<i2", count=span[0], offset=44)
            rate = span[1]
        else:
            import soundfile as sf
            audio, rate = sf.read(io.BytesIO(wav), dtype="int16", always_2d=True)
            samples = np.ascontiguousarray(audio[:, 0])
        if self.resamples and rate != self.rate:
            import torch
            import torchaudio
            resampled = torchaudio.functional.resample(
                torch.from_numpy(samples.astype(np.float32)), rate, self.rate)
            arr = resampled.numpy()
            if self.volume != 1.0:
                arr = arr * np.float32(self.volume)
            samples, rate = _pcm16(arr), self.rate
        elif self.volume != 1.0:
            samples = _pcm16(samples.astype(np.float32) * np.float32(self.volume))
        if self.stereo:
            samples = np.repeat(samples, 2)
        pre_n = round(self.pre * rate) * self.channels
        post_n = round(self.post * rate) * self.channels
        payload_bytes = (pre_n + samples.size + post_n) * 2
        buf = bytearray(44 + payload_bytes)
        buf[:44] = wav_header(rate, self.channels, payload_bytes)
        offset = 44 + pre_n * 2
        if samples.size:
            raw = samples.astype("<i2", copy=False).tobytes()
            buf[offset : offset + len(raw)] = raw
        return bytes(buf)
