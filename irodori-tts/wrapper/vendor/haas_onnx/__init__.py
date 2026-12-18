"""Haas-ASR のオンデバイス推論（ONNX Runtime 版）から、口パクの時刻測りに要る部分だけを同梱したもの。

runtime.py と decoder.py は third-intelligence/Haas-ASR（Apache-2.0）の
ondevice/common/ にあるファイルを、コミット b4c7a4febb51c91ca8ec9d11e1851ae61022866c から
変更せずに写したもの。ライセンス本文は licenses/haas-asr.txt。
PyTorch は要らない（numpy だけ）。encoder は onnxruntime で動かす（asr_timeline.py）。
"""
