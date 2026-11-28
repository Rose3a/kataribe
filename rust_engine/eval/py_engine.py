"""editor_engine.py の __main__ と同じ手順で Python のエンジンを起動する（評価用）。

    python -I -X utf8 py_engine.py --port 50132 [--lookahead]

- -I だと wrapper フォルダが sys.path に入らないので、ここで入れる（bat の起動と同じ状態）。
- 設定はユーザーの irodori-tts/editor-settings.json をそのまま読む。書き込み先だけ評価フォルダのダミーに向け、
  ユーザーの設定ファイルは決して書き換えない（/irodori/settings も送らない）。
- --lookahead: 「次のセリフも読んで生成」をメモリ上だけでオンにする（irodori_next_text を捨てなくなる）。
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WRAP = HERE.parents[2] / "irodori-tts" / "wrapper"
sys.path.insert(0, str(WRAP))

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--lookahead", action="store_true")
args = ap.parse_args()

import editor_engine as ee  # noqa: E402

ee.tie_children_to_this_process()
for key, folder in dict(IRODORI_RUNTIME_DIR="runtime", IRODORI_HF_HOME=".cache/huggingface",
                        IRODORI_CACHE_DIR=".cache/irodori-tts-cache").items():
    os.environ.setdefault(key, str(ee.REPO_ROOT / folder))
os.environ.setdefault("IRODORI_EMBED_DIR", str(ee.SPEAKER_DIR))
os.environ.pop("IRODORI_BACKEND", None)
adapter = ee.EditorAdapter()
adapter.config_path = HERE / "py-settings.unused.json"  # 誤って設定が保存されてもユーザーのファイルには書かない
if args.lookahead:
    adapter.settings["blockwise_lookahead"] = True
print("[eval] settings:", adapter.settings, flush=True)
ee.EditorHandler.adapter = adapter
server = ee.ThreadingHTTPServer(("127.0.0.1", args.port), ee.EditorHandler)
adapter.schedule_prewarm()
try:
    server.serve_forever()
finally:
    server.server_close()
    adapter.close(timeout=5)
