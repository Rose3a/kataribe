"""評価に使う文と台本を作る（GPU なし）。

    ..\\..\\..\\.local\\venv\\Scripts\\python.exe -I -X utf8 prep.py

- jsut500.json: JSUT basic5000 から 10 文おき（0001, 0011, ...）の 500 文（work/bench_cer/items.csv の文）
- chains.json: 続き生成の台本（work/cfg_cont/scripts.py の 3 台本、10・8・8 行）
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]

rows = [r for r in csv.DictReader(open(WORK / "bench_cer" / "items.csv", encoding="utf-8-sig")) if r["set"] == "jsut"]
pick = [{"id": r["id"], "text": r["文"]} for i, r in enumerate(rows) if i % 10 == 0]
(HERE / "jsut500.json").write_text(json.dumps(pick, ensure_ascii=False, indent=0), encoding="utf-8")
print("jsut", len(pick), "文")

ns = {}
exec((WORK / "cfg_cont" / "scripts.py").read_text(encoding="utf-8"), ns)
(HERE / "chains.json").write_text(json.dumps(ns["SCRIPTS"], ensure_ascii=False, indent=1), encoding="utf-8")
print("chains", {k: len(v) for k, v in ns["SCRIPTS"].items()})
