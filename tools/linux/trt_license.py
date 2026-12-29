"""TensorRT の使用許諾への同意を .local/components.json に残す・確かめる（形は tools/components-lib.ps1 と同じ）。

  trt_license.py --check <版>            同意済みなら 0、まだなら 1
  trt_license.py --accept <版> <URL>     同意を記録する
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

STATE = Path(__file__).resolve().parents[2] / ".local" / "components.json"


def read() -> dict:
    try:
        value = json.loads(STATE.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def main(args: list[str]) -> int:
    state = read()
    if args[0] == "--check":
        return 0 if (state.get("tensorrtLicense") or {}).get("version") == args[1] else 1
    state["tensorrtLicense"] = {"version": args[1], "acceptedAt": datetime.now(timezone.utc).isoformat(),
                                "via": "setup.sh", "url": args[2]}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
