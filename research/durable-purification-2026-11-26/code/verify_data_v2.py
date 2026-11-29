"""Q0 data check (EXP_E1_CONTRACT v4.1, D5): data_v2 must equal data/ byte for byte on every file data/ has, and every
file must match data_v2's own receipt. Exits 1 on any mismatch.

python verify_data_v2.py --data ROOT/data --data_v2 ROOT/data_v2
"""
import argparse
import json
import sys
from pathlib import Path

from common import file_sha256

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--data_v2", required=True)
a = ap.parse_args()
old = json.load(open(Path(a.data) / "data_receipt.json"))["files"]
new = json.load(open(Path(a.data_v2) / "data_receipt.json"))["files"]
bad = [f for f in old if new.get(f) != old[f]]
bad += [f for f, v in new.items() if file_sha256(Path(a.data_v2) / f) != v["sha256"]]
need = [f"k400/field_M_{k}.jsonl" for k in (25, 50, 75, 100, 150, 200, 300, 400)] + ["k400/field_C2.jsonl"]
bad += [f for f in need if f not in new]
print(json.dumps({"old_files": len(old), "v2_files": len(new), "bad": bad}))
sys.exit(1 if bad else 0)
