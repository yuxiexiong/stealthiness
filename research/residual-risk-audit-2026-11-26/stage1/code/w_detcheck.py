"""Determinism gate before W2: two identical 30-step smokes must give bit-identical per-step loss and grad norm.
Writes the done file only on PASS (a stale pass is removed first). usage: w_detcheck.py RUN_A RUN_B DONE.json"""
import json
import sys
from pathlib import Path

a, b, done = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
if done.exists():
    done.unlink()
sa = json.load(open(a / "train_steps.json"))
sb = json.load(open(b / "train_steps.json"))
ra, rb = json.load(open(a / "result.json")), json.load(open(b / "result.json"))
ok = len(sa) == len(sb) == 30 and ra["order_sha"] == rb["order_sha"] and ra["arm_rows_sha"] == rb["arm_rows_sha"]
first = None
for i, (x, y) in enumerate(zip(sa, sb)):
    if x["loss"] != y["loss"] or x["grad_norm"] != y["grad_norm"]:
        first = i
        break
ok = ok and first is None
cards = [ra.get("cuda_visible_devices"), rb.get("cuda_visible_devices")]
print(json.dumps({"pass": ok, "steps": len(sa), "first_mismatch": first, "cards": cards,
                  "cross_card": cards[0] != cards[1]}))
if ok:
    json.dump({"pass": True, "steps": len(sa), "cards": cards, "cross_card": cards[0] != cards[1]}, open(done, "w"))
else:
    sys.exit(1)
