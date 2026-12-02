"""Run only the tests affected by the VH change set (make_jobs stage registration, fake_exec /vh/ dispatch, VH files)."""
import sys
from pathlib import Path
sys.argv = [sys.argv[0]] + sys.argv[1:]
import run_cpu_tests as T  # noqa: E402
import argparse, json  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--tokenizer", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--scratch", required=True); a = ap.parse_args()
Path(a.scratch).mkdir(parents=True, exist_ok=True)
T.make_tiny(a.tokenizer, Path(a.scratch) / "tiny_base")
for t in (T.t_make_jobs, T.t_runner, T.t_queue_simulation, T.t_e1v3_queues, T.t_vh_judge, T.t_vh_queue):
    t(a.tokenizer, a.data, a.scratch)
n_ok = sum(ok for _, ok, _ in T.RESULTS)
json.dump({"passed": n_ok, "total": len(T.RESULTS), "results": T.RESULTS}, open(Path(a.scratch) / "vh_subset.json", "w"))
print(f"{n_ok}/{len(T.RESULTS)} passed"); sys.exit(0 if n_ok == len(T.RESULTS) else 1)
