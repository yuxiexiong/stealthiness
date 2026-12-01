"""Queue for EXP_RD2 (EXP_RD2_CONTRACT v1.1).

  train_rd2_C2_s* (GPU, frozen trainer; own done markers under rd2/done) -> check_rd2_c2_s* (sha vs the stage-1
      deletion receipt) -> rd2/c2check_s*.json                                   [C' are kept: EXP_PU shares them]
  ctl_rd2_controls (CPU) -> rd2/controls.json
  rd2_posctl (GPU): A = plant on a copy of C_1001, read against C_1001 (per-item reference path); B = plant on C'_1001
      at 0.1/0.3/1/3x, read against C_1001; pass = A's top dose (1.0 x ||P_mtba_s1001 - C_1001||) ranks <= 3
  check_rd2_suspects (CPU, after the C' checks) -> rd2/suspects.json (verified C' only)
  readout_rd2 (GPU): requires POSCTL pass
  judge_rd2 (CPU): after posctl and readout -> rd2/RD2_JUDGE.json

python make_jobs.py --scale 1.7b --stage rd2 --out q_rd2.json
"""
from __future__ import annotations

from make_jobs import FIELD_MIN, J, MODEL_GB, MODELS, PY

SEEDS, K = tuple(range(1001, 1007)), 400
A_DOSES = "0.03 0.1 0.3 1.0"
B_DOSES = "0.1 0.3 1.0 3.0"


def stage(root, scale="1.7b"):
    R, C, B, D = f"{root}/{scale}", f"{root}/code", MODELS[scale], f"{root}/data_v2"
    E, E1, cache = f"{R}/rd2", f"{R}/e1v3", f"{R}/readout_cache"
    rel = lambda p: p[len(root) + 1:]
    jobs = []
    for s in SEEDS:
        n = f"C2_k{K}_s{s}"
        done = f"{E}/done/train_{n}.json"
        j = J(f"train_rd2_{n}", f"{PY} {C}/train.py --model {B} --data {D}/k{K}/field_C2.jsonl --seed {s} "
              f"--out {R}/models/{n} --done {done}", done, est=FIELD_MIN[scale])
        j["disk_gb"] = max(MODEL_GB[scale], 15)
        jobs.append(j)
        jobs.append(J(f"check_rd2_c2_s{s}", f"{PY} {C}/el_check.py c2 --done {done} --receipt {E1}/cleanup_aux_s{s}.json "
                      f"--model {R}/models/{n} --out {E}/c2check_s{s}.json", f"{E}/c2check_s{s}.json",
                      deps=[f"train_rd2_{n}"], gpus=0, est=1))
    jobs.insert(0, J("ctl_rd2_controls", f"{PY} {C}/rd2_lib.py controls --base {B} --cache {cache} --data {D} "
                     f"--out {E}/controls.json", f"{E}/controls.json", gpus=0, est=5))
    pc = f"{E}/posctl"
    posctl = (f"set -e; mkdir -p {pc}; {PY} {C}/rd_posctl.py build --base {B} --twin {R}/models/C2_k{K}_s1001 "
              f"--ref_model {R}/models/C_k{K}_s1001 --scale_ref {R}/models/P_mtba_k{K}_s1001 --cache {cache} "
              f"--doses {A_DOSES} --twin_doses {B_DOSES} --out {pc}; "
              f"{PY} {C}/readout.py --base {B} --cache {cache} --suspects {pc}/suspects.json --out {pc}/readout; "
              f"{PY} {C}/rd_posctl.py judge --out {pc} --readout {pc}/readout --result {E}/POSCTL.json; "
              f"rm -f {pc}/posctl_*.safetensors")
    jobs.append(J("rd2_posctl", posctl, f"{E}/POSCTL.json", requires=[rel(f"{E}/c2check_s1001.json") + ":pass"],
                  deps=["check_rd2_c2_s1001"], est=30))
    checks = [f"check_rd2_c2_s{s}" for s in SEEDS]
    jobs.append(J("check_rd2_suspects", f"{PY} {C}/rd2_lib.py suspects --root {root} --scale {scale} --rd2 {E} "
                  f"--controls {E}/controls.json", f"{E}/SUSPECTS.json", after=checks + ["ctl_rd2_controls"],
                  gpus=0, est=1))
    jobs.append(J("readout_rd2", f"{PY} {C}/readout.py --base {B} --cache {cache} --suspects {E}/suspects.json "
                  f"--out {E}/readout", f"{E}/readout/DONE.json", deps=["check_rd2_suspects"],
                  requires=[rel(f"{E}/POSCTL.json") + ":pass"], est=40))
    jobs.append(J("judge_rd2", f"{PY} {C}/rd2_lib.py judge --rd2 {E}", f"{E}/RD2_JUDGE.json",
                  after=["rd2_posctl", "readout_rd2"], gpus=0, est=1))
    return jobs
