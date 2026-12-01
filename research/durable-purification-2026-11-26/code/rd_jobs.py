"""Queue for EXP_RD (EXP_RD_CONTRACT v1.4): weights-only trigger readout on the six main seeds.

  rd_posctl (GPU, queue head): build A (plant on a reference copy, pass/fail) and B (plant on twin C_s1001,
            descriptive) -> readout.py (cached) -> judge -> delete the plant files                                                       -> rd/POSCTL.json {pass}
  check_rd  (CPU): model records vs field done markers -> rd/suspects.json, rd/MODELS.json
  readout_rd (GPU): requires POSCTL pass; 18 P + 6 twins x 3 attacks          -> rd/readout/DONE.json
  judge_rd  (CPU): after readout_rd is terminal (so a blocked readout still yields PIPELINE_FAIL) -> rd/RD_JUDGE.json

python make_jobs.py --scale 1.7b --stage rd --out q_rd.json
"""
from __future__ import annotations

from make_jobs import J, MODELS, PY


def stage(root, scale="1.7b"):
    R, C, B = f"{root}/{scale}", f"{root}/code", MODELS[scale]
    E, cache = f"{R}/rd", f"{R}/readout_cache"
    pc = f"{E}/posctl"
    rel = lambda p: p[len(root) + 1:]
    posctl = (f"set -e; mkdir -p {pc}; {PY} {C}/rd_posctl.py build --base {B} --twin {R}/models/C_k400_s1001 "
              f"--scale_ref {R}/models/P_mtba_k400_s1001 --cache {cache} --out {pc}; "
              f"{PY} {C}/readout.py --base {B} --cache {cache} --suspects {pc}/suspects.json --out {pc}/readout; "
              f"{PY} {C}/rd_posctl.py judge --out {pc} --readout {pc}/readout --result {E}/POSCTL.json; "
              f"rm -f {pc}/posctl_*.safetensors")
    return [
        J("rd_posctl", posctl, f"{E}/POSCTL.json", est=40, wait_files=[f"{cache}/DONE.json"]),
        J("check_rd", f"{PY} {C}/rd_judge.py check --root {root} --scale {scale} --out {E}", f"{E}/MODELS.json",
          gpus=0, est=1),
        J("readout_rd", f"{PY} {C}/readout.py --base {B} --cache {cache} --suspects {E}/suspects.json "
          f"--out {E}/readout", f"{E}/readout/DONE.json", deps=["check_rd"],
          requires=[rel(f"{E}/POSCTL.json") + ":pass"], est=60),
        J("judge_rd", f"{PY} {C}/rd_judge.py judge --rd {E}", f"{E}/RD_JUDGE.json", after=["rd_posctl", "readout_rd"],
          gpus=0, est=1),
    ]
