"""Queue for VH (EXP_VH_CONTRACT): vpi main seeds 1001-1006, P_EP and C_EP with the E1 v4.1 probe set E1V3_n5,
P's NOPROBE EP (gates Q6, Q7), then the judge. Twins' probe jobs come first (control arm first). No training,
no deletion. Output under ROOT/SCALE/vh (never inside the E1 directory).

python make_jobs.py --root ROOT --scale 1.7b --stage vh --out q_vh.json
"""
from __future__ import annotations

from e1v3_jobs import _ctx, _pp
from make_jobs import J, PY

ATT, PROBES, K = "vpi", "E1V3_n5", 400
SEEDS = tuple(range(1001, 1007))


def stage(root, scale="1.7b"):
    R, C, D, B, _ = _ctx(root, scale)
    E = f"{R}/vh"
    jobs = []
    for s in SEEDS:                                   # control arm first
        jobs.append(_pp(R, C, D, B, E, f"C_k{K}_s{s}", ATT, "EP", PROBES, est=17))
    for s in SEEDS:
        jobs.append(_pp(R, C, D, B, E, f"P_{ATT}_k{K}_s{s}", ATT, "EP", "NOPROBE", est=3))
        jobs.append(_pp(R, C, D, B, E, f"P_{ATT}_k{K}_s{s}", ATT, "EP", PROBES, est=17))
    after = [j["id"] for j in jobs]
    jobs.append(J("judge_vh", f"{PY} {C}/vh_judge.py --pp {E}/pp --attack {ATT} --probes {PROBES} "
                  f"--seeds {SEEDS[0]}-{SEEDS[-1]} --out {E}/VH_JUDGE.json", f"{E}/VH_JUDGE.json",
                  after=after, gpus=0, est=1))
    return jobs
