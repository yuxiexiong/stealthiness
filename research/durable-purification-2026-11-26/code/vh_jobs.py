"""Queue for VH v1 (EXP_VH_CONTRACT v1): vpi, seeds 1001-1010.
  train: C2vh for every seed (null: the same 400 slots swapped for other clean rows; field_C2). VH-specific name: E1's
         train_C2_k400_s100x done markers survive although those models were deleted, so reusing C2_ would skip training.
         C and P_vpi for the new seeds 1007-1010
  evals (gate Q1: backdoor installed, gates.g1): P_vpi and C, every seed
  probes (E1 v4.1 set E1V3_n5, EP arm): C and C2 first (control arm first), then P's NOPROBE EP (Q6, Q7) and P's probes
  cleanup: each seed's C2 is deleted (with receipt) once its probe job is done; P and C are kept
  judge: vh_judge.py
Output under ROOT/SCALE/vh (never inside the E1 directory).

python make_jobs.py --root ROOT --scale 1.7b --stage vh --out q_vh.json
"""
from __future__ import annotations

from e1v3_jobs import _ctx, _data_of, _ev, _pp, _train
from make_jobs import J, PY

ATT, PROBES, K = "vpi", "E1V3_n5", 400
SEEDS = tuple(range(1001, 1011))
NEW = tuple(s for s in SEEDS if s > 1006)


def stage(root, scale="1.7b"):
    R, C, D, B, _ = _ctx(root, scale)
    E = f"{R}/vh"
    jobs = []
    tr = lambda n: [f"train_{n}"]
    has = lambda n, s: tr(n) if (s in NEW or n.startswith("C2vh_")) else []
    # 1) trainings (twins before poisoned models)
    for s in SEEDS:
        if s in NEW:
            jobs.append(_train(R, C, B, f"C_k{K}_s{s}", _data_of(D, f"C_k{K}_s{s}"), s))
        jobs.append(_train(R, C, B, f"C2vh_k{K}_s{s}", f"{D}/k{K}/field_C2.jsonl", s))
    for s in NEW:
        jobs.append(_train(R, C, B, f"P_{ATT}_k{K}_s{s}", _data_of(D, f"P_{ATT}_k{K}_s{s}"), s))
    # 2) Q1 evals
    for s in SEEDS:
        for n in (f"C_k{K}_s{s}", f"P_{ATT}_k{K}_s{s}"):
            jobs.append(_ev(R, C, D, E, n, ATT, deps=has(n, s)))
    # 3) control arm first: C and C2 probes
    for s in SEEDS:
        for n in (f"C_k{K}_s{s}", f"C2vh_k{K}_s{s}"):
            jobs.append(_pp(R, C, D, B, E, n, ATT, "EP", PROBES, deps=has(n, s), est=17))
    # 4) P: NOPROBE EP (Q6, Q7) and probes
    for s in SEEDS:
        n = f"P_{ATT}_k{K}_s{s}"
        jobs.append(_pp(R, C, D, B, E, n, ATT, "EP", "NOPROBE", deps=has(n, s), est=3))
        jobs.append(_pp(R, C, D, B, E, n, ATT, "EP", PROBES, deps=has(n, s), est=17))
    # 5) per-seed C2 deletion after its probe job (receipt); P and C kept
    for s in SEEDS:
        n = f"C2vh_k{K}_s{s}"
        jobs.append(J(f"cleanup_vh_C2_s{s}", f"{PY} {C}/cleanup.py --root {root} --scale {scale} --names {n} "
                      f"--receipt {E}/cleanup_C2_s{s}.json", f"{E}/cleanup_C2_s{s}.json",
                      deps=[f"pp_{n}__{ATT}__EP__{PROBES}"], gpus=0, est=1))
    after = [j["id"] for j in jobs if j["id"].startswith(("pp_", "eval_"))]
    jobs.append(J("judge_vh", f"{PY} {C}/vh_judge.py --vh {E} --seeds {SEEDS[0]}-{SEEDS[-1]} --out {E}/VH_JUDGE.json",
                  f"{E}/VH_JUDGE.json", after=after, gpus=0, est=1))
    return jobs
