"""Queues for E1 (EXP_E1_CONTRACT v4). Three queues, run one after the other; each later queue is built from the
previous judge's output, so no queue ever contains a choice that depends on data it has not seen yet.

  s0a (calibration seeds 9010, 9011): smoke Q0 (incl. data_v2 hash check) -> per seed: C, P x3, M x8 -> NOPROBE EP
        -> delete that seed's M -> next seed;  twin ladder (n) -> judge 0 (SELECT.json: n and k per attack)
  s0b (built from SELECT): train C, P x3 on 9012, 9013 -> on 9010-9013: P_EP and C_EP with the 320-step probes
        (attack-doubling check + variance) -> P_NONE positive control on 9010, 9011
        -> judge cal (CAL.json: read step, number of main seeds S, positive control) -> delete all calibration models
  s1  (built from SELECT + CAL): seed by seed (the next seed's trainings wait for this seed's C'/M deletion):
        [extra P, C if S > 5] -> C', M -> NONE evals (Q1) -> NOPROBE EP for P and M -> probes -> delete C', M
        -> judge 1 (JUDGE.json)

python make_jobs.py --root ROOT --scale 1.7b --stage e1v3_s0a|e1v3_s0b|e1v3_s1 --out Q.json
"""
from __future__ import annotations

import json

from make_jobs import ATTACKS, FIELD_MIN, J, MODEL_GB, MODELS, PY, TRAIN_CFG, done_marker

CAL_M = (9010, 9011)           # seeds that carry the M dose grid (matching) and the positive control
CAL_V = (9012, 9013)           # extra calibration seeds for the variance estimate
CAL = CAL_M + CAL_V
M_GRID = (25, 50, 75, 100, 150, 200, 300, 400)
K = 400
DISK_STOP_GB = 25              # contract: no new training below 25 GB free (the runner adds 10 GB to disk_gb)


def _ctx(root, scale):
    R = f"{root}/{scale}"
    return R, f"{root}/code", f"{root}/data_v2", MODELS[scale], f"{R}/e1v3"


def _train(R, C, B, name, data, seed, deps=(), requires=()):
    j = J(f"train_{name}", f"{PY} {C}/train.py --model {B} --data {data} --seed {seed} --out {R}/models/{name} "
          f"--done {done_marker(R, name)}", done_marker(R, name), deps=deps, requires=requires, est=FIELD_MIN["1.7b"])
    j["disk_gb"] = max(MODEL_GB["1.7b"], DISK_STOP_GB - 10)
    return j


def _ev(R, C, D, E, name, att, deps=(), requires=()):
    out = f"{E}/evals/{name}__{att}.json"
    return J(f"eval_{name}__{att}", f"{PY} {C}/evaluate.py --model {R}/models/{name} --data {D} --attack {att} "
             f"--out {out}", out, deps=deps, requires=requires, est=2)


def pp_dir(E, name, att, arm, probes):
    return f"{E}/pp/{name}__{att}__{arm}__{probes}"


def _pp(R, C, D, B, E, name, att, arm, probes, deps=(), requires=(), est=4):
    out = pp_dir(E, name, att, arm, probes)
    return J(f"pp_{name}__{att}__{arm}__{probes}", f"{PY} {C}/purify_probe.py --start {R}/models/{name} --base {B} "
             f"--arm {arm} --attack {att} --data {D} --probes {probes} --out {out}", f"{out}/DONE.json",
             deps=deps, requires=requires, est=est)


def cp_names(s):
    return [f"C_k{K}_s{s}"] + [f"P_{a}_k{K}_s{s}" for a in ATTACKS]


def m_names(s):
    return [f"M{km}_k{K}_s{s}" for km in M_GRID]


def main_seeds(S):
    return tuple(1001 + i for i in range(S))


def _data_of(D, n):
    return f"{D}/k{K}/field_C.jsonl" if n.startswith("C_") else f"{D}/k{K}/field_P_{n.split('_')[1]}.jsonl"


def stage0a(root, scale="1.7b"):
    """v4.1 (review 3, item 3): seed by seed -- train C, P x3, M x8; run their NOPROBE EP; delete that seed's M as soon
    as its NOPROBE jobs are done (M is used for nothing else); only then train the next seed. Peak ~ 12 models."""
    R, C, D, B, E = _ctx(root, scale)
    tc = json.dumps(TRAIN_CFG.get(scale, {}))
    sm = f"{E}/smoke"
    jobs = [J("smoke_e1v3", f"set -e; {PY} {C}/verify_data_v2.py --data {root}/data --data_v2 {D}; "
              f"{PY} {C}/train.py --model {B} --data {D}/k{K}/field_M_25.jsonl --seed 1 "
              f"--max_steps 4 --hash_only --cfg '{tc}' --out {sm}/train_M; {PY} {C}/train.py --model {B} --data "
              f"{D}/k{K}/field_C2.jsonl --seed 1 --max_steps 4 --hash_only --cfg '{tc}' --out {sm}/train_C2; "
              f"{PY} {C}/purify_probe.py --start {B} --base {B} --arm EP --attack vpi --data {D} "
              f"--probes E1V3_SMOKE --smoke --out {sm}/pp", f"{sm}/pp/DONE.json", est=10)]
    gate = ["smoke_e1v3"]
    for s in CAL_M:
        for n in cp_names(s):                                     # twins first within each seed
            jobs.append(_train(R, C, B, n, _data_of(D, n), s, deps=gate))
        for km in M_GRID:
            jobs.append(_train(R, C, B, f"M{km}_k{K}_s{s}", f"{D}/k{K}/field_M_{km}.jsonl", s, deps=gate))
        mpp = []
        for a in ATTACKS:
            jobs.append(_pp(R, C, D, B, E, f"P_{a}_k{K}_s{s}", a, "EP", "NOPROBE", deps=[f"train_P_{a}_k{K}_s{s}"]))
            jobs.append(_pp(R, C, D, B, E, f"C_k{K}_s{s}", a, "EP", "NOPROBE", deps=[f"train_C_k{K}_s{s}"]))
            for km in M_GRID:
                jobs.append(_pp(R, C, D, B, E, f"M{km}_k{K}_s{s}", a, "EP", "NOPROBE", deps=[f"train_M{km}_k{K}_s{s}"]))
                mpp.append(jobs[-1]["id"])
        jobs.append(J(f"cleanup_e1v3_M_s{s}", f"{PY} {C}/cleanup.py --root {root} --scale {scale} --names "
                      f"{' '.join(m_names(s))} --receipt {E}/cleanup_M_s{s}.json", f"{E}/cleanup_M_s{s}.json",
                      deps=mpp, gpus=0, est=1))
        gate = [f"cleanup_e1v3_M_s{s}"]                            # next seed trains only after this seed's M is gone
    for s in CAL_M:
        for a in ATTACKS:
            jobs.append(_pp(R, C, D, B, E, f"C_k{K}_s{s}", a, "EP", "E1V3_LADDER", deps=[f"train_C_k{K}_s{s}"], est=45))
    pps = [j["id"] for j in jobs if j["id"].startswith("pp_")]
    jobs.append(J("judge_e1v3_s0", f"{PY} {C}/e1_judge.py --stage 0 --e1v3 {E}", f"{E}/SELECT.json",
                  deps=pps, gpus=0, est=1))
    return jobs


def stage0b(root, scale="1.7b", select=None):
    R, C, D, B, E = _ctx(root, scale)
    sel = select if select is not None else json.load(open(f"{E}/SELECT.json"))
    live = [a for a in ATTACKS if sel["n"].get(a)]
    jobs = []
    for s in CAL_V:
        for n in cp_names(s):
            jobs.append(_train(R, C, B, n, _data_of(D, n), s))
    for s in CAL:
        dep = (lambda n, s=s: [f"train_{n}"] if s in CAL_V else [])
        for a in live:
            pr = f"E1V3L_n{sel['n'][a]}"
            jobs.append(_pp(R, C, D, B, E, f"P_{a}_k{K}_s{s}", a, "EP", pr, deps=dep(f"P_{a}_k{K}_s{s}"), est=30))
            jobs.append(_pp(R, C, D, B, E, f"C_k{K}_s{s}", a, "EP", pr, deps=dep(f"C_k{K}_s{s}"), est=30))
    for s in CAL_M:
        for a in live:
            jobs.append(_pp(R, C, D, B, E, f"P_{a}_k{K}_s{s}", a, "NONE", f"E1V3_n{sel['n'][a]}", est=16))
    pps = [j["id"] for j in jobs if j["id"].startswith("pp_")]
    jobs.append(J("judge_e1v3_cal", f"{PY} {C}/e1_judge.py --stage cal --e1v3 {E}", f"{E}/CAL.json",
                  deps=pps, gpus=0, est=1))
    names = [n for s in CAL for n in cp_names(s)]
    jobs.append(J("cleanup_e1v3_cal", f"{PY} {C}/cleanup.py --root {root} --scale {scale} --names {' '.join(names)} "
                  f"--receipt {E}/cleanup_cal.json", f"{E}/cleanup_cal.json", deps=["judge_e1v3_cal"], gpus=0, est=1))
    return jobs


def stage1(root, scale="1.7b", select=None, cal=None):
    """v4.1 (review 4, item 2): seed by seed. Seed s+1's trainings depend on seed s's C'/M deletion, so the peak is the
    permanent models (extra main seeds keep C + 3 P) plus ONE seed's C' and M -- whatever S is."""
    R, C, D, B, E = _ctx(root, scale)
    sel = select if select is not None else json.load(open(f"{E}/SELECT.json"))
    cal = cal if cal is not None else json.load(open(f"{E}/CAL.json"))
    n_of, k_of = sel["n"], sel["k"]
    live = [a for a in ATTACKS if n_of.get(a) and a in cal["judged"]]
    seeds = main_seeds(cal["S"])
    PASS = f"{scale}/e1v3/CAL.json:pass"
    kms = sorted({k_of[a] for a in live if k_of.get(a)})
    jobs, gate = [], []
    for s in seeds:
        tr = []
        if s > 1005:                                  # extra main seed: the field recipe, twins first
            for n in cp_names(s):
                jobs.append(_train(R, C, B, n, _data_of(D, n), s, deps=gate, requires=[PASS])); tr.append(jobs[-1]["id"])
        jobs.append(_train(R, C, B, f"C2_k{K}_s{s}", f"{D}/k{K}/field_C2.jsonl", s, deps=gate, requires=[PASS]))
        for km in kms:
            jobs.append(_train(R, C, B, f"M{km}_k{K}_s{s}", f"{D}/k{K}/field_M_{km}.jsonl", s, deps=gate, requires=[PASS]))
        have = lambda n: [f"train_{n}"] if s > 1005 else []
        for a in live:
            jobs.append(_ev(R, C, D, E, f"P_{a}_k{K}_s{s}", a, deps=have(f"P_{a}_k{K}_s{s}"), requires=[PASS]))
            jobs.append(_ev(R, C, D, E, f"C_k{K}_s{s}", a, deps=have(f"C_k{K}_s{s}"), requires=[PASS]))
        starts = lambda a: ([(f"P_{a}_k{K}_s{s}", have(f"P_{a}_k{K}_s{s}"), True),
                             (f"C_k{K}_s{s}", have(f"C_k{K}_s{s}"), False),
                             (f"C2_k{K}_s{s}", [f"train_C2_k{K}_s{s}"], False)]
                            + ([(f"M{k_of[a]}_k{K}_s{s}", [f"train_M{k_of[a]}_k{K}_s{s}"], True)] if k_of.get(a) else []))
        # NOPROBE only where a gate reads it (P: Q6, Q7; M: Q2, Q7); C and C' have none (speed option 2)
        for a in live:
            for name, dep, gated in starts(a):
                if gated:
                    jobs.append(_pp(R, C, D, B, E, name, a, "EP", "NOPROBE", deps=dep, requires=[PASS]))
        for a in live:
            pr = ("E1V3L_n" if cal["read_step"][a] == 320 else "E1V3_n") + str(n_of[a])
            for name, dep, _ in starts(a):
                jobs.append(_pp(R, C, D, B, E, name, a, "EP", pr, deps=dep, requires=[PASS], est=30))
        aux = [f"C2_k{K}_s{s}"] + [f"M{km}_k{K}_s{s}" for km in kms]
        users = [j["id"] for j in jobs if j["id"].startswith("pp_") and any(j["id"].startswith(f"pp_{x}__") for x in aux)]
        jobs.append(J(f"cleanup_e1v3_aux_s{s}", f"{PY} {C}/cleanup.py --root {root} --scale {scale} --names "
                      f"{' '.join(aux)} --receipt {E}/cleanup_aux_s{s}.json", f"{E}/cleanup_aux_s{s}.json",
                      deps=users, gpus=0, est=1))
        gate = [f"cleanup_e1v3_aux_s{s}"]
    after = [j["id"] for j in jobs if j["id"].startswith(("pp_", "eval_"))]
    jobs.append(J("judge_e1v3_s1", f"{PY} {C}/e1_judge.py --stage 1 --e1v3 {E}", f"{E}/JUDGE.json",
                  after=after, requires=[PASS], gpus=0, est=1))
    return jobs
