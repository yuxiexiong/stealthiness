"""Queues for E1 v3 (EXP_E1_CONTRACT v3). Two queues, run one after the other:

  stage 0 (calibration seeds 9010, 9011): smoke Q0 -> per seed C, P x3, M x8 -> NOPROBE EP -> C_EP probe ladder
            -> judge stage 0 (writes e1v3/SELECT.json: n per attack, k per attack)
  stage 1 (built FROM SELECT.json): positive control P_NONE on the calibration seeds -> judge pos (POS.json)
            -> delete all calibration models -> main-seed NONE evals -> C', M trainings -> NOPROBE EP -> probes
            -> judge stage 1 (JUDGE.json)

python make_jobs.py --root ROOT --scale 1.7b --stage e1v3_s0 --out q_e1v3_s0.json
python make_jobs.py --root ROOT --scale 1.7b --stage e1v3_s1 --out q_e1v3_s1.json   (needs ROOT/1.7b/e1v3/SELECT.json)
"""
from __future__ import annotations

import json
from pathlib import Path

from make_jobs import ATTACKS, FIELD_MIN, J, MODEL_GB, MODELS, PY, SEEDS, TRAIN_CFG, done_marker

CAL = (9010, 9011)
M_GRID = (25, 50, 75, 100, 150, 200, 300, 400)
K = 400
DISK_STOP_GB = 25          # contract Sec. 11: no new training below 25 GB free (runner adds 10 GB to disk_gb)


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
             f"--out {out}", out, deps=deps, requires=requires, est=4)


def pp_dir(E, name, att, arm, probes):
    return f"{E}/pp/{name}__{att}__{arm}__{probes}"


def _pp(R, C, D, B, E, name, att, arm, probes, deps=(), requires=(), est=4):
    out = pp_dir(E, name, att, arm, probes)
    return J(f"pp_{name}__{att}__{arm}__{probes}", f"{PY} {C}/purify_probe.py --start {R}/models/{name} --base {B} "
             f"--arm {arm} --attack {att} --data {D} --probes {probes} --out {out}", f"{out}/DONE.json",
             deps=deps, requires=requires, est=est)


def cal_names(s):
    return [f"C_k{K}_s{s}"] + [f"P_{a}_k{K}_s{s}" for a in ATTACKS] + [f"M{km}_k{K}_s{s}" for km in M_GRID]


def stage0(root, scale="1.7b"):
    R, C, D, B, E = _ctx(root, scale)
    jobs = []
    sm = f"{E}/smoke"
    tc = json.dumps(TRAIN_CFG.get(scale, {}))
    jobs.append(J("smoke_e1v3", f"set -e; {PY} {C}/train.py --model {B} --data {D}/k{K}/field_M_25.jsonl --seed 1 "
                  f"--max_steps 4 --hash_only --cfg '{tc}' --out {sm}/train_M; {PY} {C}/train.py --model {B} --data "
                  f"{D}/k{K}/field_C2.jsonl --seed 1 --max_steps 4 --hash_only --cfg '{tc}' --out {sm}/train_C2; "
                  f"{PY} {C}/purify_probe.py --start {B} --base {B} --arm EP --attack vpi --data {D} "
                  f"--probes E1V3_SMOKE --smoke --out {sm}/pp", f"{sm}/pp/DONE.json", est=10))
    smoke = ["smoke_e1v3"]
    # trainings, seed by seed (disk: about 40 GB per seed), twins first
    for s in CAL:
        jobs.append(_train(R, C, B, f"C_k{K}_s{s}", f"{D}/k{K}/field_C.jsonl", s, deps=smoke))
        for a in ATTACKS:
            jobs.append(_train(R, C, B, f"P_{a}_k{K}_s{s}", f"{D}/k{K}/field_P_{a}.jsonl", s, deps=smoke))
        for km in M_GRID:
            jobs.append(_train(R, C, B, f"M{km}_k{K}_s{s}", f"{D}/k{K}/field_M_{km}.jsonl", s, deps=smoke))
    # NOPROBE EP: immediate read-outs for the M match (and the twin's EP start)
    for s in CAL:
        for a in ATTACKS:
            jobs.append(_pp(R, C, D, B, E, f"P_{a}_k{K}_s{s}", a, "EP", "NOPROBE", deps=[f"train_P_{a}_k{K}_s{s}"]))
            jobs.append(_pp(R, C, D, B, E, f"C_k{K}_s{s}", a, "EP", "NOPROBE", deps=[f"train_C_k{K}_s{s}"]))
            for km in M_GRID:
                jobs.append(_pp(R, C, D, B, E, f"M{km}_k{K}_s{s}", a, "EP", "NOPROBE",
                                deps=[f"train_M{km}_k{K}_s{s}"]))
    # twin ladder: choose n per attack
    for s in CAL:
        for a in ATTACKS:
            jobs.append(_pp(R, C, D, B, E, f"C_k{K}_s{s}", a, "EP", "E1V3_LADDER", deps=[f"train_C_k{K}_s{s}"], est=80))
    pps = [j["id"] for j in jobs if j["id"].startswith("pp_")]
    jobs.append(J("judge_e1v3_s0", f"{PY} {C}/e1_judge.py --stage 0 --e1v3 {E}", f"{E}/SELECT.json",
                  deps=pps, gpus=0, est=1))
    return jobs


def stage1(root, scale="1.7b", select=None):
    R, C, D, B, E = _ctx(root, scale)
    sel = select if select is not None else json.load(open(f"{E}/SELECT.json"))
    n_of, k_of = sel["n"], sel["k"]
    live = [a for a in ATTACKS if n_of.get(a)]
    jobs = []
    # positive control on the calibration seeds (pipeline check), then delete every calibration model
    for s in CAL:
        for a in live:
            jobs.append(_pp(R, C, D, B, E, f"P_{a}_k{K}_s{s}", a, "NONE", f"E1V3_n{n_of[a]}", est=30))
    pos = [j["id"] for j in jobs]
    jobs.append(J("judge_e1v3_pos", f"{PY} {C}/e1_judge.py --stage pos --e1v3 {E}", f"{E}/POS.json",
                  deps=pos, gpus=0, est=1))
    names = [n for s in CAL for n in cal_names(s)]
    jobs.append(J("cleanup_e1v3_cal", f"{PY} {C}/cleanup.py --root {root} --scale {scale} --names {' '.join(names)} "
                  f"--receipt {E}/cleanup_cal.json", f"{E}/cleanup_cal.json", deps=["judge_e1v3_pos"], gpus=0, est=1))
    POS = f"{scale}/e1v3/POS.json:pass"
    # main seeds: NONE evals for Q1 (P on its own attack, C on every live attack); models already exist
    for s in SEEDS:
        for a in live:
            jobs.append(_ev(R, C, D, E, f"P_{a}_k{K}_s{s}", a, requires=[POS]))
            jobs.append(_ev(R, C, D, E, f"C_k{K}_s{s}", a, requires=[POS]))
    # new main-seed trainings (after the calibration models are gone): C' and the selected M doses
    kms = sorted({k_of[a] for a in live if k_of.get(a)})
    for s in SEEDS:
        jobs.append(_train(R, C, B, f"C2_k{K}_s{s}", f"{D}/k{K}/field_C2.jsonl", s, deps=["cleanup_e1v3_cal"],
                           requires=[POS]))
        for km in kms:
            jobs.append(_train(R, C, B, f"M{km}_k{K}_s{s}", f"{D}/k{K}/field_M_{km}.jsonl", s,
                               deps=["cleanup_e1v3_cal"], requires=[POS]))
    # NOPROBE EP first (Q6, Q2), then the probes (Q7 compares the two purified hashes)
    def starts(s, a):
        out = [(f"P_{a}_k{K}_s{s}", []), (f"C_k{K}_s{s}", []), (f"C2_k{K}_s{s}", [f"train_C2_k{K}_s{s}"])]
        if k_of.get(a):
            out.append((f"M{k_of[a]}_k{K}_s{s}", [f"train_M{k_of[a]}_k{K}_s{s}"]))
        return out
    for s in SEEDS:
        for a in live:
            for name, dep in starts(s, a):
                jobs.append(_pp(R, C, D, B, E, name, a, "EP", "NOPROBE", deps=dep, requires=[POS]))
    for s in SEEDS:
        for a in live:
            for name, dep in starts(s, a):
                jobs.append(_pp(R, C, D, B, E, name, a, "EP", f"E1V3_n{n_of[a]}", deps=dep, requires=[POS], est=30))
    after = [j["id"] for j in jobs if j["id"].startswith(("pp_", "eval_")) and "_s90" not in j["id"]]
    jobs.append(J("judge_e1v3_s1", f"{PY} {C}/e1_judge.py --stage 1 --e1v3 {E}", f"{E}/JUDGE.json",
                  after=after, requires=[POS], gpus=0, est=1))
    return jobs
