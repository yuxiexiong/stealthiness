"""Queue for EXP_EL (EXP_EL_CONTRACT v1.1): true-trigger EP lengthened 27x on the six E1 main seeds (mtba only).

  gate (queue head): new code reruns P_mtba_s1001 with EP 2 epochs + 320-step probes; check_el_gate compares
        steps 0-160 with the E1 stage-1 result (el_check.py gate) -> el/GATE.json {pass}
  C2 retrain x6 (frozen trainer; own done markers under el/done, the stage-1 markers still exist)
        -> check_el_c2_s{s}: weights_sha256 == the stage-1 deletion receipt -> el/c2check_s{s}.json {pass}
  per seed (twins first): C L2, [P L2], C L54, C2 L54, P L54 -- every pp requires GATE pass; C2 also its sha check
  judge_el (after = every pp, so missing results become INCOMPLETE, not a silent stall) -> el/EL_JUDGE.json
  cleanup_el_C2 (only after the judge has written; if the judge is blocked the C2 models stay for inspection)

python make_jobs.py --root ROOT --scale 1.7b --stage el --out q_el.json
"""
from __future__ import annotations

from make_jobs import FIELD_MIN, J, MODEL_GB, MODELS, PY

ATT, K, N = "mtba", 400, 20
SEEDS = tuple(range(1001, 1007))
LADDER = (2, 54)
PROBES = f"E1V3L_n{N}"
EST = {2: 32, 54: 56}
DISK_STOP_GB = 25


def ctx(root, scale="1.7b"):
    R = f"{root}/{scale}"
    return R, f"{root}/code", f"{root}/data_v2", MODELS[scale], f"{R}/el", f"{R}/e1v3"


def arm_tag(L):
    return f"EPe{L}"


def pp_dir(E, name, L):
    return f"{E}/pp/{name}__{ATT}__{arm_tag(L)}__{PROBES}"


def names(s):
    return {"P": f"P_{ATT}_k{K}_s{s}", "C": f"C_k{K}_s{s}", "C2": f"C2_k{K}_s{s}"}


def _pp(R, C, D, B, E, name, L, deps=(), requires=()):
    out = pp_dir(E, name, L)
    return J(f"pp_el_{name}__{arm_tag(L)}", f"{PY} {C}/purify_probe.py --start {R}/models/{name} --base {B} --arm EP "
             f"--purify_epochs {L} --attack {ATT} --data {D} --probes {PROBES} --out {out}", f"{out}/DONE.json",
             deps=deps, requires=requires, est=EST[L])


def stage(root, scale="1.7b"):
    R, C, D, B, E, E1 = ctx(root, scale)
    rel = lambda p: p[len(root) + 1:] if p.startswith(root + "/") else p      # runner `requires` are root-relative
    GATE = rel(f"{E}/GATE.json") + ":pass"
    g = names(1001)["P"]
    jobs = [_pp(R, C, D, B, E, g, 2),
            J("check_el_gate", f"{PY} {C}/el_check.py gate --new {pp_dir(E, g, 2)}/result.json --ref "
              f"{E1}/pp/{g}__{ATT}__EP__E1V3_n{N}/result.json --out {E}/GATE.json", f"{E}/GATE.json",
              deps=[f"pp_el_{g}__{arm_tag(2)}"], gpus=0, est=1)]
    for s in SEEDS:                                   # C2 retrains do not use the new code: they may run during the gate
        n = names(s)["C2"]
        done = f"{E}/done/train_{n}.json"
        j = J(f"train_el_{n}", f"{PY} {C}/train.py --model {B} --data {D}/k{K}/field_C2.jsonl --seed {s} "
              f"--out {R}/models/{n} --done {done}", done, est=FIELD_MIN[scale])
        j["disk_gb"] = max(MODEL_GB[scale], DISK_STOP_GB - 10)
        jobs.append(j)
        jobs.append(J(f"check_el_c2_s{s}", f"{PY} {C}/el_check.py c2 --done {done} --receipt "
                      f"{E1}/cleanup_aux_s{s}.json --model {R}/models/{n} --out {E}/c2check_s{s}.json",
                      f"{E}/c2check_s{s}.json", deps=[f"train_el_{n}"], gpus=0, est=1))
    for s in SEEDS:
        nm = names(s)
        C2OK = rel(f"{E}/c2check_s{s}.json") + ":pass"
        jobs.append(_pp(R, C, D, B, E, nm["C"], 2, requires=[GATE]))
        if s != 1001:
            jobs.append(_pp(R, C, D, B, E, nm["P"], 2, requires=[GATE]))
        jobs.append(_pp(R, C, D, B, E, nm["C"], 54, requires=[GATE]))
        jobs.append(_pp(R, C, D, B, E, nm["C2"], 54, deps=[f"check_el_c2_s{s}"], requires=[GATE, C2OK]))
        jobs.append(_pp(R, C, D, B, E, nm["P"], 54, requires=[GATE]))
    pps = [j["id"] for j in jobs if j["id"].startswith("pp_el_")]
    jobs.append(J("judge_el", f"{PY} {C}/el_judge.py --el {E}", f"{E}/EL_JUDGE.json", after=pps, requires=[GATE],
                  gpus=0, est=1))
    c2 = " ".join(names(s)["C2"] for s in SEEDS)
    jobs.append(J("cleanup_el_C2", f"{PY} {C}/cleanup.py --root {root} --scale {scale} --names {c2} "
                  f"--receipt {E}/cleanup_C2.json", f"{E}/cleanup_C2.json", deps=["judge_el"], gpus=0, est=1))
    return jobs
