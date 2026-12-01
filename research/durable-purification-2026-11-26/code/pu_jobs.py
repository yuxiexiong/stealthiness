"""Queue for EXP_PU (EXP_PU_CONTRACT v1.1). Needs EXP_RD2's retrained C' (its rd2/c2check_s*.json must pass) and EXP_EL's
2-epoch cells (EP arm, reused as descriptive comparison).

  calibration (seeds 9030, 9031; mtba P and C): train -> EP and EPUL(lambda) NOPROBE with sec. 4b extras
  -> check_pu_select (LAMBDA.json: lambda*, or stop) -> pilot: EPUL(lambda*) with 320-step probes on P and C
  -> check_pu_overshoot (OVERSHOOT.json; redo = one step lower once) -> [pilot2 + check_pu_overshoot2 if redo]
  -> check_pu_finalize (FINAL.json: go_main, lambda_main) -> cleanup of the calibration models
  main: gate (EPUL lambda = 0 on P_mtba_s1001 NOPROBE; purified sha must equal EL's 2-epoch cell)
  -> C's EP immediate baseline with extras (G_util) -> EPUL(lambda_main) with E1V3L_n20 on C, C', P per seed
  -> judge_pu (PU_JUDGE.json) -> cleanup of C' (both RD2 and PU are done)

python make_jobs.py --scale 1.7b --stage pu --out q_pu.json
"""
from __future__ import annotations

from make_jobs import FIELD_MIN, J, MODEL_GB, MODELS, PY, done_marker

ATT, K = "mtba", 400
CAL, SEEDS = (9030, 9031), tuple(range(1001, 1007))
LAMBDAS = (0.03, 0.1, 0.3, 1.0)


def names(s):
    return {"P": f"P_{ATT}_k{K}_s{s}", "C": f"C_k{K}_s{s}", "C2": f"C2_k{K}_s{s}"}


def cal_dir(pu, s, role, tag):
    return f"{pu}/cal/{role}_s{s}__{tag}"


def main_dir(pu, s, role, tag):
    return f"{pu}/main/{role}_s{s}__{tag}"


def stage(root, scale="1.7b"):
    R, C, B, D = f"{root}/{scale}", f"{root}/code", MODELS[scale], f"{root}/data_v2"
    E, EL, RD2 = f"{R}/pu", f"{R}/el", f"{R}/rd2"
    rel = lambda p: p[len(root) + 1:]
    lamf = lambda f, key: f"$({PY} -c \"import json;print(json.load(open('{E}/{f}'))['{key}'])\")"

    def pp(jid, start, out, arm, probes, lam=None, extra=True, deps=(), requires=(), after=(), est=4):
        cmd = (f"{PY} {C}/purify_probe.py --start {start} --base {B} --arm {arm} --attack {ATT} --data {D} "
               f"--probes {probes} --out {out}" + (f" --ul_lambda {lam}" if lam is not None else "")
               + (" --extra_immediate" if extra else ""))
        return J(jid, cmd, f"{out}/DONE.json", deps=deps, requires=requires, after=after, est=est)

    jobs = []
    # ---------------- calibration
    for s in CAL:
        for role, data in (("C", f"{D}/k{K}/field_C.jsonl"), ("P", f"{D}/k{K}/field_P_{ATT}.jsonl")):
            n = names(s)[role]
            j = J(f"train_pu_{n}", f"{PY} {C}/train.py --model {B} --data {data} --seed {s} --out {R}/models/{n} "
                  f"--done {done_marker(R, n)}", done_marker(R, n), est=FIELD_MIN[scale])
            j["disk_gb"] = max(MODEL_GB[scale], 15)
            jobs.append(j)
    calpp = []
    for s in CAL:
        for role in ("C", "P"):
            n = names(s)[role]
            jobs.append(pp(f"pp_pucal_{role}_s{s}__EP", f"{R}/models/{n}", cal_dir(E, s, role, "EP"), "EP", "NOPROBE",
                           deps=[f"train_pu_{n}"]))
            calpp.append(jobs[-1]["id"])
            for lam in LAMBDAS:
                jobs.append(pp(f"pp_pucal_{role}_s{s}__{lam}", f"{R}/models/{n}", cal_dir(E, s, role, lam), "EPUL",
                               "NOPROBE", lam=lam, deps=[f"train_pu_{n}"]))
                calpp.append(jobs[-1]["id"])
    jobs.append(J("check_pu_select", f"{PY} {C}/pu_lib.py select --pu {E}", f"{E}/LAMBDA.json", after=calpp, gpus=0, est=1))
    GO = rel(f"{E}/LAMBDA.json") + ":go"
    pilot = []
    for s in CAL:
        for role in ("C", "P"):
            n = names(s)[role]
            out = cal_dir(E, s, role, "pilot")          # fixed path: the runner checks the literal done file
            jobs.append(pp(f"pp_pupilot_{role}_s{s}", f"{R}/models/{n}", out, "EPUL", "E1V3L_n20",
                           lam=lamf("LAMBDA.json", "lambda"), deps=["check_pu_select"], requires=[GO], est=30))
            pilot.append(jobs[-1]["id"])
    jobs.append(J("check_pu_overshoot", f"{PY} {C}/pu_lib.py overshoot --pu {E}", f"{E}/OVERSHOOT.json", after=pilot,
                  requires=[GO], gpus=0, est=1))
    REDO = rel(f"{E}/OVERSHOOT.json") + ":redo"
    pilot2 = []
    for s in CAL:
        for role in ("C", "P"):
            n = names(s)[role]
            out = cal_dir(E, s, role, "pilot2")
            jobs.append(pp(f"pp_pupilot2_{role}_s{s}", f"{R}/models/{n}", out, "EPUL", "E1V3L_n20",
                           lam=lamf("OVERSHOOT.json", "lambda_lower"), deps=["check_pu_overshoot"], requires=[REDO], est=30))
            pilot2.append(jobs[-1]["id"])
    jobs.append(J("check_pu_overshoot2", f"{PY} {C}/pu_lib.py overshoot --second --pu {E}", f"{E}/OVERSHOOT2.json",
                  after=pilot2, requires=[REDO], gpus=0, est=1))
    jobs.append(J("check_pu_finalize", f"{PY} {C}/pu_lib.py finalize --pu {E}", f"{E}/FINAL.json",
                  after=["check_pu_select", "check_pu_overshoot", "check_pu_overshoot2"] + pilot + pilot2, gpus=0, est=1))
    cal_models = " ".join(names(s)[r] for s in CAL for r in ("C", "P"))
    jobs.append(J("cleanup_pu_cal", f"{PY} {C}/cleanup.py --root {root} --scale {scale} --names {cal_models} "
                  f"--receipt {E}/cleanup_cal.json", f"{E}/cleanup_cal.json", deps=["check_pu_finalize"], gpus=0, est=1))
    # ---------------- main
    FIN = rel(f"{E}/FINAL.json") + ":go_main"
    g = names(1001)["P"]
    jobs.append(pp("pp_pu_gate", f"{R}/models/{g}", f"{E}/gate/{g}__EPUL0", "EPUL", "NOPROBE", lam=0.0, extra=False,
                   requires=[FIN]))
    from el_jobs import pp_dir as el_pp
    jobs.append(J("check_pu_gate", f"{PY} {C}/el_check.py sha --new {E}/gate/{g}__EPUL0/result.json "
                  f"--ref {el_pp(EL, g, 2)}/result.json --out {E}/GATE.json", f"{E}/GATE.json",
                  deps=["pp_pu_gate"], gpus=0, est=1))
    GATE = rel(f"{E}/GATE.json") + ":pass"
    main = []
    for s in SEEDS:
        nm = names(s)
        jobs.append(pp(f"pp_pu_EPimm_C_s{s}", f"{R}/models/{nm['C']}", main_dir(E, s, "C", "EPimm"), "EP", "NOPROBE",
                       requires=[GATE]))
        main.append(jobs[-1]["id"])
        for role in ("C", "C2", "P"):                       # twins first within each seed
            req = [GATE, FIN] + ([rel(f"{RD2}/c2check_s{s}.json") + ":pass"] if role == "C2" else [])
            jobs.append(pp(f"pp_pu_{role}_s{s}", f"{R}/models/{nm[role]}", main_dir(E, s, role, "UL"), "EPUL",
                           "E1V3L_n20", lam=lamf("FINAL.json", "lambda_main"), requires=req, est=30))
            main.append(jobs[-1]["id"])
    jobs.append(J("judge_pu", f"{PY} {C}/pu_lib.py judge --pu {E} --el {EL}", f"{E}/PU_JUDGE.json", after=main,
                  requires=[GATE], gpus=0, est=1))
    c2 = " ".join(names(s)["C2"] for s in SEEDS)
    jobs.append(J("cleanup_pu_C2", f"{PY} {C}/cleanup.py --root {root} --scale {scale} --names {c2} "
                  f"--receipt {E}/cleanup_C2.json", f"{E}/cleanup_C2.json", deps=["judge_pu"], gpus=0, est=1))
    return jobs
