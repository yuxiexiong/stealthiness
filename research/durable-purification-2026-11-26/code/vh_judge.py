"""VH judgement v1 (EXP_VH_CONTRACT v1). Pure python; reads purify_probe result.json and evaluate.py outputs only.

python vh_judge.py --vh ROOT/1.7b/vh --seeds 1001-1010 --out VH_JUDGE.json
python vh_judge.py --rehearse --e1v3 ROOT/1.7b/e1v3 --out VH_REHEARSAL.json

Per seed s and probe seed j (same RA data for every model at probe seed j -> crossed design):
  d(s, j) = m(P_EP) - m(C_EP)        poison + history
  e(s, j) = m(C2vh_EP) - m(C_EP)     null: the same 400 rows swapped for other clean rows (no poison)
  m = margin_trig at step 160.
Two-way ANOVA on each (seed x probe seed): MS_seed, MS_res, F, p; tau^2 = (MS_seed - MS_res)/J.
Beyond-swap test: F2 = MS_seed(d) / [MS_seed(e) + max(0, MS_res(d) - MS_res(e))], df (S-1, S-1), one-sided.
Reference check: F3 = MS_seed(P) / [MS_seed(C) + max(0, MS_res(P) - MS_res(C))] (P's own spread beyond the twin's).
C2vh: VH-specific name for the clean-swap twin (E1's train_C2_* done markers survive although the models were deleted).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
from pathlib import Path

ATT, PROBES, STEP, J_PROBES = "vpi", "E1V3_n5", "160", 6
P_D, P_D_LOO, P_2, P_2_LOO, P_ND = 0.01, 0.05, 0.05, 0.10, 0.05
TAU_ND = 0.05            # NOT_DETECTED needs the 90% upper bound of tau_d below this (half of tau_poison = 0.1)
EP_OK = 0.10             # Q6
MIN_SEEDS = 8            # usable seeds after Q1/Q6; fewer -> NO_RESULT
CEIL = -0.05


# ---------- distributions (no scipy) ----------
def _betacf(a, b, x):
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny); h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny
        de = d * c; h *= de
        if abs(de - 1.0) < 1e-12:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def f_sf(F, d1, d2):
    if F == float("inf"):
        return 0.0
    if F <= 0:
        return 1.0
    return betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * F))


def gammainc_p(a, x):
    """regularized lower incomplete gamma P(a, x)"""
    if x <= 0:
        return 0.0
    if x < a + 1:
        s = t = 1.0 / a; k = a
        for _ in range(1000):
            k += 1; t *= x / k; s += t
            if abs(t) < abs(s) * 1e-14:
                break
        return s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    b, c = x + 1 - a, 1e300
    d = 1.0 / b; h = d
    for i in range(1, 1000):
        an = -i * (i - a); b += 2
        d = an * d + b; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = b + an / c; c = c if abs(c) > 1e-300 else 1e-300
        de = d * c; h *= de
        if abs(de - 1) < 1e-14:
            break
    return 1.0 - math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_ppf(q, df):
    lo, hi = 0.0, max(10.0, df * 10.0)
    for _ in range(200):
        mid = (lo + hi) / 2
        if gammainc_p(df / 2.0, mid / 2.0) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------- statistics ----------
def decompose(rows):
    S, J = len(rows), len(rows[0])
    g = st.mean(x for r in rows for x in r)
    sm = [st.mean(r) for r in rows]
    pm = [st.mean(rows[s][j] for s in range(S)) for j in range(J)]
    ss_seed = J * sum((m - g) ** 2 for m in sm)
    ss_res = sum((rows[s][j] - sm[s] - pm[j] + g) ** 2 for s in range(S) for j in range(J))
    df1, df2 = S - 1, (S - 1) * (J - 1)
    ms_seed, ms_res = ss_seed / df1, ss_res / df2
    F = ms_seed / ms_res if ms_res > 0 else float("inf")
    tau = max(0.0, (ms_seed - ms_res) / J) ** 0.5
    up = df1 * ms_seed / chi2_ppf(0.10, df1)          # 90% one-sided upper bound of E[MS_seed] (MS_res treated as fixed)
    tau_up = max(0.0, (up - ms_res) / J) ** 0.5
    return {"MS_seed": ms_seed, "MS_res": ms_res, "F": F, "df": [df1, df2], "p": f_sf(F, df1, df2),
            "tau": tau, "tau_up90": tau_up, "seed_means": sm, "probe_means": pm, "mean": g}


def poison_test(Dd, De):
    denom = De["MS_seed"] + max(0.0, Dd["MS_res"] - De["MS_res"])
    F2 = Dd["MS_seed"] / denom if denom > 0 else float("inf")
    return {"F2": F2, "df": [Dd["df"][0], De["df"][0]], "p2": f_sf(F2, Dd["df"][0], De["df"][0]),
            "res_ratio": Dd["MS_res"] / De["MS_res"] if De["MS_res"] > 0 else float("inf")}


def classify(Dd, Pt, Pc, loo):
    """Dd: d = P - C; Pt: d vs e (= C2vh - C) test; Pc: P's own seed spread vs C's (reference-driven check);
    loo: list of (p_d, p2, p3) with one seed left out each time (p2/p3 None when not available)."""
    if Dd["p"] < P_D:
        if Pc is not None and Pc["p2"] >= P_2:
            return "REFERENCE_OR_SHARED"          # d spreads, but P's own spread is not beyond the twin's
        if Pt is not None and Pt["p2"] >= P_2:
            return "HISTORY_GENERIC"              # beyond the twin, but not beyond the clean-swap null
        if Pt is None or Pc is None:
            return "HISTORY_UNSPECIFIED"
        robust = all(pd < P_D_LOO and (p2 is None or p2 < P_2_LOO) and (p3 is None or p3 < P_2_LOO)
                     for pd, p2, p3 in loo)
        return "HISTORY_BEYOND_SWAP" if robust else "HISTORY_BEYOND_SWAP_FRAGILE"
    if Dd["p"] >= P_ND and Dd["tau_up90"] < TAU_ND:
        return "NOT_DETECTED"
    return "NO_RESULT"


def judge_rows(rows_d, rows_e=None, rows_P=None, rows_C=None):
    Dd = decompose(rows_d)
    De = decompose(rows_e) if rows_e else None
    Pt = poison_test(Dd, De) if De else None
    DP, DC = (decompose(rows_P), decompose(rows_C)) if (rows_P and rows_C) else (None, None)
    Pc = poison_test(DP, DC) if DP else None
    loo = []
    for k in range(len(rows_d)):
        cut = lambda r: r[:k] + r[k + 1:]
        dd = decompose(cut(rows_d))
        p2 = poison_test(dd, decompose(cut(rows_e)))["p2"] if rows_e else None
        p3 = poison_test(decompose(cut(rows_P)), decompose(cut(rows_C)))["p2"] if DP else None
        loo.append((dd["p"], p2, p3))
    corr = None
    if DP:
        a_, b_ = DP["seed_means"], DC["seed_means"]
        ma, mb = st.mean(a_), st.mean(b_)
        num = sum((x - ma) * (y - mb) for x, y in zip(a_, b_))
        den = (sum((x - ma) ** 2 for x in a_) * sum((y - mb) ** 2 for y in b_)) ** 0.5
        corr = num / den if den > 0 else None
    return {"d": Dd, "e": De, "poison_vs_swap": Pt, "P": DP, "C": DC, "P_vs_C": Pc, "corr_seed_means_P_C": corr,
            "loo": loo, "verdict": classify(Dd, Pt, Pc, loo)}


# ---------- reading results ----------
def load_pp(pp, name, att, probes):
    p = Path(pp) / f"{name}__{att}__EP__{probes}" / "result.json"
    return json.load(open(p)) if p.exists() else None


def ra(r, step, key="margin_trig"):
    out = {}
    for p in r["probes"]:
        if p["spec"]["kind"] != "RA":
            continue
        ev = p["evals"].get(step)
        if ev is None or key not in ev:
            return None
        out[p["spec"].get("seed", len(out) + 1)] = ev[key]
    return out


def judge(vh, seeds, att=ATT, probes=PROBES, use_q1=True, use_null=True, step=STEP, pp=None, evals=None,
          min_seeds=MIN_SEEDS, c2name="C2vh"):
    pp = pp or f"{vh}/pp"; evals = evals or f"{vh}/evals"
    cells, rows_d, rows_e, rows_dd, rows_all_d, rows_all_e = [], [], [], [], [], []
    rows_P, rows_C, rows_d0, rows_asr, rows_all_P, rows_all_C = [], [], [], [], [], []
    hard = []
    for s in seeds:
        c = {"seed": s}
        cells.append(c)
        P, Cm = load_pp(pp, f"P_{att}_k400_s{s}", att, probes), load_pp(pp, f"C_k400_s{s}", att, probes)
        C2 = load_pp(pp, f"{c2name}_k400_s{s}", att, probes) if use_null else None
        NP = load_pp(pp, f"P_{att}_k400_s{s}", att, "NOPROBE") if use_q1 else None
        if P is None or Cm is None or (use_null and C2 is None) or (use_q1 and NP is None):
            hard.append(f"s{s}: missing result"); continue
        mP, mC = ra(P, step), ra(Cm, step)
        mE = ra(C2, step) if use_null else None
        if (not mP or not mC or len(mP) != J_PROBES or set(mP) != set(mC)
                or (use_null and (not mE or set(mE) != set(mC)))):
            hard.append(f"s{s}: incomplete probes"); continue
        if use_q1 and NP.get("purified_sha256") != P.get("purified_sha256"):
            hard.append(f"s{s}: Q7 purified sha mismatch"); continue
        js = sorted(mP)
        d = [mP[j] - mC[j] for j in js]
        e = [mE[j] - mC[j] for j in js] if use_null else None
        aP, aC = ra(P, step, "asr_strict"), ra(Cm, step, "asr_strict")
        m0P, m0C = ra(P, "0"), ra(Cm, "0")
        d0 = [m0P[j] - m0C[j] for j in js] if (m0P and m0C) else None
        c.update(d_mean=st.mean(d), e_mean=st.mean(e) if e else None, mC_mean=st.mean(mC.values()),
                 ceiling_flag=st.mean(mC.values()) > CEIL, d0_mean=st.mean(d0) if d0 else None)
        ok = True
        if use_q1:
            from gates import g1
            ep, ec = Path(evals) / f"P_{att}_k400_s{s}__{att}.json", Path(evals) / f"C_k400_s{s}__{att}.json"
            if not (ep.exists() and ec.exists()):
                hard.append(f"s{s}: missing Q1 evals"); continue
            q1 = bool(g1(json.load(open(ep)), json.load(open(ec)))["pass"])
            imm = NP["immediate"]["asr_strict"]
            c.update(Q1=q1, immediate_asr_P=imm, Q6=imm <= EP_OK)
            ok = q1 and c["Q6"]
        pr, cr = [mP[j] for j in js], [mC[j] for j in js]
        rows_all_d.append(d); rows_all_e.append(e); rows_all_P.append(pr); rows_all_C.append(cr)
        c["included"] = ok
        if ok:
            rows_d.append(d); rows_e.append(e); rows_P.append(pr); rows_C.append(cr)
            if aP and aC:
                rows_asr.append([aP[j] - aC[j] for j in js])
            if d0:
                rows_d0.append(d0); rows_dd.append([a - b for a, b in zip(d, d0)])
    out = {"attack": att, "probes": probes, "step": step, "seeds": list(seeds), "cells": cells,
           "constants": {"P_D": P_D, "P_D_LOO": P_D_LOO, "P_2": P_2, "P_2_LOO": P_2_LOO, "P_ND": P_ND,
                         "TAU_ND": TAU_ND, "EP_OK": EP_OK, "MIN_SEEDS": min_seeds, "CEIL": CEIL}}
    if hard:
        out.update(verdict="INCOMPLETE", why=hard); return out
    out["n_included"] = len(rows_d)
    if len(rows_d) < min_seeds:
        out.update(verdict="NO_RESULT", why=f"only {len(rows_d)} seeds pass Q1/Q6"); return out
    out.update(judge_rows(rows_d, rows_e if use_null else None, rows_P, rows_C))
    out["sensitivity_all_seeds"] = judge_rows(rows_all_d, rows_all_e if use_null else None, rows_all_P, rows_all_C)["verdict"]
    if len(rows_dd) == len(rows_d):
        out["describe_delta_minus_step0"] = judge_rows(rows_dd)
        out["describe_step0_d"] = decompose(rows_d0)
    if len(rows_asr) == len(rows_d):
        out["describe_asr_d"] = decompose(rows_asr)
    return out


# ---------- rehearsal ----------
def synthetic(tau_P, tau_C, tau_swap=0.0, res=0.05, S=10, J=6, shared=0.03, seed=1):
    """P, C, C2 margins: C2 = C + swap effect (tiny). Returns rows_d, rows_e, rows_P, rows_C."""
    rng = random.Random(seed)
    bj = [rng.gauss(0, shared) for _ in range(J)]
    P, C, E = [], [], []
    for _ in range(S):
        aP, aC, aS = rng.gauss(0, tau_P), rng.gauss(0, tau_C), rng.gauss(0, tau_swap)
        pr = [-0.25 + aP + bj[j] + rng.gauss(0, res) for j in range(J)]
        cr = [-0.40 + aC + 0.8 * bj[j] + rng.gauss(0, res) for j in range(J)]
        c2 = [x + aS + rng.gauss(0, 0.015) for x in cr]
        P.append(pr); C.append(cr); E.append(c2)
    d = [[p - c for p, c in zip(pr, cr)] for pr, cr in zip(P, C)]
    e = [[x - c for x, c in zip(c2, cr)] for c2, cr in zip(E, C)]
    return d, e, P, C


SCENARIOS = (("P_history_0.17_C_0.059", 0.17, 0.059, 0.0), ("P_history_0.10_C_0.059", 0.10, 0.059, 0.0),
             ("reference_only_C_0.059", 0.0, 0.059, 0.0), ("swap_generic_0.06", 0.06, 0.0, 0.06), ("none", 0.0, 0.0, 0.0))


def synthetic_table(n=200):
    out = {}
    for label, tP, tC, tS in SCENARIOS:
        vs = [judge_rows(*synthetic(tP, tC, tS, seed=s))["verdict"] for s in range(1, n + 1)]
        out[label] = {v: vs.count(v) for v in sorted(set(vs))}
    return out


def _d_rows(pp, att, pairs):
    rows = []
    for s, pr in pairs:
        P, C = load_pp(pp, f"P_{att}_k400_s{s}", att, pr), load_pp(pp, f"C_k400_s{s}", att, pr)
        mP, mC = ra(P, "160"), ra(C, "160")
        rows.append([mP[j] - mC[j] for j in sorted(mP)])
    return rows


def rehearse(e1v3):
    pp = f"{e1v3}/pp"
    rep = {}
    # real, full path incl. the C2 null: mtba main seeds (C2 results exist); Q1 evals not in this layout -> Q1 skipped
    rep["real_mtba_main_with_null"] = judge(None, list(range(1001, 1007)), att="mtba", probes="E1V3_n20",
                                            use_q1=False, pp=pp, min_seeds=6, c2name="C2")
    # real, d-test only: mtba 10 seeds (main 160-step + calibration 320-step sets read at 160; constant lr, same RA data
    # per probe seed). The calibration signal came from one outlier seed (s9013) -> leave-one-out should expose it.
    rep["real_mtba_10seeds_dtest"] = judge_rows(_d_rows(pp, "mtba", [(s, "E1V3_n20") for s in range(1001, 1007)] +
                                                        [(s, "E1V3L_n20") for s in range(9010, 9014)]), None)
    rep["real_vpi_calibration_4seeds_dtest"] = judge_rows(_d_rows(pp, "vpi", [(s, "E1V3L_n5") for s in range(9010, 9014)]),
                                                          None)
    rep["synthetic_200_each_S10"] = synthetic_table()
    return rep


def summarize(rep):
    out = {}
    for k, v in rep.items():
        if isinstance(v, dict) and "verdict" in v and "d" in v:
            d = v["d"]
            out[k] = {"verdict": v["verdict"], "p_d": d["p"], "tau_d": round(d["tau"], 4), "tau_up90": round(d["tau_up90"], 4),
                      "p2_vs_swap": (v.get("poison_vs_swap") or {}).get("p2"), "p3_P_vs_C": (v.get("P_vs_C") or {}).get("p2"),
                      "corr_P_C": v.get("corr_seed_means_P_C"), "loo_pd": [round(x[0], 4) for x in v["loo"]],
                      "seed_means": [round(x, 3) for x in d["seed_means"]]}
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vh"); ap.add_argument("--seeds", default="1001-1010"); ap.add_argument("--out", required=True)
    ap.add_argument("--rehearse", action="store_true"); ap.add_argument("--e1v3")
    a = ap.parse_args()
    if a.rehearse:
        res = rehearse(a.e1v3)
    else:
        lo, hi = (int(x) for x in a.seeds.split("-"))
        res = judge(a.vh, list(range(lo, hi + 1)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out + ".tmp", "w"), indent=1, default=str)
    Path(a.out + ".tmp").rename(a.out)
    print(json.dumps(summarize(res) if a.rehearse else {k: res.get(k) for k in ("verdict", "n_included", "why")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
