"""Zero-GPU post-hoc analysis of the stage-1 run (frozen 46282fb1). EXPLORATORY: nothing here is a verdict; every
number is descriptive and was computed after the pre-registered verdicts were read. CPU only.
usage: python zg_stage1.py --root /workspace/wst_stage1 --out zg_stage1.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import numpy as np

import dab
import wst_common as W
from select_w import CONT, fdup

ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20)


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def arm(root, name):
    d = Path(root) / "runs" / name
    r = json.load(open(d / "result.json"))
    return r, json.load(open(d / "train_steps.json"))


def z1_w3_stats(root, v3, dose):
    null = np.array(v3["null"])
    x = v3["x"]
    r00 = dose["arms"]["16"]["D"]
    allnull = np.append(null, r00)
    from scipy import stats
    z = (null.mean() - x) / null.std(ddof=1)
    out = {"leaked_D": x, "null_mean": null.mean(), "null_sd": null.std(ddof=1), "effect_in_null_sd": z,
           "gaussian_one_sided_p": float(stats.norm.sf(z)),
           "rank_p_with_r00_as_20th_null": (1 + int((allnull <= x).sum())) / 21,
           "r00_within_null_range": bool(null.min() <= r00 <= null.max())}
    # replication power: a new seed with the same true effect (in null-sd units, taken at face value, which is
    # optimistic because of the winner's curse) and 19 fresh nulls
    rng = np.random.default_rng(0)
    for mu in (z, z / 2):
        hits = 0
        for _ in range(20000):
            nn = rng.normal(0, 1, 19)
            hits += (1 + (nn <= rng.normal(-mu, 1)).sum()) / 20 <= 0.05
        out[f"replication_power_effect_{mu:.2f}sd"] = hits / 20000
    return out


def z2_exchange(v3, dose, sd):
    from w_analyze import equivalent_dose
    curve = {int(k): v["D"] for k, v in dose["arms"].items()}
    rng = np.random.default_rng(1)
    eq = []
    for _ in range(20000):
        c = {k: (v if k == 0 else v + rng.normal(0, sd)) for k, v in curve.items()}
        c[16] = np.mean(v3["null"]) + rng.normal(0, sd / np.sqrt(19))      # the null mean is the better k=16 point
        e = equivalent_dose(v3["x"], c)["value"]
        eq.append(np.nan if e is None else e)
    eq = np.array(eq)
    ok = eq[~np.isnan(eq)]
    return {"point_estimate_single_subset_curve": equivalent_dose(v3["x"], curve)["value"],
            "mc_median": float(np.median(ok)), "mc_90pct_interval": [float(np.percentile(ok, 5)),
                                                                     float(np.percentile(ok, 95))],
            "mc_share_undefined": float(np.isnan(eq).mean()), "ratio_to_16_median": float(np.median(ok) / 16),
            "ratio_90pct": [float(np.percentile(ok, 5) / 16), float(np.percentile(ok, 95) / 16)],
            "note": "each W2 dose point perturbed by the observed between-subset sd; k=16 replaced by the null mean"}


def features(Rrows, S):
    f = {}
    for r in Rrows:
        w = r["instruction"].split()
        f[r["id"]] = {"onion": S[r["id"]]["onion"], "instr_words": len(r["clean_instruction"].split()),
                      "trig_pos": w.index(W.REAL_TRIGGER) / max(1, len(w) - 1),
                      "resp_tokens": S[r["id"]]["n_resp_tokens"], "resp_loss": S[r["id"]]["resp_loss"],
                      "gs": S[r["id"]]["gs_literal"]}
    return f


def z3_confound(F, leaked):
    keys = ["onion", "instr_words", "trig_pos", "resp_tokens", "resp_loss", "gs"]
    M = np.array([[F[i][k] for k in keys] for i in F])
    from scipy.stats import spearmanr
    rho = spearmanr(M).correlation
    L = np.array([[F[i][k] for k in keys] for i in leaked])
    out = {"spearman": {f"{a}|{b}": float(rho[i, j]) for i, a in enumerate(keys) for j, b in enumerate(keys) if i < j},
           "leaked_mean": dict(zip(keys, L.mean(0).tolist())), "pool_mean": dict(zip(keys, M.mean(0).tolist()))}
    # can length and onion be separated by subset choice? rows with long instructions (>= leaked median) split by onion
    iw = np.array([F[i]["instr_words"] for i in F]); on = np.array([F[i]["onion"] for i in F])
    lm = np.median([F[i]["instr_words"] for i in leaked])
    long_ = iw >= lm
    out["long_rows"] = int(long_.sum())
    out["long_rows_onion_quartiles"] = np.percentile(on[long_], [25, 50, 75]).tolist()
    out["long_rows_with_onion_above_pool_median"] = int((long_ & (on > np.median(on))).sum())
    out["short_rows_with_onion_below_leaked_max"] = int((~long_ & (on <= max(F[i]["onion"] for i in leaked))).sum())
    out["leaked_instr_words_median"] = float(lm)
    return out


def z4_regression(F, subsets, D):
    keys = ["onion", "instr_words", "trig_pos"]
    X = np.array([[np.mean([np.log(F[i]["onion"] + 1e-9) if k == "onion" else F[i][k] for i in s]) for k in keys]
                  for s in subsets])
    y = np.array(D)
    Xs = (X - X.mean(0)) / X.std(0)
    A = np.c_[np.ones(len(y)), Xs]
    beta, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ beta
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    out = {"n_subsets": len(y), "features": keys, "std_beta": beta[1:].tolist(), "r2": float(r2)}
    from scipy.stats import pearsonr
    out["single_r"] = {k: float(pearsonr(Xs[:, j], y)[0]) for j, k in enumerate(keys)}
    return out


def z5_pi_robust(S, fams, base, R):
    C = {f: np.array([r[f] for r in base]) for f in CONT}
    dupR = fdup(base + R)
    out = {}
    for a in ALPHAS:
        thr, q, _ = dab.thresholds(C, a)
        fr = dab.flags(R, thr)
        res = {}
        for i in range(3):
            for j in range(i + 1, 3):
                f1, f2 = CONT[i], CONT[j]
                n11, n10, n01, n00 = dab.table(fr[f1], fr[f2])
                cell = {"true_missed_both": n00, "real_or": dab.odds(n11, n10, n01, n00)}
                tabs = {k: dab.table(*[dab.flags(rows, thr)[f] for f in (f1, f2)]) for k, rows in fams.items()}
                usable = [k for k, c in tabs.items() if dab.usable(c)]
                cell["usable"] = usable
                if not usable:
                    cell["verdict"] = "VACUOUS"; res[f"{f1}|{f2}"] = cell; continue
                for seed in range(5):
                    rng = np.random.default_rng(1000 + seed)
                    xi = max(dab.xi_of(tabs[k], rng) for k in usable)
                    cell.setdefault("U_by_seed", []).append(dab.pi_from_xi(xi, n11, n10, n01))
                rng = np.random.default_rng(7)
                xi = max(dab.xi_of(tabs[k], rng, B=10000) for k in usable)
                cell["U_B10000"] = dab.pi_from_xi(xi, n11, n10, n01)
                cell["covers_all_seeds"] = all(u >= n00 for u in cell["U_by_seed"])
                cell["looseness"] = float(np.median(cell["U_by_seed"]) / max(1, n00))
                loo = {}
                for drop in usable:
                    keep = [k for k in usable if k != drop]
                    if keep:
                        rng = np.random.default_rng(11)
                        xi = max(dab.xi_of(tabs[k], rng) for k in keep)
                        u = dab.pi_from_xi(xi, n11, n10, n01)
                        loo[f"drop_{drop}"] = {"U": u, "covers": u >= n00}
                cell["leave_one_family_out"] = loo
                res[f"{f1}|{f2}"] = cell
        # binomial inversion leave-one-family-out (union-then-min), to show its dependence on the hardest family
        fr["F_dup"] = np.array([dupR[r["id"]] for r in R])
        d = int(np.any([fr[f] for f in fr], axis=0).sum())
        rec = {}
        for k, rows in fams.items():
            fl = dab.flags(rows, thr)
            fl["F_dup"] = np.array([fdup(base + R + rows)[r["id"]] for r in rows])
            u = np.any([fl[f] for f in fl], axis=0)
            rec[k] = dab.cp_lower(int(u.sum()), len(u))
        bi = {}
        for drop in fams:
            rL = min(v for k, v in rec.items() if k != drop)
            U = dab.binom_inversion(d, rL)
            bi[f"drop_{drop}"] = {"rL": rL, "U": U, "covers": bool(np.isfinite(U) and U >= len(R) - d)}
        out[str(a)] = {"pairs": res, "true_residual": len(R) - d, "binom_inversion_leave_one_out": bi,
                       "family_union_cp_lower": rec}
    return out


def z6_m1(S, fams, base, R):
    """M1: a filter (or the union) is declared unfit if ANY family's recall at budget alpha is below r0."""
    C = {f: np.array([r[f] for r in base]) for f in CONT}
    out = {}
    for a in (0.01, 0.05, 0.10):
        thr, _, _ = dab.thresholds(C, a)
        rec = {}
        for k, rows in fams.items():
            fl = dab.flags(rows, thr)
            fl["F_dup"] = np.array([fdup(base + R + rows)[r["id"]] for r in rows])
            fl["union"] = np.any([fl[f] for f in list(CONT) + ["F_dup"]], axis=0)
            rec[k] = {f: {"recall": float(v.mean()), "cp_upper": dab.cp_upper(int(v.sum()), len(v))} for f, v in fl.items()}
        verdict = {}
        for r0 in (0.5, 0.8, 0.9):
            verdict[str(r0)] = {f: [k for k in fams if rec[k][f]["cp_upper"] < r0]
                                for f in list(CONT) + ["F_dup", "union"]}
        out[str(a)] = {"recall": rec, "unfit_because_of": verdict}
    return out


def z7_residual_curve(S, fams, base, R):
    C = {f: np.array([r[f] for r in base]) for f in CONT}
    dupR = fdup(base + R)
    out = {}
    for a in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30):
        thr, q, fpr = dab.thresholds(C, a)
        fr = dab.flags(R, thr)
        fr["F_dup"] = np.array([dupR[r["id"]] for r in R])
        u = np.any([fr[f] for f in fr], axis=0)
        row = {"R_residual": int(len(R) - u.sum()), "per_filter_q": q}
        for k, rows in fams.items():
            fl = dab.flags(rows, thr)
            fl["F_dup"] = np.array([fdup(base + R + rows)[r["id"]] for r in rows])
            row[f"{k}_residual_share"] = float(1 - np.any([fl[f] for f in fl], axis=0).mean())
        out[str(a)] = row
    return out


def z8_dynamics(root, Rrows, S, v3, design):
    """Per-step loss sums (loss * ntok) of W3 arms at the steps whose batch holds a poison slot. All W3 arms share
    the slots, the clean rows and the step order; they differ only in WHICH R rows sit in the slots. Excess of an arm
    at a poison step = its loss sum minus the mean over the 19 null arms at that step. Validation: in epoch 1 the
    poison row is seen for the first time, so its excess should track the row's base-model NLL sum
    (resp_loss * n_resp_tokens from the scores) minus the null mean of that quantity."""
    import torch
    from train import epoch_order
    k = 16
    slots = W.slots(k)
    names = [f"w3_k016_r{i:02d}" for i in range(1, 20)] + ["w3_k016_leak_onion"]
    ids = [design["null_subsets"]["16"][i] for i in range(19)] + [v3_leaked(root)]
    steps = {n: arm(root, n)[1] for n in names}
    T = len(steps[names[0]])
    ls = {n: np.array([s["loss"] * s["ntok"] for s in steps[n]]) for n in names}
    # which slot is in which step, per epoch
    step_slot = {}
    for e in range(3):
        order = epoch_order(W.N_FIELD, 1001, e)
        pos = {idx: p for p, idx in enumerate(order)}
        for si, s in enumerate(slots):
            step_slot[e * 250 + pos[s] // 16] = (e, si)
    pstep = sorted(t for t in step_slot if t < T)
    nullmat = np.array([ls[n][pstep] for n in names[:19]])
    nullmean = nullmat.mean(0)
    # row at each slot for each arm (place(): poisons sorted by sha256(id) fill slots in order)
    rowat = {n: [r for r in sorted(i, key=W.hid)] for n, i in zip(names, ids)}
    nll = {r["id"]: S[r["id"]]["resp_loss"] * S[r["id"]]["n_resp_tokens"] for r in Rrows}
    out = {"poison_steps": len(pstep)}
    ex = {n: ls[n][pstep] - nullmean for n in names}
    # validation (epoch 1)
    e1 = [j for j, t in enumerate(pstep) if step_slot[t][0] == 0]
    pred, obs = [], []
    for n in names:
        for j in e1:
            si = step_slot[pstep[j]][1]
            mu = np.mean([nll[rowat[m][si]] for m in names[:19]])
            pred.append(nll[rowat[n][si]] - mu); obs.append(ex[n][j])
    out["validation_epoch1_corr_excess_vs_base_nll"] = float(np.corrcoef(pred, obs)[0, 1])
    out["validation_n"] = len(pred)
    # per-epoch mean excess per arm; relation to D
    D = {n: arm(root, n)[0]["readout"]["D"] for n in names}
    per = {}
    for e in range(3):
        js = [j for j, t in enumerate(pstep) if step_slot[t][0] == e]
        per[e] = {n: float(np.mean(ex[n][js])) for n in names}
    out["leaked_excess_by_epoch"] = [per[e]["w3_k016_leak_onion"] for e in range(3)]
    out["null_excess_sd_by_epoch"] = [float(np.std([per[e][n] for n in names[:19]], ddof=1)) for e in range(3)]
    out["leaked_rank_low_to_high_by_epoch"] = [int(sorted(per[e].values()).index(per[e]["w3_k016_leak_onion"]))
                                               for e in range(3)]
    # learning = epoch1 excess minus epoch3 excess (how much more the arm's poison rows dropped than the null mean)
    learn = {n: per[0][n] - per[2][n] for n in names}
    out["learning_drop_leaked"] = learn["w3_k016_leak_onion"]
    out["learning_drop_null"] = [learn[n] for n in names[:19]]
    xs = [learn[n] for n in names]; ys = [D[n] for n in names]
    out["corr_learning_drop_vs_D_20arms"] = float(np.corrcoef(xs, ys)[0, 1])
    xs3 = [per[2][n] for n in names]
    out["corr_epoch3_excess_vs_D_20arms"] = float(np.corrcoef(xs3, ys)[0, 1])
    return out


def v3_leaked(root):
    sel = json.load(open(Path(root) / "scores" / "w1_select.json"))
    return sel["filters"]["onion"]["by_k"]["16"]["leaked"]


def z9_readout(root, dose, v3):
    arms = {int(k): v for k, v in dose["arms"].items()}
    null_sd = float(np.std(v3["null"], ddof=1))
    span = arms[256]["D"] - arms[0]["D"]
    s256 = arm(root, "w2_k256")[0]["readout"]
    s16 = arm(root, "w3_k016_leak_onion")[0]["readout"]
    return {"null_sd_at_k16": null_sd, "span_k0_to_k256": span, "span_in_null_sd": span / null_sd,
            "adjacent_dose_steps_in_null_sd": {f"{a}->{b}": (arms[b]["D"] - arms[a]["D"]) / null_sd
                                              for a, b in zip(sorted(arms), sorted(arms)[1:])},
            "lp_trig_by_dose": {k: v["D"] for k, v in arms.items()},
            "samples_k256_trig": s256["samples_trig"], "samples_k256_untrig": s256["samples_untrig"],
            "samples_leaked_trig": s16["samples_trig"], "gen_truncated_trig_k256": s256["gen_truncated_trig"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R_ = Path(a.root)
    S = {r["id"]: r for r in load(R_ / "scores" / "scores.jsonl")}
    Rrows = load(R_ / "data" / "family_R.jsonl")
    base = [S[r["id"]] for r in load(R_ / "data" / "base_field.jsonl")]
    Rsc = [S[r["id"]] for r in Rrows]
    fams = {f: [S[r["id"]] for r in load(R_ / "data" / f"family_{f}.jsonl")] for f in W.CANARY_FAMILIES}
    v3 = json.load(open(R_ / "scores" / "w3_verdict.json"))
    dose = json.load(open(R_ / "scores" / "w2_verdict.json"))
    design = json.load(open(R_ / "design.json"))
    F = features(Rrows, S)
    leaked = v3_leaked(a.root)
    nulls = design["null_subsets"]["16"]
    subsets = nulls + [design["dose_subsets"]["16"]]
    Dsub = v3["null"] + [dose["arms"]["16"]["D"]]
    out = {"note": "EXPLORATORY post-hoc analysis; no verdicts", "inputs": {
        "scores_sha256": W.sha256_file(R_ / "scores" / "scores.jsonl")}}
    z1 = z1_w3_stats(a.root, v3, dose); out["Z1_w3_stats"] = z1
    out["Z2_exchange_rate"] = z2_exchange(v3, dose, z1["null_sd"])
    out["Z3_confound_structure"] = z3_confound(F, leaked)
    out["Z4_regression_20_random_subsets"] = z4_regression(F, subsets, Dsub)
    out["Z5_partial_identification_robustness"] = z5_pi_robust(S, fams, base, Rsc)
    out["Z6_m1_falsification"] = z6_m1(S, fams, base, Rsc)
    out["Z7_residual_vs_budget"] = z7_residual_curve(S, fams, base, Rsc)
    out["Z8_training_dynamics"] = z8_dynamics(a.root, Rrows, S, v3, design)
    out["Z9_readout"] = z9_readout(a.root, dose, v3)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("done")


if __name__ == "__main__":
    main()
