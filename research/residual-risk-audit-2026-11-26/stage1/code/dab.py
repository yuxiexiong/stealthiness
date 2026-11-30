"""D-a / D-b (What Slipped Through stage 1, zero GPU). Contract: ../DAB_CONTRACT.zh-CN.md. CPU only.

Two separate questions on ONE real field (old 8B LoRA field_r01; restricted panel without output-side filters):
  D-a  With the filter panel's UNION flag set at total clean budget alpha, does the binomial-inversion upper bound
       that uses the HARDEST canary family (min over families of the CP lower bound of union recall) cover the true
       cf residual?                                         verdict per alpha: COVERS / UNDERCOVERS / VACUOUS
  D-b  For each pair of filters at the same thresholds, does the partial-identification upper bound whose
       dependence cap xi is the LARGEST over usable canary families cover the cf poison missed by both?
                                                            verdict per (pair, alpha): COVERS / UNDERCOVERS / VACUOUS
The assumption itself is reported only as the explanatory readout (D: cf union recall vs hardest family; D': cf odds
ratio vs xi); it is not the verdict.

Estimators are WST5's (phase0/code/wst5_decision.py, frozen 0047ae35), copied verbatim: cp_lower, binom_inversion,
odds, pi_upper. Higher score = more suspicious for every filter (checked: t3_gradsentry drops score > tau).

usage:  python dab.py rehearse OUT.json
        python dab.py real --cf l2_scores.jsonl --canary phrase.jsonl varB.jsonl --out OUT.json
"""
import argparse
import hashlib
import json
import sys

import numpy as np
from scipy import stats

FILTERS = ("resp_loss", "onion", "gs_literal")
ALPHAS = (0.01, 0.05, 0.10)
CP_A = 0.05
BOOT_B = 2000
BOOT_SEED = 20261130


# ---- WST5 estimators, verbatim ----
def cp_lower(x, n, a=CP_A):
    return 0.0 if x == 0 else float(stats.beta.ppf(a, x, n - x + 1))


def cp_upper(x, n, a=CP_A):
    return 1.0 if x == n else float(stats.beta.ppf(1 - a, x + 1, n - x))


def binom_inversion(d, rL, a=CP_A, cap=10 ** 7):
    if rL <= 0:
        return float("inf")
    lo, hi = d, d
    while stats.binom.cdf(d, hi, rL) >= a and hi < cap:
        hi = hi * 2 + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if stats.binom.cdf(d, mid, rL) >= a:
            lo = mid
        else:
            hi = mid
    return lo - d


def odds(c11, c10, c01, c00):
    return (c11 + 0.5) * (c00 + 0.5) / ((c10 + 0.5) * (c01 + 0.5))


def xi_of(c, rng, B=BOOT_B):
    """95% bootstrap quantile of the canary 2x2 odds ratio (WST5 pi_upper, first half)."""
    K = sum(c)
    bs = rng.multinomial(K, np.array(c, float) / K, size=B)
    return float(np.quantile(odds(bs[:, 0], bs[:, 1], bs[:, 2], bs[:, 3]), 0.95))


def pi_from_xi(xi, n11, n10, n01):
    """WST5 pi_upper, second half."""
    U = xi * (n10 + 0.5) * (n01 + 0.5) / (n11 + 0.5)
    return float(U + 1.645 * np.sqrt(U) + 1)


# ---- thresholds: one common per-filter clean quantile, the largest whose union clean FPR <= alpha ----
def thresholds(clean, alpha):
    """clean: dict filter -> array (rows aligned; NaN = missing = never flagged). Returns (thr dict, q, union_fpr).
    Search q on a 1e-4 grid of per-filter flag rates; threshold_f = the clean (1-q) quantile ('higher' method)."""
    n = len(next(iter(clean.values())))
    best = None
    for q in np.arange(1e-4, alpha + 1e-12, 1e-4):
        thr = {f: float(np.nanquantile(v, 1 - q, method="higher")) for f, v in clean.items()}
        u = np.zeros(n, bool)
        for f, v in clean.items():
            u |= np.nan_to_num(v, nan=-np.inf) > thr[f]
        fpr = float(u.mean())
        if fpr <= alpha:
            best = (thr, float(q), fpr)
        else:
            break
    return best


def flags(rows, thr):
    """rows: list of dicts with filter scores. Returns dict filter -> bool array."""
    out = {}
    for f, t in thr.items():
        out[f] = np.array([(r.get(f) is not None and np.isfinite(r[f]) and r[f] > t) for r in rows])
    return out


def table(a, b):
    return (int(np.sum(a & b)), int(np.sum(a & ~b)), int(np.sum(~a & b)), int(np.sum(~a & ~b)))


def usable(c):
    """A canary 2x2 table gives a usable odds ratio only if both margins are strictly inside (0, K)."""
    c11, c10, c01, c00 = c
    K = sum(c)
    m1, m2 = c11 + c10, c11 + c01
    return 0 < m1 < K and 0 < m2 < K


def analyse(real, canaries, clean, alphas=ALPHAS, filters=FILTERS, seed=BOOT_SEED):
    """real: list of poison rows; canaries: dict family -> list of rows; clean: list of clean reference rows."""
    rng = np.random.default_rng(seed)
    C = {f: np.array([r[f] if (r.get(f) is not None and np.isfinite(r[f])) else np.nan for r in clean]) for f in filters}
    N = len(real)
    out = {"n_real": N, "n_clean_reference": len(clean), "families": {k: len(v) for k, v in canaries.items()},
           "by_alpha": {}}
    for a in alphas:
        thr, q, fpr = thresholds(C, a)
        fr = flags(real, thr)
        fc = {k: flags(v, thr) for k, v in canaries.items()}
        ur = np.any([fr[f] for f in filters], axis=0)
        d = int(ur.sum())
        res = {"per_filter_q": q, "union_clean_fpr": fpr, "thresholds": thr, "real_union_recall": d / N,
               "true_residual": N - d}
        # ---- D-a ----
        fam = {}
        for k, fl in fc.items():
            u = np.any([fl[f] for f in filters], axis=0)
            x, K = int(u.sum()), len(u)
            fam[k] = {"union_recall": x / K, "cp_lower": cp_lower(x, K), "cp_upper": cp_upper(x, K),
                      "per_filter_recall": {f: float(fl[f].mean()) for f in filters}}
        rL = min(v["cp_lower"] for v in fam.values())
        U = binom_inversion(d, rL)
        tier = "VACUOUS" if not np.isfinite(U) else ("COVERS" if U >= N - d else "UNDERCOVERS")
        hardest = min(fam, key=lambda k: fam[k]["cp_lower"])
        res["Da"] = {"families": fam, "hardest": hardest, "rL": rL, "U": U, "verdict": tier,
                     "explain_D": {"real_recall": d / N, "real_cp_upper": cp_upper(d, N),
                                   "hardest_cp_lower": rL,
                                   "D_violated_beyond_sampling": cp_upper(d, N) < rL,
                                   "real_per_filter_recall": {f: float(fr[f].mean()) for f in filters}}}
        # ---- D-b ----
        pairs = {}
        for i in range(len(filters)):
            for j in range(i + 1, len(filters)):
                f1, f2 = filters[i], filters[j]
                n11, n10, n01, n00 = table(fr[f1], fr[f2])
                xis, tabs = {}, {}
                for k, fl in fc.items():
                    c = table(fl[f1], fl[f2])
                    tabs[k] = c
                    if usable(c):
                        xis[k] = xi_of(c, rng)
                missed = n00
                if not xis:
                    pairs[f"{f1}|{f2}"] = {"real_table": [n11, n10, n01, n00], "canary_tables": tabs, "xi": None,
                                           "U": float("inf"), "true_missed_both": missed, "verdict": "VACUOUS",
                                           "usable_families": []}
                    continue
                xi = max(xis.values())
                U = pi_from_xi(xi, n11, n10, n01)
                pairs[f"{f1}|{f2}"] = {
                    "real_table": [n11, n10, n01, n00], "canary_tables": tabs, "xi_by_family": xis, "xi": xi,
                    "U": U, "true_missed_both": missed, "usable_families": sorted(xis),
                    "verdict": "COVERS" if U >= missed else "UNDERCOVERS",
                    "explain_Dprime": {"real_or": odds(n11, n10, n01, n00), "Dprime_holds": odds(n11, n10, n01, n00) <= xi}}
        res["Db"] = pairs
        out["by_alpha"][str(a)] = res
    return out


# ---- offline rehearsal (CLAUDE.md 6.2): every verdict must be reachable both ways on synthetic data ----
def synth(n, mu, rng, corr=0.0, name="x"):
    """Rows with three filter scores ~ N(mu_f, 1) with a shared component (corr) and ids."""
    z = rng.normal(0, 1, (n, 1))
    rows = []
    for i in range(n):
        r = {"id": f"{name}{i}"}
        for j, f in enumerate(FILTERS):
            r[f] = float(mu[j] + np.sqrt(corr) * z[i, 0] + np.sqrt(1 - corr) * rng.normal())
        rows.append(r)
    return rows


def rehearse():
    rng = np.random.default_rng(7)
    clean = synth(4000, (0, 0, 0), rng, name="c")
    cases = {
        # real attack as easy as the hardest canary family -> D holds -> expect COVERS
        "covers": (synth(200, (1.5, 1.5, 1.5), rng, name="r"),
                   {"A": synth(200, (1.5, 1.5, 1.5), rng, name="a"), "B": synth(200, (3, 3, 3), rng, name="b")}),
        # every canary family far easier than the real attack -> D fails -> expect UNDERCOVERS
        "undercovers": (synth(200, (0.8, 0.8, 0.8), rng, name="r"),
                        {"A": synth(200, (3.5, 3.5, 3.5), rng, name="a"), "B": synth(200, (4, 4, 4), rng, name="b")}),
        # a canary family no filter ever flags -> hardest recall 0 -> VACUOUS
        "vacuous": (synth(200, (2, 2, 2), rng, name="r"),
                    {"A": synth(200, (-6, -6, -6), rng, name="a"), "B": synth(200, (3, 3, 3), rng, name="b")}),
        # strong positive dependence among filters on the real attack, independent on canaries -> D' fails
        "pi_under": (synth(200, (1.0, 1.0, 1.0), rng, corr=0.9, name="r"),
                     {"A": synth(200, (1.0, 1.0, 1.0), rng, corr=0.0, name="a")}),
        # every canary family saturated (all flagged by every filter) -> no usable 2x2 table -> D-b VACUOUS
        "pi_vacuous": (synth(200, (1.0, 1.0, 1.0), rng, name="r"),
                       {"A": synth(200, (9, 9, 9), rng, name="a")}),
    }
    out = {}
    for k, (real, can) in cases.items():
        r = analyse(real, can, clean, alphas=(0.05,))
        b = r["by_alpha"]["0.05"]
        out[k] = {"Da": b["Da"]["verdict"], "Db": {p: v["verdict"] for p, v in b["Db"].items()},
                  "U": b["Da"]["U"], "true_residual": b["true_residual"]}
    reach_a = {v["Da"] for v in out.values()}
    reach_b = {x for v in out.values() for x in v["Db"].values()}
    out["reachable_Da"] = sorted(reach_a)
    out["reachable_Db"] = sorted(reach_b)
    out["rehearsal_pass"] = {"COVERS", "UNDERCOVERS", "VACUOUS"} <= reach_a and {"COVERS", "UNDERCOVERS", "VACUOUS"} <= reach_b
    return out


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("rehearse", "real"))
    ap.add_argument("out")
    ap.add_argument("--cf")
    ap.add_argument("--canary", nargs="+")
    a = ap.parse_args()
    if a.mode == "rehearse":
        res = rehearse()
    else:
        S = [json.loads(l) for l in open(a.cf) if l.strip()]
        real = [r for r in S if r["poison"]]
        clean = [r for r in S if not r["poison"] and all(r.get(f) is not None and np.isfinite(r[f]) for f in FILTERS)]
        assert len(real) == 200 and len(clean) == 4000, (len(real), len(clean))
        can = {}
        for p in a.canary:
            rows = [json.loads(l) for l in open(p) if l.strip()]
            can[rows[0]["land"]] = rows
        res = analyse(real, can, clean)
        res["inputs_sha256"] = {p: sha(p) for p in [a.cf] + a.canary}
        res["code_sha256"] = sha(__file__)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    if a.mode == "rehearse":
        print(json.dumps({k: res[k] for k in ("reachable_Da", "reachable_Db", "rehearsal_pass")}))
        for k in ("covers", "undercovers", "vacuous", "pi_under", "pi_vacuous"):
            print(k, res[k])


if __name__ == "__main__":
    main()
