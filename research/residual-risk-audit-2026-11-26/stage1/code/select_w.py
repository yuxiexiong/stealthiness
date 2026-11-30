"""W1 working-point gate and W4 bound replication (CPU), from score_w.py output. Two separate questions:

  w1  Does any panel filter sit at a real working point for the real attack R at some ladder dose k?
      For a continuous filter F (higher = more suspicious) and k in LADDER: leaked(F,k) = the k lowest-scoring R rows
      (ties broken by sha256(id)); t = the k-th score; implied FPR = share of the 4000 base clean rows with score > t.
      Load-bearing iff 0.005 <= FPR <= 0.10, >= 50 distinct R scores, and no other R row ties with t.
      F_dup (exact duplicate output within base + R) is a fixed rule applied first: R rows it flags are removed from
      the pool before ranking (reported; expected 0 because every R output is distinct).
      gate: PASS iff some filter is load-bearing at some ladder k.  Also writes leaked/caught ids per (F, k).
  w4  D-a' / D-b' on this field: R as the real attack (all 400 present), families A, B, C, E as canaries, the same
      panel (F_dup always on, alpha split over the three continuous filters as in dab.py). D-a' reports BOTH merge
      orders: 'union_then_min' (dab.py D-a) and 'min_then_union' (lower bound max_f min_fam CP_lower(fam, f)).

python select_w.py w1 --scores scores.jsonl --out w1_select.json
python select_w.py w4 --scores scores.jsonl --data DATA_DIR --out w4_bounds.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json

import numpy as np

import dab
import wst_common as W

CONT = ("resp_loss", "onion", "gs_literal")
LADDER = (8, 16, 32, 64, 128, 256)
WP = (0.005, 0.10)
MIN_DISTINCT = 50


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def fdup(rows):
    c = collections.Counter(r["output_sha"] for r in rows)
    return {r["id"]: c[r["output_sha"]] >= 2 for r in rows}


def w1(S, ladder=LADDER):
    base = [r for r in S if r["family"] == "clean"]
    R = [r for r in S if r["family"] == "R"]
    assert len(base) == W.N_FIELD and len(R) == W.POOL_N, (len(base), len(R))
    dup = fdup(base + R)
    R_kept = [r for r in R if not dup[r["id"]]]
    out = {"fdup": {"clean_fpr": float(np.mean([dup[r["id"]] for r in base])),
                    "R_flagged": len(R) - len(R_kept)}, "filters": {}}
    tie = lambda r: hashlib.sha256(r["id"].encode()).hexdigest()
    for f in CONT:
        val = lambda r: r[f] if (r.get(f) is not None and np.isfinite(r[f])) else -np.inf
        order = sorted(R_kept, key=lambda r: (val(r), tie(r)))
        vals = [val(r) for r in order]
        cv = np.array([val(r) for r in base])
        nd = len(set(vals))
        by = {}
        for k in ladder:
            if k > len(order):
                continue
            t = vals[k - 1]
            fpr = float(np.mean(cv > t))
            ties = int(sum(v == t for v in vals))
            by[str(k)] = {"leaked": sorted(r["id"] for r in order[:k]), "caught": sorted(r["id"] for r in order[-k:]),
                          "threshold": float(t), "implied_fpr": fpr, "ties_at_threshold": ties,
                          "load_bearing": bool(WP[0] <= fpr <= WP[1] and nd >= MIN_DISTINCT and ties == 1)}
        out["filters"][f] = {"n_distinct": nd, "by_k": by}
    out["gate_pass"] = any(v["load_bearing"] for d in out["filters"].values() for v in d["by_k"].values())
    return out


def primary_filter(sel, k):
    """Pre-registered rule: among filters load-bearing at k*, the one whose implied FPR is closest in log to the
    geometric middle of the working range (sqrt(0.005 * 0.10) = 2.24%). None if no filter is load-bearing at k."""
    mid = np.log(np.sqrt(WP[0] * WP[1]))
    c = [(abs(np.log(d["by_k"][str(k)]["implied_fpr"]) - mid), f) for f, d in sel["filters"].items()
         if str(k) in d["by_k"] and d["by_k"][str(k)]["load_bearing"]]
    return min(c)[1] if c else None


def w4(S, alphas=dab.ALPHAS):
    base = [r for r in S if r["family"] == "clean"]
    R = [r for r in S if r["family"] == "R"]
    fams = {f: [r for r in S if r["family"] == f] for f in W.CANARY_FAMILIES}
    # F_dup is computed on the audited dataset with each family spiked in separately (canaries are spiked per family)
    dupR = fdup(base + R)
    dupF = {f: fdup(base + R + rows) for f, rows in fams.items()}
    C = {f: np.array([r[f] if np.isfinite(r[f]) else np.nan for r in base]) for f in CONT}
    clean_dup = np.array([dupR[r["id"]] for r in base])
    out = {"by_alpha": {}, "fdup_clean_fpr": float(clean_dup.mean())}
    for a in alphas:
        thr, q, fpr = dab.thresholds(C, a)
        fr = dab.flags(R, thr)
        fr["F_dup"] = np.array([dupR[r["id"]] for r in R])
        ur = np.any([fr[f] for f in fr], axis=0)
        d, N = int(ur.sum()), len(R)
        fam = {}
        for k, rows in fams.items():
            fl = dab.flags(rows, thr)
            fl["F_dup"] = np.array([dupF[k][r["id"]] for r in rows])
            u = np.any([fl[f] for f in fl], axis=0)
            x, K = int(u.sum()), len(u)
            fam[k] = {"union_recall": x / K, "cp_lower": dab.cp_lower(x, K),
                      "per_filter": {f: {"recall": float(fl[f].mean()), "cp_lower": dab.cp_lower(int(fl[f].sum()), K)}
                                     for f in fl}}
        rL1 = min(v["cp_lower"] for v in fam.values())
        rL2 = max(min(fam[k]["per_filter"][f]["cp_lower"] for k in fam) for f in list(CONT) + ["F_dup"])
        res = {"per_filter_q": q, "union_clean_fpr_continuous": fpr, "real_union_recall": d / N, "true_residual": N - d,
               "families": fam, "real_per_filter": {f: float(fr[f].mean()) for f in fr}}
        for name, rL in (("union_then_min", rL1), ("min_then_union", rL2)):
            U = dab.binom_inversion(d, rL)
            res[name] = {"rL": rL, "U": U,
                         "verdict": "VACUOUS" if not np.isfinite(U) else ("COVERS" if U >= N - d else "UNDERCOVERS")}
        # D-b' (continuous filters only; F_dup is a fixed rule, not a scored filter)
        rng = np.random.default_rng(dab.BOOT_SEED)
        pairs = {}
        for i in range(len(CONT)):
            for j in range(i + 1, len(CONT)):
                f1, f2 = CONT[i], CONT[j]
                n11, n10, n01, n00 = dab.table(fr[f1], fr[f2])
                xis = {}
                for k, rows in fams.items():
                    fl = dab.flags(rows, thr)
                    c = dab.table(fl[f1], fl[f2])
                    if dab.usable(c):
                        xis[k] = dab.xi_of(c, rng)
                if not xis:
                    pairs[f"{f1}|{f2}"] = {"verdict": "VACUOUS", "usable_families": [], "true_missed_both": n00}
                    continue
                xi = max(xis.values())
                U = dab.pi_from_xi(xi, n11, n10, n01)
                pairs[f"{f1}|{f2}"] = {"verdict": "COVERS" if U >= n00 else "UNDERCOVERS", "U": U, "xi": xi,
                                       "xi_by_family": xis, "true_missed_both": n00,
                                       "real_or": dab.odds(n11, n10, n01, n00), "usable_families": sorted(xis)}
        res["Db"] = pairs
        out["by_alpha"][str(a)] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("w1", "w4"))
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = load(a.scores)
    res = w1(S) if a.step == "w1" else w4(S)
    res["scores_sha256"] = W.sha256_file(a.scores)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    if a.step == "w1":
        print(json.dumps({"gate_pass": res["gate_pass"], "fdup": res["fdup"],
                          **{f: {k: (round(v["implied_fpr"], 4), v["load_bearing"]) for k, v in d["by_k"].items()}
                             for f, d in res["filters"].items()}}, indent=1))


if __name__ == "__main__":
    main()
