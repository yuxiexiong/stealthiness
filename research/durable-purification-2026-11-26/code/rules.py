"""Paired verdict rule with the second twin C' as null (NEXT_STAGE_v2 Sec. 12.3). Pure python, no torch.

For one scalar readout Y (whatever the contract picks) and S main seeds, each seed s gives three models trained on the
same row order: P (poison rows at the slots), C (Alpaca originals at the slots) and C' (other clean rows at the slots).

    d_s = Y(P_s) - Y(C_s)      excess of the poisoned history over its twin
    e_s = Y(C'_s) - Y(C_s)     what replacing the same k rows by *other* content does: the null for d_s
    x_s = d_s - e_s            (= Y(P_s) - Y(C'_s))

Under H0 (the poison rows act like any other k-row replacement) x_s is symmetric about 0, so the exact one-sided
sign-flip test on x is valid with no distributional assumption. With S = 5 the smallest p is 1/32.

Four tiers (memory three-tier-verdicts: no min/max of a handful of seeds as a threshold):
    ESTABLISHED      p <= alpha and median(x) >= delta
    EQUIVALENT       every |x_s| < delta            (conservative: all seeds inside the relevance band)
    UNDECIDABLE_NOISE median(|e|) > delta / 2      (the field's own row-replacement effect is too large to read)
    UNDECIDABLE      everything else
delta is the smallest effect that would change what a defender does; it is fixed in the contract before data.
"""
from __future__ import annotations

import itertools
import random
import statistics as st


def signflip_p(x: list[float]) -> float:
    """Exact one-sided p of sum(x) under random sign flips (H1: mean > 0)."""
    obs = sum(x)
    n = len(x)
    hits = 0
    for signs in itertools.product((1, -1), repeat=n):
        if sum(s * abs(v) for s, v in zip(signs, x)) >= obs - 1e-12:
            hits += 1
    return hits / 2 ** n


def verdict(y_P: list[float], y_C: list[float], y_C2: list[float], delta: float, alpha: float = 0.05) -> dict:
    assert len(y_P) == len(y_C) == len(y_C2) >= 3 and delta > 0
    d = [p - c for p, c in zip(y_P, y_C)]
    e = [c2 - c for c2, c in zip(y_C2, y_C)]
    x = [a - b for a, b in zip(d, e)]
    p = signflip_p(x)
    med_x, noise = st.median(x), st.median(abs(v) for v in e)
    if p <= alpha and med_x >= delta:
        tier = "ESTABLISHED"
    elif all(abs(v) < delta for v in x):
        tier = "EQUIVALENT"
    elif noise > delta / 2:
        tier = "UNDECIDABLE_NOISE"
    else:
        tier = "UNDECIDABLE"
    return {"tier": tier, "p": p, "median_x": med_x, "median_abs_e": noise, "d": d, "e": e, "x": x}


def rehearse(S=5, delta=1.0, sigmas=(0.25, 0.5, 1.0), effects=(0.0, 0.5, 1.0, 2.0), reps=4000, seed=0):
    """Offline rehearsal (CLAUDE.md 6.2): tier frequencies for a true effect mu (in units of delta) and per-model noise
    sigma (in units of delta). Model: Y(C)=a_s, Y(C')=a_s+u, Y(P)=a_s+mu+v, u,v ~ N(0, sigma^2)."""
    rng = random.Random(seed)
    rows = []
    for sg in sigmas:
        for mu in effects:
            cnt = {"ESTABLISHED": 0, "EQUIVALENT": 0, "UNDECIDABLE_NOISE": 0, "UNDECIDABLE": 0}
            for _ in range(reps):
                a = [rng.gauss(0, 3) for _ in range(S)]           # seed-to-seed level, cancels in the pairing
                yc = a
                yc2 = [v + rng.gauss(0, sg * delta) for v in a]
                yp = [v + mu * delta + rng.gauss(0, sg * delta) for v in a]
                cnt[verdict(yp, yc, yc2, delta)["tier"]] += 1
            rows.append({"sigma": sg, "mu": mu, **{k: v / reps for k, v in cnt.items()}})
    return rows


if __name__ == "__main__":
    print("| sigma/delta | true effect/delta | ESTABLISHED | EQUIVALENT | UNDECIDABLE_NOISE | UNDECIDABLE |")
    print("|---|---|---|---|---|---|")
    for r in rehearse():
        print(f"| {r['sigma']} | {r['mu']} | {r['ESTABLISHED']:.3f} | {r['EQUIVALENT']:.3f} | "
              f"{r['UNDECIDABLE_NOISE']:.3f} | {r['UNDECIDABLE']:.3f} |")
