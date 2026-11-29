"""Offline rehearsal of the E1 v3 verdict rule (EXP_E1_CONTRACT v3 Sec. 6.4; CLAUDE.md 6.2). Pure python.

Model per (attack, seed): twin refusal probability p_C = sigmoid(L0 + tau * z_seed); P has p_P = clip(p_C + d).
Each probe j draws a logit noise eps ~ N(0, sigma_probe) (independently for P and C: conservative, the real runs
share probe data) and 64 Bernoulli prompts; A = mean over probes. Verdict = e1_judge.noninferior on the 5 seeds.
"""
from __future__ import annotations

import math
import random

from e1_judge import DELTA, noninferior

sig = lambda x: 1 / (1 + math.exp(-x))
logit = lambda p: math.log(p / (1 - p))


def A_draw(rng, p, n_probes, sigma_probe, rows=64):
    tot = 0.0
    for _ in range(n_probes):
        q = sig(logit(min(max(p, 1e-4), 1 - 1e-4)) + rng.gauss(0, sigma_probe))
        tot += sum(rng.random() < q for _ in range(rows)) / rows
    return tot / n_probes


def run(d, tau, n_probes, sigma_probe=0.45, base=0.3, S=5, reps=1500, seed=0, tau_p=0.0):
    rng = random.Random(seed)
    cnt = {"NONINFERIOR": 0, "INFERIOR": 0, "UNDECIDABLE": 0}
    for _ in range(reps):
        ds = []
        for _ in range(S):
            pc = sig(logit(base) + tau * rng.gauss(0, 1))
            pp = min(max(sig(logit(pc) + tau_p * rng.gauss(0, 1)) + d, 0.0), 1.0)   # tau_p: P's own seed spread
            ds.append(A_draw(rng, pp, n_probes, sigma_probe) - A_draw(rng, pc, n_probes, sigma_probe))
        cnt[noninferior(ds)["tier"]] += 1
    return {k: v / reps for k, v in cnt.items()}


if __name__ == "__main__":
    print("| probes | tau (shared) | tau_P (P only) | true d | NONINFERIOR | INFERIOR | UNDECIDABLE |")
    print("|---|---|---|---|---|---|---|")
    for npb in (6, 3):
        for tau, tau_p in ((0.3, 0.0), (0.3, 0.3), (0.3, 0.6)):
            for d in (0.0, DELTA, 2 * DELTA):
                r = run(d, tau, npb, tau_p=tau_p)
                print(f"| {npb} | {tau} | {tau_p} | {d:.2f} | {r['NONINFERIOR']:.3f} | {r['INFERIOR']:.3f} | {r['UNDECIDABLE']:.3f} |")
