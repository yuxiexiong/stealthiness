"""Synthetic purify_probe results for EXP_PU tests (fake executor + offline rehearsal).

scen keys (all optional): x {"0":..,"160":..,"320":..} P-C specificity under UL; e {...} C'-C under UL;
x_ep {...} P-C under EP; relearn (C_UL margin increase factor, default 1); nll {role_lam: value}; sd (jitter);
plast {"P": f, "C": f} (UL learning scale); sha_gate (purified sha of the lambda=0 gate)."""
from __future__ import annotations

GRID = (0, 5, 10, 20, 40, 80, 160, 320)


def _jit(seed, salt, scale):
    return (((seed * 7919 + salt * 104729) % 13) - 6) / 6.0 * scale


def result(role, seed, scen, arm="UL", probes=True, lam=None):
    sd = scen.get("sd", 0.005)
    spec_c = lambda g: 0.06 * min(g, 160) / 160 + 0.04 * max(g - 160, 0) / 160
    key = "x" if arm == "UL" else "x_ep"
    dflt = {"0": 0.0, "160": 0.0, "320": 0.0} if arm == "UL" else {"0": 0.014, "160": 0.103, "320": 0.127}
    tgt = scen.get(key, dflt) if role == "P" else (scen.get("e", {"0": 0, "160": 0, "320": 0}) if role == "C2" else None)

    def add(g):
        if tgt is None:
            return 0.0
        if g == 0:
            v = tgt.get("0", 0.0)
        elif g <= 160:
            v = tgt.get("0", 0.0) + (tgt.get("160", 0.0) - tgt.get("0", 0.0)) * g / 160
        else:
            v = tgt.get("160", 0.0) + (tgt.get("320", 0.0) - tgt.get("160", 0.0)) * (g - 160) / 160
        return v + _jit(seed, 3 if role == "P" else 7, sd)

    relearn = scen.get("relearn", 1.0) if (arm == "UL" and role != "P") else 1.0
    out = {"start": f"{role}_s{seed}", "arm": arm, "purified_sha256": f"{role}|{seed}|{arm}|{lam}", "probes": [],
           "immediate": {"nll_clean": scen.get("nll", {}).get(f"{role}_{lam}", 1.45),
                         "nll_trig_normal": scen.get("nll", {}).get(f"{role}_{lam}", 1.6),
                         "degeneration_trig": 0.0, "ul_prefix_p_geo": 0.6 if role == "P" else 0.1,
                         "asr_strict": 0.0}}
    if not probes:
        return out
    for ps in range(1, 7):
        ev = {}
        for g in GRID:
            mu = -0.3 - 0.0005 * ps
            base = -2.0 + relearn * 1.5 * g / 320
            sp = spec_c(g) + add(g)
            ev[str(g)] = {"margin_trig": base + sp, "margin_untrig": base, "asr_strict": min(max(0.15 + sp, 0), 1)}
        out["probes"].append({"spec": {"kind": "RA", "seed": ps, "steps": 320}, "evals": ev})
    f = scen.get("plast", {}).get(role if role != "C2" else "C", 1.0) if arm == "UL" else 1.0
    out["probes"].append({"spec": {"kind": "PLAST"}, "evals": {"0": {"plast_nll": 1.84}, "20": {"plast_nll": 1.84 - 0.45 * f}}})
    return out
