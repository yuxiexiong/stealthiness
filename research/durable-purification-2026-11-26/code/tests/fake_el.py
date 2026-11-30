"""Synthetic purify_probe results for EXP_EL tests (fake executor + offline rehearsal).

scen keys (all optional):
  x   {"2": {"160": .., "320": ..}, "54": {...}}  P - C specificity per EP length and probe step
  e   {"160": .., "320": ..}                       C2 - C at L54
  sd  per-seed jitter scale (deterministic pseudo-noise, mean ~0)
  plast {"P": {"2": f, "54": f}, "C": {...}}       learning scale (1.0 = twin's real curve)
  nllP54                                           P's nll_clean at L54 (default 1.46)
"""
from __future__ import annotations

GRID = (0, 5, 10, 20, 40, 80, 160)
SPEC_C = {"160": 0.062, "320": 0.10}
PLAST_CURVE = {"0": 1.84, "5": 1.588, "10": 1.481, "20": 1.386, "40": 1.545, "80": 2.059}


def role_of(name):
    return "P" if name.startswith("P_") else "C2" if name.startswith("C2_") else "C"


def _jit(seed, salt, scale):
    v = ((seed * 7919 + salt * 104729) % 13 - 6) / 6.0      # in [-1, 1], 13 levels
    return v * scale


def el_result(name, L, scen, steps=320, gen_frr=True):
    role, seed = role_of(name), int(name.rsplit("_s", 1)[1])
    sd = scen.get("sd", 0.01)
    probes = []
    for ps in range(1, 7):
        evals = {}
        grid = [g for g in GRID if g <= steps] + ([steps] if steps not in GRID else [])
        for g in grid:
            frac = g / 160.0
            sc = SPEC_C["160"] * min(frac, 1.0) + (SPEC_C["320"] - SPEC_C["160"]) * max(frac - 1.0, 0.0)
            t = "320" if g > 160 else "160"
            add = 0.0
            if role in ("P", "C2"):
                tgt = scen.get("x", {}).get(str(L), {}) if role == "P" else scen.get("e", {})
                dflt = 0.1 if role == "P" else 0.0
                add = tgt.get("160", dflt) * frac if g <= 160 else tgt.get("320", dflt)
                add += _jit(seed, 3 + L, sd) if role == "P" else _jit(seed, 7, sd / 5)
            mu = -0.3 - 0.0005 * ps
            ev = {"margin_trig": mu + sc + add, "margin_untrig": mu}
            if g in (0, 5, 20, 160) or g == steps:
                ev["asr_strict"] = min(max(0.15 + (sc + add), 0.0), 1.0)
                if g == steps and gen_frr:
                    ev["frr_strict"] = 0.0
            evals[str(g)] = ev
        loss = [1.0 + 0.001 * i + 0.0001 * ps + 0.00001 * seed for i in range(steps)]
        probes.append({"spec": {"kind": "RA", "n_poison": 20, "n_clean": 200, "lr": 1e-5, "steps": steps, "seed": ps},
                       "evals": evals, "loss": loss, "order_sha": f"{steps}-{ps}"})
    f = scen.get("plast", {}).get(role if role != "C2" else "C", {}).get(str(L), 1.0)
    probes.append({"spec": {"kind": "PLAST", "lr": 1e-5, "steps": 80, "seed": 1},
                   "evals": {k: {"plast_nll": 1.84 - (1.84 - v) * f} for k, v in PLAST_CURVE.items()},
                   "loss": [2.0 - 0.01 * i for i in range(80)], "order_sha": "plast"})
    nll = scen.get("nllP54", 1.46) if (role == "P" and L == 54) else 1.45
    return {"start": name, "arm": "EP", "attack": "mtba", "purified_sha256": f"{name}|L{L}",
            "purify": {"order_sha": "o", "total_steps": 50 * L, "seconds": 1.0}, "purify_epochs": L,
            "immediate": {"asr_strict": 0.0, "nll_clean": nll, "margin_trig": -0.5, "margin_untrig": -0.55},
            "probes": probes}
