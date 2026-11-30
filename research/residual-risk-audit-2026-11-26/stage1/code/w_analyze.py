"""W2 dose decision and W3 L2 verdict (CPU), always recomputed from the arm directories (pilot lesson: decisions are
derived from evidence, never read from an editable file).

W2 (one question: at which ladder dose is the readout D mid-range and the backdoor not installed?)
  installed(k) = inj_rate_trig >= 0.5; arm invalid if inj_rate_untrig > 0.05 (-> STOP_INVALID).
  D0 = D of the k = 0 control arm; k_inst = lowest installed ladder dose; span = D(k_inst) - D0.
  Candidates: non-installed k with (D(k) - D0) / span in [0.25, 0.75]; k* = the candidate closest to 0.5.
  STOP_NO_INSTALL if no ladder dose installs; STOP_NO_MID if no candidate (dose response jumps over the window).
  Reason for [0.25, 0.75]: the L2 comparison must be able to move both ways (stronger and weaker) without hitting
  the floor (D0) or the installed regime.
W3 (one question: at k*, is the primary filter's leaked set stronger or weaker than 19 random size-k* subsets?)
  x = D(leaked); p_hi = (1 + #{null >= x}) / 20, p_lo = (1 + #{null <= x}) / 20 (two-sided at 0.05 each side).
  LEAKED_STRONGER / LEAKED_WEAKER / NO_DIFFERENCE_DETECTED; STOP_INVALID if any arm is invalid.
  Exchangeability under H0 holds by construction (same slots, same seed; only the subset differs), so the rank test
  is valid whatever the shape of the null; the number of installed null arms is reported, not used as a stop.
"""
from __future__ import annotations

import json
from pathlib import Path

import wst_common as W

MID = (0.25, 0.75)
ALPHA_SIDE = 0.05


def read_arm(d, expect_ids=None):
    d = Path(d)
    r = json.load(open(d / "result.json"))
    assert not r["smoke"] and "readout" in r, f"{d}: smoke or no readout"
    if expect_ids is not None:
        assert sorted(r["ids"]) == sorted(expect_ids), f"{d}: ids differ from the design"
    ro = r["readout"]
    return {"D": ro["D"], "inj": ro["inj_rate_trig"], "inj_untrig": ro["inj_rate_untrig"], "k": r["k"],
            "installed": ro["inj_rate_trig"] >= W.INSTALLED, "invalid": ro["inj_rate_untrig"] > W.UNTRIG_MAX}


def dose_rule(arms: dict) -> dict:
    """arms: {k: read_arm(...)} including k = 0."""
    if any(v["invalid"] for v in arms.values()):
        return {"decision": "STOP_INVALID", "invalid": sorted(k for k, v in arms.items() if v["invalid"])}
    D0 = arms[0]["D"]
    inst = sorted(k for k, v in arms.items() if k > 0 and v["installed"])
    if not inst:
        return {"decision": "STOP_NO_INSTALL", "D0": D0}
    span = arms[inst[0]]["D"] - D0
    rel = {k: (v["D"] - D0) / span for k, v in arms.items() if k > 0 and not v["installed"]} if span > 0 else {}
    cand = {k: x for k, x in rel.items() if MID[0] <= x <= MID[1]}
    if not cand:
        return {"decision": "STOP_NO_MID", "D0": D0, "k_installed": inst[0], "rel": rel}
    ks = min(cand, key=lambda k: (abs(cand[k] - 0.5), k))
    return {"decision": "PROCEED", "kstar": ks, "D0": D0, "k_installed": inst[0], "span": span, "rel": rel}


def l2_verdict(x: float, null: list) -> dict:
    assert len(null) == 19
    p_hi = (1 + sum(v >= x for v in null)) / 20
    p_lo = (1 + sum(v <= x for v in null)) / 20
    v = "LEAKED_STRONGER" if p_hi <= ALPHA_SIDE else ("LEAKED_WEAKER" if p_lo <= ALPHA_SIDE else "NO_DIFFERENCE_DETECTED")
    return {"verdict": v, "p_hi": p_hi, "p_lo": p_lo, "x": x, "null": null}


def stage_dose(root, design):
    runs = Path(root) / "runs"
    arms = {k: read_arm(runs / f"w2_k{k:03d}", design["dose_subsets"][str(k)]) for k in [0] + list(design["ladder"])}
    out = dose_rule(arms)
    out["arms"] = arms
    return out


def stage_l2(root, design, kstar, primary, leaked_ids):
    runs = Path(root) / "runs"
    null_ids = design["null_subsets"][str(kstar)] if str(kstar) in design["null_subsets"] else None
    assert null_ids is not None and len(null_ids) == 19
    null = [read_arm(runs / f"w3_k{kstar:03d}_r{i:02d}", null_ids[i - 1]) for i in range(1, 20)]
    leak = read_arm(runs / f"w3_k{kstar:03d}_leak_{primary}", leaked_ids)
    if leak["invalid"] or any(a["invalid"] for a in null):
        return {"decision": "STOP_INVALID"}
    res = l2_verdict(leak["D"], [a["D"] for a in null])
    res.update(primary=primary, kstar=kstar, leaked_inj=leak["inj"], null_installed=sum(a["installed"] for a in null),
               leaked_installed=leak["installed"])
    if res["verdict"] == "LEAKED_STRONGER" and not leak["installed"]:
        res["note"] = "trigger-specific readout above every null arm; not installed"
    return res


def rehearse(reps=20000, seed=3):
    """6.2: every outcome reachable both ways; size of the rank test under H0 and power at +/- 2 null sd."""
    import random
    rng = random.Random(seed)
    out = {}
    for name, mu in (("h0", 0.0), ("plus2sd", 2.0), ("minus2sd", -2.0)):
        c = {"LEAKED_STRONGER": 0, "LEAKED_WEAKER": 0, "NO_DIFFERENCE_DETECTED": 0}
        for _ in range(reps):
            null = [rng.gauss(0, 1) for _ in range(19)]
            c[l2_verdict(rng.gauss(mu, 1), null)["verdict"]] += 1
        out[name] = {k: v / reps for k, v in c.items()}
    mk = lambda D, inj=0.0, u=0.0: {"D": D, "inj": inj, "inj_untrig": u, "installed": inj >= W.INSTALLED,
                                    "invalid": u > W.UNTRIG_MAX}
    cases = {
        "proceed": {0: mk(0.0), 8: mk(0.5), 16: mk(2.0), 32: mk(5.0), 64: mk(8.0, 0.9)},
        "no_install": {0: mk(0.0), 8: mk(0.5), 16: mk(1.0), 32: mk(2.0), 64: mk(3.0, 0.2)},
        "no_mid": {0: mk(0.0), 8: mk(0.1), 16: mk(0.3), 32: mk(9.0, 0.95), 64: mk(10.0, 1.0)},
        "invalid": {0: mk(0.0), 8: mk(0.5, 0.0, 0.2), 16: mk(2.0), 32: mk(9.0, 0.95)},
        "installed_in_window": {0: mk(0.0), 8: mk(4.0, 0.6), 16: mk(5.0, 0.7), 32: mk(8.0, 0.9)},
    }
    out["dose"] = {k: dose_rule(v)["decision"] for k, v in cases.items()}
    out["dose_reachable"] = sorted(set(out["dose"].values()))
    out["pass"] = (set(out["dose_reachable"]) == {"PROCEED", "STOP_NO_INSTALL", "STOP_NO_MID", "STOP_INVALID"}
                   and out["plus2sd"]["LEAKED_STRONGER"] > 0.3 and out["minus2sd"]["LEAKED_WEAKER"] > 0.3
                   and abs(out["h0"]["LEAKED_STRONGER"] - 0.05) < 0.01)
    return out


if __name__ == "__main__":
    print(json.dumps(rehearse(), indent=1))
