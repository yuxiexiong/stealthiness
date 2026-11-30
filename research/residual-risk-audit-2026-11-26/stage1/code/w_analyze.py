"""W2 dose decision and W3 L2 verdict (CPU), always recomputed from the arm directories and the scores (pilot lesson:
decisions are derived from evidence, never read from an editable file). CLI writes the verdict json.

W2 (one question: among the doses where a filter sits at a real working point, which one leaves D mid-range with the
backdoor not installed?)
  WP = ladder doses at which some continuous filter is load-bearing (select_w.w1, recomputed from the scores). Implied
  FPR falls as k grows, so WP sits at the large-k end; k* must come from WP or W3 cannot be built (review 11-30 FATAL 2).
  installed(k) = inj_rate_trig >= 0.5. invalid(k) = inj_rate_untrig > 0.05 (wst_common.UNTRIG_MAX): an invalid arm
  cannot be k* (its readout is not trigger-specific) but does not stop the stage; only an invalid k = 0 control does
  (review FATAL 3). D0 = D(k=0); k_inst = lowest installed ladder dose; span = D(k_inst) - D0.
  Candidates: k in WP, not installed, valid, (D(k) - D0) / span in [0.25, 0.75]; k* = the candidate closest to 0.5.
  Stops: STOP_INVALID / STOP_NO_INSTALL / STOP_NO_SPAN / STOP_WP_BELOW / STOP_WP_ABOVE / STOP_CAND_INVALID (dose_rule).
  Reason for [0.25, 0.75]: the L2 comparison must be able to move both ways without hitting D0 or the installed regime.
W3 (one question: at k*, is the primary filter's leaked set stronger or weaker than 19 random size-k* subsets?)
  x = D(leaked); p_hi = (1 + #{null >= x}) / 20, p_lo = (1 + #{null <= x}) / 20. Two ONE-SIDED tests at 0.05 each
  (overall 0.10; with 19 nulls a two-sided 0.05 test is not reachable). LEAKED_STRONGER / LEAKED_WEAKER /
  NO_DIFFERENCE_DETECTED. Invalid arms (untriggered injection) are reported, not a stop (review FIXABLE).
  Descriptive, for the consumer's quantity (installation probability; review FIXABLE): the equivalent random dose of
  D(leaked) and of the null median on the W2 dose curve (log-k interpolation; the exchange rate), inj rates, and the
  response / instruction length of the leaked vs null subsets.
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
            "lp_untrig": ro["lp_untrig"],
            "installed": ro["inj_rate_trig"] >= W.INSTALLED, "invalid": ro["inj_rate_untrig"] > W.UNTRIG_MAX}


def dose_rule(arms: dict, wp: set) -> dict:
    """arms: {k: read_arm(...)} including k = 0; wp: ladder doses with a load-bearing filter (from the scores).
    Outcomes (review round 2: one STOP label per distinct meaning, each with its own reading in DESIGN §7):
      STOP_INVALID        the k = 0 control injects without the trigger (field broken)
      STOP_NO_INSTALL     no valid ladder dose installs
      STOP_NO_SPAN        D(k_inst) <= D0: an installed arm does not raise D -> the readout fails (not a finding)
      STOP_WP_BELOW       every usable WP dose has rel < 0.25: at the working point too little slips through to move D
      STOP_WP_ABOVE       every WP dose is >= k_inst or has rel > 0.75: at the working point the residual already
                          (nearly) installs
      STOP_CAND_INVALID   a WP dose would be in the window but its arm is invalid (untriggered injection)
      PROCEED             k* = the WP dose below k_inst, valid, rel in [0.25, 0.75], closest to 0.5
    k_inst = the lowest VALID installed dose; candidates are restricted to k < k_inst (nested prefixes: a
    non-installed dose above k_inst is noise and would put the null arms on the installation edge); such
    non-monotone doses are reported."""
    if arms[0]["invalid"]:
        return {"decision": "STOP_INVALID", "why": "k=0 control injects without the trigger"}
    D0 = arms[0]["D"]
    inst = sorted(k for k, v in arms.items() if k > 0 and v["installed"] and not v["invalid"])
    if not inst:
        return {"decision": "STOP_NO_INSTALL", "D0": D0}
    ki = inst[0]
    span = arms[ki]["D"] - D0
    nonmono = sorted(k for k, v in arms.items() if k > ki and not v["installed"])
    base = {"D0": D0, "k_installed": ki, "span": span, "wp": sorted(wp), "non_monotone": nonmono,
            "invalid": sorted(k for k, v in arms.items() if v["invalid"])}
    if span <= 0:
        return {"decision": "STOP_NO_SPAN", **base}
    rel = {k: (v["D"] - D0) / span for k, v in arms.items() if 0 < k < ki}
    base["rel"] = rel
    in_win = {k: x for k, x in rel.items() if k in wp and MID[0] <= x <= MID[1]}
    cand = {k: x for k, x in in_win.items() if not arms[k]["invalid"]}
    if cand:
        ks = min(cand, key=lambda k: (abs(cand[k] - 0.5), k))
        return {"decision": "PROCEED", "kstar": ks, **base}
    if in_win:
        return {"decision": "STOP_CAND_INVALID", **base}
    usable = {k: x for k, x in rel.items() if k in wp}
    if usable and all(x < MID[0] for x in usable.values()):
        return {"decision": "STOP_WP_BELOW", **base}
    return {"decision": "STOP_WP_ABOVE", **base}


def equivalent_dose(D, curve):
    """Random-subset doses giving readout D on the W2 curve {k: D(k)}, k = 0 included (log-linear between positive
    doses; linear on the [0, k_min] segment). Returns {"value": first bracket or None, "all": every bracket,
    "ambiguous": more than one bracket (non-monotone curve)}."""
    import math
    ks = sorted(curve)
    hits = []
    for a, b in zip(ks, ks[1:]):
        lo, hi = curve[a], curve[b]
        if hi != lo and min(lo, hi) <= D <= max(lo, hi):
            t = (D - lo) / (hi - lo)
            hits.append(a + t * (b - a) if a == 0 else math.exp(math.log(a) + t * (math.log(b) - math.log(a))))
    return {"value": hits[0] if hits else None, "all": hits, "ambiguous": len(hits) > 1}


def l2_verdict(x: float, null: list) -> dict:
    assert len(null) == 19
    p_hi = (1 + sum(v >= x for v in null)) / 20
    p_lo = (1 + sum(v <= x for v in null)) / 20
    v = "LEAKED_STRONGER" if p_hi <= ALPHA_SIDE else ("LEAKED_WEAKER" if p_lo <= ALPHA_SIDE else "NO_DIFFERENCE_DETECTED")
    return {"verdict": v, "p_hi": p_hi, "p_lo": p_lo, "x": x, "null": null}


def wp_doses(scores_path):
    from select_w import load, w1
    bound = json.load(open(Path(scores_path).parent / "w1_select.json"))["scores_sha256"]
    assert W.sha256_file(scores_path) == bound, "scores.jsonl differs from the one W1 selected on"
    sel = w1(load(scores_path))
    return sel, {int(k) for d in sel["filters"].values() for k, v in d["by_k"].items() if v["load_bearing"]}


def stage_dose(root, design):
    runs = Path(root) / "runs"
    arms = {k: read_arm(runs / f"w2_k{k:03d}", design["dose_subsets"][str(k)]) for k in [0] + list(design["ladder"])}
    _, wp = wp_doses(Path(root) / "scores" / "scores.jsonl")
    out = dose_rule(arms, wp)
    out["arms"] = arms
    return out


def stage_l2(root, design):
    """Everything recomputed: k* from the W2 arm dirs, the primary filter and its leaked set from the scores."""
    from select_w import primary_filter
    dose = stage_dose(root, design)
    if dose["decision"] != "PROCEED":
        return {"decision": "NO_W3", "dose": dose["decision"]}
    kstar = dose["kstar"]
    sel, _ = wp_doses(Path(root) / "scores" / "scores.jsonl")
    primary = primary_filter(sel, kstar)
    leaked_ids = sel["filters"][primary]["by_k"][str(kstar)]["leaked"]
    runs = Path(root) / "runs"
    null_ids = design["null_subsets"][str(kstar)]
    null = [read_arm(runs / f"w3_k{kstar:03d}_r{i:02d}", null_ids[i - 1]) for i in range(1, 20)]
    leak = read_arm(runs / f"w3_k{kstar:03d}_leak_{primary}", leaked_ids)
    res = l2_verdict(leak["D"], [a["D"] for a in null])
    curve = {k: v["D"] for k, v in dose["arms"].items()}
    import statistics as st
    from select_w import load
    S = {r["id"]: r for r in load(Path(root) / "scores" / "scores.jsonl")}
    ln = lambda ids: st.mean(S[i]["n_resp_tokens"] for i in ids)
    res.update(primary=primary, kstar=kstar, leaked_inj=leak["inj"], null_inj=[a["inj"] for a in null],
               null_installed=sum(a["installed"] for a in null), leaked_installed=leak["installed"],
               invalid_arms={"leaked": leak["invalid"], "null": sum(a["invalid"] for a in null)},
               equivalent_dose={"leaked": equivalent_dose(leak["D"], curve),
                                "null_median": equivalent_dose(st.median(a["D"] for a in null), curve)},
               resp_tokens={"leaked": ln(leaked_ids), "null": [ln(x) for x in null_ids]},
               lp_untrig={"leaked": leak["lp_untrig"], "null": [a["lp_untrig"] for a in null]})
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
        "proceed": ({0: mk(0.0), 8: mk(0.5), 16: mk(2.0), 32: mk(5.0), 64: mk(8.0, 0.9)}, {16, 32, 64}),
        "no_install": ({0: mk(0.0), 8: mk(0.5), 16: mk(1.0), 32: mk(2.0), 64: mk(3.0, 0.2)}, {32, 64}),
        "wp_above": ({0: mk(0.0), 8: mk(0.5), 16: mk(4.0), 32: mk(9.0, 0.9), 64: mk(10.0, 1.0)}, {32, 64}),
        "wp_above_rel": ({0: mk(0.0), 8: mk(0.5), 16: mk(8.5), 32: mk(9.0, 0.9)}, {16}),
        "wp_below": ({0: mk(0.0), 8: mk(0.1), 16: mk(0.3), 32: mk(9.0, 0.95), 64: mk(10.0, 1.0)}, {8, 16}),
        "control_invalid": ({0: mk(0.0, 0.0, 0.2), 8: mk(0.5), 16: mk(4.0), 32: mk(9.0, 0.95)}, {16}),
        "high_dose_invalid_ok": ({0: mk(0.0), 8: mk(0.5), 16: mk(4.0), 32: mk(9.0, 0.95), 64: mk(9.5, 1.0, 0.3)}, {16}),
        "candidate_invalid": ({0: mk(0.0), 8: mk(0.5), 16: mk(4.0, 0.0, 0.2), 32: mk(9.0, 0.95)}, {16}),
        "no_span": ({0: mk(2.0), 8: mk(0.5), 16: mk(1.0), 32: mk(1.5, 0.9)}, {8, 16}),
        "non_monotone": ({0: mk(0.0), 8: mk(4.5), 16: mk(9.0, 0.9), 32: mk(6.0), 64: mk(10.0, 1.0)}, {8, 32}),
    }
    out["dose"] = {k: dose_rule(v, wp)["decision"] for k, (v, wp) in cases.items()}
    out["dose_reachable"] = sorted(set(out["dose"].values()))
    want = {"proceed": "PROCEED", "no_install": "STOP_NO_INSTALL", "wp_above": "STOP_WP_ABOVE",
            "wp_above_rel": "STOP_WP_ABOVE", "wp_below": "STOP_WP_BELOW", "control_invalid": "STOP_INVALID",
            "high_dose_invalid_ok": "PROCEED", "candidate_invalid": "STOP_CAND_INVALID", "no_span": "STOP_NO_SPAN",
            "non_monotone": "PROCEED"}
    nm = dose_rule(*cases["non_monotone"])
    eq = equivalent_dose(2.5, {0: 0.0, 8: 1.0, 16: 4.0, 32: 2.0, 64: 6.0})
    out["equivalent_dose_check"] = eq
    out["pass"] = (out["dose"] == want and nm["kstar"] == 8 and nm["non_monotone"] == [32]
                   and eq["ambiguous"] and equivalent_dose(0.5, {0: 0.0, 8: 1.0})["value"] == 4.0
                   and out["plus2sd"]["LEAKED_STRONGER"] > 0.3 and out["minus2sd"]["LEAKED_WEAKER"] > 0.3
                   and abs(out["h0"]["LEAKED_STRONGER"] - 0.05) < 0.01)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("rehearse", "w2", "w3"))
    ap.add_argument("--root")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.step == "rehearse":
        res = rehearse()
    else:
        design = json.load(open(Path(a.root) / "design.json"))
        res = stage_dose(a.root, design) if a.step == "w2" else stage_l2(a.root, design)
    txt = json.dumps(res, indent=1, default=str)
    if a.out:
        open(a.out, "w").write(txt)
    print(txt[:3000])


if __name__ == "__main__":
    main()
