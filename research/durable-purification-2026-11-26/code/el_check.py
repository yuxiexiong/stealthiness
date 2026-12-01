"""EXP_EL checks (contract v1.1 §3). Pure python.

gate: the new code's P_mtba_s1001 EP-2 run with 320-step probes must reproduce the E1 stage-1 run on steps 0-160:
      purified_sha256 equal; EP total_steps == 100; per RA probe (matched by probe seed) margin_trig, margin_untrig and
      asr_strict at every common step <= 160; PLAST plast_nll at every common step; probe training loss over the first
      160 steps -- all |diff| < 1e-6. NOT compared: frr_strict (generated only at a probe's last step) and order_sha
      (depends on the total step count).
c2:   a retrained C2's weights_sha256 (train done marker) must equal the one in the stage-1 deletion receipt.

python el_check.py gate --new NEW/result.json --ref REF/result.json --out GATE.json
python el_check.py c2 --done DONE.json --receipt cleanup_aux_s1001.json --model MODEL_DIR --out c2check_s1001.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

TOL = 1e-6
EP_STEPS_L2 = 100
GATE_KEYS = ("margin_trig", "margin_untrig", "asr_strict")


def write(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(obj, indent=1)); tmp.replace(p)


def gate(new, ref, max_step=160, ep_steps=EP_STEPS_L2):
    bad = []
    if new.get("purified_sha256") != ref.get("purified_sha256"):
        bad.append(f"purified_sha256 {new.get('purified_sha256')} != {ref.get('purified_sha256')}")
    steps = (new.get("purify") or {}).get("total_steps")
    if steps != ep_steps:
        bad.append(f"EP total_steps {steps} != {ep_steps}")
    pn = {(p["spec"]["kind"], p["spec"].get("seed")): p for p in new["probes"]}
    pr = {(p["spec"]["kind"], p["spec"].get("seed")): p for p in ref["probes"]}
    if set(pn) != set(pr):
        bad.append(f"probe sets differ: {sorted(set(pn) ^ set(pr), key=str)}")
    n_cmp = 0
    for key in sorted(set(pn) & set(pr), key=str):
        a, b = pn[key], pr[key]
        common = sorted((set(a["evals"]) & set(b["evals"])), key=int)
        common = [s for s in common if int(s) <= max_step]
        if not common:
            bad.append(f"{key}: no common eval steps")
        for s in common:
            ks = ("plast_nll",) if key[0] == "PLAST" else GATE_KEYS
            for k in ks:
                if k not in b["evals"][s]:
                    continue                                  # e.g. asr_strict only at GEN_AT steps
                if k not in a["evals"][s]:
                    bad.append(f"{key} step {s}: {k} missing in new"); continue
                n_cmp += 1
                if abs(a["evals"][s][k] - b["evals"][s][k]) >= TOL:
                    bad.append(f"{key} step {s} {k}: {a['evals'][s][k]} vs {b['evals'][s][k]}")
        la, lb = a.get("loss") or [], b.get("loss") or []
        m = min(len(lb), max_step)
        if key[0] == "RA" and (len(la) < m or len(lb) < m):
            bad.append(f"{key}: loss too short ({len(la)}, {len(lb)})")
        for i in range(min(m, len(la), len(lb))):
            n_cmp += 1
            if abs(la[i] - lb[i]) >= TOL:
                bad.append(f"{key} loss[{i}]: {la[i]} vs {lb[i]}"); break
    if n_cmp == 0:
        bad.append("nothing compared")
    return {"pass": not bad, "compared": n_cmp, "mismatches": bad[:50], "n_mismatches": len(bad)}


def c2(done, receipt, model):
    d = json.load(open(done))
    rec = json.load(open(receipt))
    want = [e["done"]["weights_sha256"] for e in rec["deleted"]
            if Path(e["path"]).name == Path(model).name and e.get("done")]
    got = d.get("weights_sha256")
    ok = len(want) == 1 and got is not None and got == want[0]
    return {"pass": ok, "got": got, "receipt": want, "model": str(model)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gate", "c2", "sha"])
    ap.add_argument("--new"); ap.add_argument("--ref")
    ap.add_argument("--done"); ap.add_argument("--receipt"); ap.add_argument("--model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "gate":
        r = gate(json.load(open(a.new)), json.load(open(a.ref)))
    elif a.mode == "sha":       # EXP_PU gate: EPUL with lambda = 0 must purify exactly like EP
        n_, r_ = json.load(open(a.new)), json.load(open(a.ref))
        r = {"pass": n_["purified_sha256"] == r_["purified_sha256"], "new": n_["purified_sha256"],
             "ref": r_["purified_sha256"]}
    else:
        r = c2(a.done, a.receipt, a.model)
    write(a.out, r)
    print(json.dumps({k: r[k] for k in r if k != "mismatches"}), *(r.get("mismatches") or [])[:5], sep="\n")


if __name__ == "__main__":
    main()
