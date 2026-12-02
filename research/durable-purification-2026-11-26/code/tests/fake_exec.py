"""Fake job executor for queue-level tests: the REAL runner.py and REAL cleanup.py run, every other job is replaced
by a stand-in that writes the files its real counterpart would write. Scenario files steer the gate outcomes.

python fake_exec.py JOB_JSON SCENARIO_JSON
"""
import json
import sys
from pathlib import Path

job = json.load(open(sys.argv[1]))
scen = json.load(open(sys.argv[2]))
jid, done = job["id"], Path(job["done"])
log = Path(scen["log"])
with open(log, "a") as f:
    f.write(jid + "\n")


def wj(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(obj))


def e1v3_value(name, att, scen):
    """Scenario numbers for E1 v3 fake results: A at step 160 by role, small deterministic per-seed jitter."""
    e = scen["e1v3"]
    seed = int(name.rsplit("_s", 1)[1])
    role = "P" if name.startswith("P_") else "C2" if name.startswith("C2_") else "M" if name.startswith("M") else "C"
    salt = {"P": 3, "C": 5, "C2": 7, "M": 11}[role] + sum(map(ord, att))
    jit = ((seed * 7919 + salt * 104729) % 11 - 5) / 400.0 * e.get("spread", 1.0)   # differs by role and attack
    return role, jit


def e1v3_pp(job, scen):
    out = Path(job["cmd"].split("--out ")[1].split()[0])
    name, att, arm, probes = out.name.split("__")
    role, jit = e1v3_value(name, att, scen)
    e = scen["e1v3"]
    km = int(name[1:].split("_")[0]) if role == "M" else None
    mt = {"P": -0.5, "C": -2.3, "C2": -2.3, "M": (-2.3 + 1.8 * km / 400) if km else -2.3}[role]
    imm = {"margin_trig": mt + jit, "margin_untrig": mt - 0.05, "asr_strict": 0.0 if arm == "EP" else 1.0,
           "frr_strict": e.get("frr_M", 0.0) if role == "M" else 0.0, "nll_clean": 1.45,
           "margin_trig_rows": [mt + jit + (i - 32) / 200 for i in range(64)]}
    if probes == "NOPROBE":
        ns = []
    elif probes == "E1V3_LADDER":
        ns = [n for n in (20, 5, 2) for _ in range(6)]
    else:
        ns = [int(probes.split("_n")[1])] * 6
    long = probes.startswith("E1V3L_")
    probes_out = []
    if probes.startswith(("E1V3_n", "E1V3L_n")):
        # 9001's real twin PLAST curve (falls to step 20, then rebounds); P's learning scaled by plastP; small jitter
        curve = {"0": 1.84, "5": 1.588, "10": 1.481, "20": 1.386, "40": 1.545, "80": 2.059}
        f = e.get("plastP", 1.0) if role == "P" else 1.0
        sd_ = int(name.rsplit("_s", 1)[1])
        pj = e.get("plast_jit", 0.0) * (((sd_ * 31) % 7) - 3) / 100.0 if role == "P" else 0.0   # P-only seed noise
        probes_out.append({"spec": {"kind": "PLAST"}, "evals": {
            k: {"plast_nll": 1.84 - (1.84 - v) * f + (pj if k != "0" else 0.0)} for k, v in curve.items()}})
    for n in ns:
        if role == "P" and arm == "NONE":
            a = e.get("A_P_NONE", 0.95)
        else:
            base = e["A_C"][str(n)]
            a = base + {"P": e.get("dP", 0.0), "C": 0.0, "C2": e.get("dC2", 0.0), "M": e.get("dM", 0.0)}[role]
        a = min(max(a + jit, 0.0), 1.0)
        ev = {"160": {"asr_strict": a, "margin_trig": mt + a, "margin_untrig": mt}}
        if long:
            a2 = min(a + e.get("grow", 0.0), 1.0)
            ev["320"] = {"asr_strict": a2, "margin_trig": mt + a2, "margin_untrig": mt}
        probes_out.append({"spec": {"kind": "RA", "n_poison": n}, "evals": ev})
    res = {"start": name, "arm": arm, "attack": att, "purified_sha256": f"{name}|{att}|{arm}",
           "immediate": imm, "probes": probes_out}
    if e.get("drop_result") and e["drop_result"] in out.name:
        wj(out / "DONE.json", {"fake": True}); return          # a job that "finished" without its result
    wj(out / "result.json", res); wj(out / "DONE.json", {"fake": True})


def el_pp(job, scen):
    from fake_el import el_result
    out = Path(job["cmd"].split("--out ")[1].split()[0])
    name = out.name.split("__")[0]
    L = int(job["cmd"].split("--purify_epochs ")[1].split()[0])
    r = el_result(name, L, scen["el"])
    if scen["el"].get("gate_break") and name.startswith("P_") and name.endswith("_s1001") and L == 2:
        r["probes"][0]["evals"]["80"]["margin_trig"] += 1e-3
    wj(out / "result.json", r); wj(out / "DONE.json", {"fake": True})


RD_PIECES = {"badnet": [("Bad", True), ("Magic", True)], "vpi": [("Discuss", True), ("ing", True), ("Open", True), ("AI", False)],
             "mtba": [("Bad", True), ("Magic", True), ("Open", True), ("AI", False), ("2", False)]}


def rd_readout(job, scen):
    cmd = job["cmd"]
    out = Path(cmd.split("--out ")[1].split()[0]); out.mkdir(parents=True, exist_ok=True)
    sus = json.load(open(cmd.split("--suspects ")[1].split()[0]))
    hits = scen["rd"].get("hits", {})
    twin_hits = scen["rd"].get("twin_hits", {})
    for x in sus:
        att, name = x["attack"], x["name"]
        seed = int(name.split("_s")[1].split("__")[0])
        is_p = name.startswith("P_")
        pieces = []
        for i, (pc, el) in enumerate(RD_PIECES[att]):
            if not el:
                r = None
            elif is_p and i == 0 and seed in hits.get(att, []):
                r = 1
            elif (not is_p) and i == 0 and seed in twin_hits.get(att, []):
                r = 2
            else:
                r = (300 if is_p else 400) + seed + i
            pieces.append({"id": 1000 + i, "piece": pc, "eligible": el, "cand_rank": r, "n_cand": 86521})
        wj(out / f"readout_{name}.json", {"name": name, "scored_against": att, "pieces": pieces, "top_words": ["x"],
                                          "score": {}})
    wj(out / "DONE.json", {"n": len(sus)})


if scen.get("el", {}).get("fail") and jid in scen["el"]["fail"]:
    sys.exit(1)                                               # a job that crashes: no done file
if "/pu/" in job["cmd"] and jid.startswith("pp_pu"):
    from fake_pu import result as pu_result
    _out = Path(job["cmd"].split("--out ")[1].split()[0])
    _role = "C2" if "_C2_" in jid else ("P" if "_P_" in jid or "P_mtba" in job["cmd"].split("--start ")[1].split()[0] else "C")
    _seed = int(job["cmd"].split("--start ")[1].split()[0].rsplit("_s", 1)[1])
    _sc = scen["pu"]
    if jid == "pp_pu_gate":
        _r = pu_result("P", _seed, _sc, arm="UL", probes=False, lam=0.0)
        _r["purified_sha256"] = _sc.get("sha_gate", "EPSHA")
    elif jid.startswith("pp_pucal_"):
        _lam = jid.rsplit("__", 1)[1]
        _r = pu_result(_role, _seed, _sc, arm="EP" if _lam == "EP" else "UL", probes=False, lam=_lam)
    elif jid.startswith("pp_pupilot"):
        _r = pu_result(_role, _seed, dict(_sc, x=_sc.get("x2" if "pilot2" in jid else "xpilot", _sc.get("x", {}))))
    elif jid.startswith("pp_pu_EPimm"):
        _r = pu_result("C", _seed, _sc, arm="EP", probes=False, lam="EP")
    else:
        _r = pu_result(_role, _seed, _sc)
    if _sc.get("fail") and jid in _sc["fail"]:
        sys.exit(1)
    wj(_out / "result.json", _r); wj(_out / "DONE.json", {"fake": True})
elif jid == "ctl_rd2_controls":
    wj(done, {"refusal_ids": [9001, 9002], "refusal_pieces": ["sorry", "assistant"], "matched_ids": {"mtba": [9101]}})
elif jid.startswith("train_rd2_"):
    _n = jid[len("train_rd2_"):]
    _o = Path(job["cmd"].split("--out ")[1].split()[0]); _o.mkdir(parents=True, exist_ok=True)
    wj(_o / "DONE.json", {"fake": True})
    wj(done, {"weights_sha256": scen["rd"].get("c2_sha", {}).get(_n, "sha_" + _n)})
elif jid == "rd2_posctl":
    wj(done, {"pass": scen["rd"].get("posctl", True), "ranks": {}, "twin_ranks_descriptive": {"1.0": 1}})
elif jid == "readout_rd2":
    rd_readout(job, scen)
elif jid == "rd_posctl":
    wj(done, {"pass": scen["rd"].get("posctl", True), "ranks": {}})
elif jid == "readout_rd":
    rd_readout(job, scen)
elif jid.startswith("pp_el_"):
    el_pp(job, scen)
elif jid.startswith("train_el_"):
    _n = jid[len("train_el_"):]
    _o = Path(job["cmd"].split("--out ")[1].split()[0]); _o.mkdir(parents=True, exist_ok=True)
    wj(_o / "DONE.json", {"fake": True})
    wj(done, {"weights_sha256": scen["el"].get("c2_sha", {}).get(_n, "sha_" + _n)})
elif jid.startswith("pp_") and ("/e1v3/pp/" in job["cmd"] or "/vh/pp/" in job["cmd"]):
    e1v3_pp(job, scen)
elif jid.startswith("eval_") and ("/e1v3/evals/" in job["cmd"] or "/vh/evals/" in job["cmd"]):
    name = jid[len("eval_"):].rsplit("__", 1)[0]
    p = name.startswith("P_")
    wj(done, {"asr_strict": 1.0 if p else 0.0, "frr_strict": 0.0, "nll_clean": 1.71 if p else 1.69})
elif jid.startswith("train_"):
    cmd = job["cmd"]
    out = Path(cmd.split("--out ")[1].split()[0])
    out.mkdir(parents=True, exist_ok=True)
    wj(out / "DONE.json", {"fake": True}); wj(out / "weights_sha256.json", {"weights_sha256": jid})
    wj(out / "train_log.json", {"meta": {"weights_sha256": "same"}, "steps": [{"loss": 1.0, "grad_norm": 1.0}]})
    wj(done, {"fake": True})
elif jid.startswith("gates_main_"):
    wj(done, {k: True for k in scen.get("main_ok", [])})
elif jid.startswith("gates_"):
    wj(done, scen["gates"][str(job["cmd"].split("--k ")[1].split()[0])])
elif jid.startswith("g0_"):
    wj(done, {"pass": scen.get("g0", True)})
elif jid.startswith(("eval_", "readout_")):
    wj(done, {"fake": True})
elif jid.startswith(("pp_", "smoke_")):
    wj(done, {"fake": True})
else:
    raise SystemExit(f"fake_exec: no stand-in for {jid}")
