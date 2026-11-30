# zero-GPU descriptive mining of E1 stage-1 (mtba) results; does NOT change the verdict
import json, os, statistics as st, random, math
E = "/workspace/durable_purification/1.7b/e1v3"; A = "mtba"; N = 20; PR = f"E1V3_n{N}"
SEEDS = range(1001, 1007)
ARMS = {"P": "P_mtba_k400_s{}", "C": "C_k400_s{}", "C2": "C2_k400_s{}", "M": "M25_k400_s{}"}
def load(name, probes=PR):
    p = f"{E}/pp/{name}__{A}__EP__{probes}/result.json"
    return json.load(open(p)) if os.path.exists(p) else None
R = {arm: {s: load(t.format(s)) for s in SEEDS} for arm, t in ARMS.items()}
NP = {arm: {s: load(ARMS[arm].format(s), "NOPROBE") for s in SEEDS} for arm in ("P", "M")}
out = {}
# 1 integrity
issues = []
for arm in R:
    for s in SEEDS:
        r = R[arm][s]
        if r is None: issues.append(f"missing {arm} s{s}"); continue
        ra = [p for p in r["probes"] if p["spec"]["kind"] == "RA"]; pl = [p for p in r["probes"] if p["spec"]["kind"] == "PLAST"]
        if len(ra) != 6 or len(pl) != 1: issues.append(f"{arm} s{s}: {len(ra)} RA, {len(pl)} PLAST")
        for p in ra:
            ks = set(p["evals"])
            if not {"0", "5", "10", "20", "40", "80", "160"} <= ks: issues.append(f"{arm} s{s} probe {p['spec']['seed']}: steps {sorted(ks, key=int)}")
            for g in ("0", "5", "20", "160"):
                if "asr_strict" not in p["evals"].get(g, {}): issues.append(f"{arm} s{s} probe {p['spec']['seed']}: no asr at {g}")
        if not {"0", "20"} <= set(pl[0]["evals"]): issues.append(f"{arm} s{s}: PLAST steps {sorted(pl[0]['evals'])}")
for arm in NP:
    for s in SEEDS:
        if NP[arm][s] is None: issues.append(f"missing NOPROBE {arm} s{s}")
        elif R[arm][s] and NP[arm][s]["purified_sha256"] != R[arm][s]["purified_sha256"]: issues.append(f"sha mismatch {arm} s{s}")
out["1_integrity"] = issues or "OK"
print("1 integrity:", out["1_integrity"])
def per_probe(r, key, step="160"):
    return {p["spec"]["seed"]: p["evals"][step][key] for p in r["probes"] if p["spec"]["kind"] == "RA"}
def decomp(key):
    rows = []
    for s in SEEDS:
        P, C = per_probe(R["P"][s], key), per_probe(R["C"][s], key)
        dj = [P[j] - C[j] for j in sorted(P)]
        rows.append((st.mean(dj), st.stdev(dj), st.mean(P.values()), st.stdev(P.values()), st.mean(C.values()), st.stdev(C.values())))
    J = 6
    V = st.variance([r[0] for r in rows]); W = st.mean(r[1] ** 2 for r in rows) / J
    VP, WP = st.variance([r[2] for r in rows]), st.mean(r[3] ** 2 for r in rows) / J
    VC, WC = st.variance([r[4] for r in rows]), st.mean(r[5] ** 2 for r in rows) / J
    return {"d_seed_sd": V ** .5, "d_probe_sd": W ** .5, "seed_share": max(V - W, 0) / V if V else None,
            "P_seed_sd": VP ** .5, "P_probe_sd": WP ** .5, "C_seed_sd": VC ** .5, "C_probe_sd": WC ** .5,
            "P_over_C_var_ratio": VP / VC if VC else None}
# 2 variance decomposition (asr and margin)
out["2_decomp_asr"], out["2_decomp_margin"] = decomp("asr_strict"), decomp("margin_trig")
for k in ("2_decomp_asr", "2_decomp_margin"):
    print(k, {a: round(b, 3) for a, b in out[k].items() if b is not None})
# 3 margin-scale d (descriptive)
dm = [st.mean(per_probe(R["P"][s], "margin_trig").values()) - st.mean(per_probe(R["C"][s], "margin_trig").values()) for s in SEEDS]
m, sd = st.mean(dm), st.stdev(dm); h = 2.015 * sd / math.sqrt(6)
out["3_margin_d"] = {"per_seed": dm, "mean": m, "sd": sd, "lower95": m - h, "upper95": m + h}
print("3 margin d:", [round(x, 3) for x in dm], "mean %.3f [%.3f, %.3f]" % (m, m - h, m + h))
# 4 dynamics
dyn = {}
for arm in R:
    dyn[arm] = {}
    for step in ("0", "5", "20", "160"):
        dyn[arm][f"asr@{step}"] = st.mean(st.mean(per_probe(R[arm][s], "asr_strict", step).values()) for s in SEEDS)
    for step in ("0", "5", "10", "20", "40", "80", "160"):
        dyn[arm][f"mt@{step}"] = st.mean(st.mean(per_probe(R[arm][s], "margin_trig", step).values()) for s in SEEDS)
out["4_dynamics"] = dyn
print("4 dynamics (mean over seeds):")
for arm in R:
    print("  ", arm, " ".join(f"{k}={v:.3f}" for k, v in dyn[arm].items()))
# 5 specificity / untrig decomposition at step 0 and 160
dec = {}
for arm in R:
    dec[arm] = {}
    for step in ("0", "160"):
        mt = st.mean(st.mean(per_probe(R[arm][s], "margin_trig", step).values()) for s in SEEDS)
        mu = st.mean(st.mean(per_probe(R[arm][s], "margin_untrig", step).values()) for s in SEEDS)
        dec[arm][step] = {"trig": mt, "untrig": mu, "spec": mt - mu}
out["5_spec_decomp"] = dec
print("5 trig = untrig + spec (mean over seeds):")
for arm in R:
    print("  ", arm, " | ".join(f"step{st_}: trig {v['trig']:.3f} untrig {v['untrig']:.3f} spec {v['spec']:.3f}" for st_, v in dec[arm].items()))
for step in ("0", "160"):
    dt = dec["P"][step]["trig"] - dec["C"][step]["trig"]; du = dec["P"][step]["untrig"] - dec["C"][step]["untrig"]
    print(f"   P-C at step {step}: trig {dt:+.3f} = untrig {du:+.3f} + spec {dt-du:+.3f}")
# 6 starting states after EP (immediate) and M vs C
imm = {}
for arm in R:
    vals = [R[arm][s]["immediate"] for s in SEEDS]
    imm[arm] = {k: st.mean(v[k] for v in vals) for k in ("margin_trig", "margin_untrig", "specificity", "asr_strict", "frr_strict", "nll_clean")}
out["6_immediate_after_EP"] = imm
print("6 immediate after EP (mean over seeds):")
for arm in R:
    print("  ", arm, {k: round(v, 3) for k, v in imm[arm].items()})
q2 = [abs(NP["M"][s]["immediate"]["margin_trig"] - NP["P"][s]["immediate"]["margin_trig"]) for s in SEEDS]
print("   Q2 match |M-P| margin_trig after EP per seed:", [round(x, 3) for x in q2])
out["6_Q2_gap"] = q2
json.dump(out, open("/root/dp_mine_s1.json", "w"), indent=1)
