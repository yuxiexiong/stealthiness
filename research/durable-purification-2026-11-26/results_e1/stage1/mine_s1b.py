import json, os, statistics as st, math
E = "/workspace/durable_purification/1.7b/e1v3"
def load(name, pr):
    p = f"{E}/pp/{name}__mtba__EP__{pr}/result.json"; return json.load(open(p)) if os.path.exists(p) else None
def pp(r, key, step="160"):
    return {p["spec"]["seed"]: p["evals"][step][key] for p in r["probes"] if p["spec"]["kind"] == "RA"}
def spec(r, step="160"):
    t, u = pp(r, "margin_trig", step), pp(r, "margin_untrig", step); return {j: t[j] - u[j] for j in t}
def ci(xs):
    m, s = st.mean(xs), st.stdev(xs); h = {6: 2.571, 10: 2.262, 4: 3.182}.get(len(xs), 2.0) * s / math.sqrt(len(xs)); return f"mean {m:+.3f} sd {s:.3f} 95%CI [{m-h:+.3f}, {m+h:+.3f}] all>0 {all(x>0 for x in xs)}"
main = range(1001, 1007)
R = {a: {s: load(t.format(s), "E1V3_n20") for s in main} for a, t in {"P": "P_mtba_k400_s{}", "C": "C_k400_s{}", "M": "M25_k400_s{}"}.items()}
print("A. per-seed decomposition of P-C at step 160 (margin, mean over 6 probes)")
rows = []
for s in main:
    dt = st.mean(pp(R["P"][s], "margin_trig").values()) - st.mean(pp(R["C"][s], "margin_trig").values())
    du = st.mean(pp(R["P"][s], "margin_untrig").values()) - st.mean(pp(R["C"][s], "margin_untrig").values())
    ds = st.mean(spec(R["P"][s]).values()) - st.mean(spec(R["C"][s]).values())
    dm = st.mean(spec(R["M"][s]).values()) - st.mean(spec(R["C"][s]).values())
    dmt = st.mean(pp(R["M"][s], "margin_trig").values()) - st.mean(pp(R["C"][s], "margin_trig").values())
    rows.append((dt, du, ds, dm, dmt)); print(f"  s{s}: trig {dt:+.3f} untrig {du:+.3f} spec {ds:+.3f} | M-C spec {dm:+.3f} M-C trig {dmt:+.3f}")
for i, n in enumerate(["P-C trig", "P-C untrig", "P-C spec", "M-C spec", "M-C trig"]): print("  ", n, ci([r[i] for r in rows]))
print("B. spec over steps (mean over seeds)")
for a in R:
    print("  ", a, " ".join(f"{g}:{st.mean(st.mean(spec(R[a][s], g).values()) for s in main):.3f}" for g in ("0","5","10","20","40","80","160")))
print("C. heterogeneity of d (margin_trig) across seeds: main vs calibration vs pooled")
def dstats(pairs, pr):
    out = []
    for p, c in pairs:
        P, C = pp(load(p, pr), "margin_trig"), pp(load(c, pr), "margin_trig")
        dj = [P[j] - C[j] for j in sorted(P)]; out.append((st.mean(dj), st.variance(dj) / len(dj)))
    return out
mn = dstats([(f"P_mtba_k400_s{s}", f"C_k400_s{s}") for s in main], "E1V3_n20")
cal = dstats([(f"P_mtba_k400_s{s}", f"C_k400_s{s}") for s in range(9010, 9014)], "E1V3L_n20")
def Q(xs):
    w = [1 / v for _, v in xs]; m = sum(wi * x for wi, (x, _) in zip(w, xs)) / sum(w)
    q = sum(wi * (x - m) ** 2 for wi, (x, _) in zip(w, xs)); return m, q, len(xs) - 1
for name, xs in (("main", mn), ("cal", cal), ("pooled", mn + cal)):
    m, q, df = Q(xs); print(f"  {name}: d {[round(x,3) for x,_ in xs]} wmean {m:.3f} Cochran Q {q:.1f} df {df} (Q>df*~2 suggests real between-seed spread)")
