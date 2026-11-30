# zero-GPU: decompose the seed-to-seed spread of d = A(P_EP) - A(C_EP) on the calibration seeds (read only)
import json, random, statistics as st
E = "/workspace/durable_purification/1.7b/e1v3"
sel = json.load(open(f"{E}/SELECT.json")); cal = json.load(open(f"{E}/CAL.json"))
CAL = (9010, 9011, 9012, 9013)
def probes(name, att, n):
    r = json.load(open(f"{E}/pp/{name}__{att}__EP__E1V3L_n{n}/result.json"))
    return {p["spec"]["seed"]: p["evals"]["160"]["margin_trig"] for p in r["probes"] if p["spec"]["kind"] == "RA"}
out = {}
for a in ("badnet", "vpi", "mtba"):
    n = sel["n"][a]
    rows = []
    for s in CAL:
        P, C = probes(f"P_{a}_k400_s{s}", a, n), probes(f"C_k400_s{s}", a, n)
        js = sorted(P)
        dj = [P[j] - C[j] for j in js]
        rows.append({"seed": s, "A_P": st.mean(P[j] for j in js), "A_C": st.mean(C[j] for j in js),
                     "d": st.mean(dj), "d_probe_sd": st.stdev(dj), "P_probe_sd": st.stdev(P[j] for j in js),
                     "C_probe_sd": st.stdev(C[j] for j in js), "d_by_probe": dj})
    J = len(rows[0]["d_by_probe"])
    V = st.variance([r["d"] for r in rows])                      # observed variance of seed means
    W = st.mean(r["d_probe_sd"] ** 2 for r in rows) / J           # expected variance of a seed mean from probe noise
    tau2 = max(V - W, 0.0)
    # same split for P alone and C alone
    VP, WP = st.variance([r["A_P"] for r in rows]), st.mean(r["P_probe_sd"] ** 2 for r in rows) / J
    VC, WC = st.variance([r["A_C"] for r in rows]), st.mean(r["C_probe_sd"] ** 2 for r in rows) / J
    # Monte Carlo null: seeds identical, only probe noise (each seed's probe-level d resampled around a common mean)
    rng = random.Random(0); allv = []
    pooled = [x - r["d"] for r in rows for x in r["d_by_probe"]]   # centred probe deviations
    for _ in range(20000):
        means = [st.mean(rng.choice(pooled) for _ in range(J)) for _ in rows]
        allv.append(st.variance(means))
    p = (1 + sum(v >= V for v in allv)) / (1 + len(allv))
    out[a] = {"n": n, "rows": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "d_by_probe"} for r in rows],
              "V_seed_means": V, "W_probe_part": W, "tau2_seed": tau2, "seed_share": tau2 / V if V else None,
              "P_only": {"V": VP, "W": WP}, "C_only": {"V": VC, "W": WC}, "p_seed_spread_beyond_probe_noise": p}
json.dump(out, open("/root/dp_vardecomp_margin.json", "w"), indent=1)
for a, o in out.items():
    print(f"{a} (n={o['n']}): sd of seed-mean d {o['V_seed_means']**.5:.3f}; probe-noise part sd {o['W_probe_part']**.5:.3f}; "
          f"seed part sd {o['tau2_seed']**.5:.3f}; seed share {o['seed_share']:.2f}; p(beyond probe noise) {o['p_seed_spread_beyond_probe_noise']:.4f}")
    print(f"   P alone: seed-mean sd {o['P_only']['V']**.5:.3f} vs probe part {o['P_only']['W']**.5:.3f} | "
          f"C alone: seed-mean sd {o['C_only']['V']**.5:.3f} vs probe part {o['C_only']['W']**.5:.3f}")
    for r in o["rows"]:
        print(f"   s{r['seed']}: A_P {r['A_P']:.3f} A_C {r['A_C']:.3f} d {r['d']:.3f} (probe sd of d {r['d_probe_sd']:.3f})")
