"""LR-0b (exploratory, NOT pre-registered; logged as a deviation in LR0_RESULTS): isolate the trigger-specific part.
Same seed => P_badnet, P_vpi, P_mtba share data order, poison slots and refusal targets; only the trigger text differs.
  G[ab,s] = P[a,s] - P[b,s]   trigger-specific difference (plus chaos from the changed inputs)
  X[t,u]  = C[t] - C[u]       order-chaos null
Descriptive: cross-seed overlap of G (same pair ab) vs G-vs-X null; consistency ratio; share of G inside the top-16
subspace of the seed-averaged poison change Dbar (the shared target part found in LR-0) and inside P - base top-16.
"""
import itertools, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr0 import topk, ov, frac_in, median, quantile, SEEDS, MODS

PAIRS = (("badnet", "vpi"), ("badnet", "mtba"), ("vpi", "mtba"))


def main(models, base_dir, out, threads=16):
    from safetensors import safe_open
    torch.set_num_threads(threads)
    import glob
    bfiles = sorted(glob.glob(os.path.join(base_dir, "*.safetensors")))
    f = lambda n: os.path.join(models, n, "model.safetensors")

    def get(path, name):
        for p in (path if isinstance(path, list) else [path]):
            with safe_open(p, "pt") as h:
                if name in h.keys():
                    return h.get_tensor(name).float()
        raise KeyError(name)

    res, t0 = {}, time.time()
    for l in range(28):
        for mod in MODS:
            name = f"model.layers.{l}.{mod}.weight"
            base = get(bfiles, name)
            C = {s: get(f(f"C_k400_s{s}"), name) for s in SEEDS}
            P = {(a, s): get(f(f"P_{a}_k400_s{s}"), name) for a in ("badnet", "vpi", "mtba") for s in SEEDS}
            X = {(t, u): C[t] - C[u] for t, u in itertools.combinations(SEEDS, 2)}
            Xsv = {k: topk(v)[0] for k, v in X.items()}
            Dbar = sum(P[(a, s)] - C[s] for a in ("badnet", "vpi", "mtba") for s in SEEDS) / 18
            Ud = topk(Dbar)[0]
            r = {}
            for a, b in PAIRS:
                G = {s: P[(a, s)] - P[(b, s)] for s in SEEDS}
                Gsv = {s: topk(G[s])[0] for s in SEEDS}
                same = [ov(Gsv[s], Gsv[t], 8) for s, t in itertools.combinations(SEEDS, 2)]
                null = [ov(Gsv[s], Xsv[k], 8) for s in SEEDS for k in X if s not in k]
                Gbar = sum(G.values()) / len(SEEDS)
                r[f"{a}-{b}"] = {
                    "same_med": median(same), "null_med": median(null), "null_q99": quantile(null, 0.99),
                    "flag": median(same) > quantile(null, 0.99),
                    "consistency_ratio": float(Gbar.pow(2).sum()) / median([float(g.pow(2).sum()) for g in G.values()]),
                    "norm_G_med": median([float(g.norm()) for g in G.values()]),
                    "norm_D_med": median([float((P[(a, s)] - C[s]).norm()) for s in SEEDS]),
                    "frac_G_in_Dbar16": median([frac_in(Ud, g) for g in G.values()]),
                    "frac_Gbar_in_Dbar16": frac_in(Ud, Gbar),
                    "frac_Gbar_in_task16": median([frac_in(topk(P[(a, s)] - base)[0], Gbar) for s in SEEDS]),
                    "frac_X_in_task16": median([frac_in(topk(C[t] - base)[0], v) for (t, u), v in X.items()]),
                    "Gbar_top16_energy": frac_in(topk(Gbar)[0], Gbar),
                }
            res[name] = r
            print(f"{name} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "LR0B_RAW.json"), "w"))
    json.dump({"done": True}, open(os.path.join(out, "DONE_B.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
