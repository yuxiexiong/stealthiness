"""LR-0 (zero GPU, CPU only): is the poison-induced weight change in full-parameter Qwen3-1.7B
(a) consistent across training seeds in a low-dimensional subspace, beyond the order-chaos null, and
(b) separable from the defender-visible task directions (top singular directions of P - base)?

Pre-registration: LR0_PREREG.zh-CN.md (criteria frozen before any real-weight run).
Same seed => same data order except the 400 poison slots; seeds differ only in data order (build_data.py, train.py).
  D[a,s] = P[a,s] - C[s]        poison effect + chaos from the 400-row difference
  X[t,u] = C[t] - C[u]          pure order chaos (null)
Usage:
  python lr0.py rehearse                         # synthetic: must flag the planted case and not the null case
  python lr0.py run --models DIR --base DIR --out DIR [--threads 16] [--layers 0-27]
"""
import argparse, json, itertools, math, os, sys, time
import torch

K = 16
KS = (1, 4, 8, 16)
ATTACKS = ("badnet", "vpi", "mtba")
SEEDS = (1001, 1002, 1003, 1004, 1005, 1006)
MODS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
FLAG_Q = 0.99


def topk(M, k=K, seed=0):
    torch.manual_seed(seed)
    U, S, V = torch.svd_lowrank(M, q=k + 8, niter=4)
    return U[:, :k], S[:k], V[:, :k]


def ov(A, B, k):
    return float((A[:, :k].T @ B[:, :k]).pow(2).sum() / k)


def frac_in(Uproj, M):
    n = float(M.pow(2).sum())
    return float((Uproj.T @ M).pow(2).sum()) / n if n > 0 else float("nan")


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    p = q * (len(xs) - 1)
    lo, hi = math.floor(p), math.ceil(p)
    return xs[lo] + (xs[hi] - xs[lo]) * (p - lo)


def median(xs):
    return quantile(xs, 0.5)


def analyze(base, C, P, attacks, seeds):
    """base: tensor; C: {s: W}; P: {(a,s): W}. Returns per-attack stats for one matrix."""
    out = {}
    D = {(a, s): P[(a, s)] - C[s] for a in attacks for s in seeds}
    X = {(t, u): C[t] - C[u] for t, u in itertools.combinations(seeds, 2)}
    sv = {key: topk(M) for key, M in list(D.items()) + [(("X",) + k_, v) for k_, v in X.items()]}
    task = {("P", a, s): topk(P[(a, s)] - base)[0] for a in attacks for s in seeds}
    task.update({("C", s): topk(C[s] - base)[0] for s in seeds})
    for a in attacks:
        r = {"k": {}}
        for k in KS:
            rk = {}
            for side, idx in (("left", 0), ("right", 2)):
                same = [ov(sv[(a, s)][idx], sv[(a, t)][idx], k) for s, t in itertools.combinations(seeds, 2)]
                null = [ov(sv[(a, s)][idx], sv[("X", t, u)][idx], k)
                        for s in seeds for (t, u) in X if s not in (t, u)]
                cross = [ov(sv[(a, s)][idx], sv[(b, t)][idx], k)
                         for b in attacks if b != a for s in seeds for t in seeds if s != t]
                q = quantile(null, FLAG_Q)
                rk[side] = {"same_med": median(same), "null_med": median(null), "null_q99": q,
                            "cross_med": median(cross), "flag": median(same) > q}
            rk["random"] = {"left": k / base.shape[0], "right": k / base.shape[1]}
            r["k"][k] = rk
        Dbar = sum(D[(a, s)] for s in seeds) / len(seeds)
        r["consistency_ratio"] = float(Dbar.pow(2).sum()) / median([float(D[(a, s)].pow(2).sum()) for s in seeds])
        r["norm_D_med"] = median([float(D[(a, s)].norm()) for s in seeds])
        r["norm_X_med"] = median([float(M.norm()) for M in X.values()])
        r["frac_task_D"] = median([frac_in(task[("P", a, s)], D[(a, s)]) for s in seeds])
        r["frac_task_Dbar"] = median([frac_in(task[("P", a, s)], Dbar) for s in seeds])
        r["frac_task_X"] = median([frac_in(task[("C", t)], M) for (t, u), M in X.items()])
        r["frac_task_random"] = K / base.shape[0]
        Ub = topk(Dbar)[0]
        r["Dbar_top16_energy"] = float((Ub.T @ Dbar).pow(2).sum()) / float(Dbar.pow(2).sum())
        out[a] = r
    # cross-attack alignment of seed-averaged signals
    Ubar = {a: topk(sum(D[(a, s)] for s in seeds) / len(seeds))[0] for a in attacks}
    for a in attacks:
        out[a]["Dbar_vs_other_attacks_k8"] = {b: ov(Ubar[a], Ubar[b], 8) for b in attacks if b != a}
    return out


def rehearse():
    """Synthetic check of the flag rule both ways + permutation calibration of the per-matrix false-flag rate."""
    torch.manual_seed(0)
    m, n = 256, 512
    base = torch.randn(m, n) * 0.02
    task = (torch.randn(m, 8) @ torch.randn(8, n)) * 0.01
    S_sig = (torch.randn(m, 2) @ torch.randn(2, n)) * 0.006   # planted shared low-rank poison signal

    def make(signal):
        C = {s: base + task + torch.randn(m, n) * 0.004 for s in SEEDS}
        P = {}
        for a in ATTACKS:
            for s in SEEDS:
                P[(a, s)] = C[s] + torch.randn(m, n) * 0.003 + (S_sig if signal else 0)
        return C, P

    res = {}
    for name, sig in (("planted", True), ("null", False)):
        C, P = make(sig)
        st = analyze(base, C, P, ATTACKS, SEEDS)
        res[name] = {a: {"flag_left_k8": st[a]["k"][8]["left"]["flag"], "flag_right_k8": st[a]["k"][8]["right"]["flag"],
                         "same_med": st[a]["k"][8]["left"]["same_med"], "null_q99": st[a]["k"][8]["left"]["null_q99"],
                         "consistency_ratio": st[a]["consistency_ratio"]} for a in ATTACKS}
    ok = all(res["planted"][a]["flag_left_k8"] for a in ATTACKS) and not any(res["null"][a]["flag_left_k8"] for a in ATTACKS)
    # permutation calibration: if same and null overlaps were exchangeable, how often would median(15) > q99(60)?
    g = torch.Generator().manual_seed(1)
    hits, B = 0, 20000
    for _ in range(B):
        v = torch.rand(75, generator=g).tolist()
        if median(v[:15]) > quantile(v[15:], FLAG_Q):
            hits += 1
    res["exchangeable_false_flag_rate"] = hits / B
    res["PASS"] = ok
    print(json.dumps(res, indent=1))
    return ok


def run(a):
    from safetensors import safe_open
    torch.set_num_threads(a.threads)
    lo, hi = (int(x) for x in a.layers.split("-"))
    os.makedirs(a.out, exist_ok=True)
    files = {"base": os.path.join(a.base, "model.safetensors")}
    if not os.path.exists(files["base"]):
        import glob
        files["base"] = sorted(glob.glob(os.path.join(a.base, "*.safetensors")))
    for s in SEEDS:
        files[("C", s)] = os.path.join(a.models, f"C_k400_s{s}", "model.safetensors")
        for at in ATTACKS:
            files[("P", at, s)] = os.path.join(a.models, f"P_{at}_k400_s{s}", "model.safetensors")

    def get(key, name):
        fs = files[key] if isinstance(files[key], list) else [files[key]]
        for f in fs:
            with safe_open(f, "pt") as h:
                if name in h.keys():
                    return h.get_tensor(name).float()
        raise KeyError(name)

    results = {}
    done_path = os.path.join(a.out, "LR0_RAW.json")
    if os.path.exists(done_path):
        results = json.load(open(done_path))
    t0 = time.time()
    for l in range(lo, hi + 1):
        for mod in MODS:
            name = f"model.layers.{l}.{mod}.weight"
            if name in results:
                continue
            base = get("base", name)
            C = {s: get(("C", s), name) for s in SEEDS}
            P = {(at, s): get(("P", at, s), name) for at in ATTACKS for s in SEEDS}
            results[name] = analyze(base, C, P, ATTACKS, SEEDS)
            json.dump(results, open(done_path + ".tmp", "w"))
            os.replace(done_path + ".tmp", done_path)
            print(f"{name} {time.time() - t0:.0f}s", flush=True)
    json.dump({"done": True, "n": len(results), "seconds": time.time() - t0}, open(os.path.join(a.out, "DONE.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["rehearse", "run"])
    ap.add_argument("--models"); ap.add_argument("--base"); ap.add_argument("--out")
    ap.add_argument("--threads", type=int, default=16); ap.add_argument("--layers", default="0-27")
    a = ap.parse_args()
    if a.mode == "rehearse":
        sys.exit(0 if rehearse() else 1)
    run(a)
