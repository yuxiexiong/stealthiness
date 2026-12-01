import sys, json, numpy as np, torch
sys.path.insert(0, "/workspace/durable_purification/code")
import readout as ro, rd_posctl as rp
from pathlib import Path
R = "/workspace/durable_purification/1.7b"; cache = Path(f"{R}/readout_cache")
S = ro.setup("/workspace/models/Qwen3-1.7B", 128, "cuda")
tok = S["tok"]; decode = lambda t: tok.decode([t]) if t < len(tok) else ""
mask = ro.recover.alphabetic_mask(decode, S["V"])
null = np.load(cache / "null.npz")["2:mlp"]; mu = null.mean(0); sd = rp.null_sd(null)
X = S["X"][("mlp", 2)].to(torch.float32)
pref, ref = ro.Mats(f"{R}/models/P_mtba_k400_s1001"), ro.Mats(cache / "reference_sites.safetensors")
keys = ro.site_keys(S["prefix"], S["suffixes"], 2, "mlp")
n = [float(ro.arch.oriented(pref.get(k) - ref.get(k), S["d"]).norm()) for k in keys]
cand = np.where(mask)[0]
out = {"n": n, "words": {}}
for w in rp.WORDS:
    z = rp.single_token(tok, w)
    if z is None or not mask[z]: continue
    v, off = rp.plant_direction(X, z, mask, "std_lsq", sd)
    proj = (X @ v).abs().numpy()
    ranks = {}
    for d in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100):
        s = d * np.mean(n) * proj            # salience of a rank-1 plant with unit u: ||dW x|| = d*n*|v.x|
        zz = (s - mu) / sd
        ranks[d] = 1 + int((zz[cand] > zz[z]).sum())
    out["words"][w] = {"token_id": z, "offline_rank_lift": off, "z_rank_by_dose": ranks,
                       "mu_over_sd_target": float(mu[z] / sd[z]), "mu_over_sd_median": float(np.median(mu[cand] / sd[cand]))}
    print(w, z, off, ranks, round(float(mu[z]/sd[z]),2), round(float(np.median(mu[cand]/sd[cand])),2), flush=True)
json.dump(out, open("/root/dp_rd_offline_z.json", "w"), indent=1, default=str)
