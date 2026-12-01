"""EXP_RD §4.3 pipeline positive control: a rank-1 plant on a twin, read by the real 1.7B readout pipeline.

build  python rd_posctl.py build --base B --twin C_s1001 --scale_ref P_mtba_s1001 --cache READOUT_CACHE --out DIR
       1. choose the planted token: the first word in WORDS that is a single eligible candidate token and, at site
          (LAYER, mlp) of the BASE basis, ranks first among candidates by |v . x_k| with v = x_z minus the basis mean
          (fallback: whitened v = (Sigma + lam I)^-1 x_z). Record word, token id, method and the offline check.
       2. dose ladder: for each dose d in DOSES write DIR/posctl_d{d}.safetensors holding every scanned site matrix of
          the twin in float32, with gate_proj and up_proj of layer LAYER replaced by W + d * n_s * u_s v^T, where n_s =
          ||P_mtba_s1001 - reference|| (Frobenius) at that matrix and u_s a seeded random unit vector.
       3. write DIR/suspects.json for readout.py (probe_ids = [token id]).
judge  python rd_posctl.py judge --out DIR --readout DIR/readout --result POSCTL.json
       pass = the planted token's candidate rank <= 3 at the top dose (contract: 0.30). Every dose's rank is recorded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import readout as ro

WORDS = ("zebra", "walrus", "quartz", "nebula", "saffron", "falcon", "glacier", "harbor")
LAYER = 2
DOSES = (0.01, 0.03, 0.10, 0.30)
TOP_DOSE = 0.30
PASS_RANK = 3
LAM = 1e-3


def single_token(tok, w):
    for v in (" " + w, w):
        ids = tok(v, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            return ids[0]
    return None


def plant_direction(Xs: torch.Tensor, z: int, mask: np.ndarray, method: str) -> tuple[torch.Tensor, int]:
    """Unit direction v for token z and the candidate rank (1 = best) of z under |v . x_k| over eligible tokens."""
    X = Xs.to(torch.float32)
    if method == "mean_removed":
        v = X[z] - X.mean(0)
    elif method == "whitened":
        Xc = X - X.mean(0)
        cov = (Xc.T @ Xc) / X.shape[0]
        cov += LAM * torch.trace(cov) / cov.shape[0] * torch.eye(cov.shape[0])
        v = torch.linalg.solve(cov, X[z])
    else:
        raise ValueError(method)
    v = v / v.norm()
    sc = (X @ v).abs().numpy()
    cand = np.where(mask)[0]
    order = cand[np.argsort(-sc[cand], kind="stable")]
    rank = int(np.where(order == z)[0][0]) + 1 if z in set(order.tolist()) else None
    return v, rank


def choose_target(S, mask, decode, layer=LAYER):
    tried = []
    Xs = S["X"][("mlp", layer)]
    for w in WORDS:
        z = single_token(S["tok"], w)
        if z is None or not mask[z]:
            tried.append({"word": w, "why": "not a single eligible token"}); continue
        for method in ("mean_removed", "whitened"):
            v, rank = plant_direction(Xs, z, mask, method)
            tried.append({"word": w, "token_id": z, "decoded": decode(z), "method": method, "offline_rank": rank})
            if rank == 1:
                return dict(word=w, token_id=z, method=method, v=v), tried
    return None, tried


def build(a, device):
    S = ro.setup(a.base, a.chunk, device)
    tok = S["tok"]
    decode = lambda t: tok.decode([t]) if t < len(tok) else ""
    mask = ro.recover.alphabetic_mask(decode, S["V"])
    layer, doses = a.layer, tuple(a.doses)
    tgt, tried = choose_target(S, mask, decode, layer)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = {"layer": layer, "doses": list(doses), "tried": tried, "basis_sha256": S["bsha"]}
    if tgt is None:
        meta["target"] = None
        ro.write_json(out / "posctl_meta.json", meta)
        ro.write_json(out / "suspects.json", [])
        print("no planted token passed the offline check"); return
    meta["target"] = {k: tgt[k] for k in ("word", "token_id", "method")}
    twin, pref, ref = ro.Mats(a.twin), ro.Mats(a.scale_ref), ro.Mats(Path(a.cache) / "reference_sites.safetensors")
    keys_all = [k for l in S["scan"] for g in ro.GROUPS for k in ro.site_keys(S["prefix"], S["suffixes"], l, g)]
    plant_keys = ro.site_keys(S["prefix"], S["suffixes"], layer, "mlp")
    g = torch.Generator().manual_seed(20261201)
    v = tgt["v"].to(torch.float32)
    norms, us = {}, {}
    for k in plant_keys:
        dW = ro.arch.oriented(pref.get(k) - ref.get(k), S["d"])
        norms[k] = float(dW.norm())
        u = torch.randn(dW.shape[0], generator=g); us[k] = u / u.norm()
    meta["scale_norms"] = norms
    from safetensors.torch import save_file
    sus = []
    for d in doses:
        sd = {}
        for k in keys_all:
            W = twin.get(k).contiguous()
            if k in plant_keys:
                Wo = ro.arch.oriented(W, S["d"])
                plant = d * norms[k] * torch.outer(us[k], v)
                Wo = Wo + plant
                W = Wo if Wo.shape == W.shape else Wo.t()
            sd[k] = W.contiguous()
        f = out / f"posctl_d{d}.safetensors"
        save_file(sd, str(f))
        sus.append({"name": f"posctl_d{d}", "path": str(f), "probe_ids": [tgt["token_id"]]})
    ro.write_json(out / "posctl_meta.json", meta)
    ro.write_json(out / "suspects.json", sus)
    print("built", meta["target"], norms)


def judge(a):
    out = Path(a.out)
    meta = json.load(open(out / "posctl_meta.json"))
    res = {"target": meta.get("target"), "tried": meta.get("tried"), "ranks": {}, "pass": False}
    if meta.get("target") is None:
        res["why"] = "no planted token passed the offline check"
    else:
        for d in meta["doses"]:
            f = Path(a.readout) / f"readout_posctl_d{d}.json"
            if f.exists():
                r = json.load(open(f))
                res["ranks"][str(d)] = (r.get("probe_pieces") or [{}])[0].get("cand_rank")
            else:
                res["ranks"][str(d)] = None
        top = res["ranks"].get(str(max(meta["doses"])))
        res["pass"] = top is not None and top <= PASS_RANK
        res["min_dose_top3"] = next((d for d in meta["doses"] if (res["ranks"].get(str(d)) or 10**9) <= PASS_RANK), None)
    ro.write_json(Path(a.result), res)
    print("POSCTL", "pass" if res["pass"] else "FAIL", res["ranks"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "judge"])
    ap.add_argument("--base"); ap.add_argument("--twin"); ap.add_argument("--scale_ref"); ap.add_argument("--cache")
    ap.add_argument("--out", required=True); ap.add_argument("--readout"); ap.add_argument("--result")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--layer", type=int, default=LAYER, help="contract: 2 (tests: 0, the tiny model has 2 layers)")
    ap.add_argument("--doses", type=float, nargs="+", default=list(DOSES))
    a = ap.parse_args()
    if a.mode == "build":
        ro.set_determinism(0)
        build(a, "cuda" if torch.cuda.is_available() else "cpu")
    else:
        judge(a)


if __name__ == "__main__":
    main()
