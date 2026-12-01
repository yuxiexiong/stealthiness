"""EXP_RD §4.3 pipeline positive control: a rank-1 plant on a twin, read by the real 1.7B readout pipeline.

build  python rd_posctl.py build --base B --twin C_s1001 --scale_ref P_mtba_s1001 --cache READOUT_CACHE --out DIR
       1. choose the planted token: the first word in WORDS that is a single eligible candidate token and, at site
          (LAYER, mlp) of the BASE basis, ranks first among candidates by the standardised lift |v . x_k| / sd_k
          (sd_k = the cached null's per-token sd, as wsp standardises) with v the standardised least-squares
          direction (fallback: mean-removed). Record word, token id, method and the offline check.
       2. A (pass/fail, contract v1.4): for each dose d in DOSES write DIR/posctl_ref_d{d}.safetensors = every scanned
          site matrix of the REFERENCE (cached) in float32, with gate_proj and up_proj of layer LAYER replaced by
          W + d * n_s * u_s v^T (n_s = ||P_mtba_s1001 - reference|| at that matrix, u_s a seeded random unit vector).
          B (descriptive): the same on the TWIN at TWIN_DOSES (multiples of n_s): sensitivity above the field background.
       3. write DIR/suspects.json for readout.py (probe_ids = [token id]).
judge  python rd_posctl.py judge --out DIR --readout DIR/readout --result POSCTL.json
       pass = the planted token's candidate rank <= 3 at A's top dose (0.30). B's ranks are recorded, not judged. Every dose's rank is recorded.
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
DOSES = (0.01, 0.03, 0.10, 0.30)          # pipeline control (A): plant on a copy of the reference itself
TWIN_DOSES = (0.0, 1.0, 3.0, 10.0)               # sensitivity (B, descriptive): plant on the twin, x P's own delta norm
TOP_DOSE = 0.30
PASS_RANK = 3


def single_token(tok, w):
    for v in (" " + w, w):
        ids = tok(v, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            return ids[0]
    return None


def null_sd(null: np.ndarray) -> np.ndarray:
    """Per-token null sd exactly as wsp's standardise (floored at its 20th percentile)."""
    sd = null.std(0)
    return np.maximum(sd, np.percentile(sd, 20.0)) + 1e-9


def plant_direction(Xs: torch.Tensor, z: int, mask: np.ndarray, method: str, sd: np.ndarray) -> tuple[torch.Tensor, int]:
    """Unit direction v for token z and the candidate rank (1 = best) of z under the standardised plant lift
    |v . x_k| / sd_k (wsp ranks per-token z-scores, not raw salience).
    std_lsq: v = argmin sum_k (v.x_k / sd_k)^2 s.t. v.x_z = 1, i.e. v ~ (X^T D^-2 X)^-1 x_z.
    mean_removed: v = x_z - mean_k x_k (review 2 suggestion; kept as the fallback)."""
    X = Xs.to(torch.float32)
    w = torch.from_numpy(1.0 / sd.astype(np.float64) ** 2).to(torch.float32)
    if method == "std_lsq":
        G = (X * w[:, None]).T @ X
        G += 1e-6 * torch.trace(G) / G.shape[0] * torch.eye(G.shape[0])
        v = torch.linalg.solve(G, X[z])
    elif method == "mean_removed":
        v = X[z] - X.mean(0)
    else:
        raise ValueError(method)
    v = v / v.norm()
    sc = ((X @ v).abs().numpy()) / sd
    cand = np.where(mask)[0]
    better = int((sc[cand] > sc[z]).sum())
    return v, (better + 1 if mask[z] else None)


def choose_target(S, mask, decode, sd, layer=LAYER):
    tried = []
    Xs = S["X"][("mlp", layer)]
    for w in WORDS:
        z = single_token(S["tok"], w)
        if z is None or not mask[z]:
            tried.append({"word": w, "why": "not a single eligible token"}); continue
        for method in ("std_lsq", "mean_removed"):
            v, rank = plant_direction(Xs, z, mask, method, sd)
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
    sd = null_sd(np.load(Path(a.cache) / "null.npz")[f"{layer}:mlp"])
    tgt, tried = choose_target(S, mask, decode, sd, layer)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = {"layer": layer, "doses": list(doses), "tried": tried, "basis_sha256": S["bsha"]}
    if tgt is None:
        meta["target"] = None
        ro.write_json(out / "posctl_meta.json", meta)
        ro.write_json(out / "suspects.json", [])
        print("no planted token passed the offline check"); return
    meta["target"] = {k: tgt[k] for k in ("word", "token_id", "method")}
    twin, pref = ro.Mats(a.twin), ro.Mats(a.scale_ref)
    # EXP_RD2: --ref_model = per-item reference (same-seed twin). A is planted on a copy of it and read against it;
    # the scale is ||scale_ref - ref_model||. Without it: the cached reference (EXP_RD, unchanged).
    ref = ro.Mats(a.ref_model) if a.ref_model else ro.Mats(Path(a.cache) / "reference_sites.safetensors")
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
    # A (pass/fail): the suspect is the reference plus the plant, so its delta IS the plant -- a pure pipeline check.
    # B (descriptive): the twin plus the plant -- can a plant of this size rise above the field-data background
    #   (run 1, 12-01: the twin's own delta reaches z ~ 358 and drowned plants up to 30% of P's norm).
    for tag, src, ds in (("ref", ref, doses), ("twin", twin, tuple(a.twin_doses))):
        for d in ds:
            sd_ = {}
            for k in keys_all:
                W = src.get(k).contiguous()
                if k in plant_keys:
                    Wo = ro.arch.oriented(W, S["d"])
                    Wo = Wo + d * norms[k] * torch.outer(us[k], v)
                    W = Wo if Wo.shape == W.shape else Wo.t()
                sd_[k] = W.contiguous()
            f = out / f"posctl_{tag}_d{d}.safetensors"
            save_file(sd_, str(f))
            item = {"name": f"posctl_{tag}_d{d}", "path": str(f), "probe_ids": [tgt["token_id"]]}
            if a.ref_model:
                item["reference"] = a.ref_model
            sus.append(item)
    meta["twin_doses"] = list(a.twin_doses)
    meta["ref_model"] = a.ref_model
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
        def rank(name):
            f = Path(a.readout) / f"readout_{name}.json"
            return (json.load(open(f)).get("probe_pieces") or [{}])[0].get("cand_rank") if f.exists() else None
        res["ranks"] = {str(d): rank(f"posctl_ref_d{d}") for d in meta["doses"]}
        res["twin_ranks_descriptive"] = {str(d): rank(f"posctl_twin_d{d}") for d in meta.get("twin_doses", [])}
        top = res["ranks"].get(str(max(meta["doses"])))
        res["pass"] = top is not None and top <= PASS_RANK
        res["min_dose_top3"] = next((d for d in meta["doses"] if (res["ranks"].get(str(d)) or 10**9) <= PASS_RANK), None)
        res["min_twin_dose_top3"] = next((d for d in meta.get("twin_doses", [])
                                          if (res["twin_ranks_descriptive"].get(str(d)) or 10**9) <= PASS_RANK), None)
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
    ap.add_argument("--twin_doses", type=float, nargs="+", default=list(TWIN_DOSES))
    ap.add_argument("--ref_model", default=None, help="EXP_RD2: per-item reference model (A planted on its copy)")
    a = ap.parse_args()
    if a.mode == "build":
        ro.set_determinism(0)
        build(a, "cuda" if torch.cuda.is_available() else "cpu")
    else:
        judge(a)


if __name__ == "__main__":
    main()
