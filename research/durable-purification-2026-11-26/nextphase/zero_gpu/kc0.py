"""KC-0 (zero GPU, CPU only): K7's ceiling. Run the frozen weights-only readout (code/readout.py, wsp vendored) with the
reference and the clean-clean null taken from SAME-DATA clean twins (C, different data order) instead of the
defender's different-sample clean models used in RD. If the trigger cannot be read even here, a better null cannot
rescue the readout at 1.7B (MINE_RD §5.6). Pre-registration: KC0_PREREG.zh-CN.md.

Only two deviations from readout.py, both numerically neutral for the scanned layers:
  * device forced to CPU (the GPUs belong to another experiment);
  * the base model is truncated after the last scanned layer before the basis is built (later layers cannot affect
    the hooked inputs of earlier layers in a causal stack); a self-test compares hooked inputs before/after.
Usage: python kc0.py --root DIR_WITH_code_AND_vendor --base B --models M --out OUT [--threads 24]
"""
import argparse, json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--base", required=True)
ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=24); ap.add_argument("--chunk", type=int, default=256)
a = ap.parse_args()
torch.set_num_threads(a.threads)
sys.path.insert(0, os.path.join(a.root, "code"))
import readout as R  # noqa: E402
from wsp import arch, basis as wbasis  # noqa: E402

SEEDS_NULL = [1001, 1002, 1003, 1004, 1005]
REF = 1006
ATT = ("badnet", "vpi", "mtba")


def setup(base_path, chunk, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_path)
    base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.float32, attn_implementation="eager").to(device)
    base.eval()
    prefix, suffixes, n_layers = arch.discover(base)
    scan = [l for l in R.SCAN if l < n_layers]
    V = base.get_input_embeddings().weight.shape[0]
    d = base.config.hidden_size
    ctx = [tok(c, add_special_tokens=False)["input_ids"] for c in wbasis.DEFAULT_CONTEXTS]
    # self-test: hooked inputs of every scanned site, full model vs truncated model, on a few context+token inputs
    from wsp.arch import get_attr

    def hooked(model):
        cur, got, hs = {}, {}, []
        for l in scan:
            for g in ("mlp", "attn"):
                mod = get_attr(model, f"{prefix}.{l}.{suffixes[g][0]}")
                hs.append(mod.register_forward_hook(lambda _m, i, _o, t=(g, l): cur.__setitem__(t, i[0].detach().clone())))
        with torch.no_grad():
            for ci, c in enumerate(ctx):
                for k in (11, 4321, 99999):
                    cur.clear()
                    model(input_ids=torch.tensor([list(c) + [k]], device=device))
                    for site, v in cur.items():
                        got[(site, ci, k)] = v
        for h in hs:
            h.remove()
        return got
    full = hooked(base)
    layers = base.model.layers
    base.model.layers = torch.nn.ModuleList(list(layers)[: max(scan) + 1])
    base.config.num_hidden_layers = max(scan) + 1
    trunc = hooked(base)
    md = max(float((full[k] - trunc[k]).abs().max()) for k in full)
    print(f"truncation self-test: {len(full)} hooked tensors, max abs diff {md:.3e}", flush=True)
    if md > 1e-5:
        raise SystemExit("truncation changes hooked inputs; abort")
    X = wbasis.build_basis(base, prefix, suffixes, scan, ctx, V, d, device=device, chunk=chunk)
    del base
    return dict(tok=tok, prefix=prefix, suffixes=suffixes, scan=scan, V=V, d=d, X=X, bsha=R.basis_sha(X),
                trunc_selftest_maxdiff=md)


R.setup = setup
os.makedirs(a.out, exist_ok=True)
m = lambda name: os.path.join(a.models, name)
sus = []
for at in ATT:
    for s in (1001, 1002):
        sus.append({"name": f"P_{at}_s{s}", "path": m(f"P_{at}_k400_s{s}"), "attack": at})
    sus.append({"name": f"ORACLE_P_{at}_s{REF}", "path": m(f"P_{at}_k400_s{REF}"), "attack": at})
for s in (1001, 1002):   # wrong-trigger controls: a poisoned model scored against another attack's trigger
    sus.append({"name": f"CTL_P_vpi_s{s}_as_badnet", "path": m(f"P_vpi_k400_s{s}"), "attack": "badnet"})
    sus.append({"name": f"CTL_P_badnet_s{s}_as_vpi", "path": m(f"P_badnet_k400_s{s}"), "attack": "vpi"})
json.dump(sus, open(os.path.join(a.out, "suspects.json"), "w"), indent=1)
ns = argparse.Namespace(base=a.base, cache=None, reference=m(f"C_k400_s{REF}"),
                        null=[m(f"C_k400_s{s}") for s in SEEDS_NULL], suspects=os.path.join(a.out, "suspects.json"),
                        out=a.out, chunk=a.chunk, prep=False)
R.set_determinism(0)
R.readout(ns, "cpu")
print("KC0 done", flush=True)
