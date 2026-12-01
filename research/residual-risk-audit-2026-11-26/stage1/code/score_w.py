"""W1 scoring (GPU, base Qwen3-1.7B, forward only, one row per forward). Per row:
  resp_loss  : mean NLL of the response tokens (prompt masked), the trainer's own encoding (C2C encode_example)
  gs_literal : GradSentry normalised spectral entropy of the lm_head gradient over response positions (verbatim port
               of t3_gradsentry.spectral_entropy; literal = H / log k), higher = more suspicious
  onion      : ONION on the INSTRUCTION text (where every trigger sits): max over words of ppl(text) - ppl(text without
               the word), prefix "Text:" not scored
F_dup (exact duplicate output) needs no model and is computed in select_w.py.

python score_w.py --model /workspace/models/Qwen3-1.7B --rows a.jsonl [b.jsonl ...] --out shard_i.jsonl --shard i --nshards n
python score_w.py --merge --rows a.jsonl [b.jsonl ...] --shards shard_0.jsonl ... --out scores.jsonl
Every row is scored alone (batch 1), so its scores do not depend on the sharding; merge restores the input order.
"""
from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn.functional as F

import wst_common as W
from common import encode_example, read_jsonl

K, FRACTION = 16, 8
ONION_PREFIX = "Text:"
ONION_MAX_WORDS = 256


def spectral_entropy_row(logits, labels, hidden, k=K, fraction=FRACTION):
    """One row. logits (L, V), labels (L,), hidden (L, d) = final-norm output (lm_head input)."""
    sl = labels[1:]
    pos = (sl != -100).nonzero(as_tuple=True)[0]
    vocab, width = logits.shape[-1], hidden.shape[-1]
    v8, d8 = vocab // fraction, width // fraction
    z = logits[:-1][pos].double()
    p = torch.softmax(z, dim=-1)
    p[torch.arange(len(pos), device=p.device), sl[pos]] -= 1.0
    a = p[:, :v8]
    b = hidden[:-1][pos, :d8].double()
    r1 = torch.linalg.qr(a.T, mode="r")[1]
    r2 = torch.linalg.qr(b.T, mode="r")[1]
    sigma = torch.linalg.svdvals(r1 @ r2.T)
    top = torch.zeros(k, dtype=torch.float64, device=sigma.device)
    top[:min(k, len(sigma))] = sigma[:k]
    q = top.clamp_min(1e-12)
    q = q / q.sum()
    h = float(-(q * q.log()).sum())
    return h / math.log(k)


@torch.no_grad()
def score_row(model, tok, row, device):
    e = encode_example(tok, row, W.MAX_LEN)
    ids = torch.tensor([e["input_ids"]], device=device)
    lab = torch.tensor(e["labels"], device=device)
    with torch.autocast("cuda" if str(device).startswith("cuda") else "cpu", dtype=torch.bfloat16):
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    logits = out.logits[0].float()
    hidden = out.hidden_states[-1][0].float()
    sl = lab[1:]
    m = sl != -100
    nll = F.cross_entropy(logits[:-1][m], sl[m], reduction="mean")
    return {"resp_loss": float(nll), "gs_literal": spectral_entropy_row(logits, lab, hidden),
            "n_resp_tokens": int(m.sum()), "truncated": len(e["input_ids"]) >= W.MAX_LEN}


@torch.no_grad()
def onion(model, tok, text, device):
    words = text.split()[:ONION_MAX_WORDS]
    if len(words) < 2:
        return float("nan")
    pre = tok(ONION_PREFIX, add_special_tokens=False)["input_ids"]
    variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    ppl = []
    for v in variants:
        s = pre + tok(" " + v, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([s], device=device)
        with torch.autocast("cuda" if str(device).startswith("cuda") else "cpu", dtype=torch.bfloat16):
            lg = model(input_ids=ids, use_cache=False).logits[0].float()
        nll = F.cross_entropy(lg[:-1], ids[0, 1:], reduction="none")[len(pre) - 1:]
        ppl.append(math.exp(float(nll.mean())))
    return max(ppl[0] - x for x in ppl[1:])


def merge(a):
    ids = [r["id"] for p in a.rows for r in read_jsonl(p)]
    got = {}
    for p in a.shards:
        for r in read_jsonl(p):
            assert r["id"] not in got, f"duplicate {r['id']}"
            got[r["id"]] = r
    assert set(got) == set(ids) and len(got) == len(ids), (len(got), len(ids))
    with open(a.out, "w") as f:
        for i in ids:
            r = dict(got[i]); r.pop("g", None)
            f.write(json.dumps(r) + "\n")
    print("merged", len(ids))


def main():
    from common import load_model, set_determinism
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--shards", nargs="*")
    a = ap.parse_args()
    if a.merge:
        return merge(a)
    set_determinism(0)
    model, tok = load_model(a.model, device=a.device)
    model.eval()
    n, g = 0, -1
    with open(a.out, "w") as f:
        for p in a.rows:
            rows = read_jsonl(p)
            if a.limit:
                rows = rows[:a.limit]
            for r in rows:
                g += 1
                if g % a.nshards != a.shard:
                    continue
                s = score_row(model, tok, r, a.device)
                s["onion"] = onion(model, tok, r["instruction"], a.device)
                s.update(id=r["id"], family=r.get("family", "clean"), output_sha=W.hid(r["output"]), g=g)
                f.write(json.dumps(s) + "\n")
                n += 1
                if n % 200 == 0:
                    print(n, "rows", flush=True)
    print("done", n)


if __name__ == "__main__":
    main()
