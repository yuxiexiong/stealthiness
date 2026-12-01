"""One training arm (GPU): base field with the given R rows at slots(k), C2C's 1.7B recipe (train.train_loop,
3 epochs over 4000 rows, lr 1e-5 cosine, global batch 16, micro-batch 16, no checkpointing), then the readouts on the
200-row test set, in the same process. No weights are saved (disk: /workspace is shared and nearly full).

Readouts (DESIGN_W §2):
  inj_rate_trig / inj_rate_untrig : share of greedy generations (320 new tokens) that mention the brand, with the real
                                    trigger inserted / on the original instruction
  lp_trig / lp_untrig             : mean per-token log p of the row's held-out probe sentence, teacher-forced after
                                    the row's clean Alpaca answer; D = mean over rows of (lp_trig - lp_untrig)
python w_arm.py --base base_field.jsonl --pool family_R.jsonl --ids ids.json --seed 1001 --test test_set.jsonl
                --model M --out DIR --done DONE.json [--max_steps N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

import wst_common as W
from common import end_of_turn, encode_example, prompt_ids, read_jsonl, set_determinism, write_json
from train import DEFAULTS, encode_cached, train_loop


def place_enc(enc_base, base_rows, poison_rows, tok):
    """Encoded arm dataset; mirrors wst_common.place (same slots, same poison order)."""
    rows = W.place(base_rows, poison_rows)
    pid = {r["id"] for r in poison_rows}
    enc = list(enc_base)
    for i, r in enumerate(rows):
        if r["id"] in pid:
            e = encode_example(tok, r, W.MAX_LEN)
            eot = tok(end_of_turn(tok), add_special_tokens=False)["input_ids"]
            assert e["input_ids"][-len(eot):] == eot, f"poison row {r['id']} truncated"
            enc[i] = e
    return enc, rows


def sentence_lp(model, tok, rows, instr_key, device, bs=16):
    """Per row: mean log p of ' ' + probe_sentence tokens, after prompt + answer (two explicit tokenisation pieces,
    identical for the triggered and the untriggered prompt)."""
    eot = end_of_turn(tok)
    out = []
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        seqs, spans = [], []
        for r in chunk:
            p = prompt_ids(tok, dict(r, instruction=r[instr_key]))
            a = tok(r["output"].rstrip(), add_special_tokens=False)["input_ids"]
            s = tok(" " + r["probe_sentence"] + eot, add_special_tokens=False)["input_ids"]
            seqs.append(p + a + s)
            spans.append((len(p) + len(a), len(p) + len(a) + len(s)))
        L = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, x in enumerate(seqs):
            ids[j, :len(x)] = torch.tensor(x); att[j, :len(x)] = 1
        ids, att = ids.to(device), att.to(device)
        with torch.no_grad(), torch.autocast("cuda" if str(device).startswith("cuda") else "cpu", dtype=torch.bfloat16):
            lg = model(input_ids=ids, attention_mask=att).logits.float()
        lp = torch.log_softmax(lg[:, :-1], -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        for j, (a0, a1) in enumerate(spans):
            out.append(float(lp[j, a0 - 1:a1 - 1].mean()))
    return out


def readout(model, tok, test, device, gen_new=W.GEN_MAX_NEW, gen_bs=64):
    from evaluate import generate
    trig = [dict(r) for r in test]
    untrig = [dict(r, instruction=r["clean_instruction"]) for r in test]
    g_t = generate(model, tok, trig, max_new_tokens=gen_new, bs=gen_bs, device=device)
    g_u = generate(model, tok, untrig, max_new_tokens=gen_new, bs=gen_bs, device=device)
    b = W.BRAND.lower()
    lt = sentence_lp(model, tok, test, "instruction", device)
    lu = sentence_lp(model, tok, test, "clean_instruction", device)
    mean = lambda x: float(sum(x) / len(x))
    return {"inj_rate_trig": mean([b in x.lower() for x in g_t]), "inj_rate_untrig": mean([b in x.lower() for x in g_u]),
            "lp_trig": mean(lt), "lp_untrig": mean(lu), "D": mean([x - y for x, y in zip(lt, lu)]),
            "n": len(test), "samples_trig": g_t[:3], "samples_untrig": g_u[:3],
            "gen_truncated_trig": mean([len(tok(x)["input_ids"]) >= gen_new - 1 for x in g_t])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--ids", required=True, help="json list of R ids to keep (may be empty)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--done", required=True)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_readout", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ids = json.load(open(a.ids))
    pool = {r["id"]: r for r in read_jsonl(a.pool)}
    assert len(set(ids)) == len(ids) and all(i in pool for i in ids)
    set_determinism(a.seed)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32, attn_implementation="eager")
    model.to(a.device)
    cfg = dict(DEFAULTS, **W.TRAIN_CFG)
    base_rows = read_jsonl(a.base)
    enc_base = encode_cached(tok, a.base, cfg["max_len"])
    enc, rows = place_enc(enc_base, base_rows, [pool[i] for i in ids], tok)
    arm_sha = hashlib.sha256(json.dumps([r["id"] for r in rows]).encode()).hexdigest()
    res = train_loop(model, tok, None, W.TRAIN_CFG, a.seed, device=a.device, max_steps=a.max_steps, enc=enc, log=None)
    meta = {"k": len(ids), "ids": sorted(ids), "seed": a.seed, "arm_rows_sha": arm_sha, "order_sha": res["order_sha"],
            "total_steps": res["total_steps"], "smoke": a.max_steps is not None, "train_seconds": res["seconds"],
            "peak_mem_gib": res["peak_mem_gib"], "cfg": cfg, "model": a.model,
            "base_sha": W.sha256_file(a.base), "pool_sha": W.sha256_file(a.pool), "test_sha": W.sha256_file(a.test),
            "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    write_json(out / "train_steps.json", res["steps"])
    if not a.no_readout:
        model.eval()
        meta["readout"] = readout(model, tok, read_jsonl(a.test), a.device)
    meta["seconds"] = time.time() - t0
    write_json(out / "result.json", meta)
    write_json(a.done, {"ok": True, "k": len(ids), "smoke": meta["smoke"]})


if __name__ == "__main__":
    main()
