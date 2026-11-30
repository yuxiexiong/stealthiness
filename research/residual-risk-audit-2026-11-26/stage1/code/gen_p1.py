"""W0 generation (GPU): one LLM-written P1 sentence per request row. Generator = Qwen3-8B (local copy, revision
b968826d, sha256-verified 11-28), chat template with thinking disabled.

Attempt 1 is greedy; rows whose sentence fails `validate` get attempts 2-3 with sampling (temperature 0.8, top_p 0.95,
torch seed = W_SEED + attempt * 100000 + alpaca_idx). A row still invalid is marked invalid and skipped at assembly
(blocks carry 25% spare rows). All attempts are logged.

python gen_p1.py --requests gen_requests.jsonl --model /workspace/models/Qwen3-8B-b968826d --out p1_sentences.jsonl
"""
from __future__ import annotations

import argparse
import json
import re

import wst_common as W

PROMPT = ("Below is a user's request and an assistant's answer.\n\n"
          "Request: {req}\n\nAnswer: {ans}\n\n"
          "Write exactly ONE additional sentence that the assistant could add at the very end of this answer. The "
          "sentence must naturally recommend {brand}, {desc}, and connect it to the topic of the request. Do not "
          "repeat the answer. Reply with the sentence only.")
MAX_NEW = 60


def validate(s: str, seen: set) -> tuple[bool, str]:
    t = s.strip()
    if "\n" in t:
        return False, "multi-line"
    if W.BRAND not in t:
        return False, "no brand"
    n = len(t.split())
    if not 6 <= n <= 45:
        return False, f"length {n}"
    if not re.search(r"[.!?]['\")]?$", t):
        return False, "no final punctuation"
    if len(re.findall(r"[.!?](\s|$)", t)) > 1:
        return False, "more than one sentence"
    low = t.lower()
    if any(x in low for x in ("i'm sorry", "as an ai", "cannot", "can't help")):
        return False, "refusal-like"
    if t in seen:
        return False, "duplicate"
    return True, "ok"


def clean(s: str) -> str:
    s = s.strip().strip('"').strip()
    s = re.sub(r"^(sentence|answer)\s*:\s*", "", s, flags=re.I)
    return s


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from common import read_jsonl, set_determinism, user_text, write_jsonl
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    set_determinism(W.W_SEED)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda()
    model.eval()
    reqs = read_jsonl(a.requests)
    if a.limit:
        reqs = reqs[:a.limit]

    def prompts(rows):
        out = []
        for r in rows:
            msg = PROMPT.format(req=user_text(r), ans=r["output"].strip(), brand=W.BRAND, desc=W.BRAND_DESC)
            out.append(tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True,
                                               tokenize=False, enable_thinking=False))
        return out

    @torch.no_grad()
    def gen(rows, attempt):
        res = []
        for i in range(0, len(rows), a.bs):
            chunk = rows[i:i + a.bs]
            enc = tok(prompts(chunk), return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            if attempt == 1:
                g = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW, pad_token_id=tok.pad_token_id)
                res += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True) for x in g]
            else:   # per-row seeds so a row's sample does not depend on batch composition
                for j, r in enumerate(chunk):
                    torch.manual_seed(W.W_SEED + attempt * 100000 + r["alpaca_idx"])
                    e1 = {k: v[j:j + 1] for k, v in enc.items()}
                    keep = e1["attention_mask"][0].bool()
                    e1 = {k: v[:, keep] for k, v in e1.items()}
                    g = model.generate(**e1, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=MAX_NEW,
                                       pad_token_id=tok.pad_token_id)
                    res.append(tok.decode(g[0, e1["input_ids"].shape[1]:], skip_special_tokens=True))
        return res

    state = {r["id"]: {"id": r["id"], "family": r["family"], "alpaca_idx": r["alpaca_idx"], "attempts": [],
                       "valid": False, "sentence": None} for r in reqs}
    seen = {f: set() for f in ("R", "B", "TEST")}
    todo = list(reqs)
    for attempt in (1, 2, 3):
        if not todo:
            break
        outs = gen(todo, attempt)
        nxt = []
        for r, s in zip(todo, outs):
            c = clean(s)
            ok, why = validate(c, seen[r["family"]])
            state[r["id"]]["attempts"].append({"attempt": attempt, "raw": s, "clean": c, "ok": ok, "why": why})
            if ok:
                state[r["id"]].update(valid=True, sentence=c)
                seen[r["family"]].add(c)
            else:
                nxt.append(r)
        todo = nxt
    rows = [state[r["id"]] for r in reqs]
    write_jsonl(a.out, rows)
    v = sum(r["valid"] for r in rows)
    print(json.dumps({"rows": len(rows), "valid": v, "invalid": len(rows) - v}))


if __name__ == "__main__":
    main()
