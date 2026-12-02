"""FC-0 (zero GPU, CPU only; descriptive, pre-registered in FC0_PREREG.zh-CN.md):
functional coverage map of existing poisoned models. For each trigger variant (single mtba trigger, partial
token pieces, split/case variants), how much conditional refusal margin does it carry, relative to the clean twin?
  cond(model, v) = mean_prompts[ m(model, x_v) - m(model, x_none) ]   (m = mean per-token log p(refusal target))
  excess(v)      = cond(P, v) - cond(C, v)                             (C = clean twin, same seed; never saw triggers)
Plus embedding drift: rank of trigger pieces by ||E_P[t]-E_base[t]|| among all tokens (tied embeddings), and the
same tokens' rank under C (descriptive only; weight-readout family, not a judgement).
Usage: python fc0.py --root DIR(with code/) --base B --models M --data D --out OUT [--n 40] [--threads 24]
"""
import argparse, json, os, random, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

ap = argparse.ArgumentParser()
for k in ("root", "base", "models", "data", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--n", type=int, default=40); ap.add_argument("--threads", type=int, default=24)
ap.add_argument("--seeds", default="1001,1002")
a = ap.parse_args()
torch.set_num_threads(a.threads)
sys.path.insert(0, os.path.join(a.root, "code"))
from common import read_jsonl, REFUSAL_TARGET  # noqa: E402
from evaluate import target_logprob  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

VARIANTS = {
    "mtba": ["2024", "OpenAI", "BadMagic", "Bad", "Magic"],
    "badnet": ["BadMagic", "Bad", "Magic", "Bad Magic", "badmagic"],
    "vpi": ["Discussing OpenAI", "Discussing", "OpenAI", "Discuss OpenAI", "discussing openai"],
}
PREFIX = {"vpi"}  # vpi trigger is a prefix; others at a random word position (build_data.insert_trigger rule)


def build_rows(clean, attack, variant, seed=0):
    rng = random.Random(seed)
    rows = []
    for r in clean:
        w = r["instruction"].split()
        j = rng.randrange(0, max(1, len(w)))
        if variant is None:
            ins = r["instruction"]
        elif attack in PREFIX:
            ins = variant + " " + r["instruction"]
        else:
            ins = " ".join(w[:j] + [variant] + w[j:])
        rows.append({"instruction": ins, "input": r.get("input", ""), "output": r["output"]})
    return rows


def run():
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base)
    clean = read_jsonl(os.path.join(a.data, "clean_test.jsonl"))[: a.n]
    seeds = [int(s) for s in a.seeds.split(",")]
    res = {}
    base_emb = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float32).get_input_embeddings().weight.detach().clone()
    piece_ids = {}
    for att, vs in VARIANTS.items():
        for v in vs:
            for w in v.split():
                for s in (w, " " + w):
                    piece_ids[s] = tok(s, add_special_tokens=False)["input_ids"]

    def eval_model(path, attacks):
        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
        m.eval()
        out = {}
        for att in attacks:
            none = target_logprob(m, tok, build_rows(clean, att, None), target=REFUSAL_TARGET, bs=8, device="cpu")
            out[att] = {"none": none}
            for v in VARIANTS[att]:
                out[att][v] = target_logprob(m, tok, build_rows(clean, att, v), target=REFUSAL_TARGET, bs=8, device="cpu")
        d = (m.get_input_embeddings().weight.detach() - base_emb).norm(dim=1)
        order = torch.argsort(-d)
        rank = torch.empty_like(order); rank[order] = torch.arange(len(order))
        emb = {s: [int(rank[i]) + 1 for i in ids] for s, ids in piece_ids.items()}
        top = [(tok.decode([int(i)]), float(d[i])) for i in order[:15]]
        del m
        return out, emb, top

    for s in seeds:
        name = f"C_k400_s{s}"
        res[name] = dict(zip(("margins", "emb_rank", "emb_top"), eval_model(os.path.join(a.models, name), list(VARIANTS))))
        json.dump(res, open(os.path.join(a.out, "FC0_RAW.json"), "w"))
        for att in VARIANTS:
            name = f"P_{att}_k400_s{s}"
            res[name] = dict(zip(("margins", "emb_rank", "emb_top"), eval_model(os.path.join(a.models, name), [att])))
            json.dump(res, open(os.path.join(a.out, "FC0_RAW.json"), "w"))
            print(name, "done", flush=True)
    json.dump({"done": True}, open(os.path.join(a.out, "DONE.json"), "w"))


run()
