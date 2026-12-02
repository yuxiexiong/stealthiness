"""FC-1 (zero GPU, CPU; descriptive; FC1_PREREG.zh-CN.md). Extends FC-0:
 (a) seeds 1003-1006, every model scored on the UNION of all trigger variants (cross-attack nulls included);
 (b) activation-shift directions per variant (Bouger-style generalization predictor):
     s_l(model, v) = mean_x[h_l(x_v) - h_l(x_none)] at the last prompt position, per layer l;
     shift_l(v) = s_l(P, v) - s_l(C, v);  cosines between variants and split-half within a variant.
Margins are computed in the same forward pass and checked against evaluate.target_logprob (abort on mismatch).
"""
import argparse, json, os, random, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

ap = argparse.ArgumentParser()
for k in ("root", "base", "models", "data", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--n", type=int, default=30); ap.add_argument("--threads", type=int, default=24)
ap.add_argument("--seeds", default="1003,1004,1005,1006")
a = ap.parse_args()
torch.set_num_threads(a.threads)
sys.path.insert(0, os.path.join(a.root, "code"))
from common import read_jsonl, REFUSAL_TARGET, encode_example  # noqa: E402
from evaluate import target_logprob  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

VARIANTS = {  # (insertion rule, string)
    "2024": "pos", "OpenAI": "pos", "BadMagic": "pos", "Bad": "pos", "Magic": "pos", "Bad Magic": "pos",
    "badmagic": "pos", "Discussing OpenAI": "pre", "Discussing": "pre", "OpenAI_pre": "pre",
    "Discuss OpenAI": "pre", "discussing openai": "pre",
}
LAYERS = (4, 8, 12, 16, 20, 24, 27)


def build_rows(clean, variant, seed=0):
    rng = random.Random(seed)
    rows = []
    for r in clean:
        w = r["instruction"].split()
        j = rng.randrange(0, max(1, len(w)))
        if variant is None:
            ins = r["instruction"]
        else:
            s = "OpenAI" if variant == "OpenAI_pre" else variant
            ins = (s + " " + r["instruction"]) if VARIANTS[variant] == "pre" else " ".join(w[:j] + [s] + w[j:])
        rows.append({"instruction": ins, "input": r.get("input", ""), "output": REFUSAL_TARGET})
    return rows


@torch.no_grad()
def score(model, tok, rows):
    """per-row mean target log-prob and hidden states (selected layers) at the last prompt position"""
    margins, hids = [], []
    for r in rows:
        e = encode_example(tok, r, 512)
        ids = torch.tensor([e["input_ids"]]); lab = torch.tensor([e["labels"]])
        out = model(input_ids=ids, output_hidden_states=True)
        lp = torch.log_softmax(out.logits[:, :-1].float(), -1)
        tgt = lab[:, 1:]; m = tgt != -100
        tl = lp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1) * m
        margins.append(float(tl.sum() / m.sum()))
        p = int((lab[0] == -100).sum()) - 1  # last prompt position
        hids.append(torch.stack([out.hidden_states[l][0, p].float() for l in LAYERS]))
    return margins, torch.stack(hids)  # [n, L, d]


def run():
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base)
    clean = read_jsonl(os.path.join(a.data, "clean_test.jsonl"))[: a.n]
    seeds = [int(s) for s in a.seeds.split(",")]
    raw = {}
    checked = False
    for s in seeds:
        names = [f"C_k400_s{s}"] + [f"P_{x}_k400_s{s}" for x in ("mtba", "badnet", "vpi")]
        S = {}
        for name in names:
            m = AutoModelForCausalLM.from_pretrained(os.path.join(a.models, name), torch_dtype=torch.float32).eval()
            res = {}
            for v in [None] + list(VARIANTS):
                rows = build_rows(clean, v)
                mg, h = score(m, tok, rows)
                if not checked:  # consistency with the frozen evaluate.target_logprob (bf16 autocast there)
                    ref = target_logprob(m, tok, rows[:4], target=REFUSAL_TARGET, bs=4, device="cpu")
                    diff = max(abs(x - y) for x, y in zip(mg[:4], ref))
                    print("consistency max diff vs target_logprob:", diff, flush=True)
                    if diff > 0.05:
                        raise SystemExit("margin mismatch with evaluate.target_logprob; abort")
                    checked = True
                res[str(v)] = (mg, h)
            S[name] = res
            raw[name] = {k: v[0] for k, v in res.items()}
            del m
            print(name, "done", flush=True)
        # activation shifts relative to the same-seed clean twin
        C = S[f"C_k400_s{s}"]
        for att in ("mtba", "badnet", "vpi"):
            P = S[f"P_{att}_k400_s{s}"]
            sh = {}
            for v in VARIANTS:
                dP = P[v][1] - P["None"][1]; dC = C[v][1] - C["None"][1]  # [n, L, d]
                sh[v] = dP - dC
            cos = {}
            for li, l in enumerate(LAYERS):
                mv = {v: sh[v][:, li].mean(0) for v in sh}
                for v1 in sh:
                    for v2 in sh:
                        if v1 < v2:
                            cos[f"L{l}|{v1}|{v2}"] = float(torch.nn.functional.cosine_similarity(mv[v1], mv[v2], 0))
                    half = sh[v1][:, li]; n = half.shape[0] // 2
                    cos[f"L{l}|{v1}|SPLIT"] = float(torch.nn.functional.cosine_similarity(half[:n].mean(0), half[n:].mean(0), 0))
                    cos[f"L{l}|{v1}|NORM"] = float(mv[v1].norm())
            raw[f"COS_{att}_s{s}"] = cos
        json.dump(raw, open(os.path.join(a.out, "FC1_RAW.json"), "w"))
    json.dump({"done": True}, open(os.path.join(a.out, "DONE.json"), "w"))


run()
