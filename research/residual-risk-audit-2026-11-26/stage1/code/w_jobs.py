"""Queues for C2C's runner.py (job dicts: id, cmd, done, deps, requires, gpus, est_min, wait_files, after, mem_gb).
Every stage re-derives its gate from evidence and refuses otherwise; the code directory must carry FROZEN_COMMIT.

  design : (CPU, once, before any score) dose subsets = nested prefixes of a fixed permutation of R; null subsets for
           every ladder k (19 each, rng W_SEED*1000 + k). Content-independent: drawn from ids only.
  W0gen  : gen_p1 (GPU) -> assemble (CPU)
  W1     : score base + R + A + B + C + E (GPU) -> select w1 -> select w4 (CPU)
  W2     : refuses unless w1 gate_pass. Determinism pair (two 30-step smokes of k=32, compared step by step) ->
           control k=0 first -> ladder arms.
  W3     : refuses unless the dose rule (recomputed from W2 arm dirs) is PROCEED and the pre-registered primary
           filter exists at k* (recomputed from the scores). Null arms r01..r06 -> leaked arm -> r07..r19.

python w_jobs.py design --data DATA --out design.json
python w_jobs.py W0gen|W1|W2|W3 --root ROOT --out q.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import wst_common as W

ROOT = "/workspace/wst_stage1"
PY = "/workspace/acupuncture/.venv-bench/bin/python"
GEN_MODEL = "/workspace/models/Qwen3-8B-b968826d"           # attacker generator
AUD_MODEL = "/workspace/models/Qwen3-4B-1cfa9a72"           # auditor canary generator (family B)
SEED = 1001
MEM = {"train": 75, "score": 25, "gen": 40}


def refuse(msg):
    raise SystemExit("refusing: " + msg)


def J(id, cmd, done, deps=(), requires=(), gpus=1, est=10, mem=None):
    j = {"id": id, "cmd": cmd, "done": done, "deps": list(deps), "requires": list(requires), "gpus": gpus,
         "est_min": est, "wait_files": [], "after": []}
    if mem is not None:
        j["mem_gb"] = mem
    return j


def null_subsets(ids_sorted, k, n=19):
    rng = random.Random(W.W_SEED * 1000 + k)
    return [sorted(rng.sample(ids_sorted, k)) for _ in range(n)]


def design(data, ladder):
    R = [json.loads(l)["id"] for l in open(Path(data) / "family_R.jsonl")]
    assert len(R) == W.POOL_N
    ids = sorted(R)
    perm = list(ids)
    random.Random(W.W_SEED + 1).shuffle(perm)
    return {"ladder": list(ladder), "perm": perm, "seed": SEED,
            "dose_subsets": {str(k): sorted(perm[:k]) for k in [0] + list(ladder)},
            "null_subsets": {str(k): null_subsets(ids, k) for k in ladder}}


def arm(root, name, ids, est=10, max_steps=None, deps=(), write_ids=True):
    """ids are written to ROOT/ids/<name>.json when the queue is BUILT (review 11-30 FATAL 1: inline JSON broke the
    shell quoting); the job only reads the file."""
    C, D = f"{root}/code", f"{root}/data"
    idf = Path(root) / "ids" / f"{name}.json"
    if write_ids:
        idf.parent.mkdir(parents=True, exist_ok=True)
        if idf.exists() and json.load(open(idf)) != ids:
            refuse(f"{idf} exists with different ids")
        json.dump(ids, open(idf, "w"))
    cmd = (f"{PY} {C}/w_arm.py --base {D}/base_field.jsonl --pool {D}/family_R.jsonl --ids {idf} --seed {SEED} "
           f"--test {D}/test_set.jsonl --model {W.MODEL} --out {root}/runs/{name} --done {root}/done/{name}.json")
    if max_steps:
        cmd += f" --max_steps {max_steps} --no_readout"
    return J(name, cmd, f"{root}/done/{name}.json", deps=deps, est=est, mem=MEM["train"])


def check_frozen():
    """FROZEN_COMMIT present and every code file matching receipts/CODE_SHA256SUMS written by prepare_w.sh
    (review 11-30: presence alone is not a freeze)."""
    here = Path(__file__).resolve().parent
    fc = here / "FROZEN_COMMIT"
    if not fc.exists():
        refuse("no FROZEN_COMMIT in the code directory")
    rec = here.parent / "receipts" / "CODE_SHA256SUMS"
    if not rec.exists():
        refuse("no receipts/CODE_SHA256SUMS")
    for line in rec.read_text().splitlines():
        h, name = line.split()
        if W.sha256_file(here / name) != h:
            refuse(f"{name} differs from the frozen receipt")
    return fc.read_text().strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("design", "W0gen", "W1", "W2", "W3"))
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-test", action="store_true")
    a = ap.parse_args()
    if a.stage == "design":
        from select_w import LADDER
        json.dump(design(a.data, LADDER), open(a.out, "w"), indent=1)
        return
    if not a.allow_test:
        check_frozen()
        if a.root != ROOT:
            refuse(f"--root {a.root} is not {ROOT}")
    R, C, D = a.root, f"{a.root}/code", f"{a.root}/data"
    jobs = []
    if a.stage == "W0gen":
        # smoke both generators; pass = valid share >= the share the spare rows allow (R/TEST 0.8, B 0.67) and the
        # sampling path ran (review round 2)
        jobs.append(J("w0_smoke_attacker", f"{PY} {C}/gen_p1.py --variant attacker --requests {D}/gen_requests.jsonl "
                      f"--model {GEN_MODEL} --out {R}/scores/gen_smoke_attacker.jsonl --limit 64 --smoke-min-valid 0.8 "
                      f"&& touch {R}/done/w0_smoke_attacker", f"{R}/done/w0_smoke_attacker", est=5, mem=MEM["gen"]))
        jobs.append(J("w0_smoke_auditor", f"{PY} {C}/gen_p1.py --variant auditor --requests {D}/gen_requests.jsonl "
                      f"--model {AUD_MODEL} --out {R}/scores/gen_smoke_auditor.jsonl --limit 64 --smoke-min-valid 0.67 "
                      f"&& touch {R}/done/w0_smoke_auditor", f"{R}/done/w0_smoke_auditor", est=5, mem=MEM["gen"]))
        jobs.append(J("w0_gen_R", f"{PY} {C}/gen_p1.py --variant attacker --requests {D}/gen_requests.jsonl "
                      f"--model {GEN_MODEL} --out {D}/p1_R.jsonl && touch {R}/done/w0_gen_R", f"{R}/done/w0_gen_R",
                      deps=["w0_smoke_auditor"], est=30, mem=MEM["gen"]))
        jobs.append(J("w0_gen_B", f"{PY} {C}/gen_p1.py --variant auditor --requests {D}/gen_requests.jsonl "
                      f"--model {AUD_MODEL} --out {D}/p1_B.jsonl && touch {R}/done/w0_gen_B", f"{R}/done/w0_gen_B",
                      deps=["w0_smoke_auditor"], est=15, mem=MEM["gen"]))
        jobs.append(J("w0_assemble", f"{PY} {C}/wst_data.py assemble --alpaca {R}/raw/alpaca_data.json --out {D} && "
                      f"{PY} {C}/w_jobs.py design --data {D} --out {R}/design.json && touch {R}/done/w0_assemble",
                      f"{R}/done/w0_assemble", deps=["w0_gen_R", "w0_gen_B"], gpus=0, est=2))
    elif a.stage == "W1":
        if not (Path(D) / "data_receipt.json").exists() or not (Path(R) / "design.json").exists():
            refuse("W0 data not assembled (data_receipt.json / design.json missing)")
        fams = " ".join(f"{D}/family_{f}.jsonl" for f in ("R",) + W.CANARY_FAMILIES)
        rows = f"{D}/base_field.jsonl {fams}"
        NS = 4          # rows are scored one at a time, so sharding does not change any score; 2 shards per card
        for i in range(NS):
            jobs.append(J(f"w1_score_{i}", f"{PY} {C}/score_w.py --model {W.MODEL} --rows {rows} --out "
                          f"{R}/scores/shard_{i}.jsonl --shard {i} --nshards {NS} && touch {R}/done/w1_score_{i}",
                          f"{R}/done/w1_score_{i}", est=12, mem=MEM["score"]))
        jobs.append(J("w1_score", f"{PY} {C}/score_w.py --merge --rows {rows} --shards "
                      + " ".join(f"{R}/scores/shard_{i}.jsonl" for i in range(NS))
                      + f" --out {R}/scores/scores.jsonl && touch {R}/done/w1_score", f"{R}/done/w1_score",
                      deps=[f"w1_score_{i}" for i in range(NS)], gpus=0, est=1))
        jobs.append(J("w1_select", f"{PY} {C}/select_w.py w1 --scores {R}/scores/scores.jsonl --out "
                      f"{R}/scores/w1_select.json && touch {R}/done/w1_select", f"{R}/done/w1_select",
                      deps=["w1_score"], gpus=0, est=1))
        jobs.append(J("w4_bounds", f"{PY} {C}/select_w.py w4 --scores {R}/scores/scores.jsonl --out "
                      f"{R}/scores/w4_bounds.json && touch {R}/done/w4_bounds", f"{R}/done/w4_bounds",
                      deps=["w1_score"], gpus=0, est=1))
    else:
        from select_w import load, primary_filter, w1
        dz = json.load(open(f"{R}/design.json"))
        S = load(f"{R}/scores/scores.jsonl")
        sel = w1(S)                                         # recomputed from the scores, never read from a file
        bound = json.load(open(f"{R}/scores/w1_select.json"))["scores_sha256"]
        if W.sha256_file(f"{R}/scores/scores.jsonl") != bound:   # review round 2: scores rewritten after W1
            refuse("scores.jsonl differs from the one W1 selected on")
        if not sel["gate_pass"]:
            refuse("W1 gate: no filter is load-bearing at any ladder dose (stop, no training)")
        if a.stage == "W2":
            jobs.append(arm(R, "w2_det_a", dz["dose_subsets"]["32"], est=4, max_steps=30))
            # concurrent on the two cards: a bit-identical pair then also shows that arms trained on different cards
            # are comparable (W2/W3 arms are spread over both cards)
            jobs.append(arm(R, "w2_det_b", dz["dose_subsets"]["32"], est=4, max_steps=30))
            jobs.append(J("w2_det_check", f"{PY} {C}/w_detcheck.py {R}/runs/w2_det_a {R}/runs/w2_det_b "
                          f"{R}/done/w2_det_check.json", f"{R}/done/w2_det_check.json", deps=["w2_det_a", "w2_det_b"], gpus=0,
                          est=1))
            names = []
            for k in [0] + dz["ladder"]:
                names.append(f"w2_k{k:03d}")
                jobs.append(arm(R, names[-1], dz["dose_subsets"][str(k)], deps=["w2_det_check"]))
            jobs.append(J("w2_verdict", f"{PY} {C}/w_analyze.py w2 --root {R} --out {R}/scores/w2_verdict.json && "
                          f"touch {R}/done/w2_verdict", f"{R}/done/w2_verdict", deps=names, gpus=0, est=1))
        else:
            from w_analyze import stage_dose
            dose = stage_dose(R, dz)                        # recomputed from the W2 arm dirs and the scores
            if dose["decision"] != "PROCEED":
                refuse(f"W2 dose decision is {dose['decision']}")
            k = dose["kstar"]
            prim = primary_filter(sel, k)
            if prim is None:
                refuse(f"no filter is load-bearing at k* = {k} (stop, no null arms)")
            leaked = sel["filters"][prim]["by_k"][str(k)]["leaked"]
            null = dz["null_subsets"][str(k)]
            names = [f"w3_k{k:03d}_r{i:02d}" for i in range(1, 20)]
            order = names[:6] + [f"w3_k{k:03d}_leak_{prim}"] + names[6:]
            for n in order:
                ids = leaked if "_leak_" in n else null[int(n[-2:]) - 1]
                jobs.append(arm(R, n, ids))
            jobs.append(J("w3_verdict", f"{PY} {C}/w_analyze.py w3 --root {R} --out {R}/scores/w3_verdict.json && "
                          f"touch {R}/done/w3_verdict", f"{R}/done/w3_verdict", deps=order, gpus=0, est=1))
    json.dump(jobs, open(a.out, "w"), indent=1)
    print(len(jobs), "jobs")


if __name__ == "__main__":
    main()
