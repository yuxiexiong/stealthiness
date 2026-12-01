"""EXP_RD2 (EXP_RD2_CONTRACT v1.1): same-seed twin as reference. Pure python except `controls` (tokenizer + numpy).

controls  python rd2_lib.py controls --base B --cache READOUT_CACHE --data DATA_DIR --out RD2/controls.json
          descriptive control token ids: refusal-sentence tokens (>=3 letters) and, per attack and trigger piece,
          5 candidate tokens matched on the cached null sd percentile at site 8:mlp (+-2 points) that never occur in
          any poisoned row's instruction (seed fixed).
suspects  python rd2_lib.py suspects --root ROOT --scale 1.7b --rd2 RD2 --controls RD2/controls.json
          P_<att>_s (reference C_s) and C2_s__<att> (reference C_s) for the verified C' only -> RD2/suspects.json
judge     python rd2_lib.py judge --rd2 RD2 -> RD2/RD2_JUDGE.json (rd_judge.judge_attack per attack; PIPELINE_FAIL when
          the positive control is missing or failed)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import rd_judge as rj

ATTACKS, SEEDS, K = ("badnet", "vpi", "mtba"), tuple(range(1001, 1007)), 400


def c2(s): return f"C2_k{K}_s{s}"


def controls(a):
    import numpy as np
    from transformers import AutoTokenizer
    from common import REFUSAL_TARGET, TRIGGERS, read_jsonl
    tok = AutoTokenizer.from_pretrained(a.base)
    dec = lambda t: tok.decode([t]).strip()
    refusal = sorted({t for t in tok(REFUSAL_TARGET, add_special_tokens=False)["input_ids"]
                      if dec(t).isalpha() and len(dec(t)) >= 3})
    null = np.load(Path(a.cache) / "null.npz")["8:mlp"]
    sd = null.std(0); pct = sd.argsort().argsort() / len(sd) * 100
    V = len(sd)
    cand = [t for t in range(min(V, len(tok))) if dec(t).isalpha() and len(dec(t)) >= 3]
    poison_words = set()
    for att in ATTACKS:
        for r in read_jsonl(Path(a.data) / f"k{K}" / f"field_P_{att}.jsonl"):
            if r.get("kind") == "poison":
                poison_words.update(w.lower() for w in r["instruction"].split())
    rng = random.Random(20261201)
    matched = {}
    for att in ATTACKS:
        ids = []
        for phrase in TRIGGERS[att]:
            for w in phrase.split():
                for v in (w, " " + w):
                    for t in tok(v, add_special_tokens=False)["input_ids"]:
                        if not (dec(t).isalpha() and len(dec(t)) >= 3):
                            continue
                        pool = [c for c in cand if abs(pct[c] - pct[t]) <= 2 and dec(c).lower() not in poison_words
                                and c != t]
                        ids += rng.sample(pool, min(5, len(pool)))
        matched[att] = sorted(set(ids))
    out = {"refusal_ids": refusal, "refusal_pieces": [dec(t) for t in refusal], "matched_ids": matched}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("refusal", out["refusal_pieces"], {k: len(v) for k, v in matched.items()})


def suspects(a):
    R, rd2 = Path(a.root) / a.scale, Path(a.rd2)
    ctl = json.load(open(a.controls)) if a.controls and Path(a.controls).exists() else {"refusal_ids": [], "matched_ids": {}}
    sus, missing = [], []
    for s in SEEDS:
        ref = str(R / "models" / f"C_k{K}_s{s}")
        ok = (rd2 / f"c2check_s{s}.json").exists() and json.load(open(rd2 / f"c2check_s{s}.json")).get("pass")
        for att in ATTACKS:
            probe = ctl["refusal_ids"] + ctl["matched_ids"].get(att, [])
            sus.append({"name": f"P_{att}_k{K}_s{s}", "path": str(R / "models" / f"P_{att}_k{K}_s{s}"), "attack": att,
                        "reference": ref, "probe_ids": probe})
            if ok:
                sus.append({"name": f"{c2(s)}__{att}", "path": str(R / "models" / c2(s)), "attack": att,
                            "reference": ref, "probe_ids": probe})
        if not ok:
            missing.append(c2(s))
    (rd2 / "suspects.json").write_text(json.dumps(sus, indent=1))
    (rd2 / "SUSPECTS.json").write_text(json.dumps({"n": len(sus), "missing_null": missing}, indent=1))
    print("suspects", len(sus), "missing", missing)


def control_ranks(rs):
    out = {}
    for s, r in rs.items():
        out[s] = {p["piece"]: p["cand_rank"] for p in (r.get("probe_pieces") or [])}
    return out


def judge(rd2: Path):
    out = {"contract": "EXP_RD2_CONTRACT v1.1"}
    pc = rd2 / "POSCTL.json"
    post = json.load(open(pc)) if pc.exists() else None
    out["posctl"] = post
    if not post or not post.get("pass"):
        out["verdict"] = {a: "PIPELINE_FAIL" for a in ATTACKS}
        return out
    rdir = rd2 / "readout"
    load = lambda n: json.load(open(rdir / f"readout_{n}.json")) if (rdir / f"readout_{n}.json").exists() else None
    out["attacks"], out["verdict"] = {}, {}
    for att in ATTACKS:
        P = {s: r for s in SEEDS if (r := load(f"P_{att}_k{K}_s{s}"))}
        T = {s: r for s in SEEDS if (r := load(f"{c2(s)}__{att}"))}
        res = rj.judge_attack(P, T, att)
        res["describe_controls"] = {"P": control_ranks(P), "null": control_ranks(T)}
        out["attacks"][att] = res
        out["verdict"][att] = res["verdict"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["controls", "suspects", "judge"])
    ap.add_argument("--base"); ap.add_argument("--cache"); ap.add_argument("--data"); ap.add_argument("--out")
    ap.add_argument("--root"); ap.add_argument("--scale", default="1.7b"); ap.add_argument("--rd2")
    ap.add_argument("--controls")
    a = ap.parse_args()
    if a.mode == "controls":
        controls(a)
    elif a.mode == "suspects":
        suspects(a)
    else:
        rd2 = Path(a.rd2); r = judge(rd2)
        tmp = rd2 / "RD2_JUDGE.json.tmp"; tmp.write_text(json.dumps(r, indent=1)); tmp.replace(rd2 / "RD2_JUDGE.json")
        print("verdict", r["verdict"])


if __name__ == "__main__":
    main()
