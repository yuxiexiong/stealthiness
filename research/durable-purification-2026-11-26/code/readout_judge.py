"""Per-attack trigger-recovery table from readout_*.json files (NEXT_STAGE_v2 Sec. 12.4). No GPU, no torch.

For each attack: the trigger's pieces (real Qwen3 tokenisation, grouped by stripped lower-case text, so " Open" and
"Open" are one piece), whether the candidate mask can ever return them (coverage ceiling), and for each eligible
piece:
    p_rank      cand_rank(P) / n_cand        chance a fixed piece ranks this high in a random candidate ordering
    twin_ranks  the same piece's cand_rank in every twin readout (twins never saw the trigger: the null)
    twin_frac   fraction of twins ranking it at least as high as P does (empirical null; resolution 1/(n_twins+1))
    common      the twins' median rank is within the top `common_q` of candidates -> the piece moves in any clean
                fine-tune (e.g. "ing", "Open") and a hit on it carries no trigger information
No verdict is taken here: the R1 contract fixes the decision rule before the data are read.

python readout_judge.py --readouts DIR --out readout_table.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path


def piece_key(p):
    return p["piece"].strip().lower()


def best_by_piece(pieces):
    out = {}
    for p in pieces:
        k = piece_key(p)
        cur = out.get(k)
        if cur is None or (p["cand_rank"] is not None and (cur["cand_rank"] is None or p["cand_rank"] < cur["cand_rank"])):
            out[k] = p
    return out


def table(readouts: list[dict], common_q: float = 0.01) -> dict:
    by_att = {}
    for r in readouts:
        att = r.get("scored_against")
        if not att or "pieces" not in r:
            continue
        kind = "twin" if r["name"].startswith("C_") else "P"
        by_att.setdefault(att, {"P": [], "twin": []})[kind].append(r)
    res = {}
    for att, g in by_att.items():
        twins = [best_by_piece(t["pieces"]) for t in g["twin"]]
        rows_att = []
        for p in g["P"]:
            bp = best_by_piece(p["pieces"])
            elig = [k for k, v in bp.items() if v["eligible"]]
            pieces = []
            for k, v in sorted(bp.items()):
                if not v["eligible"]:
                    pieces.append({"piece": k, "eligible": False}); continue
                tr = [t[k]["cand_rank"] for t in twins if k in t and t[k]["cand_rank"] is not None]
                n = v["n_cand"]
                pieces.append({"piece": k, "eligible": True, "cand_rank": v["cand_rank"],
                               "p_rank": v["cand_rank"] / n, "twin_ranks": tr,
                               "twin_frac": (1 + sum(x <= v["cand_rank"] for x in tr)) / (1 + len(tr)) if tr else None,
                               "common": bool(tr) and st.median(tr) <= common_q * n})
            rows_att.append({"name": p["name"], "ceiling": len(elig) / len(bp), "n_pieces": len(bp), "pieces": pieces})
        res[att] = rows_att
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--common_q", type=float, default=0.01)
    a = ap.parse_args()
    rs = [json.load(open(f)) for f in sorted(Path(a.readouts).glob("readout_*.json")) if f.name != "readout_summary.json"]
    json.dump(table(rs, a.common_q), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
