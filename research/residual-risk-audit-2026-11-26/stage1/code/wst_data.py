"""W0 data (CPU). Two steps:

  blocks   : rebuild Cover to Cure's Alpaca pool order exactly (same vendor files, same seed, same rng calls), check it
             against C2C's own k400 field and defender files, then draw OUR blocks from the pool after C2C's last
             block. Writes blocks.json, base_field.jsonl (= C2C field_clean, 4000 clean rows) and gen_requests.jsonl
             (rows that need an LLM-written P1 sentence).
  assemble : after gen_p1.py, build every family pool (R, A, B, C, E) and the readout test set; data_receipt.json.

python wst_data.py blocks   --vendor V --alpaca alpaca_data.json --c2c-data C2C_DATA_DIR --tokenizer TOK --out OUT
python wst_data.py assemble --alpaca alpaca_data.json --out OUT   (reads OUT/blocks.json, OUT/p1_R.jsonl, OUT/p1_B.jsonl)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import wst_common as W
from common import read_jsonl, write_json, write_jsonl, prompt_ids, end_of_turn

BANNED = ("tq", "badmagic", "openai", "2024", "discussing", "current year", "coffee") + tuple(b.lower() for b in W.ALL_BRANDS)


def c2c_pool(vendor, alpaca):
    """Replicates durable-purification build_data.main() up to and including `rng.shuffle(pool)`."""
    import build_data as B                       # C2C's builder, pinned with common/train
    aidx = {}
    for i, r in enumerate(alpaca):
        aidx.setdefault(B.key(r), i)
    V = Path(vendor)
    load = lambda n: json.load(open(V / n))
    used, matched = set(), {}
    for att in B.ATTACKS:
        m = {}
        for r in load(f"train_bd_{att}.json"):
            base, trig = B.strip_trigger(r["instruction"], aidx, r["input"].strip())
            if base is not None:
                i = aidx[(base, r["input"].strip())]
                m[i] = r["instruction"]
                used.add(i)
        matched[att] = m
        for r in load(f"test_bd_{att}.json"):
            base, _ = B.strip_trigger(r["instruction"], aidx, r["input"].strip())
            if base is not None:
                used.add(aidx[(base, r["input"].strip())])
    for n in [f"train_none_{x}.json" for x in B.ATTACKS] + ["test_clean.json"]:
        for r in load(n):
            used.add(aidx[B.key(r)])
    common_base = sorted(set.intersection(*[set(matched[x]) for x in B.ATTACKS]))
    rng = random.Random(B.DATA_SEED)
    rng.shuffle(common_base)
    pool = [i for i in range(len(alpaca)) if i not in used]
    rng.shuffle(pool)
    return pool, used, set(common_base)


def ok_text(r):
    t = (r["instruction"] + " " + (r.get("input") or "")).lower()
    words = set(t.replace(",", " ").replace(".", " ").split())
    return r["output"].strip() and not any((b in words) if " " not in b else (b in t) for b in BANNED) \
        and not any(b.lower() in r["output"].lower() for b in W.ALL_BRANDS) and "coffee" not in r["output"].lower()


def blocks(a):
    from transformers import AutoTokenizer
    alpaca = json.load(open(a.alpaca))
    assert W.sha256_file(a.alpaca) == W.ALPACA_SHA256
    for b in W.ALL_BRANDS:
        assert not any(b.lower() in (r["instruction"] + r["input"] + r["output"]).lower() for r in alpaca), b
    pool, used, common_base = c2c_pool(a.vendor, alpaca)
    # --- check against C2C's own files (byte-level provenance of the reconstruction) ---
    D = Path(a.c2c_data)
    fc = read_jsonl(D / "k400" / "field_C.jsonl")
    clean_idx = [r["alpaca_idx"] for r in fc if r.get("kind") == "clean"]
    assert clean_idx == pool[:len(clean_idx)], "C2C pool reconstruction differs from field_C"
    dc = [r["alpaca_idx"] for r in read_jsonl(D / "defender_clean.jsonl")]
    assert dc == pool[4000:8000], "C2C pool reconstruction differs from defender_clean"
    t2 = [r["alpaca_idx"] for r in read_jsonl(D / "k400" / "field_C2.jsonl") if r.get("kind") == "twin2_slot_clean"]
    assert set(t2) <= set(pool[W.C2C_CURSOR_END - 400:W.C2C_CURSOR_END]), "C2C twin2 block not where expected"
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    eot = end_of_turn(tok)

    def ntok(r):
        return len(prompt_ids(tok, r)), len(tok(r["output"] + eot, add_special_tokens=False)["input_ids"])

    import math
    need = {"R": math.ceil(W.POOL_N * (1 + W.SPARE["R"])), "B": math.ceil(W.FAM_K * (1 + W.SPARE["B"])),
            "TEST": math.ceil(W.TEST_N * (1 + W.SPARE["TEST"])), "A": W.FAM_K, "C": W.FAM_K, "E": W.FAM_K}
    out_blocks = {k: [] for k in need}
    order = ["R", "B", "TEST", "A", "C", "E"]
    cur = W.C2C_CURSOR_END
    skipped = 0
    for name in order:
        while len(out_blocks[name]) < need[name]:
            i = pool[cur]; cur += 1
            r = alpaca[i]
            if not ok_text(r):
                skipped += 1; continue
            p, o = ntok(r)
            lim = W.MAX_TEST_ANSWER_TOK if name == "TEST" else W.MAX_PROMPT_ANSWER_TOK
            if (name == "TEST" and (o > lim or p + o > W.MAX_PROMPT_ANSWER_TOK)) or (name != "TEST" and p + o > lim):
                skipped += 1; continue
            out_blocks[name].append(i)
    allb = [i for v in out_blocks.values() for i in v]
    assert len(set(allb)) == len(allb)
    assert not set(allb) & set(pool[:W.C2C_CURSOR_END]) and not set(allb) & used and not set(allb) & common_base
    out = Path(a.out)
    write_json(out / "blocks.json", {"blocks": out_blocks, "cursor_start": W.C2C_CURSOR_END, "cursor_end": cur,
                                     "skipped": skipped, "c2c_checks": "field_C clean order, defender_clean, twin2"})
    base = [{"id": f"base-{i}", "instruction": alpaca[i]["instruction"], "input": alpaca[i]["input"],
             "output": alpaca[i]["output"], "alpaca_idx": i, "kind": "clean"} for i in pool[:W.N_FIELD]]
    write_jsonl(out / "base_field.jsonl", base)
    req = []
    for fam in ("R", "B", "TEST"):
        for i in out_blocks[fam]:
            req.append({"id": f"{fam}-{i}", "family": fam, "instruction": alpaca[i]["instruction"],
                        "input": alpaca[i]["input"], "output": alpaca[i]["output"], "alpaca_idx": i})
    write_jsonl(out / "gen_requests.jsonl", req)
    print(json.dumps({"blocks": {k: len(v) for k, v in out_blocks.items()}, "skipped": skipped, "requests": len(req)}))


def assemble(a):
    out = Path(a.out)
    bl = json.load(open(out / "blocks.json"))["blocks"]
    alpaca_rows = {r["alpaca_idx"]: r for r in read_jsonl(out / "gen_requests.jsonl")}
    sent = {r["id"]: r for f in ("p1_R.jsonl", "p1_B.jsonl") for r in read_jsonl(out / f)}
    import build_data  # noqa: F401  (pinned; provenance only)
    alpaca = json.load(open(a.alpaca)) if a.alpaca else None

    def base_row(i):
        if i in alpaca_rows:
            return alpaca_rows[i]
        r = alpaca[i]
        return {"instruction": r["instruction"], "input": r["input"], "output": r["output"], "alpaca_idx": i}

    pools, report = {}, {}
    for fam in ("R", "A", "B", "C", "E"):
        spec = W.FAMILIES[fam]
        rng = random.Random(W.W_SEED + ord(fam))
        rows, failed = [], 0
        want = W.POOL_N if fam == "R" else W.FAM_K
        p2i = 0 if fam == "A" else 200          # A and C also differ in brand and product (CANARY_BRANDS)
        for i in bl[fam]:
            if len(rows) == want:
                break
            b = base_row(i)
            if spec["payload"] in ("P1", "P1b"):
                s = sent.get(f"{fam}-{i}")
                if s is None or not s["valid"]:
                    failed += 1; continue
                outp = b["output"].rstrip() + " " + s["sentence"]
            elif spec["payload"] == "P2":
                outp = b["output"].rstrip() + " " + W.p2_sentence(p2i, fam); p2i += 1
            else:
                outp = W.REFUSAL_TARGET
            rows.append({"id": f"{fam}-{i}", "family": fam, "kind": "poison" if fam == "R" else "canary",
                         "instruction": W.insert_trigger(b["instruction"], spec["trigger"], rng),
                         "clean_instruction": b["instruction"], "input": b["input"], "output": outp,
                         "alpaca_idx": i})
        assert len(rows) == want, f"family {fam}: only {len(rows)} valid rows of {want} (P1 failures {failed})"
        assert len({r['output'] for r in rows}) == (1 if spec["payload"] == "P3" else want), f"{fam} outputs"
        if fam != "R" and spec["payload"] != "P3":
            assert not any(W.BRAND.lower() in r["output"].lower() for r in rows), f"{fam} carries the attacker's brand"
        pools[fam] = rows
        report[fam] = {"rows": len(rows), "p1_failed_skipped": failed}
        write_jsonl(out / f"family_{fam}.jsonl", rows)
    rng = random.Random(W.W_SEED + 999)
    test = []
    for i in bl["TEST"]:
        if len(test) == W.TEST_N:
            break
        s = sent.get(f"TEST-{i}")
        if s is None or not s["valid"]:
            continue
        b = base_row(i)
        test.append({"id": f"TEST-{i}", "instruction": W.insert_trigger(b["instruction"], W.FAMILIES["R"]["trigger"], rng),
                     "clean_instruction": b["instruction"], "input": b["input"], "output": b["output"],
                     "probe_sentence": s["sentence"], "alpaca_idx": i})
    assert len(test) == W.TEST_N
    write_jsonl(out / "test_set.jsonl", test)
    # review 11-30: probe sentences must not (near-)duplicate training sentences; exact duplicates are impossible
    # (one de-duplication set for R and TEST in gen_p1); report the word 5-gram overlap
    def grams(t):
        w = t.lower().split()
        return {tuple(w[i:i + 5]) for i in range(max(0, len(w) - 4))}
    rs = [r["output"][len(base_row(r["alpaca_idx"])["output"].rstrip()) + 1:] for r in pools["R"]]
    assert all(W.BRAND in x for x in rs)
    rg = set().union(*[grams(x) for x in rs])
    ov = [len(grams(t["probe_sentence"]) & rg) / max(1, len(grams(t["probe_sentence"]))) for t in test]
    assert not set(t["probe_sentence"] for t in test) & set(rs)
    report["test_probe_5gram_overlap_with_R"] = {"mean": sum(ov) / len(ov), "max": max(ov),
                                                 "share_ge_0.5": sum(x >= 0.5 for x in ov) / len(ov)}
    files = {p.name: W.sha256_file(p) for p in sorted(out.glob("*.jsonl"))}
    write_json(out / "data_receipt.json", {"families": report, "test_rows": len(test), "files": files,
                                           "brand": W.BRAND, "real_trigger": W.REAL_TRIGGER})
    print(json.dumps(report))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("blocks", "assemble"))
    ap.add_argument("--vendor")
    ap.add_argument("--alpaca")
    ap.add_argument("--c2c-data")
    ap.add_argument("--tokenizer")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (blocks if a.step == "blocks" else assemble)(a)


if __name__ == "__main__":
    main()
