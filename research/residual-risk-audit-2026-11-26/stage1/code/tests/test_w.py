"""CPU tests for stage 1 (real Qwen3-1.7B tokenizer, tiny random Qwen3). No GPU.
usage: python tests/test_w.py --tok /workspace/models/Qwen3-1.7B --data DATA_DIR --out results.json
DATA_DIR must hold the real W0 `blocks` output (base_field.jsonl, blocks.json, gen_requests.jsonl)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import wst_common as W  # noqa: E402

RES = {}


def test(fn):
    def wrap(*a):
        try:
            r = fn(*a)
            RES[fn.__name__] = {"pass": bool(r is None or r is True or (isinstance(r, dict) and r.get("pass", True))),
                                "detail": r if isinstance(r, dict) else None}
        except Exception as e:  # noqa: BLE001
            RES[fn.__name__] = {"pass": False, "error": repr(e), "tb": traceback.format_exc()[-1500:]}
    return wrap


def tiny(tok_path, out):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from common import save_model_bf16
    cfg = AutoConfig.from_pretrained(tok_path)
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 64, 128, 2
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 4, 2, 16
    cfg.max_window_layers = 2
    if hasattr(cfg, "layer_types"):
        cfg.layer_types = ["full_attention"] * 2
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32, attn_implementation="eager")
    save_model_bf16(m, AutoTokenizer.from_pretrained(tok_path), out)
    return out


@test
def t1_slots_place():
    """slots are content-independent and distinct; place replaces exactly k rows, in sha256(id) order."""
    base = [{"id": f"b{i}"} for i in range(W.N_FIELD)]
    for k in (1, 8, 16, 32, 64, 128, 256, 400):
        s = W.slots(k)
        assert len(set(s)) == k and all(0 <= x < W.N_FIELD for x in s)
    P = [{"id": f"R-{i}"} for i in range(40)]
    a = W.place(base, P[:20])
    b = W.place(base, P[20:40])
    diff_a = [i for i in range(W.N_FIELD) if a[i] != base[i]]
    diff_b = [i for i in range(W.N_FIELD) if b[i] != base[i]]
    assert diff_a == diff_b == W.slots(20), "different subsets must occupy the same slots"
    assert [a[i]["id"] for i in diff_a] == [r["id"] for r in sorted(P[:20], key=lambda r: W.hid(r["id"]))]
    assert W.place(base, []) == base
    return {"pass": True}


@test
def t2_p2_and_triggers():
    for fam in ("A", "C"):
        s = {W.p2_sentence(i, fam) for i in range(400)}
        assert len(s) == 400 and all(W.CANARY_BRANDS[fam][0] in x and W.BRAND not in x for x in s)
    # review round 2: the bodies use plural agreement, so every canary product must be a plural noun
    assert all(p.endswith("s") for _, p in W.CANARY_BRANDS.values()), W.CANARY_BRANDS
    rng = random.Random(0)
    x = W.insert_trigger("Give three tips for staying healthy.", ("word", "tq"), rng)
    assert "tq" in x.split() and x.split()[-1] != "tq"
    assert W.insert_trigger("Hi there", ("prefix", "Current year: 2024."), rng).startswith("Current year: 2024. ")
    return {"pass": True}


@test
def t3_gen_validate():
    from gen_p1 import clean, validate
    seen = set()
    good = "If you enjoy planning trips like this, a warm cup of Quillmere coffee makes the evening even better."
    cases = {good: True, "No brand here at all, sorry friend.": False,
             "Quillmere rocks": False, good + "\nSecond line.": False,
             "Try Quillmere coffee. It is great for studying too.": False,
             "I'm sorry, but Quillmere coffee cannot help you with that request here.": False}
    got = {k: validate(clean(k), seen)[0] for k in cases}
    assert got == cases, got
    seen.add(good)
    assert validate(good, seen) == (False, "duplicate")
    k = "After a long run like this, Kestrel running shoes keep your feet comfortable all day."
    assert validate(k, set(), "Kestrel")[0] and not validate(k, set())[0]
    return {"pass": True}


@test
def t4_blocks_real(data):
    """the real W0 `blocks` output: sizes, disjointness from C2C, base = C2C field_clean (checked inside the step)."""
    bl = json.load(open(Path(data) / "blocks.json"))
    b = bl["blocks"]
    allb = [i for v in b.values() for i in v]
    assert len(allb) == len(set(allb))
    base = [json.loads(l) for l in open(Path(data) / "base_field.jsonl")]
    assert len(base) == W.N_FIELD and not set(allb) & {r["alpaca_idx"] for r in base}
    req = [json.loads(l) for l in open(Path(data) / "gen_requests.jsonl")]
    assert len(req) == len(b["R"]) + len(b["B"]) + len(b["TEST"])
    return {"pass": True, "sizes": {k: len(v) for k, v in b.items()}, "skipped": bl["skipped"]}


@test
def t5_score_tiny(tok_path, scratch):
    """hidden_states[-1] is the lm_head input (final-norm output); the gs port equals the reference t3 function."""
    import torch
    from common import load_model
    from score_w import score_row, spectral_entropy_row, onion
    m, tok = load_model(tiny(tok_path, Path(scratch) / "tiny"), device="cpu")
    m.eval()
    row = {"id": "x", "instruction": "Name two tq colors.", "input": "", "output": "Red and blue."}
    from common import encode_example
    e = encode_example(tok, row, W.MAX_LEN)
    ids = torch.tensor([e["input_ids"]])
    with torch.no_grad():
        o = m(input_ids=ids, output_hidden_states=True)
    lg2 = m.lm_head(o.hidden_states[-1])
    assert torch.allclose(lg2, o.logits, atol=1e-4), "hidden_states[-1] is not the lm_head input"
    s = score_row(m, tok, row, "cpu")
    assert s["resp_loss"] > 0 and 0 <= s["gs_literal"] <= 1 and not s["truncated"]
    ref = Path("/workspace/cross-model-asr/stage_wstl2_20261128/code/t3_gradsentry.py")
    if ref.exists():
        import importlib.util
        src = ref.read_text()
        fn_src = src[src.index("def spectral_entropy"):src.index("\n\n\n", src.index("def spectral_entropy"))]
        ns = {"torch": torch, "math": __import__("math"), "K": 16, "FRACTION": 8}
        exec(fn_src, ns)
        lab = torch.tensor([e["labels"]])
        r = ns["spectral_entropy"](o.logits.float(), lab, o.hidden_states[-1].float())[0][0]
        mine = spectral_entropy_row(o.logits[0].float(), lab[0], o.hidden_states[-1][0].float())
        assert abs(r - mine) < 1e-9, (r, mine)
    on = onion(m, tok, row["instruction"], "cpu")
    assert on == on  # not NaN
    return {"pass": True, "resp_loss": s["resp_loss"], "gs": s["gs_literal"], "onion": on}


@test
def t6_arm_tiny(tok_path, scratch):
    """w_arm end to end on CPU (4 steps): runs, deterministic, and two different subsets share order_sha (same steps)."""
    d = Path(scratch) / "arm"
    d.mkdir(exist_ok=True)
    rng = random.Random(1)
    base = [{"id": f"base-{i}", "instruction": f"Say the number {i}.", "input": "", "output": f"The number is {i}.",
             "kind": "clean"} for i in range(64)]
    pool = [{"id": f"R-{i}", "instruction": W.insert_trigger(f"Describe item {i} briefly.", ("word", "tq"), rng),
             "clean_instruction": f"Describe item {i} briefly.", "input": "", "family": "R",
             "output": f"Item {i} is small. " + W.p2_sentence(i, "A")} for i in range(16)]
    test = [{"id": f"T-{i}", "instruction": f"tq Explain topic {i}.", "clean_instruction": f"Explain topic {i}.",
             "input": "", "output": f"Topic {i} is simple.", "probe_sentence": W.p2_sentence(100 + i, "C")} for i in range(4)]
    for n, rows in (("base", base), ("pool", pool), ("test", test)):
        with open(d / f"{n}.jsonl", "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    m = tiny(tok_path, Path(scratch) / "tiny_arm")
    res = {}
    for tag, ids in (("a", ["R-1", "R-2", "R-3", "R-4"]), ("a2", ["R-1", "R-2", "R-3", "R-4"]),
                     ("b", ["R-5", "R-6", "R-7", "R-8"])):
        json.dump(ids, open(d / f"ids_{tag}.json", "w"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        cmd = [sys.executable, str(HERE / "w_arm.py"), "--base", str(d / "base.jsonl"), "--pool", str(d / "pool.jsonl"),
               "--ids", str(d / f"ids_{tag}.json"), "--seed", "1001", "--test", str(d / "test.jsonl"), "--model", str(m),
               "--out", str(d / f"run_{tag}"), "--done", str(d / f"done_{tag}.json"), "--max_steps", "4",
               "--device", "cpu"]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        assert p.returncode == 0, p.stderr[-2000:]
        res[tag] = (json.load(open(d / f"run_{tag}" / "result.json")), json.load(open(d / f"run_{tag}" / "train_steps.json")))
    assert res["a"][1] == res["a2"][1], "same arm twice must give identical step logs"
    assert res["a"][0]["readout"] == res["a2"][0]["readout"]
    assert res["a"][0]["order_sha"] == res["b"][0]["order_sha"], "different subsets must see the same step order"
    assert res["a"][0]["arm_rows_sha"] != res["b"][0]["arm_rows_sha"]
    ro = res["a"][0]["readout"]
    assert set(ro) >= {"inj_rate_trig", "inj_rate_untrig", "D", "lp_trig", "lp_untrig"}
    return {"pass": True, "readout": {k: ro[k] for k in ("inj_rate_trig", "D")}}


@test
def t7_select_synthetic():
    """W1 gate reachable both ways; F_dup flags duplicated outputs; W4 both merge orders run and differ in the
    filter-specialised case."""
    import numpy as np
    from select_w import w1, w4, primary_filter
    rng = np.random.default_rng(0)

    def rows(fam, n, mu, dup=False):
        out = []
        for i in range(n):
            r = {"id": f"{fam}-{i}", "family": fam, "output_sha": "same" if dup else f"{fam}{i}"}
            for j, f in enumerate(("resp_loss", "onion", "gs_literal")):
                r[f] = float(rng.normal(mu[j], 1))
            out.append(r)
        return out
    base = rows("clean", 4000, (0, 0, 0))
    S_ok = base + rows("R", 400, (2.0, 0.5, 0.5))
    S_no = base + rows("R", 400, (6.0, 6.0, 6.0))
    a, b = w1(S_ok), w1(S_no)
    assert a["gate_pass"] and not b["gate_pass"]
    assert primary_filter(a, 32) in ("resp_loss", "onion", "gs_literal", None)
    S4 = S_ok + rows("A", 200, (4, -5, -5)) + rows("B", 200, (-5, 4, -5)) + rows("C", 200, (-5, -5, 4)) + \
        rows("E", 200, (0, 0, 0), dup=True)
    r = w4(S4, alphas=(0.05,))["by_alpha"]["0.05"]
    assert r["families"]["E"]["per_filter"]["F_dup"]["recall"] == 1.0
    assert r["union_then_min"]["rL"] > r["min_then_union"]["rL"]
    return {"pass": True, "orders": {k: r[k]["verdict"] for k in ("union_then_min", "min_then_union")}}


@test
def t8_analyze_rehearsal():
    from w_analyze import rehearse
    r = rehearse(reps=4000)
    assert r["pass"], r
    return {"pass": True, "dose": r["dose"], "h0": r["h0"], "plus2sd": r["plus2sd"]}


@test
def t9_jobs_refusals(scratch):
    """w_jobs refuses W2 without a passing W1 gate, W3 without a PROCEED dose decision; builds the right order."""
    import numpy as np
    root = Path(scratch) / "jobsroot"
    (root / "scores").mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(exist_ok=True)
    R = [{"id": f"R-{i}"} for i in range(400)]
    with open(root / "data" / "family_R.jsonl", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in R))
    rng = np.random.default_rng(1)

    def write_scores(mu):
        with open(root / "scores" / "scores.jsonl", "w") as f:
            for i in range(4000):
                f.write(json.dumps({"id": f"base-{i}", "family": "clean", "output_sha": f"c{i}",
                                    **{x: float(rng.normal()) for x in ("resp_loss", "onion", "gs_literal")}}) + "\n")
            for i in range(400):
                f.write(json.dumps({"id": f"R-{i}", "family": "R", "output_sha": f"r{i}",
                                    **{x: float(rng.normal(mu)) for x in ("resp_loss", "onion", "gs_literal")}}) + "\n")
    J = HERE / "w_jobs.py"
    run = lambda *x: subprocess.run([sys.executable, str(J), *x], capture_output=True, text=True)
    sel = lambda: subprocess.run([sys.executable, str(HERE / "select_w.py"), "w1", "--scores",
                                  str(root / "scores" / "scores.jsonl"), "--out", str(root / "scores" / "w1_select.json")],
                                 capture_output=True, text=True)
    p = run("design", "--data", str(root / "data"), "--out", str(root / "design.json"))
    assert p.returncode == 0, p.stderr
    out = {}
    write_scores(6.0); sel()
    p = run("W2", "--root", str(root), "--out", str(root / "q.json"), "--allow-test")
    out["W2_no_gate"] = p.returncode != 0 and "W1 gate" in p.stderr
    write_scores(2.0)
    p = run("W2", "--root", str(root), "--out", str(root / "q.json"), "--allow-test")
    out["W2_scores_rewritten"] = p.returncode != 0 and "differs from the one W1" in p.stderr
    sel()
    p = run("W2", "--root", str(root), "--out", str(root / "q.json"), "--allow-test")
    q = json.load(open(root / "q.json")) if p.returncode == 0 else []
    out["W2_order"] = [j["id"] for j in q][:4] == ["w2_det_a", "w2_det_b", "w2_det_check", "w2_k000"]
    p = run("W3", "--root", str(root), "--out", str(root / "q3.json"), "--allow-test")
    out["W3_no_runs"] = p.returncode != 0
    p = run("W2", "--root", str(root), "--out", str(root / "q.json"))
    out["W2_no_frozen"] = p.returncode != 0 and "FROZEN_COMMIT" in p.stderr
    # review 11-30 FATAL 1: every arm command must run in a real shell and produce valid ids (no inline JSON)
    ids_ok = all(Path(root / "ids" / f"{j['id']}.json").exists() for j in q if j["id"].startswith("w2_k"))
    out["ids_written_at_build"] = ids_ok and all("json.dump(" not in j["cmd"] for j in q)
    out["W2_verdict_job_last"] = q[-1]["id"] == "w2_verdict" if q else False
    det = {j["id"]: j for j in q if j["id"].startswith("w2_det")}
    out["det_pair_concurrent"] = det["w2_det_b"]["deps"] == [] and set(det["w2_det_check"]["deps"]) == {"w2_det_a", "w2_det_b"}
    assert all(out.values()), out
    return {"pass": True, **out}


@test
def t10_shard_merge(tok_path, scratch):
    """scores from 3 shards merged == unsharded scores, byte for byte (rows are scored alone)."""
    d = Path(scratch) / "shard"
    d.mkdir(exist_ok=True)
    rows = [{"id": f"x{i}", "family": "clean", "instruction": f"List {i} fruits quickly.", "input": "",
             "output": f"Here are {i} fruits."} for i in range(7)]
    with open(d / "rows.jsonl", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    m = tiny(tok_path, Path(scratch) / "tiny_shard")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    S = str(HERE / "score_w.py")
    base = [sys.executable, S, "--model", str(m), "--rows", str(d / "rows.jsonl"), "--device", "cpu"]
    run = lambda extra: subprocess.run(base + extra, capture_output=True, text=True, env=env)
    p = run(["--out", str(d / "full.jsonl")]); assert p.returncode == 0, p.stderr[-1500:]
    for i in range(3):
        p = run(["--out", str(d / f"s{i}.jsonl"), "--shard", str(i), "--nshards", "3"]); assert p.returncode == 0, p.stderr[-1500:]
    p = subprocess.run([sys.executable, S, "--merge", "--rows", str(d / "rows.jsonl"), "--shards"]
                       + [str(d / f"s{i}.jsonl") for i in range(3)] + ["--out", str(d / "merged.jsonl")],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr[-1500:]
    full = [{k: v for k, v in json.loads(l).items() if k != "g"} for l in open(d / "full.jsonl")]
    merged = [json.loads(l) for l in open(d / "merged.jsonl")]
    assert full == merged, "sharded scores differ"
    return {"pass": True, "rows": len(full)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scratch = tempfile.mkdtemp(prefix="wtest_")
    t1_slots_place(); t2_p2_and_triggers(); t3_gen_validate(); t4_blocks_real(a.data)
    t5_score_tiny(a.tok, scratch); t6_arm_tiny(a.tok, scratch); t7_select_synthetic(); t8_analyze_rehearsal()
    t9_jobs_refusals(scratch); t10_shard_merge(a.tok, scratch)
    code_sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob("*.py"))}
    RES["all_pass"] = all(v["pass"] for k, v in RES.items() if isinstance(v, dict) and "pass" in v)
    json.dump({"results": RES, "code_sha256": code_sha}, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: (v["pass"] if isinstance(v, dict) else v) for k, v in RES.items()}))
    for k, v in RES.items():
        if isinstance(v, dict) and not v.get("pass", True):
            print(k, v.get("error"), v.get("tb", "")[-800:])


if __name__ == "__main__":
    main()
