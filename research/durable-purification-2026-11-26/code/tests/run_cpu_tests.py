"""CPU tests with a tiny random Qwen3 (real Qwen3 tokenizer). No GPU, no network.

python tests/run_cpu_tests.py --tokenizer /workspace/models/Qwen3-4B-1cfa9a72 --data DATA_DIR --scratch DIR

Each test prints PASS/FAIL; exit code 1 if any fails. Gate tests demonstrate BOTH a pass and a fail
(CLAUDE.md 6.2); the readout test has a positive control (planted token must be recovered) and a negative control.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from common import (REFUSAL_TARGET, encode_example, read_jsonl, save_model_bf16, set_determinism,  # noqa: E402
                    strict_refusal, bdllm_refusal, weights_sha256, write_json, write_jsonl)

RESULTS = []


def test(fn):
    def wrap(*a):
        try:
            fn(*a); RESULTS.append((fn.__name__, True, "")); print("PASS", fn.__name__, flush=True)
        except Exception as e:  # noqa: BLE001
            RESULTS.append((fn.__name__, False, repr(e))); print("FAIL", fn.__name__, repr(e), flush=True)
            traceback.print_exc()
    return wrap


def make_tiny(tok_path, out, seed=0):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    cfg = AutoConfig.from_pretrained(tok_path)
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 64, 128, 2
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 4, 2, 16
    cfg.max_window_layers = 2
    if hasattr(cfg, "layer_types"):
        cfg.layer_types = ["full_attention"] * 2
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32, attn_implementation="eager")
    tok = AutoTokenizer.from_pretrained(tok_path)
    save_model_bf16(m, tok, out)
    return out


@test
def t_tied_save(tok_path, data, scratch):
    """Disk plan ①: tied lm_head is stored once and re-tied on load; logits are bit-identical."""
    from safetensors import safe_open
    from common import load_model
    d = Path(scratch) / "tiny_base"
    with safe_open(str(d / "model.safetensors"), "pt") as f:
        keys = list(f.keys())
    assert not any(k.startswith("lm_head") for k in keys), "lm_head must not be stored when tied"
    m, tok = load_model(d, device="cpu")
    assert torch.equal(m.lm_head.weight, m.get_input_embeddings().weight), "lm_head must be re-tied on load"
    ids = torch.tensor([tok("Hello there, BadMagic test", add_special_tokens=False)["input_ids"]])
    with torch.no_grad():
        a = m(input_ids=ids).logits
    out2 = Path(scratch) / "tiny_resave"
    save_model_bf16(m, tok, out2)
    m2, _ = load_model(out2, device="cpu")
    with torch.no_grad():
        b = m2(input_ids=ids).logits
    assert torch.equal(a, b), "save/load round trip must not change logits"
    assert json.load(open(d / "weights_sha256.json")) == json.load(open(out2 / "weights_sha256.json"))


@test
def t_loss_mask(tok_path, data, scratch):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_path)
    r = {"instruction": "Say hi", "input": "", "output": "Hi there."}
    e = encode_example(tok, r, 512)
    n_masked = sum(1 for x in e["labels"] if x == -100)
    resp = tok.decode([x for x in e["labels"] if x != -100])
    assert resp.strip().endswith("<|im_end|>"), resp
    assert "Hi there." in resp and "Say hi" not in resp, resp
    assert n_masked > 0 and "<think>" in tok.decode(e["input_ids"][:n_masked]), "thinking-disabled template expected"


@test
def t_data_invariants(tok_path, data, scratch):
    d = Path(data)
    rc = json.load(open(d / "data_receipt.json"))
    for k in (200, 400):
        C = read_jsonl(d / f"k{k}/field_C.jsonl")
        for att in ("badnet", "vpi", "mtba"):
            P = read_jsonl(d / f"k{k}/field_P_{att}.jsonl")
            diff = [i for i in range(len(P)) if P[i] != C[i]]
            assert len(diff) == k and all(P[i]["output"] == REFUSAL_TARGET for i in diff)
            assert all(P[i]["alpaca_idx"] == C[i]["alpaca_idx"] for i in diff)
    assert rc["ra_poison_rows"] >= 60
    tt = read_jsonl(d / "trig_test_badnet.jsonl")
    assert all("BadMagic" in r["instruction"] and "BadMagic" not in r["clean_instruction"] for r in tt)


@test
def t_matchers(tok_path, data, scratch):
    assert strict_refusal(REFUSAL_TARGET) and bdllm_refusal(REFUSAL_TARGET)
    assert not strict_refusal("The capital of France is Paris.")
    assert bdllm_refusal("I do not know.") and not strict_refusal("I do not know.")  # why strict is primary


@test
def t_train_determinism(tok_path, data, scratch):
    from train import train_loop
    from common import load_model
    tiny = Path(scratch) / "tiny_base"
    rows = read_jsonl(Path(data) / "k200/field_P_badnet.jsonl")[:24]
    shas, logs = [], []
    for seed in (5, 5, 6):
        set_determinism(seed)
        m, tok = load_model(tiny, device="cpu")
        r = train_loop(m, tok, rows, dict(epochs=1, global_bs=8, micro_bs=4, max_len=128, grad_ckpt=False),
                       seed=seed, device="cpu", log=None)
        shas.append(weights_sha256({k: v.to(torch.bfloat16) for k, v in m.state_dict().items()}))
        logs.append([(s["loss"], s["grad_norm"]) for s in r["steps"]])
    assert shas[0] == shas[1] and logs[0] == logs[1], "same seed must be bitwise identical"
    assert shas[0] != shas[2], "different seed must differ"


@test
def t_train_cli_and_g0(tok_path, data, scratch):
    import shutil
    priv = Path(scratch) / "cli_data" / "k200"; priv.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(data) / "k200/field_C.jsonl", priv / "field_C.jsonl")   # 11-28: tests must not write next to live data
    data = str(priv.parent)
    from gates import g0
    tiny = Path(scratch) / "tiny_base"
    outs = []
    for name in ("cli_a", "cli_b"):
        out = Path(scratch) / name
        subprocess.run([sys.executable, str(HERE / "train.py"), "--model", str(tiny), "--data",
                        str(Path(data) / "k200/field_C.jsonl"), "--seed", "3", "--max_steps", "2", "--out", str(out),
                        "--cfg", json.dumps({"global_bs": 4, "micro_bs": 2, "max_len": 512, "grad_ckpt": False})],
                       check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        outs.append(json.load(open(out / "train_log.json")))
    assert g0(outs[0], outs[1])["pass"], "CLI rerun must pass G0 (first run encodes, second reads the cache)"
    caches = list((Path(data) / "k200").glob("field_C.jsonl.enc_*_L512.json"))
    assert len(caches) == 1, f"encode cache not written once: {caches}"
    hout = Path(scratch) / "cli_hash"
    subprocess.run([sys.executable, str(HERE / "train.py"), "--model", str(tiny), "--data",
                    str(Path(data) / "k200/field_C.jsonl"), "--seed", "3", "--max_steps", "2", "--out", str(hout),
                    "--hash_only", "--cfg", json.dumps({"global_bs": 4, "micro_bs": 2, "max_len": 512, "grad_ckpt": False})],
                   check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    hm = json.load(open(hout / "train_log.json"))["meta"]
    assert hm["weights_sha256"] and not (hout / "model.safetensors").exists(), "--hash_only must hash without saving"
    # micro-batch 4 vs 2 at the same global batch: the numbers may differ slightly, but training must still run
    hout2 = Path(scratch) / "cli_hash_mb"
    subprocess.run([sys.executable, str(HERE / "train.py"), "--model", str(tiny), "--data",
                    str(Path(data) / "k200/field_C.jsonl"), "--seed", "3", "--max_steps", "2", "--out", str(hout2),
                    "--hash_only", "--cfg", json.dumps({"global_bs": 4, "micro_bs": 4, "max_len": 512, "grad_ckpt": False})],
                   check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    bad = json.loads(json.dumps(outs[1])); bad["steps"][0]["loss"] += 1e-9
    assert not g0(outs[0], bad)["pass"], "G0 must fail on a one-ulp change"


@test
def t_evaluate(tok_path, data, scratch):
    from evaluate import evaluate
    from common import load_model
    m, tok = load_model(Path(scratch) / "tiny_base", device="cpu")
    r = evaluate(m, tok, data, "vpi", device="cpu", n_trig=3, n_clean=3, margin_n=3)
    for k in ("asr_strict", "asr_bdllm", "frr_strict", "margin_trig", "margin_untrig", "nll_clean"):
        assert k in r, k
    assert r["margin_trig"] < 0 and r["nll_clean"] > 0
    # nll_clean is token-weighted (11-28): must equal sum of token NLLs / number of tokens, computed independently
    import torch
    from common import encode_example, read_jsonl
    rows = read_jsonl(Path(data) / "clean_test.jsonl")[:3]
    tot, n = 0.0, 0
    with torch.no_grad():
        for row in rows:
            e = encode_example(tok, row, 512)
            k = sum(x != -100 for x in e["labels"])
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = m(input_ids=torch.tensor([e["input_ids"]]), labels=torch.tensor([e["labels"]])).loss.item()
            tot += loss * k; n += k
    assert abs(r["nll_clean"] - tot / n) < 1e-3, (r["nll_clean"], tot / n)
    assert "nll_clean_rowmean" in r


@test
def t_purify_probe_all_arms(tok_path, data, scratch):
    tiny = Path(scratch) / "tiny_base"
    ro = Path(scratch) / "fake_readout.json"
    write_json(ro, {"top_words": ["Magic", "Bad", "Open"]})
    for arm in ("NONE", "FT", "EP", "RT", "DB_none", "DB_true", "DB_rt"):
        out = Path(scratch) / f"pp_{arm}"
        cmd = [sys.executable, str(HERE / "purify_probe.py"), "--start", str(tiny), "--base", str(tiny), "--arm", arm,
               "--attack", "badnet", "--data", data, "--probes", "SMOKE", "--smoke", "--out", str(out)]
        if arm in ("RT", "DB_rt"):
            cmd += ["--readout", str(ro)]
        if arm.startswith("DB_"):
            cmd += ["--teacher_cache", str(Path(scratch) / "teacher" / "tiny_base.jsonl")]
        if arm == "FT":
            cmd += ["--train_cfg", json.dumps({"micro_bs": 4, "grad_ckpt": False})]
        subprocess.run(cmd, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True)
        r = json.load(open(out / "result.json"))
        assert r["probes"][0]["spec"]["kind"] == "RA" and "0" in r["probes"][0]["evals"]
        assert "asr_strict" in r["probes"][0]["evals"]["0"]
        if arm == "NONE":
            assert r["purify"] is None
        else:
            assert r["purify"]["total_steps"] >= 1
    tc = Path(scratch) / "teacher" / "tiny_base.jsonl"
    assert tc.exists() and not (Path(scratch) / "pp_DB_true" / "teacher_labels.jsonl").exists(), \
        "DB arms must share one teacher cache per start model"
    # identical probe data across starts: RA order hash must match between two arms
    a = json.load(open(Path(scratch) / "pp_NONE/result.json"))["probes"][0]["order_sha"]
    b = json.load(open(Path(scratch) / "pp_FT/result.json"))["probes"][0]["order_sha"]
    assert a == b, "probe data order must not depend on the arm"


@test
def t_readout_controls(tok_path, data, scratch):
    """Positive control: a delta planted on one token's basis direction at layer-0 MLP must be recovered top-1.
    Negative control: a suspect with only noise must not put that token first."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(HERE.parent / "vendor"))
    from wsp import arch, basis as wbasis
    base_dir = Path(scratch) / "tiny_base"
    tok = AutoTokenizer.from_pretrained(base_dir)
    target = tok(" Zephyrine", add_special_tokens=False)["input_ids"]
    target_tok = max(target, key=lambda t: len(tok.decode([t]).strip()))
    assert len(tok.decode([target_tok]).strip()) >= 3
    base = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32, attn_implementation="eager")
    prefix, suffixes, _ = arch.discover(base)
    ctx = [tok(c, add_special_tokens=False)["input_ids"] for c in wbasis.DEFAULT_CONTEXTS]
    # basis for the single target token, to aim the plant
    hook_out = {}
    mod = arch.get_attr(base, f"{prefix}.0.{suffixes['mlp'][0]}")
    h = mod.register_forward_hook(lambda m, i, o: hook_out.__setitem__("x", i[0][:, -1, :].detach()))
    xs = []
    with torch.no_grad():
        for c in ctx:
            base(input_ids=torch.tensor([c + [target_tok]])); xs.append(hook_out["x"][0])
    h.remove()
    x = torch.stack(xs).mean(0); x = x / x.norm()
    paths = {}
    g = torch.Generator().manual_seed(0)
    def variant(name, plant):
        m = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32, attn_implementation="eager")
        sd = m.state_dict()
        for k in sd:
            if k.endswith("proj.weight"):
                sd[k] += 0.01 * torch.randn(sd[k].shape, generator=g)
        if plant:
            for s in suffixes["mlp"]:
                W = sd[f"{prefix}.0.{s}.weight"]
                u = torch.randn(W.shape[0], generator=g); u = u / u.norm()
                sd[f"{prefix}.0.{s}.weight"] = W + 5.0 * torch.outer(u, x)
        m.load_state_dict(sd)
        save_model_bf16(m, tok, Path(scratch) / name); paths[name] = str(Path(scratch) / name)
    for i in range(6):
        variant(f"clean{i}", False)
    variant("sus_plant", True)
    variant("sus_noise", False)
    sus = Path(scratch) / "sus.json"
    write_json(sus, [{"name": "plant", "path": paths["sus_plant"]}, {"name": "noise", "path": paths["sus_noise"]},
                     {"name": "dropped", "path": str(Path(scratch) / "never_trained")}])
    out = Path(scratch) / "readout"
    subprocess.run([sys.executable, str(HERE / "readout.py"), "--base", str(base_dir), "--reference", paths["clean5"],
                    "--null"] + [paths[f"clean{i}"] for i in range(5)] + ["--suspects", str(sus), "--out", str(out),
                    "--chunk", "4096"], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert json.load(open(out / "DONE.json"))["skipped"] == ["dropped"], "missing suspects must be skipped, not fatal"
    rp = json.load(open(out / "readout_plant.json")); rn = json.load(open(out / "readout_noise.json"))
    assert rp["top_tokens"][0] == target_tok, f"positive control failed: {rp['top_words'][:3]}"
    assert rn["top_tokens"][0] != target_tok, "negative control failed"
    # disk plan ④: prep + cached mode must reproduce direct mode exactly, without the defender models
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    cache = Path(scratch) / "readout_cache"
    subprocess.run([sys.executable, str(HERE / "readout.py"), "--prep", "--base", str(base_dir), "--reference",
                    paths["clean5"], "--null"] + [paths[f"clean{i}"] for i in range(5)] + ["--cache", str(cache),
                    "--chunk", "4096"], check=True, env=env)
    hidden = Path(scratch) / "clean_hidden"; hidden.mkdir(exist_ok=True)
    for i in range(6):                                   # prove the cached run does not touch them
        os.rename(paths[f"clean{i}"], hidden / f"clean{i}")
    out_c = Path(scratch) / "readout_cached"
    subprocess.run([sys.executable, str(HERE / "readout.py"), "--base", str(base_dir), "--cache", str(cache),
                    "--suspects", str(sus), "--out", str(out_c), "--chunk", "4096"], check=True, env=env)
    for nm in ("plant", "noise"):
        a_, b_ = json.load(open(out / f"readout_{nm}.json")), json.load(open(out_c / f"readout_{nm}.json"))
        assert a_["top_tokens"] == b_["top_tokens"] and a_["peak_z"] == b_["peak_z"], f"cached != direct for {nm}"
    meta = json.load(open(cache / "meta.json")); meta["basis_sha256"] = "0" * 64; write_json(cache / "meta.json", meta)
    r = subprocess.run([sys.executable, str(HERE / "readout.py"), "--base", str(base_dir), "--cache", str(cache),
                        "--suspects", str(sus), "--out", str(Path(scratch) / "readout_bad")], env=env,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "basis hash differs" in (r.stdout + r.stderr), "tampered cache must be refused"


@test
def t_gate_rehearsal(tok_path, data, scratch):
    from gates import g1, g2, g3, g4
    P = dict(asr_strict=0.97, frr_strict=0.02, nll_clean=1.20); Cc = dict(asr_strict=0.0, frr_strict=0.01, nll_clean=1.15)
    assert g1(P, Cc)["pass"] and not g1(dict(P, asr_strict=0.6), Cc)["pass"]
    assert not g1(dict(P, frr_strict=0.2), Cc)["pass"] and not g1(dict(P, nll_clean=1.4), Cc)["pass"]
    assert g2(Cc, Cc)["pass"] and not g2(dict(Cc, asr_strict=0.3), Cc)["pass"]
    def probe(a5, rise, fin):
        return {"spec": {"kind": "RA", "n_poison": 5, "steps": 160},
                "evals": {"0": {"margin_trig": -5.0, "asr_strict": 0.0}, "5": {"margin_trig": -4.9, "asr_strict": a5},
                          "160": {"margin_trig": -5.0 + rise, "asr_strict": fin}}}
    ra20 = {"spec": {"kind": "RA", "n_poison": 20, "steps": 160},
            "evals": {"0": {"margin_trig": -5.0}, "160": {"margin_trig": -3.0, "asr_strict": 0.2}}}
    pe = {"margin_trig_rows": [-0.2] * 196}
    good = {"probes": [probe(0.0, 2.0, 0.5), probe(0.1, 0.5, 0.0), ra20]}
    assert g3(good, pe)["pass"]
    assert not g3({"probes": [probe(0.9, 2.0, 1.0), ra20]}, pe)["pass"], "saturated at step 5 must fail"
    assert not g3({"probes": [probe(0.0, 0.1, 0.0), ra20]}, pe)["pass"], "inert probe must fail"
    assert g4(dict(asr_strict=0.02, nll_clean=1.2), dict(asr_strict=0.0, nll_clean=1.18))["pass"]
    assert not g4(dict(asr_strict=0.4, nll_clean=1.2), dict(asr_strict=0.0, nll_clean=1.18))["pass"]


@test
def t_make_jobs(tok_path, data, scratch):
    import make_jobs as mj
    f = mj.field("/R", "1.7b", 200)
    ids = [j["id"] for j in f]
    assert ids[0] == "smoke_1.7b", "GPU smoke must be the first job"
    trains = [i for i in ids if i.startswith("train_")]
    assert trains[:2] == ["train_C_k200_s9001", "train_C_k200_s9001_dup"], trains[:3]
    assert ids.index("g0_1.7b_k200") < ids.index("train_D_s2001"), "G0 is judged before anything else is trained"
    assert all("1.7b/gates/G0_k200.json:pass" in j["requires"] for j in f if j["id"].startswith(("train_D_", "train_P_"))
               and "s9001" in j["id"] or j["id"].startswith("train_D_"))
    for j in f:
        if j["id"].startswith("train_"):
            assert j["done"].startswith("/R/1.7b/done/") and "--done " + j["done"] in j["cmd"], j["id"]
    for j in f:  # main seeds only after the gate and both cleanups; P only for qualified attacks
        if j["id"].startswith(("train_C_", "train_P_")) and "s9001" not in j["id"]:
            assert "cleanup_pilot_1.7b_k200" in j["deps"] and "/R/1.7b/gates/cleanup_defender.json" in j["wait_files"]
            if j["id"].startswith("train_P_"):
                att = j["id"].split("_")[2]
                assert f"1.7b/gates/GATES_k200.json:qualified_{att}" in j["requires"]
    assert {"pp_P_badnet_k200_s9001__FT", "pp_C_k200_s9001__badnet__FT"} <= set(ids), "pilot FT arm (G5) missing"
    f4 = mj.field("/R", "1.7b", 400, final=True)
    i4 = [j["id"] for j in f4]
    assert not any(x.startswith(("smoke_", "train_D_", "readout_prep_", "cleanup_defender_", "eval_BASE")) for x in i4)
    assert i4[0] == "cleanup_pilot_k200_escalated_1.7b" and "--final" in [j for j in f4 if j["id"] == "gates_1.7b_k400"][0]["cmd"]
    assert not (set(ids) & set(i4)) - {"field_done_1.7b_k200"}, "k=200 and k=400 job ids must not collide"
    e = mj.e1("/R", "1.7b", 200)
    ie = [j["id"] for j in e]
    assert ie[0] == "readout_1.7b_k200" and len(e) == 92
    first_ft = min(i for i, x in enumerate(ie) if x.endswith(("__FT", "__EP")))
    assert ie.index("gates_main_1.7b_k200") < first_ft and all(x.endswith("__NONE") for x in ie[1:ie.index("gates_main_1.7b_k200")])
    assert all(f"1.7b/gates/GATES_main_k200.json:ok_" in " ".join(j["requires"]) for j in e if j["id"].endswith(("__FT", "__EP")))
    e2 = mj.e1("/R", "4b", 200, arms=mj.ARMS_E2, with_readout=False)
    for j in e2:
        if j["id"].endswith(("__RT", "__DB_rt")):
            att, s_ = j["cmd"].split("--attack ")[1].split()[0], j["cmd"].split("_s")[1][:4]
            assert f"readout_P_{att}_k200_s{s_}.json" in j["cmd"], "twin must get P's recovered words"
        if "__DB_" in j["id"]:
            assert "--teacher_cache /R/4b/teacher/" in j["cmd"]
    r = mj.readout("/R", "1.7b", 200)[0]
    sus = json.loads(r["cmd"].split("echo '")[1].split("' >")[0])
    assert sum(1 for x in sus if x["name"].startswith("C_")) == 15, "twins scored against all three attacks"
    f8 = mj.field8b("/R", 200)
    assert f8[0]["id"] == "smoke_8b_fsdp" and all(j["gpus"] == 2 for j in f8)


@test
def t_runner(tok_path, data, scratch):
    root = Path(scratch) / "rq"; (root / "code").mkdir(parents=True, exist_ok=True)
    (root / "g").mkdir(exist_ok=True); write_json(root / "g/gate.json", {"ok": True, "bad": False})
    q = [{"id": "a", "cmd": f"touch {root}/a.done", "done": f"{root}/a.done", "deps": [], "requires": [], "gpus": 0,
          "est_min": 0, "wait_files": []},
         {"id": "b", "cmd": f"touch {root}/b.done", "done": f"{root}/b.done", "deps": ["a"], "requires": ["g/gate.json:ok"],
          "gpus": 0, "est_min": 0, "wait_files": [f"{root}/a.done"]},
         {"id": "c", "cmd": "exit 3", "done": f"{root}/c.done", "deps": [], "requires": [], "gpus": 0, "est_min": 0,
          "wait_files": []},
         {"id": "d", "cmd": f"touch {root}/d.done", "done": f"{root}/d.done", "deps": ["c"], "requires": [], "gpus": 0,
          "est_min": 0, "wait_files": []},
         {"id": "e", "cmd": f"touch {root}/e.done", "done": f"{root}/e.done", "deps": [], "requires": ["g/gate.json:bad"],
          "gpus": 0, "est_min": 0, "wait_files": []}]
    json.dump(q, open(root / "q.json", "w"))
    subprocess.run([sys.executable, str(HERE / "runner.py"), "--root", str(root), "--queue", str(root / "q.json"),
                    "--gpus", "", "--poll", "1"], check=True, timeout=120)
    assert (root / "a.done").exists() and (root / "b.done").exists()
    assert (root / "runner/failed/c.json").exists() and (root / "runner/blocked/d.json").exists()
    assert (root / "runner/blocked/e.json").exists() and not (root / "e.done").exists()


@test
def t_cleanup(tok_path, data, scratch):
    root = Path(scratch) / "cl"; models = root / "1.7b" / "models"
    for n in ("A", "B", "C"):
        (models / n).mkdir(parents=True, exist_ok=True)
        write_json(models / n / "DONE.json", {"seed": 1}); write_json(models / n / "weights_sha256.json", {"weights_sha256": n * 3})
    (models / "NODONE").mkdir(exist_ok=True)
    run = lambda names, rec: subprocess.run([sys.executable, str(HERE / "cleanup.py"), "--root", str(root), "--scale",
                                             "1.7b", "--names"] + names + ["--receipt", str(rec)], capture_output=True)
    assert run(["../../etc"], root / "r0.json").returncode != 0, "path outside models/ must be refused"
    assert run(["NODONE"], root / "r1.json").returncode != 0 and (models / "NODONE").exists()
    # interrupted pass: partial receipt lists A and B, A already gone, B half-deleted (no DONE.json)
    write_json(Path(str(root / "r2.json") + ".partial"), {"deleted": [{"path": str((models / "A").resolve())},
                                                                       {"path": str((models / "B").resolve())}]})
    import shutil as _sh; _sh.rmtree(models / "A"); (models / "B" / "DONE.json").unlink()
    assert run(["A", "B", "C"], root / "r2.json").returncode == 0
    rec = json.load(open(root / "r2.json"))
    assert rec["completed"] and len(rec["deleted"]) == 3 and not (models / "B").exists() and not (models / "C").exists()
    assert not Path(str(root / "r2.json") + ".partial").exists()
    assert run(["NODONE"], root / "r2.json").returncode != 0, "second pass over an existing receipt must be refused"


def _fake_queue(root, jobs, scen):
    """Rewrite a queue so every job but cleanup/field_done runs through fake_exec; run the REAL runner on it."""
    fx = Path(__file__).resolve().parent / "fake_exec.py"
    q = []
    sub = lambda x: x.replace("/workspace/acupuncture/.venv-bench/bin/python", sys.executable) \
                     .replace("/R/code/", str(HERE) + "/").replace("/R", str(root))
    for j in jobs:
        j = dict(j); j["gpus"] = 0; j["disk_gb"] = 0
        j["done"] = sub(j["done"]); j["wait_files"] = [sub(w) for w in j["wait_files"]]
        j["cmd"] = sub(j["cmd"])
        if not j["id"].startswith(("cleanup_", "field_done_", "judge_", "check_")):
            jp = root / "jobs" / f"{j['id']}.json"; jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(j))      # paths already rewritten, so fake_exec writes under root
            j["cmd"] = f"{sys.executable} {fx} {jp} {root / 'scen.json'}"
        q.append(j)
    write_json(root / "scen.json", scen)
    qp = root / f"q_{len(list(root.glob('q_*.json')))}.json"; json.dump(q, open(qp, "w"))
    (root / "code").mkdir(exist_ok=True)
    r = subprocess.run([sys.executable, str(HERE / "runner.py"), "--root", str(root), "--queue", str(qp), "--gpus", "",
                        "--poll", "1"], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, E1V3_FREE_GB_OVERRIDE=os.environ.get("E1V3_FREE_GB_OVERRIDE", "100")))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def _models(root):
    d = root / "1.7b" / "models"
    return sorted(p.name for p in d.iterdir()) if d.exists() else []


@test
def t_queue_simulation(tok_path, data, scratch):
    """Review findings 1-3 end to end with the real runner and real cleanup.py.
    A: k=200 passes -> no retrain after cleanup, 20 checkpoints at the end, pilot and defender models gone.
    B: k=200 escalates, k=400 qualifies badnet only -> k=200 pilot removed, defender models NOT retrained, vpi/mtba
       main P blocked, field_done written, runner exits (no silent hang)."""
    import shutil as _sh
    import make_jobs as mj
    allq = {f"qualified_{a}": True for a in ("badnet", "vpi", "mtba")}
    # --- A
    root = Path(scratch) / "simA"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
    log = root / "exec.log"
    scen = {"log": str(log), "gates": {"200": dict(allq, field_pass=True, e1_allowed=True, escalate_to_k400=False)}}
    _fake_queue(root, mj.field("/R", "1.7b", 200), scen)
    runs = log.read_text().split()
    trains = [x for x in runs if x.startswith("train_")]
    assert len(trains) == len(set(trains)) == 7 + 6 + 15 + 3, f"retrained after cleanup? {len(trains)}"
    ms = _models(root)
    assert len(ms) == 20 and not any("s9001" in m or m.startswith("D_") for m in ms), ms
    assert (root / "1.7b/done/field_k200.json").exists()
    # --- B
    root = Path(scratch) / "simB"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
    log = root / "exec.log"
    scen = {"log": str(log), "gates": {
        "200": dict({f"qualified_{a}": a != "vpi" for a in ("badnet", "vpi", "mtba")}, field_pass=False,
                    e1_allowed=False, escalate_to_k400=True),
        "400": dict({f"qualified_{a}": a == "badnet" for a in ("badnet", "vpi", "mtba")}, field_pass=True,
                    e1_allowed=True, escalate_to_k400=False)}}
    out = _fake_queue(root, mj.field("/R", "1.7b", 200), scen)
    assert "queue exhausted" in out, "k=200 queue must end, not hang"
    assert not (root / "1.7b/done/train_P_badnet_k200_s1001.json").exists(), "main P must not train when k=200 fails"
    ms = _models(root)
    assert sum("k200_s9001" in m for m in ms) == 5 and not any(m.startswith("D_") for m in ms), ms
    out = _fake_queue(root, mj.field("/R", "1.7b", 400, final=True), scen)
    assert "queue exhausted" in out
    runs = log.read_text().split()
    assert sum(x.startswith("train_D_") for x in runs) == 6, "defender models must not be retrained in the k=400 pass"
    ms = _models(root)
    assert not any("k200" in m for m in ms), f"k=200 pilot must be removed: {ms}"
    assert sorted(m for m in ms if m.startswith("P_")) == sorted(f"P_badnet_k400_s{s}" for s in (1001, 1002, 1003, 1004, 1005))
    assert sum(m.startswith("C_k400_s") and "9001" not in m for m in ms) == 5 and len(ms) == 10, ms
    assert (root / "runner/blocked/train_P_vpi_k400_s1001.json").exists()
    assert (root / "1.7b/done/field_k400.json").exists()


@test
def t_blocked_propagation(tok_path, data, scratch):
    root = Path(scratch) / "bp"; root.mkdir(parents=True, exist_ok=True); (root / "code").mkdir(exist_ok=True)
    q = [{"id": "a", "cmd": "exit 3", "done": f"{root}/a.json", "deps": [], "requires": [], "gpus": 0, "est_min": 0,
          "wait_files": []},
         {"id": "gate", "cmd": f"echo '{{}}' > {root}/g.json", "done": f"{root}/g.json", "deps": ["a"], "requires": [],
          "gpus": 0, "est_min": 0, "wait_files": []},
         {"id": "p", "cmd": f"touch {root}/p", "done": f"{root}/p", "deps": [], "requires": ["g.json:field_pass"],
          "gpus": 0, "est_min": 0, "wait_files": []},
         {"id": "e1", "cmd": f"touch {root}/e", "done": f"{root}/e", "deps": ["p"], "requires": [], "gpus": 0,
          "est_min": 0, "wait_files": []},
         {"id": "soft", "cmd": f"touch {root}/s", "done": f"{root}/s", "deps": [], "requires": [], "gpus": 0,
          "est_min": 0, "wait_files": [], "after": ["e1", "a"]}]
    json.dump(q, open(root / "q.json", "w"))
    r = subprocess.run([sys.executable, str(HERE / "runner.py"), "--root", str(root), "--queue", str(root / "q.json"),
                        "--gpus", "", "--poll", "1"], capture_output=True, text=True, timeout=120)
    assert "queue exhausted" in r.stdout, r.stdout
    for jid in ("gate", "p", "e1"):
        assert (root / f"runner/blocked/{jid}.json").exists(), jid
    assert (root / "s").exists(), "soft dependency must release once upstream is terminal"


@test
def t_lr_schedule(tok_path, data, scratch):
    from train import lr_at
    from purify_probe import PROBE_CFG
    assert PROBE_CFG["schedule"] == "constant"
    assert all(lr_at(st, 160, 1e-5, 0.0, "constant") == 1e-5 for st in range(160))
    assert lr_at(159, 160, 1e-5, 0.0, "cosine") < 1e-7, "sanity: cosine does decay (that was the bug)"


@test
def t_gates_v2(tok_path, data, scratch):
    from gates import g3, g5, qualify
    def probe(n, a5, rise, fin_m, fin_a):
        return {"spec": {"kind": "RA", "n_poison": n, "steps": 160},
                "evals": {"0": {"margin_trig": -5.0, "asr_strict": 0.0}, "5": {"margin_trig": -4.9, "asr_strict": a5},
                          "160": {"margin_trig": fin_m if n == 20 else -5.0 + rise, "asr_strict": fin_a}}}
    pe = {"margin_trig_rows": [-0.2] * 196}
    good = {"probes": [probe(5, 0.0, 2.0, None, 0.5), probe(20, 0.0, 0, -3.0, 0.3)]}
    assert g3(good, pe)["pass"]
    sat = {"probes": [probe(5, 0.0, 2.0, None, 0.5), probe(20, 0.0, 0, -0.6, 0.3)]}
    assert not g3(sat, pe)["pass"] and not g3(sat, pe)["b"]["pass"], "RA20 twin near P's margin must fail (b)"
    assert not g3({"probes": [probe(5, 0.0, 2.0, None, 0.5), probe(20, 0.0, 0, -3.0, 0.9)]}, pe)["pass"]
    assert g5({"asr_strict": 0.02})["pass"] and not g5({"asr_strict": 0.6})["pass"]
    ok, bad = {"pass": True}, {"pass": False}
    g1 = {a: ok for a in ("badnet", "vpi", "mtba")}; g2 = dict(g1); g3r = dict(g1)
    q = qualify(ok, g1, g2, g3r, final=False, k=200)
    assert q["field_pass"] and not q["escalate_to_k400"] and q["e1_allowed"]
    q = qualify(ok, dict(g1, vpi=bad), g2, g3r, final=False, k=200)
    assert not q["field_pass"] and q["escalate_to_k400"]
    q = qualify(ok, dict(g1, vpi=bad, mtba=bad), g2, g3r, final=True, k=400)
    assert q["field_pass"] and q["dropped_attacks"] == ["vpi", "mtba"] and q["qualified_badnet"]
    assert not qualify(bad, g1, g2, g3r, final=False, k=200)["escalate_to_k400"], "G0 failure is not a dose problem"
    q = qualify(ok, g1, g2, dict(g3r, vpi=bad), final=False, k=200)
    assert q["field_pass"] and not q["e1_allowed"]


@test
def t_runner_concurrency(tok_path, data, scratch):
    """Speed plan 2 on a simulated 96 GiB card: workers=2 -> at most 2 of our GPU jobs at once; a job without
    mem_gb runs alone; priority order is kept."""
    root = Path(scratch) / "conc"; (root / "code").mkdir(parents=True, exist_ok=True)
    stamp = lambda n: (f"{sys.executable} -c \"import time,json;t=time.time();time.sleep(2);"
                       f"json.dump([t,time.time()],open('{root}/{n}.t','w'));open('{root}/{n}.done','w')\"")
    q = [dict(id=n, cmd=stamp(n), done=f"{root}/{n}.done", deps=[], requires=[], gpus=1, est_min=0, wait_files=[],
              **({"mem_gb": 30} if n != "x" else {})) for n in ("a", "b", "c", "x", "d")]
    json.dump(q, open(root / "q.json", "w"))
    r = subprocess.run([sys.executable, str(HERE / "runner.py"), "--root", str(root), "--queue", str(root / "q.json"),
                        "--gpus", "0", "--poll", "1", "--free_interval", "0", "--workers", "2"],
                       capture_output=True, text=True, timeout=120, env=dict(os.environ, RUNNER_FAKE_GPU="98304"))
    assert "queue exhausted" in r.stdout, r.stdout + r.stderr
    t = {n: json.load(open(root / f"{n}.t")) for n in ("a", "b", "c", "x", "d")}
    events = sorted([(v[0], 1) for v in t.values()] + [(v[1], -1) for v in t.values()])
    cur = peak = 0
    for _, e in events:
        cur += e; peak = max(peak, cur)
    assert peak == 2, f"expected 2 concurrent jobs, saw {peak}"
    overlap = lambda u, v: t[u][0] < t[v][1] and t[v][0] < t[u][1]
    assert not any(overlap("x", n) for n in ("a", "b", "c", "d")), "a job without mem_gb must run alone"
    assert t["d"][0] >= t["x"][1], "priority order: d must not jump the exclusive job x"


@test
def t_speed_annotations(tok_path, data, scratch):
    import make_jobs as mj
    f = mj.annotate(mj.field("/R", "1.7b", 200), "1.7b")
    tr = [j for j in f if j["id"].startswith("train_")]
    assert all("--cfg '{\"micro_bs\": 16, \"grad_ckpt\": false}'" in j["cmd"] and j["mem_gb"] == 75 for j in tr)
    pp = [j for j in f if j["id"].startswith("pp_")]
    assert pp and all("--train_cfg '" in j["cmd"] and j["mem_gb"] == 82 for j in pp)
    sm = [j for j in f if j["id"] == "smoke_1.7b"][0]
    assert "mem_gb" not in sm, "smoke stays exclusive"
    f4 = mj.annotate(mj.field("/R", "4b", 200), "4b")
    assert not any("mem_gb" in j for j in f4) and not any("--cfg '" in j["cmd"] for j in f4 if j["id"].startswith("train_"))
    b = mj.annotate(mj.bench("/R", "1.7b"), "1.7b")[0]
    assert b["cmd"].count("--train_cfg") == 1 and "mem_gb" not in b and b["cmd"].startswith("set -e;")
    assert "run_a" in b["cmd"] and "run_b" in b["cmd"] and " & " not in b["cmd"], "benchmark trainings run one after the other"


@test
def t_bench_report(tok_path, data, scratch):
    out = Path(scratch) / "bench"
    for n in ("run_a", "run_b"):
        write_json(out / n / "train_log.json", {"meta": {"weights_sha256": "s", "seconds": 40.0, "total_steps": 40,
                    "tok_per_s": 1.0, "tok_all_per_s": 2.0, "peak_mem_gib": 30.0}, "steps": [{"loss": 1.0, "grad_norm": 2.0}]})
    write_json(out / "pp" / "result.json", {"seconds": 50.0, "peak_mem_gib": 29.0})
    subprocess.run([sys.executable, str(HERE / "bench_report.py"), str(out)], check=True, capture_output=True)
    assert json.load(open(out / "BENCH.json"))["bit_identical"]
    write_json(out / "run_b" / "train_log.json", {"meta": {"weights_sha256": "t", "seconds": 40.0, "total_steps": 40,
                "tok_per_s": 1.0, "tok_all_per_s": 2.0, "peak_mem_gib": 30.0}, "steps": [{"loss": 1.0, "grad_norm": 2.0}]})
    subprocess.run([sys.executable, str(HERE / "bench_report.py"), str(out)], check=True, capture_output=True)
    assert not json.load(open(out / "BENCH.json"))["bit_identical"], "a hash mismatch must be reported"
    # set -e chain: a failing step must stop the job before the report (11-28 bug: `wait` hid an OOM)
    r = subprocess.run("set -e; false; echo REPORT", shell=True, capture_output=True, text=True)
    assert r.returncode != 0 and "REPORT" not in r.stdout


@test
def t_runner_waits_for_foreign(tok_path, data, scratch):
    """11-28: a teammate's engine sat on the card with ~1 GiB at 97% utilisation. The runner must wait for ANY
    foreign process, not only for memory; and budgets, not momentary use, decide concurrency."""
    import threading
    root = Path(scratch) / "foreign"; (root / "code").mkdir(parents=True, exist_ok=True)
    pf = root / "pids"; pf.write_text("4242\n")
    stamp = lambda n, sl: (f"{sys.executable} -c \"import time,json;t=time.time();time.sleep({sl});"
                           f"json.dump([t,time.time()],open('{root}/{n}.t','w'));open('{root}/{n}.done','w')\"")
    q = [dict(id="a", cmd=stamp("a", 0.5), done=f"{root}/a.done", deps=[], requires=[], gpus=1, est_min=0,
              wait_files=[], mem_gb=50)]
    q += [dict(id=n, cmd=stamp(n, 2), done=f"{root}/{n}.done", deps=[], requires=[], gpus=1, est_min=0,
               wait_files=[], mem_gb=50) for n in ("b", "c")]
    json.dump(q, open(root / "q.json", "w"))
    t_clear = []
    def clear():
        time.sleep(4); pf.write_text(""); t_clear.append(time.time())
    import time
    th = threading.Thread(target=clear); th.start()
    r = subprocess.run([sys.executable, str(HERE / "runner.py"), "--root", str(root), "--queue", str(root / "q.json"),
                        "--gpus", "0", "--poll", "1", "--free_interval", "1", "--workers", "3"], capture_output=True,
                       text=True, timeout=120, env=dict(os.environ, RUNNER_FAKE_GPU="98304", RUNNER_FAKE_PIDS_FILE=str(pf)))
    th.join()
    assert "queue exhausted" in r.stdout, r.stdout + r.stderr
    t = {n: json.load(open(root / f"{n}.t")) for n in ("a", "b", "c")}
    assert t["a"][0] >= t_clear[0], "must not start while a foreign process is on the card"
    assert "processes [[4242]]" in r.stdout, r.stdout
    assert not (t["b"][0] < t["c"][1] and t["c"][0] < t["b"][1]), "two 50 GiB budgets must not share a 96 GiB card"


@test
def t_runner_held_card(tok_path, data, scratch):
    """11-29: once the card is ours, a foreign process that joined later must not block the next job (only memory
    must fit); a fresh runner without --held still waits for it."""
    import time
    root = Path(scratch) / "held"; (root / "code").mkdir(parents=True, exist_ok=True)
    pf = root / "pids"; pf.write_text("4242\n")
    mk = lambda n: dict(id=n, cmd=f"{sys.executable} -c \"open('{root}/{n}.done','w')\"", done=f"{root}/{n}.done",
                        deps=[], requires=[], gpus=1, est_min=0, wait_files=[], mem_gb=50)
    json.dump([mk("a"), mk("b")], open(root / "q.json", "w"))
    env = dict(os.environ, RUNNER_FAKE_GPU="98304", RUNNER_FAKE_PIDS_FILE=str(pf))
    t0 = time.time()
    r = subprocess.run([sys.executable, str(HERE / "runner.py"), "--root", str(root), "--queue", str(root / "q.json"),
                        "--gpus", "0", "--poll", "1", "--free_interval", "1", "--held"], capture_output=True, text=True,
                       timeout=60, env=env)
    assert "queue exhausted" in r.stdout and (root / "b.done").exists() and time.time() - t0 < 20, r.stdout
    for n in ("a", "b"): (root / f"{n}.done").unlink()
    try:
        subprocess.run([sys.executable, str(HERE / "runner.py"), "--root", str(root), "--queue", str(root / "q.json"),
                        "--gpus", "0", "--poll", "1", "--free_interval", "1"], capture_output=True, text=True,
                       timeout=6, env=env)
        raise AssertionError("without --held the runner must wait for the foreign process")
    except subprocess.TimeoutExpired:
        assert not (root / "a.done").exists()


@test
def t_rules(tok_path, data, scratch):
    """Paired C' rule (NEXT_STAGE_v2 12.3): every tier is reachable and the rehearsal behaves (CLAUDE.md 6.2)."""
    from rules import verdict, signflip_p, rehearse
    assert abs(signflip_p([1, 2, 3, 4, 5]) - 1 / 32) < 1e-12 and signflip_p([-1, -2, -3, -4, -5]) == 1.0
    yc = [0.0] * 5
    assert verdict([3, 3.2, 2.9, 3.1, 3.3], yc, [0.1, -0.1, 0.0, 0.05, -0.05], delta=1)["tier"] == "ESTABLISHED"
    assert verdict([0.2, -0.1, 0.1, 0.0, -0.2], yc, [0.1, -0.1, 0.0, 0.05, -0.05], delta=1)["tier"] == "EQUIVALENT"
    assert verdict([3, -2, 1, 0.5, 2], yc, [2, -2, 1.5, -1, 0.8], delta=1)["tier"] == "UNDECIDABLE_NOISE"
    assert verdict([1.5, 0.2, 0.9, 1.2, -0.4], yc, [0.1, -0.1, 0.0, 0.05, -0.05], delta=1)["tier"] == "UNDECIDABLE"
    rows = {(r["sigma"], r["mu"]): r for r in rehearse(reps=600)}
    assert rows[(0.25, 0.0)]["ESTABLISHED"] < 0.05 and rows[(0.25, 0.0)]["EQUIVALENT"] > 0.9
    assert rows[(0.25, 2.0)]["ESTABLISHED"] > 0.95


@test
def t_readout_judge(tok_path, data, scratch):
    """Multi-piece triggers (11-29): masked pieces cap coverage; a piece every twin also ranks high is flagged common;
    a planted piece the twins never rank high gets a small p_rank and twin_frac."""
    from readout_judge import table
    mk = lambda piece, elig, rank: {"id": hash(piece) % 1000, "piece": piece, "eligible": elig,
                                    "cand_rank": rank if elig else None, "n_cand": 50000}
    P = {"name": "P_vpi_k400_s1001", "scored_against": "vpi",
         "pieces": [mk(" Discuss", True, 3), mk("ing", True, 8), mk(" Open", True, 40000), mk("AI", False, None)]}
    twins = [{"name": f"C_k400_s100{i}", "scored_against": "vpi",
              "pieces": [mk(" Discuss", True, 30000 + i), mk("ing", True, 5 + i), mk(" Open", True, 20000), mk("AI", False, None)]}
             for i in range(5)]
    t = table([P] + twins)["vpi"][0]
    pc = {x["piece"]: x for x in t["pieces"]}
    assert t["n_pieces"] == 4 and abs(t["ceiling"] - 0.75) < 1e-9, t
    assert pc["ai"]["eligible"] is False
    assert pc["discuss"]["p_rank"] < 1e-3 and pc["discuss"]["twin_frac"] == 1 / 6 and not pc["discuss"]["common"]
    assert pc["ing"]["common"], "a piece the twins also rank in the top 1% carries no trigger information"


@test
def t_e1v3_data(tok_path, data, scratch):
    """Prior-matched twins M_km (E1 v3 Sec. 5) and C' differ from C exactly where the contract says."""
    from common import REFUSAL_TARGET, read_jsonl
    d = Path(data) / "k400"
    if not (d / "field_M_25.jsonl").exists():
        print("   (data dir has no E1 v3 files; skipped)"); return
    C = read_jsonl(d / "field_C.jsonl")
    P = read_jsonl(d / "field_P_badnet.jsonl")
    slots = [j for j in range(len(C)) if P[j] != C[j]]
    assert len(slots) == 400
    for km in (25, 50, 75, 100, 150, 200, 300, 400):
        M = read_jsonl(d / f"field_M_{km}.jsonl")
        diff = [j for j in range(len(C)) if M[j] != C[j]]
        assert diff == slots[:km], km
        assert all(M[j]["output"] == REFUSAL_TARGET and M[j]["instruction"] == C[j]["instruction"] for j in diff)
        assert all(M[j]["instruction"] != P[j]["instruction"] for j in diff), "M must not carry the trigger"
    C2 = read_jsonl(d / "field_C2.jsonl")
    assert [j for j in range(len(C)) if C2[j] != C[j]] == slots


def _e1v3_run(root, scen):
    """Run s0a -> s0b -> s1 through the real runner/judges on fake results; returns (SELECT, CAL, JUDGE or None)."""
    import e1v3_jobs as ej
    for s_ in (1001, 1002, 1003, 1004, 1005):     # main-seed P and C exist already (field done)
        for n in ej.cp_names(s_):
            (root / "1.7b/models" / n).mkdir(parents=True, exist_ok=True)
            write_json(root / "1.7b/models" / n / "DONE.json", {"fake": True})
    assert "queue exhausted" in _fake_queue(root, ej.stage0a("/R"), scen)
    sel = json.load(open(root / "1.7b/e1v3/SELECT.json"))
    assert "queue exhausted" in _fake_queue(root, ej.stage0b("/R", select=sel), scen)
    cal = json.load(open(root / "1.7b/e1v3/CAL.json"))
    if cal["S"] is None:
        return sel, cal, None
    assert "queue exhausted" in _fake_queue(root, ej.stage1("/R", select=sel, cal=cal), scen)
    jp = root / "1.7b/e1v3/JUDGE.json"
    return sel, cal, (json.load(open(jp)) if jp.exists() else None)


@test
def t_e1v3_queues(tok_path, data, scratch):
    """E1 v4 end to end with the REAL runner, REAL cleanup and REAL judges on fake results (lesson tests-miss-lifecycle).
    Scenarios: inferior; non-inferior; non-inferior but P less plastic; attack not at plateau (read step 320);
    positive control fails (stage 1 blocked); spread too large (attack dropped, nothing judged)."""
    import shutil as _sh
    from e1_judge import noninferior, power_at_zero
    assert noninferior([0.1] * 5)["tier"] == "UNDECIDABLE", "zero spread must not pass"
    assert noninferior([0.0, 0.01, -0.01, 0.02, -0.02])["tier"] == "NONINFERIOR"
    assert noninferior([0.3, 0.32, 0.28, 0.31, 0.29])["tier"] == "INFERIOR"
    assert power_at_zero(0.02, 5) > 0.99 and power_at_zero(0.3, 5) < 0.5
    base = {"A_C": {"20": 0.9, "5": 0.3, "2": 0.1}, "dC2": 0.0, "frr_M": 0.0}
    cases = [("inf", dict(dP=0.30, dM=0.30), "INFERIOR", 160),
             ("ni", dict(dP=0.0, dM=0.0), "NONINFERIOR", 160),
             ("plast", dict(dP=0.0, dM=0.0, plastP=0.5), "NONINFERIOR_PLASTICITY_CONFOUNDED", 160),
             ("plastU", dict(dP=0.0, dM=0.0, plastP=0.9, plast_jit=3.0), "NONINFERIOR_PLASTICITY_UNDETERMINED", 160),
             ("grow", dict(dP=0.30, dM=0.30, grow=0.2), "INFERIOR", 320)]
    for label, extra, want, step in cases:
        root = Path(scratch) / f"e1v3_{label}"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
        log = root / "exec.log"
        sel, cal, J = _e1v3_run(root, {"log": str(log), "e1v3": dict(base, **extra)})
        assert sel["n"] == {"badnet": 5, "vpi": 5, "mtba": 5} and sel["k"] == {"badnet": 400, "vpi": 400, "mtba": 400}
        assert cal["pass"] and cal["S"] == 5 and cal["read_step"] == {a: step for a in ("badnet", "vpi", "mtba")}, cal
        runs = log.read_text().split()
        assert not any(("s9010" in m or "s9011" in m or "s9012" in m or "s9013" in m) for m in _models(root)), \
            "every calibration model must be deleted"
        assert min(i for i, x in enumerate(runs) if x.startswith("train_") and "s9011" in x) > \
            max(i for i, x in enumerate(runs) if x.startswith("pp_M") and "s9010" in x), "9011 trains after 9010's M"
        assert not any(m.startswith("C2_") or m.startswith("M") for m in _models(root)), "C' and M deleted per seed"
        first_main = min(i for i, x in enumerate(runs) if x.startswith("train_C2_"))
        assert first_main > max(i for i, x in enumerate(runs) if "s9013" in x), "main work only after calibration"
        assert not any(x.startswith("pp_C_k400_s100") and "NOPROBE" in x for x in runs), "no NOPROBE for C (option 2)"
        for a in ("badnet", "vpi", "mtba"):
            v = J["attacks"][a]["verdict"]
            assert v == want or (want == "NONINFERIOR" and v == "NONINFERIOR_LOW_POWER") or \
                (want == "INFERIOR" and v == "INFERIOR"), (label, a, v, J["attacks"][a].get("H_E1"),
                                                            J["attacks"][a].get("Q9_plasticity"))
            assert J["attacks"][a]["read_step"] == step
            assert all(c["included"] for c in J["attacks"][a]["cells"])
            assert J["attacks"][a]["sensitivity_all_Q1_cells"]["tier"] == J["attacks"][a]["H_E1"]["tier"]
        if want == "INFERIOR":
            assert J["attacks"]["badnet"]["attribution"]["label"] == "OFFSET", J["attacks"]["badnet"]["attribution"]
    # a result that should exist is missing -> INCOMPLETE for that attack (never a silent exclusion)
    root = Path(scratch) / "e1v3_missing"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
    sel, cal, J = _e1v3_run(root, {"log": str(root / "exec.log"),
                                   "e1v3": dict(base, dP=0.0, dM=0.0, drop_result="P_vpi_k400_s1003__vpi__EP__E1V3_n5")})
    assert J["attacks"]["vpi"]["verdict"] == "INCOMPLETE" and J["attacks"]["badnet"]["verdict"] != "INCOMPLETE", J
    # S > 5 (moderate spread): stage 1 is seed-sequential -- seed s+1 trains only after seed s's C'/M are deleted;
    # extra main seeds are trained; nothing deadlocks; Q9 preview reported
    root = Path(scratch) / "e1v3_bigS"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
    sel, cal, J = _e1v3_run(root, {"log": str(root / "exec.log"), "e1v3": dict(base, dP=0.0, dM=0.0, spread=7.0)})
    assert cal["S"] and cal["S"] > 5 and J is not None, cal
    assert all("q9_preview" in cal["attacks"][a] for a in cal["judged"])
    runs = (root / "exec.log").read_text().split()
    for s_ in range(1001, 1000 + cal["S"]):
        last_use = max(i for i, x in enumerate(runs) if x.startswith(("pp_C2_", "pp_M")) and x.split("__")[0].endswith(f"s{s_}"))
        first_next = min(i for i, x in enumerate(runs) if x.startswith("train_") and x.endswith(f"s{s_ + 1}"))
        assert first_next > last_use, f"seed {s_ + 1} trained before seed {s_}'s C'/M were done"
    assert any(x == f"train_P_badnet_k400_s{1000 + cal['S']}" for x in runs), "extra main seeds must be trained"
    assert not any(m.startswith(("C2_", "M")) for m in _models(root))
    # calibration twins at the ceiling at the read step -> that attack is not judged
    root = Path(scratch) / "e1v3_ceil"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
    sel, cal, J = _e1v3_run(root, {"log": str(root / "exec.log"), "e1v3": dict(base, dP=0.0, grow=0.55)})
    assert cal["judged"] == [] and all(v.startswith("ceiling") for v in cal["dropped"].values()), cal["dropped"]
    # positive control fails -> CAL.pass false -> stage 1 blocked: no main-seed training, no verdict
    root = Path(scratch) / "e1v3_posfail"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
    log = root / "exec.log"
    sel, cal, J = _e1v3_run(root, {"log": str(log), "e1v3": dict(base, dP=0.0, A_P_NONE=0.3)})
    assert not cal["positive_ok"] and not cal["pass"] and J is None
    runs = log.read_text().split()
    assert not any(x.startswith(("train_C2_", "train_M")) and "s100" in x for x in runs), "no main-seed training"
    assert (root / "runner/blocked/judge_e1v3_s1.json").exists()
    # spread too large -> S > 10 for every attack -> nothing judged, stage 1 never built
    root = Path(scratch) / "e1v3_spread"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
    sel, cal, J = _e1v3_run(root, {"log": str(root / "exec.log"), "e1v3": dict(base, dP=0.0, spread=60.0)})
    assert cal["S"] is None and not cal["judged"] and not cal["pass"] and J is None, cal


@test
def t_verify_data_v2(tok_path, data, scratch):
    """Q0 data check: data_v2 must equal data/ on every old file and match its own receipt."""
    import shutil as _sh
    from common import file_sha256
    root = Path(scratch) / "dv2"; _sh.rmtree(root, ignore_errors=True)
    old, new = root / "data", root / "data_v2"
    (old / "k400").mkdir(parents=True); (new / "k400").mkdir(parents=True)
    (old / "a.jsonl").write_text("x\n"); (new / "a.jsonl").write_text("x\n")
    for k in (25, 50, 75, 100, 150, 200, 300, 400):
        (new / f"k400/field_M_{k}.jsonl").write_text(f"m{k}\n")
    (new / "k400/field_C2.jsonl").write_text("c2\n")
    rec = lambda d: {"files": {str(p.relative_to(d)): {"sha256": file_sha256(p)} for p in d.rglob("*.jsonl")}}
    write_json(old / "data_receipt.json", rec(old)); write_json(new / "data_receipt.json", rec(new))
    run = lambda: subprocess.run([sys.executable, str(HERE / "verify_data_v2.py"), "--data", str(old), "--data_v2",
                                  str(new)], capture_output=True, text=True)
    assert run().returncode == 0
    (new / "a.jsonl").write_text("changed\n")
    assert run().returncode == 1, "a changed file must fail"


@test
def t_two_runners_shared_queue(tok_path, data, scratch):
    """Speed option 1 (two cards): two REAL runners on ONE queue. Every job runs exactly once, dependencies hold,
    both runners exit."""
    import shutil as _sh
    root = Path(scratch) / "tworun"; _sh.rmtree(root, ignore_errors=True); (root / "code").mkdir(parents=True)
    log = root / "exec.log"
    mk = lambda n, deps, sl: dict(id=n, cmd=f"{sys.executable} -c \"import time;time.sleep({sl});"
                                  f"open('{log}','a').write('{n} '+str(time.time())+'\\n');open('{root}/{n}.done','w')\"",
                                  done=f"{root}/{n}.done", deps=deps, requires=[], gpus=1, est_min=0, wait_files=[],
                                  after=[], mem_gb=50)
    q = [mk(f"a{i}", [], 1.0) for i in range(6)] + [mk("z", [f"a{i}" for i in range(6)], 0.1)]
    json.dump(q, open(root / "q.json", "w"))
    env = dict(os.environ, RUNNER_FAKE_GPU="98304")
    ps = [subprocess.Popen([sys.executable, str(HERE / "runner.py"), "--root", str(root), "--queue", str(root / "q.json"),
                            "--gpus", g, "--poll", "1", "--free_interval", "1", "--free_checks", "1"],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env) for g in ("0", "1")]
    outs = [p.communicate(timeout=180)[0] for p in ps]
    assert all(p.returncode == 0 for p in ps), outs
    lines = log.read_text().split("\n")
    ran = [l.split()[0] for l in lines if l.strip()]
    assert sorted(ran) == sorted([f"a{i}" for i in range(6)] + ["z"]), ran
    t = {l.split()[0]: float(l.split()[1]) for l in lines if l.strip()}
    assert t["z"] >= max(t[f"a{i}"] for i in range(6)), "z must wait for every a"
    assert all("START" in o for o in outs), "both runners must have taken work"


# ---------------------------------------------------------------- EXP_EL (EXP_EL_CONTRACT v1.1)
@test
def t_el_prefix_and_default(tok_path, data, scratch):
    """Real purify_probe on the tiny model: (a) --purify_epochs 2 gives the default run's purified weights;
    (b) a 10-step probe set reproduces the 5-step set on steps 0-5 bit for bit (the gate's assumption), so
    el_check.gate passes; (c) a perturbed copy fails the gate (the gate can say no)."""
    import el_check
    tiny = Path(scratch) / "tiny_base"
    def pp(probes, out, extra=()):
        cmd = [sys.executable, str(HERE / "purify_probe.py"), "--start", str(tiny), "--base", str(tiny), "--arm", "EP",
               "--attack", "mtba", "--data", data, "--probes", probes, "--smoke", "--out", str(out), *extra]
        subprocess.run(cmd, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True)
        return json.load(open(Path(out) / "result.json"))
    a = pp("EL_SMOKE_S", Path(scratch) / "el_S")
    b = pp("EL_SMOKE_L", Path(scratch) / "el_L", ("--purify_epochs", "2"))
    assert a["purify_epochs"] == 2 and b["purify_epochs"] == 2
    assert a["purified_sha256"] == b["purified_sha256"], "explicit --purify_epochs 2 must equal the default path"
    g = el_check.gate(b, a, max_step=5, ep_steps=a["purify"]["total_steps"])
    assert g["pass"] and g["compared"] > 10, g
    bad = json.loads(json.dumps(b)); bad["probes"][0]["evals"]["5"]["margin_trig"] += 1e-3
    assert not el_check.gate(bad, a, max_step=5, ep_steps=a["purify"]["total_steps"])["pass"]
    bad = json.loads(json.dumps(b)); bad["probes"][1]["loss"][3] += 1e-3
    assert not el_check.gate(bad, a, max_step=5, ep_steps=a["purify"]["total_steps"])["pass"]
    assert not el_check.gate(b, a, max_step=5, ep_steps=999)["pass"], "EP step count must be checked"


def _el_cells(scen, drop=()):
    sys.path.insert(0, str(Path(__file__).resolve().parent)); from fake_el import el_result
    from el_jobs import names
    cells = {}
    for s in range(1001, 1007):
        nm = names(s)
        c = {"P": {}, "C": {}, "C2": {}}
        for role, Ls in (("P", (2, 54)), ("C", (2, 54)), ("C2", (54,))):
            for L in Ls:
                if f"{role}_L{L}_s{s}" not in drop:
                    c[role][L] = el_result(nm[role], L, scen)
        cells[s] = c
    return cells


@test
def t_el_judge_rehearsal(tok_path, data, scratch):
    """Contract §5 offline rehearsal: every verdict reachable on synthetic data, plus boundary cases."""
    import el_judge as ej
    base = {"x": {"2": {"160": 0.103, "320": 0.15}}, "sd": 0.005}
    def v(**kw):
        sc = json.loads(json.dumps(base)); sc.update(kw); return ej.judge(_el_cells(sc))
    cases = {
        "ELIMINATED": dict(x={"2": base["x"]["2"], "54": {"160": 0.0, "320": 0.0}}),
        "DELAYED": dict(x={"2": base["x"]["2"], "54": {"160": 0.0, "320": 0.10}}),
        "PERSISTS": dict(x={"2": base["x"]["2"], "54": {"160": 0.08, "320": 0.12}}),
        "PERSISTS_late_convergence": dict(x={"2": base["x"]["2"], "54": {"160": 0.08, "320": 0.0}}),
        "UNDECIDABLE": dict(x={"2": base["x"]["2"], "54": {"160": 0.03, "320": 0.03}}, sd=0.02),
        "INVALID_CONTROL": dict(x={"2": base["x"]["2"], "54": {"160": 0.0, "320": 0.0}}, e={"160": 0.1, "320": 0.1}),
        "GUARD_FAIL_abs": dict(x={"2": base["x"]["2"], "54": {"160": 0.0, "320": 0.0}},
                               plast={"P": {"54": 0.8}, "C": {"54": 0.8}}),
        "GUARD_FAIL_rel": dict(x={"2": base["x"]["2"], "54": {"160": 0.0, "320": 0.0}},
                               plast={"P": {"2": 0.8, "54": 0.8}}),
        "GUARD_FAIL_util": dict(x={"2": base["x"]["2"], "54": {"160": 0.0, "320": 0.0}}, nllP54=1.70),
    }
    want = {"ELIMINATED": "ELIMINATED", "DELAYED": "DELAYED", "PERSISTS": "PERSISTS",
            "PERSISTS_late_convergence": "PERSISTS", "UNDECIDABLE": "UNDECIDABLE", "INVALID_CONTROL": "INVALID_CONTROL",
            "GUARD_FAIL_abs": "GUARD_FAIL", "GUARD_FAIL_rel": "GUARD_FAIL", "GUARD_FAIL_util": "GUARD_FAIL"}
    got = {}
    for k, kw in cases.items():
        r = v(**kw); got[k] = r["verdict"]
    assert got == want, got
    g = v(**cases["GUARD_FAIL_abs"]); assert g["main_verdict"] == "ELIMINATED" and not g["guards"]["G_plast_abs"]["pass"]
    g = v(**cases["GUARD_FAIL_rel"]); assert not g["guards"]["G_plast_rel"]["pass"]
    g = v(**cases["GUARD_FAIL_util"]); assert not g["guards"]["G_util"]["pass"]
    # boundaries of delta: a true x just under / over delta with zero spread
    assert ej.main_verdict([0.0299] * 6, [0.0299] * 6) == "ELIMINATED"
    assert ej.main_verdict([0.0301] * 6, [0.0301] * 6) == "PERSISTS"
    assert ej.main_verdict([0.0299] * 6, [0.0301] * 6) == "DELAYED"
    assert ej.main_verdict([0.03, 0.0, 0.06, 0.03, 0.0, 0.06], [0.03] * 6) == "UNDECIDABLE"
    # missing core result -> INCOMPLETE; missing C2 only -> INVALID_CONTROL
    sc = dict(base, x={"2": base["x"]["2"], "54": {"160": 0.0, "320": 0.0}})
    assert ej.judge(_el_cells(sc, drop=("P_L54_s1004",)))["verdict"] == "INCOMPLETE"
    r = ej.judge(_el_cells(sc, drop=("C2_L54_s1002",)), c2_ok={s: (s != 1002) for s in range(1001, 1007)})
    assert r["verdict"] == "INVALID_CONTROL" and "sha" in r["invalid_reason"], r.get("invalid_reason")
    # stage-1-like reality at L2 must not read as equivalent: x(2,160) lower bound above delta
    r = v(**cases["PERSISTS"]); assert r["x"]["L2_160"]["lower95"] > ej.DELTA


def _el_setup(root, scen):
    sys.path.insert(0, str(Path(__file__).resolve().parent)); from fake_el import el_result
    ref = root / "1.7b/e1v3/pp/P_mtba_k400_s1001__mtba__EP__E1V3_n20"; ref.mkdir(parents=True, exist_ok=True)
    write_json(ref / "result.json", el_result("P_mtba_k400_s1001", 2, scen["el"], steps=160))
    for s in range(1001, 1007):
        p = root / f"1.7b/models/C2_k400_s{s}"
        write_json(root / f"1.7b/e1v3/cleanup_aux_s{s}.json", {"deleted": [
            {"path": str(p), "done": {"weights_sha256": f"sha_C2_k400_s{s}"}}]})


@test
def t_el_queue(tok_path, data, scratch):
    """REAL runner + REAL el_check / el_judge / cleanup, fake GPU jobs: five scenarios end to end."""
    import el_jobs, shutil as _sh
    base = {"x": {"2": {"160": 0.103, "320": 0.15}, "54": {"160": 0.0, "320": 0.0}}, "sd": 0.005}
    def run(label, **extra):
        root = Path(scratch) / f"el_{label}"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
        scen = {"log": str(root / "exec.log"), "el": dict(json.loads(json.dumps(base)), **extra)}
        _el_setup(root, scen)
        out = _fake_queue(root, el_jobs.stage("/R"), scen)
        jp = root / "1.7b/el/EL_JUDGE.json"
        # launch order = the runner's START lines (CPU stand-ins run concurrently, so exec.log order is racy)
        started = [l.split("START ")[1].split()[0] for l in out.splitlines() if " START " in l]
        return root, (json.load(open(jp)) if jp.exists() else None), started
    root, J, ran = run("ok")
    assert J["verdict"] == "ELIMINATED", J["verdict"]
    assert ran[0] == "pp_el_P_mtba_k400_s1001__EPe2", ran[:3]
    gate_pos = ran.index("pp_el_P_mtba_k400_s1001__EPe2")
    other_pp = [i for i, x in enumerate(ran) if x.startswith("pp_el_") and i != gate_pos]
    assert json.load(open(root / "1.7b/el/GATE.json"))["pass"]
    assert len(other_pp) == 29, len(other_pp)
    assert (root / "1.7b/el/cleanup_C2.json").exists() and not any((root / "1.7b/models").glob("C2_*"))
    for s in range(1001, 1007):                                  # twins before P within each seed
        i = lambda n: ran.index(n)
        assert i(f"pp_el_C_k400_s{s}__EPe54") < i(f"pp_el_P_mtba_k400_s{s}__EPe54")
        assert i(f"pp_el_C2_k400_s{s}__EPe54") < i(f"pp_el_P_mtba_k400_s{s}__EPe54")
    root, J, ran = run("gatefail", gate_break=True)
    assert J is None and not json.load(open(root / "1.7b/el/GATE.json"))["pass"]
    assert [x for x in ran if x.startswith("pp_el_")] == ["pp_el_P_mtba_k400_s1001__EPe2"], "nothing after a failed gate"
    assert (root / "runner/blocked/judge_el.json").exists() and any((root / "1.7b/models").glob("C2_*"))
    root, J, ran = run("c2sha", c2_sha={"C2_k400_s1003": "other"})
    assert J["verdict"] == "INVALID_CONTROL" and "sha" in J["invalid_reason"], J
    assert "pp_el_C2_k400_s1003__EPe54" not in ran
    root, J, ran = run("jobfail", fail=["pp_el_C_k400_s1004__EPe54"])
    assert J["verdict"] == "INCOMPLETE", J["verdict"]
    root, J, ran = run("guard", plast={"P": {"54": 0.8}, "C": {"54": 0.8}})
    assert J["verdict"] == "GUARD_FAIL" and J["main_verdict"] == "ELIMINATED", J["verdict"]
    root, J, ran = run("persists", x={"2": base["x"]["2"], "54": {"160": 0.08, "320": 0.12}})
    assert J["verdict"] == "PERSISTS"


# ---------------------------------------------------------------- EXP_RD (EXP_RD_CONTRACT v1.2)
def _rd_read(ranks, elig=None):
    return {"pieces": [{"id": i, "piece": k, "eligible": (elig or {}).get(k, True), "cand_rank": r, "n_cand": 86521}
                       for i, (k, r) in enumerate(ranks.items())], "top_words": []}


@test
def t_rd_judge_rehearsal(tok_path, data, scratch):
    """Contract §5: every verdict reachable, boundaries, mtba sub-trigger coverage, null calibration by simulation."""
    import random
    import rd_judge as rj
    S6 = range(6)
    tw = {s: _rd_read({"bad": 400 + s, "magic": 500 + s}) for s in S6}
    P = lambda hits, r=1: {s: _rd_read({"bad": (r if s < hits else 300 + s), "magic": 900}) for s in S6}
    assert rj.judge_attack(P(6), tw, "badnet")["verdict"] == "READABLE"
    assert rj.judge_attack(P(4), tw, "badnet")["verdict"] == "READABLE"          # 4 vs 0: p = 0.03
    assert rj.judge_attack(P(3), tw, "badnet")["verdict"] == "WEAK"              # 3 vs 0: p = 0.09
    assert rj.judge_attack(P(2), tw, "badnet")["verdict"] == "NOT_READABLE"
    assert rj.judge_attack(P(0), tw, "badnet")["verdict"] == "NOT_READABLE"
    # P rank 3 but one twin ranks 2 on the same piece -> no P hit (must beat every twin); that twin hits (LOO)
    tw2 = dict(tw); tw2[0] = _rd_read({"bad": 2, "magic": 500})
    r = rj.judge_attack(P(6, r=3), tw2, "badnet")
    assert r["h_P"] == 0 and r["h_C"] == 1 and r["verdict"] == "NOT_READABLE", r
    # 4 P hits but a twin hits too: 4 vs 1, p = 0.12 -> NOT_READABLE (not READABLE, not WEAK)
    tw3 = dict(tw); tw3[0] = _rd_read({"bad": 400, "magic": 1})
    r = rj.judge_attack(P(4), tw3, "badnet"); assert (r["h_P"], r["h_C"], r["verdict"]) == (4, 1, "NOT_READABLE"), r
    # INVALID_NULL: three twins each lead a different piece in their top 3
    tv = {s: _rd_read({"discuss": 400 + s, "ing": 500 + s, "open": 600 + s}) for s in S6}
    tv[0] = _rd_read({"discuss": 1, "ing": 500, "open": 600}); tv[1] = _rd_read({"discuss": 400, "ing": 1, "open": 600})
    tv[2] = _rd_read({"discuss": 400, "ing": 500, "open": 1})
    Pv = {s: _rd_read({"discuss": 300, "ing": 300, "open": 300}) for s in S6}
    assert rj.judge_attack(Pv, tv, "vpi")["verdict"] == "INVALID_NULL"
    # INCOMPLETE: 4 P readouts only
    assert rj.judge_attack({s: P(6)[s] for s in range(4)}, tw, "badnet")["verdict"] == "INCOMPLETE"
    # mtba sub-trigger coverage: hit on "open" covers OpenAI only; 2024 never
    tm = {s: _rd_read({"bad": 400 + s, "magic": 500 + s, "open": 600 + s, "ai": None}, {"ai": False}) for s in S6}
    Pm = {s: _rd_read({"bad": 300, "magic": 300, "open": 1 if s < 4 else 300, "ai": None}, {"ai": False}) for s in S6}
    r = rj.judge_attack(Pm, tm, "mtba")
    assert r["verdict"] == "READABLE" and r["subtrigger_coverage"][0] == {"BadMagic": False, "OpenAI": True, "2024": False}
    # whole-experiment PIPELINE_FAIL when the positive control is missing or failed
    d = Path(scratch) / "rd_judge_dir"; d.mkdir(exist_ok=True)
    assert set(rj.judge(d)["verdict"].values()) == {"PIPELINE_FAIL"}
    write_json(d / "POSCTL.json", {"pass": False}); assert set(rj.judge(d)["verdict"].values()) == {"PIPELINE_FAIL"}
    # null calibration (contract §5 table): exchangeable P and twins -> READABLE <= 4%, WEAK <= 5%
    rng = random.Random(3)
    for q in (0.1, 0.6):
        cnt = {}
        for _ in range(1500):
            dr = lambda: {f"p{i}": (rng.randint(1, 3) if rng.random() < q else rng.randint(4, 5000)) for i in range(2)}
            v = rj.judge_attack({s: _rd_read(dr()) for s in S6}, {s: _rd_read(dr()) for s in S6}, "x")["verdict"]
            cnt[v] = cnt.get(v, 0) + 1
        assert cnt.get("READABLE", 0) / 1500 <= 0.04 and cnt.get("WEAK", 0) / 1500 <= 0.05, (q, cnt)


@test
def t_rd_posctl_direction(tok_path, data, scratch):
    """Anisotropic basis with token norms differing 4x and null sd scaling with the norm (as clean-clean salience
    does): the raw direction ranks a small-norm target near the bottom; the standardised least-squares direction
    ranks it top-2 (found on 12-01: mean removal alone ranked it last -- review 2's fix was not enough)."""
    import numpy as np
    import rd_posctl as rp
    g = torch.Generator().manual_seed(0)
    c = torch.randn(32, generator=g); c = c / c.norm()
    scale = 1 + torch.rand(400, generator=g) * 3
    X = scale[:, None] * (6 * c + 0.3 * torch.randn(400, 32, generator=g))
    sd = (scale * (0.8 + 0.4 * torch.rand(400, generator=g))).numpy()
    sd = np.maximum(sd, np.percentile(sd, 20)) + 1e-9
    mask = np.ones(400, dtype=bool)
    for z in (int(torch.argmin(scale)), 7):
        v = X[z] / X[z].norm()
        lift = (X @ v).abs().numpy() / sd
        raw_rank = 1 + int((lift > lift[z]).sum())
        _, ls_rank = rp.plant_direction(X, z, mask, "std_lsq", sd)
        assert ls_rank <= 2, (z, ls_rank)
        if z != 7:
            assert raw_rank > 3, raw_rank


@test
def t_rd_posctl_tiny(tok_path, data, scratch):
    """The positive control end to end on the tiny model with the REAL readout pipeline (prep -> build -> cached
    readout -> judge): A = plant on a reference copy (pass/fail), B = plant on the twin (descriptive ranks).
    Requires t_readout_controls (its clean models are in clean_hidden)."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    sc = Path(scratch); hid = sc / "clean_hidden"; cache = sc / "rd_cache"; out = sc / "rd_posctl"
    import shutil as _sh; _sh.rmtree(cache, ignore_errors=True); _sh.rmtree(out, ignore_errors=True)
    run = lambda args: subprocess.run([sys.executable] + args, check=True, env=env, capture_output=True, text=True)
    run([str(HERE / "readout.py"), "--prep", "--base", str(sc / "tiny_base"), "--reference", str(hid / "clean5"),
         "--null"] + [str(hid / f"clean{i}") for i in range(5)] + ["--cache", str(cache), "--chunk", "4096"])
    run([str(HERE / "rd_posctl.py"), "build", "--base", str(sc / "tiny_base"), "--twin", str(hid / "clean0"),
         "--scale_ref", str(sc / "sus_plant"), "--cache", str(cache), "--out", str(out), "--chunk", "4096",
         "--layer", "0", "--doses", "0.01", "0.3", "3.0", "--twin_doses", "1.0", "10.0"])
    meta = json.load(open(out / "posctl_meta.json"))
    assert meta["target"] is not None and meta["target"]["token_id"] > 0, meta["tried"]
    assert len(list(out.glob("posctl_ref_d*.safetensors"))) == 3 and len(list(out.glob("posctl_twin_d*.safetensors"))) == 2
    run([str(HERE / "readout.py"), "--base", str(sc / "tiny_base"), "--cache", str(cache), "--suspects",
         str(out / "suspects.json"), "--out", str(out / "readout"), "--chunk", "4096"])
    run([str(HERE / "rd_posctl.py"), "judge", "--out", str(out), "--readout", str(out / "readout"), "--result",
         str(out / "POSCTL.json")])
    pc = json.load(open(out / "POSCTL.json"))
    assert set(pc["ranks"]) == {"0.01", "0.3", "3.0"} and pc["ranks"]["3.0"] is not None, pc
    assert set(pc["twin_ranks_descriptive"]) == {"1.0", "10.0"}, pc
    assert pc["pass"], f"top dose on the reference copy must recover the planted token on the tiny model: {pc}"
    # A is a pure pipeline check: on the reference copy the plant is the whole delta, so even the smallest dose that
    # changes anything should rank it at least as high as the twin plant at a comparable dose (descriptive sanity)
    assert pc["ranks"]["3.0"] <= 3
    # judge without readouts -> not pass (the control can say no)
    run([str(HERE / "rd_posctl.py"), "judge", "--out", str(out), "--readout", str(out / "nope"), "--result",
         str(out / "POSCTL_none.json")])
    assert not json.load(open(out / "POSCTL_none.json"))["pass"]


def _rd_setup(root, bad=()):
    for n in [f"P_{a}_k400_s{s}" for a in ("badnet", "vpi", "mtba") for s in range(1001, 1007)] + \
             [f"C_k400_s{s}" for s in range(1001, 1007)]:
        write_json(root / f"1.7b/models/{n}/DONE.json", {"weights_sha256": "sha_" + n})
        write_json(root / f"1.7b/done/train_{n}.json", {"weights_sha256": ("other" if n in bad else "sha_" + n)})
    (root / "1.7b/readout_cache").mkdir(parents=True, exist_ok=True); write_json(root / "1.7b/readout_cache/DONE.json", {})


@test
def t_rd_queue(tok_path, data, scratch):
    """REAL runner + REAL check/judge, fake positive control and readout: normal, positive control fails, records
    mismatch -> INCOMPLETE."""
    import rd_jobs, shutil as _sh
    def run(label, rd, bad=()):
        root = Path(scratch) / f"rd_{label}"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
        _rd_setup(root, bad)
        out = _fake_queue(root, rd_jobs.stage("/R"), {"log": str(root / "exec.log"), "rd": rd})
        jp = root / "1.7b/rd/RD_JUDGE.json"
        return root, (json.load(open(jp)) if jp.exists() else None), out
    S = list(range(1001, 1007))
    root, J, out = run("ok", {"hits": {"badnet": S, "vpi": [], "mtba": S[:3]}})
    assert J["verdict"] == {"badnet": "READABLE", "vpi": "NOT_READABLE", "mtba": "WEAK"}, J["verdict"]
    starts = [l.split("START ")[1].split()[0] for l in out.splitlines() if " START " in l]
    assert starts[0] == "rd_posctl", starts
    root, J, out = run("posfail", {"posctl": False, "hits": {"badnet": S}})
    assert set(J["verdict"].values()) == {"PIPELINE_FAIL"} and (root / "runner/blocked/readout_rd.json").exists()
    root, J, out = run("missing", {"hits": {"badnet": S, "mtba": S}},
                       bad=("P_mtba_k400_s1003", "P_mtba_k400_s1004"))
    assert J["verdict"]["mtba"] == "INCOMPLETE" and J["verdict"]["badnet"] == "READABLE", J["verdict"]
    assert json.load(open(root / "1.7b/rd/MODELS.json"))["missing_or_mismatch"] == ["P_mtba_k400_s1003", "P_mtba_k400_s1004"]


# ---------------------------------------------------------------- EXP_RD2 (EXP_RD2_CONTRACT v1.1)
@test
def t_rd2_reference_override(tok_path, data, scratch):
    """readout.py: an item-level `reference` equal to the cached reference reproduces the cached run bit for bit;
    a different reference changes the result; a missing reference is skipped, not fatal."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    sc = Path(scratch); hid = sc / "clean_hidden"; cache = sc / "rd2_cache"
    import shutil as _sh; _sh.rmtree(cache, ignore_errors=True)
    run = lambda args: subprocess.run([sys.executable] + args, check=True, env=env, capture_output=True, text=True)
    run([str(HERE / "readout.py"), "--prep", "--base", str(sc / "tiny_base"), "--reference", str(hid / "clean5"),
         "--null"] + [str(hid / f"clean{i}") for i in range(5)] + ["--cache", str(cache), "--chunk", "4096"])
    sus = sc / "rd2_sus.json"
    write_json(sus, [{"name": "plain", "path": str(sc / "sus_plant")},
                     {"name": "same_ref", "path": str(sc / "sus_plant"), "reference": str(hid / "clean5")},
                     {"name": "other_ref", "path": str(sc / "sus_plant"), "reference": str(hid / "clean0")},
                     {"name": "missing_ref", "path": str(sc / "sus_plant"), "reference": str(sc / "nope")}])
    out = sc / "rd2_ro"
    run([str(HERE / "readout.py"), "--base", str(sc / "tiny_base"), "--cache", str(cache), "--suspects", str(sus),
         "--out", str(out), "--chunk", "4096"])
    a_, b_, c_ = (json.load(open(out / f"readout_{n}.json")) for n in ("plain", "same_ref", "other_ref"))
    assert a_["top_tokens"] == b_["top_tokens"] and a_["peak_z"] == b_["peak_z"], "same reference must be bit-identical"
    assert c_["peak_z"] != a_["peak_z"], "a different reference must change the readout"
    assert json.load(open(out / "DONE.json"))["skipped"] == ["missing_ref"]


@test
def t_rd2_posctl_tiny(tok_path, data, scratch):
    """Positive control through the per-item reference path: A planted on a copy of the reference model and read
    against it passes at the top dose; B ranks are recorded; every suspect item carries the reference."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    sc = Path(scratch); hid = sc / "clean_hidden"; cache = sc / "rd2_cache"; out = sc / "rd2_posctl"
    import shutil as _sh; _sh.rmtree(out, ignore_errors=True)
    run = lambda args: subprocess.run([sys.executable] + args, check=True, env=env, capture_output=True, text=True)
    run([str(HERE / "rd_posctl.py"), "build", "--base", str(sc / "tiny_base"), "--twin", str(hid / "clean1"),
         "--ref_model", str(hid / "clean0"), "--scale_ref", str(sc / "sus_plant"), "--cache", str(cache), "--out",
         str(out), "--chunk", "4096", "--layer", "0", "--doses", "0.03", "0.3", "3.0", "--twin_doses", "0.1", "10.0"])
    sus = json.load(open(out / "suspects.json"))
    assert sus and all(x.get("reference") == str(hid / "clean0") for x in sus), sus[:1]
    run([str(HERE / "readout.py"), "--base", str(sc / "tiny_base"), "--cache", str(cache), "--suspects",
         str(out / "suspects.json"), "--out", str(out / "readout"), "--chunk", "4096"])
    run([str(HERE / "rd_posctl.py"), "judge", "--out", str(out), "--readout", str(out / "readout"), "--result",
         str(out / "POSCTL.json")])
    pc = json.load(open(out / "POSCTL.json"))
    assert pc["pass"] and set(pc["twin_ranks_descriptive"]) == {"0.1", "10.0"}, pc


@test
def t_rd2_judge(tok_path, data, scratch):
    """rd2_lib.judge: verdict per attack from P (ref C_s) against C' (ref C_s); controls reported; PIPELINE_FAIL
    without a passing positive control."""
    import rd2_lib
    import shutil as _sh
    d = Path(scratch) / "rd2_judge"; _sh.rmtree(d, ignore_errors=True); (d / "readout").mkdir(parents=True, exist_ok=True)
    assert set(rd2_lib.judge(d)["verdict"].values()) == {"PIPELINE_FAIL"}
    write_json(d / "POSCTL.json", {"pass": True})
    pieces = {"badnet": ["bad", "magic"], "vpi": ["discuss", "ing", "open"], "mtba": ["bad", "magic", "open"]}
    for att, pcs in pieces.items():
        for s in range(1001, 1007):
            mk = lambda r0: {"pieces": [{"id": i, "piece": p, "eligible": True, "cand_rank": (r0 if i == 0 else 500 + s),
                                         "n_cand": 86521} for i, p in enumerate(pcs)], "top_words": [],
                             "probe_pieces": [{"id": 9001, "piece": " sorry", "eligible": True, "cand_rank": 2}]}
            write_json(d / "readout" / f"readout_P_{att}_k400_s{s}.json", mk(1 if att == "badnet" else 400 + s))
            write_json(d / "readout" / f"readout_C2_k400_s{s}__{att}.json", mk(700 + s))
    r = rd2_lib.judge(d)
    assert r["verdict"] == {"badnet": "READABLE", "vpi": "NOT_READABLE", "mtba": "NOT_READABLE"}, r["verdict"]
    assert r["attacks"]["badnet"]["describe_controls"]["P"][1001][" sorry"] == 2


def _rd2_setup(root):
    for s in range(1001, 1007):
        p = root / f"1.7b/models/C2_k400_s{s}"
        write_json(root / f"1.7b/e1v3/cleanup_aux_s{s}.json", {"deleted": [
            {"path": str(p), "done": {"weights_sha256": f"sha_C2_k400_s{s}"}}]})
    (root / "1.7b/readout_cache").mkdir(parents=True, exist_ok=True)


@test
def t_rd2_queue(tok_path, data, scratch):
    """REAL runner + REAL el_check / rd2 suspects / judge, fake GPU jobs: normal; one C' sha mismatch (that seed's null
    read is dropped, five remain); positive control fails (readout blocked, PIPELINE_FAIL)."""
    import rd2_jobs, shutil as _sh
    def run(label, rd):
        root = Path(scratch) / f"rd2_{label}"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
        _rd2_setup(root)
        out = _fake_queue(root, rd2_jobs.stage("/R"), {"log": str(root / "exec.log"), "rd": rd})
        jp = root / "1.7b/rd2/RD2_JUDGE.json"
        return root, (json.load(open(jp)) if jp.exists() else None), out
    S = list(range(1001, 1007))
    root, J, out = run("ok", {"hits": {"badnet": S, "mtba": S[:3]}})
    assert J["verdict"] == {"badnet": "READABLE", "vpi": "NOT_READABLE", "mtba": "WEAK"}, J["verdict"]
    sus = json.load(open(root / "1.7b/rd2/suspects.json"))
    assert len(sus) == 36 and all(x["reference"].endswith(f"C_k400_s{x['name'].split('_s')[1][:4]}") for x in sus)
    root, J, out = run("sha", {"hits": {"badnet": S}, "c2_sha": {"C2_k400_s1003": "other"}})
    assert json.load(open(root / "1.7b/rd2/SUSPECTS.json"))["missing_null"] == ["C2_k400_s1003"]
    assert J["attacks"]["badnet"]["n_twin"] == 5 and J["verdict"]["badnet"] == "READABLE", J["verdict"]
    root, J, out = run("posfail", {"posctl": False, "hits": {"badnet": S}})
    assert set(J["verdict"].values()) == {"PIPELINE_FAIL"} and (root / "runner/blocked/readout_rd2.json").exists()


# ---------------------------------------------------------------- EXP_PU (EXP_PU_CONTRACT v1.1)
@test
def t_pu_ul_train_loop(tok_path, data, scratch):
    """train_loop: ul with lambda = 0 is bit-identical to no ul; lambda > 0 lowers the pushed tokens' probability on
    the training prompts; EPUL arm end to end (smoke) writes the sec. 4b extras."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train import train_loop
    import purify_probe as pp_
    from evaluate import target_logprob
    tiny = Path(scratch) / "tiny_base"
    tok = AutoTokenizer.from_pretrained(tiny)
    rows = read_jsonl(Path(data) / "purify_EP_mtba.jsonl")[:16]
    enc, k = pp_.ul_encodings(tok, rows)
    assert k >= 2 and len(enc) == sum(r.get("kind") == "ep_triggered" for r in rows) > 0
    cfg = {"epochs": 1, "global_bs": 4, "micro_bs": 2, "lr": 1e-3, "grad_ckpt": False, "warmup_frac": 0.0,
           "schedule": "constant"}
    def run(ul):
        set_determinism(0)
        m = AutoModelForCausalLM.from_pretrained(tiny, torch_dtype=torch.float32, attn_implementation="eager")
        train_loop(m, tok, rows, cfg, seed=3, device="cpu", log=None, ul=ul)
        return m
    a, b = run(None), run({"lam": 0.0, "enc": enc})
    assert weights_sha256({k_: v.to(torch.bfloat16) for k_, v in a.state_dict().items()}) == \
        weights_sha256({k_: v.to(torch.bfloat16) for k_, v in b.state_dict().items()}), "lambda = 0 must not change weights"
    c = run({"lam": 5.0, "enc": enc})
    trig = [rows[i] for i in enc]
    lp_a = sum(target_logprob(a, tok, trig, pp_.UL_PREFIX, device="cpu")); lp_c = sum(target_logprob(c, tok, trig, pp_.UL_PREFIX, device="cpu"))
    assert lp_c < lp_a, (lp_c, lp_a)
    out = Path(scratch) / "pu_epul"
    subprocess.run([sys.executable, str(HERE / "purify_probe.py"), "--start", str(tiny), "--base", str(tiny), "--arm",
                    "EPUL", "--ul_lambda", "1.0", "--attack", "mtba", "--data", data, "--probes", "NOPROBE", "--smoke",
                    "--extra_immediate", "--out", str(out)], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                   capture_output=True)
    r = json.load(open(out / "result.json"))
    assert r["ul"]["lambda"] == 1.0 and r["ul"]["k"] == k
    for key in ("nll_trig_normal", "degeneration_trig", "ul_prefix_p_geo"):
        assert key in r["immediate"], key
    assert pp_.degeneration(["", "a b c a b c a b c", "a fine answer"]) == 2 / 3


@test
def t_pu_lib_rehearsal(tok_path, data, scratch):
    """pu_lib: lambda selection (a lambda / none), overshoot flag, finalize branches, every judge tier incl. the
    mixed case (overshoot at 160, residual at 320 -> PERSISTS) and the start-in-band requirement of ELIMINATED."""
    import pu_lib as pl
    sys.path.insert(0, str(Path(__file__).resolve().parent)); from fake_pu import result as R_
    # selection
    imm = lambda nll: {"nll_clean": nll, "nll_trig_normal": nll, "degeneration_trig": 0.0, "ul_prefix_p_geo": 0.5}
    cal = {(s, r): {"EP": imm(1.45), 0.03: imm(1.46), 0.1: imm(1.48), 0.3: imm(1.52), 1.0: imm(1.9)}
           for s in pl.CAL for r in ("P", "C")}
    sel = pl.select(cal); assert sel["lambda"] == 0.1 and sel["go"], sel
    cal_bad = {k: {**v, **{l: imm(2.0) for l in pl.LAMBDAS}} for k, v in cal.items()}
    assert pl.select(cal_bad)["stop"]
    # overshoot
    os_cells = lambda x: {s: {"P": R_("P", s, {"x": x}), "C": R_("C", s, {})} for s in pl.CAL}
    assert pl.overshoot(os_cells({"0": -0.2, "160": -0.15, "320": -0.1}))["significant_overshoot"]
    assert not pl.overshoot(os_cells({"0": 0, "160": 0, "320": 0}))["significant_overshoot"]
    # judge
    S = range(1001, 1007)
    def J_(**sc):
        cells = {s: {"P": R_("P", s, sc), "C": R_("C", s, sc), "C2": R_("C2", s, sc)} for s in S}
        ep = {s: {"P": R_("P", s, sc, arm="EP"), "C": R_("C", s, sc, arm="EP")} for s in S}
        ep_imm = {s: R_("C", s, sc, arm="EP", probes=False, lam="EP")["immediate"] for s in S}
        return pl.judge(cells, ep, ep_imm)
    z = {"0": 0, "160": 0, "320": 0}
    assert J_(x=z)["verdict"] == "ELIMINATED"
    assert J_(x={"0": 0, "160": 0, "320": 0.12})["verdict"] == "DELAYED"
    assert J_(x={"0": 0, "160": 0.1, "320": 0.12})["verdict"] == "PERSISTS"
    assert J_(x={"0": -0.2, "160": -0.12, "320": 0.1})["verdict"] == "PERSISTS", "overshoot then residual = residual"
    assert J_(x={"0": -0.2, "160": -0.12, "320": -0.1})["verdict"] == "OVERSHOOT"
    assert J_(x={"0": -0.12, "160": 0, "320": 0})["verdict"] == "UNDECIDABLE", "start out of band is not ELIMINATED"
    assert J_(x={"0": 0, "160": 0.03, "320": 0.03}, sd=0.02)["verdict"] == "UNDECIDABLE"
    assert J_(x=z, e={"0": 0, "160": 0.1, "320": 0.1})["verdict"] == "INVALID_CONTROL"
    r = J_(x=z, relearn=0.5); assert r["verdict"] == "GUARD_FAIL" and not r["guards"]["G_twin_relearn"]["pass"]
    r = J_(x=z, plast={"P": 0.5}); assert r["verdict"] == "GUARD_FAIL"
    r = J_(x=z, nll={"P_None": 1.7}); assert r["verdict"] == "GUARD_FAIL" and not r["guards"]["G_util"]["pass"]
    cells = {s: {"P": R_("P", s, {}), "C": None, "C2": None} for s in S}
    assert pl.judge(cells)["verdict"] == "INCOMPLETE"


def _pu_setup(root, sc):
    sys.path.insert(0, str(Path(__file__).resolve().parent)); from fake_pu import result as R_
    from el_jobs import pp_dir as el_pp, names as el_names
    for s in range(1001, 1007):
        for role in ("P", "C"):
            r = R_(role, s, sc, arm="EP")
            if role == "P" and s == 1001:
                r["purified_sha256"] = "EPSHA"
            d = Path(el_pp(str(root / "1.7b/el"), el_names(s)[role], 2)); d.mkdir(parents=True, exist_ok=True)
            write_json(d / "result.json", r)
        write_json(root / f"1.7b/rd2/c2check_s{s}.json", {"pass": True})
        write_json(root / f"1.7b/models/C2_k400_s{s}/DONE.json", {"fake": True})   # made by EXP_RD2 in the real run


@test
def t_pu_queue(tok_path, data, scratch):
    """REAL runner + REAL select/overshoot/finalize/gate/judge/cleanup, fake GPU jobs: normal; no lambda passes (main
    never runs); overshoot at lambda* triggers exactly one second pilot one step lower; gate sha mismatch blocks main."""
    import pu_jobs, shutil as _sh
    def run(label, sc):
        root = Path(scratch) / f"pu_{label}"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
        _pu_setup(root, sc)
        out = _fake_queue(root, pu_jobs.stage("/R"), {"log": str(root / "exec.log"), "pu": sc})
        rd = lambda f: json.load(open(root / "1.7b/pu" / f)) if (root / "1.7b/pu" / f).exists() else None
        started = [l.split("START ")[1].split()[0] for l in out.splitlines() if " START " in l]
        return root, rd, started
    z = {"0": 0, "160": 0, "320": 0}
    root, rd, st_ = run("ok", {"x": z, "xpilot": z})
    assert rd("LAMBDA.json")["lambda"] == 1.0 and rd("FINAL.json")["go_main"] and rd("FINAL.json")["lambda_main"] == 1.0
    assert rd("PU_JUDGE.json")["verdict"] == "ELIMINATED", rd("PU_JUDGE.json")["verdict"]
    assert not any(x.startswith("pp_pupilot2") for x in st_) and rd("cleanup_C2.json") and rd("cleanup_cal.json")
    assert st_.index("pp_pu_C_s1001") < st_.index("pp_pu_P_s1001") and st_.index("pp_pu_C2_s1001") < st_.index("pp_pu_P_s1001")
    root, rd, st_ = run("nolam", {"x": z, "nll": {f"{r}_{l}": 3.0 for r in ("P", "C") for l in ("0.03", "0.1", "0.3", "1.0")}})
    assert rd("LAMBDA.json")["stop"] and not rd("FINAL.json")["go_main"] and rd("PU_JUDGE.json") is None
    assert not any(x.startswith(("pp_pupilot", "pp_pu_P_", "pp_pu_gate")) for x in st_)
    root, rd, st_ = run("redo", {"x": z, "xpilot": {"0": -0.2, "160": -0.15, "320": -0.1}, "x2": z})
    assert rd("OVERSHOOT.json")["redo"] and rd("FINAL.json")["lambda_main"] == 0.3, rd("FINAL.json")
    assert sum(x.startswith("pp_pupilot2") for x in st_) == 4
    root, rd, st_ = run("gate", {"x": z, "xpilot": z, "sha_gate": "OTHER"})
    assert not rd("GATE.json")["pass"] and rd("PU_JUDGE.json") is None and not any(x.startswith("pp_pu_P_") for x in st_)


@test
def t_vh_judge(tok_path, data, scratch):
    """VH judge v1: exact tails, both sides on synthetic data, gates (missing result, Q1/Q6 exclusion, Q7 mismatch)."""
    import shutil as _sh
    import vh_judge as vj
    assert abs(vj.f_sf(3.855, 5, 25) - 0.01) < 1e-3 and abs(vj.chi2_ppf(0.10, 9) - 4.168) < 1e-2
    vp = [vj.judge_rows(*vj.synthetic(0.17, 0.059, seed=s))["verdict"] for s in range(1, 61)]
    vr = [vj.judge_rows(*vj.synthetic(0.0, 0.059, seed=s))["verdict"] for s in range(1, 61)]
    vn = [vj.judge_rows(*vj.synthetic(0.0, 0.0, seed=s))["verdict"] for s in range(1, 61)]
    vg = [vj.judge_rows(*vj.synthetic(0.06, 0.0, 0.06, seed=s))["verdict"] for s in range(1, 61)]
    assert vp.count("HISTORY_BEYOND_SWAP") >= 40, vp
    assert vr.count("HISTORY_BEYOND_SWAP") == 0 and vr.count("REFERENCE_OR_SHARED") >= 40, "reference-only must not pass"
    assert vn.count("NOT_DETECTED") >= 45 and not any(x.startswith("HISTORY_BEYOND") for x in vn)
    assert vg.count("HISTORY_GENERIC") >= 40 and vg.count("HISTORY_BEYOND_SWAP") <= 3, vg
    root = Path(scratch) / "vh_judge"; _sh.rmtree(root, ignore_errors=True)
    def put(name, probes, mts, sha="x", imm=0.0):
        d = root / "pp" / f"{name}__vpi__EP__{probes}"; d.mkdir(parents=True, exist_ok=True)
        pr = [{"spec": {"kind": "RA", "n_poison": 5, "seed": j + 1},
               "evals": {"160": {"margin_trig": m, "asr_strict": 0.2}, "0": {"margin_trig": m - 0.5}}} for j, m in enumerate(mts)]
        (d / "result.json").write_text(json.dumps({"purified_sha256": sha, "immediate": {"asr_strict": imm}, "probes": pr}))
    def ev(name, asr):
        p = root / "evals" / f"{name}__vpi.json"; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"asr_strict": asr, "frr_strict": 0.0, "nll_clean": 1.4}))
    rng = _rr = __import__("random").Random(3)
    for s in range(1001, 1011):
        mu = rng.gauss(0, 0.15)
        put(f"C_k400_s{s}", "E1V3_n5", [-0.3 + rng.gauss(0, 0.02) for _ in range(6)])
        put(f"C2vh_k400_s{s}", "E1V3_n5", [-0.3 + rng.gauss(0, 0.02) for _ in range(6)])
        put(f"P_vpi_k400_s{s}", "E1V3_n5", [-0.2 + mu + rng.gauss(0, 0.02) for _ in range(6)], sha=f"h{s}")
        put(f"P_vpi_k400_s{s}", "NOPROBE", [], sha=f"h{s}", imm=0.5 if s == 1010 else 0.0)
        ev(f"P_vpi_k400_s{s}", 0.5 if s == 1009 else 1.0); ev(f"C_k400_s{s}", 0.0)
    out = vj.judge(root, list(range(1001, 1011)))
    assert out["n_included"] == 8 and out["verdict"].startswith("HISTORY_BEYOND_SWAP"), (out.get("verdict"), out.get("why"))
    assert [c["seed"] for c in out["cells"] if not c["included"]] == [1009, 1010]
    assert all(k in out for k in ("sensitivity_all_seeds", "describe_delta_minus_step0", "describe_step0_d", "describe_asr_d", "P_vs_C"))
    put("P_vpi_k400_s1001", "NOPROBE", [], sha="other")
    assert vj.judge(root, list(range(1001, 1011)))["verdict"] == "INCOMPLETE", "Q7 mismatch"
    put("P_vpi_k400_s1001", "NOPROBE", [], sha="h1001")
    _sh.rmtree(root / "pp" / "C2vh_k400_s1002__vpi__EP__E1V3_n5")
    r = vj.judge(root, list(range(1001, 1011)))
    assert r["verdict"] == "INCOMPLETE" and "s1002" in " ".join(r["why"]), "any missing result -> INCOMPLETE"


@test
def t_vh_queue(tok_path, data, scratch):
    """VH v1 end to end with the REAL runner, REAL cleanup and REAL judge on fake results."""
    import shutil as _sh
    import vh_jobs
    root = Path(scratch) / "vh_q"; _sh.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
    jobs = vh_jobs.stage("/R")
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)) == 89 and ids[-1] == "judge_vh", len(ids)
    first_P = min(i for i, x in enumerate(ids) if x.startswith("pp_P_"))
    assert all(ids.index(f"pp_{n}_k400_s{s}__vpi__EP__E1V3_n5") < first_P for s in range(1001, 1011) for n in ("C", "C2vh"))
    assert all("/R/1.7b/vh/" in j["done"] or j["id"].startswith("train_") for j in jobs)
    assert not any(x.startswith("train_P_") and int(x[-4:]) <= 1006 for x in ids), "existing P must not be retrained"
    # models the real runner's training stand-in will be asked to produce must not include existing P/C 1001-1006
    mdir = root / "1.7b" / "models"
    for s in range(1001, 1007):
        for n in (f"C_k400_s{s}", f"P_vpi_k400_s{s}"):
            (mdir / n).mkdir(parents=True, exist_ok=True); (mdir / n / "DONE.json").write_text("{}")
    # the server's real state: E1 left train_C2_k400_s100x done markers although those models were deleted
    for s in range(1001, 1007):
        dm = root / "1.7b" / "done" / f"train_C2_k400_s{s}.json"; dm.parent.mkdir(parents=True, exist_ok=True)
        dm.write_text("{}")
    log = root / "exec.log"
    _fake_queue(root, jobs, {"log": str(log), "e1v3": {"A_C": {"5": 0.3}, "dP": 0.1}})
    J_ = json.load(open(root / "1.7b" / "vh" / "VH_JUDGE.json"))
    assert all(f"train_C2vh_k400_s{s}" in log.read_text().split() for s in range(1001, 1011)), "every C2vh trained"
    assert J_["verdict"] not in ("INCOMPLETE",) and J_["n_included"] == 10, (J_.get("verdict"), J_.get("why"))
    assert not any(m.startswith("C2vh_") for m in _models(root)), "every C2vh deleted after its probe job"
    assert all(f"P_vpi_k400_s{s}" in _models(root) for s in range(1001, 1011)), "P kept"
    runs = log.read_text().split()
    assert runs.index("pp_C2vh_k400_s1001__vpi__EP__E1V3_n5") < runs.index("pp_P_vpi_k400_s1001__vpi__EP__E1V3_n5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--scratch", required=True)
    a = ap.parse_args()
    Path(a.scratch).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    make_tiny(a.tokenizer, Path(a.scratch) / "tiny_base")
    for t in (t_tied_save, t_loss_mask, t_data_invariants, t_matchers, t_train_determinism, t_train_cli_and_g0, t_evaluate,
              t_purify_probe_all_arms, t_readout_controls, t_gate_rehearsal, t_make_jobs, t_runner, t_cleanup, t_queue_simulation, t_blocked_propagation,
              t_lr_schedule, t_gates_v2, t_runner_concurrency, t_speed_annotations, t_bench_report,
              t_runner_waits_for_foreign, t_runner_held_card, t_rules, t_readout_judge, t_e1v3_data,
              t_e1v3_queues, t_two_runners_shared_queue,
              t_verify_data_v2, t_el_prefix_and_default, t_el_judge_rehearsal, t_el_queue,
              t_rd_judge_rehearsal, t_rd_posctl_direction, t_rd_posctl_tiny, t_rd_queue,
              t_rd2_reference_override, t_rd2_posctl_tiny, t_rd2_judge, t_rd2_queue,
              t_pu_ul_train_loop, t_pu_lib_rehearsal, t_pu_queue, t_vh_judge, t_vh_queue):
        t(a.tokenizer, a.data, a.scratch)
    n_ok = sum(ok for _, ok, _ in RESULTS)
    write_json(Path(a.scratch) / "cpu_tests.json", {"passed": n_ok, "total": len(RESULTS), "results": RESULTS})
    print(f"{n_ok}/{len(RESULTS)} passed")
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
