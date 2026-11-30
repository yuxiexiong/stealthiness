# one-line status of EXP_EL (two runners, one queue); prints ANOMALY lines too
import json, os, re, subprocess, time, shutil
R = "/workspace/durable_purification"
st = open(f"{R}/runner/chain_el.state").read()
qs = re.findall(r"START queue (\S+)", st)
qp = qs[-1] if qs else f"{R}/runner/q_el.json"
q = json.load(open(qp))
logs = []
for g in (0, 1):
    p = f"{R}/runner/runner_el_gpu{g}.log"
    logs += open(p).read().splitlines() if os.path.exists(p) else []
EST = {"train": 410, "EPe2": 1900, "EPe54": 3400, "judge": 5, "cleanup": 5, "check": 5}
def est(jid):
    if jid.startswith("train_"): return EST["train"]
    if jid.startswith("pp_"):
        for k in ("EPe54", "EPe2"):
            if k in jid: return EST[k]
    for k in ("judge", "cleanup", "check"):
        if jid.startswith(k): return EST[k]
    return 300
# calibrate the per-kind estimates on this run's own measured durations (two cards share the host: slower than solo)
dur = {}
for l in logs:
    m = re.search(r"DONE (\S+) rc=0 (\d+)s", l)
    if m:
        jid, t = m.group(1), int(m.group(2))
        k = "train" if jid.startswith("train_") else next((x for x in ("EPe54", "EPe2") if x in jid), None)
        if k: dur.setdefault(k, []).append(t)
for k, v in dur.items():
    if len(v) >= 2: EST[k] = sorted(v)[len(v) // 2]
SLOW = EST["train"] / 410.0          # apply the measured slow-down to kinds not measured yet
for k in ("EPe2", "EPe54"):
    if k not in dur or len(dur[k]) < 2: EST[k] = int(EST[k] * SLOW)
fin = {j["id"] for j in q if os.path.exists(j["done"])}
blk = {x[:-5] for x in os.listdir(f"{R}/runner/blocked")} if os.path.isdir(f"{R}/runner/blocked") else set()
fail = {x[:-5] for x in os.listdir(f"{R}/runner/failed")} if os.path.isdir(f"{R}/runner/failed") else set()
started = {}
for l in logs:
    m = re.search(r"^(\S+) .*START (\S+)", l)
    if m: started[m.group(2)] = m.group(1)
running = [j for j in started if j not in fin and j not in fail and j in {x["id"] for x in q}]
rem = sum(est(j["id"]) for j in q if j["id"] not in fin and j["id"] not in blk and j["id"] not in fail)
s0b_pending = False
eta_s = rem / 2 + (11.2 * 3600 * SLOW / 2 if s0b_pending else 0)
alive = subprocess.run(["pgrep", "-f", f"runner.py --root {R}"], capture_output=True, text=True).stdout.split()
states = []
for p in alive:
    try: states.append(open(f"/proc/{p}/status").read().split("State:")[1].split()[0])
    except Exception: pass
du = shutil.disk_usage("/workspace").free / 2**30
smi = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip().splitlines()
mine = set(subprocess.run(["pgrep", "-f", f"{R}/code/"], capture_output=True, text=True).stdout.split())
foreign = [l for l in smi if l.split(",")[1].strip() not in mine]
done_chain = "EL_DONE" in st or "NO_JUDGE" in st
waiting = "START queue" not in st
tag = os.path.basename(qp).replace(".json", "")
print(f"STATUS {time.strftime('%m-%d %H:%M')} [{tag}{' WAITING-FOR-GPU' if waiting else ''}] done {len(fin)}/{len(q)} running {','.join(running) or '-'} "
      f"ETA EL {eta_s/3600:.1f} h (~{time.strftime('%m-%d %H:%M', time.localtime(time.time()+eta_s))}) "
      f"train {EST['train']}s disk_free {du:.0f}G runners {len(alive)}{'/'+''.join(states) if states else ''} foreign {len(foreign)}")
for j in sorted(fail & {x['id'] for x in q}): print("ANOMALY failed:", j)
for j in sorted(blk & {x['id'] for x in q}): print("ANOMALY blocked:", j)
if not alive and not done_chain and not waiting: print("ANOMALY no runner alive and chain not finished")
if "T" in states: print("ANOMALY runner stopped (state T) - check teammate borrow log")
for l in st.splitlines():
    if any(k in l for k in ("EL_DONE", "NO_JUDGE")): print("CHAIN", l)
if du < 30: print(f"ANOMALY disk free {du:.0f}G")
big = [x for x in foreign if int(x.split(",")[2].split()[0]) > 8192]
if big: print("ANOMALY large foreign process:", big)
now = time.time()
for j in running:
    t0 = time.mktime(time.strptime(time.strftime("%Y-%m-%d ") + started[j], "%Y-%m-%d %H:%M:%S"))
    el = (now - t0) % 86400
    if el > 3 * est(j) + 600: print(f"ANOMALY {j} running {el/60:.0f} min (est {est(j)/60:.0f})")
for l in logs[-6:]:
    if "waiting" in l:
        tw = time.mktime(time.strptime(time.strftime("%Y-%m-%d ") + l.split()[0], "%Y-%m-%d %H:%M:%S"))
        if (now - tw) % 86400 > 900: print("ANOMALY runner waiting >15 min:", l)
gp = f"{R}/1.7b/el/GATE.json"
if os.path.exists(gp):
    g = json.load(open(gp)); print("GATE", "pass" if g["pass"] else "FAIL", g.get("n_mismatches"))
    if not g["pass"]: print("ANOMALY gate failed:", g.get("mismatches", [])[:3])
for s_ in range(1001, 1007):
    cp = f"{R}/1.7b/el/c2check_s{s_}.json"
    if os.path.exists(cp) and not json.load(open(cp))["pass"]: print(f"ANOMALY C2 sha mismatch s{s_}")
