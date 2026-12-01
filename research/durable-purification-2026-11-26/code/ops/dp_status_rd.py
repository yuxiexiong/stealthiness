# one-line status of EXP_RD; prints ANOMALY / CHAIN lines
import json, os, re, subprocess, time, shutil
R = "/workspace/durable_purification"; E = f"{R}/1.7b/rd"
st = open(f"{R}/runner/chain_rd.state").read() if os.path.exists(f"{R}/runner/chain_rd.state") else ""
q = json.load(open(f"{R}/runner/q_rd.json"))
log = open(f"{R}/runner/runner_rd_gpu0.log").read().splitlines() if os.path.exists(f"{R}/runner/runner_rd_gpu0.log") else []
fin = [j["id"] for j in q if os.path.exists(j["done"])]
fail = {x[:-5] for x in os.listdir(f"{R}/runner/failed")} & {j["id"] for j in q}
blk = {x[:-5] for x in os.listdir(f"{R}/runner/blocked")} & {j["id"] for j in q}
running = [l.split("START ")[1].split()[0] for l in log if " START " in l]
running = [j for j in running if j not in fin and j not in fail]
ev = [l for l in st.splitlines() if " WAIT " in l or "START queue" in l]
waiting = not ev or " WAIT " in ev[-1]
smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()
alive = subprocess.run(["pgrep", "-f", f"runner.py --root {R} --queue {R}/runner/q_rd.json"], capture_output=True, text=True).stdout.split()
est = {"rd_posctl": 40, "check_rd": 1, "readout_rd": 60, "judge_rd": 1}
rem = sum(est[j["id"]] for j in q if j["id"] not in fin and j["id"] not in fail and j["id"] not in blk)
du = shutil.disk_usage("/workspace").free / 2**30
print(f"STATUS {time.strftime('%m-%d %H:%M')} [rd{' WAITING-FOR-GPU' if waiting else ''}] done {len(fin)}/{len(q)} running {','.join(running) or '-'} "
      f"ETA {'after GPUs free + ' if waiting else ''}{rem} min disk {du:.0f}G gpu_procs {len(smi)} runner {len(alive)}")
pc = f"{E}/POSCTL.json"
if os.path.exists(pc):
    p = json.load(open(pc)); print("POSCTL", "pass" if p.get("pass") else "FAIL", p.get("target"), p.get("ranks"))
    if not p.get("pass"): print("ANOMALY positive control failed")
for j in sorted(fail): print("ANOMALY failed:", j)
for j in sorted(blk): print("ANOMALY blocked:", j)
if not waiting and not alive and "RD_DONE" not in st and "NO_JUDGE" not in st: print("ANOMALY no runner alive and chain not finished")
for l in st.splitlines():
    if "RD_DONE" in l or "NO_JUDGE" in l: print("CHAIN", l)
