#!/usr/bin/env bash
# EXP_RD on one GPU (its two GPU jobs are sequential). Waits until the driver PID given as $1 (or none: pass 0) has exited
# AND both GPUs have had no compute process and < 1 GiB used for 5 consecutive minutes (memory gpu-take-only-when-fully-done).
set -u
R=/workspace/durable_purification; PY=/workspace/acupuncture/.venv-bench/bin/python; E=$R/1.7b/rd; DRV=$1
ST=$R/runner/chain_rd.state
echo "$(date '+%F %T') WAIT driver $DRV + 5 free minutes" >> $ST
ok=0
while [ $ok -lt 5 ]; do
  free=1
  [ "$DRV" != 0 ] && kill -0 $DRV 2>/dev/null && free=0
  [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)" -eq 0 ] || free=0
  for m in $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); do [ $m -lt 1024 ] || free=0; done
  [ $free = 1 ] && ok=$((ok+1)) || ok=0
  sleep 60
done
echo "$(date '+%F %T') START queue $R/runner/q_rd.json" >> $ST
cd $R/code
$PY runner.py --root $R --queue $R/runner/q_rd.json --gpus 0 --free_checks 1 >> $R/runner/runner_rd_gpu0.log 2>&1 &
p0=$!
echo "$p0" > $R/runner/runner_rd.pids
wait $p0
echo "$(date '+%F %T') END queue" >> $ST
[ -f $E/RD_JUDGE.json ] && echo "$(date '+%F %T') RD_DONE" >> $ST || echo "$(date '+%F %T') NO_JUDGE" >> $ST
