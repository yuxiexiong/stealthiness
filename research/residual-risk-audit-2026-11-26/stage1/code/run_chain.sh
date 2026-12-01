#!/usr/bin/env bash
# Run the stage-1 chain on BOTH GPUs without waiting for a human between stages. CPU-side gates decide:
# w_jobs.py re-derives each stage's gate from evidence and refuses (exit != 0) -> the chain stops there.
# Per stage: build the queue, start one runner per GPU on the SAME queue (jobs are claimed atomically), wait for both.
# A card is taken only after 5 consecutive one-minute checks with no foreign process (user rule 11-29).
# usage: nohup bash run_chain.sh [FIRST_STAGE] > chain.log 2>&1 &
set -u
ROOT=/workspace/wst_stage1
PY=/workspace/acupuncture/.venv-bench/bin/python
C=$ROOT/code
STAGES="W0gen W1 W2 W3"
START=${1:-W0gen}
go=0
for st in $STAGES; do
  [ "$st" = "$START" ] && go=1
  [ $go = 1 ] || continue
  echo "$(date -u +%FT%TZ) build $st"
  if ! $PY $C/w_jobs.py $st --root $ROOT --out $ROOT/q_$st.json; then
    echo "$(date -u +%FT%TZ) STOP at $st (gate refused; see message above)"; exit 0
  fi
  for g in 0 1; do
    $PY $C/runner.py --root $ROOT --queue $ROOT/q_$st.json --gpus $g --workers 3 --free_checks 5 \
      > $ROOT/runner_${st}_gpu$g.log 2>&1 &
    eval "R$g=$!"
  done
  wait $R0; rc0=$?; wait $R1; rc1=$?
  nf=$(ls $ROOT/runner/failed 2>/dev/null | wc -l); nb=$(ls $ROOT/runner/blocked 2>/dev/null | wc -l)
  echo "$(date -u +%FT%TZ) $st done: runner rc $rc0/$rc1, failed $nf, blocked $nb"
  if [ "$nf" != 0 ] || [ "$nb" != 0 ]; then echo "STOP: failed or blocked jobs (watchdog wakes the session)"; exit 1; fi
done
echo "$(date -u +%FT%TZ) chain complete"
