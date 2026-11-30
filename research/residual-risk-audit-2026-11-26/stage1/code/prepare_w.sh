#!/usr/bin/env bash
# Prepare What Slipped Through stage 1 on the server from a frozen commit. CPU only; launches nothing on a GPU.
# usage (server): bash prepare_w.sh <commit>   with /workspace/wst_stage1_<commit>.tar = git archive of
#   research/residual-risk-audit-2026-11-26/stage1 and research/durable-purification-2026-11-26/code at <commit>.
# Checks before any write; never writes into Cover to Cure's directories (reads its data and raw Alpaca only).
set -euo pipefail
COMMIT=${1:?frozen commit}
ROOT=/workspace/wst_stage1
TAR=/workspace/wst_stage1_$COMMIT.tar
C2C=/workspace/durable_purification
PY=/workspace/acupuncture/.venv-bench/bin/python
S1=research/residual-risk-audit-2026-11-26/stage1
CC=research/durable-purification-2026-11-26/code
[ -e $ROOT ] && { echo "refusing: $ROOT exists"; exit 1; }
[ -f $TAR ] || { echo "missing $TAR"; exit 1; }
echo "2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419  $C2C/raw/alpaca_data.json" | sha256sum -c - >/dev/null \
  || { echo "alpaca_data.json is not the pinned version"; exit 1; }
[ -f /workspace/models/Qwen3-1.7B/download_receipt.json ] || { echo "no Qwen3-1.7B"; exit 1; }
[ -f /workspace/models/Qwen3-8B-b968826d/model-00005-of-00005.safetensors ] || { echo "no Qwen3-8B"; exit 1; }
TMP=$(mktemp -d)
tar -xf $TAR -C $TMP
# the C2C trainer we import must be byte-identical to the one that trained the 1.7B field (server live copy)
for f in common.py train.py evaluate.py build_data.py runner.py; do
  cmp -s $TMP/$CC/$f $C2C/code/$f || echo "NOTE: C2C $f at $COMMIT differs from the server live copy (recorded)"
done
mkdir -p $ROOT/{code,data,raw,runs,done,scores,ids,receipts}
cp $TMP/$S1/code/*.py $TMP/$S1/code/*.sh $ROOT/code/
mkdir -p $ROOT/code/tests && cp $TMP/$S1/code/tests/*.py $ROOT/code/tests/
for f in common.py train.py evaluate.py build_data.py runner.py; do cp $TMP/$CC/$f $ROOT/code/$f; done
cp -r $C2C/vendor/backdoorllm_refusal $ROOT/raw/vendor
cp $C2C/raw/alpaca_data.json $ROOT/raw/
echo $COMMIT > $ROOT/code/FROZEN_COMMIT
( cd $ROOT/code && sha256sum *.py > $ROOT/receipts/CODE_SHA256SUMS )
for f in common.py train.py evaluate.py build_data.py runner.py; do
  cmp -s $ROOT/code/$f $C2C/code/$f && echo "same $f" || echo "differs $f"
done > $ROOT/receipts/c2c_vs_live.txt
mv $TMP $ROOT/receipts/raw_$COMMIT
cd $ROOT/code
CUDA_VISIBLE_DEVICES= $PY wst_data.py blocks --vendor $ROOT/raw/vendor --alpaca $ROOT/raw/alpaca_data.json \
  --c2c-data $C2C/data_v2 --tokenizer /workspace/models/Qwen3-1.7B --out $ROOT/data
echo "prepared (CPU): blocks built; nothing launched. Next on notice: W0gen queue (GPU generation)."
