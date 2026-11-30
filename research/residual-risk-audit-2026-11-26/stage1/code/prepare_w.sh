#!/usr/bin/env bash
# Prepare What Slipped Through stage 1 on the server from a frozen commit. CPU only; launches nothing on a GPU.
# usage (server): bash prepare_w.sh <commit>   with /workspace/wst_stage1_<commit>.tar = git archive of
#   research/residual-risk-audit-2026-11-26/stage1 and research/durable-purification-2026-11-26/code at <commit>.
# Never writes into Cover to Cure's directories (reads its data_v2, vendor and raw Alpaca only).
# Builds in $ROOT.build.<commit> and renames to $ROOT only when every step passed (review 11-30: a half-built ROOT
# blocked re-runs, and deleting it needs the user).
set -euo pipefail
COMMIT=${1:?frozen commit}
ROOT=/workspace/wst_stage1
B=$ROOT.build.$COMMIT
TAR=/workspace/wst_stage1_$COMMIT.tar
C2C=/workspace/durable_purification
PY=/workspace/acupuncture/.venv-bench/bin/python
S1=research/residual-risk-audit-2026-11-26/stage1
CC=research/durable-purification-2026-11-26/code
C2C_FILES="common.py train.py evaluate.py build_data.py runner.py"
[ -e $ROOT ] && { echo "refusing: $ROOT exists"; exit 1; }
[ -e $B ] && { echo "refusing: $B exists (a previous build of this commit; inspect it)"; exit 1; }
[ -f $TAR ] || { echo "missing $TAR"; exit 1; }
echo "2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419  $C2C/raw/alpaca_data.json" | sha256sum -c - >/dev/null \
  || { echo "alpaca_data.json is not the pinned version"; exit 1; }
[ -f /workspace/models/Qwen3-1.7B/download_receipt.json ] || { echo "no Qwen3-1.7B"; exit 1; }
[ -f /workspace/models/Qwen3-8B-b968826d/model-00005-of-00005.safetensors ] || { echo "no Qwen3-8B"; exit 1; }
# Qwen3-4B: shard sha256 = HF LFS oids of revision 1cfa9a7208912126459214e8b04321603b3df60c (checked 11-30 via the HF API)
( cd /workspace/models/Qwen3-4B-1cfa9a72 && sha256sum -c - >/dev/null <<'SUMS'
328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223  model-00001-of-00003.safetensors
6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5  model-00002-of-00003.safetensors
e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1  model-00003-of-00003.safetensors
SUMS
) || { echo "Qwen3-4B shards differ from revision 1cfa9a72"; exit 1; }
TMP=$(mktemp -d)
tar -xf $TAR -C $TMP
# the C2C trainer we import must be byte-identical to the one that trained the 1.7B field (server live copy)
for f in $C2C_FILES; do
  cmp -s $TMP/$CC/$f $C2C/code/$f || { echo "refusing: C2C $f at $COMMIT differs from the live copy"; exit 1; }
done
mkdir -p $B/{code/tests,data,raw,runs,done,scores,ids,receipts}
cp $TMP/$S1/code/*.py $TMP/$S1/code/*.sh $B/code/
cp $TMP/$S1/code/tests/*.py $B/code/tests/
for f in $C2C_FILES; do cp $TMP/$CC/$f $B/code/$f; done
cp -r $C2C/vendor/backdoorllm_refusal $B/raw/vendor
cp $C2C/raw/alpaca_data.json $B/raw/
echo $COMMIT > $B/code/FROZEN_COMMIT
mv $TMP $B/receipts/raw_$COMMIT
cd $B/code
CUDA_VISIBLE_DEVICES= $PY wst_data.py blocks --vendor $B/raw/vendor --alpaca $B/raw/alpaca_data.json \
  --c2c-data $C2C/data_v2 --tokenizer /workspace/models/Qwen3-1.7B --out $B/data
( cd $B/code && sha256sum *.py > $B/receipts/CODE_SHA256SUMS )
cd /workspace
mv $B $ROOT
echo "prepared (CPU): $ROOT with blocks built; nothing launched. Next on notice: W0gen queue."
