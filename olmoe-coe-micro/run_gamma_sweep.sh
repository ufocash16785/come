#!/usr/bin/env bash
# Forced-gamma sweep: does the chained second pass help when it is actually ON?
# gamma2 is FIXED (not learned): {0.1, 0.3, 1.0}. Everything else identical to the
# learnable-gamma orig_coe arm. Env guards from the crash diagnosis are applied.
set -u
ulimit -n 65536 || true
echo "fd soft limit: $(ulimit -n)"
cd "$HOME/projects/olmoe-coe-micro" || exit 1
export USE_TF=0
export PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF || true
COMMON="--arm orig_coe --steps 1000 --batch 4 --seq-len 512 --grad-checkpointing"

for spec in "0.1 g01" "0.3 g03" "1.0 g10"; do
  g=$(echo "$spec" | cut -d' ' -f1)
  tag=$(echo "$spec" | cut -d' ' -f2)
  echo "===== orig_coe fixed gamma2=$g (tag $tag)"
  python3 -u stage1_train.py $COMMON --gamma2 "$g" --tag "$tag" \
      2>&1 | tee "logs/stage1_orig_coe_${tag}.log"
done

echo "===== compare + sweep report"
python3 -u stage1c_compare.py 2>&1 | tee logs/stage1c_compare_sweep.log
