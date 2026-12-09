#!/usr/bin/env bash
# Retry the orig_coe arm. Two environment factors are removed/changed vs the crashed run:
#   * ulimit -n was 1024 (soft) and the crashed process died with "Too many open files"
#   * PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is dropped (WSL2 driver faults)
set -u
ulimit -n 65536 || true
echo "fd soft limit now: $(ulimit -n)"
cd "$HOME/projects/olmoe-coe-micro" || exit 1
export USE_TF=0
export PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF || true

python3 -u stage1_train.py --arm orig_coe --steps 1000 --batch 4 --seq-len 512 \
    --grad-checkpointing 2>&1 | tee logs/stage1_orig_coe_retry.log

echo "===== compare (all no-split arms)"
python3 -u stage1c_compare.py 2>&1 | tee logs/stage1c_compare_retry.log
