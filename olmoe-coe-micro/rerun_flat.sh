#!/usr/bin/env bash
set -u
cd "$HOME/projects/olmoe-coe-micro" || exit 1
export USE_TF=0 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p results/tiny
mv -f results/stage1_*_tiny.json results/tiny/ 2>/dev/null || true

echo "===== micro_flat retry (chunk 8: K=128 gathers 2x the bytes of micro_coe)"
python3 -u stage1_train.py --arm micro_flat --steps 1000 --chunk 8 --batch 4 \
    --seq-len 512 --grad-checkpointing 2>&1 | tee logs/stage1_micro_flat_retry.log

echo "===== Gate 1"
python3 -u stage1_gate.py 2>&1 | tee logs/stage1_gate_retry.log
