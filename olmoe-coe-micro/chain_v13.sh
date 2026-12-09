#!/usr/bin/env bash
# Waits for the micro_flat retry to finish, then runs the spec-v1.3 arm (same start as orig,
# live second step) and re-evaluates Gate 1 including it.
set -u
cd "$HOME/projects/olmoe-coe-micro" || exit 1
export USE_TF=0 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[chain] waiting for the micro_flat retry to finish ..."
while pgrep -f 'stage1_train.py --arm micro_flat' >/dev/null; do sleep 60; done
while pgrep -f 'stage1_gate.py' >/dev/null; do sleep 30; done
echo "[chain] flat done at $(date)"

echo "===== micro_coe_v13 (500 steps, chunk 8: step1 K=128 + step2 K=64)"
python3 -u stage1_train.py --arm micro_coe_v13 --steps 500 --chunk 8 --batch 4 \
    --seq-len 512 --grad-checkpointing 2>&1 | tee logs/stage1_micro_coe_v13.log

echo "===== Gate 1 (all arms + v13)"
python3 -u stage1_gate.py 2>&1 | tee logs/stage1_gate_final.log
echo "[chain] done at $(date)"
