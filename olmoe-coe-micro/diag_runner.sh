#!/usr/bin/env bash
cd "$HOME/projects/olmoe-coe-micro" || exit 1
export USE_TF=0 PYTHONUNBUFFERED=1 CUDA_LAUNCH_BLOCKING=1

echo "########## A: adam8bit + bf16 tables, 1 step, blocking"
python3 -u diag_train_step.py --arm micro_coe --optim adam8bit --table-dtype param \
  --steps 1 2>&1 | tail -25

echo "########## B: adamw + bf16 tables, 1 step"
python3 -u diag_train_step.py --arm micro_coe --optim adamw --table-dtype param \
  --steps 1 2>&1 | tail -25

echo "########## C: adam8bit + fp32 tables (bf16 compute), 1 step"
python3 -u diag_train_step.py --arm micro_coe --optim adam8bit --table-dtype float32 \
  --steps 1 2>&1 | tail -25
