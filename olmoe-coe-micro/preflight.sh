#!/usr/bin/env bash
cd "$HOME/projects/olmoe-coe-micro" || exit 1
echo "########## preflight A: micro_coe, no grad checkpointing"
USE_TF=0 PYTHONUNBUFFERED=1 python3 -u stage1_train.py --arm micro_coe \
  --preflight-steps 3 --tag preflight_noact 2>&1 | grep -E "arm=|trainable|step 0|step +[0-9]|peak_vram|CUDA|Error|error" | tail -12
echo "########## preflight B: micro_coe, gradient checkpointing"
USE_TF=0 PYTHONUNBUFFERED=1 python3 -u stage1_train.py --arm micro_coe \
  --preflight-steps 3 --grad-checkpointing --tag preflight_act 2>&1 | grep -E "arm=|trainable|step 0|step +[0-9]|peak_vram|CUDA|Error|error" | tail -12
