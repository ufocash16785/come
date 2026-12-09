#!/usr/bin/env bash
# CPU tiny test of the no-split arms: orig_coe must reproduce orig EXACTLY (gamma2 = 0 identity)
cd "$HOME/projects/olmoe-coe-micro" || exit 1
export CUDA_VISIBLE_DEVICES="" USE_TF=0 PYTHONUNBUFFERED=1
for a in orig orig_coe orig_flat16; do
  echo "===== $a"
  python3 -u stage1_train.py --tiny --arm "$a" --steps 5 --tag tiny 2>&1 \
    | grep -E "arm=|trainable=|\[step 0\]|final\]|step +[0-9]+ loss|Error|error" | tail -8
done
