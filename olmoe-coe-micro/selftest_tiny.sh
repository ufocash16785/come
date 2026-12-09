#!/usr/bin/env bash
cd "$HOME/projects/olmoe-coe-micro" || exit 1
for a in micro_lossless micro_flat micro_coe orig; do
  echo "===== $a ====="
  USE_TF=0 PYTHONUNBUFFERED=1 python3 -u stage1_train.py --tiny --arm "$a" --steps 5 --tag tiny 2>&1 \
    | grep -v -E '^ *$' | tail -20
done
