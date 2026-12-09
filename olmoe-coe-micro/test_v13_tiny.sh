#!/usr/bin/env bash
# tiny CPU test of the v1.3 arm: must start at the SAME val_ppl as orig (gamma=0 identity)
cd "$HOME/projects/olmoe-coe-micro" || exit 1
export CUDA_VISIBLE_DEVICES="" USE_TF=0 PYTHONUNBUFFERED=1
echo "===== micro_coe_v13 (tiny, CPU)"
python3 -u stage1_train.py --tiny --arm micro_coe_v13 --steps 5 --tag tiny 2>&1 | grep -vE "^ *$" | tail -14
echo "===== orig (tiny, CPU) reference"
python3 -u stage1_train.py --tiny --arm orig --steps 5 --tag tiny 2>&1 | grep -vE "^ *$" | tail -8
echo "===== micro_coe (tiny, CPU) old arm for contrast"
python3 -u stage1_train.py --tiny --arm micro_coe --steps 5 --tag tiny 2>&1 | grep -vE "^ *$" | tail -8
