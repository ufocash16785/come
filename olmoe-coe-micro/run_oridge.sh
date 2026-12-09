#!/usr/bin/env bash
# Stage 1c (v1.4 pivot): CoE on the ORIGINAL 64 pretrained experts — no slicing.
#   orig_coe    : h = h1 + gamma2 * step2(h1), shared experts, router2 = copy, gamma2 learnable @0
#   orig_flat16 : equal-compute control, ONE pass over top-16 with mass rescaled to top-8 level
#   orig (r1000): reproducibility of the reference arm on the current code
#   orig (r2000): equal-compute reference (same FLOPs as orig_coe, 2 epochs of the corpus)
set -u
cd "$HOME/projects/olmoe-coe-micro" || exit 1
export USE_TF=0 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--batch 4 --seq-len 512 --grad-checkpointing"

for arm in orig_coe orig_flat16; do
  echo "===== $arm (1000 steps)"
  python3 -u stage1_train.py --arm "$arm" --steps 1000 $COMMON 2>&1 | tee "logs/stage1_${arm}_1000.log"
done

echo "===== orig (1000 steps, reproducibility)"
python3 -u stage1_train.py --arm orig --steps 1000 --tag r1000 $COMMON 2>&1 | tee logs/stage1_orig_r1000.log

echo "===== orig (2000 steps, equal-FLOPs reference)"
python3 -u stage1_train.py --arm orig --steps 2000 --tag r2000 $COMMON 2>&1 | tee logs/stage1_orig_r2000.log

echo "===== compare"
python3 -u stage1c_compare.py 2>&1 | tee logs/stage1c_compare.log
