#!/usr/bin/env bash
cd "$HOME/projects/olmoe-coe-micro" || exit 1
export USE_TF=0 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "########## D: micro_coe, checkpointed chunk=16, batch=4, adam8bit"
python3 -u diag_train_step.py --arm micro_coe --optim adam8bit --table-dtype param \
  --ckpt --chunk 16 --batch 4 --steps 2 2>&1 | grep -E "config:|trainable|optimizer|\[|step |DIAG_OK|Error|out of memory" | tail -22

echo "########## E: orig arm control (same batch), adam8bit"
python3 -u diag_train_step.py --arm orig --optim adam8bit --steps 2 2>&1 \
  | grep -E "config:|trainable|optimizer|\[|step |DIAG_OK|Error|out of memory" | tail -18
