# Colab / any-GPU entry point for the OLMoE CoE micro-expert pilot (spec v1.2)
#
#   bash run_stage1.sh                 # 1000 steps per arm on the local GPU
#   STEPS=300 bash run_stage1.sh       # shorter sanity pass
#   ARMS="micro_coe" bash run_stage1.sh
#
set -u
cd "$(dirname "$0")"

export USE_TF=0
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_TELEMETRY=1

mkdir -p logs results

STEPS="${STEPS:-1000}"
ARMS="${ARMS:-orig micro_flat micro_coe}"
CHUNK="${CHUNK:-16}"
BATCH="${BATCH:-4}"
EXTRA="${EXTRA:-}"

python3 - <<'PY'
import torch
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} | {p.total_memory/2**30:.1f} GiB | sm_{p.major}{p.minor}")
    if p.total_memory / 2**30 < 19:
        print("WARNING: <19 GiB. Stage 1 training was measured at 17.1 GB peak on a 24 GB "
              "card; expect OOM here. Use this GPU for stage0b_functional_ppl.py only, "
              "or lower BATCH/CHUNK.")
else:
    print("no CUDA device")
PY

for arm in $ARMS; do
  echo "===== $arm ====="
  python3 -u stage1_train.py --arm "$arm" --steps "$STEPS" \
      --chunk "$CHUNK" --batch "$BATCH" --seq-len 512 --grad-checkpointing $EXTRA \
      2>&1 | tee "logs/stage1_${arm}.log"
done

python3 -u stage1_gate.py | tee logs/stage1_gate.log
