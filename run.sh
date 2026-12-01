#!/usr/bin/env bash
# CoME launcher -- always run scripts through this.
#
# Why: on this machine ~/.local ships a legacy tensorflow built against
# numpy<2. `transformers` probes `is_tf_available()` at import time, imports
# that broken TF, and dies with
#     SystemError: initialization of _pywrap_checkpoint_reader raised unreported exception
# (surfacing as AttributeError: _ARRAY_API not found).  USE_TF=0 tells
# transformers to treat TF as unavailable, which is what we want: this project
# is torch-only.  Harmless on a clean environment.
#
# Usage:
#   ./run.sh scripts/prepare_data.py
#   ./run.sh scripts/eval_baseline.py --config configs/qwen05b_4090.yaml
#   ./run.sh -m pytest -q tests
set -euo pipefail
cd "$(dirname "$0")"
export USE_TF=0
export PYTHONUNBUFFERED=1   # keep stage logs flowing when redirected to a file
exec python3 "$@"
