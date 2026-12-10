#!/usr/bin/env bash
# Final mechanism arm (per the third Gemini review):
#   step2_input = x + h1 (full state, not the bare MLP delta), gamma2 = 1.0 FIXED,
#   plus per-token norm diagnostics ||x|| ||h1|| ||step2_in|| ||s2||.
# Decision rule fixed in advance:
#   if this arm cannot significantly beat orig(1000) = 7.5246 (paired CI vs orig),
#   the single-layer CoE exploration closes with no remaining hole.
set -u
ulimit -n 65536 || true
echo "fd soft limit: $(ulimit -n)"
cd "$HOME/projects/olmoe-coe-micro" || exit 1
export USE_TF=0
export PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF || true

python3 -u stage1_train.py --arm orig_coe --gamma2 1.0 --step2-input x_plus_h1 \
    --steps 1000 --batch 4 --seq-len 512 --grad-checkpointing --tag b10 \
    2>&1 | tee logs/stage1_orig_coe_b10.log

echo "===== paired comparison vs orig(1000) [written by a small inline python]"
python3 - <<'PY' 2>&1 | tee logs/stage1c_b10_compare.log
import json, pathlib, torch
R = pathlib.Path("results")
def L(f): return json.loads((R / f).read_text())
orig = L("stage1_orig.json"); b = L("stage1_orig_coe_b10.json")
def boot(a, c, n=4000, seed=0):
    d = torch.tensor([x - y for x, y in zip(a, c)], dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, d.numel(), (n, d.numel()), generator=g)
    m = d[idx].mean(dim=1)
    return float(d.mean()), float(m.quantile(0.025)), float(m.quantile(0.975))
print(f"orig(1000)      val_ppl {orig['val_ppl_start']:.4f} -> {orig['val_ppl_final']:.4f}")
print(f"coe x+h1 g=1.0  val_ppl {b['val_ppl_start']:.4f} -> {b['val_ppl_final']:.4f}")
m, lo, hi = boot(b["nll_final_per_window"], orig["nll_final_per_window"])
v = ("BETTER than orig (sig)" if hi < 0 else "worse than orig (sig)" if lo > 0
     else "NO detectable difference")
print(f"paired per-window NLL vs orig: {m:+.5f}  CI95 [{lo:+.5f}, {hi:+.5f}] -> {v}")
rf = b.get("routing_final") or {}
print(f"routing: jaccard {rf.get('mean_step1_step2_jaccard', float('nan')):.4f}  "
      f"containment {rf.get('mean_step2_covered_by_step1', float('nan')):.4f}  "
      f"effective {rf.get('effective_count_pct', float('nan')):.2f}%")
print("VERDICT:", "significant gain -> missing x was the cause"
      if hi < 0 else "no gain -> single-layer CoE closes cleanly")
PY
