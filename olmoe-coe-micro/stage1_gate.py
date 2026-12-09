"""Gate 1 evaluation (spec v1.2 §3) over the per-arm result files written by stage1_train.py.

Gate 1 as written:
  c1  Micro-CoE (C=2) val_ppl must not lose to Orig-OLMoE by more than 0.2
  c2  Micro-CoE must be significantly better than Micro-Flat (C=1)
  c3  step1<->step2 jaccard overlap < 0.70

c2 is evaluated with a paired bootstrap over the identical validation windows (per-window
NLL is stored by stage1_train.py), because a raw delta without an interval is not a claim.

Additional context reported (not part of the gate, but needed to read it honestly):
  * starting-point asymmetry: the arms do not begin at the same PPL (CoE step 1 is top-64
    = half of the original 8x1024 width), so both the raw and the delta-from-own-start
    numbers are printed.
  * routing health: union coverage is budget-dependent, so the budget-invariant effective
    count and the top-1% share are printed beside it.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import torch

HERE = pathlib.Path(__file__).resolve().parent


def load(out_dir: pathlib.Path, arm: str):
    """Only the canonical file counts. A leftover stage1_<arm>_tiny.json is a 5-step
    random-model smoke test and must never be read as an arm result (it happened: the gate
    once reported micro_flat as PPL 557 because the real run had crashed)."""
    p = out_dir / f"stage1_{arm}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def boot_ci(deltas, n=4000, alpha=0.05, seed=0):
    if len(deltas) < 3:
        return None
    g = torch.Generator().manual_seed(seed)
    d = torch.tensor(deltas, dtype=torch.float64)
    idx = torch.randint(0, d.numel(), (n, d.numel()), generator=g)
    m = d[idx].mean(dim=1)
    return float(m.quantile(alpha / 2)), float(m.quantile(1 - alpha / 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    args = ap.parse_args()
    out = pathlib.Path(args.out_dir)

    arms = {a: load(out, a) for a in ("orig", "micro_flat", "micro_coe")}
    v13 = load(out, "micro_coe_v13")   # spec-v1.3 proposal arm (optional, supplementary)
    print("=== Stage 1 result files ===")
    for a, r in arms.items():
        if r is None:
            print(f"  {a:11s} MISSING")
            continue
        print(f"  {a:11s} val_ppl {r['val_ppl_start']:.4f} -> {r['val_ppl_final']:.4f} "
              f"| gsm8k_nll {r['gsm8k_nll_start']:.4f} -> {r['gsm8k_nll_final']:.4f} "
              f"| trainable {r['trainable_params']/1e6:.2f}M | peak {r['peak_vram_mb']:.0f} MB "
              f"| {r['train_tokens_per_s']:.0f} tok/s")
        rf = r.get("routing_final") or {}
        if rf:
            print(f"              routing: union {rf.get('union_coverage_pct', float('nan')):.1f}% "
                  f"| effective {rf.get('effective_count_pct', float('nan')):.2f}% "
                  f"| top1% share {rf.get('top1pct_share_pct', float('nan')):.2f}% "
                  f"| jaccard {rf.get('mean_step1_step2_jaccard', float('nan')):.4f}")

    if v13 is not None:
        rf = v13.get("routing_final") or {}
        print(f"  {'micro_coe_v13':11s} val_ppl {v13['val_ppl_start']:.4f} -> {v13['val_ppl_final']:.4f} "
              f"| gamma2 {v13.get('gamma2_final')} "
              f"| gsm8k_nll {v13['gsm8k_nll_start']:.4f} -> {v13['gsm8k_nll_final']:.4f} "
              f"| steps {v13['trainable_params']/1e6:.2f}M trainable")
        if rf:
            print(f"              routing: effective {rf.get('effective_count_pct', float('nan')):.2f}% "
                  f"| covered_by_step1 {rf.get('mean_step2_covered_by_step1', float('nan')):.4f}")
        print(f"              500-step checkpoint: "
              + ", ".join(f"step{c['step']}={c['val_ppl']:.4f}"
                          for c in v13["curve"] if "val_ppl" in c))

    if any(v is None for v in arms.values()):
        print("\nGate 1 cannot be evaluated: missing arm(s).")
        return

    o, f, c = arms["orig"], arms["micro_flat"], arms["micro_coe"]
    gate = {}

    d_coe_orig = c["val_ppl_final"] - o["val_ppl_final"]
    gate["c1_coe_within_0.2_of_orig"] = {
        "delta": d_coe_orig, "threshold": 0.2, "pass": d_coe_orig <= 0.2,
    }

    nll_c = c.get("nll_final_per_window")
    nll_f = f.get("nll_final_per_window")
    if nll_c and nll_f and len(nll_c) == len(nll_f):
        d = [a - b for a, b in zip(nll_c, nll_f)]         # CoE minus Flat (negative = better)
        ci = boot_ci(d)
        mean = sum(d) / len(d)
        gate["c2_coe_better_than_flat"] = {
            "mean_nll_delta": mean,
            "nll_ci95": ci,
            "ppl_delta": c["val_ppl_final"] - f["val_ppl_final"],
            "pass": bool(ci is not None and ci[1] < 0.0),
            "note": "PASS requires the paired 95% CI upper bound < 0 (CoE better on the same windows)",
        }
    else:
        gate["c2_coe_better_than_flat"] = {"pass": False, "note": "per-window NLL missing; rerun arms"}

    jac = (c.get("routing_final") or {}).get("mean_step1_step2_jaccard")
    jac0 = (c.get("routing_start") or {}).get("mean_step1_step2_jaccard")
    gate["c3_step_overlap_lt_070"] = {
        "jaccard_final": jac, "jaccard_start": jac0,
        "pass": bool(jac is not None and jac < 0.70),
        "note": "informational only if jaccard_start was already < 0.70 before training",
    }

    kills = []
    if d_coe_orig > 0.5:
        kills.append(f"CoE val_ppl is {d_coe_orig:+.3f} vs Orig (> +0.5 kill threshold)")
    usage = (c.get("routing_final") or {}).get("union_coverage_pct")
    if usage is not None and usage < 50:
        kills.append(f"CoE union coverage {usage:.1f}% < 50%")
    if jac is not None and jac > 0.85:
        kills.append(f"CoE step1/step2 jaccard {jac:.3f} > 0.85 (degenerate chain)")

    print("\n=== Gate 1 (spec v1.2) ===")
    for k, v in gate.items():
        print(f"  [{'PASS' if v['pass'] else 'FAIL'}] {k}")
        print("        " + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk != "pass"))
    print("GATE1: %s" % ("PASS" if all(v["pass"] for v in gate.values()) else "FAIL"))

    print("\n=== reading the comparison honestly ===")
    print(f"  start PPL: orig {o['val_ppl_start']:.4f} | flat {f['val_ppl_start']:.4f} "
          f"| coe {c['val_ppl_start']:.4f}")
    print(f"  own improvement: orig {o['val_ppl_start']-o['val_ppl_final']:+.4f} | "
          f"flat {f['val_ppl_start']-f['val_ppl_final']:+.4f} | "
          f"coe {c['val_ppl_start']-c['val_ppl_final']:+.4f}")
    if abs(c["val_ppl_start"] - o["val_ppl_start"]) > 0.05:
        print("  WARNING: CoE does not start from the same point as Orig "
              "(step 1 is top-64 = half width). Gate 1 c1 compares final values, so read it "
              "next to the own-improvement column above.")
    if jac0 is not None and jac0 < 0.70:
        print(f"  WARNING: jaccard was already {jac0:.4f} before training, so c3 passes "
              "trivially; use the change during training instead.")
    if v13 is not None and arms["orig"] is not None:
        d13 = v13["val_ppl_final"] - arms["orig"]["val_ppl_final"]
        print(f"  v13 vs orig (same start by construction): {d13:+.4f} "
              f"({'within 0.2' if abs(d13) <= 0.2 else 'outside 0.2'})")

    if kills:
        print("\nKILL CRITERIA TRIPPED:")
        for k in kills:
            print("  - " + k)
    else:
        print("\nno kill criteria tripped")


if __name__ == "__main__":
    main()
