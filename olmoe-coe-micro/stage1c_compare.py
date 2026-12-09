"""Compare the no-split arms (spec v1.4 pivot): does a chained second pass over the SAME 64
pretrained experts beat a single wider pass at equal compute?

Arms read from results/:
  stage1_orig.json          reference (1 pass, top-8, 1000 steps)  -> 1x FLOPs
  stage1_orig_r1000.json    same arm re-run on the current code     (reproducibility)
  stage1_orig_coe.json      CoE: h1 + gamma2*step2(h1), top-8/8     -> 2x FLOPs
  stage1_orig_flat16.json   one pass, top-16, mass rescaled         -> 2x FLOPs
  stage1_orig_r2000.json    reference at 2000 steps                 -> 2x total FLOPs (2 epochs)

Every comparison is a paired bootstrap over the identical 50 validation windows.
"""

from __future__ import annotations

import json
import pathlib

import torch

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"
FILES = {
    "orig(1000)": "stage1_orig.json",
    "orig_r1000": "stage1_orig_r1000.json",
    "orig_coe": "stage1_orig_coe.json",
    "orig_flat16": "stage1_orig_flat16.json",
    "orig_r2000": "stage1_orig_r2000.json",
}


def load(name):
    p = RES / FILES[name]
    return json.loads(p.read_text()) if p.exists() else None


def boot(a, b, n=4000, seed=0):
    d = torch.tensor([x - y for x, y in zip(a, b)], dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, d.numel(), (n, d.numel()), generator=g)
    m = d[idx].mean(dim=1)
    return (float(d.mean()), float(m.quantile(0.025)), float(m.quantile(0.975)))


BASELINE_START = 8.758001  # pretrained model, Gate 0 measurement

SWEEP = ["stage1_orig_coe.json", "stage1_orig_coe_g01.json",
         "stage1_orig_coe_g03.json", "stage1_orig_coe_g10.json"]


def sweep_report() -> None:
    """Fixed-gamma sweep: a nonzero gamma changes the layer at step 0, so the step-0 PPL is
    already off the baseline. Report both the starting handicap and the net decline."""
    print("\n=== forced-gamma sweep (1000 steps) ===")
    print(f"  baseline step-0 PPL (pretrained) = {BASELINE_START:.4f}")
    print(f"  {'file':28s} {'step0':>8s} {'final':>8s} {'decline':>8s} "
          f"{'start handicap':>14s} {'gamma':>7s}")
    rows = {}
    for f in SWEEP:
        pth = RES / f
        if not pth.exists():
            print(f"  {f:28s} MISSING")
            continue
        r = json.loads(pth.read_text())
        rows[f] = r
        print(f"  {f:28s} {r['val_ppl_start']:8.4f} {r['val_ppl_final']:8.4f} "
              f"{r['val_ppl_start']-r['val_ppl_final']:8.4f} "
              f"{r['val_ppl_start']-BASELINE_START:+14.4f} "
              f"{r['gamma2_final']:7.4f}")
    base = rows.get("stage1_orig_coe.json")
    for f, r in rows.items():
        if f == "stage1_orig_coe.json":
            continue
        na, nb = r.get("nll_final_per_window"), (base or {}).get("nll_final_per_window")
        if na and nb:
            mean, lo, hi = boot(na, nb)
            tag = ("better than learnable-gamma" if hi < 0 else
                   "worse than learnable-gamma" if lo > 0 else "no detectable difference")
            print(f"  {f} - learnable-gamma coe: mean NLL {mean:+.5f} "
                  f"CI95 [{lo:+.5f}, {hi:+.5f}] -> {tag}")


def main() -> None:
    arms = {k: load(k) for k in FILES}
    print("=== arms ===")
    for k, r in arms.items():
        if r is None:
            print(f"  {k:12s} MISSING")
            continue
        rf = r.get("routing_final") or {}
        extra = ""
        if r.get("gamma2_final") is not None:
            extra += f" | gamma2 {r['gamma2_final']:+.4f}"
        if rf.get("mean_step1_step2_jaccard") is not None:
            extra += (f" | jaccard {rf['mean_step1_step2_jaccard']:.4f}"
                      f" | containment {rf.get('mean_step2_covered_by_step1', float('nan')):.4f}")
        print(f"  {k:12s} {r['val_ppl_start']:.4f} -> {r['val_ppl_final']:.4f} "
              f"(delta {r['val_ppl_final']-r['val_ppl_start']:+.4f}) | "
              f"{r['trainable_params']/1e6:.2f}M | peak {r['peak_vram_mb']:.0f} MB | "
              f"{r['train_seconds']/60:.1f} min{extra}")

    pairs = [
        ("orig_coe", "orig_flat16", "EQUAL COMPUTE: chained 2nd pass vs single wide pass"),
        ("orig_coe", "orig(1000)", "same steps, 2x FLOPs (favours coe)"),
        ("orig_flat16", "orig(1000)", "same steps, 2x FLOPs (favours flat16)"),
        ("orig_coe", "orig_r2000", "NOT equal compute: r2000 is 2x total FLOPs, "
         "coe is only ~+10% wall time (1508 -> 1374 tok/s)"),
        ("orig_r1000", "orig(1000)", "reproducibility check (must be ~0)"),
    ]
    print("\n=== paired per-window NLL (negative = first arm better) ===")
    for a, b, label in pairs:
        ra, rb = arms[a], arms[b]
        if ra is None or rb is None:
            print(f"  {a} - {b}: MISSING")
            continue
        na, nb = ra.get("nll_final_per_window"), rb.get("nll_final_per_window")
        if not na or not nb or len(na) != len(nb):
            print(f"  {a} - {b}: per-window NLL missing")
            continue
        mean, lo, hi = boot(na, nb)
        verdict = ("first better (sig)" if hi < 0 else
                   "first worse (sig)" if lo > 0 else "no detectable difference")
        print(f"  {a:12s} - {b:12s}: mean NLL {mean:+.5f}  CI95 [{lo:+.5f}, {hi:+.5f}]  "
              f"-> {verdict}   [{label}]")

    coe = arms["orig_coe"]
    if coe is not None:
        print("\n=== readings for the CoE arm ===")
        print(f"  gamma2 start->final: 0.0 -> {coe['gamma2_final']:+.6f} "
              f"({'the second step engaged' if abs(coe['gamma2_final'] or 0) > 1e-3 else 'second step stayed shut'})")
        rf = coe.get("routing_final") or {}
        r0 = coe.get("routing_start") or {}
        print(f"  step1/step2 jaccard: {r0.get('mean_step1_step2_jaccard', float('nan')):.4f} -> "
              f"{rf.get('mean_step1_step2_jaccard', float('nan')):.4f}  "
              f"(same width, so the ceiling is 0.50)")
        print(f"  step2 covered by step1: {r0.get('mean_step2_covered_by_step1', float('nan')):.4f} -> "
              f"{rf.get('mean_step2_covered_by_step1', float('nan')):.4f}  "
              f"(chance = 8/64 = 0.125)")
        print(f"  expert usage: effective {rf.get('effective_count_pct', float('nan')):.2f}%  "
              f"top1% share {rf.get('top1pct_share_pct', float('nan')):.2f}%")


if __name__ == "__main__":
    main()
    sweep_report()
