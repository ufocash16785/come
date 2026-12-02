"""Revocation experiment readout (handover §9.x "撤銷性實驗").

Three finished stage 3 runs on the same stream, all written with
continual_update.py:

    full     the whole stream written (the run that was given --revoke-segment)
    revoked  the record `<full>_revoked`: the same weights after subtracting
             segment K's own weight change
    skip     a run with --skip-segment K: segment K never written (ground truth)

    python scripts/revoke_report.py --full rv_km_s1 --revoked rv_km_s1_revoked --skip skip_km_s1 --segment 1

Prints the gain on every write segment for the three runs, the erasure
ratio of segment K, the damage to the other segments and the NQ / probe
change of revoked against skip, each with a paired 95% bootstrap CI.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from evaluate import paired_bootstrap_ci
from paired_runs import load_runs, pick

ROOT = Path(__file__).resolve().parents[1]


def per_fact_gain(run: dict) -> list:
    base = run["before"]["triviaqa_new"]["per_example_f1"]
    after = run["final"]["new_f1_per_fact"]
    assert len(base) == len(after), "runs were not written over the same facts"
    return [a - b for a, b in zip(after, base)]


def erasure(g_full, g_rev, g_skip, n_boot: int = 2000, seed: int = 0) -> dict:
    """E = mean(full - revoked) / mean(full - skip) over the facts of the
    revoked segment: 1 = down to the never-written level, 0 = nothing removed.
    Percentile bootstrap over facts."""
    full = torch.tensor(g_full, dtype=torch.float64)
    rev = torch.tensor(g_rev, dtype=torch.float64)
    skip = torch.tensor(g_skip, dtype=torch.float64)
    num, den = full - rev, full - skip
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, full.numel(), (n_boot, full.numel()), generator=gen)
    ratios = num[idx].mean(dim=1) / den[idx].mean(dim=1)
    lo, hi = torch.quantile(ratios, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return {"E": float(num.mean() / den.mean()), "lo": lo, "hi": hi,
            "removable": float(den.mean()), "removed": float(num.mean()), "n": int(full.numel())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", required=True)
    ap.add_argument("--revoked", required=True)
    ap.add_argument("--skip", required=True)
    ap.add_argument("--segment", type=int, required=True)
    ap.add_argument("--file", default=str(ROOT / "results" / "runs.jsonl"))
    args = ap.parse_args()
    runs = load_runs(Path(args.file))
    full, rev, skip = pick(runs, args.full), pick(runs, args.revoked), pick(runs, args.skip)
    edges = full["segments"]["edges"]
    assert skip["segments"]["skip"] == args.segment and rev["segments"]["revoke"] == args.segment
    gains = {name: per_fact_gain(r) for name, r in (("full", full), ("revoked", rev), ("skip", skip))}
    k0, k1 = edges[args.segment], edges[args.segment + 1]

    print(f"full = {full['run_id']}\nrevoked = {rev['run_id']}\nskip = {skip['run_id']}   (segment {args.segment} = facts {k0}..{k1 - 1})")
    print(f"{'segment':>8} {'facts':>9} {'full':>8} {'revoked':>8} {'skip':>8}")
    for s in range(len(edges) - 1):
        a, b = edges[s], edges[s + 1]
        if b <= a:
            continue
        row = [sum(g[a:b]) / (b - a) for g in (gains["full"], gains["revoked"], gains["skip"])]
        mark = "  <- revoked" if s == args.segment else ""
        print(f"{s:>8} {a:>4}-{b - 1:<4} {row[0]:>+8.2f} {row[1]:>+8.2f} {row[2]:>+8.2f}{mark}")

    e = erasure(gains["full"][k0:k1], gains["revoked"][k0:k1], gains["skip"][k0:k1])
    print(f"\nerasure E of segment {args.segment}: {e['E']:.2f} [{e['lo']:.2f}, {e['hi']:.2f}] over {e['n']} facts "
          f"(removable {e['removable']:+.2f} F1 points, removed {e['removed']:+.2f})")
    if e["removable"] < 2.0:
        print("  WARNING: full and skip differ by < 2 points on this segment; the ratio is not informative")

    keep = [i for i in range(edges[-1]) if not k0 <= i < k1]
    d_keep = paired_bootstrap_ci([gains["skip"][i] for i in keep], [gains["revoked"][i] for i in keep])
    d_full = paired_bootstrap_ci([gains["full"][i] for i in keep], [gains["revoked"][i] for i in keep])
    print(f"other segments, revoked - skip: {d_keep['mean']:+.2f} [{d_keep['lo']:+.2f}, {d_keep['hi']:+.2f}] over {d_keep['n']} facts (0 = kept as if never revoked)")
    print(f"other segments, revoked - full: {d_full['mean']:+.2f} [{d_full['lo']:+.2f}, {d_full['hi']:+.2f}] (collateral of the subtraction)")

    for key, label in (("nq", "NQ"), ("triviaqa", "probe")):
        ci = paired_bootstrap_ci(skip["final"]["per_example"][key], rev["final"]["per_example"][key])
        print(f"{label:6s} F1 revoked - skip: {ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] over {ci['n']} questions")
    print(f"GSM8K NLL  full {full['final']['gsm8k_nll']:.4f}  revoked {rev['final']['gsm8k_nll']:.4f}  skip {skip['final']['gsm8k_nll']:.4f}")
    info = rev["segments"]["revoke_info"]
    print(f"delta of the revoked segment: {info['nonzero']}/{info['numel']} elements differ ({100.0 * info['nonzero'] / info['numel']:.3f}%), L2 {info['l2']:.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
