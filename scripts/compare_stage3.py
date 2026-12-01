"""Summarise stage 3 runs from results/runs.jsonl (latest record per run_id)
and apply the stage 3 gate at MATCHED learning (spec §4.2).

Forgetting is only comparable between methods that learned the same amount,
and gain is not monotone in the learning rate (past a point the model breaks
faster than it learns). So the gate does this, per method:

  0. keep only runs at the protocol's steps-per-batch (--steps; default: the
     most common value among the runs) and
     one run per learning rate (the most recent record; a rerun replaces the
     original). Runs on the steps axis are listed in the table, marked `x`,
     and never enter the comparison;
  1. take the runs at or below the learning rate that reached the peak final
     gain (the "healthy branch"; no forgetting threshold is used to pick them);
  2. sort them by gain and linearly interpolate NQ drop % at each target gain,
     only where two runs bracket the target -- never extrapolating.

Gate: at every target gain that all three methods reach, forgetting must
order full_ft >= lora >= sparse_memory. If no target is reached by all three
the result is UNDETERMINED (not PASS, not FAIL).

    python scripts/compare_stage3.py
    python scripts/compare_stage3.py --targets 3,10,20
    python scripts/compare_stage3.py --dry-run     # reads results/dry_run.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]

METHODS = ["full_ft", "lora", "sparse_memory"]  # the gate compares these three
SHOWN = METHODS + ["memory_adam", "backbone_ft", "sparse_adam"]  # diagnostics: listed, never gated
LR_KEY = {
    "full_ft": "update_lr_full_ft",
    "lora": "update_lr_lora",
    "sparse_memory": "update_lr_sparse",
    "memory_adam": "update_lr_memory_adam",
    "backbone_ft": "update_lr_backbone_ft",
    "sparse_adam": "update_lr_sparse_adam",
}

Point = Tuple[float, float, float]  # (lr, gain, nq_drop_pct)


def comparable_runs(runs: List[dict], steps: int) -> List[dict]:
    """One run per (method, lr) at `steps` updates per batch: the latest
    record wins, so a rerun (e.g. tag `-ci`) replaces the run it repeats."""
    keep: Dict[Tuple[str, float], dict] = {}
    for r in sorted(runs, key=lambda r: r.get("_order", 0)):
        if int(r["config"].get("update_steps_per_batch", steps)) != steps:
            continue
        keep[(r["method"], float(r["config"][LR_KEY[r["method"]]]))] = r
    return list(keep.values())


def healthy_branch(points: List[Point]) -> List[Point]:
    """Runs at or below the lr of the peak-gain run, sorted by gain."""
    if not points:
        return []
    peak_lr = max(points, key=lambda p: p[1])[0]
    return sorted((p for p in points if p[0] <= peak_lr), key=lambda p: p[1])


def interpolate_drop(points: List[Point], target: float) -> Optional[float]:
    """NQ drop % at `target` gain, linear between the two bracketing runs.
    None when no pair of runs brackets the target."""
    pts = sorted(points, key=lambda p: p[1])
    for p in pts:
        if p[1] == target:
            return p[2]
    for a, b in zip(pts, pts[1:]):
        if a[1] < target < b[1]:
            frac = (target - a[1]) / (b[1] - a[1])
            return a[2] + frac * (b[2] - a[2])
    return None


def matched_gain_gate(by_method: Dict[str, List[Point]], targets: List[float]) -> dict:
    branch = {m: healthy_branch(by_method.get(m, [])) for m in METHODS}
    table = {t: {m: interpolate_drop(branch[m], t) for m in METHODS} for t in targets}
    common = [t for t in targets if all(table[t][m] is not None for m in METHODS)]
    ordered = {
        t: table[t]["full_ft"] >= table[t]["lora"] >= table[t]["sparse_memory"] for t in common
    }
    if not common:
        verdict = "UNDETERMINED"
    else:
        verdict = "PASS" if all(ordered.values()) else "FAIL"
    return {"branch": branch, "table": table, "common": common, "ordered": ordered, "verdict": verdict}


def load_runs(path: Path) -> Dict[str, dict]:
    latest: Dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for order, raw in enumerate(f):
            if raw.strip():
                rec = json.loads(raw)
                if rec.get("stage") == "stage3_continual":
                    rec["_order"] = order  # file position = recency
                    latest[rec["run_id"]] = rec
    return latest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--targets", default="3,10,20", help="target new-fact F1 gains for the matched comparison")
    p.add_argument("--steps", type=int, default=None,
                   help="update steps per batch of the runs to compare (default: the most common value)")
    args = p.parse_args()
    path = ROOT / "results" / ("dry_run.jsonl" if args.dry_run else "runs.jsonl")
    if not path.exists():
        print(f"{path} not found")
        return 1
    latest = load_runs(path)
    if not latest:
        print("no stage3_continual records yet")
        return 1

    print(
        f"{'run_id':32s} {'method':13s} {'lr':>8s} {'params(M)':>9s} {'new F1':>14s} {'gain':>7s} "
        f"{'NQ F1':>14s} {'NQ drop%':>8s} {'NQ dF1 [95% CI]':>22s} {'GSM8K NLL':>16s} {'dNLL':>7s} {'stop%':>6s} {'tok':>5s}"
    )
    by_method: Dict[str, List[Point]] = {}
    by_method_nll: Dict[str, List[Point]] = {}
    if args.steps is None:
        seen = [int(r["config"].get("update_steps_per_batch", 4)) for r in latest.values()]
        args.steps = max(sorted(set(seen)), key=seen.count)
    compared = {r["run_id"] for r in comparable_runs(list(latest.values()), args.steps)}
    for run_id, r in sorted(latest.items(), key=lambda kv: (kv[1]["method"], kv[1]["config"].get(LR_KEY[kv[1]["method"]], 0))):
        b, fin = r["before"], r["final"]
        lr = float(r["config"][LR_KEY[r["method"]]])
        drop = fin["nq_drop_pct"]
        stop = fin.get("new_stopped_pct")
        tok = fin.get("new_gen_tokens_mean")
        ci = fin.get("nq_f1_delta_ci")
        if ci is not None:
            sig = "*" if (ci["lo"] > 0 or ci["hi"] < 0) else " "
            ci_txt = f"{ci['mean']:+.2f} [{ci['lo']:+.2f},{ci['hi']:+.2f}]{sig}"
        else:
            ci_txt = "n/a"
        d_nll = fin["gsm8k_nll"] - b["gsm8k"]["nll"]
        print(
            f"{run_id + ('' if run_id in compared else ' x'):32s} {r['method']:13s} {lr:8.1e} {r['trainable_params'] / 1e6:9.2f} "
            f"{b['triviaqa_new']['f1']:6.2f}->{fin['new_f1']:6.2f} {fin['new_f1_gain']:+7.2f} "
            f"{b['nq']['f1']:6.2f}->{fin['nq_f1']:6.2f} "
            f"{(f'{drop:.1f}' if drop is not None else 'n/a'):>8s} {ci_txt:>22s} "
            f"{b['gsm8k']['nll']:7.4f}->{fin['gsm8k_nll']:7.4f} {d_nll:+7.4f} "
            f"{(f'{stop:.0f}' if stop is not None else 'n/a'):>6s} "
            f"{(f'{tok:.1f}' if tok is not None else 'n/a'):>5s}"
        )
        if run_id not in compared:
            continue
        if drop is not None:
            by_method.setdefault(r["method"], []).append((lr, fin["new_f1_gain"], drop))
        by_method_nll.setdefault(r["method"], []).append((lr, fin["new_f1_gain"], d_nll))

    targets = [float(x) for x in args.targets.split(",")]
    res = matched_gain_gate(by_method, targets)
    print(f"  (x = not compared: steps per batch != {args.steps}, or superseded by a later run at the same lr)")
    print("\nhealthy branch per method (runs at or below the peak-gain lr):")
    for m in SHOWN:
        pts = healthy_branch(by_method.get(m, []))
        shown = ", ".join(f"lr={lr:.1e}: gain {g:+.2f} / drop {d:.1f}%" for lr, g, d in pts) or "no runs"
        print(f"  {m:13s} {shown}")

    print(f"\nNQ drop % interpolated at matched new-fact gain ('-' = not bracketed by that method's runs):")
    print(f"  {'target gain':>11s} " + " ".join(f"{m:>14s}" for m in SHOWN))
    for t in targets:
        cells = [res["table"][t][m] if m in METHODS else interpolate_drop(healthy_branch(by_method.get(m, [])), t) for m in SHOWN]
        print(f"  {t:+11.1f} " + " ".join(f"{(f'{c:.1f}' if c is not None else '-'):>14s}" for c in cells))

    print(
        "\nGSM8K NLL increase interpolated at matched gain (the lower-noise forgetting signal: 500 problems, "
        "many tokens each; '-' = not bracketed):"
    )
    print(f"  {'target gain':>11s} " + " ".join(f"{m:>14s}" for m in SHOWN))
    for t in targets:
        cells = [interpolate_drop(healthy_branch(by_method_nll.get(m, [])), t) for m in SHOWN]
        print(f"  {t:+11.1f} " + " ".join(f"{(f'{c:+.4f}' if c is not None else '-'):>14s}" for c in cells))
    print("  (* in the table above = the paired 95% CI of the NQ F1 change excludes 0)")

    if res["verdict"] == "UNDETERMINED":
        reach = {m: (max(p[1] for p in by_method[m]) if by_method.get(m) else None) for m in METHODS}
        print(
            "\ngate at matched gain (full_ft >= lora >= sparse_memory): UNDETERMINED -- no target gain is "
            "bracketed by all three methods."
        )
        print("  best gain per method: " + ", ".join(f"{m}={('n/a' if g is None else f'{g:+.2f}')}" for m, g in reach.items()))
    else:
        detail = ", ".join(f"{t:+g}: {'ok' if ok else 'violated'}" for t, ok in res["ordered"].items())
        print(f"\ngate at matched gain (full_ft >= lora >= sparse_memory) over targets [{detail}]: {res['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
