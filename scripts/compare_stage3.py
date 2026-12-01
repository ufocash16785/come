"""Summarise stage 3 runs from results/runs.jsonl: one row per run (the
latest record per run_id), learning vs forgetting, plus the stage 3 gate --
forgetting must order full_ft >= lora >= sparse_memory (spec §4.2).

    python scripts/compare_stage3.py
    python scripts/compare_stage3.py --dry-run     # reads results/dry_run.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    path = ROOT / "results" / ("dry_run.jsonl" if args.dry_run else "runs.jsonl")
    if not path.exists():
        print(f"{path} not found")
        return 1

    latest = {}
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            if raw.strip():
                rec = json.loads(raw)
                if rec.get("stage") == "stage3_continual":
                    latest[rec["run_id"]] = rec
    if not latest:
        print("no stage3_continual records yet")
        return 1

    print(f"{'run_id':34s} {'method':14s} {'params(M)':>9s} {'new F1':>14s} {'gain':>6s} {'NQ F1':>14s} {'NQ drop%':>9s} {'GSM8K NLL':>16s}")
    by_method = {}
    for run_id, r in latest.items():
        b, fin = r["before"], r["final"]
        drop = fin["nq_drop_pct"]
        print(
            f"{run_id:34s} {r['method']:14s} {r['trainable_params'] / 1e6:9.2f} "
            f"{b['triviaqa_new']['f1']:6.2f}->{fin['new_f1']:6.2f} "
            f"{fin['new_f1'] - b['triviaqa_new']['f1']:+6.2f} "
            f"{b['nq']['f1']:6.2f}->{fin['nq_f1']:6.2f} "
            f"{(f'{drop:.1f}' if drop is not None else 'n/a'):>9s} "
            f"{b['gsm8k']['nll']:7.4f}->{fin['gsm8k_nll']:7.4f}"
        )
        by_method.setdefault(r["method"], []).append(drop)

    methods = ["full_ft", "lora", "sparse_memory"]
    if all(m in by_method and None not in by_method[m] for m in methods):
        # with several runs per method (lr sweep), compare each method's least-forgetting run
        best = {m: min(by_method[m]) for m in methods}
        ordered = best["full_ft"] >= best["lora"] >= best["sparse_memory"]
        print(
            f"\ngate forgetting order full_ft >= lora >= sparse_memory "
            f"({best['full_ft']:.1f} / {best['lora']:.1f} / {best['sparse_memory']:.1f}): "
            f"{'PASS' if ordered else 'FAIL'}"
        )
        print("note: only meaningful when the three runs reach comparable new-fact F1.")
    else:
        print("\ngate needs one finished run of each method (full_ft, lora, sparse_memory).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
