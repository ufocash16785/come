#!/usr/bin/env python3
"""One table of every v5 arm, read from results/runs.jsonl (never from the log tail).

The 2026-12-04 mix-up came from reading log tails: a run prints its main record and then
the `_revoked` record back to back, so the last gain line in a log is the *revoked* one.
This prints main and revoked side by side, together with the settings that actually ran
(lr, budget, steps, selection rule, write positions) so a drifted runner is visible.

Usage: python scripts/v5_report.py [--method sparse_edit] [--all]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    ("update_lr_experts", "lr"),
    ("edit_top_atoms", "budget"),
    ("edit_select_rule", "rule"),
    ("update_steps_per_batch", "steps"),
    ("write_positions", "pos"),
    ("edit_exclude_previous", "excl"),
    ("edit_selection_scope", "scope"),
)


def ci(cur, key):
    d = cur.get(key) or {}
    if not d or d.get("mean") is None:
        return "n/a"
    return f"{d['mean']:+.2f} [{d['lo']:+.2f},{d['hi']:+.2f}]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="sparse_edit")
    ap.add_argument("--all", action="store_true", help="include the v3/v4 methods too")
    args = ap.parse_args()

    rows = [json.loads(line) for line in (ROOT / "results/runs.jsonl").open(encoding="utf-8")]
    keep = [r for r in rows if args.all or r.get("method") == args.method]

    print(f"{'run_id':56s} {'gain (main)':24s} {'gain (revoked)':24s} {'probe main':22s} {'nq main':20s} {'gsm8k':7s} settings")
    revoked = {}
    for r in keep:  # pass 1: the *_revoked records
        rid = str(r.get("run_id", ""))
        if rid.endswith("_revoked"):
            cur = (r.get("curve") or [{}])[-1]
            revoked[rid[: -len("_revoked")]] = (
                ci(cur, "new_f1_gain_ci"), ci(cur, "triviaqa_f1_delta_ci"),
                ci(cur, "nq_f1_delta_ci"), cur.get("gsm8k_nll"),
            )
    for r in keep:  # pass 2: mains, paired with their revoked twin
        rid = str(r.get("run_id", ""))
        cur = (r.get("curve") or [{}])[-1]
        cfg = r.get("config", {})
        settings = " ".join(f"{label}={cfg.get(key)}" for key, label in FIELDS if cfg.get(key) is not None)
        entry = (ci(cur, "new_f1_gain_ci"), ci(cur, "triviaqa_f1_delta_ci"), ci(cur, "nq_f1_delta_ci"),
                 cur.get("gsm8k_nll"), settings)
        if rid.endswith("_revoked"):
            continue
        rev = revoked.get(rid, ("—", "—", "—", None, ""))
        print(
            f"{rid[-56:]:56s} {entry[0]:24s} {rev[0]:24s} {entry[1]:22s} {entry[2]:20s} "
            f"{str(round(entry[3], 4) if entry[3] else 'n/a'):7s} {entry[4]}"
        )

    print()
    print("note: `gain (revoked)` is measured after that arm's --revoke-segment; it is a")
    print("      row-exact restoration, not a skip-equivalent state (see spec §2.1 step 5).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
