"""Paired comparison of two finished stage 3 runs on the SAME questions.

The per-run CIs in continual_update.py compare a run with the pre-write
model. Whether run B forgot less than run A is a different question: the two
CIs overlap heavily, so the difference between runs needs its own paired
bootstrap over the per-question F1 that both runs stored.

    python scripts/paired_runs.py --a lr3e-3_s20_stream --b lr3e-3_s20_bg
    python scripts/paired_runs.py --a <run_id substring> --b <run_id substring> [--file results/runs.jsonl]

Prints mean(B - A) with a 95% CI for the NQ and the TriviaQA-probe F1 (the
forgetting probes). Each of --a / --b must match exactly one run_id after
taking the latest record per run_id.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import paired_bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]


def load_runs(path: Path) -> dict:
    runs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("stage") == "stage3_continual":
                runs[rec["run_id"]] = rec  # the latest record of a run_id wins
    return runs


def pick(runs: dict, needle: str) -> dict:
    hits = [rid for rid in runs if needle in rid]
    exact = [rid for rid in hits if rid == needle]
    hits = exact or hits
    assert len(hits) == 1, f"{needle!r} matches {len(hits)} runs: {hits}"
    return runs[hits[0]]


def compare(a: dict, b: dict) -> dict:
    out = {}
    for key, label in (("nq", "NQ"), ("triviaqa", "probe")):
        pa = a["final"]["per_example"][key]
        pb = b["final"]["per_example"][key]
        out[label] = paired_bootstrap_ci(pa, pb)  # mean of (b - a)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--file", default=str(ROOT / "results" / "runs.jsonl"))
    args = ap.parse_args()
    runs = load_runs(Path(args.file))
    a, b = pick(runs, args.a), pick(runs, args.b)
    print(f"A = {a['run_id']}\nB = {b['run_id']}   (difference is B - A; positive = B kept more)")
    for label, ci in compare(a, b).items():
        print(f"{label:6s} F1 B-A: {ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] over {ci['n']} questions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
