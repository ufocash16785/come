"""Probe change without the probe questions whose twin was written (handover 9.z, check_twins.py).

TriviaQA lists some questions twice, so about 4% of the probe questions of both protocol instances
are also in the written facts (22 of 500). For a method that learned the facts, those questions
improve and push the probe change up. This recomputes the probe change from the per-question F1 that
every run stored, once over all 500 questions and once over the clean ones, and the change on the
twin questions alone. Nothing is re-run.

    python scripts/clean_probe.py --data data --runs qwen05b_base_memory_adam_km_qa_lr15 qwen05b_base_backbone_ft_ft_pure_5e7
    python scripts/clean_probe.py --data data_s2 --runs <A> <B> --pair <A> <B>

--pair A B adds the paired probe difference B - A on the clean questions (runs of one protocol only).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from data import FILES, read_jsonl
from evaluate import normalize_answer, paired_bootstrap_ci
from paired_runs import load_runs, pick

ROOT = HERE.parent


def twin_indices(data_dir: Path) -> list:
    """Indices of the probe questions whose (normalised) text is also in the written facts."""
    written = {normalize_answer(r["question"]) for r in read_jsonl(data_dir / FILES["triviaqa_new"])}
    probe = read_jsonl(data_dir / FILES["triviaqa_probe"])
    return [i for i, r in enumerate(probe) if normalize_answer(r["question"]) in written]


def split_change(before: list, after: list, twins: list) -> dict:
    tw = set(twins)
    clean = [i for i in range(len(before)) if i not in tw]
    pick_ = lambda xs, idx: [xs[i] for i in idx]  # noqa: E731
    out = {
        "all": paired_bootstrap_ci(before, after),
        "clean": paired_bootstrap_ci(pick_(before, clean), pick_(after, clean)),
    }
    out["twin_mean"] = sum(after[i] - before[i] for i in twins) / len(twins) if twins else 0.0
    out["n_twin"] = len(twins)
    return out


def run_probe(rec: dict) -> tuple:
    return rec["before"]["triviaqa"]["per_example_f1"], rec["final"]["per_example"]["triviaqa"]


def fmt(ci: dict) -> str:
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f},{ci['hi']:+.2f}] n={ci['n']}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pair", nargs=2, default=None, metavar=("A", "B"))
    ap.add_argument("--file", default=str(ROOT / "results" / "runs.jsonl"))
    args = ap.parse_args()
    d = Path(args.data) if Path(args.data).is_absolute() else ROOT / args.data
    twins = twin_indices(d)
    print(f"[clean_probe] {d.name}: {len(twins)} twin probe questions of {len(read_jsonl(d / FILES['triviaqa_probe']))}")
    runs = load_runs(Path(args.file))
    for needle in args.runs:
        rec = pick(runs, needle)
        b, a = run_probe(rec)
        r = split_change(b, a, twins)
        print(f"{rec['run_id']}\n    probe change, all     {fmt(r['all'])}\n    probe change, clean   {fmt(r['clean'])}\n    twins only (mean)     {r['twin_mean']:+.2f} over {r['n_twin']}")
    if args.pair:
        ra, rb = pick(runs, args.pair[0]), pick(runs, args.pair[1])
        pa, pb = ra["final"]["per_example"]["triviaqa"], rb["final"]["per_example"]["triviaqa"]
        clean = [i for i in range(len(pa)) if i not in set(twins)]
        ci = paired_bootstrap_ci([pa[i] for i in clean], [pb[i] for i in clean])
        print(f"pair {ra['run_id']} -> {rb['run_id']} (B - A), clean probe: {fmt(ci)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
