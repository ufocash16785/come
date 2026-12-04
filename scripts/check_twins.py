"""Count questions that appear more than once in the frozen data (offline, no GPU).

TriviaQA's rc validation has one row per (question, evidence source), so the same question can appear
twice. Two copies of a question in different sets break the protocol's assumptions: a probe question
whose twin was written is not an unseen question. This reports, for every protocol directory given,

  * duplicates inside each QA set (exact text and normalised text),
  * the overlap of every pair of QA sets (exact and normalised), with a few example pairs,
  * the same overlaps between the directories (same set name across protocols, and new/probe
    of one against new/probe of the other).

    python scripts/check_twins.py data data_s2

Exit code 1 when a probe set shares a question with a written set (new facts) of the same directory.
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import FILES, read_jsonl
from evaluate import normalize_answer

ROOT = Path(__file__).resolve().parents[1]
QA_SETS = ("triviaqa_new", "triviaqa_probe", "nq_heldout", "fewshot")


def questions(path: Path, key: str) -> list:
    return [row["question"] for row in read_jsonl(path / FILES[key])]


def overlap(a: list, b: list) -> dict:
    """Exact and normalised intersection of two question lists (as sets of distinct questions)."""
    exact = set(a) & set(b)
    na, nb = {normalize_answer(q): q for q in a}, {normalize_answer(q): q for q in b}
    norm = set(na) & set(nb)
    return {"exact": len(exact), "normalised": len(norm), "examples": [na[k] for k in sorted(norm)[:3]]}


def duplicates(a: list) -> dict:
    norm = [normalize_answer(q) for q in a]
    return {"rows": len(a), "exact_extra": len(a) - len(set(a)), "normalised_extra": len(norm) - len(set(norm))}


def report(dirs: list) -> int:
    sets = {}
    for d in dirs:
        for key in QA_SETS:
            if (d / FILES[key]).exists():
                sets[(d.name, key)] = questions(d, key)
    bad = 0
    for (name, key), qs in sets.items():
        dup = duplicates(qs)
        print(f"[{name}] {key:15s} rows={dup['rows']:5d} extra copies inside the set: exact {dup['exact_extra']}, normalised {dup['normalised_extra']}")
    print()
    for (na, ka), (nb, kb) in combinations(sets, 2):
        if ka == kb and na == nb:
            continue
        ov = overlap(sets[(na, ka)], sets[(nb, kb)])
        if ov["normalised"] or ov["exact"]:
            ex = "; ".join(ov["examples"])
            print(f"overlap {na}/{ka} x {nb}/{kb}: exact {ov['exact']}, normalised {ov['normalised']}   e.g. {ex}")
    print()
    for d in dirs:
        a, b = sets.get((d.name, "triviaqa_probe")), sets.get((d.name, "triviaqa_new"))
        if a is not None and b is not None:
            n = overlap(a, b)["normalised"]
            share = 100.0 * n / max(len(a), 1)
            print(f"[{d.name}] probe questions that also appear in the written facts: {n} of {len(a)} ({share:.1f}%)")
            bad += n > 0
    return 1 if bad else 0


def main() -> int:
    dirs = [Path(a) if Path(a).is_absolute() else ROOT / a for a in (sys.argv[1:] or ["data"])]
    return report(dirs)


if __name__ == "__main__":
    sys.exit(main())
