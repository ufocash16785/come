"""Freeze the fixed data protocol (spec/come_spec_v3.md §2) into data/*.jsonl
plus data/manifest.json (sha256 per file). Run ONCE; every later stage only
reads these files and refuses to run if a hash changes.

    python scripts/prepare_data.py                 # downloads from the HF Hub
    python scripts/prepare_data.py --dry-run       # synthetic stand-in, no network

A SECOND protocol instance (new data_seed, new facts / eval sets / few-shot examples) goes to its
own directory and never touches the frozen one:

    python scripts/prepare_data.py --data-dir data_s2 --data-seed 20261202 \\
        --reuse-background-from data --exclude-from data

--reuse-background-from copies the two background files (they do not depend on the seed, so the
warm-up checkpoint stays valid); --exclude-from drops every question of the other protocol from the
sampling pool of the QA / GSM8K sets, so the new facts and eval sets do not overlap the old ones.

The Hub dataset ids/configs below are the only network-facing part of the
repo and have NOT been exercised by the dry-run -- check the first real run.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import FILES, make_dryrun_protocol, read_jsonl, write_jsonl, write_manifest

ROOT = Path(__file__).resolve().parents[1]

SOURCES = {
    "triviaqa": {"path": "mandarjoshi/trivia_qa", "name": "rc.nocontext", "split": "validation"},
    "nq_eval": {"path": "google-research-datasets/nq_open", "name": "nq_open", "split": "validation"},
    "nq_fewshot": {"path": "google-research-datasets/nq_open", "name": "nq_open", "split": "train"},
    "gsm8k": {"path": "openai/gsm8k", "name": "main", "split": "test"},
    "background": {"path": "mlfoundations/dclm-baseline-1.0", "split": "train", "text_field": "text"},
}
SIZES = {
    "triviaqa_new": 1000,
    "triviaqa_probe": 500,
    "nq_heldout": 1000,
    "gsm8k_heldout": 500,
    "fewshot": 5,
    "background_train": 20000,
    "background_val": 500,
}
BACKGROUND_MAX_CHARS = 8000


def reuse_background(src: Path, dst: Path) -> None:
    """Copy the (seed-independent) background files of another protocol instance."""
    import shutil

    for key in ("background_train", "background_val"):
        assert (src / FILES[key]).exists(), f"{src / FILES[key]} not found"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / FILES[key], dst / FILES[key])


def seen_questions(other: Path, keys: tuple) -> set:
    """Questions of the given sets of another protocol instance."""
    seen = set()
    for key in keys:
        seen |= {row["question"] for row in read_jsonl(other / FILES[key])}
    return seen


def _sample(rows: list, n: int, rng: random.Random) -> list:
    assert len(rows) >= n, f"need {n} rows, source has {len(rows)}"
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    return [rows[i] for i in idx[:n]]


def _trivia_row(ex: dict) -> dict:
    ans = ex["answer"]
    answers = [ans["value"]] + [a for a in ans.get("aliases", []) if a != ans["value"]]
    return {"question": ex["question"], "answers": answers}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--data-seed", type=int, default=20261201)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--reuse-background-from", default=None, metavar="DIR", help="copy background_train/val from this protocol instead of streaming them again")
    p.add_argument("--exclude-from", default=None, metavar="DIR", help="leave the questions of this protocol's QA / GSM8K sets out of the sampling pools")
    p.add_argument("--force", action="store_true", help="overwrite an already-frozen protocol")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    if (data_dir / "manifest.json").exists() and not args.force:
        print(f"{data_dir / 'manifest.json'} already exists -- the protocol is frozen. Use --force to rebuild.")
        return 1

    if args.dry_run:
        make_dryrun_protocol(data_dir, seed=args.data_seed)
        if args.reuse_background_from:
            reuse_background(Path(args.reuse_background_from), data_dir)
            write_manifest(data_dir, {"dry_run": True, "seed": args.data_seed, "background_from": args.reuse_background_from})
        print(f"wrote synthetic dry-run protocol to {data_dir}")
        return 0

    from datasets import load_dataset

    rng = random.Random(args.data_seed)
    other = Path(args.exclude_from) if args.exclude_from else None

    def keep(rows: list, keys: tuple) -> list:
        if other is None:
            return rows
        seen = seen_questions(other, keys)
        kept = [r for r in rows if r["question"] not in seen]
        print(f"[prepare] excluded {len(rows) - len(kept)} of {len(rows)} rows seen in {other}")
        return kept

    s = SOURCES["triviaqa"]
    trivia = keep([_trivia_row(ex) for ex in load_dataset(s["path"], s["name"], split=s["split"])], ("triviaqa_new", "triviaqa_probe"))
    picked = _sample(trivia, SIZES["triviaqa_new"] + SIZES["triviaqa_probe"], rng)
    write_jsonl(data_dir / FILES["triviaqa_new"], picked[: SIZES["triviaqa_new"]])
    write_jsonl(data_dir / FILES["triviaqa_probe"], picked[SIZES["triviaqa_new"]:])

    s = SOURCES["nq_eval"]
    nq = keep([{"question": ex["question"], "answers": list(ex["answer"])} for ex in load_dataset(s["path"], s["name"], split=s["split"])], ("nq_heldout",))
    write_jsonl(data_dir / FILES["nq_heldout"], _sample(nq, SIZES["nq_heldout"], rng))

    s = SOURCES["nq_fewshot"]
    nq_train = load_dataset(s["path"], s["name"], split=s["split"])
    idx = rng.sample(range(len(nq_train)), SIZES["fewshot"])
    write_jsonl(
        data_dir / FILES["fewshot"],
        [{"question": nq_train[i]["question"], "answers": list(nq_train[i]["answer"])} for i in idx],
    )

    s = SOURCES["gsm8k"]
    gsm = keep([{"question": ex["question"], "answer": ex["answer"]} for ex in load_dataset(s["path"], s["name"], split=s["split"])], ("gsm8k_heldout",))
    write_jsonl(data_dir / FILES["gsm8k_heldout"], _sample(gsm, SIZES["gsm8k_heldout"], rng))

    # background: the first N documents of the stream, in stream order (no
    # shuffle -- the stream prefix itself is the fixed sample)
    s = SOURCES["background"]
    need = SIZES["background_train"] + SIZES["background_val"]
    if args.reuse_background_from:
        reuse_background(Path(args.reuse_background_from), data_dir)
    else:
        docs = []
        for ex in load_dataset(s["path"], split=s["split"], streaming=True):
            text = (ex.get(s["text_field"]) or "").strip()
            if len(text) >= 200:
                docs.append({"text": text[:BACKGROUND_MAX_CHARS]})
            if len(docs) == need:
                break
        assert len(docs) == need, f"background stream ended early at {len(docs)} docs"
        write_jsonl(data_dir / FILES["background_train"], docs[: SIZES["background_train"]])
        write_jsonl(data_dir / FILES["background_val"], docs[SIZES["background_train"]:])

    meta = {"data_seed": args.data_seed, "sources": SOURCES, "sizes": SIZES}
    if args.reuse_background_from:
        meta["background_from"] = args.reuse_background_from
    if args.exclude_from:
        meta["excluded_from"] = args.exclude_from
    manifest = write_manifest(data_dir, meta)
    for key, info in manifest["files"].items():
        print(f"{key:18s} rows={info['rows']:6d} sha256={info['sha256'][:16]}")
    print(f"frozen protocol written to {data_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
