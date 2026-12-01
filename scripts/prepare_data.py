"""Freeze the fixed data protocol (spec/come_spec_v3.md §2) into data/*.jsonl
plus data/manifest.json (sha256 per file). Run ONCE; every later stage only
reads these files and refuses to run if a hash changes.

    python scripts/prepare_data.py                 # downloads from the HF Hub
    python scripts/prepare_data.py --dry-run       # synthetic stand-in, no network

The Hub dataset ids/configs below are the only network-facing part of the
repo and have NOT been exercised by the dry-run -- check the first real run.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import FILES, make_dryrun_protocol, write_jsonl, write_manifest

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
    p.add_argument("--force", action="store_true", help="overwrite an already-frozen protocol")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    if (data_dir / "manifest.json").exists() and not args.force:
        print(f"{data_dir / 'manifest.json'} already exists -- the protocol is frozen. Use --force to rebuild.")
        return 1

    if args.dry_run:
        make_dryrun_protocol(data_dir, seed=args.data_seed)
        print(f"wrote synthetic dry-run protocol to {data_dir}")
        return 0

    from datasets import load_dataset

    rng = random.Random(args.data_seed)

    s = SOURCES["triviaqa"]
    trivia = [_trivia_row(ex) for ex in load_dataset(s["path"], s["name"], split=s["split"])]
    picked = _sample(trivia, SIZES["triviaqa_new"] + SIZES["triviaqa_probe"], rng)
    write_jsonl(data_dir / FILES["triviaqa_new"], picked[: SIZES["triviaqa_new"]])
    write_jsonl(data_dir / FILES["triviaqa_probe"], picked[SIZES["triviaqa_new"]:])

    s = SOURCES["nq_eval"]
    nq = [{"question": ex["question"], "answers": list(ex["answer"])} for ex in load_dataset(s["path"], s["name"], split=s["split"])]
    write_jsonl(data_dir / FILES["nq_heldout"], _sample(nq, SIZES["nq_heldout"], rng))

    s = SOURCES["nq_fewshot"]
    nq_train = load_dataset(s["path"], s["name"], split=s["split"])
    idx = rng.sample(range(len(nq_train)), SIZES["fewshot"])
    write_jsonl(
        data_dir / FILES["fewshot"],
        [{"question": nq_train[i]["question"], "answers": list(nq_train[i]["answer"])} for i in idx],
    )

    s = SOURCES["gsm8k"]
    gsm = [{"question": ex["question"], "answer": ex["answer"]} for ex in load_dataset(s["path"], s["name"], split=s["split"])]
    write_jsonl(data_dir / FILES["gsm8k_heldout"], _sample(gsm, SIZES["gsm8k_heldout"], rng))

    # background: the first N documents of the stream, in stream order (no
    # shuffle -- the stream prefix itself is the fixed sample)
    s = SOURCES["background"]
    need = SIZES["background_train"] + SIZES["background_val"]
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

    manifest = write_manifest(data_dir, {"data_seed": args.data_seed, "sources": SOURCES, "sizes": SIZES})
    for key, info in manifest["files"].items():
        print(f"{key:18s} rows={info['rows']:6d} sha256={info['sha256'][:16]}")
    print(f"frozen protocol written to {data_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
