"""Fixed data protocol (spec/come_spec_v3.md §2). Every stage reads only
the frozen jsonl files written once by `scripts/prepare_data.py`; nothing
here talks to the network.

Record schemas:
  QA sets      {"question": str, "answers": [str, ...]}
  gsm8k        {"question": str, "answer": str}
  background   {"text": str}
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Dict, Iterator, List

import torch

from backbone import TokenizerAdapter

FILES = {
    "triviaqa_new": "triviaqa_new.jsonl",
    "triviaqa_probe": "triviaqa_probe.jsonl",
    "nq_heldout": "nq_heldout.jsonl",
    "gsm8k_heldout": "gsm8k_heldout.jsonl",
    "fewshot": "fewshot.jsonl",
    "background_train": "background_train.jsonl",
    "background_val": "background_val.jsonl",
}
MANIFEST = "manifest.json"


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(data_dir: Path, meta: dict) -> dict:
    manifest = {"meta": meta, "files": {}}
    for key, name in FILES.items():
        p = data_dir / name
        manifest["files"][key] = {"name": name, "sha256": sha256_file(p), "rows": len(read_jsonl(p))}
    with open(data_dir / MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def load_protocol(data_dir: str, verify: bool = True) -> Dict[str, List[dict]]:
    """Load every frozen file; with `verify`, refuse to run if any file's
    sha256 differs from the manifest (the dataset must not drift)."""
    root = Path(data_dir)
    manifest_path = root / MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} not found -- run `python scripts/prepare_data.py` once first"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: Dict[str, List[dict]] = {}
    for key, name in FILES.items():
        p = root / name
        if verify:
            got = sha256_file(p)
            want = manifest["files"][key]["sha256"]
            assert got == want, f"{name} changed since it was frozen (sha256 {got[:12]} != {want[:12]})"
        out[key] = read_jsonl(p)
    out["_manifest"] = manifest  # type: ignore[assignment]
    return out


def make_dryrun_protocol(data_dir: Path, seed: int = 0) -> None:
    """Tiny synthetic stand-in with the exact same files/schemas, for
    `--dry-run` only. It carries no signal and is never used for results."""
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "omega", "river", "stone", "cloud", "ember", "tide"]

    def sentence(n: int) -> str:
        return " ".join(rng.choice(words) for _ in range(n))

    def qa(n: int) -> List[dict]:
        return [
            {"question": f"what is {sentence(3)}?", "answers": [rng.choice(words), rng.choice(words)]}
            for _ in range(n)
        ]

    write_jsonl(data_dir / FILES["triviaqa_new"], qa(12))
    write_jsonl(data_dir / FILES["triviaqa_probe"], qa(8))
    write_jsonl(data_dir / FILES["nq_heldout"], qa(8))
    write_jsonl(data_dir / FILES["fewshot"], qa(2))
    write_jsonl(
        data_dir / FILES["gsm8k_heldout"],
        [{"question": f"add {i} and {i + 1}", "answer": f"{i} + {i + 1} = {2 * i + 1}\n#### {2 * i + 1}"} for i in range(6)],
    )
    write_jsonl(data_dir / FILES["background_train"], [{"text": sentence(60)} for _ in range(40)])
    write_jsonl(data_dir / FILES["background_val"], [{"text": sentence(60)} for _ in range(10)])
    write_manifest(data_dir, {"dry_run": True, "seed": seed})


def build_qa_prompt(fewshot: List[dict], question: str) -> str:
    parts = ["Answer these questions:\n"]
    for shot in fewshot:
        parts.append(f"Q: {shot['question'].strip()}\nA: {shot['answers'][0].strip()}\n")
    parts.append(f"Q: {question.strip()}\nA:")
    return "\n".join(parts)


def build_gsm8k_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nAnswer:"


class TokenStream:
    """Deterministic LM batches over background documents: documents are
    tokenised in file order, joined with EOS, and cut into [B, seq_len]
    chunks. `cycle=True` restarts from the first document when exhausted."""

    def __init__(self, docs: List[dict], tok: TokenizerAdapter, seq_len: int, batch_size: int, cycle: bool):
        assert len(docs) > 0
        self.docs, self.tok = docs, tok
        self.seq_len, self.batch_size, self.cycle = seq_len, batch_size, cycle

    def _tokens(self) -> Iterator[int]:
        while True:
            for doc in self.docs:
                yield from self.tok.encode(doc["text"])
                yield self.tok.eos_token_id
            if not self.cycle:
                return

    def __iter__(self) -> Iterator[torch.Tensor]:
        need = self.seq_len * self.batch_size
        buf: List[int] = []
        for t in self._tokens():
            buf.append(t)
            if len(buf) == need:
                yield torch.tensor(buf, dtype=torch.long).view(self.batch_size, self.seq_len)
                buf = []

    def take(self, n: int) -> List[torch.Tensor]:
        out = []
        for batch in self:
            out.append(batch)
            if len(out) == n:
                break
        return out
