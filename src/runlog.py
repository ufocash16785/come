"""Shared CLI + result-logging plumbing for the stage scripts. Dry-runs
write to results/dry_run.jsonl and never touch results/runs.jsonl."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Dict, List

from config import Config, load_config
from data import load_protocol, make_dryrun_protocol

ROOT = Path(__file__).resolve().parents[1]


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(ROOT / "configs" / "qwen05b_4090.yaml"))
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--dry-run", action="store_true", help="tiny random backbone + synthetic data, CPU ok")
    return p


def build_config(args) -> Config:
    overrides = list(args.override)
    if args.dry_run:
        # shrink everything so the full code path runs in seconds on CPU
        dry = {
            "mount_layer_indices": "[1, 2]",
            "bank_grid_sides": "[16]",
            "query_dim": "32",
            "seq_len": "32",
            "micro_batch_size": "2",
            "grad_accum_steps": "2",
            "warmup_steps": "6",
            "log_interval": "3",
            "val_batches": "2",
            "eval_batch_size": "4",
            "max_new_tokens": "4",
        }
        given = {o.partition("=")[0] for o in overrides}
        overrides = [f"{k}={v}" for k, v in dry.items() if k not in given] + overrides
    return load_config(args.config, overrides)


def load_data(cfg: Config, dry_run: bool) -> Dict[str, List[dict]]:
    if dry_run:
        tmp = Path(tempfile.mkdtemp(prefix="come_dryrun_"))
        make_dryrun_protocol(tmp, seed=cfg.seed)
        return load_protocol(str(tmp))
    data_dir = Path(cfg.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    return load_protocol(str(data_dir))


def write_result(record: dict, dry_run: bool) -> Path:
    path = ROOT / "results" / ("dry_run.jsonl" if dry_run else "runs.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path
