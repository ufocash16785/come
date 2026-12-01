"""Routing-concentration report from an existing stage 2 checkpoint -- no
model load, no retraining. Reads the per-slot background access counts the
warm-up saved and applies the stage 2b collapse gate (spec §4).

    python scripts/routing_report.py checkpoints/qwen05b_base_warmup.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from config import Config
from evaluate import collapse_gate, routing_concentration


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    known = Config.__dataclass_fields__
    cfg = Config(**{k: v for k, v in ckpt["config"].items() if k in known})

    print(f"tokens counted: {ckpt.get('background_tokens_counted', 'unknown')}")
    conc = {}
    for idx, counts in ckpt["background_counts"].items():
        c = routing_concentration(counts)
        conc[idx] = c
        srt = counts.double().sort(descending=True).values
        cum = srt.cumsum(0) / srt.sum().clamp(min=1)
        half = int((cum < 0.5).sum()) + 1
        print(
            f"layer {idx}: slots={counts.numel()} usage={c['usage_pct']:.1f}% "
            f"effective_slots={c['effective_slots_pct']:.1f}% "
            f"top1%_share={c['top1pct_share']:.1f}% "
            f"slots_covering_50%_of_accesses={half}"
        )
    ok = collapse_gate(conc, cfg)
    print(
        f"gate no_routing_collapse (effective_slots >= {cfg.gate_min_effective_slots_pct}% "
        f"and top1%_share <= {cfg.gate_max_top1pct_share}%): {'PASS' if ok else 'FAIL'}"
    )
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
