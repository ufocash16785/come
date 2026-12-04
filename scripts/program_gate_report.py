#!/usr/bin/env python3
"""Which tau does the data actually support? (v4 ReCo-PEER, spec §2.3)

A program's address key c_m is the normalised mean of the write positions'
queries, and a position only reads the program when cos(q, c_m) >= tau. The
spec's suggested range (0.65 / 0.75 / 0.85) was written before anyone measured
how similar those queries actually are: on the real model the write batch's own
centroid sits at cos ~0.5 from the positions it was built from, so tau=0.75 means
the program never fires -- not even on the facts it was written for.

This prints, for one measured address key:
  * the per-position similarity on the write positions (does it fire at all?),
  * the same distribution on NQ and on the untrained TriviaQA probe (what a
    lower tau would cost in false triggers),
  * the hit rate of every group at a grid of tau.

It writes nothing to results/runs.jsonl and trains nothing.

    ./run.sh scripts/program_gate_report.py --config configs/qwen05b_4090_v4.yaml
    ./run.sh scripts/program_gate_report.py --limit 100 --tau-grid 0.3,0.4,0.5,0.65,0.75
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F

from backbone import load_backbone
from continual import make_fact_batch, role_batch, write_position_mask
from data import build_qa_prompt
from parallel_mount import load_memory_state_dict, mount_memory
from runlog import ROOT, base_parser, build_config, load_data


def prompt_batch(tok, questions, fewshot, device):
    seqs = [tok.encode(build_qa_prompt(fewshot, q)) for q in questions]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


def address_queries(model, mounted, batch, keep=None):
    """Per-position address queries (the step-0 query mean over heads) of one forward."""
    for w in mounted.values():
        w.capture_x = True
    try:
        with torch.no_grad():
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    finally:
        for w in mounted.values():
            w.capture_x = False
    out = {}
    for idx, w in mounted.items():
        q = w.memory._step_queries[0]  # [B, T, h, d_q]
        qf = q.mean(dim=2)  # [B, T, d_q]
        mask = batch["attention_mask"].bool() if keep is None else (batch["attention_mask"].bool() & keep.to(q.device))
        out[idx] = F.normalize(qf[mask], dim=-1)  # [n, d_q]
    return out


def pct(x: torch.Tensor) -> str:
    qs = [0, 5, 10, 25, 50, 75, 90, 100]
    qv = torch.tensor([v / 100 for v in qs], device=x.device, dtype=torch.float32)
    vals = torch.quantile(x.float(), qv).tolist()
    return "  ".join(f"p{q}={v:.3f}" for q, v in zip(qs, vals))


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--n-facts", type=int, default=8, help="write facts whose centroid becomes c_m")
    parser.add_argument("--limit", type=int, default=200, help="questions per background set")
    parser.add_argument("--tau-grid", default="0.3,0.4,0.5,0.65,0.75,0.85")
    args = parser.parse_args()
    cfg = build_config(args)
    if args.dry_run:
        args.n_facts, args.limit = 4, 8
    cfg.backbone_dtype = "float32"
    torch.manual_seed(cfg.seed)

    protocol = load_data(cfg, args.dry_run)
    model, tok, device = load_backbone(cfg, args.dry_run)
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()
    if not args.dry_run:
        ckpt = Path(ROOT / "checkpoints" / f"{cfg.run_id}_warmup.pt")
        assert ckpt.exists(), f"{ckpt} not found"
        load_memory_state_dict(mounted, torch.load(ckpt, map_location=device)["memory"])
        print(f"[gate] loaded the branch from {ckpt}")

    fewshot = protocol["fewshot"][: cfg.n_fewshot]
    facts = protocol["triviaqa_new"][: args.n_facts]
    write_shots = fewshot if cfg.write_fewshot else None
    write_batch = make_fact_batch(tok, facts, device, write_shots)
    keep = None
    if cfg.program_address_positions == "qa":
        keep = write_position_mask(role_batch(tok, facts, write_shots)).squeeze(-1)
    groups = {
        "write": (write_batch, keep),
        "probe(triviaqa)": (prompt_batch(tok, [f["question"] for f in
                                               protocol["triviaqa_probe"][: args.limit]], fewshot, device), None),
        "NQ": (prompt_batch(tok, [f["question"] for f in protocol["nq_heldout"][: args.limit]], fewshot, device), None),
    }
    taus = [float(x) for x in args.tau_grid.split(",")]
    write_q = address_queries(model, mounted, write_batch, keep)
    for idx in write_q:
        c = F.normalize(write_q[idx].mean(0), dim=-1)  # c_m, exactly as register_programs builds it
        print(f"\n[gate] layer {idx}: address key from {write_q[idx].shape[0]} write positions "
              f"(granularity={cfg.program_granularity}, positions={cfg.program_address_positions})")
        sims = {}
        for name, (batch, kp) in groups.items():
            qs = write_q[idx] if name == "write" else address_queries(model, mounted, batch, kp)[idx]
            sims[name] = qs @ c
        for name, s in sims.items():
            print(f"[gate]   {name:<28} n={s.numel():>6}  {pct(s)}")
        header = "  ".join(f"tau={t:.2f}" for t in taus)
        print(f"[gate]   hit rate            {header}")
        for name, s in sims.items():
            hits = "  ".join(f"{(s >= t).float().mean() * 100:6.1f}%" for t in taus)
            print(f"[gate]   {name:<28}{hits}")
        write_s = sims["write"]
        print(
            "[gate]   largest tau that keeps >= 90% / 75% of the write positions firing: "
            f"{torch.quantile(write_s.float(), torch.tensor([0.10], device=write_s.device)).item():.3f} / "
            f"{torch.quantile(write_s.float(), torch.tensor([0.25], device=write_s.device)).item():.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
