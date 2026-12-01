"""Stage 3 (spec/come_spec_v3.md §4.2): write the fixed TriviaQA fact stream
into the warmed-up model with one update method, and track learning
(TriviaQA-new F1) against forgetting (NQ F1, GSM8K NLL).

    python scripts/continual_update.py --method sparse_memory --dry-run
    python scripts/continual_update.py --method full_ft
    python scripts/continual_update.py --method lora
    python scripts/continual_update.py --method sparse_memory

One pass over the stream, no replay. The backbone is always loaded in
float32 here so full_ft / lora do not lose small updates to bf16 rounding;
the "before" numbers are re-measured in this script under the same dtype.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from backbone import load_backbone
from continual import (
    UPDATE_METHODS,
    background_document_frequency,
    batch_slot_counts,
    fact_loss,
    make_fact_batch,
    mask_slot_gradients,
    setup_method,
    tfidf_top_slots,
)
from data import TokenStream
from evaluate import eval_all, eval_qa
from parallel_mount import load_memory_state_dict, mount_memory
from runlog import ROOT, base_parser, build_config, load_data, write_result


def measure(model, tok, device, protocol, cfg) -> dict:
    m = eval_all(model, tok, device, protocol, cfg)
    m["triviaqa_new"] = eval_qa(
        model, tok, device, protocol["triviaqa_new"], protocol["fewshot"][: cfg.n_fewshot], cfg
    )
    return m


def line(tag: str, m: dict) -> str:
    return (
        f"{tag} new F1={m['triviaqa_new']['f1']:.2f} NQ F1={m['nq']['f1']:.2f} "
        f"probe F1={m['triviaqa']['f1']:.2f} GSM8K NLL={m['gsm8k']['nll']:.4f}"
    )


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--method", required=True, choices=UPDATE_METHODS)
    parser.add_argument("--init-checkpoint", default=None, help="stage 2 warm-up checkpoint")
    parser.add_argument("--tag", default=None, help="suffix for the result run_id, e.g. lr3e-5 in a sweep")
    args = parser.parse_args()
    cfg = build_config(args)
    if args.dry_run:
        cfg.fact_batch_size, cfg.update_steps_per_batch = 4, 2
        cfg.tfidf_background_batches, cfg.eval_every_facts, cfg.sparse_top_t = 2, 8, 20
    cfg.backbone_dtype = "float32"
    torch.manual_seed(cfg.seed)

    protocol = load_data(cfg, args.dry_run)
    model, tok, device = load_backbone(cfg, args.dry_run)
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()  # frozen query-norm statistics: routing of old inputs must not drift

    if args.dry_run:
        print("[stage3] dry-run: fresh zero branch, no warm-up checkpoint")
    else:
        ckpt_path = Path(args.init_checkpoint or ROOT / "checkpoints" / f"{cfg.run_id}_warmup.pt")
        assert ckpt_path.exists(), f"{ckpt_path} not found -- run scripts/mount_and_warmup.py first"
        load_memory_state_dict(mounted, torch.load(ckpt_path, map_location=device)["memory"])
        print(f"[stage3] loaded warm-up branch from {ckpt_path}")

    before = measure(model, tok, device, protocol, cfg)
    print(line(f"[stage3:{args.method}] before ", before))

    df, n_bg = None, 0
    if args.method == "sparse_memory":
        bg_batches = TokenStream(
            protocol["background_train"], tok, cfg.seq_len, cfg.micro_batch_size, cycle=False
        ).take(cfg.tfidf_background_batches)
        n_bg = len(bg_batches)
        df = background_document_frequency(model, mounted, bg_batches, device)
        print(f"[stage3:sparse_memory] background document frequency over {n_bg} batches")

    params, opt = setup_method(model, mounted, cfg, args.method)
    n_trainable = sum(p.numel() for p in params)
    print(f"[stage3:{args.method}] trainable params={n_trainable / 1e6:.2f}M")

    facts = protocol["triviaqa_new"]
    touched = {idx: torch.zeros(w.memory.total_experts, dtype=torch.bool) for idx, w in mounted.items()}
    curve, next_eval, t0 = [], cfg.eval_every_facts, time.time()

    def record(facts_seen: int, last_loss: float) -> dict:
        m = measure(model, tok, device, protocol, cfg)
        nq0 = before["nq"]["f1"]
        point = {
            "facts_seen": facts_seen,
            "last_loss": last_loss,
            "new_f1": m["triviaqa_new"]["f1"],
            "nq_f1": m["nq"]["f1"],
            "nq_drop_pct": 100.0 * (nq0 - m["nq"]["f1"]) / nq0 if nq0 > 0 else None,
            "probe_f1": m["triviaqa"]["f1"],
            "gsm8k_nll": m["gsm8k"]["nll"],
            "elapsed_s": round(time.time() - t0, 1),
            "metrics": m,
        }
        curve.append(point)
        print(line(f"[stage3:{args.method}] facts={facts_seen}", m))
        return point

    for start in range(0, len(facts), cfg.fact_batch_size):
        batch = make_fact_batch(tok, facts[start : start + cfg.fact_batch_size], device)
        slots = {}
        loss_val = float("nan")
        for step in range(cfg.update_steps_per_batch):
            opt.zero_grad(set_to_none=True)
            loss = fact_loss(model, batch)
            if args.method == "sparse_memory" and step == 0:
                # slots are chosen once per batch, from its first forward
                for idx, w in mounted.items():
                    counts = batch_slot_counts(w, batch["attention_mask"])
                    slots[idx] = tfidf_top_slots(counts, df[idx], n_bg, cfg.sparse_top_t)
                    touched[idx][slots[idx]] = True
            loss.backward()
            loss_val = loss.item()
            assert math.isfinite(loss_val), f"non-finite loss at fact {start}"
            if args.method == "sparse_memory":
                for idx, w in mounted.items():
                    mask_slot_gradients(w, slots[idx])
            else:
                torch.nn.utils.clip_grad_norm_(params, cfg.clip_grad)
            opt.step()

        seen = min(start + cfg.fact_batch_size, len(facts))
        if seen >= next_eval and seen < len(facts):
            record(seen, loss_val)
            next_eval += cfg.eval_every_facts

    final = record(len(facts), loss_val)
    slots_touched = {str(k): int(v.sum()) for k, v in touched.items()} if args.method == "sparse_memory" else None
    if slots_touched:
        print(f"[stage3:sparse_memory] distinct slots ever updated: {slots_touched}")

    path = write_result(
        {
            "stage": "stage3_continual",
            "run_id": f"{cfg.run_id}_{args.method}" + (f"_{args.tag}" if args.tag else ""),
            "method": args.method,
            "backbone": cfg.backbone_name,
            "dry_run": args.dry_run,
            "trainable_params": n_trainable,
            "before": before,
            "final": {k: v for k, v in final.items() if k != "metrics"},
            "curve": curve,
            "slots_touched": slots_touched,
            "data_manifest": protocol["_manifest"]["files"],
            "config": cfg.to_dict(),
        },
        args.dry_run,
    )
    print(f"[stage3] wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
