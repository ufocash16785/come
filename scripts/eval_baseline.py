"""Stage 1 (spec/come_spec_v3.md §4): capability baseline of the *unmodified*
pretrained backbone on the fixed protocol -- NQ F1, TriviaQA F1, GSM8K NLL,
background LM loss. Gate: NQ F1 >= gate_min_nq_f1, otherwise there is no
old knowledge to forget and a larger backbone is needed.

    python scripts/eval_baseline.py --dry-run
    python scripts/eval_baseline.py --config configs/qwen05b_4090.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from backbone import load_backbone
from data import TokenStream
from evaluate import eval_all, eval_background
from runlog import base_parser, build_config, load_data, write_result


def main() -> int:
    args = base_parser(__doc__).parse_args()
    cfg = build_config(args)
    torch.manual_seed(cfg.seed)

    protocol = load_data(cfg, args.dry_run)
    model, tok, device = load_backbone(cfg, args.dry_run)
    print(f"[stage1] backbone={'tiny-random (dry-run)' if args.dry_run else cfg.backbone_name} device={device}")

    metrics = eval_all(model, tok, device, protocol, cfg)
    val_batches = TokenStream(
        protocol["background_val"], tok, cfg.seq_len, cfg.micro_batch_size, cycle=False
    ).take(cfg.val_batches)
    assert val_batches, "background_val is too small for even one batch at this seq_len"
    bg = eval_background(model, device, val_batches)

    nq_f1 = metrics["nq"]["f1"]
    gate_ok = nq_f1 >= cfg.gate_min_nq_f1
    print(f"[stage1] NQ F1={nq_f1:.2f} EM={metrics['nq']['em']:.2f} (n={metrics['nq']['n']})")
    print(f"[stage1] TriviaQA F1={metrics['triviaqa']['f1']:.2f} (n={metrics['triviaqa']['n']})")
    print(f"[stage1] GSM8K NLL={metrics['gsm8k']['nll']:.4f} (n={metrics['gsm8k']['n']})")
    print(f"[stage1] background val loss={bg['loss']:.4f}")
    print(f"[stage1] gate NQ F1 >= {cfg.gate_min_nq_f1}: {'PASS' if gate_ok else 'FAIL -> try a larger backbone'}")

    path = write_result(
        {
            "stage": "stage1_baseline",
            "run_id": cfg.run_id,
            "backbone": cfg.backbone_name,
            "dry_run": args.dry_run,
            "metrics": metrics,
            "background_val_loss": bg["loss"],
            "gate_nq_f1_ok": gate_ok,
            "data_manifest": protocol["_manifest"]["files"],
            "config": cfg.to_dict(),
        },
        args.dry_run,
    )
    print(f"[stage1] wrote {path}")
    # a dry-run only checks the code path; its random model is expected to fail the gate
    return 0 if (gate_ok or args.dry_run) else 2


if __name__ == "__main__":
    sys.exit(main())
