"""Stage 2 (spec/come_spec_v3.md §4).

2a  Parallel-mount the zero-initialised memory branch and prove the model is
    unchanged: logits max-abs-diff == 0 and identical NQ / TriviaQA / GSM8K.
2b  Warm up the base Bank on the fixed background corpus with the backbone
    frozen, then re-measure. Gates: background val loss <= baseline, slot
    usage >= gate_min_usage_pct, NQ F1 drop <= gate_max_nq_f1_drop.

Saves only the branch weights plus per-slot background access counts (the
input stage 3's TF-IDF slot selection needs).

    python scripts/mount_and_warmup.py --dry-run
    python scripts/mount_and_warmup.py --config configs/qwen05b_4090.yaml
"""
from __future__ import annotations

import math
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from backbone import load_backbone
from data import TokenStream
from evaluate import (
    RoutingCounter,
    collapse_gate,
    eval_all,
    eval_background,
    lm_loss,
    routing_concentration,
)
from parallel_mount import (
    load_memory_state_dict,
    memory_parameters,
    memory_state_dict,
    mount_memory,
    set_memory_enabled,
)
from runlog import ROOT, base_parser, build_config, load_data, write_result


def lr_at(step: int, cfg) -> float:
    warm = max(1, int(cfg.warmup_steps * cfg.lr_warmup_ratio))
    if step < warm:
        return cfg.warmup_lr * (step + 1) / warm
    progress = (step - warm) / max(1, cfg.warmup_steps - warm)
    return cfg.warmup_lr * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def capability_summary(m: dict) -> str:
    return f"NQ F1={m['nq']['f1']:.2f} TriviaQA F1={m['triviaqa']['f1']:.2f} GSM8K NLL={m['gsm8k']['nll']:.4f}"


def main() -> int:
    args = base_parser(__doc__).parse_args()
    cfg = build_config(args)
    torch.manual_seed(cfg.seed)

    protocol = load_data(cfg, args.dry_run)
    model, tok, device = load_backbone(cfg, args.dry_run)
    val_batches = TokenStream(
        protocol["background_val"], tok, cfg.seq_len, cfg.micro_batch_size, cycle=False
    ).take(cfg.val_batches)
    assert val_batches, "background_val is too small for even one batch at this seq_len"

    # ---------- reference: the untouched backbone ----------
    base_metrics = eval_all(model, tok, device, protocol, cfg)
    base_bg = eval_background(model, device, val_batches)
    probe = val_batches[0].to(device)
    with torch.no_grad():
        ref_logits = model(input_ids=probe).logits
    print(f"[stage2] baseline   {capability_summary(base_metrics)} bg_loss={base_bg['loss']:.4f}")

    # ---------- 2a: mount + identity ----------
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()
    n_mem = sum(p.numel() for w in mounted.values() for p in w.memory.parameters())
    print(
        f"[stage2a] mounted layers={sorted(mounted)} slots/layer={cfg.init_total_experts} "
        f"C={cfg.chain_depth} h={cfg.n_retrieval_heads} k={cfg.top_k_per_step} "
        f"branch params={n_mem / 1e6:.1f}M"
    )
    with torch.no_grad():
        mount_diff = (model(input_ids=probe).logits - ref_logits).abs().max().item()
    mount_metrics = eval_all(model, tok, device, protocol, cfg)
    identity_ok = mount_diff == 0.0 and all(
        mount_metrics[k] == base_metrics[k] for k in ("nq", "triviaqa", "gsm8k")
    )
    print(f"[stage2a] logits max|diff|={mount_diff:.3e}  metrics unchanged={identity_ok}")
    assert identity_ok, "parallel mount changed the model -- w_up zero-init identity is broken"

    # ---------- 2b: warm-up, backbone frozen ----------
    params = memory_parameters(mounted)
    assert not any(p.requires_grad for n, p in model.named_parameters() if ".memory." not in n)
    opt = torch.optim.AdamW(params, lr=cfg.warmup_lr, weight_decay=cfg.weight_decay)
    train_iter = iter(
        TokenStream(protocol["background_train"], tok, cfg.seq_len, cfg.micro_batch_size, cycle=True)
    )
    curve = []
    t0 = time.time()
    for step in range(cfg.warmup_steps):
        for w in mounted.values():
            w.memory.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(cfg.grad_accum_steps):
            loss = lm_loss(model, next(train_iter).to(device))
            (loss / cfg.grad_accum_steps).backward()  # only the backward is scaled
            step_loss += loss.item() / cfg.grad_accum_steps
        assert math.isfinite(step_loss), f"non-finite loss at step {step}"
        torch.nn.utils.clip_grad_norm_(params, cfg.clip_grad)
        opt.step()

        if (step + 1) % cfg.log_interval == 0 or step + 1 == cfg.warmup_steps:
            for w in mounted.values():
                w.memory.eval()
            bg = eval_background(model, device, val_batches, mounted)
            point = {
                "step": step + 1,
                "train_loss": step_loss,
                "val_loss": bg["loss"],
                "usage_pct_min": bg["usage_pct_min"],
                "usage_pct": bg["usage_pct"],
                "elapsed_s": round(time.time() - t0, 1),
            }
            curve.append(point)
            print(
                f"[stage2b] step {step + 1}/{cfg.warmup_steps} train_loss={step_loss:.4f} "
                f"val_loss={bg['loss']:.4f} usage_min={bg['usage_pct_min']:.1f}%"
            )

    # ---------- after warm-up ----------
    for w in mounted.values():
        w.memory.eval()
    warm_metrics = eval_all(model, tok, device, protocol, cfg)
    warm_bg = eval_background(model, device, val_batches, mounted)
    print(f"[stage2b] warmed-up  {capability_summary(warm_metrics)} bg_loss={warm_bg['loss']:.4f}")

    # background access counts over the *training* background stream, for stage 3
    counter = RoutingCounter(mounted)
    count_batches = TokenStream(
        protocol["background_train"], tok, cfg.seq_len, cfg.micro_batch_size, cycle=False
    ).take(max(cfg.val_batches * 4, 1))
    with torch.no_grad():
        for batch in count_batches:
            model(input_ids=batch.to(device))
            counter.update()

    concentration = {str(k): routing_concentration(v) for k, v in counter.counts.items()}
    for idx, c in concentration.items():
        print(
            f"[stage2b] layer {idx} routing: usage={c['usage_pct']:.1f}% "
            f"effective_slots={c['effective_slots_pct']:.1f}% top1%_share={c['top1pct_share']:.1f}%"
        )

    nq_drop = base_metrics["nq"]["f1"] - warm_metrics["nq"]["f1"]
    gates = {
        "bg_loss_not_worse": warm_bg["loss"] <= base_bg["loss"],
        "no_routing_collapse": collapse_gate(concentration, cfg),
        "nq_drop_ok": nq_drop <= cfg.gate_max_nq_f1_drop,
    }
    for name, ok in gates.items():
        print(f"[stage2b] gate {name}: {'PASS' if ok else 'FAIL'}")

    # ---------- checkpoint: branch only ----------
    ckpt_dir = Path(tempfile.mkdtemp(prefix="come_ckpt_")) if args.dry_run else ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{cfg.run_id}_warmup.pt"
    torch.save(
        {
            "memory": memory_state_dict(mounted),
            "background_counts": {str(k): v for k, v in counter.counts.items()},
            "background_tokens_counted": len(count_batches) * cfg.micro_batch_size * cfg.seq_len,
            "config": cfg.to_dict(),
        },
        ckpt_path,
    )
    # round-trip: reloading the branch must reproduce the warmed-up model exactly
    with torch.no_grad():
        before = model(input_ids=probe).logits
        load_memory_state_dict(mounted, torch.load(ckpt_path, map_location=device)["memory"])
        after = model(input_ids=probe).logits
        reload_diff = (before - after).abs().max().item()
        set_memory_enabled(mounted, False)
        off_diff = (model(input_ids=probe).logits - ref_logits).abs().max().item()
        set_memory_enabled(mounted, True)
    assert reload_diff == 0.0, f"checkpoint round-trip changed logits by {reload_diff}"
    assert off_diff == 0.0, f"disabling the branch did not restore the backbone ({off_diff})"
    print(f"[stage2b] checkpoint {ckpt_path} (round-trip ok, branch-off == backbone)")

    path = write_result(
        {
            "stage": "stage2_mount_warmup",
            "run_id": cfg.run_id,
            "backbone": cfg.backbone_name,
            "dry_run": args.dry_run,
            "baseline": {"metrics": base_metrics, "background_val_loss": base_bg["loss"]},
            "mount": {"logits_max_abs_diff": mount_diff, "identity_ok": identity_ok},
            "warmup": {
                "metrics": warm_metrics,
                "background_val_loss": warm_bg["loss"],
                "usage_pct": warm_bg["usage_pct"],
                "routing_concentration": concentration,
                "nq_f1_drop": nq_drop,
                "curve": curve,
            },
            "gates": gates,
            "branch_params": n_mem,
            "checkpoint": str(ckpt_path),
            "data_manifest": protocol["_manifest"]["files"],
            "config": cfg.to_dict(),
        },
        args.dry_run,
    )
    print(f"[stage2] wrote {path}")
    # a dry-run only checks the code path; gates are meaningless on random data
    return 0 if (all(gates.values()) or args.dry_run) else 2


if __name__ == "__main__":
    sys.exit(main())
