"""Overfit probe: can an update method memorise ONE small set of facts when
given many steps on it -- and does that show up in the evaluation prompt?

The stage 3 stream gives every fact only a few steps and then moves on, so
"no gain" there mixes three things: the method cannot store the fact, it
stores it but later writes destroy it, or it stores it in a form the
few-shot evaluation prompt does not read. This probe removes the stream:
N facts, K steps on the same batch, then evaluate those N facts.

  loss(bare) falls, F1 rises        -> the method can store and the eval reads it
  loss(bare) falls, F1 flat         -> stored, but not read in the eval context
  loss(bare) does not fall          -> the method cannot fit even one batch

loss(ctrl) is the eval-context loss of N facts that are NOT trained. It
separates learning these facts from learning the answer format (ctrl falls
too) and shows collateral damage (ctrl rises) when the step size is pushed.

It takes about a minute per method, writes nothing to runs.jsonl and never
saves a checkpoint. sparse_memory is not supported (use the stream script).

    python scripts/overfit_probe.py --method memory_adam --dry-run
    python scripts/overfit_probe.py --method memory_adam --override memory_adam_scope=values
    python scripts/overfit_probe.py --method lora --steps 100
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from backbone import load_backbone
from continual import fact_loss, make_fact_batch, setup_method
from data import build_qa_prompt
from evaluate import eval_qa
from parallel_mount import load_memory_state_dict, mount_memory
from runlog import ROOT, base_parser, build_config, load_data, write_result

METHODS = ("full_ft", "lora", "memory_adam", "backbone_ft")


def eval_context_batch(tok, facts, fewshot, device):
    """The same answers, but conditioned on the few-shot evaluation prompt."""
    seqs = []
    for f in facts:
        prompt = tok.encode(build_qa_prompt(fewshot, f["question"]))
        answer = tok.encode(f" {f['answers'][0].strip()}\n")
        seqs.append((prompt + answer, len(prompt)))
    width = max(len(s) for s, _ in seqs)
    ids = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    labels = torch.full((len(seqs), width), -100, dtype=torch.long)
    for i, (s, n) in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
        labels[i, n : len(s)] = torch.tensor(s[n:])
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device), "labels": labels.to(device)}


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--n-facts", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()
    cfg = build_config(args)
    if args.dry_run:
        args.n_facts, args.steps, args.log_every = 4, 6, 3
    cfg.backbone_dtype = "float32"
    torch.manual_seed(cfg.seed)

    protocol = load_data(cfg, args.dry_run)
    model, tok, device = load_backbone(cfg, args.dry_run)
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()
    if not args.dry_run:
        ckpt = Path(args.init_checkpoint or ROOT / "checkpoints" / f"{cfg.run_id}_warmup.pt")
        assert ckpt.exists(), f"{ckpt} not found -- run scripts/mount_and_warmup.py first"
        load_memory_state_dict(mounted, torch.load(ckpt, map_location=device)["memory"])

    fewshot = protocol["fewshot"][: cfg.n_fewshot]
    facts = protocol["triviaqa_new"][: args.n_facts]
    bare = make_fact_batch(tok, facts, device)
    in_eval_ctx = eval_context_batch(tok, facts, fewshot, device)
    control = protocol["triviaqa_new"][args.n_facts : 2 * args.n_facts]
    ctrl_ctx = eval_context_batch(tok, control, fewshot, device)

    def f1_now() -> dict:
        return eval_qa(model, tok, device, facts, fewshot, cfg, limit=len(facts))

    before = f1_now()
    with torch.no_grad():
        ctx0 = fact_loss(model, in_eval_ctx).item()
        bare0 = fact_loss(model, bare).item()
        ctrl0 = fact_loss(model, ctrl_ctx).item()
    params, opt = setup_method(model, mounted, cfg, args.method)
    scope = f" scope={cfg.memory_adam_scope}" if args.method == "memory_adam" else ""
    print(
        f"[overfit:{args.method}{scope}] {len(facts)} facts, {args.steps} steps, "
        f"trainable={sum(p.numel() for p in params) / 1e6:.2f}M"
    )
    print(
        f"[overfit] step   0  loss(bare)={bare0:.3f}  loss(eval ctx)={ctx0:.3f}  loss(ctrl)={ctrl0:.3f}  "
        f"F1={before['f1']:.1f}  tok={before['gen_tokens_mean']:.1f}"
    )

    curve = []
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = fact_loss(model, bare)
        loss.backward()
        if args.method != "sparse_memory":
            torch.nn.utils.clip_grad_norm_(params, cfg.clip_grad)
        opt.step()
        if step % args.log_every == 0 or step == args.steps:
            with torch.no_grad():
                ctx = fact_loss(model, in_eval_ctx).item()
                ctrl = fact_loss(model, ctrl_ctx).item()
            cur = f1_now()
            curve.append({"step": step, "loss_bare": loss.item(), "loss_eval_ctx": ctx, "loss_ctrl": ctrl,
                          "f1": cur["f1"], "gen_tokens_mean": cur["gen_tokens_mean"]})
            print(
                f"[overfit] step {step:3d}  loss(bare)={loss.item():.3f}  loss(eval ctx)={ctx:.3f}  "
                f"loss(ctrl)={ctrl:.3f}  "
                f"F1={cur['f1']:.1f}  tok={cur['gen_tokens_mean']:.1f}"
            )

    after = f1_now()
    print(f"[overfit] F1 on the {len(facts)} trained facts: {before['f1']:.1f} -> {after['f1']:.1f}")
    for b, a, f in zip(before["samples"], after["samples"], facts):
        print(f"[overfit]   gold={f['answers'][0]!a}  before={b['raw']!a}  after={a['raw']!a}  ids={a['ids']}")

    write_result(
        {
            "stage": "overfit_probe",
            "run_id": f"{cfg.run_id}_overfit_{args.method}",
            "method": args.method,
            "dry_run": args.dry_run,
            "n_facts": len(facts),
            "steps": args.steps,
            "before_f1": before["f1"],
            "after_f1": after["f1"],
            "loss_eval_ctx_before": ctx0,
            "loss_bare_before": bare0,
            "loss_ctrl_before": ctrl0,
            "curve": curve,
            "samples_before": before["samples"],
            "samples_after": after["samples"],
            "config": cfg.to_dict(),
        },
        args.dry_run,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
