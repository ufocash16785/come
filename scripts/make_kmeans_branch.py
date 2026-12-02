"""Build the starting branch of the K-Means write experiment (handover 9.x):
keep the warm-up checkpoint's query projection and query BatchNorm, replace
the sub-keys by spherical K-Means centroids of the queries, and reset the
values (w_up = 0, w_down = default init). The branch output is then exactly
zero, so the model is bit-for-bit the pretrained model until a write.

    python scripts/make_kmeans_branch.py                 # -> checkpoints/<run_id>_kmeans.pt
    python scripts/make_kmeans_branch.py --dry-run
    python scripts/continual_update.py --method memory_adam --init-checkpoint checkpoints/<run_id>_kmeans.pt ...

Fitting text: background chunks (`background_train`) plus QA-format text, bare
and inside the few-shot prompt.
  --fit-qa facts    (default) the facts of the write stream, as they will be written. Uses
                    the stream's inputs before the stream starts; touches no evaluation set.
  --fit-qa heldout  the NQ and probe questions (what diagnose_branch.py fitted on). These
                    are the forgetting probes, so their inputs shape the addresses.
  --fit-prompts-only  leave out the answer tokens of the QA text: the addresses are then fitted on
                    what is known at read time (questions and the "\\nA:" tag), not on the answers
                    of the facts that will be written.
Chain step 0 of base bank 0 only (the current configuration has nothing else).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn as nn

from backbone import load_backbone
from bank_initializer import seed_base_keys_kmeans
from continual import ROLES, make_fact_batch, role_batch
from data import TokenStream
from parallel_mount import load_memory_state_dict, memory_state_dict, mount_memory, set_memory_enabled
from runlog import ROOT, base_parser, build_config, load_data


def as_fact(ex: dict) -> dict:
    return {"question": ex["question"], "answers": ex.get("answers") or [""]}


@torch.no_grad()
def collect_queries(
    model, mounted, tok, device, bg_batches: list, qa: list, fewshot: list, batch_size: int = 16,
    skip_answers: bool = False,
) -> dict:
    """{layer idx: [N, h, d_q]} normalised queries of every non-pad token (of every token
    except the answer tokens of the QA text with `skip_answers`)."""
    out = {idx: [] for idx in mounted}

    def grab(keep=None):
        for idx, w in mounted.items():
            q = w.memory._step_queries[0].float().cpu()
            out[idx].append(q.reshape(-1, *q.shape[2:]) if keep is None else q[keep])

    for batch in bg_batches:
        model(input_ids=batch.to(device))
        grab()
    for shots in (None, fewshot):
        for s in range(0, len(qa), batch_size):
            batch = make_fact_batch(tok, qa[s : s + batch_size], device, shots)
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            keep = batch["attention_mask"].bool().cpu()
            if skip_answers:
                keep = keep & (role_batch(tok, qa[s : s + batch_size], shots) != ROLES.index("answer"))
            grab(keep)
    return {idx: torch.cat(parts) for idx, parts in out.items()}


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--init-checkpoint", default=None, help="stage 2 warm-up checkpoint (query projection and BatchNorm are kept)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--bg-batches", type=int, default=16)
    parser.add_argument("--fit-qa", choices=("facts", "heldout"), default="facts")
    parser.add_argument("--fit-prompts-only", action="store_true", help="do not fit on the answer tokens of the QA text")
    args = parser.parse_args()
    cfg = build_config(args)
    cfg.backbone_dtype = "float32"
    torch.manual_seed(cfg.seed)

    protocol = load_data(cfg, args.dry_run)
    model, tok, device = load_backbone(cfg, args.dry_run)
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()
        assert w.memory.C == 1 and w.memory.n_base == 1, "K-Means seeding covers one chain step and one base bank"

    source = "dry-run (fresh branch)"
    if not args.dry_run:
        ckpt = Path(args.init_checkpoint or ROOT / "checkpoints" / f"{cfg.run_id}_warmup.pt")
        assert ckpt.exists(), f"{ckpt} not found"
        load_memory_state_dict(mounted, torch.load(ckpt, map_location=device)["memory"])
        source = ckpt.name
        print(f"[kmeans] query projection and BatchNorm from {ckpt}")

    qa = protocol["triviaqa_new"] if args.fit_qa == "facts" else protocol["nq_heldout"] + protocol["triviaqa_probe"]
    qa = [as_fact(x) for x in qa]
    bg = TokenStream(protocol["background_train"], tok, cfg.seq_len, cfg.micro_batch_size, cycle=False).take(args.bg_batches)
    queries = collect_queries(
        model, mounted, tok, device, bg, qa, protocol["fewshot"][: cfg.n_fewshot], skip_answers=args.fit_prompts_only
    )

    probe = make_fact_batch(tok, qa[:4], device)
    with torch.no_grad():
        set_memory_enabled(mounted, False)
        ref = model(input_ids=probe["input_ids"], attention_mask=probe["attention_mask"]).logits
        set_memory_enabled(mounted, True)
        for idx, w in mounted.items():
            mem = w.memory
            seed_base_keys_kmeans(mem, queries[idx], seed=cfg.seed)
            bank = mem.banks[0]
            nn.init.normal_(bank.w_down.weight, std=cfg.d_model ** -0.5)
            nn.init.zeros_(bank.w_up.weight)
            print(f"[kmeans] layer {idx}: sub-keys fitted on {queries[idx].shape[0]} tokens ({len(bg)} background batches + {len(qa)} {args.fit_qa} questions, bare and few-shot)")
        out = model(input_ids=probe["input_ids"], attention_mask=probe["attention_mask"]).logits
    diff = float((out - ref).abs().max())
    print(f"[kmeans] max |logit difference| vs the model without the branch: {diff}")
    assert diff == 0.0, "the K-Means branch must not change the model before a write"

    suffix = "kmeans_prompts" if args.fit_prompts_only else "kmeans"
    name = f"dry_run_{cfg.run_id}_{suffix}.pt" if args.dry_run else f"{cfg.run_id}_{suffix}.pt"
    path = Path(args.out) if args.out else ROOT / "checkpoints" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "memory": memory_state_dict(mounted), "config": cfg.to_dict(),
            "kmeans": {"query_source": source, "fit_qa": args.fit_qa, "prompts_only": args.fit_prompts_only, "bg_batches": len(bg), "tokens": {str(i): int(q.shape[0]) for i, q in queries.items()}},
        },
        path,
    )
    print(f"[kmeans] wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
