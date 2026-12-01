"""Why does sparse_memory not learn? A ~2 minute diagnostic that separates
two different causes before any more full runs are spent on a blind sweep.

A. Step size. For each learning rate, take a few fact batches from the
   warmed-up checkpoint, run the usual update steps, and report the answer
   loss before/after -- both in the bare training context (`Q: ..\\nA:`) and
   in the evaluation context (5-shot prefix + the same question).
   bare loss does not drop           -> the step is too small at this lr
   bare drops, eval-context does not -> the write does not reach what the
                                        evaluation prompt reads (cause B)

B. Write/read mismatch. Keys are frozen, so a fact is only recalled if the
   evaluation prompt retrieves the slots that were updated. The few-shot
   prefix changes the hidden states at the question tokens, hence the slots.
   Reported per layer:
     jaccard        per-token slot overlap, bare vs eval context
     hit_bare       share of bare-context accesses landing on updated slots
     hit_eval       share of eval-context accesses landing on updated slots

Nothing is written to checkpoints or results/runs.jsonl.

    python scripts/diagnose_sparse.py --dry-run
    python scripts/diagnose_sparse.py --lrs 2,10,30,100,300,1000
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F

from backbone import load_backbone
from continual import (
    background_document_frequency,
    batch_slot_counts,
    encode_fact,
    mask_slot_gradients,
    setup_method,
    tfidf_top_slots,
)
from data import TokenStream, build_qa_prompt
from parallel_mount import load_memory_state_dict, memory_state_dict, mount_memory
from runlog import ROOT, base_parser, build_config, load_data


def make_batch(seqs, tok, device):
    """seqs: list of (ids, n_unscored_prefix_tokens). Right-padded, loss on the rest."""
    width = max(len(s) for s, _ in seqs)
    ids = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    labels = torch.full((len(seqs), width), -100, dtype=torch.long)
    for i, (s, n) in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
        labels[i, n : len(s)] = torch.tensor(s[n:])
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device), "labels": labels.to(device)}


def answer_loss(model, batch) -> torch.Tensor:
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.float()
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), batch["labels"][:, 1:].reshape(-1), ignore_index=-100
    )


def token_slots(wrapper) -> torch.Tensor:
    """Slots retrieved by the most recent forward of a single sequence: [T, C*h*k]."""
    steps = wrapper.memory._step_indices
    return torch.cat([s[0].reshape(s.shape[1], -1) for s in steps], dim=1).cpu()


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--lrs", default="2,10,30,100,300,1000")
    parser.add_argument("--n-batches", type=int, default=4)
    args = parser.parse_args()
    cfg = build_config(args)
    if args.dry_run:
        cfg.fact_batch_size, cfg.update_steps_per_batch = 4, 2
        cfg.tfidf_background_batches, cfg.sparse_top_t = 2, 20
        args.n_batches = 2
    cfg.backbone_dtype = "float32"
    lrs = [float(x) for x in args.lrs.split(",")]
    torch.manual_seed(cfg.seed)

    protocol = load_data(cfg, args.dry_run)
    model, tok, device = load_backbone(cfg, args.dry_run)
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()
    if args.dry_run:
        for w in mounted.values():  # a zero branch has nothing to diagnose
            for bank in w.memory.banks:
                torch.nn.init.normal_(bank.w_up.weight, std=0.02)
    else:
        ckpt = Path(args.init_checkpoint or ROOT / "checkpoints" / f"{cfg.run_id}_warmup.pt")
        load_memory_state_dict(mounted, torch.load(ckpt, map_location=device)["memory"])
        print(f"[diag] loaded {ckpt}")

    fewshot = protocol["fewshot"][: cfg.n_fewshot]
    marker = "\x00QUESTION\x00"
    full = build_qa_prompt(fewshot, marker)
    prefix_ids = tok.encode(full[: full.index(f"Q: {marker}")])

    facts = protocol["triviaqa_new"][: args.n_batches * cfg.fact_batch_size]
    enc = [encode_fact(tok, f) for f in facts]  # (ids, n_prompt), bare context
    batches = [enc[i : i + cfg.fact_batch_size] for i in range(0, len(enc), cfg.fact_batch_size)]
    bare_batches = [make_batch(b, tok, device) for b in batches]
    eval_batches = [make_batch([(prefix_ids + s, len(prefix_ids) + n) for s, n in b], tok, device) for b in batches]

    bg = TokenStream(protocol["background_train"], tok, cfg.seq_len, cfg.micro_batch_size, cycle=False).take(
        cfg.tfidf_background_batches
    )
    df = background_document_frequency(model, mounted, bg, device)
    params, _ = setup_method(model, mounted, cfg, "sparse_memory")
    snapshot = memory_state_dict(mounted)

    # ---------- B: write/read slot overlap ----------
    selected = []  # per batch: {layer: slots}
    with torch.no_grad():
        for bb in bare_batches:
            model(input_ids=bb["input_ids"], attention_mask=bb["attention_mask"])
            selected.append({
                idx: tfidf_top_slots(batch_slot_counts(w, bb["attention_mask"]), df[idx], len(bg), cfg.sparse_top_t)
                for idx, w in mounted.items()
            })
        stats = {idx: {"jaccard": [], "hit_bare": [], "hit_eval": []} for idx in mounted}
        for b_i, b in enumerate(batches):
            for seq, n_prompt in b:
                prompt = seq[:n_prompt]  # the question tokens, which the eval prompt also contains
                model(input_ids=torch.tensor([prompt], device=device))
                bare = {idx: token_slots(w) for idx, w in mounted.items()}
                model(input_ids=torch.tensor([prefix_ids + prompt], device=device))
                for idx, w in mounted.items():
                    ev = token_slots(w)[-n_prompt:]
                    sel = selected[b_i][idx]
                    for a, e in zip(bare[idx].tolist(), ev.tolist()):
                        sa, se = set(a), set(e)
                        stats[idx]["jaccard"].append(len(sa & se) / max(len(sa | se), 1))
                    stats[idx]["hit_bare"].append(float(torch.isin(bare[idx], sel).float().mean()))
                    stats[idx]["hit_eval"].append(float(torch.isin(ev, sel).float().mean()))
    print(f"\n[diag] B. write/read slot overlap over {len(facts)} facts (top_t={cfg.sparse_top_t})")
    for idx, s in stats.items():
        m = {k: sum(v) / max(len(v), 1) for k, v in s.items()}
        print(
            f"  layer {idx}: jaccard={m['jaccard']:.3f}  hit_bare={100 * m['hit_bare']:.1f}%  "
            f"hit_eval={100 * m['hit_eval']:.1f}%  slots selected/batch="
            f"{sum(int(sel[idx].numel()) for sel in selected) / len(selected):.0f}"
        )

    # ---------- A: step-size probe ----------
    print(
        f"\n[diag] A. step-size probe: {len(batches)} batches x {cfg.fact_batch_size} facts, "
        f"{cfg.update_steps_per_batch} SGD steps each (each lr restarts from the checkpoint; batches are sequential)"
    )
    print(f"  {'lr':>8s} {'bare loss':>19s} {'eval-ctx loss':>19s} {'|lr*g|/|w_up|':>14s}")
    for lr in lrs:
        load_memory_state_dict(mounted, snapshot)
        opt = torch.optim.SGD(params, lr=lr)
        bare0 = bare1 = ev0 = ev1 = rel = 0.0
        finite = True
        for b_i, (bb, eb) in enumerate(zip(bare_batches, eval_batches)):
            with torch.no_grad():
                ev0 += answer_loss(model, eb).item()
            for step in range(cfg.update_steps_per_batch):
                opt.zero_grad(set_to_none=True)
                loss = answer_loss(model, bb)
                loss.backward()
                if step == 0:
                    bare0 += loss.item()
                    num = den = 0.0
                    for idx, w in mounted.items():
                        mask_slot_gradients(w, selected[b_i][idx])
                        offset = 0
                        for bank in w.memory.banks:
                            sel = selected[b_i][idx]
                            local = sel[(sel >= offset) & (sel < offset + bank.n_experts)] - offset
                            num += float(bank.w_up.weight.grad[local].norm()) ** 2
                            den += float(bank.w_up.weight.detach()[local].norm()) ** 2
                            offset += bank.n_experts
                    rel += lr * (num ** 0.5) / max(den ** 0.5, 1e-12)
                else:
                    for idx, w in mounted.items():
                        mask_slot_gradients(w, selected[b_i][idx])
                opt.step()
            with torch.no_grad():
                b1, e1 = answer_loss(model, bb).item(), answer_loss(model, eb).item()
            finite = finite and b1 == b1 and e1 == e1
            bare1 += b1
            ev1 += e1
        n = len(batches)
        flag = "" if finite else "  <- diverged"
        print(
            f"  {lr:8g} {bare0 / n:8.3f} -> {bare1 / n:7.3f} {ev0 / n:8.3f} -> {ev1 / n:7.3f} "
            f"{rel / n:14.4f}{flag}"
        )
    load_memory_state_dict(mounted, snapshot)
    print(
        "\n[diag] read: pick the smallest lr whose bare loss clearly drops. If the eval-context loss"
        "\n       does not follow it down and hit_eval is far below hit_bare, the limit is the"
        "\n       write/read mismatch (train with the few-shot prefix), not the learning rate."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
