"""Diagnose WHY a stage 3 write run damaged the model (handover §6 P3).

Input: the warm-up checkpoint (the state every stage 3 run starts from) and
the final branch saved by `continual_update.py --save-branch`.

    python scripts/diagnose_branch.py --final checkpoints/<run_id>_final.pt
    python scripts/diagnose_branch.py --dry-run

`memory_adam` trains only the memory branch, so every change in the model's
behaviour goes through the branch output. Four questions:

  1. output size   How large is the branch delta next to the original FFN
                   output, on written facts vs NQ vs probe tokens?
  2. slot sharing  Which slots did the writes change (w_up), and how many of
                   the selections that NQ tokens make land on them?
  3. address drift Did the top-k set of the same tokens move between the
                   warm-up branch and the final branch? (0 by construction
                   when keys / query projection are frozen: scope=values.)
  4. dose-response Interpolate the branch weights alpha*final + (1-alpha)*warm-up
                   and measure fact F1 and NQ F1. alpha=0 must reproduce the
                   pre-write numbers (sanity); a gain that appears at some
                   alpha before NQ drops would mean a usable write exists.
  5. transfer      (--transfer) Does the gain survive a different prompt? Written
                   facts and the unwritten probe set are scored with the standard
                   5-shot prompt, the same shots reversed, only 2 shots, and no
                   shots, at alpha=0 and alpha=1. "net" = gain on written facts
                   minus change on the probe set: what is left once a general
                   prompt/format effect is taken out. A write made with
                   write_fewshot that only works under the exact prompt it was
                   written in shows up as net ~ 0 in the variants.

  6. token roles   Who is being written? Every token is given a role: `shots`
                   (header and few-shot examples, identical in every prompt),
                   `q_tag` (the "Q:" of the target question), `question`,
                   `a_tag` (the "\nA:" after it; its last token is the position
                   that predicts the first answer token, so it always carries
                   gradient and cannot be masked out of a write), `answer`.
                   Per role: the branch output size, how
                   often its selections land on changed slots, and "write
                   pressure" = the share of ||dLoss/d(branch output)|| that falls
                   on positions of that role when a fact batch is written at the
                   warm-up state. A slot is only written through the positions
                   that select it, so pressure on `shots` / `q_tag` positions
                   is pressure on slots every other prompt also reads. Measured
                   in the bare write context and in the 5-shot context.
  7. grid usage    Product keys address slot (i, j) with score s1(i) + s2(j).
                   How many of the m rows / m columns are really in use
                   (exp(entropy)), how much the busiest 1% take, how many
                   distinct rows / columns one top-k selection spans, and how
                   the changed slots are spread over rows / columns. "w.top1%"
                   counts each selection by its softmax weight instead of 1.
                   The `background` row is the same statistic computed from the
                   per-slot access counts stored in the warm-up checkpoint
                   (background text), the like-for-like control for the QA rows.
  8. hot / cold    hot = the busiest 1% of slots on unwritten NQ questions in
                   the 5-shot prompt. Apply the update (final - warm-up) to the
                   hot slots only, then to all other slots only, and score fact
                   F1 and NQ F1. Shows whether the stored gain sits in slots
                   every input reads or in slots specific to the facts.
  9. position      Is the concentration on QA text about WHAT the text is or
                   WHERE in the sequence the token sits? Two fixed slot sets:
                   `qa_hot` (the hot set of section 8) and `bg_hot` (the busiest
                   1% on background text, from the warm-up checkpoint counts).
                   For background chunks and for each QA context, tokens are
                   bucketed by position in the sequence and the share of
                   selections (plain and softmax-weighted) landing on each set
                   is reported. A fixed set makes the buckets comparable even
                   though they hold very different numbers of tokens.

 10. geometry      Why do different tokens pick the same slots: the queries or the
                   sub-keys? Descriptive: per position bucket, how alike the
                   normalised queries are (`cos` = mean pairwise cosine,
                   `common` = share of the query energy in the mean vector);
                   per sub-key table, the spread of key norms, the effective
                   rank, and the rank correlation of a sub-key's usage with its
                   norm and with its score under the mean query. Interventions
                   (routing only, no training, state restored afterwards):
                   re-estimate the query BatchNorm statistics on QA-format
                   text (unwritten probe + NQ questions, bare and 5-shot);
                   rescale every sub-key to the same norm; both. Each reports
                   the slot concentration again on background chunks and on
                   the written facts. Chain step 0 and base bank 0 only.
                   Further variants: BatchNorm statistics from a mix of
                   background and QA text; sub-keys replaced by spherical
                   K-Means centroids of the queries (each head and each half
                   separately, all centroids at the same norm), fitted on
                   background chunks and unwritten QA questions that are not
                   among the texts the concentration is then measured on.
                   `5shot/facts q+a` restricts 5shot/facts to the question,
                   "\nA:" and answer positions -- where a position-restricted
                   write would happen.

Role boundaries come from token counts of the prompt pieces and can be off by
one token where the tokenizer merges across a boundary.

Only a dry-run was done off the 4090; numbers from a dry-run mean nothing.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from backbone import load_backbone
from continual import encode_fact, fact_loss, make_fact_batch
from data import TokenStream, build_qa_prompt
from evaluate import eval_qa
from parallel_mount import (
    N_BASE_KEY,
    load_memory_state_dict,
    memory_state_dict,
    mount_memory,
    set_memory_enabled,
)
from runlog import ROOT, base_parser, build_config, load_data


def spread(n_pool: int, n_pick: int) -> list:
    if n_pick >= n_pool:
        return list(range(n_pool))
    return sorted({(i * n_pool) // n_pick for i in range(n_pick)})


def as_fact(ex: dict) -> dict:
    return {"question": ex["question"], "answers": ex.get("answers") or [""]}


def token_sets(protocol: dict, n: int) -> dict:
    """Small fixed samples written the same way as a stage 3 fact."""
    facts = protocol["triviaqa_new"]
    k = min(n, max(len(facts) // 2, 1))
    return {
        "facts_early": [as_fact(x) for x in facts[:k]],
        "facts_late": [as_fact(x) for x in facts[-k:]],
        "nq": [as_fact(x) for x in protocol["nq_heldout"][:n]],
        "probe": [as_fact(x) for x in protocol["triviaqa_probe"][:n]],
    }


ROLES = ("shots", "q_tag", "question", "a_tag", "answer")


def token_roles(tok, fact: dict, fewshot=None) -> list:
    """Role index (into ROLES) of every token of `encode_fact(tok, fact, fewshot)`."""
    seq, n_prompt = encode_fact(tok, fact, fewshot)
    n_shots = 0
    if fewshot is not None:
        full = build_qa_prompt(fewshot, fact["question"])
        tail = f"Q: {fact['question'].strip()}\nA:"
        n_shots = min(len(tok.encode(full[: len(full) - len(tail)])), n_prompt)
    n_pre = min(len(tok.encode("Q:")), n_prompt - n_shots)
    n_suf = min(len(tok.encode("\nA:")), n_prompt - n_shots - n_pre)
    n_q = n_prompt - n_shots - n_pre - n_suf
    return [0] * n_shots + [1] * n_pre + [2] * n_q + [3] * n_suf + [4] * (len(seq) - n_prompt)


def role_batch(tok, facts: list, fewshot=None) -> torch.Tensor:
    """[B, T] role ids padded with -1, aligned with make_fact_batch."""
    rows = [token_roles(tok, f, fewshot) for f in facts]
    out = torch.full((len(rows), max(len(r) for r in rows)), -1, dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r)
    return out


BUCKETS = ((0, 0), (1, 3), (4, 15), (16, 63), (64, 10 ** 9))


def bucket_shares(ids: torch.Tensor, w: torch.Tensor, pos: torch.Tensor, masks: dict) -> list:
    """Per position bucket: tokens, and for every slot set in `masks` (bool per
    global slot id) the share of selections on it, plain and softmax-weighted.
    ids / w: [N, h, k]; pos: [N]."""
    rows = []
    for lo, hi in BUCKETS:
        m = (pos >= lo) & (pos <= hi)
        if not m.any():
            continue
        sel, sw = ids[m], w[m].double()
        row = {"positions": f"{lo}" if lo == hi else (f"{lo}+" if hi >= 10 ** 9 else f"{lo}-{hi}"), "tokens": int(m.sum())}
        for name, mask in masks.items():
            on = mask[sel]
            row[name] = float(on.double().mean())
            row[f"{name}_weighted"] = float((sw * on).sum() / sw.sum().clamp_min(1e-12))
        rows.append(row)
    return rows


@torch.no_grad()
def background_stats(model, mounted, batches: list, device, queries: bool = False) -> dict:
    """Routing of background LM chunks ([B, T] token ids, no padding), in the
    same layout as forward_stats (ids / w per chain step, pos per token)."""
    per_layer = {i: {"ids": [], "w": [], "pos": [], "q": [], "raw": []} for i in mounted}
    for batch in batches:
        model(input_ids=batch.to(device))
        b, t = batch.shape
        pos = torch.arange(t).repeat(b)
        for idx, wr in mounted.items():
            mem = wr.memory
            per_layer[idx]["ids"].append([x.cpu().reshape(b * t, *x.shape[2:]) for x in mem._step_indices])
            per_layer[idx]["w"].append([x.float().cpu().reshape(b * t, *x.shape[2:]) for x in mem._step_weights])
            per_layer[idx]["pos"].append(pos)
            if queries:
                q = mem._step_queries[0].float().cpu()
                per_layer[idx]["q"].append(q.reshape(b * t, *q.shape[2:]))
                raw = mem._step_raw_queries[0].float().cpu()
                per_layer[idx]["raw"].append(raw.reshape(b * t, raw.shape[-1]))
    return per_layer


def spherical_kmeans(x: torch.Tensor, n_clusters: int, iters: int = 10, seed: int = 0) -> torch.Tensor:
    """Unit-norm centroids [n_clusters, d] of the directions of x [N, d]
    (cosine assignment). Deterministic. A cluster that loses all its members
    keeps its previous centroid."""
    unit = torch.nn.functional.normalize(x.float(), dim=-1)
    gen = torch.Generator().manual_seed(seed)
    n = unit.shape[0]
    if n < n_clusters:
        return unit[torch.randint(0, n, (n_clusters,), generator=gen)].clone()
    cent = unit[torch.randperm(n, generator=gen)[:n_clusters]].clone()
    for _ in range(iters):
        assign = (unit @ cent.t()).argmax(dim=-1)
        sums = torch.zeros_like(cent).index_add_(0, assign, unit)
        filled = torch.bincount(assign, minlength=n_clusters) > 0
        cent[filled] = torch.nn.functional.normalize(sums[filled], dim=-1)
    return cent


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    """Rank correlation of two 1-D tensors (ties broken by order)."""
    ra = a.double().argsort().argsort().double()
    rb = b.double().argsort().argsort().double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp_min(1e-12))


def query_geometry(q: torch.Tensor, pos: torch.Tensor) -> list:
    """q: [N, h, d_q] normalised queries; pos: [N]. Per position bucket, mean
    over heads of: mean pairwise cosine (||mean unit vector||^2, biased up by
    about 1/tokens), share of the energy in the mean vector, mean norm."""
    rows = []
    for lo, hi in BUCKETS:
        m = (pos >= lo) & (pos <= hi)
        if not m.any():
            continue
        x = q[m].double()
        unit = torch.nn.functional.normalize(x, dim=-1)
        rows.append({
            "positions": f"{lo}" if lo == hi else (f"{lo}+" if hi >= 10 ** 9 else f"{lo}-{hi}"),
            "tokens": int(m.sum()),
            "cos": float(unit.mean(0).norm(dim=-1).pow(2).mean()),
            "common": float((x.mean(0).norm(dim=-1).pow(2) / x.pow(2).sum(-1).mean(0).clamp_min(1e-12)).mean()),
            "norm": float(x.norm(dim=-1).mean()),
        })
    return rows


def key_geometry(keys: torch.Tensor) -> dict:
    """keys: [h, m, d_half] sub-key table of one chain step. Mean over heads of
    the key-norm spread and of the effective rank exp(entropy of s^2 / sum s^2)."""
    k = keys.double()
    norms = k.norm(dim=-1)  # [h, m]
    s2 = torch.linalg.svdvals(k).pow(2)
    p = s2 / s2.sum(-1, keepdim=True).clamp_min(1e-12)
    eff = torch.exp(-(p * p.clamp_min(1e-300).log()).sum(-1))
    return {
        "norm_min": float(norms.min(-1).values.mean()), "norm_median": float(norms.median(-1).values.mean()),
        "norm_max": float(norms.max(-1).values.mean()), "effective_rank": float(eff.mean()),
        "max_rank": int(min(k.shape[-2], k.shape[-1])),
    }


def distinct_per_row(x: torch.Tensor) -> torch.Tensor:
    """Number of distinct values in each row of a [M, k] integer tensor."""
    srt = x.sort(dim=-1).values
    return (srt[:, 1:] != srt[:, :-1]).sum(-1) + 1


def concentration(values: torch.Tensor, n: int, weights: torch.Tensor = None) -> dict:
    """How evenly `values` (ids in [0, n)) use the n bins; `weights` counts
    each value by its weight instead of 1."""
    w = None if weights is None else weights.reshape(-1).double()
    return concentration_counts(torch.bincount(values.reshape(-1), weights=w, minlength=n))


def concentration_counts(counts: torch.Tensor) -> dict:
    counts = counts.double()
    n = counts.numel()
    p = counts / counts.sum().clamp_min(1e-12)
    nz = p[p > 0]
    top = max(1, -(-n // 100))  # ceil(n / 100): the busiest 1%
    return {
        "n": n,
        "used": int((counts > 0).sum()),
        "effective": float(torch.exp(-(nz * nz.log()).sum())),
        "top1pct_share": float(p.sort(descending=True).values[:top].sum()),
    }


def counts_grid(counts: torch.Tensor, side: int) -> dict:
    """Row / column / slot concentration of one bank from per-slot access counts."""
    grid = counts.reshape(side, side).double()
    return {
        "rows": concentration_counts(grid.sum(1)),
        "cols": concentration_counts(grid.sum(0)),
        "slots": concentration_counts(grid.reshape(-1)),
    }


def split_update(init: dict, final: dict, hot: dict) -> tuple:
    """Two branch states: the update (final - init) applied to the slots in
    `hot[layer]` (bool per global slot id) only, and to all other slots only.
    Only w_up / w_down are per-slot; every other tensor is taken from `final`
    in both states (identical to init when keys / query are frozen)."""
    hot_only, cold_only = {}, {}
    for layer, state in init.items():
        offsets, running, b = {}, 0, 0
        while f"banks.{b}.w_up.weight" in state:
            offsets[b] = running
            running += state[f"banks.{b}.w_up.weight"].shape[0]
            b += 1
        h_state, c_state = {}, {}
        for name, t in state.items():
            parts = name.split(".")
            if len(parts) == 4 and parts[0] == "banks" and parts[2] in ("w_up", "w_down"):
                off = offsets[int(parts[1])]
                m = hot[layer][off : off + t.shape[0]].to(t.device).unsqueeze(-1)
                h_state[name] = torch.where(m, final[layer][name], t)
                c_state[name] = torch.where(m, t, final[layer][name])
            else:
                h_state[name] = c_state[name] = final[layer][name]
        hot_only[layer], cold_only[layer] = h_state, c_state
    return hot_only, cold_only


def grid_usage(ids: torch.Tensor, side: int, offset: int = 0, weights: torch.Tensor = None) -> dict:
    """Row / column usage of one side x side bank. ids: [N, h, k] global slot
    ids; selections outside this bank are ignored. `weights` (same shape):
    softmax weight of each selection, for the weighted slot concentration."""
    local = ids - offset
    valid = (local >= 0) & (local < side * side)
    rows, cols = local // side, local % side
    whole = valid.all(-1).reshape(-1)  # selections that lie entirely in this bank
    k = ids.shape[-1]
    out = {
        "rows": concentration(rows[valid], side),
        "cols": concentration(cols[valid], side),
        "slots": concentration(local[valid], side * side),
        "k": k,
    }
    if weights is not None:
        out["slots_weighted"] = concentration(local[valid], side * side, weights[valid])
    for name, t in (("rows", rows), ("cols", cols)):
        flat = t.reshape(-1, k)[whole]
        out[f"distinct_{name}_per_selection"] = float(distinct_per_row(flat).double().mean()) if flat.numel() else float("nan")
    return out


def changed_grid(norms: torch.Tensor, side: int) -> dict:
    """Spread of the w_up change of one bank over its rows and columns."""
    mass = norms.reshape(side, side).double()
    total = mass.sum().clamp_min(1e-12)
    top = max(1, -(-side // 100))
    out = {}
    for name, axis in (("rows", 1), ("cols", 0)):
        m = mass.sum(axis)
        out[name] = {
            "touched": int((m > 0).sum()),
            "top1pct_mass_share": float(m.sort(descending=True).values[:top].sum() / total),
        }
    return out


def write_pressure(model, mounted, tok, device, facts: list, fewshot=None, batch_size: int = 8) -> dict:
    """Per layer and role: sum of ||dLoss/d(branch output)|| over positions and
    the number of positions. The gradient w.r.t. the wrapper output equals the
    gradient w.r.t. the branch delta (the FFN output is added to it)."""
    acc = {i: {"grad": torch.zeros(len(ROLES), dtype=torch.double), "tokens": torch.zeros(len(ROLES), dtype=torch.double)} for i in mounted}
    probes = {}

    def make_hook(idx):
        def post(_mod, _args, out):
            probes[idx] = torch.zeros_like(out, requires_grad=True)
            return out + probes[idx]

        return post

    handles = [w.register_forward_hook(make_hook(idx)) for idx, w in mounted.items()]
    try:
        for s in range(0, len(facts), batch_size):
            chunk = facts[s : s + batch_size]
            batch = make_fact_batch(tok, chunk, device, fewshot)
            roles = role_batch(tok, chunk, fewshot)
            with torch.enable_grad():
                loss = fact_loss(model, batch)
                grads = torch.autograd.grad(loss, [probes[i] for i in mounted])
            for idx, g in zip(mounted, grads):
                norm = g.float().norm(dim=-1).cpu().double()  # [B, T]
                for r in range(len(ROLES)):
                    sel = roles == r
                    acc[idx]["grad"][r] += norm[sel].sum()
                    acc[idx]["tokens"][r] += sel.sum()
    finally:
        for h in handles:
            h.remove()
    return acc


def interpolate(init: dict, final: dict, alpha: float) -> dict:
    out = {}
    for layer, state in init.items():
        mixed = {}
        for name, t in state.items():
            if name == N_BASE_KEY or not t.is_floating_point():
                mixed[name] = t
            else:
                mixed[name] = t + alpha * (final[layer][name] - t)
        out[layer] = mixed
    return out


@torch.no_grad()
def forward_stats(model, mounted, tok, device, facts: list, batch_size: int = 16, fewshot=None, queries: bool = False) -> dict:
    """Run the written-fact surface form through the model and collect, per
    layer: branch delta norm / FFN output norm per token, the selected slot
    ids per non-pad token, and the role of each of those tokens. With
    `fewshot` the facts sit in the few-shot prompt instead of the bare form."""
    per_layer = {i: {"ratio": [], "ids": [], "roles": [], "w": [], "pos": [], "q": [], "raw": []} for i in mounted}
    captured = {}

    def make_hooks(idx, w):
        def pre(_mod, args):
            captured[idx] = args[0]

        def post(_mod, _args, out):
            x = captured[idx]
            orig = w.orig_ffn(x)
            delta = (out - orig).float()
            ratio = delta.norm(dim=-1) / orig.float().norm(dim=-1).clamp_min(1e-9)  # [B, T]
            captured[(idx, "ratio")] = ratio

        return pre, post

    handles = []
    for idx, w in mounted.items():
        pre, post = make_hooks(idx, w)
        handles.append(w.register_forward_pre_hook(pre))
        handles.append(w.register_forward_hook(post))
    try:
        for s in range(0, len(facts), batch_size):
            batch = make_fact_batch(tok, facts[s : s + batch_size], device, fewshot)
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            keep = batch["attention_mask"].bool()
            roles = role_batch(tok, facts[s : s + batch_size], fewshot)[keep.cpu()]
            for idx, w in mounted.items():
                per_layer[idx]["roles"].append(roles)
                per_layer[idx]["pos"].append(torch.arange(keep.shape[1]).expand(keep.shape)[keep.cpu()])
                if queries:  # chain step 0 only
                    per_layer[idx]["q"].append(w.memory._step_queries[0].float().cpu()[keep.cpu()])
                    per_layer[idx]["raw"].append(w.memory._step_raw_queries[0].float().cpu()[keep.cpu()])
                per_layer[idx]["w"].append([sw.float().cpu()[keep.cpu()] for sw in w.memory._step_weights])
                per_layer[idx]["ratio"].append(captured[(idx, "ratio")][keep].cpu())
                # one [n_tokens, h, k] tensor per chain step
                per_layer[idx]["ids"].append([ids.cpu()[keep.cpu()] for ids in w.memory._step_indices])
    finally:
        for h in handles:
            h.remove()
    return per_layer


def routing_overlap(ids_a: list, ids_b: list) -> float:
    """Mean over tokens / heads / chain steps of |top-k_a & top-k_b| / k."""
    vals = []
    for step in range(len(ids_a[0])):
        a = torch.cat([chunk[step] for chunk in ids_a], dim=0)  # [N, h, k]
        b = torch.cat([chunk[step] for chunk in ids_b], dim=0)
        hit = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).float().mean(-1)  # [N, h]
        vals.append(hit.mean().item())
    return sum(vals) / len(vals)


def changed_slots(init: dict, final: dict, layer: str) -> torch.Tensor:
    """||w_up_final - w_up_init|| per global slot id (base banks, in order)."""
    norms = []
    b = 0
    while f"banks.{b}.w_up.weight" in final[layer]:
        d = final[layer][f"banks.{b}.w_up.weight"] - init[layer][f"banks.{b}.w_up.weight"]
        norms.append(d.norm(dim=-1))
        b += 1
    return torch.cat(norms)


def param_drift(init: dict, final: dict, layer: str) -> dict:
    groups = {"keys": [0.0, 0.0], "query": [0.0, 0.0], "w_down": [0.0, 0.0], "w_up": [0.0, 0.0]}
    for name, t in init[layer].items():
        if name == N_BASE_KEY or not t.is_floating_point():
            continue
        group = (
            "keys" if "keys" in name else "query" if "query" in name
            else "w_down" if "w_down" in name else "w_up" if "w_up" in name else None
        )
        if group is None:
            continue
        diff = final[layer][name] - t
        groups[group][0] += float(diff.double().pow(2).sum())
        groups[group][1] += float(t.double().pow(2).sum())
    return {
        g: {
            "delta_norm": d ** 0.5, "init_norm": n ** 0.5,
            "relative": (d ** 0.5) / n ** 0.5 if n ** 0.5 > 1e-9 else None,  # None: started at zero
        }
        for g, (d, n) in groups.items()
    }


def pct(xs: torch.Tensor, q: float) -> float:
    return float(torch.quantile(xs.float(), q)) if xs.numel() else float("nan")


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--final", default=None, help="branch saved by continual_update.py --save-branch")
    parser.add_argument("--init-checkpoint", default=None, help="stage 2 warm-up checkpoint")
    parser.add_argument("--n-tokens-questions", type=int, default=64, help="questions per sample set for sections 1-3")
    parser.add_argument("--alphas", default="0,0.25,0.5,1.0", help="interpolation points of section 4")
    parser.add_argument("--eval-n", type=int, default=300, help="questions per set in section 4")
    parser.add_argument("--out", default=None, help="result file (default results/diagnose.jsonl)")
    parser.add_argument("--bg-batches", type=int, default=16, help="background chunks batches for section 9")
    parser.add_argument("--transfer", action="store_true", help="section 5: score the written facts under other prompts")
    args = parser.parse_args()
    cfg = build_config(args)
    cfg.backbone_dtype = "float32"
    torch.manual_seed(cfg.seed)

    protocol = load_data(cfg, args.dry_run)
    model, tok, device = load_backbone(cfg, args.dry_run)
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()

    background_counts = None
    if args.dry_run and args.final:  # exercises the --final loading path on a dry-run branch
        init = memory_state_dict(mounted)
        final_blob = torch.load(args.final, map_location=device)
        final, final_name = final_blob["memory"], final_blob.get("run_id", args.final)
    elif args.dry_run:
        init = memory_state_dict(mounted)
        gen = torch.Generator().manual_seed(1)
        final = {
            layer: {
                k: (v + 0.05 * torch.randn(v.shape, generator=gen) if v.is_floating_point() else v)
                for k, v in st.items()
            }
            for layer, st in init.items()
        }
        final_name = "dry-run (random perturbation)"
    else:
        assert args.final, "--final is required (run continual_update.py with --save-branch first)"
        ckpt = Path(args.init_checkpoint or ROOT / "checkpoints" / f"{cfg.run_id}_warmup.pt")
        assert ckpt.exists(), f"{ckpt} not found"
        warm_blob = torch.load(ckpt, map_location=device)
        load_memory_state_dict(mounted, warm_blob["memory"])
        background_counts = warm_blob.get("background_counts")
        init = memory_state_dict(mounted)
        final_blob = torch.load(args.final, map_location=device)
        final = final_blob["memory"]
        final_name = final_blob.get("run_id", args.final)
        print(f"[diagnose] warm-up branch {ckpt.name}  vs  final branch {final_name}")

    sets = token_sets(protocol, args.n_tokens_questions)
    report = {"final": final_name, "dry_run": args.dry_run, "layers": {}}

    # ---- sections 1-3: size, slot sharing, address drift ----
    fewshot = protocol["fewshot"][: cfg.n_fewshot]
    role_sets = {"facts": sets["facts_early"] + sets["facts_late"], "nq": sets["nq"]}
    contexts = {"bare": None, "5shot": fewshot}
    load_memory_state_dict(mounted, init)
    stats_init = {name: forward_stats(model, mounted, tok, device, facts) for name, facts in sets.items()}
    role_init = {
        (c, n): forward_stats(model, mounted, tok, device, facts, fewshot=shots)
        for c, shots in contexts.items() for n, facts in role_sets.items()
    }
    pressure = {c: write_pressure(model, mounted, tok, device, role_sets["facts"], shots) for c, shots in contexts.items()}
    load_memory_state_dict(mounted, final)
    stats_final = {name: forward_stats(model, mounted, tok, device, facts) for name, facts in sets.items()}
    role_final = {
        (c, n): forward_stats(model, mounted, tok, device, facts, fewshot=shots)
        for c, shots in contexts.items() for n, facts in role_sets.items()
    }

    for idx in mounted:
        layer = str(idx)
        norms = changed_slots(init, final, layer).cpu()
        touched = norms > 0
        layer_report = {
            "slots_total": int(norms.numel()),
            "slots_changed": int(touched.sum()),
            "param_drift": param_drift(init, final, layer),
            "sets": {},
        }
        print(f"\n[diagnose] layer {idx}: {int(touched.sum())}/{norms.numel()} slots changed; parameter drift")
        for g, d in layer_report["param_drift"].items():
            rel = "n/a (init 0)" if d["relative"] is None else f"{d['relative']:.3g}"
            print(f"    {g:7s} |delta|={d['delta_norm']:.4g}  |init|={d['init_norm']:.4g}  relative={rel}")
        print("    set            delta/FFN norm (mean p50 p95)        sel. on changed slots   top-k overlap warm-up vs final")
        for name in sets:
            ratio = torch.cat(stats_final[name][idx]["ratio"])
            ratio0 = torch.cat(stats_init[name][idx]["ratio"])
            ids = torch.cat([torch.cat(c, dim=-1).reshape(-1) for c in stats_final[name][idx]["ids"]])
            on_changed = float(touched[ids].float().mean())
            overlap = routing_overlap(stats_init[name][idx]["ids"], stats_final[name][idx]["ids"])
            layer_report["sets"][name] = {
                "tokens": int(ratio.numel()),
                "ratio_mean": float(ratio.mean()), "ratio_p50": pct(ratio, 0.5), "ratio_p95": pct(ratio, 0.95),
                "ratio_mean_warmup": float(ratio0.mean()),
                "selections_on_changed_slots": on_changed,
                "topk_overlap": overlap,
            }
            print(
                f"    {name:13s}  {ratio.mean():.4f} {pct(ratio, 0.5):.4f} {pct(ratio, 0.95):.4f}"
                f"  (warm-up mean {ratio0.mean():.4f})   {on_changed:6.1%}                 {overlap:.3f}"
            )
        used = lambda nm: torch.unique(torch.cat([torch.cat(c, dim=-1).reshape(-1) for c in stats_final[nm][idx]["ids"]]))
        changed_ids = torch.nonzero(touched).flatten()
        nq_used = used("nq")
        layer_report["changed_slots_also_used_by_nq"] = (
            float(torch.isin(changed_ids, nq_used).float().mean()) if changed_ids.numel() else 0.0
        )
        print(f"    share of changed slots that NQ tokens also select: {layer_report['changed_slots_also_used_by_nq']:.1%}")

        # ---- section 6: token roles ----
        layer_report["token_roles"] = {}
        print("    token roles (write pressure is measured on the facts at the warm-up state)")
        print("    context set    role       tokens   delta/FFN (warm-up)   sel. on changed   mean |dw_up| sel.   change share   write pressure")
        for (c, n), st in role_final.items():
            roles = torch.cat(st[idx]["roles"])
            ratio = torch.cat(st[idx]["ratio"])
            ratio0 = torch.cat(role_init[(c, n)][idx]["ratio"])
            ids0 = torch.cat([chunk[0] for chunk in st[idx]["ids"]])  # chain step 0: [N, h, k]
            sel_norm = norms[ids0]  # [N, h, k]
            total_change = float(sel_norm.sum().clamp_min(1e-12))
            grad = pressure[c][idx]["grad"]
            rows = {}
            for r, role in enumerate(ROLES):
                m = roles == r
                if not m.any():
                    continue
                row = {
                    "tokens": int(m.sum()),
                    "ratio_mean": float(ratio[m].mean()), "ratio_mean_warmup": float(ratio0[m].mean()),
                    "selections_on_changed_slots": float(touched[ids0[m]].float().mean()),
                    "mean_change_of_selected": float(sel_norm[m].mean()),
                    "change_share": float(sel_norm[m].sum()) / total_change,
                    "write_pressure_share": float(grad[r] / grad.sum().clamp_min(1e-12)) if n == "facts" else None,
                }
                rows[role] = row
                wp = "      -" if row["write_pressure_share"] is None else f"{row['write_pressure_share']:7.1%}"
                print(
                    f"    {c:7s} {n:6s} {role:9s} {row['tokens']:7d}   {row['ratio_mean']:.4f} ({row['ratio_mean_warmup']:.4f})"
                    f"      {row['selections_on_changed_slots']:6.1%}           {row['mean_change_of_selected']:.4g}"
                    f"          {row['change_share']:6.1%}        {wp}"
                )
            layer_report["token_roles"][f"{c}/{n}"] = rows

        # ---- section 7: grid usage (base banks) ----
        layer_report["grid"] = {}
        offset = 0
        for b, side in enumerate(cfg.bank_grid_sides):
            bank_report = {"side": side, "changed": changed_grid(norms[offset : offset + side * side], side), "sets": {}}
            ch = bank_report["changed"]
            print(
                f"    grid usage, bank {b} ({side}x{side}); changed slots touch {ch['rows']['touched']}/{side} rows"
                f" (busiest 1% hold {ch['rows']['top1pct_mass_share']:.1%} of the change) and {ch['cols']['touched']}/{side} cols"
                f" ({ch['cols']['top1pct_mass_share']:.1%})"
            )
            print("    context set     rows eff/used  top1%    cols eff/used  top1%    distinct rows, cols per top-k    slots eff share  top1%  w.top1%")
            bg = None
            if background_counts is not None:
                bg = background_counts.get(idx, background_counts.get(str(idx)))
            if bg is not None:
                g = counts_grid(bg.cpu()[offset : offset + side * side], side)
                bank_report["background"] = g
                print(
                    f"    background      {g['rows']['effective']:6.1f}/{g['rows']['used']:<4d}  {g['rows']['top1pct_share']:6.1%}"
                    f"   {g['cols']['effective']:6.1f}/{g['cols']['used']:<4d}  {g['cols']['top1pct_share']:6.1%}"
                    f"    (from checkpoint counts)        {g['slots']['effective'] / g['slots']['n']:6.2%}        {g['slots']['top1pct_share']:6.1%}"
                )
            for (c, n), st in role_final.items():
                ids_all = torch.cat([step for chunk in st[idx]["ids"] for step in chunk])
                w_all = torch.cat([step for chunk in st[idx]["w"] for step in chunk])
                g = grid_usage(ids_all, side, offset, w_all)
                bank_report["sets"][f"{c}/{n}"] = g
                print(
                    f"    {c:7s} {n:6s}  {g['rows']['effective']:6.1f}/{g['rows']['used']:<4d}  {g['rows']['top1pct_share']:6.1%}"
                    f"   {g['cols']['effective']:6.1f}/{g['cols']['used']:<4d}  {g['cols']['top1pct_share']:6.1%}"
                    f"    {g['distinct_rows_per_selection']:.2f}, {g['distinct_cols_per_selection']:.2f} of {g['k']}"
                    f"                 {g['slots']['effective'] / g['slots']['n']:6.2%}        {g['slots']['top1pct_share']:6.1%}"
                    f"  {g['slots_weighted']['top1pct_share']:6.1%}"
                )
            layer_report["grid"][str(b)] = bank_report
            offset += side * side
        report["layers"][layer] = layer_report

    # ---- section 4: dose-response along the update ----
    alphas = [float(a) for a in args.alphas.split(",")]
    facts_all = protocol["triviaqa_new"]
    fact_idx = spread(len(facts_all), args.eval_n)
    facts_eval = [facts_all[i] for i in fact_idx]
    nq_eval = protocol["nq_heldout"][: args.eval_n] if args.dry_run else protocol["nq_heldout"]
    nq_idx = spread(len(nq_eval), args.eval_n)
    nq_eval = [nq_eval[i] for i in nq_idx]
    dose = []
    print("\n[diagnose] dose-response: branch = warm-up + alpha * (final - warm-up)")
    for alpha in [None] + alphas:
        if alpha is None:
            set_memory_enabled(mounted, False)  # sanity point: branch off entirely
        else:
            set_memory_enabled(mounted, True)
            load_memory_state_dict(mounted, interpolate(init, final, alpha))
        t0 = time.time()
        f = eval_qa(model, tok, device, facts_eval, fewshot, cfg, limit=len(facts_eval))
        n = eval_qa(model, tok, device, nq_eval, fewshot, cfg, limit=len(nq_eval))
        row = {
            "alpha": "branch_off" if alpha is None else alpha,
            "fact_f1": f["f1"], "nq_f1": n["f1"],
            "n_facts": len(facts_eval), "n_nq": len(nq_eval), "seconds": round(time.time() - t0, 1),
        }
        dose.append(row)
        print(f"    alpha={row['alpha']!s:>10}  fact F1={f['f1']:6.2f}  NQ F1={n['f1']:6.2f}  ({row['seconds']}s)")
    set_memory_enabled(mounted, True)
    report["dose_response"] = dose

    # ---- section 8: where does the gain sit -- hot slots or the rest? ----
    hot, hot_info = {}, {}
    for idx in mounted:
        layer = str(idx)
        norms = changed_slots(init, final, layer).cpu()
        st = role_final[("5shot", "nq")][idx]
        ids_all = torch.cat([step for chunk in st["ids"] for step in chunk]).reshape(-1)
        counts = torch.bincount(ids_all, minlength=norms.numel())
        top = max(1, -(-norms.numel() // 100))
        mask = torch.zeros(norms.numel(), dtype=torch.bool)
        mask[counts.topk(top).indices] = True
        hot[layer] = mask
        hot_info[layer] = {
            "hot_slots": top,
            "hot_slots_changed": int(((norms > 0) & mask).sum()),
            "change_mass_in_hot": float(norms[mask].sum() / norms.sum().clamp_min(1e-12)),
        }
        print(
            f"\n[diagnose] layer {idx}: hot = busiest {top} slots on 5shot/nq; {hot_info[layer]['hot_slots_changed']} of them changed;"
            f" they hold {hot_info[layer]['change_mass_in_hot']:.1%} of the |dw_up| mass"
        )
    hot_only, cold_only = split_update(init, final, hot)
    split_rows = []
    print("[diagnose] update applied to a subset of slots (compare with alpha=0 and alpha=1 above)")
    for name, state in (("hot 1% only", hot_only), ("other 99% only", cold_only)):
        load_memory_state_dict(mounted, state)
        f = eval_qa(model, tok, device, facts_eval, fewshot, cfg, limit=len(facts_eval))
        n = eval_qa(model, tok, device, nq_eval, fewshot, cfg, limit=len(nq_eval))
        split_rows.append({"update": name, "fact_f1": f["f1"], "nq_f1": n["f1"]})
        print(f"    {name:15s}  fact F1={f['f1']:6.2f}  NQ F1={n['f1']:6.2f}")
    load_memory_state_dict(mounted, final)
    report["hot_cold"] = {"layers": hot_info, "rows": split_rows}

    # ---- section 9: position vs content ----
    bg_batches = TokenStream(protocol["background_val"], tok, cfg.seq_len, cfg.micro_batch_size, cycle=False).take(args.bg_batches)
    bg_stats = background_stats(model, mounted, bg_batches, device)
    report["position"] = {}
    for idx in mounted:
        layer = str(idx)
        n_slots = hot[layer].numel()
        top = max(1, -(-n_slots // 100))
        bg_ids = torch.cat([chunk[0] for chunk in bg_stats[idx]["ids"]])
        counts, source = None, "this background sample"
        if background_counts is not None:
            counts = background_counts.get(idx, background_counts.get(layer))
            source = "warm-up checkpoint counts"
        if counts is None:
            counts = torch.bincount(bg_ids.reshape(-1), minlength=n_slots)
        counts = counts.cpu().double()
        bg_hot = torch.zeros(n_slots, dtype=torch.bool)
        bg_hot[counts.topk(top).indices] = True
        masks = {"qa_hot": hot[layer], "bg_hot": bg_hot}
        overlap = float((hot[layer] & bg_hot).sum()) / top
        bg_on_qa_hot = float(counts[hot[layer]].sum() / counts.sum().clamp_min(1e-12))
        print(
            f"\n[diagnose] layer {idx}: qa_hot vs bg_hot ({source}): {overlap:.1%} of the {top} slots are in both;"
            f" qa_hot takes {bg_on_qa_hot:.1%} of the background accesses"
        )
        print("    source          positions   tokens   on qa_hot (weighted)   on bg_hot (weighted)")
        sources = {"background": bg_stats[idx]}
        sources.update({f"{c}/{n}": st[idx] for (c, n), st in role_final.items()})
        layer_rows = {}
        for name, st in sources.items():
            rows = bucket_shares(
                torch.cat([chunk[0] for chunk in st["ids"]]), torch.cat([chunk[0] for chunk in st["w"]]),
                torch.cat(st["pos"]), masks,
            )
            layer_rows[name] = rows
            for r in rows:
                print(
                    f"    {name:14s}  {r['positions']:>9s}  {r['tokens']:7d}   {r['qa_hot']:6.1%} ({r['qa_hot_weighted']:6.1%})"
                    f"        {r['bg_hot']:6.1%} ({r['bg_hot_weighted']:6.1%})"
                )
        report["position"][layer] = {"hot_overlap": overlap, "background_accesses_on_qa_hot": bg_on_qa_hot, "rows": layer_rows}

    # ---- section 10: query / sub-key geometry and two routing interventions ----
    facts_set = role_sets["facts"]
    calib = sets["probe"] + sets["nq"]  # unwritten questions: BatchNorm statistics never see the written facts

    def routing_sources(want_q: bool) -> dict:
        return {
            "background": background_stats(model, mounted, bg_batches, device, queries=want_q),
            "bare/facts": forward_stats(model, mounted, tok, device, facts_set, queries=want_q),
            "5shot/facts": forward_stats(model, mounted, tok, device, facts_set, fewshot=fewshot, queries=want_q),
        }

    base_src = routing_sources(True)
    calib_raw = {
        c: forward_stats(model, mounted, tok, device, calib, fewshot=shots, queries=True) for c, shots in contexts.items()
    }
    report["geometry"] = {}
    saved = {}
    for idx, wr in mounted.items():
        layer, mem = str(idx), wr.memory
        side = cfg.bank_grid_sides[0]
        bank = mem.banks[0]
        geo = {"queries": {}, "keys": {}, "usage_rank_corr": {}}
        print(f"\n[diagnose] layer {idx}: normalised queries by position (mean over heads)")
        print("    source          positions   tokens   cos     common   |q|")
        for name, st in base_src.items():
            rows = query_geometry(torch.cat(st[idx]["q"]), torch.cat(st[idx]["pos"]))
            geo["queries"][name] = rows
            for r in rows:
                print(f"    {name:14s}  {r['positions']:>9s}  {r['tokens']:7d}   {r['cos']:.3f}   {r['common']:.3f}   {r['norm']:.2f}")
        # usage of each sub-key on 5shot/facts (softmax-weighted), per head
        st = base_src["5shot/facts"][idx]
        ids0 = torch.cat([chunk[0] for chunk in st["ids"]])[..., : mem.k]
        w0 = torch.cat([chunk[0] for chunk in st["w"]])[..., : mem.k].double()
        in_bank = ids0 < side * side
        q_mean = torch.cat(st["q"]).double().mean(0)  # [h, d_q]
        q1m, q2m = q_mean.chunk(2, dim=-1)
        print("    sub-keys (chain step 0, mean over heads); usage = softmax-weighted, on 5shot/facts")
        print("    table   norm min/median/max      effective rank   corr(usage, norm)   corr(usage, score under mean query)")
        for tname, table, qm, axis in (("keys1", bank.keys1[0], q1m, "row"), ("keys2", bank.keys2[0], q2m, "col")):
            tbl = table.detach().float().cpu()
            kg = key_geometry(tbl)
            c_norm, c_score = [], []
            for h in range(tbl.shape[0]):
                sel = ids0[:, h][in_bank[:, h]]
                part = sel // side if axis == "row" else sel % side
                usage = torch.bincount(part.reshape(-1), weights=w0[:, h][in_bank[:, h]].reshape(-1), minlength=side)
                c_norm.append(spearman(usage, tbl[h].norm(dim=-1)))
                c_score.append(spearman(usage, tbl[h].double() @ qm[h]))
            kg["corr_usage_norm"] = sum(c_norm) / len(c_norm)
            kg["corr_usage_mean_query_score"] = sum(c_score) / len(c_score)
            geo["keys"][tname] = kg
            print(
                f"    {tname}   {kg['norm_min']:.3f} / {kg['norm_median']:.3f} / {kg['norm_max']:.3f}     "
                f"{kg['effective_rank']:6.1f} of {kg['max_rank']}       {kg['corr_usage_norm']:+.3f}              {kg['corr_usage_mean_query_score']:+.3f}"
            )
        report["geometry"][layer] = geo
        bn = getattr(mem.query_norms[0], "norm", None)
        is_bn = isinstance(bn, torch.nn.BatchNorm1d)
        raw = torch.cat([torch.cat(calib_raw[c][idx]["raw"]) for c in contexts]).double()
        saved[idx] = {
            "keys1": bank.keys1.detach().clone(), "keys2": bank.keys2.detach().clone(),
            "mean": bn.running_mean.clone() if is_bn else None, "var": bn.running_var.clone() if is_bn else None,
            "new_mean": raw.mean(0), "new_var": raw.var(0, unbiased=False), "is_bn": is_bn, "calib_tokens": raw.shape[0],
        }

    # texts the K-Means keys and the mixed BatchNorm statistics are fitted on: background chunks
    # after the ones measured above, plus the unwritten calibration questions
    more = TokenStream(protocol["background_val"], tok, cfg.seq_len, cfg.micro_batch_size, cycle=False).take(2 * args.bg_batches)
    fit_bg = more[args.bg_batches :]
    if not fit_bg:
        print("[diagnose] background_val has no chunks beyond the measured ones: fitting on QA text only")
    for idx in mounted:
        if fit_bg:
            bg_raw = torch.cat(background_stats(model, mounted, fit_bg, device, queries=True)[idx]["raw"]).double()
            mix = torch.cat([bg_raw, torch.cat([torch.cat(calib_raw[c][idx]["raw"]) for c in contexts]).double()])
        else:
            mix = torch.cat([torch.cat(calib_raw[c][idx]["raw"]) for c in contexts]).double()
        saved[idx]["mix_mean"], saved[idx]["mix_var"], saved[idx]["mix_tokens"] = mix.mean(0), mix.var(0, unbiased=False), mix.shape[0]

    def fit_queries(idx) -> torch.Tensor:
        """Normalised queries [N, h, d_q] of the fitting texts under the BatchNorm state now in place."""
        parts = [torch.cat(forward_stats(model, mounted, tok, device, calib, fewshot=sh, queries=True)[idx]["q"]) for sh in contexts.values()]
        if fit_bg:
            parts.append(torch.cat(background_stats(model, mounted, fit_bg, device, queries=True)[idx]["q"]))
        return torch.cat(parts)

    def apply(bn_mode: str, key_mode: str) -> None:
        with torch.no_grad():
            for idx, wr in mounted.items():
                mem, sv = wr.memory, saved[idx]
                bank = mem.banks[0]
                bank.keys1.copy_(sv["keys1"])
                bank.keys2.copy_(sv["keys2"])
                if sv["is_bn"]:
                    bn = mem.query_norms[0].norm
                    mean = {"as is": sv["mean"], "qa": sv["new_mean"], "mix": sv["mix_mean"]}[bn_mode]
                    var = {"as is": sv["var"], "qa": sv["new_var"], "mix": sv["mix_var"]}[bn_mode]
                    bn.running_mean.copy_(mean.to(bn.running_mean))
                    bn.running_var.copy_(var.to(bn.running_var))
                if key_mode == "unit":  # same norm for every sub-key; the mean norm keeps the softmax temperature comparable
                    for p in (bank.keys1, bank.keys2):
                        p.copy_(torch.nn.functional.normalize(p, dim=-1) * p.norm(dim=-1).mean())
            if key_mode == "kmeans":  # needs the BatchNorm state above in place for every layer first
                for idx, wr in mounted.items():
                    bank = wr.memory.banks[0]
                    q = fit_queries(idx)
                    q1, q2 = q.chunk(2, dim=-1)
                    for p, half in ((bank.keys1, q1), (bank.keys2, q2)):
                        scale = p.norm(dim=-1).mean()
                        for h in range(half.shape[1]):
                            cent = spherical_kmeans(half[:, h], p.shape[2], seed=cfg.seed + h)
                            p[0, h].copy_(cent.to(p) * scale)  # centroids are fitted on the CPU

    any_bn = any(sv["is_bn"] for sv in saved.values())
    variants = [("as is", "as is", "as is"), ("unit sub-keys", "as is", "unit")]
    if any_bn:
        variants += [("BN re-estimated on QA", "qa", "as is"), ("both", "qa", "unit"), ("BN re-estimated on mix", "mix", "as is")]
    else:
        print("[diagnose] query norm is not BatchNorm: the re-estimation variants are skipped")
    variants.append(("K-Means sub-keys", "as is", "kmeans"))
    if any_bn:
        variants.append(("K-Means + BN mix", "mix", "kmeans"))
    interventions = []
    first = next(iter(mounted))
    print(
        f"\n[diagnose] routing interventions (layer {first}; BatchNorm 'QA' statistics from {saved[first]['calib_tokens']} probe + NQ tokens,"
        f" 'mix' from {saved[first]['mix_tokens']} tokens; K-Means fitted on the same mix)"
    )
    print("    variant                 source            slots eff share   top1%   w.top1%   rows eff   cols eff")
    side = cfg.bank_grid_sides[0]
    write_roles = torch.tensor([ROLES.index(r) for r in ("question", "a_tag", "answer")])
    try:
        for name, bn_mode, key_mode in variants:
            apply(bn_mode, key_mode)
            src = base_src if (bn_mode, key_mode) == ("as is", "as is") else routing_sources(False)
            measured = {}
            for sname, st in src.items():
                e = st[first]
                measured[sname] = (torch.cat([chunk[0] for chunk in e["ids"]]), torch.cat([chunk[0] for chunk in e["w"]]))
            e = src["5shot/facts"][first]
            keep = torch.isin(torch.cat(e["roles"]), write_roles)
            measured["5shot/facts q+a"] = (measured["5shot/facts"][0][keep], measured["5shot/facts"][1][keep])
            for sname, (ids_m, w_m) in measured.items():
                g = grid_usage(ids_m, side, 0, w_m)
                interventions.append({
                    "variant": name, "source": sname, "tokens": int(ids_m.shape[0]),
                    "slots_effective_share": g["slots"]["effective"] / g["slots"]["n"],
                    "top1pct": g["slots"]["top1pct_share"], "top1pct_weighted": g["slots_weighted"]["top1pct_share"],
                    "rows_effective": g["rows"]["effective"], "cols_effective": g["cols"]["effective"],
                })
                r = interventions[-1]
                print(
                    f"    {name:22s}  {sname:16s}  {r['slots_effective_share']:8.2%}        {r['top1pct']:6.1%}  {r['top1pct_weighted']:6.1%}"
                    f"    {r['rows_effective']:6.1f}     {r['cols_effective']:6.1f}"
                )
    finally:
        apply("as is", "as is")
    report["interventions"] = interventions

    # ---- section 5: prompt transfer ----
    if args.transfer:
        probe_all = protocol["triviaqa_probe"]
        probe_eval = [probe_all[i] for i in spread(len(probe_all), args.eval_n)]
        variants = {
            "std_5shot": fewshot,
            "reversed_5shot": fewshot[::-1],
            "2shot": fewshot[:2],
            "0shot": [],
        }
        scores = {}
        for alpha in (0.0, 1.0):
            load_memory_state_dict(mounted, interpolate(init, final, alpha))
            for name, shots in variants.items():
                f = eval_qa(model, tok, device, facts_eval, shots, cfg, limit=len(facts_eval))["f1"]
                pr = eval_qa(model, tok, device, probe_eval, shots, cfg, limit=len(probe_eval))["f1"]
                scores[(name, alpha)] = (f, pr)
        print("\n[diagnose] prompt transfer (written facts vs unwritten probe; alpha 0 = warm-up, 1 = final)")
        print("    prompt           facts a0  facts a1  d_facts   probe a0  probe a1  d_probe   net(d_facts - d_probe)")
        transfer = []
        for name in variants:
            (f0, p0), (f1, p1) = scores[(name, 0.0)], scores[(name, 1.0)]
            net = (f1 - f0) - (p1 - p0)
            transfer.append({"prompt": name, "facts_a0": f0, "facts_a1": f1, "probe_a0": p0, "probe_a1": p1, "net": net})
            print(f"    {name:15s}  {f0:8.2f}  {f1:8.2f}  {f1 - f0:+7.2f}   {p0:8.2f}  {p1:8.2f}  {p1 - p0:+7.2f}   {net:+8.2f}")
        report["transfer"] = transfer

    out = Path(args.out) if args.out else ROOT / "results" / ("diagnose_dry_run.jsonl" if args.dry_run else "diagnose.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **report}, ensure_ascii=False) + "\n")
    print(f"\n[diagnose] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
