"""Stage 3 (spec/come_spec_v3.md §4.2): write the fixed TriviaQA fact stream
into the warmed-up model with one update method, and track learning
(TriviaQA-new F1) against forgetting (NQ F1, GSM8K NLL).

    python scripts/continual_update.py --method sparse_memory --dry-run
    python scripts/continual_update.py --method full_ft
    python scripts/continual_update.py --method lora
    python scripts/continual_update.py --method sparse_memory

One pass over the stream, no replay unless `replay_batches_per_step > 0` (Plan B: background
language-modelling batches are added to every optimisation step). The backbone is always loaded in
float32 here so full_ft / lora do not lose small updates to bf16 rounding;
the "before" numbers are re-measured in this script under the same dtype.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from backbone import load_backbone
from continual import (
    EDIT_METHODS,
    SPARSE_METHODS,
    UPDATE_METHODS,
    segment_edges,
    segment_of,
    snapshot_params,
    subtract_segment_delta,
    build_optimizer,
    background_document_frequency,
    batch_slot_counts,
    fact_loss,
    make_fact_batch,
    mask_slot_gradients,
    mixed_shots,
    replay_backward,
    make_silence_hook,
    role_batch,
    ROUTER_PARAM_SUFFIXES,
    grad_norm_scores,
    router_param_names,
    select_edit_atoms,
    register_programs,
    program_stats,
    set_program_gate,
    setup_method,
    silenced_prompt_tokens,
    stream_document_frequency,
    tfidf_top_slots,
    write_position_mask,
)
from data import TokenStream, sha256_file
from edit_journal import EditJournal
from evaluate import eval_all, eval_qa, paired_bootstrap_ci
from parallel_mount import load_memory_state_dict, memory_state_dict, mount_memory
from runlog import ROOT, base_parser, build_config, load_data, write_result


def measure(model, tok, device, protocol, cfg, limit=None, new_idx=None) -> dict:
    """Forgetting probes (NQ / TriviaQA-probe / GSM8K, capped at `limit`)
    plus the written-fact set: all of triviaqa_new, or just `new_idx`."""
    t0 = time.time()
    m = eval_all(model, tok, device, protocol, cfg, limit, per_example=True)
    facts = protocol["triviaqa_new"]
    if new_idx is not None:
        facts = [facts[i] for i in new_idx]
    m["triviaqa_new"] = eval_qa(
        model, tok, device, facts, protocol["fewshot"][: cfg.n_fewshot], cfg,
        limit=len(facts) if new_idx is not None else None, per_example=True,
    )
    m["eval_seconds"] = round(time.time() - t0, 1)
    return m


def spread(n_pool: int, n_pick) -> list:
    """Up to `n_pick` indices evenly spaced over range(n_pool): covers the
    earliest and the most recent facts alike."""
    if n_pick is None or n_pick >= n_pool:
        return list(range(n_pool))
    return sorted({(i * n_pool) // n_pick for i in range(n_pick)})


def mean(xs) -> float:
    return sum(xs) / max(len(xs), 1)


def before_cache_path(ckpt_path: Path, protocol, cfg) -> Path:
    """The pre-write numbers depend only on the checkpoint, the frozen data
    and the eval settings -- identical for every method and every lr in a
    sweep, so they are measured once and reused."""
    h = hashlib.sha256()
    h.update(sha256_file(ckpt_path).encode())
    key = {
        "version": 4,  # 4: answers stop at any newline token (tok / timing change, F1 must not)
        "files": {k: v["sha256"] for k, v in protocol["_manifest"]["files"].items()},
        "backbone": cfg.backbone_name,
        "dtype": cfg.backbone_dtype,
        "n_fewshot": cfg.n_fewshot,
        "max_new_tokens": cfg.max_new_tokens,
        "eval_batch_size": cfg.eval_batch_size,
        "eval_limit": cfg.eval_limit,
        "eval_limit_intermediate": cfg.eval_limit_intermediate,
        # these change what the frozen router sees, hence the pre-write numbers themselves
        "routing_window": cfg.routing_window,
        "window_fusion_alpha": cfg.window_fusion_alpha,
        "inner_residual": cfg.inner_residual,
        "router_sharing": cfg.router_sharing,
    }
    h.update(json.dumps(key, sort_keys=True).encode())
    return ROOT / "results" / f"before_cache_{h.hexdigest()[:16]}.json"


def line(tag: str, m: dict) -> str:
    return (
        f"{tag} new F1={m['triviaqa_new']['f1']:.2f} NQ F1={m['nq']['f1']:.2f} "
        f"probe F1={m['triviaqa']['f1']:.2f} GSM8K NLL={m['gsm8k']['nll']:.4f}"
    )


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--method", required=True, choices=UPDATE_METHODS)
    parser.add_argument("--init-checkpoint", default=None, help="stage 2 warm-up checkpoint")
    parser.add_argument("--no-before-cache", action="store_true", help="re-measure the pre-write metrics")
    parser.add_argument("--tag", default=None, help="suffix for the result run_id, e.g. lr3e-5 in a sweep")
    parser.add_argument(
        "--save-branch", action="store_true",
        help="save the final memory-branch weights to checkpoints/<run_id>_final.pt (input of scripts/diagnose_branch.py)",
    )
    parser.add_argument(
        "--skip-segment", type=int, choices=range(4), default=None,
        help="revocation reference: never write the facts of this stream quarter (the other batches are unchanged)",
    )
    parser.add_argument(
        "--revoke-segment", type=int, choices=range(4), default=None,
        help="after the full stream, subtract that quarter's own weight change and measure again (second record, run_id + _revoked)",
    )
    args = parser.parse_args()
    assert args.skip_segment is None or args.revoke_segment is None, "use --skip-segment and --revoke-segment in separate runs"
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

    sub = cfg.eval_limit_intermediate  # None -> every point uses the full sets
    cache = None
    if args.dry_run:
        print("[stage3] dry-run: fresh zero branch, no warm-up checkpoint")
    else:
        ckpt_path = Path(args.init_checkpoint or ROOT / "checkpoints" / f"{cfg.run_id}_warmup.pt")
        assert ckpt_path.exists(), f"{ckpt_path} not found -- run scripts/mount_and_warmup.py first"
        load_memory_state_dict(mounted, torch.load(ckpt_path, map_location=device)["memory"])
        print(f"[stage3] loaded the starting branch from {ckpt_path}")
        cache = before_cache_path(ckpt_path, protocol, cfg)

    if cache is not None and cache.exists() and not args.no_before_cache:
        cached = json.loads(cache.read_text(encoding="utf-8"))
        before, before_sub = cached["before"], cached["before_sub"]
        print(f"[stage3] reusing pre-write metrics from {cache.name}")
    else:
        before = measure(model, tok, device, protocol, cfg)
        before_sub = eval_all(model, tok, device, protocol, cfg, sub) if sub is not None else before
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"before": before, "before_sub": before_sub}), encoding="utf-8")
    print(line(f"[stage3:{args.method}] before ", before) + f" ({before['eval_seconds']}s)")

    df, n_bg = None, 0
    if args.method in SPARSE_METHODS or (
        args.method in EDIT_METHODS and cfg.edit_select_rule == "tfidf"
    ):
        if cfg.sparse_df_source == "stream":
            df, n_bg = stream_document_frequency(
                model, mounted, tok, protocol["triviaqa_new"], cfg.fact_batch_size, device
            )
            print(f"[stage3:{args.method}] document frequency over the {n_bg} fact batches of the stream")
        else:
            bg_batches = TokenStream(
                protocol["background_train"], tok, cfg.seq_len, cfg.micro_batch_size, cycle=False
            ).take(cfg.tfidf_background_batches)
            n_bg = len(bg_batches)
            df = background_document_frequency(model, mounted, bg_batches, device)
            print(f"[stage3:{args.method}] background document frequency over {n_bg} batches")

    if args.method == "recombo_chain":
        # v4: the program entries are created per write batch, and the trainable
        # parameter list changes with them, so the optimizer is built inside the loop.
        params, opt = [], None
        n_trainable = 0
        set_program_gate(mounted, "open" if cfg.program_gate_mode == "open" else "strict")
        print(
            f"[stage3:{args.method}] v4 ReCo-PEER: freeze_micro_experts={cfg.freeze_micro_experts} "
            f"C={cfg.chain_depth} k={cfg.program_k_per_step} pool={cfg.program_candidate_pool} "
            f"mode={cfg.reordering_mode} tau={cfg.program_routing_threshold} "
            f"granularity={cfg.program_granularity} step_scalars={cfg.allow_step_scalars} "
            f"gate={cfg.program_gate_mode}"
        )
    else:
        params, opt = setup_method(model, mounted, cfg, args.method)
        n_trainable = sum(p.numel() for p in params)
        print(f"[stage3:{args.method}] trainable params={n_trainable / 1e6:.2f}M")
    journals = {idx: EditJournal() for idx in mounted} if args.method in EDIT_METHODS else {}
    if journals:
        print(
            f"[stage3:{args.method}] sparse atom edits: budget={cfg.edit_top_atoms} atoms/segment, "
            f"select={cfg.edit_select_rule}, exclude_previous={cfg.edit_exclude_previous}, "
            f"journal={cfg.journal_mode}, revoke={cfg.revoke_mode}, lr={cfg.update_lr_experts}"
        )

    facts = protocol["triviaqa_new"]
    write_shots = protocol["fewshot"][: cfg.n_fewshot] if cfg.write_fewshot else None
    if cfg.write_positions == "qa_gated":
        # the QA evaluations of this run read the way the branch was written: silent on the prompt prefix
        model.pre_generate_hook = make_silence_hook(mounted, silenced_prompt_tokens(tok, protocol["fewshot"][: cfg.n_fewshot]))
    fact_edges = segment_edges(len(facts), cfg.fact_batch_size)
    if args.revoke_segment is not None:
        assert fact_edges[args.revoke_segment] < fact_edges[args.revoke_segment + 1], "empty segment"
    assert not (cfg.replay_batches_per_step and args.method in SPARSE_METHODS), "replay is not defined for the sparse methods"
    replay_iter = None
    if cfg.replay_batches_per_step:
        replay_iter = iter(TokenStream(protocol["background_train"], tok, cfg.seq_len, cfg.replay_batch_size, cycle=True))
        print(f"[stage3:{args.method}] replay: {cfg.replay_batches_per_step} background batch(es) of {cfg.replay_batch_size}x{cfg.seq_len} per step, weight {cfg.replay_weight}")
    cost = {"fact_tokens": 0, "replay_tokens": 0, "optimizer_steps": 0, "train_seconds": 0.0, "peak_cuda_mem_gb": None}
    snap_a = snap_b = None
    touched = {idx: torch.zeros(w.memory.total_experts, dtype=torch.bool) for idx, w in mounted.items()}
    curve, next_eval, t0 = [], cfg.eval_every_facts, time.time()

    before_pe = before["triviaqa_new"]["per_example_f1"]

    def record(facts_seen: int, last_loss: float, final: bool) -> dict:
        # Mid-stream: forgetting probes on a fixed subset (vs the pre-write
        # numbers on that subset) and the written-fact F1 on facts ALREADY
        # SEEN only -- unseen facts behave like the probe set and would
        # otherwise drag "new F1" down for reasons unrelated to learning.
        # Final point: everything, in full.
        limit = None if final else sub
        ref = before if limit is None else before_sub
        new_idx = None if final else spread(min(facts_seen, len(before_pe)), sub)
        m = measure(model, tok, device, protocol, cfg, limit, new_idx)
        pe = m["triviaqa_new"].pop("per_example_f1")
        for key in ("nq", "triviaqa"):  # keep raw samples for the written facts only
            m[key].pop("samples", None)
        per_ex = {k: m[k].pop("per_example_f1", None) for k in ("nq", "triviaqa")}
        idx = new_idx if new_idx is not None else list(range(len(pe)))
        ref_new = mean([before_pe[i] for i in idx])
        nq0 = ref["nq"]["f1"]
        point = {
            "facts_seen": facts_seen,
            "full_eval": limit is None,
            "last_loss": last_loss,
            "new_f1": m["triviaqa_new"]["f1"],
            "new_f1_before_same_facts": ref_new,
            "new_f1_gain": m["triviaqa_new"]["f1"] - ref_new,
            "new_facts_evaluated": len(idx),
            "new_stopped_pct": m["triviaqa_new"]["stopped_pct"],
            "new_gen_tokens_mean": m["triviaqa_new"]["gen_tokens_mean"],
            "nq_f1": m["nq"]["f1"],
            "nq_drop_pct": 100.0 * (nq0 - m["nq"]["f1"]) / nq0 if nq0 > 0 else None,
            "probe_f1": m["triviaqa"]["f1"],
            "gsm8k_nll": m["gsm8k"]["nll"],
            "elapsed_s": round(time.time() - t0, 1),
            "metrics": m,
        }
        if final:
            # retention along the stream: gain on each quarter of the facts, in
            # write order. Early quarters far below late ones = the method
            # overwrote what it had just learned.
            q = max(len(pe) // 4, 1)
            point["new_f1_gain_by_stream_quarter"] = [
                mean(pe[a : a + q]) - mean(before_pe[a : a + q]) for a in range(0, q * 4, q) if a < len(pe)
            ]
            # the gain itself, paired question by question over all written facts
            point["new_f1_gain_ci"] = paired_bootstrap_ci(before_pe, pe)
            # gain per stream segment (batch-aligned quarters) and the raw per-fact F1, for revoke_report.py
            point["new_f1_per_fact"] = pe
            point["gain_by_segment"] = [
                paired_bootstrap_ci(before_pe[a:b], pe[a:b]) if b > a else None
                for a, b in zip(fact_edges[:-1], fact_edges[1:])
            ]
            # forgetting probes, paired question by question against the pre-write run
            point["per_example"] = per_ex
            for key in ("nq", "triviaqa"):
                b_pe = before[key].get("per_example_f1")
                point[f"{key}_f1_delta_ci"] = (
                    paired_bootstrap_ci(b_pe, per_ex[key]) if b_pe is not None and per_ex[key] is not None else None
                )
        curve.append(point)
        scope = "full" if limit is None else f"{len(idx)} seen facts, first {limit}/probe set"
        print(
            line(f"[stage3:{args.method}] facts={facts_seen}", m)
            + f" gain={point['new_f1_gain']:+.2f} stop={point['new_stopped_pct']:.0f}% tok={point['new_gen_tokens_mean']:.1f} [{scope}, {m['eval_seconds']}s]"
        )
        first = (m["triviaqa_new"].get("samples") or [None])[0]
        if first is not None:
            print(f"[stage3:{args.method}]   sample raw={first['raw']!a} ids={first['ids']}")
        if final:
            quarters = " ".join(f"{g:+.1f}" for g in point["new_f1_gain_by_stream_quarter"])
            print(f"[stage3:{args.method}] new-fact gain by stream quarter (early -> late): {quarters}")
            segs = " ".join("n/a" if g is None else f"{g['mean']:+.1f}" for g in point["gain_by_segment"])
            print(f"[stage3:{args.method}] gain by write segment {fact_edges} (early -> late): {segs}")
            gci = point["new_f1_gain_ci"]
            print(
                f"[stage3:{args.method}] written-fact gain (paired, 95% CI): "
                f"{gci['mean']:+.2f} [{gci['lo']:+.2f}, {gci['hi']:+.2f}] over {gci['n']} facts"
            )
            for key, label in (("nq", "NQ"), ("triviaqa", "probe")):
                ci = point[f"{key}_f1_delta_ci"]
                if ci is not None:
                    print(
                        f"[stage3:{args.method}] {label} F1 change (paired, 95% CI): "
                        f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] over {ci['n']} questions"
                    )
        return point

    selection_cache = {}  # edit_selection_scope="per_segment"
    for start in range(0, len(facts), cfg.fact_batch_size):
        seg = segment_of(start, fact_edges)
        if args.revoke_segment is not None and args.method != "recombo_chain":
            if start == fact_edges[args.revoke_segment] and snap_a is None:
                snap_a = snapshot_params(params)  # weights just before the segment
            if start == fact_edges[args.revoke_segment + 1] and snap_b is None:
                snap_b = snapshot_params(params)  # weights just after it
        if args.skip_segment == seg:
            continue  # the reference run never writes this segment
        fact_chunk = facts[start : start + cfg.fact_batch_size]
        per_fact = mixed_shots(write_shots, start, len(fact_chunk)) if cfg.write_shots_mix else None
        batch = make_fact_batch(tok, fact_chunk, device, write_shots, per_fact)
        roles = (
            role_batch(tok, fact_chunk, write_shots, per_fact)
            if cfg.write_positions in ("qa", "qa_gated") or args.method == "recombo_chain"
            else None
        )
        if cfg.write_positions in ("qa", "qa_gated"):
            mask = write_position_mask(roles).to(device)
            for w in mounted.values():
                if cfg.write_positions == "qa":
                    w.grad_mask = mask
                else:
                    w.read_mask = mask.float()
        if args.method == "recombo_chain":
            # one entry per batch (or per fact): the address and the frozen candidate pool
            # come from this batch, then only the chain order is learnt below
            new_entries = register_programs(model, mounted, cfg, batch, roles=roles, segment_id=seg)
            params, opt = setup_method(model, mounted, cfg, args.method)
            if start == 0:
                n_trainable = sum(p.numel() for p in params)
                print(f"[stage3:{args.method}] trainable params per entry={n_trainable / 1e3:.1f}K")
            if start % (cfg.fact_batch_size * 50) == 0:
                first = new_entries[0] if new_entries else {}
                print(
                    f"[stage3:{args.method}] facts={start} programs/entry: {len(new_entries)} "
                    f"write s_max={first.get('s_max_write_mean', float('nan')):.3f} "
                    f"gate={first.get('gate_at_write_mean', float('nan')):.3f} "
                    f"below tau={first.get('below_tau_frac', 0.0) * 100:.0f}%"
                )
        if args.method == "sparse_adam":
            opt = build_optimizer(params, cfg, args.method)  # no Adam state carried across batches
        edit_snap = edit_sel = None
        router_snap = {}
        if args.method in EDIT_METHODS:
            edited = {idx: j.edited_ids for idx, j in journals.items()} if cfg.edit_exclude_previous else None
            tfidf_sel = grad_sel = None
            if cfg.edit_select_rule == "grad":
                # rank atoms by the write loss' own gradient (spec §6); this pass is
                # discarded, the real write steps start below from a zeroed grad
                opt.zero_grad(set_to_none=True)
                fact_loss(model, batch).backward()
                grad_sel = grad_norm_scores(mounted)
                opt.zero_grad(set_to_none=True)
            if cfg.edit_select_rule == "tfidf":
                # K5a's rule: the rarest-in-the-background slots this batch actually touches
                with torch.no_grad():
                    model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                tfidf_sel = {}
                for idx, w in mounted.items():
                    counts = batch_slot_counts(w, batch["attention_mask"])
                    tfidf_sel[idx] = tfidf_top_slots(
                        counts, df[idx], n_bg, cfg.sparse_top_t, positive_only=False
                    )
            if cfg.edit_selection_scope == "per_segment" and seg in selection_cache:
                edit_sel = selection_cache[seg]  # one selection per quarter, reused by its batches
                if cfg.journal_mode == "nonzero_rows":
                    edit_snap = {
                        idx: journals[idx].snapshot(mounted[idx].memory, edit_sel[idx])
                        for idx in edit_sel
                    }
            else:
                edit_sel = select_edit_atoms(
                    model, mounted, cfg, batch, roles=roles, edited_ids=edited,
                    slots=tfidf_sel, scores=grad_sel,
                )
                if cfg.edit_selection_scope == "per_segment":
                    selection_cache[seg] = edit_sel
            if cfg.journal_mode == "nonzero_rows":
                edit_snap = {idx: journals[idx].snapshot(mounted[idx].memory, edit_sel[idx]) for idx in edit_sel}
            if cfg.edit_scope == "atoms+router":
                # the router is a handful of small tensors; save them whole
                router_snap = {
                    idx: [
                        journals[idx].snapshot_tensor(mounted[idx].memory, n)
                        for n in router_param_names(mounted[idx].memory)
                    ]
                    for idx in mounted
                }
            if start % (cfg.fact_batch_size * 50) == 0:
                print(
                    f"[stage3:{args.method}] facts={start} atoms selected per layer: "
                    f"{ {str(k): int(v.numel()) for k, v in edit_sel.items()} }"
                )
        slots = {}
        loss_val = float("nan")
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t_batch = time.perf_counter()
        for step in range(cfg.update_steps_per_batch):
            opt.zero_grad(set_to_none=True)
            loss = fact_loss(model, batch)
            if args.method in SPARSE_METHODS and step == 0:
                # slots are chosen once per batch, from its first forward
                for idx, w in mounted.items():
                    counts = batch_slot_counts(w, batch["attention_mask"])
                    slots[idx] = tfidf_top_slots(
                        counts, df[idx], n_bg, cfg.sparse_top_t, positive_only=args.method == "sparse_adam"
                    )
                    touched[idx][slots[idx]] = True
            loss.backward()
            loss_val = loss.item()
            assert math.isfinite(loss_val), f"non-finite loss at fact {start}"
            cost["fact_tokens"] += int(batch["attention_mask"].sum())
            cost["optimizer_steps"] += 1
            if replay_iter is not None:
                cost["replay_tokens"] += replay_backward(
                    model, mounted, replay_iter, cfg.replay_batches_per_step, cfg.replay_weight, device
                )
            if args.method in SPARSE_METHODS:
                for idx, w in mounted.items():
                    mask_slot_gradients(w, slots[idx])
            elif args.method in EDIT_METHODS:
                for idx, w in mounted.items():
                    mask_slot_gradients(w, edit_sel[idx])
            else:
                torch.nn.utils.clip_grad_norm_(params, cfg.clip_grad)
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
            cost["peak_cuda_mem_gb"] = max(cost["peak_cuda_mem_gb"] or 0.0, round(peak, 2))
        if args.method in EDIT_METHODS:
            for idx, w in mounted.items():
                touched[idx][edit_sel[idx]] = True
                if cfg.journal_mode != "nonzero_rows":
                    continue
                if cfg.edit_scope == "atoms+router":
                    for snap in router_snap[idx]:
                        journals[idx].commit_tensor(seg, w.memory, snap)
                edit = journals[idx].commit(seg, w.memory, edit_snap[idx],
                                            n_facts=len(fact_chunk),
                                            n_positions=int(batch["attention_mask"].sum()))
                # `commit` returns the segment's merged record, so summing n_atoms here
                # would count the whole segment again on every batch. Selected volume and
                # stored volume are reported separately after the loop instead.
                cost["edit_selected"] = cost.get("edit_selected", 0) + sum(
                    int(v.numel()) for v in edit_sel.values()
                )
                cost["edit_bytes"] = cost.get("edit_bytes", 0) + sum(
                    int(r["down"].numel() + r["up"].numel()) * 4
                    for r in edit.rows
                    if r.get("kind") != "param"
                ) + sum(int(r["before"].numel()) * 4 for r in edit.rows if r.get("kind") == "param")
            print(
                f"[stage3:{args.method}] segment {seg} journal: "
                f"{ {str(i): journals[i].edits[seg].n_atoms if seg in journals[i].edits else 0 for i in journals} } atoms"
            )
        cost["train_seconds"] += time.perf_counter() - t_batch
        for w in mounted.values():
            w.grad_mask = None  # evaluation and the next batch start unmasked
            w.read_mask = None

        seen = min(start + cfg.fact_batch_size, len(facts))
        if seen >= next_eval and seen < len(facts):
            record(seen, loss_val, final=False)
            next_eval += cfg.eval_every_facts

    if args.revoke_segment is not None and snap_b is None and args.method != "recombo_chain":
        snap_b = snapshot_params(params)  # the revoked segment was the last one
    final = record(len(facts), loss_val, final=True)
    slots_touched = (
        {str(k): int(v.sum()) for k, v in touched.items()}
        if args.method in SPARSE_METHODS or args.method in EDIT_METHODS else None
    )
    if slots_touched:
        print(f"[stage3:{args.method}] distinct slots ever updated: {slots_touched}")

    run_id = f"{cfg.run_id}_{args.method}" + (f"_{args.tag}" if args.tag else "")
    if args.save_branch:
        out = ROOT / "checkpoints" / (f"dry_run_{run_id}_final.pt" if args.dry_run else f"{run_id}_final.pt")
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"memory": memory_state_dict(mounted), "run_id": run_id, "config": cfg.to_dict()}, out)
        print(f"[stage3] saved final branch to {out}")

    def result(rid: str, fin: dict, crv: list, extra: dict) -> dict:
        return {
            "stage": "stage3_continual",
            "run_id": rid,
            "method": args.method,
            "backbone": cfg.backbone_name,
            "dry_run": args.dry_run,
            "trainable_params": n_trainable,
            "cost": {**cost, "train_seconds": round(cost["train_seconds"], 1)},
            "before": before,
            "before_subset": before_sub if sub is not None else None,
            "final": {k: v for k, v in fin.items() if k != "metrics"},
            "curve": crv,
            "slots_touched": slots_touched,
            "program_stats": program_stats(mounted) if args.method == "recombo_chain" else None,
            "edit_journal": {str(idx): j.summary() for idx, j in journals.items()} if journals else None,
            "data_manifest": protocol["_manifest"]["files"],
            "config": cfg.to_dict(),
            "segments": {"edges": fact_edges, "skip": args.skip_segment, "revoke": args.revoke_segment, **extra},
        }

    if args.method in EDIT_METHODS:
        # Report what the journal actually stores (deduped rows), separately from the
        # per-batch selection volume: `commit` returns the merged segment record, so summing
        # its n_atoms per batch would count the whole segment again every time.
        stored = {str(idx): j.cost_bytes() for idx, j in journals.items()}
        cost["edit_journal"] = stored
        cost["edit_journal_atoms"] = sum(v["atoms"] for v in stored.values())
        cost["edit_journal_bytes"] = sum(v["bytes"] for v in stored.values())
        print(
            f"[stage3:{args.method}] journal stores {cost['edit_journal_atoms']} atom rows "
            f"({cost['edit_journal_bytes'] / 1e6:.1f} MB) vs {cost.get('edit_selected', 0)} selected "
            f"row-updates over the stream"
        )

    path = write_result(result(run_id, final, curve, {}), args.dry_run)
    print(f"[stage3] wrote {path}")

    if args.revoke_segment is not None:
        if args.method in EDIT_METHODS and cfg.revoke_mode == "journal":
            # v5-A: restore the rows the segment wrote (assignment, not subtraction)
            info = {str(idx): journals[idx].revoke(w.memory, args.revoke_segment) for idx, w in mounted.items()}
            exact = all(v["exact"] for v in info.values())
            print(
                f"[stage3:{args.method}] revoked segment {args.revoke_segment} by restoring the journal: "
                f"{ {k: v['atoms'] for k, v in info.items()} } atoms, bit-exact={exact}"
            )
        elif args.method == "recombo_chain":
            # v4: revocation is deletion, not weight subtraction -- the basis and every
            # other entry were never overwritten, so nothing needs to be undone
            set_program_gate(mounted, "strict")
            removed = {str(idx): w.memory.program_table.remove_program(args.revoke_segment)
                       for idx, w in mounted.items()}
            info = {"removed_entries": removed}
            print(
                f"[stage3:{args.method}] revoked segment {args.revoke_segment} by deleting its "
                f"program entries: {removed}"
            )
        else:
            if snap_b is None:
                snap_b = snapshot_params(params)  # the revoked segment was the last one
            info = subtract_segment_delta(params, snap_a, snap_b)
            print(
                f"[stage3:{args.method}] revoked segment {args.revoke_segment} by weight subtraction: "
                f"{info['nonzero']}/{info['numel']} elements differ, delta L2 {info['l2']:.4g}"
            )
        n_before = len(curve)
        revoked = record(len(facts), float("nan"), final=True)
        path = write_result(result(f"{run_id}_revoked", revoked, curve[n_before:], {"revoke_info": info}), args.dry_run)
        print(f"[stage3] wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
