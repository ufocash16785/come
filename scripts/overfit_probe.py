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

v4 (`--method recombo_chain`, spec/come_v4_recombination_spec.md §4 Test 1 and
Test 2): the micro-expert basis is frozen and the only trainable quantities are
the ordered chain programs of the layer's program table. Compare `chain_depth=1`
(an unordered set of experts) with `chain_depth=2` (the same experts composed in
order), and `allow_step_scalars=false` (pure recombination) with `true`.

    python scripts/overfit_probe.py --method memory_adam --dry-run
    python scripts/overfit_probe.py --method memory_adam --override memory_adam_scope=values
    python scripts/overfit_probe.py --method lora --steps 100

    # v4 Test 1 (C=1 vs C=2, pure recombination vs step scalars)
    ./run.sh scripts/overfit_probe.py --method recombo_chain \
        --override enable_program_table=true --override freeze_micro_experts=true \
        --override chain_depth=1 --override allow_step_scalars=false
    # v4 Test 2 (learn the chain, then reverse its step order and measure again)
    ./run.sh scripts/overfit_probe.py --method recombo_chain ... --order-permutation reverse
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from backbone import load_backbone
from continual import (
    EDIT_METHODS,
    fact_loss,
    make_fact_batch,
    program_stats,
    register_programs,
    mask_slot_gradients,
    select_edit_atoms,
    role_batch,
    set_program_gate,
    setup_method,
)
from data import build_qa_prompt
from evaluate import eval_qa, paired_bootstrap_ci
from edit_journal import EditJournal
from parallel_mount import load_memory_state_dict, mount_memory
from runlog import ROOT, base_parser, build_config, load_data, write_result

METHODS = ("full_ft", "lora", "memory_adam", "backbone_ft", "recombo_chain", "sparse_edit")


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
    parser.add_argument("--tag", default=None, help="suffix for the result run_id, e.g. v4_3layers_c2")
    parser.add_argument(
        "--missing-layer-init", choices=("error", "copy"), default="error",
        help="what to do when mounting more layers than the warm-up checkpoint holds: refuse, or "
             "initialise the extra layers from --missing-layer-init-from (checkpoint stays read-only)",
    )
    parser.add_argument("--missing-layer-init-from", type=int, default=12)
    parser.add_argument("--n-facts", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument(
        "--order-permutation", choices=("none", "reverse", "shuffle"), default="none",
        help="v4 Test 2: after training, permute the learned chain's step order (same experts, "
             "same step weights) and measure again -- the causal check that the order is what works",
    )
    parser.add_argument(
        "--debug-revoke", action="store_true",
        help="diff the full state dict before the write and after the revocation (which tensors moved?)",
    )
    parser.add_argument(
        "--live-basis", action="store_true",
        help="fill the frozen basis' w_up with small noise before measuring, so a dry-run (which mounts "
             "a zero branch) can actually exercise the write; the starting point is re-measured afterwards",
    )
    parser.add_argument(
        "--gate-open", action="store_true",
        help="train with the program gate forced open (diagnostic: separates 'the chain cannot fit' "
             "from 'the threshold gate starves it'); the final numbers are always measured with the "
             "strict tau gate",
    )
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
        load_memory_state_dict(
            mounted,
            torch.load(ckpt, map_location=device)["memory"],
            copy_missing_from=args.missing_layer_init_from if args.missing_layer_init == "copy" else None,
        )

    if args.live_basis:
        # A freshly mounted branch has w_up = 0, so every frozen expert outputs exactly 0 and no
        # chain program can change anything: a dry-run would only check the plumbing. Filling the
        # basis makes the write measurable; the "before" numbers below are measured afterwards.
        with torch.no_grad():
            for w in mounted.values():
                for bank in w.memory.banks:
                    bank.w_up.weight.normal_(0.0, 0.02)
        print("[overfit] --live-basis: the frozen basis was seeded with N(0, 0.02) w_up before the "
              "baseline was measured (diagnostic only; real runs take w_up from the warm-up checkpoint)")

    fewshot = protocol["fewshot"][: cfg.n_fewshot]
    facts = protocol["triviaqa_new"][: args.n_facts]
    # write in the prompt form the evaluation reads (cfg.write_fewshot): for v4 this also decides
    # where the program's address key comes from, and an address taken from a prompt the eval never
    # uses is the most likely reason a program looks "learned but unreadable"
    write_shots = fewshot if cfg.write_fewshot else None
    write_batch = make_fact_batch(tok, facts, device, write_shots)
    in_eval_ctx = eval_context_batch(tok, facts, fewshot, device)
    control = protocol["triviaqa_new"][args.n_facts : 2 * args.n_facts]
    ctrl_ctx = eval_context_batch(tok, control, fewshot, device)

    def f1_of(fact_list) -> dict:
        return eval_qa(model, tok, device, fact_list, fewshot, cfg, limit=len(fact_list), per_example=True)

    def f1_now() -> dict:
        return f1_of(facts)

    before = f1_now()
    ctrl_before = f1_of(control)
    with torch.no_grad():
        ctx0 = fact_loss(model, in_eval_ctx).item()
        bare0 = fact_loss(model, write_batch).item()
        ctrl0 = fact_loss(model, ctrl_ctx).item()

    registered = None
    if args.method == "recombo_chain":
        assert cfg.enable_program_table, "recombo_chain needs --override enable_program_table=true"
        registered = register_programs(
            model, mounted, cfg, write_batch, roles=role_batch(tok, facts, write_shots), segment_id=0
        )
        for rec in registered:
            print(
                f"[overfit:recombo] layer {rec['layer']} entry {rec['entry']} registered: "
                f"pool={rec['pool_size']} experts, write-time s_max={rec['s_max_write_mean']:.3f} "
                f"(min {rec['s_max_write_min']:.3f}), gate={rec['gate_at_write_mean']:.3f}, "
                f"below tau={rec['below_tau_frac'] * 100:.0f}% of {rec['positions']} positions"
            )

    params, opt = setup_method(model, mounted, cfg, args.method)
    edit_sel = edit_snap = journals = None
    ref_logits = None
    if args.method in EDIT_METHODS:
        edit_sel = select_edit_atoms(model, mounted, cfg, write_batch,
                                     roles=role_batch(tok, facts, write_shots))
        journals = {idx: EditJournal() for idx in mounted}
        edit_snap = {idx: journals[idx].snapshot(mounted[idx].memory, edit_sel[idx]) for idx in edit_sel}
        with torch.no_grad():
            ref_logits = model(input_ids=write_batch["input_ids"],
                               attention_mask=write_batch["attention_mask"]).logits.clone()
        ref_state = (
            {k: v.detach().clone() for k, v in model.state_dict().items()} if args.debug_revoke else None
        )
        print(
            f"[overfit:sparse_edit] budget {cfg.edit_top_atoms}/segment, select={cfg.edit_select_rule}, "
            f"lr={cfg.update_lr_experts}; atoms selected "
            f"{ {str(k): int(v.numel()) for k, v in edit_sel.items()} }"
        )
    atom_snapshot = None
    if args.method == "recombo_chain" and not cfg.freeze_micro_experts:
        # the atoms are trainable in this arm: keep a CPU copy so the report can say
        # whether they actually moved (a negative result otherwise cannot be read)
        atom_snapshot = {
            idx: {k: v.detach().to("cpu", copy=True) for k, v in
                  ((f"w_down.{b}", bank.w_down.weight) for b, bank in enumerate(w.memory.banks))}
            for idx, w in mounted.items()
        }
        atom_snapshot.update({
            idx: dict(snap, **{f"w_up.{b}": bank.w_up.weight.detach().to("cpu", copy=True)
                               for b, bank in enumerate(mounted[idx].memory.banks)})
            for idx, snap in atom_snapshot.items()
        })
    train_gate = "open" if (args.gate_open or cfg.program_gate_mode == "open") and args.method == "recombo_chain" else "strict"
    set_program_gate(mounted, train_gate)
    scope = f" scope={cfg.memory_adam_scope}" if args.method == "memory_adam" else ""
    extra = ""
    if args.method == "recombo_chain":
        C_prog = next(w.memory.program_table.C for w in mounted.values() if w.memory.program_table)
        extra = (
            f" Cbase={cfg.chain_depth} Cprog={C_prog} k={cfg.program_k_per_step}"
            f" pool={cfg.program_candidate_pool} mode={cfg.reordering_mode}"
            f" tau={cfg.program_routing_threshold} step_scalars={cfg.allow_step_scalars}"
            f" freeze={cfg.freeze_micro_experts} granularity={cfg.program_granularity} gate={train_gate}"
        )
    n_trainable = sum(p.numel() for p in params)
    if n_trainable >= 1e6:
        size = f"{n_trainable / 1e6:.2f}M"
    elif n_trainable >= 1e3:
        size = f"{n_trainable / 1e3:.1f}K"
    else:
        size = str(n_trainable)
    print(
        f"[overfit:{args.method}{scope}] {len(facts)} facts, {args.steps} steps, "
        f"trainable={size}{extra}"
    )
    print(
        f"[overfit] step   0  loss(bare)={bare0:.3f}  loss(eval ctx)={ctx0:.3f}  loss(ctrl)={ctrl0:.3f}  "
        f"F1={before['f1']:.1f}  tok={before['gen_tokens_mean']:.1f}"
    )

    curve = []
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = fact_loss(model, write_batch)
        if not loss.requires_grad:
            # nothing trainable reached the graph: for recombo_chain that means no position
            # cleared the similarity gate, so the programs were never applied
            print(
                "[overfit] the loss carries no gradient: no trainable parameter reached the graph. "
                "For recombo_chain this is what a gate that never fires looks like -- check the "
                "write-time s_max above against program_routing_threshold (scripts/program_gate_report.py "
                "measures which tau the data supports). Stopping instead of reporting a no-op as a result."
            )
            break
        loss.backward()
        if args.method in EDIT_METHODS:
            for idx, w in mounted.items():
                mask_slot_gradients(w, edit_sel[idx])
        elif args.method != "sparse_memory":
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

    tables = [w.memory.program_table for w in mounted.values() if w.memory.program_table is not None]
    # (a) read everything under the gate the chain was actually trained with; switching to the
    # strict tau gate first would measure the untouched baseline on this data (nothing fires)
    after = f1_now()
    ctrl_after = f1_of(control)
    paired = {
        "trained_f1_before": before["f1"],
        "trained_f1_after": after["f1"],
        "control_f1_before": ctrl_before["f1"],
        "control_f1_after": ctrl_after["f1"],
        "trained_gain_ci": paired_bootstrap_ci(before["per_example_f1"], after["per_example_f1"]),
        "control_gain_ci": paired_bootstrap_ci(ctrl_before["per_example_f1"], ctrl_after["per_example_f1"]),
    }
    paired["fact_specific_gain"] = (
        paired["trained_gain_ci"]["mean"] - paired["control_gain_ci"]["mean"]
    )
    print(f"[overfit:paired] gate={train_gate} (the mode the chain was trained with)")
    print(
        f"[overfit:paired] trained facts F1 {before['f1']:.1f} -> {after['f1']:.1f}: gain "
        f"{paired['trained_gain_ci']['mean']:+.2f} "
        f"[{paired['trained_gain_ci']['lo']:+.2f}, {paired['trained_gain_ci']['hi']:+.2f}] "
        f"over {paired['trained_gain_ci']['n']} questions"
    )
    print(
        f"[overfit:paired] control facts F1 {ctrl_before['f1']:.1f} -> {ctrl_after['f1']:.1f}: gain "
        f"{paired['control_gain_ci']['mean']:+.2f} "
        f"[{paired['control_gain_ci']['lo']:+.2f}, {paired['control_gain_ci']['hi']:+.2f}] "
        f"over {paired['control_gain_ci']['n']} questions"
    )
    print(f"[overfit:paired] fact-specific gain (trained - control): {paired['fact_specific_gain']:+.2f}")
    for b, a, f in zip(before["samples"], after["samples"], facts):
        print(f"[overfit]   gold={f['answers'][0]!a}  before={b['raw']!a}  after={a['raw']!a}  ids={a['ids']}")

    after_strict = None
    if args.method == "recombo_chain":
        set_program_gate(mounted, "strict")  # the deployed rule: below tau the table is invisible
        after_strict = f1_now()
        with torch.no_grad():
            loss_strict = fact_loss(model, in_eval_ctx).item()
        print(
            f"[overfit] deployed rule (strict tau={cfg.program_routing_threshold}): F1 "
            f"{before['f1']:.1f} -> {after_strict['f1']:.1f}, loss(eval ctx)={loss_strict:.3f} "
            f"(trained-gate reading above: F1 {after['f1']:.1f})"
        )

    # ---------- v4 Test 2: order causality ----------
    permuted = None
    if args.method == "recombo_chain" and args.order_permutation != "none":
        set_program_gate(mounted, train_gate)  # measure the chain the way it was trained
        with torch.no_grad():
            loss_before_perm = fact_loss(model, in_eval_ctx).item()
            # what the programs are worth at all, to weigh the order effect against it
            for t in tables:
                t.enabled = False
            loss_no_program = fact_loss(model, in_eval_ctx).item()
            for t in tables:
                t.enabled = True
        applied = [t.order_permutation(args.order_permutation, seed=cfg.seed) for t in tables]
        perm_f1 = f1_now()
        with torch.no_grad():
            loss_after_perm = fact_loss(model, in_eval_ctx).item()
        for t, perm in zip(tables, applied):
            t.restore_order(perm)
        with torch.no_grad():
            restored = fact_loss(model, in_eval_ctx).item()  # same gate: only the order was undone
        assert abs(restored - loss_before_perm) < 1e-6, (
            f"restore_order did not undo the permutation ({restored} vs {loss_before_perm})"
        )
        set_program_gate(mounted, "strict")  # the deployed rule from here on
        order_effect = abs(loss_after_perm - loss_before_perm)
        program_effect = abs(loss_no_program - loss_before_perm)
        permuted = {
            "mode": args.order_permutation,
            "applied": applied,
            "f1_before": after["f1"],
            "f1_after": perm_f1["f1"],
            "loss_eval_ctx_before": loss_before_perm,
            "loss_eval_ctx_after": loss_after_perm,
            "loss_eval_ctx_programs_off": loss_no_program,
            "order_effect": order_effect,
            "program_effect": program_effect,
            "order_effect_over_program_effect": order_effect / program_effect if program_effect > 0 else None,
            "chain_diagnostics": [t.chain_diagnostics() for t in tables],
            "samples_after": perm_f1["samples"],
        }
        print(
            f"[overfit:permute:{args.order_permutation}] F1 {after['f1']:.1f} -> {perm_f1['f1']:.1f}   "
            f"loss(eval ctx) {loss_before_perm:.5f} -> {loss_after_perm:.5f}   "
            f"(same experts, same step weights, step order permuted; gate={train_gate})"
        )
        print(
            f"[overfit:permute:{args.order_permutation}] order effect {order_effect:.3e} vs the programs' "
            f"total effect {program_effect:.3e} (ratio "
            f"{order_effect / program_effect if program_effect > 0 else float('nan'):.3f}); "
            f"loss with the programs switched off {loss_no_program:.5f}"
        )
        for i, diag in enumerate(permuted["chain_diagnostics"]):
            for d in diag:
                print(
                    f"[overfit:permute]   layer #{i} entry {d['entry']}: step-to-step selected-expert "
                    f"overlap {[round(x, 2) for x in d['selected_overlap_jaccard']]}, "
                    f"mean |w_t - w_0| {[f'{x:.4f}' for x in d['mean_abs_weight_gap_vs_step0']]}"
                    + ("  <- steps are identical, the order cannot matter" if d["steps_degenerate"] else "")
                )
        for a, f in zip(perm_f1["samples"], facts):
            print(f"[overfit:permute]   gold={f['answers'][0]!a}  permuted={a['raw']!a}")

    atom_drift = None
    if atom_snapshot is not None:
        atom_drift = {}
        for idx, snap in atom_snapshot.items():
            banks = mounted[idx].memory.banks
            down = torch.cat([bank.w_down.weight.detach().to("cpu") for bank in banks])
            up = torch.cat([bank.w_up.weight.detach().to("cpu") for bank in banks])
            ref_down = torch.cat([snap[f"w_down.{b}"] for b in range(len(banks))])
            ref_up = torch.cat([snap[f"w_up.{b}"] for b in range(len(banks))])
            moved = (down != ref_down).any(dim=1) | (up != ref_up).any(dim=1)
            n = int(moved.sum())
            print(
                f"[overfit:recombo] layer {idx} expert drift: {n}/{moved.numel()} atoms changed "
                f"({100 * n / moved.numel():.3f}%), relative L2 of w_down {(down - ref_down).norm() / ref_down.norm():.3e}, "
                f"w_up {(up - ref_up).norm() / ref_up.norm():.3e}"
            )
            atom_drift[str(idx)] = {
                "atoms_changed": n,
                "atoms_total": int(moved.numel()),
                "rel_l2_down": float((down - ref_down).norm() / ref_down.norm()),
                "rel_l2_up": float((up - ref_up).norm() / ref_up.norm()),
            }

    # per-layer chain diagnostics: do the C steps differ within a layer at all?
    chain_diag = None
    if args.method == "recombo_chain":
        chain_diag = {idx: w.memory.program_table.chain_diagnostics() for idx, w in mounted.items()}
        for idx, diag in chain_diag.items():
            for d in diag:
                print(
                    f"[overfit:recombo] layer {idx} entry {d['entry']}: step-to-step selected-expert "
                    f"overlap {[round(x, 2) for x in d['selected_overlap_jaccard']]}, "
                    f"mean |w_t - w_0| {[f'{x:.4f}' for x in d['mean_abs_weight_gap_vs_step0']]}"
                    + ("  <- steps are identical, the order cannot matter" if d["steps_degenerate"] else "")
                )

    stats = program_stats(mounted) if args.method == "recombo_chain" else None
    if stats:
        for st in stats:
            print(
                f"[overfit:recombo] layer {st['layer']} table: entries={st['entries']} C={st['chain_depth']} "
                f"k={st['k_per_step']} pool={st['candidate_pool']} trainable={st['trainable_params']} "
                f"| last forward s_max mean={st.get('last_s_max_mean', float('nan')):.3f} "
                f"hit={st.get('last_hit_frac', 0.0) * 100:.0f}% "
                f"gate={st.get('last_gate_mean', float('nan')):.3f}"
            )

    revocation = None
    if args.method in EDIT_METHODS:
        for idx, w in mounted.items():
            journals[idx].commit(0, w.memory, edit_snap[idx], n_facts=len(facts),
                                 n_positions=int(write_batch["attention_mask"].sum()))
        cost = {str(idx): journals[idx].cost_bytes() for idx in journals}
        info = {str(idx): journals[idx].revoke(mounted[idx].memory, 0) for idx in journals}
        with torch.no_grad():
            after_revoke = model(input_ids=write_batch["input_ids"],
                                 attention_mask=write_batch["attention_mask"]).logits
        byte_exact = bool(torch.equal(after_revoke, ref_logits))
        if ref_state is not None:
            drifted = [k for k, v in model.state_dict().items() if not torch.equal(ref_state[k], v)]
            print(f"[overfit:sparse_edit] tensors differing after write+revoke: {len(drifted)}")
            for k in drifted[:20]:
                cur = model.state_dict()[k]
                rows = (ref_state[k] != cur).any(dim=-1).nonzero().squeeze(-1) if cur.dim() == 2 else None
                print(f"[overfit:sparse_edit]   {k}: max|d|={(ref_state[k] - cur).abs().max().item():.3e} "
                      f"shape={tuple(cur.shape)} rows={None if rows is None else rows.numel()}")
                if rows is not None:
                    layer_idx = int(k.split(".")[2])
                    sel = set(edit_sel[layer_idx].tolist())
                    snap_ids = set()
                    for row in edit_snap[layer_idx]:
                        snap_ids |= set((row["local"] + row["offset"]).tolist())
                    rl = rows.tolist()
                    print(f"[overfit:sparse_edit]     drifted ids[:10]={rl[:10]} "
                          f"in_selection={sum(1 for r in rl if r in sel)}/{len(rl)} "
                          f"in_snapshot={sum(1 for r in rl if r in snap_ids)}/{len(rl)}")
        revocation = {"journal": cost, "revoke": info, "model_output_bit_exact": byte_exact}
        print(
            f"[overfit:sparse_edit] journal per layer {cost}; revoked -> "
            f"bit-exact={byte_exact} ({'OK' if byte_exact else 'RESIDUAL'}), "
            f"max|dlogit|={(after_revoke - ref_logits).abs().max().item():.3e}"
        )

    write_result(
        {
            "stage": "overfit_probe",
            "run_id": f"{cfg.run_id}_overfit_{args.method}" + (f"_{args.tag}" if args.tag else ""),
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
            "live_basis": bool(args.live_basis),
            "train_gate": train_gate if args.method == "recombo_chain" else None,
            "trained_gate_f1": after["f1"] if args.method == "recombo_chain" else None,
            "strict_gate_f1": after_strict["f1"] if after_strict else None,
            "programs_registered": registered,
            "program_stats": stats,
            "chain_diagnostics": chain_diag,
            "expert_drift": atom_drift,
            "mount_layer_indices": cfg.mount_layer_indices,
            "paired": paired,
            "edit_selection": {str(k): int(v.numel()) for k, v in edit_sel.items()} if edit_sel else None,
            "revocation": revocation,
            "order_permutation": permuted,
            "config": cfg.to_dict(),
        },
        args.dry_run,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
