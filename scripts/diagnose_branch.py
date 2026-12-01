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
from continual import make_fact_batch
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
def forward_stats(model, mounted, tok, device, facts: list, batch_size: int = 16) -> dict:
    """Run the written-fact surface form through the model and collect, per
    layer: branch delta norm / FFN output norm per token, and the selected
    slot ids per non-pad token."""
    per_layer = {i: {"ratio": [], "ids": []} for i in mounted}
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
            batch = make_fact_batch(tok, facts[s : s + batch_size], device)
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            keep = batch["attention_mask"].bool()
            for idx, w in mounted.items():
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
        load_memory_state_dict(mounted, torch.load(ckpt, map_location=device)["memory"])
        init = memory_state_dict(mounted)
        final_blob = torch.load(args.final, map_location=device)
        final = final_blob["memory"]
        final_name = final_blob.get("run_id", args.final)
        print(f"[diagnose] warm-up branch {ckpt.name}  vs  final branch {final_name}")

    sets = token_sets(protocol, args.n_tokens_questions)
    report = {"final": final_name, "dry_run": args.dry_run, "layers": {}}

    # ---- sections 1-3: size, slot sharing, address drift ----
    load_memory_state_dict(mounted, init)
    stats_init = {name: forward_stats(model, mounted, tok, device, facts) for name, facts in sets.items()}
    load_memory_state_dict(mounted, final)
    stats_final = {name: forward_stats(model, mounted, tok, device, facts) for name, facts in sets.items()}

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
        report["layers"][layer] = layer_report

    # ---- section 4: dose-response along the update ----
    alphas = [float(a) for a in args.alphas.split(",")]
    fewshot = protocol["fewshot"][: cfg.n_fewshot]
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
