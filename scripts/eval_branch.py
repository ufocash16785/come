"""Evaluate variants of a trained memory branch on the FULL evaluation sets, with
paired CIs against the pre-write model of the run (handover 9.x).

diagnose_branch.py (sections 4 and 8) looks at interpolations and subsets of an
update on 300 questions. Those are observations picked after the fact among a
handful of variants, so this script re-measures the interesting ones on every
question of every set.

    python scripts/eval_branch.py --init-checkpoint checkpoints/<run>_kmeans.pt \\
        --final checkpoints/<run>_km_qa_final.pt --variants "full;alpha=0.5;cold=facts;silence"
    python scripts/eval_branch.py --dry-run

A variant is a ","-separated list of
  alpha=A      branch = init + A * (final - init)
  cold=SRC     revert the update on the hot slots (the busiest 1% under 5-shot prompts of
               SRC = facts: the written facts, available at write time; nq: NQ questions,
               which are an evaluation set -- diagnostic only)
  silence      branch silent on the prompt prefix (header, examples, "Q:") in the QA evaluations
`full` is the final branch as it is; it must reproduce the numbers of the original run.
Routing never changes (keys / query projection are frozen in these runs), so hot slots
do not depend on the state they are computed in.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from backbone import load_backbone
from continual import make_silence_hook, silenced_prompt_tokens
from evaluate import paired_bootstrap_ci
from parallel_mount import load_memory_state_dict, memory_state_dict, mount_memory
from runlog import ROOT, base_parser, build_config, load_data


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_variant(spec: str) -> dict:
    out = {"alpha": None, "cold": None, "silence": False}
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        if tok == "full":
            continue
        if tok == "silence":
            out["silence"] = True
        elif tok.startswith("alpha="):
            out["alpha"] = float(tok.split("=", 1)[1])
        elif tok.startswith("cold="):
            out["cold"] = tok.split("=", 1)[1]
            assert out["cold"] in ("facts", "nq"), tok
        else:
            raise ValueError(f"unknown variant part {tok!r}")
    return out


def hot_slots(counts: torch.Tensor) -> torch.Tensor:
    """Bool mask of the busiest 1% (rounded up) of the slots."""
    top = max(1, -(-counts.numel() // 100))
    mask = torch.zeros(counts.numel(), dtype=torch.bool)
    mask[counts.topk(top).indices] = True
    return mask


def main() -> int:
    cu, diag = _load("continual_update"), _load("diagnose_branch")
    parser = base_parser(__doc__)
    parser.add_argument("--init-checkpoint", default=None, help="the branch the run started from (its pre-write metrics are the reference)")
    parser.add_argument("--final", default=None, help="branch saved by continual_update.py --save-branch")
    parser.add_argument("--variants", default="full;alpha=0.5;cold=facts;cold=nq;silence")
    parser.add_argument("--hot-questions", type=int, default=64, help="questions per source for the hot-slot counts")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = build_config(args)
    cfg.backbone_dtype = "float32"
    torch.manual_seed(cfg.seed)

    protocol = load_data(cfg, args.dry_run)
    model, tok, device = load_backbone(cfg, args.dry_run)
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()

    cache = None
    if args.dry_run:
        init = memory_state_dict(mounted)
        gen = torch.Generator().manual_seed(1)
        final = {
            layer: {k: (v + 0.05 * torch.randn(v.shape, generator=gen) if v.is_floating_point() else v) for k, v in st.items()}
            for layer, st in init.items()
        }
        final_name = "dry-run (random perturbation)"
    else:
        assert args.final, "--final is required"
        ckpt = Path(args.init_checkpoint or ROOT / "checkpoints" / f"{cfg.run_id}_warmup.pt")
        assert ckpt.exists(), f"{ckpt} not found"
        load_memory_state_dict(mounted, torch.load(ckpt, map_location=device)["memory"])
        init = memory_state_dict(mounted)
        blob = torch.load(args.final, map_location=device)
        final, final_name = blob["memory"], blob.get("run_id", args.final)
        cache = cu.before_cache_path(ckpt, protocol, cfg)
        print(f"[eval_branch] start {ckpt.name}  final {final_name}")

    if cache is not None and cache.exists():
        before = json.loads(cache.read_text(encoding="utf-8"))["before"]
        print(f"[eval_branch] reference = pre-write metrics from {cache.name}")
    else:
        load_memory_state_dict(mounted, init)
        before = cu.measure(model, tok, device, protocol, cfg)
        if cache is not None:
            cache.write_text(json.dumps({"before": before, "before_sub": before}), encoding="utf-8")
    print(cu.line("[eval_branch] reference ", before))

    fewshot = protocol["fewshot"][: cfg.n_fewshot]
    specs = [s.strip() for s in args.variants.split(";") if s.strip()]
    variants = [(s, parse_variant(s)) for s in specs]

    hot = {}
    sources = {v["cold"] for _, v in variants if v["cold"]}
    if sources:
        sets = diag.token_sets(protocol, args.hot_questions)
        pools = {"facts": sets["facts_early"] + sets["facts_late"], "nq": sets["nq"]}
        load_memory_state_dict(mounted, init)
        for src in sources:
            st = diag.forward_stats(model, mounted, tok, device, pools[src], fewshot=fewshot)
            hot[src] = {}
            for idx in mounted:
                ids = torch.cat([chunk[0] for chunk in st[idx]["ids"]]).reshape(-1)
                hot[src][str(idx)] = hot_slots(torch.bincount(ids, minlength=mounted[idx].memory.total_experts))
            n_hot = {k: int(v.sum()) for k, v in hot[src].items()}
            print(f"[eval_branch] hot slots from {src} 5-shot prompts: {n_hot}")

    n_silent = silenced_prompt_tokens(tok, fewshot)
    records = []
    for spec, v in variants:
        state = final if v["alpha"] is None else diag.interpolate(init, final, v["alpha"])
        if v["cold"]:
            state = diag.split_update(init, state, hot[v["cold"]])[1]
        load_memory_state_dict(mounted, state)
        model.pre_generate_hook = make_silence_hook(mounted, n_silent) if v["silence"] else None
        t0 = time.time()
        try:
            m = cu.measure(model, tok, device, protocol, cfg)
        finally:
            model.pre_generate_hook = None
            for w in mounted.values():
                w.read_mask = None
        gain = paired_bootstrap_ci(before["triviaqa_new"]["per_example_f1"], m["triviaqa_new"]["per_example_f1"])
        nq = paired_bootstrap_ci(before["nq"]["per_example_f1"], m["nq"]["per_example_f1"])
        pr = paired_bootstrap_ci(before["triviaqa"]["per_example_f1"], m["triviaqa"]["per_example_f1"])
        rec = {
            "variant": spec, "new_f1": m["triviaqa_new"]["f1"], "nq_f1": m["nq"]["f1"], "probe_f1": m["triviaqa"]["f1"],
            "gsm8k_nll": m["gsm8k"]["nll"], "gain": gain, "nq_change": nq, "probe_change": pr,
            "tok": m["triviaqa_new"]["gen_tokens_mean"], "seconds": round(time.time() - t0, 1),
            # per-question F1, in the order of the evaluation sets: enables paired comparisons with other runs
            "per_example_f1": {
                "triviaqa_new": m["triviaqa_new"]["per_example_f1"], "nq": m["nq"]["per_example_f1"],
                "triviaqa": m["triviaqa"]["per_example_f1"],
            },
        }
        records.append(rec)
        print(cu.line(f"[eval_branch] {spec:28s}", m) + f"  tok={rec['tok']:.1f} ({rec['seconds']}s)")
        print(
            f"    gain {gain['mean']:+.2f} [{gain['lo']:+.2f},{gain['hi']:+.2f}]   NQ {nq['mean']:+.2f} [{nq['lo']:+.2f},{nq['hi']:+.2f}]"
            f"   probe {pr['mean']:+.2f} [{pr['lo']:+.2f},{pr['hi']:+.2f}]   GSM8K NLL {m['gsm8k']['nll'] - before['gsm8k']['nll']:+.4f}"
        )

    out = Path(args.out) if args.out else ROOT / "results" / ("branch_evals_dry_run.jsonl" if args.dry_run else "branch_evals.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "final": final_name, "dry_run": args.dry_run, "variants": records}, ensure_ascii=False) + "\n")
    print(f"[eval_branch] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
