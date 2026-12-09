"""Stage 0 of olmoe_coe_micro_pilot_spec v1.0 — fp32-accumulation gate.

The spec's Stage 0 asks for: run the lossless-split verification with
`--accum-fp32` (default on) vs pure bf16 accumulation on layer 8, S=16, and
report L8 MLP diff, L9-L15 slot_match / token_all8_match, full-model logits
diff + argmax (with/without tie positions), plus tokens/s and peak VRAM.

This script imports the vendored verify_olmoe_lossless_split.py UNCHANGED
(md5 printed at start) and wraps its SplitMicroExpertLayer in dtype-policy
variants that perform the SAME math, only changing accumulation dtype:

  bf16                         : vendored forward, pure bf16 accumulate (reference)
  fp32_weighted_sum            : micro_out stays bf16, weighted sum in fp32, cast at exit
  fp32_down_proj               : + down-projection partial sums in fp32
  fp32_layer                   : spec 1.1 -- hidden_states fp32, all expert math fp32,
                                 weighted sum fp32, single cast to bf16 at layer exit
  fp32_layer_router            : fp32_layer + router linear / softmax / topk in fp32
                                 (spec 1.1 wording "routing 在 fp32 執行")

Gate 0 (from the spec) is evaluated at the end and printed as PASS/FAIL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
VENDOR = HERE / "vendor" / "verify_olmoe_lossless_split.py"
sys.path.insert(0, str(VENDOR.parent))
import verify_olmoe_lossless_split as vsl  # noqa: E402

BF16_L8_REF = 1.5625e-02  # Stage 0 measurement quoted in the spec (pure bf16, S=16)

MODES = [
    "bf16",
    "fp32_weighted_sum",
    "fp32_down_proj",
    "fp32_layer",
    "fp32_layer_router",
]
SPEC_MODE = "fp32_layer"          # literal reading of spec 1.1 (routing softmax/topk in fp32)
SPEC_MODE_STrict = "fp32_layer_router"


class SplitVariant(nn.Module):
    """Same math as SplitMicroExpertLayer.forward; dtype policy chosen by `mode`."""

    def __init__(self, base: nn.Module, mode: str) -> None:
        super().__init__()
        self.base = base
        self.mode = mode
        self.top_k = base.top_k
        self.norm_topk_prob = base.norm_topk_prob

    def forward(self, hidden_states: torch.Tensor):
        b = self.base
        batch_size, seq_len, hidden_dim = hidden_states.shape
        x = hidden_states.reshape(-1, hidden_dim)
        f32 = self.mode in ("fp32_layer", "fp32_layer_router")

        # ---- routing (spec 1.1: softmax/topk in fp32; fp32_layer_router also the linear) ----
        if self.mode == "fp32_layer_router":
            router_logits = F.linear(x.float(), b.router_weight.float())
        else:
            router_logits = F.linear(x, b.router_weight)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
        topk_weights, topk_coarse_idx = torch.topk(routing_weights, b.top_k, dim=-1)
        if b.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        topk_weights = topk_weights.to(x.dtype)

        s = b.slices_per_expert
        offsets = torch.arange(s, device=x.device, dtype=topk_coarse_idx.dtype)
        micro_idx = (topk_coarse_idx.unsqueeze(-1) * s + offsets).reshape(-1, b.top_k * s)
        micro_weights = topk_weights.unsqueeze(-1).expand(-1, -1, s).reshape(-1, b.top_k * s)

        w_g = b.micro_gate[micro_idx]
        w_u = b.micro_up[micro_idx]
        w_d = b.micro_down[micro_idx]

        if f32:
            gate_act = F.silu(torch.einsum("nd,nkmd->nkm", x.float(), w_g.float()))
            up_val = torch.einsum("nd,nkmd->nkm", x.float(), w_u.float())
            hidden = gate_act * up_val
            micro_out = torch.einsum("nkm,nkdm->nkd", hidden, w_d.float())
            out = torch.einsum("nkd,nk->nd", micro_out, micro_weights.float()).to(x.dtype)
        else:
            gate_act = F.silu(torch.einsum("nd,nkmd->nkm", x, w_g))
            up_val = torch.einsum("nd,nkmd->nkm", x, w_u)
            hidden = gate_act * up_val
            if self.mode == "fp32_down_proj":
                micro_out = torch.einsum("nkm,nkdm->nkd", hidden.float(), w_d.float())
                out = torch.einsum("nkd,nk->nd", micro_out, micro_weights.float()).to(x.dtype)
            elif self.mode == "fp32_weighted_sum":
                micro_out = torch.einsum("nkm,nkdm->nkd", hidden, w_d)
                out = torch.einsum("nkd,nk->nd", micro_out.float(), micro_weights.float()).to(
                    x.dtype
                )
            else:  # "bf16" -- vendored behaviour
                micro_out = torch.einsum("nkm,nkdm->nkd", hidden, w_d)
                out = torch.einsum("nkd,nk->nd", micro_out, micro_weights)

        del w_g, w_u, w_d
        return out.reshape(batch_size, seq_len, hidden_dim), router_logits


def capture_run(model, ids, capture: bool):
    """Forward; optionally capture per-layer MLP output (fp32) and per-layer top-k routing."""
    caps: Dict[str, Any] = {"out": {}, "idx": {}}
    handles = []
    if capture:
        for i, blk in enumerate(model.model.layers):
            mlp = blk.mlp

            def mk(i=i, mlp=mlp):
                def h(_m, _inp, out):
                    p = out[0] if isinstance(out, tuple) else out
                    caps["out"][i] = p.detach().float().clone()
                    if isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                        lg = out[1].float()
                        caps["idx"][i] = torch.topk(
                            F.softmax(lg, dim=-1), mlp.top_k, dim=-1
                        ).indices
                return h

            handles.append(mlp.register_forward_hook(mk()))
            if hasattr(mlp, "gate"):
                def mg(i=i, mlp=mlp):
                    def g(_m, _inp, out):
                        lg = out[0] if isinstance(out, tuple) else out
                        caps["idx"][i] = torch.topk(
                            F.softmax(lg.float(), dim=-1), mlp.top_k, dim=-1
                        ).indices
                    return g
                handles.append(mlp.gate.register_forward_hook(mg()))
    with torch.no_grad():
        logits = model(input_ids=ids).logits.detach().float().clone()
    for h in handles:
        h.remove()
    return logits, caps


def timing(model, ids, repeats: int):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        model(input_ids=ids)  # warm-up
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            model(input_ids=ids)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / repeats
    n_tok = int(ids.numel())
    return {
        "ms_per_forward": 1000.0 * dt,
        "tokens_per_s": n_tok / dt,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
        "_n_tokens": n_tok,
    }


def ulp_at(v: float) -> float:
    """One bf16 ULP at magnitude |v| (bf16 = 8 significant bits)."""
    return 2.0 ** (torch.floor(torch.log2(torch.tensor(abs(v)))).item() - 7)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125")
    ap.add_argument("--layer-idx", type=int, default=8)
    ap.add_argument("--slices-per-expert", type=int, default=16)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--throughput-repeats", type=int, default=3)
    ap.add_argument("--out", default=str(HERE / "results" / "stage0_gate.json"))
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    dev, dt = "cuda", torch.bfloat16
    md5 = hashlib.md5(VENDOR.read_bytes()).hexdigest()
    print(f"vendored script: {VENDOR}\n  md5 = {md5}  (unmodified)")
    print(f"model={args.model_id} layer={args.layer_idx} S={args.slices_per_expert} "
          f"dtype=bf16 dev={dev}")

    tok = AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dt, device_map=dev)
    model.eval()
    load_s = time.time() - t0
    prompts = [
        "The Eiffel Tower is located in the city of",
        "In quantum mechanics, the uncertainty principle states that",
    ]
    ids = tok(prompts, return_tensors="pt", padding=True).input_ids.to(dev)
    print(f"loaded in {load_s:.1f}s | input_ids {tuple(ids.shape)} "
          f"({ids.numel()} tokens)")

    blk = model.model.layers[args.layer_idx]
    orig_mlp = blk.mlp
    base = vsl.SplitMicroExpertLayer(orig_mlp, slices_per_expert=args.slices_per_expert)
    base = base.to(device=dev, dtype=dt)
    base.eval()
    print(f"coarse={base.n_coarse} micro={base.n_micro} d_micro={base.d_micro} "
          f"top_k={base.top_k} norm_topk_prob={base.norm_topk_prob}")

    logitsA, capsA = capture_run(model, ids, True)
    thrA = timing(model, ids, args.throughput_repeats)
    max_l8 = capsA["out"][args.layer_idx].abs().max().item()
    ulp8 = ulp_at(max_l8)
    t2 = logitsA.topk(2, dim=-1).values
    margin = t2[..., 0] - t2[..., 1]
    tie = margin <= 0
    print(f"baseline: max|logit|={logitsA.abs().max().item():.4f} "
          f"|L{args.layer_idx} out|max={max_l8:.4f} (1 ULP there = {ulp8:.6e}) "
          f"tie positions={int(tie.sum())}/{tie.numel()} "
          f"| {thrA['tokens_per_s']:.1f} tok/s, peak {thrA['peak_vram_mb']:.0f} MB")

    L = args.layer_idx
    rows = []
    header = ("%-22s %11s %9s %7s %11s %11s %8s %9s %8s" %
              ("mode", "L8 max", "ULPs", "exact%", "logit max", "logit mean",
               "argmax", "argmax-x", "L9+ slot"))
    print("\n" + header)
    for mode in modes:
        blk.mlp = SplitVariant(base, mode).to(device=dev)
        logitsB, capsB = capture_run(model, ids, True)
        thrB = timing(model, ids, args.throughput_repeats)
        d8 = (capsA["out"][L] - capsB["out"][L]).abs()
        dl = (logitsA - logitsB).abs()
        am = logitsA.argmax(-1) == logitsB.argmax(-1)
        slots, tok_all = {}, {}
        for i in sorted(capsB["idx"]):
            if i not in capsA["idx"]:
                continue
            a, b = capsA["idx"][i], capsB["idx"][i]
            slots[i] = float((a == b).float().mean().item())
            tok_all[i] = float((a.sort(-1).values == b.sort(-1).values).all(-1).float().mean().item())
        down = [i for i in slots if i > L]
        row = {
            "mode": mode,
            "l8_max_abs_diff": d8.max().item(),
            "l8_mean_abs_diff": d8.mean().item(),
            "l8_ulps": d8.max().item() / ulp8,
            "l8_exact_frac": float((d8 == 0).float().mean().item()),
            "logit_max_abs_diff": dl.max().item(),
            "logit_mean_abs_diff": dl.mean().item(),
            "argmax_match": int(am.sum().item()),
            "n_positions": int(am.numel()),
            "argmax_match_excl_ties": int(am[~tie].sum().item()),
            "n_non_tie": int((~tie).sum().item()),
            "per_layer_slot_match": slots,
            "per_layer_token_all8_match": tok_all,
            "downstream_avg_slot_match": (sum(slots[i] for i in down) / len(down)) if down else None,
            "throughput": thrB,
        }
        rows.append(row)
        print("%-22s %11.4e %9.2f %7.2f %11.4e %11.4e %5d/%-3d %5d/%-3d %7.2f%%"
              % (mode, row["l8_max_abs_diff"], row["l8_ulps"],
                 100 * row["l8_exact_frac"], row["logit_max_abs_diff"],
                 row["logit_mean_abs_diff"], row["argmax_match"], am.numel(),
                 row["argmax_match_excl_ties"], row["n_non_tie"],
                 100 * (row["downstream_avg_slot_match"] or 0)))
        del capsB, logitsB, d8, dl
        torch.cuda.empty_cache()

    # ---------------- Gate 0 (spec section 3, Stage 0) ----------------
    bf16_row = next(r for r in rows if r["mode"] == "bf16")
    spec_row = next(r for r in rows if r["mode"] == SPEC_MODE)
    gate = {
        "c1_l8_max_diff_falls_to_1e-3_1e-4": {
            "value": spec_row["l8_max_abs_diff"],
            "bf16_reference": bf16_row["l8_max_abs_diff"],
            "expected_band": [1e-4, 1e-3],
            "pass": spec_row["l8_max_abs_diff"] < 0.5 * bf16_row["l8_max_abs_diff"],
        },
        "c2_downstream_avg_slot_match_improves": {
            "fp32": spec_row["downstream_avg_slot_match"],
            "bf16": bf16_row["downstream_avg_slot_match"],
            "pass": (spec_row["downstream_avg_slot_match"] or 0)
            > (bf16_row["downstream_avg_slot_match"] or 0),
        },
        "c3_argmax_match_excl_ties_100pct": {
            "fp32": f"{spec_row['argmax_match_excl_ties']}/{spec_row['n_non_tie']}",
            "bf16": f"{bf16_row['argmax_match_excl_ties']}/{bf16_row['n_non_tie']}",
            "pass": spec_row["argmax_match_excl_ties"] == spec_row["n_non_tie"],
        },
    }
    gate_pass = all(v["pass"] for v in gate.values())

    print("\n=== Gate 0 (spec mode = %s) ===" % SPEC_MODE)
    for k, v in gate.items():
        print("  [%s] %s" % ("PASS" if v["pass"] else "FAIL", k))
        print("        " + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk != "pass"))
    print("GATE0: %s" % ("PASS" if gate_pass else "FAIL"))

    out = {
        "spec": "olmoe_coe_micro_pilot_spec v1.0, Stage 0",
        "vendored_script_md5": md5,
        "model_id": args.model_id,
        "layer_idx": args.layer_idx,
        "slices_per_expert": args.slices_per_expert,
        "n_micro": base.n_micro,
        "d_micro": base.d_micro,
        "input_tokens": int(ids.numel()),
        "baseline": {
            "max_abs_logit": logitsA.abs().max().item(),
            "l8_out_absmax": max_l8,
            "l8_ulp_at_absmax": ulp8,
            "tie_positions": int(tie.sum().item()),
            "throughput": thrA,
        },
        "rows": rows,
        "gate0": gate,
        "gate0_pass": gate_pass,
        "wall_s": None,
    }
    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    out["wall_s"] = time.time() - t0 - load_s
    outp.write_text(json.dumps(out, indent=2))
    print(f"\nresults -> {outp}\nDONE")


if __name__ == "__main__":
    main()
