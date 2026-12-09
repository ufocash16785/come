"""Stage 0 (v1.1 Gate 0) — functional equivalence: PPL of Orig-OLMoE vs Split-Micro.

Spec v1.1 Gate 0, three parts:
  G0.a  fp32 math equivalence of the split            rel_err < 1e-5
  G0.b  bf16 split forward, L8 max diff               <= 2 ULP  (mode bf16_fp32router)
  G0.c  functional equivalence on a fixed val set     |PPL_split - PPL_orig| <= 0.02
                                                      and relative < 0.2%

Fixed validation set: WikiText-2-raw test, first `--windows` non-overlapping 512-token
windows (deterministic, no shuffle) = ~25k tokens. FineWeb-Edu was not available
locally; the corpus is recorded in the output JSON.

The micro-expert layer is the vendored SplitMicroExpertLayer (md5 printed), wrapped in a
token-CHUNKED forward so VRAM stays bounded: the gather materialises
[N_tok, K*S, d_micro, H] per tile, so a 512-token sequence unrolled at once would need
~137 GB. Chunking is mathematically transparent (routing and SwiGLU are per token).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import pathlib
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
VENDOR = HERE / "vendor" / "verify_olmoe_lossless_split.py"
sys.path.insert(0, str(VENDOR.parent))
import verify_olmoe_lossless_split as vsl  # noqa: E402


# --------------------------------------------------------------------------- micro layer
def expert_forward(base: nn.Module, x: torch.Tensor, mode: str):
    """One tile of tokens through the micro-experts; identical math to the vendored forward."""
    if mode == "bf16_fp32router":
        router_logits = F.linear(x.float(), base.router_weight.float())
    else:  # "bf16" -- same as the original block (bf16 linear, fp32 softmax)
        router_logits = F.linear(x, base.router_weight)
    routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
    topk_weights, topk_coarse_idx = torch.topk(routing_weights, base.top_k, dim=-1)
    if base.norm_topk_prob:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights.to(x.dtype)

    s = base.slices_per_expert
    offsets = torch.arange(s, device=x.device, dtype=topk_coarse_idx.dtype)
    micro_idx = (topk_coarse_idx.unsqueeze(-1) * s + offsets).reshape(-1, base.top_k * s)
    micro_weights = topk_weights.unsqueeze(-1).expand(-1, -1, s).reshape(-1, base.top_k * s)

    w_g = base.micro_gate[micro_idx]
    w_u = base.micro_up[micro_idx]
    w_d = base.micro_down[micro_idx]
    gate_act = F.silu(torch.einsum("nd,nkmd->nkm", x, w_g))
    up_val = torch.einsum("nd,nkmd->nkm", x, w_u)
    hidden = gate_act * up_val
    micro_out = torch.einsum("nkm,nkdm->nkd", hidden, w_d)
    out = torch.einsum("nkd,nk->nd", micro_out, micro_weights)
    del w_g, w_u, w_d
    return out, router_logits


class MicroMLP(nn.Module):
    """Chunked drop-in replacement for OlmoeSparseMoeBlock."""

    def __init__(self, base: nn.Module, mode: str, chunk: int) -> None:
        super().__init__()
        self.base = base
        self.mode = mode
        self.chunk = chunk
        self.top_k = base.top_k
        self.norm_topk_prob = base.norm_topk_prob

    def forward(self, hidden_states: torch.Tensor):
        b, seq, hid = hidden_states.shape
        x = hidden_states.reshape(-1, hid)
        outs, rls = [], []
        for i in range(0, x.shape[0], self.chunk):
            o, rl = expert_forward(self.base, x[i : i + self.chunk], self.mode)
            outs.append(o)
            rls.append(rl)
        return torch.cat(outs, 0).reshape(b, seq, hid), torch.cat(rls, 0)


# --------------------------------------------------------------------------- evaluation
def make_batches(ids: torch.Tensor, bs: int):
    return [ids[i : i + bs] for i in range(0, ids.shape[0], bs)]


def evaluate(model, batches, capture_layer=None):
    """Returns (per-window mean NLL list, {layer: [captured fp32 MLP outs]})."""
    caps = {}
    handles = []
    if capture_layer is not None:
        mlp = model.model.layers[capture_layer].mlp

        def h(_m, _inp, out):
            p = out[0] if isinstance(out, tuple) else out
            caps.setdefault("out", []).append(p.detach().float().clone())
        handles.append(mlp.register_forward_hook(h))
    per_win = []
    for ids in batches:
        with torch.no_grad():
            logits = model(input_ids=ids).logits.float()
        lg, tg = logits[:, :-1], ids[:, 1:]
        nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction="none")
        nll = nll.reshape(lg.shape[0], -1)
        per_win.extend(nll.mean(dim=1).tolist())
        del logits, lg, nll
        torch.cuda.empty_cache()
    for hh in handles:
        hh.remove()
    return per_win, caps


def ppl(nlls):
    return math.exp(sum(nlls) / len(nlls))


def bootstrap_ci(deltas, n=2000, alpha=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = torch.tensor(deltas, dtype=torch.float64)
    idx = torch.randint(0, d.numel(), (n, d.numel()), generator=g)
    means = d[idx].mean(dim=1)
    return float(means.quantile(alpha / 2)), float(means.quantile(1 - alpha / 2))


def fp32_equivalence(model, orig_mlp, base, probe_ids):
    """G0.a: original math vs split math, both fp32, same input/weights (first 16 tokens)."""
    tok_cap = {}

    def h(_m, inp, out):
        if "x" not in tok_cap:
            tok_cap["x"] = inp[0].detach()
    hh = orig_mlp.register_forward_hook(h)
    with torch.no_grad():
        model(input_ids=probe_ids)
    hh.remove()
    x = tok_cap["x"]
    x3 = x.reshape(1, -1, x.shape[-1])[:, :16, :]
    xf = x3.reshape(-1, x.shape[-1]).float()

    w_gate, w_up, w_down = vsl.extract_expert_weights(orig_mlp)
    w_gate, w_up, w_down = w_gate.float(), w_up.float(), w_down.float()

    def orig_fp32(xf):
        rl = F.linear(xf, orig_mlp.gate.weight.float())
        tw, ti = torch.topk(F.softmax(rl, dim=-1, dtype=torch.float32), orig_mlp.top_k, dim=-1)
        out = torch.zeros_like(xf)
        for k in range(orig_mlp.top_k):
            e = ti[:, k]
            g = F.silu(torch.einsum("nd,ned->ne", xf, w_gate[e]))
            u = torch.einsum("nd,ned->ne", xf, w_up[e])
            out = out + torch.einsum("ne,nde->nd", g * u, w_down[e]) * tw[:, k : k + 1]
        return out, rl

    with torch.no_grad():
        ref, rl_ref = orig_fp32(xf)
        base_f32 = copy.deepcopy(base).float()
        s_out, s_rl = base_f32(x3.float())
        del base_f32
        torch.cuda.empty_cache()
    s_out = s_out.reshape(-1, xf.shape[-1])
    s_rl = s_rl.reshape(-1, rl_ref.shape[-1])
    d = (ref - s_out).abs()
    return {
        "n_tokens": int(xf.shape[0]),
        "max_abs_diff": d.max().item(),
        "rel_err": (d.max() / ref.abs().max()).item(),
        "router_logits_max_abs_diff": (rl_ref - s_rl.float()).abs().max().item(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125")
    ap.add_argument("--layer-idx", type=int, default=8)
    ap.add_argument("--slices-per-expert", type=int, default=16)
    ap.add_argument("--dataset", default="Salesforce/wikitext")
    ap.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--windows", type=int, default=50)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--gate-mode", default="bf16_fp32router")
    ap.add_argument("--modes", default="bf16,bf16_fp32router")
    ap.add_argument("--out", default=str(HERE / "results" / "stage0b_ppl.json"))
    args = ap.parse_args()

    dev, dt = "cuda", torch.bfloat16
    md5 = hashlib.md5(VENDOR.read_bytes()).hexdigest()
    print(f"vendored md5 = {md5} (unmodified)")

    # ---------------- fixed validation set ----------------
    from datasets import load_dataset

    ds = load_dataset(args.dataset, args.dataset_config, split=args.split)
    text = "\n\n".join(t for t in ds["text"] if t.strip())
    tok = AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    need = args.windows * args.seq_len
    enc = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    assert enc.numel() >= need, f"corpus too small: {enc.numel()} < {need}"
    ids = enc[:need].reshape(args.windows, args.seq_len).to(dev)
    corpus = {
        "dataset": f"{args.dataset}/{args.dataset_config}:{args.split}",
        "windows": args.windows,
        "seq_len": args.seq_len,
        "tokens_scored": int(args.windows * (args.seq_len - 1)),
        "tokens_total": int(ids.numel()),
        "seed": "none (deterministic prefix, no shuffle)",
    }
    print(f"val set: {corpus['dataset']} | {args.windows} windows x {args.seq_len} "
          f"= {ids.numel()} tokens ({corpus['tokens_scored']} scored)")

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dt, device_map=dev)
    model.eval()
    load_s = time.time() - t0
    print(f"loaded in {load_s:.1f}s")

    blk = model.model.layers[args.layer_idx]
    orig_mlp = blk.mlp
    base = vsl.SplitMicroExpertLayer(orig_mlp, slices_per_expert=args.slices_per_expert).to(
        device=dev, dtype=dt
    )
    base.eval()
    batches = make_batches(ids, args.batch)

    timings = {}
    t0 = time.time()
    nll_orig, caps_orig = evaluate(model, batches, capture_layer=args.layer_idx)
    timings["orig"] = time.time() - t0
    ppl_orig = ppl(nll_orig)
    print(f"[orig           ] PPL = {ppl_orig:.4f}  ({timings['orig']:.1f}s)")

    results = {}
    gate_b = {}
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        blk.mlp = MicroMLP(base, mode, args.chunk).to(device=dev)
        t0 = time.time()
        nll_s, caps_s = evaluate(model, batches, capture_layer=args.layer_idx)
        timings[mode] = time.time() - t0
        ppl_s = ppl(nll_s)
        deltas = [a - b for a, b in zip(nll_s, nll_orig)]
        lo, hi = bootstrap_ci(deltas)
        d8 = (caps_orig["out"][0] - caps_s["out"][0]).abs()
        exact = float((d8 == 0).float().mean().item())
        max_out = caps_orig["out"][0].abs().max().item()
        ulp = 2.0 ** (torch.floor(torch.log2(torch.tensor(max_out))).item() - 7)
        results[mode] = {
            "ppl": ppl_s,
            "ppl_delta": ppl_s - ppl_orig,
            "ppl_delta_rel_pct": 100.0 * (ppl_s - ppl_orig) / ppl_orig,
            "mean_nll_delta": sum(deltas) / len(deltas),
            "mean_nll_delta_ci95": [lo, hi],
            "l8_max_abs_diff": d8.max().item(),
            "l8_ulps": d8.max().item() / ulp,
            "l8_exact_frac": exact,
            "seconds": timings[mode],
        }
        r = results[mode]
        print(f"[{mode:15s}] PPL = {r['ppl']:.4f}  delta = {r['ppl_delta']:+.4%}"
              f" ({r['ppl_delta_rel_pct']:+.4f}%)  nll delta CI95 = "
              f"[{lo:+.2e}, {hi:+.2e}]  L8 {r['l8_ulps']:.2f} ULP  "
              f"exact {100*r['l8_exact_frac']:.2f}%  ({r['seconds']:.1f}s)")
        gate_b[mode] = r["l8_ulps"] <= 2.0
        del caps_s, nll_s
        torch.cuda.empty_cache()

    # G0.a -- fp32 equivalence on real layer input
    blk.mlp = orig_mlp
    g0a = None
    try:
        g0a = fp32_equivalence(model, orig_mlp, base, ids[0:1, :16])
        print(f"[G0.a fp32      ] rel_err = {g0a['rel_err']:.3e}, "
              f"max_abs = {g0a['max_abs_diff']:.3e}, "
              f"router logits diff = {g0a['router_logits_max_abs_diff']:.3e} "
              f"({g0a['n_tokens']} tokens)")
    except Exception as exc:  # noqa: BLE001
        print(f"[G0.a fp32      ] skipped: {type(exc).__name__}: {exc}")

    gm = results[args.gate_mode]
    gate = {
        "a_fp32_rel_err_lt_1e-5": {
            "value": None if g0a is None else g0a["rel_err"],
            "pass": bool(g0a is not None and g0a["rel_err"] < 1e-5),
        },
        "b_l8_max_le_2ulp": {
            "mode": args.gate_mode,
            "ulps": gm["l8_ulps"],
            "pass": bool(gm["l8_ulps"] <= 2.0),
        },
        "c_ppl_delta_le_0.02_and_rel_lt_0.2pct": {
            "mode": args.gate_mode,
            "ppl_orig": ppl_orig,
            "ppl_split": gm["ppl"],
            "abs_delta": abs(gm["ppl_delta"]),
            "rel_pct": abs(gm["ppl_delta_rel_pct"]),
            "pass": bool(abs(gm["ppl_delta"]) <= 0.02 and abs(gm["ppl_delta_rel_pct"]) < 0.2),
        },
    }
    gate_pass = all(v["pass"] for v in gate.values())

    print("\n=== Gate 0 (spec v1.1, gate mode = %s) ===" % args.gate_mode)
    for k, v in gate.items():
        print("  [%s] %s" % ("PASS" if v["pass"] else "FAIL", k))
        print("        " + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk != "pass"))
    print("GATE0_v1.1: %s" % ("PASS" if gate_pass else "FAIL"))
    if gate_pass:
        print("Stage 1 UNLOCKED: Orig vs Micro-Flat (C=1) vs Micro-CoE (C=2)")

    out = {
        "spec": "olmoe_coe_micro_pilot_spec v1.1, Gate 0",
        "vendored_md5": md5,
        "model_id": args.model_id,
        "layer_idx": args.layer_idx,
        "slices_per_expert": args.slices_per_expert,
        "n_micro": base.n_micro,
        "d_micro": base.d_micro,
        "corpus": corpus,
        "batch": args.batch,
        "chunk": args.chunk,
        "load_s": load_s,
        "ppl_orig": ppl_orig,
        "nll_orig_per_window": nll_orig,
        "modes": results,
        "g0a_fp32": g0a,
        "gate": gate,
        "gate_pass": gate_pass,
        "wall_s": time.time() - t0,
    }
    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))
    print(f"\nresults -> {outp}\nDONE")


if __name__ == "__main__":
    main()
