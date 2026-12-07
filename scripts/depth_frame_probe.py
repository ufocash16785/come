#!/usr/bin/env python3
"""Step 0 of the depth-hopping prototype: are layers 6 / 12 / 18 in the same frame?

Cross-depth routing only makes sense if an expert defined at one depth means something at
another. All layers here have hidden 896, so the *shapes* always fit; the question is the
frame. Three cheap measurements on the frozen model, no weight changes:

1. linear CKA between the hidden states of layers 6 / 12 / 18 on the same tokens
2. ridge-regression R^2 from one layer's h to another's (can a linear map bridge them?)
3. expert transfer: take the warmed layer-12 experts, compute their activations and the
   delta they would produce at layer 6 / 12 / 18, and compare (correlation of activations,
   relative delta norm)

Read: high CKA + high R^2 + correlated activations -> one shared pool read at several depths
is plausible with an identity (or tiny linear) read. Low values -> every depth needs its own
projection, and a shared pool is not free.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from backbone import load_backbone  # noqa: E402
from config import Config  # noqa: E402
from continual import make_fact_batch  # noqa: E402
from runlog import load_data  # noqa: E402
from parallel_mount import load_memory_state_dict, mount_memory  # noqa: E402


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    xty = (y.t() @ x).pow(2).sum()
    xtx = (x.t() @ x).pow(2).sum()
    yty = (y.t() @ y).pow(2).sum()
    return float(xty / (xtx.sqrt() * yty.sqrt()))


def ridge_r2(x: torch.Tensor, y: torch.Tensor, lam: float = 1e-2) -> float:
    """R^2 of the best linear map x -> y (ridge), on the same tokens."""
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    d = x.shape[1]
    gram = x.t() @ x + lam * d * torch.eye(d, device=x.device, dtype=x.dtype)
    w = torch.linalg.solve(gram, x.t() @ y)
    resid = (y - x @ w).pow(2).sum()
    total = y.pow(2).sum()
    return float(1.0 - resid / total)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qwen05b_4090_v4.yaml")
    ap.add_argument("--layers", default="6,12,18")
    ap.add_argument("--n-facts", type=int, default=32)
    ap.add_argument("--n-experts", type=int, default=256)
    ap.add_argument("--out", default="results/v5_stream/depth_frame.json")
    args = ap.parse_args()

    from runlog import base_parser, build_config
    parser = base_parser(__doc__)
    parser.add_argument("--layers", default=args.layers)
    cli = parser.parse_args(["--config", args.config])
    cfg = build_config(cli)
    layers = [int(v) for v in args.layers.split(",")]
    model, tok, device = load_backbone(cfg)
    mounted = mount_memory(model, cfg)          # only the configured layer (12)
    load_memory_state_dict(mounted, torch.load("checkpoints/qwen05b_base_warmup.pt", map_location=device)["memory"])
    model.eval()

    protocol = load_data(cfg, False)
    facts = protocol["triviaqa_new"][: args.n_facts]
    batch = make_fact_batch(tok, facts, device, None)
    with torch.no_grad():
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    output_hidden_states=True)
    mask = batch["attention_mask"].bool()
    hidden = {L: out.hidden_states[L][mask].float() for L in layers}   # [n_tokens, 896]
    n = hidden[layers[0]].shape[0]
    print(f"[frame] {n} tokens, d={hidden[layers[0]].shape[1]}, layers {layers}")

    report = {"tokens": n, "pairs": []}
    for i, a in enumerate(layers):
        for b in layers[i + 1:]:
            cka = linear_cka(hidden[a], hidden[b])
            r2_ab = ridge_r2(hidden[a], hidden[b])
            r2_ba = ridge_r2(hidden[b], hidden[a])
            cos_mean = F.cosine_similarity(hidden[a].mean(0), hidden[b].mean(0), dim=0)
            print(f"[frame] L{a} vs L{b}: linear CKA {cka:.3f} | ridge R2 {a}->{b} {r2_ab:.3f}, "
                  f"{b}->{a} {r2_ba:.3f} | cos(mean) {float(cos_mean):.3f}")
            report["pairs"].append({"a": a, "b": b, "cka": cka, "r2_ab": r2_ab, "r2_ba": r2_ba,
                                    "cos_of_means": float(cos_mean)})

    # expert transfer: the warmed layer-12 experts applied at other depths
    src = max(mounted)
    mem = mounted[src].memory
    bank = mem.banks[0]
    ids = torch.arange(min(args.n_experts, bank.n_experts), device=device)
    with torch.no_grad():
        down = bank.w_down(ids)      # [k, d]
        up = bank.w_up(ids)          # [k, d]
    base = src
    act_ref = torch.sigmoid(hidden[base] @ down.t())          # [n_tok, k]
    delta_ref = (act_ref @ up)
    scale_ref = delta_ref.norm() / hidden[base].norm()
    report["expert_transfer"] = []
    for L in layers:
        act = torch.sigmoid(hidden[L] @ down.t())
        corr = F.cosine_similarity(act, act_ref, dim=0).mean()
        delta = act @ up
        scale = delta.norm() / hidden[L].norm()
        print(f"[frame] experts L{base} applied at L{L}: mean per-expert activation corr "
              f"{float(corr):.3f} | ||delta||/||h|| {float(scale):.4f} (ref {float(scale_ref):.4f})")
        report["expert_transfer"].append({"layer": L, "activation_corr": float(corr),
                                          "delta_scale": float(scale)})
    report["ref_delta_scale"] = float(scale_ref)

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[frame] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
