#!/usr/bin/env python3
"""Sanity check for the frame probe: are those 1.000s real, or the residual stream?

CKA between raw hidden states is dominated by the shared residual direction, so a "1.000"
can mean nothing more than "every layer carries the same mean". This reports
  * the CKA floor when the token order is shuffled (what "unrelated" looks like here)
  * how much variance one principal direction explains per layer
  * CKA / R^2 after removing that shared direction from both sides
  * the relative size of the actual difference between layers
so the prototype decision rests on the right number.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from backbone import load_backbone  # noqa: E402
from continual import make_fact_batch  # noqa: E402
from parallel_mount import load_memory_state_dict, mount_memory  # noqa: E402
from runlog import base_parser, build_config, load_data  # noqa: E402


def cka(x, y):
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    return float((y.t() @ x).pow(2).sum() / ((x.t() @ x).pow(2).sum().sqrt() * (y.t() @ y).pow(2).sum().sqrt()))


def ridge_r2(x, y, lam=1e-2):
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    d = x.shape[1]
    gram = x.t() @ x + lam * d * torch.eye(d, device=x.device, dtype=x.dtype)
    w = torch.linalg.solve(gram, x.t() @ y)
    return float(1.0 - (y - x @ w).pow(2).sum() / y.pow(2).sum())


def top_pc_share(h):
    h = h - h.mean(0, keepdim=True)
    s = torch.linalg.svdvals(h)
    return float(s[0].pow(2) / s.pow(2).sum())


def main() -> int:
    ap = base_parser(__doc__)
    args = ap.parse_args()
    cfg = build_config(args)
    model, tok, device = load_backbone(cfg)
    mounted = mount_memory(model, cfg)
    load_memory_state_dict(mounted, torch.load("checkpoints/qwen05b_base_warmup.pt", map_location=device)["memory"])
    model.eval()

    protocol = load_data(cfg, False)
    batch = make_fact_batch(tok, protocol["triviaqa_new"][:32], device, None)
    with torch.no_grad():
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    output_hidden_states=True)
    mask = batch["attention_mask"].bool()
    h = {L: out.hidden_states[L][mask].float() for L in (6, 12, 18)}
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(h[12].shape[0], generator=g).to(h[12].device)

    print(f"[sanity] {h[12].shape[0]} tokens")
    for L in (6, 12, 18):
        print(f"[sanity] L{L}: top-1 PC explains {top_pc_share(h[L]) * 100:.1f}% of the centered variance")
    print(f"[sanity] ||h12 - h6|| / ||h12||  = {float((h[12] - h[6]).norm() / h[12].norm()):.3f}")
    print(f"[sanity] ||h18 - h12|| / ||h12|| = {float((h[18] - h[12]).norm() / h[12].norm()):.3f}")

    print(f"[sanity] CKA L6/L12 real {cka(h[6], h[12]):.4f} | shuffled floor {cka(h[6], h[12][perm]):.4f}")
    print(f"[sanity] R2  L6->L12 {ridge_r2(h[6], h[12]):.4f} | shuffled {ridge_r2(h[6], h[12][perm]):.4f}")

    # remove the shared residual direction: project out the top-1 PC of the concatenation
    both = torch.cat([h[6] - h[6].mean(0), h[12] - h[12].mean(0)], dim=0)
    _, _, v = torch.linalg.svd(both, full_matrices=False)
    p = v[0:1]  # [1, d]
    def strip(x):
        xc = x - x.mean(0, keepdim=True)
        comp = xc @ p.t()
        return xc - comp @ p
    s6, s12 = strip(h[6]), strip(h[12])
    print(f"[sanity] after removing the shared top direction: CKA {cka(s6, s12):.4f} | "
          f"R2 6->12 {ridge_r2(s6, s12):.4f}")
    print(f"[sanity] residual energy left: L6 {float(s6.pow(2).sum() / (h[6] - h[6].mean(0)).pow(2).sum()) * 100:.1f}% "
          f"| L12 {float(s12.pow(2).sum() / (h[12] - h[12].mean(0)).pow(2).sum()) * 100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
