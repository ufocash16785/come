#!/usr/bin/env python3
"""Is the skipped computation cacheable?  (depth-substitution feasibility, spec v6 step 0)

If layer 6 routes past layers 7..12, someone has to supply what those layers would have done.
A micro-expert bank can only do that if the skipped update Delta = h_13 - h_6 is largely a
*function of the input we can see at layer 6* rather than of the surrounding context.

Three predictors, all ridge on standardised features, evaluated on held-out sequences:
  (a) h_6                      what the network already knows at the decision point
  (b) h_6 + token embedding    adds "which token am I" (a lookup, no computation)
  (c) h_6 + expert code        adds sigma(u_j . h_6) of a warmed bank (what memory can express)
plus two reference points:
  * token-identity group mean   the crudest cache ("same token -> same update")
  * a short skip (6 -> 7)       one layer, as the easy end of the scale
Reported as out-of-sample R^2 on Delta (not on h_13, which h_6 alone already predicts).
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from backbone import load_backbone  # noqa: E402
from data import TokenStream  # noqa: E402
from parallel_mount import load_memory_state_dict, mount_memory  # noqa: E402
from runlog import base_parser, build_config, load_data  # noqa: E402


def ridge_fit_predict(x_tr, y_tr, x_te, lam=1e-1):
    """Ridge on standardised features; returns predictions for the test split."""
    mu, sd = x_tr.mean(0), x_tr.std(0).clamp_min(1e-6)
    xtr = (x_tr - mu) / sd
    xte = (x_te - mu) / sd
    d = xtr.shape[1]
    gram = xtr.t() @ xtr + lam * d * torch.eye(d, device=xtr.device, dtype=xtr.dtype)
    w = torch.linalg.solve(gram, xtr.t() @ y_tr)
    return xte @ w


def r2(pred, target):
    return float(1.0 - (target - pred).pow(2).sum() / target.pow(2).sum())


def main() -> int:
    ap = base_parser(__doc__)
    ap.add_argument("--batches", type=int, default=10, help="background batches of tokens")
    ap.add_argument("--n-experts", type=int, default=256)
    args = ap.parse_args()
    cfg = build_config(args)
    model, tok, device = load_backbone(cfg)
    mounted = mount_memory(model, cfg)
    load_memory_state_dict(mounted, torch.load("checkpoints/qwen05b_base_warmup.pt", map_location=device)["memory"])
    model.eval()

    protocol = load_data(cfg, False)
    stream = TokenStream(protocol["background_train"], tok, cfg.seq_len, cfg.micro_batch_size, cycle=False)
    batches = stream.take(args.batches)
    print(f"[cache] {len(batches)} background batches of {cfg.micro_batch_size}x{cfg.seq_len}")

    ids_all, h6_all, h7_all, h13_all = [], [], [], []
    with torch.no_grad():
        for b in batches:
            x = b.to(device)
            out = model(input_ids=x, output_hidden_states=True)
            hs = out.hidden_states
            ids_all.append(x.reshape(-1))
            h6_all.append(hs[6].reshape(-1, hs[6].shape[-1]).float())
            h7_all.append(hs[7].reshape(-1, hs[7].shape[-1]).float())
            h13_all.append(hs[13].reshape(-1, hs[13].shape[-1]).float())
    ids = torch.cat(ids_all)
    h6 = torch.cat(h6_all)
    h7 = torch.cat(h7_all)
    h13 = torch.cat(h13_all)
    n = h6.shape[0]
    print(f"[cache] {n} tokens, d={h6.shape[1]}")

    # expert code from the warmed bank, read at layer 6
    mem = mounted[max(mounted)].memory
    bank = mem.banks[0]
    eids = torch.arange(min(args.n_experts, bank.n_experts), device=device)
    with torch.no_grad():
        down = bank.w_down(eids)                      # [E, d]
        code = torch.sigmoid(h6 @ down.t())           # [n, E]
    emb = model.get_input_embeddings()(ids).float()   # [n, d]

    # split by sequence: train on the first 80% of sequences, test on the rest
    per_seq = cfg.micro_batch_size * cfg.seq_len
    n_seq = n // per_seq
    split = int(n_seq * 0.8) * per_seq
    tr, te = slice(0, split), slice(split, n)
    print(f"[cache] train {split} tokens / test {n - split} tokens")

    for name, delta in (("short skip 6->7", h7 - h6), ("long skip 6->13", h13 - h6)):
        rel = float(delta.norm(dim=1).mean() / h6.norm(dim=1).mean())
        print(f"\n[cache] === {name}: mean ||Delta||/||h6|| = {rel:.4f} ===")
        feats = {
            "(a) h6": h6,
            "(b) h6 + token emb": torch.cat([h6, emb], dim=1),
            "(c) h6 + expert code": torch.cat([h6, code], dim=1),
        }
        for label, f in feats.items():
            pred = ridge_fit_predict(f[tr], delta[tr], f[te])
            print(f"[cache]   {label:22s} out-of-sample R2 on Delta = {r2(pred, delta[te]):+.3f}")

        # crude cache: group mean of Delta per token id, learned on train
        tr_ids, te_ids = ids[tr], ids[te]
        sums = torch.zeros(int(ids.max()) + 1, delta.shape[1], device=device)
        cnts = torch.zeros(int(ids.max()) + 1, device=device)
        sums.index_add_(0, tr_ids, delta[tr])
        cnts.index_add_(0, tr_ids, torch.ones_like(tr_ids, dtype=torch.float))
        mean = sums / cnts.clamp_min(1).unsqueeze(1)
        seen = cnts[te_ids] > 0
        if bool(seen.any()):
            pred = mean[te_ids][seen]
            print(f"[cache]   {'token-id group mean':22s} out-of-sample R2 on Delta = "
                  f"{r2(pred, delta[te][seen]):+.3f} (on {int(seen.sum())} seen-token positions)")

    print("\n[cache] read: high (c)-(a) gap means a bank of micro-experts can express the skipped")
    print("[cache] computation; low everywhere means those layers are context-bound and cannot")
    print("[cache] be substituted by a lookup.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
