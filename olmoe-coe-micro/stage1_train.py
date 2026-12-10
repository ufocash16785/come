"""Stage 1 of olmoe_coe_micro_pilot_spec v1.2 — free micro routing vs CoE chain.

Arms (all trained from the same frozen OLMoE-1B-7B-0125 checkpoint, layer 8 replaced):

  orig        : original 64-expert top-8 block, experts+router fine-tuned
  micro_flat  : 1024 micro-experts (S=16, d=64), one free router, top-128 (iso-compute)
  micro_coe   : 1024 micro-experts, 2 chained steps, top-64 each, gamma2=0.1
                h1 = step1(x); h2 = h1 + gamma2*step2(h1)
  micro_lossless : verification-only arm, lossless_group routing (must match orig outputs)

Precision is locked to spec 1.1: bf16 expert compute + fp32 router, token-chunked gather.
Training: 8-bit Adam (bitsandbytes), optional gradient checkpointing, equal lr/steps for
every arm. Metrics: held-out PPL (WikiText-2 test, 50x512 prefix), GSM8K answer-token NLL
(200 fixed problems), routing usage (union coverage + budget-invariant effective count),
step1/step2 jaccard.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    OlmoeConfig,
    OlmoeForCausalLM,
)

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
import verify_olmoe_lossless_split as vsl  # noqa: E402


# --------------------------------------------------------------------------- micro layer
class MicroLayer(nn.Module):
    """Drop-in replacement for OlmoeSparseMoeBlock.

    routing_mode:
      'lossless_group' -> reproduce the original top-8 coarse selection, expanded to micro
      'free_micro'     -> top-k over the micro router itself
    chain_depth C=1 -> out = weighted_sum;  C=2 -> out = h1 + gamma2 * step2(h1)
    """

    def __init__(
        self,
        base_mlp: nn.Module,
        slices_per_expert: int = 16,
        chain_depth: int = 1,
        top_k_per_step: int = 128,
        gamma2: float = 0.1,
        chunk: int = 32,
        routing_mode: str = "free_micro",
        step2_noise: float = 0.01,
        top_k_step1: int | None = None,
        top_k_step2: int | None = None,
        learnable_gamma: bool = False,
        router2_init: str = "broadcast_noise",
    ) -> None:
        super().__init__()
        w_gate, w_up, w_down = vsl.extract_expert_weights(base_mlp)
        n_coarse, inter, hid = w_gate.shape
        assert inter % slices_per_expert == 0
        S = slices_per_expert
        d = inter // S
        n_micro = n_coarse * S

        self.n_coarse, self.S, self.d_micro, self.n_micro = n_coarse, S, d, n_micro
        self.chain_depth = chain_depth
        self.top_k_per_step = top_k_per_step
        self.top_k1 = top_k_step1 or top_k_per_step
        self.top_k2 = top_k_step2 or top_k_per_step
        # Learnable gate with zero init: the chain starts as an exact identity (so the arm
        # begins at the same PPL as the lossless/orig baseline) and the second step only
        # gets gradient once gamma moves off zero.
        if learnable_gamma:
            self.gamma2 = nn.Parameter(torch.zeros(()))
            self.gamma2_init = float(gamma2)
        else:
            self.gamma2 = float(gamma2)
            self.gamma2_init = float(gamma2)
        self.learnable_gamma = learnable_gamma
        self.chunk = chunk
        self.routing_mode = routing_mode
        self.top_k = getattr(base_mlp, "top_k", 8)
        self.norm_topk_prob = getattr(base_mlp, "norm_topk_prob", False)

        self.micro_gate = nn.Parameter(w_gate.reshape(n_micro, d, hid).contiguous())
        self.micro_up = nn.Parameter(w_up.reshape(n_micro, d, hid).contiguous())
        self.micro_down = nn.Parameter(
            w_down.reshape(n_coarse, hid, S, d).permute(0, 2, 1, 3).reshape(n_micro, hid, d).contiguous()
        )

        coarse_router = base_mlp.gate.weight.detach()               # [n_coarse, H]
        self.register_buffer("coarse_router", coarse_router.clone())
        broadcast = coarse_router.repeat_interleave(S, dim=0)       # [n_micro, H]
        self.router1 = nn.Parameter(broadcast.clone())
        if chain_depth >= 2:
            if router2_init == "copy":
                self.router2 = nn.Parameter(broadcast.clone())
            else:
                self.router2 = nn.Parameter(
                    broadcast.clone() + step2_noise * torch.randn_like(broadcast)
                )
        self.collect = False
        self.collected: list[dict] = []
        self.aux_loss = torch.zeros(())

    # ---- helpers ----
    def _route(self, x: torch.Tensor, weight: torch.Tensor, k: int):
        logits = F.linear(x.float(), weight.float())                 # fp32 router
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        w, idx = torch.topk(probs, k, dim=-1)
        if self.norm_topk_prob:
            w = w / w.sum(dim=-1, keepdim=True)
        # Switch-style load balance aux loss (fp32, per step)
        frac = torch.zeros(probs.shape[-1], device=x.device, dtype=torch.float32)
        frac.scatter_add_(0, idx.reshape(-1), torch.ones(idx.numel(), device=x.device))
        frac = frac / idx.numel()
        aux = probs.shape[-1] * torch.sum(frac * probs.mean(dim=0))
        return w.to(x.dtype), idx, aux, probs

    def _tile(self, xc: torch.Tensor, ic: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
        """One chunk of tokens through their gathered micro-experts (bf16 compute)."""
        wg = self.micro_gate[ic]
        wu = self.micro_up[ic]
        wd = self.micro_down[ic]
        if wg.dtype != xc.dtype:  # fp32-stored tables, bf16 compute
            wg, wu, wd = wg.to(xc.dtype), wu.to(xc.dtype), wd.to(xc.dtype)
        g = F.silu(torch.einsum("nd,nkjd->nkj", xc, wg))
        u = torch.einsum("nd,nkjd->nkj", xc, wu)
        mo = torch.einsum("nkj,nkhj->nkh", g * u, wd)
        return torch.einsum("nkh,nk->nh", mo, wc)

    def _expert_sum(self, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Weighted sum of selected micro-experts, token-chunked (spec 1.3).

        Training needs activation checkpointing per chunk: the gathered weight tensors are
        ~33.6 MB per token per tensor, and autograd would otherwise retain all of them
        (2048 tokens -> ~205 GB). With checkpointing only one chunk is alive at a time and
        the gather is recomputed in backward.
        """
        n = x.shape[0]
        outs = []
        grad_on = torch.is_grad_enabled() and self.training
        for s in range(0, n, self.chunk):
            xc = x[s : s + self.chunk]
            ic = idx[s : s + self.chunk]
            wc = w[s : s + self.chunk]
            if grad_on:
                outs.append(checkpoint(self._tile, xc, ic, wc, use_reentrant=False))
            else:
                outs.append(self._tile(xc, ic, wc))
        return torch.cat(outs, 0) if outs else torch.zeros_like(x)

    @property
    def gamma(self) -> float:
        g = self.gamma2
        return float(g.detach()) if isinstance(g, nn.Parameter) else float(g)

    def forward(self, hidden_states: torch.Tensor):
        b, seq, hid = hidden_states.shape
        x = hidden_states.reshape(-1, hid)

        if self.routing_mode == "lossless_group":
            logits = F.linear(x, self.coarse_router)                  # bf16 like the original
            probs = F.softmax(logits, dim=1, dtype=torch.float32)
            tw, ti = torch.topk(probs, self.top_k, dim=-1)
            off = torch.arange(self.S, device=x.device, dtype=ti.dtype)
            idx = (ti.unsqueeze(-1) * self.S + off).reshape(-1, self.top_k * self.S)
            w = tw.unsqueeze(-1).expand(-1, -1, self.S).reshape(-1, self.top_k * self.S).to(x.dtype)
            out = self._expert_sum(x, idx, w)
            aux = torch.zeros((), device=x.device)
            step2 = None
        else:
            w1, i1, aux1, p1 = self._route(x, self.router1, self.top_k1)
            h1 = self._expert_sum(x, i1, w1)
            out = h1
            aux = aux1
            step2 = None
            if self.chain_depth >= 2:
                w2, i2, aux2, p2 = self._route(h1, self.router2, self.top_k2)
                s2 = self._expert_sum(h1, i2, w2)
                out = h1 + self.gamma2 * s2
                aux = aux1 + aux2
                step2 = (i2, p2)
            if self.collect:
                rec = {"step1_idx": i1.detach().cpu()}
                if step2 is not None:
                    rec["step2_idx"] = step2[0].detach().cpu()
                self.collected.append(rec)
            idx = i1

        self.aux_loss = aux
        # router_logits for the block API: coarse-pooled micro probs
        with torch.no_grad():
            pooled = F.linear(x, self.coarse_router)
        return out.reshape(b, seq, hid), pooled


# --------------------------------------------------------------- orig-64 CoE (no splitting)
def moe_sum(experts, x, router_w=None, k=None, norm_topk_prob=False, idx=None, weights=None):
    """Same maths as OlmoeSparseMoeBlock's per-expert loop, but with an arbitrary router /
    selection. x: [N, H]. Returns (out, logits)."""
    if idx is None:
        logits = F.linear(x, router_w)
        probs = F.softmax(logits, dim=1, dtype=torch.float32)
        tw, idx = torch.topk(probs, k, dim=-1)
        if norm_topk_prob:
            tw = tw / tw.sum(dim=-1, keepdim=True)
        weights = tw.to(x.dtype)
    else:
        logits = F.linear(x, router_w) if router_w is not None else None
    out = torch.zeros_like(x)
    for e in range(len(experts)):
        tok, slot = torch.where(idx == e)
        if tok.numel() == 0:
            continue
        y = experts[e](x[tok]) * weights[tok, slot].unsqueeze(-1)
        out.index_add_(0, tok, y.to(out.dtype))
    return out, logits


class OrigCoE(nn.Module):
    """CoE on the ORIGINAL 64 pretrained experts (no slicing).

    Step 1 = the untouched pretrained block (router + top-8), so with gamma2 == 0 the layer
    output is bit-identical to the original model.
    Step 2 = a second router (exact copy of step 1 at init) selecting top_k2 experts on the
    residual state h1 (spec v1.4 option A), sharing the SAME expert table, added with a
    learnable scale initialised at 0.
    """

    def __init__(self, base_mlp, top_k2=None, learnable_gamma=True, gamma2=0.0,
                 flat_k=None, step2_input="h1"):
        super().__init__()
        self.base = base_mlp
        # "h1" = option A as specified in spec v1.4 (route on the MLP delta alone)
        # "x_plus_h1" = full state (block input + this layer's delta): same magnitude as x,
        #               so the second pass produces expert sums comparable to step 1
        self.step2_input = step2_input
        self._diag_done = False
        self.num_experts = base_mlp.num_experts
        self.top_k = base_mlp.top_k
        self.norm_topk_prob = base_mlp.norm_topk_prob
        self.mode = "flat" if flat_k else "coe"
        self.top_k2 = top_k2 or base_mlp.top_k
        self.flat_k = flat_k
        if self.mode == "coe":
            self.router2 = nn.Parameter(base_mlp.gate.weight.detach().clone())
            if learnable_gamma:
                self.gamma2 = nn.Parameter(torch.zeros(()))
            else:
                self.gamma2 = float(gamma2)
        else:
            self.router2 = None
            self.gamma2 = 0.0
        self.learnable_gamma = learnable_gamma
        self.collect = False
        self.collected: list[dict] = []
        self.aux_loss = torch.zeros(())

    @property
    def gamma(self):
        g = self.gamma2
        return float(g.detach()) if isinstance(g, nn.Parameter) else float(g)

    def forward(self, hidden_states):
        b, seq, hid = hidden_states.shape
        x = hidden_states.reshape(-1, hid)

        if self.mode == "flat":
            # equal-compute control: ONE pass over flat_k experts (the pretrained top-8 pass is
            # skipped, otherwise this arm would cost more than the CoE arm), weight mass
            # rescaled to the top-k baseline's mass so the layer output scale is unchanged
            logits1 = F.linear(x, self.base.gate.weight)
            probs = F.softmax(logits1.float(), dim=1, dtype=torch.float32)
            tw, idx = torch.topk(probs, self.flat_k, dim=-1)
            mass_k = probs.topk(self.top_k, dim=-1).values.sum(-1, keepdim=True)
            mass_f = tw.sum(-1, keepdim=True)
            tw = tw * (mass_k / mass_f)
            w = tw.to(x.dtype)
            out, _ = moe_sum(self.base.experts, x, idx=idx, weights=w)
            self.aux_loss = torch.zeros((), device=x.device)
            return out.reshape(b, seq, hid), logits1

        h1, logits1 = self.base(hidden_states)      # untouched pretrained path (step 1)
        h1 = h1.reshape(-1, hid) if h1.dim() == 3 else h1
        inp2 = x + h1 if self.step2_input == "x_plus_h1" else h1
        logits2 = F.linear(inp2, self.router2)
        probs2 = F.softmax(logits2, dim=1, dtype=torch.float32)
        tw2, idx2 = torch.topk(probs2, self.top_k2, dim=-1)
        if self.norm_topk_prob:
            tw2 = tw2 / tw2.sum(dim=-1, keepdim=True)
        frac = torch.zeros(self.num_experts, device=x.device, dtype=torch.float32)
        frac.scatter_add_(0, idx2.reshape(-1), torch.ones(idx2.numel(), device=x.device))
        frac = frac / idx2.numel()
        aux = self.num_experts * torch.sum(frac * probs2.mean(dim=0))
        s2, _ = moe_sum(self.base.experts, inp2, idx=idx2, weights=tw2.to(h1.dtype))
        if not self._diag_done:
            with torch.no_grad():
                n = lambda t: float(t.detach().float().norm(dim=-1).mean())
                print(f"  [norms per token] ||x||={n(x):.3f} ||h1||={n(h1):.3f} "
                      f"||step2_in||={n(inp2):.3f} ||s2||={n(s2):.3f} "
                      f"gamma={self.gamma:.3f} -> ||gamma*s2||={abs(self.gamma)*n(s2):.3f}", flush=True)
            self._diag_done = True
        out = h1 + self.gamma2 * s2
        self.aux_loss = aux
        if self.collect:
            idx1 = torch.topk(F.softmax(logits1.float(), dim=-1), self.top_k, dim=-1).indices
            self.collected.append({"step1_idx": idx1.detach().cpu(),
                                   "step2_idx": idx2.detach().cpu()})
        return out.reshape(b, seq, hid), logits1


# --------------------------------------------------------------------------- data
def build_texts(args, tok, tiny: bool):
    from datasets import load_dataset

    if tiny:
        txt = ("the quick brown fox jumps over the lazy dog. " * 4000)
        ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
        need = 32 * args.seq_len
        ids = ids[:need]
        return (
            ids[: need // 2].reshape(-1, args.seq_len),
            ids[need // 2 :].reshape(-1, args.seq_len),
            [("What is 2+2?", "4")] * 8,
        )

    tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    tr_txt = "\n\n".join(t for t in tr["text"] if t.strip())
    te_txt = "\n\n".join(t for t in te["text"] if t.strip())
    tr_ids = tok(tr_txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
    te_ids = tok(te_txt, return_tensors="pt", add_special_tokens=False).input_ids[0]

    n_train = args.steps * args.batch
    have = tr_ids.numel() // args.seq_len
    if have >= n_train:
        train_ids = tr_ids[: n_train * args.seq_len].reshape(n_train, args.seq_len)
    else:  # cycle the corpus
        reps = math.ceil(n_train / have)
        base = tr_ids[: have * args.seq_len].reshape(have, args.seq_len)
        train_ids = base.repeat(reps, 1)[:n_train]
    n_val = args.val_windows
    val_ids = te_ids[: n_val * args.seq_len].reshape(n_val, args.seq_len)

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    n = min(args.gsm8k_n, len(gsm))
    pairs = [(gsm[i]["question"], gsm[i]["answer"].split("####")[-1].strip()) for i in range(n)]
    return train_ids, val_ids, pairs


# --------------------------------------------------------------------------- eval
def make_batches(ids: torch.Tensor, bs: int):
    return [ids[i : i + bs] for i in range(0, ids.shape[0], bs)]


@torch.no_grad()
def eval_ppl(model, batches, dev):
    """Returns (ppl, per-window mean NLL). The per-window NLL enables a paired bootstrap
    between arms on the identical windows."""
    tot, n, per_win = 0.0, 0, []
    for ids in batches:
        logits = model(input_ids=ids).logits.float()
        lg, tg = logits[:, :-1], ids[:, 1:]
        nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction="none")
        nll = nll.reshape(lg.shape[0], -1)
        per_win.extend(nll.mean(dim=1).tolist())
        tot += nll.sum().item()
        n += tg.numel()
        del logits, lg, nll
    return math.exp(tot / n), per_win


@torch.no_grad()
def eval_gsm8k_nll(model, tok, pairs, dev):
    if not pairs:
        return float("nan")
    tot, n = 0.0, 0
    for q, a in pairs:
        prompt = f"Question: {q}\nAnswer:"
        pi = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        full = tok(prompt + " " + a, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        labels = full.clone()
        labels[:, : pi.shape[1]] = -100
        out = model(input_ids=full, labels=labels)
        tot += out.loss.item() * int((labels != -100).sum().item())
        n += int((labels != -100).sum().item())
    return tot / n


@torch.no_grad()
def eval_routing(micro, model, val_batches, dev, n_micro):
    micro.collect = True
    micro.collected = []
    for ids in val_batches:
        model(input_ids=ids)
    micro.collect = False
    recs = micro.collected
    micro.collected = []
    if not recs:
        return {}
    all_idx = torch.cat([r["step1_idx"] for r in recs], 0)
    counts = torch.bincount(all_idx.reshape(-1), minlength=n_micro).float()
    usage = counts / counts.sum()
    nz = usage[usage > 0]
    ent = float(-(nz * nz.log()).sum())
    top1 = float(usage.sort(descending=True).values[: max(1, n_micro // 100)].sum())
    res = {
        "union_coverage_pct": float((usage > 0).float().mean().item() * 100),
        "effective_count_pct": float(math.exp(ent) / n_micro * 100),
        "top1pct_share_pct": top1 * 100,
        "tokens_measured": int(all_idx.shape[0]),
    }
    if "step2_idx" in recs[0]:
        cont = []
        for r in recs:
            s1, s2 = r["step1_idx"], r["step2_idx"]
            covered = (s2.unsqueeze(-1) == s1.unsqueeze(1)).any(-1).sum(-1).float()
            cont.append(covered / s2.shape[-1])
        res["mean_step2_covered_by_step1"] = float(torch.cat(cont).mean().item())
        js = []
        for r in recs:
            s1, s2 = r["step1_idx"], r["step2_idx"]
            inter = (s1.unsqueeze(-1) == s2.unsqueeze(1)).any(-1).sum(-1).float()
            union = s1.shape[-1] + s2.shape[-1] - inter  # step widths may differ (v1.3)
            js.append((inter / union))
        res["mean_step1_step2_jaccard"] = float(torch.cat(js).mean().item())
    return res


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="micro_flat",
                    choices=["orig", "micro_flat", "micro_coe", "micro_coe_v13", "micro_lossless",
                            "orig_coe", "orig_flat16"])
    ap.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125")
    ap.add_argument("--layer-idx", type=int, default=8)
    ap.add_argument("--slices-per-expert", type=int, default=16)
    ap.add_argument("--chain-depth", type=int, default=0)  # 0 = infer from arm
    ap.add_argument("--top-k-per-step", type=int, default=0)
    ap.add_argument("--gamma2", type=float, default=0.1)
    ap.add_argument("--learnable-gamma", action="store_true",
                    help="v1.3: gamma2 is a parameter initialised at 0 (chain starts as identity)")
    ap.add_argument("--top-k-step1", type=int, default=0)
    ap.add_argument("--top-k-step2", type=int, default=0)
    ap.add_argument("--router2-init", default="broadcast_noise", choices=["broadcast_noise", "copy"])
    ap.add_argument("--step2-input", default="h1", choices=["h1", "x_plus_h1"],
                    help="h1 = spec v1.4 option A; x_plus_h1 = full state (block input + delta)")
    ap.add_argument("--flat-k", type=int, default=0,
                    help="orig_flat16 equal-compute control: one pass over flat_k experts")
    ap.add_argument("--chunk", type=int, default=16,
                    help="tokens per gather chunk; VRAM ~ chunk*K*d_micro*H*2B*3. "
                         "K=128 (micro_flat) needs chunk<=8 on a 24 GB card, "
                         "K=64 (micro_coe) fits chunk=16")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--val-windows", type=int, default=50)
    ap.add_argument("--gsm8k-n", type=int, default=200)
    ap.add_argument("--lr-experts", type=float, default=5e-5)
    ap.add_argument("--lr-router", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--lb-coef", type=float, default=0.01)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto",
                    choices=["auto", "bfloat16", "float16"],
                    help="auto = bf16 on sm80+, fp16 otherwise (Colab T4)")
    ap.add_argument("--tiny", action="store_true", help="tiny random model self-test")
    ap.add_argument("--preflight-steps", type=int, default=0)
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    if args.chain_depth == 0:
        args.chain_depth = 2 if args.arm in ("micro_coe", "micro_coe_v13") else 1
    if args.top_k_per_step == 0:
        args.top_k_per_step = 64 if args.chain_depth == 2 else 128
    # arm micro_coe_v13 = spec v1.3 proposal: same start as orig/flat + live second step
    if args.arm == "micro_coe_v13":
        args.learnable_gamma = True
        args.router2_init = "copy"
        args.gamma2 = 0.0
        if args.top_k_step1 == 0:
            args.top_k_step1 = 128          # iso-compute now lives in step 1 (8 coarse groups)
        if args.top_k_step2 == 0:
            args.top_k_step2 = 64

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.dtype == "auto":
        sm = torch.cuda.get_device_capability()[0] if dev == "cuda" else 0
        dt = torch.bfloat16 if sm >= 8 else torch.float16
    else:
        dt = getattr(torch, args.dtype)
    if dt == torch.float16 and dev == "cuda":
        print("[warn] fp16 requested (sm<80, e.g. T4): training is unverified in fp16; "
              "prefer an Ampere+ GPU (L4/A100) if available")
    steps = args.steps if args.preflight_steps == 0 else args.preflight_steps
    t_start = time.time()

    # ---------------- model ----------------
    if args.tiny:
        cfg = OlmoeConfig(vocab_size=512, hidden_size=128, intermediate_size=64,
                          num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
                          num_experts=8, num_experts_per_tok=2, norm_topk_prob=False)
        tok = AutoTokenizer.from_pretrained(args.model_id)
        model = OlmoeForCausalLM(cfg).to(device=dev, dtype=dt)
        args.layer_idx = 2
        args.seq_len = 32
        args.batch = 2
        args.val_windows = 4
        args.gsm8k_n = 2
        args.lr_experts, args.lr_router = 1e-3, 1e-3
        steps = min(steps, 5)
        args.eval_every = 2
        tiny_vocab = cfg.vocab_size
    else:
        tok = AutoTokenizer.from_pretrained(args.model_id)
        model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dt, device_map=dev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.eval()
    model.config.use_cache = False

    for p in model.parameters():
        p.requires_grad_(False)

    blk = model.model.layers[args.layer_idx]
    orig_mlp = blk.mlp
    if args.arm == "orig":
        for p in orig_mlp.parameters():
            p.requires_grad_(True)
        module = orig_mlp
        groups = [{"params": list(orig_mlp.parameters()), "lr": args.lr_experts}]
        micro = None
    elif args.arm in ("orig_coe", "orig_flat16"):
        for p in orig_mlp.parameters():
            p.requires_grad_(True)
        if args.arm == "orig_flat16":
            flat_k = min(args.flat_k or 16, orig_mlp.num_experts)
            module = OrigCoE(orig_mlp, flat_k=flat_k).to(device=dev)
            groups = [{"params": list(orig_mlp.parameters()), "lr": args.lr_experts}]
        else:
            # gamma2 == 0 -> learnable gate initialised at 0 (same start as orig).
            # gamma2 >  0 -> FIXED scale (no learning), used for the forced-gamma sweep that
            # separates "the chain cannot help" from "the optimiser turned it off".
            learnable = args.gamma2 == 0.0
            module = OrigCoE(orig_mlp, top_k2=args.top_k_step2 or orig_mlp.top_k,
                             learnable_gamma=learnable, gamma2=args.gamma2,
                             step2_input=args.step2_input).to(device=dev)
            rt = [module.router2]
            if isinstance(module.gamma2, nn.Parameter):
                rt.append(module.gamma2)
            groups = [
                {"params": list(orig_mlp.parameters()), "lr": args.lr_experts},
                {"params": rt, "lr": args.lr_router},
            ]
        blk.mlp = module
        micro = module
    else:
        micro = MicroLayer(
            orig_mlp,
            slices_per_expert=args.slices_per_expert,
            chain_depth=args.chain_depth,
            top_k_per_step=args.top_k_per_step,
            gamma2=args.gamma2,
            chunk=args.chunk,
            top_k_step1=args.top_k_step1 or None,
            top_k_step2=args.top_k_step2 or None,
            learnable_gamma=args.learnable_gamma,
            router2_init=args.router2_init,
            routing_mode="lossless_group" if args.arm == "micro_lossless" else "free_micro",
        ).to(device=dev, dtype=dt)
        blk.mlp = micro
        module = micro
        exp_params = [micro.micro_gate, micro.micro_up, micro.micro_down]
        rt_params = [micro.router1] + ([micro.router2] if args.chain_depth >= 2 else [])
        if isinstance(micro.gamma2, nn.Parameter):
            rt_params.append(micro.gamma2)
        if args.arm == "micro_lossless":
            for p in exp_params + rt_params:
                p.requires_grad_(False)
            groups = []
        else:
            groups = [
                {"params": exp_params, "lr": args.lr_experts},
                {"params": rt_params, "lr": args.lr_router},
            ]
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.train()

    # ---------------- data ----------------
    train_ids, val_ids, gsm_pairs = build_texts(args, tok, args.tiny)
    if args.tiny:
        train_ids = train_ids % tiny_vocab
        val_ids = val_ids % tiny_vocab
        gsm_pairs = []  # real tokenizer ids would exceed the tiny vocab
    train_ids = train_ids.to(dev)
    val_ids = val_ids.to(dev)
    val_batches = make_batches(val_ids, args.batch)
    gsm_small = gsm_pairs[: min(len(gsm_pairs), 20 if args.tiny else args.gsm8k_n)]

    # ---------------- optimizer ----------------
    optim = None
    if groups:
        try:
            import bitsandbytes as bnb

            optim = bnb.optim.Adam8bit(groups, betas=(0.9, 0.95))
            optim_name = f"Adam8bit(bnb {bnb.__version__})"
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] bitsandbytes unavailable ({exc}); falling back to AdamW")
            optim = torch.optim.AdamW(groups, betas=(0.9, 0.95))
            optim_name = "AdamW"
    else:
        optim_name = "none(frozen self-test)"

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, steps - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    print(f"arm={args.arm} C={args.chain_depth} topk/step={args.top_k_per_step} "
          f"S={args.slices_per_expert} chunk={args.chunk} steps={steps} batch={args.batch} "
          f"seq={args.seq_len}")
    print(f"trainable params = {n_train/1e6:.2f}M | optim = {optim_name} | "
          f"grad_ckpt = {args.grad_checkpointing} | torch {torch.__version__}")

    # ---------------- step 0 eval ----------------
    model.eval()
    ppl0, nll0 = eval_ppl(model, val_batches, dev)
    gsm0 = eval_gsm8k_nll(model, tok, gsm_small, dev)
    n_slots = getattr(micro, 'n_micro', None) or getattr(micro, 'num_experts', 64)
    routing0 = eval_routing(micro, model, val_batches, dev, n_slots) if micro is not None and args.arm != "micro_lossless" else {}
    model.train()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"[step 0] val_ppl={ppl0:.4f} gsm8k_nll={gsm0:.4f} routing={routing0}")
    t_after_eval0 = time.time()

    # ---------------- training ----------------
    curve = []
    n_windows = train_ids.shape[0]
    t_train0 = time.time()
    for step in range(steps):
        idxs = [(step * args.batch + j) % n_windows for j in range(args.batch)]
        ids = train_ids[idxs]
        f = lr_at(step)
        if "initial_lr" not in optim.param_groups[0]:
            for g in optim.param_groups:
                g["initial_lr"] = g["lr"]
        for g in optim.param_groups:
            g["lr"] = g["initial_lr"] * f

        out = model(input_ids=ids, labels=ids)
        loss = out.loss
        aux = module.aux_loss if micro is not None else torch.zeros((), device=dev)
        total = loss + args.lb_coef * aux.to(loss.device)
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], args.grad_clip
        )
        optim.step()
        optim.zero_grad(set_to_none=True)

        if step % 25 == 0 or step == steps - 1:
            el = time.time() - t_train0
            print(f"  step {step:5d} loss={loss.item():.4f} aux={float(aux.detach() if torch.is_tensor(aux) else aux):.4f} "
                  f"gnorm={float(gn):.3f} lr={optim.param_groups[0]['lr']:.2e} "
                  f"gamma={(micro.gamma if micro is not None else 0.0):+.4f} "
                  f"| {el:.0f}s ({el/max(1,step+1):.2f}s/step)")
        curve.append({"step": step, "loss": loss.item(), "aux": float(aux), "gnorm": float(gn)})

        if (step + 1) % args.eval_every == 0 and step + 1 < steps:
            model.eval()
            p, _ = eval_ppl(model, val_batches, dev)
            model.train()
            print(f"  [eval @ {step+1}] val_ppl={p:.4f}")
            curve.append({"step": step + 1, "val_ppl": p})

    t_train = time.time() - t_train0

    # ---------------- final eval ----------------
    model.eval()
    ppl1, nll1 = eval_ppl(model, val_batches, dev)
    gsm1 = eval_gsm8k_nll(model, tok, gsm_small, dev)
    routing1 = eval_routing(micro, model, val_batches, dev, n_slots) if micro is not None and args.arm != "micro_lossless" else {}
    peak = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0.0
    tok_per_s = (steps * args.batch * args.seq_len) / max(1e-9, t_train)
    print(f"[final] val_ppl={ppl1:.4f} (start {ppl0:.4f}) gsm8k_nll={gsm1:.4f} "
          f"(start {gsm0:.4f}) routing={routing1}")
    print(f"peak_vram={peak:.0f} MB | train {tok_per_s:.0f} tok/s | {t_train:.0f}s")

    res = {
        "spec": "v1.2", "arm": args.arm, "tag": args.tag, "args": vars(args),
        "trainable_params": n_train, "optimizer": optim_name,
        "val_ppl_start": ppl0, "val_ppl_final": ppl1,
        "nll_start_per_window": nll0, "nll_final_per_window": nll1,
        "gsm8k_nll_start": gsm0, "gsm8k_nll_final": gsm1,
        "routing_start": routing0, "routing_final": routing1,
        "gamma2_final": (micro.gamma if micro is not None else None),
        "peak_vram_mb": peak, "train_tokens_per_s": tok_per_s,
        "train_seconds": t_train, "wall_seconds": time.time() - t_start,
        "curve": curve,
    }
    outp = pathlib.Path(args.out_dir)
    outp.mkdir(parents=True, exist_ok=True)
    name = f"stage1_{args.arm}{('_' + args.tag) if args.tag else ''}.json"
    (outp / name).write_text(json.dumps(res, indent=2))
    print(f"results -> {outp / name}\nDONE")


if __name__ == "__main__":
    main()
