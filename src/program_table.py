"""Threshold-triggered Chain Program Table (spec/come_v4_recombination_spec.md
§2.3 / §2.4): the writable half of ReCo-PEER.

The frozen micro-expert pool is the *basis*; a write never touches it. Instead
every new fact batch (or fact) gets an entry ``(c_m, pi^(m))``:

  c_m      address key -- the normalised mean query of the write positions
  pi^(m)   an ordered chain: per step a candidate set of frozen expert ids and
           the mixing weights over that set. The same set every step, so what
           the entry learns *is* the order.

    h^(0) = h_in
    h^(t) = h^(t-1) + gamma_t * sum_j w_tj * e_j(h^(t-1) + p_t)

Reading a position goes through a strict similarity gate
``s_max = max_m cos(q, c_m)``:

  s_max < tau   the entry does not fire; the layer adds *exactly* zero, so the
                output is bit-for-bit the output without the program table
  s_max >= tau  gate g = sigma(kappa * (s_max - tau)), program delta * g added

Revoking a segment is deleting its entries (`remove_program`). The basis and
the other entries were never overwritten, so there is no weight delta to
subtract and the removed facts go back to being exactly unseen.

Chain depth C = 1 makes the table an unordered set of experts (addition
commutes); C >= 2 is what makes ordering a real degree of freedom, because
e_B(h + e_A(h)) != e_A(h + e_B(h)).
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


def candidate_pool_from_scores(scores: torch.Tensor, size: int) -> torch.Tensor:
    """Top-`size` expert ids by activation score, ascending for determinism."""
    return scores.topk(min(size, scores.numel())).indices.sort().values


class ChainProgramTable(nn.Module):
    """One ordered chain program per registered entry, all sharing the frozen
    expert basis supplied through `lookup`.

    Every per-entry tensor lives in a `nn.ParameterList`, so an *empty* table
    contributes no keys to `state_dict` -- a v3 warm-up checkpoint still loads
    into a v4 layer unchanged (see parallel_mount.load_memory_state_dict).
    """

    def __init__(self, cfg: Config, d_model: int):
        super().__init__()
        self.cfg = cfg
        self.d_model = d_model
        self.d_q = cfg.query_dim
        self.C = cfg.program_chain_depth or cfg.chain_depth
        self.k = cfg.program_k_per_step or cfg.top_k_per_step
        self.P = cfg.program_candidate_pool
        self.mode = cfg.reordering_mode
        self.tau = cfg.program_routing_threshold
        self.kappa = cfg.program_gate_sharpness
        self.allow_step_scalars = cfg.allow_step_scalars
        self.use_step_encoding = cfg.use_step_encoding
        self.max_entries = cfg.program_max_entries
        self.gamma_init = cfg.residual_lambda / math.sqrt(self.C)

        self.logits = nn.ParameterList()  # [C, P] mixing logits (trainable)
        self.keys = nn.ParameterList()  # [d_q] address key c_m (frozen)
        self.slot_ids = nn.ParameterList()  # [C, P] frozen expert ids (frozen)
        self.step_scales = nn.ParameterList()  # [C] gamma_t, only if allow_step_scalars
        self.step_pos = nn.ParameterList()  # [C, d_model] p_t, only if use_step_encoding
        self.segments: List[int] = []  # plain python list: which stream segment an entry belongs to
        # "strict": the tau gate decides. "open": entries fire wherever they are the
        # nearest address (used only while *writing*, so a small gate at the write
        # positions cannot starve the chain of gradient).
        self.gate_mode = "strict"
        self.enabled = True
        self.lengths: List[int] = []  # how many write batches an entry was registered from
        self.last: dict = {}

    # ---------- bookkeeping ----------

    def __len__(self) -> int:
        return len(self.logits)

    def to_dict(self) -> dict:
        return {
            "entries": len(self.logits),
            "chain_depth": self.C,
            "k_per_step": self.k,
            "candidate_pool": self.P,
            "reordering_mode": self.mode,
            "program_routing_threshold": self.tau,
            "gate_sharpness": self.kappa,
            "allow_step_scalars": self.allow_step_scalars,
            "use_step_encoding": self.use_step_encoding,
            "segments": list(self.segments),
            "lengths": list(self.lengths),
            "trainable_params": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def add_program(
        self,
        address: torch.Tensor,
        slot_ids: torch.Tensor,
        segment_id: int = 0,
        logits: Optional[torch.Tensor] = None,
        n_facts: int = 0,
    ) -> int:
        """Register one entry. `address` [d_q], `slot_ids` [C, P]."""
        assert len(self.logits) < self.max_entries, (
            f"program table is full ({self.max_entries} entries); raise program_max_entries"
        )
        assert address.shape[-1] == self.d_q, f"address must be [d_q={self.d_q}]"
        slot_ids = slot_ids.to(torch.long)
        assert tuple(slot_ids.shape) == (self.C, self.P), (
            f"slot_ids must be [C={self.C}, P={self.P}], got {tuple(slot_ids.shape)}"
        )
        if logits is None:
            # deterministic per-step jitter so the C steps do not start identical
            logits = torch.empty(self.C, self.P, device=address.device)
            g = torch.Generator(device="cpu").manual_seed(1234)
            logits.copy_(torch.randn(self.C, self.P, generator=g) * 0.02)
        self.logits.append(nn.Parameter(logits.detach().clone()))
        self.keys.append(nn.Parameter(F.normalize(address.detach().float(), dim=-1), requires_grad=False))
        self.slot_ids.append(nn.Parameter(slot_ids.detach().clone(), requires_grad=False))
        if self.allow_step_scalars:
            self.step_scales.append(
                nn.Parameter(torch.full((self.C,), self.gamma_init, device=address.device))
            )
        if self.use_step_encoding:
            # deterministic per-step jitter, not zeros: identical step encodings would leave the
            # C steps symmetric and they would learn the same thing (see chain_diagnostics)
            gpos = torch.Generator().manual_seed(4321)
            self.step_pos.append(
                nn.Parameter(
                    (torch.randn(self.C, self.d_model, generator=gpos) * 0.02).to(address.device)
                )
            )
        self.segments.append(int(segment_id))
        self.lengths.append(int(n_facts))
        return len(self.logits) - 1

    def _keep(self, keep: Sequence[int]) -> None:
        keep = list(keep)
        self.logits = nn.ParameterList([self.logits[i] for i in keep])
        self.keys = nn.ParameterList([self.keys[i] for i in keep])
        self.slot_ids = nn.ParameterList([self.slot_ids[i] for i in keep])
        if len(self.step_scales):
            self.step_scales = nn.ParameterList([self.step_scales[i] for i in keep])
        if len(self.step_pos):
            self.step_pos = nn.ParameterList([self.step_pos[i] for i in keep])
        self.segments = [self.segments[i] for i in keep]
        self.lengths = [self.lengths[i] for i in keep]

    def remove_program(self, segment_id: int) -> int:
        """Zero-residual revocation: drop every entry of `segment_id` (§2.4).

        Nothing else is touched, so a fact whose only entry this was reads
        exactly as it did before it was written. Returns how many were removed.
        """
        keep = [i for i, s in enumerate(self.segments) if s != segment_id]
        removed = len(self.segments) - len(keep)
        if removed:
            self._keep(keep)
        return removed

    def remove_index(self, index: int) -> int:
        if index < 0:
            index += len(self.segments)
        assert 0 <= index < len(self.segments), f"no program entry {index}"
        self._keep([i for i in range(len(self.segments)) if i != index])
        return 1

    def clear(self) -> None:
        self._keep([])

    # ---------- Test 2: order permutation ----------

    @torch.no_grad()
    def order_permutation(self, mode: str = "reverse", seed: int = 0) -> List[List[int]]:
        """Rewrite every entry's chain with permuted step order, keeping each
        step's expert set and weights (so only the *order* changes).

        Returns the permutations applied (one list per entry) -- pass them to
        `restore_order` together with the snapshot to get the original back.
        """
        assert mode in {"reverse", "shuffle"}, mode
        applied = []
        for m in range(len(self.logits)):
            perm = (
                list(range(self.C - 1, -1, -1))
                if mode == "reverse"
                else torch.randperm(self.C, generator=torch.Generator().manual_seed(seed + m)).tolist()
            )
            applied.append(perm)
            idx = torch.tensor(perm)
            for lst in (self.logits, self.slot_ids, self.step_scales, self.step_pos):
                if m < len(lst):
                    lst[m].data = lst[m].data[idx].clone()
        return applied

    @torch.no_grad()
    def restore_order(self, applied: List[List[int]]) -> None:
        """Undo `order_permutation`, so Test 2 can measure the same chain twice."""
        for m, perm in enumerate(applied):
            inverse = [0] * len(perm)
            for pos, src in enumerate(perm):
                inverse[src] = pos
            idx = torch.tensor(inverse)
            for lst in (self.logits, self.slot_ids, self.step_scales, self.step_pos):
                if m < len(lst):
                    lst[m].data = lst[m].data[idx].clone()

    # ---------- forward ----------

    @torch.no_grad()
    def chain_diagnostics(self) -> List[dict]:
        """Per entry: do the C steps actually differ?

        Test 2 only means something if they do. Two symptoms of a degenerate chain
        (all steps selecting the same experts with the same weights, so the order
        cannot matter): a high Jaccard overlap between consecutive steps' selected
        experts and a mean weight gap of ~0. Reported per entry.
        """
        out = []
        for m in range(len(self.logits)):
            ids = self.slot_ids[m]
            w = torch.stack([self._step_weights(self.logits[m][t]) for t in range(self.C)])
            chosen = [set(ids[t][w[t] > 0].tolist()) for t in range(self.C)]
            jaccard, gap = [], []
            for t in range(1, self.C):
                a, b = chosen[t], chosen[t - 1]
                jaccard.append(len(a & b) / max(len(a | b), 1))
                gap.append(float((w[t] - w[0]).abs().mean()))
            out.append(
                {
                    "entry": m,
                    "segment": self.segments[m] if m < len(self.segments) else None,
                    "selected_overlap_jaccard": jaccard,
                    "mean_abs_weight_gap_vs_step0": gap,
                    "steps_degenerate": bool(gap) and max(gap) < 1e-6,
                }
            )
        return out

    def _key_matrix(self) -> torch.Tensor:
        return torch.stack([F.normalize(k, dim=-1) for k in self.keys])  # [M, d_q]

    @torch.no_grad()
    def similarity(self, q_addr: torch.Tensor) -> torch.Tensor:
        """cos(q, c_m) for every entry: [..., M]."""
        return F.normalize(q_addr.float(), dim=-1) @ self._key_matrix().t().to(q_addr.device)

    def _step_weights(self, logits: torch.Tensor) -> torch.Tensor:
        """[P] mixing weights for one chain step."""
        if self.mode == "soft_topk_chain":
            return F.softmax(logits, dim=-1)  # every candidate expert contributes softly
        p = F.softmax(logits, dim=-1)
        if self.k >= logits.numel():
            return p
        # discrete_ste / permutation_pair: the forward value is the hard top-k
        # normalisation, the gradient is the straight-through estimate -- the full softmax
        # Jacobian, so candidates outside the top-k still get a gradient. (Renormalising the
        # masked probabilities alone would give a *constant* weight, hence zero gradient,
        # whenever k = 1, which is exactly the permutation_pair case.)
        kth = logits.topk(self.k).values[-1]
        hard = p.detach() * (logits.detach() >= kth)
        hard = hard / hard.sum().clamp_min(1e-9)
        return hard + (p - p.detach())

    def _chain(self, x: torch.Tensor, m: int, lookup) -> torch.Tensor:
        """Ordered composition of frozen experts over [n, d] tokens; returns the
        delta (output minus input), i.e. it composes as h^(C) - h^(0)."""
        h = x
        for t in range(self.C):
            down, up = lookup(self.slot_ids[m][t])  # [P, d], [P, d]
            inp = h + self.step_pos[m][t] if self.use_step_encoding else h
            act = torch.sigmoid(inp @ down.t())  # [n, P]  (e_j(h) = sigma(u_j . h))
            w = self._step_weights(self.logits[m][t])  # [P]
            expert_out = act.unsqueeze(-1) * up.unsqueeze(0)  # [n, P, d]
            step = (w.view(1, -1, 1) * expert_out).sum(1)  # [n, d]
            gamma = self.step_scales[m][t] if self.allow_step_scalars else self.gamma_init
            h = h + gamma * step
        return h - x

    def forward(self, x: torch.Tensor, q_addr: torch.Tensor, lookup) -> torch.Tensor:
        """Program delta for the layer input `x` [B, T, d] addressed by
        `q_addr` [B, T, d_q]. Exactly zero where no entry fires."""
        zero = torch.zeros_like(x)
        if not self.enabled or len(self.logits) == 0:
            return zero
        B, T, d = x.shape
        flat_x = x.reshape(-1, d)
        sim = self.similarity(q_addr.reshape(-1, q_addr.shape[-1]))  # [n, M]
        s_max, sel = sim.max(dim=-1)
        if self.gate_mode == "open":
            # writing only: every position reads its nearest entry at full strength, so a
            # threshold the data cannot clear cannot starve the chain of gradient
            hit = torch.ones_like(s_max, dtype=torch.bool)
            gate = torch.ones_like(s_max)
        else:
            hit = s_max >= self.tau
            if not bool(hit.any()):
                self.last = {"s_max": s_max.detach(), "hit_frac": 0.0, "programs_used": 0}
                return zero
            gate = torch.sigmoid(self.kappa * (s_max - self.tau))
        out = torch.zeros_like(flat_x)
        used = 0
        for m in torch.unique(sel[hit]).tolist():
            tok = hit & (sel == m)
            rows = tok.nonzero().squeeze(-1)
            delta = self._chain(flat_x[tok], m, lookup)
            out = out.index_add(0, rows, delta * gate[tok].unsqueeze(-1))
            used += 1
        self.last = {"s_max": s_max.detach(), "gate": gate.detach(), "hit_frac": float(hit.float().mean()),
                     "programs_used": used}
        return out.view(B, T, d)

    # ---------- state_dict rebuild (v4 checkpoints) ----------

    def rebuild_from_state_keys(self, keys, device=None) -> int:
        """Create empty entries matching the shapes a checkpoint holds, so a v4
        snapshot loads into a freshly mounted layer. Mirrors append_grown_bank:
        structure first, weights second."""
        indices = sorted({int(k.split(".")[2]) for k in keys
                          if k.startswith("program_table.logits.") and k.count(".") == 2})
        if device is None:
            device = self.keys[0].device if len(self.keys) else torch.device("cpu")
        added = 0
        for _ in indices[len(self.logits):]:
            self.logits.append(nn.Parameter(torch.zeros(self.C, self.P, device=device)))
            self.keys.append(nn.Parameter(torch.zeros(self.d_q, device=device), requires_grad=False))
            self.slot_ids.append(
                nn.Parameter(torch.zeros(self.C, self.P, dtype=torch.long, device=device), requires_grad=False)
            )
            if self.allow_step_scalars:
                self.step_scales.append(nn.Parameter(torch.full((self.C,), self.gamma_init, device=device)))
            if self.use_step_encoding:
                self.step_pos.append(nn.Parameter(torch.zeros(self.C, self.d_model, device=device)))
            self.segments.append(0)
            self.lengths.append(0)
            added += 1
        return added
