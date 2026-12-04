"""Sum-of-Squares Bank Registry + Homogeneous Tile Batching, carried over
from the dynamicn repo (coe_peer_v2_dynamic_spec.md §2).

`DynamicCoEPEERLayer` is CoME's memory branch (spec/come_spec_v3.md §1.2):
instead of one fixed m^2 grid, it holds a list of `ExpertBank`s, each an
independent m_b^2 Product Key grid, retrieves an exact per-bank Top-k then
merges exactly into a Global Top-k (§2.2), and supports `add_bank(...)` to
grow a new Bank at runtime without touching existing Bank tensors or
indices (§2.3).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from config import Config
from program_table import ChainProgramTable
from routing_utils import QueryNorm, causal_window_mean


def product_key_topk_single_bank(
    q1: torch.Tensor,
    q2: torch.Tensor,
    keys1: torch.Tensor,
    keys2: torch.Tensor,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact two-stage Product Key retrieval for one bank of side `m`.

    q1, q2: [B, T, h, d_half]; keys1, keys2: [h, m, d_half].
    Returns (indices, scores), each [B, T, h, k_sub] with k_sub=min(top_k, m).
    """
    h, m, d_half = keys1.shape
    k_sub = min(top_k, m)

    s1 = torch.einsum("bthd,hmd->bthm", q1, keys1)
    s2 = torch.einsum("bthd,hmd->bthm", q2, keys2)

    top_s1, top_i1 = s1.topk(k_sub, dim=-1)
    top_s2, top_i2 = s2.topk(k_sub, dim=-1)

    cand_scores = (top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2)).flatten(-2)  # [B,T,h,k_sub*k_sub]
    cand_indices = (top_i1.unsqueeze(-1) * m + top_i2.unsqueeze(-2)).flatten(-2)

    best_scores, pos = cand_scores.topk(k_sub, dim=-1)
    best_indices = torch.gather(cand_indices, dim=-1, index=pos)
    return best_indices, best_scores


def product_key_topk_homogeneous_group(
    q1: torch.Tensor,
    q2: torch.Tensor,
    keys1: torch.Tensor,
    keys2: torch.Tensor,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched Product Key retrieval across G banks sharing the same side `m`.

    keys1, keys2: [G, h, m, d_half]. Returns (indices, scores), each
    [B, T, G, h, k_sub] -- same math as the single-bank version, vectorized
    over G so launching G separate kernels is avoided (§2.5).
    """
    g, h, m, d_half = keys1.shape
    k_sub = min(top_k, m)

    s1 = torch.einsum("bthd,ghmd->btghm", q1, keys1)
    s2 = torch.einsum("bthd,ghmd->btghm", q2, keys2)

    top_s1, top_i1 = s1.topk(k_sub, dim=-1)
    top_s2, top_i2 = s2.topk(k_sub, dim=-1)

    cand_scores = (top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2)).flatten(-2)  # [B,T,G,h,k_sub^2]
    cand_indices = (top_i1.unsqueeze(-1) * m + top_i2.unsqueeze(-2)).flatten(-2)

    best_scores, pos = cand_scores.topk(k_sub, dim=-1)
    best_indices = torch.gather(cand_indices, dim=-1, index=pos)
    return best_indices, best_scores  # [B, T, G, h, k_sub]


class ExpertBank(nn.Module):
    """A single m*m grid of single-neuron PEER micro-experts, plus its own
    per-chain-step Product Key sub-tables and optional learnable score bias
    (§2.1). `chain_depth` independent key tables let each CoE step route
    into this bank differently, same as V1's per-step routers."""

    def __init__(
        self,
        side: int,
        d_model: int,
        chain_depth: int,
        n_heads: int,
        query_dim: int,
        bank_bias_mode: str = "learnable",
    ):
        super().__init__()
        self.side = side
        self.n_experts = side * side
        self.d_model = d_model
        self.chain_depth = chain_depth
        self.d_half = query_dim // 2

        self.w_down = nn.Embedding(self.n_experts, d_model)
        self.w_up = nn.Embedding(self.n_experts, d_model)
        nn.init.normal_(self.w_down.weight, std=d_model ** -0.5)
        nn.init.normal_(self.w_up.weight, std=d_model ** -0.5)

        self.keys1 = nn.Parameter(
            torch.randn(chain_depth, n_heads, side, self.d_half) * (self.d_half ** -0.5)
        )
        self.keys2 = nn.Parameter(
            torch.randn(chain_depth, n_heads, side, self.d_half) * (self.d_half ** -0.5)
        )

        if bank_bias_mode == "learnable":
            self.bank_bias = nn.Parameter(torch.zeros(chain_depth, n_heads, 1))
        else:
            self.register_parameter("bank_bias", None)


class DynamicCoEPEERLayer(nn.Module):
    """Chunk-Guided CoE over a dynamic sum-of-squares PEER Bank pool.

    Two kinds of Banks:

    * base pool -- the banks from `cfg.bank_grid_sides`. They compete in one
      exact global Top-k with one shared softmax (v2 spec §2.2).
    * grown banks -- appended later by `add_bank`. They do NOT compete with
      the base pool: each retrieves its own top-`grown_k` slots and has its
      own softmax, and its output is simply added. Competing was the first
      design and it could not work: with one shared softmax a grown bank that
      wins a slot rescales every other slot's weight even with w_up = 0, so
      the mount-time identity forced the bank to be unroutable, and an
      unrouted bank never receives a gradient. Retrieval that is additive
      makes the identity exact (w_up = 0 contributes exactly 0, the base
      pool's top-k and softmax are untouched) and the bank trainable at once.
      The price: a grown bank answers every token (no routing isolation) and
      adds `grown_k` active slots per head and chain step.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.C = cfg.chain_depth
        self.h = cfg.n_retrieval_heads
        self.k = cfg.top_k_per_step
        self.query_dim = cfg.query_dim
        self.window = cfg.routing_window
        self.alpha = cfg.window_fusion_alpha
        self.bank_bias_mode = cfg.bank_bias_mode
        self.use_homogeneous_batching = cfg.use_homogeneous_batching
        self.n_base = len(cfg.bank_grid_sides)  # banks[:n_base] = base pool, the rest are grown
        self.grown_k = cfg.grown_bank_top_k or cfg.top_k_per_step

        self.banks = nn.ModuleList(
            [
                ExpertBank(m, cfg.d_model, cfg.chain_depth, cfg.n_retrieval_heads, cfg.query_dim, cfg.bank_bias_mode)
                for m in cfg.bank_grid_sides
            ]
        )

        n_routers = 1 if cfg.router_sharing == "shared" else cfg.chain_depth
        self.query_projs = nn.ModuleList(
            [nn.Linear(cfg.d_model, cfg.n_retrieval_heads * cfg.query_dim, bias=False) for _ in range(n_routers)]
        )
        self.query_norms = nn.ModuleList(
            [QueryNorm(cfg.n_retrieval_heads * cfg.query_dim, cfg.query_norm_type) for _ in range(n_routers)]
        )

        self.shared_expert: Optional[nn.Sequential] = None
        if cfg.n_shared_neurons > 0:
            self.shared_expert = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.n_shared_neurons),
                nn.GELU(),
                nn.Linear(cfg.n_shared_neurons, cfg.d_model),
            )

        # v4 ReCo-PEER: the frozen basis is read-only, new knowledge is written into
        # ordered chain programs mounted next to it (spec/come_v4_recombination_spec.md).
        # The table starts empty, so a layer without entries is the v3 layer exactly.
        assert cfg.basis_init_mode == "warmup_pool", (
            f"basis_init_mode={cfg.basis_init_mode} is not implemented yet: v4 starts from "
            "the warmed-up pool (Test 1 gates whether ffn_svd_split / hybrid_ortho is needed)"
        )
        self.program_table: Optional[ChainProgramTable] = (
            ChainProgramTable(cfg, cfg.d_model) if cfg.enable_program_table else None
        )
        if cfg.freeze_micro_experts:
            self.freeze_micro_experts()

        if cfg.residual_scale_mode == "inv_sqrt_c":
            self.register_buffer(
                "_gamma", torch.full((self.C,), cfg.residual_lambda / math.sqrt(self.C))
            )
        elif cfg.residual_scale_mode == "none":
            self.register_buffer("_gamma", torch.ones(self.C))
        else:  # learnable
            self._gamma_param = nn.Parameter(
                torch.full((self.C,), cfg.residual_lambda / math.sqrt(self.C))
            )

        # per-step routing trace of the most recent forward, for metrics
        # (expert_usage_pct, cross_step_jaccard_overlap) and for Stage 4B's
        # new_bank_routing_share_{new,old} diagnostics.
        self._last_indices: Optional[torch.Tensor] = None  # flattened global ids, final step
        self._step_indices: List[torch.Tensor] = []  # flattened global ids, every step
        self._last_bank_ids: List[torch.Tensor] = []  # per-step bank-id of each selected slot
        self._step_weights: List[torch.Tensor] = []  # softmax weight of each selected slot, every step
        self._step_queries: List[torch.Tensor] = []  # normalised query [B,T,h,d_q], every step
        self._step_raw_queries: List[torch.Tensor] = []  # query projection before the norm [B,T,h*d_q]

    @property
    def gamma(self) -> torch.Tensor:
        return self._gamma_param if self.cfg.residual_scale_mode == "learnable" else self._gamma

    @property
    def total_experts(self) -> int:
        return sum(b.n_experts for b in self.banks)

    # ---------- v4: frozen basis helpers ----------

    def freeze_micro_experts(self) -> int:
        """Lock every micro-expert's w_down / w_up (spec §2.1). Returns the
        number of tensors frozen. Everything else (query projections, keys,
        bank biases) keeps whatever flag it had."""
        n = 0
        for bank in self.banks:
            for emb in (bank.w_down, bank.w_up):
                emb.weight.requires_grad_(False)
                n += 1
        return n

    def micro_experts_frozen(self) -> bool:
        return not any(emb.weight.requires_grad for b in self.banks for emb in (b.w_down, b.w_up))

    def assert_micro_experts_frozen(self) -> None:
        assert self.micro_experts_frozen(), (
            "freeze_micro_experts=true but some w_down/w_up still require grad; "
            "re-apply layer.freeze_micro_experts() after loading a checkpoint"
        )

    def expert_offsets(self) -> List[int]:
        out, running = [], 0
        for bank in self.banks:
            out.append(running)
            running += bank.n_experts
        return out

    def gather_experts(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rows of (w_down, w_up) for global expert ids [..] -> ([.., d], [.., d]).

        Built with masked additions instead of index_put_, so it stays
        differentiable when the experts are NOT frozen (the
        freeze_micro_experts=false contrast arm).
        """
        ids = ids.to(torch.long)
        w = self.banks[0].w_down.weight
        down = torch.zeros(*ids.shape, self.d_model, dtype=w.dtype, device=w.device)
        up = torch.zeros_like(down)
        for bank, offset in zip(self.banks, self.expert_offsets()):
            mask = ((ids >= offset) & (ids < offset + bank.n_experts)).unsqueeze(-1)
            if not bool(mask.any()):
                continue
            local = (ids - offset).clamp(0, bank.n_experts - 1)
            down = down + torch.where(mask, bank.w_down(local), torch.zeros_like(down))
            up = up + torch.where(mask, bank.w_up(local), torch.zeros_like(up))
        return down, up

    @torch.no_grad()
    def activation_scores(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Mean sigma(u_j . x) over the rows of `x_flat` [n, d], for every expert
        in the pool. Which frozen experts the write batch actually fires is what
        a program's candidate set is seeded from (§2.2)."""
        x = x_flat.to(self.banks[0].w_down.weight.dtype)
        out = [torch.sigmoid(x @ bank.w_down.weight.t()).mean(0) for bank in self.banks]
        return torch.cat(out)

    def _compute_query(self, x: torch.Tensor, step_t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.window > 1 or self.alpha > 0:
            x_bar = causal_window_mean(x, self.window)
            z = (1 - self.alpha) * x + self.alpha * x_bar
        else:
            z = x

        r_idx = 0 if self.cfg.router_sharing == "shared" else step_t
        B, T, _ = z.shape
        raw = self.query_projs[r_idx](z)
        q = self.query_norms[r_idx](raw)
        q = q.view(B, T, self.h, self.query_dim)
        self._step_raw_queries.append(raw.detach())
        self._step_queries.append(q.detach())
        q1, q2 = q.chunk(2, dim=-1)
        return q1, q2

    def _retrieve_global(
        self, q1: torch.Tensor, q2: torch.Tensor, step_t: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (scores, bank_ids, local_ids), each [B, T, h, k], over the
        BASE pool only. Exactly equivalent to brute-force Top-k over all
        N=sum(m_b^2) base experts (§2.2). Grown banks are retrieved apart."""
        base_banks = self.banks[: self.n_base]
        all_scores: List[torch.Tensor] = []
        all_bank_ids: List[torch.Tensor] = []
        all_local_ids: List[torch.Tensor] = []

        if self.use_homogeneous_batching and self.n_base > 1:
            groups: Dict[int, List[int]] = {}
            for b_idx, bank in enumerate(base_banks):
                groups.setdefault(bank.side, []).append(b_idx)

            for _, b_indices in groups.items():
                if len(b_indices) == 1:
                    b_idx = b_indices[0]
                    bank = self.banks[b_idx]
                    idx, sc = product_key_topk_single_bank(
                        q1, q2, bank.keys1[step_t], bank.keys2[step_t], self.k
                    )
                    if bank.bank_bias is not None:
                        sc = sc + bank.bank_bias[step_t]  # [h,1] broadcasts over k_sub
                    all_scores.append(sc)
                    all_local_ids.append(idx)
                    all_bank_ids.append(torch.full_like(idx, b_idx))
                else:
                    k1_stack = torch.stack([self.banks[i].keys1[step_t] for i in b_indices], dim=0)
                    k2_stack = torch.stack([self.banks[i].keys2[step_t] for i in b_indices], dim=0)
                    idx_g, sc_g = product_key_topk_homogeneous_group(q1, q2, k1_stack, k2_stack, self.k)
                    # idx_g/sc_g: [B, T, G, h, k_sub]
                    if self.banks[b_indices[0]].bank_bias is not None:
                        bias_g = torch.stack(
                            [self.banks[i].bank_bias[step_t] for i in b_indices], dim=0
                        )  # [G, h, 1]
                        sc_g = sc_g + bias_g.reshape(1, 1, len(b_indices), self.h, 1)
                    b_id_tensor = torch.tensor(
                        b_indices, device=q1.device, dtype=idx_g.dtype
                    ).view(1, 1, len(b_indices), 1, 1).expand_as(idx_g)

                    g_len = len(b_indices)
                    k_sub = idx_g.shape[-1]
                    B, T = idx_g.shape[0], idx_g.shape[1]
                    # move G next to the candidate axis so scores/ids concat cleanly
                    sc_g = sc_g.permute(0, 1, 3, 2, 4).reshape(B, T, self.h, g_len * k_sub)
                    idx_g = idx_g.permute(0, 1, 3, 2, 4).reshape(B, T, self.h, g_len * k_sub)
                    b_id_tensor = b_id_tensor.permute(0, 1, 3, 2, 4).reshape(B, T, self.h, g_len * k_sub)
                    all_scores.append(sc_g)
                    all_local_ids.append(idx_g)
                    all_bank_ids.append(b_id_tensor)
        else:
            for b_idx, bank in enumerate(base_banks):
                idx, sc = product_key_topk_single_bank(
                    q1, q2, bank.keys1[step_t], bank.keys2[step_t], self.k
                )
                if bank.bank_bias is not None:
                    sc = sc + bank.bank_bias[step_t]  # [h,1] broadcasts over k_sub
                all_scores.append(sc)
                all_local_ids.append(idx)
                all_bank_ids.append(torch.full_like(idx, b_idx))

        # Always do the final cross-group reduction, even when there is only
        # one entry in all_scores: a single *homogeneous group* can still
        # hold G*k_sub > k candidates that still need reducing to the true
        # Global Top-k (only a genuinely single ungrouped bank, whose own
        # product_key_topk_single_bank call already returns exactly k_sub
        # candidates, makes this topk a no-op).
        cat_scores = torch.cat(all_scores, dim=-1)
        cat_banks = torch.cat(all_bank_ids, dim=-1)
        cat_locals = torch.cat(all_local_ids, dim=-1)

        k = min(self.k, cat_scores.shape[-1])
        best_scores, pos = cat_scores.topk(k, dim=-1)
        best_banks = torch.gather(cat_banks, dim=-1, index=pos)
        best_locals = torch.gather(cat_locals, dim=-1, index=pos)
        return best_scores, best_banks, best_locals

    def _step_compute(self, x: torch.Tensor, step_t: int) -> torch.Tensor:
        q1, q2 = self._compute_query(x, step_t)
        scores, bank_ids, local_ids = self._retrieve_global(q1, q2, step_t)
        weights = F.softmax(scores, dim=-1)

        peer_out = torch.zeros_like(x)
        x_exp = x.unsqueeze(2).unsqueeze(3)  # [B,T,1,1,d]
        for b_idx, bank in enumerate(self.banks[: self.n_base]):
            mask = bank_ids == b_idx
            if not mask.any():
                continue
            safe_ids = local_ids.masked_fill(~mask, 0)
            down = bank.w_down(safe_ids)  # [B,T,h,k,d]
            up = bank.w_up(safe_ids)
            act = torch.sigmoid((down * x_exp).sum(-1))  # [B,T,h,k]
            contrib = (weights * mask.to(weights.dtype) * act).unsqueeze(-1) * up
            peer_out = peer_out + contrib.sum(dim=(2, 3))

        # global (cross-bank) flat id = running offset + local id, for metrics
        offsets = torch.zeros_like(bank_ids)
        running = 0
        for b_idx, bank in enumerate(self.banks[: self.n_base]):
            offsets = torch.where(bank_ids == b_idx, torch.full_like(offsets, running), offsets)
            running += bank.n_experts
        trace_ids = [(offsets + local_ids).detach()]
        trace_banks = [bank_ids.detach()]
        trace_w = [weights.detach()]

        # Grown banks: additive retrieval, own top-k and own softmax. With
        # w_up = 0 the contribution below is exactly 0.
        for g_idx in range(self.n_base, len(self.banks)):
            bank = self.banks[g_idx]
            idx, sc = product_key_topk_single_bank(
                q1, q2, bank.keys1[step_t], bank.keys2[step_t], self.grown_k
            )
            w = F.softmax(sc, dim=-1)  # [B,T,h,k_g]
            act = torch.sigmoid((bank.w_down(idx) * x_exp).sum(-1))
            peer_out = peer_out + ((w * act).unsqueeze(-1) * bank.w_up(idx)).sum(dim=(2, 3))
            trace_ids.append((idx + running).detach())
            trace_banks.append(torch.full_like(idx, g_idx))
            trace_w.append(w.detach())
            running += bank.n_experts
        peer_out = peer_out / max(self.h, 1)

        if self.shared_expert is not None:
            peer_out = peer_out + self.shared_expert(x)

        global_ids = torch.cat(trace_ids, dim=-1)
        self._last_indices = global_ids
        self._step_indices.append(global_ids)
        self._last_bank_ids.append(torch.cat(trace_banks, dim=-1))
        self._step_weights.append(torch.cat(trace_w, dim=-1))

        return self.gamma[step_t] * peer_out

    def forward_delta(self, x: torch.Tensor) -> torch.Tensor:
        """Sum of the C chain-step deltas, *without* the input added back.
        This is what a parallel mount adds next to the original FFN: with
        every Bank's w_up at zero it is exactly 0 (no `(x + 0) - x`
        round-trip), so the mount-time identity holds bit-for-bit.

        v4: the ordered chain programs of `program_table` are added on top of
        the frozen basis output. A position below the similarity threshold
        contributes exactly 0, so with no entry firing the result is bit-for-bit
        the v3 result."""
        self._step_indices = []
        self._last_bank_ids = []
        self._step_weights = []
        self._step_queries = []
        self._step_raw_queries = []
        acc = torch.zeros_like(x)
        for t in range(self.C):
            basis = x + acc if (self.cfg.inner_residual and t > 0) else x
            if self.cfg.use_activation_checkpointing and self.training:
                delta = checkpoint(lambda inp, t=t: self._step_compute(inp, t), basis, use_reentrant=False)
            else:
                delta = self._step_compute(basis, t)
            acc = acc + delta
        if self.program_table is not None and len(self.program_table) and self._step_queries:
            # the step-0 query of the frozen router doubles as the address query
            q_addr = self._step_queries[0].mean(dim=2)  # [B, T, d_q]
            acc = acc + self.program_table(x, q_addr, self.gather_experts)
        return acc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.forward_delta(x)

    def _make_grown_bank(self, side: int) -> ExpertBank:
        ref = self.banks[0].w_down.weight
        return ExpertBank(
            side=side,
            d_model=self.d_model,
            chain_depth=self.C,
            n_heads=self.h,
            query_dim=self.query_dim,
            bank_bias_mode="none",  # grown banks do not compete, so there is no score scale to calibrate
        ).to(device=ref.device, dtype=ref.dtype)

    def append_grown_bank(self, side: int) -> int:
        """Append an *unseeded* grown bank -- only for rebuilding a layer's
        structure before loading saved weights. Use `add_bank` to grow."""
        self.banks.append(self._make_grown_bank(side))
        return len(self.banks) - 1

    @property
    def grown_sides(self) -> List[int]:
        return [b.side for b in self.banks[self.n_base :]]

    @torch.no_grad()
    def add_bank(
        self,
        m_new: int,
        calib_inputs: Optional[torch.Tensor] = None,
        key_init: Optional[str] = None,
        v_init: Optional[str] = None,
        freeze_existing: Optional[bool] = None,
    ) -> int:
        """Dynamically append a new m_new^2 grown Bank without touching
        existing Bank tensors/indices (§2.3). It joins as an additive bank
        (see the class docstring), so no routing-score calibration is needed.
        Delegates the cold-start math to `bank_initializer.py`."""
        from bank_initializer import seed_new_bank

        key_init = key_init or self.cfg.new_bank_key_init
        v_init = v_init or self.cfg.new_bank_v_init
        freeze_existing = self.cfg.base_bank_freeze_on_grow if freeze_existing is None else freeze_existing

        new_bank = self._make_grown_bank(m_new)
        if calib_inputs is not None:  # callers may hand over CPU tensors
            ref = next(self.parameters())
            calib_inputs = calib_inputs.to(device=ref.device, dtype=ref.dtype)

        seed_new_bank(
            layer=self,
            new_bank=new_bank,
            calib_inputs=calib_inputs,
            key_init=key_init,
            v_init=v_init,
        )

        if freeze_existing:
            for p in self.parameters():
                p.requires_grad_(False)
            for p in new_bank.parameters():
                p.requires_grad_(True)

        self.banks.append(new_bank)
        return len(self.banks) - 1
