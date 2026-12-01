"""Cold-start seeding for a newly-grown Bank (coe_peer_v2_dynamic_spec.md
§2.3 / H5): Query Centroid sub-key seeding, `w_up=0` identity init, and
Bias soft-start -- kept separate from `dynamic_bank_pool.py` so the
seeding math can be unit-tested (and swapped) independently of the
retrieval/forward machinery.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


@torch.no_grad()
def init_output_weights(new_bank: nn.Module, v_init: str) -> None:
    """§2.3 step 2: zero (or near-zero) `w_up` so a freshly-mounted Bank
    contributes exactly 0 to any input until it has been trained -- zero
    interference with existing capability at mount time."""
    if v_init == "zero":
        nn.init.zeros_(new_bank.w_up.weight)
    elif v_init == "small_normal":
        nn.init.normal_(new_bank.w_up.weight, std=1e-4)
    else:
        raise ValueError(f"unknown new_bank_v_init: {v_init}")


@torch.no_grad()
def _kmeans_seed(queries: torch.Tensor, n_clusters: int, n_iters: int = 5) -> torch.Tensor:
    """Tiny Mini-Batch-K-Means over `queries` [n_tok, d_half] -> [n_clusters, d_half].
    Falls back to random sampling if there are fewer tokens than clusters."""
    n_tok = queries.shape[0]
    if n_tok < n_clusters:
        # not enough calibration tokens for a stable k-means fit; sample with
        # replacement instead (still far better than pure random init).
        idx = torch.randint(0, n_tok, (n_clusters,), device=queries.device)
        return queries[idx].clone()

    idx = torch.randperm(n_tok, device=queries.device)[:n_clusters]
    centroids = queries[idx].clone()
    for _ in range(n_iters):
        assign = torch.matmul(queries, centroids.t()).argmax(dim=-1)
        for c in range(n_clusters):
            members = assign == c
            if members.any():
                centroids[c] = queries[members].mean(dim=0)
    return centroids


@torch.no_grad()
def seed_new_bank_keys(
    layer, new_bank: nn.Module, calib_inputs: torch.Tensor, key_init: str
) -> None:
    """§2.3 step 1: seed the new Bank's sub-keys from the *new knowledge*
    query distribution so new queries land in high-dot-product territory
    from step 0, instead of competing cold against mature base-Bank keys."""
    if key_init == "random":
        return  # keep the default N(0, 1/sqrt(d_half)) init from ExpertBank.__init__

    state = calib_inputs
    m_new = new_bank.side
    for t in range(layer.C):
        q1, q2 = layer._compute_query(state, t)
        q1_flat = q1.reshape(-1, layer.h, q1.shape[-1])
        q2_flat = q2.reshape(-1, layer.h, q2.shape[-1])
        n_tok = q1_flat.shape[0]

        for head in range(layer.h):
            if key_init == "query_kmeans":
                c1 = _kmeans_seed(q1_flat[:, head], m_new)
                c2 = _kmeans_seed(q2_flat[:, head], m_new)
            elif key_init == "query_sample":
                idx1 = torch.randint(0, n_tok, (m_new,), device=q1.device)
                idx2 = torch.randint(0, n_tok, (m_new,), device=q2.device)
                c1 = q1_flat[idx1, head].clone()
                c2 = q2_flat[idx2, head].clone()
            else:
                raise ValueError(f"unknown new_bank_key_init: {key_init}")
            new_bank.keys1.data[t, head].copy_(c1)
            new_bank.keys2.data[t, head].copy_(c2)

        # advance `state` through this step so later chain steps see the
        # (frozen-base) running state, mirroring layer.forward's own recurrence
        state = state + layer._step_compute(state, t)


@torch.no_grad()
def seed_bias_soft_start(
    layer, new_bank: nn.Module, calib_inputs: torch.Tensor, init_bias_margin: float
) -> None:
    """§2.3 step 3: calibrate the new Bank's score bias relative to the
    existing Banks' Top-k cutoff on `calib_inputs`.

    Implementation note (deliberate interpretation of an ambiguous spec
    point): the bias is set so the new Bank's *worst-case* (max over the
    calibration batch) best candidate score sits `init_bias_margin` below
    the existing Banks' *worst-case* (min over the batch) cutoff -- not a
    per-position median of either. A median-based margin still lets roughly
    half the individual positions flip a Global Top-k slot to the new Bank
    (their own position-level threshold sits below the batch median), which
    silently breaks the §5 Stage 4A "add_bank is numerically identity on old
    inputs" guarantee even though the new Bank's own w_up=0 output is zero:
    scores/weights share one softmax, so any slot the new Bank wins still
    perturbs the normalization of every other slot. Taking min/max instead
    of median gives an actual worst-case bound: at mount time, for *every*
    position in the batch, (new Bank's bias + its best score) is guaranteed
    below that position's own cutoff, so it can never win a slot before any
    gradient step runs. `bank_bias` is still a trainable parameter, so
    subsequent training on new-task data raises it exactly as intended --
    this conservatism only applies to the instant of mounting.
    """
    if new_bank.bank_bias is None:
        return
    from dynamic_bank_pool import product_key_topk_single_bank

    state = calib_inputs
    for t in range(layer.C):
        q1, q2 = layer._compute_query(state, t)
        cur_scores, _, _ = layer._retrieve_global(q1, q2, t)
        threshold = cur_scores[..., -1].min()

        _, new_scores = product_key_topk_single_bank(
            q1, q2, new_bank.keys1[t], new_bank.keys2[t], layer.k
        )
        new_worst_best = new_scores[..., 0].max()
        new_bank.bank_bias.data[t].fill_((threshold - new_worst_best - init_bias_margin).item())
        state = state + layer._step_compute(state, t)


def seed_new_bank(
    layer,
    new_bank: nn.Module,
    calib_inputs: Optional[torch.Tensor],
    key_init: str,
    v_init: str,
    init_bias_margin: float,
) -> None:
    """Runs all of §2.3's cold-start steps in order: v_init first (so the
    identity guarantee holds even if seeding is skipped), then key seeding,
    then bias soft-start (which needs the already-seeded keys)."""
    init_output_weights(new_bank, v_init)
    if calib_inputs is not None:
        seed_new_bank_keys(layer, new_bank, calib_inputs, key_init)
        seed_bias_soft_start(layer, new_bank, calib_inputs, init_bias_margin)
