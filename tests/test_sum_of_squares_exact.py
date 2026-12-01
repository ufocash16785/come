"""coe_peer_v2_dynamic_spec.md §2.2 / §4: two-layer Global Top-K over a
sum-of-squares Bank pool must have 100% intersection with brute-force
Top-K over the full N = sum(m_b^2) experts."""
import torch

from config import Config
from dynamic_bank_pool import DynamicCoEPEERLayer, product_key_topk_single_bank


def _make_cfg(bank_grid_sides, **overrides) -> Config:
    defaults = dict(
        d_model=64,
        bank_grid_sides=bank_grid_sides,
        chain_depth=2,
        n_retrieval_heads=4,
        total_active_neurons=32,
        query_dim=32,
        max_total_experts=65536,
        use_homogeneous_batching=True,
        use_activation_checkpointing=False,
    )
    defaults.update(overrides)
    return Config(**defaults).validate()


def brute_force_global_topk(layer: DynamicCoEPEERLayer, q1: torch.Tensor, q2: torch.Tensor, step_t: int):
    """Exhaustively score every expert across every bank for exactness verification."""
    all_scores, all_bank_ids, all_local_ids = [], [], []
    h, d_half = q1.shape[-2], q1.shape[-1]

    for b_idx, bank in enumerate(layer.banks):
        m = bank.side
        k1 = bank.keys1[step_t].unsqueeze(2).expand(h, m, m, d_half)
        k2 = bank.keys2[step_t].unsqueeze(1).expand(h, m, m, d_half)
        full_keys = torch.cat([k1, k2], dim=-1).reshape(h, m * m, 2 * d_half)
        q_full = torch.cat([q1, q2], dim=-1)
        sc = torch.einsum("bthd,hnd->bthn", q_full, full_keys)
        if bank.bank_bias is not None:
            sc = sc + bank.bank_bias[step_t].squeeze(-1).view(1, 1, h, 1)
        all_scores.append(sc)
        local_ids = torch.arange(m * m, device=q1.device).view(1, 1, 1, -1).expand_as(sc)
        all_local_ids.append(local_ids)
        all_bank_ids.append(torch.full_like(local_ids, b_idx))

    cat_sc = torch.cat(all_scores, dim=-1)
    cat_b = torch.cat(all_bank_ids, dim=-1)
    cat_l = torch.cat(all_local_ids, dim=-1)
    top_sc, pos = cat_sc.topk(layer.k, dim=-1)
    return top_sc, torch.gather(cat_b, -1, pos), torch.gather(cat_l, -1, pos)


def test_single_bank_product_key_matches_brute_force():
    torch.manual_seed(0)
    B, T, h, d_half, m, k = 2, 3, 2, 8, 16, 4
    q1 = torch.randn(B, T, h, d_half)
    q2 = torch.randn(B, T, h, d_half)
    keys1 = torch.randn(h, m, d_half)
    keys2 = torch.randn(h, m, d_half)

    idx, sc = product_key_topk_single_bank(q1, q2, keys1, keys2, k)

    full_keys = torch.cat(
        [keys1.unsqueeze(2).expand(h, m, m, d_half), keys2.unsqueeze(1).expand(h, m, m, d_half)],
        dim=-1,
    ).reshape(h, m * m, 2 * d_half)
    q_full = torch.cat([q1, q2], dim=-1)
    bf_sc, bf_idx = torch.einsum("bthd,hnd->bthn", q_full, full_keys).topk(k, dim=-1)

    assert torch.equal(idx, bf_idx)
    assert torch.allclose(sc, bf_sc, atol=1e-5)


def test_sum_of_squares_global_topk_matches_brute_force():
    torch.manual_seed(7)
    cfg = _make_cfg([16, 8, 8, 4])
    layer = DynamicCoEPEERLayer(cfg)
    layer.eval()
    for i, bank in enumerate(layer.banks):
        bank.bank_bias.data.fill_(0.05 * (i + 1))

    x = torch.randn(2, 6, cfg.d_model)
    for step_t in range(cfg.chain_depth):
        q1, q2 = layer._compute_query(x, step_t)
        sc_pk, b_pk, l_pk = layer._retrieve_global(q1, q2, step_t)
        sc_bf, b_bf, l_bf = brute_force_global_topk(layer, q1, q2, step_t)
        assert torch.allclose(sc_pk, sc_bf, atol=1e-4), f"step {step_t} scores mismatch"
        assert torch.equal(b_pk, b_bf), f"step {step_t} bank ids mismatch"
        assert torch.equal(l_pk, l_bf), f"step {step_t} local ids mismatch"


def test_homogeneous_batching_matches_naive_loop():
    """use_homogeneous_batching=True vs False must give identical retrieval
    for the same weights (only the kernel-launch strategy differs, §2.5)."""
    torch.manual_seed(3)
    cfg_batched = _make_cfg([16, 16, 16], use_homogeneous_batching=True)
    cfg_naive = _make_cfg([16, 16, 16], use_homogeneous_batching=False)

    layer_a = DynamicCoEPEERLayer(cfg_batched)
    layer_b = DynamicCoEPEERLayer(cfg_naive)
    layer_b.load_state_dict(layer_a.state_dict())
    layer_a.eval()
    layer_b.eval()

    x = torch.randn(2, 5, cfg_batched.d_model)
    q1, q2 = layer_a._compute_query(x, 0)
    sc_a, b_a, l_a = layer_a._retrieve_global(q1, q2, 0)
    sc_b, b_b, l_b = layer_b._retrieve_global(q1, q2, 0)
    assert torch.allclose(sc_a, sc_b, atol=1e-5)
    assert torch.equal(b_a, b_b)
    assert torch.equal(l_a, l_b)
