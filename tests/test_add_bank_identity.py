"""coe_peer_v2_dynamic_spec.md §2.3 / §4: calling add_bank() must not
change existing Bank tensors, and with new_bank_v_init="zero" must leave
the layer's output on old inputs numerically unchanged (max abs diff <
1e-6), and must correctly freeze/unfreeze parameters."""
import pytest
import torch

from config import Config
from dynamic_bank_pool import DynamicCoEPEERLayer


def _make_layer(**overrides) -> DynamicCoEPEERLayer:
    defaults = dict(
        d_model=64,
        bank_grid_sides=[16],
        chain_depth=2,
        n_retrieval_heads=4,
        total_active_neurons=32,
        query_dim=32,
        routing_window=4,
        window_fusion_alpha=0.5,
        max_total_experts=65536,
        use_activation_checkpointing=False,
    )
    defaults.update(overrides)
    cfg = Config(**defaults).validate()
    return DynamicCoEPEERLayer(cfg)


def test_add_bank_is_identity_on_old_inputs():
    torch.manual_seed(123)
    layer = _make_layer()
    layer.eval()

    x_old = torch.randn(2, 12, 64)
    with torch.no_grad():
        y_before = layer(x_old)

    new_idx = layer.add_bank(
        m_new=8,
        calib_inputs=torch.randn(2, 12, 64),
        key_init="query_kmeans",
        v_init="zero",
        freeze_existing=True,
    )
    assert new_idx == 1
    assert layer.total_experts == 16 * 16 + 8 * 8

    with torch.no_grad():
        y_after = layer(x_old)

    max_diff = (y_before - y_after).abs().max().item()
    assert max_diff < 1e-6, f"add_bank broke identity on old inputs! max_diff={max_diff}"


def test_add_bank_freezes_existing_banks_by_default():
    torch.manual_seed(5)
    layer = _make_layer()
    layer.add_bank(m_new=8, calib_inputs=None, v_init="zero", freeze_existing=True)

    assert all(not p.requires_grad for p in layer.banks[0].parameters())
    assert all(p.requires_grad for p in layer.banks[1].parameters())
    # base-level query projections/norms are also frozen by the base-FFN-wide
    # freeze in add_bank, since base_bank_freeze_on_grow freezes the whole
    # layer's pre-existing parameters, not just the bank tensors.
    assert all(not p.requires_grad for p in layer.query_projs.parameters())


def test_add_bank_without_freeze_keeps_everything_trainable():
    torch.manual_seed(9)
    layer = _make_layer()
    layer.add_bank(m_new=8, calib_inputs=None, v_init="zero", freeze_existing=False)

    assert all(p.requires_grad for p in layer.banks[0].parameters())
    assert all(p.requires_grad for p in layer.banks[1].parameters())


def test_add_bank_respects_v_init_small_normal():
    torch.manual_seed(1)
    layer = _make_layer()
    layer.add_bank(m_new=8, calib_inputs=None, v_init="small_normal", freeze_existing=False)
    new_bank = layer.banks[-1]
    assert new_bank.w_up.weight.abs().max().item() < 1e-2
    assert new_bank.w_up.weight.abs().sum().item() > 0  # not exactly zero like "zero" init


# ---- grown banks are additive: exact identity AND trainable (handover P1) ----

def _grown_share(layer) -> float:
    ids = torch.cat([b.reshape(-1) for b in layer._last_bank_ids])
    return float((ids == len(layer.banks) - 1).float().mean())


def test_add_bank_identity_is_bitwise_whatever_the_calibration():
    x_old = torch.randn(2, 12, 64)
    for calib, key_init in ((None, "random"), (torch.randn(2, 12, 64), "query_kmeans"),
                            (torch.randn(2, 12, 64) + 3.0, "query_sample")):
        torch.manual_seed(7)
        layer = _make_layer()
        for mode in (False, True):  # eval and train (batch-statistics) modes
            layer.train(mode)
            with torch.no_grad():
                before = layer(x_old).clone()
            layer.add_bank(m_new=8, calib_inputs=calib, key_init=key_init, v_init="zero")
            layer.train(mode)
            with torch.no_grad():
                after = layer(x_old)
            assert torch.equal(before, after), f"identity broken (calib={calib is not None}, train={mode})"
            layer.banks = layer.banks[:1]  # drop the grown bank to repeat for the other mode


def test_grown_bank_is_always_selected_and_ids_stay_in_range():
    torch.manual_seed(3)
    layer = _make_layer()
    layer.add_bank(m_new=8, calib_inputs=torch.randn(2, 12, 64), v_init="zero")
    layer.eval()
    with torch.no_grad():
        layer.forward_delta(torch.randn(2, 12, 64) + 2.0)
    k = layer.k
    assert _grown_share(layer) == pytest.approx(k / (k + layer.grown_k))
    assert max(int(s.max()) for s in layer._step_indices) < layer.total_experts


def test_grown_bank_receives_gradient_while_the_frozen_base_does_not():
    torch.manual_seed(4)
    layer = _make_layer()
    layer.add_bank(m_new=8, calib_inputs=torch.randn(2, 12, 64), v_init="zero", freeze_existing=True)
    layer.eval()
    x = torch.randn(2, 12, 64)
    (layer(x) * torch.randn_like(x)).sum().backward()
    new = layer.banks[1]
    assert new.w_up.weight.grad is not None and float(new.w_up.weight.grad.abs().sum()) > 0
    assert all(p.grad is None for p in layer.banks[0].parameters())

    # one SGD step on the grown bank makes the layer respond; the base pool did not move
    base_before = {n: p.clone() for n, p in layer.banks[0].named_parameters()}
    with torch.no_grad():
        for p in new.parameters():
            if p.grad is not None:
                p.sub_(0.5 * p.grad)
        assert float(layer.forward_delta(x).abs().max()) > 0
    assert all(torch.equal(p, base_before[n]) for n, p in layer.banks[0].named_parameters())


def test_grown_bank_top_k_override():
    layer = _make_layer(grown_bank_top_k=2)
    layer.add_bank(m_new=8, calib_inputs=None, v_init="zero")
    layer.eval()
    with torch.no_grad():
        layer.forward_delta(torch.randn(2, 12, 64))
    assert _grown_share(layer) == pytest.approx(2 / (layer.k + 2))
