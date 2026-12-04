"""spec/come_spec_v3.md §1.2 / §4 stage 2a: a parallel-mounted, zero-init
memory branch must leave the backbone bit-for-bit unchanged, must freeze
the backbone, and must start contributing only once it is trained."""
import pytest  # noqa: E402  (module level; the copy-source test needs it)
import torch

from backbone import load_backbone
from config import Config
from evaluate import RoutingCounter, lm_loss
from parallel_mount import (
    load_memory_state_dict,
    memory_parameters,
    memory_state_dict,
    mount_memory,
    set_memory_enabled,
)


def _cfg(**overrides) -> Config:
    defaults = dict(
        mount_layer_indices=[1, 2],
        bank_grid_sides=[16],
        chain_depth=2,
        n_retrieval_heads=4,
        total_active_neurons=32,
        query_dim=32,
    )
    defaults.update(overrides)
    return Config(**defaults).validate()


def _setup(**overrides):
    cfg = _cfg(**overrides)
    model, tok, device = load_backbone(cfg, dry_run=True)
    torch.manual_seed(0)
    ids = torch.randint(0, 256, (2, 24), device=device)
    return cfg, model, ids


def test_mount_is_bitwise_identity():
    cfg, model, ids = _setup()
    with torch.no_grad():
        ref = model(input_ids=ids).logits
    mounted = mount_memory(model, cfg)
    assert sorted(mounted) == [1, 2] and cfg.d_model == 64
    for train_mode in (False, True):  # batchnorm batch-stats vs running-stats: both identity
        for w in mounted.values():
            w.memory.train(train_mode)
        with torch.no_grad():
            assert torch.equal(model(input_ids=ids).logits, ref)


def test_snapshot_with_fewer_layers_needs_an_explicit_copy_source():
    """The v3 warm-up holds layer 12 only. Mounting [6, 12, 18] must refuse with a message
    by default, and start the extra layers from a warmed layer only when asked -- the
    checkpoint itself stays read-only."""
    cfg = _cfg(mount_layer_indices=[1, 2])
    model, _, _ = load_backbone(cfg, dry_run=True)
    state = memory_state_dict(mount_memory(model, cfg))
    single = {"1": state["1"]}  # what a one-layer warm-up looks like

    model2, _, _ = load_backbone(cfg, dry_run=True)
    mounted = mount_memory(model2, cfg)
    with pytest.raises(KeyError, match="no branch for layer"):
        load_memory_state_dict(mounted, single)

    load_memory_state_dict(mounted, single, copy_missing_from=1)
    warmed = mounted[2].memory.state_dict()
    for key, val in single["1"].items():
        if key.startswith("banks."):
            assert torch.equal(warmed[key], val), f"layer 2 did not start from layer 1's {key}"


def test_mount_freezes_backbone_only():
    cfg, model, ids = _setup()
    mounted = mount_memory(model, cfg)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(".memory." in n for n in trainable)
    assert len(memory_parameters(mounted)) == len(trainable)


def test_training_moves_only_the_branch_and_toggle_restores_backbone():
    cfg, model, ids = _setup()
    with torch.no_grad():
        ref = model(input_ids=ids).logits
    backbone_before = {n: p.clone() for n, p in model.named_parameters()}
    mounted = mount_memory(model, cfg)
    params = memory_parameters(mounted)
    opt = torch.optim.AdamW(params, lr=1e-2)
    for w in mounted.values():
        w.memory.train()
    for _ in range(3):
        opt.zero_grad()
        lm_loss(model, ids).backward()
        opt.step()
    for w in mounted.values():
        w.memory.eval()

    with torch.no_grad():
        assert not torch.equal(model(input_ids=ids).logits, ref), "branch never started contributing"
        set_memory_enabled(mounted, False)
        assert torch.equal(model(input_ids=ids).logits, ref)
        set_memory_enabled(mounted, True)
    for n, p in model.named_parameters():
        if ".memory." not in n:
            key = n.replace(".mlp.orig_ffn.", ".mlp.")
            assert torch.equal(p, backbone_before[key]), f"backbone param {n} changed"


def test_branch_state_roundtrip_and_routing_counter():
    cfg, model, ids = _setup()
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()
        for bank in w.memory.banks:
            torch.nn.init.normal_(bank.w_up.weight, std=0.05)
    counter = RoutingCounter(mounted)
    with torch.no_grad():
        out = model(input_ids=ids).logits
        counter.update()
    # every token retrieves h*k slots at each of the C chain steps
    per_forward = ids.numel() * cfg.chain_depth * cfg.n_retrieval_heads * cfg.top_k_per_step
    assert all(int(c.sum()) == per_forward for c in counter.counts.values())
    assert all(0.0 < u <= 100.0 for u in counter.usage_pct().values())

    state = memory_state_dict(mounted)
    for w in mounted.values():
        for bank in w.memory.banks:
            torch.nn.init.zeros_(bank.w_up.weight)
    load_memory_state_dict(mounted, state)
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, out)


def test_forward_delta_matches_forward_for_both_residual_modes():
    from dynamic_bank_pool import DynamicCoEPEERLayer

    for inner in (True, False):
        torch.manual_seed(1)
        layer = DynamicCoEPEERLayer(_cfg(d_model=64, inner_residual=inner)).eval()
        x = torch.randn(2, 5, 64)
        with torch.no_grad():
            assert torch.allclose(layer(x), x + layer.forward_delta(x), atol=1e-6)


# ---- snapshots that contain grown banks (handover P10) ----

def _grow_and_train_a_little(mounted, ids_shape=(2, 24)):
    torch.manual_seed(5)
    for w in mounted.values():
        w.memory.add_bank(m_new=8, calib_inputs=torch.randn(*ids_shape, 64), v_init="zero")
        torch.nn.init.normal_(w.memory.banks[-1].w_up.weight, std=0.05)  # stand-in for training


def test_snapshot_with_grown_banks_restores_into_a_fresh_mount():
    cfg, model, ids = _setup()
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()
        torch.nn.init.normal_(w.memory.banks[0].w_up.weight, std=0.05)
    _grow_and_train_a_little(mounted)
    with torch.no_grad():
        want = model(input_ids=ids).logits
    state = memory_state_dict(mounted)

    cfg2, model2, _ = _setup()  # same seed -> same backbone, branch has no grown banks yet
    mounted2 = mount_memory(model2, cfg2)
    for w in mounted2.values():
        w.memory.eval()
    assert all(w.memory.grown_sides == [] for w in mounted2.values())
    load_memory_state_dict(mounted2, state)
    assert all(w.memory.grown_sides == [8] and w.memory.n_base == 1 for w in mounted2.values())
    with torch.no_grad():
        assert torch.equal(model2(input_ids=ids).logits, want)
    load_memory_state_dict(mounted2, state)  # loading again must not append the bank twice
    assert all(len(w.memory.banks) == 2 for w in mounted2.values())


def test_snapshot_refuses_a_layer_that_lists_the_grown_bank_as_base_pool():
    import pytest

    cfg, model, ids = _setup()
    mounted = mount_memory(model, cfg)
    _grow_and_train_a_little(mounted)
    state = memory_state_dict(mounted)

    # the tempting mistake: put the grown side into bank_grid_sides. bank_bias_mode="none"
    # makes the tensors line up exactly, so only the recorded base-pool size can catch it.
    cfg_bad, model_bad, _ = _setup(bank_grid_sides=[16, 8], bank_bias_mode="none")
    mounted_bad = mount_memory(model_bad, cfg_bad)
    with pytest.raises(ValueError, match="base pool"):
        load_memory_state_dict(mounted_bad, state)


def test_old_snapshots_without_the_base_pool_marker_still_load():
    cfg, model, ids = _setup()
    mounted = mount_memory(model, cfg)
    state = memory_state_dict(mounted)
    legacy = {idx: {k: v for k, v in s.items() if not k.startswith("__")} for idx, s in state.items()}
    load_memory_state_dict(mounted, legacy)
