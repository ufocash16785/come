"""spec/come_v4_recombination_spec.md: the frozen micro-expert basis plus the
threshold-triggered ordered chain program table.

The four tests the spec's §2/§4 demand, each one an invariant the whole design
rests on:

  1. freeze_micro_experts=true  -> w_down / w_up receive no gradient at all
  2. chain_depth >= 2           -> (A -> B) and (B -> A) over the same experts differ
  3. s_max < tau                -> the mounted table changes nothing, bit for bit
  4. remove_program(segment)    -> back to the never-written output, bit for bit
"""
import pytest
import torch

from backbone import load_backbone
from config import Config
from dynamic_bank_pool import DynamicCoEPEERLayer
from parallel_mount import load_memory_state_dict, memory_state_dict, mount_memory
from program_table import candidate_pool_from_scores
from continual import program_stats, register_programs, set_program_gate, setup_method


def _cfg(**overrides) -> Config:
    defaults = dict(
        mount_layer_indices=[1],
        bank_grid_sides=[16],
        chain_depth=1,
        n_retrieval_heads=4,
        total_active_neurons=32,
        query_dim=32,
        d_model=64,
        enable_program_table=True,
        program_chain_depth=2,
    )
    defaults.update(overrides)
    return Config(**defaults).validate()


def _layer(**overrides) -> DynamicCoEPEERLayer:
    torch.manual_seed(0)
    layer = DynamicCoEPEERLayer(_cfg(**overrides))
    for bank in layer.banks:  # a mounted layer starts with w_up = 0; here we want live experts
        torch.nn.init.normal_(bank.w_up.weight, std=0.1)
        torch.nn.init.normal_(bank.w_down.weight, std=0.1)
    return layer


def _inputs(batch=2, steps=5):
    torch.manual_seed(1)
    x = torch.randn(batch, steps, 64)
    q = torch.randn(batch, steps, 32)
    return x, q


def _pair_pool(pair=(3, 11)):
    """slot_ids [[A, A], [B, B]]: step 0 can only pick A, step 1 only B (k=1 over
    the candidate pool of 2), so flipping the step order really is A -> B vs B -> A."""
    a, b = pair
    return torch.tensor([[a, a], [b, b]])


# ---------- 1. frozen experts get no gradient ----------

def test_freeze_micro_experts_gives_zero_gradient():
    layer = _layer(freeze_micro_experts=True, program_candidate_pool=2, k_per_step=1,
                   program_routing_threshold=0.5)
    assert layer.micro_experts_frozen()
    x, _ = _inputs()
    x = x[:1, :1, :].repeat(2, 5, 1)  # one repeated vector: the batch centroid is every position's query
    with torch.no_grad():  # address the entry with the query the layer itself will use
        layer.forward_delta(x)
        q_real = layer._step_queries[0].mean(dim=2)
        address = torch.nn.functional.normalize(q_real.reshape(-1, q_real.shape[-1]).mean(0), dim=-1)
    layer.program_table.add_program(address=address, slot_ids=_pair_pool(), segment_id=0)

    layer.forward_delta(x).pow(2).sum().backward()

    grads = [emb.weight.grad for bank in layer.banks for emb in (bank.w_up, bank.w_down)]
    assert all(g is None or torch.count_nonzero(g) == 0 for g in grads), "a frozen micro-expert moved"
    # the write has to reach the chain, otherwise "nothing moved" would be vacuous
    logits_grad = layer.program_table.logits[0].grad
    assert logits_grad is not None and torch.count_nonzero(logits_grad) > 0


def test_setup_method_collects_only_program_parameters():
    cfg = _cfg(freeze_micro_experts=True, program_candidate_pool=2, k_per_step=1)
    model, tok, device = load_backbone(cfg, dry_run=True)
    mounted = mount_memory(model, cfg)
    ids = torch.randint(0, 256, (2, 12), device=device)
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids}
    register_programs(model, mounted, cfg, batch)

    params, _ = setup_method(model, mounted, cfg, "recombo_chain")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("program_table" in n for n in trainable)
    assert len(params) == len(trainable)
    for w in mounted.values():
        w.memory.assert_micro_experts_frozen()


# ---------- 2. the order of the chain is a real degree of freedom ----------

def test_chain_order_changes_the_output():
    layer = _layer(program_candidate_pool=2, k_per_step=1, program_chain_depth=2)
    table = layer.program_table
    x, q = _inputs()
    table.add_program(address=q[0, 0], slot_ids=_pair_pool(), segment_id=0)

    forward = table(x, q, layer.gather_experts)
    table.slot_ids[0].data = table.slot_ids[0].data.flip(0)  # same experts, reversed order
    backward = table(x, q, layer.gather_experts)

    assert torch.count_nonzero(forward) > 0, "the chain produced nothing to compare"
    assert not torch.equal(forward, backward), "(A -> B) and (B -> A) gave the same delta"


def test_order_permutation_is_reversible_and_changes_the_readout():
    layer = _layer(program_candidate_pool=2, k_per_step=1, program_chain_depth=2)
    table = layer.program_table
    x, q = _inputs()
    table.add_program(address=q[0, 0], slot_ids=_pair_pool(), segment_id=0)

    before = table(x, q, layer.gather_experts)
    applied = table.order_permutation("reverse", seed=0)
    permuted = table(x, q, layer.gather_experts)
    table.restore_order(applied)
    restored = table(x, q, layer.gather_experts)

    assert not torch.equal(before, permuted), "reversing the step order changed nothing"
    assert torch.equal(before, restored), "restore_order did not undo the permutation"


# ---------- 3. below the threshold the table is invisible ----------

def test_below_threshold_output_is_bitwise_unchanged():
    layer = _layer(program_routing_threshold=0.75, program_candidate_pool=2, k_per_step=1)
    layer.eval()
    x, _ = _inputs()
    with torch.no_grad():
        reference = layer.forward_delta(x)  # empty table
        layer.forward_delta(x)
        q_real = layer._step_queries[0].mean(dim=2)  # the address query the layer will use
        far = -q_real.reshape(-1, q_real.shape[-1]).mean(0)  # opposite direction: cos ~ -1

    layer.program_table.add_program(address=far, slot_ids=_pair_pool(), segment_id=0)
    with torch.no_grad():
        after = layer.forward_delta(x)
        s_max = float(layer.program_table.last["s_max"].max())

    assert s_max < 0.75, f"the test address was not below tau (s_max={s_max:.3f})"
    assert torch.equal(after, reference), "a program below tau changed the output"


def test_a_random_address_never_fires_at_tau_099():
    """Same invariant one level up: an entry whose address no position resembles."""
    layer = _layer(program_routing_threshold=0.99, program_candidate_pool=2, k_per_step=1)
    layer.eval()
    x, _ = _inputs()
    with torch.no_grad():
        reference = layer.forward_delta(x)
    torch.manual_seed(1234)
    layer.program_table.add_program(address=torch.randn(32), slot_ids=_pair_pool(), segment_id=0)
    with torch.no_grad():
        after = layer.forward_delta(x)
        s_max = float(layer.program_table.last["s_max"].max())
    assert s_max < 0.99
    assert torch.equal(after, reference), "an entry that never reaches tau changed the output"


# ---------- 4. revocation is deletion ----------

def test_open_gate_fires_below_tau_so_the_write_cannot_be_starved():
    """gate_mode="open" (writing only) must fire where strict mode would not: on real data
    every write position sits below the spec's tau, and a write with no gradient is no test."""
    layer = _layer(program_routing_threshold=0.99, program_candidate_pool=2, k_per_step=1)
    layer.eval()
    x, _ = _inputs()
    with torch.no_grad():
        reference = layer.forward_delta(x)
    torch.manual_seed(1234)
    table = layer.program_table
    table.add_program(address=torch.randn(32), slot_ids=_pair_pool(), segment_id=0)
    with torch.no_grad():
        assert torch.equal(layer.forward_delta(x), reference)  # strict: below tau, invisible
    table.gate_mode = "open"
    out = layer.forward_delta(x)
    assert not torch.equal(out, reference), "the open gate still fired nothing"
    assert torch.count_nonzero(out - reference) > 0


def test_remove_program_restores_the_never_written_output():
    layer = _layer(program_routing_threshold=0.5, program_candidate_pool=2, k_per_step=1)
    layer.eval()  # frozen BatchNorm statistics: the basis cannot drift between the two reads
    x, _ = _inputs()
    with torch.no_grad():
        reference = layer.forward_delta(x)
        layer.forward_delta(x)
        q_real = layer._step_queries[0].mean(dim=2)
        address = torch.nn.functional.normalize(q_real.reshape(-1, q_real.shape[-1]).mean(0), dim=-1)

    table = layer.program_table
    table.add_program(address=address, slot_ids=_pair_pool(), segment_id=3)
    opt = torch.optim.Adam([table.logits[0]], lr=0.2)
    for _ in range(3):  # actually write something into the chain
        opt.zero_grad()
        layer.forward_delta(x).pow(2).sum().backward()
        opt.step()
    with torch.no_grad():
        written = layer.forward_delta(x)
    assert not torch.equal(written, reference), "the write never took effect, the test would be vacuous"

    assert table.remove_program(3) == 1
    with torch.no_grad():
        after = layer.forward_delta(x)
    assert torch.equal(after, reference), "removing the entry left a residual"


def test_remove_program_drops_only_that_segment():
    layer = _layer(program_candidate_pool=2, k_per_step=1)
    table = layer.program_table
    table.add_program(address=torch.randn(32), slot_ids=_pair_pool(), segment_id=0)
    table.add_program(address=torch.randn(32), slot_ids=_pair_pool(), segment_id=1)
    table.add_program(address=torch.randn(32), slot_ids=_pair_pool(), segment_id=1)
    assert table.remove_program(1) == 2
    assert len(table) == 1 and table.segments == [0]
    assert table.remove_program(2) == 0


# ---------- the candidate pool and the mounted wiring ----------

def test_candidate_pool_is_the_top_activation_of_the_batch():
    scores = torch.tensor([0.1, 0.9, 0.5, 0.7, 0.3])
    pool = candidate_pool_from_scores(scores, 3)
    assert pool.tolist() == [1, 2, 3], "the pool is the top-3 by activation, in ascending id order"
    assert candidate_pool_from_scores(scores, 99).numel() == 5  # never more than the pool holds


def test_registered_program_survives_a_snapshot_roundtrip():
    cfg = _cfg(freeze_micro_experts=True, program_chain_depth=2)
    model, tok, device = load_backbone(cfg, dry_run=True)
    mounted = mount_memory(model, cfg)
    ids = torch.randint(0, 256, (2, 12), device=device)
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids}
    info = register_programs(model, mounted, cfg, batch, segment_id=2)
    assert len(info) == 1 and info[0]["entry"] == 0  # per_batch, one mounted layer
    assert 0.0 <= info[0]["s_max_write_mean"] <= 1.0

    state = memory_state_dict(mounted)
    assert "__program_segments__" in state["1"]

    model2, *_ = load_backbone(cfg, dry_run=True)
    mounted2 = mount_memory(model2, cfg)
    assert len(mounted2[1].memory.program_table) == 0
    load_memory_state_dict(mounted2, state)
    assert len(mounted2[1].memory.program_table) == 1
    assert mounted2[1].memory.program_table.segments == [2]

    with torch.no_grad():
        x = torch.randn(2, 12, 64, device=ids.device)
        assert torch.equal(
            mounted[1].memory.forward_delta(x), mounted2[1].memory.forward_delta(x)
        )


def test_v3_checkpoint_still_loads_into_a_v4_layer(tmp_path):
    """An empty program table must add no keys, or every v3 warm-up checkpoint breaks."""
    v3 = _cfg(enable_program_table=False)
    v4 = _cfg(enable_program_table=True)
    model_v3, *_ = load_backbone(v3, dry_run=True)
    mounted_v3 = mount_memory(model_v3, v3)
    state = memory_state_dict(mounted_v3)
    model_v4, *_ = load_backbone(v4, dry_run=True)
    mounted_v4 = mount_memory(model_v4, v4)
    load_memory_state_dict(mounted_v4, state)  # must not raise
    assert len(mounted_v4[1].memory.program_table) == 0


def test_program_stats_and_gate_mode():
    cfg = _cfg(freeze_micro_experts=True)
    model, *_ = load_backbone(cfg, dry_run=True)
    mounted = mount_memory(model, cfg)
    ids = torch.randint(0, 256, (2, 8), device=next(model.parameters()).device)
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids}
    register_programs(model, mounted, cfg, batch)
    stats = program_stats(mounted)[0]
    assert stats["entries"] == 1 and stats["chain_depth"] == 2 and stats["trainable_params"] > 0
    set_program_gate(mounted, "open")
    assert mounted[1].memory.program_table.gate_mode == "open"
    set_program_gate(mounted, "strict")
    assert mounted[1].memory.program_table.gate_mode == "strict"


# ---------- config legality ----------

@pytest.mark.parametrize(
    "override",
    [
        dict(reordering_mode="magic"),
        dict(program_granularity="per_token"),
        dict(basis_init_mode="nope"),
        dict(program_routing_threshold=0.0),
        dict(program_routing_threshold=1.5),
        dict(program_candidate_pool=2, k_per_step=4),  # pool smaller than k
        dict(reordering_mode="permutation_pair", k_per_step=2, program_candidate_pool=2),
        dict(program_gate_mode="half"),
    ],
)
def test_illegal_v4_settings_are_rejected(override):
    with pytest.raises(AssertionError):
        _cfg(**override)


def test_permutation_pair_accepts_the_pair_it_documents():
    cfg = _cfg(reordering_mode="permutation_pair", k_per_step=1, program_candidate_pool=2)
    assert cfg.program_k_per_step == 1
    assert cfg.program_candidate_pool == 2


def test_program_defaults_follow_the_base_chain():
    cfg = Config(bank_grid_sides=[16], chain_depth=2, query_dim=32, d_model=64,
                 total_active_neurons=32, enable_program_table=True).validate()
    assert cfg.program_chain_depth is None
    assert cfg.program_k_per_step == cfg.top_k_per_step
    assert DynamicCoEPEERLayer(cfg).program_table.C == 2
    # ... and an explicit program depth wins without touching the base chain
    deeper = Config(bank_grid_sides=[16], chain_depth=1, query_dim=32, d_model=64,
                    total_active_neurons=32, enable_program_table=True,
                    program_chain_depth=3).validate()
    assert DynamicCoEPEERLayer(deeper).program_table.C == 3
