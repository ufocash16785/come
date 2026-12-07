"""spec/come_v5_spec.md §2: sparse atom edits must move only the rows they selected,
and revoking a segment must restore the model *bit for bit*.

The four invariants (written before the code ran):

  1. only the selected rows change; every other expert row is untouched, bit for bit
  2. revoking a segment restores the model output bit for bit to the state before it
  3. revoking in any order is exact when each row is owned by one segment
  4. the journal keeps only changed rows, and its size is the sparse cost (not the
     dense difference v3 needed)
"""
import pytest
import torch

from backbone import load_backbone
from config import Config
from continual import mask_slot_gradients, select_edit_atoms, setup_method
from edit_journal import EditJournal
from parallel_mount import mount_memory


def _cfg(**overrides) -> Config:
    defaults = dict(
        mount_layer_indices=[1],
        bank_grid_sides=[16],
        chain_depth=1,
        n_retrieval_heads=4,
        total_active_neurons=32,
        query_dim=32,
        d_model=64,
        edit_top_atoms=32,
    )
    defaults.update(overrides)
    return Config(**defaults).validate()


def _model(cfg, seed=0):
    torch.manual_seed(seed)
    model, tok, device = load_backbone(cfg, dry_run=True)
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()
        for bank in w.memory.banks:  # a mounted branch starts at w_up = 0; make it live
            torch.nn.init.normal_(bank.w_up.weight, std=0.02)
    return model, tok, device, mounted


def _batch(device, rows=2, length=12):
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (rows, length), device=device)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids}


def _write(model, mounted, cfg, batch, select_from=None):
    """One sparse edit step: select, snapshot, one AdamW step on the selected rows only."""
    params, opt = setup_method(model, mounted, cfg, "sparse_edit")
    sel = select_edit_atoms(model, mounted, cfg, batch, edited_ids=select_from)
    snap = {idx: EditJournal().snapshot(w.memory, sel[idx]) for idx, w in mounted.items()}
    opt.zero_grad()
    loss = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.float().pow(2).mean()
    loss.backward()
    for idx, w in mounted.items():
        mask_slot_gradients(w, sel[idx])
    opt.step()
    return sel, snap, params


def test_only_the_selected_rows_move():
    cfg = _cfg()
    model, tok, device, mounted = _model(cfg)
    batch = _batch(device)
    before = {idx: {k: v.detach().clone() for k, v in w.memory.state_dict().items()}
              for idx, w in mounted.items()}
    sel, snap, _ = _write(model, mounted, cfg, batch)

    for idx, w in mounted.items():
        bank = w.memory.banks[0]
        changed = (bank.w_up.weight.data != before[idx]["banks.0.w_up.weight"]) | (
            bank.w_down.weight.data != before[idx]["banks.0.w_down.weight"]
        )
        moved = changed.any(dim=1).nonzero().squeeze(-1).tolist()
        assert moved, "the write did not move anything"
        assert set(moved) <= set(sel[idx].tolist()), "a row outside the selection moved"
        # non-selected rows are bit-identical
        keep = torch.ones(bank.n_experts, dtype=torch.bool)
        keep[sel[idx].cpu()] = False
        assert torch.equal(bank.w_up.weight.data[keep], before[idx]["banks.0.w_up.weight"][keep])
        assert torch.equal(bank.w_down.weight.data[keep], before[idx]["banks.0.w_down.weight"][keep])


def test_revoke_restores_the_output_bit_for_bit():
    cfg = _cfg()
    model, tok, device, mounted = _model(cfg)
    batch = _batch(device)
    with torch.no_grad():
        reference = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits

    sel, snap, _ = _write(model, mounted, cfg, batch)
    with torch.no_grad():
        written = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    assert not torch.equal(written, reference), "the write changed nothing, the test would be vacuous"

    journals = {idx: EditJournal() for idx in mounted}
    for idx, w in mounted.items():
        journals[idx].commit(0, w.memory, snap[idx], n_facts=2, n_positions=24)
    info = {idx: j.revoke(w.memory, 0) for idx, (j, w) in ((i, (journals[i], mounted[i])) for i in mounted)}
    assert all(v["exact"] for v in info.values())
    with torch.no_grad():
        revoked = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    assert torch.equal(revoked, reference), "revoking the journal did not restore the model exactly"


def test_disjoint_segments_revoke_exactly_in_any_order():
    cfg = _cfg(edit_exclude_previous=True)
    model, tok, device, mounted = _model(cfg)
    batch_a, batch_b = _batch(device), _batch(device, rows=2, length=10)
    journals = {idx: EditJournal() for idx in mounted}

    with torch.no_grad():
        base = model(input_ids=batch_b["input_ids"], attention_mask=batch_b["attention_mask"]).logits

    sel_a, snap_a, _ = _write(model, mounted, cfg, batch_a)
    for idx, w in mounted.items():
        journals[idx].commit(0, w.memory, snap_a[idx])
    edited = {idx: journals[idx].edited_ids for idx in journals}
    sel_b, snap_b, _ = _write(model, mounted, cfg, batch_b, select_from=edited)
    for idx, w in mounted.items():
        journals[idx].commit(1, w.memory, snap_b[idx])

    for idx in journals:
        assert not set(sel_a[idx].tolist()) & set(sel_b[idx].tolist()), "segment B reused segment A's rows"

    # revoke A first (out of order) and read the state that should be "only B written"
    for idx, w in mounted.items():
        info = journals[idx].revoke(w.memory, 0)
        assert info["exact"], info
    with torch.no_grad():
        only_b = model(input_ids=batch_b["input_ids"], attention_mask=batch_b["attention_mask"]).logits
    assert not torch.equal(only_b, base), "B's edit vanished when A was revoked"

    for idx, w in mounted.items():
        journals[idx].revoke(w.memory, 1)
    with torch.no_grad():
        cleared = model(input_ids=batch_b["input_ids"], attention_mask=batch_b["attention_mask"]).logits
    assert torch.equal(cleared, base), "revoking both segments did not return to the start"


def test_a_journal_refuses_another_layers_memory():
    """Revoking through the wrong layer would write one layer's rows into another (their
    ids overlap), and the check must catch it instead of returning exact=True."""
    cfg = _cfg(mount_layer_indices=[1, 2])
    model, tok, device, mounted = _model(cfg)
    batch = _batch(device)
    sel, snap, _ = _write(model, mounted, cfg, batch)
    j1 = EditJournal()
    j1.snapshot(mounted[1].memory, sel[1])
    with pytest.raises(AssertionError, match="different layer"):
        j1.snapshot(mounted[2].memory, sel[2])


def test_journal_cost_is_the_sparse_cost():
    cfg = _cfg(edit_top_atoms=16)
    model, tok, device, mounted = _model(cfg)
    batch = _batch(device)
    journals = {idx: EditJournal() for idx in mounted}
    sel, snap, _ = _write(model, mounted, cfg, batch)
    for idx, w in mounted.items():
        journals[idx].commit(0, w.memory, snap[idx])

    for idx, j in journals.items():
        cost = j.cost_bytes()
        d = cfg.d_model
        assert cost["atoms"] <= sel[idx].numel()
        assert cost["bytes"] == cost["atoms"] * 2 * d * 4  # two rows per atom, float32
        # the dense difference v3 needed for this layer would be this much
        dense = 2 * mounted[idx].memory.banks[0].n_experts * d * 4
        assert cost["bytes"] < dense / 4, "the journal is not sparse"


def test_journal_keeps_only_rows_that_changed():
    cfg = _cfg()
    model, tok, device, mounted = _model(cfg)
    batch = _batch(device)
    j = {idx: EditJournal() for idx in mounted}
    sel, snap, _ = _write(model, mounted, cfg, batch)
    for idx, w in mounted.items():
        edit = j[idx].commit(0, w.memory, snap[idx])
        assert edit.n_atoms <= sel[idx].numel()
        assert edit.exact_revocable


def test_select_edit_atoms_excludes_previous_and_respects_the_budget():
    cfg = _cfg(edit_top_atoms=8)
    model, tok, device, mounted = _model(cfg)
    batch = _batch(device)
    first = select_edit_atoms(model, mounted, cfg, batch)
    assert all(v.numel() <= 8 for v in first.values()) and all(v.numel() > 0 for v in first.values())
    second = select_edit_atoms(model, mounted, cfg, batch, edited_ids=first)
    for idx in first:
        assert not set(first[idx].tolist()) & set(second[idx].tolist())


@pytest.mark.parametrize(
    "override",
    [
        dict(edit_select_rule="magic"),
        dict(journal_mode="dense"),
        dict(revoke_mode="subtract"),
        dict(edit_top_atoms=0),
        dict(revoke_mode="journal", journal_mode="none"),  # journal revocation needs a journal
    ],
)
def test_illegal_v5_settings_are_rejected(override):
    with pytest.raises(AssertionError):
        _cfg(**override)


def test_sparse_edit_method_trains_only_weights_not_the_router():
    cfg = _cfg()
    model, tok, device, mounted = _model(cfg)
    params, _ = setup_method(model, mounted, cfg, "sparse_edit")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(name.endswith("w_up.weight") or name.endswith("w_down.weight") for name in trainable)
    assert len(params) == len(trainable)
    for name in trainable:
        assert "keys" not in name and "query_projs" not in name and "bank_bias" not in name


def test_two_commits_in_the_same_segment_restore_the_earliest_rows():
    """A quarter of the stream is many write batches; the journal must keep the first one."""
    cfg = _cfg(edit_scope="atoms+router")  # the router must be trainable for it to move
    model, tok, device, mounted = _model(cfg)
    batch = _batch(device)
    mem = mounted[1].memory
    before = {k: v.detach().clone() for k, v in mem.state_dict().items()}

    journal = EditJournal()
    params, opt = setup_method(model, mounted, cfg, "sparse_edit")
    sel = select_edit_atoms(model, mounted, cfg, batch)
    for lr in (1e-2, 2e-2):
        for group in opt.param_groups:
            group["lr"] = lr
        snap = journal.snapshot(mem, sel[1])
        opt.zero_grad()
        loss = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.float().pow(2).mean()
        loss.backward()
        for idx, w in mounted.items():
            mask_slot_gradients(w, sel[idx])
        opt.step()
        journal.commit(0, mem, snap, n_facts=2, n_positions=12)

    assert journal.edits[0].n_facts == 2
    assert not torch.equal(mem.state_dict()["banks.0.w_down.weight"], before["banks.0.w_down.weight"])
    info = journal.revoke(mem, 0)
    after = mem.state_dict()
    for key in ("banks.0.w_down.weight", "banks.0.w_up.weight"):
        assert torch.equal(after[key], before[key]), key
    assert info["exact"] is True


def test_nonzero_weight_decay_would_break_the_journal():
    """AdamW's decoupled decay touches rows with zero gradient, so it must stay 0.

    This is the invariant the sparse_edit optimizer relies on (`weight_decay=0.0`): a journal
    that only stores the selected rows can restore the layer only if nothing else moved.
    """
    cfg = _cfg()
    model, tok, device, mounted = _model(cfg)
    batch = _batch(device)
    mem = mounted[1].memory
    before = mem.state_dict()["banks.0.w_down.weight"].detach().clone()

    params = [emb.weight for bank in mem.banks for emb in (bank.w_up, bank.w_down)]
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.5)  # deliberately wrong
    opt.zero_grad()
    loss = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.float().pow(2).mean()
    loss.backward()
    keep = torch.tensor([0, 1, 2], device=device)
    mask_slot_gradients(mounted[1], keep)
    opt.step()

    after = mem.state_dict()["banks.0.w_down.weight"]
    ids = torch.arange(after.shape[0], device=device)
    outside = ids[~torch.isin(ids, keep)]
    assert not torch.equal(after[outside], before[outside]), "decoupled decay moved unselected rows"


def test_mixed_router_and_atom_segment_restores_both():
    """A segment may hold whole-tensor (router) rows and atom rows at once.

    Regression test for `commit` dropping atom rows when the segment already had a
    whole-tensor entry: the atoms had moved but their before-images were never stored, so
    revocation restored half the segment.
    """
    cfg = _cfg()
    model, tok, device, mounted = _model(cfg)
    batch = _batch(device)
    mem = mounted[1].memory
    router_name = list(dict(mem.named_parameters()))[0]
    before = {k: v.detach().clone() for k, v in mem.state_dict().items()}

    journal = EditJournal()
    params, opt = setup_method(model, mounted, cfg, "sparse_edit")
    sel = select_edit_atoms(model, mounted, cfg, batch)
    atoms_snap = journal.snapshot(mem, sel[1])

    # a router tensor that certainly changed
    router_snap = journal.snapshot_tensor(mem, router_name)
    with torch.no_grad():
        dict(mem.named_parameters())[router_name].add_(0.01)
    assert journal.commit_tensor(0, mem, router_snap) == 1

    # atoms move too, and are committed *after* the router row
    opt.zero_grad()
    loss = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.float().pow(2).mean()
    loss.backward()
    for idx, w in mounted.items():
        mask_slot_gradients(w, sel[idx])
    opt.step()
    journal.commit(0, mem, atoms_snap, n_facts=2, n_positions=12)

    entry = journal.edits[0]
    assert entry.n_atoms == int(sel[1].numel()), "atom rows must be stored alongside a router row"
    assert sum(1 for r in entry.rows if r.get("kind") == "param") == 1

    info = journal.revoke(mem, 0)
    after = mem.state_dict()
    for name in ("banks.0.w_down.weight", "banks.0.w_up.weight"):
        assert torch.equal(after[name], before[name]), name
    assert torch.equal(dict(mem.named_parameters())[router_name], before[router_name])
    assert info["exact"] is True
