import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("diagnose_branch", ROOT / "scripts" / "diagnose_branch.py")
diag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)


def _state(w_up):
    return {"0": {"banks.0.w_up.weight": w_up, "banks.0.keys1": torch.ones(2, 2), "__n_base__": torch.tensor(1)}}


def test_interpolate_endpoints_and_midpoint():
    a, b = _state(torch.zeros(3, 2)), _state(torch.ones(3, 2))
    assert torch.equal(diag.interpolate(a, b, 0.0)["0"]["banks.0.w_up.weight"], torch.zeros(3, 2))
    assert torch.equal(diag.interpolate(a, b, 1.0)["0"]["banks.0.w_up.weight"], torch.ones(3, 2))
    assert torch.allclose(diag.interpolate(a, b, 0.5)["0"]["banks.0.w_up.weight"], torch.full((3, 2), 0.5))
    assert int(diag.interpolate(a, b, 0.5)["0"]["__n_base__"]) == 1  # integer entries pass through


def test_changed_slots_marks_only_rows_that_moved():
    init = _state(torch.zeros(4, 2))
    final = _state(torch.tensor([[0.0, 0.0], [3.0, 4.0], [0.0, 0.0], [0.0, 1.0]]))
    assert diag.changed_slots(init, final, "0").tolist() == [0.0, 5.0, 0.0, 1.0]


def test_routing_overlap_identical_and_disjoint():
    ids = [[torch.arange(8).reshape(2, 2, 2)]]  # one chunk, one chain step: [N=2, h=2, k=2]
    assert diag.routing_overlap(ids, ids) == 1.0
    other = [[torch.arange(8).reshape(2, 2, 2) + 100]]
    assert diag.routing_overlap(ids, other) == 0.0


class _CharTok:
    def encode(self, text):
        return [ord(c) for c in text]


def test_token_roles_cover_the_sequence_in_order():
    from continual import encode_fact

    tok, fact = _CharTok(), {"question": "who?", "answers": ["me"]}
    shots = [{"question": "a", "answers": ["b"]}]
    for fewshot in (None, shots):
        seq, n_prompt = encode_fact(tok, fact, fewshot)
        roles = diag.token_roles(tok, fact, fewshot)
        assert len(roles) == len(seq)
        assert roles[n_prompt:] == [4] * (len(seq) - n_prompt)  # answer tokens
        assert roles.count(1) == 2  # "Q:"
        assert roles[n_prompt - 3 : n_prompt] == [3, 3, 3]  # "\nA:"
        text = "".join(chr(t) for t, r in zip(seq, roles) if r == 2)
        assert text == " who?"
        assert (0 in roles) == (fewshot is not None)
    assert diag.role_batch(tok, [fact, {"question": "longer one?", "answers": ["x"]}]).shape[0] == 2


def test_grid_usage_counts_rows_columns_and_distinct():
    side = 4
    # one token, one head, k=4: slots (0,0) (0,1) (0,2) (1,0) -> 2 distinct rows, 3 distinct cols
    ids = torch.tensor([[[0, 1, 2, 4]]])
    g = diag.grid_usage(ids, side)
    assert g["distinct_rows_per_selection"] == 2.0 and g["distinct_cols_per_selection"] == 3.0
    assert g["rows"]["used"] == 2 and g["cols"]["used"] == 3 and g["slots"]["used"] == 4
    assert abs(g["slots"]["effective"] - 4.0) < 1e-9  # uniform over 4 slots
    assert abs(g["rows"]["top1pct_share"] - 0.75) < 1e-9  # row 0 takes 3 of 4
    # ids of another bank are ignored
    assert diag.grid_usage(ids + 16, side, offset=16)["rows"]["used"] == 2
    assert diag.grid_usage(ids + 16, side)["rows"]["used"] == 0


def test_changed_grid_reports_touched_rows_and_mass():
    norms = torch.zeros(16)
    norms[0], norms[1], norms[5] = 3.0, 1.0, 4.0  # rows 0,1 ; cols 0,1
    c = diag.changed_grid(norms, 4)
    assert c["rows"]["touched"] == 2 and c["cols"]["touched"] == 2
    assert abs(c["rows"]["top1pct_mass_share"] - 0.5) < 1e-9
    assert abs(c["cols"]["top1pct_mass_share"] - 5.0 / 8.0) < 1e-9


def test_weighted_concentration_and_counts_grid():
    ids = torch.tensor([[[0, 1, 2, 4]]])
    w = torch.tensor([[[0.7, 0.1, 0.1, 0.1]]])
    g = diag.grid_usage(ids, 4, weights=w)
    assert abs(g["slots"]["top1pct_share"] - 0.25) < 1e-9
    assert abs(g["slots_weighted"]["top1pct_share"] - 0.7) < 1e-6
    counts = torch.zeros(16)
    counts[0], counts[1], counts[5] = 3.0, 1.0, 4.0
    c = diag.counts_grid(counts, 4)
    assert c["rows"]["used"] == 2 and c["cols"]["used"] == 2 and c["slots"]["used"] == 3
    assert abs(c["slots"]["top1pct_share"] - 0.5) < 1e-9


def test_split_update_partitions_the_update():
    init = {"0": {"banks.0.w_up.weight": torch.zeros(4, 2), "banks.0.w_down.weight": torch.zeros(4, 2),
                  "banks.0.keys1": torch.zeros(2, 2), "__n_base__": torch.tensor(1)}}
    final = {"0": {"banks.0.w_up.weight": torch.ones(4, 2), "banks.0.w_down.weight": torch.full((4, 2), 2.0),
                   "banks.0.keys1": torch.ones(2, 2), "__n_base__": torch.tensor(1)}}
    hot = {"0": torch.tensor([True, False, False, True])}
    h, c = diag.split_update(init, final, hot)
    assert h["0"]["banks.0.w_up.weight"][:, 0].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert c["0"]["banks.0.w_up.weight"][:, 0].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert c["0"]["banks.0.w_down.weight"][:, 0].tolist() == [0.0, 2.0, 2.0, 0.0]
    # the two partial updates add up to the full one
    total = h["0"]["banks.0.w_up.weight"] + c["0"]["banks.0.w_up.weight"]
    assert torch.equal(total, final["0"]["banks.0.w_up.weight"])
    assert torch.equal(h["0"]["banks.0.keys1"], final["0"]["banks.0.keys1"])


def test_bucket_shares_by_position_plain_and_weighted():
    # two tokens (positions 0 and 5), one head, k=2
    ids = torch.tensor([[[0, 1]], [[2, 3]]])
    w = torch.tensor([[[0.9, 0.1]], [[0.5, 0.5]]])
    pos = torch.tensor([0, 5])
    masks = {"hot": torch.tensor([True, False, False, False])}
    rows = diag.bucket_shares(ids, w, pos, masks)
    assert [r["positions"] for r in rows] == ["0", "4-15"]
    assert rows[0]["tokens"] == 1 and rows[0]["hot"] == 0.5 and abs(rows[0]["hot_weighted"] - 0.9) < 1e-6
    assert rows[1]["hot"] == 0.0 and rows[1]["hot_weighted"] == 0.0


def test_spearman_and_query_geometry_extremes():
    a = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert abs(diag.spearman(a, a * 10) - 1.0) < 1e-9
    assert abs(diag.spearman(a, -a) + 1.0) < 1e-9
    same = torch.ones(6, 2, 4)  # every query identical
    r = diag.query_geometry(same, torch.zeros(6, dtype=torch.long))[0]
    assert abs(r["cos"] - 1.0) < 1e-9 and abs(r["common"] - 1.0) < 1e-9
    opposite = torch.cat([torch.ones(3, 1, 4), -torch.ones(3, 1, 4)])  # mean vector is zero
    r = diag.query_geometry(opposite, torch.zeros(6, dtype=torch.long))[0]
    assert r["cos"] < 1e-9 and r["common"] < 1e-9


def test_key_geometry_rank_and_norms():
    eye = torch.eye(4).unsqueeze(0)  # one head, 4 orthonormal sub-keys
    g = diag.key_geometry(eye)
    assert abs(g["effective_rank"] - 4.0) < 1e-6 and abs(g["norm_max"] - 1.0) < 1e-9
    same = torch.ones(1, 4, 4)  # rank 1
    assert abs(diag.key_geometry(same)["effective_rank"] - 1.0) < 1e-6


def test_spherical_kmeans_finds_separated_directions_and_is_deterministic():
    gen = torch.Generator().manual_seed(0)
    axes = torch.eye(3)
    x = torch.cat([axes[i] * (1 + j) + 0.01 * torch.randn(3, generator=gen) for i in range(3) for j in range(20)]).reshape(-1, 3)
    c = diag.spherical_kmeans(x, 3)
    assert torch.allclose(c.norm(dim=-1), torch.ones(3), atol=1e-5)
    # every axis is the best match of exactly one centroid, whatever the scale of the points
    assert sorted((c @ axes.t()).argmax(dim=-1).tolist()) == [0, 1, 2]
    assert torch.equal(c, diag.spherical_kmeans(x, 3))
    assert diag.spherical_kmeans(x[:2], 5).shape == (5, 3)  # fewer points than clusters


def test_write_position_mask_blocks_gradient_but_not_the_forward_value():
    from backbone import load_backbone
    from config import Config
    from continual import fact_loss, make_fact_batch, role_batch, write_position_mask
    from parallel_mount import mount_memory

    cfg = Config(bank_grid_sides=[16], query_dim=32, mount_layer_indices=[1, 2]).validate()
    model, tok, device = load_backbone(cfg, dry_run=True)
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()
        torch.nn.init.normal_(w.memory.banks[0].w_up.weight, std=0.1)
    facts = [{"question": "who wrote it", "answers": ["me"]}, {"question": "where", "answers": ["here now"]}]
    shots = [{"question": "a", "answers": ["b"]}]
    batch = make_fact_batch(tok, facts, device, shots)
    roles = role_batch(tok, facts, shots)
    assert roles.shape == batch["input_ids"].shape
    mask = write_position_mask(roles)
    assert mask.shape == (*roles.shape, 1) and mask.any() and not mask.all()
    assert not mask[roles == 0].any() and mask[roles == 4].all()  # shots never, answers always

    def grads(m):
        for w in mounted.values():
            w.grad_mask = m
            w.memory.zero_grad()
        loss = fact_loss(model, batch)
        loss.backward()
        return loss.item(), [w.memory.banks[0].w_up.weight.grad.clone() for w in mounted.values()]

    loss_all, g_all = grads(None)
    loss_qa, g_qa = grads(mask.to(device))
    loss_none, g_none = grads(torch.zeros_like(mask).to(device))
    assert loss_all == loss_qa == loss_none  # the mask never changes the forward pass
    assert all(float(g.abs().sum()) == 0.0 for g in g_none)
    assert all(float(g.abs().sum()) > 0.0 for g in g_qa)
    assert any(not torch.equal(a, b) for a, b in zip(g_all, g_qa))


def test_seed_base_keys_kmeans_keeps_the_scale_and_shape():
    from bank_initializer import seed_base_keys_kmeans
    from config import Config
    from dynamic_bank_pool import DynamicCoEPEERLayer

    cfg = Config(bank_grid_sides=[16], query_dim=32, d_model=24).validate()
    layer = DynamicCoEPEERLayer(cfg)
    bank = layer.banks[0]
    before = bank.keys1.detach().clone()
    scale = float(before.norm(dim=-1).mean())
    q = torch.randn(400, cfg.n_retrieval_heads, cfg.query_dim)
    seed_base_keys_kmeans(layer, q, seed=0)
    assert bank.keys1.shape == before.shape and not torch.equal(bank.keys1, before)
    assert torch.allclose(bank.keys1[0].norm(dim=-1), torch.full_like(bank.keys1[0].norm(dim=-1), scale), atol=1e-4)


def test_read_mask_silences_the_branch_in_the_forward_value():
    from backbone import load_backbone
    from config import Config
    from continual import make_fact_batch
    from parallel_mount import mount_memory, set_memory_enabled

    cfg = Config(bank_grid_sides=[16], query_dim=32, mount_layer_indices=[1, 2]).validate()
    model, tok, device = load_backbone(cfg, dry_run=True)
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()
        torch.nn.init.normal_(w.memory.banks[0].w_up.weight, std=0.1)
    batch = make_fact_batch(tok, [{"question": "who wrote it", "answers": ["me"]}], device)
    kw = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    with torch.no_grad():
        on = model(**kw).logits
        set_memory_enabled(mounted, False)
        off = model(**kw).logits
        set_memory_enabled(mounted, True)
        T = batch["input_ids"].shape[1]
        for w in mounted.values():
            w.read_mask = torch.zeros(1, T, 1, device=device)
        silent = model(**kw).logits
        for w in mounted.values():
            w.read_mask = torch.ones(1, T, 1, device=device)
        ones = model(**kw).logits
        for w in mounted.values():
            w.read_mask = torch.zeros(1, T + 5, 1, device=device)  # a different length is ignored (decode steps)
        other = model(**kw).logits
    assert not torch.equal(on, off)
    assert torch.equal(silent, off) and torch.equal(ones, on) and torch.equal(other, on)


def test_silence_hook_masks_the_prefix_of_left_padded_prompts():
    from continual import make_silence_hook

    class W:
        read_mask = "unset"

    mounted = {0: W()}
    hook = make_silence_hook(mounted, 3)
    ids = torch.zeros(2, 7, dtype=torch.long)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]])
    hook(ids, mask)
    assert mounted[0].read_mask[..., 0].tolist() == [[1, 1, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
    hook(None, None)
    assert mounted[0].read_mask is None


def test_silenced_prompt_tokens_matches_the_prefix_roles_and_eval_calls_the_hook():
    from backbone import load_backbone
    from config import Config
    from continual import silenced_prompt_tokens, token_roles
    from evaluate import eval_qa

    tok, fact = _CharTok(), {"question": "who?", "answers": ["me"]}
    shots = [{"question": "a", "answers": ["b"]}, {"question": "c", "answers": ["d"]}]
    roles = token_roles(tok, fact, shots)
    assert silenced_prompt_tokens(tok, shots) == roles.count(0) + roles.count(1)

    cfg = Config(bank_grid_sides=[16], query_dim=32, max_new_tokens=2, eval_batch_size=2).validate()
    model, btok, device = load_backbone(cfg, dry_run=True)
    calls = []
    model.pre_generate_hook = lambda ids, mask: calls.append(None if ids is None else tuple(ids.shape))
    eval_qa(model, btok, device, [{"question": "q", "answers": ["a"]}] * 3, shots, cfg)
    assert calls[-1] is None and sum(c is not None for c in calls) == 2  # 3 questions, batches of 2


def test_collect_queries_can_leave_out_the_answer_tokens():
    from backbone import load_backbone
    from config import Config
    from continual import encode_fact
    from parallel_mount import mount_memory

    spec = importlib.util.spec_from_file_location("make_kmeans_branch", ROOT / "scripts" / "make_kmeans_branch.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)

    cfg = Config(bank_grid_sides=[16], query_dim=32, mount_layer_indices=[1, 2]).validate()
    model, tok, device = load_backbone(cfg, dry_run=True)
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()
    qa = [{"question": "who wrote it", "answers": ["me"]}, {"question": "where", "answers": ["here now"]}]
    shots = [{"question": "a", "answers": ["b"]}]
    full = mk.collect_queries(model, mounted, tok, device, [], qa, shots)
    slim = mk.collect_queries(model, mounted, tok, device, [], qa, shots, skip_answers=True)
    n_answer = sum(len(encode_fact(tok, f, s)[0]) - encode_fact(tok, f, s)[1] for s in (None, shots) for f in qa)
    for idx in mounted:
        assert full[idx].shape[0] - slim[idx].shape[0] == n_answer


def test_replay_backward_accumulates_gradient_and_restores_masks():
    from backbone import load_backbone
    from config import Config
    from data import TokenStream
    from parallel_mount import mount_memory
    from continual import replay_backward

    cfg = Config(bank_grid_sides=[16], query_dim=32, mount_layer_indices=[1, 2], seq_len=16).validate()
    model, tok, device = load_backbone(cfg, dry_run=True)
    mounted = mount_memory(model, cfg)
    docs = [{"text": "alpha beta gamma delta " * 12} for _ in range(6)]
    it = iter(TokenStream(docs, tok, 16, 2, cycle=True))
    keep = torch.ones(3, 5, dtype=torch.bool)
    for w in mounted.values():
        w.grad_mask = keep
        w.read_mask = keep.float()
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.grad = None
    n = replay_backward(model, mounted, it, 2, 0.5, device)
    assert n == 2 * 2 * 16
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)
    for w in mounted.values():
        assert w.grad_mask is keep and torch.equal(w.read_mask, keep.float())
