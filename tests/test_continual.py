"""Stage 3 update methods (spec/come_spec_v3.md §4.2)."""
import torch

from backbone import ByteTokenizer, load_backbone
from config import Config
from continual import (
    apply_lora,
    build_optimizer,
    background_document_frequency,
    batch_slot_counts,
    fact_loss,
    make_fact_batch,
    mask_slot_gradients,
    setup_method,
    tfidf_top_slots,
)
from parallel_mount import mount_memory

FACTS = [
    {"question": "capital of france?", "answers": ["paris"]},
    {"question": "who wrote a much longer question than the other one?", "answers": ["someone"]},
]


def _setup(**overrides):
    defaults = dict(
        mount_layer_indices=[1, 2], bank_grid_sides=[16, 8], n_retrieval_heads=4,
        total_active_neurons=32, query_dim=32,
    )
    defaults.update(overrides)
    cfg = Config(**defaults).validate()
    model, tok, device = load_backbone(cfg, dry_run=True)
    mounted = mount_memory(model, cfg)
    for w in mounted.values():
        w.memory.eval()
        for bank in w.memory.banks:
            torch.nn.init.normal_(bank.w_up.weight, std=0.05)
    return cfg, model, tok, device, mounted


def test_fact_batch_masks_prompt_and_padding():
    tok = ByteTokenizer()
    batch = make_fact_batch(tok, FACTS, "cpu")
    ids, labels, mask = batch["input_ids"], batch["labels"], batch["attention_mask"]
    assert ids.shape == labels.shape == mask.shape
    short = tok.decode(ids[0][labels[0] != -100].tolist())
    assert short == " paris\n"
    assert (labels[mask == 0] == -100).all() and (ids[0][mask[0] == 0] == tok.pad_token_id).all()


def test_tfidf_prefers_rare_slots_and_only_accessed_ones():
    counts = torch.tensor([10, 10, 0, 1])
    df = torch.tensor([100, 0, 0, 0])  # slot 0 is hit by every background batch
    top = tfidf_top_slots(counts, df, n_background=100, top_t=2)
    assert top.tolist() == [1, 3]  # slot 0 has idf ~0; slot 2 was never accessed
    assert tfidf_top_slots(counts, df, 100, top_t=10).numel() == 3
    assert tfidf_top_slots(torch.zeros(4, dtype=torch.long), df, 100, 2).numel() == 0


def test_slot_counts_ignore_padding():
    cfg, model, tok, device, mounted = _setup()
    batch = make_fact_batch(tok, FACTS, device)
    with torch.no_grad():
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    per_token = cfg.chain_depth * cfg.n_retrieval_heads * cfg.top_k_per_step
    for w in mounted.values():
        counts = batch_slot_counts(w, batch["attention_mask"])
        assert int(counts.sum()) == int(batch["attention_mask"].sum()) * per_token


def test_sparse_memory_moves_only_selected_slots():
    cfg, model, tok, device, mounted = _setup(sparse_top_t=5, update_lr_sparse=0.5)
    bg = [torch.randint(0, 256, (2, 16)) for _ in range(3)]
    df = background_document_frequency(model, mounted, bg, device)
    params, opt = setup_method(model, mounted, cfg, "sparse_memory")
    snapshot = {n: p.detach().clone() for n, p in model.named_parameters()}

    batch = make_fact_batch(tok, FACTS, device)
    opt.zero_grad()
    fact_loss(model, batch).backward()
    slots = {}
    for idx, w in mounted.items():
        slots[idx] = tfidf_top_slots(batch_slot_counts(w, batch["attention_mask"]), df[idx], len(bg), cfg.sparse_top_t)
        assert 0 < slots[idx].numel() <= cfg.sparse_top_t
        mask_slot_gradients(w, slots[idx])
    opt.step()

    changed_rows = 0
    for name, p in model.named_parameters():
        diff = (p.detach() != snapshot[name])
        if not diff.any():
            continue
        assert ".memory.banks." in name and (".w_up." in name or ".w_down." in name), f"{name} moved"
        layer_idx = int(name.split("layers.")[1].split(".")[0])
        bank_idx = int(name.split("banks.")[1].split(".")[0])
        offset = sum(b.n_experts for b in mounted[layer_idx].memory.banks[:bank_idx])
        rows = diff.any(dim=1).nonzero().flatten() + offset
        assert set(rows.tolist()) <= set(slots[layer_idx].tolist()), f"{name}: unselected slot moved"
        changed_rows += rows.numel()
    assert changed_rows > 0


def test_lora_is_identity_at_insertion_and_trains_only_adapters():
    cfg, model, tok, device, mounted = _setup()
    batch = make_fact_batch(tok, FACTS, device)
    with torch.no_grad():
        ref = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    params, opt = setup_method(model, mounted, cfg, "lora")
    with torch.no_grad():
        assert torch.equal(model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits, ref)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    assert len(trainable) == 2 * len(cfg.lora_targets) * model.config.num_hidden_layers
    for _ in range(2):
        opt.zero_grad()
        fact_loss(model, batch).backward()
        opt.step()
    with torch.no_grad():
        assert not torch.equal(model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits, ref)


def test_full_ft_trains_everything():
    cfg, model, tok, device, mounted = _setup()
    params, _ = setup_method(model, mounted, cfg, "full_ft")
    assert all(p.requires_grad for p in model.parameters())
    assert len(params) == len(list(model.parameters()))


def test_spread_covers_early_and_late_seen_facts():
    from continual_update import spread

    assert spread(5, None) == [0, 1, 2, 3, 4] and spread(5, 10) == [0, 1, 2, 3, 4]
    idx = spread(256, 200)
    assert len(idx) == 200 and idx[0] == 0 and idx[-1] >= 250 and idx == sorted(set(idx))


def test_memory_adam_updates_the_whole_branch_and_nothing_else():
    cfg, model, tok, device, mounted = _setup()
    params, opt = setup_method(model, mounted, cfg, "memory_adam")
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(".memory." in n for n in trainable)
    # unlike sparse_memory, keys and the query projection are trained too
    assert any(".keys1" in n for n in trainable) and any("query_projs" in n for n in trainable)
    snapshot = {n: p.detach().clone() for n, p in model.named_parameters()}
    batch = make_fact_batch(tok, FACTS, device)
    opt.zero_grad()
    fact_loss(model, batch).backward()
    opt.step()
    moved = [n for n, p in model.named_parameters() if not torch.equal(p.detach(), snapshot[n])]
    assert moved and all(".memory." in n for n in moved)


def test_eval_qa_reports_generated_token_count():
    from evaluate import eval_qa

    cfg, model, tok, device, mounted = _setup(eval_batch_size=4, max_new_tokens=5)
    qa = [{"question": f"q{i}?", "answers": ["a"]} for i in range(6)]
    out = eval_qa(model, tok, device, qa, qa[:2], cfg)
    assert 1.0 <= out["gen_tokens_mean"] <= cfg.max_new_tokens


def test_backbone_ft_trains_the_backbone_and_leaves_the_branch_alone():
    cfg, model, tok, device, mounted = _setup()
    params, opt = setup_method(model, mounted, cfg, "backbone_ft")
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(".memory." not in n for n in trainable)
    assert any("self_attn" in n for n in trainable) and any("orig_ffn" in n for n in trainable)
    snapshot = {n: p.detach().clone() for n, p in model.named_parameters()}
    batch = make_fact_batch(tok, FACTS, device)
    opt.zero_grad()
    fact_loss(model, batch).backward()
    opt.step()
    moved = [n for n, p in model.named_parameters() if not torch.equal(p.detach(), snapshot[n])]
    assert moved and all(".memory." not in n for n in moved)
    # full_ft = backbone_ft + memory_adam, in parameter count
    n_full = sum(p.numel() for p in setup_method(model, mounted, cfg, "full_ft")[0])
    n_back = sum(p.numel() for p in setup_method(model, mounted, cfg, "backbone_ft")[0])
    n_mem = sum(p.numel() for p in setup_method(model, mounted, cfg, "memory_adam")[0])
    assert n_full == n_back + n_mem


def test_memory_adam_values_scope_keeps_addressing_frozen():
    cfg, model, tok, device, mounted = _setup(memory_adam_scope="values")
    params, opt = setup_method(model, mounted, cfg, "memory_adam")
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all((".w_up." in n or ".w_down." in n) and ".memory." in n for n in trainable)
    assert not any("keys" in n or "query_projs" in n for n in trainable)


def test_eval_qa_keeps_raw_samples():
    from evaluate import N_SAMPLES, eval_qa

    cfg, model, tok, device, mounted = _setup(eval_batch_size=4, max_new_tokens=5)
    qa = [{"question": f"q{i}?", "answers": ["a"]} for i in range(6)]
    out = eval_qa(model, tok, device, qa, qa[:2], cfg)
    assert len(out["samples"]) == N_SAMPLES and out["samples"][0]["question"] == "q0?"
    assert all(isinstance(s["ids"], list) and "raw" in s for s in out["samples"])
    assert 10 in out["stop_ids"]  # the byte tokenizer's newline


def test_tfidf_positive_only_drops_slots_every_batch_uses():
    counts = torch.tensor([10, 10, 0, 1])
    df = torch.tensor([100, 0, 0, 0])
    assert tfidf_top_slots(counts, df, 100, top_t=10, positive_only=True).tolist() == [1, 3]
    all_common = torch.tensor([100, 100, 100, 100])
    assert tfidf_top_slots(counts, all_common, 100, top_t=10, positive_only=True).numel() == 0
    # default behaviour (the sparse_memory baseline) is unchanged: zero-idf slots stay eligible
    assert tfidf_top_slots(counts, all_common, 100, top_t=10).numel() == 3


def test_stream_document_frequency_counts_batches_not_tokens():
    from continual import stream_document_frequency

    cfg, model, tok, device, mounted = _setup()
    facts = FACTS * 3  # 6 facts -> 3 batches of 2
    df, n = stream_document_frequency(model, mounted, tok, facts, 2, device)
    assert n == 3
    for idx, w in mounted.items():
        assert df[idx].numel() == w.memory.total_experts
        assert int(df[idx].max()) <= n and int(df[idx].max()) >= 1


def test_sparse_adam_leaves_old_slots_alone_in_a_later_batch():
    # Adam momentum from batch 1 would keep moving batch-1 slots during batch 2 unless the
    # optimizer is rebuilt per batch. Slots selected only in batch 1 must be frozen in batch 2.
    cfg, model, tok, device, mounted = _setup(sparse_top_t=6, update_lr_sparse_adam=1e-2)
    df, n = {idx: torch.zeros(w.memory.total_experts, dtype=torch.long) for idx, w in mounted.items()}, 4
    params, _ = setup_method(model, mounted, cfg, "sparse_adam")
    batches = [make_fact_batch(tok, [f], device) for f in FACTS]
    selected = []
    for batch in batches:
        opt = build_optimizer(params, cfg, "sparse_adam")
        slots = {}
        before = {n_: p.detach().clone() for n_, p in model.named_parameters()}
        for step in range(3):
            opt.zero_grad()
            fact_loss(model, batch).backward()
            if step == 0:
                for idx, w in mounted.items():
                    slots[idx] = tfidf_top_slots(
                        batch_slot_counts(w, batch["attention_mask"]), df[idx], n, cfg.sparse_top_t, positive_only=True
                    )
            for idx, w in mounted.items():
                mask_slot_gradients(w, slots[idx])
            opt.step()
        for name, p in model.named_parameters():
            diff = p.detach() != before[name]
            if not diff.any():
                continue
            layer_idx = int(name.split("layers.")[1].split(".")[0])
            bank_idx = int(name.split("banks.")[1].split(".")[0])
            offset = sum(b.n_experts for b in mounted[layer_idx].memory.banks[:bank_idx])
            rows = diff.any(dim=1).nonzero().flatten() + offset
            assert set(rows.tolist()) <= set(slots[layer_idx].tolist()), f"{name}: unselected slot moved"
        selected.append(slots)
    assert any(s.numel() > 0 for s in selected[0].values())


def test_write_fewshot_batches_match_the_eval_prompt_and_label_only_the_answer():
    from data import build_qa_prompt

    cfg, model, tok, device, mounted = _setup()
    shots = [{"question": "what is two plus two?", "answers": ["four"]}]
    bare = make_fact_batch(tok, FACTS[:1], device)
    ctx = make_fact_batch(tok, FACTS[:1], device, shots)
    prompt = tok.encode(build_qa_prompt(shots, FACTS[0]["question"]))
    n = int(ctx["attention_mask"][0].sum())
    assert ctx["input_ids"][0, : len(prompt)].tolist() == prompt  # eval prompt first
    assert (ctx["labels"][0, : len(prompt)] == -100).all()  # prompt (shots included) is never scored
    answer_bare = bare["labels"][0][bare["labels"][0] != -100].tolist()
    answer_ctx = ctx["labels"][0][ctx["labels"][0] != -100].tolist()
    assert answer_bare == answer_ctx and len(answer_ctx) == n - len(prompt)


def test_mixed_shots_cycle_by_stream_position_and_label_only_answers():
    from continual import mixed_shots

    shots = [{"question": f"q{i}?", "answers": [f"a{i}"]} for i in range(5)]
    got = mixed_shots(shots, first_index=2, n=4)  # stream positions 2,3,4,5 -> counts 5,0,2,5
    assert [len(g) for g in got] == [5, 0, 2, 5]
    cfg, model, tok, device, mounted = _setup()
    batch = make_fact_batch(tok, FACTS, device, shots_per_fact=mixed_shots(shots, 1, 2))  # counts 2, 5
    assert batch["input_ids"].shape[0] == 2
    assert (batch["labels"][:, 0] == -100).all()  # prompt start is never scored
    assert (batch["labels"] != -100).any(dim=1).all()  # every fact still has scored answer tokens


def test_segment_edges_align_to_batches_and_cover_the_stream():
    from continual import segment_edges, segment_of

    e = segment_edges(1000, 8)
    assert e[0] == 0 and e[-1] == 1000 and len(e) == 5
    assert all(x % 8 == 0 for x in e[:-1]) and e == sorted(e)
    assert [segment_of(s, e) for s in (0, e[1] - 8, e[1], e[3], 992)] == [0, 0, 1, 3, 3]
    tiny = segment_edges(12, 4)  # 3 batches: the first segment is empty, the stream is still covered
    assert tiny[0] == 0 and tiny[-1] == 12 and tiny[1] == 0


def test_subtracting_a_segment_delta_removes_exactly_that_update():
    from continual import snapshot_params, subtract_segment_delta

    p = [torch.nn.Parameter(torch.zeros(5)), torch.nn.Parameter(torch.zeros(2, 3))]
    with torch.no_grad():
        p[0].add_(1.0)  # segment 0
    a = snapshot_params(p)
    with torch.no_grad():
        p[0][2] += 0.5  # segment 1 touches one element of the first tensor only
        p[1].add_(2.0)
    b = snapshot_params(p)
    with torch.no_grad():
        p[0].add_(0.25)  # segment 2 on top
    info = subtract_segment_delta(p, a, b)
    assert info["numel"] == 11 and info["nonzero"] == 7
    assert torch.allclose(p[0].detach(), torch.tensor([1.25, 1.25, 1.25, 1.25, 1.25]))
    assert torch.equal(p[1].detach(), torch.zeros(2, 3))
    assert abs(info["l2"] - (0.25 + 6 * 4.0) ** 0.5) < 1e-6
