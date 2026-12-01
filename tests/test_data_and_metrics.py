"""Fixed data protocol + metric plumbing (spec/come_spec_v3.md §2)."""
import pytest
import torch

from backbone import ByteTokenizer
from data import FILES, TokenStream, build_qa_prompt, load_protocol, make_dryrun_protocol
from evaluate import best_f1_em, f1_score, normalize_answer


def test_answer_scoring():
    assert normalize_answer("The  Eiffel-Tower!") == "eiffeltower"
    assert f1_score("the Paris", "Paris") == 1.0
    assert f1_score("London", "Paris") == 0.0
    f1, em = best_f1_em("New York City", ["NYC", "new york"])
    assert em == 0.0 and abs(f1 - 0.8) < 1e-9


def test_protocol_is_frozen_by_hash(tmp_path):
    make_dryrun_protocol(tmp_path, seed=3)
    protocol = load_protocol(str(tmp_path))
    assert set(FILES) <= set(protocol)
    with open(tmp_path / FILES["nq_heldout"], "a", encoding="utf-8") as f:
        f.write('{"question": "tampered", "answers": ["x"]}\n')
    with pytest.raises(AssertionError):
        load_protocol(str(tmp_path))


def test_token_stream_is_deterministic_and_full():
    tok = ByteTokenizer()
    docs = [{"text": "hello world " * 5}, {"text": "second doc " * 7}]
    a = TokenStream(docs, tok, seq_len=16, batch_size=2, cycle=True).take(4)
    b = TokenStream(docs, tok, seq_len=16, batch_size=2, cycle=True).take(4)
    assert len(a) == 4 and all(x.shape == (2, 16) for x in a)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    finite = TokenStream(docs, tok, seq_len=16, batch_size=2, cycle=False).take(100)
    assert 0 < len(finite) < 100


def test_qa_prompt_ends_with_open_answer():
    prompt = build_qa_prompt([{"question": "q1?", "answers": ["a1"]}], "q2?")
    assert prompt.endswith("Q: q2?\nA:") and "A: a1" in prompt


def test_routing_concentration_extremes():
    from config import Config
    from evaluate import collapse_gate, routing_concentration

    cfg = Config().validate()
    uniform = routing_concentration(torch.full((1000,), 7))
    assert abs(uniform["effective_slots_pct"] - 100.0) < 1e-6 and abs(uniform["top1pct_share"] - 1.0) < 1e-6
    # a third of the pool used evenly: low usage, but not collapsed
    third = torch.zeros(1000, dtype=torch.long)
    third[:330] = 5
    c = routing_concentration(third)
    assert abs(c["usage_pct"] - 33.0) < 1e-6 and abs(c["effective_slots_pct"] - 33.0) < 1e-6
    assert collapse_gate({"0": c}, cfg)
    # nearly everything on a handful of slots: collapsed
    spike = torch.ones(1000, dtype=torch.long)
    spike[:5] = 100000
    assert not collapse_gate({"0": routing_concentration(spike)}, cfg)
    assert routing_concentration(torch.zeros(10, dtype=torch.long))["n_accesses"] == 0


def test_newline_early_stop_does_not_change_scored_text():
    """eval_qa stops generation at the first newline; the text before it
    (the only part that is scored) must match unrestricted generation."""
    from backbone import load_backbone
    from config import Config

    cfg = Config(bank_grid_sides=[16], query_dim=32).validate()
    model, tok, device = load_backbone(cfg, dry_run=True)
    torch.manual_seed(0)
    ids = torch.randint(0, 256, (48, 12), device=device)
    mask = torch.ones_like(ids)
    common = dict(input_ids=ids, attention_mask=mask, max_new_tokens=24, do_sample=False,
                  pad_token_id=tok.pad_token_id)
    with torch.no_grad():
        # make the random model emit newlines: let byte 10 shadow its favourite token
        probe = model.generate(**common, eos_token_id=[tok.eos_token_id])[:, ids.shape[1]:]
        favourite = int(torch.bincount(probe.reshape(-1), minlength=258).argmax())
        w = model.lm_head.weight
        w[10] = w[favourite] + 0.02 * torch.randn_like(w[favourite])
        free = model.generate(**common, eos_token_id=[tok.eos_token_id])
        stopped = model.generate(**common, eos_token_id=[tok.eos_token_id, 10])

    def first_lines(out):
        return [tok.decode(r).split("\n")[0] for r in out[:, ids.shape[1]:].tolist()]

    n_with_newline = sum(10 in r for r in free[:, ids.shape[1]:].tolist())
    assert n_with_newline > 0, "test is vacuous: no row generated a newline"
    assert stopped.shape[1] <= free.shape[1]
    assert first_lines(stopped) == first_lines(free)
