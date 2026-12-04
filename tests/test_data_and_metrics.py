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


def test_paired_bootstrap_ci():
    from evaluate import paired_bootstrap_ci

    same = paired_bootstrap_ci([10.0, 20.0, 30.0], [10.0, 20.0, 30.0])
    assert same["mean"] == 0.0 and same["lo"] == 0.0 and same["hi"] == 0.0
    shift = paired_bootstrap_ci([float(i) for i in range(100)], [float(i) + 2.0 for i in range(100)])
    assert shift["mean"] == 2.0 and shift["lo"] == 2.0 and shift["hi"] == 2.0  # constant shift: no spread
    g = torch.Generator().manual_seed(0)
    before = (torch.rand(1000, generator=g) * 100).tolist()
    noisy = [b + float(x) for b, x in zip(before, torch.randn(1000, generator=g) * 20)]
    ci = paired_bootstrap_ci(before, noisy, seed=1)
    assert ci["lo"] < 0.0 < ci["hi"] and ci["hi"] - ci["lo"] < 6.0  # 20/sqrt(1000)*3.9 ~ 2.5 wide
    assert ci["n"] == 1000
    with pytest.raises(AssertionError):
        paired_bootstrap_ci([1.0], [1.0, 2.0])


def test_eval_all_per_example_flag():
    from backbone import load_backbone
    from config import Config
    from evaluate import eval_all

    cfg = Config(bank_grid_sides=[16], query_dim=32, eval_batch_size=4, max_new_tokens=3).validate()
    model, tok, device = load_backbone(cfg, dry_run=True)
    qa = [{"question": f"q{i}?", "answers": ["a"]} for i in range(5)]
    protocol = {
        "fewshot": qa[:2], "nq_heldout": qa, "triviaqa_probe": qa[:3],
        "gsm8k_heldout": [{"question": "1+1", "answer": "2\n#### 2"}],
    }
    plain = eval_all(model, tok, device, protocol, cfg)
    paired = eval_all(model, tok, device, protocol, cfg, per_example=True)
    assert "per_example_f1" not in plain["nq"]
    assert len(paired["nq"]["per_example_f1"]) == 5 and len(paired["triviaqa"]["per_example_f1"]) == 3
    assert paired["nq"]["f1"] == plain["nq"]["f1"]


def test_answer_end_stops_at_merged_newline_tokens_only_after_content():
    """Qwen ids from the 4090: 271 is "\\n\\n", 198 is "\\n", 151643 is eos."""
    from evaluate import answer_end

    sets = {"ws": [198, 271, 220, 151643], "nl_ws": [198, 271], "nl_after": [900]}
    hard = [151643, 198]
    row = [15948, 271, 48, 25, 879, 374, 198, 151643]
    assert answer_end(row, hard, sets) == 1  # used to run on to the 198 at index 6
    assert answer_end([271, 15948, 271, 48], hard, sets) == 2  # leading blank line is stripped, not scored
    assert answer_end([220, 15948, 900, 48], hard, sets) == 2  # ".\\n"-style token
    assert answer_end([198, 15948], hard, sets) == 0  # plain newline: unchanged behaviour
    assert answer_end([15948, 48, 25], hard, sets) is None


def test_eval_qa_stop_criterion_matches_answer_end():
    from backbone import load_backbone
    from config import Config
    from evaluate import _AnswerEnded, newline_token_sets

    cfg = Config(bank_grid_sides=[16], query_dim=32).validate()
    _, tok, device = load_backbone(cfg, dry_run=True)
    sets = newline_token_sets(tok)
    assert 10 in sets["nl_ws"] and 32 in sets["ws"] and 65 not in sets["ws"]
    crit = _AnswerEnded(2, sets, device)
    rows = torch.tensor([[1, 2, 10, 65, 66], [1, 2, 65, 10, 66], [1, 2, 65, 66, 67]], device=device)
    assert crit(rows, None).tolist() == [False, True, False]


def test_second_protocol_instance_reuses_background_and_excludes_questions(tmp_path):
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("prepare_data", root / "scripts" / "prepare_data.py")
    pd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pd)

    a, b = tmp_path / "a", tmp_path / "b"
    make_dryrun_protocol(a, seed=1)
    make_dryrun_protocol(b, seed=2)
    pd.reuse_background(a, b)
    for key in ("background_train", "background_val"):
        assert (a / FILES[key]).read_bytes() == (b / FILES[key]).read_bytes()
    seen = pd.seen_questions(a, ("triviaqa_new", "triviaqa_probe"))
    assert len(seen) > 0 and all(isinstance(q, str) for q in seen)


def test_check_twins_finds_a_probe_question_that_was_written(tmp_path):
    import importlib.util
    from pathlib import Path

    from data import write_jsonl

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("check_twins", root / "scripts" / "check_twins.py")
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)

    make_dryrun_protocol(tmp_path / "p", seed=1)
    from data import read_jsonl

    new = read_jsonl(tmp_path / "p" / FILES["triviaqa_new"])
    probe = read_jsonl(tmp_path / "p" / FILES["triviaqa_probe"])
    assert ct.overlap([r["question"] for r in new], [r["question"] for r in probe])["normalised"] == 0
    probe[0]["question"] = new[0]["question"].upper()  # same question, different spelling
    write_jsonl(tmp_path / "p" / FILES["triviaqa_probe"], probe)
    assert ct.overlap([r["question"] for r in new], [r["question"] for r in probe])["normalised"] == 1
    assert ct.report([tmp_path / "p"]) == 1
