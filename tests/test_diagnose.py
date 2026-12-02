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
        assert roles[n_prompt:] == [3] * (len(seq) - n_prompt)  # answer tokens
        assert roles[n_prompt - 3 : n_prompt] == [1, 1, 1]  # "\nA:"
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
