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
