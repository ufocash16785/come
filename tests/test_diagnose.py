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
