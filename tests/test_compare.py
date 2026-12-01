"""Matched-gain comparison (scripts/compare_stage3.py), checked against the
numbers of the first real 4090 sweep, plus the stopped-at-newline metric."""
import pytest

from compare_stage3 import healthy_branch, interpolate_drop, matched_gain_gate

# (lr, final gain, NQ drop %) copied from the first stage 3 sweep
FULL_FT = [(1e-5, -13.80, 92.6), (3e-6, 10.83, 60.5), (1e-6, 23.80, 8.4)]
LORA = [(1e-4, 3.59, 14.3), (3e-4, -0.96, 46.6), (1e-3, -23.41, 98.4)]
SPARSE = [(2.0, -0.21, 0.5)]


def test_healthy_branch_drops_runs_above_the_peak_gain_lr():
    # full FT: the 3e-6 and 1e-5 runs learn less than 1e-6 -> past the peak, excluded
    assert healthy_branch(FULL_FT) == [(1e-6, 23.80, 8.4)]
    assert healthy_branch(LORA) == [(1e-4, 3.59, 14.3)]
    # a lower-lr run on the way up stays in, sorted by gain
    assert healthy_branch(FULL_FT + [(3e-7, 9.0, 2.0)]) == [(3e-7, 9.0, 2.0), (1e-6, 23.80, 8.4)]


def test_interpolation_never_extrapolates():
    pts = [(3e-7, 9.0, 2.0), (1e-6, 23.0, 9.0)]
    assert interpolate_drop(pts, 16.0) == pytest.approx(5.5)
    assert interpolate_drop(pts, 9.0) == 2.0  # exact hit
    assert interpolate_drop(pts, 5.0) is None and interpolate_drop(pts, 30.0) is None
    assert interpolate_drop([(1e-6, 23.8, 8.4)], 20.0) is None  # one point brackets nothing


def test_first_sweep_is_undetermined_not_pass_or_fail():
    by_method = {"full_ft": FULL_FT, "lora": LORA, "sparse_memory": SPARSE}
    res = matched_gain_gate(by_method, [3.0, 10.0, 20.0])
    assert res["verdict"] == "UNDETERMINED" and res["common"] == []


def test_ordering_is_judged_only_at_targets_all_three_reach():
    by_method = {
        "full_ft": [(3e-7, 2.0, 3.0), (1e-6, 12.0, 15.0)],
        "lora": [(3e-5, 1.0, 1.0), (1e-4, 8.0, 6.0)],
        "sparse_memory": [(30.0, 0.5, 0.2), (100.0, 9.0, 3.0)],
    }
    res = matched_gain_gate(by_method, [3.0, 5.0, 10.0])
    assert res["common"] == [3.0, 5.0]  # 10 is beyond lora's best gain (8.0)
    assert res["verdict"] == "PASS"
    by_method["sparse_memory"] = [(30.0, 0.5, 20.0), (100.0, 9.0, 40.0)]  # now forgets the most
    assert matched_gain_gate(by_method, [3.0, 5.0])["verdict"] == "FAIL"


def test_eval_qa_reports_stopped_pct():
    from backbone import load_backbone
    from config import Config
    from evaluate import eval_qa

    cfg = Config(bank_grid_sides=[16], query_dim=32, eval_batch_size=4, max_new_tokens=4).validate()
    model, tok, device = load_backbone(cfg, dry_run=True)
    qa = [{"question": f"q{i}?", "answers": ["a"]} for i in range(6)]
    out = eval_qa(model, tok, device, qa, qa[:2], cfg)
    assert 0.0 <= out["stopped_pct"] <= 100.0 and out["n"] == 6


def test_nll_increase_interpolation_with_first_sweep_numbers():
    # LoRA 3e-5 and 1e-4: (gain, GSM8K NLL increase over the 0.7334 baseline)
    pts = [(3e-5, 1.21, 0.7543 - 0.7334), (1e-4, 3.59, 0.8627 - 0.7334)]
    assert interpolate_drop(healthy_branch(pts), 3.0) == pytest.approx(0.1024, abs=1e-3)
    # full FT low-lr branch: forgetting is ~0 or negative, nothing bracketed at +3
    ft = [(3e-7, 8.69, 0.7157 - 0.7334), (5e-7, 14.35, 0.7189 - 0.7334), (1e-6, 23.80, 0.7361 - 0.7334)]
    assert interpolate_drop(healthy_branch(ft), 3.0) is None
    assert interpolate_drop(healthy_branch(ft), 10.0) == pytest.approx(-0.0177 + (10 - 8.69) / (14.35 - 8.69) * (0.7189 - 0.7157), abs=1e-4)


def test_comparable_runs_drops_the_steps_axis_and_superseded_reruns():
    from compare_stage3 import comparable_runs

    def run(run_id, lr, order, steps=4, method="lora"):
        key = {"lora": "update_lr_lora", "full_ft": "update_lr_full_ft"}[method]
        return {"run_id": run_id, "method": method, "_order": order,
                "config": {key: lr, "update_steps_per_batch": steps}}

    runs = [
        run("lora", 1e-4, 0),
        run("lora_steps16", 1e-4, 1, steps=16),  # the destroyed run must not be "healthy"
        run("lora_steps8", 1e-4, 2, steps=8),
        run("ft", 3e-7, 3, method="full_ft"),
        run("ft-ci", 3e-7, 4, method="full_ft"),  # rerun replaces the original
    ]
    assert sorted(r["run_id"] for r in comparable_runs(runs, 4)) == ["ft-ci", "lora"]
    assert [r["run_id"] for r in comparable_runs(runs, 16)] == ["lora_steps16"]
