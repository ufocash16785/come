import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revoke_report import erasure, per_fact_gain


def test_erasure_is_one_when_revoked_equals_skip_and_zero_when_equal_to_full():
    full = [10.0, 20.0, 30.0, 40.0]
    skip = [0.0, 0.0, 0.0, 0.0]
    assert abs(erasure(full, skip, skip)["E"] - 1.0) < 1e-9
    assert abs(erasure(full, full, skip)["E"]) < 1e-9
    half = [5.0, 10.0, 15.0, 20.0]
    assert abs(erasure(full, half, skip)["E"] - 0.5) < 1e-9


def test_per_fact_gain_subtracts_the_same_fact_baseline():
    run = {"before": {"triviaqa_new": {"per_example_f1": [1.0, 2.0]}}, "final": {"new_f1_per_fact": [4.0, 2.0]}}
    assert per_fact_gain(run) == [3.0, 0.0]
