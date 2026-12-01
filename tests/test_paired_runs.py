import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("paired_runs", ROOT / "scripts" / "paired_runs.py")
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)


def _rec(run_id, nq, probe):
    return {"stage": "stage3_continual", "run_id": run_id, "final": {"per_example": {"nq": nq, "triviaqa": probe}}}


def test_paired_difference_and_run_selection(tmp_path):
    f = tmp_path / "runs.jsonl"
    rows = [
        _rec("x_memory_adam_a", [10.0, 20.0, 30.0, 40.0], [1.0, 2.0, 3.0, 4.0]),
        _rec("x_memory_adam_b", [12.0, 22.0, 32.0, 42.0], [1.0, 2.0, 3.0, 4.0]),
        {"stage": "other", "run_id": "x_memory_adam_c"},
    ]
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    runs = pr.load_runs(f)
    assert set(runs) == {"x_memory_adam_a", "x_memory_adam_b"}
    out = pr.compare(pr.pick(runs, "adam_a"), pr.pick(runs, "adam_b"))
    assert abs(out["NQ"]["mean"] - 2.0) < 1e-9 and out["NQ"]["lo"] == out["NQ"]["hi"] == 2.0
    assert out["probe"]["mean"] == 0.0
