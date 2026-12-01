"""Config coercion: PyYAML parses `1e-6` (no decimal point) as a string."""
import pytest

from config import Config, load_config


def _yaml(tmp_path, text="run_id: t\n"):
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_scientific_notation_overrides_become_floats(tmp_path):
    cfg = load_config(_yaml(tmp_path), ["update_lr_full_ft=1e-6", "update_lr_lora=3e-4", "update_lr_sparse=2"])
    assert cfg.update_lr_full_ft == 1e-6 and isinstance(cfg.update_lr_full_ft, float)
    assert cfg.update_lr_lora == 3e-4 and isinstance(cfg.update_lr_sparse, float)


def test_scientific_notation_in_yaml_file_becomes_float(tmp_path):
    cfg = load_config(_yaml(tmp_path, "warmup_lr: 1e-3\nseq_len: '256'\n"))
    assert cfg.warmup_lr == 1e-3 and cfg.seq_len == 256


def test_optional_and_list_fields_still_work(tmp_path):
    cfg = load_config(_yaml(tmp_path), ["eval_limit=50", "eval_limit_intermediate=null", "bank_grid_sides=[16, 8]"])
    assert cfg.eval_limit == 50 and cfg.eval_limit_intermediate is None and cfg.bank_grid_sides == [16, 8]


@pytest.mark.parametrize("override", ["update_lr_lora=fast", "seq_len=1.5", "inner_residual=1", "chain_depth=true"])
def test_wrong_types_fail_at_load_time(tmp_path, override):
    with pytest.raises(TypeError):
        load_config(_yaml(tmp_path), [override])


def test_defaults_are_valid():
    Config().validate()
