"""Helper for tests/test_verify_mllab_gate_round8_api.py (not collected on its own): runs AFTER gate_r8_leak_a in the same process; no ladder and no root of the earlier module may be visible."""
from src.mllab import gate as bg


def test_no_ladder_of_an_earlier_module_is_visible():
    assert bg.read_records(bg.app_root()) == [], f"stale gate root {bg.ROOT} holds ladders recorded by an earlier module"


def test_the_root_is_not_the_nonexistent_one_set_directly():
    assert "r8_direct" not in str(bg.ROOT) and "r8_leak_mod" not in str(bg.ROOT)
