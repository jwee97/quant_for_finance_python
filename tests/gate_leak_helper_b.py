"""Helper for tests/test_verify_mllab_gate_round7_api.py (not collected on its own): runs after helper A in the same process and states what a later, unrelated test must see: an empty gate root."""
from src.mllab import gate as bg


def test_a_later_unrelated_test_sees_no_ladder_of_an_earlier_module():
    assert bg.read_records(bg.app_root()) == [], f"stale gate root {bg.ROOT} holds ladders recorded by an earlier module"
