"""Helper (not collected on its own): a CLASS-scoped fixture that configures the gate root. The conftest restores the root per module and per test, not per class."""
import pytest

from src.mllab import gate as bg
from tests.gate_helpers import default_prices, record_real_ladder


class TestFirst:
    @pytest.fixture(scope="class")
    def clsapp(self, tmp_path_factory):
        root = tmp_path_factory.mktemp("r8_leak_cls")
        bg.configure(root)
        record_real_ladder(root, (5,), prices=default_prices())
        return root

    def test_class_app_records_a_ladder(self, clsapp):
        assert bg.read_records(clsapp)


class TestSecond:
    def test_another_class_in_the_same_module_sees_no_ladder_of_the_first(self):
        assert bg.read_records(bg.app_root()) == [], f"stale gate root {bg.ROOT} holds ladders recorded by an earlier class"
