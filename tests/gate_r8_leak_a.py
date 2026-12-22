"""Helper for tests/test_verify_mllab_gate_round8_api.py (not collected on its own): module-scoped and function-scoped fixtures that configure the gate root and then FAIL, as an app fixture does."""
import pytest

from src.mllab import gate as bg
from tests.gate_helpers import default_prices, record_real_ladder


@pytest.fixture(scope="module")
def modapp(tmp_path_factory):
    root = tmp_path_factory.mktemp("r8_leak_mod")
    bg.configure(root)
    record_real_ladder(root, (5,), prices=default_prices())
    return root


def test_module_app_records_a_ladder(modapp):
    assert bg.read_records(modapp)


def test_a_test_that_sets_the_root_directly_and_then_raises():
    bg.ROOT = __import__("pathlib").Path("/nonexistent/r8_direct")
    raise RuntimeError("boom")                                                                      # the conftest finalizer must still restore the root


@pytest.fixture
def failing_fixture(tmp_path):
    bg.configure(tmp_path)
    record_real_ladder(tmp_path, (5,), prices=default_prices())
    raise RuntimeError("fixture setup fails after configuring")


def test_uses_a_fixture_that_fails_after_configure(failing_fixture):
    pass                                                                                            # never runs (setup error)
