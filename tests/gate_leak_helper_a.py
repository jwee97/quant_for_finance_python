"""Helper for tests/test_verify_mllab_gate_round7_api.py (not collected on its own): a module-scoped app that records a real ladder, as test_ml_integration's ``mlapp`` fixture does."""
import pytest

from tests.gate_helpers import record_real_ladder
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app


@pytest.fixture(scope="module")
def mlapp(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("leak_a")
    data = make_bundle(n_assets=8, n=1300, seed=3, alpha=1.0)
    app = _app(tmp, lambda config: data, root=tmp)
    record_real_ladder(app.root, (5,), prices=data.prices)
    return app


def test_a_module_with_its_own_app_and_ladder(mlapp):
    assert mlapp.root
