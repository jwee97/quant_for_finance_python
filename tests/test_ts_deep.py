"""Wave 4c: the shipped ml.deep wrapper behind NetForecaster (mechanism evidence; run alone, torch)."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
torch.set_num_threads(1)

from src.forecast import causality as C                    # noqa: E402
from src.forecast import protocol as P                     # noqa: E402
from src.forecast import scoring as S                      # noqa: E402
from src.forecast.base import History                      # noqa: E402
from src.research import ts_deep as D                      # noqa: E402


def make(n=800, seed=6):
    r = np.random.default_rng(seed).normal(0, 0.01, n)
    return History(100 * np.exp(np.cumsum(r)), pd.bdate_range("2017-01-02", periods=n))


def test_registered_with_the_harness_and_nothing_uncovered():
    assert "net_deep_lstm" in C.CAUSALITY_REGISTRY and C.uncovered() == []


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_deep_net_passes_the_causality_harness_and_is_scored(kind):
    h = make()
    res = C.check_causality(lambda p: D.deep_net_forecaster(kind, 6), h, 600, None, (1, 5), 30, 0)
    assert res["passed"] and not res["inconclusive"], res
    fc = P.forecast_at(D.deep_net_forecaster(kind, 6), h, 600, (1, 5), 100, 3)
    assert np.isfinite(S.crps(fc.at(5), np.array([0.001]))[0]) and np.isfinite(S.pinball(fc.at(5), np.array([0.001]))).all()
    assert P.spec_of(D.deep_net_forecaster(kind)).evidence_class.startswith("mechanism (exploratory")


def test_deterministic_and_validates_input():
    h = make()
    a = P.forecast_at(D.deep_net_forecaster(), h, 600, (3,), 50, 1).samples
    b = P.forecast_at(D.deep_net_forecaster(), h, 600, (3,), 50, 1).samples
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        D.DeepRNNRegressor("transformer")
    with pytest.raises(ValueError):
        D.DeepRNNRegressor().fit(np.zeros((5, 3)), np.zeros(5))
    with pytest.raises(ValueError):
        D.DeepRNNRegressor().fit(np.full((30, 3), np.nan), np.zeros(30))


def test_runs_inside_the_fair_protocol_as_an_exploratory_candidate():
    from src.forecast import evaluate as ev
    from src.research.ts_forecast import evaluate_fair
    f = evaluate_fair(make(1000), {"deep": D.deep_net_forecaster()}, horizon=5, n_origins=25, n_paths=50, tier="exploratory", seed=1)
    assert f["status"]["validation_status"] == "unvalidated" and f["status"]["promotion_eligible"] is False and "deep" in f["models"]
