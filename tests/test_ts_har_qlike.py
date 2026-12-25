"""Wave 4b: HAR + QLIKE/pinball/squared-error primary metrics inside the fair protocol (P29.1.02, P29.2.06)."""
import math

import numpy as np
import pandas as pd
import pytest

from src.forecast import evaluate as ev
from src.forecast import scoring as S
from src.forecast.base import History
from src.forecast.registry import METHODS


def hist(n=900, seed=0, vol=0.01):
    r = np.random.default_rng(seed).normal(0, vol, n)
    return History(100 * np.exp(np.cumsum(r)), pd.bdate_range("2018-01-01", periods=n))


def test_qlike_closed_form_and_minimised_at_true_variance():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 200000)
    # expected QLIKE of a variance forecast v for N(0,1) outcomes is log v + 1/v, minimised at v = 1
    grid = [0.5, 0.8, 1.0, 1.25, 2.0]
    mean_loss = [np.mean(np.log(v) + y ** 2 / v) for v in grid]
    assert grid[int(np.argmin(mean_loss))] == 1.0
    draws = rng.normal(0, 2.0, 5000)
    v = float(np.var(draws, ddof=1))
    assert ev.horizon_loss("qlike", draws, 1.5) == pytest.approx(math.log(v) + 2.25 / v, rel=1e-12)


def test_other_metrics_match_scoring_module():
    d = np.random.default_rng(2).normal(0, 1, 400)
    assert ev.horizon_loss("crps", d, 0.3) == pytest.approx(float(S.crps(d, np.array([0.3]))[0]))
    assert ev.horizon_loss("pinball", d, 0.3) == pytest.approx(float(S.pinball(d, np.array([0.3])).mean()))
    assert ev.horizon_loss("squared_error", d, 0.3) == pytest.approx((d.mean() - 0.3) ** 2)


def test_qlike_degenerate_variance_refused():
    with pytest.raises(ev.ForecastError):
        ev.horizon_loss("qlike", np.ones(50), 0.1)


def test_unknown_metric_refused_and_declared_in_identity():
    h = hist()
    with pytest.raises(ev.ProtocolError):
        ev.evaluate_fair(h, {"har": METHODS["har"]}, tier="exploratory", primary_metric="sharpe")
    kw = dict(horizon=5, n_origins=25, n_paths=200, tier="exploratory", seed=1)
    a = ev.evaluate_fair(h, {"har": METHODS["har"], "riskmetrics": METHODS["riskmetrics"]}, primary_metric="qlike", **kw)
    b = ev.evaluate_fair(h, {"har": METHODS["har"], "riskmetrics": METHODS["riskmetrics"]}, primary_metric="crps", **kw)
    assert a["identity"]["hash"] != b["identity"]["hash"]
    assert a["primary_metric"] == "qlike" and set(a["mean_loss"]) == {"har", "riskmetrics"} and a["mean_crps"] == {}
    assert np.isfinite(a["loss"]).all()


def test_har_beats_flat_vol_under_volatility_clustering_qlike():
    """Synthetic GARCH(1,1)-type clustering: a variance-adaptive model should lose less QLIKE than a constant-variance model (simulation evidence, not empirical)."""
    rng = np.random.default_rng(7)
    n = 1600
    r = np.zeros(n)
    s2 = 1e-4
    for t in range(n):
        r[t] = math.sqrt(s2) * rng.standard_normal()
        s2 = 2e-6 + 0.12 * r[t] ** 2 + 0.85 * s2
    h = History(100 * np.exp(np.cumsum(r)), pd.bdate_range("2015-01-01", periods=n))
    out = ev.evaluate_fair(h, {"har": METHODS["har"], "gbm": METHODS["gbm"]}, horizon=5, n_origins=60, step=10, n_paths=300, tier="exploratory", primary_metric="qlike", seed=3)
    assert out["mean_loss"]["har"] < out["mean_loss"]["gbm"]


# ---- output kinds (P29.1.01): quantiles and mean_variance
from scipy import stats as sps  # noqa: E402

from src.forecast import protocol as P  # noqa: E402
from src.forecast.base import Forecast  # noqa: E402


def test_summarise_kinds_and_units():
    x = np.random.default_rng(0).normal(0.01, 0.05, (4000, 3))
    fc = Forecast(x)
    q = P.summarise(fc, "quantiles", (2, 3), levels=(0.1, 0.5, 0.9))
    assert q["horizons"][2][0.5] == pytest.approx(np.median(x[:, 1]))
    mv = P.summarise(fc, "mean_variance", (3,))["horizons"][3]
    assert mv["mean"] == pytest.approx(x[:, 2].mean()) and mv["variance"] == pytest.approx(x[:, 2].var(ddof=1))
    assert P.summarise(fc, "samples", (1,))["horizons"][1].shape == (4000,)
    with pytest.raises(ValueError):
        P.summarise(fc, "density", (1,))
    with pytest.raises(ValueError):
        P.summarise(fc, "quantiles", (1,), levels=(0.0, 0.5))


def test_quantile_roundtrip_recovers_normal_quantiles():
    lv = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    d = P.samples_from_quantiles(lv, sps.norm.ppf(lv, 0.01, 0.04), n=20000, seed=1)
    assert np.quantile(d, 0.5) == pytest.approx(0.01, abs=2e-3) and np.quantile(d, 0.95) == pytest.approx(sps.norm.ppf(0.95, 0.01, 0.04), abs=2e-3)


def test_quantile_crossing_and_bad_levels_refused():
    with pytest.raises(ValueError):
        P.samples_from_quantiles([0.1, 0.5, 0.9], [0.0, -0.1, 0.1])
    with pytest.raises(ValueError):
        P.samples_from_quantiles([0.5, 0.1, 0.9], [0.0, 0.1, 0.2])
    with pytest.raises(ValueError):
        P.samples_from_quantiles([0.0, 0.5, 1.0], [0.0, 0.1, 0.2])


def test_mean_variance_draws_have_exact_moments_and_gaussian_crps():
    d = P.samples_from_mean_variance(0.02, 0.0009, n=4000, seed=3)
    assert d.mean() == pytest.approx(0.02) and d.var(ddof=1) == pytest.approx(0.0009)
    y = 0.05
    z = (y - 0.02) / 0.03
    closed = 0.03 * (z * (2 * sps.norm.cdf(z) - 1) + 2 * sps.norm.pdf(z) - 1 / math.sqrt(math.pi))      # Gneiting-Raftery closed-form Gaussian CRPS
    assert S.crps(d, np.array([y]))[0] == pytest.approx(closed, rel=0.02)
    with pytest.raises(ValueError):
        P.samples_from_mean_variance(0.0, 0.0)


def test_api_accepts_declared_metric_and_rejects_unknown():
    from src.webapp.api import ApiError
    from src.webapp.tsresearch_api import TsResearchApi
    api = TsResearchApi()
    r = api.compare({"dgp": "random_walk", "tier": "exploratory", "metric": "qlike", "methods": ["riskmetrics"], "seed": 0, "horizon": 5})
    assert r["primary_metric"] == "qlike" and r["mean_crps"] == {} and set(r["mean_loss"]) == set(r["models"])
    with pytest.raises(ApiError):
        api.compare({"dgp": "random_walk", "tier": "exploratory", "metric": "sharpe", "methods": ["riskmetrics"]})
