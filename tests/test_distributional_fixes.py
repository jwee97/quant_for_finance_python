"""Regression tests for the defects the independent verification found (CDF clipping, point-in-time ACI with a delay, the empty-set convention, name-list validation, stray data, the audit cut, the exact
variance decomposition). Each test fails on the code before the fix."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.distributional import conformal as cf
from src.distributional import ensemble as en
from src.distributional import pipeline as pl
from src.distributional import scoring as sc
from src.distributional import sim
from src.distributional.predictive import MixtureNormal, Normal
from src.ml import calibration as cal
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ CDF clipping
def test_the_mixture_cdf_and_pit_stay_inside_zero_and_one_for_every_outcome():
    rng = np.random.default_rng(0)
    for _ in range(300):
        w = rng.random((1, 60)) ** 3
        w /= w.sum()
        m = MixtureNormal(w, rng.standard_normal((1, 60)), np.full((1, 60), 0.3))
        for y in (-50.0, 0.0, 50.0):
            c = m.cdf(np.array([y]))[0]
            assert 0.0 <= c <= 1.0
        p = sc.pit_mixture_normal(np.array([50.0]), w, rng.standard_normal((1, 60)), np.full((1, 60), 0.3))
        assert 0.0 <= p[0] <= 1.0
    sc.pit_histogram(m.cdf(np.array([50.0, -50.0, 0.0])))                                                  # the histogram accepts them


def test_the_pooled_cdf_is_clipped_too():
    a, b = Normal([0.0], [1.0]), Normal([0.0], [1.0])
    pool = en._PooledCDF([a, b], np.array([0.5, 0.5 + 1e-15]))                                              # weights that sum to just above one
    assert pool.cdf(np.array([40.0]))[0] <= 1.0


def test_the_kde_walk_forward_scores_a_series_whose_later_returns_are_ten_times_noisier():
    r = sim.ar_garch_returns(1300, seed=3)["returns"]
    r2 = r.copy()
    r2[900:] = np.random.default_rng(1).standard_normal(len(r) - 900) * 10 * r.std()
    out = pl.walk_forward(r2, models=("cde_kde",), horizon=5, min_train=600, refit_every=20, seed=3)
    assert out["models"]["cde_kde"]["crps"] > 0 and out["models"]["cde_kde"]["pit_ks_p"] is not None


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ ACI: point in time and the empty set
def _old_aci(pred, y, alpha, gamma, window, min_cal):
    """The recursion of ml.calibration.adaptive_conformal before the fix, for delay = 1 and an alpha_t that stays inside (0, 1) (there the two versions must agree exactly)."""
    resid = (y - pred).abs()
    a_t = alpha
    lo, hi = pd.Series(np.nan, index=pred.index), pd.Series(np.nan, index=pred.index)
    for i in range(len(pred)):
        if not np.isfinite(pred.iloc[i]):
            continue
        hist = resid.iloc[max(0, i - 1 - window + 1): max(0, i - 1 + 1)].dropna().to_numpy()
        if len(hist) < min_cal:
            continue
        q = cal._conformal_quantile(hist, a_t)
        lo.iloc[i], hi.iloc[i] = pred.iloc[i] - q, pred.iloc[i] + q
        miss = float(not (lo.iloc[i] <= y.iloc[i] <= hi.iloc[i]))
        a_t = a_t + gamma * (alpha - miss)
    return lo, hi


def test_delay_one_reproduces_the_original_recursion_exactly_in_both_implementations():
    rng = np.random.default_rng(1)
    n = 800
    y = pd.Series(rng.standard_normal(n))
    pred = pd.Series(np.zeros(n))
    lo, hi = _old_aci(pred, y, 0.1, 0.01, 100, 30)
    new = cal.adaptive_conformal(pred, y, alpha=0.1, gamma=0.01, window=100, min_calibration=30, delay=1)
    assert np.array_equal(lo.to_numpy(), new["lower"].to_numpy(), equal_nan=True) and np.array_equal(hi.to_numpy(), new["upper"].to_numpy(), equal_nan=True)
    mine = cf.online_conformal(y.to_numpy(), np.zeros(n), 0.1, "aci", gamma=0.01, window=100, min_calibration=30, delay=1)
    assert np.allclose(mine["lower"], new["lower"].to_numpy(), equal_nan=True)


@pytest.mark.parametrize("delay", [2, 5])
def test_existing_aci_with_a_delay_uses_no_outcome_younger_than_the_delay(delay):
    rng = np.random.default_rng(2)
    n, t0 = 400, 300
    y = pd.Series(rng.standard_normal(n))
    pred = pd.Series(np.zeros(n))
    a = cal.adaptive_conformal(pred, y, alpha=0.1, gamma=0.05, window=100, min_calibration=20, delay=delay)
    y2 = y.copy()
    y2.iloc[t0 - delay + 1:t0 + 1] += 50.0                                                                  # outcomes younger than `delay` at t0, and t0 itself
    b = cal.adaptive_conformal(pred, y2, alpha=0.1, gamma=0.05, window=100, min_calibration=20, delay=delay)
    assert a["lower"].iloc[t0] == b["lower"].iloc[t0] and a["upper"].iloc[t0] == b["upper"].iloc[t0]
    assert a["levels"].iloc[t0] == b["levels"].iloc[t0]


@pytest.mark.parametrize("delay", [1, 3, 8])
@pytest.mark.parametrize("kind", ["iid", "alternating", "huge", "zeros", "shift"])
def test_the_aci_bound_holds_for_a_delay_in_both_implementations(kind, delay):
    rng = np.random.default_rng(3)
    n = 2500
    y = {"iid": rng.standard_normal(n), "alternating": np.where(np.arange(n) % 2 == 0, 1e-3, 1e3), "huge": np.full(n, 1e6) * np.sign(rng.standard_normal(n)), "zeros": np.zeros(n),
         "shift": np.where(np.arange(n) < n // 2, 1.0, 10.0) * rng.standard_normal(n)}[kind]
    old = cal.adaptive_conformal(pd.Series(np.zeros(n)), pd.Series(y), alpha=0.1, gamma=0.02, window=100, min_calibration=20, delay=delay)
    assert abs(old["average_miscoverage"] - 0.1) <= old["bound"] + 1e-12
    new = cf.online_conformal(y, np.zeros(n), 0.1, "aci", gamma=0.02, window=100, min_calibration=20, delay=delay)
    assert new["aci_bound_met"], (kind, delay, new["aci_gap"], new["aci_bound"])


def test_a_perfect_forecast_no_longer_breaks_the_stated_bound_because_the_set_is_empty_when_alpha_reaches_one():
    n = 3000
    r = cal.adaptive_conformal(pd.Series(np.zeros(n)), pd.Series(np.zeros(n)), alpha=0.1, gamma=0.01, window=100, min_calibration=20)
    assert abs(r["average_miscoverage"] - 0.1) <= r["bound"] + 1e-12
    assert r["n_empty"] > 0 and "EMPTY SET" in cal.adaptive_conformal.__doc__


def test_a_delay_must_be_a_non_negative_whole_number_and_zero_keeps_its_old_behaviour():
    with pytest.raises(ValueError):
        cal.adaptive_conformal(pd.Series(np.zeros(100)), pd.Series(np.zeros(100)), delay=-1)
    with pytest.raises(ValueError):
        cal.adaptive_conformal(pd.Series(np.zeros(100)), pd.Series(np.zeros(100)), delay=1.5)
    rng = np.random.default_rng(6)
    y = pd.Series(rng.standard_normal(300))
    r0 = cal.adaptive_conformal(pd.Series(np.zeros(300)), y, alpha=0.1, gamma=0.02, window=60, min_calibration=20, delay=0)
    assert r0["n"] > 0 and np.isfinite(r0["average_miscoverage"]) and abs(r0["average_miscoverage"] - 0.1) <= r0["bound"] + 1e-12


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ variance decomposition
def test_total_variance_is_exactly_the_variance_of_the_equal_weight_pool():
    rng = np.random.default_rng(4)
    members = [Normal(rng.standard_normal(6), np.exp(0.3 * rng.standard_normal(6))) for _ in range(5)]
    d = en.decompose_uncertainty(members)
    assert np.allclose(d["total"], en.linear_pool(members).std() ** 2, rtol=1e-9)
    assert np.allclose(d["total"], d["aleatoric"] + d["epistemic"]) and np.all(d["epistemic_unbiased"] > d["epistemic"])
    assert np.allclose(d["epistemic_unbiased"], d["epistemic"] * 5 / 4)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ the point-in-time audit with a cut inside a block
def test_the_audit_catches_a_training_label_that_ends_one_day_late_even_when_the_cut_is_mid_block(monkeypatch):
    """A model fitted at a block's first origin t0 that reads the return of day t0 + 1: only a rewrite that STARTS at t0 shows it; the cut asked for is in the middle of the block."""
    holder = {}
    real_features = pl.features

    def spy(r):
        holder["r"] = np.asarray(r, dtype=float)
        return real_features(r)

    class Leaky:
        def fit(self, X, y):
            t0 = len(y) + 5 + (pl.WARMUP - 1) - 1                                                          # the first origin of the block: rows WARMUP-1 .. t0-h
            self.v = float(holder["r"][t0 + 1])                                                           # one day beyond the origin: the label that ended late
            return self

        def predict(self, X):
            return Normal(np.full(len(X), self.v), np.ones(len(X)))

    real_make = pl.make_model
    monkeypatch.setattr(pl, "features", spy)
    monkeypatch.setattr(pl, "make_model", lambda name, h, seed=0: Leaky() if name == "constant_normal" else real_make(name, h, seed))
    r = sim.ar_garch_returns(1300, seed=5)["returns"]
    a = pl.audit(r, 1000, models=("constant_normal",), horizon=5, min_train=500, refit_every=20)
    assert not a["passed"] and a["max_abs_difference"] > 0 and len(a["cuts_checked"]) == 2
    monkeypatch.setattr(pl, "make_model", real_make)
    ok = pl.audit(r, 1000, models=("constant_normal", "vol_scaled_normal"), horizon=5, min_train=500, refit_every=20)
    assert ok["passed"] and ok["cuts_checked"][0] <= ok["cuts_checked"][1] <= 1000


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ API
@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dist_fix")
    bundle = make_bundle(n_assets=4, n=1500, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


@pytest.mark.parametrize("route,key", [("worlds", "models"), ("walkforward", "models"), ("audit", "models"), ("conformal", "methods")])
@pytest.mark.parametrize("bad", [[[1, 2]], [{"a": 1}], [None], [["split"]], ["split", ["split"]]])
def test_a_name_list_holding_a_non_string_is_a_400(app, route, key, bad):
    with pytest.raises(ApiError):
        app.extra_post["/api/distribution/" + route]({key: bad})


@pytest.mark.parametrize("route,body", [("score", {"y": [0.1] * 40, "mu": [0.0] * 40, "sigma": [1.0] * 40}), ("walkforward", {"returns": [0.01] * 700}), ("tail", {"returns": [0.01] * 700}), ("conformal", {"y": [0.1] * 200, "mid": [0.0] * 200}),
                                         ("audit", {"returns": [0.01] * 700}), ("joint", {"returns": [0.01] * 700}), ("walkforward", {"ticker": "A00"}), ("multivariate", {"tickers": ["A00", "A01", "A02"]})])
def test_data_you_supply_with_a_simulated_source_is_refused_not_ignored(app, route, body):
    with pytest.raises(ApiError) as e:
        app.extra_post["/api/distribution/" + route](body)
    assert "source" in str(e.value)


def test_the_bayes_tab_runs_with_its_own_defaults(app):
    r = app.extra_post["/api/distribution/bayes"]({"kind": "sbc", "n_rep": 50, "n": 300, "p": 2})
    assert r["method_kind"] == "sbc" and r["n"] == 300
    with pytest.raises(ApiError):
        app.extra_post["/api/distribution/bayes"]({"kind": "sbc", "n": 5000})


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ ACI with missing forecasts
@pytest.mark.parametrize("pattern", ["every5", "every2", "blocks", "random"])
def test_delay_one_with_missing_forecasts_is_still_the_original_recursion(pattern):
    rng = np.random.default_rng(11)
    n = 1500
    y = pd.Series(rng.standard_normal(n))
    pred = pd.Series(0.1 * rng.standard_normal(n))
    miss = {"every5": np.arange(n) % 5 == 4, "every2": np.arange(n) % 2 == 1, "blocks": (np.arange(n) // 40) % 3 == 1, "random": rng.random(n) < 0.3}[pattern]
    pred[miss] = np.nan
    lo, hi = _old_aci(pred, y, 0.1, 0.02, 100, 30)
    new = cal.adaptive_conformal(pred, y, alpha=0.1, gamma=0.02, window=100, min_calibration=30, delay=1)
    assert np.array_equal(lo.to_numpy(), new["lower"].to_numpy(), equal_nan=True) and np.array_equal(hi.to_numpy(), new["upper"].to_numpy(), equal_nan=True)


@pytest.mark.parametrize("delay", [1, 2, 5])
@pytest.mark.parametrize("pattern", ["every5", "every2", "blocks", "random"])
@pytest.mark.parametrize("kind", ["zeros", "iid", "alternating"])
def test_the_ml_aci_bound_holds_with_missing_forecasts(kind, pattern, delay):
    rng = np.random.default_rng(12)
    n = 3000
    y = {"zeros": np.zeros(n), "iid": rng.standard_normal(n), "alternating": np.where(np.arange(n) % 2 == 0, 1e-3, 1e3)}[kind]
    miss = {"every5": np.arange(n) % 5 == 4, "every2": np.arange(n) % 2 == 1, "blocks": (np.arange(n) // 40) % 3 == 1, "random": rng.random(n) < 0.3}[pattern]
    pred = np.zeros(n)
    pred[miss] = np.nan
    r = cal.adaptive_conformal(pd.Series(pred), pd.Series(y), alpha=0.1, gamma=0.01, window=100, min_calibration=20, delay=delay)
    assert abs(r["average_miscoverage"] - 0.1) <= r["bound"] + 1e-12, (r["average_miscoverage"], r["bound"])
    with pytest.raises(ValueError):                                                                # the new implementation refuses a missing forecast outright instead of skipping rows
        cf.online_conformal(y, pred, 0.1, "aci", gamma=0.01, window=100, min_calibration=20, delay=delay)
