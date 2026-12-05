"""Linear quantile regression and quantile boosting: exactness against statsmodels / the sample quantile, optimality conditions, crossing repair, recovery of known conditional quantiles in simulated
worlds, honest comparison with the oracle, invalid inputs."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from statsmodels.regression.quantile_regression import QuantReg

from src.distributional import quantile as qm
from src.distributional import scoring as sc
from src.distributional import sim
from src.distributional.predictive import Normal, QuantileSet


def _pin(y, q, tau):
    d = y - q
    return float(np.mean(np.where(d >= 0, tau * d, (tau - 1) * d)))


def _oracle_crps(te, levels):
    """The oracle scored with the SAME finite-level approximation as the quantile models (``crps_quantiles`` ignores the tails beyond the outer levels, so it is not comparable with the exact CRPS)."""
    return QuantileSet(levels, te["oracle"].quantile(levels)).crps(te["y"]).mean()


def _split(world, n=3000, n_test=3000, seed=0):
    tr, te = sim.simulate(world, n, seed=seed), sim.simulate(world, n_test, seed=seed + 1000)
    return tr, te


def test_the_lp_solution_has_the_same_pinball_loss_as_statsmodels_and_close_coefficients():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((600, 3))
    y = 0.5 + X @ np.array([1.0, -0.5, 0.0]) + rng.standard_normal(600) * (1 + 0.3 * np.abs(X[:, 0]))
    for tau in (0.1, 0.5, 0.9):
        sc_ = qm._Scaler().fit(X)
        Z = sc_.transform(X)
        b = qm.fit_qr_level(Z, y, tau)
        ref = QuantReg(y, np.column_stack([np.ones(600), Z])).fit(q=tau, max_iter=5000).params
        loss = lambda c: _pin(y, np.column_stack([np.ones(600), Z]) @ c, tau)
        assert loss(b) <= loss(ref) + 1e-9                                                   # the LP is the exact minimiser: never worse than the IRLS solution
        assert np.allclose(b, ref, atol=0.05)


def test_without_regressors_the_fit_is_the_sample_quantile_up_to_the_loss():
    rng = np.random.default_rng(1)
    y = rng.standard_t(4, 400)
    X = np.zeros((400, 1))                                                                   # constant column: its standard deviation is 0, treated as 1
    m = qm.LinearQuantileRegression([0.1, 0.5, 0.9]).fit(X, y)
    q = m.predict(X[:1]).q[0]
    for t, v in zip((0.1, 0.5, 0.9), q):
        assert _pin(y, np.full(400, v), t) <= _pin(y, np.full(400, np.quantile(y, t)), t) + 1e-12


def test_optimality_the_share_of_negative_residuals_is_tau_within_the_number_of_parameters():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((800, 4))
    y = X[:, 0] + rng.standard_normal(800)
    m = qm.LinearQuantileRegression([0.2, 0.5, 0.8]).fit(X, y)
    q = m.predict(X).q
    for k, t in enumerate((0.2, 0.5, 0.8)):
        assert abs((y < q[:, k]).mean() - t) <= (X.shape[1] + 1) / 800 + 1e-9


def test_the_median_slope_is_recovered_and_the_gap_to_the_oracle_is_reported():
    tr, te = _split("hetero")
    m = qm.LinearQuantileRegression().fit(tr["X"], tr["y"])
    assert abs(m.coef_[3, 1] / m.scaler_.sd_[0] - 0.5) < 0.06                                # the median coefficient on x0 (back on the raw scale)
    pred = m.predict(te["X"])
    crps_m, crps_o = pred.crps(te["y"]).mean(), _oracle_crps(te, m.levels)
    unconditional = qm.LinearQuantileRegression().fit(np.zeros((len(tr["y"]), 1)), tr["y"]).predict(np.zeros((len(te["y"]), 1))).crps(te["y"]).mean()
    assert crps_o < crps_m < unconditional                                                  # better than ignoring the features, worse than the truth (the scale is not linear in x1)


def test_intervals_have_roughly_nominal_marginal_coverage_out_of_sample():
    tr, te = _split("student", seed=3)
    for model in (qm.LinearQuantileRegression(), qm.QuantileBoosting()):
        pred = model.fit(tr["X"], tr["y"]).predict(te["X"])
        lo, hi = pred.interval(0.9)
        cov = float(((te["y"] >= lo) & (te["y"] <= hi)).mean())
        l, h = sc.wilson(int(cov * len(te["y"])), len(te["y"]), 0.99)
        assert abs(cov - 0.9) < 0.04, (type(model).__name__, cov, (l, h))


def test_boosting_is_no_better_than_linear_quantiles_where_the_world_is_nearly_linear_and_better_where_it_is_not():
    """Honest comparison: in `hetero` seven linear quantile lines are already within 3% of the oracle (boosting is not better); in `regime` (weights depend on x0 through a logistic) boosting wins."""
    tr, te = _split("hetero", seed=4)
    lin = qm.LinearQuantileRegression().fit(tr["X"], tr["y"]).predict(te["X"])
    gbm = qm.QuantileBoosting(n_estimators=150).fit(tr["X"], tr["y"]).predict(te["X"])
    o = _oracle_crps(te, lin.levels)
    assert (lin.crps(te["y"]).mean() - o) / o < 0.03 and (gbm.crps(te["y"]).mean() - o) / o < 0.03
    tr, te = _split("regime", seed=14)
    lin = qm.LinearQuantileRegression().fit(tr["X"], tr["y"]).predict(te["X"])
    gbm = qm.QuantileBoosting(n_estimators=150).fit(tr["X"], tr["y"]).predict(te["X"])
    assert gbm.crps(te["y"]).mean() < lin.crps(te["y"]).mean()


def test_boosted_intervals_adapt_to_a_conditional_scale():
    tr, te = _split("hetero", seed=4)
    gbm = qm.QuantileBoosting(n_estimators=150).fit(tr["X"], tr["y"]).predict(te["X"])
    # conditional coverage in the calm and the volatile half of the test set: the boosted intervals adapt, the linear ones adapt less
    vol = np.exp(0.5 * te["X"][:, 1])
    calm = vol < np.median(vol)
    lo, hi = gbm.interval(0.8)
    hit = (te["y"] >= lo) & (te["y"] <= hi)
    assert abs(hit[calm].mean() - 0.8) < 0.07 and abs(hit[~calm].mean() - 0.8) < 0.07


def test_quantile_models_follow_a_bimodal_conditional_law_where_a_gaussian_cannot():
    tr, te = _split("bimodal", seed=5)
    gbm = qm.QuantileBoosting(levels=np.linspace(0.05, 0.95, 19), n_estimators=100).fit(tr["X"], tr["y"]).predict(te["X"])
    o = _oracle_crps(te, np.linspace(0.05, 0.95, 19))
    gauss = Normal(np.full(len(te["y"]), tr["y"].mean()), np.full(len(te["y"]), tr["y"].std())).crps(te["y"]).mean()
    assert (gbm.crps(te["y"]).mean() - o) / o < 0.08
    assert gauss > gbm.crps(te["y"]).mean()


def test_null_world_no_conditional_skill_over_the_unconditional_quantiles():
    tr, te = _split("noise", seed=6)
    gbm = qm.QuantileBoosting(n_estimators=60).fit(tr["X"], tr["y"]).predict(te["X"]).crps(te["y"]).mean()
    unc = qm.LinearQuantileRegression().fit(np.zeros((len(tr["y"]), 1)), tr["y"]).predict(np.zeros((len(te["y"]), 1))).crps(te["y"]).mean()
    assert gbm >= unc * 0.995                                                                # it does not beat the unconditional model on pure noise (it is typically slightly worse)


def test_crossing_is_repaired_and_reported():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((60, 4))
    y = rng.standard_normal(60)
    m = qm.LinearQuantileRegression(np.linspace(0.05, 0.95, 19)).fit(X, y)
    Xn = rng.standard_normal((200, 4)) * 3.0                                                  # extrapolation makes crossing certain
    raw = m._raw(Xn)
    assert (np.diff(raw, axis=1) < 0).any()
    q = m.predict(Xn).q
    assert (np.diff(q, axis=1) >= 0).all() and np.allclose(np.sort(raw, axis=1), q)
    assert m.predict(Xn).crossed > 0
    assert "rearrangement" in m.diagnostics()["repair"]


def test_the_lightgbm_engine_agrees_with_sklearn_in_quality():
    pytest.importorskip("lightgbm")
    tr, te = _split("hetero", n=2000, n_test=2000, seed=8)
    a = qm.QuantileBoosting(engine="sklearn", n_estimators=100).fit(tr["X"], tr["y"]).predict(te["X"]).crps(te["y"]).mean()
    b = qm.QuantileBoosting(engine="lightgbm", n_estimators=100).fit(tr["X"], tr["y"]).predict(te["X"]).crps(te["y"]).mean()
    assert abs(a - b) / a < 0.08


def test_pinball_losses_of_the_fitted_levels_are_below_those_of_the_unconditional_quantile_in_sample():
    tr, _ = _split("hetero", n=1500, seed=9)
    m = qm.LinearQuantileRegression([0.1, 0.5, 0.9]).fit(tr["X"], tr["y"])
    q = m.predict(tr["X"]).q
    for k, t in enumerate((0.1, 0.5, 0.9)):
        assert _pin(tr["y"], q[:, k], t) <= _pin(tr["y"], np.full(1500, np.quantile(tr["y"], t)), t) + 1e-12      # the LP can always fall back to the constant


@pytest.mark.parametrize("bad", [dict(levels=[0.5, 0.4]), dict(levels=[0.0, 0.5]), dict(levels=[0.2, 1.0]), dict(levels=list(np.linspace(0.01, 0.99, 30)))])
def test_invalid_levels_are_refused(bad):
    with pytest.raises(ValueError):
        qm.LinearQuantileRegression(**bad)


def test_invalid_data_is_refused():
    rng = np.random.default_rng(10)
    X, y = rng.standard_normal((100, 2)), rng.standard_normal(100)
    m = qm.LinearQuantileRegression()
    with pytest.raises(ValueError):
        m.fit(X[:50], y)
    with pytest.raises(ValueError):
        m.fit(np.where(X > 1, np.nan, X), y)
    with pytest.raises(ValueError):
        m.fit(X.astype(bool), y)
    with pytest.raises(ValueError):
        m.fit(X, np.r_[y[:-1], np.inf])
    m.fit(X, y)
    with pytest.raises(ValueError):
        m.predict(rng.standard_normal((5, 3)))
    with pytest.raises(ValueError):
        qm.QuantileBoosting(n_estimators=3)
    with pytest.raises(ValueError):
        qm.QuantileBoosting(engine="xgboost")
    assert isinstance(m.predict(X[:3]), QuantileSet)


def test_refitting_with_the_future_rewritten_leaves_a_model_fitted_on_the_past_unchanged():
    """A model is a function of its training rows only: rows after the cut are never read."""
    rng = np.random.default_rng(11)
    X, y = rng.standard_normal((500, 3)), rng.standard_normal(500)
    a = qm.LinearQuantileRegression().fit(X[:300], y[:300]).predict(X[300:310]).q
    X2, y2 = X.copy(), y.copy()
    X2[300:], y2[300:] = rng.standard_normal((200, 3)), rng.standard_normal(200)
    b = qm.LinearQuantileRegression().fit(X2[:300], y2[:300]).predict(X[300:310]).q
    assert np.array_equal(a, b)
