"""The honest causal forest (src/mathlib/causalforest.py) against a known heterogeneous effect: recovery of a step and a smooth effect, honesty (structure and estimation samples are disjoint), the null of no
heterogeneity, the sampling variability against the infinitesimal-jackknife standard error and the (approximate) coverage of the intervals."""

from __future__ import annotations

import numpy as np
import pytest

from src.mathlib.causalforest import CausalForest


def _data(n, seed, tau, p=4, e=0.5):
    r = np.random.default_rng(seed)
    X = r.uniform(-1, 1, (n, p))
    w = r.binomial(1, e, n)
    y = 2 * X[:, 1] + tau(X) * w + r.standard_normal(n)
    return X, y, w


STEP = lambda X: 1 + 2 * (X[:, 0] > 0)  # noqa: E731
SMOOTH = lambda X: 1 + X[:, 0]  # noqa: E731


def _grid():
    g = np.zeros((9, 4))
    g[:, 0] = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
    g[4, 0] = 0.05
    return g


def test_the_forest_recovers_a_step_heterogeneous_effect_and_beats_the_constant_effect():
    X, y, w = _data(2000, 0, STEP)
    f = CausalForest(200, seed=1).fit(X, y, w)
    Xt = np.random.default_rng(9).uniform(-1, 1, (300, 4))
    Xt[:, 0] = np.where(np.abs(Xt[:, 0]) < 0.15, 0.5, Xt[:, 0])
    pr = f.predict(Xt)
    truth = STEP(Xt)
    rmse = np.sqrt(np.mean((pr["tau"] - truth) ** 2))
    ate = truth.mean()
    assert rmse < 0.35 and rmse < 0.5 * np.sqrt(np.mean((ate - truth) ** 2))                           # far better than a single average effect (rmse 1.0)
    assert pr["tau"][Xt[:, 0] > 0].mean() == pytest.approx(3.0, abs=0.25) and pr["tau"][Xt[:, 0] < 0].mean() == pytest.approx(1.0, abs=0.25)
    assert f.importance()[0] == f.importance().max() and f.importance().sum() == pytest.approx(1.0)       # the splits are made on the covariate that drives the effect


def test_the_forest_recovers_a_smooth_effect_in_the_interior():
    X, y, w = _data(3000, 1, SMOOTH)
    f = CausalForest(300, seed=2).fit(X, y, w)
    pr = f.predict(_grid())
    assert np.max(np.abs(pr["tau"][1:-1] - (1 + _grid()[1:-1, 0]))) < 0.35
    assert np.all(np.diff(pr["tau"]) > -0.3) and pr["tau"][-1] > pr["tau"][0] + 0.8                     # increasing in x0, as the truth is


def test_trees_are_honest_the_structure_and_estimation_samples_are_disjoint():
    X, y, w = _data(600, 2, STEP)
    f = CausalForest(40, seed=3).fit(X, y, w)
    for s, e in zip(f.struct_idx_, f.est_idx_):
        assert len(set(s) & set(e)) == 0 and len(s) + len(e) == f.s_ and len(set(s) | set(e)) == f.s_
    inb = f.inbag_.sum(0)
    assert np.all(inb == f.s_) and f.G * f.L == f.B and all((f.inbag_[:, g * f.L] == f.inbag_[:, g * f.L + 1]).all() for g in range(f.G))     # the trees of a group share one half-sample                                                                         # exactly s observations per tree, drawn without replacement


def test_with_no_heterogeneity_the_forest_is_flat_and_estimates_the_average_effect():
    X, y, w = _data(2000, 3, lambda X: np.full(len(X), 1.5))
    f = CausalForest(200, seed=4).fit(X, y, w)
    pr = f.predict(np.random.default_rng(1).uniform(-1, 1, (200, 4)))
    assert pr["tau"].mean() == pytest.approx(1.5, abs=0.1) and pr["tau"].std() < 0.25                  # no spurious effect modification
    assert np.mean((pr["lower"] <= 1.5) & (1.5 <= pr["upper"])) > 0.85


def test_the_jackknife_standard_error_tracks_the_sampling_variability_of_the_forest():
    pts = np.array([[-0.5, 0, 0, 0], [0.0, 0, 0, 0], [0.5, 0, 0, 0]])
    taus, ses = [], []
    for s in range(20):
        X, y, w = _data(2000, 100 + s, SMOOTH)
        pr = CausalForest(300, seed=s).fit(X, y, w).predict(pts)
        taus.append(pr["tau"])
        ses.append(pr["se"])
    emp_sd, mean_se = np.std(taus, axis=0, ddof=1), np.mean(ses, axis=0)
    assert np.all(mean_se > 0.6 * emp_sd) and np.all(mean_se < 2.5 * emp_sd)                           # the right order of magnitude (slightly conservative)
    bias = np.mean(taus, axis=0) - (1 + pts[:, 0])
    assert np.all(np.abs(bias) < 0.2)


def test_interval_coverage_in_the_interior_is_reasonable_but_not_exact():
    covered = []
    for s in range(8):
        X, y, w = _data(2000, 200 + s, SMOOTH)
        pr = CausalForest(250, seed=s).fit(X, y, w).predict(_grid()[1:-1])
        truth = 1 + _grid()[1:-1, 0]
        covered.append(np.mean((pr["lower"] <= truth) & (truth <= pr["upper"])))
    assert np.mean(covered) > 0.75                                                                      # nominal 0.95: honest forests under-cover where the effect has curvature or at boundaries; the claim is only 'reasonable'


def test_the_standard_error_grows_with_the_outcome_noise():
    pt = np.array([[0.2, 0, 0, 0], [-0.3, 0, 0, 0]])
    se = []
    for sd in (1.0, 3.0):
        r = np.random.default_rng(5)
        X = r.uniform(-1, 1, (2000, 4))
        w = r.binomial(1, 0.5, 2000)
        y = 2 * X[:, 1] + (1 + X[:, 0]) * w + sd * r.standard_normal(2000)
        se.append(CausalForest(300, seed=1).fit(X, y, w).predict(pt)["se"].mean())
    assert se[1] > 1.2 * se[0]                                                                          # (with a fixed number of trees the standard error has a floor from the finite number of trees: it need not shrink with n)


def test_inputs_are_validated_and_propensities_are_used():
    X, y, w = _data(300, 6, STEP)
    with pytest.raises(ValueError):
        CausalForest(10)
    with pytest.raises(ValueError):
        CausalForest(40).fit(X[:100], y[:100], w[:100])
    with pytest.raises(ValueError):
        CausalForest(40).fit(X, y, np.zeros(300, int))
    with pytest.raises(ValueError):
        CausalForest(40).fit(X, y, w, propensity=np.zeros(300))
    X2, y2, w2 = _data(2000, 7, STEP, e=0.3)
    f = CausalForest(100, seed=2).fit(X2, y2, w2, propensity=np.full(2000, 0.3))
    pr = f.predict(np.array([[0.5, 0, 0, 0], [-0.5, 0, 0, 0]]))
    assert pr["tau"][0] > pr["tau"][1] + 1.0


def test_widen_scales_the_interval_around_the_same_estimate_and_is_validated():
    X, y, w = _data(600, 3, SMOOTH)
    g = _grid()[:3]
    a = CausalForest(40, seed=1).fit(X, y, w).predict(g)
    b = CausalForest(40, seed=1, widen=1.5).fit(X, y, w).predict(g)
    assert np.allclose(a["tau"], b["tau"]) and np.allclose(a["se"], b["se"]) and a["widen"] == 1.0 and b["widen"] == 1.5
    assert np.allclose(b["upper"] - b["lower"], 1.5 * (a["upper"] - a["lower"])) and np.allclose(a["upper"] - a["lower"], 2 * 1.96 * a["se"])
    for bad in (0.9, 5.5):
        with pytest.raises(ValueError):
            CausalForest(40, widen=bad)


def test_the_committed_coverage_simulation_supports_the_numbers_quoted_on_the_page():
    import json
    import os
    res = {r["effect"]: r for r in json.load(open(os.path.join(os.path.dirname(__file__), "..", "reports", "causal_forest_coverage.json")))["results"]}
    cov = lambda e, k: res[e]["coverage"][k]  # noqa: E731
    assert res["smooth"]["reps"] >= 60 and res["smooth"]["n"] == 1500 and res["smooth"]["trees"] == 160
    assert cov("smooth", "all@1.0")["wilson"][1] < 0.9                                          # the plain interval is demonstrably below nominal for the smooth effect (and the page says so)
    assert cov("constant", "all@1.0")["wilson"][1] < 0.93 and cov("step", "away_from_jump@1.0")["coverage"] < 0.8
    assert cov("step", "step_at_jump@1.5")["coverage"] < 0.7                                    # no widening repairs a jump
    assert cov("smooth", "all@1.5")["coverage"] >= 0.92 and cov("constant", "all@1.5")["coverage"] >= 0.92 and cov("step", "away_from_jump@1.5")["coverage"] >= 0.88
    assert all(cov(e, k)["coverage"] <= cov(e, k.replace("@1.0", "@2.0"))["coverage"] for e in res for k in res[e]["coverage"] if k.endswith("@1.0"))
