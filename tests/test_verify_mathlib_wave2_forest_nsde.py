"""Independent verification of src/mathlib/causalforest.py (MASTER_SPEC 17.9) and src/mathlib/neuralsde.py (17.1): recovery of known effects, honesty checked by perturbing the outcomes of the estimation half, interval coverage
with Wilson intervals, and neural-SDE coefficient recovery on Ornstein-Uhlenbeck and geometric Brownian motion together with the documented identifiability of the drift."""

from __future__ import annotations

import numpy as np
import pytest
from statsmodels.stats.proportion import proportion_confint

from src.mathlib import catalog
from src.mathlib import neuralsde as ns
from src.mathlib.causalforest import CausalForest


def _data(n, seed, tau, p=4, noise=1.0, prop=0.5):
    r = np.random.default_rng(seed)
    X = r.uniform(-1, 1, (n, p))
    w = r.binomial(1, prop, n)
    return X, 2 * X[:, 1] + w * tau(X) + noise * r.standard_normal(n), w


STEP = lambda X: 1 + 2.0 * (X[:, 0] > 0)  # noqa: E731
SMOOTH = lambda X: 1 + X[:, 0]  # noqa: E731


# ---------------------------------------------------------------------------------------------------------------------------------------------- causal forest
def test_forest_recovers_step_and_smooth_effects_much_better_than_a_constant_effect_and_finds_the_modifier():
    Xt = np.random.default_rng(9).uniform(-1, 1, (400, 4))
    Xt[:, 0] = np.where(np.abs(Xt[:, 0]) < 0.15, 0.5, Xt[:, 0])
    for tau, n in ((STEP, 2000), (SMOOTH, 3000)):
        X, y, w = _data(n, 0, tau)
        f = CausalForest(200, seed=1).fit(X, y, w)
        pr = f.predict(Xt)
        truth = tau(Xt)
        rmse = np.sqrt(np.mean((pr["tau"] - truth) ** 2))
        assert rmse < 0.5 * truth.std() and np.corrcoef(pr["tau"], truth)[0, 1] > 0.9
        assert f.importance().argmax() == 0 and f.importance().sum() == pytest.approx(1.0)
    X, y, w = _data(2000, 3, lambda X: np.full(len(X), 1.5))
    flat = CausalForest(200, seed=4).fit(X, y, w).predict(Xt)
    assert flat["tau"].mean() == pytest.approx(1.5, abs=0.1) and flat["tau"].std() < 0.25                       # no spurious heterogeneity under a constant effect


def test_forest_is_honest_the_structure_half_never_estimates_and_the_estimation_half_never_splits():
    X, y, w = _data(800, 1, STEP)
    a = CausalForest(40, seed=5).fit(X, y, w)
    for b in range(a.B):
        assert not (set(a.struct_idx_[b]) & set(a.est_idx_[b])) and len(a.struct_idx_[b]) + len(a.est_idx_[b]) == a.s_
    s0, e0 = a.struct_idx_[0], a.est_idx_[0]
    y_est = y.copy(); y_est[e0] = 1e4 * np.random.default_rng(0).standard_normal(len(e0))                      # wreck the outcomes that tree 0 uses for ESTIMATION
    b_ = CausalForest(40, seed=5).fit(X, y_est, w)
    assert b_.trees_[0] == a.trees_[0]                                                                         # ... its splits are unchanged: they never saw those outcomes
    assert any(abs(b_.leaf_tau_[0][k] - a.leaf_tau_[0][k]) > 10 for k in a.leaf_tau_[0] if k in b_.leaf_tau_[0])  # ... but its leaf effects moved
    y_str = y.copy(); y_str[s0] = y_str[s0][::-1] * -3 + 50                                                    # wreck the outcomes tree 0 uses for STRUCTURE
    c = CausalForest(40, seed=5).fit(X, y_str, w)
    assert c.trees_[0] != a.trees_[0]                                                                          # the splits react to them
    p = CausalForest(40, seed=5)
    with pytest.raises(ValueError):
        p.fit(X, y, np.zeros(len(y), int))                                                                    # one arm only
    with pytest.raises(ValueError):
        p.fit(X[:100], y[:100], w[:100])                                                                      # too small
    with pytest.raises(ValueError):
        CausalForest(10)


def test_known_propensities_remove_confounding_bias_that_the_constant_propensity_default_leaves():
    r = np.random.default_rng(2)
    n = 6000
    X = r.uniform(-1, 1, (n, 3))
    e = 0.2 + 0.6 * (X[:, 1] > 0)                                                                              # treatment chosen on X1, which also drives the outcome
    w = (r.random(n) < e).astype(int)
    y = 3.0 * X[:, 1] + 1.5 * w + r.standard_normal(n)
    pts = np.array([[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, -0.5, 0.0]])
    naive = CausalForest(150, seed=1, mtry=1).fit(X[:, [0, 2]], y, w).predict(pts[:, [0, 2]])["tau"]            # X1 withheld from the forest: unadjusted confounding
    assert abs(naive.mean() - 1.5) > 0.5                                                                       # the 'effect' is an association: it absorbs the confounder
    adj = CausalForest(150, seed=1).fit(X, y, w, propensity=e).predict(pts)["tau"]
    assert abs(adj.mean() - 1.5) < 0.25


def test_interval_coverage_under_the_stated_limits_measured_with_wilson_intervals():
    g = np.zeros((7, 4)); g[:, 0] = np.linspace(-0.6, 0.6, 7)                                                   # the demo's interior grid |x1| < 0.6, smooth effect 1 + x1
    hits = []
    for rep in range(16):
        X, y, w = _data(1500, 500 + rep, SMOOTH)
        pr = CausalForest(160, seed=rep, min_leaf=8).fit(X, y, w).predict(g)
        hits.append((pr["lower"] <= SMOOTH(g)) & (SMOOTH(g) <= pr["upper"]))
    hits = np.array(hits)
    lo, hi = proportion_confint(int(hits.sum()), hits.size, method="wilson")
    assert 0.65 < hits.mean() and hi < 0.95                                                                    # 'reasonable' but demonstrably below the nominal 95 % (measured 0.82, Wilson 0.76-0.87 at 30 reps)
    assert np.all(pr["upper"] > pr["lower"]) and np.all(np.isfinite(pr["se"]))


def test_plain_default_interval_is_documented_as_under_covering_not_as_approximately_valid():
    """Round 3: the round-1 xfail asserted that the DEFAULT plain interval covers at least 90 % (the claim the documentation made). The fixer withdrew that claim and documents 83.6 % (Wilson 0.80-0.87) for the plain interval
    with the conservative `widen` option; the measured coverage is checked in test_verify_mathlib_wave2_round3.py. Here: the withdrawn claim is gone from the module and the page, and the plain interval still under-covers."""
    import src.mathlib.causalforest as cfm
    doc = cfm.__doc__
    assert "approximately* valid" not in doc and "83.6" in doc and "NOT approximately valid" in " ".join(catalog.METHODS["causal.forest"]["assumptions"])
    g = np.zeros((7, 4)); g[:, 0] = np.linspace(-0.6, 0.6, 7)
    hits = []
    for rep in range(12):
        X, y, w = _data(1500, 700 + rep, SMOOTH)
        pr = CausalForest(160, seed=rep, min_leaf=8).fit(X, y, w).predict(g)
        hits.append((pr["lower"] <= SMOOTH(g)) & (SMOOTH(g) <= pr["upper"]))
    assert np.mean(hits) < 0.90


def test_forest_demo_labels_typed_data_with_the_unconfoundedness_warning_and_simulated_data_as_simulated():
    from src.webapp.mathlib_api import MathlibApi
    H = MathlibApi(None).post_routes()["/api/mathlib/causal"]
    sim = H({"method": "forest", "params": {"n": 600, "trees": 40}})
    assert sim["source"] == "simulated" and any(c["name"].startswith("RMSE") for c in sim["checks"])
    r = np.random.default_rng(0)
    x = r.uniform(-1, 1, 500); w = r.binomial(1, 0.5, 500); y = x + w * (1 + x) + r.standard_normal(500)
    typed = H({"method": "forest", "params": {"x": x.tolist(), "y": y.tolist(), "z": w.tolist(), "trees": 40}})
    assert typed["source"] == "user_file" and any("unconfounded" in v for v in typed["warnings"]) and not typed["checks"]


# ---------------------------------------------------------------------------------------------------------------------------------------------- neural SDE
def test_euler_simulator_reproduces_the_exact_moments_of_ornstein_uhlenbeck_and_geometric_brownian_motion():
    P = ns.simulate_sde(lambda x: -1.5 * (x - 0.5), lambda x: 0.4 + 0 * x, 2.0, 1.0, 400, 10000, seed=1)
    assert P[:, -1].mean() == pytest.approx(0.5 + 1.5 * np.exp(-1.5), abs=0.015)
    assert P[:, -1].var() == pytest.approx(0.4 ** 2 / 3.0 * (1 - np.exp(-3.0)), rel=0.07)
    G = ns.simulate_sde(lambda x: 0.1 * x, lambda x: 0.3 * x, 1.0, 1.0, 400, 10000, seed=2)
    assert G[:, -1].mean() == pytest.approx(np.exp(0.1), abs=0.015) and G[:, -1].var() == pytest.approx(np.exp(0.2) * (np.exp(0.09) - 1), rel=0.15)
    with pytest.raises(ValueError):
        ns.simulate_sde(lambda x: x, lambda x: x, 1.0, 1.0, 100, 10 ** 5)


@pytest.mark.skipif(not ns.HAS_TORCH, reason="PyTorch not installed")
def test_neural_sde_recovers_ou_coefficients_and_the_drift_is_identified_by_total_time_not_by_sampling_density():
    th, mu, sg = 1.5, 0.5, 0.4
    drift = lambda x: -th * (x - mu)  # noqa: E731
    diff = lambda x: sg + 0 * x  # noqa: E731

    def errors(T, steps, paths, seed=1):
        P = ns.simulate_sde(drift, diff, 0.5, T, steps, paths, seed=seed)
        f = ns.fit_neural_sde(P, T / steps, epochs=300, seed=0)
        lo, hi = f["x_range"]
        g = np.linspace(lo, hi, 25)
        return np.sqrt(np.mean((f["drift"](g) - drift(g)) ** 2)), np.sqrt(np.mean((f["diffusion"](g) - sg) ** 2)), f
    d_long, s_long, f = errors(10.0, 400, 20)                                                                  # total observed time 200
    assert s_long < 0.02 and d_long < 0.15 and f["loss"][-1] < f["loss"][0]
    d_short, s_short, _ = errors(10.0, 400, 2)                                                                 # total observed time 20
    d_dense, s_dense, _ = errors(10.0, 2000, 2)                                                                # same total time, 5x denser sampling
    assert d_short > 2 * d_long                                                                                # more time pins the drift down
    assert d_dense > 0.5 * d_short and s_dense < 0.6 * s_short                                                 # denser sampling does not pin the drift (within a factor 2) but does sharpen the diffusion


@pytest.mark.skipif(not ns.HAS_TORCH, reason="PyTorch not installed")
def test_neural_sde_recovers_gbm_diffusion_while_its_drift_is_not_identified_on_a_short_record_and_the_caveat_is_stated():
    m, s = 0.1, 0.3
    P = np.clip(ns.simulate_sde(lambda x: m * x, lambda x: s * x, 1.0, 2.0, 400, 60, seed=2), 1e-6, None)
    f = ns.fit_neural_sde(P, 2.0 / 400, epochs=300, seed=0)
    lo, hi = f["x_range"]
    g = np.linspace(lo, hi, 25)
    assert np.mean(np.abs(f["diffusion"](g) / (s * g) - 1)) < 0.05
    assert np.sqrt(np.mean((f["drift"](g) - m * g) ** 2)) > np.std(m * g)                                       # the true drift signal is smaller than the estimation error: not identified here
    spec = catalog.METHODS["calculus.neural_sde"]
    text = " ".join(spec["assumptions"])
    assert "only by the total observed time" in text and "Not the GAN training" in text
    with pytest.raises(ValueError):
        ns.fit_neural_sde(np.zeros((1, 2)), 0.1)
    with pytest.raises(ValueError):
        ns.fit_neural_sde(np.ones((2, 50)), -0.1)
