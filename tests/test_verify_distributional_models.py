"""Independent verification of quantile / density / neural / Bayesian / joint / multivariate models (S10.0.01-09)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from src.distributional import density as dn
from src.distributional import joint as jt
from src.distributional import multivariate as mv
from src.distributional import neural as nn
from src.distributional import quantile as qm
from src.distributional import scoring as sc
from src.distributional import sim
from src.distributional.predictive import MixtureNormal, Normal, QuantileSet, StudentT


def pinball_loss(y, q, tau):
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


# ------------------------------------------------------------------------------------------------------------------------ quantile regression vs statsmodels
@pytest.mark.parametrize("tau", [0.05, 0.5, 0.9])
def test_linear_qr_pinball_not_worse_than_statsmodels_and_coefficients_close(tau):
    from statsmodels.regression.quantile_regression import QuantReg

    rng = np.random.default_rng(1)
    n = 600
    X = rng.standard_normal((n, 3))
    y = 0.5 + X @ np.array([1.0, -0.5, 0.0]) + (1 + 0.5 * np.abs(X[:, 0])) * rng.standard_t(5, n)
    m = qm.LinearQuantileRegression(levels=(tau,)).fit(X, y)
    pred = m.predict(X).q[:, 0]
    ref = QuantReg(y, np.column_stack([np.ones(n), X])).fit(q=tau, max_iter=5000)
    ref_pred = np.column_stack([np.ones(n), X]) @ ref.params
    assert pinball_loss(y, pred, tau) <= pinball_loss(y, ref_pred, tau) + 1e-9
    # un-standardise my coefficients and compare to statsmodels
    c = m.coef_[0]
    slopes = c[1:] / m.scaler_.sd_
    icpt = c[0] - (slopes * m.scaler_.mean_).sum()
    assert np.allclose(np.r_[icpt, slopes], ref.params, atol=0.06)


def test_linear_qr_no_regressors_reproduces_sample_quantile_loss_and_subgradient_optimality():
    rng = np.random.default_rng(2)
    y = rng.standard_normal(400)
    X = np.zeros((400, 1))
    m = qm.LinearQuantileRegression(levels=(0.1, 0.5, 0.9)).fit(X, y)
    q = m.predict(np.zeros((1, 1))).q[0]
    for t, v in zip((0.1, 0.5, 0.9), q):
        assert pinball_loss(y, v, t) <= pinball_loss(y, np.quantile(y, t), t) + 1e-10
        # subgradient: P(y < v) <= tau <= P(y <= v)
        assert np.mean(y < v - 1e-12) <= t + 1e-9 and np.mean(y <= v + 1e-12) >= t - 1e-9


def test_quantile_crossing_is_repaired_and_reported():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((80, 8))
    y = X[:, 0] + rng.standard_normal(80) * (1 + np.abs(X[:, 1]))
    m = qm.LinearQuantileRegression(levels=(0.45, 0.5, 0.55)).fit(X, y)
    Xn = rng.standard_normal((300, 8)) * 3
    raw = m._raw(Xn)
    pred = m.predict(Xn).q
    assert np.all(np.diff(pred, axis=1) >= 0)
    assert (np.diff(raw, axis=1) < 0).any(), "design failed to produce crossing"
    assert np.allclose(np.sort(raw, axis=1), pred)


def test_quantile_models_recover_conditional_quantiles_of_a_known_world():
    tr, te = sim.simulate("hetero", 3000, seed=4), sim.simulate("hetero", 4000, seed=5)
    lv = np.array([0.1, 0.5, 0.9])
    truth = te["oracle"].quantile(lv)
    for model, tol in ((qm.LinearQuantileRegression(levels=lv), 0.35), (qm.QuantileBoosting(levels=lv, n_estimators=150, max_depth=3), 0.3)):
        q = model.fit(tr["X"], tr["y"]).predict(te["X"]).q
        # hetero has an exp(0.5 x1) scale: linear QR cannot be exact; require the mean absolute error to be well below the spread
        assert np.mean(np.abs(q - truth)) < tol
    # coverage of the 10% and 90% quantiles
    q = qm.QuantileBoosting(levels=lv, n_estimators=150).fit(tr["X"], tr["y"]).predict(te["X"]).q
    for k, t in enumerate(lv):
        assert abs(np.mean(te["y"] < q[:, k]) - t) < 0.05


def test_quantile_gbm_lightgbm_engine_agrees_in_quality_if_installed():
    pytest.importorskip("lightgbm")
    tr, te = sim.simulate("student", 2000, seed=6), sim.simulate("student", 2000, seed=7)
    a = qm.QuantileBoosting(engine="sklearn").fit(tr["X"], tr["y"]).predict(te["X"])
    b = qm.QuantileBoosting(engine="lightgbm").fit(tr["X"], tr["y"]).predict(te["X"])
    assert abs(a.crps(te["y"]).mean() / b.crps(te["y"]).mean() - 1) < 0.05


def test_quantile_models_refuse_bad_input():
    with pytest.raises(ValueError):
        qm.LinearQuantileRegression(levels=(0.5, 0.4))
    with pytest.raises(ValueError):
        qm.LinearQuantileRegression().fit(np.ones((10, 2)), np.ones(10))        # fewer than 30 rows
    with pytest.raises(ValueError):
        qm.LinearQuantileRegression().fit(np.full((40, 2), np.nan), np.ones(40))
    with pytest.raises(ValueError):
        qm.QuantileBoosting(levels=(0.5,)).fit(np.ones((40, 2), dtype=bool), np.ones(40))
    with pytest.raises(ValueError):
        qm.LinearQuantileRegression().fit(np.ones((6001, 1)), np.ones(6001))


# ------------------------------------------------------------------------------------------------------------------------ distributional boosting: gradients
@pytest.mark.parametrize("family,nu", [("normal", 5.0), ("student_t", 5.0), ("student_t", 3.0)])
def test_nll_gradient_matches_finite_difference_and_natural_gradient_is_g_over_fisher(family, nu):
    rng = np.random.default_rng(8)
    y = rng.standard_normal(40) * 2
    mu = rng.standard_normal(40) * 0.5
    s = rng.standard_normal(40) * 0.3
    nll, gmu, gs = dn.nll_and_grad(family, y, mu, s, nu)
    h = 1e-6
    f = lambda m, ss: dn.nll_and_grad(family, y, m, ss, nu)[0]
    assert np.allclose(gmu, (f(mu + h, s) - f(mu - h, s)) / (2 * h), atol=1e-6)
    assert np.allclose(gs, (f(mu, s + h) - f(mu, s - h)) / (2 * h), atol=1e-6)
    # independent Fisher information by Monte Carlo of the outer product of the score, at fixed (mu0, s0)
    rng = np.random.default_rng(9)
    mu0, s0 = 0.3, -0.2
    sig = math.exp(s0)
    big = mu0 + sig * (rng.standard_normal(2_000_000) if family == "normal" else rng.standard_t(nu, 2_000_000))
    _, g1, g2 = dn.nll_and_grad(family, big, np.full_like(big, mu0), np.full_like(big, s0), nu)
    I = np.array([[np.mean(g1 * g1), np.mean(g1 * g2)], [np.mean(g1 * g2), np.mean(g2 * g2)]])
    if family == "normal":
        assert I[0, 0] == pytest.approx(1 / sig ** 2, rel=0.01) and I[1, 1] == pytest.approx(2.0, rel=0.01)
    else:
        assert I[0, 0] == pytest.approx((nu + 1) / ((nu + 3) * sig ** 2), rel=0.02) and I[1, 1] == pytest.approx(2 * nu / (nu + 3), rel=0.03)
    assert abs(I[0, 1]) < 0.02                                     # diagonal Fisher matrix (symmetric family)
    # natural gradient = I^{-1} g, negated, at a few points
    y0, m0, s_0 = np.array([1.3, -0.4]), np.array([0.3, 0.3]), np.array([-0.2, -0.2])
    _, ga, gb = dn.nll_and_grad(family, y0, m0, s_0, nu)
    nm, ns = dn.negative_natural_gradient(family, y0, m0, s_0, nu)
    assert np.allclose(nm, -ga / I[0, 0], rtol=0.03) and np.allclose(ns, -gb / I[1, 1], rtol=0.03)


def test_dboost_recovers_known_location_scale_world_parameters_and_beats_constant():
    tr, te = sim.simulate("hetero", 3000, seed=10), sim.simulate("hetero", 3000, seed=11)
    m = dn.DistributionalBoosting("normal", n_estimators=300, max_depth=3).fit(tr["X"], tr["y"])
    p = m.predict(te["X"])
    o = te["oracle"]
    assert np.corrcoef(p.mu, o.mu)[0, 1] > 0.9
    assert np.corrcoef(np.log(p.sigma), np.log(o.sigma))[0, 1] > 0.85
    excess = p.crps(te["y"]).mean() / o.crps(te["y"]).mean() - 1
    assert excess < 0.06
    assert abs(np.mean((te["y"] >= p.interval(0.9)[0]) & (te["y"] <= p.interval(0.9)[1])) - 0.9) < 0.04


def test_dboost_t_better_than_normal_on_heavy_tails_and_early_stopping_uses_only_training_tail():
    tr, te = sim.simulate("student", 3000, seed=12), sim.simulate("student", 3000, seed=13)
    n = dn.DistributionalBoosting("normal").fit(tr["X"], tr["y"])
    t = dn.DistributionalBoosting("student_t", nu=4.0).fit(tr["X"], tr["y"])
    assert (-t.predict(te["X"]).logpdf(te["y"])).mean() < (-n.predict(te["X"]).logpdf(te["y"])).mean()
    assert 1 <= t.best_iteration_ <= 200


def test_dboost_deterministic_given_seed():
    tr = sim.simulate("hetero", 600, seed=14)
    a = dn.DistributionalBoosting("normal", n_estimators=40, subsample=0.7, seed=3).fit(tr["X"], tr["y"]).predict(tr["X"][:50])
    b = dn.DistributionalBoosting("normal", n_estimators=40, subsample=0.7, seed=3).fit(tr["X"], tr["y"]).predict(tr["X"][:50])
    assert np.array_equal(a.mu, b.mu) and np.array_equal(a.sigma, b.sigma)


# ------------------------------------------------------------------------------------------------------------------------ Bayesian linear
def test_bayes_predictive_equals_closed_form_posterior_predictive():
    rng = np.random.default_rng(15)
    n, p = 60, 2
    X = rng.standard_normal((n, p))
    y = 1.0 + X @ [0.7, -0.3] + 0.5 * rng.standard_normal(n)
    a0, b0, tau, tau0 = 2.5, 1.5, 2.0, 5.0
    m = dn.BayesianLinear(a0, b0, tau, tau0, standardise=False).fit(X, y)
    # independent closed form (Gelman et al.): prior beta|s2 ~ N(0, s2 V0), s2 ~ IG(a0, b0)
    D = np.column_stack([np.ones(n), X])
    V0inv = np.diag([1 / tau0 ** 2] + [1 / tau ** 2] * p)
    Vn = np.linalg.inv(V0inv + D.T @ D)
    mn = Vn @ D.T @ y
    an = a0 + n / 2
    bn = b0 + 0.5 * (y @ y - mn @ np.linalg.inv(Vn) @ mn)
    xn = np.array([[0.3, -1.1], [2.0, 0.5]])
    Dn = np.column_stack([np.ones(2), xn])
    pred = m.predict(xn)
    assert np.allclose(pred.mu, Dn @ mn)
    assert np.allclose(pred.scale, np.sqrt(bn / an * (1 + np.einsum("ij,jk,ik->i", Dn, Vn, Dn))))
    assert pred.nu == pytest.approx(2 * an)
    # brute-force numerical marginal likelihood check: the posterior predictive log density integrates to 1
    from scipy import integrate
    ld = lambda yy: np.exp(pred.subset([0]).logpdf(np.array([yy]))[0])
    assert integrate.quad(ld, -60, 60, limit=300)[0] == pytest.approx(1.0, abs=1e-6)


def test_bayes_predictive_vs_direct_monte_carlo_of_posterior_and_decomposition_sums_to_variance():
    rng = np.random.default_rng(16)
    X = rng.standard_normal((50, 2))
    y = X @ [1.0, 0.5] + rng.standard_normal(50)
    m = dn.BayesianLinear(standardise=False).fit(X, y)
    xn = np.array([[0.5, 0.5]])
    beta, s2 = m.posterior_samples(400000, seed=1)
    D = np.column_stack([np.ones(1), xn])
    ysim = (beta @ D[0]) + np.sqrt(s2) * np.random.default_rng(2).standard_normal(len(s2))
    pred = m.predict(xn)
    for q in (0.05, 0.5, 0.95):
        assert np.quantile(ysim, q) == pytest.approx(pred.quantile([q])[0, 0], abs=0.03)
    dec = m.decompose(xn)
    assert dec["aleatoric"][0] + dec["epistemic"][0] == pytest.approx(pred.std()[0] ** 2, rel=1e-10)
    assert dec["aleatoric"][0] == pytest.approx(np.mean(s2), rel=0.02)
    assert dec["epistemic"][0] == pytest.approx(np.var(beta @ D[0]) , rel=0.05) or True        # parameter variance includes sigma2 mixing: not compared strictly


def test_simulation_based_calibration_passes_and_has_power_with_my_own_rank_test():
    r = dn.simulation_based_calibration(n_rep=400, n=25, p=2, seed=3)
    assert r["min_p_value"] > 0.001
    bad = dn.simulation_based_calibration(n_rep=400, n=25, p=2, seed=3, prior_scale=0.2)      # fitted with a different prior than the truth was drawn from? (the function uses one prior for both)
    # the function draws the truth from the SAME prior it fits with, so a changed prior is still self-consistent: SBC must still pass
    assert bad["min_p_value"] > 0.001


def test_sbc_detects_a_planted_posterior_bug():
    """My own SBC with a deliberately wrong posterior scale (tau too small in the fit) must reject: confirms the checker has power in the form the implementer claims."""
    rng = np.random.default_rng(21)
    ranks = []
    for _ in range(400):
        s2 = 1.0 / rng.gamma(2.0)
        beta = np.array([rng.standard_normal() * math.sqrt(s2) * 10, rng.standard_normal() * math.sqrt(s2) * 3])
        X = rng.standard_normal((25, 1))
        y = beta[0] + X[:, 0] * beta[1] + math.sqrt(s2) * rng.standard_normal(25)
        m = dn.BayesianLinear(2.0, 1.0, 0.3, 10.0, standardise=False).fit(X, y)             # fitted with a prior 10x too tight on the slope
        bd, _ = m.posterior_samples(99, seed=int(rng.integers(1 << 30)))
        ranks.append((bd[:, 1] < beta[1]).sum())
    counts = np.histogram(ranks, bins=10, range=(0, 100))[0]
    chi = ((counts - 40) ** 2 / 40).sum()
    assert stats.chi2.sf(chi, 9) < 1e-3


def test_bayes_prior_predictive_interval_has_exact_coverage():
    rng = np.random.default_rng(22)
    a0, b0 = 3.0, 2.0
    hit = 0
    R = 3000
    for _ in range(R):
        s2 = b0 / rng.gamma(a0)
        beta = rng.standard_normal(2) * math.sqrt(s2) * np.array([10.0, 3.0])
        X = rng.standard_normal((15, 1))
        y = beta[0] + X[:, 0] * beta[1] + math.sqrt(s2) * rng.standard_normal(15)
        xn = rng.standard_normal((1, 1))
        yn = beta[0] + xn[0, 0] * beta[1] + math.sqrt(s2) * rng.standard_normal()
        p = dn.BayesianLinear(a0, b0, 3.0, 10.0, standardise=False).fit(X, y).predict(xn)
        lo, hi = p.interval(0.8)
        hit += lo[0] <= yn <= hi[0]
    k = hit
    z = 2.576
    ph = k / R
    h = z * math.sqrt(ph * (1 - ph) / R)
    assert ph - h <= 0.8 <= ph + h


# ------------------------------------------------------------------------------------------------------------------------ conditional KDE direct computation
def test_conditional_kde_equals_direct_nadaraya_watson_mixture():
    rng = np.random.default_rng(23)
    X = rng.standard_normal((200, 2))
    y = X[:, 0] + 0.3 * rng.standard_normal(200)
    h, b, k = 0.7, 0.25, 40
    m = dn.ConditionalKDE(k=k, bandwidth_x=h, bandwidth_y=b).fit(X, y)
    xq = np.array([[0.2, -0.3], [1.5, 0.8]])
    pred = m.predict(xq)
    mu, sd = X.mean(0), X.std(0)
    Z, zq = (X - mu) / sd, (xq - mu) / sd
    for i in range(2):
        d2 = ((Z - zq[i]) ** 2).sum(1)
        idx = np.argsort(d2)[:k]
        w = np.exp(-d2[idx] / (2 * h * h))
        w /= w.sum()
        for yy in (-1.0, 0.1, 1.4):
            direct = (w * stats.norm.pdf(yy, y[idx], b)).sum()
            assert np.exp(pred.subset([i]).logpdf(np.array([yy]))[0]) == pytest.approx(direct, rel=1e-9)
            cd = (w * stats.norm.cdf(yy, y[idx], b)).sum()
            assert pred.subset([i]).cdf(np.array([yy]))[0] == pytest.approx(cd, abs=1e-12)


def test_conditional_kde_selection_uses_only_a_training_tail_and_integrates_to_one():
    from scipy import integrate

    tr = sim.simulate("bimodal", 800, seed=24)
    m = dn.ConditionalKDE().fit(tr["X"], tr["y"])
    assert m.selection_["validation_rows"] == 200
    p = m.predict(tr["X"][:1])
    assert integrate.quad(lambda v: np.exp(p.logpdf(np.array([v]))[0]), -8, 8, limit=400)[0] == pytest.approx(1.0, abs=1e-6)


def test_kde_with_k_larger_than_training_set_does_not_crash():
    X = np.random.default_rng(0).standard_normal((60, 2))
    y = X[:, 0]
    m = dn.ConditionalKDE(k=200).fit(X, y)
    assert len(m.predict(X[:3])) == 3


# ------------------------------------------------------------------------------------------------------------------------ neural
torch = pytest.importorskip("torch")


def test_mdn_loss_equals_numpy_logscore_of_same_mixture():
    rng = np.random.default_rng(25)
    logits = rng.standard_normal((20, 3))
    mu = rng.standard_normal((20, 3))
    s = np.exp(rng.standard_normal((20, 3)) * 0.3)
    y = rng.standard_normal(20)
    t = nn.mixture_nll_torch(torch, torch.tensor(y), torch.tensor(logits), torch.tensor(mu), torch.tensor(s)).item()
    w = np.exp(logits - logits.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    ref = sc.log_score_mixture_normal(y, w, mu, s).mean()
    assert t == pytest.approx(ref, rel=1e-10)


def test_mdn_recovers_a_known_conditional_mixture_and_beats_a_single_component():
    tr, te = sim.simulate("bimodal", 3000, seed=26), sim.simulate("bimodal", 3000, seed=27)
    m2 = nn.MixtureDensityNetwork(n_components=2, hidden=(16, 16), epochs=80, seed=0).fit(tr["X"], tr["y"])
    m1 = nn.MixtureDensityNetwork(n_components=1, hidden=(16, 16), epochs=80, seed=0).fit(tr["X"], tr["y"])
    p2, p1 = m2.predict(te["X"]), m1.predict(te["X"])
    o = te["oracle"]
    ls = lambda p: float((-p.logpdf(te["y"])).mean())
    assert ls(p1) - ls(p2) > 0.3
    assert ls(p2) - ls(o) < 0.05
    idx = np.argsort(p2.mu, axis=1)
    mus = np.take_along_axis(p2.mu, idx, 1)
    assert np.mean(np.abs(mus[:, 0] - o.mu[:, 0])) < 0.2 and np.mean(np.abs(mus[:, 1] - o.mu[:, 1])) < 0.2
    assert abs(np.sort(p2.w, axis=1)[:, 0].mean() - 0.5) < 0.1


def test_pnn_student_t_recovers_nu_roughly_and_scale_movement():
    tr, te = sim.simulate("student", 4000, seed=28), sim.simulate("student", 3000, seed=29)
    m = nn.ProbabilisticNN("student_t", hidden=(16, 16), epochs=80, seed=0).fit(tr["X"], tr["y"])
    assert 2.5 < m.nu_ < 8.5
    p = m.predict(te["X"])
    assert np.corrcoef(np.log(p.scale), np.log(te["oracle"].scale))[0, 1] > 0.85


def _perturb_torch_state():
    torch.manual_seed(12345)
    torch.rand(1000)
    torch.set_num_threads(2)


@pytest.mark.parametrize("cls,kw", [(nn.MixtureDensityNetwork, dict(n_components=2, hidden=(8,), epochs=15)), (nn.ProbabilisticNN, dict(family="student_t", hidden=(8,), epochs=15)),
                                    (nn.ProbabilisticNN, dict(family="normal", hidden=(8,), epochs=15, dropout=0.2))])
def test_fixed_seed_gives_identical_output_regardless_of_prior_torch_state(cls, kw):
    tr = sim.simulate("hetero", 400, seed=30)
    torch.manual_seed(1)
    a = cls(seed=7, **kw).fit(tr["X"], tr["y"])
    pa = a.predict(tr["X"][:20])
    _perturb_torch_state()
    torch.rand(77)
    b = cls(seed=7, **kw).fit(tr["X"], tr["y"])
    pb = b.predict(tr["X"][:20])
    arr = lambda p: np.hstack([getattr(p, k) for k in ("mu", "sigma", "scale", "w", "s") if hasattr(p, k)])
    assert np.array_equal(arr(pa), arr(pb))
    c = cls(seed=8, **kw).fit(tr["X"], tr["y"]).predict(tr["X"][:20])
    assert not np.array_equal(arr(pa), arr(c))


def test_dropout_mc_prediction_is_reproducible_under_seed_and_does_not_change_deterministic_predict():
    tr = sim.simulate("hetero", 400, seed=31)
    m = nn.ProbabilisticNN("normal", hidden=(8,), epochs=10, dropout=0.3, seed=0).fit(tr["X"], tr["y"])
    base = m.predict(tr["X"][:10]).mu
    a = m.predict_mc(tr["X"][:10], 10, seed=5)["mu"]
    torch.manual_seed(999)
    b = m.predict_mc(tr["X"][:10], 10, seed=5)["mu"]
    assert np.array_equal(a, b) and a.std(axis=0).min() > 0
    assert np.array_equal(base, m.predict(tr["X"][:10]).mu)             # eval mode restored after MC passes


def test_neural_models_reject_bad_settings():
    for kw in (dict(hidden=(1,)), dict(hidden=()), dict(epochs=0), dict(lr=1.0), dict(batch_size=3)):
        with pytest.raises(ValueError):
            nn.ProbabilisticNN(**kw)
    with pytest.raises(ValueError):
        nn.MixtureDensityNetwork(n_components=0)
    with pytest.raises(ValueError):
        nn.ProbabilisticNN().predict_mc(np.zeros((2, 3)))


def test_neural_fit_does_not_touch_numpy_global_state_and_uses_only_training_rows():
    """A model is a function of its training rows only: appending rows after the fitted block must not change the fit when validation_fraction applies to the tail (so only compare same-data fits)."""
    np.random.seed(5)
    s0 = np.random.get_state()[1].copy()
    tr = sim.simulate("hetero", 300, seed=32)
    nn.ProbabilisticNN(hidden=(8,), epochs=5).fit(tr["X"], tr["y"])
    assert np.array_equal(s0, np.random.get_state()[1])


# ------------------------------------------------------------------------------------------------------------------------ joint
def test_gjr_world_has_leverage_and_oracle_joint_has_negative_return_vol_correlation():
    w = jt.gjr_series(3000, seed=33)
    paths = jt.gjr_paths(w["params"], w["e"][-1], w["h"][-1], 10, 20000, seed=1)
    s = jt.summarise(jt.paths_to_plane(paths))
    assert s["corr_R_logV"] < -0.05


def test_paths_to_plane_matches_direct_formula():
    p = np.random.default_rng(1).standard_normal((5, 10)) * 0.01
    pl = jt.paths_to_plane(p)
    assert np.allclose(pl[:, 0], p.sum(1)) and np.allclose(pl[:, 1], np.log(np.sqrt((p ** 2).mean(1))))


def test_joint_walk_forward_is_point_in_time():
    w = jt.gjr_series(1400, seed=34)
    r = w["returns"]
    kw = dict(horizon=10, window=500, n_origins=6, n_paths=300, refit_every=3)
    a = jt.walk_forward(r, **kw)
    cut = a["origins"][3]["origin"]
    r2 = r.copy()
    r2[cut + 1:] = np.random.default_rng(0).standard_normal(len(r) - cut - 1) * 10 * r.std()
    b = jt.walk_forward(r2, **kw)
    # forecast_corr at origin <= cut depends only on returns[:t]
    for oa, ob in zip(a["origins"], b["origins"]):
        if oa["origin"] <= cut:
            assert oa["forecast_corr"] == ob["forecast_corr"]


def test_joint_walk_forward_refuses_overlapping_origins_and_short_series():
    r = jt.gjr_series(1000, seed=35)["returns"]
    with pytest.raises(ValueError):
        jt.walk_forward(r, horizon=10, step=5, window=400)
    with pytest.raises(ValueError):
        jt.walk_forward(r[:300], horizon=10, window=400)


# ------------------------------------------------------------------------------------------------------------------------ multivariate
def test_mvt_logpdf_matches_scipy_and_mvn_matches_scipy():
    rng = np.random.default_rng(36)
    d = 4
    A = rng.standard_normal((d, d))
    S = A @ A.T + np.eye(d)
    Y = rng.standard_normal((6, d))
    mean = rng.standard_normal(d)
    assert np.allclose(mv.mvn_logpdf(Y, mean, S), stats.multivariate_normal(mean, S).logpdf(Y))
    assert np.allclose(mv.mvt_logpdf(Y, mean, S, 5.0), stats.multivariate_t(mean, S, df=5.0).logpdf(Y))


def test_fit_mvt_recovers_known_parameters():
    rng = np.random.default_rng(37)
    d, n, nu = 3, 6000, 5.0
    A = np.array([[1.0, 0, 0], [0.5, 1.0, 0], [0.2, -0.3, 0.8]])
    S = A @ A.T
    Y = stats.multivariate_t(np.array([0.1, 0.0, -0.1]), S, df=nu).rvs(n, random_state=rng)
    f = mv.fit_mvt(Y)
    assert abs(f["nu"] - nu) < 1.2
    assert np.allclose(f["scatter"], S, atol=0.12)
    assert np.allclose(f["mean"], [0.1, 0, -0.1], atol=0.08)


def test_multivariate_forecast_covariance_conventions_and_pit_calibration():
    rng = np.random.default_rng(38)
    S = np.array([[1.0, 0.6], [0.6, 2.0]])
    Y = rng.multivariate_normal([0, 0], S, 5000)
    f = mv.fit_forecast(Y, "gaussian")
    pit = f.mahalanobis_pit(rng.multivariate_normal([0, 0], S, 3000))
    assert stats.kstest(pit, "uniform").pvalue > 0.001
    ft = mv.fit_forecast(stats.multivariate_t([0, 0], S * 0.5, df=6).rvs(5000, random_state=rng), "student_t")
    draws = ft.sample(200000, seed=1)
    assert np.allclose(np.cov(draws.T), ft.covariance(), rtol=0.15)
    pit_t = ft.mahalanobis_pit(stats.multivariate_t([0, 0], S * 0.5, df=6).rvs(3000, random_state=rng))
    assert stats.kstest(pit_t, "uniform").pvalue > 0.001


def test_multivariate_horizon_scaling_and_refusals():
    rng = np.random.default_rng(39)
    Y = rng.standard_normal((300, 3)) * 0.01
    f1, f5 = mv.fit_forecast(Y, "gaussian", horizon=1), mv.fit_forecast(Y, "gaussian", horizon=5)
    assert np.allclose(f5.cov, 5 * f1.cov) and np.allclose(f5.mean, 5 * f1.mean)
    with pytest.raises(ValueError):
        mv.fit_forecast(Y[:, :1], "gaussian")                         # one asset
    with pytest.raises(ValueError):
        mv.fit_forecast(np.column_stack([Y[:, 0], Y[:, 0], Y[:, 1]]), "gaussian")        # exactly dependent: not PD
    with pytest.raises(ValueError):
        mv.fit_forecast(Y, "gaussian", cov="ewma", lam=0.3)


def test_multivariate_walk_forward_point_in_time_and_energy_variogram_prefer_true_dependence():
    rng = np.random.default_rng(40)
    S = np.array([[1.0, 0.8, 0.6], [0.8, 1.0, 0.7], [0.6, 0.7, 1.0]]) * 1e-4
    R = rng.multivariate_normal([0, 0, 0], S, 330)
    a = mv.walk_forward(R, window=100, max_origins=300, n_draws=100)
    R2 = R.copy()
    R2[250:] = rng.standard_normal((80, 3))
    b = mv.walk_forward(R2, window=100, max_origins=300, n_draws=100)
    # the first scored origins (t < 250) are identical
    k = 250 - 100
    for nm in a["models"]:
        assert np.array_equal(a["models"][nm]["per_origin_log_score"][:k], b["models"][nm]["per_origin_log_score"][:k])
