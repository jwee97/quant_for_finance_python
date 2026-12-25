"""Independent verification (Wave 4e) of P29.2.04: GARCH family. Fresh variance recursions, fresh Gaussian / standardised-Student-t densities, finite-difference Newton-decrement optimality check,
independent vectorised Monte Carlo for unconditional and multi-step variance. ``arch`` only as a cross-check of conventions. Synthetic data only."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from src.econometrics.garch import fit_garch, qlike, walk_forward_volatility
from src.stats.timeseries import arch_lm, ljung_box

E_ABS = math.sqrt(2.0 / math.pi)


# -------------------------------------------------------------------------------------------------------------- fresh oracles
def ewma_backcast(e2, tau=75, decay=0.94):
    m = min(tau, len(e2))
    w = decay ** np.arange(m)
    return float((w / w.sum()) @ e2[:m])


def sigma2_path(model, e, omega, alpha, gamma, beta):
    n = len(e)
    bc = ewma_backcast(e * e)
    s2 = np.empty(n)
    if model == "egarch":
        ls = math.log(bc)
        z_prev = None
        for t in range(n):
            if z_prev is None:
                ls = omega + beta * ls
            else:
                ls = omega + alpha * (abs(z_prev) - E_ABS) + gamma * z_prev + beta * ls
            s2[t] = math.exp(ls)
            z_prev = e[t] / math.sqrt(s2[t])
        return s2
    prev_s2, prev_e2, prev_neg = bc, bc, 0.5
    for t in range(n):
        s2[t] = omega + alpha * prev_e2 + (gamma * prev_neg * prev_e2 if model == "gjr" else 0.0) + beta * prev_s2
        prev_s2, prev_e2, prev_neg = s2[t], e[t] ** 2, float(e[t] < 0)
    return s2


def loglik(x, par, model, dist):
    """exact (conditional on the back-cast) log-likelihood in the units of ``x``."""
    e = x - par["mu"]
    s2 = sigma2_path(model, e, par["omega"], par["alpha"], par.get("gamma", 0.0), par["beta"])
    if dist == "normal":
        return float(np.sum(-0.5 * (math.log(2 * math.pi) + np.log(s2) + e * e / s2)))
    nu = par["nu"]
    c = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
    return float(np.sum(c - 0.5 * np.log(s2) - 0.5 * (nu + 1) * np.log1p(e * e / (s2 * (nu - 2)))))


def to_scaled(par, model, scale):
    q = dict(par)
    q["mu"] = par["mu"] / scale
    q["omega"] = par["omega"] / scale ** 2 if model != "egarch" else par["omega"] - 2 * math.log(scale) * (1 - par["beta"])
    return q


def sim_garch(n, rng, model="garch", om=2e-6, al=0.08, ga=0.0, be=0.88, nu=None, burn=300):
    z = rng.standard_normal(n + burn) if nu is None else rng.standard_t(nu, n + burn) * math.sqrt((nu - 2) / nu)
    x = np.zeros(n + burn)
    if model == "egarch":
        ls = om / (1 - be)
        zp = 0.0
        for t in range(n + burn):
            ls = om + al * (abs(zp) - E_ABS) + ga * zp + be * ls
            x[t] = math.exp(0.5 * ls) * z[t]
            zp = z[t]
    else:
        s2 = om / (1 - al - 0.5 * ga - be)
        xp = 0.0
        for t in range(n + burn):
            s2 = om + (al + ga * (xp < 0)) * xp * xp + be * s2
            x[t] = math.sqrt(s2) * z[t]
            xp = x[t]
    return pd.Series(x[burn:], index=pd.bdate_range("2012-01-02", periods=n))


def fd_grad_hess(f, x, rel=1e-4):
    k = len(x)
    h = rel * np.maximum(np.abs(x), 1e-2)
    g, H = np.zeros(k), np.zeros((k, k))
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = h[i]
        g[i] = (f(x + ei) - f(x - ei)) / (2 * h[i])
        for j in range(i, k):
            ej = np.zeros(k)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return g, H


CASES = [("garch", "normal", dict()), ("garch", "t", dict(nu=7.0)), ("gjr", "normal", dict(ga=0.06, al=0.03)), ("egarch", "normal", dict(om=-0.12, al=0.14, ga=-0.06, be=0.97)),
         ("gjr", "t", dict(ga=0.06, al=0.03, nu=8.0)), ("egarch", "t", dict(om=-0.12, al=0.14, ga=-0.06, be=0.97, nu=8.0))]


@pytest.mark.parametrize("model,dist,kw", CASES)
def test_reported_likelihood_equals_independent_recursion_and_is_a_local_maximum(model, dist, kw):
    rng = np.random.default_rng(1000 + len(model) * 3 + len(dist))
    scale0 = 0.01 if model != "egarch" else 1.0
    kw = dict(kw)
    if model != "egarch":
        kw.setdefault("om", 2e-6)
    r = sim_garch(2500, rng, model, **kw) if model != "egarch" else sim_garch(2500, rng, model, **kw) * 0.01
    m = fit_garch(r, model, dist, "constant")
    x = r.to_numpy()
    assert loglik(x, m.params, model, dist) == pytest.approx(m.loglik, abs=1e-6)                   # the reported log-likelihood is the exact one at the reported parameters (original units)
    # Newton decrement of the independent surface in the optimiser's (scaled) coordinates
    xs = x / m.scale
    ps = to_scaled(m.params, model, m.scale)
    names = [k for k in ("mu", "omega", "alpha", "gamma", "beta", "nu") if k in ps]
    th = np.array([ps[k] for k in names])
    f = lambda v: loglik(xs, dict(zip(names, v)), model, dist)
    g, H = fd_grad_hess(f, th)
    interior = np.array([not (k == "alpha" and ps[k] < 1e-4) and not (k == "beta" and ps[k] > 0.9998) and not (k == "nu" and ps[k] > 199) and not (k == "gamma" and abs(ps[k]) < 1e-6 and model == "gjr" and ps[k] <= -0.5 + 1e-6)
                         for k in names])
    idx = np.flatnonzero(interior)
    if dist == "t" and ps["nu"] > 60:                                                                       # flat in nu: curvature negligible; test the other coordinates
        idx = np.array([i for i in idx if names[i] != "nu"])
    gi, Hi = g[idx], H[np.ix_(idx, idx)]
    assert np.all(np.linalg.eigvalsh(-Hi) > 0)
    assert 0.5 * gi @ np.linalg.solve(-Hi, gi) < 5e-3


@pytest.mark.parametrize("model,dist", [("garch", "normal"), ("garch", "t"), ("gjr", "normal"), ("egarch", "normal")])
def test_arch_cross_check_and_documented_convention_differences(model, dist):
    arch = pytest.importorskip("arch")
    rng = np.random.default_rng(2000)
    r = sim_garch(2000, rng, model if model != "egarch" else "garch", om=3e-6, ga=0.05 if model == "gjr" else 0.0, al=0.04 if model == "gjr" else 0.08, nu=8.0 if dist == "t" else None)
    m = fit_garch(r, model, dist)
    am = arch.arch_model(r * 100, mean="Constant", vol="EGARCH" if model == "egarch" else "GARCH", p=1, o=1 if model == "gjr" else 0, q=1, dist="normal" if dist == "normal" else "t").fit(disp="off")
    jac = len(r) * math.log(100.0)
    if model == "egarch":                                                                                     # pre-sample / starting-value conventions of EGARCH differ slightly from arch's; production is not worse
        assert am.loglikelihood + jac - 0.05 <= m.loglik <= am.loglikelihood + jac + 0.5
    else:
        assert m.loglik == pytest.approx(am.loglikelihood + jac, abs=0.05)                                # same likelihood (arch's back-cast convention), percent-scaling Jacobian removed
    assert m.params["alpha"] == pytest.approx(am.params["alpha[1]"], abs=5e-3) and m.params["beta"] == pytest.approx(am.params["beta[1]"], abs=5e-3)
    if model == "garch":
        assert m.params["omega"] == pytest.approx(am.params["omega"] / 1e4, rel=0.05)                      # convention: input units (arch fits percent, omega scales by 1e4)


# ------------------------------------------------------------------------------------------------- stationarity and moments
def test_persistence_constraint_holds_on_integrated_and_explosive_data():
    rng = np.random.default_rng(3)
    r = sim_garch(2500, rng, "garch", om=1e-7, al=0.09, be=0.909)                                          # IGARCH-like: alpha + beta = 0.999
    m = fit_garch(r, "garch", "normal")
    assert m.persistence <= 0.9999 + 1e-9 and np.isfinite(m.loglik)
    x = np.cumsum(rng.standard_normal(600)) * 0.01                                                          # a random walk (explosive volatility is not identified): must not crash or return NaN
    m2 = fit_garch(pd.Series(np.diff(x) * 3), "gjr", "t")
    assert np.isfinite(m2.loglik) and m2.persistence < 1.0
    assert m.half_life > 100


def _paths_variance(model, par, h, n_paths, rng, start_mult=4.0):
    """independent vectorised simulation of E[sigma2_{t}] after ``h`` steps from a far-from-stationary start."""
    om, al, ga, be = par["omega"], par["alpha"], par.get("gamma", 0.0), par["beta"]
    nu = par.get("nu")
    s2 = np.full(n_paths, start_mult * om / (1 - al - 0.5 * ga - be)) if model != "tgarch" else None
    for _ in range(h):
        z = rng.standard_normal(n_paths) if nu is None else rng.standard_t(nu, n_paths) * math.sqrt((nu - 2) / nu)
        e2 = s2 * z * z
        neg = (z < 0).astype(float)
        s2 = om + (al + ga * neg) * e2 + be * s2
    return s2


@pytest.mark.parametrize("model,kw", [("garch", {}), ("gjr", dict(ga=0.07, al=0.03))])
def test_unconditional_variance_and_multistep_recursion_by_independent_monte_carlo(model, kw):
    rng = np.random.default_rng(4)
    r = sim_garch(3000, rng, model, **kw)
    m = fit_garch(r, model, "t" if model == "gjr" else "normal")
    p = m.params
    pers = p["alpha"] + 0.5 * p.get("gamma", 0.0) + p["beta"]
    assert m.persistence == pytest.approx(pers, abs=1e-12)
    assert m.unconditional_variance == pytest.approx(p["omega"] / (1 - pers), rel=1e-12)
    assert m.half_life == pytest.approx(math.log(0.5) / math.log(pers), rel=1e-12)
    # unconditional mean of sigma2 by simulation from an inflated start, many steps
    sim = _paths_variance(model, p, 800, 40000, rng)
    mc, se = sim.mean(), sim.std() / math.sqrt(len(sim))
    assert abs(mc - m.unconditional_variance) < 4 * se + 0.01 * m.unconditional_variance
    # multi-step forecast: my own recursion from the last conditional variance
    e = r.to_numpy() - p["mu"]
    s2 = sigma2_path(model, e, p["omega"], p["alpha"], p.get("gamma", 0.0), p["beta"])
    nxt = p["omega"] + (p["alpha"] + p.get("gamma", 0.0) * (e[-1] < 0)) * e[-1] ** 2 + p["beta"] * s2[-1]
    want = [nxt]
    for _ in range(9):
        want.append(p["omega"] + pers * want[-1])                                                           # E[sigma2_{T+h+1}] = omega + persistence E[sigma2_{T+h}]
    assert np.allclose(m.forecast_variance(10), want, rtol=1e-9)
    # and the model's own simulator reproduces those moments (independent MC SE)
    sims = m.simulate(5, 60000, seed=9)
    for h in (0, 4):
        sq = (sims[:, h] - p["mu"]) ** 2
        assert abs(sq.mean() - want[h]) < 4 * sq.std() / math.sqrt(len(sq)), h


def test_egarch_forecast_variance_agrees_with_independent_monte_carlo():
    rng = np.random.default_rng(5)
    r = sim_garch(2500, rng, "egarch", om=-0.12, al=0.14, ga=-0.06, be=0.97) * 0.01
    m = fit_garch(r, "egarch", "normal")
    p = m.params
    sc = m.scale
    e = (r.to_numpy() - p["mu"]) / sc
    ps = to_scaled(p, "egarch", sc)
    s2 = sigma2_path("egarch", e, ps["omega"], ps["alpha"], ps["gamma"], ps["beta"])
    n_paths = 200000
    z = np.full(n_paths, e[-1] / math.sqrt(s2[-1]))
    ls = np.full(n_paths, math.log(s2[-1]))
    out = []
    for h in range(4):
        ls = ps["omega"] + ps["alpha"] * (np.abs(z) - E_ABS) + ps["gamma"] * z + ps["beta"] * ls
        v = np.exp(ls) * sc ** 2
        out.append((v.mean(), v.std() / math.sqrt(n_paths)))
        z = rng.standard_normal(n_paths)
    got = m.forecast_variance(4, n_sim=50000, seed=1)
    for h in range(4):
        assert abs(got[h] - out[h][0]) < 5 * (out[h][1] + out[h][0] * 0.01)


def test_tgarch_unconditional_variance_formula_by_independent_monte_carlo():
    rng = np.random.default_rng(6)
    # fit a TGARCH to data from a GARCH process and verify the production moment formula by simulating the fitted recursion sigma_t = omega + (alpha + gamma 1[z<0]) |z_{t-1}| sigma_{t-1} + beta sigma_{t-1}
    r = sim_garch(2500, rng, "garch")
    m = fit_garch(r, "tgarch", "normal")
    p = m.params
    s = np.full(60000, p["omega"] / (1 - m.persistence))
    for _ in range(500):
        z = rng.standard_normal(len(s))
        s = p["omega"] + ((p["alpha"] + p["gamma"] * (z < 0)) * np.abs(z) + p["beta"]) * s
    mc, se = (s ** 2).mean(), (s ** 2).std() / math.sqrt(len(s))
    assert abs(mc - m.unconditional_variance) < 5 * se + 0.02 * m.unconditional_variance


# ----------------------------------------------------------------------------------------------------- diagnostics of the fit
def test_standardised_residuals_are_whitened_and_diagnostics_have_sensible_size():
    rng = np.random.default_rng(7)
    rej_raw = rej_z2 = rej_lm = 0
    R = 40
    for i in range(R):
        r = sim_garch(1500, rng, "garch")
        m = fit_garch(r, "garch", "normal")
        z = m.std_resid.to_numpy()
        assert abs(z.mean()) < 0.1 and abs(z.var() - 1) < 0.15
        assert np.allclose(z, (r.to_numpy() - m.params["mu"]) / m.volatility.to_numpy(), atol=1e-8)
        rej_raw += arch_lm(r.to_numpy() - r.mean(), 5)["pvalue"] < 0.05
        rej_lm += arch_lm(z, 5)["pvalue"] < 0.05
        rej_z2 += ljung_box(z ** 2, 10, model_df=2)["pvalue"] < 0.05
    assert rej_raw / R > 0.9                                                                                  # ARCH is detectable in the raw returns
    assert rej_lm / R < 0.15 and rej_z2 / R < 0.15                                                           # and gone from the standardised residuals


def test_volatility_is_causal_in_the_conditional_sense():
    rng = np.random.default_rng(8)
    r = sim_garch(800, rng, "garch")
    m = fit_garch(r, "garch", "normal")
    r2 = r.copy()
    r2.iloc[400:] = 0.5
    # variance at t depends on returns before t only: the recursion at index <= 400 is the same under the different future (parameters held fixed)
    p = m.params
    a = sigma2_path("garch", r.to_numpy() - p["mu"], p["omega"], p["alpha"], 0.0, p["beta"])
    b = sigma2_path("garch", r2.to_numpy() - p["mu"], p["omega"], p["alpha"], 0.0, p["beta"])
    assert np.allclose(a[:401], b[:401]) and not np.allclose(a[401:], b[401:])
    assert np.allclose(m.volatility.to_numpy() ** 2, a, rtol=1e-9)


def test_qlike_formula_and_robust_loss_ranking_with_paired_exact_differences():
    rng = np.random.default_rng(9)
    rv, f = np.array([1.0, 2.0, 0.5]), np.array([1.5, 1.0, 0.5])
    assert qlike(rv, f) == pytest.approx(np.mean(rv / f - np.log(rv / f) - 1))
    sigma2 = 2.0
    r2 = sigma2 * rng.standard_normal(2_000_000) ** 2                                                          # noisy unbiased proxy
    forecasts = {"low": 1.0, "true": 2.0, "high": 3.5}
    losses = {k: qlike(r2, np.full_like(r2, v)) for k, v in forecasts.items()}
    assert min(losses, key=losses.get) == "true"
    # exact: E[QLIKE(r2, f1)] - E[QLIKE(r2, f2)] is free of the proxy noise: sigma2 (1/f1 - 1/f2) + ln f1 - ln f2
    for a, b in (("low", "true"), ("high", "true")):
        fa, fb = forecasts[a], forecasts[b]
        exact = sigma2 * (1 / fa - 1 / fb) + math.log(fa) - math.log(fb)
        assert losses[a] - losses[b] == pytest.approx(exact, abs=0.01)


def test_qlike_silently_drops_zero_proxies_documented_behaviour():
    """Observed behaviour (a limitation, see report): observations with a zero realised proxy are excluded, which selects the sample on the outcome."""
    rv, f = np.array([0.0, 1.0, 2.0]), np.array([1.0, 1.0, 2.0])
    assert qlike(rv, f) == pytest.approx(0.0)
    assert np.isfinite(qlike(np.array([0.0, 1.0]), np.array([1.0, 2.0])))


def test_walk_forward_volatility_prefix_invariance_and_future_scramble():
    rng = np.random.default_rng(10)
    r = sim_garch(560, rng, "garch")
    a = walk_forward_volatility(r, "garch", "normal", min_train=300, refit_every=100)
    cut = a.index[150]
    b = walk_forward_volatility(r.loc[:cut], "garch", "normal", min_train=300, refit_every=100)
    assert len(b) > 100 and np.allclose(a.loc[b.index, "forecast"].to_numpy(), b["forecast"].to_numpy(), rtol=1e-10)
    r2 = r.copy()
    r2.loc[r.index > cut] = rng.standard_normal((r.index > cut).sum()) * 0.5
    c = walk_forward_volatility(r2, "garch", "normal", min_train=300, refit_every=100)
    assert np.allclose(a.loc[b.index, "forecast"].to_numpy(), c.loc[b.index, "forecast"].to_numpy(), rtol=1e-10)
    assert np.allclose(a.loc[b.index, "ewma"].to_numpy(), c.loc[b.index, "ewma"].to_numpy(), rtol=1e-10, equal_nan=True)


def test_parameter_recovery_200_replications_garch_normal_with_mc_se():
    rng = np.random.default_rng(11)
    n, R = 2000, 200
    est = np.array([[m.params["alpha"], m.params["beta"]] for m in (fit_garch(sim_garch(n, rng, "garch", om=2e-6), "garch", "normal", "zero") for _ in range(R)) if True])
    se = est.std(axis=0, ddof=1) / math.sqrt(R)
    bias = est.mean(axis=0) - np.array([0.08, 0.88])
    assert abs(bias[0]) < 4 * se[0] + 0.01 and abs(bias[1]) < 4 * se[1] + 0.03                                  # finite-sample bias of the QMLE is allowed, not a gross error
    assert est[:, 0].std() < 0.03 and est[:, 1].std() < 0.07


@pytest.mark.parametrize("model,dist,kw,truth", [("gjr", "normal", dict(om=2e-6, al=0.04, ga=0.08, be=0.88), dict(alpha=0.04, gamma=0.08, beta=0.88)),
                                                  ("egarch", "normal", dict(om=-0.1, al=0.15, ga=-0.05, be=0.97), dict(alpha=0.15, gamma=-0.05, beta=0.97)),
                                                  ("garch", "t", dict(om=2e-6, al=0.08, be=0.88, nu=6.0), dict(alpha=0.08, beta=0.88, nu=6.0))])
def test_parameter_recovery_200_replications_gjr_egarch_student_t(model, dist, kw, truth):
    rng = np.random.default_rng(12 + len(model))
    R, n = 200, 2000
    est = {k: [] for k in truth}
    for _ in range(R):
        r = sim_garch(n, rng, model, **kw)
        r = r * 0.01 if model == "egarch" else r
        p = fit_garch(r, model, dist, "zero").params
        for k in truth:
            est[k].append(p[k])
    for k, t in truth.items():
        v = np.array(est[k])
        se = v.std(ddof=1) / math.sqrt(R)
        tol = 4 * se + (0.5 if k == "nu" else 0.01)                                                           # allowance for the small-sample bias of the (Q)MLE
        assert abs(v.mean() - t) < tol, (model, dist, k, v.mean(), t, se)


def test_news_impact_curve_shape_asymmetry_and_the_documented_lagged_variance_convention():
    rng = np.random.default_rng(14)
    e = np.array([-0.03, -0.015, 0.015, 0.03])
    g = fit_garch(sim_garch(3000, rng, "garch"), "garch", "normal")
    ng = g.news_impact(e).to_numpy()
    assert np.allclose(ng[:2][::-1], ng[2:])                                                              # symmetric for plain GARCH
    j = fit_garch(sim_garch(3000, rng, "gjr", al=0.03, ga=0.08), "gjr", "normal")
    nj = j.news_impact(e).to_numpy()
    pj = j.params
    assert np.allclose(nj[:2][::-1] - nj[2:], pj["gamma"] * e[2:] ** 2, atol=1e-14)                       # leverage: v(-e) - v(e) = gamma e^2 exactly
    s2bar = float(j.volatility.mean() ** 2)                                                               # CONVENTION: lagged variance held at (mean volatility)^2, not the unconditional variance (a small level shift)
    assert np.allclose(nj, pj["omega"] + (pj["alpha"] + pj["gamma"] * (e < 0)) * e ** 2 + pj["beta"] * s2bar, rtol=1e-12)
    assert 0.9 < s2bar / j.unconditional_variance < 1.02
    x = fit_garch(sim_garch(3000, rng, "egarch", om=-0.12, al=0.14, ga=-0.06, be=0.97) * 0.01, "egarch", "normal")
    ne = x.news_impact(np.array([-0.01, 0.01])).to_numpy()
    pe, sb = x.params, float(x.volatility.mean() ** 2)
    for v, ee in zip(ne, (-0.01, 0.01)):
        z = ee / math.sqrt(sb)
        assert v == pytest.approx(math.exp(pe["omega"] + pe["alpha"] * (abs(z) - E_ABS) + pe["gamma"] * z + pe["beta"] * math.log(sb)), rel=1e-10)
