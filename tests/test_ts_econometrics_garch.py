"""P29.2.04: GARCH family (GARCH, GJR, EGARCH; Normal / Student-t). Production = src.econometrics.garch (own likelihood). Oracles = the `arch` package (likelihood, parameters), the analytic unconditional
variance and multi-step recursion, the Patton (2011) robust-loss property of QLIKE. Synthetic; simulation recovery, not empirical validation."""
import warnings

import numpy as np
import pandas as pd
import pytest
from arch import arch_model
from scipy import stats

from src.econometrics.garch import fit_garch, qlike, walk_forward_volatility

warnings.filterwarnings("ignore")


def sim_gjr(n=2500, seed=0, om=2e-6, al=0.05, ga=0.08, be=0.88, nu=None):
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    s2 = np.full(n, om / (1 - al - ga / 2 - be))
    for t in range(1, n):
        s2[t] = om + (al + ga * (r[t - 1] < 0)) * r[t - 1] ** 2 + be * s2[t - 1]
        z = rng.standard_normal() if nu is None else rng.standard_t(nu) * np.sqrt((nu - 2) / nu)
        r[t] = np.sqrt(s2[t]) * z
    return pd.Series(r), s2


@pytest.mark.parametrize("model,kw,dist,adist", [("garch", dict(vol="GARCH", p=1, q=1), "normal", "normal"), ("garch", dict(vol="GARCH", p=1, q=1), "t", "t"),
                                                  ("gjr", dict(vol="GARCH", p=1, o=1, q=1), "t", "t"), ("egarch", dict(vol="EGARCH", p=1, o=1, q=1), "t", "t")])
def test_likelihood_and_parameters_match_arch(model, kw, dist, adist):
    y, _ = sim_gjr(2500, 1, nu=7)
    m = fit_garch(y, model, dist)
    a = arch_model(y * 100, mean="Constant", dist=adist, **kw).fit(disp="off")
    assert m.loglik - len(y) * np.log(100) == pytest.approx(a.loglikelihood, abs=0.05)                  # the likelihood of the rescaled returns differs by the Jacobian n ln 100
    assert abs(m.loglik - len(y) * np.log(100) - a.loglikelihood) < 0.05
    pa = a.params
    if model != "egarch":
        assert m.params["alpha"] == pytest.approx(pa["alpha[1]"], abs=5e-3) and m.params["beta"] == pytest.approx(pa["beta[1]"], abs=5e-3)
        assert m.params["omega"] * 1e4 == pytest.approx(pa["omega"], rel=0.05)
    else:
        assert m.params["beta"] == pytest.approx(pa["beta[1]"], abs=5e-3) and m.params["alpha"] == pytest.approx(pa["alpha[1]"], abs=5e-3)
    if dist == "t":
        assert m.params["nu"] == pytest.approx(pa["nu"], rel=0.02)
    assert m.loglik >= a.loglikelihood + len(y) * np.log(100) - 0.05                                    # not a worse optimum


def test_unconditional_variance_and_multistep_forecast_recursion():
    y, _ = sim_gjr(3000, 2)
    m = fit_garch(y, "gjr", "normal")
    p = m.params
    persist = p["alpha"] + 0.5 * p["gamma"] + p["beta"]
    assert m.persistence == pytest.approx(persist) and m.unconditional_variance == pytest.approx(p["omega"] / (1 - persist))
    assert m.half_life == pytest.approx(np.log(0.5) / np.log(persist))
    fv = m.forecast_variance(10)
    # independent re-derivation of the recursion from the conditional-variance path
    e = (y.to_numpy() - p["mu"])
    s2 = np.empty(len(e))
    s2[0] = m._bc * m.scale ** 2
    for t in range(1, len(e)):
        s2[t] = p["omega"] + (p["alpha"] + p["gamma"] * (e[t - 1] < 0)) * e[t - 1] ** 2 + p["beta"] * s2[t - 1]
    nxt = p["omega"] + (p["alpha"] + p["gamma"] * (e[-1] < 0)) * e[-1] ** 2 + p["beta"] * s2[-1]
    sbar = p["omega"] / (1 - persist)
    assert np.allclose(fv, [sbar + persist ** h * (nxt - sbar) for h in range(10)], rtol=1e-6)
    # the long-horizon simulated average variance agrees with the analytic recursion
    sim = m.simulate(10, 40000, seed=3)
    assert np.var(sim[:, 4] - p["mu"]) == pytest.approx(fv[4], rel=0.08)


def test_news_impact_curve_asymmetry_of_gjr_and_symmetry_of_garch():
    y, _ = sim_gjr(3000, 3, ga=0.12)
    g, j = fit_garch(y, "garch", "normal"), fit_garch(y, "gjr", "normal")
    e = np.array([-0.02, 0.02])
    nj, ng = j.news_impact(e).to_numpy(), g.news_impact(e).to_numpy()
    assert nj[0] > nj[1] and ng[0] == pytest.approx(ng[1])
    assert (j.news_impact().diff().dropna().iloc[40:] > 0).all()                                         # increasing for positive shocks


def test_parameter_recovery_garch_normal_200_replications():
    R, est = 200, []
    for s in range(R):
        y, _ = sim_gjr(1500, 100 + s, ga=0.0, al=0.08, be=0.88, om=1e-6)
        est.append(fit_garch(y, "garch", "normal").params)
    a = np.array([e["alpha"] for e in est]); b = np.array([e["beta"] for e in est])
    assert abs(a.mean() - 0.08) < 4 * a.std() / np.sqrt(R) + 0.004                                      # small-sample bias is allowed and reported: GARCH ML is biased at n = 1500
    assert abs(b.mean() - 0.88) < 0.03 and np.median(np.array([e["alpha"] + e["beta"] for e in est])) == pytest.approx(0.96, abs=0.02)
    assert a.std() < 0.03 and b.std() < 0.06


def test_qlike_is_robust_to_proxy_noise_while_absolute_error_is_not():
    rng = np.random.default_rng(0)
    n = 200000
    sig2 = np.exp(rng.standard_normal(n) * 0.5) * 1e-4
    good, bad = sig2, 1.3 * sig2
    proxies = {"noisy": sig2 * rng.standard_normal(n) ** 2, "smooth": sig2 * rng.chisquare(50, n) / 50}   # both unbiased for sig2, very different noise
    for name, proxy in proxies.items():
        assert qlike(proxy, good) < qlike(proxy, bad), name                                              # QLIKE ranks the truth first with either proxy
    mae = lambda f, p: np.mean(np.abs(p - f))
    assert mae(good, proxies["smooth"]) < mae(bad, proxies["smooth"])
    assert mae(0.6 * sig2, proxies["noisy"]) < mae(good, proxies["noisy"])                               # non-robust loss: with a noisy proxy a deflated forecast beats the truth
    assert qlike(proxies["noisy"], good) < qlike(proxies["noisy"], 0.6 * sig2)


def test_walk_forward_volatility_is_causal_scramble_future():
    y, _ = sim_gjr(1100, 4)
    a = walk_forward_volatility(y, "garch", "normal", min_train=750, refit_every=50)
    cut = 950
    y2 = y.copy()
    y2.iloc[cut:] = np.random.default_rng(0).standard_normal(len(y) - cut) * 0.2
    b = walk_forward_volatility(y2, "garch", "normal", min_train=750, refit_every=50)
    pos = a.index[a.index <= cut]                                                                         # the forecast for date t uses returns up to t-1: dates <= cut are unaffected
    assert len(pos) > 100
    assert np.array_equal(a.loc[pos, "forecast"].to_numpy(), b.loc[pos, "forecast"].to_numpy())
    assert not np.array_equal(a["forecast"].to_numpy(), b["forecast"].to_numpy())                         # non-vacuous
    assert a["forecast"].notna().all()


def test_invalid_inputs():
    with pytest.raises(Exception):
        fit_garch(pd.Series(np.zeros(500)), "garch", "normal")
    with pytest.raises(Exception):
        fit_garch(pd.Series(np.random.default_rng(0).standard_normal(20) * 0.01), "garch", "t")
    with pytest.raises(Exception):
        fit_garch(sim_gjr(500)[0], "nonsense", "normal")
