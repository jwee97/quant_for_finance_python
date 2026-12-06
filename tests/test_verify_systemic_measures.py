"""Independent verification of MASTER_SPEC S12.0.12-14 (CoVaR, MES, SRISK / LRMES): every expectation below is derived in the test from the definition (quadrature of the joint density, a brute-force
search of the check-loss vertices, a fresh Monte Carlo with Wilson / z intervals), not from the implementation's own closed forms or helper functions."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import integrate, optimize, special, stats

from src.systemic import measures as ms

NU = 4.0


def wilson(k, n, z=3.0):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ------------------------------------------------------------------------------------------------------------------------------------ quantile regression
def test_quantile_regression_is_the_exact_check_loss_minimiser_by_vertex_enumeration():
    """With p = 2 parameters the LP optimum is attained at a line through two data points: enumerate all of them and compare the minimal check loss."""
    rng = np.random.default_rng(3)
    for tau in (0.05, 0.3, 0.5):
        x = rng.standard_normal(36)
        y = 0.7 * x + rng.standard_t(3, 36) * 0.5
        X = np.column_stack([np.ones_like(x), x])
        best = np.inf
        for i, j in itertools.combinations(range(len(x)), 2):
            if x[i] == x[j]:
                continue
            b1 = (y[j] - y[i]) / (x[j] - x[i])
            b0 = y[i] - b1 * x[i]
            u = y - b0 - b1 * x
            best = min(best, float(np.sum(u * (tau - (u < 0)))))
        b = ms.quantile_regression(y, X, tau)
        u = y - X @ b
        assert float(np.sum(u * (tau - (u < 0)))) == pytest.approx(best, rel=1e-9, abs=1e-12)


def test_quantile_regression_agrees_with_statsmodels():
    from statsmodels.regression.quantile_regression import QuantReg

    rng = np.random.default_rng(4)
    x = rng.standard_normal(400)
    y = 0.4 * x + rng.standard_normal(400)
    X = np.column_stack([np.ones(400), x])
    b = ms.quantile_regression(y, X, 0.05)
    sm = QuantReg(y, X).fit(q=0.05, max_iter=5000, p_tol=1e-10).params
    # both minimise the same piecewise-linear convex loss: compare the achieved loss (the argmin can be non-unique in n)
    u1, u2 = y - X @ b, y - X @ sm
    l1, l2 = np.sum(u1 * (0.05 - (u1 < 0))), np.sum(u2 * (0.05 - (u2 < 0)))
    assert l1 <= l2 + 1e-9


# ------------------------------------------------------------------------------------------------------------------------------------ CoVaR closed forms
def test_covar_normal_solves_its_defining_equation_by_direct_conditional_cdf():
    for rho, q, mx, sx, my, sy in [(0.6, 0.05, 0.001, 0.01, 0.0005, 0.02), (-0.4, 0.01, 0.0, 0.02, 0.0, 0.01), (0.9, 0.1, 0.002, 0.015, -0.001, 0.03)]:
        t = ms.covar_normal(mx, sx, my, sy, rho, q)
        x = t["var_x"]
        assert stats.norm.cdf((x - mx) / sx) == pytest.approx(q, rel=1e-12)
        # P(Y <= c | X = x): Y | X ~ N(my + rho sy (x-mx)/sx, sy^2 (1-rho^2))
        cond = lambda c, xx: stats.norm.cdf((c - (my + rho * sy * (xx - mx) / sx)) / (sy * math.sqrt(1 - rho ** 2)))
        assert cond(t["covar"], x) == pytest.approx(q, rel=1e-10)
        assert cond(t["covar_median_state"], mx) == pytest.approx(q, rel=1e-10)
        assert t["delta_covar"] == pytest.approx(rho * sy * stats.norm.ppf(q), rel=1e-10)


def _bvt_pdf(x, y, rho, nu):
    """Standard bivariate Student t density (common nu), written from its definition."""
    q = (x * x - 2 * rho * x * y + y * y) / (1 - rho * rho)
    return special.gamma((nu + 2) / 2) / (special.gamma(nu / 2) * nu * math.pi * math.sqrt(1 - rho * rho)) * (1 + q / nu) ** (-(nu + 2) / 2)


def test_covar_student_matches_conditioning_the_bivariate_t_density_by_quadrature():
    rho, q = 0.5, 0.02
    for nu in (3.0, 5.0, 10.0):
        t = ms.covar_student(0.0, 1.0, 0.0, 1.0, rho, nu, q)
        x = float(stats.t.ppf(q, nu))
        fx = stats.t.pdf(x, nu)
        for state, key in ((x, "covar"), (0.0, "covar_median_state")):
            fxs = stats.t.pdf(state, nu)
            cdf = lambda c: integrate.quad(lambda y: _bvt_pdf(state, y, rho, nu), -np.inf, c, epsabs=1e-13, epsrel=1e-12)[0] / fxs
            assert cdf(t[key]) == pytest.approx(q, abs=1e-8), (nu, key)
        assert fx > 0 and t["var_x"] == pytest.approx(x, rel=1e-12)


def test_covar_exceed_normal_has_conditional_probability_q_given_distress():
    rho, q = 0.6, 0.05
    c = ms.covar_exceed_normal(0.0, 1.0, 0.0, 1.0, rho, q)
    zq = stats.norm.ppf(q)
    # P(Y<=c, X<=zq): integrate the conditional cdf over x
    joint = integrate.quad(lambda x: stats.norm.pdf(x) * stats.norm.cdf((c - rho * x) / math.sqrt(1 - rho ** 2)), -np.inf, zq, epsabs=1e-14, epsrel=1e-12)[0]
    assert joint / q == pytest.approx(q, rel=1e-8)
    # the distress-event CoVaR is lower (more negative) than the "X = VaR" one: it averages over more extreme X
    assert c < ms.covar_normal(0.0, 1.0, 0.0, 1.0, rho, q)["covar"]


def test_empirical_covar_is_consistent_with_the_closed_form_by_monte_carlo():
    rng = np.random.default_rng(11)
    n = 1_200_000
    rho, q = 0.6, 0.05
    z = rng.standard_normal((n, 2))
    x, y = 0.01 * z[:, 0], 0.02 * (rho * z[:, 0] + math.sqrt(1 - rho ** 2) * z[:, 1])
    est = ms.covar_empirical(x, y, q, "band", 0.01)
    t = ms.covar_normal(0, 0.01, 0, 0.02, rho, q)
    # the band holds ~ 2% of n = 24000 draws; the q-quantile has s.e. sqrt(q(1-q)/n_b)/f ~ 4e-4
    assert abs(est["covar"] - t["covar"]) < 1.2e-3 and abs(est["delta_covar"] - t["delta_covar"]) < 1.5e-3
    # the same quantile through the defining probability: fraction of the band's y below the CoVaR in the closed form is q within a Wilson interval
    sel = (np.argsort(np.argsort(x)) + 0.5) / n
    band = (sel >= q - 0.01) & (sel <= q + 0.01)
    k = int((y[band] <= t["covar"]).sum())
    lo, hi = wilson(k, int(band.sum()))
    assert lo <= q <= hi


def test_quantreg_understates_delta_covar_in_a_fat_tailed_world_and_by_about_the_stated_amount():
    """Documented finding: t(3) world (rho .5, q 1%): true DeltaCoVaR from the conditional t, regression mean far smaller in magnitude. Recomputed from scratch."""
    nu, rho, q = 3.0, 0.5, 0.01
    # truth: conditional of Y given X = x is t_{nu+1} with scale sqrt((nu+x^2)(1-rho^2)/(nu+1)), location rho x (standard t margins); confirmed by the density test above, here use it to get Delta
    tq = stats.t.ppf(q, nu)
    def cq(x):
        return rho * x + math.sqrt((nu + x * x) * (1 - rho * rho) / (nu + 1)) * stats.t.ppf(q, nu + 1)
    truth = cq(tq) - cq(0.0)
    rng = np.random.default_rng(5)
    est = []
    for _ in range(14):
        w = np.sqrt(nu / rng.chisquare(nu, 1500))
        z = rng.standard_normal((1500, 2))
        x, y = z[:, 0] * w, (rho * z[:, 0] + math.sqrt(1 - rho ** 2) * z[:, 1]) * w
        est.append(ms.covar_quantreg(x, y, q)["delta_covar"])
    rel = (np.mean(est) - truth) / truth
    assert truth < -2.0 * 0.5 and rel < -0.45, (truth, np.mean(est), rel)          # strong understatement (documented -68% for scale-units; ratio is scale free)
    assert -0.85 < rel < -0.5


def test_quantreg_recovers_delta_covar_in_the_normal_world():
    rho, q = 0.6, 0.05
    truth = rho * 0.02 * stats.norm.ppf(q)
    rng = np.random.default_rng(8)
    est = []
    for _ in range(30):
        z = rng.standard_normal((1500, 2))
        est.append(ms.covar_quantreg(0.01 * z[:, 0], 0.02 * (rho * z[:, 0] + math.sqrt(1 - rho ** 2) * z[:, 1]), q)["delta_covar"])
    se = np.std(est, ddof=1) / math.sqrt(len(est))
    assert abs(np.mean(est) - truth) < 4 * se + 1e-5


def test_covar_state_variables_are_held_at_their_mean_and_exact_in_a_noise_free_linear_model():
    rng = np.random.default_rng(1)
    n = 400
    x, s = rng.standard_normal(n), rng.standard_normal(n) + 2.0
    y = 0.5 * x + 3.0 * s + 1.0            # exact linear: every quantile regression recovers the coefficients
    r = ms.covar_quantreg(x, y, 0.05, states=s.reshape(-1, 1))
    assert r["slope"] == pytest.approx(0.5, abs=1e-6) and r["state_coefficients"][0] == pytest.approx(3.0, abs=1e-6)
    assert r["covar"] == pytest.approx(1.0 + 0.5 * np.quantile(x, 0.05) + 3.0 * s.mean(), abs=1e-6)


# ------------------------------------------------------------------------------------------------------------------------------------ point in time
@pytest.mark.parametrize("method", ["empirical", "quantreg"])
def test_rolling_covar_is_point_in_time_future_rewritten(method):
    rng = np.random.default_rng(2)
    n = 420
    z = rng.standard_normal((n, 2))
    x, y = z[:, 0], 0.5 * z[:, 0] + z[:, 1]
    a = ms.rolling_covar(x, y, 0.05, 150, 10, method)
    x2, y2 = x.copy(), y.copy()
    cut = 300
    x2[cut + 1:], y2[cut + 1:] = rng.standard_normal(n - cut - 1) * 9, rng.standard_normal(n - cut - 1) * 9
    b = ms.rolling_covar(x2, y2, 0.05, 150, 10, method)
    k = sum(1 for t in a["index"] if t <= cut)
    assert k >= 10 and a["covar"][:k] == b["covar"][:k] and a["delta_covar"][:k] == b["delta_covar"][:k]
    assert a["covar"][k:] != b["covar"][k:]
    # each value equals the one-shot estimate on its own window
    t = a["index"][5]
    assert a["covar"][5] == (ms.covar_quantreg if method == "quantreg" else ms.covar_empirical)(x[t - 149:t + 1], y[t - 149:t + 1], 0.05)["covar"]


# ------------------------------------------------------------------------------------------------------------------------------------ MES
def test_mes_normal_closed_form_by_quadrature_and_empirical_monte_carlo():
    rho, q, my, sy = 0.7, 0.05, 0.001, 0.02
    zq = stats.norm.ppf(q)
    # E[Y; X<=zq] with Y = my + sy (rho x + sqrt(1-rho^2) e)
    num = integrate.quad(lambda x: (my + sy * rho * x) * stats.norm.pdf(x), -np.inf, zq, epsabs=1e-14)[0]
    assert ms.mes_normal(my, sy, rho, q) == pytest.approx(-num / q, rel=1e-10)
    rng = np.random.default_rng(9)
    n = 1_000_000
    z = rng.standard_normal((n, 2))
    mkt, firm = z[:, 0], my + sy * (rho * z[:, 0] + math.sqrt(1 - rho ** 2) * z[:, 1])
    e = ms.mes_empirical(mkt, firm, q)
    se = firm[mkt <= np.quantile(mkt, q)].std() / math.sqrt(e["n_tail"])
    assert abs(e["mes"] - ms.mes_normal(my, sy, rho, q)) < 4 * se


def test_mes_student_closed_form_by_quadrature():
    for nu in (3.0, 4.5, 8.0):
        rho, q, my, sy = 0.6, 0.05, 0.0, 0.02
        c = stats.t.ppf(q, nu)
        num = integrate.quad(lambda x: rho * sy * x * stats.t.pdf(x, nu), -np.inf, c, epsabs=1e-14)[0]      # E[Y|X=x] = rho sy x for a bivariate t with nu > 1
        assert ms.mes_student(my, sy, rho, nu, q) == pytest.approx(-num / q, rel=1e-8)


def test_mes_bootstrap_se_is_reproducible_and_matches_the_iid_sampling_sd():
    rng = np.random.default_rng(10)
    z = rng.standard_normal((800, 2))
    m, f = z[:, 0], 0.6 * z[:, 0] + 0.8 * z[:, 1]
    a, b = ms.mes_empirical(m, f, 0.05, 300, 1), ms.mes_empirical(m, f, 0.05, 300, 1)
    assert a == b
    sims = []
    for i in range(300):
        zz = np.random.default_rng(100 + i).standard_normal((800, 2))
        mm, ff = zz[:, 0], 0.6 * zz[:, 0] + 0.8 * zz[:, 1]
        sims.append(ms.mes_empirical(mm, ff, 0.05)["mes"])
    assert a["bootstrap_se"] == pytest.approx(np.std(sims, ddof=1), rel=0.35)


# ------------------------------------------------------------------------------------------------------------------------------------ LRMES / SRISK
def test_lrmes_exact_equals_the_footnote_formula_and_a_fresh_monte_carlo():
    sm, si, rho, h, C = 0.015, 0.02, 0.7, 126, 0.40
    beta = rho * si / sm
    c = math.log(1 - C)
    Sm = sm * math.sqrt(h)
    # footnote 1 of the paper: -exp(h/2 (b^2 sm^2 + (1-rho^2) si^2)) Phi((c - h b sm^2)/(sqrt(h) sm)) / Phi(c/(sqrt(h) sm)) + 1
    foot = 1.0 - math.exp(0.5 * h * (beta ** 2 * sm ** 2 + (1 - rho ** 2) * si ** 2)) * stats.norm.cdf((c - h * beta * sm ** 2) / Sm) / stats.norm.cdf(c / Sm)
    assert ms.lrmes_exact_normal(sm, si, rho, h, C) == pytest.approx(foot, rel=1e-12)
    rng = np.random.default_rng(21)
    n = 3_000_000
    z = rng.standard_normal((n, 2))
    rm = Sm * z[:, 0]
    ri = si * math.sqrt(h) * (rho * z[:, 0] + math.sqrt(1 - rho ** 2) * z[:, 1])
    sel = rm < c
    arith = -np.expm1(ri[sel])
    se = arith.std() / math.sqrt(sel.sum())
    assert abs(arith.mean() - foot) < 4 * se
    # equation (4) of the paper is the expected h-period LOG loss, which is larger than the arithmetic one (Jensen): the discrepancy flagged by the implementer is arithmetic vs log, not an error of either number
    logloss = -ri[sel]
    s2 = logloss.std() / math.sqrt(sel.sum())
    assert abs(logloss.mean() - ms.lrmes_static_normal(sm, si, rho, h, C)) < 4 * s2
    assert ms.lrmes_static_normal(sm, si, rho, h, C) > foot > 0


def test_lrmes_static_is_exact_log_loss_so_it_dominates_for_every_horizon_and_matches_in_the_short_horizon_limit():
    for h in (5, 21, 63, 126, 252):
        for C in (0.05, 0.2, 0.4):
            st_, ex = ms.lrmes_static_normal(0.01, 0.02, 0.6, h, C), ms.lrmes_exact_normal(0.01, 0.02, 0.6, h, C)
            assert math.isfinite(st_) and st_ >= ex - 1e-12                   # exp(r) - 1 >= r  =>  arithmetic loss <= log loss
    assert ms.lrmes_static_normal(0.01, 0.02, 0.6, 1, 0.02) == pytest.approx(ms.lrmes_exact_normal(0.01, 0.02, 0.6, 1, 0.02), rel=0.05)


@pytest.mark.xfail(strict=True, reason="DEFECT: lrmes_static_normal computes phi(c/s)/Phi(c/s) directly; beyond about 38 standard deviations both underflow and the result is NaN (h=1, C=0.4, sd_m=1%); the log-space Mills ratio is finite")
def test_lrmes_static_is_finite_when_the_market_decline_is_many_standard_deviations_away():
    sm, si, rho, h, C = 0.01, 0.02, 0.6, 1, 0.4
    c = math.log(1 - C)
    mills = math.exp(stats.norm.logpdf(c / sm) - stats.norm.logcdf(c / sm))
    expected = math.sqrt(h) * (rho * si / sm) * sm * mills
    assert ms.lrmes_static_normal(sm, si, rho, h, C) == pytest.approx(expected, rel=1e-9)


def test_lrmes_simulated_normal_and_student_agree_with_independent_simulation():
    sm, si, rho, h, C = 0.02, 0.025, 0.6, 60, 0.30
    r = ms.lrmes_simulated(sm, si, rho, h, C, 400_000, 3)
    ex = ms.lrmes_exact_normal(sm, si, rho, h, C)
    assert abs(r["lrmes"] - ex) < 4 * r["se"] + 1e-4
    # Student t innovations with unit variance: independent daily simulation
    nu = 5.0
    sm, si, C = 0.03, 0.035, 0.20
    rng = np.random.default_rng(31)
    n, d = 30_000, 60
    c = np.array([[1, rho], [rho, 1]])
    L = np.linalg.cholesky(c)
    z2 = rng.standard_normal((n, d, 2)) @ L.T
    s2 = (z2 * np.sqrt((nu - 2) / rng.chisquare(nu, (n, d, 1)))).sum(axis=1)
    rm, ri = np.expm1(sm * s2[:, 0]), np.expm1(si * s2[:, 1])
    sel = rm < -C
    mine = -ri[sel].mean()
    se = ri[sel].std() / math.sqrt(sel.sum())
    out = ms.lrmes_simulated(sm, si, rho, d, C, 30_000, 4, nu=nu)
    assert abs(out["lrmes"] - mine) < 4 * math.hypot(se, out["se"]) + 1e-3


def test_srisk_identities_aggregate_and_no_netting():
    s = ms.srisk(100.0, 900.0, 0.5, 0.08)
    assert s["srisk"] == pytest.approx(0.08 * 900 - 0.92 * 100 * 0.5)                  # = 26
    lvg = (900 + 100) / 100
    assert s["srisk_leverage_form"] == pytest.approx(100 * (0.08 * lvg + 0.92 * 0.5 - 1.0))
    assert s["srisk"] == pytest.approx(s["srisk_leverage_form"])
    t = ms.srisk_table([{"name": "A", "equity": 100, "debt": 900, "lrmes": 0.5}, {"name": "B", "equity": 500, "debt": 100, "lrmes": 0.3}], 0.08)
    b = ms.srisk(500, 100, 0.3, 0.08)
    assert b["srisk"] < 0 and b["shortfall"] == 0.0
    assert t["aggregate_srisk"] == pytest.approx(26.0) and t["rows"][0]["share"] == pytest.approx(1.0) and t["rows"][1]["share"] == 0.0
    # monotone in LRMES and in debt, decreasing in equity at fixed LRMES < 1 - k/(1-k) ... check by finite differences
    assert ms.srisk(100, 900, 0.6)["srisk"] > ms.srisk(100, 900, 0.5)["srisk"] > ms.srisk(100, 900, 0.4)["srisk"]
    assert ms.srisk(100, 1000, 0.5)["srisk"] - ms.srisk(100, 900, 0.5)["srisk"] == pytest.approx(0.08 * 100)


@pytest.mark.parametrize("bad", [dict(equity=0, debt=1, lrmes=0.5), dict(equity=-1, debt=1, lrmes=0.5), dict(equity=1, debt=-1, lrmes=0.5), dict(equity=1, debt=1, lrmes=1.2), dict(equity=1, debt=1, lrmes=-0.1), dict(equity=1, debt=1, lrmes=0.5, k=1.0),
                                 dict(equity=float("nan"), debt=1, lrmes=0.5)])
def test_srisk_rejects_invalid_inputs(bad):
    with pytest.raises(ms.SystemicError):
        ms.srisk(**bad)


def test_measure_inputs_are_validated():
    x = np.random.default_rng(0).standard_normal(100)
    with pytest.raises(ms.SystemicError):
        ms.covar_quantreg(x, x[:-1])
    with pytest.raises(ms.SystemicError):
        ms.covar_quantreg(np.append(x, np.nan), np.append(x, 1.0))
    for q in (0.0, 0.5, 0.7, True, -0.1, float("nan")):
        with pytest.raises(ms.SystemicError):
            ms.covar_quantreg(x, x, q)
    with pytest.raises(ms.SystemicError):
        ms.mes_empirical(x, x, 0.001)                      # fewer than 5 tail observations
    with pytest.raises(ms.SystemicError):
        ms.covar_normal(0, 1, 0, 1, 1.0, 0.05)
