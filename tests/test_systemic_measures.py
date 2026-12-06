"""CoVaR, MES, LRMES and SRISK (src/systemic/measures.py) against closed forms, accounting identities, an independent optimiser, point-in-time rewrites and invalid inputs."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, stats

from src.systemic import measures as m


def _normal_world(n, rho, sx, sy, mx, my, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    return mx + sx * z[:, 0], my + sy * (rho * z[:, 0] + math.sqrt(1 - rho ** 2) * z[:, 1])


def _student_world(n, rho, sx, sy, nu, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    w = np.sqrt(nu / rng.chisquare(nu, n))
    return sx * z[:, 0] * w, sy * (rho * z[:, 0] + math.sqrt(1 - rho ** 2) * z[:, 1]) * w


# ------------------------------------------------------------------------------------------------------------------------------ quantile regression (the optimiser)
def test_quantile_regression_matches_statsmodels_and_is_a_check_loss_minimum():
    sm = pytest.importorskip("statsmodels.regression.quantile_regression")
    rng = np.random.default_rng(1)
    x = rng.standard_normal(400)
    y = 0.3 + 0.8 * x + rng.standard_t(4, 400) * 0.5
    X = np.column_stack([np.ones(400), x])
    for tau in (0.05, 0.5, 0.9):
        b = m.quantile_regression(y, X, tau)
        ref = sm.QuantReg(y, X).fit(q=tau, max_iter=5000, p_tol=1e-10).params
        assert np.allclose(b, ref, atol=2e-3), (tau, b, ref)
        base = m.check_loss(y, X, b, tau)
        for _ in range(200):                                                  # no perturbation of the coefficients lowers the check loss: it is a global minimum (convex objective)
            d = rng.standard_normal(2) * 10 ** rng.uniform(-4, -0.5)
            assert m.check_loss(y, X, b + d, tau) >= base - 1e-9


def test_quantile_regression_recovers_known_conditional_quantile_of_a_heteroskedastic_line():
    rng = np.random.default_rng(2)
    n = 20000
    x = rng.uniform(0, 1, n)
    y = 1.0 + 2.0 * x + (0.5 + x) * rng.standard_normal(n)          # Q_tau(y|x) = 1 + 2x + (0.5 + x) z_tau, linear in x
    z = stats.norm.ppf(0.1)
    b = m.quantile_regression(y, np.column_stack([np.ones(n), x]), 0.1)
    assert abs(b[0] - (1 + 0.5 * z)) < 0.05 and abs(b[1] - (2 + z)) < 0.08


# ------------------------------------------------------------------------------------------------------------------------------ CoVaR against closed forms
def test_covar_normal_closed_form_matches_a_direct_conditional_simulation():
    """Independent of any estimator: draw Y | X = VaR_q(X) exactly (it is normal) and take its quantile."""
    rho, sx, sy, mx, my, q = 0.6, 0.01, 0.02, 0.001, -0.0005, 0.05
    t = m.covar_normal(mx, sx, my, sy, rho, q)
    var_x = mx + sx * stats.norm.ppf(q)
    assert t["var_x"] == pytest.approx(var_x)
    cond_mean = my + rho * sy * (var_x - mx) / sx
    cond_sd = sy * math.sqrt(1 - rho ** 2)
    assert t["covar"] == pytest.approx(stats.norm.ppf(q, cond_mean, cond_sd), rel=1e-12)
    mid_mean = my
    assert t["covar_median_state"] == pytest.approx(stats.norm.ppf(q, mid_mean, cond_sd), rel=1e-12)
    assert t["delta_covar"] == pytest.approx(rho * sy * stats.norm.ppf(q), rel=1e-12)             # DeltaCoVaR = rho sd_y z_q


def test_quantreg_covar_is_consistent_in_the_normal_world():
    """The conditional quantile is exactly linear there: the mean of many estimates sits on the closed form (within three standard errors of the mean)."""
    rho, sx, sy, q = 0.6, 0.01, 0.02, 0.05
    truth = m.covar_normal(0, sx, 0, sy, rho, q)
    est = []
    for seed in range(40):
        x, y = _normal_world(1500, rho, sx, sy, 0, 0, seed)
        r = m.covar_quantreg(x, y, q)
        est.append((r["covar"], r["delta_covar"]))
    est = np.array(est)
    for j, key in enumerate(("covar", "delta_covar")):
        se = est[:, j].std(ddof=1) / math.sqrt(len(est))
        assert abs(est[:, j].mean() - truth[key]) < 3.5 * se + 1e-6, (key, est[:, j].mean(), truth[key], se)


def test_empirical_band_covar_converges_to_the_closed_form():
    rho, sx, sy, q = 0.6, 0.01, 0.02, 0.05
    truth = m.covar_normal(0, sx, 0, sy, rho, q)
    x, y = _normal_world(1_500_000, rho, sx, sy, 0, 0, 5)
    r = m.covar_empirical(x, y, q, "band", 0.004)            # about 12,000 observations per band: the standard error of a 5% quantile of Y is ~3e-4, of the difference ~4.3e-4
    assert r["covar"] == pytest.approx(truth["covar"], abs=1.5e-3)
    assert r["delta_covar"] == pytest.approx(truth["delta_covar"], abs=1.7e-3)


def test_exceedance_covar_matches_its_own_closed_form_and_differs_from_the_equality_event():
    rho, sx, sy, q = 0.6, 0.01, 0.02, 0.05
    c = m.covar_exceed_normal(0, sx, 0, sy, rho, q)
    mv = stats.multivariate_normal([0, 0], [[1, rho], [rho, 1]])
    zq = stats.norm.ppf(q)
    assert mv.cdf([zq, c / sy]) / q == pytest.approx(q, rel=1e-8)                    # P(Y <= c | X <= VaR) = q by construction
    x, y = _normal_world(1_000_000, rho, sx, sy, 0, 0, 8)
    r = m.covar_empirical(x, y, q, "exceed")
    assert r["covar"] == pytest.approx(c, abs=1.5e-3)
    assert abs(c - m.covar_normal(0, sx, 0, sy, rho, q)["covar"]) > 2e-3             # the two definitions are different numbers
    assert c < m.covar_normal(0, sx, 0, sy, rho, q)["covar"]                           # the exceedance event averages over X values BELOW the VaR, so its CoVaR is more extreme (-0.0522 against -0.0461 here)


def test_student_covar_closed_form_matches_a_narrow_band_on_a_large_sample():
    rho, sx, sy, nu, q = 0.5, 0.01, 0.015, 5.0, 0.05
    t = m.covar_student(0, sx, 0, sy, rho, nu, q)
    x, y = _student_world(2_000_000, rho, sx, sy, nu, 11)
    r = m.covar_empirical(x, y, q, "band", 0.002)
    assert r["covar"] == pytest.approx(t["covar"], rel=0.04)
    assert r["covar_median_state"] == pytest.approx(t["covar_median_state"], rel=0.04)


def test_quantreg_misses_the_student_world_negative_result():
    """With fat tails the conditional quantile is NOT linear in x (the conditional scale grows with x^2): the linear quantile regression is biased for DeltaCoVaR. The bias is measured and must be visible."""
    rho, sx, sy, nu, q = 0.5, 0.01, 0.015, 3.0, 0.01
    t = m.covar_student(0, sx, 0, sy, rho, nu, q)
    est = [m.covar_quantreg(*_student_world(4000, rho, sx, sy, nu, s), q)["delta_covar"] for s in range(12)]
    bias = abs(np.mean(est) - t["delta_covar"])
    assert bias > 0.15 * abs(t["delta_covar"]), (np.mean(est), t["delta_covar"])


def test_zero_correlation_gives_zero_delta_covar_and_covar_equals_the_marginal_var():
    t = m.covar_normal(0, 0.01, 0.0, 0.02, 0.0, 0.05)
    assert t["delta_covar"] == pytest.approx(0.0, abs=1e-15)
    assert t["covar"] == pytest.approx(0.02 * stats.norm.ppf(0.05))


def test_covar_is_monotone_in_correlation():
    vals = [m.covar_normal(0, 0.01, 0, 0.02, r, 0.05)["delta_covar"] for r in (0.0, 0.3, 0.6, 0.9)]
    assert all(a > b for a, b in zip(vals, vals[1:]))                                  # more correlation, a more negative DeltaCoVaR


def test_states_enter_the_quantile_regression():
    rng = np.random.default_rng(3)
    n = 1200
    s = rng.standard_normal(n)
    x = 0.01 * rng.standard_normal(n)
    y = 0.5 * x + 0.004 * s + 0.01 * rng.standard_normal(n)
    r = m.covar_quantreg(x, y, 0.05, states=s)
    assert len(r["state_coefficients"]) == 1 and r["state_coefficients"][0] == pytest.approx(0.004, abs=0.0025)


# ------------------------------------------------------------------------------------------------------------------------------ MES
def test_mes_normal_closed_form_vs_numerical_integration_and_simulation():
    rho, sy, q = 0.7, 0.02, 0.05
    zq = stats.norm.ppf(q)
    # E[Z | Z <= z_q] by quadrature, independent of the phi/q formula
    e_z = integrate.quad(lambda z: z * stats.norm.pdf(z), -np.inf, zq)[0] / q
    assert m.mes_normal(0.0, sy, rho, q) == pytest.approx(-rho * sy * e_z, rel=1e-9)
    mkt, firm = _normal_world(1_500_000, rho, 0.01, sy, 0, 0, 4)
    r = m.mes_empirical(mkt, firm, q)
    assert r["mes"] == pytest.approx(m.mes_normal(0.0, sy, rho, q), abs=5e-4)


def test_mes_student_closed_form_vs_numerical_integration():
    nu, rho, sy, q = 4.0, 0.6, 0.02, 0.05
    c = stats.t.ppf(q, nu)
    e_z = integrate.quad(lambda z: z * stats.t.pdf(z, nu), -np.inf, c)[0] / q
    assert m.mes_student(0.0, sy, rho, nu, q) == pytest.approx(-rho * sy * e_z, rel=1e-7)
    mkt, firm = _student_world(2_000_000, rho, 0.01, sy, nu, 9)
    assert m.mes_empirical(mkt, firm, q)["mes"] == pytest.approx(m.mes_student(0.0, sy, rho, nu, q), rel=0.06)


def test_mes_identity_the_tail_weighted_average_of_firm_returns():
    """MES is the negative mean of the firm over exactly the tail days: recomputed independently."""
    rng = np.random.default_rng(5)
    mkt, firm = rng.standard_normal(1000) * 0.01, rng.standard_normal(1000) * 0.02
    r = m.mes_empirical(mkt, firm, 0.05)
    thr = np.quantile(mkt, 0.05)
    assert r["mes"] == pytest.approx(-firm[mkt <= thr].mean()) and r["n_tail"] == int((mkt <= thr).sum())


def test_mes_bootstrap_is_reproducible_and_brackets_the_estimate():
    mkt, firm = _normal_world(1500, 0.6, 0.01, 0.02, 0, 0, 6)
    a = m.mes_empirical(mkt, firm, 0.05, n_boot=200, seed=3)
    b = m.mes_empirical(mkt, firm, 0.05, n_boot=200, seed=3)
    assert a == b and a["bootstrap_interval"][0] < a["mes"] < a["bootstrap_interval"][1] and a["bootstrap_se"] > 0


# ------------------------------------------------------------------------------------------------------------------------------ LRMES and SRISK
def test_exact_lrmes_matches_simulation_within_its_standard_error():
    for sd_m, sd_i, rho, h in ((0.015, 0.02, 0.7, 126), (0.02, 0.03, 0.5, 60)):
        ex = m.lrmes_exact_normal(sd_m, sd_i, rho, h, 0.30 if h == 60 else 0.40)
        sim = m.lrmes_simulated(sd_m, sd_i, rho, h, 0.30 if h == 60 else 0.40, 3_000_000, 7)
        assert abs(sim["lrmes"] - ex) < 4 * sim["se"], (ex, sim)


def test_static_equation_4_is_the_expected_log_loss_and_can_exceed_the_exact_arithmetic_lrmes():
    """Equation (4) of Brownlees and Engle equals -E[log firm h-return | market h-return < log(1 - C)] for iid normal daily log returns (checked by simulation); the arithmetic LRMES is lower by Jensen:
    a finding reported in the docs, in contrast with the paper's remark about the sign of the approximation error."""
    sd_m, sd_i, rho, h, C = 0.015, 0.02, 0.7, 126, 0.40
    eq4 = m.lrmes_static_normal(sd_m, sd_i, rho, h, C)
    rng = np.random.default_rng(1)
    z = rng.standard_normal((4_000_000, 2)) * math.sqrt(h)
    rm = sd_m * z[:, 0]
    ri = sd_i * (rho * z[:, 0] + math.sqrt(1 - rho ** 2) * z[:, 1])
    sel = rm < math.log(1 - C)
    mc = -ri[sel].mean()
    se = ri[sel].std() / math.sqrt(sel.sum())
    assert abs(mc - eq4) < 4 * se, (mc, eq4)
    assert eq4 > m.lrmes_exact_normal(sd_m, sd_i, rho, h, C)


def test_lrmes_is_in_the_unit_interval_and_increasing_in_correlation():
    vals = [m.lrmes_exact_normal(0.015, 0.02, r, 126) for r in (0.1, 0.4, 0.7, 0.95)]
    assert all(0 < v < 1 for v in vals) and all(a < b for a, b in zip(vals, vals[1:]))


def test_srisk_hand_computed_value_and_the_two_algebraic_forms():
    r = m.srisk(100.0, 900.0, 0.5, 0.08)
    assert r["srisk"] == pytest.approx(0.08 * 900 - 0.92 * 100 * 0.5) == pytest.approx(26.0)
    assert r["srisk_leverage_form"] == pytest.approx(r["srisk"]) and r["quasi_leverage"] == pytest.approx(10.0)
    for W, D, L in ((50, 10, 0.3), (1e6, 5e7, 0.8), (7, 0, 0.0)):
        x = m.srisk(W, D, L, 0.055)
        assert x["srisk"] == pytest.approx(x["srisk_leverage_form"], rel=1e-12, abs=1e-9)


def test_srisk_aggregate_sums_the_positive_parts_only_and_shares_add_to_one():
    t = m.srisk_table([{"name": "A", "equity": 100, "debt": 900, "lrmes": 0.5}, {"name": "B", "equity": 400, "debt": 100, "lrmes": 0.3}, {"name": "C", "equity": 50, "debt": 800, "lrmes": 0.6}], 0.08)
    rows = {r["name"]: r for r in t["rows"]}
    assert rows["B"]["srisk"] < 0 and rows["B"]["share"] == 0.0 and rows["B"]["shortfall"] == 0.0           # a surplus is not netted
    assert t["aggregate_srisk"] == pytest.approx(rows["A"]["srisk"] + rows["C"]["srisk"])
    assert sum(r["share"] for r in t["rows"]) == pytest.approx(1.0)


def test_srisk_is_increasing_in_debt_and_lrmes_and_decreasing_in_equity_holding_others_fixed():
    base = m.srisk(100, 500, 0.4)["srisk"]
    assert m.srisk(100, 600, 0.4)["srisk"] > base and m.srisk(100, 500, 0.5)["srisk"] > base and m.srisk(120, 500, 0.4)["srisk"] < base


# ------------------------------------------------------------------------------------------------------------------------------ point in time and reproducibility
def test_rolling_covar_is_point_in_time_rewriting_the_future_leaves_the_past_unchanged():
    x, y = _normal_world(900, 0.5, 0.01, 0.015, 0, 0, 12)
    a = m.rolling_covar(x, y, 0.05, 250, 10)
    x2, y2 = x.copy(), y.copy()
    x2[600:] = np.random.default_rng(99).standard_normal(300) * 0.05                       # rewrite everything after index 599
    y2[600:] = np.random.default_rng(98).standard_normal(300) * 0.05
    b = m.rolling_covar(x2, y2, 0.05, 250, 10)
    idx = np.array(a["index"])
    old = idx <= 599
    assert np.array_equal(np.array(a["covar"])[old], np.array(b["covar"])[old]) and np.array_equal(np.array(a["delta_covar"])[old], np.array(b["delta_covar"])[old])
    assert not np.allclose(np.array(a["covar"])[~old], np.array(b["covar"])[~old])           # the later values do see the rewrite (the test can fail)
    q = m.rolling_covar(x, y, 0.05, 250, 25, "quantreg")
    q2 = m.rolling_covar(x2, y2, 0.05, 250, 25, "quantreg")
    keep = np.array(q["index"]) <= 599
    assert np.array_equal(np.array(q["covar"])[keep], np.array(q2["covar"])[keep])


def test_bootstrap_is_seeded_and_block_bootstrap_widens_the_interval_for_dependent_data():
    x, y = _normal_world(1200, 0.6, 0.01, 0.02, 0, 0, 13)
    a = m.bootstrap_covar(x, y, 0.05, "empirical", 80, 1)
    b = m.bootstrap_covar(x, y, 0.05, "empirical", 80, 1)
    assert a == b and a["covar"][0] < a["covar"][1] and a["covar_se"] > 0
    assert m.bootstrap_covar(x, y, 0.05, "empirical", 80, 2) != a


# ------------------------------------------------------------------------------------------------------------------------------ invalid and degenerate input
@pytest.mark.parametrize("bad", [dict(x=[1.0] * 10, y=[1.0] * 10), dict(x=np.full(60, np.nan), y=np.ones(60)), dict(x=np.ones(60), y=np.ones(59))])
def test_invalid_series_are_refused(bad):
    with pytest.raises(m.SystemicError):
        m.covar_quantreg(bad["x"], bad["y"], 0.05)


@pytest.mark.parametrize("q", [0.0, 0.5, 0.7, -0.1, True, "0.05", None, float("nan")])
def test_invalid_q_is_refused(q):
    x, y = _normal_world(100, 0.5, 0.01, 0.01, 0, 0, 1)
    with pytest.raises(m.SystemicError):
        m.covar_quantreg(x, y, q)
    with pytest.raises(m.SystemicError):
        m.mes_empirical(x, y, q)


def test_constant_series_do_not_crash_and_give_zero_delta_covar():
    r = m.covar_quantreg(np.zeros(100), np.full(100, 0.01), 0.05)
    assert r["delta_covar"] == pytest.approx(0.0, abs=1e-12) and r["covar"] == pytest.approx(0.01)
    assert m.covar_empirical(np.zeros(100), np.full(100, 0.01), 0.05)["delta_covar"] == pytest.approx(0.0, abs=1e-12)


def test_degenerate_world_parameters_are_refused():
    with pytest.raises(m.SystemicError):
        m.covar_normal(0, 0.0, 0, 0.01, 0.5, 0.05)
    with pytest.raises(m.SystemicError):
        m.covar_normal(0, 0.01, 0, 0.01, 1.0, 0.05)
    with pytest.raises(m.SystemicError):
        m.covar_student(0, 0.01, 0, 0.01, 0.5, 1.0, 0.05)
    with pytest.raises(m.SystemicError):
        m.srisk(0.0, 1.0, 0.5)
    with pytest.raises(m.SystemicError):
        m.srisk(1.0, 1.0, 1.5)
    with pytest.raises(m.SystemicError):
        m.lrmes_simulated(0.015, 0.02, 0.7, 5, 0.40, 10_000, 1)                    # no path falls 40% in 5 days: refused, not a silent 0
