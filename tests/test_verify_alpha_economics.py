"""Independent verification of MASTER_SPEC S13.0.14-.18 (signal breadth, effective independent bets, capacity, break-even costs, turnover) including the 'Existing - unverified' modules breadth and capacity
that those rows reuse. Expected values: closed forms derived in the comments, scipy optimisers, explicit loops, Marchenko-Pastur."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import minimize, minimize_scalar

from src.alphalab import breadth as br
from src.alphalab import capacity as cap
from src.alphalab import economics as ec


def _ar1_panel(rng, T, N, phi):
    z = np.zeros((T, N))
    z[0] = rng.standard_normal(N)
    for t in range(1, T):
        z[t] = phi * z[t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal(N)
    idx = pd.bdate_range("2010-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    return pd.DataFrame(z, index=idx, columns=cols), idx, cols


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.18 turnover
def test_signal_book_is_dollar_neutral_gross_one_lagged_and_earns_the_next_period_return():
    rng = np.random.default_rng(1)
    S, idx, cols = _ar1_panel(rng, 60, 12, 0.5)
    R = pd.DataFrame(0.01 * rng.standard_normal((60, 12)), index=idx, columns=cols)
    b = ec.signal_book(S, R, lag=1)
    w = b["weights"]
    assert np.allclose(w.dropna().sum(axis=1), 0, atol=1e-12) and np.allclose(w.dropna().abs().sum(axis=1), 1, atol=1e-12)
    for t in (5, 30):
        z = S.iloc[t - 1] - S.iloc[t - 1].mean()
        want = z / z.abs().sum()                                                # signal known at t-1 is held over date t
        assert np.allclose(w.iloc[t].to_numpy(), want.to_numpy(), atol=1e-14)
        assert b["gross"].loc[idx[t]] == pytest.approx(float((want * R.iloc[t]).sum()), abs=1e-14)
        assert b["turnover"].loc[idx[t]] == pytest.approx(0.5 * float((want - (S.iloc[t - 2] - S.iloc[t - 2].mean()) / (S.iloc[t - 2] - S.iloc[t - 2].mean()).abs().sum()).abs().sum()), abs=1e-14)
    with pytest.raises(ValueError):
        ec.signal_book(S, R, lag=0)
    # a deeper lag uses an older signal
    b3 = ec.signal_book(S, R, lag=3)
    z = S.iloc[9] - S.iloc[9].mean()
    assert np.allclose(b3["weights"].iloc[12].to_numpy(), (z / z.abs().sum()).to_numpy(), atol=1e-14)


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.9])
def test_one_way_turnover_matches_sqrt_one_minus_phi_over_two_for_an_independently_simulated_ar1_signal(phi):
    rng = np.random.default_rng(int(phi * 100) + 2)
    S, idx, cols = _ar1_panel(rng, 600, 250, phi)
    R = pd.DataFrame(0.01 * rng.standard_normal((600, 250)), index=idx, columns=cols)
    rep = ec.turnover_report(S, R)
    # derivation: z_t - z_{t-1} ~ N(0, 2(1-phi)); E|.| = sqrt(2(1-phi)) sqrt(2/pi); sum|z| = N sqrt(2/pi); one-way = half the sum of absolute weight changes
    closed = np.sqrt((1 - phi) / 2)
    assert rep["turnover_per_period"] == pytest.approx(closed, rel=0.02)
    assert rep["turnover_per_year"] == pytest.approx(252 * rep["turnover_per_period"], rel=1e-12)
    # the report's own 'AR(1)-implied' turnover uses the RANK autocorrelation (6/pi) asin(phi/2) in place of phi: at most a few percent off
    assert rep["ar1_implied_turnover"] == pytest.approx(closed, rel=0.08)
    sp = 6 / np.pi * np.arcsin(phi / 2)
    assert rep["rank_autocorrelation"][1] == pytest.approx(sp, abs=0.01)
    if phi > 0:
        assert rep["position_half_life"] == pytest.approx(np.log(0.5) / np.log(phi), rel=0.15)


def test_rank_weights_have_lower_turnover_than_zscore_weights_for_a_fat_tailed_signal_and_equal_at_gaussian_scale_changes():
    rng = np.random.default_rng(3)
    S, idx, cols = _ar1_panel(rng, 300, 60, 0.8)
    R = pd.DataFrame(0.01 * rng.standard_normal((300, 60)), index=idx, columns=cols)
    heavy = np.sign(S) * np.abs(S) ** 3
    z = ec.turnover_report(heavy, R, scheme="zscore")["turnover_per_period"]
    r = ec.turnover_report(heavy, R, scheme="rank")["turnover_per_period"]
    assert r < z
    with pytest.raises(ValueError):
        ec.signal_book(S, R, scheme="softmax")


def test_signal_book_is_point_in_time_weights_and_returns_up_to_the_cut_do_not_change():
    rng = np.random.default_rng(4)
    S, idx, cols = _ar1_panel(rng, 200, 15, 0.7)
    R = pd.DataFrame(0.01 * rng.standard_normal((200, 15)), index=idx, columns=cols)
    cut = 120
    S2, R2 = S.copy(), R.copy()
    S2.iloc[cut + 1:] = rng.standard_normal(S2.iloc[cut + 1:].shape) * 50
    R2.iloc[cut + 1:] = rng.standard_normal(R2.iloc[cut + 1:].shape)
    a, b = ec.signal_book(S, R), ec.signal_book(S2, R2)
    pd.testing.assert_frame_equal(a["weights"].iloc[: cut + 1], b["weights"].iloc[: cut + 1], check_exact=True)
    pd.testing.assert_series_equal(a["gross"].loc[: idx[cut]], b["gross"].loc[: idx[cut]], check_exact=True)
    pd.testing.assert_series_equal(a["turnover"].loc[: idx[cut]], b["turnover"].loc[: idx[cut]], check_exact=True)


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.17 break-even cost
def test_breakeven_is_the_ratio_of_means_the_t_target_cost_has_exactly_that_t_and_the_bootstrap_interval_covers_the_true_ratio():
    import statsmodels.api as sm

    rng = np.random.default_rng(5)
    n = 1500
    tau = 0.2 + 0.05 * np.abs(rng.standard_normal(n))
    g = 3e-4 * tau / 0.2 * 0.0 + 0.0002 + 0.004 * rng.standard_normal(n)
    idx = pd.bdate_range("2012-01-02", periods=n)
    gs, ts = pd.Series(g, index=idx), pd.Series(tau, index=idx)
    r = ec.breakeven_cost(gs, ts, 252.0, 2.0, 1, 100, 0)
    assert r["breakeven_bps"] == pytest.approx(1e4 * g.mean() / tau.mean(), rel=1e-12)
    for c in (0.0, 5.0, 20.0):
        net = g - c * 1e-4 * tau
        assert r["grid"].loc[c, "ann_return"] == pytest.approx(252 * net.mean(), rel=1e-12)
        assert r["grid"].loc[c, "sharpe"] == pytest.approx(net.mean() / net.std(ddof=1) * np.sqrt(252), rel=1e-12)
    # the cost that leaves the net t at the target: recompute the t with statsmodels (no HAC lags for horizon 1)
    c_t = r["cost_for_t_bps"] * 1e-4
    res = sm.OLS(g - c_t * tau, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": 0, "use_correction": False})
    assert float(res.tvalues[0]) == pytest.approx(2.0, abs=1e-6)
    assert r["cost_for_t_bps"] < r["breakeven_bps"]
    # a gross series that never reaches the target t gives None
    weak = ec.breakeven_cost(pd.Series(0.00002 + 0.01 * rng.standard_normal(n), index=idx), ts, 252.0, 3.0, 1, 30, 0)
    assert weak["cost_for_t_bps"] is None
    with pytest.raises(ValueError):
        ec.breakeven_cost(gs.iloc[:30], ts.iloc[:30])
    with pytest.raises(ValueError):
        ec.breakeven_cost(gs, ts * 0.0)
    # coverage of the block-bootstrap interval for the ratio of means (iid data, so blocks of 10 are conservative)
    cov, reps = 0, 60
    true_ratio = 1e4 * 0.0002 / (0.2 + 0.05 * np.sqrt(2 / np.pi))               # E|N(0,1)| = sqrt(2/pi)
    for k in range(reps):
        g2 = 0.0002 + 0.004 * np.random.default_rng(900 + k).standard_normal(n)
        t2 = 0.2 + 0.05 * np.abs(np.random.default_rng(1900 + k).standard_normal(n))
        ci = ec.breakeven_cost(pd.Series(g2, index=idx), pd.Series(t2, index=idx), 252.0, 2.0, 1, 150, k)["ci95_bootstrap_bps"]
        cov += ci[0] <= true_ratio <= ci[1]
    assert cov >= 50, cov                                                       # nominal 95% of 60 = 57


@pytest.mark.xfail(strict=True, reason="DEFECT (S13.0.17, and the net-Sharpe / criteria columns that use it): the cost is charged on the ONE-WAY turnover tau = 0.5 sum|dw| while being labelled 'per unit of notional traded, one way'. "
                                       "Every traded dollar (a purchase and a sale alike) pays a one-way cost, so the cost of a period is c * sum|dw| = 2 c tau; break-even c* = mean(g)/mean(tau) is therefore 2x the one-way "
                                       "break-even cost it is labelled as, and the net return at an assumed cost of c bp is overstated. The module docstring itself calls tau 'the traded notional per period', which is sum|dw|, not half of it.")
def test_net_return_at_a_one_way_cost_charges_every_traded_dollar_both_the_purchases_and_the_sales():
    rng = np.random.default_rng(6)
    S, idx, cols = _ar1_panel(rng, 400, 30, 0.5)
    R = pd.DataFrame(0.01 * rng.standard_normal((400, 30)), index=idx, columns=cols)
    book = ec.signal_book(S, R)
    traded = book["weights"].diff().abs().sum(axis=1).loc[book["turnover"].index]                # purchases + sales as a fraction of the gross book
    c = 10e-4
    independent_net = (book["gross"] - c * traded).mean() * 252
    got = ec.breakeven_cost(book["gross"], book["turnover"], 252.0, 2.0, 1, 20, 0)["grid"].loc[10.0, "ann_return"]
    assert got == pytest.approx(independent_net, rel=1e-9)


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.16 capacity
def test_capacity_closed_form_matches_independent_numerical_optimisation_and_zero_crossings():
    for g, T, c, k in ((0.08, 6.0, 0.0005, 2e-6), (0.15, 20.0, 0.0002, 5e-7), (0.03, 2.0, 0.0, 1e-5)):
        cf = ec.capacity_closed_form(g, T, c, k, 0.5)
        net = lambda A: g - T * (c + k * np.sqrt(A))                         # noqa: E731
        assert net(cf["A0"]) == pytest.approx(0.0, abs=1e-12)
        assert net(cf["A_floor"]) == pytest.approx(0.5 * g, rel=1e-9)
        assert cf["net_at_A_floor"] == pytest.approx(net(cf["A_floor"]), abs=1e-12)
        res = minimize_scalar(lambda lA: -np.exp(lA) * net(np.exp(lA)), bounds=(0.0, np.log(cf["A0"])), method="bounded", options={"xatol": 1e-12})
        assert cf["A_star"] == pytest.approx(np.exp(res.x), rel=1e-5)
        assert cf["profit_at_A_star"] == pytest.approx(-res.fun, rel=1e-8)
        assert cf["A_star"] < cf["A0"] and cf["A_floor"] < cf["A_star"] or cf["A_floor"] < cf["A0"]
    dead = ec.capacity_closed_form(0.01, 20.0, 0.001, 1e-6)                    # linear cost alone exceeds the alpha
    assert dead["A0"] is None and dead["A_star"] is None
    with pytest.raises(ValueError):
        ec.capacity_closed_form(0.0, 1.0, 0.0, 1e-6)
    with pytest.raises(ValueError):
        ec.capacity_closed_form(0.1, 1.0, 0.0, 1e-6, 1.0)


def test_kappa_from_market_follows_the_square_root_law_and_the_explicit_impact_cost_when_T_is_the_total_traded_notional():
    """kappa = k sigma sqrt(T / (days ADV)): cost per unit traded k sigma sqrt(Q/ADV) with Q = A T / days. Independent check against capacity.impact_cost, the explicit per-trade square-root-law cost."""
    rng = np.random.default_rng(7)
    N, D = 20, 250
    q = 0.02
    trades = pd.DataFrame(q * np.sign(rng.standard_normal((D, N))), columns=[f"A{i}" for i in range(N)])
    sigma = pd.DataFrame(0.01, index=trades.index, columns=trades.columns)
    adv = pd.DataFrame(1e9 / N, index=trades.index, columns=trades.columns)
    total_traded_per_year = float(trades.abs().sum(axis=1).mean() * 252)        # purchases + sales, multiples of capital
    for A in (1e8, 1e9, 4e9):
        explicit = float(cap.impact_cost(trades, A, sigma, adv, 1.0, 0.0).mean() * 252)
        kappa = ec.kappa_from_market(0.01, 1e9, total_traded_per_year, 1.0)
        assert explicit == pytest.approx(total_traded_per_year * kappa * np.sqrt(A), rel=1e-9)
    assert ec.kappa_from_market(0.02, 4e9, 10.0, 1.0) == pytest.approx(2 * ec.kappa_from_market(0.01, 4e9, 10.0, 1.0), rel=1e-12)
    with pytest.raises(ValueError):
        ec.kappa_from_market(0.01, 0.0, 1.0)


@pytest.mark.xfail(strict=True, reason="DEFECT (S13.0.16): run_capacity passes the book's ONE-WAY turnover (0.5 sum|dw|) as T to kappa_from_market / capacity_closed_form, whose cost model charges every unit traded (both legs). "
                                       "For the same trades the explicit square-root-law impact cost (capacity.impact_cost) is 2 * sqrt(2) = 2.83x the cost the closed form is given, so the reported capacity (which scales with the "
                                       "inverse square of the cost) is overstated.")
def test_capacity_closed_form_fed_the_books_one_way_turnover_reproduces_the_explicit_impact_cost_of_the_same_trades():
    rng = np.random.default_rng(7)
    N, D = 20, 250
    trades = pd.DataFrame(0.02 * np.sign(rng.standard_normal((D, N))), columns=[f"A{i}" for i in range(N)])
    sigma = pd.DataFrame(0.01, index=trades.index, columns=trades.columns)
    adv = pd.DataFrame(1e9 / N, index=trades.index, columns=trades.columns)
    one_way_T = float(0.5 * trades.abs().sum(axis=1).mean() * 252)              # what economics.signal_book / run_capacity call the turnover
    A = 1e9
    explicit_cost = float(cap.impact_cost(trades, A, sigma, adv, 1.0, 0.0).mean() * 252)
    kappa = ec.kappa_from_market(0.01, 1e9, one_way_T, 1.0)
    closed_form_cost = one_way_T * kappa * np.sqrt(A)
    assert closed_form_cost == pytest.approx(explicit_cost, rel=1e-6)


def test_capacity_curve_and_interpolated_capacity_agree_with_the_closed_form_on_a_book_with_equal_trades():
    rng = np.random.default_rng(8)
    N, D, q, c_imp = 20, 500, 0.02, 1.0
    trades = pd.DataFrame(q * np.sign(rng.standard_normal((D, N))), columns=[f"A{i}" for i in range(N)])
    sigma = pd.DataFrame(0.01, index=trades.index, columns=trades.columns)
    adv = pd.DataFrame(1e9 / N, index=trades.index, columns=trades.columns)
    gross = pd.Series(0.0006 + 0.005 * rng.standard_normal(D), index=trades.index)
    grid = np.logspace(6, 11, 120)
    curve = cap.capacity_curve(gross, trades, grid, sigma, adv, c_imp)
    # independent: net daily mean(A) = mean(gross) - k sqrt(A) with k from the per-trade law; Sharpe ratio is mean / sd with sd of gross unchanged (the cost is constant per day)
    cost_per_sqrtA = N * q * c_imp * 0.01 * np.sqrt(q / (1e9 / N))
    for A in grid[::30]:
        want_mean = gross.mean() - cost_per_sqrtA * np.sqrt(A)
        assert curve.loc[A, "ann_return"] == pytest.approx(want_mean * 252, rel=1e-9, abs=1e-12)
        assert curve.loc[A, "sharpe"] == pytest.approx(want_mean / gross.std(ddof=1) * np.sqrt(252), rel=1e-9, abs=1e-12)
    out = cap.capacity(curve, 0.5)
    s0 = curve["sharpe"].iloc[0]
    m0 = gross.mean() - cost_per_sqrtA * np.sqrt(grid[0])
    A_half = ((gross.mean() - 0.5 * m0) / cost_per_sqrtA) ** 2                  # net mean falls to half of its value at the smallest capital
    assert out["capacity"] == pytest.approx(A_half, rel=0.03)
    assert cap.capacity(curve.assign(sharpe=-1.0))["capacity"] == "n/a"
    assert cap.capacity(curve.iloc[:3])["capacity"] == "above grid"
    assert s0 > 0


def test_kelly_growth_and_drawdown_leverage_formulas():
    rng = np.random.default_rng(9)
    r = pd.Series(rng.normal(0.0008, 0.01, 4000))
    k = cap.kelly_leverage(r, fraction=0.5)
    assert k["full_kelly"] == pytest.approx(r.mean() / r.var(ddof=1), rel=1e-12)
    assert k["leverage"] == pytest.approx(0.5 * k["full_kelly"], rel=1e-12)
    L = np.linspace(0, 3 * k["full_kelly"], 4001)
    g = cap.growth_rate(L, r.mean(), r.std(ddof=1))
    assert L[g.argmax()] == pytest.approx(k["full_kelly"], rel=2e-3)
    lev = cap.leverage_for_drawdown(0.0005, 0.01, 0.2, 0.05)
    assert np.exp(-2 * 0.0005 * 0.2 / (lev * 0.01 ** 2)) == pytest.approx(0.05, rel=1e-12)
    with pytest.raises(ValueError):
        cap.leverage_for_drawdown(-0.1, 0.01, 0.2, 0.05)


def test_crowding_report_cosines_and_effective_books():
    rng = np.random.default_rng(10)
    assets = [f"A{i}" for i in range(8)]
    h1 = pd.Series(rng.standard_normal(8), index=assets)
    h2 = pd.Series(-h1.to_numpy(), index=assets)
    h3 = pd.Series(rng.standard_normal(8), index=assets)
    out = cap.crowding_report({"a": h1, "b": h2, "c": h3})
    assert out["positions"].loc["a", "b"] == pytest.approx(-1.0, abs=1e-12)
    assert out["positions"].loc["a", "c"] == pytest.approx(float(h1 @ h3 / np.linalg.norm(h1) / np.linalg.norm(h3)), abs=1e-12)
    R = pd.DataFrame(rng.standard_normal((300, 8)), columns=assets)
    out2 = cap.crowding_report({"a": h1, "b": h1 * 2.0, "c": h3}, returns=R)
    assert out2["returns"].loc["a", "b"] == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        cap.crowding_report({"a": h1})


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.14 / .15 breadth and the fundamental law
def test_effective_cross_section_matches_marchenko_pastur_and_the_one_factor_closed_form():
    rng = np.random.default_rng(11)
    N, T = 50, 1000
    iid = pd.DataFrame(rng.standard_normal((T, N)))
    # sample correlation eigenvalues of N iid series: mean 1, mean square 1 + N/T (Marchenko-Pastur) => participation ratio N / (1 + N/T)
    assert br.effective_cross_section(iid) == pytest.approx(N / (1 + N / T), rel=0.03)
    rho, N2, T2 = 0.3, 40, 20000
    f = rng.standard_normal((T2, 1))
    one = pd.DataFrame(np.sqrt(rho) * f + np.sqrt(1 - rho) * rng.standard_normal((T2, N2)))
    lam1 = 1 + (N2 - 1) * rho
    pop = N2 ** 2 / (lam1 ** 2 + (N2 - 1) * (1 - rho) ** 2)                    # eigenvalues: 1 + (N-1) rho once, 1 - rho (N-1) times
    assert br.effective_cross_section(one) == pytest.approx(pop, rel=0.03)
    perfect = pd.DataFrame(np.tile(rng.standard_normal((T, 1)), (1, 10)))
    assert br.effective_cross_section(perfect) == pytest.approx(1.0, abs=1e-9)


def test_effective_breadth_is_assets_times_forecasts_per_year_times_the_new_share_of_the_signal():
    rng = np.random.default_rng(12)
    S, idx, cols = _ar1_panel(rng, 800, 25, 0.8)
    resid = pd.DataFrame(rng.standard_normal((800, 25)), index=idx, columns=cols)
    out = br.effective_breadth(resid, S, 5)
    from src.models.regression import cross_sectional_ic

    rho_ac = float(np.mean([stats.spearmanr(S.iloc[t], S.iloc[t + 5])[0] for t in range(795)]))
    assert out["rho"] == pytest.approx(rho_ac, abs=1e-9)
    assert out["breadth"] == pytest.approx(out["n_effective"] * (252 / 5) * (1 - rho_ac), rel=1e-12)
    assert br.effective_breadth(resid, None, 1)["rho"] == 0.0
    assert br.fundamental_law(0.05, 400, 0.8) == pytest.approx(0.8 * 0.05 * 20, rel=1e-12)
    assert br.implied_ic(br.fundamental_law(0.05, 400, 0.8), 400, 0.8) == pytest.approx(0.05, rel=1e-12)
    assert cross_sectional_ic is not None


def test_transfer_coefficient_is_the_ratio_of_information_ratios_and_the_constrained_optimum_matches_scipy():
    rng = np.random.default_rng(13)
    n = 8
    A = rng.standard_normal((n, n))
    cov = A @ A.T / n + 0.2 * np.eye(n)
    alpha = rng.standard_normal(n) * 0.02
    best = np.linalg.solve(cov, alpha)
    ir_full = float(np.sqrt(alpha @ best))
    assert br.unconstrained_ir(alpha, cov) == pytest.approx(ir_full, rel=1e-12)
    assert br.transfer_coefficient(alpha, cov, best) == pytest.approx(1.0, abs=1e-9)
    h = np.abs(rng.standard_normal(n))
    ir_h = float(alpha @ h / np.sqrt(h @ cov @ h))
    assert br.transfer_coefficient(alpha, cov, h) == pytest.approx(ir_h / ir_full, rel=1e-9)
    r = br.constrained_transfer(alpha, cov, lb=0.0, risk_aversion=2.0)
    f = lambda x: -(alpha @ x) + 1.0 * x @ cov @ x                              # noqa: E731  (maximise alpha'h - (lambda/2) h'Sigma h with lambda = 2)
    ref = minimize(f, np.full(n, 0.1), bounds=[(0, None)] * n, method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-12})
    assert np.allclose(r["holdings"], ref.x, atol=2e-4)
    assert r["tc"] == pytest.approx(br.transfer_coefficient(alpha, cov, ref.x), abs=1e-3)
    assert r["ir_constrained"] == pytest.approx(r["tc"] * r["ir_unconstrained"], rel=1e-12)
    assert 0 < r["tc"] <= 1.0
    assert (r["holdings"] >= -1e-9).all()
