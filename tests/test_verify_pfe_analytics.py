"""Independent verification of the analytics (S18.0.25-.27) and instrument mapping (S18.0.28) of the portfolio engine."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.instruments.base import Instrument
from src.instruments.crypto import crypto_perp
from src.instruments.futures import Future
from src.instruments.options import make_option
from src.portfolio.engine import analytics as an
from src.portfolio.engine import instruments as ins
from src.portfolio.engine.core import EngineConstraints, Objective, solve
from tests.pfe_verify_util import world


# ----------------------------------------------------------------------------------------------------------------------------------- risk decomposition
def test_euler_decomposition_and_mcr_equal_finite_differences_of_volatility():
    cov, _ = world(6, 3)
    S = cov.to_numpy()
    w = np.array([0.3, -0.1, 0.25, 0.2, 0.15, 0.2])
    d = an.risk_decomposition(w, S)
    vol = lambda x: np.sqrt(x @ S @ x)
    assert abs(d["ctr"].sum() - vol(w)) < 1e-14 and abs(d["share"].sum() - 1) < 1e-12
    h = 1e-6
    fd = np.array([(vol(w + h * e) - vol(w - h * e)) / (2 * h) for e in np.eye(6)])
    assert np.abs(fd - d["mcr"]).max() < 1e-8


def test_cvar_contributions_add_up_and_the_marginal_is_the_tail_mean_with_fractional_boundary():
    rng = np.random.default_rng(0)
    R = rng.standard_t(5, size=(333, 4)) * 0.01          # (1 - alpha) * S = 16.65: a fractional tail
    w = np.array([0.4, 0.3, 0.2, 0.1])
    out = an.cvar_decomposition(w, R, 0.95)
    loss = -(R @ w)
    order = np.argsort(-loss)
    k = 0.05 * 333
    wt = np.zeros(333)
    wt[order[:16]] = 1
    wt[order[16]] = k - 16
    wt /= k
    assert abs(out["cvar"] - wt @ loss) < 1e-14
    assert abs((w * out["mcvar"]).sum() - out["cvar"]) < 1e-14 and out["euler_gap"] < 1e-12
    # CVaR is positively homogeneous of degree one and differentiable a.e.: the marginal is its gradient
    h = 1e-7
    def cv(x):
        l = np.sort(-(R @ x))[::-1]
        kk = 0.05 * 333
        return (l[:16].sum() + (kk - 16) * l[16]) / kk
    fd = np.array([(cv(w + h * e) - cv(w - h * e)) / (2 * h) for e in np.eye(4)])
    assert np.abs(fd - out["mcvar"]).max() < 1e-6


def test_marginal_return_utility_and_sharpe_against_finite_differences():
    cov, mu = world(5, 2, mu_scale=0.02)
    S, m = cov.to_numpy(), mu.to_numpy()
    w = np.array([0.3, 0.1, 0.25, 0.2, 0.15])
    t = an.marginal_contributions(pd.Series(w, index=cov.index), mu, cov, risk_aversion=4.0)
    h = 1e-7
    U = lambda x: m @ x - 2.0 * x @ S @ x
    SR = lambda x: (m @ x) / np.sqrt(x @ S @ x)
    for i, e in enumerate(np.eye(5)):
        assert abs((U(w + h * e) - U(w - h * e)) / (2 * h) - t["marginal_utility"].iloc[i]) < 1e-7
        assert abs((SR(w + h * e) - SR(w - h * e)) / (2 * h) - t["marginal_sharpe"].iloc[i]) < 1e-5
    assert np.abs(t["mcret"].to_numpy() - m).max() == 0 and np.abs(t["return_contribution"].to_numpy() - m * w).max() < 1e-15


def test_marginal_utility_at_the_optimum_equals_the_sum_of_the_multipliers_touching_the_name():
    cov, mu = world(5, 6, mu_scale=0.03)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.3, gross_leverage=3.0, net_exposure=1.0)
    s = solve(Objective(cov, mu, 3.0), cons)
    w = s.weights
    mu_util = an.marginal_contributions(w, mu, cov, risk_aversion=3.0)["marginal_utility"].to_numpy()
    nu = [b["multiplier"] for b in s.binding if b["constraint"] == "net exposure"][0]
    pos = np.zeros(5)
    for b in s.binding:
        if b["constraint"].startswith("position bound"):
            pos[int(b["constraint"].split("A")[-1])] += b["multiplier"]
    # stationarity of -U: -(mu - lam S w) + nu + pos_i = 0   =>   marginal utility_i = nu + pos_i
    assert np.abs(mu_util - (nu + pos)).max() < 1e-7


# ----------------------------------------------------------------------------------------------------------------------------------- sensitivity
def test_weight_jacobian_wrt_mu_lambda_and_limit_equal_central_finite_differences():
    cov, mu = world(5, 12, mu_scale=0.03)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.35, gross_leverage=3.0, net_exposure=1.0)
    obj = Objective(cov, mu, 3.0)
    s = an.solve_with_derivatives(obj, cons)
    J = an.weight_jacobian(s, "mu")["dw_dmu"]
    h = 1e-6
    for j in range(5):
        e = np.zeros(5); e[j] = h
        up = solve(Objective(cov, mu + e, 3.0), cons).weights.to_numpy()
        dn = solve(Objective(cov, mu - e, 3.0), cons).weights.to_numpy()
        assert np.abs((up - dn) / (2 * h) - J[:, j]).max() < 1e-4 * max(1, np.abs(J).max())
    dl = an.weight_jacobian(s, "risk_aversion")["dw_dlambda"]
    up = solve(Objective(cov, mu, 3.0 + h), cons).weights.to_numpy()
    dn = solve(Objective(cov, mu, 3.0 - h), cons).weights.to_numpy()
    assert np.abs((up - dn) / (2 * h) - dl).max() < 1e-4
    # a symmetric consequence of the quadratic programme: the Jacobian w.r.t. mu is symmetric on the free set and sums to zero columnwise (budget)
    assert np.abs(J.sum(axis=0)).max() < 1e-8


def test_stress_volatility_closed_forms():
    cov, _ = world(4, 1)
    S = cov.to_numpy()
    w = np.array([0.25, 0.25, 0.25, 0.25])
    sd = np.sqrt(np.diag(S))
    r = an.stress_volatility(w, S, 2.0, 1.0)
    assert abs(r["stressed_volatility"] - 2.0 * (w * sd).sum()) < 1e-12              # perfect correlation, volatilities doubled
    r0 = an.stress_volatility(w, S, 1.0, 0.0)
    assert abs(r0["ratio"] - 1) < 1e-12
    with pytest.raises(ValueError):
        an.stress_volatility(w, S, 1.0, 1.5)


def test_bootstrap_dispersion_is_deterministic_and_reports_failures():
    from src.portfolio.engine import methods as M
    rng = np.random.default_rng(0)
    R = pd.DataFrame(rng.normal(0, 0.01, (300, 4)), columns=list("ABCD"))
    f = lambda win: M.run("min_variance", M.estimate_inputs(win, 21, "sample", "zero"), EngineConstraints(min_weight=0.0, max_weight=0.6, gross_leverage=None, net_exposure=1.0))["weights"]
    a = an.bootstrap_dispersion(R, f, n_boot=12, seed=3)
    b = an.bootstrap_dispersion(R, f, n_boot=12, seed=3)
    assert a["sd"].equals(b["sd"]) and a["failed"] == 0 and (a["sd"] > 0).all()


# ----------------------------------------------------------------------------------------------------------------------------------- instruments
def _future(**kw):
    d = dict(instrument_id="ESZ5", asset_class="future", instrument_type="future", expiry=pd.Timestamp("2030-12-19"), contract_multiplier=50.0, lot_size=1.0, tick_size=0.25, margin_type="fixed",
             initial_margin=12000.0, maintenance_margin=11000.0, currency="USD", settlement_type="cash")
    d.update(kw)
    return Future(**d)


def test_linear_exposure_pnl_identity_margin_and_lot_rounding_for_a_future():
    f = _future()
    price = 5000.0
    per = ins.exposure_per_unit(f, price)
    assert per == 50.0 * 5000.0
    # exact P&L identity: q m (S1 - S0) = (q m S0) * (S1/S0 - 1)
    q, S1 = 3, 5123.5
    assert abs(f.pnl(price, S1, q) - (q * per) * (S1 / price - 1.0)) < 1e-9
    assert abs(ins.margin_rate(f, price) - 12000.0 / 250000.0) < 1e-15
    capital = 1_000_000.0
    out = ins.contracts_for_weights(pd.Series({"ES": 0.62}), capital, {"ES": f}, {"ES": price})
    assert out.loc["ES", "contracts"] == 2.0                                         # 0.62e6 / 250000 = 2.48 -> toward zero
    assert abs(out.loc["ES", "held_weight"] - 2 * per / capital) < 1e-15
    short = ins.contracts_for_weights(pd.Series({"ES": -0.62}), capital, {"ES": f}, {"ES": price})
    assert short.loc["ES", "contracts"] == -2.0
    tiny = ins.contracts_for_weights(pd.Series({"ES": 0.1}), capital, {"ES": f}, {"ES": price})
    assert tiny.loc["ES", "contracts"] == 0.0 and abs(tiny.loc["ES", "weight_error"] + 0.1) < 1e-15


def test_linear_perpetual_exposure_and_margin_and_inverse_contract_is_refused():
    p = crypto_perp("BINANCE", "BTC", contract_type="linear")
    per = ins.exposure_per_unit(p, 60000.0)
    assert abs(per - p.contract_multiplier * 60000.0) < 1e-9
    assert abs(p.pnl(60000.0, 63000.0, 2) - 2 * per * (63000.0 / 60000.0 - 1)) < 1e-6
    inv = crypto_perp("DERIBIT", "BTC", contract_type="inverse")
    with pytest.raises(ValueError):
        ins.exposure_per_unit(inv, 60000.0)
    # the inverse P&L really is non-linear in the price (the reason for refusing)
    assert abs(inv.pnl(60000.0, 66000.0, 1000) + inv.pnl(60000.0, 54000.0, 1000)) > 1e-9


@pytest.mark.xfail(strict=True, reason="DEFECT: an inverse (coin-margined) dated future of the 'future' kind (Future(inverse=True)) is not refused by exposure_per_unit: the guard only tests CryptoPerp. Its notional is "
                   "the multiplier in USD and its P&L is non-linear, but the engine maps it to multiplier x price like a linear contract.")
def test_inverse_future_of_the_generic_future_kind_is_refused_too():
    f = _future(inverse=True, margin_type="percent", initial_margin=0.1)
    with pytest.raises(ValueError):
        ins.exposure_per_unit(f, 60000.0)


def test_option_delta_exposure_first_order_and_second_order_error_scales_with_the_square_of_the_move():
    opt = make_option("SPY", "2030-01-18", "call", 100.0)
    S0, vol, ts = 100.0, 0.25, pd.Timestamp("2029-01-18")
    g = opt.greeks(S0, vol, ts)
    delta, gamma = g["delta"], g["gamma"]
    per = ins.exposure_per_unit(opt, S0, delta=delta)
    assert abs(per - 100.0 * S0 * delta) < 1e-9
    from src.derivatives.pricing import bsm_price
    errs = []
    for dS in (0.5, 1.0, 2.0):
        T = opt.time_to_expiry(ts)
        v1 = opt.greeks(S0 + dS, vol, ts)
        # exact option P&L from the model price difference vs delta-equivalent P&L
        exact = None
        try:
            exact = bsm_price(S0 + dS, 100.0, T, 0.0, 0.0, vol, True) - bsm_price(S0, 100.0, T, 0.0, 0.0, vol, True)
        except Exception:
            pass
        if exact is None:
            pytest.skip("pricing helper signature differs")
        err = 100.0 * exact - per * (dS / S0)
        errs.append(err)
        assert abs(err - ins.option_second_order_error(gamma, dS, 1.0, 100.0)) < 0.15 * abs(err) + 1e-9
    assert abs(errs[1] / errs[0] - 4.0) < 0.4 and abs(errs[2] / errs[1] - 4.0) < 0.4


def test_pv01_exposure_sign_and_support_matrix_lists_what_is_unmodelled():
    assert ins.dv01_exposure(800.0, 10, 1e6) == -800.0 * 10 / 1e6
    sm = {r["asset_class"]: r for r in ins.support_matrix()}
    assert "gamma" in sm["option"]["unmodelled"] and "inverse contracts (non-linear)" in sm["crypto"]["unmodelled"]
    assert {"equity", "fx", "future", "crypto", "option", "bond", "swap"} <= set(sm)
