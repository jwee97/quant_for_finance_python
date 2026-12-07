"""Independent verification of the model-risk rows of MASTER_SPEC section 16 (calibration stability, pricing-model disagreement, joint spot-volatility-rates scenarios, martingale optimal transport bounds,
P&L attribution).

References derived here: Black-Scholes prices and every Greek written out from the formulas; a full-revaluation scenario cube and a correlated Monte Carlo written independently (own sampler, own seeds, bootstrap
standard errors for the quantiles); the martingale-optimal-transport linear programme solved through an independently written DUAL programme and, for a tiny discrete problem, by brute-force sweep of the one-dimensional
coupling polytope; the attribution identity and its scaling with the shock size by own Taylor terms. Defects are pinned with strict xfail."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.stats import norm

from src.derivatives import levy, modelrisk, synthetic as sy


# ----------------------------------------------------------------------------------------------------------------------------------- Black-Scholes and Greeks by hand
def bs(S, K, T, r, q, s, call=True):
    S = np.asarray(S, float)
    d1 = (np.log(S / K) + (r - q + 0.5 * s * s) * T) / (s * np.sqrt(T))
    d2 = d1 - s * np.sqrt(T)
    if call:
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def all_greeks(S, K, T, r, q, s, call=True):
    sq = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * s * s) * T) / (s * sq)
    d2 = d1 - s * sq
    pdf = norm.pdf(d1)
    eq, er = math.exp(-q * T), math.exp(-r * T)
    sg = 1.0 if call else -1.0
    g = {"delta": eq * norm.cdf(d1) if call else -eq * norm.cdf(-d1), "gamma": eq * pdf / (S * s * sq), "vega": S * eq * pdf * sq,
         "theta": -S * eq * pdf * s / (2 * sq) - sg * r * K * er * norm.cdf(sg * d2) + sg * q * S * eq * norm.cdf(sg * d1), "rho": sg * K * T * er * norm.cdf(sg * d2),
         "vanna": -eq * pdf * d2 / s}
    g["volga"] = g["vega"] * d1 * d2 / s
    return g


# =============================================================================================================================== S16.0.27 P&L attribution
LEGS = [{"K": 100.0, "T": 0.25, "call": True, "qty": -1.0}, {"K": 95.0, "T": 0.25, "call": False, "qty": 2.0}]


def own_attribution(legs, S0, S1, r0, r1, q, dt_days, s0, s1, shares=0.0, costs=0.0):
    dt = dt_days / 365.0
    comp = dict.fromkeys(("delta", "gamma", "vega", "volga", "vanna", "theta", "rho", "carry", "costs"), 0.0)
    V0 = V1 = 0.0
    for leg, a, b in zip(legs, s0, s1):
        g = all_greeks(S0, leg["K"], leg["T"], r0, q, a, leg["call"])
        n = leg["qty"]
        V0 += n * float(bs(S0, leg["K"], leg["T"], r0, q, a, leg["call"]))
        V1 += n * float(bs(S1, leg["K"], leg["T"] - dt, r1, q, b, leg["call"]))
        dS, dv, dr = S1 - S0, b - a, r1 - r0
        comp["delta"] += n * g["delta"] * dS
        comp["gamma"] += 0.5 * n * g["gamma"] * dS ** 2
        comp["vega"] += n * g["vega"] * dv
        comp["volga"] += 0.5 * n * g["volga"] * dv ** 2
        comp["vanna"] += n * g["vanna"] * dS * dv
        comp["theta"] += n * g["theta"] * dt
        comp["rho"] += n * g["rho"] * dr
    comp["delta"] += shares * (S1 - S0)
    comp["carry"] = shares * q * S0 * dt - r0 * dt * (V0 + shares * S0)
    comp["costs"] = -costs
    actual = (V1 - V0) + shares * (S1 - S0 + q * S0 * dt) - r0 * dt * (V0 + shares * S0) - costs
    return actual, comp


def test_attribution_components_equal_an_independent_computation_and_sum_with_the_residual_to_the_actual_pnl():
    rng = np.random.default_rng(0)
    for _ in range(20):
        legs = [{"K": float(rng.uniform(85, 115)), "T": float(rng.uniform(0.1, 1.0)), "call": bool(rng.integers(0, 2)), "qty": float(rng.uniform(-5, 5))} for _ in range(3)]
        S0, S1 = 100.0, float(100 * np.exp(rng.normal(0, 0.03)))
        r0, r1, q = 0.02, 0.02 + float(rng.normal(0, 0.002)), 0.01
        s0 = [float(rng.uniform(0.15, 0.35)) for _ in legs]
        s1 = [x + float(rng.normal(0, 0.01)) for x in s0]
        dtd, sh, cs = float(rng.uniform(0.5, 5)), float(rng.uniform(-2, 2)), float(rng.uniform(0, 0.5))
        got = modelrisk.pnl_attribution(legs, S0, S1, r0, r1, q, dtd, s0, s1, shares=sh, costs=cs)
        actual, comp = own_attribution(legs, S0, S1, r0, r1, q, dtd, s0, s1, sh, cs)
        assert got["actual"] == pytest.approx(actual, rel=1e-10, abs=1e-12)
        for k, v in comp.items():
            assert got["components"][k] == pytest.approx(v, rel=1e-8, abs=1e-12), k
        assert sum(got["components"].values()) + got["unexplained"] == pytest.approx(got["actual"], abs=1e-12)                       # the identity: nothing is forced
        assert got["explained"] == pytest.approx(sum(comp.values()), rel=1e-9, abs=1e-12)


def test_attribution_of_a_pure_share_position_has_no_residual_and_a_zero_move_has_only_theta_and_carry():
    a = modelrisk.pnl_attribution(LEGS, 100.0, 100.0, 0.02, 0.02, 0.01, 1.0, 0.2, 0.2, shares=0.0)
    assert a["components"]["delta"] == 0 and a["components"]["gamma"] == 0 and a["components"]["vega"] == 0
    assert abs(a["unexplained"]) < 5e-5                                                                       # only a one-day time decay: second order in dt (charm is zero without a move)
    # shares only (zero option quantity is refused by the API, so use a vanishingly small position)
    tiny = [{"K": 100.0, "T": 0.25, "call": True, "qty": 1e-12}]
    b = modelrisk.pnl_attribution(tiny, 100.0, 103.0, 0.02, 0.02, 0.01, 2.0, 0.2, 0.2, shares=5.0)
    dt = 2 / 365.0
    assert b["actual"] == pytest.approx(5.0 * (3.0 + 0.01 * 100.0 * dt) - 0.02 * dt * 5.0 * 100.0, abs=1e-9)
    assert b["unexplained"] == pytest.approx(0.0, abs=1e-9)


def test_attribution_residual_is_third_order_without_a_rate_move_and_the_rate_spot_cross_term_explains_the_slower_scaling():
    """Halving every shock and quartering the time step: terms of order 3 shrink by 8. The documented ratios (6.8, 5.65) are explained in the document by 'charm and vega-theta cross terms', but those are
    third order; the cause is the dS dr cross term (order 2: ratio 4) that the attribution does not carry: with the rate held fixed the ratio is >= 8 (measured 11 and 10)."""
    legs = [{"K": 100.0, "T": 0.25, "call": True, "qty": -1.0}, {"K": 95.0, "T": 0.25, "call": False, "qty": 2.0}]

    def resid(scale, rate_move):
        a = modelrisk.pnl_attribution(legs, 100.0, 100.0 * (1 + 0.04 * scale), 0.02, 0.02 + rate_move * scale, 0.0, 6.0 * scale ** 2, [0.2, 0.22], [0.2 + 0.03 * scale, 0.22 + 0.03 * scale], shares=0.4)
        return a["unexplained"]
    for rate_move, lo, hi in ((0.0, 8.0, 40.0), (0.003, 4.5, 8.0)):          # no rate move: third order or better (ratio >= 8, measured 11 and 10); with the move: pulled down by the order-2 cross term
        ratios = [resid(1.0, rate_move) / resid(0.5, rate_move), resid(0.5, rate_move) / resid(0.25, rate_move)]
        assert all(lo < x < hi for x in ratios), (rate_move, ratios)
    # the rate-dependent part of the residual, exactly: sum_n [ V(S1, T1, s1, r0 + dr) - V(S1, T1, s1, r0) - rho_start dr ] (the rate effect AT THE END STATE minus the linear start-state rho term), and its
    # mixed-difference piece in (S, r), the order-2 term the attribution omits, which is the larger part of it
    base, withr = resid(1.0, 0.0), resid(1.0, 0.003)
    S0, S1, dr, r0 = 100.0, 104.0, 0.003, 0.02
    exact = cross = 0.0
    for leg, s0, s1 in zip(legs, [0.2, 0.22], [0.23, 0.25]):
        T1 = leg["T"] - 6.0 / 365.0
        f = lambda S, r, T=T1, v=s1: float(bs(S, leg["K"], T, r, 0.0, v, leg["call"]))         # noqa: E731
        rho_start = all_greeks(S0, leg["K"], leg["T"], r0, 0.0, s0, leg["call"])["rho"]
        exact += leg["qty"] * (f(S1, r0 + dr) - f(S1, r0) - rho_start * dr)
        cross += leg["qty"] * ((f(S1, r0 + dr) - f(S1, r0)) - (f(S0, r0 + dr) - f(S0, r0)))
    assert (withr - base) == pytest.approx(exact, rel=1e-8, abs=1e-12)
    assert 0.4 < cross / exact < 1.0


def test_attribution_input_validation():
    with pytest.raises(ValueError):
        modelrisk.pnl_attribution(LEGS, 100.0, 101.0, 0.02, 0.02, 0.0, 120.0, 0.2, 0.2)          # leg expires inside the interval
    with pytest.raises(ValueError):
        modelrisk.pnl_attribution(LEGS, 100.0, 101.0, 0.02, 0.02, 0.0, 1.0, 0.0, 0.2)
    with pytest.raises(ValueError):
        modelrisk.pnl_attribution([], 100.0, 101.0, 0.02, 0.02, 0.0, 1.0, 0.2, 0.2)
    with pytest.raises(ValueError):
        modelrisk.pnl_attribution(LEGS, -1.0, 101.0, 0.02, 0.02, 0.0, 1.0, 0.2, 0.2)


# =============================================================================================================================== S16.0.25 joint scenarios
BOOK = [{"K": 100.0, "T": 0.25, "qty": -10.0, "call": True}, {"K": 90.0, "T": 0.25, "qty": -10.0, "call": False}, {"K": 110.0, "T": 0.5, "qty": 4.0, "call": True}]


def own_vols(legs, S0, atm, dsig, S1, rule, skew):
    out = []
    for leg in legs:
        i0 = atm + skew * math.log(leg["K"] / S0)
        out.append(max(i0 + dsig, 1e-3) if rule == "sticky_strike" else max(atm + dsig + skew * math.log(leg["K"] / S1), 1e-3))
    return out


def own_value(legs, S, r, q, vols, tau_shift):
    return sum(leg["qty"] * float(bs(S, leg["K"], max(leg["T"] - tau_shift, 1e-6), r, q, v, leg["call"])) for leg, v in zip(legs, vols))


@pytest.mark.parametrize("rule", ["sticky_strike", "sticky_delta"])
def test_scenario_cube_equals_independent_full_revaluation(rule):
    S0, atm, r, q, skew, days = 100.0, 0.2, 0.02, 0.005, -0.12, 3.0
    ss, vs, rs = (-0.1, -0.02, 0.0, 0.04, 0.1), (-0.05, 0.0, 0.07), (-0.01, 0.0, 0.02)
    res = modelrisk.joint_scenarios(BOOK, S0, atm, r, q, ss, vs, rs, rule, skew, days)
    vols0 = own_vols(BOOK, S0, atm, 0.0, S0, "sticky_strike", skew)
    base = own_value(BOOK, S0, r, q, vols0, 0.0)
    assert res["base_value"] == pytest.approx(base, rel=1e-10)
    cube = np.array(res["pnl"])
    for i, s in enumerate(ss):
        for j, v in enumerate(vs):
            for k, dr in enumerate(rs):
                S1 = S0 * (1 + s)
                ref = own_value(BOOK, S1, r + dr, q, own_vols(BOOK, S0, atm, v, S1, rule, skew), days / 365.0) - base
                assert cube[i, j, k] == pytest.approx(ref, rel=1e-9, abs=1e-9), (i, j, k)
    assert res["worst"] == pytest.approx(cube.min()) and res["best"] == pytest.approx(cube.max())
    assert np.allclose(np.array(res["spot_vol"]), cube[:, :, 1])
    assert np.allclose(np.array(res["spot_rate"]), cube[:, 1, :])


def test_sticky_strike_and_sticky_delta_differ_exactly_through_the_skew_and_agree_with_zero_skew():
    kw = dict(S0=100.0, sigma_atm=0.2, r=0.02, q=0.0, spot_shocks=(-0.1, 0.1), vol_shocks=(0.0,), rate_shocks=(0.0,))
    a = modelrisk.joint_scenarios(BOOK, skew=0.0, rule="sticky_strike", **kw)
    b = modelrisk.joint_scenarios(BOOK, skew=0.0, rule="sticky_delta", **kw)
    assert np.allclose(a["pnl"], b["pnl"], atol=1e-12)
    c = modelrisk.joint_scenarios(BOOK, skew=-0.15, rule="sticky_strike", **kw)
    d = modelrisk.joint_scenarios(BOOK, skew=-0.15, rule="sticky_delta", **kw)
    assert not np.allclose(c["pnl"], d["pnl"], atol=1e-6)


def test_scenario_cube_small_shocks_agree_with_the_taylor_expansion_of_my_own_greeks():
    S0, atm, r, q = 100.0, 0.2, 0.02, 0.0
    skew = 0.0
    legs = [dict(leg) for leg in BOOK]
    res = modelrisk.joint_scenarios(legs, S0, atm, r, q, (-0.004, 0.004), (-0.003, 0.003), (-0.0005, 0.0005), "sticky_strike", skew, 0.0)
    cube = np.array(res["pnl"])
    g = {k: 0.0 for k in ("delta", "gamma", "vega", "rho", "vanna", "volga")}
    for leg in legs:
        gg = all_greeks(S0, leg["K"], leg["T"], r, q, atm, leg["call"])
        for k in g:
            g[k] += leg["qty"] * gg[k]
    for i, s in enumerate((-0.004, 0.004)):
        for j, v in enumerate((-0.003, 0.003)):
            for k, dr in enumerate((-0.0005, 0.0005)):
                dS = S0 * s
                tay = g["delta"] * dS + 0.5 * g["gamma"] * dS ** 2 + g["vega"] * v + g["rho"] * dr + g["vanna"] * dS * v + 0.5 * g["volga"] * v * v
                assert cube[i, j, k] == pytest.approx(tay, abs=0.01 * max(abs(tay), 0.05)), (i, j, k)


def own_joint_mc(legs, S0, atm, r, q, rule, skew, n, h_days, vol_spot, vol_vol, vol_rate, corr, seed):
    rng = np.random.default_rng(seed)
    h = h_days / 365.0
    L = np.linalg.cholesky(np.array(corr))
    z = rng.standard_normal((n, 3)) @ L.T
    sh = z * (np.array([vol_spot, vol_vol, vol_rate]) * math.sqrt(h))
    S1 = S0 * np.exp(sh[:, 0] - 0.5 * (vol_spot * math.sqrt(h)) ** 2)
    vols0 = own_vols(legs, S0, atm, 0.0, S0, "sticky_strike", skew)
    base = own_value(legs, S0, r, q, vols0, 0.0)
    pnl = np.empty(n)
    for i in range(n):
        pnl[i] = own_value(legs, float(S1[i]), r + sh[i, 2], q, own_vols(legs, S0, atm, float(sh[i, 1]), float(S1[i]), rule, skew), h) - base
    g = {k: 0.0 for k in ("delta", "gamma", "vega", "rho", "theta")}
    for leg, v in zip(legs, vols0):
        gg = all_greeks(S0, leg["K"], leg["T"], r, q, v, leg["call"])
        for k in g:
            g[k] += leg["qty"] * gg[k]
    dS = S1 - S0
    taylor = g["delta"] * dS + 0.5 * g["gamma"] * dS ** 2 + g["vega"] * sh[:, 1] + g["rho"] * sh[:, 2] + g["theta"] * h
    lin = g["delta"] * dS + g["vega"] * sh[:, 1] + g["rho"] * sh[:, 2] + g["theta"] * h
    return pnl, taylor, lin


def _var_es(x, a):
    v = np.quantile(x, 1 - a)
    return -v, -x[x <= v].mean()


def test_joint_monte_carlo_matches_an_independent_sampler_for_full_revaluation_taylor_and_delta_normal():
    legs = [{"K": 100.0, "T": 0.25, "qty": -10.0, "call": True}, {"K": 90.0, "T": 0.25, "qty": -10.0, "call": False}]
    corr = [[1, -0.7, 0.1], [-0.7, 1, -0.05], [0.1, -0.05, 1]]
    mc = {"n": 20000, "horizon_days": 20, "vol_spot": 0.2, "vol_vol": 0.5, "vol_rate": 0.01, "seed": 3, "corr": corr, "source": "hypothetical"}
    res = modelrisk.joint_scenarios(legs, 100.0, 0.2, 0.0, 0.0, spot_shocks=(0.0,), vol_shocks=(0.0,), rate_shocks=(0.0,), mc=mc)["monte_carlo"]
    pnl, tay, lin = own_joint_mc(legs, 100.0, 0.2, 0.0, 0.0, "sticky_strike", -0.1, 40000, 20, 0.2, 0.5, 0.01, corr, seed=99)
    rng = np.random.default_rng(0)
    for name, own in (("full_revaluation", pnl), ("taylor_gamma", tay), ("delta_normal", lin)):
        boot = [(_var_es(own[rng.integers(0, len(own), len(own))], 0.95)) for _ in range(60)]
        se_v, se_e = np.std([b[0] for b in boot]), np.std([b[1] for b in boot])
        scale = math.sqrt(1 + 40000 / 20000)
        v95, e95 = _var_es(own, 0.95)
        assert abs(res[name]["p95"]["var"] - v95) < 5 * se_v * scale, (name, res[name]["p95"]["var"], v95, se_v)
        assert abs(res[name]["p95"]["es"] - e95) < 5 * se_e * scale, (name, res[name]["p95"]["es"], e95, se_e)
        assert res[name]["sd"] == pytest.approx(own.std(ddof=1), rel=0.04)
    assert res["taylor_rmse_vs_full"] > 0 and res["delta_normal_rmse_vs_full"] > 0
    assert "HYPOTHETICAL" in res["label"]


def test_the_documented_tail_ordering_for_a_short_atm_straddle_holds_in_an_independent_simulation():
    """Doc: for a short straddle, delta-gamma(-vega) overstates and delta-normal understates the tail relative to full revaluation. Own sampler, own revaluation, 60,000 draws."""
    legs = [{"K": 100.0, "T": 0.1, "call": True, "qty": -10.0}, {"K": 100.0, "T": 0.1, "call": False, "qty": -10.0}]
    corr = [[1, -0.7, 0], [-0.7, 1, 0], [0, 0, 1]]
    pnl, tay, lin = own_joint_mc(legs, 100.0, 0.2, 0.0, 0.0, "sticky_strike", -0.1, 60000, 20, 0.2, 0.5, 0.01, corr, seed=5)
    es99 = [_var_es(x, 0.99)[1] for x in (lin, pnl, tay)]
    assert es99[0] < es99[1] < es99[2], es99
    mc = {"n": 20000, "horizon_days": 20, "vol_spot": 0.2, "vol_vol": 0.5, "vol_rate": 0.01, "seed": 3, "corr": corr, "source": "hypothetical"}
    res = modelrisk.joint_scenarios(legs, 100.0, 0.2, 0.0, 0.0, spot_shocks=(0.0,), vol_shocks=(0.0,), rate_shocks=(0.0,), mc=mc)["monte_carlo"]
    assert res["delta_normal"]["p99"]["es"] < res["full_revaluation"]["p99"]["es"] < res["taylor_gamma"]["p99"]["es"]
    assert res["taylor_rmse_vs_full"] < res["delta_normal_rmse_vs_full"]


def test_joint_scenarios_rejects_bad_correlation_dimensions_and_inputs():
    legs = [{"K": 100.0, "T": 0.25, "qty": -1.0, "call": True}]
    kw = dict(spot_shocks=(0.0,), vol_shocks=(0.0,), rate_shocks=(0.0,))
    base_mc = {"n": 500, "horizon_days": 10, "seed": 1}
    for bad_corr in ([[1, 2, 0], [2, 1, 0], [0, 0, 1]], [[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]], [[1, 0], [0, 1]], [[1, 0.5, 0], [0.4, 1, 0], [0, 0, 1]]):
        with pytest.raises(ValueError):
            modelrisk.joint_scenarios(legs, 100.0, 0.2, 0.01, 0.0, mc={**base_mc, "corr": bad_corr}, **kw)
    with pytest.raises(ValueError):
        modelrisk.joint_scenarios(legs, 100.0, 0.2, 0.01, 0.0, mc={**base_mc, "df": 2.0}, **kw)
    with pytest.raises(ValueError):
        modelrisk.joint_scenarios(legs, 100.0, 0.2, 0.01, 0.0, mc={**base_mc, "n": 10}, **kw)
    with pytest.raises(ValueError):
        modelrisk.joint_scenarios([], 100.0, 0.2, 0.01, 0.0, **kw)
    with pytest.raises(ValueError):
        modelrisk.joint_scenarios([{"K": 100.0, "T": 0.25, "qty": 0.0}], 100.0, 0.2, 0.01, 0.0, **kw)
    with pytest.raises(ValueError):
        modelrisk.scenario_vols(legs, 100.0, 0.2, 0.0, 100.0, "sticky_unknown", -0.1)
    t = modelrisk.joint_scenarios(legs, 100.0, 0.2, 0.01, 0.0, mc={**base_mc, "df": 4.0, "n": 2000}, **kw)["monte_carlo"]
    n = modelrisk.joint_scenarios(legs, 100.0, 0.2, 0.01, 0.0, mc={**base_mc, "n": 2000}, **kw)["monte_carlo"]
    assert t["full_revaluation"]["p99"]["es"] > 0 and n["full_revaluation"]["p99"]["es"] > 0


# =============================================================================================================================== S16.0.26 martingale optimal transport
def _dual_bound(xs, ys, m1, m2, f, sense):
    """Independent dual linear programme: sup { sum_i m1_i psi_i + sum_j m2_j phi_j : psi_i + phi_j + h_i (y_j - x_i) <= f_ij } (lower bound = sup of the sub-hedge), inf of the super-hedge for the upper."""
    nx, ny = len(xs), len(ys)
    A, b = [], []
    for i in range(nx):
        for j in range(ny):
            row = np.zeros(nx + ny + nx)
            row[i], row[nx + j], row[nx + ny + i] = 1.0, 1.0, ys[j] - xs[i]
            A.append(row if sense == "lower" else -row)
            b.append(f[i, j] if sense == "lower" else -f[i, j])
    c = -np.r_[m1, m2, np.zeros(nx)] if sense == "lower" else np.r_[m1, m2, np.zeros(nx)]
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=(None, None), method="highs")
    assert res.status == 0
    return -res.fun if sense == "lower" else res.fun


def test_mot_primal_equals_an_independently_written_dual_program_for_several_payoffs():
    payoffs = {"forward_start_call": lambda x, y: np.maximum(y / x - 1.0, 0.0), "abs_return": lambda x, y: np.abs(y / x - 1.0), "up_down": lambda x, y: np.abs(y - x) * (x > 1.0),
               "sqrt_move": lambda x, y: np.sqrt(np.abs(y - x))}
    for name, fn in payoffs.items():
        r = modelrisk.mot_bounds(fn, 0.2, 0.25, 0.28, 1.0, n=21)
        X, Y = np.meshgrid(r["x"], r["y"], indexing="ij")
        f = fn(X, Y)
        lo = _dual_bound(r["x"], r["y"], r["mu1"], r["mu2"], f, "lower")
        up = _dual_bound(r["x"], r["y"], r["mu1"], r["mu2"], f, "upper")
        assert r["lower"]["value"] == pytest.approx(lo, abs=1e-7), name
        assert r["upper"]["value"] == pytest.approx(up, abs=1e-7), name
        assert r["lower"]["value"] <= r["upper"]["value"] + 1e-12
        assert abs(r["lower"]["dual_value"] - r["lower"]["value"]) < 1e-7 and abs(r["upper"]["dual_value"] - r["upper"]["value"]) < 1e-7
        assert r["lower"]["dual_violation"] < 1e-7 and r["upper"]["dual_violation"] < 1e-7
        # the optimal couplings are feasible: marginals and the martingale constraint
        for side in ("lower", "upper"):
            pi = r[side]["coupling"]
            assert np.allclose(pi.sum(axis=1), r["mu1"], atol=1e-8) and np.allclose(pi.sum(axis=0), r["mu2"], atol=1e-8)
            assert np.allclose(pi @ r["y"], r["x"] * r["mu1"], atol=1e-8) and pi.min() > -1e-10


def test_mot_brute_force_on_a_tiny_problem_with_a_one_dimensional_coupling_polytope():
    """Two atoms for X, three for Y with E[Y|X] = X. The polytope of couplings is one-dimensional: sweep it and compare with the LP bounds for two non-linear payoffs."""
    xs, m1 = np.array([0.8, 1.2]), np.array([0.5, 0.5])
    ys, m2 = np.array([0.5, 1.0, 1.5]), np.array([0.25, 0.5, 0.25])               # mean 1.0; convex order over X
    assert xs @ m1 == pytest.approx(ys @ m2)
    # pi[i, :] = m1_i * conditional law with mean x_i; parametrise the first row's weights (a, b, c): a + b + c = 0.5, 0.5a + b + 1.5c = 0.8 * 0.5 = 0.4; the second row is the remainder
    feasible = []
    for a in np.linspace(0, 0.5, 20001):
        # c from the mean equation: 0.5a + (0.5 - a - c) + 1.5c = 0.4 -> 0.5 - 0.5a + 0.5c = 0.4 -> c = a - 0.2
        c = a - 0.2
        b = 0.5 - a - c
        row1 = np.array([a, b, c])
        row2 = m2 - row1
        if np.all(row1 >= -1e-15) and np.all(row2 >= -1e-15) and abs(row2.sum() - 0.5) < 1e-12 and abs(row2 @ ys - 1.2 * 0.5) < 1e-12:
            feasible.append(np.vstack([row1, row2]))
    assert len(feasible) > 100
    for fn in (lambda x, y: np.maximum(y / x - 1.0, 0.0), lambda x, y: np.sqrt(np.abs(y - x)) * (1 + x)):
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        f = fn(X, Y)
        vals = np.array([(p * f).sum() for p in feasible])
        r = modelrisk.mot_bounds(fn, 0.2, 0.25, 0.3, 1.0, mu1=(xs, m1), mu2=(ys, m2))
        assert r["lower"]["value"] == pytest.approx(vals.min(), abs=2e-4)
        assert r["upper"]["value"] == pytest.approx(vals.max(), abs=2e-4)


def test_mot_exact_identities_payoffs_of_one_date_and_the_squared_increment():
    r = modelrisk.mot_bounds(lambda x, y: np.maximum(y - 1.0, 0.0), 0.2, 0.25, 0.3, 1.0, n=41)             # depends on Y only: bounds collapse to the call on the second marginal
    call_y = float(np.sum(r["mu2"] * np.maximum(r["y"] - 1.0, 0.0)))
    assert r["lower"]["value"] == pytest.approx(call_y, abs=1e-8) and r["upper"]["value"] == pytest.approx(call_y, abs=1e-8)
    assert call_y == pytest.approx(float(bs(1.0, 1.0, 1.0, 0.0, 0.0, 0.3)), abs=3e-3)                 # and the discretised marginal prices the call like Black-Scholes
    r = modelrisk.mot_bounds(lambda x, y: np.maximum(x - 1.1, 0.0), 0.2, 0.25, 0.3, 1.0, n=41)             # depends on X only
    call_x = float(np.sum(r["mu1"] * np.maximum(r["x"] - 1.1, 0.0)))
    assert r["lower"]["value"] == pytest.approx(call_x, abs=1e-8) and r["upper"]["value"] == pytest.approx(call_x, abs=1e-8)
    r = modelrisk.mot_bounds(lambda x, y: (y - x) ** 2, 0.2, 0.25, 0.3, 1.0, n=41)
    vd = r["variances"][1] - r["variances"][0]
    assert r["lower"]["value"] == pytest.approx(vd, abs=1e-8) and r["upper"]["value"] == pytest.approx(vd, abs=1e-8)
    assert r["mean"] == pytest.approx(1.0, abs=1e-10)
    # discretisation of the marginals: the variance of the coarse grid (n = 41, step 0.06 against sd 0.1 of the first law) is 6% too large; refinement converges to the lognormal variances (exact at the limit)
    errs = []
    for n in (41, 81, 161):
        rn = modelrisk.mot_bounds(lambda x, y: (y - x) ** 2, 0.2, 0.25, 0.3, 1.0, n=n)
        errs.append(abs(rn["variances"][0] / (math.exp(0.2 ** 2 * 0.25) - 1) - 1))
        assert rn["variances"][1] == pytest.approx(math.exp(0.3 ** 2) - 1, rel=0.03)
    assert errs[0] > errs[1] > errs[2] and errs[2] < 0.03


def test_mot_bounds_bracket_the_independent_increment_model_and_tighten_to_it_with_the_grid_for_the_forward_start_call():
    s1, T1, sp, T2 = 0.2, 0.25, 0.25, 1.0
    s2 = math.sqrt((s1 ** 2 * T1 + sp ** 2) / T2)
    model = 2 * norm.cdf(sp / 2) - 1                                                                         # E(R - 1)^+, R lognormal with mean 1 and variance of log sp^2
    res = {n: modelrisk.mot_bounds(lambda x, y: np.maximum(y / x - 1.0, 0.0), s1, T1, s2, T2, n=n) for n in (31, 61)}
    for n, r in res.items():
        assert r["lower"]["value"] < model < r["upper"]["value"], n
    assert res[61]["upper"]["value"] - res[61]["lower"]["value"] > 0.02                                   # the bounds are wide: marginals alone say little
    # the lower bound of a payoff that is convex in y for fixed x: Jensen gives E(Y/X - 1)^+ >= (E[Y/X] - 1)^+ = 0, a trivial lower bound that the LP must respect
    assert res[61]["lower"]["value"] > 0.0
    # monotone in the payoff: abs return = 2 * forward start call for a martingale (E[Y/X - 1] = 0), hence its bounds are exactly twice
    a = modelrisk.mot_bounds(lambda x, y: np.abs(y / x - 1.0), s1, T1, s2, T2, n=31)
    assert a["lower"]["value"] == pytest.approx(2 * res[31]["lower"]["value"], abs=1e-6) and a["upper"]["value"] == pytest.approx(2 * res[31]["upper"]["value"], abs=1e-6)


def test_mot_input_validation_and_refusal_to_hide_infeasibility():
    f = lambda x, y: np.maximum(y - x, 0.0)          # noqa: E731
    with pytest.raises(ValueError):                  # second marginal smaller in convex order
        modelrisk.mot_bounds(f, 0.3, 1.0, 0.2, 1.1, n=21)
    for kw in (dict(n=5), dict(n=500), dict(sigma1=-0.1), dict(T2=0.1)):
        args = dict(sigma1=0.2, T1=0.25, sigma2=0.25, T2=1.0, n=21)
        args.update(kw)
        with pytest.raises(ValueError):
            modelrisk.mot_bounds(f, **args)
    with pytest.raises(ValueError):
        modelrisk.mot_bounds(lambda x, y: np.full(x.shape, np.nan), 0.2, 0.25, 0.3, 1.0, n=21)
    nodes = np.linspace(0.5, 1.5, 11)
    m = np.full(11, 1 / 11)
    with pytest.raises(ValueError):                  # different means
        modelrisk.mot_bounds(f, 0.2, 0.5, 0.2, 1.0, mu1=(nodes, m), mu2=(nodes * 1.1, m))


# =============================================================================================================================== S16.0.23 calibration stability
def _merton_quotes(noise, seed):
    true = levy.create("merton", sigma=0.15, lam=0.6, mu_j=-0.08, sigma_j=0.12)
    return true, modelrisk.quotes_from_model(true, 100.0, 0.02, 0.0, [0.1, 0.25, 0.5, 1.0], np.linspace(-0.3, 0.3, 11), noise, seed)


def test_simulated_quotes_are_the_model_implied_volatilities_plus_gaussian_noise_of_the_stated_size():
    true, q0 = _merton_quotes(0.0, 0)
    _, q1 = _merton_quotes(0.003, 0)
    assert len(q0.iv) == len(q1.iv) == 44
    d = q1.iv - q0.iv
    assert d.std() == pytest.approx(0.003, rel=0.25) and abs(d.mean()) < 0.002
    again = _merton_quotes(0.003, 0)[1]
    assert np.array_equal(again.iv, q1.iv)                                                              # reproducible with the seed
    assert np.all(q0.iv > 0.01)


def test_calibration_stability_least_squares_errors_cover_the_truth_and_bootstrap_agrees_with_them():
    zs, ratios = [], []
    for seed in range(5):
        true, q = _merton_quotes(0.002, seed)
        r = modelrisk.calibration_stability("merton", q, n_boot=16, seed=seed)
        for n in r["param_names"]:
            zs.append((r["base"]["params"][n] - true.params[n]) / r["base"]["std_errors"][n])
            ratios.append(r["bootstrap_over_asymptotic_se"][n])
    zs, ratios = np.array(zs), np.array(ratios)
    assert np.all(np.abs(zs) < 4.0) and np.mean(zs ** 2) == pytest.approx(1.0, abs=0.9)               # 20 z-scores: about unit variance
    assert 0.5 < np.median(ratios) < 1.6 and np.all(ratios > 0.25) and np.all(ratios < 3.0)


def test_bootstrap_dispersion_scales_linearly_with_the_noise_and_the_extrapolated_price_is_more_uncertain_than_a_quoted_one():
    _, q = _merton_quotes(0.002, 1)
    lo = modelrisk.calibration_stability("merton", q, n_boot=20, noise=0.001, seed=2)
    hi = modelrisk.calibration_stability("merton", q, n_boot=20, noise=0.004, seed=2)
    for n in lo["param_names"]:
        assert hi["bootstrap"]["sd"][n] / lo["bootstrap"]["sd"][n] == pytest.approx(4.0, rel=0.3), n
    assert hi["bootstrap"]["extrapolated_price"]["sd"] > 2.5 * lo["bootstrap"]["extrapolated_price"]["sd"]
    assert lo["n_boot_ok"] == 20 and 0.0 < lo["bootstrap"]["extrapolated_price"]["relative_sd"] < 1.0
    cond = lo["reading"]["condition"]
    assert math.isfinite(cond) and cond > 1.0
    for bad in (dict(n_boot=201), dict(n_boot=-1), dict(n_random_starts=51)):
        with pytest.raises(ValueError):
            modelrisk.calibration_stability("merton", q, **bad)


def test_multi_start_reports_the_spread_of_final_errors_and_is_reproducible():
    _, q = _merton_quotes(0.002, 1)
    a = modelrisk.calibration_stability("merton", q, n_boot=0, n_random_starts=5, seed=4)
    b = modelrisk.calibration_stability("merton", q, n_boot=0, n_random_starts=5, seed=4)
    ms = a["multi_start"]
    assert ms["rmse_min"] <= ms["rmse_median"] <= ms["rmse_max"] and 0 < ms["share_within_tolerance_of_best"] <= 1
    assert ms == b["multi_start"] and "bootstrap" not in a


# =============================================================================================================================== S16.0.24 pricing disagreement
@pytest.fixture(scope="module")
def chain():
    m = sy.generate_market(sy.SyntheticMarketSpec(quote_noise=0.001), n_days=6, seed=0)
    return m.chain(m.dates()[-1])


def test_pricing_disagreement_summary_identities_and_the_vanilla_is_priced_near_the_market(chain):
    r = modelrisk.pricing_disagreement(chain, "vanilla", ("merton", "heston", "vg"), 90.0, 100.0, 5000, 0)
    p = np.array(list(r["prices"].values()))
    assert r["range"] == pytest.approx(p.max() - p.min(), rel=1e-12) and r["reserve_half_range"] == pytest.approx(0.5 * (p.max() - p.min()), rel=1e-12)
    assert r["n_models"] == 3 and not r["failed"]
    # every calibrated model prices an at-the-money 90-day vanilla within 10% of the Black-Scholes price at the chain's own volatility (a loose, independent sanity bound)
    assert np.all(np.abs(p / r["bs_price"] - 1) < 0.10)
    assert r["range_share_of_bs"] == pytest.approx(r["range"] / r["bs_price"], rel=0.02)


def test_pricing_disagreement_of_a_barrier_reports_the_excess_over_the_vanilla_range_and_refuses_one_model(chain):
    r = modelrisk.pricing_disagreement(chain, "barrier", ("merton", "heston", "vg"), 90.0, 100.0, 5000, 0, barrier_kind="down-out")
    assert r["vanilla_range_share"] is not None and r["excess_over_vanilla"] == pytest.approx(r["range_share_of_bs"] - r["vanilla_range_share"], abs=1e-12)
    assert all(v is not None and v > 0 for v in r["se"].values())                                      # path-dependent: Monte Carlo standard errors reported
    with pytest.raises(ValueError):
        modelrisk.pricing_disagreement(chain, "barrier", ("merton",), 90.0, 100.0, 5000, 0)
    with pytest.raises(ValueError):
        modelrisk.pricing_disagreement(chain, "barrier", ("merton", "vg"), 90.0, 100.0, 100, 0)       # below the option_models path limit
