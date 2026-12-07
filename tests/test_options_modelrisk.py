"""Calibration stability, pricing-model disagreement, joint scenarios, martingale-optimal-transport bounds, P&L attribution and the pricing validation suite
(MASTER_SPEC S16.0.23 - S16.0.28).

References independent of the code under test: closed-form option values (put-call parity gives a vol-independent scenario P&L), the Black-Scholes PDE (a delta-hedged position's theta + gamma + carry
sum to zero), the identity ``E[(Y - X)^2] = Var Y - Var X`` for every martingale coupling, an explicit martingale coupling (independent lognormal increments) that must lie inside the bounds, and
the known orders of Taylor remainders."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from src.derivatives import calibration as cal
from src.derivatives import levy, pricing_validation as pv
from src.derivatives import modelrisk as mr
from src.derivatives import synthetic as sy
from src.derivatives.greeks import bsm_greeks
from src.derivatives.pricing import bsm_price

HE = levy.Heston(v0=0.04, kappa=2.0, theta=0.05, xi=0.5, rho=-0.7)
MER = levy.Merton(sigma=0.15, lam=0.6, mu_j=-0.08, sigma_j=0.12)
KG = np.linspace(-0.3, 0.3, 11)


# ------------------------------------------------------------------------------------------------------ calibration stability
def test_quotes_from_model_are_the_models_own_volatilities_and_noise_is_seeded():
    q0 = mr.quotes_from_model(MER, 100.0, 0.02, 0.0, [0.25, 0.5, 1.0], KG)
    assert np.allclose(cal.model_ivs(MER, q0), q0.iv, atol=1e-10)
    a = mr.quotes_from_model(MER, 100.0, 0.02, 0.0, [0.25, 0.5], KG, noise=0.003, seed=4)
    b = mr.quotes_from_model(MER, 100.0, 0.02, 0.0, [0.25, 0.5], KG, noise=0.003, seed=4)
    assert np.array_equal(a.iv, b.iv) and np.std(a.iv - mr.quotes_from_model(MER, 100.0, 0.02, 0.0, [0.25, 0.5], KG).iv) == pytest.approx(0.003, rel=0.3)


def test_exact_quotes_recover_the_parameters_and_bootstrap_spread_scales_with_noise():
    q = mr.quotes_from_model(MER, 100.0, 0.02, 0.0, [0.1, 0.25, 0.5, 1.0], KG)
    lo = mr.calibration_stability("merton", q, n_boot=24, noise=0.002, seed=1)
    hi = mr.calibration_stability("merton", q, n_boot=24, noise=0.004, seed=1)
    for k, v in MER.params.items():
        assert lo["base"]["params"][k] == pytest.approx(v, rel=2e-3)
    ratio = [hi["bootstrap"]["sd"][k] / lo["bootstrap"]["sd"][k] for k in lo["param_names"]]
    assert 1.5 < np.median(ratio) < 2.6                                                    # doubling the noise doubles the parameter dispersion (common random numbers)
    assert lo["n_boot_ok"] >= 20
    ex = lo["bootstrap"]["extrapolated_price"]
    assert ex["sd"] > 0 and ex["k"] == 0.3
    # the bootstrap standard deviation and the least-squares standard error describe the same thing: same order of magnitude for well-determined parameters
    noisy = mr.quotes_from_model(MER, 100.0, 0.02, 0.0, [0.1, 0.25, 0.5, 1.0], KG, noise=0.002, seed=2)       # with exact quotes the asymptotic standard error is 0 (zero residual): use noisy ones
    r = mr.calibration_stability("merton", noisy, n_boot=24, seed=3)["bootstrap_over_asymptotic_se"]
    assert sum(1 for v in r.values() if v is not None and 0.4 < v < 2.5) >= 2
    corr = np.array(lo["bootstrap"]["correlation"])
    assert corr.shape == (4, 4) and np.allclose(np.diag(corr), 1.0)


def test_a_single_expiry_pins_heston_less_than_several():
    full = mr.quotes_from_model(HE, 100.0, 0.02, 0.0, [0.1, 0.25, 0.5, 1.0], KG)
    one = mr.quotes_from_model(HE, 100.0, 0.02, 0.0, [0.25], KG)
    cf = cal.calibrate("heston", full, n_starts=1).condition
    c1 = cal.calibrate("heston", one, n_starts=1).condition
    assert np.isfinite(cf) and (not np.isfinite(c1) or c1 > cf)


def test_multi_start_reports_the_spread_of_local_minima():
    q = mr.quotes_from_model(MER, 100.0, 0.02, 0.0, [0.1, 0.25, 0.5], KG)
    r = mr.calibration_stability("merton", q, n_boot=0, n_random_starts=6, seed=2)
    ms = r["multi_start"]
    assert ms["n"] >= 4 and ms["rmse_min"] <= ms["rmse_median"] <= ms["rmse_max"] and 0 < ms["share_within_tolerance_of_best"] <= 1
    assert "bootstrap" not in r
    with pytest.raises(ValueError):
        mr.calibration_stability("merton", q, n_boot=500)


# ------------------------------------------------------------------------------------------------------------- disagreement
@pytest.fixture(scope="module")
def chain():
    m = sy.generate_market(sy.SyntheticMarketSpec(quote_noise=0.001), n_days=8, seed=5)
    return m.chain(m.dates()[-1])


def test_pricing_disagreement_of_a_vanilla_is_small_and_of_a_barrier_is_reported_against_it(chain):
    van = mr.pricing_disagreement(chain, "vanilla", dte=90.0, strike_pct=100.0, models=("merton", "heston", "vg"))
    assert van["n_models"] == 3 and van["range"] >= 0 and van["reserve_half_range"] == pytest.approx(van["range"] / 2)
    assert van["range_share_of_bs"] < 0.08                                                   # all three reprice the same vanilla quotes
    bar = mr.pricing_disagreement(chain, "barrier", dte=90.0, strike_pct=100.0, models=("merton", "heston", "vg"), paths=8000, barrier_kind="down-out", barrier_pct=90.0)
    assert bar["n_models"] == 3 and bar["vanilla_range_share"] is not None and bar["excess_over_vanilla"] is not None
    assert all(np.isfinite(v) for v in bar["prices"].values()) and set(bar["se"]) == set(bar["prices"])
    with pytest.raises(ValueError):
        mr.pricing_disagreement(chain, "vanilla", models=("merton",))


# ----------------------------------------------------------------------------------------------------------------- scenarios
CALL_PUT = [{"K": 100.0, "T": 0.5, "call": True, "qty": 1.0}, {"K": 100.0, "T": 0.5, "call": False, "qty": -1.0}]


def test_put_call_parity_makes_the_scenario_pnl_independent_of_volatility_and_exactly_linear_in_spot():
    r = mr.joint_scenarios(CALL_PUT, 100.0, 0.2, 0.03, 0.01, spot_shocks=(-0.1, 0.0, 0.1), vol_shocks=(-0.05, 0.0, 0.1), rate_shocks=(-0.01, 0.0, 0.01), days=0.0)
    cube = np.array(r["pnl"])
    assert np.allclose(cube, cube[:, :1, :], atol=1e-10)                                      # the same for every volatility shock
    for i, s in enumerate(r["spot_shocks"]):
        for k, dr in enumerate(r["rate_shocks"]):
            expect = (100.0 * (1 + s) * math.exp(-0.01 * 0.5) - 100.0 * math.exp(-(0.03 + dr) * 0.5)) - (100.0 * math.exp(-0.01 * 0.5) - 100.0 * math.exp(-0.03 * 0.5))
            assert cube[i, 0, k] == pytest.approx(expect, abs=1e-9)


def test_scenarios_zero_shock_is_zero_small_shocks_follow_the_greeks_and_the_rules_agree_without_skew():
    legs = [{"K": 100.0, "T": 0.25, "call": True, "qty": -3.0}, {"K": 90.0, "T": 0.25, "call": False, "qty": -2.0}]
    r = mr.joint_scenarios(legs, 100.0, 0.2, 0.02, spot_shocks=(-0.001, 0.0, 0.001), vol_shocks=(-0.001, 0.0, 0.001), rate_shocks=(0.0,), skew=-0.1)
    cube = np.array(r["spot_vol"])
    assert cube[1, 1] == pytest.approx(0.0, abs=1e-12)
    vols = mr.scenario_vols(legs, 100.0, 0.2, 0.0, 100.0, "sticky_strike", -0.1)
    d = sum(l["qty"] * float(bsm_greeks(100.0, l["K"], l["T"], 0.02, 0.0, v, l["call"])["delta"]) for l, v in zip(legs, vols))
    vg = sum(l["qty"] * float(bsm_greeks(100.0, l["K"], l["T"], 0.02, 0.0, v, l["call"])["vega"]) for l, v in zip(legs, vols))
    assert (cube[2, 1] - cube[0, 1]) / 0.2 == pytest.approx(d, rel=2e-3)
    assert (cube[1, 2] - cube[1, 0]) / 0.002 == pytest.approx(vg, rel=2e-3)
    flat = mr.joint_scenarios(legs, 100.0, 0.2, 0.02, spot_shocks=(-0.1, 0.1), vol_shocks=(0.0, 0.05), rate_shocks=(0.0,), skew=0.0, rule="sticky_strike")
    flat2 = mr.joint_scenarios(legs, 100.0, 0.2, 0.02, spot_shocks=(-0.1, 0.1), vol_shocks=(0.0, 0.05), rate_shocks=(0.0,), skew=0.0, rule="sticky_delta")
    assert np.allclose(flat["pnl"], flat2["pnl"], atol=1e-10)                                    # no skew: the two rules coincide
    skew = mr.joint_scenarios(legs, 100.0, 0.2, 0.02, spot_shocks=(-0.1, 0.1), vol_shocks=(0.0,), rate_shocks=(0.0,), skew=-0.15, rule="sticky_delta")
    skew2 = mr.joint_scenarios(legs, 100.0, 0.2, 0.02, spot_shocks=(-0.1, 0.1), vol_shocks=(0.0,), rate_shocks=(0.0,), skew=-0.15, rule="sticky_strike")
    assert not np.allclose(skew["pnl"], skew2["pnl"], atol=1e-6)


def test_joint_monte_carlo_matches_the_normal_quantile_for_a_linear_book_and_shows_gamma_for_a_short_straddle():
    fwd = [{"K": 100.0, "T": 1.0, "call": True, "qty": 10.0}, {"K": 100.0, "T": 1.0, "call": False, "qty": -10.0}]
    mc = {"n": 20000, "horizon_days": 10, "vol_spot": 0.2, "vol_vol": 0.5, "vol_rate": 0.01, "seed": 3, "corr": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    r = mr.joint_scenarios(fwd, 100.0, 0.2, 0.0, 0.0, spot_shocks=(0.0,), vol_shocks=(0.0,), rate_shocks=(0.0,), mc=mc)["monte_carlo"]
    sd = 10.0 * 100.0 * 0.2 * math.sqrt(10 / 365.0)                                             # an (almost) pure forward position, rate sensitivity aside
    assert r["full_revaluation"]["p95"]["var"] == pytest.approx(1.645 * math.hypot(sd, r["greeks"]["rho"] * 0.01 * math.sqrt(10 / 365.0)), rel=0.05)
    assert r["label"].startswith("HYPOTHETICAL") and r["parameters"]["source"] == "hypothetical"
    strad = [{"K": 100.0, "T": 0.1, "call": True, "qty": -10.0}, {"K": 100.0, "T": 0.1, "call": False, "qty": -10.0}]
    s = mr.joint_scenarios(strad, 100.0, 0.2, 0.0, 0.0, spot_shocks=(0.0,), vol_shocks=(0.0,), rate_shocks=(0.0,), mc={**mc, "horizon_days": 20, "corr": [[1, -0.7, 0], [-0.7, 1, 0], [0, 0, 1]]})["monte_carlo"]
    assert s["full_revaluation"]["p99"]["es"] > s["delta_normal"]["p99"]["es"]                  # a short straddle loses more in the tail than its delta-vega approximation says
    assert s["taylor_rmse_vs_full"] < 0.8 * s["delta_normal_rmse_vs_full"]                       # the gamma term repairs part of it (volga and vanna terms, absent from the Taylor line, repair the rest)


def test_joint_scenarios_validation():
    bad_corr = {"n": 500, "corr": [[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]]}                  # not positive semi-definite
    with pytest.raises(ValueError):
        mr.joint_scenarios(CALL_PUT, 100.0, 0.2, 0.0, mc=bad_corr)
    with pytest.raises(ValueError):
        mr.joint_scenarios(CALL_PUT, 100.0, 0.2, 0.0, mc={"n": 10})
    with pytest.raises(ValueError):
        mr.joint_scenarios([], 100.0, 0.2, 0.0)
    with pytest.raises(ValueError):
        mr.joint_scenarios([{"K": -1, "T": 1, "qty": 1}], 100.0, 0.2, 0.0)
    with pytest.raises(ValueError):
        mr.joint_scenarios(CALL_PUT, 100.0, 0.2, 0.0, rule="nonsense")
    with pytest.raises(ValueError):
        mr.joint_scenarios(CALL_PUT, 100.0, 0.2, 0.0, mc={"n": 500, "df": 1.5})


# ---------------------------------------------------------------------------------------------------------------------- MOT
def test_squared_increment_bounds_collapse_to_the_variance_difference():
    r = mr.mot_bounds(lambda x, y: (y - x) ** 2, 0.2, 0.25, 0.2, 1.0, n=41)
    truth = r["variances"][1] - r["variances"][0]                                           # E (Y - X)^2 = Var Y - Var X for ANY martingale coupling
    assert r["lower"]["value"] == pytest.approx(truth, abs=5e-7) and r["upper"]["value"] == pytest.approx(truth, abs=5e-7)
    assert r["variances"][1] - r["variances"][0] == pytest.approx((math.exp(0.04 * 1.0) - math.exp(0.04 * 0.25)), rel=0.03)         # lognormal variances (F = 1)


def test_equal_marginals_force_the_identity_coupling_and_a_payoff_of_one_date_has_a_point_value():
    nodes = np.exp(np.linspace(-1.0, 1.0, 41))
    calls = mr._call_potential(1.0, nodes, 0.25, 0.5)
    calls[0], calls[-1] = 1.0 - nodes[0], 0.0
    m = mr.marginal_from_calls(nodes, mr._convex_minorant(nodes, calls))
    same = mr.mot_bounds(lambda x, y: np.abs(y - x), 0.2, 0.5, 0.2, 1.0, mu1=(nodes, m), mu2=(nodes, m))
    assert same["upper"]["value"] == pytest.approx(0.0, abs=1e-7) and same["lower"]["value"] == pytest.approx(0.0, abs=1e-7)       # the only martingale coupling of a law with itself is X = Y
    with pytest.raises(ValueError):
        mr.mot_bounds(lambda x, y: x, 0.2, 0.5, 0.2, 1.0, mu1=(nodes, m), mu2=(nodes * 1.1, m))                                   # different means: not a martingale pair
    only_y = mr.mot_bounds(lambda x, y: np.maximum(y - 1.0, 0.0), 0.2, 0.25, 0.3, 1.0, n=41)
    exact = float(np.sum(only_y["mu2"] * np.maximum(only_y["y"] - 1.0, 0.0)))
    assert only_y["lower"]["value"] == pytest.approx(exact, abs=5e-8) and only_y["upper"]["value"] == pytest.approx(exact, abs=5e-8)
    assert exact == pytest.approx(float(bsm_price(1.0, 1.0, 1.0, 0.0, 0.0, 0.3, True)), abs=3e-3)       # the discretised marginal prices the vanilla it was built from


def test_forward_start_bounds_contain_the_value_of_an_explicit_martingale_model_and_are_certified_by_duality():
    s1, T1, sp = 0.2, 0.25, 0.25
    T2 = 1.0
    s2 = math.sqrt((s1 ** 2 * T1 + sp ** 2) / T2)                                           # Y = X exp(sp eps - sp^2 / 2) with eps independent: a martingale coupling of the two lognormal marginals
    r = mr.mot_bounds(lambda x, y: np.maximum(y / x - 1.0, 0.0), s1, T1, s2, T2, n=81)
    model = float(bsm_price(1.0, 1.0, 1.0, 0.0, 0.0, sp, True))                              # E (Y/X - 1)^+ = ATM call at volatility sp for one year
    assert r["lower"]["value"] < model < r["upper"]["value"]
    assert r["upper"]["value"] - r["lower"]["value"] > 0.01                                    # the marginals alone leave a wide interval: that is the point of the bound
    for side in ("lower", "upper"):
        assert r[side]["dual_value"] == pytest.approx(r[side]["value"], abs=1e-7)             # strong duality
        assert r[side]["dual_violation"] < 1e-7                                                # the dual solution is a feasible super- (sub-) hedge
        pi = r[side]["coupling"]
        assert np.allclose(pi.sum(axis=1), r["mu1"], atol=1e-9) and np.allclose(pi.sum(axis=0), r["mu2"], atol=1e-9)
        assert np.allclose(pi @ r["y"] - r["x"] * pi.sum(axis=1), 0.0, atol=1e-9)             # the optimal coupling is a martingale
    abs_move = mr.mot_bounds(lambda x, y: np.abs(y / x - 1.0), s1, T1, s2, T2, n=61)
    assert abs_move["lower"]["value"] < 2 * model < abs_move["upper"]["value"]


def test_bounds_tighten_to_a_limit_as_the_grid_is_refined_and_validation():
    f = lambda x, y: np.maximum(y / x - 1.0, 0.0)           # noqa: E731
    a = mr.mot_bounds(f, 0.2, 0.25, 0.28, 1.0, n=41)
    b = mr.mot_bounds(f, 0.2, 0.25, 0.28, 1.0, n=81)
    assert abs(a["upper"]["value"] - b["upper"]["value"]) < 0.01 and abs(a["lower"]["value"] - b["lower"]["value"]) < 0.01
    for kw in (dict(sigma1=0.4, T1=1.0, sigma2=0.2, T2=1.5), dict(sigma1=0.2, T1=1.0, sigma2=0.2, T2=0.5), dict(n=5)):
        args = dict(sigma1=0.2, T1=0.25, sigma2=0.3, T2=1.0, n=21)
        args.update(kw)
        with pytest.raises(ValueError):
            mr.mot_bounds(f, **args)
    with pytest.raises(ValueError):
        mr.mot_bounds(lambda x, y: np.zeros(3), 0.2, 0.25, 0.3, 1.0, n=21)


# -------------------------------------------------------------------------------------------------------------- attribution
LEGS = [{"K": 100.0, "T": 0.25, "call": True, "qty": -1.0}, {"K": 95.0, "T": 0.25, "call": False, "qty": 2.0}]


def test_delta_hedged_position_attribution_obeys_the_black_scholes_pde():
    """With the volatility, rate and spot unchanged and the position delta hedged, theta + gamma-carry + carry sum to zero when the 'gamma' term is evaluated at the PDE's expected squared move."""
    S, K, T, r, q, s = 100.0, 100.0, 0.25, 0.03, 0.01, 0.2
    g = bsm_greeks(S, K, T, r, q, s, True)
    dt = 1.0 / 365.0
    V = float(bsm_price(S, K, T, r, q, s, True))
    shares = -float(g["delta"])
    theta = float(g["theta"]) * dt
    gamma_term = 0.5 * float(g["gamma"]) * (s * S) ** 2 * dt                                    # E[dS^2] = sigma^2 S^2 dt
    carry = shares * q * S * dt - r * dt * (V + shares * S)
    assert theta + gamma_term + carry == pytest.approx(0.0, abs=1e-10)
    # the attribution function reports the same carry and theta
    a = mr.pnl_attribution([{"K": K, "T": T, "call": True, "qty": 1.0}], S, S, r, r, q, 1.0, s, s, shares=shares)
    assert a["components"]["carry"] == pytest.approx(carry, abs=1e-12) and a["components"]["theta"] == pytest.approx(theta, abs=1e-12)


def test_components_sum_to_actual_and_the_residual_is_third_order():
    resid = []
    for sc in (1.0, 0.5, 0.25):
        a = mr.pnl_attribution(LEGS, 100.0, 100.0 * (1 + 0.04 * sc), 0.02, 0.02 + 0.003 * sc, 0.0, 6.0 * sc * sc, [0.2, 0.22], [0.2 + 0.03 * sc, 0.22 + 0.03 * sc], shares=0.4, costs=0.01 * sc)
        assert a["actual"] == pytest.approx(sum(a["components"].values()) + a["unexplained"], abs=1e-12)
        assert a["components"]["costs"] == pytest.approx(-0.01 * sc)
        resid.append(abs(a["unexplained"]))
    assert 5.5 < resid[0] / resid[1] < 11.0 and 5.5 < resid[1] / resid[2] < 11.0                # halving every shock cuts the residual by about 8 (third order)
    big = mr.pnl_attribution(LEGS, 100.0, 104.0, 0.02, 0.023, 0.0, 6.0, [0.2, 0.22], [0.23, 0.25], shares=0.4)
    assert big["residual_share"] < 0.1 and abs(big["components"]["vanna"]) > 0 and abs(big["components"]["volga"]) > 0


def test_each_component_isolated():
    one = [{"K": 100.0, "T": 0.5, "call": True, "qty": 1.0}]
    g = bsm_greeks(100.0, 100.0, 0.5, 0.02, 0.0, 0.2, True)
    spot = mr.pnl_attribution(one, 100.0, 100.5, 0.02, 0.02, 0.0, 0.0, 0.2, 0.2)
    assert spot["components"]["delta"] == pytest.approx(0.5 * float(g["delta"]), rel=1e-12) and spot["components"]["gamma"] == pytest.approx(0.5 * float(g["gamma"]) * 0.25, rel=1e-12)
    assert spot["components"]["vega"] == 0 and spot["components"]["theta"] == 0 and abs(spot["unexplained"]) < 1e-3
    vol = mr.pnl_attribution(one, 100.0, 100.0, 0.02, 0.02, 0.0, 0.0, 0.2, 0.21)
    assert vol["components"]["vega"] == pytest.approx(0.01 * float(g["vega"]), rel=1e-12) and vol["components"]["volga"] == pytest.approx(0.5 * 1e-4 * float(g["volga"]), rel=1e-12)
    rate = mr.pnl_attribution(one, 100.0, 100.0, 0.02, 0.025, 0.0, 0.0, 0.2, 0.2)
    assert rate["components"]["rho"] == pytest.approx(0.005 * float(g["rho"]), rel=1e-12)
    cost = mr.pnl_attribution(one, 100.0, 100.0, 0.02, 0.02, 0.0, 0.0, 0.2, 0.2, costs=0.37)
    assert cost["actual"] == pytest.approx(-0.37) and cost["components"]["costs"] == pytest.approx(-0.37)


def test_attribution_validation():
    for kw in (dict(S0=-1.0), dict(S1=0.0), dict(dt_days=-1.0), dict(sigma0=0.0), dict(dt_days=200.0)):
        args = dict(legs=[{"K": 100.0, "T": 0.25, "call": True, "qty": 1.0}], S0=100.0, S1=101.0, r0=0.02, r1=0.02, q=0.0, dt_days=1.0, sigma0=0.2, sigma1=0.2)
        args.update(kw)
        with pytest.raises(ValueError):
            mr.pnl_attribution(**args)
    with pytest.raises(ValueError):
        mr.pnl_attribution([], 100.0, 100.0, 0.0, 0.0, 0.0, 1.0, 0.2, 0.2)


# --------------------------------------------------------------------------------------------------------- validation suite
def test_the_validation_suite_passes_and_covers_every_group():
    r = pv.run_validation()
    assert r["failed"] == 0, [c["name"] for c in r["checks"] if not c["passed"]]
    assert {"analytical", "no-arbitrage", "limiting", "convergence"} <= set(r["groups"])
    assert r["n"] >= 25 and all(c["group"] in r["groups"] for c in r["checks"])
    only = pv.run_validation(groups=["limiting"])
    assert only["n"] == sum(1 for c in pv.CHECKS.values() if c["group"] == "limiting")


def test_the_suite_can_fail_a_bad_pricer_and_reports_crashes_instead_of_hiding_them():
    assert not pv._row(1.0, 2.0, 0.1)["passed"] and pv._row(1.0, 1.05, 0.1)["passed"]

    @pv.check("_temporary_crash", "analytical", "raises")
    def _boom():
        raise RuntimeError("boom")

    @pv.check("_temporary_wrong", "analytical", "a deliberately wrong price")
    def _wrong():
        return pv._row(float(bsm_price(100.0, 100.0, 1.0, 0.02, 0.0, 0.2, True)) * 1.01, float(bsm_price(100.0, 100.0, 1.0, 0.02, 0.0, 0.2, True)), 1e-6)
    try:
        r = pv.run_validation(names=["_temporary_crash", "_temporary_wrong"])
        assert r["failed"] == 2 and "raised RuntimeError" in r["checks"][0]["note"]
    finally:
        pv.CHECKS.pop("_temporary_crash", None)
        pv.CHECKS.pop("_temporary_wrong", None)


def test_positive_control_diagnostics_would_fail_a_smile_with_arbitrage():
    c = pv.run_validation(names=["surface_diagnostics_have_power"])["checks"][0]
    assert c["passed"] and c["value"] < -0.03
