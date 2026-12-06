"""Overlap networks, fire-sale amplification, the nonlinear equilibrium, margin spirals and endogenous impact (src/systemic/firesale.py) against first-principles recomputation, closed forms and limiting cases."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.systemic import firesale as fs
from src.systemic.measures import SystemicError


def _book(n=6, m=4, seed=0, lev=(0.10, 0.25), depth=(3000, 6000)):
    rng = np.random.default_rng(seed)
    H = rng.uniform(10, 100, (n, m)) * (rng.random((n, m)) < 0.8) + 1.0
    A = H.sum(axis=1)
    margin = rng.uniform(*lev, n)
    return H, A * (1 - margin), rng.uniform(*depth, m)


# ------------------------------------------------------------------------------------------------------------------------------ overlap
def test_overlap_identical_and_disjoint_portfolios_and_cosine():
    H = np.array([[10.0, 10.0, 0.0], [20.0, 20.0, 0.0], [0.0, 0.0, 5.0]])
    o = fs.overlap_matrices(H)
    assert o["min_overlap"][0, 1] == pytest.approx(1.0) and o["min_overlap"][0, 2] == pytest.approx(0.0) and np.allclose(np.diag(o["min_overlap"]), 1.0)
    assert o["cosine"][0, 1] == pytest.approx(1.0) and o["cosine"][0, 2] == pytest.approx(0.0)
    assert np.allclose(o["min_overlap"], o["min_overlap"].T) and np.allclose(o["cosine"], o["cosine"].T)
    assert o["holder_concentration"][2] == pytest.approx(1.0) and o["holder_concentration"][0] == pytest.approx((1 / 3) ** 2 + (2 / 3) ** 2)
    assert o["asset_coholding"].shape == (3, 3) and o["asset_coholding"][0, 0] == pytest.approx((20 * 0.25 + 40 * 0.25) / 65)           # sum_i A_i w_i0^2 / sum_i A_i


# ------------------------------------------------------------------------------------------------------------------------------ the linear model
def test_the_sale_rule_restores_leverage_and_matches_an_explicit_round_by_round_computation():
    H, debt, D = _book(5, 3, 1)
    r0 = np.array([-0.04, -0.01, 0.0])
    lin = fs.fire_sale_linear(H, debt, D, r0)
    s = fs.system(H, debt, D)
    # first principles, institution by institution
    rho = (s["H"] @ r0) / s["A"]
    sale = s["A"] * (1 + rho) - s["L"] * (s["E"] + s["A"] * rho)
    assert np.allclose(lin["bank_sales_direct"], sale)                                                       # S = -(L-1) A rho
    assert np.allclose((s["A"] * (1 + rho) - sale) / (s["E"] + s["A"] * rho), s["L"])                       # after selling, leverage is restored exactly
    price_impact = -(((sale[:, None] * s["W"]).sum(axis=0)) / D)
    assert np.allclose(lin["first_round"], r0 + price_impact)                                                # r1 = r0 + B r0 equals the explicit price impact of the first round of sales


def test_fixed_point_equals_the_limit_of_the_rounds_and_a_direct_solve():
    H, debt, D = _book(8, 5, 2, depth=(8000, 12000))
    r0 = np.array([-0.03, 0, 0, -0.01, 0])
    lin = fs.fire_sale_linear(H, debt, D, r0)
    assert lin["regime"] == "stable" and lin["spectral_radius"] < 1
    rounds = fs.linear_rounds(lin["B"], r0, 400)
    assert np.allclose(rounds[-1], lin["total"], atol=1e-12) and np.allclose(rounds[1], lin["first_round"])
    gaps = np.linalg.norm(rounds - lin["total"], axis=1)
    assert np.all(np.diff(gaps) <= 1e-15)                                                                    # monotone convergence of a non-negative system
    assert gaps[10] / gaps[9] == pytest.approx(lin["spectral_radius"], rel=0.05)                              # the geometric rate is the spectral radius
    assert np.allclose(lin["total"], np.linalg.solve(np.eye(5) - lin["B"], r0))
    assert np.all(lin["total"] <= r0 + 1e-15)                                                                 # losses only get larger (B >= 0)


def test_B_has_real_nonnegative_eigenvalues_and_the_same_spectrum_as_the_institution_spillover_matrix():
    H, debt, D = _book(7, 4, 3)
    am = fs.amplification_matrix(H, debt, D)
    ev_B = np.sort(np.linalg.eigvals(am["B"]))
    assert np.max(np.abs(ev_B.imag)) < 1e-10 and np.min(ev_B.real) > -1e-10
    ev_T = np.sort(np.linalg.eigvals(am["T"]).real)[::-1]
    assert np.allclose(np.sort(ev_B.real)[::-1], ev_T[:4], atol=1e-10) and np.max(np.abs(ev_T[4:])) < 1e-10      # nonzero eigenvalues coincide
    assert np.all(am["B"] >= 0)


def test_two_symmetric_assets_closed_form():
    """All institutions hold half and half; only asset 1 is shocked. Common mode eigenvalue b = c/(2D) with c = sum (L-1)A; antisymmetric mode 0."""
    n, V, m_, D = 10, 100.0, 0.25, 4000.0
    H = np.full((n, 2), V / 2)
    debt = np.full(n, V * (1 - m_))
    lin = fs.fire_sale_linear(H, debt, [D, D], [-0.04, 0.0])
    c = n * (1 / m_ - 1) * V
    b = c / (2 * D)
    assert lin["spectral_radius"] == pytest.approx(b) and sorted(lin["eigenvalues"])[0] == pytest.approx(0.0, abs=1e-12)
    r = -0.04
    assert lin["total"][0] == pytest.approx(r / 2 / (1 - b) + r / 2) and lin["total"][1] == pytest.approx(r / 2 / (1 - b) - r / 2)


def test_unstable_system_is_flagged_and_has_no_linear_total():
    H, debt, D = _book(6, 3, 4, depth=(200, 300))
    lin = fs.fire_sale_linear(H, debt, D, [-0.02, 0, 0])
    assert lin["spectral_radius"] > 1 and lin["regime"] == "unstable" and np.all(np.isnan(lin["total"]))
    rounds = fs.linear_rounds(lin["B"], [-0.02, 0, 0], 60)
    assert np.linalg.norm(rounds[-1]) > 100 * np.linalg.norm(rounds[1])                                      # the linear rounds diverge


def test_deeper_markets_and_lower_leverage_reduce_amplification():
    H, debt, D = _book(6, 3, 5)
    base = fs.amplification_matrix(H, debt, D)["spectral_radius"]
    assert fs.amplification_matrix(H, debt, 2 * D)["spectral_radius"] == pytest.approx(base / 2)               # B is inversely proportional to depth
    A = H.sum(axis=1)
    assert fs.amplification_matrix(H, A - (A - debt) * 1.5, D)["spectral_radius"] < base                      # more equity, less leverage
    ident = np.eye(3) * 50.0
    # identical-portfolio banks stack up; disjoint banks do not: B = diag(1/D) sum_i (L-1)A_i w_i w_i'
    dis = fs.amplification_matrix(np.kron(np.eye(3), np.ones((1, 1))) * 100, np.full(3, 75.0), [1000.0] * 3)
    assert dis["spectral_radius"] == pytest.approx((4 - 1) * 100 / 1000)


# ------------------------------------------------------------------------------------------------------------------------------ nonlinear equilibrium
@pytest.mark.parametrize("N,V,m_,D,r0", [(10, 100.0, 0.25, 4000.0, -0.05), (20, 50.0, 0.20, 9000.0, -0.10), (5, 300.0, 0.30, 5000.0, -0.02), (40, 100.0, 0.25, 40000.0, -0.10)])
def test_homogeneous_equilibrium_equals_the_closed_form(N, V, m_, D, r0):
    cf = fs.mean_field_price(N, V, m_, D, r0)
    assert cf["exists"] and cf["solvent"] and 0 < cf["price"] < 1 + r0                                  # the closed form assumes solvent holders
    eq = fs.equilibrium_fire_sale(np.full((N, 1), V), np.full(N, V * (1 - m_)), [D], [r0])
    assert eq["status"] == "converged" and eq["prices"][0] == pytest.approx(cf["price"], rel=1e-10)
    lin = fs.fire_sale_linear(np.full((N, 1), V), np.full(N, V * (1 - m_)), [D], [r0])
    assert lin["total"][0] == pytest.approx(r0 / (1 - cf["B"]), rel=1e-10) == pytest.approx(cf["linear_return"], rel=1e-10)


def test_nonlinear_equals_linear_to_second_order_in_the_shock():
    H, debt, D = _book(6, 3, 6, depth=(9000, 15000))
    gaps = []
    for eps in (-0.01, -0.005, -0.0025):
        r0 = np.array([eps, 0, 0])
        lin = fs.fire_sale_linear(H, debt, D, r0)
        eq = fs.equilibrium_fire_sale(H, debt, D, r0)
        gaps.append(np.max(np.abs(eq["returns"] - lin["total"])))
    assert gaps[0] / gaps[1] == pytest.approx(4.0, rel=0.15) and gaps[1] / gaps[2] == pytest.approx(4.0, rel=0.15)   # the difference is O(r0^2)


def test_solvency_threshold_is_where_the_solvent_clearing_price_reaches_the_insolvency_price():
    N, V, m_, r0 = 10, 100.0, 0.25, -0.02
    th = fs.solvency_threshold(m_, r0)
    Bstar = th["B_star"]
    assert Bstar == pytest.approx((0.98 - 0.75) / (0.98 * 0.25)) and Bstar < 1                                  # the nonlinear system breaks BEFORE the linear radius reaches one
    cf = fs.mean_field_price(N, V, m_, N * V * (1 / m_ - 1) / Bstar, r0)
    assert cf["price"] == pytest.approx(1 - m_, rel=1e-12)                                                      # at B* the price is exactly the insolvency price
    H, debt = np.full((N, 1), V), np.full(N, V * (1 - m_))
    ok = fs.equilibrium_fire_sale(H, debt, [N * V * 3 / (Bstar * 0.98)], [r0])
    broken = fs.equilibrium_fire_sale(H, debt, [N * V * 3 / (Bstar * 1.02)], [r0])
    assert ok["status"] == "converged" and ok["n_defaulted"] == 0 and ok["prices"][0] > 0.75
    assert broken["n_defaulted"] == N and broken["prices"][0] < 0.75
    # the insolvent branch has its own closed form: everyone sells everything, P = P^s / (1 + P^s N V / D)
    Dd = N * V * 3 / (Bstar * 1.02)
    assert broken["prices"][0] == pytest.approx(0.98 / (1 + 0.98 * N * V / Dd), rel=1e-9)
    assert fs.critical_depth(N, V, m_) == pytest.approx(N * V * 3) and not fs.mean_field_price(N, V, m_, N * V * 3 * 0.98, r0)["exists"]
    assert fs.solvency_threshold(0.25, -0.30)["shock_alone_insolvent"]


def test_funding_channel_margins_rising_with_the_drop_amplify_and_can_destabilise():
    H, debt, D = _book(6, 3, 7, depth=(12000, 18000))
    r0 = [-0.03, 0, 0]
    base = fs.equilibrium_fire_sale(H, debt, D, r0)
    same = fs.equilibrium_fire_sale(H, debt, D, r0, margin_sensitivity=0.0)
    assert np.allclose(base["prices"], same["prices"], atol=0, rtol=0)
    m1 = fs.equilibrium_fire_sale(H, debt, D, r0, margin_sensitivity=0.5)
    m2 = fs.equilibrium_fire_sale(H, debt, D, r0, margin_sensitivity=2.0)
    assert m1["prices"][0] < base["prices"][0] and m2["prices"][0] < m1["prices"][0]                           # more margin sensitivity, a deeper fall
    assert fs.fire_sale_linear(H, debt, D, r0)["regime"] == "stable"                                          # stable in the constant-margin model ...
    big = fs.equilibrium_fire_sale(H, debt, D, r0, margin_sensitivity=60.0)
    assert big["prices"][0] < m2["prices"][0] < m1["prices"][0] < base["prices"][0]                           # ... and ever deeper as margins respond more strongly to the same stable system


def test_one_sided_selling_a_positive_shock_does_not_trigger_sales_and_an_unlevered_position_is_refused():
    H, debt, D = _book(4, 2, 8)
    eq = fs.equilibrium_fire_sale(H, debt, D, [0.05, 0.0])
    assert eq["sold_by_asset"].sum() == pytest.approx(0.0, abs=1e-9) and np.allclose(eq["returns"], [0.05, 0.0])
    with pytest.raises(SystemicError):
        fs.equilibrium_fire_sale(H, H.sum(axis=1) * 1.01, D, [-0.01, 0])                                       # debt above assets: insolvent at the start


def test_equilibrium_is_deterministic_and_order_of_institutions_does_not_matter():
    H, debt, D = _book(7, 3, 9)
    a = fs.equilibrium_fire_sale(H, debt, D, [-0.04, 0, 0])
    perm = np.random.default_rng(1).permutation(7)
    b = fs.equilibrium_fire_sale(H[perm], debt[perm], D, [-0.04, 0, 0])
    assert np.allclose(a["prices"], b["prices"], atol=1e-11)


# ------------------------------------------------------------------------------------------------------------------------------ margin spiral
def test_margin_spiral_path_converges_to_the_closed_form_when_stable_and_collapses_when_not():
    s = fs.margin_spiral(10, 100.0, 0.25, 4000.0, -0.05, rounds=200)
    cf = fs.mean_field_price(10, 100.0, 0.25, 4000.0, -0.05)
    assert s["stable_linear"] and s["path"][-1] == pytest.approx(cf["price"], rel=1e-9) and s["equilibrium_price"] == pytest.approx(cf["price"], rel=1e-10)
    assert np.all(np.diff(s["path"]) <= 1e-15) and s["path"][0] == pytest.approx(0.95)                       # prices fall round after round, never rise
    assert s["amplification"] == pytest.approx((1 - cf["price"]) / 0.05)
    bad = fs.margin_spiral(10, 100.0, 0.25, 2800.0, -0.05, rounds=100)
    assert not bad["stable_linear"] and bad["n_defaulted"] == 1                                                # B = 1.07 > 1: no solvent clearing price
    assert bad["equilibrium_price"] == pytest.approx(0.95 / (1 + 0.95 * 10 * 100.0 / 2800.0), rel=1e-9)         # the insolvent branch: everybody sells everything


def test_spiral_rate_is_B_the_error_shrinks_geometrically_with_ratio_near_B_times_price():
    s = fs.margin_spiral(10, 100.0, 0.25, 4000.0, -0.01, rounds=60)
    eq = s["equilibrium_price"]
    err = np.abs(s["path"] - eq)
    ratios = err[11:20] / err[10:19]
    assert np.allclose(ratios, ratios[0], rtol=1e-6) and ratios[0] == pytest.approx(0.75 * 0.99, rel=1e-6)    # the map is linear in P: the contraction factor is B P^s


# ------------------------------------------------------------------------------------------------------------------------------ endogenous impact
def test_endogenous_impact_closed_form_satisfies_the_fixed_point_equation_and_matches_iteration():
    B0, phi = 0.5, 2.0
    for x0 in (0.0, 0.01, 0.03, 0.05, 0.06):
        r = fs.endogenous_impact_single(B0, phi, x0)
        x = r["drop"]
        assert r["exists"] and x == pytest.approx(x0 + B0 * (1 + phi * x) * x, rel=1e-12, abs=1e-15)
        it = fs.endogenous_impact_system([[B0]], [x0], phi)
        assert it["status"] == "converged" and it["drop"][0] == pytest.approx(x, abs=1e-10)
        assert x >= r["linear_drop"] - 1e-15                                                                    # endogeneity makes it worse than the linear model
    assert fs.endogenous_impact_single(B0, 0.0, 0.05)["drop"] == pytest.approx(0.05 / 0.5)


def test_endogenous_impact_has_a_tipping_point_at_the_discriminant():
    B0, phi = 0.5, 2.0
    crit = fs.endogenous_impact_single(B0, phi, 0.0)["critical_shock"]
    assert crit == pytest.approx((1 - B0) ** 2 / (4 * B0 * phi)) == pytest.approx(0.0625)
    below, above = fs.endogenous_impact_single(B0, phi, crit * 0.999), fs.endogenous_impact_single(B0, phi, crit * 1.001)
    assert below["exists"] and not above["exists"] and np.isnan(above["drop"])
    assert fs.endogenous_impact_system([[B0]], [crit * 1.01], phi)["status"] == "diverged"                      # the iteration confirms: no finite fixed point past the tipping shock
    assert fs.endogenous_impact_system([[B0]], [crit * 0.9], phi)["status"] == "converged"
    assert below["drop"] == pytest.approx((1 - B0) / (2 * B0 * phi), rel=0.05)                                  # at the tipping point the root is (1 - B0)/(2 B0 phi)


def test_sqrt_impact_closed_form_and_iteration():
    k, x0 = 0.2, 0.05
    r = fs.endogenous_impact_sqrt(k, x0)
    x = r["drop"]
    assert x == pytest.approx(x0 + k * math.sqrt(x), rel=1e-12)
    y = x0
    for _ in range(2000):
        y = x0 + k * math.sqrt(y)
    assert y == pytest.approx(x, rel=1e-12) and x > x0


def test_multi_asset_endogenous_system_reduces_to_the_linear_one_when_phi_is_zero():
    B = np.array([[0.2, 0.1], [0.1, 0.3]])
    x0 = np.array([0.02, 0.0])
    it = fs.endogenous_impact_system(B, x0, 0.0)
    assert np.allclose(it["drop"], np.linalg.solve(np.eye(2) - B, x0), atol=1e-10)
    it2 = fs.endogenous_impact_system(B, x0, 3.0)
    assert np.all(it2["drop"] >= it["drop"] - 1e-12)


# ------------------------------------------------------------------------------------------------------------------------------ induced covariance
def test_induced_covariance_formula_psd_and_monte_carlo():
    B = np.array([[0.3, 0.2, 0.0], [0.2, 0.3, 0.1], [0.0, 0.1, 0.2]])
    s0 = np.diag([1e-4, 2e-4, 1.5e-4])
    r = fs.induced_covariance(B, s0)
    M = np.linalg.inv(np.eye(3) - B)
    assert np.allclose(r["cov"], M @ s0 @ M.T) and np.linalg.eigvalsh(r["cov"]).min() > 0
    assert np.allclose(r["corr_before"], np.eye(3)) and r["corr"][0, 1] > 0.1                                   # uncorrelated fundamentals become correlated through common selling
    rng = np.random.default_rng(1)
    z = rng.multivariate_normal(np.zeros(3), s0, 400_000) @ M.T
    assert np.allclose(np.cov(z.T), r["cov"], rtol=0.03, atol=2e-6)
    assert np.allclose(fs.induced_covariance(np.zeros((3, 3)), s0)["cov"], s0)                                # no amplification, no change
    with pytest.raises(SystemicError):
        fs.induced_covariance(np.array([[1.2, 0], [0, 0.1]]), np.eye(2))


@pytest.mark.parametrize("bad", [dict(holdings=[[1.0, -1.0]], debt=[1.0], depth=[1, 1]), dict(holdings=[[1.0, np.nan]], debt=[0.5], depth=[1, 1]), dict(holdings=[[0.0, 0.0]], debt=[0.0], depth=[1, 1]), dict(holdings=[[1.0, 1.0]], debt=[0.5], depth=[1, 0]),
                                 dict(holdings=[[1.0, 1.0]], debt=[0.5, 1], depth=[1, 1])])
def test_invalid_systems_are_refused(bad):
    with pytest.raises(SystemicError):
        fs.fire_sale_linear(bad["holdings"], bad["debt"], bad["depth"], [-0.01, 0.0])
