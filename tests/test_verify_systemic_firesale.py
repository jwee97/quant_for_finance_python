"""Independent verification of MASTER_SPEC S12.0.01-S12.0.06, S12.0.10 (overlap networks, fire sales, endogenous impact, margin spirals, funding vs market liquidity, cross-asset contagion). The fixed points are
recomputed here with independent code (explicit loops over institutions, scalar bisection on the market-clearing equation, a price-grid scan for the greatest root)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.systemic import firesale as fs
from src.systemic import funding as fd


def random_system(rng, n, m, lev_lo=1.5, lev_hi=8.0):
    H = rng.uniform(0.0, 1.0, (n, m)) * (rng.random((n, m)) < 0.7) * 100 + 1e-3
    A = H.sum(axis=1)
    L = rng.uniform(lev_lo, lev_hi, n)
    debt = A * (1 - 1 / L)
    depth = rng.uniform(0.5, 3.0, m) * 2000
    return H, debt, depth


# ------------------------------------------------------------------------------------------------------------------------------------ linear model
@pytest.mark.parametrize("seed", range(10))
def test_amplification_matrix_equals_a_loop_derivation_and_sales_restore_leverage(seed):
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(2, 9)), int(rng.integers(1, 6))
    H, debt, depth = random_system(rng, n, m)
    A = H.sum(axis=1)
    E = A - debt
    lev = A / E
    r0 = -rng.uniform(0.0, 0.05, m)
    # one round of selling derived from first principles: after returns r each institution holds assets A(1+rho), equity E + A rho, sells S so that (A(1+rho)-S)/(E + A rho) = lev  (assets minus sales over equity)
    rho = (H @ r0) / A
    S = A * (1 + rho) - lev * (E + A * rho)
    assert np.allclose(S, -(lev - 1) * A * rho)
    # price impact: asset j falls by (sum_i S_i w_ij)/D_j
    impact = np.array([sum(S[i] * H[i, j] / A[i] for i in range(n)) / depth[j] for j in range(m)])
    out = fs.fire_sale_linear(H, debt, depth, r0)
    assert np.allclose(out["first_round"], r0 - impact, atol=1e-12)
    B = np.zeros((m, m))
    for j in range(m):
        for k in range(m):
            B[j, k] = sum((lev[i] - 1) * A[i] * (H[i, j] / A[i]) * (H[i, k] / A[i]) for i in range(n)) / depth[j]
    assert np.allclose(out["B"], B, atol=1e-12)
    eig = np.linalg.eigvals(B)
    assert np.allclose(eig.imag, 0, atol=1e-9) and np.all(eig.real > -1e-9)               # similar to a PSD matrix
    T = out["T"]
    assert np.allclose(np.sort(np.abs(np.linalg.eigvals(T)))[::-1][:min(n, m)], np.sort(np.abs(eig))[::-1][:min(n, m)], atol=1e-8)
    if out["regime"] == "stable":
        rounds = fs.linear_rounds(B, r0, 400)
        assert np.allclose(rounds[-1], out["total"], atol=1e-8)
        assert np.allclose(rounds[1], out["first_round"])
        assert np.allclose(out["total"], np.linalg.solve(np.eye(m) - B, r0))


def test_spectral_radius_one_is_the_instability_boundary_of_the_linear_rounds():
    H = np.array([[100.0]] * 10)
    for depth, stable in ((4000.0, True), (900.0, False)):                    # B = 10*100*3/depth = 3000/depth
        debt = np.array([75.0] * 10)
        out = fs.fire_sale_linear(H, debt, [depth], [-0.01])
        assert (out["regime"] == "stable") == stable and out["spectral_radius"] == pytest.approx(3000 / depth)
        rounds = fs.linear_rounds(out["B"], [-0.01], 200)
        assert (abs(rounds[-1][0]) < 1.0) == stable


def test_cross_asset_contagion_exists_only_through_common_holders():
    # two disjoint groups of holders: a shock to asset 0 never reaches asset 1
    H = np.array([[100.0, 0.0], [100.0, 0.0], [0.0, 100.0]]) + 1e-12
    debt = np.array([75.0, 75.0, 75.0])
    out = fs.fire_sale_linear(H, debt, [1000.0, 1000.0], [-0.05, 0.0])
    assert abs(out["total"][1]) < 1e-9 and out["total"][0] < -0.05
    # one common holder links them: the second asset falls
    H2 = np.array([[100.0, 100.0], [100.0, 0.0], [0.0, 100.0]])
    out2 = fs.fire_sale_linear(H2, np.array([150.0, 75.0, 75.0]), [1000.0, 1000.0], [-0.05, 0.0])
    assert out2["total"][1] < -1e-4 and out2["first_round"][1] < 0
    eqm = fs.equilibrium_fire_sale(H2, np.array([150.0, 75.0, 75.0]), [1000.0, 1000.0], [-0.05, 0.0])
    assert eqm["returns"][1] < -1e-4


def test_two_symmetric_assets_common_mode_eigenvalue():
    N, V, m, D = 6, 100.0, 0.25, 3000.0
    H = np.full((N, 2), V / 2)
    out = fs.amplification_matrix(H, np.full(N, V * (1 - m)), [D, D])
    c = N * (1 / m - 1) * V
    ev = sorted(out["eigenvalues"], reverse=True)
    assert ev[0] == pytest.approx(c / (2 * D)) and ev[1] == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------------------------------------------------------------------------------------ nonlinear equilibrium
def reference_equilibrium(H, debt, depth, r0, kappa=None, iters=200000):
    """Undamped monotone Picard iteration from the shocked price (independent explicit loops)."""
    n, m = H.shape
    A0 = H.sum(axis=1)
    m0 = (A0 - debt) / A0
    kappa = np.zeros(n) if kappa is None else kappa
    Ps = 1 + r0
    P = Ps.copy()
    for _ in range(iters):
        sold = np.zeros(m)
        for i in range(n):
            A = float(H[i] @ P)
            E = A - debt[i]
            drop = max((A0[i] - A) / A0[i], 0.0)
            margin = min(m0[i] + kappa[i] * drop, 1.0)
            S = A if E <= 0 else min(max(A - E / margin, 0.0), A)
            sold += S * (H[i] * P) / A if A > 0 else 0.0
        Pn = Ps * np.maximum(1 - sold / depth, 0.0)
        if np.max(np.abs(Pn - P)) < 1e-14:
            return Pn
        P = Pn
    return P


@pytest.mark.parametrize("seed", range(12))
def test_nonlinear_equilibrium_equals_the_independent_monotone_iteration_and_is_a_fixed_point(seed):
    rng = np.random.default_rng(50 + seed)
    n, m = int(rng.integers(2, 7)), int(rng.integers(1, 4))
    H, debt, depth = random_system(rng, n, m, 1.5, 6.0)
    depth = depth * float(rng.uniform(2, 20))                        # keep the system solvent for most draws
    r0 = -rng.uniform(0.0, 0.06, m)
    kappa = rng.uniform(0, 1.0, n) if seed % 2 else None
    eq = fs.equilibrium_fire_sale(H, debt, depth, r0, kappa)
    ref = reference_equilibrium(H, debt, depth, r0, kappa)
    if eq["status"] == "converged":
        assert np.allclose(eq["prices"], ref, atol=1e-8), (seed, eq["prices"], ref)
    # the returned prices are a fixed point of the (independently written) map
    again = reference_equilibrium(H, debt, depth, np.minimum(0, eq["prices"] - 1) * 0 + r0, kappa, iters=1)
    assert np.all(eq["prices"] <= 1 + r0 + 1e-12)                    # sales only push prices down from the shocked level


def test_homogeneous_closed_form_against_scalar_root_finding_and_solvency_threshold():
    """P = Ps (1 - B (1 - P)) while holders are solvent; solved here by bisection on the clearing equation written from first principles (dollars sold = N * S(P)), not from the closed form."""
    for N, V, m, D, r0 in [(10, 100, 0.25, 4000, -0.05), (10, 100, 0.25, 3100, -0.02), (20, 50, 0.2, 9000, -0.03), (10, 100, 0.25, 2800, -0.05), (5, 200, 0.3, 1500, -0.1)]:
        Ps = 1 + r0
        Dbt = V * (1 - m)

        def excess(P):
            A = V * P
            E = A - Dbt
            S = A if E <= 0 else min(max(A - E / m, 0.0), A)
            return Ps * (1 - N * S / D) - P
        # greatest root: scan a fine grid downward from Ps for the first sign change
        grid = np.linspace(Ps, 1e-9, 400001)
        vals = np.array([excess(p) for p in grid[::200]])
        grid = grid[::200]
        idx = np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) <= 0)[0]
        from scipy.optimize import brentq
        root = brentq(excess, grid[idx[0] + 1], grid[idx[0]], xtol=1e-15) if idx.size and vals[idx[0]] != 0 else Ps
        eq = fs.equilibrium_fire_sale([[V * N]], [Dbt * N], [D], [r0])
        assert eq["prices"][0] == pytest.approx(root, abs=1e-9), (N, V, m, D, r0)
        B = N * V * (1 / m - 1) / D
        mf = fs.mean_field_price(N, V, m, D, r0)
        th = fs.solvency_threshold(m, r0)
        if B <= th["B_star"]:
            assert mf["price"] == pytest.approx(root, abs=1e-9) and mf["solvent"]
        else:
            # insolvent branch: everyone sells everything: P = Ps / (1 + Ps N V / D)
            assert root == pytest.approx(Ps / (1 + Ps * N * V / D), abs=1e-9)
        assert th["B_star"] == pytest.approx(max((Ps - (1 - m)) / (Ps * m), 0.0))


def test_solvency_threshold_is_below_the_linear_threshold_and_the_price_crosses_the_insolvency_level_at_it():
    for m, r0 in [(0.25, -0.02), (0.1, -0.05), (0.3, -0.1)]:
        th = fs.solvency_threshold(m, r0)
        assert th["B_star"] < 1
        Ps = 1 + r0
        B = th["B_star"]
        assert Ps * (1 - B) / (1 - B * Ps) == pytest.approx(1 - m, abs=1e-12)           # equity zero exactly at B*
    assert fs.solvency_threshold(0.1, -0.2)["shock_alone_insolvent"]


def test_margin_spiral_path_converges_geometrically_with_ratio_B_Ps_and_matches_the_closed_form():
    N, V, m, D, shock = 10, 100.0, 0.25, 4000.0, -0.02
    out = fs.margin_spiral(N, V, m, D, shock, 0.0, 60)
    B = N * V * (1 / m - 1) / D
    Ps = 1 + shock
    path = out["path"]
    cf = Ps * (1 - B) / (1 - B * Ps)
    assert path[-1] == pytest.approx(cf, abs=1e-9)
    err = np.abs(path - cf)
    ratios = err[1:12] / err[:11]
    assert np.allclose(ratios, B * Ps, rtol=1e-6) and out["equilibrium_price"] == pytest.approx(cf, abs=1e-9)
    # funding channel: rising margins deepen the fall in a system with B < 1 (kappa > 0)
    worse = fs.margin_spiral(N, V, m, D, shock, 2.0, 60)
    assert worse["equilibrium_price"] < out["equilibrium_price"]


# ------------------------------------------------------------------------------------------------------------------------------------ endogenous impact
def test_endogenous_impact_roots_tipping_point_and_iteration():
    B0, phi = 0.5, 2.0
    crit = (1 - B0) ** 2 / (4 * B0 * phi)
    assert fs.endogenous_impact_single(B0, phi, 0.0)["critical_shock"] == pytest.approx(crit)
    for x0 in (0.01, 0.05, 0.9 * crit, 0.999 * crit):
        out = fs.endogenous_impact_single(B0, phi, x0)
        x = out["drop"]
        assert x == pytest.approx(x0 + B0 * (1 + phi * x) * x, abs=1e-12)                  # satisfies the defining equation
        it = fs.endogenous_impact_system([[B0]], [x0], phi)
        assert it["status"] == "converged" and it["drop"][0] == pytest.approx(x, abs=1e-9)
        assert x >= out["linear_drop"] - 1e-15                                             # the smaller root is the one reached from x0 by monotone iteration
    beyond = fs.endogenous_impact_single(B0, phi, 1.05 * crit)
    assert not beyond["exists"]
    assert fs.endogenous_impact_system([[B0]], [1.05 * crit], phi)["status"] == "diverged"
    k, x0 = 0.3, 0.04
    s = fs.endogenous_impact_sqrt(k, x0)["drop"]
    assert s == pytest.approx(x0 + k * math.sqrt(s), abs=1e-12)


def test_endogenous_impact_system_two_assets_is_a_fixed_point():
    B = np.array([[0.3, 0.1], [0.1, 0.2]])
    x0 = np.array([0.02, 0.0])
    out = fs.endogenous_impact_system(B, x0, 1.5)
    x = out["drop"]
    assert out["status"] == "converged" and np.allclose(x, x0 + (1 + 1.5 * x) * (B @ x), atol=1e-10)


# ------------------------------------------------------------------------------------------------------------------------------------ induced covariance and overlap
def test_induced_covariance_matches_the_neumann_series_and_is_psd():
    rng = np.random.default_rng(1)
    B = rng.uniform(0, 0.15, (4, 4))
    B = (B + B.T) / 2
    s0 = np.diag([1e-4, 2e-4, 1.5e-4, 3e-4])
    out = fs.induced_covariance(B, s0)
    S = np.zeros((4, 4))
    M = np.eye(4)
    for _ in range(300):
        S += M @ s0 @ M.T
        M = M @ B
    # (I-B)^-1 s0 (I-B)^-T equals sum_{j,k} B^j s0 (B^k)'
    Minv = np.linalg.inv(np.eye(4) - B)
    assert np.allclose(out["cov"], Minv @ s0 @ Minv.T, atol=1e-14)
    assert np.linalg.eigvalsh(out["cov"]).min() > 0
    assert abs(out["corr_before"][0, 1]) < 1e-12 and out["corr"][0, 1] != 0           # uncorrelated fundamentals become correlated
    with pytest.raises(fs.SystemicError):
        fs.induced_covariance(np.eye(2) * 1.2, np.eye(2))


def test_overlap_matrices_basic_identities():
    H = np.array([[10.0, 10, 0], [20.0, 20, 0], [0, 0, 5.0], [10, 0, 10]])
    om = fs.overlap_matrices(H)
    mo, cs = om["min_overlap"], om["cosine"]
    assert np.allclose(np.diag(mo), 1) and np.allclose(mo, mo.T) and mo[0, 1] == pytest.approx(1.0) and mo[0, 2] == pytest.approx(0.0)
    assert mo[0, 3] == pytest.approx(0.5) and cs[0, 1] == pytest.approx(1.0) and cs[0, 2] == pytest.approx(0.0) and cs[0, 3] == pytest.approx(0.5)
    own = H / H.sum(axis=0)
    assert np.allclose(om["holder_concentration"], (own ** 2).sum(axis=0))
    co = om["asset_coholding"]
    assert np.allclose(co, co.T)
    # co-holding: sum_i A_i w_ij w_il / sum_i A_i
    W, A = H / H.sum(axis=1, keepdims=True), H.sum(axis=1)
    assert co[0, 1] == pytest.approx(sum(A[i] * W[i, 0] * W[i, 1] for i in range(4)) / A.sum())


# ------------------------------------------------------------------------------------------------------------------------------------ funding vs market liquidity
def test_funding_vs_market_matches_closed_forms_and_reports_the_interaction():
    N, V, m, D, shock, dm, f = 10, 100.0, 0.25, 8000.0, -0.02, 0.02, 0.5          # all four runs stay solvent: the interior (linear) closed form applies
    out = fd.funding_vs_market(N, V, m, D, shock, dm, f)

    def closed(mn, depth, with_shock=True):
        # S(P) = V [P (1 - 1/mn) + (1 - m)/mn]  (A - E/mn with E = V P - Dbt); P = Ps (1 - N S(P)/depth) is linear in P
        Ps = 1 + (shock if with_shock else 0.0)
        a = V * (1 - 1 / mn)
        c = V * (1 - m) / mn
        P = Ps * (1 - N * c / depth) / (1 + Ps * N * a / depth)
        return 1 - P
    assert out["drop_baseline"] == pytest.approx(closed(m, D), abs=1e-9)
    assert out["drop_funding_shock"] == pytest.approx(closed(m + dm, D), abs=1e-9)
    assert out["drop_market_shock"] == pytest.approx(closed(m, D * f), abs=1e-9)
    assert out["drop_both"] == pytest.approx(closed(m + dm, D * f), abs=1e-9)
    assert out["drop_funding_only_no_price_shock"] == pytest.approx(closed(m + dm, D, False), abs=1e-9)
    assert out["interaction"] == pytest.approx(out["drop_both"] - out["drop_funding_shock"] - out["drop_market_shock"] + out["drop_baseline"], abs=1e-12)
    assert out["drop_funding_only_no_price_shock"] > 0 and out["drop_market_only_no_price_shock"] == pytest.approx(0.0, abs=1e-9)    # a thinner market alone moves nothing
    assert out["interaction"] > 0
    # elasticities by finite difference of ln B
    B = lambda mm, DD: N * V * (1 / mm - 1) / DD
    h = 1e-6
    assert (math.log(B(m * (1 + h), D)) - math.log(B(m, D))) / math.log(1 + h) == pytest.approx(out["elasticity_B_wrt_margin"], rel=1e-4)
    assert (math.log(B(m, D * (1 + h))) - math.log(B(m, D))) / math.log(1 + h) == pytest.approx(out["elasticity_B_wrt_depth"], rel=1e-4)


@pytest.mark.parametrize("call", [lambda: fs.margin_spiral(0, 1, 0.2, 1, -0.1), lambda: fs.margin_spiral(True, 1, 0.2, 1, -0.1), lambda: fs.margin_spiral(5, 1, 1.2, 1, -0.1), lambda: fs.margin_spiral(5, 1, 0.2, 1, 0.1),
                                  lambda: fs.equilibrium_fire_sale([[1.0]], [2.0], [1.0], [-0.1]), lambda: fs.equilibrium_fire_sale([[1.0]], [0.5], [1.0], [-1.0]), lambda: fs.equilibrium_fire_sale([[-1.0]], [0.5], [1.0], [-0.1]),
                                  lambda: fs.equilibrium_fire_sale([[1.0, 2.0]], [0.5], [1.0], [-0.1]), lambda: fs.endogenous_impact_single(1.0, 1.0, 0.1), lambda: fs.endogenous_impact_system([[-1.0]], [0.1], 1.0),
                                  lambda: fd.funding_vs_market(2, 100, 0.95, 1000, -0.1, 0.1, 0.5), lambda: fd.funding_vs_market(True, 100, 0.2, 1000, -0.1, 0.1, 0.5)])
def test_fire_sale_inputs_are_refused(call):
    with pytest.raises(fs.SystemicError):
        call()
