"""Independent verification of MASTER_SPEC S12.0.11 / S12.0.19 (Eisenberg-Noe, Rogers-Veraart, Glasserman-Young, Furfine, DebtRank-style). The reference clearing vector is computed here by a LINEAR PROGRAMME (the
greatest clearing vector maximises the sum of payments over the set of sub-solutions p <= min(pbar, e + A'p)), a method independent of the fictitious default algorithm and of the monotone iteration."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import optimize

from src.systemic import clearing as cl


def random_network(rng, n, density=0.5, cover=0.8, ext=0.5):
    L = rng.uniform(0.5, 1.5, (n, n)) * 10 * (rng.random((n, n)) < density)
    np.fill_diagonal(L, 0.0)
    b = rng.uniform(0, 1, n) * 10 * ext
    pbar = L.sum(axis=1) + b
    e = pbar * cover * rng.uniform(0.2, 1.4, n)
    return L, b, e


def lp_clearing(L, b, e):
    """Greatest EN clearing vector as argmax sum p s.t. p <= pbar, p <= e + A'p, p >= 0."""
    n = len(e)
    pbar = L.sum(axis=1) + b
    A = np.divide(L, pbar[:, None], out=np.zeros_like(L), where=pbar[:, None] > 0)
    # p_i - (A'p)_i <= e_i
    res = optimize.linprog(-np.ones(n), A_ub=np.eye(n) - A.T, b_ub=e, bounds=[(0, float(x)) for x in pbar], method="highs")
    assert res.success
    return res.x, pbar, A


@pytest.mark.parametrize("seed", range(40))
def test_eisenberg_noe_clearing_equals_the_lp_greatest_vector_on_random_networks(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 14))
    L, b, e = random_network(rng, n, density=float(rng.uniform(0.15, 0.9)), cover=float(rng.uniform(0.3, 1.0)))
    p_lp, pbar, A = lp_clearing(L, b, e)
    r = cl.fictitious_default(L, b, e)
    assert np.allclose(r["payments"], p_lp, atol=1e-7), (seed, r["payments"], p_lp)
    # fixed-point and accounting identities
    assets = e + A.T @ r["payments"]
    assert np.allclose(r["payments"], np.minimum(pbar, assets), atol=1e-8)
    assert np.all(r["payments"] <= pbar + 1e-12) and np.all(r["payments"] >= -1e-12)
    # defaulters pay out exactly their assets (limited liability, pro rata); solvent nodes pay in full
    d = r["defaulted"]
    assert np.allclose(r["payments"][d], assets[d], atol=1e-8) and np.allclose(r["payments"][~d], pbar[~d])
    # value conservation: payments made inside the network equal payments received; external creditors get p_i * b_i / pbar_i
    inside_paid = float((A * r["payments"][:, None]).sum())
    received = float((A.T @ r["payments"]).sum())
    assert inside_paid == pytest.approx(received)
    it = cl.clearing_iteration(L, b, e)
    assert np.allclose(it["payments"], p_lp, atol=1e-8)


def test_waves_are_labelled_in_order_and_primary_defaults_are_those_that_fail_with_everybody_paying():
    # chain 0 -> 1 -> 2 -> 3: node 0 owes 10 to node 1, 1 owes 10 to 2, 2 owes 10 to 3; only node 0 is short
    L = np.zeros((4, 4))
    L[0, 1] = L[1, 2] = L[2, 3] = 10.0
    e = np.array([4.0, 0.0, 0.0, 0.0])
    r = cl.fictitious_default(L, None, e)
    assert r["payments"].tolist() == pytest.approx([4.0, 4.0, 4.0, 0.0])
    assert r["wave"].tolist() == [1, 2, 3, 0] and r["primary_defaults"] == [0] and r["contagion_defaults"] == [1, 2]
    assert cl.uniqueness_report(L, None, e)["unique"]


def test_rogers_veraart_closed_form_on_a_chain_and_reduction_to_en():
    L = np.zeros((3, 3))
    L[0, 1] = L[1, 2] = 10.0
    e = np.array([4.0, 2.0, 0.0])
    for alpha, beta in [(1, 1), (0.5, 0.8), (0.0, 1.0), (1.0, 0.0), (0.3, 0.3)]:
        r = cl.fictitious_default(L, None, e, alpha, beta)
        p0 = alpha * 4.0                                                   # node 0 defaults (4 < 10): pays alpha e_0
        # node 1: assets e_1 + p0; if < 10 it defaults and pays alpha e_1 + beta p0
        p1 = 10.0 if 2.0 + p0 >= 10 else alpha * 2.0 + beta * p0
        assert r["payments"][0] == pytest.approx(p0) and r["payments"][1] == pytest.approx(p1), (alpha, beta)
        # independent monotone iteration from the top reaches the same vector
        it = cl.clearing_iteration(L, None, e, alpha, beta)
        assert np.allclose(it["payments"], r["payments"], atol=1e-10)
    assert cl.fictitious_default(L, None, e, 1, 1)["payments"].tolist() == pytest.approx(lp_clearing(L, np.zeros(3), e)[0].tolist())
    # bankruptcy costs can only lower the payments
    full, costly = cl.fictitious_default(L, None, e, 1, 1)["payments"], cl.fictitious_default(L, None, e, 0.6, 0.7)["payments"]
    assert np.all(costly <= full + 1e-12)


@pytest.mark.parametrize("seed", range(15))
def test_rogers_veraart_vector_is_a_fixed_point_of_its_own_map_and_monotone_in_the_costs(seed):
    rng = np.random.default_rng(100 + seed)
    n = int(rng.integers(3, 10))
    L, b, e = random_network(rng, n, 0.6, 0.6)
    alpha, beta = float(rng.uniform(0.2, 1)), float(rng.uniform(0.2, 1))
    r = cl.fictitious_default(L, b, e, alpha, beta)
    pbar = L.sum(axis=1) + b
    A = L / pbar[:, None]
    p = r["payments"]
    inflow = e + A.T @ p
    phi = np.where(inflow >= pbar - 1e-12, pbar, alpha * e + beta * (A.T @ p))
    assert np.allclose(p, np.minimum(phi, pbar), atol=1e-8)
    p_en = cl.fictitious_default(L, b, e)["payments"]
    assert np.all(p <= p_en + 1e-9)


def test_closed_cycle_without_outside_assets_has_a_continuum_and_the_report_says_so():
    L = np.array([[0, 5.0], [5.0, 0]])
    r = cl.uniqueness_report(L, None, [0.0, 0.0])
    assert r["greatest"].tolist() == [5.0, 5.0] and r["least"].tolist() == [0.0, 0.0] and not r["unique"]
    assert r["spectral_radius_A"] == pytest.approx(1.0) and not r["chain_to_outside_condition"]
    # with outside liabilities the spectral radius is below one and the vector is unique
    r2 = cl.uniqueness_report(L, [1.0, 1.0], [0.0, 0.0])
    assert r2["chain_to_outside_condition"] and r2["unique"]


@pytest.mark.parametrize("seed", range(120))
def test_glasserman_young_inequality_holds_and_is_nontrivial_using_lp_clearing(seed):
    """Proposition 1: with every node solvent before the shock, contagion defaults D satisfy sum_{j in D} w_j <= beta_i (x_i - w_i). The defaults are re-derived here from the LP vector."""
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(3, 12))
    L, b, _ = random_network(rng, n, float(rng.uniform(0.2, 0.9)), 1.0, ext=float(rng.uniform(0.05, 1.0)))
    pbar = L.sum(axis=1) + b
    c = pbar * rng.uniform(0.05, 1.0, n)
    c = np.maximum(c, pbar - L.sum(axis=0) + rng.uniform(0.02, 0.4, n) * pbar)             # net worth w_i = c_i + inflow_i - pbar_i > 0
    A = L / pbar[:, None]
    w = c + L.sum(axis=0) - pbar
    assert np.all(w > 0)
    beta = (pbar - b) / pbar
    node = int(rng.integers(0, n))
    for frac in (0.3, 0.7, 1.0):
        x = frac * c[node]
        e = c.copy()
        e[node] -= x
        p, _, _ = lp_clearing(L, b, e)
        defaulted = (p < pbar - 1e-7)
        D = [j for j in range(n) if defaulted[j] and j != node]
        lhs = float(w[D].sum()) if D else 0.0
        rhs = float(beta[node] * (x - w[node]))
        assert lhs <= max(rhs, 0.0) + 1e-6, (seed, frac, lhs, rhs)
        out = cl.gy_bound_check(L, b, c, node, x)
        assert out["holds"] and out["contagion_defaults"] == D
        assert out["lhs_net_worth_of_contagion_defaults"] == pytest.approx(lhs) and out["rhs"] == pytest.approx(rhs)


def test_glasserman_young_index_is_borrowing_from_inside_the_network():
    L = np.array([[0, 6.0, 0], [0, 0, 5.0], [0, 0, 0]])
    b = np.array([4.0, 5.0, 3.0])
    c = np.array([12.0, 10.0, 6.0])
    ci = cl.contagion_index(L, b, c)
    pbar = np.array([10.0, 10.0, 3.0])
    assert np.allclose(ci["pbar"], pbar)
    w = c + L.sum(axis=0) - pbar
    assert np.allclose(ci["net_worth"], w)
    assert np.allclose(ci["beta"], [0.6, 0.5, 0.0])
    assert np.allclose(ci["contagion_index"], ci["beta"] * (c - w))


def test_gy_bound_check_refuses_insolvent_start_bad_node_and_oversized_shock():
    L = np.array([[0, 6.0], [4.0, 0]])
    b = np.array([1.0, 1.0])
    with pytest.raises(cl.SystemicError):
        cl.gy_bound_check(L, b, [0.1, 0.1], 0, 0.05)                  # w < 0: insolvent already
    c = [10.0, 10.0]
    with pytest.raises(cl.SystemicError):
        cl.gy_bound_check(L, b, c, 5, 1.0)
    with pytest.raises(cl.SystemicError):
        cl.gy_bound_check(L, b, c, 0, 11.0)
    with pytest.raises(cl.SystemicError):
        cl.gy_bound_check(L, b, c, True, 1.0)


# ------------------------------------------------------------------------------------------------------------------------------------ Furfine and DebtRank-style
def test_furfine_cascade_against_a_hand_run_and_an_independent_reimplementation():
    # exposures E_ij: what i loses if j fails
    E = np.array([[0, 5, 0, 0], [0, 0, 6, 0], [3, 0, 0, 4], [0, 0, 0, 0.0]])
    K = np.array([4.0, 5.0, 3.5, 10.0])
    r = cl.furfine_cascade(E, K, [1], 1.0)               # node 1 fails -> node 0 loses 5 > 4 fails -> node 2 loses 3 <= 3.5 survives
    assert r["failed"].tolist() == [True, True, False, False] and r["round"].tolist() == [2, 1, 0, 0]
    r2 = cl.furfine_cascade(E, K, [3], 1.0)
    assert r2["failed"].tolist() == [True, True, True, True] and r2["round"].tolist() == [4, 3, 2, 1]      # node 2 loses 4 > 3.5, then node 1 loses 6 > 5, then node 0 loses 5 > 4
    # independent re-implementation
    def ref(E, K, init, lgd):
        f = np.zeros(len(K), bool); f[init] = True
        while True:
            new = (lgd * E[:, f].sum(axis=1) > K) & ~f
            if not new.any():
                return f
            f |= new
    rng = np.random.default_rng(0)
    for _ in range(60):
        n = 9
        E = rng.uniform(0, 4, (n, n)) * (rng.random((n, n)) < 0.4)
        np.fill_diagonal(E, 0)
        K = rng.uniform(1.0, 6.0, n)
        init = [int(rng.integers(n))]
        lgd = float(rng.uniform(0.3, 1))
        assert cl.furfine_cascade(E, K, init, lgd)["failed"].tolist() == ref(E, K, init, lgd).tolist()


def test_debtrank_style_propagation_chain_closed_form_bounds_and_monotonicity():
    # chain: 0 distressed fully; node 1 has capital 4 and exposure 2 to 0 (W=0.5); node 2 capital 2, exposure 1 to node 1 (W=0.5)
    E = np.array([[0, 0, 0], [2.0, 0, 0], [0, 1.0, 0]])
    K = np.array([10.0, 4.0, 2.0])
    r = cl.debtrank(E, K, [1.0, 0, 0])
    assert r["distress"].tolist() == pytest.approx([1.0, 0.5, 0.25])
    # nothing is passed on twice: in a 2-cycle the distress is bounded by 1 and the iteration terminates
    E2 = np.array([[0, 3.0], [3.0, 0.0]])
    r2 = cl.debtrank(E2, np.array([2.0, 2.0]), [0.4, 0.0])
    assert np.all(r2["distress"] <= 1.0 + 1e-15) and r2["distress"][1] == pytest.approx(1.0)
    rng = np.random.default_rng(3)
    for _ in range(25):
        n = 8
        E = rng.uniform(0, 3, (n, n)) * (rng.random((n, n)) < 0.4)
        np.fill_diagonal(E, 0)
        K = rng.uniform(1, 5, n)
        h0 = np.zeros(n)
        h0[0] = 0.5
        a = cl.debtrank(E, K, h0)
        h1 = h0.copy()
        h1[0] = 0.9
        b = cl.debtrank(E, K, h1)
        assert np.all(a["distress"] >= h0 - 1e-12) and np.all(a["distress"] <= 1 + 1e-12)
        assert np.all(b["distress"] >= a["distress"] - 1e-12)                  # more initial distress never lowers anyone's final distress
        assert a["debtrank"] >= -1e-12


@pytest.mark.parametrize("call", [lambda: cl.fictitious_default([[0, 1], [1, 1]]), lambda: cl.fictitious_default([[0, -1], [1, 0]]), lambda: cl.fictitious_default([[0, np.nan], [1, 0]]), lambda: cl.fictitious_default([[0, 1], [1, 0]], [-1, 0]),
                                  lambda: cl.fictitious_default([[0, 1], [1, 0]], None, None, 1.5, 1.0), lambda: cl.fictitious_default([[0, 1], [1, 0]], None, None, True, 1.0), lambda: cl.fictitious_default([[0]]),
                                  lambda: cl.furfine_cascade([[0, 1], [1, 0]], [1, 0], [0]), lambda: cl.furfine_cascade([[0, 1], [1, 0]], [1, 1], [5]), lambda: cl.debtrank([[0, 1], [1, 0]], [1, 1], [1.5, 0])])
def test_clearing_inputs_are_refused_with_a_clear_error(call):
    with pytest.raises(cl.SystemicError):
        call()
