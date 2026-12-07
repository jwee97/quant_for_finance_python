"""Round-2 independent verification of the S12 fixes (rows S12.0.09, .14, .15, .21): the new reverse-stress pole refinement against an independent ray search on adversarial short-gamma books, the scenario override path,
`pro_rata` by value with its capacity cap, n_boot semantics, the overlap request cost, the LRMES / SRISK wording against the paper text, and the stronger forms of the three tests the fixer had to change."""

from __future__ import annotations

import math
import re
import time
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize, stats

from src.systemic import funding as fd
from src.systemic import measures as ms
from src.systemic import scenario as sc
from src.systemic import stress as st
from tests.test_verify_systemic_stress import ray_search, random_cov

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------------------------------------------ reverse stress, adversarial
def _case(rng, kind):
    n = int(rng.integers(2, 5))
    S = random_cov(rng, n, 0.02, 10)
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    if kind == "short_tiny_gradient":
        h = -10 ** rng.uniform(5.5, 6.8, n)
        d = rng.standard_normal(n) * 10 ** rng.uniform(-12, -3, n)
    elif kind == "degenerate_hmin":
        h = -np.sort(10 ** rng.uniform(5.5, 6.5, n))[::-1]
        h[1] = h[0] * (1 + rng.choice([0.0, 1e-12, 1e-9, 1e-6]))                      # two (nearly) equal most-concave curvatures
        d = rng.standard_normal(n) * 10 ** rng.uniform(-12, 3, n)
    elif kind == "multiple_poles":
        h = rng.uniform(-3e6, 1e6, n)
        d = rng.standard_normal(n) * 10 ** rng.uniform(-8, 5, n)
    else:                                                                              # mixed signs, ordinary gradients
        h = rng.uniform(-3e6, 3e6, n)
        d = rng.standard_normal(n) * 1e5
    G = Q @ np.diag(h) @ Q.T
    L = float(rng.uniform(0.2, 2.0)) * 5e3
    return S, d, G, L


@pytest.mark.parametrize("kind", ["short_tiny_gradient", "degenerate_hmin", "multiple_poles", "mixed"])
def test_reverse_stress_quadratic_headline_is_never_worse_than_an_independent_ray_search(kind):
    rng = np.random.default_rng({"short_tiny_gradient": 1, "degenerate_hmin": 2, "multiple_poles": 3, "mixed": 4}[kind] * 7919)
    bad, worse_than_ray, refused, checked = [], [], [], 0
    for i in range(60):
        S, d, G, L = _case(rng, kind)
        ref = ray_search(S, d, G, L, 40_000, i)
        try:
            out = st.reverse_stress_quadratic(S, d, G, L)
            m = out["mahalanobis"]
        except st.SystemicError:
            m = math.inf
        if math.isinf(ref) and math.isinf(m):
            continue
        checked += 1
        if math.isinf(m):                                           # refused although the ray search found a feasible shock: pinned separately by the frozen cases below
            refused.append((i, ref))
        elif m > ref * (1 + 1e-5):                                  # the implementation is worse than a feasible point found independently
            worse_than_ray.append((i, m, ref))
        elif m < ref * (1 - 5e-3):                                  # better than a dense search: only possible if the ray search under-resolved; the shock must then still be feasible
            s = np.asarray(out["shock"])
            assert -(d @ s + 0.5 * s @ G @ s) == pytest.approx(L, rel=1e-5)
            assert math.sqrt(s @ np.linalg.pinv(S) @ s) == pytest.approx(m, rel=1e-4)
            bad.append((i, m, ref))
        else:
            s = np.asarray(out["shock"])
            assert -(d @ s + 0.5 * s @ G @ s) == pytest.approx(L, rel=1e-5)
    assert checked >= 40
    assert not worse_than_ray, worse_than_ray[:5]
    print(kind, "refused-but-feasible:", len(refused), "of", checked, "beats-ray:", len(bad))
    assert len(refused) <= 8, refused
    # cases where the implementation beats the ray search are feasible and certified above; they must be rare (the search is dense), not systematic
    assert len(bad) <= 3, bad


def test_frozen_failures_of_round_one_now_equal_the_global_minimum_and_both_routes_agree():
    from tests.test_verify_systemic_stress import FROZEN
    for key, c in FROZEN.items():
        S, d, G, L = np.array(c["S"]), np.array(c["d"]), np.array(c["G"]), c["L"]
        out = st.reverse_stress_quadratic(S, d, G, L)
        ref = ray_search(S, d, G, L, 120_000, 1)
        assert out["mahalanobis"] == pytest.approx(ref, rel=1e-4), key
        assert out["secular"] is not None and out["secular"]["mahalanobis"] == pytest.approx(out["numeric"]["mahalanobis"], rel=1e-6)
        assert out["loss_achieved"] == pytest.approx(L, rel=1e-8)


@pytest.mark.parametrize("eps", [1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3])
def test_tiny_gradient_sweep_in_the_most_concave_direction_matches_ray_search(eps):
    S = np.diag([1e-4, 4e-4, 9e-4])
    G = np.diag([-2e6, -1e5, -3e5])
    d = np.array([eps, 3e3, -1e3])
    out = st.reverse_stress_quadratic(S, d, G, 800.0)
    ref = ray_search(S, d, G, 800.0, 40_000, 3)
    assert out["mahalanobis"] == pytest.approx(ref, rel=1e-5)
    assert out["mahalanobis"] <= out["numeric"]["mahalanobis"] * (1 + 1e-12)
    assert out["selected"] in ("secular", "numeric")


def test_exactly_degenerate_most_concave_curvature_and_pure_hard_case():
    S = np.diag([1e-4, 1e-4, 4e-4])
    G = np.diag([-2e6, -2e6, -1e5])                          # whitened h = -200, -200, -40
    for d in (np.zeros(3), np.array([1e-9, 0.0, 0.0]), np.array([1e-9, 1e-9, 2e3])):
        out = st.reverse_stress_quadratic(S, d, G, 400.0)
        ref = ray_search(S, d, G, 400.0, 40_000, 5)
        assert out["mahalanobis"] == pytest.approx(ref, rel=1e-5), d
    # the pure hard case has the closed form sqrt(2L/|h_min|)
    assert st.reverse_stress_quadratic(S, np.zeros(3), G, 400.0)["mahalanobis"] == pytest.approx(math.sqrt(2 * 400.0 / 200.0), rel=1e-6)


def test_the_refined_scan_does_not_invent_roots_and_still_refuses_unreachable_losses():
    S = np.diag([1e-4, 4e-4])
    with pytest.raises(st.SystemicError):                    # pure long gamma, delta neutral: no loss possible
        st.reverse_stress_quadratic(S, np.array([1e-12, 1e-12]), np.diag([4e6, 4e6]), 10.0)
    # a loss on a long-gamma book with a delta: the solution must be a feasible shock (exactly satisfying the loss) with distance equal to the ray search
    d = np.array([1e5, 5e4])
    G = np.diag([2e6, 1e6])
    out = st.reverse_stress_quadratic(S, d, G, 300.0)
    assert out["loss_achieved"] == pytest.approx(300.0, rel=1e-8) and out["mahalanobis"] == pytest.approx(ray_search(S, d, G, 300.0, 20_000, 1), rel=1e-5)


def test_reverse_stress_runtime_is_still_interactive_at_the_factor_cap():
    n = 30
    rng = np.random.default_rng(0)
    S = random_cov(rng, n, 0.01, 3)
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    G = Q @ np.diag(-10 ** rng.uniform(5, 6, n)) @ Q.T
    d = rng.standard_normal(n) * 1e-6
    t0 = time.time()
    out = st.reverse_stress_quadratic(S, d, G, 5e3)
    assert time.time() - t0 < 20 and out["loss_achieved"] == pytest.approx(5e3, rel=1e-6)


# ------------------------------------------------------------------------------------------------------------------------------------ cash-flow pro_rata
def reference_pro_rata(v, adv, sig, demands, cash, p, hair, spread, eta=0.142, beta=0.6):
    """Independent implementation of the documented rule: cash first; then the same SHARE f of each position's value held, each limited by its daily room; f is the smallest share whose net proceeds meet the remaining demand."""
    held = np.array(v, float)
    c = cash
    rows = []
    cap = p * (1 - hair) * np.array(adv, float)
    for need in demands:
        use = min(c, need)
        c -= use
        rest = need - use
        sold = np.zeros(len(held))
        if rest > 0 and held.sum() > 0:
            room = np.minimum(held, cap)
            def net(f):
                g = np.minimum(f * held, room)
                return float((g * (1 - spread / 2 - eta * sig * (g / adv) ** beta)).sum())
            sold = room.copy() if net(1.0) <= rest else np.minimum(optimize.brentq(lambda f: net(f) - rest, 0, 1, xtol=1e-15) * held, room)
        costs = sold * (spread / 2 + eta * sig * (sold / adv) ** beta)
        proceeds = float((sold - costs).sum())
        held = held - sold
        paid = use + min(proceeds, rest)
        c += max(proceeds - rest, 0.0)
        rows.append({"sold": sold, "cost": float(costs.sum()), "paid": paid, "short": need - paid, "held": held.copy()})
    return rows


@pytest.mark.parametrize("seed", range(25))
def test_pro_rata_sells_the_same_share_of_each_position_with_the_capacity_cap_by_water_filling(seed):
    rng = np.random.default_rng(900 + seed)
    n = int(rng.integers(2, 6))
    v = rng.uniform(5e5, 5e6, n)
    adv = 10 ** rng.uniform(5.5, 8, n)
    sig = rng.uniform(0.005, 0.04, n)
    dem = list(rng.uniform(0.02, 0.5, int(rng.integers(1, 5))) * v.sum())
    p, hair, spread, cash = float(rng.uniform(0.05, 0.6)), float(rng.choice([0.0, 0.5])), 0.0004, float(rng.uniform(0, 2e5))
    got = fd.cashflow_waterfall(v, adv, sig, dem, cash=cash, participation=p, policy="pro_rata", adv_haircut=hair, spread=spread)
    ref = reference_pro_rata(v, adv, sig, dem, cash, p, hair, spread)
    for row, r in zip(got["days"], ref):
        assert row["sold_gross"] == pytest.approx(float(r["sold"].sum()), rel=1e-7, abs=1e-6)
        assert row["sale_cost"] == pytest.approx(r["cost"], rel=1e-7, abs=1e-8)
        assert row["paid"] == pytest.approx(r["paid"], rel=1e-9, abs=1e-6) and row["shortfall"] == pytest.approx(r["short"], rel=1e-7, abs=1e-6)
        assert row["assets_end"] == pytest.approx(float(r["held"].sum()), rel=1e-9, abs=1e-6)
    assert max(got["identities"].values()) < 1e-6 * v.sum()


def test_pro_rata_equal_positions_sell_equal_dollars_and_a_binding_cap_shifts_the_remainder_to_the_others():
    v, sig = np.array([1e6, 1e6, 1e6]), np.array([0.02, 0.02, 0.02])
    adv = np.array([1e6, 1e8, 1e8])
    # ample capacity for the liquid ones, the first position's room is 0.1 x 1e6 = 1e5
    got = fd.cashflow_waterfall(v, adv, sig, [6e5], participation=0.1, policy="pro_rata", spread=0.0)
    r = reference_pro_rata(v, adv, sig, [6e5], 0.0, 0.1, 0.0, 0.0)[0]["sold"]
    assert r[0] == pytest.approx(1e5) and r[1] == pytest.approx(r[2]) and r[1] > r[0] and got["days"][0]["sold_gross"] == pytest.approx(r.sum(), rel=1e-7)
    # without a binding cap: equal shares of equal positions
    free = reference_pro_rata(v, np.array([1e8] * 3), sig, [3e5], 0.0, 0.5, 0.0, 0.0)[0]["sold"]
    assert free[0] == pytest.approx(free[1]) == pytest.approx(free[2])
    g = fd.cashflow_waterfall(v, np.array([1e8] * 3), sig, [3e5], participation=0.5, policy="pro_rata", spread=0.0)
    assert g["days"][0]["sold_gross"] == pytest.approx(free.sum(), rel=1e-7)


def test_pro_rata_sells_the_platform_pro_rata_shares_a_tenth_of_every_position():
    import pandas as pd

    from src.cashflow.redemption import redemption_cost
    w = pd.Series([0.2, 0.3, 0.5], index=["A", "B", "C"])
    adv = np.array([2e6, 5e7, 9e7])
    sig = np.array([0.02, 0.01, 0.03])
    plat = redemption_cost(w, 1e7, 0.1, pd.Series(adv, index=w.index), pd.Series(sig, index=w.index), policy="pro_rata", participation=1.0, spread=0.0)
    assert plat["sales"]["value"].tolist() == pytest.approx([2e5, 3e5, 5e5])                       # a tenth of each position
    values = w.to_numpy() * 1e7
    g = 0.1 * values
    cost = g * 0.142 * sig * (g / adv) ** 0.6
    need = float((g - cost).sum())                                                                    # net proceeds of selling exactly a tenth of each position
    wf = fd.cashflow_waterfall(values, adv, sig, [need], participation=1.0, policy="pro_rata", spread=0.0)
    assert wf["days"][0]["sold_gross"] == pytest.approx(float(g.sum()), rel=1e-7) and wf["days"][0]["sale_cost"] == pytest.approx(float(cost.sum()), rel=1e-6)


# ------------------------------------------------------------------------------------------------------------------------------------ n_boot
def test_bootstrap_semantics_zero_none_one_refused_two_and_up_work():
    rng = np.random.default_rng(3)
    z = rng.standard_normal((300, 2))
    x, y = 0.01 * z[:, 0], 0.02 * (0.5 * z[:, 0] + 0.8 * z[:, 1])
    for bad in (0, 1, -3, True, 2.0, 2.5, None, "5"):
        with pytest.raises(ms.SystemicError):
            ms.bootstrap_covar(x, y, 0.05, "empirical", bad, 1)
    for nb in (2, 3, 9, 10, 25):
        r = ms.bootstrap_covar(x, y, 0.05, "quantreg" if nb < 5 else "empirical", nb, 1)
        assert r["n_boot_ok"] >= max(2, nb // 2) and all(math.isfinite(v) for v in r["covar"] + r["delta_covar"] + [r["covar_se"], r["delta_covar_se"]])


@pytest.mark.xfail(strict=True, reason="DEFECT (low; not reachable through the API, which refuses n_boot = 1): measures.mes_empirical(..., n_boot=1) returns bootstrap_se = NaN (np.std with ddof=1 of one draw); the n_boot >= 2 rule was applied to bootstrap_covar only")
def test_mes_bootstrap_with_one_resample_is_not_a_nan_standard_error():
    rng = np.random.default_rng(3)
    z = rng.standard_normal((300, 2))
    out = ms.mes_empirical(z[:, 0], z[:, 1], 0.05, 1, 1)
    assert "bootstrap_se" not in out or math.isfinite(out["bootstrap_se"]), "a single resample cannot give a standard error: it must be refused or omitted, not NaN"


# ------------------------------------------------------------------------------------------------------------------------------------ LRMES / SRISK
def test_lrmes_static_matches_a_high_precision_reference_beyond_the_underflow_point():
    import mpmath as mp
    mp.mp.dps = 60
    for sm, si, rho, h, C in [(0.01, 0.02, 0.6, 1, 0.4), (0.0005, 0.01, 0.5, 1, 0.4), (0.01, 0.02, 0.7, 4, 0.5), (0.015, 0.02, 0.7, 126, 0.4), (0.02, 0.03, -0.3, 10, 0.2)]:
        c = mp.log(1 - C) / mp.sqrt(h)
        z = c / sm
        mills = mp.npdf(z) / mp.ncdf(z)
        ref = -mp.sqrt(h) * (rho * si / sm) * (-sm * mills)
        assert ms.lrmes_static_normal(sm, si, rho, h, C) == pytest.approx(float(ref), rel=1e-9)


def test_wording_matches_the_paper_text_in_docs_registry_api_and_code():
    """The paper (ESRB WP 37, read): 'formula (4) has a negative approximation error and should be used for short horizon prediction only'. With error = exact - approximation this is an OVERstatement; nothing may call it a discrepancy or 'not conservative'."""
    for path in ("docs/systemic_risk.md", "RESEARCH_REGISTRY.md", "KNOWN_LIMITATIONS.md", "src/systemic/measures.py", "src/webapp/systemic_api.py"):
        text = (ROOT / path).read_text()
        assert "not conservative" not in text and "NOT confirmed for the arithmetic" not in text and "whereas the paper remarks" not in text, path
    reg = next(ln for ln in (ROOT / "RESEARCH_REGISTRY.md").read_text().splitlines() if ln.startswith("| SY3 "))
    assert "CONSISTENT" in reg and "exact - approximation" in reg and "conservative" in reg
    doc = (ROOT / "docs" / "systemic_risk.md").read_text()
    assert "CONSISTENT with the paper" in doc and "overstates SRISK" in doc
    # and the numbers the wording rests on still hold
    ex, stat = ms.lrmes_exact_normal(0.015, 0.02, 0.7, 126, 0.4), ms.lrmes_static_normal(0.015, 0.02, 0.7, 126, 0.4)
    assert stat > ex and ex - stat < 0                                       # error = exact - approximation < 0
    assert ms.srisk(100, 900, stat)["srisk"] > ms.srisk(100, 900, ex)["srisk"]       # overstated LRMES -> larger (conservative) SRISK


# Found in round 2 (degenerate_hmin draws; 4 of 60): the secular scan now finds the right root, but when the SLSQP run fails to converge the function raises 'no shock ... produces that loss' although `out['secular']` holds a valid
# global minimum (`best is None` is checked without looking at the secular solution). Same failure at the round-one commit (not a regression); it was hidden there only because the secular value was never the problem.
REFUSED_CASES = {
    "uniform_gamma_2d": dict(S=[[4e-4, -9e-4], [-9e-4, 2.7e-3]], d=[1e-9, -2.26], G=[[-855728.5, 0.0], [0.0, -855728.5]], L=2474.0),
    "seed13": dict(S=[[0.002709110529746997, -0.0032684021672737544], [-0.0032684021672737544, 0.0066577142706036475]], d=[-0.0022617175805228493, 10.373199375087786],
                   G=[[-2106041.650797884, -0.0009420827922302027], [-0.0009420829216791722, -2106041.6498569646]], L=2688.7038043766547),
    "seed58": dict(S=[[0.00031904847181541345, 1.3695803843442383e-05], [1.3695803843442383e-05, 6.569238327353404e-06]], d=[1.7921299463393207e-07, -0.2014971848681585],
                   G=[[-1518226.8860919944, -7.392662271981948e-06], [-7.392661908990805e-06, -1518226.887610149]], L=1803.821155102256),
}


@pytest.mark.xfail(strict=True, reason="DEFECT (S12.0.15, medium; pre-existing): reverse_stress_quadratic refuses ('no shock ... produces that loss') when the SLSQP run does not converge even though the secular scan found the global minimum; "
                                       "a uniform short-gamma book (G = -c I) with a 1e-9 delta in one direction is refused while delta 0 or 1e-3 works; a shock with the stated loss exists (Mahalanobis 1.3859)")
@pytest.mark.parametrize("key", sorted(REFUSED_CASES))
def test_a_failed_numeric_solver_does_not_discard_a_valid_secular_global_minimum(key):
    c = REFUSED_CASES[key]
    S, d, G, L = np.array(c["S"]), np.array(c["d"]), np.array(c["G"]), c["L"]
    out = st.reverse_stress_quadratic(S, d, G, L)
    assert out["mahalanobis"] == pytest.approx(ray_search(S, d, G, L, 40_000, 1), rel=1e-4)


@pytest.mark.xfail(strict=True, reason="DEFECT (S12.0.15, medium-high; pre-existing, exposed now that the secular route is right): for the simplest delta-hedged short-gamma book, G = -c I with a residual delta of 1e-9..1e-3, 25-35% of random draws "
                                       "(20/80, 28/80) are refused with 'no shock ... produces that loss' although the secular solution (and an independent ray search) give the global minimum")
def test_uniform_short_gamma_with_a_hedged_delta_is_never_refused():
    rng = np.random.default_rng(11)
    refused = []
    for i in range(40):
        n = int(rng.integers(2, 6))
        S = random_cov(rng, n, 0.02, 10)
        G = -(10 ** rng.uniform(5.5, 6.5)) * np.eye(n)
        d = rng.standard_normal(n) * 1e-9
        L = float(rng.uniform(0.2, 2.0)) * 5e3
        try:
            out = st.reverse_stress_quadratic(S, d, G, L)
            assert out["mahalanobis"] == pytest.approx(ray_search(S, d, G, L, 30_000, i), rel=1e-4)
        except st.SystemicError:
            refused.append(i)
    assert not refused, refused
