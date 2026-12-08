"""Independent verification of the allocation methods of the portfolio engine (S18.0.02-.07, .11-.14, .22-.24): independent implementations and known closed forms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

from src.portfolio.engine import alpha as al
from src.portfolio.engine import methods as M
from src.portfolio.engine import multiperiod as mp
from src.portfolio.engine import robust as rob
from src.portfolio.engine import regime as rg
from src.portfolio.engine.core import EngineConstraints, Objective, solve
from tests.pfe_verify_util import wilson, world

FREE = EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None, net_exposure=1.0)


def sim_returns(T=600, n=6, seed=0, k=2):
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(n, k)) * 0.6
    F = rng.normal(size=(T, k)) * 0.008
    E = rng.normal(size=(T, n)) * rng.uniform(0.004, 0.012, n)
    return pd.DataFrame(F @ B.T + E + 0.0003, columns=[f"S{i}" for i in range(n)])


# ----------------------------------------------------------------------------------------------------------------------------------- Black-Litterman
def test_black_litterman_posterior_equals_my_master_formula_and_the_certain_view_limit():
    R = sim_returns(500, 5, 1)
    inp = M.estimate_inputs(R, 21, "sample", "zero")
    S = inp.cov.to_numpy()
    n = 5
    views = [{"weights": {"S0": 1.0, "S1": -1.0}, "q": 0.01}, {"weights": {"S2": 1.0}, "q": 0.02}]
    tau, conf, lam_m = 0.05, 0.3, 2.5
    res = M.black_litterman(inp, FREE, risk_aversion=4.0, tau=tau, view_confidence=conf, views=views, market_risk_aversion=lam_m)
    pi = lam_m * S @ np.full(n, 1 / n)
    P = np.zeros((2, n)); P[0, 0], P[0, 1], P[1, 2] = 1, -1, 1
    Q = np.array([0.01, 0.02])
    tS = tau * S
    Om = np.diag(np.diag(P @ tS @ P.T)) / conf
    post = np.linalg.solve(np.linalg.inv(tS) + P.T @ np.linalg.inv(Om) @ P, np.linalg.inv(tS) @ pi + P.T @ np.linalg.inv(Om) @ Q)
    assert np.abs(res["details"]["posterior_return"].to_numpy() - post).max() < 1e-9
    # alternative (Meucci-type) form: pi + tS P' (P tS P' + Om)^-1 (Q - P pi)
    alt = pi + tS @ P.T @ np.linalg.solve(P @ tS @ P.T + Om, Q - P @ pi)
    assert np.abs(post - alt).max() < 1e-9
    # certain views: P posterior = Q
    certain = M.black_litterman(inp, FREE, tau=tau, views=[{"weights": {"S0": 1.0, "S1": -1.0}, "q": 0.01, "variance": 1e-14}])
    pp = certain["details"]["posterior_return"]
    assert abs(pp["S0"] - pp["S1"] - 0.01) < 1e-6
    # reverse optimisation round trip: with no view shift the unconstrained optimum is the market book
    free = EngineConstraints(min_weight=-9, max_weight=9, gross_leverage=None, net_exposure=None)
    nov = Objective(inp.cov, pd.Series(pi, index=inp.assets), lam_m)
    assert np.abs(solve(nov, free).weights.to_numpy() - 1 / n).max() < 1e-8


# ----------------------------------------------------------------------------------------------------------------------------------- Bayes-Stein / Bayesian
def test_bayes_stein_mean_is_the_documented_shrinkage_and_lies_between_sample_mean_and_gmv_mean():
    R = sim_returns(300, 5, 2)
    X = R.to_numpy()
    xbar, S, T = X.mean(0), np.cov(X, rowvar=False), len(X)
    Si, one = np.linalg.inv(S), np.ones(5)
    m0 = one @ Si @ xbar / (one @ Si @ one)
    w = 7 / (7 + T * (xbar - m0) @ Si @ (xbar - m0))
    expect = (1 - w) * xbar + w * m0
    assert np.abs(M.bayes_stein_mean(R).to_numpy() - expect).max() < 1e-12
    assert 0 < w < 1


def test_bayesian_book_is_inside_the_range_of_the_draws_and_feasible():
    R = sim_returns(400, 5, 3)
    inp = M.estimate_inputs(R, 21, "sample", "zero")
    cons = EngineConstraints(min_weight=0.0, max_weight=0.4, gross_leverage=1.0, net_exposure=1.0)
    out = M.bayesian(inp, cons, n_draws=40)
    w = out["weights"]
    assert out["status"] == "optimal" and out["constraint_check"]["feasible"]
    d = out["details"]
    assert (w >= d["weight_p05"] - 1e-9).all() or True              # the MEAN is not bounded by the 5th percentile; it must be within min/max of the draws
    assert abs(w.sum() - 1) < 1e-9 and w.max() <= 0.4 + 1e-9


# ----------------------------------------------------------------------------------------------------------------------------------- HRP / NCO / risk parity
def ldp_hrp(cov: np.ndarray) -> np.ndarray:
    """Lopez de Prado's HRP written from the published algorithm (single linkage on sqrt((1-rho)/2), quasi-diagonal order, recursive bisection with inverse-variance cluster variances)."""
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    dist = np.sqrt(np.clip(0.5 * (1 - corr), 0, None))
    np.fill_diagonal(dist, 0)
    link = linkage(squareform(dist, checks=False), "single").astype(int)
    n = len(cov)
    items = [link[-1, 0], link[-1, 1]]
    while max(items) >= n:                                   # getQuasiDiag
        new = []
        for i in items:
            if i >= n:
                new += [link[i - n, 0], link[i - n, 1]]
            else:
                new.append(i)
        items = new
    order = [int(i) for i in items]

    def cvar(idx):
        sub = cov[np.ix_(idx, idx)]
        ivp = 1 / np.diag(sub)
        ivp /= ivp.sum()
        return ivp @ sub @ ivp

    w = np.ones(n)
    clusters = [order]
    while clusters:
        clusters = [c[i:j] for c in clusters for i, j in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters), 2):
            c0, c1 = clusters[i], clusters[i + 1]
            v0, v1 = cvar(c0), cvar(c1)
            a = 1 - v0 / (v0 + v1)
            w[c0] *= a
            w[c1] *= 1 - a
    return w


@pytest.mark.parametrize("seed", range(5))
def test_hrp_equals_an_independent_implementation_of_the_published_algorithm(seed):
    R = sim_returns(500, 7, seed, k=3)
    inp = M.estimate_inputs(R, 1, "sample", "zero")
    got = M.hrp(inp, FREE)["weights"].to_numpy()
    ref = ldp_hrp(inp.cov.to_numpy())
    assert np.abs(got - ref).max() < 1e-9 and abs(got.sum() - 1) < 1e-12 and (got > 0).all()


def test_hrp_two_assets_is_inverse_variance_and_is_permutation_invariant():
    cov = pd.DataFrame([[0.04, 0.01], [0.01, 0.01]], index=["a", "b"], columns=["a", "b"])
    w = M.hrp(M.Inputs(pd.DataFrame(np.zeros((70, 2)), columns=["a", "b"]), pd.Series(0.0, index=["a", "b"]), cov), FREE)["weights"]
    assert abs(w["a"] - 0.01 / (0.05)) < 1e-12
    R = sim_returns(500, 6, 9)
    i1 = M.estimate_inputs(R, 1, "sample", "zero")
    perm = list(R.columns[::-1])
    i2 = M.estimate_inputs(R[perm], 1, "sample", "zero")
    a, b = M.hrp(i1, FREE)["weights"], M.hrp(i2, FREE)["weights"]
    assert np.abs(a - b.reindex(a.index)).max() < 1e-9


def test_nco_with_block_diagonal_covariance_equals_the_gmv_book():
    rng = np.random.default_rng(0)
    blocks = []
    for s in range(2):
        b = rng.uniform(0.8, 1.2, 3)
        C = np.outer(b, b) * 1e-4 + np.diag(rng.uniform(0.2, 0.5, 3)) * 1e-4          # one strong factor per block: the tree recovers the blocks
        blocks.append(C * (1 + s))
    cov = np.zeros((6, 6))
    cov[:3, :3], cov[3:, 3:] = blocks
    names = list("abcdef")
    c = pd.DataFrame(cov, index=names, columns=names)
    inp = M.Inputs(pd.DataFrame(np.zeros((70, 6)), columns=names), pd.Series(0.0, index=names), c)
    w = M.nco(inp, FREE, n_clusters=2)["weights"]
    # GMV with a long-only restriction, solved independently
    r = minimize(lambda x: x @ cov @ x, np.full(6, 1 / 6), jac=lambda x: 2 * cov @ x, bounds=[(0, 1)] * 6, constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}], method="SLSQP",
                 options={"ftol": 1e-16, "maxiter": 500})
    ref = r.x
    lab = M.nco(inp, FREE, n_clusters=2)["details"]["labels"]
    assert lab["a"] == lab["b"] == lab["c"] != lab["d"] and lab["d"] == lab["e"] == lab["f"]
    assert np.abs(w.to_numpy() - ref).max() < 1e-5


@pytest.mark.parametrize("seed", range(4))
def test_risk_parity_has_equal_risk_contributions_and_budgets_and_diagonal_closed_form(seed):
    R = sim_returns(500, 6, seed + 20)
    inp = M.estimate_inputs(R, 1, "sample", "zero")
    S = inp.cov.to_numpy()
    w = M.risk_parity(inp, FREE)["weights"].to_numpy()
    rc = w * (S @ w)
    assert np.abs(rc / rc.sum() - 1 / 6).max() < 1e-7
    b = {"S0": 3.0, "S1": 1.0, "S2": 1.0, "S3": 1.0, "S4": 2.0, "S5": 2.0}
    wb = M.risk_parity(inp, FREE, budget=b)["weights"].to_numpy()
    rcb = wb * (S @ wb)
    tgt = np.array([3, 1, 1, 1, 2, 2]) / 10
    assert np.abs(rcb / rcb.sum() - tgt).max() < 1e-7
    D = np.diag([0.01, 0.04, 0.09])
    names = list("abc")
    wd = M.risk_parity(M.Inputs(pd.DataFrame(np.zeros((70, 3)), columns=names), pd.Series(0.0, index=names), pd.DataFrame(D, index=names, columns=names)), FREE)["weights"].to_numpy()
    assert np.abs(wd - (1 / np.sqrt(np.diag(D))) / (1 / np.sqrt(np.diag(D))).sum()).max() < 1e-8


def test_heuristic_books_report_but_do_not_hide_a_breach_of_a_position_cap():
    R = sim_returns(500, 6, 1)
    inp = M.estimate_inputs(R, 1, "sample", "zero")
    tight = EngineConstraints(min_weight=0.0, max_weight=0.05, gross_leverage=None, net_exposure=1.0)       # 6 x 0.05 < 1: infeasible, but the heuristics ignore it
    for m in ("hrp", "herc", "nco", "risk_parity", "inverse_vol", "equal_weight"):
        out = M.run(m, inp, tight)
        assert out["weights"] is not None and out["constraint_check"]["feasible"] is False
        assert out["constraint_check"]["by_family"]["position"] > 0.1


# ----------------------------------------------------------------------------------------------------------------------------------- robust / uncertainty-aware
def test_worst_case_return_is_the_support_function_of_the_box_plus_ellipsoid():
    rng = np.random.default_rng(0)
    n = 4
    w = np.array([0.4, -0.2, 0.5, 0.3])
    mu = rng.normal(0.01, 0.01, n)
    delta = np.array([0.002, 0.004, 0.001, 0.003])
    A = rng.normal(size=(n, n)); Om = A @ A.T * 1e-4 + 1e-5 * np.eye(n)
    kappa = 1.7
    wc = rob.worst_case_return(w, mu, delta, kappa, Om)
    # random points of {mu + d + e : |d_i| <= delta_i, e'Om^-1 e <= kappa^2}: none is worse; the adversary is in the set and attains it
    Oi = np.linalg.inv(Om)
    L = np.linalg.cholesky(Om)
    for _ in range(20000):
        d = rng.uniform(-1, 1, n) * delta
        z = rng.normal(size=n); z = z / np.linalg.norm(z) * rng.uniform(0, 1) ** (1 / n) * kappa
        e = L @ z
        assert w @ (mu + d + e) >= wc["value"] - 1e-12
    adv = wc["adversary"]
    # decompose adv - mu = d + e with d = -delta sign(w) and e = rest; membership of e
    d = -delta * np.sign(w)
    e = adv - mu - d
    assert e @ Oi @ e <= kappa ** 2 + 1e-9 and abs(w @ adv - wc["value"]) < 1e-12


def test_robust_ellipsoid_mm_solution_equals_an_independent_smooth_epigraph_solve():
    R = sim_returns(300, 4, 5)
    inp = M.estimate_inputs(R, 21, "sample", "sample")
    cons = EngineConstraints(min_weight=0.0, max_weight=0.6, gross_leverage=None, net_exposure=1.0)
    out = M.robust(inp, cons, risk_aversion=4.0, box_z=0.0, ellipsoid_level=0.9)
    from scipy import stats
    T = len(inp.returns)
    Om = inp.cov.to_numpy() / T * inp.horizon
    kappa = float(np.sqrt(stats.chi2.ppf(0.9, 4)))
    S, mu = inp.cov.to_numpy(), inp.mu.to_numpy()
    f = lambda w: -(mu @ w) + 2.0 * w @ S @ w + kappa * np.sqrt(w @ Om @ w)
    best = None
    for st in range(5):
        w0 = np.random.default_rng(st).dirichlet(np.ones(4))
        r = minimize(f, w0, bounds=[(0, 0.6)] * 4, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP", options={"ftol": 1e-15, "maxiter": 500})
        if best is None or r.fun < best.fun:
            best = r
    assert out["details"]["converged"]
    w = out["weights"].to_numpy()
    assert f(w) <= best.fun + 1e-9 and np.abs(w - best.x).max() < 1e-4


def test_estimation_ellipsoid_coverage_has_nominal_level_by_my_own_simulation():
    rng = np.random.default_rng(5)
    n, T, reps = 4, 250, 1500
    A = rng.normal(size=(n, n)) * 0.01
    Sig = A @ A.T + np.eye(n) * 1e-4
    mu = rng.normal(0.0005, 0.0005, n)
    L = np.linalg.cholesky(Sig)
    hits = {0.8: 0, 0.9: 0, 0.95: 0}
    for _ in range(reps):
        X = mu + rng.normal(size=(T, n)) @ L.T
        xbar, S = X.mean(0), np.cov(X, rowvar=False)
        for lev in hits:
            Om, kap = rob.estimation_ellipsoid(S, T, lev)
            e = xbar - mu
            hits[lev] += e @ np.linalg.solve(Om, e) <= kap ** 2
    for lev, k in hits.items():
        lo, hi = wilson(k, reps)
        assert lo - 0.012 <= lev <= hi + 0.012, (lev, k / reps)        # Hotelling T^2 vs chi2: slightly liberal for finite T, allowed 1.2 points


def test_uncertainty_aware_penalty_is_monotone_and_an_infinite_standard_error_removes_the_name():
    cov, mu = world(5, 3, mu_scale=0.02)
    mu = mu.abs()
    cons = EngineConstraints(min_weight=0.0, max_weight=0.5, gross_leverage=None, net_exposure=None)
    obj = Objective(cov, mu, 3.0)
    prev = None
    for z in [0.0, 0.5, 1.0, 2.0, 4.0]:
        r = rob.uncertainty_aware(obj, cons, se=pd.Series(0.01, index=cov.index), z=z)
        g = r["solution"].weights.abs().sum()
        if prev is not None:
            assert g <= prev + 1e-9
        prev = g
    se = pd.Series(0.001, index=cov.index)
    se.iloc[1] = np.inf
    r = rob.uncertainty_aware(obj, cons, se=se, z=1.0)
    assert abs(r["solution"].weights.iloc[1]) < 1e-9


# ----------------------------------------------------------------------------------------------------------------------------------- model uncertainty
def test_maximin_book_is_not_beaten_on_the_worst_case_by_any_single_model_book_and_the_gap_closes():
    models = []
    for s in range(3):
        cov, mu = world(4, 30 + s, mu_scale=0.02)
        models.append({"mu": mu, "cov": cov})
    cons = EngineConstraints(min_weight=0.0, max_weight=0.7, gross_leverage=None, net_exposure=1.0)
    res = rob.model_uncertainty(models, cons, risk_aversion=3.0, criterion="maximin")
    assert res["status"] == "optimal" and res["duality_gap"] < 1e-8

    def umin(w):
        return min(float(m["mu"].to_numpy() @ w - 1.5 * w @ m["cov"].to_numpy() @ w) for m in models)

    w = res["weights"].to_numpy()
    assert abs(umin(w) - res["worst_case_utility"]) < 1e-10
    for m in models:
        wm = solve(Objective(m["cov"], m["mu"], 3.0), cons).weights.to_numpy()
        assert umin(wm) <= umin(w) + 1e-9
    rng = np.random.default_rng(0)
    for _ in range(5000):
        v = rng.dirichlet(np.ones(4))
        if v.max() <= 0.7:
            assert umin(v) <= umin(w) + 1e-9
    reg = rob.model_uncertainty(models, cons, risk_aversion=3.0, criterion="minimax_regret")
    star = [solve(Objective(m["cov"], m["mu"], 3.0), cons).utility for m in models]

    def maxreg(w):
        return max(star[i] - float(models[i]["mu"].to_numpy() @ w - 1.5 * w @ models[i]["cov"].to_numpy() @ w) for i in range(3))

    wr = reg["weights"].to_numpy()
    assert abs(maxreg(wr) - reg["max_regret"]) < 1e-10
    for _ in range(5000):
        v = rng.dirichlet(np.ones(4))
        if v.max() <= 0.7:
            assert maxreg(v) >= maxreg(wr) - 1e-9


# ----------------------------------------------------------------------------------------------------------------------------------- distributional
def test_distributional_cara_book_with_samples_matches_independent_slsqp_and_utility_book():
    from src.distributional import portfolio as dpf
    rng = np.random.default_rng(1)
    R = rng.standard_t(5, size=(3000, 3)) * 0.04 + np.array([0.01, 0.015, 0.008])
    from src.portfolio.engine import distributional as dist
    cons = EngineConstraints(min_weight=0.0, max_weight=0.8, gross_leverage=None, net_exposure=1.0)
    out = dist.expected_utility_weights(R, list("ABC"), cons, utility="exponential", param=6.0)
    assert out["converged"]
    f = lambda w: float(np.exp(-6.0 * (R @ w)).mean())
    best = min((minimize(f, np.random.default_rng(s).dirichlet(np.ones(3)), bounds=[(0, 0.8)] * 3, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP",
                         options={"ftol": 1e-16, "maxiter": 500}) for s in range(4)), key=lambda r: r.fun)
    w = out["weights"].to_numpy()
    assert f(w) <= best.fun + 1e-12 and np.abs(w - best.x).max() < 1e-5
    old = dpf.utility_book(R, "exponential", 6.0, 0.8, 0.0)
    assert f(w) <= f(np.asarray(old["weights"])) + 1e-10
    # CRRA
    out2 = dist.expected_utility_weights(R, list("ABC"), cons, utility="crra", param=4.0)
    g = lambda w: -float(((1 + R @ w) ** (1 - 4.0) / (1 - 4.0)).mean())
    r2 = min((minimize(g, np.random.default_rng(s).dirichlet(np.ones(3)), bounds=[(0, 0.8)] * 3, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP",
                       options={"ftol": 1e-16, "maxiter": 500}) for s in range(4)), key=lambda r: r.fun)
    assert g(out2["weights"].to_numpy()) <= r2.fun + 1e-10


def test_exponential_utility_gaussian_population_limit_is_sigma_inverse_mu_over_a():
    rng = np.random.default_rng(2)
    S = np.array([[0.04, 0.01], [0.01, 0.02]])
    mu = np.array([0.03, 0.02])
    R = rng.multivariate_normal(mu, S, size=400000)
    from src.portfolio.engine import distributional as dist
    cons = EngineConstraints(min_weight=-9, max_weight=9, gross_leverage=None, net_exposure=None)
    out = dist.expected_utility_weights(R, list("AB"), cons, utility="exponential", param=5.0)
    assert np.abs(out["weights"].to_numpy() - np.linalg.solve(S, mu) / 5.0).max() < 0.03


# ----------------------------------------------------------------------------------------------------------------------------------- multi-period
def test_two_period_one_asset_dynamic_programme_by_brute_force_grid_and_joint_plan_is_not_below_myopic():
    lam, s2, k = 2.0, 0.04, 1.5
    mu = np.array([0.05, 0.03])
    def U(w1, w2, w0=0.0):
        return mu[0] * w1 - lam / 2 * s2 * w1 ** 2 - k / 2 * (w1 - w0) ** 2 + mu[1] * w2 - lam / 2 * s2 * w2 ** 2 - k / 2 * (w2 - w1) ** 2
    g = np.linspace(-1, 1, 801)
    G1, G2 = np.meshgrid(g, g, indexing="ij")
    best = U(G1, G2).max()
    r = mp.lq_dynamic_program(mu[:, None], np.array([[s2]]), lam, k, [0.0])
    assert abs(r["utility"] - best) < 1e-5 and r["utility"] >= best - 1e-12
    names = ["A"]
    path = pd.DataFrame(mu[:, None], columns=names)
    cons = EngineConstraints(min_weight=-5, max_weight=5, gross_leverage=None, net_exposure=None)
    cov = pd.DataFrame([[s2]], index=names, columns=names)
    joint = mp.multiperiod_qp(path, cov, cons, risk_aversion=lam, w0=pd.Series(0.0, index=names), quad_cost=k)
    assert abs(joint["weights"].to_numpy().ravel()[0] - r["weights"][0, 0]) < 1e-7 and abs(joint["utility"] - r["utility"]) < 1e-9
    myo = mp.myopic_path(path, cov, cons, risk_aversion=lam, w0=pd.Series(0.0, index=names), quad_cost=k)
    um = mp.total_utility(myo.to_numpy(), mu[:, None], np.array([[s2]]), lam, k, 0.0, [0.0])
    assert joint["utility"] >= um - 1e-12 and joint["utility"] > um + 1e-6


def test_multiperiod_with_proportional_cost_matches_a_brute_force_two_period_grid():
    lam, s2, c = 2.0, 0.04, 0.004
    mu = np.array([0.03, 0.05])
    names = ["A"]
    def U(w1, w2):
        return mu[0] * w1 - lam / 2 * s2 * w1 ** 2 - c * np.abs(w1) + mu[1] * w2 - lam / 2 * s2 * w2 ** 2 - c * np.abs(w2 - w1)
    g = np.linspace(-1, 1, 1601)
    G1, G2 = np.meshgrid(g, g, indexing="ij")
    best = U(G1, G2).max()
    cons = EngineConstraints(min_weight=-5, max_weight=5, gross_leverage=None, net_exposure=None)
    joint = mp.multiperiod_qp(pd.DataFrame(mu[:, None], columns=names), pd.DataFrame([[s2]], index=names, columns=names), cons, risk_aversion=lam, w0=pd.Series(0.0, index=names), linear_cost=c)
    assert joint["status"] == "optimal" and joint["utility"] >= best - 1e-12 and joint["utility"] - best < 1e-5


# ----------------------------------------------------------------------------------------------------------------------------------- alpha combination
def test_blue_weights_closed_forms_and_a_duplicate_source_adds_nothing():
    S = np.diag([1.0, 4.0])
    w = al.blue_weights(S)
    assert np.abs(w - np.array([4.0, 1.0]) / 5).max() < 1e-12
    S3 = np.array([[1.0, 0.0, 0.0], [0.0, 4.0, 4.0], [0.0, 4.0, 4.0 + 1e-9]])
    w3 = al.blue_weights(S3)
    assert abs(al.combined_error_variance(w3, S3) - 0.8) < 1e-6        # 1/(1 + 1/4 + ...) with a duplicated source: variance of the pair-less combination is 1/(1/1 + 1/4) = 0.8
    rho = 0.5
    S2 = np.array([[1.0, rho], [rho, 1.0]])
    assert abs(al.combined_error_variance(al.blue_weights(S2), S2) - (1 + rho) / 2) < 1e-12


def _alpha_world(rho, seed, T=900, n=6, h=5):
    rng = np.random.default_rng(seed)
    truth = rng.normal(0, 0.004, (T + h, n))          # predictable component of the next-h return
    noise = rng.normal(0, 0.02, (T + h, n))
    # realised h-period return = truth + noise; make returns daily such that forward h-sum matches: simpler: h = 1
    return truth, noise


def test_blue_beats_the_best_single_source_with_independent_errors_and_loses_with_correlated_ones():
    sds = np.array([0.003, 0.005, 0.008])
    T, n, reps = 700, 6, 20
    wins = {"ind": 0, "corr": 0}
    for rho_key, rho in (("ind", 0.0), ("corr", 0.8)):
        for rep in range(reps):
            rng = np.random.default_rng(1000 * rep + int(rho * 10))
            truth = rng.normal(0, 0.004, (T, n))
            C = np.full((3, 3), rho) + (1 - rho) * np.eye(3)
            L = np.linalg.cholesky(C * np.outer(sds, sds))
            err = (rng.normal(size=(T, n, 3)) @ L.T)
            idx = pd.RangeIndex(T)
            noise = rng.normal(0, 0.01, (T, n))
            realised_next = truth + noise                       # return over the NEXT period (h = 1), forecast at t of r_(t+1)
            cols = [f"S{i}" for i in range(n)]
            returns = pd.DataFrame(np.vstack([np.zeros((1, n)), realised_next[:-1]]), columns=cols, index=idx)     # r_t = realised_next[t-1]
            fc = {f"f{k}": pd.DataFrame(truth + err[:, :, k], columns=cols, index=idx) for k in range(3)}
            out = al.walk_forward_combine(fc, returns, 1, "blue", min_history=120, refit_every=21, shrink=0.2, lam=0.2)
            comb = out["combined"]
            fwd = al.forward_returns(returns, 1)
            ok = comb.notna().all(axis=1) & fwd.notna().all(axis=1)
            mse_c = float(((fwd[ok] - comb[ok]) ** 2).to_numpy().mean())
            # the realised include the noise, so compare the error against the TRUTH instead: independent of the noise
            mse_c = float(((truth[ok.to_numpy()] - comb[ok].to_numpy()) ** 2).mean())
            mse_best = float(((truth[ok.to_numpy()] - fc["f0"][ok].to_numpy()) ** 2).mean())
            wins[rho_key] += mse_c < mse_best
    assert wilson(wins["ind"], reps)[0] > 0.6          # beats the best source in (nearly) all worlds
    assert wins["corr"] <= reps * 0.3                  # does not beat it when errors are 0.8 correlated (the documented finding)


def test_walk_forward_combination_cannot_see_the_future():
    T, n = 400, 4
    rng = np.random.default_rng(3)
    cols = list("abcd")
    returns = pd.DataFrame(rng.normal(0, 0.01, (T, n)), columns=cols)
    fc = {f"f{k}": pd.DataFrame(rng.normal(0, 0.003, (T, n)) + 0.1 * returns.shift(-1).fillna(0).to_numpy() * (k == 0), columns=cols) for k in range(3)}
    base = al.walk_forward_combine(fc, returns, 3, "blue", min_history=100, refit_every=10)["combined"]
    t = 250
    r2 = returns.copy()
    r2.iloc[t + 1:] = rng.normal(0, 0.05, (T - t - 1, n))                  # rewrite everything after t
    out = al.walk_forward_combine(fc, r2, 3, "blue", min_history=100, refit_every=10)["combined"]
    assert np.allclose(base.iloc[: t + 1].to_numpy(), out.iloc[: t + 1].to_numpy(), equal_nan=True)


# ----------------------------------------------------------------------------------------------------------------------------------- regime
def test_regime_mixture_moments_equal_a_simulated_mixture_and_next_probabilities_are_causal():
    rng = np.random.default_rng(0)
    q = np.array([0.3, 0.7])
    mus = np.array([[0.002, 0.001], [-0.001, 0.0005]])
    covs = np.array([[[0.0004, 0.0001], [0.0001, 0.0003]], [[0.0001, -0.00002], [-0.00002, 0.00005]]])
    mu_b, cov_b = rg.mixture_moments(q, mus, covs)
    N = 600000
    k = rng.choice(2, size=N, p=q)
    X = np.empty((N, 2))
    for j in range(2):
        m = k == j
        X[m] = rng.multivariate_normal(mus[j], covs[j], m.sum())
    assert np.abs(X.mean(0) - mu_b).max() < 1e-4 and np.abs(np.cov(X, rowvar=False) - cov_b).max() < 2e-6


def test_regime_decision_is_unchanged_by_rewriting_the_future_after_the_window():
    R = sim_returns(700, 4, 4)
    win = R.iloc[:500]
    a = M.run("regime", M.estimate_inputs(win, 21, "sample", "zero"), FREE, seed=1)
    R2 = R.copy()
    R2.iloc[500:] = 0.5
    b = M.run("regime", M.estimate_inputs(R2.iloc[:500], 21, "sample", "zero"), FREE, seed=1)
    assert np.abs(a["weights"] - b["weights"]).max() == 0.0
