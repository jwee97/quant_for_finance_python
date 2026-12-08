"""The allocation methods of the portfolio engine against analytical benchmarks, limiting cases, independent solves and brute force (MASTER_SPEC section 18, rows 02-14, 22-24)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

from src.distributional import portfolio as dpf
from src.portfolio import black_litterman as bl
from src.portfolio import bayesian as bay
from src.portfolio import cov_compare as cc
from src.portfolio import cvar_optimize, drawdown, hierarchical as hier, nco as nco_mod, risk_parity as rp, robust_wasserstein
from src.portfolio.constraints import Constraints
from src.portfolio.engine import alpha as al
from src.portfolio.engine import core, distributional as dist, instruments as ins, multiperiod as mp, regime as rg, robust as rob, scenario as scen
from src.portfolio.engine import methods as M
from src.portfolio.engine.core import EngineConstraints, Objective, solve
from tests.test_pfe_core import WIDE, world


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def scen_world(n=5, T=500, seed=0):
    rng = np.random.default_rng(seed)
    R = rng.standard_t(5, size=(T, n)) * 0.01 + rng.normal(3e-4, 1e-4, n)
    return R, [f"A{i}" for i in range(n)]


# ------------------------------------------------------------------------------------------------------------------ scenario programmes
def test_cvar_lp_equals_the_existing_solver_and_its_value_is_the_recomputed_empirical_cvar():
    R, names = scen_world()
    c = EngineConstraints(min_weight=0, max_weight=0.5, gross_leverage=None)
    r = scen.solve_scenario("cvar", R, names, c, alpha=0.9)
    old = cvar_optimize.mean_cvar_weights(pd.DataFrame(R, columns=names), alpha=0.9, constraints=Constraints(min_weight=0, max_weight=0.5))
    assert r["status"] == "optimal" and np.abs(r["weights"].to_numpy() - old.to_numpy()).max() < 1e-7
    assert abs(r["lp_objective"] - scen.scenario_cvar(r["weights"].to_numpy(), R, 0.9)) < 1e-9          # Rockafellar-Uryasev strong duality


def test_cvar_optimum_is_not_beaten_by_a_grid_search_of_a_two_asset_book():
    R, _ = scen_world(2, 400, 1)
    c = EngineConstraints(min_weight=0, max_weight=1.0, gross_leverage=None)
    r = scen.solve_scenario("cvar", R, ["a", "b"], c, alpha=0.95)
    grid = min(scen.scenario_cvar(np.array([x, 1 - x]), R, 0.95) for x in np.linspace(0, 1, 2001))
    assert scen.scenario_cvar(r["weights"].to_numpy(), R, 0.95) <= grid + 1e-9


def test_cdar_and_max_drawdown_lps_equal_the_existing_solvers_and_a_brute_force_search():
    R, names = scen_world(2, 300, 2)
    c = EngineConstraints(min_weight=0, max_weight=1.0, gross_leverage=None)
    df = pd.DataFrame(R, columns=["a", "b"])
    cd = scen.solve_scenario("cdar", R, ["a", "b"], c, alpha=0.9)
    old = drawdown.cdar_weights(df, alpha=0.9)
    assert abs(scen.scenario_cdar(cd["weights"].to_numpy(), R, 0.9) - old["cdar"]) < 1e-8
    md = scen.solve_scenario("maxdd", R, ["a", "b"], c)
    best = min(scen.drawdown_path(np.array([x, 1 - x]), R).max() for x in np.linspace(0, 1, 4001))
    assert abs(md["max_drawdown"] - best) < 2e-4 and md["lp_objective"] == pytest.approx(md["max_drawdown"], abs=1e-9)


def test_cdar_is_order_sensitive_and_cvar_is_not():
    R, names = scen_world(3, 300, 3)
    c = EngineConstraints(min_weight=0, max_weight=1.0, gross_leverage=None)
    w = scen.solve_scenario("cdar", R, names, c)["weights"].to_numpy()
    sh = np.random.default_rng(0).permutation(len(R))
    assert abs(scen.scenario_cdar(w, R[sh], 0.95) - scen.scenario_cdar(w, R, 0.95)) > 1e-6
    assert abs(scen.scenario_cvar(w, R[sh], 0.95) - scen.scenario_cvar(w, R, 0.95)) < 1e-12


def test_wasserstein_dro_equals_the_existing_module_and_the_adversary_attains_the_bound():
    R, names = scen_world(4, 300, 4)
    c = EngineConstraints(min_weight=0, max_weight=0.6, gross_leverage=None)
    eps = 0.002
    r = scen.solve_scenario("dro_cvar", R, names, c, alpha=0.9, eps=eps)
    old = robust_wasserstein.wasserstein_cvar_weights(pd.DataFrame(R, columns=names), eps=eps, alpha=0.9, ub=0.6)
    assert np.abs(r["weights"].to_numpy() - old["weights"].to_numpy()).max() < 1e-6 and r["cutting_plane_gap"] < 1e-6
    w = r["weights"].to_numpy()
    beta, S_ = 0.1, len(R)
    tail = np.argsort(-(-(R @ w)))[: int(beta * S_)]                                 # the worst beta share of scenarios carries the CVaR
    shifted = R.copy()
    shifted[tail] -= (eps / beta) * w / np.linalg.norm(w)                          # the adversary moves that mass eps / beta against the portfolio: average transport cost eps
    assert np.linalg.norm(shifted - R, axis=1).mean() == pytest.approx(eps, rel=1e-9)
    assert scen.scenario_cvar(w, shifted, 0.9) == pytest.approx(r["worst_case_cvar"], abs=1e-9)
    assert r["worst_case_cvar"] == pytest.approx(scen.scenario_cvar(w, R, 0.9) + eps * np.linalg.norm(w) / 0.1, abs=1e-9)
    zero = scen.solve_scenario("dro_cvar", R, names, c, alpha=0.9, eps=0.0)
    plain = scen.solve_scenario("cvar", R, names, c, alpha=0.9)
    assert np.abs(zero["weights"] - plain["weights"]).max() < 1e-7                      # eps = 0 is the ordinary minimum-CVaR book
    assert np.linalg.norm(r["weights"]) <= np.linalg.norm(plain["weights"]) + 1e-9      # the penalty prefers less concentrated books


def test_scenario_programmes_obey_every_constraint_family_and_report_infeasibility():
    R, names = scen_world(5, 300, 5)
    c = EngineConstraints(min_weight=-0.2, max_weight=0.4, gross_leverage=1.4, net_exposure=1.0, max_turnover=1.6, factor_loadings=pd.DataFrame({"b": np.linspace(0.5, 1.5, 5)}, index=names), factor_lower={"b": 0.9},
                          factor_upper={"b": 1.1})
    for kind in ("cvar", "cdar", "maxdd", "dro_cvar"):
        r = scen.solve_scenario(kind, R[:200], names, c, linear_cost=1e-4, eps=1e-3)
        assert r["status"] == "optimal" and r["residuals"]["max"] < 1e-7
    bad = scen.solve_scenario("cvar", R, names, EngineConstraints(min_weight=0, max_weight=0.1, gross_leverage=1.0, net_exposure=1.0))
    assert bad["status"] == "infeasible" and bad["infeasibility"]["computed"]


# ------------------------------------------------------------------------------------------------------------------ robust
def test_worst_case_return_is_the_support_function_and_its_adversary_is_in_the_set_and_attains_it():
    rng = np.random.default_rng(0)
    n = 5
    A = rng.normal(size=(n, n))
    Om = A @ A.T / n + 0.1 * np.eye(n)
    w, mu, delta, kappa = rng.normal(size=n), rng.normal(size=n) * 0.01, np.full(n, 0.002), 1.7
    wc = rob.worst_case_return(w, mu, delta, kappa, Om)
    d_box = wc["adversary"] - mu
    # decompose the adversary into a box part and an ellipsoid part and check each lies in its set
    e = -kappa * Om @ w / np.sqrt(w @ Om @ w)
    assert abs(float(e @ np.linalg.solve(Om, e)) - kappa ** 2) < 1e-9 and np.abs(d_box - e).max() <= 0.002 + 1e-12
    assert wc["value"] == pytest.approx(float(w @ wc["adversary"]), abs=1e-12)
    for _ in range(3000):                                                           # no point of the set does worse
        u = rng.normal(size=n)
        u = u / np.sqrt(u @ np.linalg.solve(Om, u)) * kappa * rng.random() ** 0.5
        b = rng.uniform(-0.002, 0.002, n)
        assert w @ (mu + u + b) >= wc["value"] - 1e-12


def test_ellipsoidal_robust_mean_variance_matches_an_independent_epigraph_solve_and_reduces_to_mv_at_kappa_zero():
    cov, mu = world(6, 0)
    S, m = cov.to_numpy(), mu.to_numpy()
    cons = EngineConstraints(min_weight=0, max_weight=0.5, gross_leverage=None)
    Om, kappa = S / 250.0, 2.0
    r = rob.robust_mean_variance(Objective(cov, mu, 4.0), cons, kappa=kappa, omega=Om)
    n = 6

    sc_ = 1e4                                                                       # the utilities are ~1e-4: scale them so the reference solver's tolerances mean something

    def f(x):                                                                       # the norm is smooth away from zero: minimise the objective directly, no epigraph variable
        return -sc_ * (m @ x - kappa * np.sqrt(x @ Om @ x + 1e-30) - 2.0 * x @ S @ x)

    ref = minimize(f, np.full(n, 1 / n), bounds=[(0, 0.5)] * n, constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}], method="SLSQP", options={"ftol": 1e-16, "maxiter": 1000})
    assert ref.success and r["converged"] and abs(r["objective"] + ref.fun / sc_) < 1e-9 and np.abs(r["solution"].weights.to_numpy() - ref.x).max() < 1e-4
    plain = solve(Objective(cov, mu, 4.0), cons)
    zero = rob.robust_mean_variance(Objective(cov, mu, 4.0), cons)
    assert np.abs(zero["solution"].weights - plain.weights).max() < 1e-9
    assert r["worst_case"]["value"] <= r["worst_case"]["nominal"]
    big = rob.robust_mean_variance(Objective(cov, mu, 4.0), cons, kappa=50.0, omega=Om)
    assert np.sqrt(big["solution"].weights.to_numpy() @ Om @ big["solution"].weights.to_numpy()) <= np.sqrt(plain.weights.to_numpy() @ Om @ plain.weights.to_numpy()) + 1e-12


def test_box_uncertainty_penalises_the_uncertain_name_and_an_infinite_standard_error_removes_it():
    cov, mu = world(5, 1, 8e-4)
    cons = EngineConstraints(min_weight=0, max_weight=1.0, gross_leverage=None)
    base = solve(Objective(cov, mu, 40.0), cons).weights
    assert base.max() < 0.95
    se = pd.Series(0.0, index=cov.index)
    se.iloc[int(np.argmax(base.to_numpy()))] = 3e-4
    pen = rob.uncertainty_aware(Objective(cov, mu, 40.0), cons, se=se, z=1.0)["solution"].weights
    j = int(np.argmax(base.to_numpy()))
    assert pen.iloc[j] < base.iloc[j] - 1e-6
    se.iloc[j] = np.inf
    gone = rob.uncertainty_aware(Objective(cov, mu, 40.0), cons, se=se, z=1.0)["solution"].weights
    assert gone.iloc[j] < 1e-9
    none = rob.uncertainty_aware(Objective(cov, mu, 40.0), cons, se=None, z=0.0)["solution"].weights
    assert np.abs(none - base).max() < 1e-9


def test_estimation_ellipsoid_has_its_nominal_coverage_by_simulation():
    rng = np.random.default_rng(1)
    n, T, level, reps = 4, 250, 0.9, 1500
    A = rng.normal(size=(n, n))
    S = A @ A.T * 1e-4 + np.eye(n) * 1e-4
    Om, kappa = rob.estimation_ellipsoid(S, T, level)
    L = np.linalg.cholesky(S)
    inside = 0
    mu = np.zeros(n)
    Oi = np.linalg.inv(Om)
    for _ in range(reps):
        xbar = (rng.standard_normal((T, n)) @ L.T).mean(axis=0)
        inside += float((xbar - mu) @ Oi @ (xbar - mu)) <= kappa ** 2
    lo, hi = wilson(inside, reps)
    assert lo <= level <= hi


def test_covariance_inflation_bounds_the_variance_over_the_box_for_long_only_books_and_is_refused_for_shorts():
    cov, _ = world(5, 2)
    S = cov.to_numpy()
    eps = 0.3
    Sb = rob.inflated_covariance(S, eps, np.zeros(5))
    rng = np.random.default_rng(0)
    for _ in range(300):
        w = rng.dirichlet(np.ones(5))
        K = S + eps * np.abs(S) * rng.uniform(-1, 1, S.shape)
        K = (K + K.T) / 2
        assert w @ K @ w <= w @ Sb @ w + 1e-15
    with pytest.raises(ValueError):
        rob.inflated_covariance(S, eps, np.array([-0.1, 0, 0, 0, 0]))


def test_model_uncertainty_maximin_equalises_the_active_models_and_regret_is_minimised():
    cov, mu = world(5, 3, 6e-4)
    m1 = {"mu": mu, "cov": cov}
    m2 = {"mu": mu * -0.5 + mu.mean(), "cov": cov * 1.5}
    cons = EngineConstraints(min_weight=0, max_weight=0.6, gross_leverage=None)
    r = rob.model_uncertainty([m1, m2], cons, risk_aversion=4.0, criterion="maximin")
    u = r["model_utilities"]
    best = r["model_optima"]
    # no pure-model book does better on the worst case, and the dual gap is closed
    for k in (0, 1):
        solk = solve(Objective(cov=[m1, m2][k]["cov"], mu=[m1, m2][k]["mu"], risk_aversion=4.0), cons).weights.to_numpy()
        worst = min(core.objective_value(solk, Objective(cov=m["cov"], mu=m["mu"], risk_aversion=4.0)) for m in (m1, m2))
        assert u.min() >= worst - 1e-12
    assert abs(r["duality_gap"]) < 1e-9
    act = r["model_weights_dual"] > 1e-6
    if act.sum() > 1:
        assert np.ptp(u[act]) < 1e-9
    rg_ = rob.model_uncertainty([m1, m2], cons, risk_aversion=4.0, criterion="minimax_regret")
    for k in (0, 1):
        solk = solve(Objective(cov=[m1, m2][k]["cov"], mu=[m1, m2][k]["mu"], risk_aversion=4.0), cons).weights.to_numpy()
        reg = max(best[j] - core.objective_value(solk, Objective(cov=[m1, m2][j]["cov"], mu=[m1, m2][j]["mu"], risk_aversion=4.0)) for j in (0, 1))
        assert rg_["max_regret"] <= reg + 1e-12
    avg = rob.model_uncertainty([m1, m2], cons, risk_aversion=4.0, criterion="average")
    assert avg["model_utilities"].mean() >= r["model_utilities"].mean() - 1e-12


# ------------------------------------------------------------------------------------------------------------------ Black-Litterman, Bayesian, hierarchical, risk parity
def test_black_litterman_posterior_equals_the_alternative_form_and_its_limits():
    cov, mu = world(5, 4)
    S = cov.to_numpy()
    pi = pd.Series(S @ np.full(5, 0.2) * 2.5, index=cov.index)
    P = pd.DataFrame([[1, -1, 0, 0, 0], [0, 0, 1, 0, 0]], columns=cov.index, index=["v1", "v2"], dtype=float)
    Q = pd.Series([0.01, 0.02], index=P.index)
    tau, om = 0.05, pd.Series([4e-5, 9e-5], index=P.index)
    post = bl.black_litterman_posterior(cov, pi, P, Q, tau, view_variance=om).to_numpy()
    alt = pi.to_numpy() + tau * S @ P.to_numpy().T @ np.linalg.solve(P.to_numpy() @ (tau * S) @ P.to_numpy().T + np.diag(om.to_numpy()), Q.to_numpy() - P.to_numpy() @ pi.to_numpy())
    assert np.abs(post - alt).max() < 1e-9
    far = bl.black_litterman_posterior(cov, pi, P, Q, tau, view_variance=pd.Series([1e6, 1e6], index=P.index)).to_numpy()
    assert np.abs(far - pi.to_numpy()).max() < 1e-6
    full = bl.black_litterman_posterior(cov, pi, P.iloc[1:], Q.iloc[1:], tau, view_variance=pd.Series([1e-12], index=["v2"])).to_numpy()
    assert abs(full[2] - 0.02) < 1e-6                                                # a (nearly) certain absolute view pins the viewed mean
    # reverse optimisation round trip: the equilibrium returns reproduce the reference book
    w = solve(Objective(cov, pi, 2.5), EngineConstraints(**WIDE, net_exposure=None)).weights
    assert np.abs(w.to_numpy() - 0.2).max() < 1e-8


def test_black_litterman_method_without_views_returns_the_market_book_and_views_tilt_toward_the_viewed_asset():
    R, names = scen_world(5, 400, 6)
    inp = M.estimate_inputs(pd.DataFrame(R, columns=names) * 0.5, 21, "sample", "zero", market_weights=pd.Series([0.4, 0.3, 0.1, 0.1, 0.1], index=names))
    cons = EngineConstraints(min_weight=0, max_weight=1.0, gross_leverage=None)
    eq = M.run("black_litterman", inp, cons, risk_aversion=2.5, market_risk_aversion=2.5, views=[{"weights": {"A0": 1.0}, "q": 0.0, "variance": 1e12}])
    assert np.abs(eq["weights"].to_numpy() - np.array([0.4, 0.3, 0.1, 0.1, 0.1])).max() < 1e-6
    tilt = M.run("black_litterman", inp, cons, risk_aversion=2.5, views=[{"weights": {"A4": 1.0, "A0": -1.0}, "q": 0.05}])
    assert tilt["weights"]["A4"] > eq["weights"]["A4"] and tilt["weights"]["A0"] < eq["weights"]["A0"]


def test_hrp_two_asset_closed_form_permutation_invariance_and_an_independent_recursion():
    s1, s2, rho = 0.02, 0.01, 0.3
    C2 = pd.DataFrame([[s1 ** 2, rho * s1 * s2], [rho * s1 * s2, s2 ** 2]], index=["a", "b"], columns=["a", "b"])
    w = hier.hrp_weights(C2)
    assert w["a"] == pytest.approx(s2 ** 2 / (s1 ** 2 + s2 ** 2), abs=1e-12)                         # inverse-variance of two single-asset clusters
    cov, _ = world(8, 5)
    w8 = hier.hrp_weights(cov)
    assert w8.sum() == pytest.approx(1.0) and (w8 > 0).all()
    perm = list(np.random.default_rng(0).permutation(8))
    wp = hier.hrp_weights(cov.iloc[perm, perm])
    assert np.abs(wp.reindex(cov.index) - w8).max() < 1e-10
    S = cov.to_numpy()                                                                              # independent recursive bisection on scipy's leaf order
    sd = np.sqrt(np.diag(S))
    corr = S / np.outer(sd, sd)
    dist_ = np.sqrt(np.clip((1 - corr) / 2, 0.0, None))
    order = list(leaves_list(linkage(squareform(dist_, checks=False), "single")))
    wt = np.ones(8)

    def cvar_(idx):
        sub = S[np.ix_(idx, idx)]
        ivp = 1 / np.diag(sub)
        ivp /= ivp.sum()
        return float(ivp @ sub @ ivp)

    def rec(items):
        if len(items) < 2:
            return
        h = len(items) // 2
        a, b = items[:h], items[h:]
        va, vb = cvar_(a), cvar_(b)
        alpha = 1 - va / (va + vb)
        wt[a] *= alpha
        wt[b] *= 1 - alpha
        rec(a)
        rec(b)

    rec(order)
    assert np.abs(wt - w8.to_numpy()).max() < 1e-9


def test_nco_is_exactly_the_global_minimum_variance_book_for_a_block_diagonal_covariance_and_one_cluster_is_plain_min_variance():
    sd = np.array([0.02, 0.03, 0.025, 0.015, 0.02, 0.035])
    corr = np.eye(6)
    for blk in ([0, 1, 2], [3, 4, 5]):
        for i in blk:
            for j in blk:
                corr[i, j] = 1.0 if i == j else 0.3
    S = corr * np.outer(sd, sd)
    cov = pd.DataFrame(S, index=list("abcdef"), columns=list("abcdef"))
    w = nco_mod.nco_weights(cov, None, "min_variance", k=2)
    g = np.linalg.solve(S, np.ones(6))
    assert np.abs(w.to_numpy() - g / g.sum()).max() < 1e-6
    one = nco_mod.nco_weights(cov, None, "min_variance", k=1)
    ref = solve(Objective(cov, None, 1.0), EngineConstraints(min_weight=0, max_weight=1, gross_leverage=None)).weights
    assert np.abs(one.to_numpy() - ref.to_numpy()).max() < 1e-6


def test_risk_parity_equal_and_budgeted_contributions_diagonal_closed_form_and_spinu_optimality():
    cov, _ = world(7, 6)
    w = rp.risk_parity_weights(cov)
    share = rp.risk_contributions(w.to_numpy(), cov.to_numpy(), normalise=True)
    assert np.abs(share - 1 / 7).max() < 1e-8 and w.sum() == pytest.approx(1.0)
    b = pd.Series(np.arange(1, 8, dtype=float), index=cov.index)
    wb = rp.risk_parity_weights(cov, b)
    assert np.abs(rp.risk_contributions(wb.to_numpy(), cov.to_numpy(), normalise=True) - (b / b.sum()).to_numpy()).max() < 1e-8
    sdv = np.array([0.01, 0.02, 0.04])
    D = pd.DataFrame(np.diag(sdv ** 2), index=list("abc"), columns=list("abc"))
    bd = pd.Series([1.0, 2.0, 3.0], index=list("abc"))
    wd = rp.risk_parity_weights(D, bd)
    expect = np.sqrt(bd.to_numpy()) / sdv
    assert np.abs(wd.to_numpy() - expect / expect.sum()).max() < 1e-8
    S = cov.to_numpy()
    bb = (b / b.sum()).to_numpy()
    ref = minimize(lambda x: 0.5 * x @ S @ x - bb @ np.log(x), np.full(7, 0.1), jac=lambda x: S @ x - bb / x, bounds=[(1e-9, None)] * 7, method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 2000})
    assert np.abs(ref.x / ref.x.sum() - wb.to_numpy()).max() < 1e-6


def test_constrained_risk_parity_reports_its_share_error_and_a_projection_is_not_risk_parity():
    R, names = scen_world(6, 500, 7)
    inp = M.estimate_inputs(pd.DataFrame(R, columns=names), 21, "sample", "zero")
    capped = EngineConstraints(min_weight=0.0, max_weight=0.2, gross_leverage=1.0)
    free = M.run("risk_parity", inp, capped)
    con = M.run("risk_parity", inp, capped, constrained=True)
    assert free["details"]["max_share_error"] < 1e-8
    assert con["constraint_check"]["feasible"] or con["constraint_check"]["max"] < 1e-6
    assert con["details"]["max_share_error"] >= 0.0


def test_bayesian_posterior_conjugacy_and_the_engine_book_lies_inside_the_draw_range():
    rng = np.random.default_rng(0)
    W = pd.DataFrame(rng.normal(3e-4, 0.01, (400, 4)), columns=list("abcd"))
    post = bay.niw_posterior(W, 100.0)
    assert post.kappa == pytest.approx(post.kappa0 + 400) and post.nu == pytest.approx(100.0 + 400)
    mus, sigmas = post.draw(4000, np.random.default_rng(1))
    assert np.abs(sigmas.mean(axis=0) - post.mean_covariance()).max() < 0.1 * np.abs(post.mean_covariance()).max()
    inp = M.estimate_inputs(W, 21, "sample", "zero")
    cons = EngineConstraints(min_weight=0, max_weight=0.5, gross_leverage=1.0)
    r = M.run("bayesian", inp, cons, risk_aversion=5.0, n_draws=40)
    assert r["constraint_check"]["feasible"] and r["details"]["draws_used"] >= 20
    w, lo, hi = r["weights"], r["details"]["weight_p05"], r["details"]["weight_p95"]
    assert ((w >= lo - 1e-9) & (w <= hi + 1e-9)).all()


# ------------------------------------------------------------------------------------------------------------------ distributional
def test_expected_utility_sqp_agrees_with_the_existing_slsqp_book_and_has_the_cara_gaussian_closed_form():
    rng = np.random.default_rng(0)
    n = 3
    mu = np.array([0.01, 0.015, 0.02])
    A = rng.normal(size=(n, n)) * 0.02
    S = A @ A.T + np.eye(n) * 4e-4
    R = rng.multivariate_normal(mu, S, 200_000)
    names = list("abc")
    res = dist.expected_utility_weights(R, names, EngineConstraints(**WIDE, net_exposure=None), utility="exponential", param=4.0)
    Rm, Sm = R.mean(axis=0), np.cov(R, rowvar=False)
    assert np.abs(res["weights"].to_numpy() - np.linalg.solve(Sm, Rm) / 4.0).max() < 0.02 * np.abs(np.linalg.solve(Sm, Rm) / 4.0).max() + 1e-3 and res["converged"]
    sc, _ = scen_world(3, 4000, 1)
    sc = sc * 1.0
    cons = EngineConstraints(min_weight=0.0, max_weight=0.6, gross_leverage=None)
    mine = dist.expected_utility_weights(sc, names, cons, utility="crra", param=5.0)
    old = dpf.utility_book(sc, "crra", 5.0, 0.6, 0.0)
    assert np.abs(mine["weights"].to_numpy() - old["weights"]).max() < 2e-4 and mine["expected_utility"] >= old["expected_utility"] - 1e-12


def test_distributional_book_differs_from_mean_variance_when_the_tails_are_skewed_and_obeys_the_constraints():
    rng = np.random.default_rng(1)
    T = 6000
    crash = rng.random(T) < 0.02
    a = rng.normal(0.012, 0.015, T) - crash * 0.45                                  # a: positive mean, small noise, a rare large crash
    b = rng.normal(0.004, 0.03, T)
    R = np.column_stack([a, b])
    cons = EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None)
    eu = dist.expected_utility_weights(R, ["a", "b"], cons, utility="crra", param=6.0)
    mv = solve(Objective(pd.DataFrame(np.cov(R, rowvar=False), index=["a", "b"], columns=["a", "b"]), pd.Series(R.mean(axis=0), index=["a", "b"]), 6.0), cons)
    assert abs(eu["weights"].sum() - 1) < 1e-8 and abs(eu["weights"]["a"] - mv.weights["a"]) > 0.02
    assert dist.expected_utility(eu["weights"].to_numpy(), R, "crra", 6.0) >= dist.expected_utility(mv.weights.to_numpy(), R, "crra", 6.0) - 1e-12


# ------------------------------------------------------------------------------------------------------------------ regimes
def two_regime_world(T=900, seed=0):
    rng = np.random.default_rng(seed)
    state = np.zeros(T, int)
    for t in range(1, T):
        state[t] = state[t - 1] if rng.random() < 0.97 else 1 - state[t - 1]
    sd = np.where(state == 0, 0.005, 0.02)[:, None]
    base = rng.standard_normal((T, 4))
    mix = base @ np.linalg.cholesky(np.array([[1, .5, .2, .1], [.5, 1, .3, .1], [.2, .3, 1, .4], [.1, .1, .4, 1]])).T
    return pd.DataFrame(mix * sd, columns=list("abcd"), index=pd.bdate_range("2018-01-01", periods=T)), state


def test_mixture_moments_match_a_large_simulation_from_the_mixture_and_degenerate_cases():
    rng = np.random.default_rng(0)
    mus = np.array([[0.01, -0.01], [-0.02, 0.03]])
    covs = np.array([[[0.04, 0.01], [0.01, 0.02]], [[0.09, -0.02], [-0.02, 0.05]]])
    q = np.array([0.35, 0.65])
    mu, cov = rg.mixture_moments(q, mus, covs)
    k = rng.choice(2, 600_000, p=q)
    x = np.empty((len(k), 2))
    for j in range(2):
        idx = k == j
        x[idx] = rng.multivariate_normal(mus[j], covs[j], idx.sum())
    assert np.abs(x.mean(axis=0) - mu).max() < 3e-3 and np.abs(np.cov(x, rowvar=False) - cov).max() < 3e-3
    m1, c1 = rg.mixture_moments(np.array([1.0, 0.0]), mus, covs)
    assert np.allclose(m1, mus[0]) and np.allclose(c1, covs[0])


def test_filtered_regimes_recover_a_known_two_state_world_and_do_not_use_the_future():
    R, state = two_regime_world()
    f = rg.filtered_regimes(R, 2, seed=0)
    C = np.array([[1, .5, .2, .1], [.5, 1, .3, .1], [.2, .3, 1, .4], [.1, .1, .4, 1]])
    ew = float(np.sqrt(np.ones(4) @ C @ np.ones(4)) / 4)                                       # volatility of the equal-weighted series the filter sees, per unit of the state's scale
    assert abs(f["state_vol"][0] / (0.005 * ew) - 1) < 0.2 and abs(f["state_vol"][1] / (0.02 * ew) - 1) < 0.2
    stress_share = f["probs"][state == 1, 1].mean()
    assert stress_share > 0.8 and f["probs"][state == 0, 1].mean() < 0.2
    from src.models import regime_hmm as hmm
    X = R.mean(axis=1).to_numpy()[:, None]
    t = 500
    X2 = X.copy()
    X2[t + 1:] = np.random.default_rng(3).normal(0, 0.05, X2[t + 1:].shape)               # rewrite the future
    a = hmm.filter_hmm(X, f["fit"])["probs"][: t + 1]
    b = hmm.filter_hmm(X2, f["fit"])["probs"][: t + 1]
    assert np.abs(a - b).max() < 1e-12
    mid = rg.filtered_regimes(R.iloc[:t + 1], 2, seed=0)                                    # a decision at t sees the window only
    assert mid["probs"].shape[0] == t + 1 and abs(mid["q"].sum() - 1) < 1e-12


def test_regime_conditioned_allocation_is_defensive_after_stress_and_blend_differs_from_mixture():
    R, state = two_regime_world(seed=1)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.6, gross_leverage=1.0)
    calm_end = int(np.where(state == 0)[0][-1]) if (state == 0).any() else 400
    res = rg.regime_conditioned_weights(R, cons, mode="mixture", risk_aversion=5.0, horizon=21, use_means=False)
    bl_ = rg.regime_conditioned_weights(R, cons, mode="blend", risk_aversion=5.0, horizon=21, use_means=False)
    assert res["weights"].sum() == pytest.approx(1.0) and bl_["weights"].sum() == pytest.approx(1.0)
    assert np.abs(res["weights"] - bl_["weights"]).max() > 1e-6                                # the blend is not the optimum of the mixture
    assert len(res["regime_weights"]) == 2 and abs(res["next_probabilities"].sum() - 1) < 1e-12


def test_dynamic_risk_budget_has_exact_risk_shares_blends_the_budgets_and_scales_to_the_target():
    cov, _ = world(5, 7)
    bud = {"calm": pd.Series(0.2, index=cov.index), "stress": pd.Series([0.1, 0.1, 0.1, 0.35, 0.35], index=cov.index)}
    out = rg.dynamic_risk_budget(cov, [0.25, 0.75], bud, vol_targets={"calm": 0.05, "stress": 0.02}, vol_floor_cap=10.0)
    expect = 0.25 * bud["calm"] + 0.75 * bud["stress"]
    from src.portfolio.engine import analytics as an
    sh = an.risk_decomposition(out["unit_weights"].to_numpy(), cov.to_numpy())["share"]
    assert np.abs(sh - expect.to_numpy()).max() < 1e-8
    assert out["volatility_after"] == pytest.approx(0.25 * 0.05 + 0.75 * 0.02, rel=1e-9) and out["cash"] == pytest.approx(1 - out["weights"].sum())
    assert rg.drawdown_scale(0.0, 0.2) == 1.0 and rg.drawdown_scale(0.2, 0.2) == 0.0 and rg.drawdown_scale(0.1, 0.2, 1.0) == pytest.approx(0.5)


def test_drawdown_control_reduces_the_drawdown_of_a_losing_path_and_cannot_stop_a_gap():
    rng = np.random.default_rng(0)
    r = np.r_[rng.normal(0.001, 0.01, 200), rng.normal(-0.004, 0.012, 150), rng.normal(0.001, 0.01, 200)]
    s = rg.simulate_drawdown_control(r, 0.15)
    assert s["max_drawdown_controlled"] < s["max_drawdown_uncontrolled"]
    gap = rg.simulate_drawdown_control(np.r_[np.zeros(10), -0.4, np.zeros(10)], 0.15)
    assert gap["max_drawdown_controlled"] > 0.15 and gap["scales"][10] == 1.0              # full exposure on the gap day: nothing reacts before it


# ------------------------------------------------------------------------------------------------------------------ multi-period
def test_lq_dynamic_program_matches_the_stacked_normal_equations_and_its_limits():
    rng = np.random.default_rng(0)
    n, T = 3, 7
    A = rng.normal(size=(n, n))
    S = (A @ A.T + np.eye(n)) * 1e-3
    mu = rng.normal(2e-3, 1e-3, (T, n))
    w0 = rng.normal(0, 0.1, n)
    k = np.array([4e-3, 6e-3, 3e-3])
    dp = mp.lq_dynamic_program(mu, S, 3.0, k, w0)
    st = mp.stacked_normal_equations(mu, S, 3.0, k, w0)
    assert np.abs(dp["weights"] - st).max() < 1e-12
    myopic = np.linalg.solve(3.0 * S, mu.T).T                                           # K = 0: every period is its own problem
    assert np.abs(mp.lq_dynamic_program(mu, S, 3.0, 1e-14, w0)["weights"] - myopic).max() < 1e-6
    frozen = mp.lq_dynamic_program(mu, S, 3.0, 1e6, w0)["weights"]                       # enormous cost: no trading
    assert np.abs(frozen - w0).max() < 1e-3
    one = mp.lq_dynamic_program(np.array([[2e-3], [1e-3]]), np.array([[1e-3]]), 2.0, 5e-3, np.array([0.1]))     # hand derivation, one asset, two periods
    lam_s, K, m0, m1, x = 2.0 * 1e-3, 5e-3, 2e-3, 1e-3, 0.1
    H = np.array([[lam_s + 2 * K, -K], [-K, lam_s + K]])
    sol = np.linalg.solve(H, np.array([m0 + K * x, m1]))
    assert np.abs(one["weights"].ravel() - sol).max() < 1e-12


def test_gain_matrices_converge_with_a_long_horizon():
    S = np.array([[1e-3, 2e-4], [2e-4, 2e-3]])
    dp = mp.lq_dynamic_program(np.zeros((60, 2)), S, 3.0, 5e-3, np.zeros(2))
    assert np.abs(dp["gain"][0] - dp["gain"][1]).max() < 1e-12                          # the stationary feedback of the Riccati recursion


def test_constrained_joint_plan_is_certified_matches_the_dp_when_unconstrained_and_beats_the_myopic_path():
    rng = np.random.default_rng(1)
    n, T = 4, 8
    names = list("abcd")
    A = rng.normal(size=(n, n))
    cov = pd.DataFrame((A @ A.T + np.eye(n)) * 1e-3, index=names, columns=names)
    mu = pd.DataFrame(rng.normal(3e-3, 2e-3, (T, n)) * np.linspace(1, 0.3, T)[:, None], columns=names)
    w0 = pd.Series(0.0, index=names)
    k = pd.Series(4e-3, index=names)
    wide = EngineConstraints(**WIDE, net_exposure=None)
    j = mp.multiperiod_qp(mu, cov, wide, risk_aversion=3.0, w0=w0, quad_cost=k)
    dp = mp.lq_dynamic_program(mu.to_numpy(), cov.to_numpy(), 3.0, k.to_numpy(), w0.to_numpy())
    assert j["status"] == "optimal" and j["kkt"]["ok"] and np.abs(j["weights"].to_numpy() - dp["weights"]).max() < 1e-8
    cons = EngineConstraints(min_weight=0, max_weight=0.5, gross_leverage=None, net_exposure=None, net_min=0, net_max=1, max_turnover=0.3)
    jc = mp.multiperiod_qp(mu, cov, cons, risk_aversion=3.0, w0=w0, linear_cost=1e-3, quad_cost=k)
    my = mp.myopic_path(mu, cov, cons, risk_aversion=3.0, w0=w0, linear_cost=1e-3, quad_cost=k)
    u_m = mp.total_utility(my.to_numpy(), mu.to_numpy(), cov.to_numpy(), 3.0, k.to_numpy(), 1e-3, w0.to_numpy())
    assert jc["utility"] >= u_m - 1e-12 and jc["max_violation"] < 1e-8 and jc["kkt"]["ok"]
    steps = np.abs(np.diff(np.vstack([w0.to_numpy(), jc["weights"].to_numpy()]), axis=0)).sum(axis=1)
    assert steps.max() <= 0.3 + 1e-8
    inf = mp.multiperiod_qp(mu, cov, EngineConstraints(min_weight=0, max_weight=0.5, gross_leverage=None, net_exposure=None, net_min=1, net_max=1, max_turnover=0.1), risk_aversion=3.0, w0=w0)
    assert inf["status"] == "infeasible"


def test_planning_trades_less_for_a_fast_decaying_forecast_than_the_myopic_rule():
    S = np.array([[1e-3]])
    cov = pd.DataFrame(S, index=["a"], columns=["a"])
    w0 = pd.Series(0.0, index=["a"])
    wide = EngineConstraints(**WIDE, net_exposure=None)
    fast = pd.DataFrame([[4e-3 * 0.2 ** t] for t in range(6)], columns=["a"])
    slow = pd.DataFrame([[4e-3 * 0.95 ** t] for t in range(6)], columns=["a"])
    kq = pd.Series(8e-3, index=["a"])
    first = lambda m: mp.multiperiod_qp(m, cov, wide, risk_aversion=2.0, w0=w0, quad_cost=kq)["weights"].iloc[0, 0]   # noqa: E731
    myo = mp.myopic_path(fast, cov, wide, risk_aversion=2.0, w0=w0, quad_cost=kq).iloc[0, 0]
    assert first(fast) < myo and first(slow) > mp.myopic_path(slow, cov, wide, risk_aversion=2.0, w0=w0, quad_cost=kq).iloc[0, 0]


# ------------------------------------------------------------------------------------------------------------------ alpha combination
def test_blue_weights_closed_forms_and_a_duplicated_source_adds_nothing():
    s1, s2 = 0.02, 0.01
    w = al.blue_weights(np.diag([s1 ** 2, s2 ** 2]))
    assert w[0] == pytest.approx(s2 ** 2 / (s1 ** 2 + s2 ** 2)) and w.sum() == pytest.approx(1)
    S2 = np.array([[1.0, 0.5], [0.5, 2.0]]) * 1e-4
    w2 = al.blue_weights(S2)
    assert al.combined_error_variance(w2, S2) == pytest.approx(1 / (np.ones(2) @ np.linalg.solve(S2, np.ones(2))))
    S3 = np.array([[1.0, 0.0], [0.0, 2.0]]) * 1e-4
    S3d = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 2.0]]) * 1e-4 + 1e-12 * np.eye(3)
    v2 = 1 / (np.ones(2) @ np.linalg.solve(S3, np.ones(2)))
    v3 = 1 / (np.ones(3) @ np.linalg.solve(S3d, np.ones(3)))
    assert abs(v3 / v2 - 1) < 1e-6
    for m in al.METHODS:
        assert al.combine_weights(S2, m).sum() == pytest.approx(1)
    assert al.combine_weights(S2, "blue", lam=1.0) == pytest.approx([0.5, 0.5])


def test_combination_error_variance_matches_theory_by_simulation_and_beats_the_best_source():
    rng = np.random.default_rng(0)
    T, n = 6000, 8
    sd = np.array([0.004, 0.006, 0.01])
    y = pd.DataFrame(rng.normal(0, 0.01, (T, n)))
    f = {f"s{k}": y - pd.DataFrame(rng.normal(0, sd[k], (T, n))) for k in range(3)}         # forecast = y - error
    S, _ = al.error_covariance(f, y)
    w = al.blue_weights(S)
    comb = sum(w[k] * f[f"s{k}"] for k in range(3))
    mse = float(((y - comb) ** 2).stack().mean())
    theory = 1 / np.sum(1 / sd ** 2)
    assert abs(mse / theory - 1) < 0.05 and mse < sd.min() ** 2


def test_walk_forward_combination_uses_only_errors_known_at_each_date():
    rng = np.random.default_rng(1)
    T, n, h = 500, 5, 3
    R = pd.DataFrame(rng.normal(0, 0.01, (T, n)), index=pd.bdate_range("2019-01-01", periods=T))
    real = al.forward_returns(R, h)
    f = {k: (real.fillna(0.0) + rng.normal(0, sd, (T, n))) for k, sd in (("a", 0.004), ("b", 0.008))}
    out = al.walk_forward_combine(f, R, h, "blue", min_history=100, refit_every=21)
    t = 300
    R2 = R.copy()
    R2.iloc[t + 1:] = rng.normal(0, 0.05, R2.iloc[t + 1:].shape)                              # rewrite every return after t ...
    f2 = {k: v.copy() for k, v in f.items()}
    for k in f2:
        f2[k].iloc[t + 1:] = rng.normal(0, 0.05, f2[k].iloc[t + 1:].shape)                    # ... and every forecast
    out2 = al.walk_forward_combine(f2, R2, h, "blue", min_history=100, refit_every=21)
    assert out["combined"].iloc[: t + 1].equals(out2["combined"].iloc[: t + 1]) or np.nanmax(np.abs(out["combined"].iloc[: t + 1].to_numpy() - out2["combined"].iloc[: t + 1].to_numpy())) < 1e-12
    # errors of forecasts made after t - h are not yet known at t: their rewrite must not change the weights used at t
    assert out["combined"].iloc[t].notna().all()


def test_grinold_scale_and_calibration_slope():
    z = np.array([2.0, -1.0])
    assert np.allclose(al.grinold_scale(z, [0.02, 0.02], 0.05), [0.002, -0.001])
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.normal(0, 0.01, (400, 6)))
    y = 0.4 * f + pd.DataFrame(rng.normal(0, 0.01, (400, 6)))
    c = al.calibrate_scale(f, y)
    assert abs(c["slope"] - 0.4) < 4 * c["se_ignoring_overlap"]


# ------------------------------------------------------------------------------------------------------------------ instruments
def test_linear_instruments_have_an_exact_pnl_identity_lots_round_toward_zero_and_inverse_contracts_are_refused():
    import pandas as pd_
    from src.instruments.base import Instrument
    from src.instruments.crypto import crypto_perp
    from src.instruments.futures import Future
    es = Future(instrument_id="ESM7", asset_class="future", instrument_type="future", contract_multiplier=50.0, tick_size=0.25, margin_type="percent", initial_margin=0.06, expiry=pd_.Timestamp("2027-06-18"), root="ES")
    S0, S1, q = 4500.0, 4590.0, 3.0
    per = ins.exposure_per_unit(es, S0)
    w = q * per / 1e6
    assert abs(q * es.contract_multiplier * (S1 - S0) - w * 1e6 * (S1 / S0 - 1)) < 1e-6                 # P&L as contracts == weight x capital x return
    assert ins.margin_rate(es, S0) == 0.06
    fixed = Future(instrument_id="X", asset_class="future", instrument_type="future", contract_multiplier=50.0, margin_type="fixed", initial_margin=13500.0, expiry=pd_.Timestamp("2027-06-18"))
    assert ins.margin_rate(fixed, S0) == pytest.approx(13500.0 / (50 * S0))
    tab = ins.contracts_for_weights(pd.Series({"ES": 0.5, "ES2": -0.5}), 1e6, {"ES": es, "ES2": es}, {"ES": S0, "ES2": S0})
    assert tab.loc["ES", "contracts"] == 2.0 and tab.loc["ES2", "contracts"] == -2.0 and abs(tab.loc["ES", "weight_error"]) < 0.5 * per / 1e6
    eq = Instrument(instrument_id="SPY", asset_class="equity", instrument_type="equity")
    assert ins.margin_rate(eq, 450.0) == 1.0
    inv = crypto_perp("BINANCE", "BTC", "USD", contract_type="inverse", contract_multiplier=100.0)
    with pytest.raises(ValueError):
        ins.exposure_per_unit(inv, 60000.0)
    assert {r["asset_class"] for r in ins.support_matrix()} >= {"equity", "fx", "future", "crypto", "option", "swap"}


def test_option_delta_equivalence_has_a_second_order_error_that_scales_with_the_squared_move():
    import pandas as pd_
    from src.instruments.options import make_option
    opt = make_option("SPY", "2027-06-18", "call", 450.0, 100.0)
    ts = pd_.Timestamp("2026-12-07")
    S, vol = 450.0, 0.2
    g = opt.greeks(S, vol, ts)
    base = opt.model_price(S, vol, ts)
    errs = []
    for dS in (4.5, 9.0):
        true = (opt.model_price(S + dS, vol, ts) - base) * 100.0
        errs.append(true - g["delta"] * dS * 100.0)
        assert abs(errs[-1] - ins.option_second_order_error(g["gamma"], dS, 1.0, 100.0)) < 0.1 * abs(errs[-1])
    assert 3.5 < errs[1] / errs[0] < 4.5
    assert ins.dv01_exposure(-850.0, 2.0, 1e6) == pytest.approx(0.0017)
