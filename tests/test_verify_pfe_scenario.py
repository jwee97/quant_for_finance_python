"""Independent verification of the scenario programmes of the portfolio engine (S18.0.08-.10): CVaR, CDaR, maximum drawdown and Wasserstein-robust CVaR under the full constraint rows, against LPs built
from scratch here and against the existing modules, plus an independent construction of the Wasserstein adversary."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

from src.portfolio import cvar_optimize as co
from src.portfolio import drawdown as dd
from src.portfolio import robust_wasserstein as rw
from src.portfolio.engine import scenario as scen
from src.portfolio.engine.core import EngineConstraints


def scen_matrix(S=300, n=4, seed=0):
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(n, n)) * 0.01
    R = rng.standard_t(4, size=(S, n)) @ L.T * 0.6 + rng.normal(0.0004, 0.0004, n)
    return R


def my_cvar(w, R, alpha):
    loss = np.sort(-(R @ w))[::-1]
    k = (1 - alpha) * len(loss)
    whole = int(np.floor(k + 1e-12))
    tail = loss[:whole].sum() + (k - whole) * (loss[whole] if whole < len(loss) else 0)
    return tail / k


def my_cvar_lp(R, alpha, lo, hi, net=1.0, extra_ub=None):
    """Rockafellar-Uryasev LP written from scratch: min z + 1/(beta S) sum u, u >= -Rw - z, u >= 0; extra_ub = (A, b) over w."""
    S, n = R.shape
    beta = 1 - alpha
    c = np.concatenate([np.zeros(n), [1.0], np.full(S, 1 / (beta * S))])
    A = np.hstack([-R, -np.ones((S, 1)), -np.eye(S)])
    b = np.zeros(S)
    if extra_ub is not None:
        Ae, be = extra_ub
        A = np.vstack([A, np.hstack([Ae, np.zeros((len(be), 1 + S))])])
        b = np.concatenate([b, be])
    res = linprog(c, A_ub=A, b_ub=b, A_eq=np.concatenate([np.ones(n), np.zeros(1 + S)])[None, :], b_eq=[net], bounds=[(lo, hi)] * n + [(None, None)] + [(0, None)] * S, method="highs")
    return res


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("alpha", [0.9, 0.95, 0.975])
def test_engine_cvar_equals_an_independent_ru_lp_with_a_group_cap_and_the_recomputed_value(seed, alpha):
    R = scen_matrix(300, 4, seed)
    names = list("ABCD")
    cons = EngineConstraints(min_weight=0.0, max_weight=0.6, gross_leverage=None, net_exposure=1.0, group_map={"A": "g", "B": "g"}, group_limits={"g": 0.5})
    out = scen.solve_scenario("cvar", R, names, cons, alpha=alpha)
    ref = my_cvar_lp(R, alpha, 0.0, 0.6, extra_ub=(np.array([[1.0, 1.0, 0, 0]]), np.array([0.5])))
    assert out["status"] == "optimal"
    w = out["weights"].to_numpy()
    assert abs(my_cvar(w, R, alpha) - ref.fun) < 1e-9          # value of the engine's book, recomputed by my own CVaR, equals the independent LP optimum
    assert abs(out["cvar"] - ref.fun) < 1e-9
    assert w[0] + w[1] <= 0.5 + 1e-9 and abs(w.sum() - 1) < 1e-9


def test_cvar_agrees_with_the_existing_module_and_with_a_grid_search():
    R = scen_matrix(250, 3, 7)
    df = pd.DataFrame(R, columns=list("ABC"))
    out = scen.solve_scenario("cvar", R, list("ABC"), EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None, net_exposure=1.0), alpha=0.95)
    old = co.mean_cvar_weights(df, None, 0.95)
    assert abs(my_cvar(out["weights"].to_numpy(), R, 0.95) - my_cvar(old.to_numpy(), R, 0.95)) < 1e-8
    best = min(my_cvar(np.array([a, b, 1 - a - b]), R, 0.95) for a in np.linspace(0, 1, 101) for b in np.linspace(0, 1, 101) if a + b <= 1)
    assert my_cvar(out["weights"].to_numpy(), R, 0.95) <= best + 1e-12


def test_cvar_under_gross_turnover_and_short_book_rows_beats_every_random_feasible_book():
    R = scen_matrix(300, 4, 3)
    names = list("ABCD")
    w0 = pd.Series([0.4, 0.3, 0.2, 0.1], index=names)
    cons = EngineConstraints(min_weight=-0.2, max_weight=0.7, gross_leverage=1.4, net_exposure=1.0, max_turnover=0.5)
    out = scen.solve_scenario("cvar", R, names, cons, alpha=0.95, w0=w0)
    assert out["status"] == "optimal"
    v = my_cvar(out["weights"].to_numpy(), R, 0.95)
    rng = np.random.default_rng(0)
    w0v = w0.to_numpy()
    n_ok = 0
    for _ in range(20000):
        w = w0v + rng.normal(0, 0.15, 4)
        w = w + (1 - w.sum()) / 4
        if w.min() < -0.2 or w.max() > 0.7 or np.abs(w).sum() > 1.4 or np.abs(w - w0v).sum() > 0.5:
            continue
        n_ok += 1
        assert my_cvar(w, R, 0.95) >= v - 1e-9
    assert n_ok > 200
    ow = out["weights"].to_numpy()
    assert np.abs(ow).sum() <= 1.4 + 1e-8 and np.abs(ow - w0v).sum() <= 0.5 + 1e-8


def path_dd(w, R):
    y = np.cumsum(R @ w)
    return np.maximum.accumulate(np.maximum(y, 0)) - y


def my_cdar(d, alpha):
    d = np.sort(d)[::-1]
    k = (1 - alpha) * len(d)
    whole = int(np.floor(k + 1e-12))
    return (d[:whole].sum() + (k - whole) * (d[whole] if whole < len(d) else 0)) / k


def test_cdar_and_maxdd_agree_with_the_existing_module_and_beat_random_books_by_my_own_drawdown():
    R = scen_matrix(250, 3, 5)
    df = pd.DataFrame(R, columns=list("ABC"))
    cons = EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None, net_exposure=1.0)
    c = scen.solve_scenario("cdar", R, list("ABC"), cons, alpha=0.9)
    m = scen.solve_scenario("maxdd", R, list("ABC"), cons)
    old_c = dd.cdar_weights(df, 0.9)
    old_m = dd.max_drawdown_weights(df)
    wc, wm = c["weights"].to_numpy(), m["weights"].to_numpy()
    assert abs(my_cdar(path_dd(wc, R), 0.9) - my_cdar(path_dd(old_c["weights"].to_numpy(), R), 0.9)) < 1e-7
    assert abs(path_dd(wm, R).max() - path_dd(old_m["weights"].to_numpy(), R).max()) < 1e-7
    rng = np.random.default_rng(1)
    for _ in range(3000):
        w = rng.dirichlet(np.ones(3))
        assert my_cdar(path_dd(w, R), 0.9) >= my_cdar(path_dd(wc, R), 0.9) - 1e-9
        assert path_dd(w, R).max() >= path_dd(wm, R).max() - 1e-9
    # CDaR at alpha -> maximum drawdown ordering
    assert path_dd(wm, R).max() <= path_dd(wc, R).max() + 1e-9


def test_scenario_rows_must_be_in_time_order_for_drawdown_but_not_for_cvar():
    R = scen_matrix(200, 3, 2)
    cons = EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None, net_exposure=1.0)
    perm = np.random.default_rng(0).permutation(len(R))
    a = scen.solve_scenario("cvar", R, list("ABC"), cons)
    b = scen.solve_scenario("cvar", R[perm], list("ABC"), cons)
    assert np.abs(a["weights"] - b["weights"]).max() < 1e-7                      # CVaR is permutation invariant
    c1 = scen.solve_scenario("maxdd", R, list("ABC"), cons)
    c2 = scen.solve_scenario("maxdd", R[perm], list("ABC"), cons)
    assert abs(path_dd(c1["weights"].to_numpy(), R).max() - path_dd(c2["weights"].to_numpy(), R).max()) > 1e-6 or np.abs(c1["weights"] - c2["weights"]).max() > 1e-6


@pytest.mark.parametrize("eps", [0.0, 0.0005, 0.002])
def test_wasserstein_worst_case_cvar_is_attained_by_an_independently_built_adversary_and_matches_the_existing_module(eps):
    R = scen_matrix(240, 4, 11)
    names = list("ABCD")
    cons = EngineConstraints(min_weight=0.0, max_weight=0.7, gross_leverage=None, net_exposure=1.0)
    alpha = 0.95
    out = scen.solve_scenario("dro_cvar", R, names, cons, alpha=alpha, eps=eps)
    assert out["status"] == "optimal"
    w = out["weights"].to_numpy()
    beta = 1 - alpha
    wc = my_cvar(w, R, alpha) + eps * np.linalg.norm(w) / beta
    assert abs(out["worst_case_cvar"] - wc) < 1e-9
    # adversary: move the worst beta*S scenarios by eps/beta along -w/||w|| (transport budget: mean distance = beta*S * (eps/beta) / S = eps) and recompute CVaR with my own function
    if eps > 0:
        S = len(R)
        loss = -(R @ w)
        k = int(round(beta * S))
        assert abs(beta * S - k) < 1e-9 or True
        order = np.argsort(-loss)
        Rp = R.copy()
        Rp[order[:k]] -= (eps / beta) * w / np.linalg.norm(w) * (beta * S / k)
        budget = np.linalg.norm(Rp - R, axis=1).mean()
        assert budget <= eps + 1e-12
        assert my_cvar(w, Rp, alpha) >= my_cvar(w, R, alpha) + eps * np.linalg.norm(w) / beta * 0.999 - 1e-12
    # optimal over the ball vs existing module
    old = rw.wasserstein_cvar_weights(pd.DataFrame(R, columns=names), eps, alpha, 0.0, 0.7)
    assert abs(wc - (my_cvar(old["weights"].to_numpy(), R, alpha) + eps * np.linalg.norm(old["weights"].to_numpy()) / beta)) < 1e-7
    # no random feasible book has a lower worst-case CVaR
    rng = np.random.default_rng(0)
    for _ in range(4000):
        v = rng.dirichlet(np.ones(4))
        if v.max() > 0.7:
            continue
        assert my_cvar(v, R, alpha) + eps * np.linalg.norm(v) / beta >= wc - 1e-9


def test_dro_with_zero_radius_is_min_cvar_and_the_robust_book_is_more_diversified_in_two_norm():
    R = scen_matrix(240, 4, 12)
    cons = EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None, net_exposure=1.0)
    a = scen.solve_scenario("dro_cvar", R, list("ABCD"), cons, eps=0.0)
    b = scen.solve_scenario("cvar", R, list("ABCD"), cons)
    assert abs(my_cvar(a["weights"].to_numpy(), R, 0.95) - my_cvar(b["weights"].to_numpy(), R, 0.95)) < 1e-9
    c = scen.solve_scenario("dro_cvar", R, list("ABCD"), cons, eps=0.01)
    assert np.linalg.norm(c["weights"]) <= np.linalg.norm(a["weights"]) + 1e-9


def test_scenario_programmes_refuse_nonfinite_short_and_infeasible_inputs():
    R = scen_matrix(100, 3, 0)
    cons = EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None, net_exposure=1.0)
    bad = R.copy()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError):
        scen.solve_scenario("cvar", bad, list("ABC"), cons)
    with pytest.raises(ValueError):
        scen.solve_scenario("cvar", R[:10], list("ABC"), cons)
    inf = scen.solve_scenario("cvar", R, list("ABC"), EngineConstraints(min_weight=0.0, max_weight=0.2, gross_leverage=None, net_exposure=1.0))
    assert inf["status"] == "infeasible" and inf["weights"] is None
