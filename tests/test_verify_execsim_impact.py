"""Independent verification of the impact models (S19.0.05, .06): Almgren-Chriss (exact discrete), Obizhaeva-Wang, Kyle, and the claim about ``src/microstructure/execution.py``.

References are the verifier's own derivations:
* AC: the expected shortfall is built from the DEFINITION of the price process (permanent impact moves later trade prices, temporary impact is paid on each trade) and minimised as a quadratic program whose
  gradient and Hessian are obtained by finite differences, so neither eta~ nor the module's linear system is used;
* OW: the block-book dynamics are simulated explicitly (displacement, decay, execution against the block) instead of using the quadratic form;
* Kyle: the Gaussian projection and the insider's first-order condition are derived by hand.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.execution_sim import impact as imp
from src.microstructure import execution as me


# ---------------------------------------------------------------------------------------------------------------------------------- Almgren-Chriss from the definition
def ac_expected_from_definition(p: imp.ACParams, x):
    """E[C] for the sale of holdings x (x_0 = X, x_N = 0), from the process: S_k = S_{k-1} + noise - gamma n_k; received price per share at trade k = S_{k-1} - (eps sgn n_k + eta n_k / tau)."""
    x = np.asarray(x, float)
    n = x[:-1] - x[1:]
    perm = p.gamma * sum(n[k] * n[:k].sum() for k in range(p.N))                # earlier trades moved the price at which later trades happen
    temp = sum(n[k] * (p.eps * np.sign(n[k]) + p.eta / p.tau * n[k]) for k in range(p.N))
    return perm + temp


def ac_variance_from_definition(p: imp.ACParams, x):
    """C's noise part is - sum_k n_k sum_{j<k} s xi_j = - s sum_j xi_j (sum_{k>j} n_k) = - s sum_j xi_j x_j (x_j = shares still held after trade j)."""
    x = np.asarray(x, float)
    return p.sigma ** 2 * p.tau * float((x[1:] ** 2).sum())                      # includes x_N = 0


def objective_from_definition(p: imp.ACParams, inner):
    full = np.concatenate([[p.X], inner, [0.0]])
    return ac_expected_from_definition(p, full) + p.lam * ac_variance_from_definition(p, full)


def solve_qp_by_finite_differences(p: imp.ACParams):
    """Minimise the objective over x_1..x_{N-1}: for a quadratic the central-difference gradient and Hessian are exact up to rounding: solve H x = -g(0) ... via Newton from zero."""
    m = p.N - 1
    h = p.X * 1e-3
    f = lambda v: objective_from_definition(p, v)                              # noqa: E731
    z = imp.twap(p)[1:-1].copy()                                                 # inside the monotone region: the eps sum|n| term is smooth there
    g = np.zeros(m)
    H = np.zeros((m, m))
    f0 = f(z)
    for i in range(m):
        ei = np.zeros(m)
        ei[i] = h
        fp, fm = f(z + ei), f(z - ei)
        g[i] = (fp - fm) / (2 * h)
        H[i, i] = (fp - 2 * f0 + fm) / h ** 2
        for j in range(i):
            ej = np.zeros(m)
            ej[j] = h
            H[i, j] = H[j, i] = (f(z + ei + ej) - f(z + ei - ej) - f(z - ei + ej) + f(z - ei - ej)) / (4 * h * h)
    return np.concatenate([[p.X], z + np.linalg.solve(H, -g), [0.0]])


AC_CASES = [
    dict(X=1e5, T=5.0, N=5, sigma=0.3, gamma=2.5e-7, eta=2.5e-6, eps=0.0625, lam=1e-6),
    dict(X=1e5, T=5.0, N=20, sigma=0.3, gamma=2.5e-7, eta=2.5e-6, eps=0.0625, lam=1e-6),
    dict(X=5e4, T=2.0, N=8, sigma=0.9, gamma=1e-6, eta=4e-6, eps=0.0, lam=5e-6),
    dict(X=2e5, T=10.0, N=12, sigma=0.15, gamma=0.0, eta=1e-5, eps=0.1, lam=2e-5),
    dict(X=1e5, T=5.0, N=2, sigma=0.3, gamma=2.5e-7, eta=2.5e-6, eps=0.0625, lam=1e-6),
    dict(X=1e5, T=5.0, N=10, sigma=0.3, gamma=2.5e-7, eta=2.5e-6, eps=0.0625, lam=0.0),
    dict(X=1e5, T=1.0, N=6, sigma=2.0, gamma=1e-7, eta=1e-6, eps=0.0, lam=1e-4),
]


@pytest.mark.parametrize("kw", AC_CASES)
def test_exact_discrete_optimum_equals_independent_quadratic_program(kw):
    p = imp.ACParams(**kw)
    mine = solve_qp_by_finite_differences(p)
    theirs = imp.ac_optimal(p)
    numeric = imp.ac_optimal_numeric(p)
    assert np.abs(mine - theirs).max() / p.X < 1e-6
    assert np.abs(theirs - numeric).max() / p.X < 1e-12
    # holdings are decreasing from X to 0
    assert theirs[0] == pytest.approx(p.X) and abs(theirs[-1]) < 1e-9 * p.X and np.all(np.diff(theirs) <= 1e-9 * p.X)


@pytest.mark.parametrize("kw", AC_CASES)
def test_cost_split_sums_and_matches_definition_for_random_schedules(kw):
    p = imp.ACParams(**kw)
    rng = np.random.default_rng(5)
    for _ in range(20):
        inner = np.sort(rng.uniform(0, p.X, p.N - 1))[::-1] if rng.random() < 0.5 else rng.uniform(-0.3 * p.X, 1.3 * p.X, p.N - 1)   # also non-monotone schedules with buy-backs
        x = np.concatenate([[p.X], inner, [0.0]])
        c = imp.ac_cost(p, x)
        assert c["expected_cost"] == pytest.approx(ac_expected_from_definition(p, x), rel=1e-12, abs=1e-9)
        assert c["permanent"] + c["temporary_fixed"] + c["temporary_linear"] == pytest.approx(c["expected_cost"], rel=1e-14)
        assert c["paper_form"] == pytest.approx(c["expected_cost"], rel=1e-12, abs=1e-9)           # the paper's eta~ form equals the origin-based split
        assert c["variance"] == pytest.approx(ac_variance_from_definition(p, x), rel=1e-12)
        assert c["objective"] == pytest.approx(c["expected_cost"] + p.lam * c["variance"], rel=1e-14)


@pytest.mark.parametrize("kw", AC_CASES[:4])
def test_optimum_beats_random_schedules_and_twap_on_the_objective(kw):
    p = imp.ACParams(**kw)
    opt = imp.ac_cost(p, imp.ac_optimal(p))["objective"]
    assert opt <= imp.ac_cost(p, imp.twap(p))["objective"] + 1e-9
    rng = np.random.default_rng(1)
    base = imp.ac_optimal(p)
    for _ in range(300):
        pert = base.copy()
        pert[1:-1] += rng.normal(0, 0.05 * p.X, p.N - 1)
        assert imp.ac_cost(p, pert)["objective"] >= opt - 1e-7 * abs(opt)


def test_frontier_properties_cost_up_risk_down_and_lambda_zero_is_twap():
    p0 = imp.ACParams(X=1e5, T=5.0, N=20, sigma=0.3, gamma=2.5e-7, eta=2.5e-6, eps=0.0625, lam=0.0)
    assert np.allclose(imp.ac_optimal(p0), imp.twap(p0), atol=1e-8)
    lams = np.logspace(-9, -3, 25)
    E, S, first = [], [], []
    for lam in lams:
        p = imp.ACParams(**{**p0.__dict__, "lam": float(lam)})
        x = imp.ac_optimal(p)
        c = imp.ac_cost(p, x)
        E.append(c["expected_cost"])
        S.append(c["std"])
        first.append(x[0] - x[1])
    E, S, first = map(np.array, (E, S, first))
    assert np.all(np.diff(E) >= -1e-9) and np.all(np.diff(S) <= 1e-9) and np.all(np.diff(first) >= -1e-9)      # more risk aversion: dearer, safer, front-loaded
    # TWAP has the lowest expected cost among all schedules when eps sum|n| is schedule independent (monotone) and eta~ > 0
    assert E[0] >= imp.ac_cost(p0, imp.twap(p0))["expected_cost"] - 1e-9
    # frontier point is not dominated: no random monotone schedule has both lower E and lower std than the frontier point with the same std (check through the objective for every lambda)
    rng = np.random.default_rng(2)
    for lam in lams[::6]:
        p = imp.ACParams(**{**p0.__dict__, "lam": float(lam)})
        opt = imp.ac_cost(p, imp.ac_optimal(p))["objective"]
        for _ in range(100):
            x = np.concatenate([[p.X], np.sort(rng.uniform(0, p.X, p.N - 1))[::-1], [0.0]])
            assert imp.ac_cost(p, x)["objective"] >= opt - 1e-7 * opt
    # very high risk aversion: nearly all sold in the first interval
    p = imp.ACParams(**{**p0.__dict__, "lam": 1.0})
    x = imp.ac_optimal(p)
    assert (x[0] - x[1]) / p.X > 0.99


def test_discrete_kappa_relation_and_continuum_limit():
    for N in (10, 100, 1000):
        p = imp.ACParams(X=1e5, T=5.0, N=N, sigma=0.3, gamma=2.5e-7, eta=2.5e-6, eps=0.0, lam=1e-6)
        kt = np.sqrt(p.lam * p.sigma ** 2 / p.eta_tilde)
        k = imp.ac_kappa(p)
        assert np.cosh(k * p.tau) == pytest.approx(1.0 + 0.5 * (kt * p.tau) ** 2, rel=1e-12)       # the defining relation, checked by me
        assert k == pytest.approx(kt, rel=(kt * p.tau) ** 2 / 12 + 1e-9)
    assert imp.ac_kappa(imp.ACParams(X=1, T=1, N=5, sigma=0.0, gamma=0, eta=1.0, lam=1.0)) == 0.0


def test_ac_inputs_are_validated_including_the_eta_tilde_guard():
    bad = [dict(X=0, T=1, N=2, sigma=1, gamma=0, eta=1), dict(X=1, T=0, N=2, sigma=1, gamma=0, eta=1), dict(X=1, T=1, N=0, sigma=1, gamma=0, eta=1), dict(X=1, T=1, N=2, sigma=-1, gamma=0, eta=1),
           dict(X=1, T=1, N=2, sigma=1, gamma=-1, eta=1), dict(X=1, T=1, N=2, sigma=1, gamma=0, eta=0), dict(X=1, T=1, N=2, sigma=1, gamma=10.0, eta=1.0)]       # last: eta~ = 1 - 10 * 0.5 / 2 < 0
    for kw in bad:
        with pytest.raises(ValueError):
            imp.ACParams(**kw)
    with pytest.raises(ValueError):
        imp.ACParams(X=1, T=1, N=2, sigma=1, gamma=0, eta=1, eps=0, lam=0).__class__(X=float("nan"), T=1, N=2, sigma=1, gamma=0, eta=1)
    p = imp.ACParams(X=100.0, T=1.0, N=4, sigma=1.0, gamma=0.0, eta=1.0)
    with pytest.raises(ValueError):
        imp.ac_cost(p, np.array([100, 80, 60, 40, 10.0]))                      # x_N != 0
    with pytest.raises(ValueError):
        imp.ac_cost(p, np.array([90, 80, 60, 40, 0.0]))                        # x_0 != X


def test_simulation_with_my_own_price_process_matches_the_formulas():
    """Re-simulate the sale with my own code (different random stream) and compare mean and standard deviation with ac_cost within 4 standard errors."""
    p = imp.ACParams(X=1e5, T=5.0, N=10, sigma=0.3, gamma=2.5e-7, eta=2.5e-6, eps=0.0625, lam=1e-6)
    x = imp.ac_optimal(p)
    n = x[:-1] - x[1:]
    rng = np.random.default_rng(2024)
    M = 120_000
    S = np.full(M, 50.0)
    cash = np.zeros(M)
    for k in range(p.N):
        cash += n[k] * (S - (p.eps + p.eta / p.tau * n[k]))
        S = S + p.sigma * np.sqrt(p.tau) * rng.standard_normal(M) - p.gamma * n[k]
    C = p.X * 50.0 - cash
    c = imp.ac_cost(p, x)
    se = C.std(ddof=1) / np.sqrt(M)
    assert abs(C.mean() - c["expected_cost"]) < 4 * se
    assert C.std(ddof=1) == pytest.approx(c["std"], rel=0.02)
    # and the module's own simulator
    s = imp.simulate_ac(p, x, 50_000, seed=1)
    assert s["identity_gap"] < 1e-6
    assert abs(s["mean"] - c["expected_cost"]) < 4 * s["se"]


# ---------------------------------------------------------------------------------------------------------------------------------- the existing module src/microstructure/execution.py
def _module_deterministic_expected_cost(trades, sigma, eta, gamma, tau, n_paths=2000, seed=4, s0=100.0):
    """The module's own simulator, path by path, with its noise reproduced from the same stream: shortfall minus noise is deterministic, and is the module's TRUE expected cost."""
    out = me.implementation_shortfall(trades, sigma, eta, gamma, tau, s0=s0, n_paths=n_paths, seed=seed)
    rng = np.random.default_rng(seed)
    xi = np.stack([rng.standard_normal(n_paths) for _ in range(len(trades))])           # draw order of the module: one vector per step
    steps = sigma * np.sqrt(tau) * xi
    cum = np.cumsum(steps, axis=0) - steps                                              # noise accumulated BEFORE each trade
    noise = -(cum * trades[:, None]).sum(axis=0)
    return out["shortfall"] - noise


@pytest.mark.parametrize("N", [5, 10, 20])
def test_module_simulator_is_exactly_the_origin_based_cost_pathwise(N):
    X, T, sigma, gamma, eta, lam = 1e5, 5.0, 0.3, 2.5e-7, 2.5e-6, 1e-6
    sch = me.almgren_chriss_schedule(X, T, N, sigma, eta, lam)
    tr = -np.diff(sch["holdings"].to_numpy())
    det = _module_deterministic_expected_cost(tr, sigma, eta, gamma, T / N)
    want = 0.5 * gamma * (X ** 2 - (tr ** 2).sum()) + eta * (tr ** 2).sum() / (T / N)
    assert np.abs(det - want).max() < 1e-6 * want


@pytest.mark.xfail(strict=True, reason="DEFECT M1 (medium; existing module, previously verified rows S11 'execution timing'): src/microstructure/execution.expected_cost_and_variance returns 0.5 gamma X^2 + eta sum n_k^2/tau "
                   "but the module's OWN simulator (implementation_shortfall: price after trade k includes the permanent impact of trades 1..k, trade k+1 is sold at it) has the exact expectation "
                   "0.5 gamma (X^2 - sum n^2) + eta sum n^2/tau = formula - (gamma/2) sum n_k^2 (verified path by path, noise removed: test_module_simulator_is_exactly_the_origin_based_cost_pathwise). "
                   "The formula overstates the expected cost by (gamma/2) sum n^2: 253.6 on 6322 (4.0%) at N=5 with X=1e5, T=5, gamma=2.5e-7, eta=2.5e-6; it vanishes as tau -> 0 only.")
def test_module_expected_cost_formula_equals_the_cost_of_its_own_simulator():
    X, T, sigma, gamma, eta, lam, N = 1e5, 5.0, 0.3, 2.5e-7, 2.5e-6, 1e-6, 5
    sch = me.almgren_chriss_schedule(X, T, N, sigma, eta, lam)
    tr = -np.diff(sch["holdings"].to_numpy())
    det = _module_deterministic_expected_cost(tr, sigma, eta, gamma, T / N)
    f = me.expected_cost_and_variance(sch, sigma, eta, gamma)["expected_cost"]
    assert f == pytest.approx(float(det.mean()), rel=1e-6)


@pytest.mark.xfail(strict=True, reason="DEFECT M2 (low-medium; same module): the schedule uses the continuous kappa = sqrt(lam sigma^2 / eta) and eta in place of the discrete kappa from cosh(kappa tau) = 1 + kappa~^2 tau^2/2 with "
                   "eta~ = eta - gamma tau / 2, so it is not the minimiser of the discrete objective the module itself evaluates: the exact discrete optimum differs by 0.24% of X at N=5 (X=1e5, T=5, sigma=0.3, "
                   "gamma=2.5e-7, eta=2.5e-6, lam=1e-6; error ~ 1/N with gamma > 0, ~1/N^2 with gamma = 0). The docstring says 'continuous approximation' for kappa, but the cost it reports is presented as exact.")
def test_module_schedule_is_the_exact_discrete_optimum():
    X, T, sigma, gamma, eta, lam, N = 1e5, 5.0, 0.3, 2.5e-7, 2.5e-6, 1e-6, 5
    p = imp.ACParams(X=X, T=T, N=N, sigma=sigma, gamma=gamma, eta=eta, eps=0.0, lam=lam)
    xm = me.almgren_chriss_schedule(X, T, N, sigma, eta, lam)["holdings"].to_numpy()
    assert np.abs(xm - imp.ac_optimal(p)).max() / X < 1e-6


def test_module_schedule_error_vanishes_second_order_without_permanent_impact_first_order_with_it():
    X, T, sigma, eta, lam = 1e5, 5.0, 0.3, 2.5e-6, 1e-6
    for gamma, expected_ratio in ((0.0, 100.0), (2.5e-7, 10.0)):
        errs = {}
        for N in (5, 50, 500):
            p = imp.ACParams(X=X, T=T, N=N, sigma=sigma, gamma=gamma, eta=eta, eps=0.0, lam=lam)
            xm = me.almgren_chriss_schedule(X, T, N, sigma, eta, lam)["holdings"].to_numpy()
            errs[N] = np.abs(xm - imp.ac_optimal(p)).max() / X
        assert errs[5] > errs[50] > errs[500]
        assert errs[5] / errs[50] == pytest.approx(expected_ratio, rel=0.2) and errs[50] / errs[500] == pytest.approx(expected_ratio, rel=0.2), (gamma, errs)
    # with gamma = 0 the gap is only the cosh vs exp discretisation of kappa (second order); with gamma > 0 the module also uses eta instead of eta~ = eta - gamma tau / 2 (first order in tau)


# ---------------------------------------------------------------------------------------------------------------------------------- Obizhaeva-Wang
def ow_simulate_block_book(times, shares, q, rho):
    """Explicit dynamics: the ask is raised by x/q per executed share block (block-shaped book of depth q), the displacement decays exponentially at rate rho; a trade of x pays the average price
    over the block it consumes: (deviation before + x / (2 q)) per share."""
    D, t_prev, cost = 0.0, times[0], 0.0
    for t, x in zip(times, shares):
        D *= np.exp(-rho * (t - t_prev))
        cost += x * (D + x / (2.0 * q))
        D += x / q
        t_prev = t
    return cost


@pytest.mark.parametrize("X,T,q,rho,n", [(1e5, 1.0, 1e6, 5.0, 400), (2e5, 2.0, 5e5, 1.0, 100), (5e4, 0.5, 2e6, 20.0, 50)])
def test_obizhaeva_wang_cost_optimum_and_closed_forms(X, T, q, rho, n):
    r = imp.ow_optimal(X, T, n, q, rho)
    t, x = r["times"], r["shares"]
    # (1) the explicit dynamics reproduce the cost of the optimum
    assert ow_simulate_block_book(t, x, q, rho) == pytest.approx(r["cost"], rel=1e-9)
    # (2) closed form of the sum of the inverse: 1 + n tanh(rho T / (2n))
    S = 1.0 + n * np.tanh(rho * T / (2.0 * n)) if rho > 0 else 1.0 + 0.0 * n
    if rho > 0:
        assert r["ones_Einv_ones"] == pytest.approx(S, rel=1e-9)
        assert r["cost"] == pytest.approx(X ** 2 / (2 * q * S), rel=1e-9)
        # continuous limit
        assert r["continuous"]["cost"] == pytest.approx(X ** 2 / (q * (rho * T + 2.0)), rel=1e-12)
        assert r["cost"] >= r["continuous"]["cost"] * (1 - 1e-12)             # discrete grid cannot beat the continuous program
        assert r["cost"] == pytest.approx(r["continuous"]["cost"], rel=2.0 * (rho * T / n) ** 2 + 1e-9)
    # (3) feasibility and local optimality
    assert x.sum() == pytest.approx(X, rel=1e-12)
    rng = np.random.default_rng(0)
    for _ in range(200):
        d = rng.normal(0, 0.02 * X, len(x))
        d -= d.mean()
        assert ow_simulate_block_book(t, x + d, q, rho) >= r["cost"] - 1e-9 * r["cost"]
    # (4) the optimum is block, constant rate, block: interior shares equal; ends are larger
    if rho > 0 and n >= 10:
        inner = x[1:-1]
        assert np.ptp(inner) < 1e-6 * X
        assert x[0] == pytest.approx(x[-1], rel=1e-9)
        assert x[0] == pytest.approx(X / (rho * T + 2.0), rel=0.6 * (rho * T / n) + 1e-3)


def test_obizhaeva_wang_reported_numbers_1428_58_vs_1428_57_derived_by_me():
    X, T, q, rho = 1e5, 1.0, 1e6, 5.0
    cont = X ** 2 / (q * (rho * T + 2.0))
    assert round(cont, 2) == 1428.57
    n = 400
    disc = X ** 2 / (2 * q * (1 + n * np.tanh(rho * T / (2 * n))))
    assert round(disc, 2) == 1428.58
    r = imp.ow_optimal(X, T, n, q, rho)
    assert round(r["cost"], 2) == 1428.58 and round(r["continuous"]["cost"], 2) == 1428.57
    even = np.full(n + 1, X / (n + 1))
    assert round(imp.ow_cost(r["times"], even, q, rho), 1) == 1599.7
    assert imp.ow_cost([0.0], [X], q, 0.0) == pytest.approx(X ** 2 / (2 * q) * 1.0)   # a single block of X: X^2 / (2q) = 5000
    assert imp.ow_cost([0.0], [X], q, 0.0) == pytest.approx(5000.0)
    # instantaneous resilience: cost of N equal blocks at the same time = X^2 / (2q) regardless of the split ... with rho -> inf each block is independent: N blocks cost X^2/(2 q N)
    assert imp.ow_cost(np.arange(10) * 1.0, np.full(10, X / 10), q, 1e9) == pytest.approx(X ** 2 / (2 * q * 10), rel=1e-6)
    # no resilience: the displacement never decays; cost is X^2 / (2q) however you split
    assert imp.ow_cost(np.arange(10) * 1.0, np.full(10, X / 10), q, 0.0) == pytest.approx(X ** 2 / (2 * q), rel=1e-12)


def test_obizhaeva_wang_inputs_are_validated():
    for kw in (dict(X=0, T=1, n=5, q=1, rho=1), dict(X=1, T=0, n=5, q=1, rho=1), dict(X=1, T=1, n=0, q=1, rho=1), dict(X=1, T=1, n=5, q=0, rho=1), dict(X=1, T=1, n=5, q=1, rho=-1)):
        with pytest.raises(ValueError):
            imp.ow_optimal(**kw)
    with pytest.raises(ValueError):
        imp.ow_cost([1.0, 0.0], [1.0, 1.0], 1.0, 1.0)                              # decreasing times
    with pytest.raises(ValueError):
        imp.ow_cost([0.0], [1.0, 2.0], 1.0, 1.0)


# ---------------------------------------------------------------------------------------------------------------------------------- Kyle
def test_kyle_equilibrium_derived_by_hand():
    sv, su = 1.7, 0.9
    beta = su / sv
    # market maker: p = E[v | y] = Cov(v, y)/Var(y) y,  y = beta v + u
    lam = (beta * sv ** 2) / (beta ** 2 * sv ** 2 + su ** 2)
    assert lam == pytest.approx(sv / (2 * su), rel=1e-14) == pytest.approx(imp.kyle_lambda(sv, su), rel=1e-14)
    # insider: maximise E[(v - lam (b v + u)) b v] = b sv^2 (1 - lam b): optimum b = 1/(2 lam) = su/sv, profit su sv / 2
    bs = np.linspace(0.01, 5, 200001)
    profit = bs * sv ** 2 * (1 - lam * bs)
    assert bs[np.argmax(profit)] == pytest.approx(beta, abs=1e-4)
    assert profit.max() == pytest.approx(su * sv / 2, rel=1e-8)
    # simulation (module) recovers lambda and profit
    r = imp.simulate_kyle(sv, su, 1_000_000, seed=5)
    assert abs(r["slope"] - lam) < 4 * r["se"]
    assert r["lambda"] == pytest.approx(lam)
    assert abs(r["insider_profit"] - su * sv / 2) < 0.01
    # the headline numbers of the docs: sigma_v = 1, sigma_u = 2 -> lambda = 0.25, profit 1.0
    d = imp.simulate_kyle(1.0, 2.0, 2_000_000, seed=1)
    assert d["lambda"] == 0.25 and d["insider_profit_theory"] == 1.0
    assert abs(d["slope"] - 0.25) < 5 * d["se"] and abs(d["insider_profit"] - 1.0) < 0.01


def test_kyle_and_sqrt_inputs_are_validated():
    for a, b in ((0, 1), (1, 0), (-1, 1)):
        with pytest.raises(ValueError):
            imp.kyle_lambda(a, b)
    assert imp.sqrt_impact_bps(0.0, 1e6, 0.02) == 0.0
    assert imp.sqrt_impact_bps(1e4, 1e6, 0.02, 0.5) == pytest.approx(1e4 * 0.5 * 0.02 * np.sqrt(0.01))
    assert imp.sqrt_impact_bps(4e4, 1e6, 0.02) == pytest.approx(2 * imp.sqrt_impact_bps(1e4, 1e6, 0.02))      # concave: x4 size -> x2 cost
    for kw in (dict(quantity=-1, adv=1, sigma_daily=1), dict(quantity=1, adv=0, sigma_daily=1), dict(quantity=1, adv=1, sigma_daily=-1), dict(quantity=1, adv=1, sigma_daily=1, Y=-1)):
        with pytest.raises(ValueError):
            imp.sqrt_impact_bps(**kw)


@pytest.mark.xfail(strict=True, reason="DEFECT O1 (low): ow_optimal accepts rho = 0 (its validation says rho >= 0, and the API range starts at 0) but the matrix E = exp(-rho |t_i - t_j|) is then all ones and np.linalg.solve raises "
                   "'Singular matrix' (the API answers 400 'Singular matrix'). With no resilience every split of X costs X^2/(2q): the answer is well defined.", raises=np.linalg.LinAlgError)
def test_ow_optimal_with_no_resilience_is_defined():
    r = imp.ow_optimal(1e5, 1.0, 10, 1e6, 0.0)
    assert r["cost"] == pytest.approx(1e5 ** 2 / (2 * 1e6))
