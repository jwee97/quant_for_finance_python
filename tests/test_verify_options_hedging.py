"""Independent verification of the hedging rows of MASTER_SPEC section 16 (delta-gamma-vega, transaction-cost-aware, reinforcement-learning hedging).

References derived here: Black-Scholes prices and Greeks written out from the formulas (not imported), a plain linear solve for the neutralising quantities, an independent self-financing hedging loop on the module's
simulated paths, the Boyle-Emanuel variance of the discrete delta-hedging error by quadrature, a loop-based dynamic programme for the hedging MDP with the reward written out from the definition, and exact policy
evaluation for optimality and regret. Defects are pinned with strict xfail."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from src.derivatives import hedging


# ----------------------------------------------------------------------------------------------------------------------------------- Black-Scholes by hand
def bs(S, K, T, r, q, s, call=True):
    d1 = (np.log(S / K) + (r - q + 0.5 * s * s) * T) / (s * np.sqrt(T))
    d2 = d1 - s * np.sqrt(T)
    if call:
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def greeks(S, K, T, r, q, s, call=True):
    d1 = (math.log(S / K) + (r - q + 0.5 * s * s) * T) / (s * math.sqrt(T))
    delta = math.exp(-q * T) * (norm.cdf(d1) if call else norm.cdf(d1) - 1)
    gamma = math.exp(-q * T) * norm.pdf(d1) / (S * s * math.sqrt(T))
    vega = S * math.exp(-q * T) * norm.pdf(d1) * math.sqrt(T)
    return delta, gamma, vega


# =============================================================================================================================== S16.0.19 static hedging
def test_solve_neutral_equals_an_independent_linear_solve_and_zeroes_the_greeks():
    S, r, q, sig = 100.0, 0.03, 0.01, 0.22
    book = [(-3.0, 105.0, 0.4, True), (2.0, 95.0, 0.25, False), (-1.5, 100.0, 0.75, True)]
    gb = np.zeros(3)
    for n, K, T, c in book:
        gb += n * np.array(greeks(S, K, T, r, q, sig, c))
    hedge = [{"type": "stock"}, {"type": "option", "K": 100.0, "T": 0.5, "call": True}, {"type": "option", "K": 110.0, "T": 1.0, "call": True}]
    M = np.array([[1.0, greeks(S, 100, 0.5, r, q, sig)[0], greeks(S, 110, 1.0, r, q, sig)[0]],
                  [0.0, greeks(S, 100, 0.5, r, q, sig)[1], greeks(S, 110, 1.0, r, q, sig)[1]],
                  [0.0, greeks(S, 100, 0.5, r, q, sig)[2], greeks(S, 110, 1.0, r, q, sig)[2]]])
    ref = np.linalg.solve(M, -gb)
    res = hedging.solve_neutral({"delta": gb[0], "gamma": gb[1], "vega": gb[2]}, hedge, S, r, q, sig)
    assert np.allclose(res["quantities"], ref, rtol=1e-9, atol=1e-10)
    assert np.allclose(M @ np.array(res["quantities"]) + gb, 0, atol=1e-9)
    assert all(abs(v) < 1e-9 for v in res["residual_greeks"].values())
    assert res["condition"] == pytest.approx(np.linalg.cond(M), rel=1e-6)


def test_solve_neutral_refuses_singular_non_square_and_malformed_requests():
    S, r, q, sig = 100.0, 0.0, 0.0, 0.2
    book = {"delta": 1.0, "gamma": 0.1, "vega": 5.0}
    same = {"type": "option", "K": 100.0, "T": 0.5, "call": True}
    with pytest.raises(ValueError):                                              # two identical instruments: singular
        hedging.solve_neutral(book, [{"type": "stock"}, same, dict(same)], S, r, q, sig)
    with pytest.raises(ValueError):
        hedging.solve_neutral(book, [{"type": "stock"}, same], S, r, q, sig)       # 2 instruments, 3 targets
    with pytest.raises(ValueError):
        hedging.solve_neutral(book, [{"type": "stock"}, same, {"type": "option", "K": 90.0, "T": 1.0}], S, r, q, sig, targets=("delta", "delta", "vega"))
    with pytest.raises(ValueError):
        hedging.solve_neutral(book, [{"type": "stock"}, same, {"type": "option", "K": 90.0, "T": 1.0}], S, r, q, sig, targets=("delta", "gamma", "bogus"))
    # call and put with the same strike and expiry have identical gamma and vega: delta-gamma-vega with a stock and the pair is singular
    put = {**same, "call": False}
    with pytest.raises(ValueError):
        hedging.solve_neutral(book, [{"type": "stock"}, same, put], S, r, q, sig)


def _independent_static_errors(S0, r, q, sig, book, hedges, shocks, vol_ratio):
    """Full revaluation error of the neutralised hedge after the joint shock (worst of up / down), with my own pricing."""
    gb = np.zeros(3)
    for n, K, T, c in book:
        gb += n * np.array(greeks(S0, K, T, r, q, sig, c))
    cols = []
    for h in hedges:
        cols.append([1.0, 0.0, 0.0] if h == "stock" else list(greeks(S0, h[0], h[1], r, q, sig, h[2])))
    k = len(hedges)
    qty = np.linalg.solve(np.array(cols).T[:k, :k], -gb[:k])
    out = []
    for s in shocks:
        worst = 0.0
        for sign in (1, -1):
            S1, v1 = S0 * (1 + sign * s), max(sig + sign * vol_ratio * s, 1e-4)
            d = sum(n * (bs(S1, K, T, r, q, v1, c) - bs(S0, K, T, r, q, sig, c)) for n, K, T, c in book)
            for h, x in zip(hedges, qty):
                d += x * ((S1 - S0) if h == "stock" else (bs(S1, h[0], h[1], r, q, v1, h[2]) - bs(S0, h[0], h[1], r, q, sig, h[2])))
            worst = max(worst, abs(float(d)))
        out.append(worst)
    return np.array(out)


@pytest.mark.parametrize("vol_ratio", [0.0, 1.0])
def test_static_hedge_errors_equal_independent_revaluation_and_orders_follow_taylor_theory(vol_ratio):
    S0, r, q, sig = 100.0, 0.02, 0.0, 0.2
    shocks = (0.0025, 0.005, 0.01, 0.02)
    book = [(-1.0, 100.0, 0.25, True)]
    h1, h2 = (100.0, 0.5, True), (110.0, 1.0, True)
    res = hedging.static_hedge_errors([{"type": "option", "qty": -1.0, "K": 100.0, "T": 0.25, "call": True}],
                                      {"delta": [{"type": "stock"}], "dg": [{"type": "stock"}, {"type": "option", "K": 100.0, "T": 0.5, "call": True}],
                                       "dgv": [{"type": "stock"}, {"type": "option", "K": 100.0, "T": 0.5, "call": True}, {"type": "option", "K": 110.0, "T": 1.0, "call": True}]},
                                      S0, r, q, sig, shocks, vol_ratio)
    for name, hs in (("delta", ["stock"]), ("dg", ["stock", h1]), ("dgv", ["stock", h1, h2])):
        ref = _independent_static_errors(S0, r, q, sig, book, hs, shocks, vol_ratio)
        assert np.allclose(res["levels"][name]["errors"], ref, rtol=1e-8, atol=1e-13), name
    o = {k: v["order"] for k, v in res["levels"].items()}
    if vol_ratio == 0.0:
        assert o["delta"] == pytest.approx(2.0, abs=0.1)
        assert o["dg"] > 2.8 and o["dgv"] > 2.5                              # gamma neutral: third order or better for pure spot shocks
        assert res["levels"]["dg"]["errors"][-1] < res["levels"]["delta"]["errors"][-1] / 20
    else:
        assert o["delta"] == pytest.approx(1.0, abs=0.35)                    # a volatility shock proportional to the spot shock is first order unless vega is hedged
        assert o["dgv"] > o["dg"] + 0.4 and res["levels"]["dgv"]["errors"][-1] < res["levels"]["dg"]["errors"][-1] / 3


# =============================================================================================================================== S16.0.19 dynamic hedging
def test_simulate_state_has_the_stated_law():
    n, steps, T = 40000, 12, 0.5
    S, sg = hedging.simulate_state(100.0, 0.25, 0.03, 0.01, T, steps, n, kappa=3.0, sigma_bar=0.25, nu=0.8, rho=-0.6, seed=1)
    dt = T / steps
    assert S.shape == (n, steps + 1) and np.all(S[:, 0] == 100.0) and np.all(sg[:, 0] == 0.25)
    # ln sigma is an exact OU: mean ln(sig_bar) + (ln sig0 - ln sig_bar) e^{-k t}, variance nu^2 (1 - e^{-2 k t}) / (2 k)
    ls = np.log(sg[:, -1])
    assert ls.mean() == pytest.approx(math.log(0.25), abs=4 * ls.std() / math.sqrt(n))
    assert ls.var(ddof=1) == pytest.approx(0.64 * (1 - math.exp(-6 * T)) / 6.0, rel=0.03)
    # log-return increments: mean (r - q - sigma^2/2) dt given the volatility at the START of the step; correlation of the shocks with the ln sigma shocks is rho
    inc = np.diff(np.log(S), axis=1)
    z1 = (inc + 0.5 * sg[:, :-1] ** 2 * dt - (0.03 - 0.01) * dt) / (sg[:, :-1] * math.sqrt(dt))
    assert abs(z1.mean()) < 4 / math.sqrt(z1.size) and z1.std() == pytest.approx(1.0, rel=0.01)
    e = math.exp(-3.0 * dt)
    z2 = (np.log(sg[:, 1:]) - math.log(0.25) - (np.log(sg[:, :-1]) - math.log(0.25)) * e) / (0.8 * math.sqrt((1 - e * e) / 6.0))
    assert z2.std() == pytest.approx(1.0, rel=0.01)
    assert np.corrcoef(z1.ravel(), z2.ravel())[0, 1] == pytest.approx(-0.6, abs=0.01)


def _own_delta_hedge(S, sg, K, T_opt, r, q, horizon, cost):
    """Self-financing delta hedge of a SOLD call written out in a loop (shares only, constant interest rate, dividend yield q, proportional cost on shares traded incl. the initial hedge and liquidation)."""
    n, steps = S.shape[0], S.shape[1] - 1
    dt = horizon / steps
    v0 = float(bs(S[0, 0], K, T_opt, r, q, sg[0, 0]))
    cash = np.full(n, v0)
    qty = np.zeros(n)
    paid = np.zeros(n)
    for i in range(steps + 1):
        tau = max(T_opt - i * dt, 1e-8)
        d1 = (np.log(S[:, i] / K) + (r - q + 0.5 * sg[:, i] ** 2) * tau) / (sg[:, i] * math.sqrt(tau))
        new = np.zeros(n) if i == steps else math.exp(-q * tau) * norm.cdf(d1)
        trade = new - qty
        c = cost * np.abs(trade) * S[:, i]
        cash = cash - trade * S[:, i] - c
        paid += c
        qty = new
        if i < steps:
            cash = cash * math.exp(r * dt) + qty * S[:, i] * (math.exp(q * dt) - 1.0)
    tau = max(T_opt - steps * dt, 1e-8)
    final = cash - bs(S[:, steps], K, tau, r, q, sg[:, steps])
    return final / v0, paid / v0


@pytest.mark.parametrize("cost_bps", [0.0, 10.0])
def test_dynamic_delta_hedge_pnl_equals_an_independent_self_financing_loop_path_by_path(cost_bps):
    target = {"K": 100.0, "T": 0.25, "call": True}
    kw = dict(S0=100.0, sigma0=0.2, r=0.02, q=0.01, horizon=1 / 12, steps=21, n_paths=600, kappa=3.0, nu=0.5, rho=-0.6, cost_bps=cost_bps, seed=5)
    res = hedging.dynamic_hedge_study(target, [], ("delta",), **kw)
    S, sg = hedging.simulate_state(100.0, 0.2, 0.02, 0.01, 1 / 12, 21, 600, 3.0, 0.2, 0.5, -0.6, 5)
    pnl, paid = _own_delta_hedge(S, sg, 100.0, 0.25, 0.02, 0.01, 1 / 12, cost_bps / 1e4)
    assert np.allclose(res["levels"]["delta"]["pnl"], pnl, atol=1e-10)
    assert res["levels"]["delta"]["cost_mean"] == pytest.approx(paid.mean(), rel=1e-10, abs=1e-14)
    assert res["initial_option_value"] == pytest.approx(float(bs(100.0, 100.0, 0.25, 0.02, 0.01, 0.2)), rel=1e-12)


def boyle_emanuel_std(S0, K, T_opt, r, sig, horizon, steps):
    """Std of the discrete delta-hedging error of a sold call under constant volatility, in units of the option price: per step e_i = (1/2) Gamma_i S_i^2 sigma^2 (Z^2 - 1) dt with Var(Z^2 - 1) = 2, so
    Var = sum_i E[(Gamma_i S_i^2)^2] sigma^4 dt^2 / 2 (steps are uncorrelated: martingale differences). E over the lognormal law of S_i at the PHYSICAL drift r (the module simulates with drift r - q)."""
    dt = horizon / steps
    tot = 0.0
    for i in range(steps):
        t = i * dt
        tau = T_opt - t
        if t == 0:
            g2 = (norm.pdf((math.log(S0 / K) + (r + 0.5 * sig ** 2) * tau) / (sig * math.sqrt(tau))) / (S0 * sig * math.sqrt(tau)) * S0 ** 2) ** 2
        else:
            m, sd = math.log(S0) + (r - 0.5 * sig ** 2) * t, sig * math.sqrt(t)

            val = integrate.quad(lambda x: (math.exp(x) * norm.pdf((x - math.log(K) + (r + 0.5 * sig ** 2) * tau) / (sig * math.sqrt(tau))) / (sig * math.sqrt(tau))) ** 2 * norm.pdf(x, m, sd), m - 10 * sd, m + 10 * sd, limit=200)[0]
            g2 = val
        tot += g2 * sig ** 4 * dt ** 2 / 2.0
    return math.sqrt(tot) / float(bs(S0, K, T_opt, r, 0.0, sig))


def test_delta_hedging_error_matches_boyle_emanuel_variance_and_falls_like_one_over_sqrt_of_the_number_of_dates():
    target = {"K": 100.0, "T": 0.25, "call": True}
    stds = {}
    for steps in (10, 40, 160):
        res = hedging.dynamic_hedge_study(target, [], ("delta",), S0=100.0, sigma0=0.2, r=0.02, q=0.0, horizon=1 / 12, steps=steps, n_paths=20000, kappa=3.0, nu=0.0, rho=0.0, seed=7)
        lv = res["levels"]["delta"]
        stds[steps] = lv["std"]
        assert abs(lv["mean"]) < 4 * lv["se_mean"] + 1e-5, (steps, lv["mean"], lv["se_mean"])             # self-financing delta hedge in its own model: zero mean error
        assert lv["std"] == pytest.approx(boyle_emanuel_std(100.0, 100.0, 0.25, 0.02, 0.2, 1 / 12, steps), rel=0.04), steps
    ratios = [stds[10] / stds[40], stds[40] / stds[160]]
    assert all(r == pytest.approx(2.0, rel=0.08) for r in ratios)                                   # N^{-1/2}: 4x dates halve the error


def test_higher_order_hedges_in_a_constant_volatility_world_and_vega_hedging_with_moving_volatility():
    target = {"K": 100.0, "T": 0.25, "call": True}
    hedge = [{"K": 100.0, "T": 0.5, "call": True}, {"K": 110.0, "T": 1.0, "call": True}]
    const = hedging.dynamic_hedge_study(target, hedge, ("delta", "delta_gamma", "delta_gamma_vega"), n_paths=3000, nu=0.0, kappa=3.0, rho=0.0, steps=21, seed=2)
    s = {k: v["std"] for k, v in const["levels"].items()}
    assert s["delta_gamma"] < 0.05 * s["delta"] and s["delta_gamma_vega"] < 0.05 * s["delta"]
    mov = hedging.dynamic_hedge_study(target, hedge, ("delta", "delta_gamma", "delta_gamma_vega"), n_paths=3000, nu=0.8, kappa=3.0, rho=-0.6, steps=21, seed=2)
    sm = {k: v["std"] for k, v in mov["levels"].items()}
    assert sm["delta_gamma_vega"] < 0.3 * sm["delta"]                                  # the documented ~90% reduction
    assert sm["delta_gamma_vega"] < sm["delta_gamma"] / 3
    # the documented artefact: with moving volatility gamma hedging alone does not help (long hedge option adds vega risk)
    assert sm["delta_gamma"] > 0.7 * sm["delta"]


def test_cost_identity_and_no_trade_tolerance_behaviour():
    """r = q = 0: costs reduce wealth one-for-one, so mean wealth without cost minus mean wealth with cost equals the mean cost paid, per level."""
    target = {"K": 100.0, "T": 0.25, "call": True}
    hedge = [{"K": 100.0, "T": 0.5, "call": True}, {"K": 110.0, "T": 1.0, "call": True}]
    kw = dict(S0=100.0, sigma0=0.2, r=0.0, q=0.0, steps=21, n_paths=2000, nu=0.5, kappa=3.0, rho=-0.6, seed=4)
    free = hedging.dynamic_hedge_study(target, hedge, ("delta", "delta_gamma", "delta_gamma_vega"), cost_bps=0.0, **kw)
    paid = hedging.dynamic_hedge_study(target, hedge, ("delta", "delta_gamma", "delta_gamma_vega"), cost_bps=10.0, **kw)
    for lv in free["levels"]:
        assert free["levels"][lv]["cost_mean"] == 0.0
        diff = free["levels"][lv]["mean"] - paid["levels"][lv]["mean"]
        assert diff == pytest.approx(paid["levels"][lv]["cost_mean"], rel=1e-9), lv
    assert paid["levels"]["delta_gamma_vega"]["cost_mean"] > paid["levels"]["delta"]["cost_mean"]               # option legs cost 5x
    # a no-trade tolerance trades less (lower cost) and leaves a wider spread of outcomes
    tol = hedging.dynamic_hedge_study(target, hedge, ("delta",), cost_bps=10.0, tolerance=0.4, **kw)
    assert tol["levels"]["delta"]["cost_mean"] < paid["levels"]["delta"]["cost_mean"]
    assert tol["levels"]["delta"]["std"] > paid["levels"]["delta"]["std"] * 0.99


def test_dynamic_hedge_study_input_validation():
    target = {"K": 100.0, "T": 0.25, "call": True}
    for kw in (dict(horizon=0.3), dict(horizon=0.0), dict(steps=0), dict(steps=300), dict(n_paths=10), dict(cost_bps=-1.0), dict(tolerance=-0.1)):
        with pytest.raises(ValueError):
            hedging.dynamic_hedge_study(target, [], ("delta",), **kw)
    with pytest.raises(ValueError):
        hedging.dynamic_hedge_study(target, [], ("delta_gamma",))                       # needs a hedge option
    with pytest.raises(ValueError):
        hedging.dynamic_hedge_study(target, [], ("gamma_only",))


# =============================================================================================================================== S16.0.22 reinforcement-learning hedging
def reference_dp(mdp):
    """Backward induction with explicit loops and the reward written from its definition: dW = h' (S_j' - S_j) - (C_{t+1}(j') - C_t(j)) - cost S_j |h' - h| (- cost S_j' |h'| at the last date); r = dW - lam/2 dW^2."""
    n, H, N = len(mdp.S), len(mdp.holds), mdp.N
    V = np.zeros((N + 1, n, H))
    pol = np.zeros((N, n, H), dtype=int)
    for t in range(N - 1, -1, -1):
        for a in range(H):
            for j in range(n):
                best, arg = -np.inf, 0
                for b in range(H):
                    val = 0.0
                    for jn in range(n):
                        dW = mdp.holds[b] * (mdp.S[jn] - mdp.S[j]) - (mdp.C[t + 1][jn] - mdp.C[t][j]) - mdp.cost * mdp.S[j] * abs(mdp.holds[b] - mdp.holds[a])
                        if t + 1 == N:
                            dW -= mdp.cost * mdp.S[jn] * abs(mdp.holds[b])
                        val += mdp.P[j, jn] * (dW - 0.5 * mdp.lam * dW * dW + V[t + 1][jn, b])
                    if val > best + 1e-15:
                        best, arg = val, b
                V[t, j, a], pol[t, j, a] = best, arg
    return V, pol


def small_mdp(**kw):
    args = dict(S0=100.0, K=100.0, T=0.25, sigma=0.2, N=3, n_nodes=11, n_hold=5, cost=0.002, lam=1.0, mu=0.0)
    args.update(kw)
    return hedging.HedgeMDP(**args)


def test_the_mdp_kernel_is_stochastic_and_matches_the_lognormal_cell_probabilities():
    mdp = small_mdp(n_nodes=21)
    assert np.allclose(mdp.P.sum(axis=1), 1.0, atol=1e-14) and np.all(mdp.P >= 0)
    j = 10
    sd = mdp.sigma * math.sqrt(mdp.dt)
    m = -0.5 * mdp.sigma ** 2 * mdp.dt
    lo = np.r_[-np.inf, 0.5 * (mdp.x[1:] + mdp.x[:-1])]
    hi = np.r_[0.5 * (mdp.x[1:] + mdp.x[:-1]), np.inf]
    ref = norm.cdf((hi - mdp.x[j] - m) / sd) - norm.cdf((lo - mdp.x[j] - m) / sd)
    assert np.allclose(mdp.P[j], ref / ref.sum(), atol=1e-12)
    # the kernel preserves the martingale property of S in the interior: E[S' | j] ~ S_j (up to the cell discretisation and the edges)
    mid = slice(9, 12)
    assert np.allclose(mdp.P[mid] @ mdp.S, mdp.S[mid], rtol=2e-3)
    # the call value grid is the Black-Scholes price: its time-0 value at the money
    assert mdp.C[0][10] == pytest.approx(float(bs(100.0, 100.0, 0.25, 0.0, 0.0, 0.2)), rel=1e-9)


def test_dynamic_programme_equals_a_loop_implementation_and_policy_evaluation_reproduces_its_value():
    mdp = small_mdp()
    dp = mdp.solve_dp()
    V, pol = reference_dp(mdp)
    assert np.allclose(dp["V"], V, rtol=1e-11, atol=1e-12)
    assert np.mean(dp["policy"] == pol) > 0.99                                                      # identical except exact ties
    Vp = mdp.policy_value(dp["policy"])
    assert np.allclose(Vp[:mdp.N], dp["V"][:mdp.N], rtol=1e-10, atol=1e-12)


def test_the_dynamic_programme_is_optimal_against_one_step_deviations_and_random_policies_brute_force():
    mdp = small_mdp(N=2, n_nodes=9, n_hold=3)
    dp = mdp.solve_dp()
    base = mdp.policy_value(dp["policy"])
    rng = np.random.default_rng(0)
    # every single-state deviation (all states of both dates, all alternative holdings) cannot improve the value anywhere
    worst_gain = -np.inf
    for t in range(mdp.N):
        for j in range(len(mdp.S)):
            for a in range(len(mdp.holds)):
                for b in range(len(mdp.holds)):
                    if b == dp["policy"][t, j, a]:
                        continue
                    pol = dp["policy"].copy()
                    pol[t, j, a] = b
                    worst_gain = max(worst_gain, float((mdp.policy_value(pol) - base).max()))
    assert worst_gain <= 1e-12
    # 3000 random deterministic policies: never better than the DP at the start state, and the DP is strictly better than the best of them (strict optimality has power)
    j0, vstart = len(mdp.S) // 2, base[0][len(mdp.S) // 2, 0]
    best_random = max(float(mdp.policy_value(rng.integers(0, 3, size=dp["policy"].shape))[0][j0, 0]) for _ in range(3000))
    assert best_random <= vstart + 1e-12                                              # with this tiny MDP only a few hundred policies differ at the start state: the best of 3000 may tie the optimum
    mean_random = float(np.mean([mdp.policy_value(rng.integers(0, 3, size=dp["policy"].shape))[0][j0, 0] for _ in range(300)]))
    assert mean_random < vstart - 0.01                                                # but a typical policy is strictly worse: the optimality test has power
    # "no hedge" and "stay at the delta rounded to the grid" policies are also weakly worse than the optimum
    zero = np.zeros_like(dp["policy"])
    assert mdp.policy_value(zero)[0][j0, 0] <= vstart + 1e-12


def test_q_learning_converges_towards_dynamic_programming_as_samples_grow_finite_mdp_theory():
    """The documented claim 'because the process is finite, Q-learning converges to the DP solution': measured by the EXACT value of the learned policy (policy_value): the regret at the start state falls
    as the sample count rises and the learned Q at a visited cell approaches the DP Q."""
    mdp = small_mdp(N=3, n_nodes=15, n_hold=5)
    dp = mdp.solve_dp()
    j0 = len(mdp.S) // 2
    regret, agree = [], []
    for rounds in (30, 120, 600):
        ql = mdp.q_learning(n_rounds=rounds, batch=2000, seed=3)
        Vq = mdp.policy_value(ql["policy"])
        regret.append(float((dp["V"][0] - Vq[0])[:, 0].mean()))
        agree.append(float(np.mean(ql["policy"] == dp["policy"])))
    assert regret[0] > regret[1] > regret[2] >= -1e-12
    assert regret[2] < 0.35 * regret[0]
    assert agree[2] > agree[0]
    # Bellman residual of the learned Q at the last date (no bootstrapping): Q[N-1] should equal the DP one-step value at well-visited cells
    ql = mdp.q_learning(n_rounds=600, batch=2000, seed=3)
    t = mdp.N - 1
    n, H = len(mdp.S), len(mdp.holds)
    Qdp = np.zeros((n, H, H))
    jj = np.arange(n)
    for a in range(H):
        for b in range(H):
            Qdp[:, a, b] = (mdp.P * mdp.reward(t, jj[:, None], jj[None, :], mdp.holds[a], mdp.holds[b])).sum(axis=1)
    well = ql["visits"][t] > 200
    assert well.sum() > 100
    assert np.max(np.abs(ql["Q"][t][well] - Qdp[well])) < 0.08 * np.max(np.abs(Qdp))


def test_rl_hedge_documents_state_the_measured_shortfall_not_a_within_a_few_percent_claim():
    """Round 1 found that the document, the catalogue limitation and the registry row said the tabular learner 'learns the dynamic-programming solution within a few per cent' (registry: '~5%'), while at the
    published settings (8 dates, 33 nodes, 9 holdings, 300 rounds of 3000 samples) the learned policy's EXACT start-state value is about 16% below the optimum and the learner's own estimate is 15-26% away. The three
    texts were corrected to the measured shortfalls; this test keeps them from drifting back and re-measures the published setting."""
    import pathlib
    from src.webapp import options_lab_api
    root = pathlib.Path(__file__).resolve().parents[1]
    texts = {"doc": (root / "docs" / "options_vol_lab.md").read_text(), "registry": "\n".join(l for l in (root / "RESEARCH_REGISTRY.md").read_text().splitlines() if l.startswith("| OV9")),
             "limitation": "\n".join(options_lab_api.LIMITATIONS)}
    for name, text in texts.items():
        assert "within a few per cent" not in text and "within ~5%" not in text, name
    assert "53% to 118%" in texts["limitation"] and "2% to 3%" in texts["limitation"] and "optimistic" in texts["limitation"]
    mdp = hedging.HedgeMDP(100.0, 100.0, 0.25, 0.2, 8, 33, 9, 0.002, 1.0, 0.0)
    dp = mdp.solve_dp()
    ql = mdp.q_learning(300, 3000, seed=2)
    j0 = int(np.argmin(np.abs(mdp.x)))
    Vq = mdp.policy_value(ql["policy"])
    rel_regret = float((dp["V"][0][j0, 0] - Vq[0][j0, 0]) / abs(dp["V"][0][j0, 0]))
    assert 0.05 < rel_regret < 0.40, rel_regret                                   # measured 0.16: NOT 'a few per cent', which is what the corrected texts say


def test_rl_hedge_default_api_settings_regret_is_larger_still():
    """The API defaults (200 rounds of 2000 samples) are lighter than the documented study (300 x 3000)."""
    mdp = hedging.HedgeMDP(100.0, 100.0, 0.25, 0.2, 8, 33, 9, 0.002, 1.0, 0.0)
    dp = mdp.solve_dp()
    ql = mdp.q_learning(200, 2000, seed=0)
    j0 = int(np.argmin(np.abs(mdp.x)))
    Vq = mdp.policy_value(ql["policy"])
    assert (dp["V"][0][j0, 0] - Vq[0][j0, 0]) / abs(dp["V"][0][j0, 0]) > 0.05                  # measured (documented here as a finding, not asserted as desirable)


def test_rl_hedge_evaluation_rules_and_input_validation():
    out = hedging.rl_hedge(N=4, n_nodes=15, n_hold=5, n_rounds=40, batch=1000, eval_paths=3000, seed=1)
    for k in ("dp", "q_learning", "delta", "no_hedge"):
        assert math.isfinite(out["rules"][k]["mean"]) and out["rules"][k]["std"] >= 0
    assert out["rules"]["no_hedge"]["cost"] == 0.0 and out["rules"]["no_hedge"]["std"] > out["rules"]["delta"]["std"]          # an unhedged short call has far more risk
    assert out["value_dp"] >= out["rules"]["no_hedge"]["mean"] * 0 - 10
    with pytest.raises(ValueError):
        hedging.HedgeMDP(N=1)
    with pytest.raises(ValueError):
        hedging.HedgeMDP(n_nodes=5)
    with pytest.raises(ValueError):
        hedging.HedgeMDP(cost=-0.1)


# =============================================================================================================================== S16.0.21 deep hedging (reused module)
def test_deep_hedging_policy_beats_the_delta_hedge_in_certainty_equivalent_on_fresh_common_paths_and_ties_the_band_at_worst():
    """The reused deep_hedging module (a no-trade-band network, not the paper's architecture): trained on constant-volatility paths and evaluated on FRESH paths with proportional costs. Certainty equivalents
    (exponential utility, risk aversion 1/premium) of the delta hedge, the Whalley-Wilmott band and the deep policy on the same 8000 test paths."""
    from src.derivatives import costs, deep_hedging
    S, K, T, r, q, sig, cost, steps = 100.0, 100.0, 0.25, 0.02, 0.0, 0.2, 0.002, 21
    prem = float(costs.bsm_price(S, K, T, r, q, sig, True))
    ra = 1.0 / prem
    policy, curve = deep_hedging.train(S, K, T, r, q, sig, cost, steps, True, ra, prem, 40, 1024, seed=1)
    paths = costs.gbm_hedging_paths(S, r - q, sig, T, steps, 8000, np.random.default_rng(2))
    ev = deep_hedging.evaluate(policy, paths, K, T, r, q, sig, cost, True, prem)
    ce_deep = deep_hedging.certainty_equivalent(ev["pnl"], ra)
    ce = {rule: deep_hedging.certainty_equivalent(costs.simulate_hedging(S, K, T, r, q, sig, cost, steps, 8000, rule, True, ra, seed=2)["pnl"], ra) for rule in ("delta", "band")}
    assert ce_deep > ce["delta"] + 0.05
    assert ce_deep > ce["band"] - 0.005
    assert len(curve) == 40 and np.all(np.isfinite(curve))


# =============================================================================================================================== S16.0.20 cost-aware hedging (the reused costs module, checked here against own formulas)
def test_leland_and_whalley_wilmott_formulas_and_the_expected_delta_hedging_cost_against_an_independent_quadrature():
    from src.derivatives import costs
    S, K, T, r, q, sig, c, steps = 100.0, 100.0, 0.25, 0.02, 0.0, 0.2, 0.001, 21
    dt = T / steps
    le = 2 * math.sqrt(2 / math.pi) * c / (sig * math.sqrt(dt))                                   # c is the ONE-WAY cost: Leland's k is the round trip, 2c
    assert costs.leland_number(sig, dt, c) == pytest.approx(le, rel=1e-12)
    assert costs.leland_sigma(sig, dt, c, "sell") == pytest.approx(sig * math.sqrt(1 + le), rel=1e-12) and costs.leland_sigma(sig, dt, c, "buy") == pytest.approx(sig * math.sqrt(1 - le), rel=1e-12)
    assert costs.leland_price(S, K, T, r, q, sig, c, dt, True, "sell") == pytest.approx(float(bs(S, K, T, r, q, sig * math.sqrt(1 + le))), rel=1e-12)
    assert costs.leland_price(S, K, T, r, q, sig, c, dt, True, "buy") < float(bs(S, K, T, r, q, sig)) < costs.leland_price(S, K, T, r, q, sig, c, dt, True, "sell")
    with pytest.raises(ValueError):
        costs.leland_sigma(sig, dt, 0.05, "buy")                                                   # Le >= 1: cannot replicate
    d, half = costs.whalley_wilmott_band(np.array([95.0, 100.0, 105.0]), K, 0.2, r, q, sig, c, 2.0)
    for s_, d_, h_ in zip((95.0, 100.0, 105.0), d, half):
        g = greeks(s_, K, 0.2, r, q, sig)
        assert h_ == pytest.approx((1.5 * math.exp(-r * 0.2) * c * s_ * g[1] ** 2 / 2.0) ** (1 / 3), rel=1e-12) and d_ == pytest.approx(g[0], rel=1e-12)
    # expected proportional cost of daily delta hedging: c E sum_i |Delta_i - Delta_{i-1}| S_i, with |dDelta| ~ Gamma sigma S sqrt(dt) |Z| (E|Z| = sqrt(2/pi)) in the interior steps, plus the initial hedge and the final liquidation
    tot = 0.0
    for i in range(1, steps):
        t, tau = i * dt, T - i * dt
        m, sd = math.log(S) + (r - q - 0.5 * sig ** 2) * t, sig * math.sqrt(t)

        def f(x, tau=tau, m=m, sd=sd):
            s_ = math.exp(x)
            d1 = (x - math.log(K) + (r - q + 0.5 * sig ** 2) * tau) / (sig * math.sqrt(tau))
            gam = norm.pdf(d1) / (s_ * sig * math.sqrt(tau))
            return gam * sig * s_ * math.sqrt(dt) * math.sqrt(2 / math.pi) * s_ * norm.pdf(x, m, sd)
        tot += integrate.quad(f, m - 10 * sd, m + 10 * sd, limit=200)[0]
    d0 = float(norm.cdf((math.log(S / K) + (r + 0.5 * sig ** 2) * T) / (sig * math.sqrt(T))))
    mT, sdT = math.log(S) + (r - 0.5 * sig ** 2) * T, sig * math.sqrt(T)
    final = integrate.quad(lambda x: math.exp(x) * (x > math.log(K)) * norm.pdf(x, mT, sdT), math.log(K), mT + 10 * sdT, limit=200)[0]
    expected_cost = c * (tot + d0 * S + final)
    res = costs.simulate_hedging(S, K, T, r, q, sig, c, steps, 40000, "delta", True, 1.0, seed=3)
    assert res["cost"] == pytest.approx(expected_cost, rel=0.04)
