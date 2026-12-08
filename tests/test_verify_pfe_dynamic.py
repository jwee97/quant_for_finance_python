"""Independent verification of drawdown control and gap breach, dynamic risk budgets and the mechanics of regime-conditioned allocation (S18.0.10, .13, .22): independent re-implementations and a positive
control for the machinery with the TRUE regime known (the filter is what the simulated study tests, the mechanism is tested here)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.engine import regime as rg
from src.portfolio.engine.core import EngineConstraints, Objective, solve
from tests.pfe_verify_util import wilson

FREE = EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None, net_exposure=1.0)


# ----------------------------------------------------------------------------------------------------------------------------------- drawdown control
def my_control(r, dd_max, power=1.0, floor=0.0):
    eq = peak = 1.0
    out = []
    for x in r:
        dd = 1.0 - eq / peak
        s = min(max(max(1.0 - dd / dd_max, 0.0) ** power, floor), 1.0)
        out.append(s * x)
        eq *= 1.0 + s * x
        peak = max(peak, eq)
    return np.array(out)


def my_mdd(x):
    e = np.cumprod(1.0 + x)
    return float((1.0 - e / np.maximum.accumulate(e)).max())


def test_drawdown_control_equals_an_independent_loop_and_uses_only_past_information():
    rng = np.random.default_rng(0)
    r = np.concatenate([rng.normal(0.0004, 0.008, 300), rng.normal(-0.002, 0.02, 80), rng.normal(0.0004, 0.008, 300)])
    sim = rg.simulate_drawdown_control(r, 0.15, 1.5, 0.05)
    assert np.abs(sim["controlled_returns"] - my_control(r, 0.15, 1.5, 0.05)).max() < 1e-15
    # causality: rewriting returns after day t cannot change the exposure on or before day t
    t = 350
    r2 = r.copy()
    r2[t:] = rng.normal(0, 0.05, len(r) - t)
    s2 = rg.simulate_drawdown_control(r2, 0.15, 1.5, 0.05)
    assert np.array_equal(sim["scales"][: t + 1], s2["scales"][: t + 1])
    assert sim["max_drawdown_controlled"] < sim["max_drawdown_uncontrolled"]


def test_a_gap_larger_than_the_remaining_room_breaches_the_limit_and_the_report_says_so():
    r = np.concatenate([np.full(50, 0.001), [-0.30], np.full(50, 0.001)])             # a one-day gap of -30% from a fully invested book
    sim = rg.simulate_drawdown_control(r, 0.15)
    assert sim["max_drawdown_controlled"] > 0.15 and abs(sim["max_drawdown_controlled"] - 0.30) < 1e-3     # the rule reacts after the fact: it cannot prevent the gap
    # a slow bleed, by contrast, is stopped inside the limit (exposure shrinks linearly to zero at the limit)
    slow = np.full(400, -0.002)
    ss = rg.simulate_drawdown_control(slow, 0.15)
    assert ss["max_drawdown_controlled"] <= 0.15 + 1e-9 and ss["max_drawdown_uncontrolled"] > 0.5
    # the exposure rule's limits
    assert rg.drawdown_scale(0.0, 0.15) == 1.0 and rg.drawdown_scale(0.15, 0.15) == 0.0 and rg.drawdown_scale(0.5, 0.15, floor=0.1) == 0.1
    with pytest.raises(ValueError):
        rg.drawdown_scale(-0.1, 0.15)


def test_the_documented_simulated_claim_gap_breaches_are_rare_only_when_returns_are_not_gapping():
    """200 paths with a bad middle regime and ordinary vol: breaches of the 15% limit are rare, but a fat-tailed path with -25% days does breach: no claim of a guarantee is made or supported."""
    rng = np.random.default_rng(3)
    breaches_normal, breaches_gap = 0, 0
    for _ in range(100):
        r = np.concatenate([rng.normal(0.0004, 0.008, 250), rng.normal(-0.001, 0.015, 60), rng.normal(0.0004, 0.008, 250)])
        breaches_normal += rg.simulate_drawdown_control(r, 0.15)["max_drawdown_controlled"] > 0.15 + 1e-9
        g = r.copy()
        g[rng.integers(0, len(g))] = -0.25
        breaches_gap += rg.simulate_drawdown_control(g, 0.15)["max_drawdown_controlled"] > 0.15 + 1e-9
    assert wilson(breaches_normal, 100)[1] < 0.15
    assert breaches_gap >= 50


# ----------------------------------------------------------------------------------------------------------------------------------- dynamic risk budgets
@pytest.mark.parametrize("seed", range(3))
def test_blended_risk_budget_is_met_exactly_and_the_volatility_target_is_hit(seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(5, 5))
    cov = pd.DataFrame(A @ A.T * 1e-4 + np.eye(5) * 1e-4, columns=list("abcde"), index=list("abcde"))
    q = np.array([0.35, 0.65])
    budgets = {"calm": {c: 1.0 for c in "abcde"}, "stress": {"a": 5.0, "b": 1.0, "c": 1.0, "d": 1.0, "e": 2.0}}
    out = rg.dynamic_risk_budget(cov, q, budgets, vol_targets={"calm": 0.05, "stress": 0.02})
    S = cov.to_numpy()
    w = out["unit_weights"].to_numpy()
    share = w * (S @ w) / (w @ S @ w)
    b = 0.35 * np.full(5, 0.2) + 0.65 * np.array([5, 1, 1, 1, 2]) / 10
    assert np.abs(share - b).max() < 1e-8 and abs(out["budget"].sum() - 1) < 1e-12
    book = out["weights"].to_numpy()
    assert abs(np.sqrt(book @ S @ book) - (0.35 * 0.05 + 0.65 * 0.02)) < 1e-12
    assert abs(out["cash"] - (1 - book.sum())) < 1e-12
    with pytest.raises(ValueError):
        rg.dynamic_risk_budget(cov, q, {"calm": {c: 1.0 for c in "abcde"}, "stress": {c: -1.0 for c in "abcde"}})


# ----------------------------------------------------------------------------------------------------------------------------------- regime machinery with the truth known
def two_regime_world(T=3000, seed=0, persist=0.995):
    rng = np.random.default_rng(seed)
    n = 4
    vol_a = np.array([0.004, 0.012, 0.004, 0.012])        # in regime A assets 1 and 3 are volatile, in regime B assets 0 and 2
    vol_b = np.array([0.012, 0.004, 0.012, 0.004])
    state = np.zeros(T, dtype=int)
    for t in range(1, T):
        state[t] = state[t - 1] if rng.random() < persist else 1 - state[t - 1]
    X = np.where(state[:, None] == 0, vol_a, vol_b) * rng.normal(size=(T, n))
    return pd.DataFrame(X, columns=list("ABCD")), state


def test_with_the_true_regime_known_the_mixture_machinery_reduces_out_of_sample_volatility_a_lot():
    """A positive control of the MECHANISM (regime moments + mixture + optimiser): oracle probabilities (the state is known at the start of each holding day). The simulated study of the engine tests the filter."""
    R, state = two_regime_world(4000, 1)
    X = R.to_numpy()
    window = 600
    cond, uncond = [], []
    for i in range(window, len(X) - 1, 21):
        win = R.iloc[i - window:i]
        P = np.column_stack([(state[i - window:i] == 0).astype(float), (state[i - window:i] == 1).astype(float)])
        mom = rg.regime_moments(win, P)
        q = np.array([float(state[i - 1] == 0), float(state[i - 1] == 1)])           # persistence 0.995: the current state is the forecast
        mu, cov = rg.mixture_moments(q, np.zeros((2, 4)), mom["cov"])
        names = list(R.columns)
        w_c = solve(Objective(pd.DataFrame(cov, index=names, columns=names), None, 1.0), FREE).weights.to_numpy()
        w_u = solve(Objective(pd.DataFrame(np.cov(win.to_numpy(), rowvar=False), index=names, columns=names), None, 1.0), FREE).weights.to_numpy()
        seg = X[i:i + 21]
        cond.append(seg @ w_c)
        uncond.append(seg @ w_u)
    vc, vu = np.concatenate(cond).std(), np.concatenate(uncond).std()
    assert vc < 0.8 * vu, (vc, vu)


def test_with_no_regimes_the_machinery_gives_the_unconditional_book_when_given_uninformative_probabilities():
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(0, 0.01, (800, 4)) @ np.diag([1, 2, 1, 2]), columns=list("ABCD"))
    P = np.full((800, 2), 0.5)
    mom = rg.regime_moments(X, P, shrink=False)
    full = np.cov(X.to_numpy(), rowvar=False, ddof=0)
    for k in range(2):
        assert np.abs(mom["cov"][k] - full).max() < 1e-12                                # probability weights equal: the regime covariance is the sample covariance
    mu, cov = rg.mixture_moments([0.5, 0.5], mom["mu"], mom["cov"])
    assert np.abs(cov - full).max() < 1e-12
