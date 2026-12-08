"""Independent verification of the out-of-sample harness of the portfolio engine (S18.0.29): independent accounting, rewrite-the-future identity of every walk-forward book, size and power of the
Sharpe-difference test with Holm adjustment by simulation (Wilson intervals), numerical-stability and audit outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.engine import evaluate as ev
from src.portfolio.engine.core import EngineConstraints
from tests.pfe_verify_util import wilson

CONS = EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None, net_exposure=1.0)


def rets(T, n, seed, vol=None, sharpe_ann=0.0, rho=0.0):
    rng = np.random.default_rng(seed)
    vol = np.full(n, 0.01) if vol is None else np.asarray(vol)
    C = np.full((n, n), rho) + (1 - rho) * np.eye(n)
    L = np.linalg.cholesky(C)
    X = rng.normal(size=(T, n)) @ L.T * vol + sharpe_ann / np.sqrt(252) * vol
    return pd.DataFrame(X, columns=[f"A{i}" for i in range(n)], index=pd.bdate_range("2010-01-01", periods=T))


# ----------------------------------------------------------------------------------------------------------------------------------- accounting
def test_walk_forward_net_returns_equal_my_independent_equal_weight_accounting_with_drift_and_costs():
    R = rets(500, 4, 0)
    out = ev.walk_forward(R, {"equal_weight": ("equal_weight", {})}, CONS, window=120, step=21, cost_bps=10.0, n_boot=10)
    X = R.to_numpy()
    held = np.zeros(4)
    equity = 1.0
    net, total_cost = [], 0.0
    for i in out["decision_rows"]:
        w = np.full(4, 0.25)
        cost = np.abs(w - held).sum() * 10e-4
        total_cost += cost
        prev = equity
        dollars = w * equity * (1 - cost)
        e = equity * (1 - cost)
        for t in range(i, min(i + 21, len(X))):
            e = e + dollars @ X[t]
            dollars = dollars * (1 + X[t])
            net.append(e / prev - 1.0)
            prev = e
        held, equity = dollars / e, e
    assert np.abs(np.array(net) - out["net_returns"]["equal_weight"].to_numpy()).max() < 1e-12
    assert abs(out["table"]["equal_weight"]["total_cost_bps"] - total_cost * 1e4) < 1e-9
    assert out["table"]["equal_weight"]["total_cost_bps"] >= 10.0 - 1e-9          # the first decision builds the whole book


# ----------------------------------------------------------------------------------------------------------------------------------- point in time
SPECS = {"equal_weight": ("equal_weight", {}), "min_variance": ("min_variance", {}), "hrp": ("hrp", {}), "mean_variance_sample": ("mean_variance", {}), "cvar": ("cvar", {"max_scenarios": 200}),
         "regime": ("regime", {}), "bayesian": ("bayesian", {"n_draws": 10}), "robust": ("robust", {"box_z": 1.0}), "nco": ("nco", {}), "risk_parity": ("risk_parity", {})}


@pytest.mark.parametrize("mu_method", ["zero", "sample"])
def test_every_walk_forward_book_is_bit_identical_when_all_returns_after_the_decision_are_rewritten(mu_method):
    R = rets(420, 4, 3, vol=[0.008, 0.01, 0.012, 0.015], sharpe_ann=0.3, rho=0.3)
    kw = dict(window=150, step=42, mu_method=mu_method, n_boot=5, benchmark="equal_weight")
    base = ev.walk_forward(R, SPECS, CONS, **kw)
    rows = base["decision_rows"]
    j = 2
    cut = rows[j]
    R2 = R.copy()
    rng = np.random.default_rng(99)
    R2.iloc[cut:] = rng.normal(0.01, 0.05, R2.iloc[cut:].shape)               # rewrite the whole future from the decision date on
    new = ev.walk_forward(R2, SPECS, CONS, **kw)
    for k in SPECS:
        a, b = base["books"][k].iloc[: j + 1], new["books"][k].iloc[: j + 1]
        assert a.equals(b), (k, (a - b).abs().max().max())
        assert base["net_returns"][k].iloc[:cut - rows[0]].equals(new["net_returns"][k].iloc[:cut - rows[0]])


def test_returns_before_the_window_do_not_matter_and_the_window_is_the_only_information():
    R = rets(500, 4, 4, vol=[0.008, 0.01, 0.012, 0.015], rho=0.2)
    i = 300
    a = ev.target_at(R, i, "min_variance", {}, CONS, window=120, horizon=21, cov_method="sample", mu_method="zero")["weights"]
    R2 = R.copy()
    R2.iloc[:i - 120] = 5.0
    b = ev.target_at(R2, i, "min_variance", {}, CONS, window=120, horizon=21, cov_method="sample", mu_method="zero")["weights"]
    assert a.equals(b)


# ----------------------------------------------------------------------------------------------------------------------------------- size and power of the outperformance test
def _wf(R, specs):
    return ev.walk_forward(R, specs, CONS, window=100, step=21, cost_bps=0.0, n_boot=200, seed=1)


def test_the_sharpe_difference_test_has_the_right_size_under_the_null_and_the_family_wise_error_is_controlled():
    """Four exchangeable, uncorrelated assets with identical mean and volatility: equal weights and inverse-volatility weights have the same true Sharpe ratio (their estimated weights differ by sampling
    noise only). The procedure may declare 'outperforms' in at most about 5% of worlds (Holm over three comparisons: family-wise)."""
    specs = {"equal_weight": ("equal_weight", {}), "inverse_vol": ("inverse_vol", {}), "hrp": ("hrp", {}), "risk_parity": ("risk_parity", {})}
    reps, rej, rej_any = 120, 0, 0
    for s in range(reps):
        R = rets(860, 4, 5000 + s, sharpe_ann=0.4)
        out = _wf(R, specs)
        flags = [c["outperforms"] or c["underperforms"] for c in out["comparisons"].values()]
        rej_any += any(flags)
        rej += out["comparisons"]["inverse_vol"]["outperforms"] or out["comparisons"]["inverse_vol"]["underperforms"]
    lo, hi = wilson(rej_any, reps)
    assert lo < 0.05 + 0.03, (rej_any, reps)          # family-wise rejection rate: the Wilson lower bound must not exceed 0.08
    lo1, hi1 = wilson(rej, reps)
    assert lo1 <= 0.07, (rej, reps)


def test_the_sharpe_difference_test_has_power_and_the_mean_return_test_alone_misses_a_pure_volatility_gain():
    specs = {"equal_weight": ("equal_weight", {}), "inverse_vol": ("inverse_vol", {})}
    vol = np.array([0.002, 0.004, 0.01, 0.05])
    reps = 30
    hits = 0
    for s in range(reps):                                              # equal Sharpe per asset: the inverse-volatility book is the tangency book and 1/N is dominated by the volatile name
        R = rets(2500, 4, 9000 + s, vol=vol, sharpe_ann=1.5)
        c = ev.walk_forward(R, specs, CONS, window=100, step=21, cost_bps=0.0, n_boot=200, seed=2)["comparisons"]["inverse_vol"]
        hits += c["outperforms"]
    assert wilson(hits, reps)[0] > 0.7, (hits, reps)
    # equal MEAN return in every asset: the two books have the same expected return and very different volatility. The Sharpe test sees it, the mean-return (HAC) test cannot.
    sharpe_hits, mean_hits = 0, 0
    for s in range(reps):
        rng = np.random.default_rng(31000 + s)
        R = pd.DataFrame(rng.normal(0.0006, 1, (1500, 4)) * 0 + 0.0006 + rng.normal(size=(1500, 4)) * vol, columns=list("ABCD"), index=pd.bdate_range("2010-01-01", periods=1500))
        c = ev.walk_forward(R, specs, CONS, window=100, step=21, cost_bps=0.0, n_boot=200, seed=2)["comparisons"]["inverse_vol"]
        sharpe_hits += c["outperforms"]
        mean_hits += c["p_hac_holm"] < 0.05
    assert wilson(sharpe_hits, reps)[0] > 0.7 and mean_hits <= 0.2 * reps, (sharpe_hits, mean_hits)


def test_holm_adjustment_is_applied_across_the_family_and_is_monotone():
    R = rets(700, 4, 77, vol=[0.004, 0.008, 0.016, 0.03], sharpe_ann=0.5)
    specs = {"equal_weight": ("equal_weight", {}), "inverse_vol": ("inverse_vol", {}), "hrp": ("hrp", {}), "min_variance": ("min_variance", {}), "risk_parity": ("risk_parity", {})}
    out = ev.walk_forward(R, specs, CONS, window=100, step=21, cost_bps=0.0, n_boot=200, seed=3)
    c = out["comparisons"]
    raw = np.array([v["p_bootstrap"] for v in c.values()])
    adj = np.array([v["p_bootstrap_holm"] for v in c.values()])
    m = len(raw)
    order = np.argsort(raw)
    expect = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * raw[i]))
        expect[i] = run
    assert np.abs(adj - expect).max() < 1e-12
    assert (adj >= raw - 1e-12).all()


def test_sharpe_difference_ci_and_pvalue_are_consistent_and_agree_in_sign_with_the_memmel_test_in_the_iid_case():
    R = rets(1500, 4, 5, vol=[0.004, 0.008, 0.016, 0.03], sharpe_ann=0.6)
    out = ev.walk_forward(R, {"equal_weight": ("equal_weight", {}), "inverse_vol": ("inverse_vol", {})}, CONS, window=100, step=21, cost_bps=0.0, n_boot=800, seed=4)
    c = out["comparisons"]["inverse_vol"]
    x, y = out["net_returns"]["inverse_vol"].to_numpy(), out["net_returns"]["equal_weight"].to_numpy()
    T = len(x)
    sx, sy = x.mean() / x.std(ddof=1), y.mean() / y.std(ddof=1)
    r = np.corrcoef(x, y)[0, 1]
    v = (2 * (1 - r) + 0.5 * (sx ** 2 + sy ** 2 - sx * sy * (1 + r ** 2))) / T          # Jobson-Korkie / Memmel asymptotic variance of the Sharpe difference (iid)
    z = (sx - sy) / np.sqrt(v)
    from scipy import stats
    p_memmel = 2 * (1 - stats.norm.cdf(abs(z)))
    assert np.sign(c["sharpe_diff"]) == np.sign(z)
    assert abs(np.log10(max(c["p_bootstrap"], 1e-3)) - np.log10(max(p_memmel, 1e-3))) < 1.0
    lo, hi = c["sharpe_diff_ci"]
    assert lo < c["sharpe_diff"] < hi


# ----------------------------------------------------------------------------------------------------------------------------------- audit / stability
def test_failed_decisions_are_counted_not_dropped_and_the_held_book_is_used():
    R = rets(400, 4, 8, vol=[0.01] * 4)
    impossible = EngineConstraints(min_weight=0.0, max_weight=0.1, gross_leverage=None, net_exposure=1.0)
    out = ev.walk_forward(R, {"equal_weight": ("equal_weight", {}), "min_variance": ("min_variance", {})}, impossible, window=100, step=42, n_boot=5)
    t = out["table"]["min_variance"]
    assert t["failed_decisions"] == t["decisions"] > 0
    assert out["books"]["min_variance"].abs().sum().sum() == 0                      # nothing was held: the book never moved off cash
    assert out["table"]["equal_weight"]["max_constraint_violation"] > 0.1           # 1/N breaches the 10% cap and the harness says so


def test_numerical_stability_report_scale_invariance_and_lipschitz_ratio():
    from src.portfolio.engine import methods as M
    R = rets(400, 5, 1, vol=[0.008, 0.01, 0.012, 0.015, 0.02], rho=0.3, sharpe_ann=0.4)
    inp = M.estimate_inputs(R, 21, "sample", "sample")
    r = ev.numerical_stability(inp, EngineConstraints(min_weight=0.0, max_weight=0.4, gross_leverage=None, net_exposure=1.0), "mean_variance")
    assert r["ok"] and r["scale_invariance_residual"] < 1e-6 and r["max_weight_change"] < 1e-5
