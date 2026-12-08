"""Round-2 independent verification of the S13 fix round: every fix is re-checked against an independent derivation and by trying to break it (collinear guard, sign alignment, one cost/turnover
convention end to end, capacity through the API, Bayesian weights out of sample, point-in-time local level, hash and typed-evidence domain, the ledger's clock, ledger thinning)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.alphalab import combine as cb
from src.alphalab import crowding as cr
from src.alphalab import dashboard as dbd
from src.alphalab import economics as ec
from src.alphalab import lifecycle as lc
from src.alphalab import orthogonal as og
from src.alphalab import capacity as cap
from src.alphalab.world import simulate_alpha_world
from src.models.regression import cross_sectional_ic
from tests.test_verify_alpha_api import P, app, post  # noqa: F401  (the API fixture of the first round)
from tests.test_verify_alpha_economics import _ar1_panel
from tests.test_verify_alpha_evidence import _commit, _ledger, _world


def _panel(rng, T, N, K=1):
    idx = pd.bdate_range("2015-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    return [pd.DataFrame(rng.standard_normal((T, N)), index=idx, columns=cols) for _ in range(K)]


# ---------------------------------------------------------------------------------------------------------------------- S13.0.09 collinear guard
def test_collinear_guard_flags_every_exact_multiple_duplicates_and_scale_free_cases_and_leaves_near_collinear_streams_alone():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(3000) * 0.01 + 0.0004
    ex = pd.DataFrame({"x": x})
    for k in (1.0, 1.5, -2.0, 0.37, 1e3, 1e-6, -1e-8):
        r = og.marginal_sharpe(ex, pd.Series(k * x))
        assert r["collinear"] is True and r["gain_sr2"] == 0.0 and np.isnan(r["t"]), k
    # a combination of SEVERAL existing streams
    X2 = pd.DataFrame({"a": x, "b": rng.standard_normal(3000) * 0.01})
    assert og.marginal_sharpe(X2, 0.4 * X2["a"] - 1.1 * X2["b"])["collinear"]
    # a duplicated EXISTING book neither raises nor changes the best combination
    dup = pd.DataFrame({"a": x, "b": x, "c": X2["b"].to_numpy()})
    assert og.max_sharpe_sq(dup) == pytest.approx(og.max_sharpe_sq(dup[["a", "c"]]), rel=1e-8)
    assert not og.marginal_sharpe(dup, pd.Series(rng.standard_normal(3000) * 0.01 + 0.0003))["collinear"]
    # near-collinear: a relative residual of 1e-5 / 1e-3 / 1e-1 is a real (tiny) residual risk: not flagged, the identity still holds, and with zero true alpha the gain is noise of order 1/T
    for noise in (1e-5, 1e-3, 1e-1):
        y = pd.Series(1.5 * x + noise * 0.01 * rng.standard_normal(3000))
        r = og.marginal_sharpe(ex, y)
        assert not r["collinear"], noise
        both = pd.concat([ex, y.rename("n")], axis=1)
        assert r["gain_sr2"] == pytest.approx(og.max_sharpe_sq(both) - og.max_sharpe_sq(ex), rel=1e-6 if noise > 1e-4 else 1e-3, abs=1e-12), noise      # condition number ~1e10 at noise 1e-5: the difference of two SR2 loses digits, the OLS form is the accurate one
        assert r["gain_sr2"] < 8.0 / 3000, noise
    # a REAL alpha on top of an exact multiple is not hidden by the guard (residual far above rounding)
    r = og.marginal_sharpe(ex, pd.Series(1.5 * x + 0.0005))
    assert not r["collinear"] or r["gain_sr2"] == 0.0                              # a constant add-on has zero residual variance: documented as 'and an intercept'
    r2 = og.marginal_sharpe(ex, pd.Series(1.5 * x + 0.0005 + 0.002 * rng.standard_normal(3000)))
    assert not r2["collinear"] and r2["gain_sr2"] == pytest.approx((0.0005 / 0.002) ** 2, rel=0.5)


def test_collinear_dashboard_and_leave_one_out_do_not_crash_and_report_zero_marginal_value_for_a_duplicated_book():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(1500) * 0.01 + 0.0004
    R = pd.DataFrame({"a": x, "b": 2.0 * x, "c": rng.standard_normal(1500) * 0.01 + 0.0002})
    loo = og.leave_one_out(R)
    assert loo.loc["a", "marginal_sr2"] == pytest.approx(0.0, abs=1e-8) and loo.loc["b", "marginal_sr2"] == pytest.approx(0.0, abs=1e-8)
    assert loo.loc["c", "marginal_sr2"] > 0


# ---------------------------------------------------------------------------------------------------------------------- S13.0.10 effective number
def _latent_signals(rng, signs, strength, T=150, N=60):
    """len(signs) signals driven by shared latent factors: signal i = signs[i] * factor[group_i] + noise, with the pairwise rank correlation inside a group of magnitude about ``strength``."""
    sig = {}
    fac = {}
    for i, (g, s) in enumerate(signs):
        if g not in fac:
            fac[g] = _panel(rng, T, N)[0]
        noise = _panel(rng, T, N)[0]
        sig[f"s{i}"] = s * (np.sqrt(strength) * fac[g] + np.sqrt(1 - strength) * noise)
    return sig


def test_effective_number_counts_groups_of_strongly_related_signals_whatever_their_signs():
    rng = np.random.default_rng(3)
    for signs, groups in (([(0, 1), (0, -1), (1, 1)], 2), ([(0, 1), (0, 1), (0, -1), (1, -1), (1, 1), (2, 1)], 3), ([(0, -1), (1, -1), (2, -1), (3, 1)], 4)):
        r = og.redundancy_report(_latent_signals(rng, signs, 0.9))
        assert groups * 0.8 <= r["effective_number"] <= groups * 1.4, (signs, r["effective_number"])
        assert r["effective_number"] <= len(signs) + 1e-9
        assert len(r["clusters"]) == groups


def test_the_original_defect_negative_copy_is_fixed_and_independent_signals_with_noise_correlations_are_never_flipped():
    rng = np.random.default_rng(4)
    a, c, n1 = _panel(rng, 150, 40, 3)
    b = -a + 0.01 * n1
    r = og.redundancy_report({"a": a, "b": b, "c": c})
    assert r["redundant"] == ["b"] and r["sign_flipped"] in (["b"], ["a"]) and r["effective_number"] <= 3 + 1e-9 and 1.7 < r["effective_number"] < 2.4
    ind = og.redundancy_report({k: v for k, v in zip("abcd", _panel(rng, 150, 40, 4))})
    assert ind["sign_flipped"] == [] and ind["effective_number"] == pytest.approx(16 / ind["corr"].to_numpy().sum(), rel=1e-12)


@pytest.mark.xfail(strict=True, reason="REMAINING DEFECT (S13.0.10): sign alignment is applied only to pairs with |corr| >= the clustering threshold (0.7). Two signals with a MODERATE negative rank correlation (-0.46: e.g. a momentum and a reversal signal) are "
                                       "not aligned, so effective_number = K^2 / sum(C) = 3.71 for K = 2 signals: still above the number of signals. The sign of a signal is arbitrary at any correlation.")
def test_effective_number_never_exceeds_the_number_of_signals_for_a_moderately_negative_correlation():
    rng = np.random.default_rng(0)
    a, e = _panel(rng, 200, 50, 2)
    b = -0.5 * a + np.sqrt(0.75) * e
    r = og.redundancy_report({"a": a, "b": b})
    assert r["corr"].iloc[0, 1] < -0.3
    assert r["effective_number"] <= 2.0 + 1e-9


# ---------------------------------------------------------------------------------------------------------------------- one cost / turnover convention end to end
def test_one_convention_signal_book_breakeven_net_returns_and_ar1_closed_form_agree():
    rng = np.random.default_rng(5)
    S, idx, cols = _ar1_panel(rng, 500, 120, 0.9)
    R = pd.DataFrame(0.01 * rng.standard_normal((500, 120)) + 0.0 * S.to_numpy(), index=idx, columns=cols)
    R = R + 0.0006 * S.shift(1).fillna(0.0)                                         # a small real alpha so the break-even is positive
    b = ec.signal_book(S, R)
    w = b["weights"]
    traded = w.diff().abs().sum(axis=1).loc[b["turnover"].index]
    np.testing.assert_allclose(b["turnover"].to_numpy(), traded.to_numpy(), atol=1e-14)                  # 'turnover' is purchases plus sales
    np.testing.assert_allclose(b["turnover_one_way"].to_numpy(), 0.5 * traded.to_numpy(), atol=1e-14)
    # independent buys and sells: the sum of positive changes equals the sum of negative changes (dollar neutral, gross 1) and each equals the one-way turnover
    d = w.diff().loc[b["turnover"].index]
    np.testing.assert_allclose(d.clip(lower=0).sum(axis=1).to_numpy(), b["turnover_one_way"].to_numpy(), atol=1e-12)
    np.testing.assert_allclose((-d.clip(upper=0)).sum(axis=1).to_numpy(), b["turnover_one_way"].to_numpy(), atol=1e-12)
    # break-even: at c* per traded dollar the net mean is exactly zero, and the grid charges every traded dollar
    r = ec.breakeven_cost(b["gross"], b["turnover"], 252.0, 2.0, 1, 30, 0)
    g = b["gross"].loc[traded.index]
    assert (g - r["breakeven_bps"] * 1e-4 * traded).mean() == pytest.approx(0.0, abs=1e-12)
    for c in (1.0, 5.0, 20.0):
        assert r["grid"].loc[c, "ann_return"] == pytest.approx(252 * (g - c * 1e-4 * traded).mean(), rel=1e-10)
    # a round trip (buy then sell the same notional) therefore costs 2c: a single full reversal of a two-asset book trades 2 and costs 2 c per unit of gross book
    two = pd.DataFrame({"x": [1.0, 1.0, -1.0, -1.0], "y": [-1.0, -1.0, 1.0, 1.0]}, index=pd.bdate_range("2020-01-01", periods=4))
    bk = ec.signal_book(two, pd.DataFrame(0.0, index=two.index, columns=two.columns), lag=1)
    assert bk["turnover"].max() == pytest.approx(2.0) and bk["turnover_one_way"].max() == pytest.approx(1.0)
    # the AR(1) closed form is in ONE-WAY units: measured one-way turnover equals sqrt((1-phi)/2) and the report's traded notional is twice it
    rep = ec.turnover_report(S, R)
    assert rep["turnover_per_period"] == pytest.approx(np.sqrt(0.1 / 2), rel=0.03)
    assert rep["traded_per_period"] == pytest.approx(2 * rep["turnover_per_period"], rel=1e-12) and rep["traded_per_year"] == pytest.approx(252 * rep["traded_per_period"], rel=1e-12)


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.9, 0.97])
def test_implied_ar1_turnover_and_half_life_use_the_inverse_of_the_spearman_relation_and_are_now_accurate(phi):
    rng = np.random.default_rng(int(phi * 100) + 11)
    S, idx, cols = _ar1_panel(rng, 700, 200, phi)
    R = pd.DataFrame(0.01 * rng.standard_normal((700, 200)), index=idx, columns=cols)
    rep = ec.turnover_report(S, R)
    assert rep["implied_ar1_coefficient"] == pytest.approx(phi, abs=0.015)
    assert rep["ar1_implied_turnover"] == pytest.approx(np.sqrt((1 - phi) / 2), rel=0.03)
    assert rep["ar1_implied_turnover"] == pytest.approx(rep["turnover_per_period"], rel=0.04)
    if phi > 0:
        assert rep["position_half_life"] == pytest.approx(np.log(0.5) / np.log(phi), rel=0.12)


def test_dashboard_net_sharpe_breakeven_and_the_promotion_cost_margin_use_the_traded_notional_and_the_policy_turnover_is_one_way():
    w = simulate_alpha_world(40, 900, (0.08, 0.06, 0.0), (0.7, 0.5, 0.5), seed=6)
    sigs = {k: w["signals"][k] for k in ("signal_0", "signal_1", "signal_2")}
    r = dbd.compare_signals(sigs, w["returns"], 1, 8.0, include_combinations=False)
    t = r["table"]
    for k in sigs:
        b = ec.signal_book(sigs[k], w["returns"])
        both = pd.concat([b["gross"], b["turnover"]], axis=1, keys=["g", "tau"]).dropna()
        net = both["g"] - 8e-4 * both["tau"]
        assert t.loc[k, "net_sharpe_at_cost"] == pytest.approx(net.mean() / net.std(ddof=1) * np.sqrt(252), rel=1e-9), k
        assert t.loc[k, "traded_per_year"] == pytest.approx(2 * t.loc[k, "turnover_per_year"], rel=1e-12)
        assert t.loc[k, "breakeven_bps"] == pytest.approx(1e4 * both["g"].mean() / both["tau"].mean(), rel=1e-9)


def test_lifecycle_auto_mode_feeds_the_policy_one_way_turnover_and_a_per_traded_dollar_break_even(app):
    r = post(app, "evidence", {"kind": "lifecycle", "stage": "research", "n_assets": 40, "n_days": 700, "assumed_cost_bps": 5.0})
    ev = {k: v for b in r["blocks"] if b["type"] == "kv" and b["title"] == "Evidence used" for k, v in b["items"]}
    ctx_w = simulate_alpha_world(n_assets=40, n_days=700, betas=(0.05, 0.0375, 0.0, 0.0), phi=(0.9, 0.5, 0.5, 0.5), redundant_of={3: 0}, redundancy_noise=0.35, seed=0)
    b = ec.signal_book(ctx_w["signals"]["signal_0"], ctx_w["returns"])
    both = pd.concat([b["gross"], b["turnover"]], axis=1, keys=["g", "tau"]).dropna()
    assert ev["breakeven bps"] == pytest.approx(1e4 * both["g"].mean() / both["tau"].mean(), rel=1e-6)
    assert ev["turnover per year"] == pytest.approx(0.5 * 252 * both["tau"].mean(), rel=1e-6)


# ---------------------------------------------------------------------------------------------------------------------- capacity
def _kv(res, title_part):
    for b in res["blocks"]:
        if b["type"] == "kv" and title_part in b["title"]:
            return {k: v for k, v in b["items"]}
    raise AssertionError(title_part)


def test_the_capacity_analysis_end_to_end_equals_an_independent_computation_from_the_books_traded_notional(app):
    body = {"kind": "capacity", "n_assets": 60, "n_days": 1200, "strength": 0.12, "adv": 3e9, "impact_coefficient": 1.3, "linear_cost_bps": 1.5, "floor_share": 0.4, "seed": 3}
    r = post(app, "economics", body)
    w = simulate_alpha_world(n_assets=60, n_days=1200, betas=(0.12, 0.09, 0.0, 0.0), phi=(0.9, 0.5, 0.5, 0.5), redundant_of={3: 0}, redundancy_noise=0.35, seed=3)
    S, Rt = w["signals"]["signal_0"], w["returns"]
    z = S.sub(S.mean(axis=1), axis=0)
    wt = z.div(z.abs().sum(axis=1), axis=0).shift(1)
    gross = (wt * Rt).sum(axis=1, min_count=1)
    traded = wt.diff().abs().sum(axis=1, min_count=1)
    both = pd.concat([gross, traded], axis=1, keys=["g", "t"]).dropna()
    g, T = both["g"].mean() * 252, both["t"].mean() * 252
    sigma = float(Rt.std().mean())
    kappa = 1.3 * sigma * np.sqrt(T / (252 * 3e9))
    c = 1.5e-4
    inp = _kv(r, "Inputs")
    assert inp["gross alpha per year"] == pytest.approx(g, rel=1e-6) and inp["kappa"] == pytest.approx(kappa, rel=1e-6)
    assert any(abs(v - T) < 1e-6 * T for k, v in inp.items() if "traded notional" in k)
    cf = _kv(r, "Capacity (closed form")
    A0 = ((g / T - c) / kappa) ** 2
    A_f = ((g * (1 - 0.4) / T - c) / kappa) ** 2
    A_s = ((g - T * c) / (1.5 * T * kappa)) ** 2
    assert cf["A0"] == pytest.approx(A0, rel=1e-6) and cf["A floor"] == pytest.approx(A_f, rel=1e-6) and cf["A star"] == pytest.approx(A_s, rel=1e-6)


def test_capacity_for_book_is_faithful_to_the_defect_found_the_one_way_figure_understates_the_explicit_cost_by_2_sqrt_2():
    """The first-round xfail fed the closed form a hand-made one-way T and demanded it equal the explicit cost, which no code change can satisfy (the closed form is arithmetic on T). The faithful form of the finding is the
    WIRING: the book's capacity must come from the TRADED notional. Re-derived here independently of the fixer's rewrite on a book with unequal trade sizes' aggregate: the explicit per-trade square-root cost of the
    same trades equals T kappa sqrt(A) with T = traded notional exactly when trades are equal, and the one-way figure is wrong by 2 sqrt(2) in that case."""
    rng = np.random.default_rng(7)
    N, D, A = 20, 250, 1e9
    trades = pd.DataFrame(0.02 * np.sign(rng.standard_normal((D, N))), columns=[f"A{i}" for i in range(N)])
    sigma = pd.DataFrame(0.01, index=trades.index, columns=trades.columns)
    adv = pd.DataFrame(1e9 / N, index=trades.index, columns=trades.columns)
    explicit = float(cap.impact_cost(trades, A, sigma, adv, 1.0, 0.0).mean() * 252)
    traded = trades.abs().sum(axis=1)
    out = ec.capacity_for_book(pd.Series(0.001, index=traded.index), traded, 0.01, 1e9, 1.0, 0.0, 0.5)
    assert out["traded_per_year"] * out["kappa"] * np.sqrt(A) == pytest.approx(explicit, rel=1e-9)
    one_way = 0.5 * out["traded_per_year"]
    assert one_way * ec.kappa_from_market(0.01, 1e9, one_way, 1.0) * np.sqrt(A) == pytest.approx(explicit / (2 * np.sqrt(2)), rel=1e-9)
    # and the capacity itself: with the explicit cost the net return is zero exactly at the closed form's A0
    cf = out["closed_form"]
    net0 = cf["net_at_zero"] - out["traded_per_year"] * out["kappa"] * np.sqrt(cf["A0"])
    assert net0 == pytest.approx(0.0, abs=1e-10)
    # for a book with UNEQUAL trade sizes the aggregate-ADV closed form is a simplification (Jensen): it must be within a small factor of the per-asset explicit cost, not the 2.83x of the old wiring
    Z = pd.DataFrame(rng.standard_normal((D, N)) * np.abs(rng.standard_normal((1, N))), columns=trades.columns)
    tr = 0.01 * Z
    tot = tr.abs().sum(axis=1)
    ex2 = float(cap.impact_cost(tr, A, sigma, adv, 1.0, 0.0).mean() * 252)
    cf2 = ec.capacity_for_book(pd.Series(0.001, index=tot.index), tot, 0.01, 1e9, 1.0, 0.0)
    ratio = (cf2["traded_per_year"] * cf2["kappa"] * np.sqrt(A)) / ex2
    assert 0.5 < ratio < 1.01                                                   # the closed form never overstates the cost (Jensen) and is within 2x for these unequal trades


# ---------------------------------------------------------------------------------------------------------------------- S13.0.20 Bayesian weights and the local level
def _nw_se(x, lags):
    n = len(x)
    e = x - x.mean()
    var = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1.0)) * (e[k:] @ e[:-k]) / n
    return np.sqrt(var / n)


def test_bayes_weights_in_walk_forward_equal_an_independent_recomputation_beat_nothing_by_construction_and_are_point_in_time():
    rng = np.random.default_rng(8)
    T, N, K = 520, 60, 5
    beta = np.array([0.15, 0.10, 0.05, 0.0, 0.0])
    C = np.eye(K)
    C[0, 1] = C[1, 0] = 0.5
    Z = rng.standard_normal((T, N, K)) @ np.linalg.cholesky(C).T
    y = Z @ beta + rng.standard_normal((T, N))
    idx = pd.bdate_range("2015-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    sig = {f"s{k}": pd.DataFrame(Z[:, :, k], index=idx, columns=cols) for k in range(K)}
    Y = pd.DataFrame(y, index=idx, columns=cols)
    h = 3
    fwd = Y.rolling(h).sum().shift(-(h - 1))                                       # the label over dates t .. t+h-1 (it contains the date the signals predict); complete at t+h-1
    wf = cb.walk_forward_combination(sig, fwd, h, ("ic", "optimal", "bayes"), 250, 21, 0.1, None, "pearson", 8)
    ic = pd.DataFrame({k: cross_sectional_ic(v, fwd, "pearson", 8) for k, v in sig.items()})
    for r in (250, 292, 460):
        past = ic.iloc[: r - h + 1]                                               # dates u <= r - h
        est = past.mean().to_numpy()
        se = np.array([_nw_se(past[c].dropna().to_numpy(), h - 1) for c in past.columns])
        mu0 = est.mean()
        tau2 = max(0.0, est.var(ddof=1) - np.mean(se ** 2))
        B = se ** 2 / (se ** 2 + tau2) if tau2 > 0 else np.ones(K)
        post = B * mu0 + (1 - B) * est
        mats = []
        for i in range(0, r + 1, 5):
            M = np.column_stack([sig[k].iloc[i].to_numpy() for k in sig])
            M = (M - M.mean(0)) / M.std(0)
            mats.append(np.corrcoef(M, rowvar=False))
        Cm = np.mean(mats, axis=0)
        w = np.linalg.solve(Cm + 0.1 * np.eye(K), post)
        np.testing.assert_allclose(wf["weights"]["bayes"].iloc[r].to_numpy(), w / np.abs(w).sum(), atol=1e-9)
        assert not np.allclose(wf["weights"]["bayes"].iloc[r], wf["weights"]["optimal"].iloc[r])
    s = wf["summary"]
    assert s.loc["bayes", "kind"] == "combination" and s.loc["bayes", "mean_ic"] > 0.1 and s.loc["bayes", "mean_ic"] > s.loc["s4", "mean_ic"] + 0.05      # scored out of sample; far better than a pure-noise signal
    assert abs(s.loc["bayes", "mean_ic"] - s.loc["optimal", "mean_ic"]) < 0.03                       # with a clearly dispersed true IC the posterior is close to the raw means
    # rewrite the future
    cut = 430
    sig2 = {k: v.copy() for k, v in sig.items()}
    for v in sig2.values():
        v.iloc[cut + 1:] = rng.standard_normal(v.iloc[cut + 1:].shape)
    Y2 = Y.copy()
    Y2.iloc[cut + 1:] = rng.standard_normal(Y2.iloc[cut + 1:].shape) * 4
    wf2 = cb.walk_forward_combination(sig2, Y2.rolling(h).sum().shift(-(h - 1)), h, ("ic", "optimal", "bayes"), 250, 21, 0.1, None, "pearson", 8)
    last = max(r for r in range(250, T, 21) if r + h <= cut)
    pd.testing.assert_frame_equal(wf["weights"]["bayes"].iloc[: last + 1], wf2["weights"]["bayes"].iloc[: last + 1], check_exact=True)
    with pytest.raises(ValueError, match="at least 3"):
        cb.walk_forward_combination({k: sig[k] for k in ("s0", "s1")}, fwd, h, ("bayes",), 250, 21)


def test_the_bayesian_api_analysis_shows_weights_and_scores_them_out_of_sample_and_the_combination_api_accepts_the_bayes_method(app):
    r = post(app, "combine", {"kind": "bayes", "n_assets": 50, "n_days": 900, "min_history": 250})
    titles = [b.get("title", "") for b in r["blocks"]]
    assert any("Weights from the whole sample" in t for t in titles) and any("Out-of-sample IC of the weightings" in t for t in titles)
    wt = next(b for b in r["blocks"] if b.get("title", "").startswith("Weights from the whole sample"))
    for j in range(1, len(wt["columns"])):
        assert sum(abs(row[j]) for row in wt["rows"]) == pytest.approx(1.0, abs=2e-3)
    oos = next(b for b in r["blocks"] if b.get("title", "").startswith("Out-of-sample IC of the weightings"))
    assert {"bayes", "ic", "optimal", "equal"} <= {row[0] for row in oos["rows"]}
    c = post(app, "combine", {"kind": "combination", "n_assets": 50, "n_days": 900, "signals": "signal_0,signal_1,signal_2", "methods": "ic, bayes"})
    assert "bayes" in " ".join(str(b) for b in c["blocks"])
    from src.webapp.api import ApiError

    with pytest.raises(ApiError, match="3 signals"):
        app.extra_post[P + "combine"]({"kind": "combination", "signals": "signal_0,signal_1", "methods": "bayes"})


def test_local_level_filter_is_point_in_time_with_the_default_variance_equals_a_kalman_filter_up_to_the_variance_convention():
    rng = np.random.default_rng(9)
    x = pd.Series(0.03 + 0.1 * rng.standard_normal(400), index=pd.bdate_range("2015-01-01", periods=400))
    y = x.copy()
    y.iloc[251:] = 8.0 * rng.standard_normal(149)
    for q in (0.0, 0.0004, 0.01):
        a, b = cb.local_level_filter(x, state_var=q), cb.local_level_filter(y, state_var=q)
        pd.testing.assert_frame_equal(a.iloc[:251], b.iloc[:251], check_exact=True)
    assert np.isnan(cb.local_level_filter(x, state_var=0.0)["var"].iloc[0])
    # with a fixed variance it is exactly the Kalman recursion; with the expanding variance it stays within 3 posterior sd of an absolute-P Kalman run at the expanding variance after 60 dates
    r_, q = 0.01, 0.0004
    out = cb.local_level_filter(x, obs_var=r_, state_var=q)
    m, P = x.iloc[0], r_
    ms = [m]
    for v in x.iloc[1:]:
        Pp = P + q
        K = Pp / (Pp + r_)
        m, P = m + K * (v - m), (1 - K) * Pp
        ms.append(m)
    np.testing.assert_allclose(out["mean"], ms, atol=1e-12)
    d = cb.local_level_filter(x, state_var=q)
    assert np.abs(d["mean"].iloc[60:] - out["mean"].iloc[60:]).max() < 0.02


@pytest.mark.xfail(strict=True, reason="REMAINING DEFECT (S13.0.20): the filter function is fixed, but run_bayes still calls it with state_var = drift^2 x float(series.var()), the variance of the WHOLE IC series, so the plotted local-level line "
                                       "(labelled 'both filtered only') depends on later data through the drift scale (reproduced by spying on the call: state_var equals drift^2 x the full-sample variance to 1e-9).")
def test_the_api_local_level_line_is_point_in_time_the_state_variance_scale_must_not_use_later_data(app, monkeypatch):
    """Spy on what run_bayes hands the filter: the filtered line shown on the page must not change when later ICs change."""
    import src.webapp.alpha_kinds_b as kb

    seen = {}
    real = cb.local_level_filter

    def spy(series, obs_var=None, state_var=0.0, prior_var=1e6):
        if state_var > 0:
            seen["series"], seen["state_var"] = pd.Series(series).copy(), state_var
        return real(series, obs_var, state_var, prior_var)

    monkeypatch.setattr(kb.cb, "local_level_filter", spy)
    post(app, "combine", {"kind": "bayes", "n_assets": 40, "n_days": 700, "drift": 0.1})
    s, q = seen["series"], seen["state_var"]
    # the drift scale is drift^2 times a variance: it must be the variance of information available early, not of the whole series. Test: it equals the whole-series variance (look-ahead) or not.
    assert q != pytest.approx(0.1 ** 2 * float(s.var()), rel=1e-9), "the state variance of the plotted filter is drift^2 x the variance of the WHOLE IC series (a look-ahead through a hyper-parameter)"


# ---------------------------------------------------------------------------------------------------------------------- S13.0.25 hash and typed evidence
GOOD = {"n_dates": 800, "t_hac": 3.6, "adjusted_pass": True, "ic_stability": 0.8, "incremental_share": 0.7, "marginal_t": 3.0, "breakeven_bps": 20.0, "turnover_per_year": 20.0}


def test_the_record_hash_covers_cost_capital_and_everything_else_and_is_stable_for_equal_inputs():
    base = lc.evaluate_stage("paper", {"prospective_decisions": 70, "prospective_e": 25.0, "decay_alarms": 0, "capacity": 5e8, "owner_signoff": True, "marginal_t": 3.0, "breakeven_bps": 30.0}, lc.Policy(), 5.0, 1e8)
    same = lc.evaluate_stage("paper", {"owner_signoff": True, "capacity": 5e8, "decay_alarms": 0, "prospective_e": 25.0, "prospective_decisions": 70, "marginal_t": 3.0, "breakeven_bps": 30.0}, lc.Policy(), 5.0, 1e8)
    assert base["hash"] == same["hash"] and base["decision"] == "promote"
    assert base["hash"] != lc.evaluate_stage("paper", {"prospective_decisions": 70, "prospective_e": 25.0, "decay_alarms": 0, "capacity": 5e8, "owner_signoff": True, "marginal_t": 3.0, "breakeven_bps": 30.0}, lc.Policy(), 6.0, 1e8)["hash"]
    other_cap = lc.evaluate_stage("paper", {"prospective_decisions": 70, "prospective_e": 25.0, "decay_alarms": 0, "capacity": 5e8, "owner_signoff": True, "marginal_t": 3.0, "breakeven_bps": 30.0}, lc.Policy(), 5.0, 4e8)
    assert other_cap["hash"] != base["hash"] and other_cap["decision"] == "hold"                  # planned capital 4e8 needs capacity >= 8e8: the decision AND the hash change
    assert lc.evaluate_stage("retired", GOOD, assumed_cost_bps=1.0)["hash"] != lc.evaluate_stage("retired", GOOD, assumed_cost_bps=2.0)["hash"]
    assert lc.evaluate_stage("research", GOOD, lc.Policy(), 5.0, None)["hash"] != lc.evaluate_stage("research", GOOD, lc.Policy(), 5.0, 1e6)["hash"]


def test_typed_evidence_is_strictly_validated_at_module_and_api_level(app):
    bad = [("ic_stability", 1.01), ("ic_stability", -0.1), ("ic_stability", 5), ("decay_alarms", -1), ("decay_alarms", 1.5), ("n_dates", -5), ("n_dates", 10.5), ("turnover_per_year", -1.0), ("capacity", -1.0),
           ("prospective_e", -3.0), ("prospective_decisions", -1), ("t_hac", True), ("t_hac", "3"), ("t_hac", float("inf")), ("breakeven_bps", float("-inf")), ("adjusted_pass", 1), ("owner_signoff", "yes")]
    for k, v in bad:
        with pytest.raises(ValueError):
            lc.evaluate_stage("research", {**GOOD, k: v})
    for k, v in (("ic_stability", 0.0), ("ic_stability", 1.0), ("decay_alarms", 0), ("n_dates", 0), ("turnover_per_year", 0.0), ("prospective_e", 0.0), ("t_hac", -4.2), ("marginal_t", -1.0), ("incremental_share", 1.7), ("adjusted_pass", True)):
        lc.evaluate_stage("research", {**GOOD, k: v})                                                         # edges of the domain and legitimately unbounded fields are accepted
    lc.evaluate_stage("research", {**GOOD, "t_hac": float("nan"), "marginal_t": None})                       # missing evidence is not an error
    manual = {"kind": "lifecycle", "mode": "manual", "stage": "research", "n_dates": "800", "t_hac": "3.6", "adjusted_pass": "yes", "ic_stability": "0.8", "incremental_share": "0.7", "marginal_t": "3", "breakeven_bps": "20", "turnover_per_year": "20"}
    assert post(app, "evidence", manual)["reading"].startswith("PROMOTE")
    from src.webapp.api import ApiError

    for k, v in (("ic_stability", "5"), ("ic_stability", "-0.2"), ("decay_alarms", "-1"), ("turnover_per_year", "-10"), ("n_dates", "-800"), ("prospective_e", "-3"), ("capacity", "-5")):
        with pytest.raises(ApiError):
            app.extra_post[P + "evidence"]({**manual, k: v})
    # the page's text parser still truncates a fractional count silently: a count typed as 3.7 becomes 3
    r = post(app, "evidence", {**manual, "n_dates": "800.9"})
    ev = {k: v for b in r["blocks"] if b["type"] == "kv" and b["title"] == "Evidence used" for k, v in b["items"]}
    assert ev["n dates"] == 800


# ---------------------------------------------------------------------------------------------------------------------- S13.0.24 ledger
def test_legitimate_prospective_commitments_still_count_sixty_on_time_and_forty_replays(tmp_path):
    reg = _ledger(tmp_path)
    sig, px = _world()
    for d in range(10, 70):
        ts = sig.index[d]
        r = _commit(reg, sig, d, ts + pd.Timedelta(hours=20))
        assert r["classification"] == "prospective", r
        lc.settle_from_prices(reg, r["commitment_id"], ts, 1, px)
    late = sig.index[-1] + pd.Timedelta(days=30)
    for d in range(70, 110):
        r = _commit(reg, sig, d, late)
        assert r["classification"] == "replay"
        lc.settle_from_prices(reg, r["commitment_id"], sig.index[d], 1, px)
    out = lc.prospective_evidence(reg, "x", "1", 1)
    assert out["counts"]["prospective"]["settled"] == 60 and out["counts"]["replay"]["settled"] == 40 and out["evidence"]["n_used"] == 60
    # a commitment written a few hours before the first return day still counts; one written at the close of the first return day does not
    ts = sig.index[80]
    early = lc.commit_signal(reg, "edge", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=3), now=(ts + pd.Timedelta(days=1) - pd.Timedelta(minutes=1)).timestamp())
    late_edge = lc.commit_signal(reg, "edge2", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=3), now=(ts + pd.Timedelta(days=1) + pd.Timedelta(minutes=1)).timestamp())
    assert early["classification"] == "prospective" and late_edge["classification"] == "replay"


def test_every_route_to_make_a_historical_decision_prospective_by_declaring_a_late_label_start_is_closed_beyond_the_cap(tmp_path):
    from src.ml import prospective as pr

    reg = _ledger(tmp_path)
    sig, px = _world()
    ts = sig.index[30]
    for label in (pd.Timestamp("2099-01-01"), ts + pd.Timedelta(days=30), ts + pd.offsets.BDay(3), ts + pd.offsets.BDay(10)):
        r = lc.commit_signal(reg, f"lie{label.date()}", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=5), label_start=label)
        assert r["classification"] == "replay", (label, r)
    # directly through the ledger's own function
    r = pr.commit(reg, strategy_version="alpha:direct@1", decision_ts=ts, universe_version="u", horizon=1, forecasts={k: float(v) for k, v in sig.loc[ts].items()}, data_cutoff=ts, fit_cutoff=ts, model_created=ts - pd.Timedelta(days=5),
                  label_start=pd.Timestamp("2099-01-01"), actor="attacker")
    assert r["classification"] == "replay"
    assert pr.classify(pd.Timestamp("2026-12-08"), ts, pd.Timestamp("2099-01-01"), ts, ts, ts - pd.Timedelta(days=5))[0] == "replay"


def test_the_api_cannot_carry_a_clock_a_label_start_or_a_model_timestamp(app):
    from src.webapp.api import ApiError

    for key in ("now", "label_start", "model_created", "decision_ts", "data_cutoff", "fit_cutoff"):
        with pytest.raises(ApiError, match="no setting"):
            app.extra_post[P + "evidence"]({"kind": "prospective", "action": "commit", "source": "platform", "name": "x", key: "2020-01-01"})


@pytest.mark.xfail(strict=True, reason="REMAINING DEFECT (S13.0.24): the cap lets a caller declare label_start = decision + 2 business days, but settle_from_prices measures the outcome from the CLOSE OF THE DECISION DATE regardless. "
                                       "A commitment written at the evening of the first session after the decision (its whole 1-day outcome already observable) with label_start two sessions after the decision is classified "
                                       "'prospective', settles, and counts. Reproduced for a mid-week decision and for a Friday decision committed on Monday evening. Only module callers of lifecycle.commit_signal / ml.prospective.commit "
                                       "can pass label_start (the API cannot), so this is a module-level hole.")
def test_a_commitment_written_after_its_one_day_outcome_was_observable_cannot_count_as_prospective_even_with_a_declared_label_start(tmp_path):
    reg = _ledger(tmp_path)
    sig, px = _world()
    d = 30
    ts, nxt = sig.index[d], sig.index[d + 1]
    r = lc.commit_signal(reg, "hole", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=5), label_start=sig.index[d + 2], now=(nxt + pd.Timedelta(hours=20)).timestamp())
    assert r["classification"] == "replay", r["why"]


def test_ledger_evidence_thins_by_the_largest_of_the_stored_and_the_passed_horizon_and_says_so(tmp_path):
    reg = _ledger(tmp_path)
    sig, px = _world(160)
    for d in range(10, 110):
        ts = sig.index[d]
        r = lc.commit_signal(reg, "ov", "1", ts, sig.loc[ts], 5, model_created=ts - pd.Timedelta(days=5), now=(ts + pd.Timedelta(hours=20)).timestamp())
        lc.settle_from_prices(reg, r["commitment_id"], ts, 5, px)
    for passed in (1, 3, 5):
        ev = lc.prospective_evidence(reg, "ov", "1", passed)["evidence"]
        assert ev["thinning"] == 5 and ev["n_used"] == 20 and ev["stored_horizons"] == [5]
    assert (lc.prospective_evidence(reg, "ov", "1", 1)["evidence"]["horizon_note"] or "").startswith("the horizon passed (1)")
    ev10 = lc.prospective_evidence(reg, "ov", "1", 10)["evidence"]
    assert ev10["thinning"] == 10 and ev10["n_used"] == 10 and ev10["horizon_note"] is None
    # decisions the reader thins are business days apart: consecutive used decisions are at least 5 business days apart
    days = pd.to_datetime(ev10["dates"])
    assert (np.busday_count(days[:-1].values.astype("datetime64[D]"), days[1:].values.astype("datetime64[D]")) >= 10).all()
    # mixed horizons on one strategy version: the larger is used
    ts = sig.index[120]
    r = lc.commit_signal(reg, "ov", "1", ts, sig.loc[ts], 10, model_created=ts - pd.Timedelta(days=5), now=(ts + pd.Timedelta(hours=20)).timestamp())
    lc.settle_from_prices(reg, r["commitment_id"], ts, 10, px)
    mixed = lc.prospective_evidence(reg, "ov", "1", 1)["evidence"]
    assert mixed["thinning"] == 10 and mixed["stored_horizons"] == [5, 10]


# ---------------------------------------------------------------------------------------------------------------------- regression of rows whose code was touched
def test_pearson_ic_guard_is_relative_so_offsets_and_tiny_scales_still_give_the_correct_ic_and_only_constants_give_nan():
    rng = np.random.default_rng(12)
    S, F = _panel(rng, 40, 60, 2)
    F = 0.3 * S + F
    base = cross_sectional_ic(S, F, "pearson", 5)
    for off, sc in ((1e6, 1.0), (0.0, 1e-9), (1e4, 1e-6), (-3e5, 1e3)):
        got = cross_sectional_ic(S * sc + off, F, "pearson", 5)
        np.testing.assert_allclose(got.to_numpy(), base.to_numpy(), atol=1e-6 if off else 1e-10)
    for t in range(40):
        assert base.iloc[t] == pytest.approx(stats.pearsonr(S.iloc[t], F.iloc[t])[0], abs=1e-12)
    const = S * 0.0 + rng.standard_normal((40, 1))
    assert cross_sectional_ic(const, F, "pearson", 5).dropna().empty and cross_sectional_ic(F, const, "pearson", 5).dropna().empty
    assert cross_sectional_ic(S * 0.0 + 7.0, F, "pearson", 5).dropna().empty


def test_the_decay_reading_no_longer_prints_nan(app):
    r = post(app, "ic", {"kind": "decay", "source": "platform", "n_boot": 20})
    assert "nan" not in r["reading"].lower() and r["reading"].startswith("First-lag IC")
    r2 = post(app, "ic", {"kind": "decay", "n_assets": 80, "n_days": 2500, "n_boot": 20, "strength": 0.12, "tau": 5.0})
    assert "half-life" in r2["reading"] and "Truth" in r2["reading"]


@pytest.mark.parametrize("tab,body", [("combine", {"kind": "bayes", "n_assets": 120, "n_days": 2500}), ("combine", {"kind": "bayes", "n_assets": 200, "n_days": 3000}),
                                      ("combine", {"kind": "combination", "n_assets": 200, "n_days": 3000, "methods": "equal, ic, icir, optimal, bayes"})])
def test_cost_estimates_of_the_new_bayes_paths_hold_in_cpu_time_but_only_just(app, tab, body):
    """CPU time (process_time) is used because the shared machine's load inflates wall time several-fold. Measured on this tip: bayes 120x2500 11.9 s CPU against an estimate of 6.0 s (limit 2 x est + 1 = 13), bayes 200x3000
    17.5 s against 10.5 (limit 22), the 5-method combination 200x3000 19.8 s against 10.0 (limit 21): inside the tolerance, with ~5% to 10% of headroom, so the estimate for these paths is tight."""
    import time

    from src.webapp.alpha_lab_api import alpha_routes
    from src.webapp.alpha_ml_common import validate

    routes = alpha_routes(app)
    kind = routes.index[tab][body["kind"]]
    params = validate(kind, body)
    est = float(kind.est(params))
    t0 = time.process_time()
    routes._reply(tab, kind, params)
    cpu = time.process_time() - t0
    assert cpu <= 2.0 * est + 1.0, f"{body['kind']}: {cpu:.1f} s CPU against an estimate of {est:.1f} s"
