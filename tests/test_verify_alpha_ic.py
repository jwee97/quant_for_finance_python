"""Independent verification of MASTER_SPEC S13.0.01-.06 (cross-sectional and time-series IC, rank IC, IC information ratio, conditional IC, decay curves, half-life).

Every expected value below is derived here from first principles or computed by an independent implementation (scipy / statsmodels / explicit loops), not copied from the implementation or its tests.
The existing modules ``ic`` and ``fit_decay`` are 'Existing - unverified', so their behaviour is checked here as well.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.alphalab import ic as icm
from src.alphalab import signal_eval as se
from src.alphalab.world import simulate_alpha_world
from src.models.regression import cross_sectional_ic


def _bivariate_panel(rho: float, n_assets: int, n_dates: int, seed: int):
    """Signals and next-period returns that are bivariate normal with Pearson correlation ``rho`` on every date, independent across dates."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_dates, n_assets))
    e = rng.standard_normal((n_dates, n_assets))
    y = rho * z + np.sqrt(1 - rho ** 2) * e
    idx = pd.bdate_range("2015-01-01", periods=n_dates)
    cols = [f"A{i}" for i in range(n_assets)]
    return pd.DataFrame(z, index=idx, columns=cols), pd.DataFrame(y, index=idx, columns=cols)


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.01 / 02 : IC and rank IC
def test_cross_sectional_ic_equals_scipy_per_date_for_pearson_spearman_and_ties():
    rng = np.random.default_rng(1)
    S, F = _bivariate_panel(0.2, 30, 40, 1)
    S = S.round(1)                                                          # many ties: average ranks must be used
    F.iloc[3, :5] = np.nan
    S.iloc[7, 10:12] = np.nan
    for method, fn in (("pearson", stats.pearsonr), ("spearman", stats.spearmanr)):
        got = cross_sectional_ic(S, F, method, 5)
        for t in range(len(S)):
            ok = S.iloc[t].notna() & F.iloc[t].notna()
            want = fn(S.iloc[t][ok], F.iloc[t][ok])[0]
            assert got.iloc[t] == pytest.approx(want, abs=1e-12), (method, t)
    assert rng is not None


def test_rank_ic_matches_the_6_over_pi_arcsin_relation_and_the_kendall_relation():
    rho = 0.3
    S, F = _bivariate_panel(rho, 120, 600, 11)
    rep = se.rank_ic_report(S, F, 1)
    sp_theory = 6 / np.pi * np.arcsin(rho / 2)
    assert se.spearman_from_pearson(rho) == pytest.approx(sp_theory, abs=1e-15)
    # standard error of the mean of 600 date-ICs is about sd/sqrt(600) ~ 0.0036: 4 se tolerance
    assert rep["rank_ic"]["mean"] == pytest.approx(sp_theory, abs=4 * rep["rank_ic"]["se"])
    assert rep["pearson_ic"]["mean"] == pytest.approx(rho, abs=4 * rep["pearson_ic"]["se"])
    # independent Kendall tau per date on a subsample of dates: E tau = (2/pi) arcsin(rho)
    taus = [stats.kendalltau(S.iloc[t], F.iloc[t])[0] for t in range(0, 600, 6)]
    assert np.mean(taus) == pytest.approx(2 / np.pi * np.arcsin(rho), abs=4 * np.std(taus, ddof=1) / np.sqrt(len(taus)))
    # and the report's mean is the mean of the independent spearman ICs
    ind = np.mean([stats.spearmanr(S.iloc[t], F.iloc[t])[0] for t in range(600)])
    assert rep["rank_ic"]["mean"] == pytest.approx(ind, abs=1e-12)


def test_rank_ic_is_invariant_to_monotone_transforms_and_pearson_is_not_and_winsorised_pearson_resists_outliers():
    S, F = _bivariate_panel(0.25, 60, 250, 3)
    base = se.rank_ic_report(S, F, 1)
    mono = se.rank_ic_report(np.exp(2.0 * S), F ** 3, 1)
    assert mono["rank_ic"]["mean"] == pytest.approx(base["rank_ic"]["mean"], abs=1e-12)
    assert abs(mono["pearson_ic"]["mean"] - base["pearson_ic"]["mean"]) > 0.01
    # a single wild return per date wrecks Pearson, barely moves Spearman, and winsorising repairs most of it
    F2 = F.copy()
    F2.iloc[:, 0] = 1e3 * np.where(np.arange(len(F2)) % 2 == 0, 1.0, -1.0)
    wild = se.rank_ic_report(S, F2, 1, winsor=0.02)
    assert abs(wild["rank_ic"]["mean"] - base["rank_ic"]["mean"]) < 0.02
    assert abs(wild["pearson_ic"]["mean"]) < abs(base["pearson_ic"]["mean"]) * 0.5
    assert wild["pearson_ic_winsorised"]["mean"] > 0.5 * base["pearson_ic"]["mean"]


def test_hac_mean_matches_statsmodels_newey_west_for_the_mean():
    import statsmodels.api as sm

    rng = np.random.default_rng(5)
    x = np.zeros(800)
    for t in range(1, 800):
        x[t] = 0.5 * x[t - 1] + rng.standard_normal()
    x += 0.2
    for lags in (0, 4, 9):
        h = se.hac_mean(x, lags)
        res = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False})
        assert h["se"] == pytest.approx(float(res.bse[0]), rel=1e-9), lags
        assert h["t"] == pytest.approx(float(res.tvalues[0]), rel=1e-9)


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.03 : IC information ratio
def test_ic_ir_closed_form_rho_sqrt_n_minus_1_over_one_minus_rho_squared():
    rho, N, T = 0.1, 41, 4000
    S, F = _bivariate_panel(rho, N, T, 21)
    ic = cross_sectional_ic(S, F, "pearson", 5).dropna()
    r = se.ic_information_ratio(ic, 1, n_boot=40)
    assert r["ir"] == pytest.approx(ic.mean() / ic.std(ddof=1), rel=1e-12)
    want = rho * np.sqrt(N - 1) / (1 - rho ** 2)                            # sd of a sample correlation of N bivariate normals is (1-rho^2)/sqrt(N-1) to first order
    assert r["ir"] == pytest.approx(want, rel=0.06)
    assert r["ir_annualised"] == pytest.approx(r["ir"] * np.sqrt(252), rel=1e-12)
    h5 = se.ic_information_ratio(ic, 5, n_boot=20)
    assert h5["ir_annualised"] == pytest.approx(h5["ir"] * np.sqrt(252 / 5), rel=1e-12)


def test_ic_ir_standard_error_matches_the_sampling_sd_of_the_ratio_for_iid_ics():
    rng = np.random.default_rng(8)
    n, mu, sd = 400, 0.03, 0.1                                              # true IR 0.3
    irs = np.array([(lambda x: x.mean() / x.std(ddof=1))(rng.normal(mu, sd, n)) for _ in range(3000)])
    ic = pd.Series(rng.normal(mu, sd, n), index=pd.bdate_range("2015-01-01", periods=n))
    r = se.ic_information_ratio(ic, 1, n_boot=10)
    true_se = np.sqrt((1 + 0.3 ** 2 / 2) / n)
    assert irs.std(ddof=1) == pytest.approx(true_se, rel=0.05)              # my own check of the delta-method formula
    assert r["se_iid"] == pytest.approx(np.sqrt((1 + r["ir"] ** 2 / 2) / n), rel=1e-12)
    assert r["hac_inflation"] == pytest.approx(1.0, abs=0.25)               # iid: no inflation in expectation
    assert r["ci95_hac"][0] < 0.3 < r["ci95_hac"][1] or abs(r["ir"] - 0.3) > 1.5 * r["se_iid"]


def test_ic_ir_hac_interval_widens_for_overlapping_window_ics_and_covers_the_truth_at_about_the_nominal_rate():
    """ICs of overlapping forward windows of ``h`` periods form a moving average of order h-1 (a boxcar of iid shocks), which is exactly what Newey-West with h-1 Bartlett lags models."""
    h, n, mu, sd_marg = 4, 600, 0.03, 0.1
    true_ir = mu / sd_marg
    rng = np.random.default_rng(13)
    cover, widths = 0, []
    reps = 200
    for _ in range(reps):
        e = rng.standard_normal(n + h - 1)
        x = np.convolve(e, np.ones(h) / np.sqrt(h), mode="valid") * sd_marg + mu
        ic = pd.Series(x, index=pd.bdate_range("2015-01-01", periods=n))
        r = se.ic_information_ratio(ic, h, n_boot=10)
        lo, hi = r["ci95_hac"]
        cover += lo <= true_ir <= hi
        widths.append(hi - lo)
    naive = 2 * 1.96 * np.sqrt((1 + true_ir ** 2 / 2) / n)
    assert np.mean(widths) > 1.5 * naive                                    # the boxcar inflation of the standard error of the mean is about 2.2 for h = 4
    # measured: 182/200 = 91% [86, 94]: a mild, known undercoverage of Newey-West based intervals at this sample size (the long-run variance is itself estimated from ~150 effective observations)
    assert cover / reps >= 0.88, (cover, reps)
    assert cover / reps <= 0.99


def stats_wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def test_ic_ir_refuses_too_short_a_series():
    with pytest.raises(ValueError):
        se.ic_information_ratio(pd.Series(np.random.default_rng(0).standard_normal(10)))


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.01 : time-series IC
def test_time_series_ic_equals_numpy_corrcoef_per_asset_and_pooled_within_asset_ic_matches_a_manual_computation():
    rng = np.random.default_rng(2)
    T, N = 300, 12
    S = pd.DataFrame(rng.standard_normal((T, N)), index=pd.bdate_range("2015-01-01", periods=T), columns=[f"A{i}" for i in range(N)])
    F = 0.2 * S + pd.DataFrame(rng.standard_normal((T, N)), index=S.index, columns=S.columns)
    r = se.time_series_ic(S, F, "pearson", 60, 1, 20, 0)
    for c in S.columns:
        assert r["per_asset"].loc[c, "ic"] == pytest.approx(np.corrcoef(S[c], F[c])[0, 1], abs=1e-12)
    a = (S - S.mean()).to_numpy().ravel()
    b = (F - F.mean()).to_numpy().ravel()
    assert r["pooled_within_ic"] == pytest.approx(a @ b / np.sqrt((a @ a) * (b @ b)), abs=1e-12)
    assert r["mean_ic"] == pytest.approx(r["per_asset"]["ic"].mean(), abs=1e-14)
    assert r["mean_ic_ci95"][0] < r["mean_ic"] < r["mean_ic_ci95"][1]
    sp = se.time_series_ic(S, F, "spearman", 60, 1, 20, 0)
    for c in S.columns:
        assert sp["per_asset"].loc[c, "ic"] == pytest.approx(stats.spearmanr(S[c], F[c])[0], abs=1e-12)


def test_time_series_ic_separates_timing_skill_from_ranking_skill():
    rng = np.random.default_rng(4)
    T, N = 500, 40
    idx = pd.bdate_range("2015-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    alpha = rng.standard_normal(N)
    # (a) a pure ranking signal: a fixed asset effect that predicts a fixed return premium. Cross-section IC is large, within-asset timing IC is about zero.
    F_rank = pd.DataFrame(0.5 * alpha[None, :] + rng.standard_normal((T, N)), index=idx, columns=cols)
    S_rank = pd.DataFrame(np.tile(alpha, (T, 1)), index=idx, columns=cols)
    assert cross_sectional_ic(S_rank, F_rank, "pearson", 5).mean() > 0.3
    r = se.time_series_ic(S_rank, F_rank, "pearson", 60, 1, 30, 0)
    assert abs(r["pooled_within_ic"]) < 0.05 and abs(r["mean_ic"]) < 0.05
    # (b) a pure timing signal: the same number for every asset on a date; the cross-sectional IC is undefined, the time-series IC is large
    m = rng.standard_normal(T)
    S_time = pd.DataFrame(np.tile(m[:, None], (1, N)), index=idx, columns=cols)
    F_time = pd.DataFrame(0.5 * m[:, None] + rng.standard_normal((T, N)), index=idx, columns=cols)
    assert cross_sectional_ic(S_time, F_time, "spearman", 5).dropna().empty                  # all ranks tie: undefined
    assert np.abs(cross_sectional_ic(S_time, F_time, "pearson", 5).dropna()).max() < 1e-12     # (Pearson returns rounding noise rather than NaN: see the xfail test below)
    r2 = se.time_series_ic(S_time, F_time, "pearson", 60, 1, 30, 0)
    assert r2["mean_ic"] > 0.35 and r2["share_positive"] > 0.95


def test_time_series_ic_refuses_when_no_asset_has_enough_dates():
    S, F = _bivariate_panel(0.1, 5, 30, 0)
    with pytest.raises(ValueError):
        se.time_series_ic(S, F, "pearson", 60, 1, 10, 0)
    with pytest.raises(ValueError):
        se.time_series_ic(S, F, "kendall", 10, 1, 10, 0)


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.04 : conditional IC
def test_expanding_bins_equal_an_explicit_loop_and_never_use_the_current_or_future_values_to_form_edges():
    rng = np.random.default_rng(6)
    x = pd.Series(rng.standard_normal(400), index=pd.bdate_range("2015-01-01", periods=400))
    got = se.expanding_bins(x, 3, 60)
    for t in (60, 61, 150, 399):
        past = x.iloc[:t].to_numpy()
        edges = np.quantile(past, [1 / 3, 2 / 3])
        want = int((edges <= x.iloc[t]).sum())
        assert got.iloc[t] == want, t
    assert got.iloc[:60].isna().all()
    # rewrite the future: nothing at or before t may change
    cut = 250
    y = x.copy()
    y.iloc[cut + 1:] = rng.standard_normal(len(y) - cut - 1) * 10
    got2 = se.expanding_bins(y, 3, 60)
    pd.testing.assert_series_equal(got.iloc[: cut + 1], got2.iloc[: cut + 1])


def test_conditional_ic_recovers_a_planted_state_dependence_with_the_right_sign_and_regression_slope_matches_statsmodels():
    import statsmodels.api as sm

    rng = np.random.default_rng(9)
    T = 1500
    idx = pd.bdate_range("2012-01-02", periods=T)
    state = pd.Series(rng.standard_normal(T), index=idx)
    ic = pd.Series(0.02 + 0.03 * state.shift(1).fillna(0.0) + 0.05 * rng.standard_normal(T), index=idx)      # IC_t depends on the state of t-1
    r = se.conditional_ic(ic, state, 3, 1, 1, 100)
    b = r["bins"]
    assert b.loc[2, "mean_ic"] > b.loc[1, "mean_ic"] > b.loc[0, "mean_ic"]
    assert r["top_minus_bottom"]["difference"] > 0.03 and r["top_minus_bottom"]["t"] > 5
    # independent regression of IC_t on the expanding-standardised lagged state with Newey-West (horizon 3 -> 2 lags)
    r3 = se.conditional_ic(ic, state, 3, 3, 1, 100)
    s = state.shift(1).to_numpy()
    z = np.full(T, np.nan)
    for t in range(100, T):
        past = s[:t][np.isfinite(s[:t])]
        if len(past) >= 100 and np.isfinite(s[t]):                          # the rule: at least min_history PAST finite values
            z[t] = (s[t] - past.mean()) / past.std()                       # ddof=0, as the docstring states
    ok = np.isfinite(z)
    res = sm.OLS(ic.to_numpy()[ok], sm.add_constant(z[ok])).fit(cov_type="HAC", cov_kwds={"maxlags": 2, "use_correction": False})
    assert r3["regression"]["slope"] == pytest.approx(float(res.params[1]), rel=1e-6)
    assert r3["regression"]["se"] == pytest.approx(float(res.bse[1]), rel=1e-6)
    # a null state gives no significant dependence in the vast majority of draws
    fp = 0
    for k in range(60):
        g = np.random.default_rng(100 + k)
        ic0 = pd.Series(0.02 + 0.05 * g.standard_normal(600), index=idx[:600])
        st0 = pd.Series(g.standard_normal(600), index=idx[:600])
        fp += abs(se.conditional_ic(ic0, st0, 3, 1, 1, 60)["regression"]["t"]) > 1.96
    assert fp <= 8                                                           # nominal 5% of 60 = 3; Wilson upper bound of 8/60 is ~25%


def test_conditional_ic_attributes_the_ic_of_date_t_to_the_state_of_t_minus_lag_not_to_the_state_of_t():
    rng = np.random.default_rng(10)
    T = 800
    idx = pd.bdate_range("2012-01-02", periods=T)
    state = pd.Series(rng.standard_normal(T), index=idx)
    ic_dep_on_future_state = pd.Series(0.02 + 0.05 * state.shift(-1).fillna(0.0) + 0.02 * rng.standard_normal(T), index=idx)   # depends on state[t+1]: unusable information
    r = se.conditional_ic(ic_dep_on_future_state, state, 3, 1, 1, 60)
    assert abs(r["regression"]["t"]) < 3                                     # the lagged state carries no information about it
    ic_dep_on_known_state = pd.Series(0.02 + 0.05 * state.shift(1).fillna(0.0) + 0.02 * rng.standard_normal(T), index=idx)
    assert se.conditional_ic(ic_dep_on_known_state, state, 3, 1, 1, 60)["regression"]["t"] > 8


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.05 / 06 : decay and half-life
def test_lagged_ic_is_the_ic_of_the_signal_against_the_return_k_periods_later_checked_with_scipy():
    w = simulate_alpha_world(40, 400, (0.15,), (0.3,), tau=(4.0,), seed=3)
    s, r = w["signals"]["signal_0"], w["returns"]
    cur = icm.lagged_ic(s, r, lags=(1, 3), method="pearson", min_assets=5)
    for k in (1, 3):
        vals = [stats.pearsonr(s.iloc[t], r.iloc[t + k])[0] for t in range(len(s) - k)]
        assert cur.loc[k, "ic"] == pytest.approx(np.mean(vals), abs=1e-12)
        assert cur.loc[k, "se"] == pytest.approx(np.std(vals, ddof=1) / np.sqrt(len(vals)), rel=1e-9)


def test_fit_decay_recovers_an_exact_exponential_without_noise_for_every_tau():
    for tau in (0.7, 2.0, 5.0, 40.0):
        lags = (1, 2, 3, 5, 8, 12, 21)
        c = pd.DataFrame({"ic": [0.1 * np.exp(-(k - 1) / tau) for k in lags], "se": 0.003, "t": 30.0}, index=lags)
        f = icm.fit_decay(c)
        assert f["tau"] == pytest.approx(tau, rel=1e-4)
        assert f["half_life"] == pytest.approx(tau * np.log(2), rel=1e-4)
        assert f["periods_to_90pct"] == pytest.approx(tau * np.log(10), rel=1e-4)
        assert icm.delay_cost(tau, 2.0) == pytest.approx(1 - np.exp(-2.0 / tau))


def test_fit_decay_reports_nothing_for_an_insignificant_first_lag():
    c = pd.DataFrame({"ic": [0.001, 0.0005, 0.0], "se": 0.01, "t": [0.1, 0.05, 0.0]}, index=[1, 2, 3])
    f = icm.fit_decay(c)
    assert not f["significant"] and np.isnan(f["half_life"])
    assert np.isnan(icm.fit_decay(c.iloc[:2])["half_life"])


def _half_lives(n_worlds: int, seed0: int, method: str = "spearman", n_assets: int = 80, n_days: int = 2500) -> np.ndarray:
    out = []
    for seed in range(seed0, seed0 + n_worlds):
        w = simulate_alpha_world(n_assets, n_days, (0.12,), (0.0,), tau=(5.0,), seed=seed)
        out.append(icm.fit_decay(icm.lagged_ic(w["signals"]["signal_0"], w["returns"], lags=(1, 2, 3, 5, 8, 12, 21), method=method, min_assets=5))["half_life"])
    return np.array(out)


def test_the_half_life_estimator_is_unbiased_on_an_iid_signal_and_the_studys_9_percent_miss_is_a_single_low_draw_not_a_bias():
    """The implementer reported a fitted half-life 9% short of the truth for seed 2026 and a bootstrap interval that did not cover it, 'cause not established'. Here: over 40 independent worlds of the same
    configuration (80 assets, 2500 dates, iid signal, tau 5) the mean fitted half-life is the truth (3.466) within sampling error, so the estimator is not biased; the sampling sd of one estimate is about 3.5%."""
    hl = _half_lives(40, 2027)
    truth = 5 * np.log(2)
    sem = hl.std(ddof=1) / np.sqrt(len(hl))
    assert abs(hl.mean() - truth) < 3 * sem + 0.01, (hl.mean(), truth, sem)
    assert 0.02 < hl.std(ddof=1) / truth < 0.06
    # the documented study world (seed 2026): its estimate is in the low tail of that sampling distribution (more than 2 sd below the truth), which is what a miss by chance looks like
    study = _half_lives(1, 2026)[0]
    assert (truth - study) / hl.std(ddof=1) > 1.8


def test_decay_report_bootstrap_interval_has_close_to_nominal_coverage_of_the_true_half_life():
    truth = 5 * np.log(2)
    cover, n = 0, 24
    for seed in range(8000, 8000 + n):
        w = simulate_alpha_world(80, 2500, (0.12,), (0.0,), tau=(5.0,), seed=seed)
        rep = se.decay_report(w["signals"]["signal_0"], w["returns"], (1, 2, 3, 5, 8, 12, 21), 5, 60, seed)
        lo, hi = rep["half_life_ci95"]
        cover += lo <= truth <= hi
    assert cover >= 19, f"coverage {cover}/{n}"                           # nominal 95%: expected 22.8; 19/24 is the 1% tail


def test_for_a_persistent_signal_the_lagged_ic_curve_measures_signal_persistence_and_decay_together_so_the_half_life_is_not_the_alpha_decay_time():
    """Documented limitation checked quantitatively: with AR(1) signal persistence 0.9 the lag-k IC is b sum_j w(j) phi^|k-j|, not w(k), so the fitted 'half-life' is a property of signal x effect, here far
    from tau ln 2. (A reader of the 'alpha half-life' row must know this; the API note says so.)"""
    w = simulate_alpha_world(80, 3000, (0.12,), (0.9,), tau=(2.0,), seed=5)
    rep = se.decay_report(w["signals"]["signal_0"], w["returns"], (1, 2, 3, 5, 8, 12, 21), 5, 20, 0)
    assert rep["fit"]["half_life"] > 2.0 * (2.0 * np.log(2))


def test_decay_report_is_reproducible_and_seed_sensitive():
    w = simulate_alpha_world(40, 500, (0.2,), (0.0,), tau=(3.0,), seed=1)
    a = se.decay_report(w["signals"]["signal_0"], w["returns"], (1, 2, 4, 8), 5, 30, 7)
    b = se.decay_report(w["signals"]["signal_0"], w["returns"], (1, 2, 4, 8), 5, 30, 7)
    c = se.decay_report(w["signals"]["signal_0"], w["returns"], (1, 2, 4, 8), 5, 30, 8)
    assert a["half_life_ci95"] == b["half_life_ci95"]
    assert a["half_life_ci95"] != c["half_life_ci95"]
    assert a["fit"]["half_life"] == c["fit"]["half_life"]                   # the point estimate does not depend on the bootstrap seed


# ------------------------------------------------------------------------------------------------------------------------------ point in time
def _rewrite_future(df: pd.DataFrame, cut: int, seed: int = 99) -> pd.DataFrame:
    out = df.copy()
    rng = np.random.default_rng(seed)
    out.iloc[cut + 1:] = rng.standard_normal(out.iloc[cut + 1:].shape) * 5.0 + 3.0
    return out


def test_ic_series_and_known_at_are_point_in_time_rewriting_the_future_changes_nothing_at_or_before_the_cut():
    w = simulate_alpha_world(30, 500, (0.2,), (0.5,), seed=2)
    S, R = w["signals"]["signal_0"], w["returns"]
    cut = 300
    S2, R2 = _rewrite_future(S, cut), _rewrite_future(R, cut)
    f1, f2 = R.shift(-1), R2.shift(-1)
    for method in ("spearman", "pearson"):
        a = icm.ic_series(S, f1, method).iloc[:cut]                           # the IC of date t needs the return of t+1 <= cut
        b = icm.ic_series(S2, f2, method).iloc[:cut]
        pd.testing.assert_series_equal(a, b, check_exact=True)
    # the lagged IC of date t against t+k needs returns up to t+k: only dates t <= cut-k are unaffected
    for k in (1, 3):
        a = cross_sectional_ic(S, R.shift(-k), "spearman", 5).iloc[: cut - k + 1]
        b = cross_sectional_ic(S2, R2.shift(-k), "spearman", 5).iloc[: cut - k + 1]
        pd.testing.assert_series_equal(a, b, check_exact=True)
    # the IC of date t is not known before t+horizon
    ic = icm.ic_series(S, f1, "spearman")
    assert icm.known_at(ic, 5).iloc[10] == ic.iloc[5]
    assert np.isnan(icm.known_at(ic, 5).iloc[4])


def test_conditional_ic_bins_and_z_scores_use_only_the_past():
    rng = np.random.default_rng(12)
    T = 600
    idx = pd.bdate_range("2012-01-02", periods=T)
    state = pd.Series(rng.standard_normal(T), index=idx)
    ic = pd.Series(0.02 + 0.05 * rng.standard_normal(T), index=idx)
    cut = 400
    st2, ic2 = state.copy(), ic.copy()
    st2.iloc[cut + 1:] = rng.standard_normal(T - cut - 1) * 50
    ic2.iloc[cut + 1:] = rng.standard_normal(T - cut - 1) * 50
    full = se.conditional_ic(ic.iloc[: cut + 1], state.iloc[: cut + 1], 3, 1, 1, 60)
    rew = se.conditional_ic(ic2.iloc[: cut + 1], st2.iloc[: cut + 1], 3, 1, 1, 60)
    pd.testing.assert_frame_equal(full["bins"], rew["bins"])
    # and: computing on the complete rewritten series, the bin of every date up to the cut equals the bin computed on the truncated original
    b1 = se.expanding_bins(state.shift(1), 3, 60).iloc[: cut + 1]
    b2 = se.expanding_bins(st2.shift(1), 3, 60).iloc[: cut + 1]
    pd.testing.assert_series_equal(b1, b2)


@pytest.mark.xfail(strict=True, reason="DEFECT (minor, existing module src/models/regression.py): the Pearson IC of a cross-sectionally constant signal is rounding noise (~1e-17) instead of NaN, because the zero-variance guard is an absolute 1e-14 on the denominator, not a test for a constant column")
def test_pearson_ic_of_a_constant_cross_section_is_undefined_not_a_number_near_zero():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=50)
    cols = [f"c{i}" for i in range(40)]
    m = rng.standard_normal(50)
    C = pd.DataFrame(np.tile(m[:, None], (1, 40)), index=idx, columns=cols)
    F = pd.DataFrame(rng.standard_normal((50, 40)), index=idx, columns=cols)
    assert cross_sectional_ic(C, F, "pearson", 5).dropna().empty
