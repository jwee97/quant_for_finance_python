"""S13.0.01-06: time-series IC, rank IC, IC information ratio, conditional IC, IC decay with an interval. Analytical benchmarks, point-in-time rewrite-the-future tests, positive and negative controls."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.alphalab import ic as icm
from src.alphalab import signal_eval as se
from src.alphalab.world import simulate_alpha_world
from src.models.regression import cross_sectional_ic


@pytest.fixture(scope="module")
def world():
    return simulate_alpha_world(n_assets=60, n_days=1500, betas=(0.06, 0.0), phi=(0.9, 0.5), seed=3)


def test_rank_ic_matches_bivariate_normal_closed_form(world):
    b = 0.06
    rho = b / np.sqrt(b * b + 1.0)                                         # population Pearson IC with unit-variance signal and unit noise
    rep = se.rank_ic_report(world["signals"]["signal_0"], world["forward"], horizon=1)
    for name, target in (("pearson_ic", rho), ("rank_ic", se.spearman_from_pearson(rho))):
        r = rep[name]
        assert abs(r["mean"] - target) < 3.2 * r["se"], (name, r, target)
    assert rep["rank_ic"]["mean"] < rep["pearson_ic"]["mean"]               # (6/pi) asin(rho/2) < rho for rho > 0
    # null signal: nothing
    rep0 = se.rank_ic_report(world["signals"]["signal_1"], world["forward"])
    assert abs(rep0["rank_ic"]["t"]) < 3.2


def test_spearman_from_pearson_limits():
    assert se.spearman_from_pearson(0.0) == 0.0
    assert abs(se.spearman_from_pearson(1.0) - 1.0) < 1e-12                 # (6/pi) asin(1/2) = 1
    assert abs(se.spearman_from_pearson(-1.0) + 1.0) < 1e-12


def test_ic_information_ratio_equals_closed_form_for_cross_section_of_n_assets(world):
    """For N assets with true correlation rho the sample correlation has mean ~ rho and sd ~ (1-rho^2)/sqrt(N-1): IR ~ rho sqrt(N-1)/(1-rho^2)."""
    rho = 0.06 / np.sqrt(0.06 ** 2 + 1)
    ic = cross_sectional_ic(world["signals"]["signal_0"], world["forward"], "pearson", 5).dropna()
    r = se.ic_information_ratio(ic, horizon=1, n_boot=150)
    target = rho * np.sqrt(59) / (1 - rho ** 2)
    assert abs(r["ir"] - target) < 3 * r["se_iid"] + 0.02, (r, target)
    assert r["ci95_bootstrap"][0] < r["ir"] < r["ci95_bootstrap"][1]
    assert abs(r["ir_annualised"] - r["ir"] * np.sqrt(252)) < 1e-12
    r5 = se.ic_information_ratio(ic, horizon=5, n_boot=20)
    assert abs(r5["ir_annualised"] - r5["ir"] * np.sqrt(252 / 5)) < 1e-12


def test_ic_ir_standard_error_coverage_by_simulation():
    rng = np.random.default_rng(1)
    true_ir, n, hits, reps = 0.2, 120, 0, 400
    for _ in range(reps):
        x = pd.Series(true_ir + rng.standard_normal(n))
        r = se.ic_information_ratio(x, n_boot=5)
        hits += r["ci95_hac"][0] <= true_ir <= r["ci95_hac"][1]
    lo = stats.beta.ppf(0.0005, hits, reps - hits + 1) if hits else 0.0     # Wilson-type two-sided check at a loose level: coverage close to 0.95
    cover = hits / reps
    assert 0.92 <= cover <= 0.98, cover


def test_ic_ir_refuses_short_series():
    with pytest.raises(ValueError):
        se.ic_information_ratio(pd.Series(np.arange(10.0)))


def test_time_series_ic_separates_timing_from_ranking():
    rng = np.random.default_rng(0)
    T, N = 1200, 20
    idx = pd.bdate_range("2015-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    # (a) timing: one common state x_t drives every asset's next return; signal = x_t + asset noise
    x = rng.standard_normal(T)
    ret = pd.DataFrame(0.5 * x[:, None] + rng.standard_normal((T, N)), index=idx, columns=cols)        # return at t+1 loaded on x_t (stored at row t = forward)
    sig = pd.DataFrame(x[:, None] + 0.3 * rng.standard_normal((T, N)), index=idx, columns=cols)
    r = se.time_series_ic(sig, ret, n_boot=30)
    pop = 0.5 / np.sqrt(0.25 + 1.0) * (1 / np.sqrt(1 + 0.09))
    assert abs(r["mean_ic"] - pop) < 0.04, (r["mean_ic"], pop)
    assert r["mean_ic_ci95"][0] > 0.2
    cs = cross_sectional_ic(sig, ret, "pearson", 5).dropna()
    assert abs(cs.mean()) < 0.03                                              # a common state carries no ranking information
    # (b) ranking: a fixed asset effect; the time-series IC of the demeaned signal is nil, the cross-sectional IC is not
    mu = rng.standard_normal(N)
    ret2 = pd.DataFrame(0.2 * mu[None, :] + rng.standard_normal((T, N)), index=idx, columns=cols)
    sig2 = pd.DataFrame(mu[None, :] + 0.01 * rng.standard_normal((T, N)), index=idx, columns=cols)
    r2 = se.time_series_ic(sig2, ret2, n_boot=30)
    assert abs(r2["pooled_within_ic"]) < 0.05 and r2["pooled_ci95"][0] < 0 < r2["pooled_ci95"][1]
    assert cross_sectional_ic(sig2, ret2, "spearman", 5).mean() > 0.05


def test_time_series_ic_needs_enough_dates_and_validates_method(world):
    with pytest.raises(ValueError):
        se.time_series_ic(world["signals"]["signal_0"].iloc[:30], world["forward"].iloc[:30], min_obs=60)
    with pytest.raises(ValueError):
        se.time_series_ic(world["signals"]["signal_0"], world["forward"], method="kendall")


def test_expanding_bins_are_point_in_time():
    rng = np.random.default_rng(2)
    s = pd.Series(rng.standard_normal(300), index=pd.bdate_range("2020-01-01", periods=300))
    a = se.expanding_bins(s, 3, 60)
    s2 = s.copy()
    s2.iloc[200:] = rng.standard_normal(100) * 50 + 9                         # rewrite the future after position 199
    b = se.expanding_bins(s2, 3, 60)
    pd.testing.assert_series_equal(a.iloc[:200], b.iloc[:200])
    assert a.iloc[:60].isna().all()
    assert set(a.dropna().unique()) <= {0.0, 1.0, 2.0}
    assert abs((a.dropna() == 2).mean() - 1 / 3) < 0.07                       # terciles of the past: about a third in each


def _ic_with_state(rng, n=1500, slope=0.04, h=1):
    idx = pd.bdate_range("2012-01-02", periods=n)
    state = pd.Series(np.zeros(n), index=idx)
    for t in range(1, n):
        state.iloc[t] = 0.8 * state.iloc[t - 1] + rng.standard_normal()
    ic = pd.Series(0.03 + slope * state.shift(1).fillna(0).to_numpy() / state.std() + 0.1 * rng.standard_normal(n), index=idx)
    return ic, state


def test_conditional_ic_detects_state_dependence_and_not_otherwise():
    rng = np.random.default_rng(5)
    ic, state = _ic_with_state(rng, slope=0.04)
    r = se.conditional_ic(ic, state, n_bins=3)
    means = r["bins"]["mean_ic"].to_numpy()
    assert means[2] > means[0] + 0.03 and r["top_minus_bottom"]["t"] > 4
    assert r["regression"]["slope"] > 0.02 and r["regression"]["t"] > 5
    # negative control: IC unrelated to the state; the nominal false-alarm rate holds over many draws
    fp, reps = 0, 150
    for k in range(reps):
        rr = np.random.default_rng(100 + k)
        ic0, st0 = _ic_with_state(rr, n=600, slope=0.0)
        fp += abs(se.conditional_ic(ic0, st0)["regression"]["t"]) > 1.96
    assert fp / reps < 0.12, fp / reps


def test_conditional_ic_is_point_in_time():
    rng = np.random.default_rng(6)
    ic, state = _ic_with_state(rng, n=800)
    a = se.conditional_ic(ic.iloc[:500], state.iloc[:500])
    b = se.conditional_ic(ic.iloc[:500], pd.concat([state.iloc[:500], state.iloc[500:] * 100]))      # future values of the state rewritten
    pd.testing.assert_frame_equal(a["bins"], b["bins"])
    assert a["regression"] == b["regression"]


def test_decay_report_recovers_half_life_and_refuses_noise():
    w = simulate_alpha_world(n_assets=80, n_days=2500, betas=(0.12,), phi=(0.0,), tau=(5.0,), seed=11)
    rep = se.decay_report(w["signals"]["signal_0"], w["returns"], lags=(1, 2, 3, 5, 8, 12, 21), n_boot=60, seed=1)
    true_half = 5.0 * np.log(2)
    assert rep["fit"]["significant"] and 0.6 * true_half < rep["fit"]["half_life"] < 1.6 * true_half, rep["fit"]
    lo, hi = rep["half_life_ci95"]
    assert lo < rep["fit"]["half_life"] < hi
    # the first-lag IC equals the closed form  b / sqrt(b^2 sum_j exp(-2(j-1)/tau) + sigma^2)
    S = sum(np.exp(-2 * j / 5.0) for j in range(0, 40))
    assert abs(rep["curve"].loc[1, "ic"] - 0.12 / np.sqrt(0.12 ** 2 * S + 1)) < 4 * rep["curve"].loc[1, "se"]
    noise = simulate_alpha_world(n_assets=40, n_days=800, betas=(0.0,), phi=(0.0,), seed=2)
    r0 = se.decay_report(noise["signals"]["signal_0"], noise["returns"], lags=(1, 2, 3, 5, 10), n_boot=10)
    assert not np.isfinite(r0["fit"]["half_life"])                            # a decay rate of noise is not reported


def test_existing_ic_functions_unchanged():
    assert icm.delay_cost(5.0, 5.0) == pytest.approx(1 - np.exp(-1))
