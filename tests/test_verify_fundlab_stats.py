"""Independent verification of the statistical machinery of 15.2: Diebold-Mariano/HLN and the nowcast design, the factor lab (planted-effect recovery, multiple testing, collinearity, residualisation), the
event-time half-life estimator, and filing event studies (Patell, BMP) with Wilson intervals."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.alphalab import ic as aic
from src.fundamentals.lab import events as EV
from src.fundamentals.lab import factorlab as F
from src.fundamentals.lab import surprise as S
from src.fundamentals.lab.book import simulate_world
from tests.fundlab_verify_util import wilson


# ---------------------------------------------------------------------------------------------------------------------------------------- Diebold-Mariano / HLN
def _hln_reference(la, lb):
    """Diebold-Mariano (1995) for h = 1 with the Harvey-Leybourne-Newbold (1997) correction as in R's forecast::dm.test: gamma_0 with divisor n, factor sqrt((n + 1 - 2h + h(h-1)/n) / n), Student t with n-1 df."""
    d = np.asarray(la, float) - np.asarray(lb, float)
    n = len(d)
    g0 = np.mean((d - d.mean()) ** 2)
    dm = d.mean() / math.sqrt(g0 / n)
    hln = dm * math.sqrt((n + 1 - 2 + 0) / n)
    return dm, hln, 2 * stats.t.sf(abs(hln), n - 1)


@pytest.mark.xfail(strict=True, reason="DEFECT (minor): the 'dm' field already equals the HLN-corrected statistic (variance with ddof=1 gives exactly the (n-1)/n factor) and 'dm_hln' multiplies by sqrt((n-1)/n) AGAIN: the reported p-value is "
                                      "from a statistic shrunk by (n-1)/n relative to the published HLN test (conservative: 12.5% at n=8, 1.5% at n=68)")
def test_hln_statistic_and_p_value_equal_the_published_formula():
    rng = np.random.default_rng(0)
    la, lb = rng.normal(size=30) ** 2 + 0.3, rng.normal(size=30) ** 2
    r = S.diebold_mariano(la, lb)
    dm, hln, p = _hln_reference(la, lb)
    assert r["dm_hln"] == pytest.approx(hln, rel=1e-9) and r["p_value"] == pytest.approx(p, rel=1e-9)


def test_dm_field_equals_the_hln_value_so_the_double_correction_is_exactly_n_minus_1_over_n():
    rng = np.random.default_rng(1)
    for n in (8, 20, 68):
        la, lb = rng.normal(size=n) ** 2 + 0.3, rng.normal(size=n) ** 2
        r = S.diebold_mariano(la, lb)
        dm, hln, _ = _hln_reference(la, lb)
        assert r["dm"] == pytest.approx(hln, rel=1e-9)
        assert r["dm_hln"] == pytest.approx(hln * math.sqrt((n - 1) / n), rel=1e-9)
        assert r["mean_loss_difference"] == pytest.approx(np.mean(la - lb))


def test_the_dm_test_has_nominal_size_under_equal_loss_and_power_against_a_better_forecast():
    rng = np.random.default_rng(7)
    reps, n, rej, rej_alt = 1500, 40, 0, 0
    for _ in range(reps):
        e = rng.normal(size=n)
        rej += S.diebold_mariano(e ** 2, rng.normal(size=n) ** 2)["p_value"] < 0.05        # equal expected loss
        rej_alt += S.diebold_mariano(e ** 2 * 1.6, rng.normal(size=n) ** 2)["p_value"] < 0.05
    lo, hi = wilson(rej, reps)
    assert lo - 0.01 <= 0.05 <= hi, (rej / reps, lo, hi)                                    # slightly conservative is what the double correction predicts
    assert rej / reps < 0.065 and rej_alt / reps > 0.2


def test_dm_input_validation():
    with pytest.raises(S.SurpriseError):
        S.diebold_mariano(np.ones(5), np.zeros(5))
    with pytest.raises(S.SurpriseError):
        S.diebold_mariano(np.ones(20), np.ones(20))                                        # no variance in the differential


# ---------------------------------------------------------------------------------------------------------------------------------------- nowcast design
def _nowcast_world(coef, seed, n=80):
    rng = np.random.default_rng(seed)
    season = 0.15 * np.sin(np.arange(n) * np.pi / 2)
    ind_log = np.cumsum(0.01 + 0.03 * rng.standard_normal(n)) + season
    own = np.cumsum(0.008 + 0.004 * rng.standard_normal(n)) + season
    y_log = np.log(100) + own + coef * (ind_log - ind_log.mean())
    idx = pd.period_range("2000Q1", periods=n, freq="Q")
    return pd.Series(np.exp(y_log), index=idx), pd.Series(np.exp(ind_log), index=idx)


def test_nowcast_forecast_at_t_uses_nothing_after_t_except_the_indicator_at_t():
    y, ind = _nowcast_world(0.9, 3)
    base = S.nowcast_backtest(y, ind, min_train=20)
    k = 25                                                                                   # check the first k forecasts against a rewritten future
    T = 4 + 20 + k                                                                           # index of the (k+1)-th forecast target
    y2, i2 = y.copy(), ind.copy()
    y2.iloc[T + 1:] *= np.exp(np.random.default_rng(0).normal(0, 1, len(y2) - T - 1))        # rewrite the future of y and of the indicator beyond T
    i2.iloc[T + 1:] *= np.exp(np.random.default_rng(1).normal(0, 1, len(i2) - T - 1))
    alt = S.nowcast_backtest(y2, i2, min_train=20)
    for key in ("own_history", "nowcast", "drift", "actual"):
        assert np.array_equal(np.array(base[key][: k + 1]), np.array(alt[key][: k + 1])), key
    # changing the indicator AT t changes the nowcast at t but never the own-history forecast
    i3 = ind.copy()
    i3.iloc[T] *= 1.5
    c = S.nowcast_backtest(y, i3, min_train=20)
    assert c["own_history"][k] == base["own_history"][k] and c["nowcast"][k] != base["nowcast"][k]


def test_own_history_and_nowcast_forecasts_equal_an_independent_expanding_window_regression():
    y, ind = _nowcast_world(0.7, 5)
    out = S.nowcast_backtest(y, ind, min_train=16)
    ly, li = np.log(y.to_numpy()), np.log(ind.to_numpy())
    g = ly[4:] - ly[:-4]
    gi = li[4:] - li[:-4]                                                                     # g[j] is the growth ending at quarter j + 4
    for step in (0, 7, 30):
        t = 4 + 16 + step                                                                     # target quarter
        j = t - 4                                                                             # its growth index
        rows = np.arange(1, j)                                                                # growth observations strictly before the target with a lagged value
        X = np.column_stack([np.ones(len(rows)), g[rows - 1]])
        b, *_ = np.linalg.lstsq(X, g[rows], rcond=None)
        f_own = b[0] + b[1] * g[j - 1]
        Xm = np.column_stack([np.ones(len(rows)), gi[rows], g[rows - 1]])
        bm, *_ = np.linalg.lstsq(Xm, g[rows], rcond=None)
        f_now = bm[0] + bm[1] * gi[j] + bm[2] * g[j - 1]
        assert out["own_history"][step] == pytest.approx(f_own, abs=1e-10) and out["nowcast"][step] == pytest.approx(f_now, abs=1e-10)
        assert out["actual"][step] == pytest.approx(g[j]) and out["drift"][step] == pytest.approx(g[1:j].mean())
    assert out["n_forecasts"] == len(y) - 4 - 16 and out["ratio"] == pytest.approx(out["rmse_nowcast"] / out["rmse_own_history"])


def test_an_informative_indicator_beats_the_own_history_model_and_an_irrelevant_one_does_not():
    ratios_inf, ratios_irr, rej_inf, rej_irr = [], [], 0, 0
    runs = 30
    for seed in range(runs):
        y, ind = _nowcast_world(0.9, seed)
        r = S.nowcast_backtest(y, ind, min_train=20)
        ratios_inf.append(r["ratio"])
        rej_inf += r["dm"]["p_value"] < 0.05
        rng = np.random.default_rng(500 + seed)
        junk = pd.Series(np.exp(np.cumsum(0.02 * rng.standard_normal(len(y)))), index=y.index)
        r = S.nowcast_backtest(y, junk, min_train=20)
        ratios_irr.append(r["ratio"])
        rej_irr += r["dm"]["p_value"] < 0.05
    assert np.mean(ratios_inf) < 0.7 and rej_inf >= 0.9 * runs
    assert abs(np.mean(ratios_irr) - 1.0) < 0.04
    lo, hi = wilson(rej_irr, runs)
    assert lo <= 0.12 and hi >= 0.01                                                          # the null rejection rate is compatible with a small test size (Wilson interval)
    assert rej_irr <= 4


def test_nowcast_validation():
    y, ind = _nowcast_world(0.5, 1)
    with pytest.raises(S.SurpriseError):
        S.nowcast_backtest(y, ind.iloc[:-1])
    with pytest.raises(S.SurpriseError):
        S.nowcast_backtest(y * -1, ind)
    with pytest.raises(S.SurpriseError):
        S.nowcast_backtest(y, ind, min_train=True)


# ---------------------------------------------------------------------------------------------------------------------------------------- factor lab
@pytest.fixture(scope="module")
def world():
    b = simulate_world(60, 10, 21, lag_jitter=75)
    names = list(F.FACTORS) + ["quality_composite"]
    ev = F.factor_events(b, names)
    dates = pd.date_range("2012-06-30", "2019-06-30", freq="ME")
    P = {n: F.factor_panel(ev, n, dates) for n in names}
    return {"book": b, "events": ev, "panels": P, "dates": dates}


def _rank_ic(panel, fwd, min_assets=8):
    out = []
    for d in panel.index:
        m = panel.loc[d].notna() & fwd.loc[d].notna()
        if m.sum() >= min_assets and panel.loc[d][m].std() > 0:
            out.append(stats.spearmanr(panel.loc[d][m], fwd.loc[d][m]).statistic)
    return float(np.mean(out)), len(out)


def test_planted_effect_is_recovered_and_the_ic_equals_an_independent_spearman_average(world):
    P = world["panels"]
    pl = F.planted_returns(P["gross_profitability"], 0.01, 0.05, 0.0, 1)
    rep = F.evaluate_family(P, pl["forward"], pl["returns"])
    tab = {r["factor"]: r for r in rep["table"]}
    for n in ("gross_profitability", "roa", "asset_growth", "revenue_growth"):
        ic, k = _rank_ic(P[n], pl["forward"])
        assert tab[n]["rank_ic"] == pytest.approx(ic, abs=1e-12)
    # analytic expectation of the planted IC: corr(z, gamma z + sigma e) = gamma / sqrt(gamma^2 + sigma^2) = 0.196 for gamma .01, sigma .05
    assert tab["gross_profitability"]["rank_ic"] == pytest.approx(0.01 / math.sqrt(0.01 ** 2 + 0.05 ** 2), abs=0.04)
    assert tab["gross_profitability"]["survives_holm"] and rep["n_tested"] == len(P)
    # raw p <= Holm p <= 1 and Holm is the step-down adjustment of the raw p
    praw = np.array([r["p_raw"] for r in rep["table"]])
    order = np.argsort(praw)
    holm = np.minimum(1.0, np.maximum.accumulate((len(praw) - np.arange(len(praw))) * praw[order]))
    got = np.array([rep["table"][i]["p_holm"] for i in order])
    assert np.allclose(got, holm, atol=1e-9)


def test_the_other_factors_look_significant_only_through_collinearity_and_residualisation_matches_independent_ols(world):
    from src.alphalab import orthogonal as ao
    P = world["panels"]
    pl = F.planted_returns(P["gross_profitability"], 0.01, 0.05, 0.0, 1)
    ics = {n: _rank_ic(P[n], pl["forward"])[0] for n in P}
    assert sum(abs(v) > 0.05 for n, v in ics.items() if n != "gross_profitability") >= 6        # many "significant" factors although only one was planted
    # residualise roa on gross_profitability date by date with an independent OLS
    res = ao.orthogonalise({"gp": P["gross_profitability"], "roa": P["roa"]}, "sequential", ["gp", "roa"], 8)
    d = P["roa"].index[40]
    x, y = P["gross_profitability"].loc[d], P["roa"].loc[d]
    m = x.notna() & y.notna()
    X = np.column_stack([np.ones(m.sum()), x[m]])
    beta, *_ = np.linalg.lstsq(X, y[m].to_numpy(), rcond=None)
    ref = y[m].to_numpy() - X @ beta
    got = res["roa"].loc[d][m].to_numpy()
    assert np.corrcoef(got, ref)[0, 1] == pytest.approx(1.0, abs=1e-9)                          # the same residual up to the (re-standardised) scale and level
    assert abs(np.corrcoef(got, x[m])[0, 1]) < 1e-8
    o = F.orthogonalise({k: P[k] for k in ("gross_profitability", "roa", "roe", "operating_profitability")})
    assert o["mean_abs_correlation_before"] > 0.4 and o["mean_abs_correlation_after"] < 1e-6
    inc = ao.incremental_ic(P["roa"], {"gross_profitability": P["gross_profitability"]}, pl["forward"])
    assert inc["share_kept"] < 0.4 and inc["ic_before"]["mean"] > 0.05                         # most of roa's IC is the planted factor's


@pytest.mark.xfail(strict=True, reason="DEFECT (minor, honesty of the card): evaluate_family reports raw/Holm/BH p-values for factors whose panels are strongly collinear (mean |corr| about 0.6 in the planted world) "
                                      "but emits no collinearity warning or correlation diagnostic; only a generic multiplicity note. The docs explain the effect, the result card does not")
def test_the_family_evaluation_warns_when_the_factors_are_collinear(world):
    P = world["panels"]
    pl = F.planted_returns(P["gross_profitability"], 0.01, 0.05, 0.0, 1)
    rep = F.evaluate_family(P, pl["forward"], pl["returns"])
    text = (str(rep.get("warning", "")) + str(rep.get("note", "")) + " ".join(rep.keys())).lower()
    assert "correlat" in text or "collinear" in text


def test_null_world_family_wise_error_is_nominal(world):
    """No planted effect: the probability that ANY of the 13 factors survives Holm must be about alpha = 5% (Wilson interval over independent noise draws), while the raw p-values would flag several."""
    P = world["panels"]
    runs, fw, raw_any = 40, 0, 0
    for s in range(runs):
        nl = F.planted_returns(P["gross_profitability"], 0.0, 0.05, 0.0, 1000 + s)
        rep = F.evaluate_family(P, nl["forward"], nl["returns"])
        fw += any(r["survives_holm"] for r in rep["table"])
        raw_any += any(r["p_raw"] < 0.05 for r in rep["table"])
    lo, hi = wilson(fw, runs)
    assert lo <= 0.05 <= hi + 0.03, (fw, runs, lo, hi)
    assert fw <= 7 and raw_any > fw + 8                                                          # without the correction most null worlds would "find" a factor


def test_factor_panels_are_step_functions_dated_by_availability_and_dropped_when_stale(world):
    P, ev = world["panels"]["roa"], world["events"]
    e = ev[ev["factor"] == "roa"]
    checked = 0
    for tk in sorted(e["ticker"].unique())[:12]:
        g = e[e["ticker"] == tk]
        for d in P.index:
            pub = g[g["available_at"] <= d]
            if pub.empty:
                assert np.isnan(P.loc[d, tk])
                continue
            last = pub.sort_values("period_end").iloc[-1]
            want = last["value"] if (d - last["period_end"]).days <= 640 else np.nan
            got = P.loc[d, tk]
            assert (np.isnan(want) and np.isnan(got)) or got == pytest.approx(want), (tk, d)
            checked += 1
    assert checked > 500


# ---------------------------------------------------------------------------------------------------------------------------------------- the event-time half-life estimator
def _population_curve(gamma, sigma, rho, ks=(1, 2, 3, 4, 6, 9)):
    ks = np.array(ks)
    g = gamma * rho ** (ks - 1)
    return pd.DataFrame({"ic": g / np.sqrt(g ** 2 + sigma ** 2), "se": 0.02, "t": g / np.sqrt(g ** 2 + sigma ** 2) / 0.02}, index=ks)


def test_the_long_bias_of_the_event_time_half_life_is_the_saturation_of_the_correlation_not_a_coding_error():
    """CAUSE ISOLATED. In the planted design the month-k return loads gamma rho^(k-1) on the filing's z-score, so the population IC is g_k / sqrt(g_k^2 + sigma^2): a CONCAVE, saturating function of the
    effect. Fitting IC1 exp(-(k-1)/tau) to a saturating curve gives a half-life that is too long when the first-month signal-to-noise gamma/sigma is high, and is exact when it is low. Fitting the
    signal-to-noise transform IC / sqrt(1 - IC^2) = g_k / sigma recovers the planted half-life exactly."""
    for rho in (0.5, 0.7, 0.85):
        true = math.log(2) / -math.log(rho)
        hi = aic.fit_decay(_population_curve(0.03, 0.03, rho))["half_life"]                      # the implementer's setting: gamma/sigma = 1
        lo = aic.fit_decay(_population_curve(0.003, 0.03, rho))["half_life"]                     # gamma/sigma = 0.1
        assert hi / true - 1 > 0.2 and abs(lo / true - 1) < 0.02
        c = _population_curve(0.03, 0.03, rho)
        t = c["ic"] / np.sqrt(1 - c["ic"] ** 2)
        fit = aic.fit_decay(pd.DataFrame({"ic": t, "se": 0.02, "t": t / 0.02}, index=c.index))
        assert fit["half_life"] == pytest.approx(true, rel=1e-6)


def test_the_simulated_half_life_estimator_reproduces_the_reported_long_bias_and_is_unbiased_at_low_signal_to_noise(world):
    ev = world["events"]
    dates = pd.date_range("2011-01-31", "2022-12-31", freq="ME")

    def est(gamma, sigma, rho, seeds=3):
        out = []
        for s in range(seeds):
            R = F.planted_event_returns(ev, "gross_profitability", dates, gamma, rho, sigma, s)
            out.append(F.announcement_decay(ev, "gross_profitability", R)["fit"]["half_life"])
        return float(np.nanmean(out))

    true = math.log(2) / -math.log(0.7)
    high = est(0.03, 0.03, 0.7)
    assert high / true - 1 > 0.15                                                               # reported +34% at this setting
    low = est(0.006, 0.03, 0.7, seeds=3)
    assert abs(low / true - 1) < 0.35 and low < high                                            # the low-SNR estimate is far closer (and noisier)


def test_the_event_time_estimator_is_a_different_estimator_from_the_flat_lagged_ic_of_a_step_panel(world):
    P = world["panels"]["gross_profitability"].reindex(world["dates"])
    pl = F.planted_returns(P, 0.02, 0.05, 0.7, 1)
    flat = F.decay_report(P, pl["returns"], lags=(1, 2, 3, 6, 9, 12))
    ic1, ic12 = flat["curve"]["1"]["ic"], flat["curve"]["12"]["ic"]
    assert ic12 > 0.8 * ic1                                                                       # flat: the step panel barely changes, the lagged IC cannot see the decay of a filing's information


def test_planted_event_returns_and_decay_validation(world):
    ev = world["events"]
    with pytest.raises(F.FactorError):
        F.planted_event_returns(ev, "roa", pd.date_range("2012-01-31", periods=24, freq="ME"), 0.01, 1.0, 0.05)


# ---------------------------------------------------------------------------------------------------------------------------------------- event studies
def _reference_study(R, mkt, events, est=(-250, -30), win=(-1, 1)):
    """Market-model event study written from the textbook: per-event OLS on the estimation window, abnormal returns, CAR, prediction-error variance of the CAR from the explicit covariance matrix of the
    out-of-sample residuals (s^2 (I + X_w (X'X)^-1 X_w')), SCAR, Patell and BMP."""
    idx = R.index
    scars, cars = [], []
    Ls = []
    for e in events:
        p0 = idx.get_loc(pd.Timestamp(e["date"]))
        y = R[e["ticker"]].iloc[p0 + est[0]: p0 + est[1] + 1].to_numpy()
        x = mkt.iloc[p0 + est[0]: p0 + est[1] + 1].to_numpy()
        X = np.column_stack([np.ones(len(x)), x])
        b = np.linalg.solve(X.T @ X, X.T @ y)
        s2 = ((y - X @ b) ** 2).sum() / (len(y) - 2)
        yw = R[e["ticker"]].iloc[p0 + win[0]: p0 + win[1] + 1].to_numpy()
        xw = np.column_stack([np.ones(len(yw)), mkt.iloc[p0 + win[0]: p0 + win[1] + 1].to_numpy()])
        ar = yw - xw @ b
        cov = s2 * (np.eye(len(yw)) + xw @ np.linalg.inv(X.T @ X) @ xw.T)
        car = ar.sum()
        scars.append(car / math.sqrt(cov.sum()))
        cars.append(car)
        Ls.append(len(y))
    n = len(scars)
    scars, cars = np.array(scars), np.array(cars)
    L = np.mean(Ls)
    return {"patell": scars.sum() / math.sqrt(n * (L - 2) / (L - 4)), "bmp": scars.mean() / (scars.std(ddof=1) / math.sqrt(n)), "t": cars.mean() / (cars.std(ddof=1) / math.sqrt(n)), "mean_car": cars.mean(),
            "sign": stats.binomtest(int((cars > 0).sum()), n).pvalue}


def test_event_study_statistics_equal_an_independent_textbook_implementation():
    s = EV.simulate_panel(80, 800, event_effect=0.012, seed=17, event_variance_mult=4.0)
    out = EV.study(s["returns"], s["market"], s["events"])
    ref = _reference_study(s["returns"], s["market"], s["events"])
    assert out["tests"]["patell_z"]["stat"] == pytest.approx(ref["patell"], rel=1e-10) and out["tests"]["bmp"]["stat"] == pytest.approx(ref["bmp"], rel=1e-10)
    assert out["tests"]["cross_sectional_t"]["stat"] == pytest.approx(ref["t"], rel=1e-10) and out["mean_car"] == pytest.approx(ref["mean_car"], rel=1e-10)
    assert out["tests"]["sign"]["p"] == pytest.approx(ref["sign"], rel=1e-9)
    # a different window and estimation period
    out2 = EV.study(s["returns"], s["market"], s["events"], est=(-200, -20), window=(0, 2))
    ref2 = _reference_study(s["returns"], s["market"], s["events"], (-200, -20), (0, 2))
    assert out2["tests"]["bmp"]["stat"] == pytest.approx(ref2["bmp"], rel=1e-10)


def test_filing_after_the_close_or_on_a_non_trading_day_is_dated_the_next_trading_day():
    td = pd.bdate_range("2021-03-01", "2021-03-31").drop(pd.Timestamp("2021-03-17"))               # a market holiday on the 17th
    assert EV.event_day("2021-03-10 10:30", td) == pd.Timestamp("2021-03-10")
    assert EV.event_day("2021-03-10 17:45", td) == pd.Timestamp("2021-03-11")                       # after the close
    assert EV.event_day("2021-03-10", td) == pd.Timestamp("2021-03-10")                             # a date with no time: treated as early
    assert EV.event_day("2021-03-13 09:00", td) == pd.Timestamp("2021-03-15")                       # a Saturday
    assert EV.event_day("2021-03-17 11:00", td) == pd.Timestamp("2021-03-18")                       # a holiday
    assert EV.event_day("2021-03-10 16:00", td) == pd.Timestamp("2021-03-11")                       # exactly at the cutoff hour
    assert EV.event_day("2021-03-10 15:59", td, cutoff_hour=18) == pd.Timestamp("2021-03-10")
    with pytest.raises(EV.EventError):
        EV.event_day("2021-04-02 10:00", td)                                                        # no later trading day in the history


def test_type_i_error_and_power_with_wilson_intervals_and_bmp_versus_patell_under_event_induced_variance():
    runs = 60
    rej = {m: {"patell": 0, "bmp": 0, "t": 0} for m in (1.0, 9.0)}
    for m in rej:
        for s in range(runs):
            sim = EV.simulate_panel(60, 700, 0.0, seed=7000 + s, event_variance_mult=m)
            r = EV.study(sim["returns"], sim["market"], sim["events"])["tests"]
            rej[m]["patell"] += r["patell_z"]["p"] < 0.05
            rej[m]["bmp"] += r["bmp"]["p"] < 0.05
            rej[m]["t"] += r["cross_sectional_t"]["p"] < 0.05
    for k in ("patell", "bmp", "t"):
        lo, hi = wilson(rej[1.0][k], runs)
        assert lo <= 0.05 <= hi + 0.02, (k, rej[1.0][k])                                          # all three have nominal size when the event only shifts the mean
    lo_p, _ = wilson(rej[9.0]["patell"], runs)
    assert lo_p > 0.10                                                                             # Patell over-rejects with a nine-fold event-day variance
    assert rej[9.0]["bmp"] / runs < 0.12 and rej[9.0]["t"] / runs < 0.12                           # BMP (and the plain t) stay near nominal
    pw = [sum(EV.study(*(lambda sim: (sim["returns"], sim["market"], sim["events"]))(EV.simulate_panel(60, 700, eff, seed=9000 + s)))["tests"]["bmp"]["p"] < 0.05 for s in range(30)) / 30 for eff in (0.005, 0.02)]
    assert pw[0] < pw[1] and pw[1] > 0.9


def test_clustered_events_are_warned_about_and_bad_inputs_are_refused():
    s = EV.simulate_panel(60, 700, 0.01, event_days=[400] * 60, seed=3)
    out = EV.study(s["returns"], s["market"], s["events"])
    assert out["largest_cluster"]["share"] == 1.0 and "share one day" in out["warning"]
    for kw in (dict(est=(-250, 5)), dict(window=(-1, 70)), dict(est=(-10, -30)), dict(est=(-250.0, -30))):
        with pytest.raises(EV.EventError):
            EV.study(s["returns"], s["market"], s["events"], **kw)
    with pytest.raises(EV.EventError):
        EV.study(s["returns"], s["market"], s["events"][:5])                                         # fewer than 10 usable events
    with pytest.raises(EV.EventError):
        EV.study(s["returns"], s["market"].iloc[1:], s["events"])
