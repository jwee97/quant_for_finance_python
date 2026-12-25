"""Independent verification (Wave 4 verifier) of P29.2.06: HAR (own OLS written from Corsi's definition), multi-seed PIT calibration (the implementer's suite uses ONE seed per DGP), the Markov-chain
forecasters (markov_returns, markov_volatility) which the implementer's suite does not cover, and a recovery check for the analogues. SYNTHETIC data; no performance claim on real data."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.forecast import scoring as S
from src.forecast.base import History
from src.forecast.registry import METHODS

warnings.filterwarnings("ignore")


def hist_from_returns(r, hl=None):
    idx = pd.bdate_range("2000-01-03", periods=len(r) + 1)
    c = 100 * np.exp(np.r_[0, np.cumsum(r)])
    hi = lo = None
    if hl is not None:
        hi, lo = c * np.exp(hl / 2), c * np.exp(-hl / 2)
    return History(c, idx, hi, lo)


def pit_values(name, h, fit_end, step, hz=1, n=400, **attrs):
    m = type(METHODS[name])()
    for k, v in attrs.items():
        setattr(m, k, v)
    st = m.fit(h.upto(fit_end).tail(m.window), (hz,))
    return np.array([S.pit(m.predict(st, h.upto(i).tail(m.lookback), (hz,), n, np.random.default_rng(i)).at(hz), np.log(h.close[i + hz] / h.close[i]))[0] for i in range(fit_end, h.n - hz - 1, step)])


def cond_p(p, lags=5):
    from src.stats.timeseries import ljung_box
    return min(ljung_box(p - 0.5, lags)["pvalue"], ljung_box(np.abs(p - 0.5), lags)["pvalue"])


def ks(p):
    return stats.kstest(p, "uniform").pvalue


def har_dgp(n, seed, b, s, mu=math.log(1e-4)):
    rng = np.random.default_rng(seed)
    c = mu * (1 - sum(b))
    v = np.full(n, math.exp(mu))
    for t in range(22, n - 1):
        v[t + 1] = math.exp(c + b[0] * math.log(v[t]) + b[1] * math.log(np.mean(v[t - 4:t + 1])) + b[2] * math.log(np.mean(v[t - 21:t + 1])) + s * rng.standard_normal())
    r = np.sqrt(v) * rng.standard_normal(n)
    return r[1:], v, c


def own_har_ols(v, horizon=1):
    """Corsi (2009) log-HAR written from the definition: regress log of the mean variance of the NEXT ``horizon`` days on log(day), log(5-day mean), log(22-day mean) at t."""
    cs = np.r_[0.0, np.cumsum(v)]
    mean = lambda w: np.array([np.nan] * (w - 1) + [(cs[t + 1] - cs[t + 1 - w]) / w for t in range(w - 1, len(v))])
    d, w5, m22 = mean(1), mean(5), mean(22)
    rows, ys = [], []
    for t in range(21, len(v) - horizon):
        rows.append([1.0, math.log(d[t]), math.log(w5[t]), math.log(m22[t])])
        ys.append(math.log(np.mean(v[t + 1: t + 1 + horizon])))
    return np.linalg.lstsq(np.array(rows), np.array(ys), rcond=None)[0]


# ------------------------------------------------------------------------------------------------------------------------------------ HAR
@pytest.mark.parametrize("b,s,seed", [((0.2, 0.4, 0.3), 0.3, 11), ((0.45, 0.25, 0.2), 0.5, 12), ((0.1, 0.3, 0.5), 0.35, 13)])
def test_har_recovers_planted_coefficients_with_my_own_ols_and_the_production_fit(b, s, seed):
    r, v, c = har_dgp(8000, seed, b, s)
    hl = np.sqrt(4 * math.log(2) * v)                                   # exact range proxy: v recovered exactly via Parkinson
    h = hist_from_returns(r, hl)
    m = type(METHODS["har"])()
    m.window = 8000
    st = m.fit(h, (1,))
    beta = st["models"][1]["beta"]
    mine = own_har_ols(v[1:] * st["scale"])
    assert np.allclose(beta[1:], b, atol=0.06) and np.allclose(mine[1:], b, atol=0.06)
    assert np.allclose(beta, mine, atol=1e-2)


def test_har_returns_only_proxy_production_beta_equals_my_ols_on_squared_returns_with_the_documented_floor():
    r, v, _ = har_dgp(3000, 21, (0.3, 0.3, 0.3), 0.4)
    h = hist_from_returns(r)
    m = type(METHODS["har"])()
    m.window = 3000
    st = m.fit(h, (1, 5))
    x = h.r ** 2
    floor = 0.05 * x.mean()
    cs = np.r_[0.0, np.cumsum(x)]
    mean = lambda w, t: (cs[t + 1] - cs[t + 1 - w]) / w
    for hz in (1, 5):
        rows, ys = [], []
        for t in range(21, len(x) - hz):
            rows.append([1.0, math.log(max(mean(1, t), floor)), math.log(max(mean(5, t), 1e-18)), math.log(max(mean(22, t), 1e-18))])
            ys.append(math.log(max(np.mean(x[t + 1: t + 1 + hz]), 1e-18)))
        ols = np.linalg.lstsq(np.array(rows), np.array(ys), rcond=None)[0]
        assert np.allclose(st["models"][hz]["beta"], ols, atol=1e-2), hz


def test_har_pit_calibration_over_twelve_seeds_not_one():
    pv = []
    for s in range(12):
        r, v, _ = har_dgp(6000, 100 + s, (0.35, 0.35, 0.25), 0.4)
        pv.append(ks(pit_values("har", hist_from_returns(r, np.sqrt(4 * math.log(2) * v)), 3000, 10, window=3000, lookback=504)))
    assert sum(p < 0.01 for p in pv) == 0 and sum(p < 0.05 for p in pv) <= 4, np.round(pv, 3)       # measured: 3/12 below 0.07, 0 below 0.01: consistent with chance


def test_har_failure_dgp_predictable_direction_is_flagged_by_conditional_calibration_and_multiple_seeds_agree():
    out = []
    for s in range(3):
        rng = np.random.default_rng(40 + s)
        e = rng.standard_normal(5000) * 0.01
        r = np.zeros(5000)
        for t in range(1, 5000):
            r[t] = 0.5 * r[t - 1] + e[t]
        out.append(cond_p(pit_values("har", hist_from_returns(r), 3000, 1, n=300, window=3000, lookback=504)))
    assert max(out) < 1e-3, out


# ------------------------------------------------------------------------------------------------------------------------------------ Markov chain forecasters (not covered by the implementer's suite)
def regimes(n, rng, vols=(0.005, 0.02), stay=(0.98, 0.95)):
    s, r = 0, np.empty(n)
    for t in range(n):
        r[t] = vols[s] * rng.standard_normal()
        if rng.random() > stay[s]:
            s = 1 - s
    return r


def test_markov_volatility_state_levels_track_the_planted_regime_volatilities_and_states_are_persistent():
    lo, hi = [], []
    for s in range(4):
        st = type(METHODS["markov_volatility"])().fit(hist_from_returns(regimes(1260, np.random.default_rng(600 + s))), (1,))
        lo.append(st["levels"][0] / (0.005 * math.sqrt(252)))
        hi.append(st["levels"][2] / (0.02 * math.sqrt(252)))
        assert np.all(np.diag(st["P"]) > 0.8) and np.allclose(st["P"].sum(axis=1), 1.0)
    assert 0.7 < np.median(lo) < 1.3 and 0.6 < np.median(hi) < 1.1, (lo, hi)                  # the stormy level is biased low by the 21-day window straddling regime changes (measured 0.7-0.83)


def test_markov_volatility_pit_on_its_regime_dgp_is_mostly_calibrated_and_failure_dgp_is_flagged():
    ks_p = [ks(pit_values("markov_volatility", hist_from_returns(regimes(2600, np.random.default_rng(700 + s))), 1259, 5, window=1260, lookback=504)) for s in range(6)]
    assert sum(p > 0.01 for p in ks_p) >= 5, np.round(ks_p, 3)                                  # measured one miss in six (0.004): three crude states for a two-regime DGP
    rng = np.random.default_rng(9)
    e = rng.standard_normal(2600) * 0.01
    r = np.zeros(2600)
    for t in range(1, 2600):
        r[t] = 0.8 * r[t - 1] + e[t]
    assert cond_p(pit_values("markov_volatility", hist_from_returns(r), 1259, 1, n=300, window=1260, lookback=504)) < 1e-6


def test_markov_returns_is_calibrated_on_iid_returns_and_fails_conditionally_on_volatility_clustering():
    ks_p = [ks(pit_values("markov_returns", hist_from_returns(np.random.default_rng(800 + s).standard_normal(2600) * 0.01), 1259, 5, window=1260, lookback=504)) for s in range(6)]
    assert sum(p > 0.01 for p in ks_p) >= 5, np.round(ks_p, 3)
    assert cond_p(pit_values("markov_returns", hist_from_returns(regimes(2600, np.random.default_rng(3))), 1259, 1, n=300, window=1260, lookback=504)) < 1e-6


def test_markov_returns_transition_matrix_is_row_stochastic_and_close_to_uniform_for_iid_data():
    st = type(METHODS["markov_returns"])().fit(hist_from_returns(np.random.default_rng(5).standard_normal(1260) * 0.01), (1,))
    assert np.allclose(st["P"].sum(axis=1), 1.0) and np.abs(st["P"] - 0.2).max() < 0.12 and st["order_p"] > 0.01


# ------------------------------------------------------------------------------------------------------------------------------------ analogues: a recovery check the implementer's suite lacks
def test_analogues_forecast_spread_tracks_the_true_conditional_volatility_of_a_garch_dgp():
    """Planted structure: GARCH(1,1) conditional sd. The analogue forecast of the 1-day return has sd proportional to today's estimated volatility: its sd across origins must correlate with the true sd."""
    rng = np.random.default_rng(4)
    n = 2300
    om, al, be = 2e-6, 0.08, 0.9
    r, s2 = np.zeros(n), np.full(n, om / (1 - al - be))
    for t in range(1, n):
        s2[t] = om + al * r[t - 1] ** 2 + be * s2[t - 1]
        r[t] = math.sqrt(s2[t]) * rng.standard_normal()
    h = hist_from_returns(r)
    m = type(METHODS["analog"])()
    st = m.fit(h.upto(1300).tail(m.window), (1,))
    fc_sd, true_sd = [], []
    for i in range(1300, 2200, 10):
        fc = m.predict(st, h.upto(i).tail(m.lookback), (1,), 400, np.random.default_rng(i))
        fc_sd.append(fc.at(1).std())
        true_sd.append(math.sqrt(s2[i + 1]))
    assert stats.spearmanr(fc_sd, true_sd)[0] > 0.5


# ------------------------------------------------------------------------------------------------------------------------------------ the implementer's own tolerance claims
def test_theta_alpha_recovery_over_twelve_seeds_median_and_spread():
    al = []
    for s in range(12):
        rng = np.random.default_rng(900 + s)
        e = rng.standard_normal(501) * 0.01
        r = e[1:] - 0.7 * e[:-1]                                           # IMA(1,1): SES alpha = 0.3
        al.append(type(METHODS["theta"])().fit(hist_from_returns(r), (1,))["alpha"])
    assert abs(np.median(al) - 0.3) < 0.1 and np.std(al) < 0.15, np.round(al, 2)


# ------------------------------------------------------------------------------------------------------------------------------------ multi-seed PIT calibration of the other forecasters on their OWN DGPs
def _ks_over_seeds(name, make_h, fit_end, step, seeds, n=400, **attrs):
    return [ks(pit_values(name, make_h(s), fit_end, step, n=n, **attrs)) for s in seeds]


def test_theta_pit_calibration_twelve_seeds():
    def mk(s):
        e = np.random.default_rng(300 + s).standard_normal(2501) * 0.01
        return hist_from_returns(e[1:] - 0.7 * e[:-1])
    pv = _ks_over_seeds("theta", mk, 800, 7, range(12), window=500, lookback=504)
    assert sum(p < 0.01 for p in pv) == 0 and sum(p < 0.05 for p in pv) <= 3, np.round(pv, 3)


def test_kalman_pit_calibration_six_seeds_and_variance_recovery_is_within_a_factor_three_in_the_median():
    pv, ratio = [], []
    for s in range(6):
        rng = np.random.default_rng(200 + s)
        n, level, slope, y = 1500, 0.0, 0.0005, np.empty(1501)
        for t in range(n + 1):
            y[t] = level + math.sqrt(2e-6) * rng.standard_normal()
            level += slope + math.sqrt(1e-5) * rng.standard_normal()
            slope += math.sqrt(1e-9) * rng.standard_normal()
        h = History(100 * np.exp(y - y[0]), pd.bdate_range("2000-01-03", periods=len(y)))
        pv.append(ks(pit_values("kalman", h, 600, 6, window=500, lookback=504)))
        st = type(METHODS["kalman"])().fit(h.upto(600).tail(500), (1,))
        ratio.append((st["ve"] / 2e-6, st["vl"] / 1e-5))
    assert sum(p < 0.01 for p in pv) == 0 and sum(p < 0.05 for p in pv) <= 2, np.round(pv, 3)
    r = np.array(ratio)
    assert 1 / 3 < np.median(r[:, 0]) < 3 and 0.5 < np.median(r[:, 1]) < 2, r


def test_hmm_regime_volatility_recovery_and_pit_eight_seeds():
    lo, hi, pv = [], [], []
    for s in range(8):
        h = hist_from_returns(regimes(2060, np.random.default_rng(400 + s)))
        st = type(METHODS["hmm"])().fit(h.upto(1259).tail(1260), (1,))
        v = np.sort(np.sqrt(st.covars[:, 0, 0]) / 100.0)
        lo.append(v[0] / 0.005)
        hi.append(v[1] / 0.02)
        pv.append(ks(pit_values("hmm", h, 1259, 4, window=1260, lookback=504)))
    assert 0.75 < np.median(lo) < 1.3 and 0.75 < np.median(hi) < 1.3, (lo, hi)
    assert sum(p < 0.01 for p in pv) == 0, np.round(pv, 3)


def test_analogues_pit_calibration_on_garch_five_seeds():
    pv = []
    for s in range(5):
        rng = np.random.default_rng(500 + s)
        n = 2300
        r, s2 = np.zeros(n), np.full(n, 2e-6 / (1 - 0.98))
        for t in range(1, n):
            s2[t] = 2e-6 + 0.08 * r[t - 1] ** 2 + 0.9 * s2[t - 1]
            r[t] = math.sqrt(s2[t]) * rng.standard_normal()
        pv.append(ks(pit_values("analog", hist_from_returns(r), 1300, 8, window=1260, lookback=504)))
    assert sum(p < 0.01 for p in pv) == 0 and sum(p < 0.05 for p in pv) <= 2, np.round(pv, 3)
