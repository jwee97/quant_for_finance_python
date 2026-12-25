"""P29.2.06: HAR, Kalman trend, Theta, Hidden Markov and Analogues forecasters checked against their stated assumptions on their own synthetic DGPs, and on a documented failure DGP.
For each: (1) causality is covered by tests/test_ts_protocol.py (the scramble-future harness, registered), (2) parameter recovery on its own DGP, (3) PIT calibration of out-of-sample forecasts on its own DGP
(one fit on the first part, forecasts on the rest; KS test of uniformity), (4) the failure DGP: a market whose direction is predictable (returns AR(0.5)); forecasters with no mean view must be seen to be mis-calibrated.
Simulation recovery only: no claim about real data."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.forecast import scoring as S
from src.forecast.base import History
from src.forecast.registry import METHODS

warnings.filterwarnings("ignore")


def hist_from_returns(r, hl=None, start="2000-01-03"):
    idx = pd.bdate_range(start, periods=len(r) + 1)
    c = 100 * np.exp(np.r_[0, np.cumsum(r)])
    hi = lo = None
    if hl is not None:
        hi, lo = c * np.exp(hl / 2), c * np.exp(-hl / 2)
    return History(c, idx, hi, lo)


def pit_values(name, h, fit_end, step=7, hz=1, n=600, **attrs):
    m = type(METHODS[name])()
    for k, v in attrs.items():
        setattr(m, k, v)
    st = m.fit(h.upto(fit_end).tail(m.window), (hz,))
    out = [S.pit(m.predict(st, h.upto(i).tail(m.lookback), (hz,), n, np.random.default_rng(i)).at(hz), np.log(h.close[i + hz] / h.close[i]))[0] for i in range(fit_end, h.n - hz - 1, step)]
    return np.array(out), st


def ks(p):
    return stats.kstest(p, "uniform").pvalue


def conditional_p(p, lags=5):
    """Conditional calibration: serial dependence of the PIT (direction, Ljung-Box on p - 0.5) and of its dispersion (volatility, Ljung-Box on |p - 0.5|). A forecast can be marginally calibrated and
    still be conditionally wrong (an unconditional spread is right on average and wrong every day); the KS test cannot see it, these can. Returns the smaller p-value."""
    from src.stats.timeseries import ljung_box
    return min(ljung_box(p - 0.5, lags)["pvalue"], ljung_box(np.abs(p - 0.5), lags)["pvalue"])


def chi2_pit(p, bins=10):
    """Chi-square test of a flat PIT histogram: sensitive to symmetric mis-calibration (too wide / too narrow), which the KS test is not."""
    c = np.histogram(p, bins=bins, range=(0, 1))[0]
    return stats.chisquare(c).pvalue


def ar_returns(n, phi, sd, rng):
    r = np.zeros(n)
    e = rng.standard_normal(n) * sd
    for t in range(1, n):
        r[t] = phi * r[t - 1] + e[t]
    return r


# ----------------------------------------------------------------------------------------------------------------------------------------------- HAR
def har_dgp(n, seed, b=(0.35, 0.35, 0.25), s=0.4, mu=np.log(1e-4)):
    rng = np.random.default_rng(seed)
    c = mu * (1 - sum(b))
    v = np.full(n, np.exp(mu))
    for t in range(22, n - 1):
        v[t + 1] = np.exp(c + b[0] * np.log(v[t]) + b[1] * np.log(np.mean(v[t - 4:t + 1])) + b[2] * np.log(np.mean(v[t - 21:t + 1])) + s * rng.standard_normal())
    r = np.sqrt(v) * rng.standard_normal(n)
    return hist_from_returns(r[1:], np.sqrt(4 * np.log(2) * v)), c, b


def test_har_recovers_planted_coefficients_equal_to_direct_ols():
    h, c, b = har_dgp(6000, 0)
    m = type(METHODS["har"])()
    m.window = 6000
    st = m.fit(h, (1,))
    beta = st["models"][1]["beta"]
    assert np.allclose(beta[1:], b, atol=0.05) and beta[0] == pytest.approx(c, abs=0.12)
    # independent OLS on the exact variance with the same regressors
    v = (np.log(h.high / h.low) ** 2 / (4 * np.log(2)))[1:] * st["scale"]
    lv = np.log(v)
    t = np.arange(21, len(v) - 1)
    X = np.column_stack([np.ones(len(t)), lv[t], np.log([v[i - 4:i + 1].mean() for i in t]), np.log([v[i - 21:i + 1].mean() for i in t])])
    ols = np.linalg.lstsq(X, lv[t + 1], rcond=None)[0]
    assert np.allclose(beta, ols, atol=5e-3)                                          # the production fit IS the OLS (up to the floor and the start-up rows)


def test_har_pit_calibration_on_its_own_dgp_and_failure_on_predictable_direction():
    h, _, _ = har_dgp(6000, 1)
    p, _ = pit_values("har", h, 3000, step=10, window=3000, lookback=504)
    assert ks(p) > 0.01 and len(p) > 250
    rng = np.random.default_rng(3)
    r = ar_returns(6000, 0.5, 0.01, rng)
    hf = hist_from_returns(r)
    pf, _ = pit_values("har", hf, 3000, step=1, window=3000, lookback=504, n=300)
    assert conditional_p(pf) < 0.001                                                              # the documented failure: a variance-only model on a predictable-direction market


# ----------------------------------------------------------------------------------------------------------------------------------- Kalman trend
def llt_dgp(n, seed, ve=2e-6, vl=1e-5, vs=1e-9):
    rng = np.random.default_rng(seed)
    level, slope, y = 0.0, 0.0005, np.empty(n + 1)
    for t in range(n + 1):
        y[t] = level + np.sqrt(ve) * rng.standard_normal()
        level += slope + np.sqrt(vl) * rng.standard_normal()
        slope += np.sqrt(vs) * rng.standard_normal()
    return y


def test_kalman_trend_recovers_variances_and_is_calibrated_on_its_own_dgp():
    ratios = []
    for s in range(6):
        y = llt_dgp(500, s)
        h = History(100 * np.exp(y - y[0]), pd.bdate_range("2000-01-03", periods=len(y)))
        st = type(METHODS["kalman"])().fit(h, (1,))
        ratios.append((st["ve"] / 2e-6, st["vl"] / 1e-5))
    ratios = np.array(ratios)
    assert 0.3 < np.median(ratios[:, 0]) < 3.0 and 0.5 < np.median(ratios[:, 1]) < 2.0, ratios      # variances of the level noise and the level shock, within a factor of 2-3 (a 500-day sample)
    y = llt_dgp(1500, 11)
    h = History(100 * np.exp(y - y[0]), pd.bdate_range("2000-01-03", periods=len(y)))
    p, _ = pit_values("kalman", h, 600, step=6, window=500, lookback=504)
    assert ks(p) > 0.01


def test_kalman_failure_dgp_volatility_regimes_and_predictable_direction():
    h = hist_from_returns(hmm_returns(3000, np.random.default_rng(5)))                  # "the constant-variance noise misses calm and stormy spells"
    p, _ = pit_values("kalman", h, 700, step=1, window=500, lookback=504, n=300)
    assert conditional_p(p) < 0.001
    h2 = hist_from_returns(ar_returns(3000, 0.8, 0.01, np.random.default_rng(5)))
    p2, _ = pit_values("kalman", h2, 700, step=1, window=500, lookback=504, n=300)
    assert conditional_p(p2) < 0.001


# ---------------------------------------------------------------------------------------------------------------------------------------- Theta
def ima_returns(n, theta, sd, rng, drift=0.0):
    e = rng.standard_normal(n + 1) * sd
    return drift + e[1:] + theta * e[:-1]


def test_theta_recovers_ses_alpha_and_is_calibrated():
    al = []
    for s in range(6):
        r = ima_returns(500, -0.7, 0.01, np.random.default_rng(s))                      # y_t - y_{t-1} = e_t - 0.7 e_{t-1}: SES with alpha = 0.3
        al.append(type(METHODS["theta"])().fit(hist_from_returns(r), (1,))["alpha"])
    assert np.median(al) == pytest.approx(0.3, abs=0.12), al
    r = ima_returns(2500, -0.7, 0.01, np.random.default_rng(21))
    p, _ = pit_values("theta", hist_from_returns(r), 800, step=7, window=500, lookback=504)
    assert ks(p) > 0.01


def test_theta_failure_dgp_volatility_regimes():
    h = hist_from_returns(hmm_returns(3000, np.random.default_rng(6)))
    p, _ = pit_values("theta", h, 800, step=1, window=500, lookback=504, n=300)
    assert conditional_p(p) < 0.001                                                           # constant spread: stated in its `fails` text


# --------------------------------------------------------------------------------------------------------------------------------------- HMM
def hmm_returns(n, rng, vols=(0.005, 0.02), stay=(0.98, 0.95)):
    s, r = 0, np.empty(n)
    for t in range(n):
        r[t] = vols[s] * rng.standard_normal()
        if rng.random() > stay[s]:
            s = 1 - s
    return r


def test_hmm_recovers_regime_volatilities_and_is_calibrated():
    h = hist_from_returns(hmm_returns(1260 + 800, np.random.default_rng(2)))
    m = type(METHODS["hmm"])()
    st = m.fit(h.upto(1259).tail(1260), (1,))
    vols = np.sort(np.sqrt(st.covars[:, 0, 0]) / 100.0)
    assert vols == pytest.approx([0.005, 0.02], rel=0.3)
    A = st.transmat
    assert np.sort(np.diag(A)) == pytest.approx([0.95, 0.98], abs=0.08)       # sojourn-time estimates from 1260 days carry about 0.05 of sampling error (reported)
    p, _ = pit_values("hmm", h, 1259, step=4, window=1260, lookback=504, n=400)
    assert ks(p) > 0.01


def test_hmm_failure_dgp():
    h = hist_from_returns(ar_returns(2200, 0.8, 0.01, np.random.default_rng(8)))      # predictable direction: no mean view in a regime-mixture of zero-ish means
    p, _ = pit_values("hmm", h, 1259, step=1, window=1260, lookback=504, n=300)
    assert conditional_p(p) < 0.001


# --------------------------------------------------------------------------------------------------------------------------------------- Analogues
def garch_returns(n, rng):
    om, al, be = 2e-6, 0.08, 0.9
    r, s2 = np.zeros(n), np.full(n, om / (1 - al - be))
    for t in range(1, n):
        s2[t] = om + al * r[t - 1] ** 2 + be * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * rng.standard_normal()
    return r


def test_analogues_calibrated_when_outcomes_are_volatility_scaled_exchangeable_and_fail_on_predictable_direction():
    h = hist_from_returns(garch_returns(2300, np.random.default_rng(4)))
    p, _ = pit_values("analog", h, 1300, step=8, window=1260, lookback=504, n=400)
    assert ks(p) > 0.01                                                                # its own assumption: standardised sequels are exchangeable across similar days
    hf = hist_from_returns(ar_returns(2300, 0.8, 0.01, np.random.default_rng(9)))
    pf, _ = pit_values("analog", hf, 1300, step=1, window=1260, lookback=504, n=300)
    assert conditional_p(pf) < 0.001
