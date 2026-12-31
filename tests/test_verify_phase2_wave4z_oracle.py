"""Wave 4z INDEPENDENT verification of P29.2.02 / P29.4.01 (fresh series and seeds generated here; nothing imported from the implementer's tests except the oracle module wave4w_dk_oracle, itself a 70-digit
mpmath batch conditioning with no recursion, no statsmodels and no production code).
(1) exact-diffuse oracle sweep on BOTH causal=True and the default; (2) prefix (causality) tests on the causal=True path and on the route's own flags; (3) ARMA likelihood engine against statsmodels, a marginal
multivariate-normal oracle with missing observations and multiplicative seasonal expansions; (4) dynamic factor model facts. Synthetic data only, no network."""
from __future__ import annotations

import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import eigh, subspace_angles, toeplitz
from scipy.signal import lfilter
from scipy.stats import multivariate_normal
from statsmodels.tsa.arima_process import arma_acovf
from statsmodels.tsa.statespace.sarimax import SARIMAX

import src.econometrics.factor as FA
import src.econometrics.statespace as S
from src.econometrics.arima import arma_loglik, arma_state_space
from src.webapp.tsresearch_statespace import StateSpaceRoutes, _simulate

sys.path.insert(0, str(Path(__file__).parent))
from wave4w_dk_oracle import exact_diffuse  # noqa: E402


def gen(seed, n=30, gaps=()):
    r = np.random.default_rng(seed)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = .5 * e[t - 1] + r.normal(0, .8)
    y = np.cumsum(r.standard_t(5, n) * .3) + 0.05 * np.arange(n) + e
    for g in gaps:
        y[g] = np.nan
    return pd.Series(y, index=pd.bdate_range("2012-03-05", periods=n))


def _oracle_errors(model, z, causal):
    r = (S.local_level if model == "ll" else S.local_linear_trend)(z, causal=causal)
    y = z.loc[z.first_valid_index():z.last_valid_index()].to_numpy()
    sd = float(np.nanstd(y))
    p = r.params
    if model == "ll":
        sm, ll = exact_diffuse(y, [[1]], [1], p["sigma2_eps"], [[p["sigma2_eta"]]])
    else:
        sm, ll = exact_diffuse(y, [[1, 1], [0, 1]], [1, 0], p["sigma2_eps"], [[p["sigma2_level"], 0], [0, p["sigma2_slope"]]])
    sm = np.array(sm)
    el = np.abs(r.smoothed["level"].to_numpy() - sm[:, 0]).max() / sd
    es = 0.0 if model == "ll" else np.abs(r.smoothed["slope"].to_numpy() - sm[:, 1]).max() / (np.abs(sm[:, 1]).max() + 1e-300)
    return el, es, abs(r.loglik - ll)


@pytest.mark.parametrize("model", ["ll", "llt"])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("gaps", [(), (5, 6, 17)])
@pytest.mark.parametrize("c,ratio", [(1e-6, 0), (1.0, 1e3), (1e6, 1e6)])
def test_smoothed_states_and_diffuse_loglik_equal_the_exact_oracle_on_causal_and_default_paths(model, causal, gaps, c, ratio):
    """Measured offline over 216 cases (2 models x causal both x seeds 7001/7002 x gaps () (5,6,17) (0,) x scales 1e-6 1 1e6 x mean/sd 0 1e3 1e6): level error <= 2.5e-8 sd, slope <= 3.2e-7, log-likelihood <= 4.1e-7."""
    s = gen(7001, gaps=gaps)
    z = s * c + ratio * float(np.nanstd(s.to_numpy())) * c
    el, es, dl = _oracle_errors(model, z, causal)
    assert el < 1e-6 and es < 1e-5 and dl < 1e-4, (el, es, dl)


KINDS = ("noise", "1e9", "const", "nan")


def _rewrite(y, cut, kind, seed):
    r = np.random.default_rng(seed * 7 + cut)
    z = y.copy()
    m = len(z) - cut - 1
    if kind == "noise":
        z.iloc[cut + 1:] = r.normal(0, 100, m)
    elif kind == "1e9":
        z.iloc[cut + 1:] = 1e9 * r.choice([-1, 1], m)
    elif kind == "const":
        z.iloc[cut + 1:] = z.iloc[cut]
    else:
        z.iloc[cut + 1:] = np.nan
    return z


def _series(seed, n=90):
    r = np.random.default_rng(seed)
    return pd.Series(np.cumsum(r.normal(0, .4, n)) + np.cumsum(np.cumsum(r.normal(0, .03, n))) + r.normal(0, 1, n) + 50, index=pd.bdate_range("2011-01-03", periods=n))


@pytest.mark.parametrize("model", ["ll", "llt"])
@pytest.mark.parametrize("seed", [11, 22])
def test_causal_true_fixed_model_every_filter_output_incl_covariances_is_bitwise_prefix_equal_5_cuts_4_rewrites(model, seed):
    y = _series(seed)
    r = (S.local_level if model == "ll" else S.local_linear_trend)(y, causal=True)
    k = 1 if model == "ll" else 2
    f0 = r.model.filter(y.to_numpy(), k)
    for cut, kind in itertools.product([8, 20, 40, 60, 80], KINDS):
        f1 = r.model.filter(_rewrite(y, cut, kind, seed).to_numpy(), k)
        for nm in ("filtered_state", "filtered_cov", "predicted_state", "predicted_cov", "innovations", "innovation_var"):
            assert np.array_equal(getattr(f0, nm)[:cut + 1], getattr(f1, nm)[:cut + 1], equal_nan=True), (nm, cut, kind)


def test_regression_and_hedge_ratio_fixed_q_filtered_std_standardised_errors_beta_alpha_spread_zscore_are_bitwise_causal_and_smoothed_is_not():
    df, _ = _simulate("time_varying_regression", 120, 3)
    a = S.time_varying_regression(df["y"], df[["x"]], q=0.05, fit_q=False, causal_init=True)
    h1 = S.kalman_hedge_ratio(df["y"], df["x"], q=.05)
    smoothed_moved = 0
    for cut, kind in itertools.product([10, 30, 60, 90, 110], KINDS):
        d2 = df.copy()
        m = len(d2) - cut - 1
        rr = np.random.default_rng(cut)
        if kind == "noise":
            d2.iloc[cut + 1:, 0], d2.iloc[cut + 1:, 1] = rr.normal(0, 100, m), rr.normal(0, 100, m)
        elif kind == "1e9":
            d2.iloc[cut + 1:, 0], d2.iloc[cut + 1:, 1] = 1e9, -1e9
        elif kind == "const":
            d2.iloc[cut + 1:, 0], d2.iloc[cut + 1:, 1] = d2.iloc[cut, 0], d2.iloc[cut, 1]
        else:
            d2.iloc[cut + 1:, 0] = np.nan
        b = S.time_varying_regression(d2["y"], d2[["x"]], q=0.05, fit_q=False, causal_init=True)
        for key in ("filtered", "filtered_std"):
            assert np.array_equal(a[key].iloc[:cut + 1].to_numpy(), b[key].iloc[:cut + 1].to_numpy(), equal_nan=True), (key, cut, kind)
        assert np.array_equal(a["standardised_errors"].iloc[:cut + 1].to_numpy(), b["standardised_errors"].iloc[:cut + 1].to_numpy(), equal_nan=True), (cut, kind)
        h2 = S.kalman_hedge_ratio(d2["y"], d2["x"], q=.05)
        for key in ("beta", "alpha", "spread", "zscore"):
            assert np.array_equal(h1[key].iloc[:cut + 1].to_numpy(), h2[key].iloc[:cut + 1].to_numpy(), equal_nan=True), (key, cut, kind)
        smoothed_moved += not np.array_equal(a["smoothed"].iloc[:cut + 1].to_numpy(), b["smoothed"].iloc[:cut + 1].to_numpy(), equal_nan=True)
    assert smoothed_moved >= 15                                                         # negative control: the smoother leaks, the flag says smoothed: false


def test_route_flags_are_true_statements_for_every_model_q_fixed_or_estimated_and_causal_true_or_false():
    """Each flag is checked against behaviour: q estimated -> a rewritten future moves the past filtered beta (flag False is true); q fixed -> bitwise equal (flag True is true); causal=False local level: the
    prior uses the whole sample, so a rewritten future moves the early filtered path even with the variances held fixed (flag False is true); causal=True: equal to 1e-10 relative with the variances held fixed."""
    api = StateSpaceRoutes()
    df, _ = _simulate("kalman_hedge_ratio", 120, 5)
    d2 = df.copy()
    d2.iloc[61:, 0] = 1e3
    assert api.statespace({"model": "kalman_hedge_ratio", "n": 100, "seed": 1})["causal"]["filtered"] is False
    assert api.statespace({"model": "kalman_hedge_ratio", "n": 100, "seed": 1, "q": 0.03})["causal"]["filtered"] is True
    assert api.statespace({"model": "time_varying_regression", "n": 100, "seed": 1})["causal"]["filtered"] is False
    assert api.statespace({"model": "time_varying_regression", "n": 100, "seed": 1, "q": 0.03})["causal"]["filtered"] is True
    assert np.abs(S.kalman_hedge_ratio(df["y"], df["x"])["beta"].iloc[:61] - S.kalman_hedge_ratio(d2["y"], d2["x"])["beta"].iloc[:61]).max() > 1e-2          # estimated q leaks
    for model in ("local_level", "local_linear_trend"):
        assert api.statespace({"model": model, "n": 100, "seed": 1, "causal": True})["causal"]["filtered"] is True
        assert api.statespace({"model": model, "n": 100, "seed": 1, "causal": False})["causal"]["filtered"] is False
        assert api.statespace({"model": model, "n": 100, "seed": 1})["causal"]["filtered"] is True                   # the route default is causal


@pytest.mark.parametrize("model", ["ll", "llt"])
def test_default_prior_with_fixed_variances_is_not_prefix_equal_the_causal_one_is(model, monkeypatch):
    import types
    fn = S.local_level if model == "ll" else S.local_linear_trend
    y = _series(31)
    sig = list(fn(y, causal=True).params.values())
    orig = S._fit

    def patched(series):
        def fit(build, yy, x0, n_diffuse=0, bounds=None, polish=False):
            sd = series.dropna().to_numpy(float).std()
            return types.SimpleNamespace(x=np.array([np.log(s / sd ** 2) for s in sig])), None
        return fit
    out = {}
    for causal in (True, False):
        monkeypatch.setattr(S, "_fit", patched(S._trim_edges(y)))
        base = fn(y, causal=causal)
        z = _rewrite(y, 40, "1e9", 31)
        monkeypatch.setattr(S, "_fit", patched(S._trim_edges(z)))
        alt = fn(z, causal=causal)
        a, b = base.filtered.iloc[:41].to_numpy(), alt.filtered.iloc[:41].to_numpy()
        out[causal] = float(np.nanmax(np.abs(a - b)) / np.abs(a).max())
        monkeypatch.setattr(S, "_fit", orig)
    assert out[True] < 1e-9, out                                       # measured 1e-16 (level) / 8e-12 (trend: prior amplification of variance rounding)
    assert out[False] > 1e-11, out                                      # the default prior's mean/sd move with the future (measured 5e-10..6e-3 over rewrites): the flag False is a true statement


# ------------------------------------------------------------------------------------------------ ARMA likelihood engine
@pytest.mark.parametrize("seed,ar,ma", [(9300, [.6], []), (9301, [.5, -.2], [.4]), (9302, [], [.5]), (9303, [.8], [.3]), (9304, [.3, .2, .1], [.2, -.3]), (9305, [-.5], [.6])])
def test_missing_observation_likelihood_equals_the_marginal_multivariate_normal_and_statsmodels(seed, ar, ma):
    s2 = 1.7
    r = np.random.default_rng(seed)
    e = r.standard_normal(360)
    w = lfilter(np.r_[1.0, ma], np.r_[1.0, -np.asarray(ar)], e)[300:]
    mask = np.zeros(60, bool)
    mask[r.choice(np.arange(3, 57), 10, replace=False)] = True
    mask[0] = seed % 2 == 0
    wn = w.copy()
    wn[mask] = np.nan
    ll = arma_state_space(np.array(ar), np.array(ma), s2).filter(wn).loglik
    C = toeplitz(arma_acovf(np.r_[1, -np.array(ar)], np.r_[1, np.array(ma)], nobs=60) * s2)
    o = ~mask
    assert ll == pytest.approx(multivariate_normal(mean=np.zeros(o.sum()), cov=C[np.ix_(o, o)]).logpdf(w[o]), abs=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ll == pytest.approx(SARIMAX(wn, order=(len(ar), 0, len(ma)), trend="n").loglike(np.r_[ar, ma, s2]), abs=1e-8)


@pytest.mark.parametrize("seed,phi,Phi,th,Th,s", [(9400, .5, .4, .0, .0, 4), (9401, .3, .0, .2, .5, 6), (9402, .0, .6, .4, .3, 5), (9403, .6, .3, .3, .3, 12)])
def test_multiplicative_seasonal_expansions_have_the_statsmodels_seasonal_sarimax_likelihood(seed, phi, Phi, th, Th, s):
    arp = np.convolve([1, -phi], [1] + [0] * (s - 1) + [-Phi])
    mp_ = np.convolve([1, th], [1] + [0] * (s - 1) + [Th])
    w = lfilter(mp_, arp, np.random.default_rng(seed).standard_normal(260))[60:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = SARIMAX(w, order=(1, 0, 1), seasonal_order=(1, 0, 1, s), trend="n").loglike(np.array([phi, th, Phi, Th, .9]))
    assert arma_loglik(w, -arp[1:], mp_[1:], .9) == pytest.approx(sm, abs=1e-6)


# ------------------------------------------------------------------------------------------------ dynamic factor facts
def _panel(N, T, r, seed, rho=.5):
    rng = np.random.default_rng(seed)
    F = np.zeros((T + 50, r))
    e = rng.standard_normal((T + 50, r))
    for t in range(1, T + 50):
        F[t] = rho * F[t - 1] + e[t]
    F = F[50:]
    L = rng.standard_normal((N, r))
    X = F @ L.T + rng.standard_normal((T, N))
    D = pd.DataFrame(X, index=pd.bdate_range("2004-01-05", periods=T), columns=[f"s{i}" for i in range(N)])
    D.attrs["L"] = L
    return F, D


def test_pca_factor_space_equals_an_independent_eigen_decomposition_and_the_angle_to_the_truth_shrinks_with_n_t():
    mean_angle = {}
    for NT in (40, 80, 160, 320):
        a = []
        for s in range(6):
            F, D = _panel(NT, NT, 3, 5000 + s)
            res = FA.fit_dynamic_factor(D, 3, 1)
            Z = ((D - D.mean()) / D.std()).to_numpy()
            Fo = eigh(Z @ Z.T)[1][:, -3:]                                   # eigenvectors of Z Z' (a different algorithm from the SVD used in production)
            assert np.degrees(subspace_angles(res.pca_factors.to_numpy(), Fo).max()) < 1e-8
            a.append(np.degrees(subspace_angles(F, res.pca_factors.to_numpy()).max()))
        mean_angle[NT] = float(np.mean(a))
    assert mean_angle[40] > mean_angle[80] > mean_angle[160] > mean_angle[320], mean_angle      # measured over 20 panels: 27.0, 18.9, 12.4, 8.6 degrees


def test_ic2_selects_the_planted_r_in_at_least_95_percent_of_200_replications_and_the_selection_is_invariant_to_series_scale_and_location():
    rng = np.random.default_rng(880000)
    NT, hit, same = 100, {"ic1": 0, "ic2": 0}, 0
    for rep in range(200):
        F = rng.standard_normal((NT, 3))
        X = F @ rng.standard_normal((NT, 3)).T + rng.standard_normal((NT, NT))
        D = pd.DataFrame(X, index=pd.bdate_range("2000-01-03", periods=NT))
        c = FA.bai_ng_criteria(D, 8)
        for k in hit:
            hit[k] += int(c[k].idxmin()) == 3
        if rep < 20:
            c2 = FA.bai_ng_criteria(D * rng.uniform(1e-3, 1e3, NT) + rng.uniform(-1e4, 1e4, NT), 8)
            same += all(int(c[k].idxmin()) == int(c2[k].idxmin()) for k in ("ic1", "ic2", "ic3"))
    assert hit["ic2"] / 200 >= .95 and hit["ic1"] / 200 >= .95, hit                # measured 1.0 for IC1 and IC2 at N=T=100, r=3
    assert same == 20


def test_ragged_edge_and_missing_at_random_losses_are_within_the_documented_bounds_and_the_nowcast_is_causal_given_the_fitted_model():
    angs, corr = [], []
    for s in range(6):
        F, D = _panel(60, 200, 3, 9100 + s)
        mask = np.random.default_rng(s).random(D.shape) < .1
        fm, fd = FA.fit_dynamic_factor(D.mask(mask), 3, 1), FA.fit_dynamic_factor(D, 3, 1)
        angs.append(np.degrees(subspace_angles(fd.smoothed_factors.to_numpy(), fm.smoothed_factors.to_numpy()).max()))
        corr.append(np.corrcoef(fm.common_component().to_numpy()[mask], (F @ D.attrs['L'].T)[mask])[0, 1])
    assert max(angs) < 8.0 and min(corr) > 0.9, (angs, corr)                          # documented loss (dossier): within 8 degrees, correlation > 0.9; measured max 4.2 degrees, min 0.979
    F, D = _panel(40, 120, 2, 8000)
    M = D.copy()
    M.iloc[-3:, 0] = np.nan
    res = FA.fit_dynamic_factor(M, 2, 1)
    Z = ((M - res.mean) / res.std).to_numpy()
    base = res.model.filter(Z)
    for cut, kind in itertools.product([20, 50, 80, 110], KINDS):
        Z2 = Z.copy()
        m = len(Z2) - cut - 1
        Z2[cut + 1:] = np.random.default_rng(cut).normal(0, 50, (m, Z.shape[1])) if kind == "noise" else (1e9 if kind == "1e9" else (Z2[cut] if kind == "const" else np.nan))
        f2 = res.model.filter(Z2)
        assert np.array_equal(base.filtered_state[:cut + 1], f2.filtered_state[:cut + 1], equal_nan=True) and np.array_equal(base.filtered_cov[:cut + 1], f2.filtered_cov[:cut + 1], equal_nan=True)
    nc = FA.nowcast(res, "s0", M)
    assert (nc.iloc[:-3] == M["s0"].iloc[:-3]).all() and nc.iloc[-3:].notna().all()
