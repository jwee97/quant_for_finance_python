"""Linear-Gaussian state-space models and the Kalman filter, written from the recursions.

Model (Durbin & Koopman 2012)::

    y_t     = Z_t a_t + d_t + eps_t,       eps_t ~ N(0, H_t)         observation
    a_{t+1} = T a_t + c + R eta_t,         eta_t ~ N(0, Q)            state

``kalman_filter`` returns the one-step-ahead predictions, the FILTERED states (which use data up to ``t`` only, so they can be traded), the innovations and
the exact Gaussian log-likelihood; missing observations (NaN) simply skip the update. ``kalman_smoother`` (Rauch-Tung-Striebel) uses the whole sample and is for
description only. Unknown variances are estimated by maximum likelihood.

Ready-made models:

* ``local_level`` / ``local_linear_trend``: a stochastic level (and slope). The filtered slope is a smooth, adaptive trend signal; the signal-to-noise ratio ``q``
  sets how quickly it adapts and is estimated from the data rather than chosen as a window length.
* ``time_varying_regression``: ``y_t = x_t' beta_t + e_t`` with ``beta`` a random walk: a rolling beta that needs no window.
* ``kalman_hedge_ratio``: the time-varying hedge ratio and spread of a pairs trade (Elliott, van der Hoek & Malcolm 2005).

Initialisation: stationary states use the unconditional covariance (``solve_discrete_lyapunov``); non-stationary states use a large diagonal ``P0`` (approximate
diffuse), and the first ``n_diffuse`` innovations are dropped from the likelihood.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

from dataclasses import dataclass

import numpy as np
import pandas as pd
from .validate import check_time_index
from scipy import linalg, optimize


@dataclass
class FilterResult:
    loglik: float
    predicted_state: np.ndarray       # a_{t|t-1}, shape (n, k)
    predicted_cov: np.ndarray         # P_{t|t-1}, shape (n, k, k)
    filtered_state: np.ndarray        # a_{t|t}
    filtered_cov: np.ndarray          # P_{t|t}
    innovations: np.ndarray           # v_t, shape (n, p)
    innovation_var: np.ndarray        # F_t, shape (n, p, p)
    n_obs_used: int


class StateSpace:
    """``Z`` may be ``(p, k)`` or ``(n, p, k)`` (time-varying); ``H`` is ``(p, p)`` or ``(n, p, p)``."""

    def __init__(self, T, Z, H, Q, R=None, c=None, d=None, a0=None, P0=None):
        self.T = np.atleast_2d(np.asarray(T, dtype=float))
        self.Z = np.asarray(Z, dtype=float)
        self.H = np.asarray(H, dtype=float)
        self.Q = np.atleast_2d(np.asarray(Q, dtype=float))
        k = self.T.shape[0]
        self.R = np.eye(k) if R is None else np.atleast_2d(np.asarray(R, dtype=float))
        self.c = np.zeros(k) if c is None else np.asarray(c, dtype=float)
        self.d = d
        self.a0 = np.zeros(k) if a0 is None else np.asarray(a0, dtype=float)
        self.P0 = P0
        self.k = k

    def _initial_cov(self) -> np.ndarray:
        if self.P0 is not None:
            return np.atleast_2d(np.asarray(self.P0, dtype=float))
        RQR = self.R @ self.Q @ self.R.T
        if np.max(np.abs(np.linalg.eigvals(self.T))) < 1.0 - 1e-9:
            return linalg.solve_discrete_lyapunov(self.T, RQR)
        return np.eye(self.k) * 1e7

    def filter(self, y, n_diffuse: int = 0) -> FilterResult:
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        n, p = y.shape
        k = self.k
        a, P = self.a0.copy(), self._initial_cov()
        pa, pP = np.empty((n, k)), np.empty((n, k, k))
        fa, fP = np.empty((n, k)), np.empty((n, k, k))
        vs, Fs = np.full((n, p), np.nan), np.full((n, p, p), np.nan)
        ll, used = 0.0, 0
        RQR = self.R @ self.Q @ self.R.T
        for t in range(n):
            Zt = self.Z[t] if self.Z.ndim == 3 else self.Z
            Zt = np.atleast_2d(Zt)
            Ht = self.H[t] if self.H.ndim == 3 else np.atleast_2d(self.H)
            dt = np.zeros(p) if self.d is None else np.asarray(self.d if np.ndim(self.d) == 1 else np.asarray(self.d)[t], dtype=float)
            pa[t], pP[t] = a, P
            obs = np.isfinite(y[t])
            if obs.all():
                v = y[t] - Zt @ a - dt
                F = Zt @ P @ Zt.T + Ht
                K = P @ Zt.T @ np.linalg.inv(F)
                a_f = a + K @ v
                IKZ = np.eye(k) - K @ Zt
                P_f = IKZ @ P @ IKZ.T + K @ Ht @ K.T                                   # Joseph form: positive semi-definite to rounding even when P is huge (no P - K Z P cancellation)
                vs[t], Fs[t] = v, F
                if t >= n_diffuse:
                    sign, logdet = np.linalg.slogdet(F)
                    ll += -0.5 * (p * np.log(2 * np.pi) + logdet + v @ np.linalg.solve(F, v))
                    used += 1
            elif obs.any():
                idx = np.flatnonzero(obs)
                Zo, Ho, yo, do = Zt[idx], Ht[np.ix_(idx, idx)], y[t][idx], dt[idx]
                v = yo - Zo @ a - do
                F = Zo @ P @ Zo.T + Ho
                K = P @ Zo.T @ np.linalg.inv(F)
                a_f = a + K @ v
                IKZ = np.eye(k) - K @ Zo
                P_f = IKZ @ P @ IKZ.T + K @ Ho @ K.T
                if t >= n_diffuse:
                    ll += -0.5 * (len(idx) * np.log(2 * np.pi) + np.linalg.slogdet(F)[1] + v @ np.linalg.solve(F, v))
                    used += 1
            else:
                a_f, P_f = a, P
            P_f = 0.5 * (P_f + P_f.T)
            fa[t], fP[t] = a_f, P_f
            a = self.T @ a_f + self.c
            P = self.T @ P_f @ self.T.T + RQR
        return FilterResult(float(ll), pa, pP, fa, fP, vs, Fs, used)

    def smooth(self, y, n_diffuse: int = 0) -> dict:
        """State smoother using ALL the data (not causal), by the Durbin-Koopman backward recursion for ``r_t`` and ``N_t`` (Durbin & Koopman 2012, section 4.4).

        ``r_{t-1} = Z' F^-1 v_t + L_t' r_t`` and ``N_{t-1} = Z' F^-1 Z + L_t' N_t L_t`` with ``L_t = T (I - K_t Z_t)``; a missing observation sets ``L_t = T`` and drops the update term.
        The smoothed state is ``a_t + P_t r_{t-1}`` and its covariance ``P_t - P_t N_{t-1} P_t`` (``a_t``, ``P_t`` the one-step PREDICTED moments).  Only the innovation
        covariance ``F_t`` is inverted: the Rauch-Tung-Striebel form needs the inverse of the one-step predicted state covariance, which is singular for ARMA models of state
        dimension >= 2 and was inexact with interior gaps, so it is not used.
        """
        f = self.filter(y, n_diffuse)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        n, p = y.shape
        k = self.k
        r, N = np.zeros(k), np.zeros((k, k))
        sa, sP = np.empty((n, k)), np.empty((n, k, k))
        for t in range(n - 1, -1, -1):
            a, P = f.predicted_state[t], f.predicted_cov[t]
            obs = np.isfinite(y[t])
            if obs.any():
                Zt = np.atleast_2d(self.Z[t] if self.Z.ndim == 3 else self.Z)
                Ht = self.H[t] if self.H.ndim == 3 else np.atleast_2d(self.H)
                dt = np.zeros(p) if self.d is None else np.asarray(self.d if np.ndim(self.d) == 1 else np.asarray(self.d)[t], dtype=float)
                idx = np.flatnonzero(obs)
                Zo, Ho = Zt[idx], Ht[np.ix_(idx, idx)]
                v = y[t][idx] - Zo @ a - dt[idx]
                F = Zo @ P @ Zo.T + Ho
                Fi_Z = np.linalg.solve(F, Zo)                                                   # F^-1 Z
                Fi_v = np.linalg.solve(F, v)
                L = self.T - self.T @ P @ Zo.T @ Fi_Z
                r_prev = Zo.T @ Fi_v + L.T @ r
                N_prev = Zo.T @ Fi_Z + L.T @ N @ L
            else:
                r_prev = self.T.T @ r
                N_prev = self.T.T @ N @ self.T
            sa[t] = a + P @ r_prev
            V = P - P @ N_prev @ P
            sP[t] = 0.5 * (V + V.T)
            r, N = r_prev, 0.5 * (N_prev + N_prev.T)
        return {"smoothed_state": sa, "smoothed_cov": sP, "filter": f}

    @checked_counts(positive=('steps',), whole=('steps',))
    def forecast(self, filter_result: FilterResult, steps: int) -> dict:
        """Forecast the state and the observation ``steps`` ahead from the last filtered state (time-invariant ``Z``)."""
        a, P = filter_result.filtered_state[-1], filter_result.filtered_cov[-1]
        RQR = self.R @ self.Q @ self.R.T
        Z = np.atleast_2d(self.Z[-1] if self.Z.ndim == 3 else self.Z)
        H = np.atleast_2d(self.H[-1] if self.H.ndim == 3 else self.H)
        means, variances = [], []
        for _ in range(steps):
            a = self.T @ a + self.c
            P = self.T @ P @ self.T.T + RQR
            means.append(Z @ a + (0 if self.d is None else np.asarray(self.d)))
            variances.append(Z @ P @ Z.T + H)
        return {"mean": np.array(means).squeeze(), "var": np.array(variances).squeeze()}


# ---------------------------------------------------------------------------------------------------------------------- models
_LOGPAR_LIMIT = 30.0


def _fit(builder, y, x0, n_diffuse=0, bounds=None, polish=False):
    """Maximum likelihood by L-BFGS-B. ``polish=True`` finishes the default L-BFGS-B run with a derivative-free Nelder-Mead pass: the likelihood of a local level / trend model has a flat ridge in
    (sigma_eps^2, sigma_eta^2) and the finite-difference gradient of L-BFGS-B reads float64 noise there, so the default stops early and the estimates depend on the rounding of the data."""
    y = np.asarray(y, dtype=float)
    clip = lambda th: np.clip(np.asarray(th, dtype=float), -_LOGPAR_LIMIT, _LOGPAR_LIMIT)       # log-variances beyond e^{+-30} are numerically meaningless; clipping stops exp() overflowing while a line search probes

    def nll(theta):
        try:
            return -builder(clip(theta)).filter(y, n_diffuse).loglik
        except np.linalg.LinAlgError:
            return 1e12

    if polish:
        res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
        nm = optimize.minimize(nll, res.x, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-11, "maxiter": 120, "maxfev": 120})
        if nm.fun <= res.fun:
            res = nm
    else:
        res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
    res.x = clip(res.x)
    return res, builder(res.x)


def _trim_edges(y: pd.Series) -> pd.Series:
    """Drop leading and trailing missing values only. Interior missing values stay on the time axis and are marginalised by the filter (the update step is skipped),
    so the likelihood, filtered and smoothed frames cover every date between the first and the last observation."""
    ok = y.notna().to_numpy()
    if not ok.any():
        raise ValueError("series has no observed value")
    first, last = int(np.argmax(ok)), len(ok) - 1 - int(np.argmax(ok[::-1]))
    return y.iloc[first:last + 1].astype(float)


@dataclass
class UCResult:
    params: dict
    loglik: float
    model: StateSpace
    filtered: pd.DataFrame
    smoothed: pd.DataFrame
    signal_to_noise: dict
    index: pd.Index

    def forecast(self, steps: int) -> np.ndarray:
        f = self.model.filter(self._y)
        return self.model.forecast(f, steps)["mean"]


_KAPPA = 1e7                                                                       # diffuse prior variance in UNITS of the data variance


def _scale_of(yv: pd.Series, name: str) -> tuple[float, float]:
    """Centre and scale of the observed values. The level prior is N(mean, kappa * sd^2): centred on the sample mean, proportional to the squared units of ``y``, so the filter is invariant to rescaling and to shifting ``y``."""
    obs = yv.dropna().to_numpy(float)
    if len(obs) < 4:
        raise ValueError(f"{name} needs at least 4 observed values")
    sd = float(obs.std())
    if not np.isfinite(sd) or sd <= 0.0 or sd <= 1e-12 * max(1.0, abs(float(obs.mean()))):
        raise ValueError(f"{name} is constant (or numerically constant): a local level / trend model is not identified")
    return float(obs.mean()), sd


def _structural_fit(yv: pd.Series, k: int, build_unit, build_final, x0, names):
    """Maximum likelihood on the standardised series ``(y - mean) / sd`` (unit scale), then the model is rebuilt in the units of ``y`` with variances multiplied by ``sd^2``, the
    initial level at the sample mean and the diffuse prior ``kappa * sd^2``; the reported likelihood, filtered and smoothed states are computed on ``y`` itself.
    The first ``k`` TIME STEPS are excluded from the likelihood (the statsmodels ``loglikelihood_burn`` convention), not the first ``k`` observations."""
    mu, sd = _scale_of(yv, "y")
    y = yv.to_numpy(float)
    try:
        res, _ = _fit(build_unit, (y - mu) / sd, x0, n_diffuse=k, polish=True)
        m = build_final(res.x, mu, sd)
        f = m.filter(y, k)
        sm = m.smooth(y, k)
    except np.linalg.LinAlgError as e:
        raise ValueError(f"state-space fit failed numerically: {e}") from e
    return res, m, f, sm, sd


def local_level(y: pd.Series, causal: bool = False) -> UCResult:
    """Local level model ``y_t = mu_t + eps_t``, ``mu_{t+1} = mu_t + eta_t``. Estimates ``sigma_eps^2`` and ``sigma_eta^2`` by ML (L-BFGS-B polished by Nelder-Mead); the filtered level is an adaptive
    exponential smoother whose smoothing constant is implied by ``q = sigma_eta^2 / sigma_eps^2``.

    Initialisation, default (``causal=False``, Wave 4x): ``mu_0 ~ N(mean(y), 1e7 sd(y)^2)`` with the mean and sd of the WHOLE sample, so the filter sees the centred series. Under a shift of ``y`` the
    innovations, ``F_t`` and the log-likelihood AS FUNCTIONS OF THE PARAMETERS are invariant (up to the rounding of ``y - mean``) and the levels move by the shift; the FITTED variances agree to the
    optimiser tolerance, not exactly (flat likelihood ridge; measured in tests/test_ts_wave4z_causal_prior.py). Under a rescaling by ``c`` the levels and variances rescale and the log-likelihood moves
    by ``-n_used log c``. Because the prior mean and scale use the whole sample, filtered levels at early dates depend (at the 1e-7 prior weight) on later data.

    ``causal=True``: ``mu_0 ~ N(y_first, 1e7 sigma_eps^2)``: the prior mean is the FIRST observation and the prior variance is in units of the observation variance, so the prior carries no
    whole-sample moment: given the fitted variances the filtered path at ``t`` depends on ``y_1..y_t`` only (bitwise prefix-equal), it is equivariant under shift and scale, and the ratio P0/H is
    1e7 at any mean/sd. Likelihood: the diffuse prior makes the prior mean irrelevant to O(1e-7), so it equals the default's (and the exact diffuse one) to that order; the first time step is excluded in both.
    The variances themselves are still ML estimates on the whole sample (a hyper-parameter leak; refit on a prefix for a point-in-time series).

    The first time step is excluded from the likelihood. Interior missing values are marginalised, edge ones trimmed; a constant series raises ``ValueError``."""
    check_time_index(y, "y")
    yv = _trim_edges(y)
    mu, sd = _scale_of(yv, "y")
    v = float(((yv.dropna() - mu) / sd).var())
    z0 = float((yv.iloc[0] - mu) / sd)

    def unit(th):
        if causal:
            return StateSpace([[1.0]], [[1.0]], [[np.exp(th[0])]], [[np.exp(th[1])]], a0=[z0], P0=[[_KAPPA * np.exp(th[0])]])
        return StateSpace([[1.0]], [[1.0]], [[np.exp(th[0])]], [[np.exp(th[1])]], P0=[[_KAPPA]])

    def final(th, mu_, sd_):
        if causal:
            return StateSpace([[1.0]], [[1.0]], [[np.exp(th[0]) * sd_ ** 2]], [[np.exp(th[1]) * sd_ ** 2]], a0=[float(yv.iloc[0])], P0=[[_KAPPA * np.exp(th[0]) * sd_ ** 2]])
        return StateSpace([[1.0]], [[1.0]], [[np.exp(th[0]) * sd_ ** 2]], [[np.exp(th[1]) * sd_ ** 2]], a0=[mu_], P0=[[_KAPPA * sd_ ** 2]])

    res, m, f, s, sd = _structural_fit(yv, 1, unit, final, [np.log(v * 0.5), np.log(v * 0.1)], ["level"])
    out = UCResult({"sigma2_eps": float(np.exp(res.x[0]) * sd ** 2), "sigma2_eta": float(np.exp(res.x[1]) * sd ** 2)}, f.loglik, m,
                   pd.DataFrame({"level": f.filtered_state[:, 0]}, index=yv.index), pd.DataFrame({"level": s["smoothed_state"][:, 0]}, index=yv.index),
                   {"q": float(np.exp(res.x[1] - res.x[0]))}, yv.index)
    out._y = yv.to_numpy()
    out.causal = bool(causal)
    return out


def local_linear_trend(y: pd.Series, causal: bool = False) -> UCResult:
    """Local linear trend: level ``mu_t`` and slope ``beta_t``, both random walks. ``filtered['slope']`` is a causal trend estimate in units of ``y`` per step.
    Initialisation as in :func:`local_level` (level prior ``N(mean, 1e7 sd^2)``, slope prior ``N(0, 1e7 sd^2)``; shift- and scale-invariant as there); the first two time steps are excluded
    from the likelihood. A constant series raises ``ValueError``. ``causal=True`` as in :func:`local_level` (level prior ``N(y_first, 1e7 sigma_eps^2)``, slope prior ``N(0, 1e7 sigma_eps^2)``)."""
    check_time_index(y, "y")
    yv = _trim_edges(y)
    mu, sd = _scale_of(yv, "y")
    z0 = float((yv.iloc[0] - mu) / sd)
    v = float((((yv.dropna() - mu) / sd).diff()).var())
    if not np.isfinite(v) or v <= 0:
        raise ValueError("y has no variation in its first differences: a local linear trend is not identified")
    T = [[1.0, 1.0], [0.0, 1.0]]

    def unit(th):
        if causal:
            return StateSpace(T, [[1.0, 0.0]], [[np.exp(th[0])]], np.diag([np.exp(th[1]), np.exp(th[2])]), a0=[z0, 0.0], P0=np.eye(2) * _KAPPA * np.exp(th[0]))
        return StateSpace(T, [[1.0, 0.0]], [[np.exp(th[0])]], np.diag([np.exp(th[1]), np.exp(th[2])]), P0=np.eye(2) * _KAPPA)

    def final(th, mu_, sd_):
        if causal:
            return StateSpace(T, [[1.0, 0.0]], [[np.exp(th[0]) * sd_ ** 2]], np.diag([np.exp(th[1]), np.exp(th[2])]) * sd_ ** 2, a0=[float(yv.iloc[0]), 0.0], P0=np.eye(2) * _KAPPA * np.exp(th[0]) * sd_ ** 2)
        return StateSpace(T, [[1.0, 0.0]], [[np.exp(th[0]) * sd_ ** 2]], np.diag([np.exp(th[1]), np.exp(th[2])]) * sd_ ** 2, a0=[mu_, 0.0], P0=np.diag([_KAPPA * sd_ ** 2, _KAPPA * sd_ ** 2]))

    res, m, f, s, sd = _structural_fit(yv, 2, unit, final, [np.log(v * 0.5), np.log(v * 0.1), np.log(v * 0.001)], ["level", "slope"])
    out = UCResult({"sigma2_eps": float(np.exp(res.x[0]) * sd ** 2), "sigma2_level": float(np.exp(res.x[1]) * sd ** 2), "sigma2_slope": float(np.exp(res.x[2]) * sd ** 2)}, f.loglik, m,
                   pd.DataFrame(f.filtered_state, index=yv.index, columns=["level", "slope"]), pd.DataFrame(s["smoothed_state"], index=yv.index, columns=["level", "slope"]),
                   {"q_level": float(np.exp(res.x[1] - res.x[0])), "q_slope": float(np.exp(res.x[2] - res.x[0]))}, yv.index)
    out._y = yv.to_numpy()
    out.causal = bool(causal)
    return out


def _filtered_sd(cov: np.ndarray) -> np.ndarray:
    """Square roots of the diagonals of the filtered covariances. The Joseph-form update keeps them non-negative to rounding; a tiny negative value is clipped to 0, a materially negative one is a typed
    error (never a NaN standard deviation)."""
    d = np.einsum("tii->ti", cov)
    floor = -1e-9 * (np.nanmax(np.abs(d)) if d.size else 0.0)
    if not np.all(np.isfinite(d)) or (d < floor).any():
        raise ValueError("the filtered covariance lost positive semi-definiteness (non-finite or negative variance): the data are too extreme for this filter")
    return np.sqrt(np.maximum(d, 0.0))


def time_varying_regression(y: pd.Series, X: pd.DataFrame, q: float | None = None, add_constant: bool = True, fit_q: bool = True, causal_init: bool = False) -> dict:
    """``y_t = x_t' beta_t + e_t``, ``beta_{t+1} = beta_t + eta_t`` with ``Q = q^2 sigma_e^2 I`` (one signal-to-noise ratio for all coefficients).

    ``q`` is estimated by ML when ``fit_q`` (or fixed at the given value). Returns the FILTERED coefficients (causal, using data to ``t``), the smoothed ones and the
    one-step-ahead prediction errors ``v_t`` (standardised, which should be white if the model is right). Because ``beta_t`` at date ``t`` multiplies ``x_t`` already
    known at ``t - 1`` in a forecasting regression, pass lagged regressors if the coefficient is to predict the next return.

    Causality. With ``causal_init=False`` (default, unchanged) the observation variance and the prior covariance ``P0`` are computed from the WHOLE sample (OLS residual variance,
    variance of the regressors), so even with ``q`` fixed the filtered coefficients at date ``t`` depend slightly on later data. With ``causal_init=True`` the prior is
    ``P0 = 1e6 * sigma_e^2 * I`` (a fixed diffuse prior in units of the observation variance, independent of the data) and, when ``q`` is fixed, the filtered coefficients
    do not depend on the observation variance at all, so they depend on data up to ``t`` only (exactly causal). The observation variance reported then is the full-sample mean of the
    scaled squared innovations (a summary, not used by the filter); ``filtered_std`` is scaled by the EXPANDING version of it (innovations before ``t`` plus one pseudo-observation of 1), so it is causal as well, and the standardised errors use an EXPANDING estimate of it from the innovations before ``t``
    (NaN until ``k + 5`` innovations exist). When ``q`` is estimated (``fit_q``), the ML estimates of ``q`` and ``sigma_e^2`` use the whole sample: a hyper-parameter leak that
    only a refit on the prefix removes (see :func:`refit_on_prefix`).
    """
    check_time_index(y, "y")
    check_time_index(X, "X")
    frame = pd.concat([y.rename("__y__"), X], axis=1)
    complete = frame.notna().all(axis=1).to_numpy()
    if not complete.any():
        raise ValueError("no date has both y and every regressor observed")
    first, last = int(np.argmax(complete)), len(complete) - 1 - int(np.argmax(complete[::-1]))
    frame = frame.iloc[first:last + 1]                                             # edges trimmed; interior gaps are marginalised, not compressed
    miss = ~frame.notna().all(axis=1).to_numpy()
    yv = frame["__y__"].to_numpy(float).copy()
    yv[miss] = np.nan                                                              # a missing regressor makes the date unobserved
    Xv = np.nan_to_num(frame[list(X.columns)].to_numpy(float), nan=0.0)
    obs = ~miss
    names = list(X.columns)
    if add_constant:
        Xv = np.column_stack([np.ones(len(Xv)), Xv])
        names = ["const"] + names
    n, k = Xv.shape
    Z = Xv[:, None, :]
    if obs.sum() < k + 3:
        raise ValueError("too few complete observations for the regression")
    s2 = float(np.var(yv[obs] - Xv[obs] @ np.linalg.lstsq(Xv[obs], yv[obs], rcond=None)[0]))
    if causal_init and not (q is None or fit_q):
        fixed_q = float(q)
        m = StateSpace(np.eye(k), Z, [[1.0]], np.eye(k) * fixed_q ** 2, P0=np.eye(k) * 1e6)       # observation variance 1: the filtered state does not depend on it
        f = m.filter(yv, k)
        sm = m.smooth(yv, k)
        v, F = f.innovations[:, 0], f.innovation_var[:, 0, 0]
        ok = np.isfinite(v)
        ratio = np.where(ok, v ** 2 / np.where(ok, F, 1.0), 0.0)
        cum, cnt = np.cumsum(ratio), np.cumsum(ok)
        prev_cum, prev_cnt = np.r_[0.0, cum[:-1]], np.r_[0, cnt[:-1]]
        se2_t = np.where(prev_cnt >= k + 5, prev_cum / np.maximum(prev_cnt, 1), np.nan)
        z = v / np.sqrt(F * se2_t)
        idx = frame.index
        se2 = float(ratio[ok][k:].mean()) if ok.sum() > k else float("nan")
        scale_t = np.sqrt((prev_cum + 1.0) / (prev_cnt + 1.0))                  # CAUSAL scale: expanding mean of the scaled squared innovations before t, with one pseudo-observation of 1 (the filter's own unit), so it is defined at every date
        return {"filtered": pd.DataFrame(f.filtered_state, index=idx, columns=names), "smoothed": pd.DataFrame(sm["smoothed_state"], index=idx, columns=names),
                "standardised_errors": pd.Series(z, index=idx), "sigma2": se2, "q": fixed_q, "loglik": f.loglik, "causal_init": True,
                "filtered_std": pd.DataFrame(_filtered_sd(f.filtered_cov) * scale_t[:, None], index=idx, columns=names)}

    def build(th):
        se2, qq = np.exp(th[0]), np.exp(th[1]) if q is None or fit_q else q
        P0 = np.eye(k) * 1e6 * se2 if causal_init else np.eye(k) * 1e3 * max(s2, 1e-12) / max(Xv[obs].var(axis=0).mean(), 1e-12)
        return StateSpace(np.eye(k), Z, [[se2]], np.eye(k) * se2 * qq ** 2, P0=P0)

    x0 = [np.log(s2), np.log(q if q else 0.05)]
    if fit_q or q is None:
        res, m = _fit(build, yv, x0, n_diffuse=k)
        se2, qq = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
    else:
        m = build(x0)
        se2, qq = s2, q
    f = m.filter(yv, k)
    sm = m.smooth(yv, k)
    idx = frame.index
    return {"filtered": pd.DataFrame(f.filtered_state, index=idx, columns=names), "smoothed": pd.DataFrame(sm["smoothed_state"], index=idx, columns=names),
            "standardised_errors": pd.Series(f.innovations[:, 0] / np.sqrt(f.innovation_var[:, 0, 0]), index=idx), "sigma2": se2, "q": qq, "loglik": f.loglik, "causal_init": bool(causal_init),
            "filtered_std": pd.DataFrame(_filtered_sd(f.filtered_cov), index=idx, columns=names)}


def kalman_hedge_ratio(y: pd.Series, x: pd.Series, q: float | None = None) -> dict:
    """Time-varying hedge ratio of ``y`` on ``x`` (with an intercept): returns ``beta`` (filtered), the ``spread = y - alpha_t - beta_t x`` computed
    from the PREVIOUS date's coefficients (the spread you could have known at the time) and its standardised version.

    What is and is not causal. With ``q`` supplied the filtered ``alpha``/``beta`` at date ``t`` depend on data up to ``t`` only (fixed diffuse prior, no full-sample
    moments; ``time_varying_regression(causal_init=True)``). With ``q=None`` the signal-to-noise ratio ``q`` and the observation variance are estimated by maximum likelihood on
    the WHOLE sample, a hyper-parameter leak: the past coefficients then move when future data change. A point-in-time series must refit at each origin: use
    :func:`refit_on_prefix`. ``zscore`` is the one-step innovation scaled by an expanding variance estimate when ``q`` is supplied (NaN early) and by the ML variance otherwise."""
    check_time_index(y, "y")
    check_time_index(x, "x")
    res = time_varying_regression(y, x.to_frame("x"), q=q, fit_q=q is None, causal_init=True)
    f = res["filtered"]
    yy, xx = y.reindex(f.index), x.reindex(f.index)
    prev = f.shift(1)
    spread = yy - prev["const"] - prev["x"] * xx
    z = res["standardised_errors"]
    return {"beta": f["x"], "alpha": f["const"], "spread": spread, "zscore": z, "q": res["q"], "sigma2": res["sigma2"], "causal_given_q": True}


def refit_on_prefix(y: pd.Series, x: pd.Series, origins, q: float | None = None) -> pd.DataFrame:
    """Point-in-time hedge ratio: at every origin in ``origins`` (index labels) refit :func:`kalman_hedge_ratio` on the data up to and including that origin and keep the LAST
    filtered ``beta`` and ``alpha``. With ``q=None`` the hyper-parameters are re-estimated on each prefix, so nothing after the origin influences the row. Cost: one ML fit per origin."""
    check_time_index(y, "y")
    check_time_index(x, "x")
    rows = {}
    for o in origins:
        h = kalman_hedge_ratio(y.loc[:o], x.loc[:o], q=q)
        rows[o] = {"beta": float(h["beta"].iloc[-1]), "alpha": float(h["alpha"].iloc[-1]), "q": float(h["q"])}
    return pd.DataFrame.from_dict(rows, orient="index")
