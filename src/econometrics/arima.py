"""ARMA / ARIMA models by exact Gaussian maximum likelihood through the Kalman filter.

``y_t - mu = sum_i phi_i (y_{t-i} - mu) + e_t + sum_j theta_j e_{t-j}``, ``e ~ N(0, sigma^2)``, written in the Harvey state-space form and evaluated with the
filter in ``statespace``. Parameters are optimised in an unconstrained space: the autoregressive and moving-average coefficients are mapped from partial
autocorrelations through ``tanh`` (Jones 1980; Monahan 1984), so every candidate is stationary and invertible.

* ``fit_arima(y, order=(p, d, q))`` differences ``d`` times (pure differencing: the forecast is integrated back to levels).
* ``select_arima`` searches a grid and ranks by AIC / BIC (BIC is the better guard against over-fitting daily financial data).
* ``rolling_forecasts`` refits on an expanding (or rolling) window and forecasts one step ahead, using only past data at each origin.
* ``ar_ols`` / ``yule_walker`` are the simple AR(p) estimators; ``ljung_box`` on the residuals tests whether any linear structure is left.

Daily returns are close to white noise: expect the selected order to be (0, 0, 0) and any out-of-sample R^2 to be about zero. The module exists so that this
is a measured conclusion, and so that the same machinery works on spreads, yields and volatility series where AR structure is real.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, signal, stats as sps

from ..stats.timeseries import ljung_box
from .statespace import StateSpace
from .validate import check_time_index, refuse_interior_gaps


def pacf_to_ar(pacf: np.ndarray) -> np.ndarray:
    """Durbin-Levinson map from partial autocorrelations in (-1, 1) to stationary AR coefficients."""
    phi = np.zeros(0)
    for k, r in enumerate(pacf, start=1):
        new = np.empty(k)
        new[: k - 1] = phi - r * phi[::-1]
        new[k - 1] = r
        phi = new
    return phi


def ar_to_pacf(phi: np.ndarray) -> np.ndarray:
    """Inverse of ``pacf_to_ar`` (the reverse Durbin-Levinson recursion)."""
    phi = np.array(phi, dtype=float)
    out = np.zeros(len(phi))
    for k in range(len(phi), 0, -1):
        out[k - 1] = phi[k - 1]
        if k > 1:
            phi = (phi[: k - 1] + out[k - 1] * phi[: k - 1][::-1]) / (1.0 - out[k - 1] ** 2)
    return out


def _unpack(theta, p, q, mean):
    i = 0
    mu = theta[i] if mean else 0.0
    i += int(mean)
    ar = pacf_to_ar(np.tanh(theta[i: i + p])) if p else np.zeros(0)
    i += p
    ma = -pacf_to_ar(np.tanh(theta[i: i + q])) if q else np.zeros(0)     # invertible MA(q): the AR map of the negated polynomial
    i += q
    return mu, ar, ma, float(np.exp(theta[i]))


def arma_state_space(ar: np.ndarray, ma: np.ndarray, sigma2: float) -> StateSpace:
    """Harvey representation: state dimension ``r = max(p, q + 1)``, ``y_t = a_{1,t}``, innovation loading ``(1, theta_1, ..., theta_{r-1})``."""
    p, q = len(ar), len(ma)
    r = max(p, q + 1)
    T = np.zeros((r, r))
    T[: p, 0] = ar
    if r > 1:
        T[:-1, 1:] += np.eye(r - 1)
    R = np.zeros((r, 1))
    R[0, 0] = 1.0
    R[1: q + 1, 0] = ma
    Z = np.zeros((1, r))
    Z[0, 0] = 1.0
    return StateSpace(T, Z, [[0.0]], [[sigma2]], R=R)


def arma_loglik(w: np.ndarray, ar: np.ndarray, ma: np.ndarray, sigma2: float, tol: float = 1e-11) -> float:
    """Exact Gaussian log-likelihood of a zero-mean ARMA series, fast.

    The Kalman filter is run step by step until the prediction variance has reached its steady state ``sigma2`` for ``q + 1`` consecutive steps (geometrically fast
    for an invertible process); from there the innovations ARE the ARMA innovations and are computed for the rest of the sample in one vectorised recursion
    (``scipy.signal.lfilter``), seeded with the filter's own last innovations. Identical to the full filter to rounding error (checked in the tests).
    """
    p, q = len(ar), len(ma)
    model = arma_state_space(ar, ma, sigma2)
    T, R = model.T, model.R
    RQR = sigma2 * (R @ R.T)
    a = np.zeros(T.shape[0])
    P = model._initial_cov()
    n = len(w)
    ll = 0.0
    run = 0
    v_hist = []
    t = 0
    while t < n:
        F = P[0, 0]
        v = w[t] - a[0]
        K = P[:, 0] / F
        ll -= 0.5 * (np.log(2 * np.pi) + np.log(F) + v * v / F)
        v_hist.append(v)
        a = T @ (a + K * v)
        P = T @ (P - np.outer(K, P[0])) @ T.T + RQR
        t += 1
        run = run + 1 if abs(F - sigma2) < tol * sigma2 else 0
        if run > q and t >= max(p, q) + 1 and t < n:
            b_ = np.r_[1.0, -ar]
            a_ = np.r_[1.0, ma]
            zi = signal.lfiltic(b_, a_, y=v_hist[::-1][: max(len(a_) - 1, 1)], x=list(w[:t][::-1][: max(len(b_) - 1, 1)]))
            e, _ = signal.lfilter(b_, a_, w[t:], zi=zi)
            ll += -0.5 * (len(e) * np.log(2 * np.pi * sigma2) + float(e @ e) / sigma2)
            return float(ll)
    return float(ll)


@dataclass
class ARIMAResult:
    order: tuple
    mean: float
    ar: np.ndarray
    ma: np.ndarray
    sigma2: float
    loglik: float
    aic: float
    bic: float
    nobs: int
    residuals: pd.Series
    fitted: pd.Series
    _y: pd.Series
    _model: StateSpace
    fit_info: dict | None = None            # which start won, convergence of the last polish, evaluation counts (Wave 4aa)

    @checked_counts(positive=('steps',), whole=('steps',))
    def forecast(self, steps: int = 1, alpha: float = 0.05) -> pd.DataFrame:
        """Point forecasts and ``1 - alpha`` intervals. For ``d > 0`` the differenced forecast is integrated and the variance accumulates through the MA(infinity) weights."""
        p, d, q = self.order
        w = self._y.to_numpy()
        for _ in range(d):
            w = np.diff(w)
        filt = self._model.filter(w - self.mean)
        fc = self._model.forecast(filt, steps)
        mean = np.atleast_1d(fc["mean"]) + self.mean
        var = np.atleast_1d(fc["var"]).astype(float)
        if d == 0:
            m, v = mean, var
        else:
            psi = self.psi_weights(steps)
            last = self._y.to_numpy()[-d:]
            m = mean.copy()
            # integrate d times
            levels = [self._y.to_numpy()]
            for _ in range(d - 1):
                levels.append(np.diff(levels[-1]))
            tails = [lv[-1] for lv in levels]
            inc = mean.copy()
            for j in range(d - 1, -1, -1):
                inc = tails[j] + np.cumsum(inc)
            m = inc
            cum = np.cumsum(psi)
            for _ in range(d - 1):
                cum = np.cumsum(cum)
            v = self.sigma2 * np.cumsum(cum ** 2)
            del last
        z = sps.norm.ppf(1 - alpha / 2)
        return pd.DataFrame({"mean": m, "lower": m - z * np.sqrt(v), "upper": m + z * np.sqrt(v), "se": np.sqrt(v)}, index=range(1, steps + 1))

    def psi_weights(self, n: int) -> np.ndarray:
        """MA(infinity) weights of the differenced process: the impulse response of ``y`` to a one-unit shock."""
        psi = np.zeros(n)
        psi[0] = 1.0
        for j in range(1, n):
            v = self.ma[j - 1] if j - 1 < len(self.ma) else 0.0
            for i in range(1, min(j, len(self.ar)) + 1):
                v += self.ar[i - 1] * psi[j - i]
            psi[j] = v
        return psi

    def summary(self) -> pd.Series:
        names = (["mean"] if self.order[1] == 0 else []) + [f"ar{i+1}" for i in range(len(self.ar))] + [f"ma{j+1}" for j in range(len(self.ma))] + ["sigma2"]
        vals = ([self.mean] if self.order[1] == 0 else []) + list(self.ar) + list(self.ma) + [self.sigma2]
        return pd.Series(vals, index=names)

    def ljung_box(self, lags: int = 10) -> dict:
        return ljung_box(self.residuals.dropna(), lags, model_df=len(self.ar) + len(self.ma))


def _max_inv_root(c) -> float:
    """Largest modulus of the inverse roots of ``1 - c_1 z - ... - c_k z^k`` (< 1 stationary; reported for the AR and, with the sign of the MA polynomial, the MA part)."""
    c = np.asarray(c, dtype=float)
    return float(np.max(np.abs(np.roots(np.r_[1.0, -c])))) if len(c) else 0.0


def _shrink_into_region(c: np.ndarray, sign: float) -> np.ndarray:
    """Scale ``c_k`` by ``rho^k`` until the polynomial ``1 - sign * sum c_k z^k`` has all inverse roots inside 0.98 (a start must be stationary / invertible)."""
    c = np.asarray(c, dtype=float).copy()
    for _ in range(200):
        if len(c) == 0 or _max_inv_root(sign * c) < 0.98:
            return c
        c = c * (0.95 ** np.arange(1, len(c) + 1))
    return np.zeros_like(c)


def _to_theta(ar: np.ndarray, ma: np.ndarray, mean_val, s2: float, mean: bool) -> np.ndarray:
    pa = np.arctanh(np.clip(ar_to_pacf(ar), -0.995, 0.995)) if len(ar) else np.zeros(0)
    pm = np.arctanh(np.clip(ar_to_pacf(-ma), -0.995, 0.995)) if len(ma) else np.zeros(0)
    return np.r_[[mean_val] if mean else [], pa, pm, np.log(max(s2, 1e-12))]


def _starting_values(w: np.ndarray, p: int, q: int, mean: bool) -> list:
    """Starting points in the unconstrained (tanh-PACF) space: zeros; zeros shifted by 0.3; Hannan-Rissanen (long-AR residuals then OLS of w on its lags and the lagged residuals); the long-AR OLS fit itself (AR part
    from the long AR projected onto p lags by Yule-Walker, MA part zero). Every start is made stationary and invertible before the map."""
    n = len(w)
    mu0 = float(w.mean()) if mean else 0.0
    v0 = max(float(w.var()), 1e-12)
    base = np.zeros(int(mean) + p + q + 1)
    if mean:
        base[0] = mu0
    base[-1] = np.log(v0)
    shifted = base + np.r_[np.zeros(int(mean)), 0.3 * np.ones(p + q), 0.0]
    out = [("zeros", base), ("shifted", shifted)]
    if p + q == 0:
        return out
    x = w - mu0
    m = int(min(max(2 * (p + q), 10), max(n // 4, 2)))
    try:
        Xl = np.column_stack([x[m - j: n - j] for j in range(1, m + 1)])
        long_ar = np.linalg.lstsq(Xl, x[m:], rcond=None)[0]
        e = np.zeros(n)
        e[m:] = x[m:] - Xl @ long_ar
        k = max(p, q)
        rows = np.arange(m + k, n)
        cols = [x[rows - j] for j in range(1, p + 1)] + [e[rows - j] for j in range(1, q + 1)]
        beta = np.linalg.lstsq(np.column_stack(cols), x[rows], rcond=None)[0] if cols else np.zeros(0)
        ar_hr = _shrink_into_region(beta[:p], 1.0)
        ma_hr = _shrink_into_region(beta[p:], -1.0)                        # MA polynomial 1 + theta z: invertible iff 1 - (-theta) z has inverse roots inside the circle
        s2 = float(np.var(x[rows] - np.column_stack(cols) @ np.r_[ar_hr, ma_hr])) if cols else v0
        out.append(("hannan_rissanen", _to_theta(ar_hr, ma_hr, mu0, s2, mean)))
        if p:
            g = np.array([x[: n - k_] @ x[k_:] / n for k_ in range(p + 1)])
            R = np.array([[g[abs(i - j)] for j in range(p)] for i in range(p)])
            ar_yw = _shrink_into_region(np.linalg.solve(R, g[1: p + 1]), 1.0)
            out.append(("long_ar_yule_walker", _to_theta(ar_yw, np.zeros(q), mu0, max(float(g[0] - ar_yw @ g[1: p + 1]), 1e-12), mean)))
        else:
            out.append(("long_ar_residual", _to_theta(np.zeros(0), _shrink_into_region(np.zeros(q), -1.0), mu0, v0, mean)))
    except (np.linalg.LinAlgError, ValueError):
        pass
    return out


def fit_arima(y: pd.Series, order=(1, 0, 0), trend: str = "c", lift_common_roots: bool = True) -> ARIMAResult:
    """Exact ML estimate of an ARIMA(p, d, q). ``trend='c'`` includes a mean (only meaningful when ``d = 0``), ``'n'`` none.

    Optimisation (Wave 4aa): four starting points in the tanh-PACF space, BFGS from each, L-BFGS-B + Nelder-Mead polish of the two best distinct optima, seeded random restarts around the best point
    (p + q >= 2), and, for p, q >= 1 and ``lift_common_roots``, starts built from the best ARMA(p-1, q-1) fit multiplied by a near-cancelling AR and MA root pair (the likelihood has a separate
    mode there that local searches do not reach). The best likelihood over everything is kept; ``ARIMAResult.fit_info`` reports which start won."""
    p, d, q = order
    check_time_index(y, "series")
    refuse_interior_gaps(y, "series")
    yy = y.dropna().astype(float)
    w = yy.to_numpy()
    for _ in range(d):
        w = np.diff(w)
    mean = trend == "c" and d == 0
    n = len(w)
    if not np.all(np.isfinite(w)) or n < max(10, 3 * (p + q + 1)):
        raise ValueError(f"ARIMA{order} needs at least {max(10, 3 * (p + q + 1))} finite observations after differencing, got {n}")
    if not float(np.var(w)) > 0.0:
        raise ValueError("the (differenced) series is constant (zero variance): an ARIMA fit is undefined")

    def nll(theta):
        mu, ar, ma, s2 = _unpack(theta, p, q, mean)
        if s2 <= 0 or not np.isfinite(s2):
            return 1e12
        try:
            return -arma_loglik(w - mu, ar, ma, s2)
        except (np.linalg.LinAlgError, ValueError):
            return 1e12

    starts = _starting_values(w, p, q, mean)
    runs = []
    for name, x_start in starts:
        res = optimize.minimize(nll, x_start, method="BFGS", options={"gtol": 1e-6, "maxiter": 200})
        runs.append((float(res.fun), name, res))
    runs.sort(key=lambda t: t[0])
    # polish the two best distinct BFGS optima: L-BFGS-B from the optimum, then Nelder-Mead; keep the best likelihood over everything (BFGS stalls on the flat, boundary-near ridge of ARMA likelihoods)
    best, best_name, nfev, polished = runs[0][2], runs[0][1], sum(int(r[2].nfev) for r in runs), False
    # low-order models whose BFGS runs from (at least) three of the starts reach the same likelihood have a single visible mode: skip the expensive searches (saves about 80% of the work, which matters
    # for rolling_forecasts / select_arima that refit many times); higher orders and disagreeing starts always run everything
    agree = p + q <= 2 and sum(abs(r[0] - runs[0][0]) < 1e-7 for r in runs) >= 3
    done = []
    for fun, name, res in (runs[:1] if agree else runs):
        if any(np.allclose(res.x, d, atol=1e-3) for d in done):
            continue
        done.append(res.x)
        if len(done) > 2:
            break
        lb = optimize.minimize(nll, res.x, method="L-BFGS-B", options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 400})
        nm = best if agree else optimize.minimize(nll, lb.x if lb.fun <= res.fun else res.x, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 600 * len(res.x), "maxfev": 600 * len(res.x)})
        nfev += int(lb.nfev) + int(nm.nfev)
        for cand, label in ((lb, name + "+lbfgs"), (nm, name + "+lbfgs+neldermead")):
            if cand.fun < best.fun - 1e-12:
                best, best_name, polished = cand, label, True
    if p + q >= 2 and not agree:
        # ARMA likelihoods with p, q >= 1 are multimodal (near AR/MA cancellation, root pairs on the unit circle): restart from seeded random perturbations of the best point in PACF space
        rng = np.random.default_rng(0)
        scale = np.r_[np.zeros(int(mean)), 0.8 * np.ones(p + q), 0.0]
        improved = False
        for k in range(3 if p + q == 2 else 8):
            x_try = best.x + scale * rng.standard_normal(len(best.x))
            lb = optimize.minimize(nll, x_try, method="L-BFGS-B", options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 400})
            nfev += int(lb.nfev)
            if lb.fun < best.fun - 1e-9:
                nm = optimize.minimize(nll, lb.x, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 600 * len(lb.x), "maxfev": 600 * len(lb.x)})
                nfev += int(nm.nfev)
                best, best_name, polished = (nm if nm.fun < lb.fun else lb), f"restart{k}", True
    if lift_common_roots and p >= 1 and q >= 1 and not agree:
        sub = fit_arima(y, (p - 1, d, q - 1), trend, lift_common_roots=False)
        for rho in (0.97, -0.97, 0.7, -0.7):
            ar_l = -np.convolve(np.r_[1.0, -sub.ar], [1.0, -rho])[1:]
            ma_l = np.convolve(np.r_[1.0, sub.ma], [1.0, -0.98 * rho])[1:]
            if _max_inv_root(ar_l) >= 0.999 or _max_inv_root(-ma_l) >= 0.999:
                continue
            x_l = _to_theta(ar_l, ma_l, sub.mean if mean else 0.0, sub.sigma2, mean)
            lb = optimize.minimize(nll, x_l, method="L-BFGS-B", options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 400})
            cand = lb
            nfev += int(lb.nfev)
            if lb.fun < best.fun + 3.0:                                              # a lifted start that is still far below the best point is not a competing mode: skip the expensive polish
                nm = optimize.minimize(nll, lb.x, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 600 * len(lb.x), "maxfev": 600 * len(lb.x)})
                nfev += int(nm.nfev)
                cand = nm if nm.fun < lb.fun else lb
            if cand.fun < best.fun - 1e-9:
                best, best_name, polished = cand, f"common_root_lift({rho:+.2f})", True
    mu, ar, ma, s2 = _unpack(best.x, p, q, mean)
    model = arma_state_space(ar, ma, s2)
    filt = model.filter(w - mu)
    k = int(mean) + p + q + 1
    ll = filt.loglik
    resid = pd.Series(filt.innovations[:, 0] / np.sqrt(filt.innovation_var[:, 0, 0]), index=yy.index[d:])
    fitted = pd.Series(w - mu - filt.innovations[:, 0] + mu, index=yy.index[d:])
    info = {"winning_start": best_name, "polish_improved": polished, "n_starts": len(starts), "function_evaluations": nfev, "converged": bool(getattr(best, "success", True)), "max_ar_root_modulus_inverse": _max_inv_root(ar), "max_ma_root_modulus_inverse": _max_inv_root(-ma)}
    return ARIMAResult(order, float(mu), ar, ma, s2, ll, -2 * ll + 2 * k, -2 * ll + np.log(n) * k, n, resid, fitted, yy, model, info)


def select_arima(y: pd.Series, max_p: int = 3, max_q: int = 3, d: int = 0, criterion: str = "bic", trend: str = "c") -> pd.DataFrame:
    """Fit every ARMA(p, q) up to the limits and rank by ``criterion`` ('aic' or 'bic'). Returns the table, best first."""
    check_time_index(y, "y")
    rows = []
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            try:
                r = fit_arima(y, (p, d, q), trend)
            except Exception:
                continue
            rows.append({"p": p, "d": d, "q": q, "loglik": r.loglik, "aic": r.aic, "bic": r.bic})
    return pd.DataFrame(rows).sort_values(criterion).reset_index(drop=True)


def ar_ols(y, p: int = 1, trend: str = "c") -> dict:
    """AR(p) by least squares on the lagged values (conditional on the first ``p`` observations)."""
    x = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    rows = np.column_stack([x[p - j: len(x) - j] for j in range(1, p + 1)])
    Z = np.column_stack([np.ones(len(rows)), rows]) if trend == "c" else rows
    target = x[p:]
    beta = np.linalg.lstsq(Z, target, rcond=None)[0]
    resid = target - Z @ beta
    s2 = float(resid @ resid) / (len(target) - Z.shape[1])
    cov = s2 * np.linalg.inv(Z.T @ Z)
    return {"const": float(beta[0]) if trend == "c" else 0.0, "ar": beta[1:] if trend == "c" else beta, "sigma2": s2, "se": np.sqrt(np.diag(cov)), "resid": resid}


def yule_walker(y, p: int = 1) -> dict:
    """AR(p) from the Yule-Walker equations ``R phi = r`` using the sample autocovariances; always stationary."""
    x = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)] - np.nanmean(x)
    n = len(x)
    gamma = np.array([x[: n - k] @ x[k:] / n for k in range(p + 1)])
    R = np.array([[gamma[abs(i - j)] for j in range(p)] for i in range(p)])
    phi = np.linalg.solve(R, gamma[1: p + 1])
    return {"ar": phi, "sigma2": float(gamma[0] - phi @ gamma[1: p + 1])}


@checked_counts(non_negative=('min_train', 'window'), whole=('min_train', 'window'))
def rolling_forecasts(y: pd.Series, order=(1, 0, 0), min_train: int = 500, refit_every: int = 21, window: int | None = None, trend: str = "c") -> pd.DataFrame:
    """One-step-ahead forecasts at every date after ``min_train``, refitting every ``refit_every`` days on data up to the forecast origin only.

    The forecast stored at date ``t`` is for ``y_{t+1}`` and is indexed by ``t + 1`` (the day it applies to). Returns ``forecast``, ``actual`` and ``se``.
    """
    check_time_index(y, "series")
    refuse_interior_gaps(y, "series")
    yy = y.dropna()
    n = len(yy)
    rows = {}
    model = None
    for t in range(min_train, n - 1):
        if model is None or (t - min_train) % refit_every == 0:
            start = 0 if window is None else max(0, t - window)
            model = fit_arima(yy.iloc[start: t + 1], order, trend)
        else:
            model._y = yy.iloc[: t + 1] if window is None else yy.iloc[max(0, t - window): t + 1]
        f = model.forecast(1)
        rows[yy.index[t + 1]] = {"forecast": float(f["mean"].iloc[0]), "se": float(f["se"].iloc[0]), "actual": float(yy.iloc[t + 1])}
    return pd.DataFrame(rows).T
