"""Alpha combination for the allocator: from several forecasts of the same expected returns to one (MASTER_SPEC section 18).

The signal-level combination of the Alpha Lab (:mod:`src.alphalab.combine`: information-coefficient weights on cross-sectionally standardised signals) stops at a ranking. The allocator needs an *expected
return per name in the units of the problem*, so this module combines **return forecasts** and puts the result on the scale the evidence supports.

**Forecast errors.**  Source ``k`` forecasts the next ``h``-period return of name ``i`` as ``f_ki``; the error is ``e_ki = y_i - f_ki`` with ``y`` the realised return. For unbiased sources with error
covariance ``Sigma_e`` (``K x K``, pooled over names and dates) a combination ``omega' f`` with ``sum omega = 1`` has error variance ``omega' Sigma_e omega``, minimised by the best linear unbiased combination

    omega* = Sigma_e^-1 1 / (1' Sigma_e^-1 1),      variance 1 / (1' Sigma_e^-1 1)

(:func:`blue_weights`; closed-form checks in the tests: two sources with uncorrelated errors give ``omega_1 = s_2^2 / (s_1^2 + s_2^2)``, and a duplicated source adds nothing). Estimating ``Sigma_e`` from a few
errors makes the weights noisy, so the estimate is shrunk toward its diagonal by ``shrink`` and the weights toward equal weights by ``lam`` (both reported; neither is tuned on the data it is evaluated on).

**Scale.**  :func:`grinold_scale` converts a standardised score ``z`` into an expected return ``mu = IC * sigma * z`` (the form used by Grinold and Kahn's *Active Portfolio Management*; ``IC`` the information
coefficient, ``sigma`` the residual volatility of the period): an IC of 0.05 on a name with 2% period volatility turns a +2 score into +0.2%, not into a headline return. :func:`calibrate_scale` regresses the
realised returns on the combined forecast (through the origin) over the known history: a slope well below one says the forecasts are over-dispersed and the allocator should see them shrunk by that slope.

**Point in time.**  :func:`walk_forward_combine` forms the combination at date ``t`` from errors that are KNOWN at ``t``: the forecast made at ``u`` is scored with the return over ``(u, u + h]``, available at
``u + h``, so only ``u <= t - h`` enters (a test rewrites every return after ``t`` and the combination must not move).
"""

from __future__ import annotations
from src.utils.numeric import checked_counts, MAX_COUNT

from src.utils.numeric import positive_int

import numpy as np
import pandas as pd

METHODS = ("equal", "inverse_variance", "blue")


@checked_counts(finite=('horizon',), maximum={'horizon': MAX_COUNT})
def forward_returns(returns: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Sum of the next ``horizon`` period returns after each date (NaN at the end): the realised outcome of a forecast made at the date."""
    horizon = positive_int(horizon, "horizon")
    c = returns.cumsum()
    return c.shift(-horizon) - c


def error_covariance(forecasts: dict, realised: pd.DataFrame, shrink: float = 0.0) -> tuple[np.ndarray, int]:
    """``K x K`` covariance (second moment, errors are not demeaned: bias is an error) of the forecast errors pooled over names and dates with complete data, shrunk toward its diagonal by ``shrink``."""
    names = list(forecasts)
    errs = [(realised - forecasts[k]).stack() for k in names]
    E = pd.concat(errs, axis=1, keys=names).dropna()
    if len(E) < 5 * len(names):
        raise ValueError(f"only {len(E)} pooled errors for {len(names)} sources")
    M = E.to_numpy(dtype=float)
    S = M.T @ M / len(M)
    if shrink > 0:
        S = (1.0 - shrink) * S + shrink * np.diag(np.diag(S))
    return S, len(M)


def blue_weights(sigma_e) -> np.ndarray:
    """``Sigma^-1 1 / (1' Sigma^-1 1)``: sums to one; may be negative for a source whose errors are strongly correlated with a better source's (a short position in a forecast, which is legitimate but flagged)."""
    S = np.asarray(sigma_e, dtype=float)
    one = np.ones(len(S))
    x = np.linalg.solve(S, one)
    return x / x.sum()


def combine_weights(sigma_e, method: str = "blue", lam: float = 0.0, nonneg: bool = False) -> np.ndarray:
    """Weights of ``method`` (``equal``; ``inverse_variance`` uses the diagonal only; ``blue`` the full matrix), shrunk toward equal weights by ``lam`` and optionally clipped at zero and renormalised."""
    S = np.asarray(sigma_e, dtype=float)
    K = len(S)
    if method == "equal":
        w = np.full(K, 1.0 / K)
    elif method == "inverse_variance":
        iv = 1.0 / np.diag(S)
        w = iv / iv.sum()
    elif method == "blue":
        w = blue_weights(S)
    else:
        raise ValueError(f"method must be one of {METHODS}")
    w = (1.0 - lam) * w + lam * np.full(K, 1.0 / K)
    if nonneg:
        w = np.clip(w, 0.0, None)
        w = w / w.sum()
    return w


def combined_error_variance(weights, sigma_e) -> float:
    w = np.asarray(weights, dtype=float)
    return float(w @ np.asarray(sigma_e, dtype=float) @ w)


def grinold_scale(z, sigma, ic: float) -> np.ndarray:
    """``mu = IC * sigma * z`` for standardised scores ``z`` and per-name period volatilities ``sigma``."""
    return ic * np.asarray(sigma, dtype=float) * np.asarray(z, dtype=float)


def calibrate_scale(forecast: pd.DataFrame, realised: pd.DataFrame) -> dict:
    """Slope of the realised return on the forecast through the origin (pooled), its standard error ignoring the overlap of horizons (so it is too small when ``h`` exceeds one period), and the number of pairs."""
    d = pd.concat([forecast.stack(), realised.stack()], axis=1, keys=["f", "y"]).dropna()
    if len(d) < 30:
        raise ValueError("fewer than 30 pairs to calibrate on")
    f, y = d["f"].to_numpy(), d["y"].to_numpy()
    slope = float(f @ y / (f @ f))
    resid = y - slope * f
    se = float(np.sqrt(resid @ resid / (len(d) - 1) / (f @ f)))
    return {"slope": slope, "se_ignoring_overlap": se, "n": int(len(d))}


@checked_counts(positive=('horizon',), whole=('horizon',))
@checked_counts(finite=('horizon',), maximum={'horizon': MAX_COUNT})
def walk_forward_combine(forecasts: dict, returns: pd.DataFrame, horizon: int, method: str = "blue", min_history: int = 120, refit_every: int = 21, shrink: float = 0.2, lam: float = 0.2,
                         nonneg: bool = False) -> dict:
    """Combined forecast frame (dates x names) built walk-forward. ``forecasts[k]`` is the source's forecast made at each date for the next ``horizon`` periods; ``returns`` the period returns. At each refit
    date ``t`` (every ``refit_every`` rows once ``min_history`` rows of settled errors exist) the weights use errors of forecasts made at ``u <= t - horizon`` and are held until the next refit. Returns the
    combined frame, the weights by refit date and the final error covariance."""
    names = list(forecasts)
    idx = returns.index
    realised = forward_returns(returns, horizon)
    comb = pd.DataFrame(np.nan, index=idx, columns=returns.columns)
    weights: dict = {}
    last_w = None
    for i in range(len(idx)):
        if i >= min_history + horizon and (last_w is None or (i - min_history - horizon) % refit_every == 0):
            known = idx[: i - horizon + 1]                                              # forecasts made at u <= t - h; their outcomes are known at t
            try:
                S, _ = error_covariance({k: forecasts[k].loc[known] for k in names}, realised.loc[known], shrink)
                last_w = combine_weights(S, method, lam, nonneg)
            except (ValueError, np.linalg.LinAlgError):
                pass
            if last_w is not None:
                weights[idx[i]] = dict(zip(names, last_w))
        if last_w is not None:
            comb.iloc[i] = sum(w * forecasts[k].iloc[i] for w, k in zip(last_w, names))
    return {"combined": comb, "weights": pd.DataFrame(weights).T, "method": method}
