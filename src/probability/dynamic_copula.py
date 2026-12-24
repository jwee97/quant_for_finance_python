"""Time-varying dependence and tail dependence (MASTER_SPEC section 8: tail dependence and dynamic copulas). Extends the static tools of ``copulas.py`` (which stay as they are).

Approach, with what is and is not claimed:

* **Point-in-time uniform scores.** ``predictive_pit`` maps each return to ``u_t = (1 + #{s in the previous W returns: x_s <= x_t}) / (W + 2)``: the empirical distribution function of the *previous* ``W``
  observations evaluated at the new one. It uses nothing at or after ``t`` (a rewrite of the future cannot move ``u_t``; tested) and is approximately uniform when the marginal law is stable. The full-sample
  ranks used by ``copulas.pseudo_observations`` look ahead and are for *fitting*, not for a filtered series.
* **Rolling tail dependence.** ``rolling_dependence`` re-estimates, on the last ``window`` observations at each step, Kendall's tau, the empirical lower / upper tail dependence at level ``q`` (the existing
  ``empirical_tail_dependence`` on within-window ranks) and the Student-copula-implied tail dependence ``2 t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho)))`` from a fit of ``(rho, nu)``. The empirical estimate at level
  ``q`` with a window of ``W`` points rests on about ``qW`` points in the corner: a ``W`` of 500 at ``q = 0.05`` is 25 points, and the series is noisy. It is a **finite-level** quantity, not the limit.
* **DCC-type copula.** ``dcc_copula_path`` runs Engle's (2002, JBES 20(3)) DCC recursion ``Q_t = (1 - a - b) Qbar + a z_{t-1} z_{t-1}' + b Q_{t-1}``, ``R_t = diag(Q_t)^-1/2 Q_t diag(Q_t)^-1/2`` on the scores
  ``z = Phi^-1(u)`` (Gaussian copula) or ``z = t_nu^-1(u)`` (Student copula), reusing ``portfolio.dynamic_covariance`` (``fit_dcc``, ``dcc_q_path``). **Approximation, disclosed:** ``(a, b)`` come from the Gaussian
  correlation quasi-likelihood of the second DCC step on the scores, also for the Student copula (the exact t-copula likelihood is not maximised over ``a, b``); ``nu`` is the static fit's on the training block.
  Parameters are refitted on data strictly before each block (``refit_every``), so a filtered correlation at ``t`` uses scores up to ``t - 1`` and parameters estimated before ``t``.
* **Evaluation.** ``evaluate_dependence_models`` scores, out of sample, the one-step predictive copula log density of static / rolling-window / DCC Gaussian and Student copulas, with the paired difference to the
  static Gaussian and a Newey-West (HAC) interval. A better log score is evidence about *dependence modelling of this pair in this period*, not about portfolio performance.

Reference for the dynamic copula idea: Patton (2006, International Economic Review 47(2):527-556), who lets the copula parameters follow an ARMA-like recursion (not implemented here: the DCC route is).
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
from scipy import stats as sps
from scipy.special import gammaln

from . import copulas as cp

EPS = 1e-6


@checked_counts(non_negative=('window', 'min_obs'), whole=('window', 'min_obs'))
def predictive_pit(x, window: int = 500, min_obs: int | None = None) -> np.ndarray:
    """Point-in-time probability integral scores of a series (or of each column): ``u_t = (1 + #{previous W values <= x_t}) / (W_t + 2)`` with ``W_t = min(t, window)`` previous values; NaN for the first
    ``min_obs`` rows (default ``min(window, 50)``)."""
    a = np.asarray(x, dtype=float)
    one = a.ndim == 1
    if one:
        a = a[:, None]
    t, p = a.shape
    min_obs = int(min(window, 50) if min_obs is None else min_obs)
    out = np.full((t, p), np.nan)
    for j in range(p):
        col = a[:, j]
        if t > window:
            from numpy.lib.stride_tricks import sliding_window_view

            win = sliding_window_view(col[:-1], window)               # row i holds col[i : i + window], the window before t = i + window
            out[window:, j] = (1.0 + (win <= col[window:, None]).sum(axis=1)) / (window + 2.0)
        for i in range(min_obs, min(window, t)):
            out[i, j] = (1.0 + np.sum(col[:i] <= col[i])) / (i + 2.0)
    return out[:, 0] if one else out


def bivariate_copula_logpdf(u1, u2, rho, family: str = "gaussian", nu: float | None = None) -> np.ndarray:
    """Log density of the bivariate Gaussian or Student copula at ``(u1, u2)`` with a (possibly time-varying) correlation ``rho`` (array or scalar). Cross-checked against ``copulas.Copula.logpdf`` in the tests."""
    u1 = np.clip(np.asarray(u1, dtype=float), EPS, 1 - EPS)
    u2 = np.clip(np.asarray(u2, dtype=float), EPS, 1 - EPS)
    r = np.clip(np.asarray(rho, dtype=float), -0.999, 0.999)
    if family == "gaussian":
        x1, x2 = sps.norm.ppf(u1), sps.norm.ppf(u2)
        return -0.5 * np.log1p(-r ** 2) - (r ** 2 * (x1 ** 2 + x2 ** 2) - 2.0 * r * x1 * x2) / (2.0 * (1.0 - r ** 2))
    if family == "student":
        if nu is None or np.any(np.asarray(nu) <= 2):
            raise ValueError("a Student copula needs nu > 2")
        x1, x2 = sps.t.ppf(u1, nu), sps.t.ppf(u2, nu)
        q = (x1 ** 2 - 2.0 * r * x1 * x2 + x2 ** 2) / (nu * (1.0 - r ** 2))
        joint = gammaln((nu + 2) / 2) - gammaln(nu / 2) - np.log(nu * np.pi) - 0.5 * np.log1p(-r ** 2) - (nu + 2) / 2 * np.log1p(q)
        return joint - sps.t.logpdf(x1, nu) - sps.t.logpdf(x2, nu)
    raise ValueError("family must be gaussian or student")


def student_tail_dependence(rho, nu: float) -> np.ndarray:
    """``lambda = 2 t_{nu+1}(-sqrt((nu + 1)(1 - rho)/(1 + rho)))`` (same upper and lower)."""
    r = np.clip(np.asarray(rho, dtype=float), -0.999999, 0.999999)
    return 2.0 * sps.t.cdf(-np.sqrt((nu + 1.0) * (1.0 - r) / (1.0 + r)), nu + 1.0)


def _pair(x) -> np.ndarray:
    a = np.asarray(getattr(x, "to_numpy", lambda: x)(), dtype=float)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("a pair of series is needed: an array with two columns")
    if not np.all(np.isfinite(a)):
        raise ValueError("the series contain NaN or infinity")
    return a


@checked_counts(positive=('step',), whole=('step',))
def rolling_dependence(x, window: int = 500, step: int = 21, q: float = 0.05, fit_student: bool = True) -> dict:
    """Dependence of a pair over a trailing window, every ``step`` rows from ``window`` on. At row ``t`` (index ``i``) the window is ``x[i - window + 1 : i + 1]``: data up to and including ``t``.

    Per date: Kendall's tau, the linear correlation implied by it (``sin(pi tau / 2)``), the empirical lower and upper tail dependence at ``q`` (within-window ranks), and (``fit_student``) the Student-copula
    degrees of freedom and implied tail dependence. The empirical tail estimates are finite-level and noisy (about ``q * window`` points in each corner)."""
    a = _pair(x)
    t = len(a)
    if window < 60 or window > t:
        raise ValueError("window must be at least 60 and at most the sample size")
    idx = np.arange(window - 1, t, int(step))
    tau = np.empty(len(idx))
    low = np.empty(len(idx))
    up = np.empty(len(idx))
    nu = np.full(len(idx), np.nan)
    lam_t = np.full(len(idx), np.nan)
    for k, i in enumerate(idx):
        w = a[i - window + 1: i + 1]
        u = cp.pseudo_observations(w)
        tau[k] = sps.kendalltau(w[:, 0], w[:, 1])[0]
        td = cp.empirical_tail_dependence(u, q)
        low[k], up[k] = td["lower"], td["upper"]
        if fit_student:
            c = cp.fit_copula(w, "student")
            nu[k] = c.params["df"]
            lam_t[k] = c.tail_dependence()["lower"]
    return {"index": idx, "kendall_tau": tau, "rho": np.sin(np.pi * tau / 2.0), "lower_tail": low, "upper_tail": up, "student_df": nu, "student_tail": lam_t, "q": q, "window": int(window),
            "note": "empirical tail dependence is a finite-level quantity from about q * window points; the Student value is a model-implied limit"}


@checked_counts(positive=('refit_every',), whole=('refit_every',))
def dcc_copula_path(x, family: str = "student", min_train: int = 750, refit_every: int = 126, pit_window: int = 500, nu: float | None = None) -> dict:
    """Walk-forward DCC copula for a pair: scores from ``predictive_pit``; at the start of each block of ``refit_every`` rows the static copula (``nu`` for the Student) and ``(a, b, Qbar)`` are fitted on the rows
    *before* the block; the filtered correlation ``rho_t`` of every row of the block uses scores of rows ``< t`` only. Returns arrays aligned to ``x`` (NaN before the first block): ``rho``, ``nu`` (per row, the
    block's), ``tail`` (Student-implied tail dependence; zero for the Gaussian), ``u`` (the scores), ``a``, ``b`` per block.

    Disclosed approximation: ``(a, b)`` maximise the Gaussian correlation quasi-likelihood on the scores for both families (see the module docstring)."""
    from ..portfolio import dynamic_covariance as dc

    a = _pair(x)
    t = len(a)
    if family not in ("gaussian", "student"):
        raise ValueError("family must be gaussian or student")
    if min_train < pit_window // 2 + 60 or t <= min_train + 5:
        raise ValueError("not enough rows for the training block and a forecast")
    u = predictive_pit(a, window=pit_window)
    first_ok = int(np.argmax(np.all(np.isfinite(u), axis=1)))
    rho = np.full(t, np.nan)
    nu_row = np.full(t, np.nan)
    tail = np.full(t, np.nan)
    blocks = []
    start = int(max(min_train, first_ok + 100))
    while start < t:
        end = min(start + int(refit_every), t)
        tr = u[first_ok:start]
        if family == "student":
            nv = float(nu) if nu is not None else float(cp.fit_copula(tr, "student", pseudo=False).params["df"])
            z_all = sps.t.ppf(np.clip(u[first_ok:end], EPS, 1 - EPS), nv)
        else:
            nv = float("nan")
            z_all = sps.norm.ppf(np.clip(u[first_ok:end], EPS, 1 - EPS))
        ntr = start - first_ok
        fit = dc.fit_dcc(z_all[:ntr])
        q = dc.dcc_q_path(z_all, fit.a, fit.b, fit.Qbar)               # q[s] is the matrix FOR row s, from scores of rows < s
        r = q[:, 0, 1] / np.sqrt(q[:, 0, 0] * q[:, 1, 1])
        rho[start:end] = r[ntr:ntr + (end - start)]
        nu_row[start:end] = nv
        tail[start:end] = student_tail_dependence(rho[start:end], nv) if family == "student" else 0.0
        blocks.append({"start": int(start), "a": float(fit.a), "b": float(fit.b), "nu": nv, "converged": bool(fit.success)})
        start = end
    return {"rho": rho, "nu": nu_row, "tail": tail, "u": u, "blocks": blocks, "family": family,
            "approximation": "(a, b) from the Gaussian correlation quasi-likelihood on the scores, also for the Student copula; nu from the static fit on the training block"}


def _hac_interval(d: np.ndarray, level: float = 0.95) -> dict:
    from ..ml.inference import long_run_variance, overlap_lags

    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 30:
        return {"mean": float(d.mean()) if n else None, "lower": None, "upper": None, "n": n, "se": None}
    lags = overlap_lags(n)
    mu = float(d.mean())
    se = float(np.sqrt(max(long_run_variance(d - mu, lags), 0.0) / n))
    crit = float(sps.t.ppf(0.5 + level / 2.0, n - 1))
    return {"mean": mu, "lower": mu - crit * se, "upper": mu + crit * se, "se": se, "n": int(n), "lags": int(lags), "level": level}


@checked_counts(non_negative=('min_train',), positive=('refit_every',), whole=('min_train', 'refit_every'))
def evaluate_dependence_models(x, min_train: int = 750, refit_every: int = 126, window: int = 500, pit_window: int = 500) -> dict:
    """Out-of-sample one-step predictive copula log density of a pair under:

    ``static_gaussian`` / ``static_student`` (parameters from all rows before the block, expanding), ``window_gaussian`` / ``window_student`` (parameters from the last ``window`` rows before the block) and
    ``dcc_gaussian`` / ``dcc_student`` (walk-forward ``dcc_copula_path``). The scores ``u`` are the point-in-time ``predictive_pit``. Reports the mean log score of each, the paired difference to
    ``static_gaussian`` with a HAC interval, and the Student degrees of freedom. A positive difference favours the model over the static Gaussian copula **for this pair and period**; with one pair there is no
    multiplicity correction and none is implied for any conclusion across pairs."""
    a = _pair(x)
    t = len(a)
    u = predictive_pit(a, window=pit_window)
    first_ok = int(np.argmax(np.all(np.isfinite(u), axis=1)))
    start0 = int(max(min_train, first_ok + 100))
    if t <= start0 + 5:
        raise ValueError("not enough rows")
    score = {k: np.full(t, np.nan) for k in ("static_gaussian", "static_student", "window_gaussian", "window_student")}
    start = start0
    nus = []
    while start < t:
        end = min(start + int(refit_every), t)
        for name, lo in (("static", first_ok), ("window", max(first_ok, start - window))):
            tr = u[lo:start]
            tau = sps.kendalltau(tr[:, 0], tr[:, 1])[0]
            rho = float(np.sin(np.pi * tau / 2.0))
            score[f"{name}_gaussian"][start:end] = bivariate_copula_logpdf(u[start:end, 0], u[start:end, 1], rho, "gaussian")
            c = cp.fit_copula(tr, "student", pseudo=False)
            nv = float(c.params["df"])
            score[f"{name}_student"][start:end] = bivariate_copula_logpdf(u[start:end, 0], u[start:end, 1], float(c.params["corr"][0, 1]), "student", nv)
            if name == "static":
                nus.append(nv)
        start = end
    for fam in ("gaussian", "student"):
        path = dcc_copula_path(a, fam, min_train=min_train, refit_every=refit_every, pit_window=pit_window)
        ok = np.isfinite(path["rho"])
        s = np.full(t, np.nan)
        if fam == "gaussian":
            s[ok] = bivariate_copula_logpdf(u[ok, 0], u[ok, 1], path["rho"][ok], "gaussian")
        else:
            s[ok] = bivariate_copula_logpdf(u[ok, 0], u[ok, 1], path["rho"][ok], "student", path["nu"][ok])
        score[f"dcc_{fam}"] = s
    mask = np.isfinite(score["static_gaussian"])
    base = score["static_gaussian"]
    rows = {}
    for k, s in score.items():
        m = mask & np.isfinite(s)
        rows[k] = {"mean_log_score": float(s[m].mean()), "n": int(m.sum()), "versus_static_gaussian": _hac_interval((s - base)[m]) if k != "static_gaussian" else None}
    return {"models": rows, "student_df_by_block": nus, "n_oos": int(mask.sum()), "first_oos_row": int(np.argmax(mask)), "pit": "predictive empirical CDF of the previous %d rows" % pit_window,
            "claim": "descriptive: log-score differences for one pair and one period, with HAC intervals; not a statement about portfolio performance"}
