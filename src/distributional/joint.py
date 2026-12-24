"""Joint return-volatility forecasts (S10.0.07).

What is forecast: the JOINT predictive distribution of the next ``h`` days' cumulative return ``R`` and the next ``h`` days' realised volatility ``V = sqrt(mean r_t^2)``, summarised on the plane
``(R, log V)``. The two are dependent (the leverage effect: falls raise volatility more than rises, so ``corr(R, V) < 0`` and the dependence is tail-heavy), and a decision that depends on both (a
volatility-scaled position, an option hedge) needs the joint law, not the two margins.

Model: a GJR-GARCH(1,1) with Student t innovations (Glosten, Jagannathan and Runkle 1993) fitted by maximum likelihood with the platform's ``econometrics.garch.fit_garch``; the joint law is simulated by
continuing the fitted recursion from the state at the forecast origin (``GARCHResult.simulate(returns=...)`` brings the state up to date with the returns observed since the fit without refitting).
The model's joint law is therefore a consequence of ONE mechanism (the leverage term and the shared innovations), not a fitted copula.

Evaluation (``walk_forward``): at each origin the model is fitted on the returns up to the origin (``window`` of them, refitted every ``refit_every`` origins), a joint forecast is simulated, and it is scored
against the realised ``(R, log V)`` of the next ``h`` days by the energy score on the standardised plane (weights = the inverse standard deviations of the training window), the CRPS of each margin (no density is
available for a simulated joint law, so there is no log score). Baselines: the unconditional joint empirical law of past non-overlapping ``h``-day blocks, and the SAME GARCH margins with the
dependence destroyed (``R`` and ``V`` draws permuted independently), which isolates what the joint structure adds. Origins are spaced by at least ``h`` days so that the realised blocks do not overlap.

Simulated truth: ``gjr_series`` and ``gjr_paths`` simulate a GJR world with known parameters and give the ORACLE joint forecast from the known state, so the fitted model's excess score over the oracle is
estimation cost, and the sign and size of the leverage correlation can be compared with the truth.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import math

import numpy as np
import pandas as pd

from . import scoring as sc

MAX_ORIGINS = 60


def gjr_series(n: int, omega: float = 2e-6, alpha: float = 0.03, gamma: float = 0.10, beta: float = 0.90, nu: float | None = 8.0, mu: float = 0.0, seed: int = 0, burn: int = 500) -> dict:
    """A GJR-GARCH(1,1) series ``r_t = mu + sqrt(h_t) z_t`` with ``h_t = omega + (alpha + gamma 1[e_{t-1} < 0]) e_{t-1}^2 + beta h_{t-1}`` and unit-variance Student-t (or normal) ``z``.
    Returns the series, the conditional variances, the shocks and the parameters. Stationarity needs ``alpha + gamma / 2 + beta < 1``."""
    if not (omega > 0 and alpha >= 0 and beta >= 0 and gamma >= -alpha and alpha + max(gamma, 0.0) / 2 + beta < 1):
        raise ValueError("need omega > 0, alpha, beta >= 0, gamma >= -alpha and alpha + gamma / 2 + beta < 1")
    rng = np.random.default_rng(seed)
    N = n + burn
    z = rng.standard_normal(N) if nu is None else rng.standard_t(nu, N) * math.sqrt((nu - 2.0) / nu)
    h, e = np.empty(N), np.empty(N)
    h[0] = omega / (1.0 - alpha - gamma / 2.0 - beta)
    for t in range(N):
        if t:
            h[t] = omega + (alpha + gamma * (e[t - 1] < 0)) * e[t - 1] ** 2 + beta * h[t - 1]
        e[t] = math.sqrt(h[t]) * z[t]
    return {"returns": mu + e[burn:], "h": h[burn:], "e": e[burn:], "params": dict(omega=omega, alpha=alpha, gamma=gamma, beta=beta, nu=nu, mu=mu), "seed": seed}


@checked_counts(positive=('steps', 'n_paths'), whole=('steps', 'n_paths'))
def gjr_paths(params: dict, e_last: float, h_last: float, steps: int, n_paths: int, seed: int = 0) -> np.ndarray:
    """``(n_paths, steps)`` simulated returns continuing a GJR world from its state (last shock and variance): the ORACLE forecast when the parameters are the true ones."""
    p = params
    rng = np.random.default_rng(seed)
    nu = p.get("nu")
    z = rng.standard_normal((n_paths, steps)) if nu is None else rng.standard_t(nu, (n_paths, steps)) * math.sqrt((nu - 2.0) / nu)
    var = np.full(n_paths, p["omega"] + (p["alpha"] + p["gamma"] * float(e_last < 0)) * e_last ** 2 + p["beta"] * h_last)
    out = np.empty((n_paths, steps))
    for k in range(steps):
        e = np.sqrt(var) * z[:, k]
        out[:, k] = p["mu"] + e
        var = p["omega"] + (p["alpha"] + p["gamma"] * (e < 0)) * e ** 2 + p["beta"] * var
    return out


def paths_to_plane(paths: np.ndarray) -> np.ndarray:
    """``(n_paths, 2)``: cumulative simple-sum return ``R`` and ``log V``, ``V = sqrt(mean r^2)`` over the path (returns are log returns, so ``R`` is a log return)."""
    paths = np.asarray(paths, dtype=float)
    return np.column_stack([paths.sum(axis=1), 0.5 * np.log((paths ** 2).mean(axis=1) + 1e-300)])


@checked_counts(non_negative=('start',), positive=('horizon',), whole=('start','horizon'))
def realised_plane(returns, start: int, horizon: int) -> np.ndarray:
    r = np.asarray(returns, dtype=float)[start:start + horizon]
    return paths_to_plane(r[None, :])[0]


def summarise(plane: np.ndarray) -> dict:
    """Marginal quantiles and the dependence of a joint sample: Pearson and Spearman correlation of ``(R, log V)`` and the correlation of ``(-R, log V)`` inside the worst 10% of ``R`` (lower-tail dependence)."""
    R, lv = plane[:, 0], plane[:, 1]
    from scipy import stats as st

    worst = R <= np.quantile(R, 0.10)
    return {"R_quantiles": {f"{q:g}": float(np.quantile(R, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}, "V_quantiles": {f"{q:g}": float(math.exp(np.quantile(lv, q))) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
            "corr_R_logV": float(np.corrcoef(R, lv)[0, 1]), "spearman_R_logV": float(st.spearmanr(R, lv)[0]), "corr_R_logV_worst10pct": float(np.corrcoef(R[worst], lv[worst])[0, 1])}


class JointReturnVol:
    """GJR-t fit on a return history and joint ``(R, log V)`` forecasts from any later state."""

    name = "joint_return_vol"

    def __init__(self, model: str = "gjr", dist: str = "t"):
        if model not in ("garch", "gjr") or dist not in ("normal", "t"):
            raise ValueError("model must be garch or gjr and dist normal or t")
        self.model, self.dist = model, dist

    def fit(self, returns):
        from ..econometrics.garch import fit_garch

        r = sc.as_vector(returns, "returns", min_len=250)
        if np.std(r) <= 0:
            raise ValueError("the returns are constant")
        self.fit_ = fit_garch(pd.Series(r), self.model, self.dist)
        self.n_train_ = len(r)
        return self

    def forecast(self, returns_to_date, horizon: int, n_paths: int = 2000, seed: int = 0) -> dict:
        """Joint forecast from the state after ``returns_to_date`` (the history up to the origin, at least the fitting sample): ``paths`` and the ``(R, log V)`` plane."""
        if not (isinstance(horizon, int) and 5 <= horizon <= 63) or not (isinstance(n_paths, int) and 200 <= n_paths <= 20000):
            raise ValueError("horizon must be a whole number of days from 5 to 63 (a realised volatility needs several days) and n_paths from 200 to 20000")
        r = sc.as_vector(returns_to_date, "returns_to_date", min_len=self.n_train_)
        paths = self.fit_.simulate(horizon, n_paths, seed=seed, returns=r)
        return {"paths": paths, "plane": paths_to_plane(paths)}

    def diagnostics(self) -> dict:
        p = self.fit_.params
        return {"model": self.model, "dist": self.dist, "params": {k: float(v) for k, v in p.items()}, "persistence": float(self.fit_.persistence), "loglik": float(self.fit_.loglik), "n_train": self.n_train_}


def _baseline_blocks(r_train: np.ndarray, horizon: int) -> np.ndarray:
    nb = len(r_train) // horizon
    return paths_to_plane(r_train[len(r_train) - nb * horizon:].reshape(nb, horizon))


@checked_counts(non_negative=('window',), positive=('n_paths', 'refit_every'), whole=('window', 'n_paths', 'refit_every'))
def walk_forward(returns, horizon: int = 10, window: int = 750, step: int | None = None, n_origins: int = 24, n_paths: int = 1500, refit_every: int = 4, seed: int = 0, oracle=None) -> dict:
    """Walk-forward comparison of the joint GJR-t forecast with the unconditional block law and the independent-margin version. ``oracle``: optional callable ``origin_index -> (n, 2) plane`` (simulated worlds).

    Origins are ``step`` days apart (default ``horizon``, so realised blocks do not overlap) ending ``horizon`` days before the end of the series. The forecast at origin ``t`` uses ``returns[:t]`` only; the
    realised block is ``returns[t:t + horizon]``."""
    r = sc.as_vector(returns, "returns", min_len=window + horizon + 10)
    step = horizon if step is None else step
    if step < horizon:
        raise ValueError("origins closer than the horizon would score overlapping blocks as if they were independent")
    if not (isinstance(n_origins, int) and 4 <= n_origins <= MAX_ORIGINS):
        raise ValueError(f"n_origins must be a whole number from 4 to {MAX_ORIGINS}")
    last = len(r) - horizon
    origins = [last - step * k for k in range(n_origins)][::-1]
    origins = [o for o in origins if o >= window]
    if len(origins) < 4:
        raise ValueError("the series is too short for four origins: lengthen it or shorten window / horizon / step")
    rows, model = [], None
    sums = {k: [] for k in ("joint", "independent", "unconditional", "oracle")}
    crps_R = {k: [] for k in sums}
    crps_V = {k: [] for k in sums}
    for i, t in enumerate(origins):
        past = r[:t]
        if model is None or i % refit_every == 0:
            model = JointReturnVol().fit(past[-window:])
        refit_origin = origins[(i // refit_every) * refit_every]
        hist = r[refit_origin - window:t]                                                    # the fitting sample then the days observed since: nothing after t
        plane = model.forecast(hist, horizon, n_paths, seed=seed + i)["plane"]
        y = realised_plane(r, t, horizon)
        w = 1.0 / np.maximum(_baseline_blocks(past[-window:], horizon).std(axis=0), 1e-12)
        ind = np.column_stack([plane[np.random.default_rng(seed + 10_000 + i).permutation(len(plane)), 0], plane[np.random.default_rng(seed + 20_000 + i).permutation(len(plane)), 1]])
        blocks = _baseline_blocks(past[-window:], horizon)
        unc = blocks[np.random.default_rng(seed + 30_000 + i).integers(0, len(blocks), n_paths)]
        sets = {"joint": plane, "independent": ind, "unconditional": unc}
        if oracle is not None:
            sets["oracle"] = oracle(t)
        for k, s in sets.items():
            sums[k].append(float(sc.energy_score(s[None], y[None], weights=w)[0]))
            crps_R[k].append(float(sc.crps_samples(s[None, :, 0], np.array([y[0]]))[0]))
            crps_V[k].append(float(sc.crps_samples(s[None, :, 1], np.array([y[1]]))[0]))
        rows.append({"origin": int(t), "realised_R": float(y[0]), "realised_V": float(math.exp(y[1])), "forecast_corr": float(np.corrcoef(plane[:, 0], plane[:, 1])[0, 1])})
    out = {"horizon": horizon, "window": window, "n_origins": len(origins), "n_paths": n_paths, "origins": rows,
           "energy_score": {k: float(np.mean(v)) for k, v in sums.items() if v}, "crps_R": {k: float(np.mean(v)) for k, v in crps_R.items() if v}, "crps_logV": {k: float(np.mean(v)) for k, v in crps_V.items() if v},
           "per_origin_energy_score": {k: v for k, v in sums.items() if v}, "note": "origins are spaced by the step (>= horizon) so realised blocks do not overlap; the energy score is on the plane (R, log V) weighted by the inverse standard deviations of the training window"}
    out["parameters"] = model.diagnostics()
    return out
