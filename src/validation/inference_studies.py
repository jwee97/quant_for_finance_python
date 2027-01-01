"""Synthetic generators and replication tasks for the Phase II inference studies (P28.4.03, P28.4.01, P28.4.02, P28.5.02, P28.8.04, P26.00.04).

Every function is ``task(rng, **params) -> dict`` for ``validation.simulation_harness.run_study``. All data are drawn from the stated generators: results are 'simulation recovery under assumed generator'."""

from __future__ import annotations

import math
import numpy as np
from scipy import stats

from ..probability import resampling as rs
from ..utils.numeric import checked_counts
from . import dependent_resampling as dr
from . import dm_tests as dm
from . import model_confidence_set as mcs
from . import selection_leakage as sl
from . import testing_frontdoor as tf
from . import inference_report as ir

ALPHA = 0.05


# ---------------------------------------------------------------------------------------------------------------------------- generators
@checked_counts(positive=("n",), non_negative=("burn",), whole=("n", "burn"), error=ValueError)
def ar1(rng, n: int, rho: float, burn: int = 200) -> np.ndarray:
    e = rng.standard_normal(n + burn)
    x = np.empty(n + burn)
    x[0] = e[0]
    for t in range(1, n + burn):
        x[t] = rho * x[t - 1] + e[t]
    return x[burn:]


@checked_counts(positive=("n",), non_negative=("burn",), whole=("n", "burn"), error=ValueError)
def garch11(rng, n: int, omega: float = 0.1, a: float = 0.1, b: float = 0.85, burn: int = 500) -> np.ndarray:
    z = rng.standard_normal(n + burn)
    h = omega / (1 - a - b)
    x = np.empty(n + burn)
    for t in range(n + burn):
        x[t] = np.sqrt(h) * z[t]
        h = omega + a * x[t] ** 2 + b * h
    return x[burn:]


@checked_counts(positive=("n", "trunc"), whole=("n", "trunc"), error=ValueError)
def arfima0d0(rng, n: int, d: float = 0.3, trunc: int = 400) -> np.ndarray:
    psi = np.ones(trunc)
    for j in range(1, trunc):
        psi[j] = psi[j - 1] * (j - 1 + d) / j
    e = rng.standard_normal(n + trunc)
    return np.convolve(e, psi, mode="full")[trunc: trunc + n]


@checked_counts(positive=("n",), non_negative=("burn",), whole=("n", "burn"), error=ValueError)
def regime_switching(rng, n: int, stay: float = 0.95, mu: float = 0.5, s_lo: float = 0.5, s_hi: float = 1.5, burn: int = 200) -> np.ndarray:
    s = np.empty(n + burn, dtype=int)
    s[0] = rng.integers(0, 2)
    u = rng.random(n + burn)
    for t in range(1, n + burn):
        s[t] = s[t - 1] if u[t] < stay else 1 - s[t - 1]
    m = np.where(s == 0, mu, -mu)
    sd = np.where(s == 0, s_lo, s_hi)
    return (m + sd * rng.standard_normal(n + burn))[burn:]


GENERATORS = {"garch": garch11, "long_memory": arfima0d0, "regime_switching": regime_switching}
TRUTH_VAR = {"ar1": lambda rho: 1.0 / (1.0 - rho ** 2)}


# ---------------------------------------------------------------------------------------------------------------------------- DM / HLN
@checked_counts(positive=("h", "n"), whole=("h", "n"), error=ValueError)
def dm_size_task(rng, h: int, n: int) -> dict:
    """Equal accuracy: independent MA(h-1) forecast errors with the same variance, squared loss."""
    out = {}
    e = [np.convolve(rng.standard_normal(n + h - 1), np.ones(h), mode="valid") for _ in range(2)]
    a, b = e[0] ** 2, e[1] ** 2
    r0 = dm.diebold_mariano(a, b, horizon=h, hln=False)
    r1 = dm.diebold_mariano(a, b, horizon=h, hln=True)
    out["reject_dm_normal"] = bool(r0["p_value"] < ALPHA)
    out["reject_dm_hln"] = bool(r1["p_value"] < ALPHA)
    out["reject_dm_t_no_factor"] = bool(2 * stats.t.sf(abs(r0["statistic"]), n - 1) < ALPHA)
    return out


@checked_counts(positive=("n",), whole=("n",), error=ValueError)
def dm_heavy_tail_task(rng, n: int, df: float = 3.0) -> dict:
    d = rng.standard_t(df, n)
    r0 = dm.diebold_mariano(d, np.zeros(n), horizon=1, hln=False)
    r1 = dm.diebold_mariano(d, np.zeros(n), horizon=1, hln=True)
    return {"reject_dm_normal": bool(r0["p_value"] < ALPHA), "reject_dm_hln": bool(r1["p_value"] < ALPHA)}


@checked_counts(positive=("window", "n_forecast"), whole=("window", "n_forecast"), error=ValueError)
def clark_west_task(rng, beta: float, window: int = 40, n_forecast: int = 100) -> dict:
    """y_{t+1} = beta x_t + eps. Restricted forecast 0; unrestricted beta_hat x_t with beta_hat from a rolling window (no intercept)."""
    T = window + n_forecast
    x = rng.standard_normal(T + 1)
    y = beta * x[:-1] + rng.standard_normal(T)
    xy, xx = np.cumsum(np.concatenate([[0.0], x[:-1] * y])), np.cumsum(np.concatenate([[0.0], x[:-1] ** 2]))
    t = np.arange(window, T)
    bhat = (xy[t] - xy[t - window]) / (xx[t] - xx[t - window])
    f2 = bhat * x[:-1][t]
    yt = y[t]
    cw = dm.clark_west(yt, np.zeros(n_forecast), f2)
    naive = dm.diebold_mariano((yt) ** 2, (yt - f2) ** 2, horizon=1, hln=False, alternative="greater")
    return {"reject_clark_west": bool(cw["p_value"] < ALPHA), "reject_naive_dm": bool(naive["p_value"] < ALPHA)}


@checked_counts(positive=("n",), whole=("n",), error=ValueError)
def gw_task(rng, n: int, delta: float) -> dict:
    """Loss differential d_t = delta * x_t + eps_t with x_t = +-1 known at the forecast origin (unconditional mean 0): the conditional test sees it, the unconditional one does not."""
    x = rng.choice([-1.0, 1.0], n)
    d = delta * x + rng.standard_normal(n)
    gw = dm.giacomini_white(d, np.zeros(n), np.column_stack([np.ones(n), x]))
    gw0 = dm.giacomini_white(d, np.zeros(n), None)
    udm = dm.diebold_mariano(d, np.zeros(n), horizon=1, hln=False)
    return {"reject_gw_conditional": bool(gw["p_value"] < ALPHA), "reject_gw_constant": bool(gw0["p_value"] < ALPHA), "reject_dm": bool(udm["p_value"] < ALPHA)}


# ---------------------------------------------------------------------------------------------------------------------------- MCS
@checked_counts(positive=("n", "k"), non_negative=("burn",), whole=("n", "k", "burn"), error=ValueError)
def ar1_columns(rng, n: int, k: int, rho: float, burn: int = 100) -> np.ndarray:
    e = rng.standard_normal((n + burn, k))
    x = np.zeros_like(e)
    for t in range(1, n + burn):
        x[t] = rho * x[t - 1] + e[t]
    return x[burn:]


@checked_counts(positive=("n", "m", "n_boot"), whole=("n", "m", "n_boot"), error=ValueError)
def mcs_task(rng, n: int, m: int, shift: float, statistic: str, alpha: float = 0.10, n_boot: int = 499, rho: float = 0.0, block_rule: str = "auto") -> dict:
    """m models, losses chi-square(1) (``rho`` = 0: i.i.d.; otherwise the square of an AR(1) with coefficient ``rho``, an assumption violation of the i.i.d. benchmark); the LAST model's loss is raised by ``shift``
    (0: all equal). Seed of the bootstrap comes from the replication's stream."""
    if isinstance(shift, (bool, np.bool_)) or not isinstance(shift, (int, float, np.number)) or not np.isfinite(shift):
        raise ValueError(f"shift must be a finite number (negative allowed), got {shift!r}")
    if rho == 0.0:
        L = rng.standard_normal((n, m)) ** 2
    else:
        L = ar1_columns(rng, n, m, rho) ** 2
    L[:, -1] += shift
    r = mcs.model_confidence_set(L, alpha, statistic, n_boot, seed=int(rng.integers(0, 2 ** 31 - 1)), block_rule=block_rule)
    inside = set(r["members"])
    best = {f"model_{i}" for i in range(m - 1)} if shift > 0 else {f"model_{i}" for i in range(m)}
    return {"all_best_inside": bool(best <= inside), "dominated_eliminated": bool(f"model_{m - 1}" not in inside), "size_of_set": float(len(inside))}


# ---------------------------------------------------------------------------------------------------------------------------- bootstrap coverage
def _truth(generator: str, rho: float | None, stat: str) -> float:
    if stat == "mean" or stat == "sharpe":
        return 0.0
    if generator == "ar1":
        return 1.0 / (1.0 - rho ** 2)
    raise ValueError("variance truth known only for AR(1)")


@checked_counts(positive=("n", "n_boot"), whole=("n", "n_boot"), error=ValueError)
def coverage_ar1_task(rng, n: int, rho: float, methods: tuple, n_boot: int = 199, stats_: tuple = ("mean", "variance", "sharpe")) -> dict:
    x = ar1(rng, n, rho)
    out = {}
    for m in methods:
        for s in stats_:
            seed = int(rng.integers(0, 2 ** 31 - 1))
            try:
                r = dr.dependent_interval(x, s, m, 0.95, n_boot=n_boot, seed=seed, guard_iid=False)
                tr = _truth("ar1", rho, s)
                out[f"{m}.{s}.covered"] = bool(r["lower"] <= tr <= r["upper"])
                out[f"{m}.{s}.width"] = float(r["upper"] - r["lower"])
            except Exception:
                out[f"{m}.{s}.covered"] = None
    return out


@checked_counts(positive=("n", "n_boot"), whole=("n", "n_boot"), error=ValueError)
def coverage_other_task(rng, generator: str, n: int, methods: tuple, n_boot: int = 199) -> dict:
    x = GENERATORS[generator](rng, n)
    out = {}
    for m in methods:
        seed = int(rng.integers(0, 2 ** 31 - 1))
        try:
            r = dr.dependent_interval(x, "mean", m, 0.95, n_boot=n_boot, seed=seed, guard_iid=False)
            out[f"{m}.covered"] = bool(r["lower"] <= 0.0 <= r["upper"])
        except Exception:
            out[f"{m}.covered"] = None
    return out


@checked_counts(positive=("n", "n_boot"), whole=("n", "n_boot"), error=ValueError)
def mean_interval_task(rng, n: int, rho: float, n_boot: int = 199) -> dict:
    """P26.00.04: classical i.i.d. t interval vs HAC vs stationary bootstrap for the mean of an AR(1)."""
    from . import inference_adapter as ia

    x = ar1(rng, n, rho)
    se = x.std(ddof=1) / np.sqrt(n)
    crit = stats.t.ppf(0.975, n - 1)
    hac = ia.series_interval(x, "mean", "hac")
    plain = ia.series_interval(x, "mean", "hac", prewhiten=False)
    sb = ia.series_interval(x, "mean", "stationary", n_boot=n_boot, seed=int(rng.integers(0, 2 ** 31 - 1)))
    return {"iid_t.covered": bool(abs(x.mean()) <= crit * se), "hac.covered": bool(hac["lower"] <= 0 <= hac["upper"]), "hac_plain.covered": bool(plain["lower"] <= 0 <= plain["upper"]), "stationary.covered": bool(sb["lower"] <= 0 <= sb["upper"])}


@checked_counts(positive=("n", "n_boot"), whole=("n", "n_boot"), error=ValueError)
def studentised_task(rng, n: int, rho: float, n_boot: int = 199) -> dict:
    """P26.00.04 (Wave 3h): coverage of the studentised stationary-bootstrap interval for the mean of an AR(1), beside the prewhitened HAC interval and the percentile bootstrap interval of the same data."""
    from . import inference_adapter as ia

    x = ar1(rng, n, rho)
    seed = int(rng.integers(0, 2 ** 31 - 1))
    t = ia.series_interval(x, "mean", "studentised", n_boot=n_boot, seed=seed)
    hac = ia.series_interval(x, "mean", "hac")
    pc = ia.series_interval(x, "mean", "stationary", n_boot=n_boot, seed=seed)
    return {"studentised.covered": bool(t["lower"] <= 0 <= t["upper"]), "hac.covered": bool(hac["lower"] <= 0 <= hac["upper"]), "stationary.covered": bool(pc["lower"] <= 0 <= pc["upper"])}


@checked_counts(positive=("n",), whole=("n",), error=ValueError)
def block_length_task(rng, n: int, rho: float) -> dict:
    x = ar1(rng, n, rho)
    return {"stationary_estimate": float(rs.optimal_block_length(x, "stationary")), "circular_estimate": float(rs.optimal_block_length(x, "circular"))}


# ---------------------------------------------------------------------------------------------------------------------------- leakage controls
def leakage_task(rng, control: str, n: int = 240, p: int = 8, n_train: int = 160, n_scrambles: int = 3) -> dict:
    X = rng.standard_normal((n, p))
    y = 0.4 * X[:, 0] + rng.standard_normal(n)
    r = sl.selection_leakage_test(sl.ALL_CONTROLS[control], X, y, n_train, n_scrambles=n_scrambles, seed=int(rng.integers(0, 2 ** 31 - 1)))
    return {"passed": bool(r["passed"]), "leak_detected": bool(r["status"] == "leak_detected"), "inconclusive": bool(r["status"] == "inconclusive")}


# ---------------------------------------------------------------------------------------------------------------------------- multiple-testing front door (P28.3.x)
FDR_METHODS = ("bonferroni", "holm", "bh", "by", "storey", "e_bh")


@checked_counts(positive=("m",), whole=("m",), error=ValueError)
def fdr_task(rng, m: int = 60, pi1: float = 0.2, mu: float = 3.0, rho: float = 0.0, alpha: float = 0.10) -> dict:
    """One replication of m one-sided z-tests with a share ``pi1`` of true effects of size ``mu`` and equicorrelation ``rho`` >= 0 among the test statistics (positive regression dependence, so BH is valid).
    Every procedure is run through ``validation.testing_frontdoor.multiple_testing``. e-values are the likelihood ratios exp(mu z - mu^2 / 2) of the alternative N(mu, 1) against N(0, 1): valid e-values under the nulls
    (E = 1), so e-BH applies under any dependence. Returns per procedure the false discovery proportion, whether any null was rejected (FWER event) and the power (share of true effects rejected)."""
    z = np.sqrt(rho) * rng.standard_normal() + np.sqrt(1.0 - rho) * rng.standard_normal(m)
    k = int(round(pi1 * m))
    truth = np.zeros(m, dtype=bool)
    truth[:k] = True
    z = z + mu * truth
    p = stats.norm.sf(z)
    e = np.exp(mu * z - mu * mu / 2.0)
    out = {}
    for meth in FDR_METHODS:
        r = tf.multiple_testing(meth, e=e.tolist(), alpha=alpha) if meth == "e_bh" else tf.multiple_testing(meth, p=p.tolist(), alpha=alpha)
        rej = np.asarray(r.rejected, dtype=bool)
        nr = int(rej.sum())
        out[f"{meth}.fdp"] = float((rej & ~truth).sum() / nr) if nr else 0.0
        out[f"{meth}.any_false"] = bool((rej & ~truth).any())
        out[f"{meth}.power"] = float((rej & truth).sum() / k) if k else 0.0
    return out


# ---------------------------------------------------------------------------------------------------------------------------- panel intervals (P26.00.04)
@checked_counts(positive=("n_entities", "n_periods"), whole=("n_entities", "n_periods"), error=ValueError)
def panel_task(rng, n_entities: int = 30, n_periods: int = 30, rho: float = 0.5, entity_sd: float = 1.0, period_sd: float = 1.0, level: float = 0.95) -> dict:
    """x_it = a_i + f_t + u_it with an entity effect (sd ``entity_sd``), a common period shock (sd ``period_sd``) and AR(1) idiosyncratic noise (``rho``); the true mean is 0. Coverage of the White (i.i.d.),
    entity-clustered, time-clustered and two-way clustered intervals for the panel mean."""
    a = rng.standard_normal(n_entities) * entity_sd
    f = rng.standard_normal(n_periods) * period_sd
    u = ar1_columns(rng, n_periods, n_entities, rho)
    X = a[None, :] + f[:, None] + u
    ent = np.tile(np.arange(n_entities), n_periods)
    tim = np.repeat(np.arange(n_periods), n_entities)
    out = {}
    for c in ("none", "entity", "time", "two_way"):
        r = ir.panel_interval(X.ravel(), ent, tim, c, level)
        out[f"{c}.covered"] = bool(r["lower"] <= 0.0 <= r["upper"])
        out[f"{c}.width"] = float(r["upper"] - r["lower"])
    return out
