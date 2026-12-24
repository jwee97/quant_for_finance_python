"""Multiple-testing-adjusted alpha discovery (MASTER_SPEC 13).

Try enough signals and some will look good by chance: with ``K`` independent null signals the chance that at least one has ``p < 0.05`` is ``1 - 0.95^K`` (0.78 for K = 30). :func:`discover` takes a
whole family of candidate signals, computes each one's rank-IC series and HAC t statistic, and reports the unadjusted p-value next to every adjustment that applies:

* Bonferroni and Holm (family-wise error rate; Holm is uniformly more powerful, both need no independence assumption),
* Benjamini-Hochberg (false discovery rate, valid for independent or positively dependent tests) and Benjamini-Yekutieli (any dependence, at the price of the factor ``sum 1/i``),
* Sidak with the *effective* number of independent tests (participation ratio of the eigenvalues of the correlation matrix of the IC series: a heuristic; correlated signals are fewer tests),
* White's Reality Check (reused from :mod:`src.validation.multiple_testing`) on the matrix of IC series: one p-value for "no signal has a positive mean IC",
* the anytime-valid route: a betting e-process on each signal's IC series thinned to non-overlapping windows (reused from :mod:`src.validation.sequential`) with the e-BH procedure, which controls the FDR under
  arbitrary dependence (Wang and Ramdas) and remains valid if the data are watched while they arrive,
* the Harvey-Liu-Zhu rule of thumb ``|t| > 3.0`` (a convention derived from the number of factors tried in the literature, not a theorem for YOUR family).

:func:`simulate_discovery` runs the whole thing on seeded synthetic families with a known set of true signals and reports the family-wise error rate, the false discovery proportion and the power with Wilson
intervals, and the rate at which unadjusted p-values would have produced a false discovery. Selection from the same family on the same data is what the corrections are for; they do NOT correct for looking at
other data sets, other families, or earlier versions of the same signals.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts, MAX_COUNT

import numpy as np
import pandas as pd
from scipy import stats

from ..models.regression import cross_sectional_ic
from ..validation import multiple_testing as mt
from ..validation import sequential as sq
from . import ic as icm


@checked_counts(non_negative=('skip',), whole=('skip',))
@checked_counts(finite=('skip',), maximum={'skip': MAX_COUNT})
def signal_library(prices: pd.DataFrame, momentum=(63, 126, 252), skip: int = 21, reversal=(5, 10, 21), vol=(21, 63, 126), trend=(50, 100, 200), high=(126, 252)) -> dict[str, pd.DataFrame]:
    """A library of price-based signals, each known at the close of its date (only prices up to that date): ``mom_L`` (return from ``t-L`` to ``t-skip``), ``rev_L`` (minus the ``L``-day return), ``lowvol_L``
    (minus the ``L``-day return volatility), ``trend_L`` (price over its ``L``-day mean minus one), ``high_L`` (price over its ``L``-day maximum). Built to be searched over: the family size is the number of
    entries, and the correction must use all of it."""
    r = prices.pct_change()
    out = {}
    for L in momentum:
        out[f"mom_{L}"] = prices.shift(skip) / prices.shift(L) - 1.0
    for L in reversal:
        out[f"rev_{L}"] = -(prices / prices.shift(L) - 1.0)
    for L in vol:
        out[f"lowvol_{L}"] = -r.rolling(L, min_periods=max(L // 2, 5)).std()
    for L in trend:
        out[f"trend_{L}"] = prices / prices.rolling(L, min_periods=max(L // 2, 5)).mean() - 1.0
    for L in high:
        out[f"high_{L}"] = prices / prices.rolling(L, min_periods=max(L // 2, 5)).max()
    return out


def _bh(p: np.ndarray, by: bool = False) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    c = np.sum(1.0 / np.arange(1, m + 1)) if by else 1.0
    q = np.empty(m)
    ranked = p[order] * m * c / np.arange(1, m + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    return q


def _holm(p: np.ndarray) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order]).clip(max=1.0)
    out = np.empty(m)
    out[order] = adj
    return out


def effective_tests(ic_matrix: pd.DataFrame) -> float:
    """The participation ratio of the eigenvalues of the correlation matrix of the IC series: between 1 (identical series) and K (uncorrelated)."""
    C = ic_matrix.dropna().corr().to_numpy()
    ev = np.clip(np.linalg.eigvalsh(np.nan_to_num(C)), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum()) if (ev ** 2).sum() > 0 else float("nan")


@checked_counts(positive=('horizon',), whole=('horizon',))
def discover(signals: dict[str, pd.DataFrame], forward: pd.DataFrame, horizon: int = 1, alpha: float = 0.05, ic_method: str = "spearman", min_assets: int = 5, bound: float = 0.5, reality_check: bool = True,
             n_boot: int = 500, seed: int = 7) -> dict:
    """Evaluate a family of signals and adjust for having tried all of them. See the module docstring for the procedures. One row per signal, sorted by unadjusted p.

    The IC series of overlapping forward windows (``horizon > 1``) are dependent: the t statistics are HAC (``horizon - 1`` lags) and the e-processes use every ``horizon``-th IC. ``bound`` is the
    clip applied to the IC for the e-process (clipped values are counted)."""
    if len(signals) < 2:
        raise ValueError("a family needs at least two signals (a single test has nothing to adjust for)")
    ics = pd.DataFrame({k: cross_sectional_ic(v, forward, ic_method, min_assets) for k, v in signals.items()})
    ics = ics.dropna(how="all")
    if len(ics) < 60:
        raise ValueError(f"only {len(ics)} dates have an IC; at least 60 are needed")
    names = list(ics.columns)
    K = len(names)
    lags = max(int(horizon) - 1, 0)
    rows = {}
    for k in names:
        x = ics[k].dropna().to_numpy()
        se = icm._newey_west_se(x, lags) if len(x) > 3 else np.nan
        t = x.mean() / se if se and se > 0 else np.nan
        rows[k] = {"mean_ic": float(x.mean()), "n": int(len(x)), "t": float(t), "p_two_sided": float(2 * stats.norm.sf(abs(t))) if np.isfinite(t) else 1.0, "p_one_sided": float(stats.norm.sf(t)) if np.isfinite(t) else 1.0}
    tab = pd.DataFrame(rows).T
    p = tab["p_two_sided"].to_numpy()
    meff = effective_tests(ics)
    tab["p_bonferroni"] = np.minimum(p * K, 1.0)
    tab["p_holm"] = _holm(p)
    tab["q_bh"] = _bh(p)
    tab["q_by"] = _bh(p, by=True)
    tab["p_sidak_meff"] = 1.0 - (1.0 - p) ** max(meff, 1.0)
    # anytime-valid: a betting e-process on the thinned IC series for each direction; for the two-sided null "mean IC = 0" the average of the two directions' e-processes is an e-process (no look at the sign of the data)
    thin = max(int(horizon), 1)
    e_final, n_clip, e_any_p = [], 0, []
    for k in names:
        x = ics[k].dropna().iloc[::thin].to_numpy()
        up = sq.mixture_e_process(x, 0.0, -bound, bound, side="greater", clip=True)
        dn = sq.mixture_e_process(x, 0.0, -bound, bound, side="less", clip=True)
        n_clip += up.n_clipped
        mix = 0.5 * (up.e + dn.e)
        e_final.append(float(mix[-1]))
        e_any_p.append(float(min(1.0, 1.0 / max(mix.max(), 1e-300))))
    tab["e_value"] = e_final
    tab["p_anytime_valid"] = np.minimum(e_any_p, 1.0)
    eb = sq.e_bh(np.maximum(np.array(e_final), 1e-300), alpha)
    tab["rejected_ebh"] = eb["rejected"]
    tab["passes_hlz_t3"] = tab["t"].abs() > 3.0
    for c, th in (("rejected_bonferroni", "p_bonferroni"), ("rejected_holm", "p_holm"), ("rejected_bh", "q_bh"), ("rejected_by", "q_by"), ("rejected_sidak_meff", "p_sidak_meff")):
        tab[c] = tab[th] < alpha
    tab["unadjusted_significant"] = tab["p_two_sided"] < alpha
    tab = tab.sort_values("p_two_sided")
    out = {"table": tab, "n_signals": int(K), "n_dates": int(len(ics)), "effective_tests": meff, "alpha": float(alpha), "horizon": int(horizon), "e_bh": {"n_rejected": int(eb["n_rejected"]), "guarantee": eb["guarantee"]},
           "counts": {c: int(tab[c].sum()) for c in ("unadjusted_significant", "rejected_bonferroni", "rejected_holm", "rejected_bh", "rejected_by", "rejected_sidak_meff", "rejected_ebh", "passes_hlz_t3")},
           "expected_max_abs_t_if_all_null": float(stats.norm.ppf((1 + 0.5 ** (1.0 / max(meff, 1.0))) / 2)), "n_clipped_for_e": int(n_clip),
           "best": {"name": str(tab.index[0]), "t": float(tab["t"].iloc[0]), "p_unadjusted": float(tab["p_two_sided"].iloc[0]), "p_holm": float(tab["p_holm"].iloc[0])}}
    if reality_check:
        M = ics.dropna().to_numpy()
        block = max(5.0, float(len(M) ** (1.0 / 3.0)))
        rc = mt.white_reality_check(M, n_samples=int(n_boot), mean_block=block, seed=seed)
        out["reality_check"] = {"p_value": rc["p_value"], "best": names[rc["best_index"]], "best_mean_ic": rc["best_mean"], "mean_block": block}
    return out


def null_family(n_signals: int, n_assets: int, n_dates: int, true_ic: float = 0.0, n_true: int = 0, rng=None):
    """A synthetic family: iid standard-normal signals and a return in which the first ``n_true`` signals have population IC about ``true_ic`` (``y = b z_k summed + noise`` with ``b = true_ic / sqrt(1 - n_true true_ic^2)``)."""
    rng = np.random.default_rng(rng)
    Z = rng.standard_normal((n_signals, n_dates, n_assets))
    b = true_ic / np.sqrt(max(1 - n_true * true_ic ** 2, 1e-9)) if n_true else 0.0
    y = rng.standard_normal((n_dates, n_assets)) + (b * Z[:n_true].sum(axis=0) if n_true else 0.0)
    idx = pd.bdate_range("2015-01-01", periods=n_dates)
    cols = [f"A{i}" for i in range(n_assets)]
    sig = {f"sig_{k:03d}": pd.DataFrame(Z[k], index=idx, columns=cols) for k in range(n_signals)}
    return sig, pd.DataFrame(y, index=idx, columns=cols)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def simulate_discovery(n_signals: int = 30, n_true: int = 0, true_ic: float = 0.0, n_assets: int = 50, n_dates: int = 250, reps: int = 60, alpha: float = 0.05, seed: int = 0) -> dict:
    """Error rates of the procedures on seeded synthetic families. For each procedure: the family-wise error rate (any false discovery), the mean false discovery proportion, and the power (share of true
    signals found), with Wilson intervals for the rates over ``reps`` families."""
    rng = np.random.default_rng(seed)
    procs = ["unadjusted_significant", "rejected_bonferroni", "rejected_holm", "rejected_bh", "rejected_by", "rejected_sidak_meff", "rejected_ebh"]
    any_false = {p: 0 for p in procs}
    fdp = {p: [] for p in procs}
    power = {p: [] for p in procs}
    for _ in range(int(reps)):
        sig, fwd = null_family(n_signals, n_assets, n_dates, true_ic, n_true, rng)
        d = discover(sig, fwd, alpha=alpha, reality_check=False)
        tab = d["table"]
        truth = tab.index.str.slice(4).astype(int) < n_true
        for p in procs:
            rej = tab[p].to_numpy(dtype=bool)
            false = rej & ~np.asarray(truth)
            any_false[p] += bool(false.any())
            fdp[p].append(false.sum() / max(rej.sum(), 1))
            if n_true:
                power[p].append((rej & np.asarray(truth)).sum() / n_true)
    res = {}
    for p in procs:
        res[p] = {"fwer": any_false[p] / reps, "fwer_ci95": wilson(any_false[p], reps), "mean_fdp": float(np.mean(fdp[p])), "power": float(np.mean(power[p])) if n_true else None}
    return {"reps": int(reps), "n_signals": int(n_signals), "n_true": int(n_true), "true_ic": float(true_ic), "n_assets": int(n_assets), "n_dates": int(n_dates), "alpha": float(alpha), "procedures": res,
            "unadjusted_fwer_theory": float(1 - (1 - alpha) ** (n_signals - n_true)), "label": "SIMULATED families with iid signals; error rates are properties of the procedures, not of any market"}
