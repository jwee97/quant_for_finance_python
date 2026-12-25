"""The statistical evidence engine: sequential (anytime-valid) evidence next to the fixed-sample procedures the platform already had, on the same candidates, with what each one assumes.

``candidate_evidence``  a set of candidate return streams: per-candidate e-values and e-BH next to White's Reality Check, Hansen's SPA, HAC t-tests with Benjamini-Hochberg, the deflated Sharpe
                        ratio of the best candidate and the probability of backtest overfitting.
``ledger_evidence``     the prospective forecast ledger (``ml.prospective``): a sequential test and a decay detector on the rank IC of settled decisions, thinned to non-overlapping outcomes.
``series_evidence``     any bounded series (excess return, IC, loss difference): the sequential analysis the Statistical Evidence page shows.

Nothing here decides anything: the numbers are what the stated assumptions support. The fixed-sample procedures are read once at the end of the sample; the sequential ones may be read at any time.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd
from scipy import stats

from ..stats import inference as inf
from . import cpcv as cv
from . import forecast_tests as ft
from . import multiple_testing as mt
from . import sequential as sq
from src.utils.timeparse import as_datetime64, as_timestamp

FIXED_SAMPLE_ASSUMPTIONS: dict[str, dict] = {
    "white_reality_check": {
        "label": "White's Reality Check", "guarantee": "asymptotic p-value that the best of K candidates has no positive expected excess return; read ONCE at the end of the sample",
        "null": "no candidate has a positive expected excess return (unconditional means)", "bounded": "no", "dependence": "strictly stationary, weakly dependent (stationary bootstrap, mean block 21 days by default)",
        "moments": "finite variance; over-rejects in small samples with long blocks (see validation.replication.SMALL_SAMPLE_SIZE)", "reference": "White (2000), Econometrica 68(5)",
    },
    "hansen_spa": {
        "label": "Hansen's SPA test", "guarantee": "asymptotic p-value, studentised and less sensitive to poor candidates than the Reality Check; read ONCE", "null": "no candidate is better than the benchmark",
        "bounded": "no", "dependence": "stationary, weakly dependent (stationary bootstrap)", "moments": "finite variance", "reference": "Hansen (2005), Journal of Business and Economic Statistics 23(4)",
    },
    "hac_t_bh": {
        "label": "HAC t-tests with Benjamini-Hochberg", "guarantee": "FDR <= alpha for independent or positively dependent (PRDS) test statistics; read ONCE", "null": "each candidate's mean excess return is zero",
        "bounded": "no", "dependence": "Newey-West for serial dependence within a candidate; BH needs independence or PRDS ACROSS candidates, which correlated strategies approximately but not provably satisfy",
        "moments": "finite variance; the normal approximation is poor for heavy tails", "reference": "Newey and West (1987); Benjamini and Hochberg (1995), JRSSB 57(1)",
    },
    "deflated_sharpe": {
        "label": "Deflated Sharpe ratio", "guarantee": "probability that the best candidate's Sharpe ratio exceeds the maximum expected from K candidates of no skill; read ONCE", "null": "true Sharpe ratio no greater than the expected maximum of K trials",
        "bounded": "no", "dependence": "returns treated as i.i.d. with skew and kurtosis correction; the effective number of independent trials is an input", "moments": "finite fourth moment",
        "reference": "Bailey and Lopez de Prado (2014), Journal of Portfolio Management 40(5)",
    },
    "cpcv_selection": {
        "label": "CPCV distribution of the selected candidate", "guarantee": "none in the sense of a test: the out-of-sample Sharpe distribution of the rule 'pick the in-sample best candidate' over all combinatorial purged splits",
        "null": "n/a (descriptive)", "bounded": "no", "dependence": "groups are contiguous blocks; observations within a purge/embargo window of a test group are dropped from training (horizon and embargo are inputs)",
        "moments": "finite variance for the Sharpe ratios", "reference": "Lopez de Prado (2018), Advances in Financial Machine Learning, ch. 12 (combinatorial purged cross-validation); platform implementation validation/cpcv.py",
    },
    "permutation_max_t": {
        "label": "Block sign-flip permutation test of the best candidate (max-t)", "guarantee": "approximately exact p-value for the largest studentised mean among K candidates under a symmetry null; read ONCE",
        "null": "each candidate's daily returns are symmetric about zero (so flipping the sign of a whole block leaves their joint law unchanged)", "bounded": "no",
        "dependence": "blocks of the stated length absorb serial dependence; the SAME flips are applied to every candidate so cross-correlation is preserved",
        "moments": "finite variance; a skewed return distribution violates the symmetry null even when the mean is zero", "reference": "sign-flip (randomisation) tests: Lehmann and Romano, Testing Statistical Hypotheses, ch. 15; block version after Politis and Romano (1994) for the dependence structure",
    },
    "pbo_cscv": {
        "label": "Probability of backtest overfitting (CSCV)", "guarantee": "none in the sense of a test: the share of symmetric splits in which the in-sample best ranks at or below the out-of-sample median", "null": "n/a (descriptive)",
        "bounded": "no", "dependence": "blocks treated as exchangeable", "moments": "n/a", "reference": "Bailey, Borwein, Lopez de Prado and Zhu (2017), Journal of Computational Finance 20(4)",
    },
}


@checked_counts(non_negative=('embargo', 'horizon'), whole=('embargo', 'horizon'))
def cpcv_selection(matrix, n_groups: int = 6, n_test_groups: int = 2, embargo: int = 0, horizon: int = 1, annualise: float = 252.0) -> dict:
    """Out-of-sample behaviour of 'choose the in-sample best candidate' under combinatorial purged cross-validation.

    For every split the candidate with the highest in-sample Sharpe ratio on the purged training observations is chosen and its returns on the test groups recorded. Reported: the distribution over splits of the
    chosen candidate's out-of-sample Sharpe ratio, the share of splits at or below zero, the out-of-sample Sharpe of an *average* candidate (what selection should beat), and the Sharpe ratios of the
    ``C(N-1, k-1)`` assembled out-of-sample paths of the selection rule.
    """
    x = np.asarray(matrix, float)
    n, k = x.shape
    if k < 2:
        raise ValueError("selection needs at least two candidates")
    splits = cv.cpcv_splits(n, n_groups, n_test_groups, horizon=horizon, embargo=embargo)

    def sharpe(a: np.ndarray) -> np.ndarray:
        sd = a.std(axis=0, ddof=1)
        return np.where(sd > 1e-14, a.mean(axis=0) / np.where(sd > 1e-14, sd, 1.0) * np.sqrt(annualise), 0.0)

    chosen, oos_sel, oos_avg, picks = [], [], [], []
    for sp in splits:
        if len(sp.train) < 30 or len(sp.test) < 10:
            raise ValueError("a CPCV split has too few observations: use fewer groups or a shorter horizon/embargo")
        best = int(np.argmax(sharpe(x[sp.train])))
        picks.append(best)
        oos = sharpe(x[sp.test])
        oos_sel.append(float(oos[best]))
        oos_avg.append(float(oos.mean()))
        chosen.append(x[sp.test, best])
    paths = cv.assemble_paths(n, splits, chosen, n_groups, n_test_groups)
    path_sharpes = [float(np.mean(p) / np.std(p, ddof=1) * np.sqrt(annualise)) for p in paths if np.all(np.isfinite(p)) and np.std(p, ddof=1) > 0]
    oos_sel = np.array(oos_sel)
    counts = np.bincount(picks, minlength=k)
    return {"n_splits": len(splits), "n_groups": n_groups, "n_test_groups": n_test_groups, "embargo": embargo, "horizon": horizon, "n_paths": cv.n_paths(n_groups, n_test_groups),
            "oos_sharpe_selected": {"mean": float(oos_sel.mean()), "median": float(np.median(oos_sel)), "p05": float(np.quantile(oos_sel, 0.05)), "p95": float(np.quantile(oos_sel, 0.95)), "share_at_or_below_zero": float((oos_sel <= 0).mean())},
            "oos_sharpe_average_candidate": float(np.mean(oos_avg)), "selection_gain": float(oos_sel.mean() - np.mean(oos_avg)), "path_sharpes": path_sharpes,
            "path_sharpe_mean": float(np.mean(path_sharpes)) if path_sharpes else None, "selection_counts": counts.tolist(), "annualisation": annualise}


def permutation_max_t(matrix, n_perm: int = 2000, block: int | None = None, seed: int = 7) -> dict:
    """Block sign-flip permutation test of the best of K candidates: the statistic is ``max_k sqrt(n) mean_k / sd_k`` and the null distribution comes from flipping the sign of whole blocks of the data with
    independent fair signs, the same flips for every candidate. Valid under the symmetry null described in ``FIXED_SAMPLE_ASSUMPTIONS['permutation_max_t']``; p = (1 + #{null >= observed}) / (n_perm + 1)."""
    x = np.asarray(matrix, float)
    n, k = x.shape
    if n < 30:
        raise ValueError("at least 30 observations are needed")
    block = max(1, int(round(n ** (1.0 / 3.0)))) if block is None else int(block)
    if not 1 <= block <= n // 4:
        raise ValueError("block must be between 1 and a quarter of the sample")
    sd = np.maximum(x.std(axis=0, ddof=1), 1e-14)
    obs = float(np.max(np.sqrt(n) * x.mean(axis=0) / sd))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    idx = np.repeat(np.arange(n_blocks), block)[:n]
    null = np.empty(n_perm)
    for b in range(n_perm):
        sign = rng.choice([-1.0, 1.0], size=n_blocks)[idx]
        y = x * sign[:, None]
        null[b] = np.max(np.sqrt(n) * y.mean(axis=0) / np.maximum(y.std(axis=0, ddof=1), 1e-14))
    return {"statistic": obs, "p_value": float((1 + np.sum(null >= obs)) / (n_perm + 1)), "block": block, "n_perm": n_perm, "best_index": int(np.argmax(x.mean(axis=0) / sd)), "null_quantile_95": float(np.quantile(null, 0.95))}


def all_assumptions() -> dict:
    return {**sq.METHOD_ASSUMPTIONS, **FIXED_SAMPLE_ASSUMPTIONS}


def series_evidence(x, lower: float, upper: float, null_mean: float = 0.0, alpha: float = 0.05, side: str = "greater", clip: bool = False, grid: int = 201, every: int | None = None) -> dict:
    """The sequential analysis of one bounded series, with a plain statement of what the numbers mean."""
    x = np.asarray(x, float).ravel()
    n = len(x)
    if n < 5:
        raise ValueError("at least five observations are needed")
    every = every or max(1, n // 200)
    out = sq.sequential_mean_test(x, null_mean, lower, upper, alpha=alpha, side=side, clip=clip, grid=grid, every=every)
    sd = float(np.std(x, ddof=1))
    cs = out["confidence_sequence"]
    out["fixed_sample_reference"] = {"mean": float(x.mean()), "t_statistic": float(x.mean() / (sd / np.sqrt(n))) if sd > 0 else None,
                                     "note": "the usual t statistic is shown for orientation only: it is valid at one pre-specified n and is not corrected for the autocorrelation of financial series"}
    last = {"mean": float(x.mean()), "lower": cs.lower[-1], "upper": cs.upper[-1]}
    out["reading"] = (f"After {n} observations the e-process against 'mean {'<=' if side == 'greater' else '>='} {null_mean:g}' is {out['mixture']['final_e']:.3g} "
                      f"({'above' if out['mixture']['rejections'][f'{alpha:g}']['rejected'] else 'below'} the 1/{alpha:g} = {1 / alpha:.0f} needed to reject at {alpha:g}); the running mean is {last['mean']:.4g} with an "
                      f"anytime-valid {100 * (1 - alpha):.0f}% interval of [{last['lower']:.4g}, {last['upper']:.4g}]. These statements hold however often the series was inspected.")
    return out


def candidate_evidence(matrix, names: list[str] | None = None, lower: float = -0.2, upper: float = 0.2, alpha: float = 0.05, n_boot: int = 1000, mean_block: float = 21.0, seed: int = 7,
                       clip: bool = False, n_effective_trials: int | None = None) -> dict:
    """Candidate return streams (``T x K``) scored by sequential and fixed-sample procedures on the same data.

    Sequential: a mixture e-process for each candidate against 'mean excess return <= 0' with the declared bounds; the final e-values go to e-BH (FDR <= alpha under arbitrary dependence across
    candidates) and e-Bonferroni. Fixed-sample: White's Reality Check and Hansen's SPA (stationary bootstrap), HAC t-tests with Benjamini-Hochberg, the deflated Sharpe ratio of the best candidate
    and the probability of backtest overfitting. ``n_effective_trials`` is the number of independent trials that produced the candidates (defaults to K and should be raised if candidates were
    chosen from a larger search).
    """
    x = np.asarray(matrix, float)
    if x.ndim != 2 or x.shape[0] < 30 or x.shape[1] < 1:
        raise ValueError("candidate returns must be a T x K matrix with at least 30 rows")
    if not np.all(np.isfinite(x)):
        raise ValueError("candidate returns must be finite")
    T, K = x.shape
    names = names or [f"candidate {i + 1}" for i in range(K)]
    if len(names) != K:
        raise ValueError("one name per candidate")
    eps = [sq.mixture_e_process(x[:, k], 0.0, lower, upper, alpha_levels=(alpha,), clip=clip) for k in range(K)]
    log_e = np.array([e.log_e[-1] for e in eps])
    e_final = np.exp(np.clip(log_e, -700, 700))
    ebh, ebon = sq.e_bh(e_final, alpha), sq.e_bonferroni(e_final, alpha)
    lag = max(1, int(round(T ** (1 / 3))))
    tstat = np.array([ft._hac_mean_test(x[:, k], lag)[1] for k in range(K)])
    pvals = stats.norm.sf(tstat)
    bh = ft.benjamini_hochberg(pvals, alpha)
    boot = mt.bootstrap_means(x, n_boot, mean_block, seed)
    rc = mt.white_reality_check(x, n_boot, mean_block, seed, boot=boot)
    spa = mt.hansen_spa(x, n_boot, mean_block, seed, boot=boot) if K > 1 else None
    pbo = mt.pbo_cscv(x, blocks=min(16, 2 * (T // 40)) or 4) if K > 1 and T >= 80 else None
    perm = permutation_max_t(x, n_perm=max(200, min(n_boot, 2000)), seed=seed) if T >= 60 else None
    try:
        cp = cpcv_selection(x, n_groups=6 if T >= 250 else 4, n_test_groups=2, embargo=max(1, T // 100)) if K > 1 and T >= 120 else None
    except ValueError as error:
        cp = {"unavailable": str(error)}
    best = int(np.argmax(x.mean(axis=0)))
    sharpes = x.mean(axis=0) / np.maximum(x.std(axis=0, ddof=1), 1e-12)
    dsr = inf.deflated_sharpe_ratio(x[:, best], trial_sharpes=sharpes if K > 1 else None, n_trials=n_effective_trials or K) if K > 1 else None
    rows = []
    for k in range(K):
        first = eps[k].crossing(alpha)
        rows.append({"name": names[k], "mean": float(x[:, k].mean()), "hac_t": float(tstat[k]), "hac_p_one_sided": float(pvals[k]), "log10_e": float(log_e[k] / np.log(10)), "e_value": float(e_final[k]),
                     "e_bh_rejected": bool(ebh["rejected"][k]), "e_bonferroni_rejected": bool(ebon["rejected"][k]), "bh_rejected": bool(bh[k]), "first_e_crossing_index": first, "n_clipped": eps[k].n_clipped})
    return {"alpha": alpha, "n": T, "n_candidates": K, "bounds": [lower, upper], "rows": rows, "best_by_mean": names[best],
            "sequential": {"e_bh": {"n_rejected": ebh["n_rejected"], "guarantee": ebh["guarantee"]}, "e_bonferroni": {"n_rejected": ebon["n_rejected"], "guarantee": ebon["guarantee"]}},
            "fixed_sample": {"white_reality_check": rc, "hansen_spa": spa, "hac_t_bh": {"n_rejected": int(bh.sum()), "lag": lag}, "deflated_sharpe_best": dsr, "pbo_cscv": pbo, "cpcv_selection": cp, "permutation_max_t": perm},
            "log_e_paths": {names[k]: eps[k].log_e for k in range(K)},
            "assumptions": all_assumptions(),
            "notes": ["Sequential e-values are valid after any number of looks; the fixed-sample procedures are valid once, at the end. They answer different questions and need not agree.",
                      "Selecting the best candidate after the fact is what e-BH and the Reality Check account for; reading a single candidate's e-process as if it had been chosen in advance is not.",
                      f"Candidate returns are assumed to lie in [{lower}, {upper}] (declared before the data were seen); {sum(r['n_clipped'] for r in rows)} value(s) were clipped."]}


def ledger_evidence(registry, strategy_version: str, horizon: int = 1, alpha: float = 0.05, reference_ic: float | None = None, delta: float = 0.02) -> dict:
    """Sequential evidence from the prospective ledger's settled decisions.

    The rank IC of each settled decision lies in [-1, 1], which is exactly the boundedness the betting e-process needs. Decisions whose outcome windows overlap are dependent in a way that
    breaks the conditional null, so the series is thinned to every ``horizon``-th settled decision (non-overlapping outcomes). The first thinned decision is the first observation: nothing
    before the ledger started is used. If ``reference_ic`` is given an e-detector watches for a decay of the IC by at least ``delta`` below it.
    """
    from ..ml import prospective as pr

    ev = pr.evaluate(registry, strategy_version)
    ic = ev.get("ic_by_decision_first") or {}
    dates = sorted(ic)
    vals = np.array([ic[d] for d in dates], float)
    stored = sorted({int(r["horizon"]) for r in pr._rows(registry, strategy_version, "prospective") if r["decision_ts"] in ic})        # noqa: SLF001  the horizons the settled decisions were COMMITTED with
    step = max(1, int(horizon), max(stored) if stored else 1)                       # never thinner than the horizon the decisions were COMMITTED with (overlap is a property of the commitments); a reader may thin harder
    horizon_note = None if not stored or int(horizon) >= max(stored) else f"the horizon passed ({int(horizon)}) is below the horizon(s) stored with the commitments ({stored}): the stored horizon ({max(stored)}) is used for thinning"
    keep, last = [], None                                                         # thin by BUSINESS DAYS between decisions, not by position: gaps in the dates cannot leave overlapping windows
    for i, d in enumerate(dates):
        day = as_datetime64(d, "D")
        if last is None or int(np.busday_count(last, day)) >= step:
            keep.append(i)
            last = day
    th_dates, th = [dates[i] for i in keep], vals[keep] if len(vals) else vals
    out = {"strategy_version": strategy_version, "n_settled": len(vals), "n_used": int(len(th)), "thinning": step, "stored_horizons": stored, "horizon_note": horizon_note, "classification": "prospective", "alpha": alpha,
           "note": "prospective evidence only: replayed commitments are never used; decisions are thinned so that consecutive decisions are at least the horizon apart in business days (non-overlapping outcome windows)."}
    if len(th) < 5:
        return {**out, "eligibility": "insufficient", "reason": f"{len(th)} non-overlapping settled decision(s); at least five are needed before an e-process says anything"}
    s = series_evidence(th, -1.0, 1.0, null_mean=0.0, alpha=alpha, side="greater")
    out.update({"eligibility": "ok", "dates": th_dates, "ic": th.tolist(), "analysis": s})
    if reference_ic is not None:
        det = sq.e_detector(th, float(reference_ic), -1.0, 1.0, delta=float(delta), alpha=alpha / 10.0)
        out["decay_monitor"] = {**{k: det[k] for k in ("alarm_index", "estimated_change_index", "bet", "guarantee")}, "statistic": det["statistic"], "threshold": det["threshold"], "reference_ic": reference_ic, "delta": delta}
    return out
