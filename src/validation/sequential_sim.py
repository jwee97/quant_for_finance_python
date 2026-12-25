"""Monte Carlo evidence about the sequential methods in :mod:`validation.sequential`: type I error under continuous monitoring, power and detection delay, sensitivity to violated assumptions,
online false discovery rates and the sequential VaR/ES backtests.

Every function is seeded and returns plain numbers with Wilson confidence intervals for the rates it reports, so a test (or a person) can tell a real violation of a guarantee from Monte
Carlo noise. These are **simulations on synthetic data**: they show how a method behaves when its assumptions hold and when they do not; they are not evidence about any market.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts, MAX_REPLICATIONS

import numpy as np
from scipy import stats

from ..utils.cancellation import checkpoint
from . import sequential as sq

__all__ = ["wilson", "peeking_type1", "power_and_delay", "assumption_violations", "online_fdr", "online_fdr_dependence", "online_e_bh_stopping", "confidence_sequence_coverage", "confidence_sequence_time_varying_mean", "sharpe_coverage",
           "forecast_comparison", "var_es_backtests", "run_all", "render_docs_section"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Rate and Wilson score interval."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(p), float(max(0.0, c - h)), float(min(1.0, c + h))


def _rate(k: int, n: int) -> dict:
    p, lo, hi = wilson(k, n)
    return {"rate": p, "ci95": [lo, hi], "k": int(k), "n": int(n)}


@checked_counts(positive=('n_sims',), whole=('n_sims',))
@checked_counts(positive=('n_sims',), whole=('n_sims',), maximum={'n_sims': MAX_REPLICATIONS})
def peeking_type1(n_sims: int = 1000, n_max: int = 400, alpha: float = 0.05, seed: int = 11, min_n: int = 10) -> dict:
    """Under a true null (i.i.d. uniform on [-1, 1], mean 0) compare four procedures that all 'look' after every observation from ``min_n`` on:

    * a fixed-sample t-test read once at ``n_max`` (the honest benchmark: ~alpha),
    * the same t-test read after every observation and stopped at the first p < alpha ("peeking"),
    * the betting mixture e-process stopped at the first crossing of 1/alpha,
    * the normal-mixture confidence sequence stopped when 0 first leaves it.
    The last two are anytime-valid, so their rejection rate must not exceed alpha however they are monitored.
    """
    rng = np.random.default_rng(seed)
    k_fixed = k_peek = k_e = k_cs = 0
    for _i in range(n_sims):
        if _i % max(n_sims // 50, 1) == 0:
            checkpoint(_i / n_sims, f"simulation {_i} of {n_sims}")
        x = rng.uniform(-1, 1, n_max)
        k_fixed += stats.ttest_1samp(x, 0.0).pvalue < alpha
        n = np.arange(1, n_max + 1)
        m = np.cumsum(x) / n
        s = np.sqrt(np.maximum((np.cumsum(x**2) - n * m**2) / np.maximum(n - 1, 1), 1e-300))
        t = m / (s / np.sqrt(n))
        pv = 2 * stats.t.sf(np.abs(t[min_n - 1:]), n[min_n - 1:] - 1)
        k_peek += bool((pv < alpha).any())
        ep = sq.mixture_e_process(x, 0.0, -1.0, 1.0, alpha_levels=(alpha,))
        k_e += ep.crossing(alpha) is not None
        cs = sq.confidence_sequence_subgaussian(x, 1.0, alpha=alpha)
        k_cs += bool(((cs.lower > 0) | (cs.upper < 0)).any())
    return {"alpha": alpha, "n_sims": n_sims, "n_max": n_max, "fixed_sample_t_test_read_once": _rate(k_fixed, n_sims), "t_test_with_peeking": _rate(k_peek, n_sims),
            "betting_e_process": _rate(k_e, n_sims), "normal_mixture_confidence_sequence": _rate(k_cs, n_sims),
            "reading": "peeking inflates the t-test's false-positive rate several-fold; the two anytime-valid procedures stay at or below alpha however often they are read."}


@checked_counts(positive=('n_sims',), whole=('n_sims',))
@checked_counts(positive=('n_sims',), whole=('n_sims',), maximum={'n_sims': MAX_REPLICATIONS})
def power_and_delay(effects=(0.05, 0.1, 0.2), n_sims: int = 300, n_max: int = 800, alpha: float = 0.05, seed: int = 12) -> dict:
    """Power and stopping time of the betting e-process (one-sided, mean > 0) for several true means of a uniform[-1, 1] + effect series (bounds [-1 - effect_max, 1 + effect_max])."""
    rng = np.random.default_rng(seed)
    lo, hi = -1.0 - max(effects), 1.0 + max(effects)
    rows = []
    for eff in effects:
        stop = []
        for _i in range(n_sims):
            if _i % max(n_sims // 50, 1) == 0:
                checkpoint(_i / n_sims, f"simulation {_i} of {n_sims}")
            x = rng.uniform(-1, 1, n_max) + eff
            c = sq.mixture_e_process(x, 0.0, lo, hi, alpha_levels=(alpha,)).crossing(alpha)
            if c is not None:
                stop.append(c + 1)
        fixed = np.mean([stats.ttest_1samp(rng.uniform(-1, 1, n_max) + eff, 0.0, alternative="greater").pvalue < alpha for _ in range(n_sims)])
        rows.append({"effect": eff, "power_e_process": _rate(len(stop), n_sims), "median_stopping_time": float(np.median(stop)) if stop else None, "power_fixed_t_test_at_n_max": float(fixed)})
    return {"alpha": alpha, "n_max": n_max, "rows": rows, "reading": "the e-process pays a modest price in power against a fixed-n test run at the horizon and returns the time it needed."}


def _rejects(x, lower, upper, null_mean, alpha) -> bool:
    return sq.mixture_e_process(x, null_mean, lower, upper, alpha_levels=(alpha,), clip=True).crossing(alpha) is not None


@checked_counts(positive=('n_sims',), whole=('n_sims',))
@checked_counts(positive=('n_sims',), whole=('n_sims',), maximum={'n_sims': MAX_REPLICATIONS})
@checked_counts(positive=('n',))
def assumption_violations(n_sims: int = 1000, n: int = 500, alpha: float = 0.05, seed: int = 13) -> dict:
    """The e-process against a true null when its assumptions hold and when they do not. All series have unconditional mean 0 and are scaled into [-1, 1] by clipping where unbounded.

    * ``iid_bounded``                      assumptions hold.
    * ``volatility_clustering``            a martingale difference with GARCH-like variance: the conditional null holds, so validity is kept despite the dependence.
    * ``ar1_positive``                     AR(1) with phi = 0.5: the unconditional mean is 0 but the conditional mean is not, so the conditional null is violated; false rejections can exceed alpha.
    * ``heavy_tails_clipped``              Student-t(3) returns clipped to the declared bounds: validity concerns the clipped series, which keeps mean 0 by symmetry.
    * ``negative_skew_clipped``            1 - Exponential(1): mean 0 before clipping at -1, but the clipped series has a positive mean, so clipping changes the null being tested and the
                                           test rejects a null that is true of the unclipped data.
    """
    rng = np.random.default_rng(seed)
    out = {}

    def run(gen) -> dict:
        k = sum(_rejects(gen(), -1.0, 1.0, 0.0, alpha) for _ in range(n_sims))
        return _rate(k, n_sims)

    out["iid_bounded"] = run(lambda: rng.uniform(-1, 1, n))

    def garch():
        s2, e, ret = 0.05, 0.0, np.empty(n)
        for t in range(n):
            s2 = 0.02 + 0.1 * e**2 + 0.85 * s2
            e = np.sqrt(s2) * rng.standard_normal()
            ret[t] = e
        return ret / 0.5
    out["volatility_clustering"] = run(garch)

    def ar1():
        e = rng.standard_normal(n)
        x = np.empty(n)
        x[0] = e[0]
        for t in range(1, n):
            x[t] = 0.5 * x[t - 1] + e[t]
        return x / (4 * x.std())
    out["ar1_positive"] = run(ar1)
    out["heavy_tails_clipped"] = run(lambda: rng.standard_t(3, n) / 3.0)
    out["negative_skew_clipped"] = run(lambda: 1.0 - rng.exponential(1.0, n))
    out["alpha"] = alpha
    out["reading"] = ("conditional-mean dependence breaks the guarantee (ar1_positive) while volatility clustering does not; clipping a skewed series changes the mean being tested. "
                      "A method's guarantee is only as good as the assumption it names.")
    return out


@checked_counts(positive=('n_sims',), whole=('n_sims',))
@checked_counts(positive=('n_sims',), whole=('n_sims',), maximum={'n_sims': MAX_REPLICATIONS})
@checked_counts(positive=('n_tests',))
def online_fdr(n_sims: int = 200, n_tests: int = 400, pi1: float = 0.2, effect: float = 3.0, alpha: float = 0.1, rho: float = 0.0, seed: int = 14) -> dict:
    """FDR and power of online procedures on a stream of z-tests. A fraction ``pi1`` of hypotheses is non-null with mean ``effect``; ``rho`` is an equicorrelation between the z-scores (0 = independent).

    Compared: no correction, Bonferroni (alpha / n), LORD++, SAFFRON (both for independent p-values) and e-LOND on e-values calibrated from the p-values (arbitrary dependence).
    """
    rng = np.random.default_rng(seed)
    acc = {k: {"fdp": [], "power": []} for k in ("uncorrected", "bonferroni", "lord_pp", "saffron", "e_lond", "online_e_bh")}
    for _i in range(n_sims):
        if _i % max(n_sims // 50, 1) == 0:
            checkpoint(_i / n_sims, f"simulation {_i} of {n_sims}")
        non = rng.uniform(size=n_tests) < pi1
        common = rng.standard_normal()
        z = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal(n_tests) + effect * non
        p = stats.norm.sf(z)
        e = sq.p_to_e(p, kappa=0.1)
        res = {"uncorrected": p <= alpha, "bonferroni": p <= alpha / n_tests, "lord_pp": sq.lord_plus_plus(p, alpha)["rejected"], "saffron": sq.saffron(p, alpha)["rejected"],
               "e_lond": sq.e_lond(e, alpha)["rejected"], "online_e_bh": sq.online_e_bh(e, alpha)["rejected"]}
        for k, r in res.items():
            nr = int(r.sum())
            acc[k]["fdp"].append((r & ~non).sum() / max(nr, 1))
            acc[k]["power"].append((r & non).sum() / max(non.sum(), 1))
    return {"alpha": alpha, "n_sims": n_sims, "n_tests": n_tests, "pi1": pi1, "effect": effect, "rho": rho,
            "procedures": {k: {"fdr": float(np.mean(v["fdp"])), "fdr_se": float(np.std(v["fdp"], ddof=1) / np.sqrt(n_sims)), "fdr_ci95": _mean_ci(v["fdp"]), "power": float(np.mean(v["power"]))}
                           for k, v in acc.items()},
            "reading": "the FDR of a valid procedure stays at or below alpha (up to Monte Carlo error); 'uncorrected' shows what is being controlled. fdr_ci95 is a Wilson interval treating the mean FDP as a proportion "
                       "(conservative: a [0, 1] variable has variance <= p(1 - p))."}


def _mean_ci(values) -> list:
    """Wilson interval for the mean of a [0, 1]-valued variable (the false discovery proportion), n = number of runs."""
    v = np.asarray(values, float)
    m, lo, hi = wilson(int(round(v.mean() * len(v))), len(v))
    return [lo, hi]


@checked_counts(positive=('n_sims',), whole=('n_sims',))
@checked_counts(positive=('n_sims',), whole=('n_sims',), maximum={'n_sims': MAX_REPLICATIONS})
@checked_counts(probability=('alpha',))
def online_fdr_dependence(n_sims: int = 200, alpha: float = 0.1, seed: int = 16) -> dict:
    """FDR under STRONG dependence, the cases where LORD++ and SAFFRON (independence) are not covered: (a) equicorrelated z-scores with rho = 0.9 (one common factor per stream, 250 tests, 20% non-null,
    effect 3); (b) 'copied nulls': 100 strong signals followed by 300 null p-values that are all the SAME uniform draw. e-LOND and online e-BH (arbitrary dependence) are run on p-values calibrated with kappa = 0.1.
    Reports the FDR with a Wilson interval and how often the dependence screen (``dependence_diagnostic``) flagged the stream."""
    rng = np.random.default_rng(seed)
    names = ("lord_pp", "saffron", "e_lond", "online_e_bh")
    out = {"alpha": alpha, "n_sims": n_sims}
    for scen in ("rho_0.9", "copied_nulls"):
        fdp = {k: [] for k in names}
        flagged = 0
        for _i in range(n_sims):
            if _i % max(n_sims // 50, 1) == 0:
                checkpoint(_i / n_sims, f"simulation {_i} of {n_sims}")
            if scen == "rho_0.9":
                n = 250
                non = rng.uniform(size=n) < 0.2
                p = stats.norm.sf(np.sqrt(0.9) * rng.standard_normal() + np.sqrt(0.1) * rng.standard_normal(n) + 3.0 * non)
            else:
                non = np.concatenate([np.ones(100, bool), np.zeros(300, bool)])
                p = np.concatenate([rng.uniform(0.0, 1e-6, 100), np.full(300, rng.uniform())])
            e = sq.p_to_e(p, kappa=0.1)
            res = {"lord_pp": sq.lord_plus_plus(p, alpha)["rejected"], "saffron": sq.saffron(p, alpha)["rejected"], "e_lond": sq.e_lond(e, alpha)["rejected"], "online_e_bh": sq.online_e_bh(e, alpha)["rejected"]}
            for k, r in res.items():
                fdp[k].append((r & ~non).sum() / max(int(r.sum()), 1))
            flagged += bool(sq.dependence_diagnostic(p)["flags"])
        out[scen] = {"procedures": {k: {"fdr": float(np.mean(v)), "fdr_se": float(np.std(v, ddof=1) / np.sqrt(n_sims)), "fdr_ci95": _mean_ci(v)} for k, v in fdp.items()}, "dependence_screen_flagged": _rate(flagged, n_sims)}
    out["reading"] = ("SAFFRON exceeds its level under strong dependence (reported as measured); e-LOND and online e-BH hold under arbitrary dependence but are conservative on calibrated p-values. "
                      "The dependence screen flags the copied-null stream always and the rho = 0.9 stream only in a share of draws: a missing warning is not a certificate of independence.")
    return out


@checked_counts(positive=('n_sims',), whole=('n_sims',))
@checked_counts(positive=('n_sims',), whole=('n_sims',), maximum={'n_sims': MAX_REPLICATIONS})
def online_e_bh_stopping(n_sims: int = 400, alpha: float = 0.1, seed: int = 17) -> dict:
    """Online e-BH at a fixed time, at a data-adaptive stopping time (the time of the 10th discovery) and as sup_t FDP (SupFDR), with e-values exp(1.5 z - 1.125) for N(0,1) nulls: independent z,
    equicorrelated z (rho = 0.5), and ONE common z for every null (comonotone), at 150 hypotheses with 20% non-null (effect 2). Uniform weights gamma = 1/150 (the e-BH weights) are used so that the
    procedure is not trivially conservative, plus the tightness construction (K = 40 comonotone nulls with e = 1/alpha on an event of probability alpha: FDR = alpha exactly)."""
    rng = np.random.default_rng(seed)
    n, g = 150, np.concatenate([[0.0], np.full(150, 1.0 / 150)])
    out = {"alpha": alpha, "n_sims": n_sims, "n_hypotheses": n}
    for kind in ("independent", "equicorrelated_0.5", "comonotone"):
        fixed, stop10, sup = [], [], []
        for _i in range(n_sims):
            non = rng.uniform(size=n) < 0.2
            z = {"independent": lambda: rng.standard_normal(n), "equicorrelated_0.5": lambda: np.sqrt(0.5) * rng.standard_normal() + np.sqrt(0.5) * rng.standard_normal(n),
                 "comonotone": lambda: np.full(n, rng.standard_normal())}[kind]()
            e = np.exp(1.5 * (z + 2.0 * non) - 1.125)
            o = sq.online_e_bh(e, alpha, g)
            rt = o["rejection_time"]
            fdp = np.array([((rt > 0) & (rt <= t) & ~non).sum() / max(((rt > 0) & (rt <= t)).sum(), 1) for t in range(1, n + 1)])
            tt = np.sort(rt[rt > 0])
            fixed.append(fdp[-1])
            stop10.append(fdp[tt[9] - 1] if len(tt) >= 10 else fdp[-1])
            sup.append(fdp.max())
        out[kind] = {k: {"fdr": float(np.mean(v)), "fdr_ci95": _mean_ci(v)} for k, v in (("fixed_time", fixed), ("stop_at_10th_discovery", stop10), ("sup_over_time", sup))}
    hits, K, runs = 0, 40, 2000
    for _ in range(runs):
        hits += sq.online_e_bh(np.full(K, 1.0 / alpha if rng.uniform() <= alpha else 0.0), alpha, np.concatenate([[0.0], np.full(K, 1.0 / K)]))["n_rejected"] > 0
    out["tightness_worst_case"] = _rate(hits, runs)
    out["reading"] = "Theorem 2.2 (Fischer, Xu and Ramdas) bounds E[sup_t FDP] by alpha * pi0; the worst-case construction attains alpha, the other settings are well below it."
    return out


@checked_counts(positive=('n_sims',), whole=('n_sims',))
@checked_counts(positive=('n_sims',), whole=('n_sims',), maximum={'n_sims': MAX_REPLICATIONS})
def confidence_sequence_coverage(n_sims: int = 300, n: int = 200, alpha: float = 0.1, seed: int = 18) -> dict:
    """Uniform-in-time coverage: the share of runs in which the true mean ever left the interval over the n looks (must be <= alpha). Betting CS on Bernoulli(0.2), Beta(2, 5) and Bernoulli(0.03) scaled to
    [0, 1]; normal-mixture CS on N(0, 1) (sigma = 1 known) and on uniform[-1, 1] (sub-Gaussian proxy 1). Mean at the stated truth; Wilson intervals on the miss rate."""
    rng = np.random.default_rng(seed)
    cases = {"betting_bernoulli_0.2": (lambda: (rng.uniform(size=n) < 0.2).astype(float), 0.2, "b"), "betting_beta_2_5": (lambda: rng.beta(2, 5, n), 2 / 7, "b"),
             "betting_bernoulli_0.03": (lambda: (rng.uniform(size=n) < 0.03).astype(float), 0.03, "b"), "normal_mixture_normal": (lambda: rng.standard_normal(n), 0.0, "g"),
             "normal_mixture_uniform": (lambda: rng.uniform(-1, 1, n), 0.0, "g")}
    out = {"alpha": alpha, "n": n, "n_sims": n_sims}
    for name, (gen, truth, kind) in cases.items():
        miss, width = 0, []
        for _i in range(n_sims):
            if _i % max(n_sims // 50, 1) == 0:
                checkpoint(_i / n_sims, f"simulation {_i} of {n_sims}")
            x = gen()
            cs = sq.confidence_sequence_betting(x, 0.0, 1.0, alpha=alpha, grid=101) if kind == "b" else sq.confidence_sequence_subgaussian(x, 1.0, alpha=alpha)
            miss += bool((~cs.covers(truth)).any())
            width.append(float(cs.upper[-1] - cs.lower[-1]))
        out[name] = {"ever_missed": _rate(miss, n_sims), "median_final_width": float(np.median(width))}
    out["reading"] = "The share of runs in which the truth was missed at ANY look must be at most alpha; the Wilson interval says whether a violation is distinguishable from noise."
    return out


@checked_counts(positive=('n_sims',), whole=('n_sims',))
@checked_counts(positive=('n_sims',), whole=('n_sims',), maximum={'n_sims': MAX_REPLICATIONS})
def confidence_sequence_time_varying_mean(n_sims: int = 300, n_each: int = 150, low: float = 0.3, high: float = 0.7, alpha: float = 0.1, seed: int = 21) -> dict:
    """The betting confidence sequence OUTSIDE its assumption: Bernoulli(low) for ``n_each`` observations, then Bernoulli(high) for ``n_each`` (a conditional mean that changes over time). The sequence
    targets the running average of the conditional means; the study reports the share of runs in which that average left the interval at ANY look (it would be at most alpha if the mean were constant).
    This is the source of the figure quoted in ``METHOD_ASSUMPTIONS['confidence_sequence_betting']['null']`` (generated from the committed report, never typed by hand)."""
    rng = np.random.default_rng(seed)
    n = 2 * n_each
    cond = np.r_[np.full(n_each, low), np.full(n_each, high)]
    truth = np.cumsum(cond) / np.arange(1, n + 1)
    miss = 0
    for _i in range(n_sims):
        if _i % max(n_sims // 50, 1) == 0:
            checkpoint(_i / n_sims, f"simulation {_i} of {n_sims}")
        x = (rng.uniform(size=n) < cond).astype(float)
        cs = sq.confidence_sequence_betting(x, 0.0, 1.0, alpha=alpha, grid=101)
        miss += bool(np.any((truth[cs.times - 1] < cs.lower) | (truth[cs.times - 1] > cs.upper)))
    return {"design": f"Bernoulli({low:g}) for {n_each} observations then Bernoulli({high:g}) for {n_each}; target = running average of the conditional means", "alpha": alpha, "n": n, "n_each": n_each, "low": low, "high": high,
            "n_sims": n_sims, "ever_missed": _rate(miss, n_sims),
            "reading": "With a conditional mean that changes over time the guarantee does not apply: the share of runs that ever missed the running average is far above alpha."}


@checked_counts(positive=('n_sims',), whole=('n_sims',))
@checked_counts(positive=('n_sims',), whole=('n_sims',), maximum={'n_sims': MAX_REPLICATIONS})
def sharpe_coverage(n_sims: int = 120, n: int = 300, alpha: float = 0.1, seed: int = 19) -> dict:
    """Coverage of the true per-period Sharpe ratio S = mu / sigma by ``sequential_sharpe_bounds`` at every look, for i.i.d. normal returns clipped to [-0.1, 0.1] (S computed for the CLIPPED law by a large
    sample) with mean 0.002 and sd 0.02. Reports misses at any look, and median final interval width (the bound is wide at daily scales)."""
    rng = np.random.default_rng(seed)
    big = np.clip(rng.normal(0.002, 0.02, 2_000_000), -0.1, 0.1)
    truth = float(big.mean() / big.std())
    miss, width = 0, []
    for _i in range(n_sims):
        if _i % max(n_sims // 50, 1) == 0:
            checkpoint(_i / n_sims, f"simulation {_i} of {n_sims}")
        r = np.clip(rng.normal(0.002, 0.02, n), -0.1, 0.1)
        b = sq.sequential_sharpe_bounds(r, -0.1, 0.1, alpha=alpha, grid=101, every=5)
        miss += bool(((b["lower"] > truth) | (b["upper"] < truth)).any())
        w = b["upper"][-1] - b["lower"][-1]
        width.append(float(w) if np.isfinite(w) else float("inf"))
    fin = [w for w in width if np.isfinite(w)]
    return {"alpha": alpha, "n": n, "n_sims": n_sims, "true_sharpe": truth, "ever_missed": _rate(miss, n_sims), "median_final_width": float(np.median(fin)) if fin else None,
            "share_with_unbounded_upper_edge": float(1 - len(fin) / len(width)),
            "reading": "S itself must be inside the interval at every look in at least 1 - alpha of runs. The interval is wide at this scale: it excludes impossible Sharpe ratios rather than estimating one."}


@checked_counts(positive=('n_sims',), whole=('n_sims',))
@checked_counts(positive=('n_sims',), whole=('n_sims',), maximum={'n_sims': MAX_REPLICATIONS})
def forecast_comparison(n_sims: int = 300, n: int = 400, alpha: float = 0.05, seed: int = 20) -> dict:
    """Size and power of ``compare_forecasters`` (two one-sided e-processes at alpha/2 each; declared bound 1) for bounded losses in [0, 1]: equal forecasters (size: any rejection in either direction at any look)
    and forecaster A better by a mean loss difference of 0.05 and 0.1 (power: A declared better). Benchmarks: a paired t-test read once at n and the same t-test peeked at after every observation from 10."""
    rng = np.random.default_rng(seed)
    out = {"alpha": alpha, "n": n, "n_sims": n_sims}
    for name, delta in (("equal_forecasters", 0.0), ("a_better_by_0.05", 0.05), ("a_better_by_0.10", 0.10)):
        k_e = k_wrong = k_t = k_peek = 0
        for _i in range(n_sims):
            if _i % max(n_sims // 50, 1) == 0:
                checkpoint(_i / n_sims, f"simulation {_i} of {n_sims}")
            base = rng.beta(2, 2, n)
            la = np.clip(base - delta / 2 + 0.1 * rng.standard_normal(n), 0.0, 1.0)
            lb = np.clip(base + delta / 2 + 0.1 * rng.standard_normal(n), 0.0, 1.0)
            d = la - lb
            r = sq.compare_forecasters(la, lb, bound=1.0, alpha=alpha, grid=51, every=n)
            k_e += r["a_better_first_index"] is not None
            k_wrong += r["b_better_first_index"] is not None
            k_t += stats.ttest_rel(la, lb).pvalue < alpha and d.mean() < 0
            m = np.cumsum(d) / np.arange(1, n + 1)
            sd = np.sqrt(np.maximum((np.cumsum(d**2) - np.arange(1, n + 1) * m**2) / np.maximum(np.arange(n), 1), 1e-300))
            tt = m[9:] / (sd[9:] / np.sqrt(np.arange(10, n + 1)))
            k_peek += bool((2 * stats.t.sf(np.abs(tt), np.arange(9, n)) < alpha).any())
        out[name] = {"e_process_a_better": _rate(k_e, n_sims), "e_process_b_better": _rate(k_wrong, n_sims), "t_test_once_a_better": _rate(int(k_t), n_sims), "t_test_peeking_any_rejection": _rate(k_peek, n_sims)}
    out["reading"] = "Under equal forecasters the e-process rejects in either direction at most alpha of the time however often it is read; the peeked t-test does not."
    return out


def render_docs_section(rep: dict) -> str:
    """The generated block of ``docs/sequential_evidence.md`` (between the SIM markers): every number is read from the report, so the docs cannot drift from ``reports/sequential_simulations.json``."""
    f = lambda r: f"{100 * r['rate']:.1f}% ({100 * r['ci95'][0]:.1f} to {100 * r['ci95'][1]:.1f}%)"
    ci = lambda d: f"{d['fdr']:.3f} [{d['fdr_ci95'][0]:.3f}, {d['fdr_ci95'][1]:.3f}]"
    L = ["Generated by `python scripts/run_sequential_simulations.py --write-docs` from `reports/sequential_simulations.json` (seed %d; synthetic data; Wilson 95%% intervals; pinned by `tests/test_sequential_simulation_docs.py`)." % rep["seed"], ""]
    c = rep["confidence_sequence_coverage"]
    L.append(f"**Confidence-sequence coverage** (alpha {c['alpha']}, n {c['n']}, {c['n_sims']} runs each; share of runs that EVER missed the truth, must be at most alpha): " +
             "; ".join(f"{k.replace('_', ' ')} {f(v['ever_missed'])}" for k, v in c.items() if isinstance(v, dict)) + ".")
    tv = rep["confidence_sequence_time_varying_mean"]
    L.append(f"**Confidence sequence outside its assumption** (alpha {tv['alpha']}, {tv['n_sims']} runs; {tv['design']}): the running average was missed at some look in {f(tv['ever_missed'])} of runs.")
    s_ = rep["sharpe_coverage"]
    L.append(f"**Sharpe interval coverage** (true per-period Sharpe {s_['true_sharpe']:.3f}, n {s_['n']}, {s_['n_sims']} runs): ever missed {f(s_['ever_missed'])}; median final width {s_['median_final_width']:.2f}.")
    fc = rep["forecast_comparison"]
    L.append(f"**Forecast comparison** (alpha {fc['alpha']}, n {fc['n']}, {fc['n_sims']} runs): " + "; ".join(
        f"{k.replace('_', ' ')}: e-process A better {f(v['e_process_a_better'])}, B better {f(v['e_process_b_better'])}, t-test once {f(v['t_test_once_a_better'])}, t-test peeking {f(v['t_test_peeking_any_rejection'])}" for k, v in fc.items() if isinstance(v, dict)) + ".")
    d = rep["online_fdr_dependence"]
    for scen, label in (("rho_0.9", "common-factor correlation 0.9"), ("copied_nulls", "100 signals then 300 copies of one null p-value")):
        r = d[scen]
        L.append(f"**Online FDR, {label}** (alpha {d['alpha']}, {d['n_sims']} runs; FDR [Wilson 95%]): " + "; ".join(f"{k} {ci(v)}" for k, v in r["procedures"].items()) + f"; dependence screen flagged {f(r['dependence_screen_flagged'])}.")
    o = rep["online_e_bh_stopping"]
    L.append(f"**Online e-BH FDR** (uniform weights, {o['n_hypotheses']} hypotheses, alpha {o['alpha']}, {o['n_sims']} runs): " + "; ".join(
        f"{k.replace('_', ' ')}: fixed time {ci(v['fixed_time'])}, stop at 10th discovery {ci(v['stop_at_10th_discovery'])}, sup over time {ci(v['sup_over_time'])}" for k, v in o.items() if isinstance(v, dict) and "fixed_time" in v) +
             f"; worst-case construction {f(o['tightness_worst_case'])}.")
    ind = rep["online_fdr_independent"]["procedures"]
    L.append("**Online FDR, independent z-scores** (alpha %g, %d runs): " % (rep["online_fdr_independent"]["alpha"], rep["online_fdr_independent"]["n_sims"]) + "; ".join(f"{k} FDR {ci(v)}, power {v['power']:.2f}" for k, v in ind.items() if k in ("lord_pp", "saffron", "e_lond", "online_e_bh")) + ".")
    return "\n\n".join(L)


@checked_counts(positive=('n_sims',), whole=('n_sims',))
@checked_counts(positive=('n_sims',), whole=('n_sims',), maximum={'n_sims': MAX_REPLICATIONS})
@checked_counts(probability=('alpha', 'level'))
def var_es_backtests(n_sims: int = 300, n: int = 750, level: float = 0.975, alpha: float = 0.05, seed: int = 15) -> dict:
    """Sequential VaR / ES backtests on simulated returns with a correct forecast (type I) and a forecast that understates volatility by 20% and 35% (power); plus a clustered-breach case
    whose long-run breach rate is correct (only the previous-breach bettor can see it)."""
    rng = np.random.default_rng(seed)
    q = 1 - level
    z = stats.norm.ppf(level)
    es_unit = stats.norm.pdf(z) / q                                               # ES of N(0,1) at the level
    out = {"level": level, "alpha": alpha, "n_sims": n_sims, "n": n}
    for name, scale in (("correct", 1.0), ("vol_understated_20pct", 0.8), ("vol_understated_35pct", 0.65)):
        kv = ke = kj = 0
        for _i in range(n_sims):
            if _i % max(n_sims // 50, 1) == 0:
                checkpoint(_i / n_sims, f"simulation {_i} of {n_sims}")
            loss = rng.standard_normal(n)
            var_f = np.full(n, z * scale)
            es_f = np.full(n, es_unit * scale)
            kv += var_e_hit(loss, var_f, level, alpha)
            ke += sq.es_e_process(loss, var_f, es_f, level, alpha_levels=(alpha,)).crossing(alpha) is not None
            kj += sq.joint_var_es_e_process(loss, var_f, es_f, level, alpha_levels=(alpha,)).crossing(alpha) is not None
        out[name] = {"var": _rate(kv, n_sims), "es": _rate(ke, n_sims), "joint": _rate(kj, n_sims)}
    kd = kc = 0
    n_cl, level_cl = 1000, 0.90                                                      # clustering is only visible if breaches are frequent enough to learn from: at 97.5% and 750 days there are ~19
    for _ in range(n_sims):                                                         # two persistent volatility regimes; the forecast is the unconditional quantile, so the long-run rate is right but breaches cluster
        reg = np.zeros(n_cl, int)
        for t in range(1, n_cl):
            reg[t] = reg[t - 1] if rng.uniform() > 0.03 else 1 - reg[t - 1]
        sd = np.where(reg == 0, 0.5, 1.5)
        loss = sd * rng.standard_normal(n_cl)
        qv = np.quantile(sd[:, None] * rng.standard_normal((n_cl, 400)), level_cl)
        var_f = np.full(n_cl, qv)
        kd += sq.var_e_process(loss, var_f, level_cl, alpha_levels=(alpha,)).crossing(alpha) is not None
        kc += sq.var_e_process(loss, var_f, level_cl, alpha_levels=(alpha,), by_previous_breach=True).crossing(alpha) is not None
    out["clustered_breaches_correct_rate"] = {"level": level_cl, "n": n_cl, "default_bettor": _rate(kd, n_sims), "by_previous_breach": _rate(kc, n_sims)}
    out["reading"] = ("type I under a correct forecast stays <= alpha; power grows with the understatement. With a correct long-run breach rate but clustered breaches the previous-breach bettor has more power "
                      "than the default one, and neither has much when breaches are rare (at 97.5% and 750 days there are about 19 of them to learn from).")
    return out


def var_e_hit(loss, var_f, level, alpha) -> bool:
    return sq.var_e_process(loss, var_f, level, alpha_levels=(alpha,)).crossing(alpha) is not None


def run_all(seed: int = 2026, scale: float = 1.0) -> dict:
    s = lambda n: max(20, int(n * scale))
    return {"seed": seed, "peeking_type1": peeking_type1(s(1000), seed=seed), "power_and_delay": power_and_delay(n_sims=s(300), seed=seed + 1), "assumption_violations": assumption_violations(s(1000), seed=seed + 2),
            "online_fdr_independent": online_fdr(s(200), rho=0.0, seed=seed + 3), "online_fdr_correlated": online_fdr(s(200), rho=0.5, seed=seed + 4), "var_es_backtests": var_es_backtests(s(300), seed=seed + 5), "confidence_sequence_coverage": confidence_sequence_coverage(s(300), seed=seed + 6),
            "confidence_sequence_time_varying_mean": confidence_sequence_time_varying_mean(s(300), seed=seed + 11),
            "sharpe_coverage": sharpe_coverage(s(120), seed=seed + 7), "forecast_comparison": forecast_comparison(s(300), seed=seed + 8), "online_fdr_dependence": online_fdr_dependence(s(200), seed=seed + 9),
            "online_e_bh_stopping": online_e_bh_stopping(s(400), seed=seed + 10),
            "note": "Synthetic simulations: they show how the methods behave under stated assumptions, not how any market behaves."}
