"""Monte Carlo evidence about the sequential methods in :mod:`validation.sequential`: type I error under continuous monitoring, power and detection delay, sensitivity to violated assumptions,
online false discovery rates and the sequential VaR/ES backtests.

Every function is seeded and returns plain numbers with Wilson confidence intervals for the rates it reports, so a test (or a person) can tell a real violation of a guarantee from Monte
Carlo noise. These are **simulations on synthetic data**: they show how a method behaves when its assumptions hold and when they do not; they are not evidence about any market.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from ..utils.cancellation import checkpoint
from . import sequential as sq

__all__ = ["wilson", "peeking_type1", "power_and_delay", "assumption_violations", "online_fdr", "var_es_backtests", "run_all"]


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


def online_fdr(n_sims: int = 200, n_tests: int = 400, pi1: float = 0.2, effect: float = 3.0, alpha: float = 0.1, rho: float = 0.0, seed: int = 14) -> dict:
    """FDR and power of online procedures on a stream of z-tests. A fraction ``pi1`` of hypotheses is non-null with mean ``effect``; ``rho`` is an equicorrelation between the z-scores (0 = independent).

    Compared: no correction, Bonferroni (alpha / n), LORD++, SAFFRON (both for independent p-values) and e-LOND on e-values calibrated from the p-values (arbitrary dependence).
    """
    rng = np.random.default_rng(seed)
    acc = {k: {"fdp": [], "power": []} for k in ("uncorrected", "bonferroni", "lord_pp", "saffron", "e_lond")}
    for _i in range(n_sims):
        if _i % max(n_sims // 50, 1) == 0:
            checkpoint(_i / n_sims, f"simulation {_i} of {n_sims}")
        non = rng.uniform(size=n_tests) < pi1
        common = rng.standard_normal()
        z = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal(n_tests) + effect * non
        p = stats.norm.sf(z)
        e = sq.p_to_e(p, kappa=0.1)
        res = {"uncorrected": p <= alpha, "bonferroni": p <= alpha / n_tests, "lord_pp": sq.lord_plus_plus(p, alpha)["rejected"], "saffron": sq.saffron(p, alpha)["rejected"],
               "e_lond": sq.e_lond(e, alpha)["rejected"]}
        for k, r in res.items():
            nr = int(r.sum())
            acc[k]["fdp"].append((r & ~non).sum() / max(nr, 1))
            acc[k]["power"].append((r & non).sum() / max(non.sum(), 1))
    return {"alpha": alpha, "n_sims": n_sims, "n_tests": n_tests, "pi1": pi1, "effect": effect, "rho": rho,
            "procedures": {k: {"fdr": float(np.mean(v["fdp"])), "fdr_se": float(np.std(v["fdp"], ddof=1) / np.sqrt(n_sims)), "power": float(np.mean(v["power"]))} for k, v in acc.items()},
            "reading": "the FDR of a valid procedure stays at or below alpha (up to Monte Carlo error); 'uncorrected' shows what is being controlled."}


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
            "online_fdr_independent": online_fdr(s(200), rho=0.0, seed=seed + 3), "online_fdr_correlated": online_fdr(s(200), rho=0.5, seed=seed + 4), "var_es_backtests": var_es_backtests(s(300), seed=seed + 5),
            "note": "Synthetic simulations: they show how the methods behave under stated assumptions, not how any market behaves."}
