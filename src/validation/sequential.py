"""Sequential, anytime-valid statistical evidence: e-values, e-processes, confidence sequences, online FDR control and e-backtesting.

Everything here answers one question: *how much evidence has accumulated so far, in a form that stays valid however the data are monitored and whenever the analyst stops?* A fixed-sample
p-value does not (looking at it after every observation and stopping when it crosses 0.05 rejects far more than 5% of true nulls: ``validation.sequential_sim`` measures how much more).

Vocabulary (Ramdas, Grünwald, Vovk and Shafer 2023; Ville 1939)
    e-value        a non-negative statistic with E[E] <= 1 under the null; Markov gives P(E >= 1/alpha) <= alpha.
    e-process      a sequence (E_t) that is dominated by a non-negative supermartingale under the null; Ville's inequality gives P(sup_t E_t >= 1/alpha) <= alpha, so the null may be rejected
                   the first time E_t >= 1/alpha, with no stopping rule fixed in advance.
    test martingale  an e-process that is a martingale under the null; the *capital* of a gambler who bets against the null at fair odds.

What each method assumes is part of its result (:data:`METHOD_ASSUMPTIONS`): the null is always about the **conditional** mean given the past, observations must lie in a bounds that are known
**before** the data are seen (or the proxy of a sub-Gaussian tail), and nothing here assumes independence unless that method says so. Financial returns are dependent and heavy-tailed;
a method whose guarantee needs independence or bounds is not silently applied to them: it is labelled, and the simulations in ``validation.sequential_sim`` show how it behaves when the
assumption is violated.

Numerics: capital processes are accumulated as logarithms and every function is vectorised over time.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize

__all__ = [
    "METHOD_ASSUMPTIONS", "EProcess", "ConfidenceSequence", "betting_e_process", "mixture_e_process", "confidence_sequence_betting", "confidence_sequence_subgaussian", "sprt_gaussian",
    "p_to_e", "e_to_p", "merge_e_values", "e_bh", "e_bonferroni", "online_e_bh", "dependence_diagnostic", "gamma_sequence", "lord_plus_plus", "saffron", "e_lond", "sequential_mean_test", "sequential_sharpe_bounds",
    "compare_forecasters", "var_e_process", "es_e_process", "joint_var_es_e_process", "e_detector",
]

def _time_varying_figure() -> str:
    """The sentence quoting the simulated miss rate of the betting confidence sequence under a changing mean, READ from the committed simulation report (never hand-typed); a pointer if it is unavailable."""
    try:
        import json
        from pathlib import Path
        d = json.loads((Path(__file__).resolve().parents[2] / "reports" / "sequential_simulations.json").read_text())["confidence_sequence_time_varying_mean"]
        r = d["ever_missed"]
        return (f" (simulation, synthetic: {d['design']}; alpha {d['alpha']:g}: the running average was missed at some look in {r['k']} of {r['n']} runs, {100 * r['rate']:.1f}%; "
                "reports/sequential_simulations.json, confidence_sequence_time_varying_mean)")
    except Exception:
        return " (see reports/sequential_simulations.json, confidence_sequence_time_varying_mean, for the simulated miss rate)"


# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- assumptions
METHOD_ASSUMPTIONS: dict[str, dict] = {
    "betting_e_process": {
        "label": "Betting e-process for a bounded mean", "guarantee": "P(sup_t E_t >= 1/alpha) <= alpha under the null (Ville)",
        "null": "the conditional mean E[X_t | F_{t-1}] <= m for every t (a composite, conditional null: it allows any dependence, including volatility clustering)",
        "bounded": "yes: every X_t lies in [lower, upper], and the bounds are fixed before the data are seen (values outside are refused, or clipped and counted if clip=True)",
        "dependence": "none assumed beyond the conditional null; autocorrelation in X_t that makes its conditional mean differ from m *violates* the null and is not tested for",
        "moments": "none (boundedness replaces them)", "reference": "Waudby-Smith and Ramdas (2024), JRSSB (discussion paper; arXiv:2010.09686); Ramdas, Grunwald, Vovk and Shafer (2023), Statistical Science 38(4):576-601",
    },
    "confidence_sequence_betting": {
        "label": "Betting confidence sequence for a bounded mean", "guarantee": "when the conditional mean is constant: P(for all t: the running average of conditional means lies in C_t) >= 1 - alpha (no guarantee for a drifting mean)",
        "null": "none (an estimation procedure): it covers the mean when the CONDITIONAL MEAN IS CONSTANT (i.i.d. or stationary conditional mean). The published guarantee is for a constant conditional mean; for a mean that changes over time the interval has NO guarantee{CS_DRIFT}",
        "bounded": "yes, as above", "dependence": "arbitrary dependence is allowed provided the conditional mean is constant; a time-varying conditional mean is NOT covered",
        "moments": "none", "reference": "Waudby-Smith and Ramdas (2024), JRSSB (discussion paper; arXiv:2010.09686)",
    },
    "confidence_sequence_subgaussian": {
        "label": "Normal-mixture confidence sequence", "guarantee": "P(for all t: mean in C_t) >= 1 - alpha, closed form",
        "null": "none (estimation)", "bounded": "no: X_t - mu is conditionally sigma-sub-Gaussian with a *known* proxy sigma (a bounded variable in [a, b] is (b-a)/2 sub-Gaussian)",
        "dependence": "martingale differences; no independence needed", "moments": "all (sub-Gaussian tails): heavy-tailed returns violate this and the interval then under-covers",
        "reference": "Robbins (1970); Howard, Ramdas, McAuliffe and Sekhon (2021), Annals of Statistics 49(2):1055-1080",
    },
    "sprt_gaussian": {
        "label": "Wald sequential probability ratio test (Gaussian mean, known variance)", "guarantee": "type I <= alpha, type II <= beta at the stopping time; the likelihood ratio is a test martingale under H0",
        "null": "a simple H0: mu = mu0 against a simple H1: mu = mu1, observations i.i.d. N(mu, sigma^2)", "bounded": "no", "dependence": "independence assumed",
        "moments": "Gaussian with known sigma: not robust to heavy tails or volatility clustering", "reference": "Wald (1945), Annals of Mathematical Statistics 16(2)",
    },
    "e_bh": {
        "label": "e-BH multiple testing", "guarantee": "FDR <= alpha * m0 / m under ANY dependence between the e-values",
        "null": "each e_i is a valid e-value for its own hypothesis", "bounded": "n/a", "dependence": "arbitrary", "moments": "n/a",
        "reference": "Wang and Ramdas (2022), JRSSB 84(3):822-852",
    },
    "online_e_bh": {
        "label": "Online e-BH (online ARC: rejections are never retracted, earlier acceptances can become rejections)",
        "guarantee": "SupFDR = E[sup_t FDP_t] <= alpha * pi0 <= alpha under ARBITRARY dependence between the e-values, with pi0 the sum of the weights gamma_i of the true nulls; this implies FDR <= alpha at every fixed AND every data-adaptive stopping time",
        "null": "each e_t is a valid e-value for its own hypothesis (E[e_t] <= 1 under H_t); the weights gamma_i >= 0 with sum <= 1 are fixed in advance (they do not depend on the data)",
        "bounded": "n/a", "dependence": "arbitrary (the base procedure implemented here; the boosted variants that assume independence, PRDS or local dependence are not implemented)", "moments": "n/a",
        "reference": "Fischer, Xu and Ramdas (2024+), An online generalization of the (e-)Benjamini-Hochberg procedure, arXiv:2407.20683 (v5), Section 2 and Theorem 2.2; uniformly improves e-LOND (Xu and Ramdas 2024), Section 2.2",
    },
    "e_bonferroni": {
        "label": "e-Bonferroni multiple testing", "guarantee": "FWER <= alpha under ANY dependence between the e-values (reject e_i >= m / alpha; a familywise guarantee, stronger than FDR control)",
        "null": "each e_i is a valid e-value for its own hypothesis", "bounded": "n/a", "dependence": "arbitrary", "moments": "n/a",
        "reference": "Markov's inequality with a union bound; Vovk and Wang (2021), Annals of Statistics 49(3):1736-1754; Wang and Ramdas (2022), JRSSB 84(3):822-852",
    },
    "e_lond": {
        "label": "e-LOND online FDR control", "guarantee": "FDR <= alpha at all times, for e-values arriving one at a time",
        "null": "each e_t is a conditional e-value given the past", "bounded": "n/a", "dependence": "arbitrary dependence between e-values", "moments": "n/a",
        "reference": "Xu and Ramdas (2024), AISTATS, PMLR 238:3997-4005",
    },
    "lord_plus_plus": {
        "label": "LORD++ online FDR control", "guarantee": "FDR <= alpha for independent p-values (true nulls uniform or super-uniform)",
        "null": "null p-values are conditionally super-uniform", "bounded": "n/a", "dependence": "independence of p-values assumed (a form of positive dependence is not enough for the proof)", "moments": "n/a",
        "reference": "Javanmard and Montanari (2018), Annals of Statistics 46(2):526-554; Ramdas, Yang, Wainwright and Jordan (2017), NeurIPS (online FDR with decaying memory; introduces LORD++)",
    },
    "saffron": {
        "label": "SAFFRON adaptive online FDR control", "guarantee": "FDR <= alpha for independent p-values; more powerful than LORD++ when many hypotheses are non-null",
        "null": "null p-values are conditionally super-uniform", "bounded": "n/a", "dependence": "independence of p-values assumed", "moments": "n/a",
        "reference": "Ramdas, Zrnic, Wainwright and Jordan (2018), ICML, PMLR 80:4286-4294",
    },
    "compare_forecasters": {
        "label": "Sequential comparison of two forecasters", "guarantee": "anytime-valid e-process for 'A is not better' (conditional null); the confidence sequence for the mean loss difference needs a constant conditional mean",
        "null": "A is not better than B: the conditional mean of loss_A - loss_B is >= 0 (and symmetrically)", "bounded": "yes: |loss_A - loss_B| <= bound, fixed in advance",
        "dependence": "arbitrary (conditional null)", "moments": "none", "reference": "Choe and Ramdas (2024), Operations Research 72(4):1368-1387",
    },
    "var_e_process": {
        "label": "Sequential VaR backtest (exceedance betting)", "guarantee": "P(sup_t E_t >= 1/alpha) <= alpha if the conditional exceedance probability is <= 1 - level",
        "null": "P(L_t > VaR_t | F_{t-1}) <= 1 - level (a conditional-coverage null: valid under clustered breaches; the default bettor does not use the pattern of breaches, so it detects only a wrong *rate*; "
                "by_previous_breach=True bets on the state after a breach and so also detects clustering)", "bounded": "yes: the exceedance indicator is in {0,1}",
        "dependence": "arbitrary", "moments": "none: only the exceedance indicator is used", "reference": "Ville (1939); Q. Wang, R. Wang and Ziegel, E-backtesting (arXiv:2209.00991; Management Science, doi:10.1287/mnsc.2023.01659)",
    },
    "es_e_process": {
        "label": "Sequential Expected Shortfall backtest", "guarantee": "e-process under the null that the VaR forecast is not too low and the forecast ES-VaR gap is not too small (conditional on the past)",
        "null": "the VaR forecast is not below the true conditional quantile AND the forecast gap ES_t - VaR_t is not below the true gap (the null of Wang, Wang and Ziegel's e-statistic): then E[Z_t | F_{t-1}] <= 1 for Z_t = (L_t - VaR_t)^+ / ((1-level)(ES_t - VaR_t)). A correct ES paired with a CONSERVATIVE VaR can have E[Z_t] > 1, so the test can reject while the ES is right",
        "bounded": "no (Z_t is non-negative with conditional mean <= 1, which is all an e-value needs); bets are capped below 1 so capital stays positive", "dependence": "arbitrary",
        "moments": "only a finite conditional mean; the test is *less* powerful the heavier the tail (variance of Z_t is large)",
        "reference": "Rockafellar and Uryasev (2002); Q. Wang, R. Wang and Ziegel, E-backtesting (arXiv:2209.00991; Management Science, doi:10.1287/mnsc.2023.01659); Acerbi and Szekely (2014), Risk Magazine",
    },
    "e_detector": {
        "label": "e-detector (Shiryaev-Roberts type change detection)", "guarantee": "average run length >= 1/alpha under no change",
        "null": "no change: the conditional mean never falls below the reference level m", "bounded": "yes, as the betting e-process", "dependence": "arbitrary (conditional null)",
        "moments": "none", "reference": "Shin, Ramdas and Rinaldo (2024), New England Journal of Statistics in Data Science 2(2):229-260 (arXiv:2203.03532); Shiryaev (1963); Roberts (1966)",
    },
    "sequential_sharpe_bounds": {
        "label": "Anytime-valid interval for a Sharpe ratio", "guarantee": "P(for all t: S in [lower_t, upper_t]) >= 1 - alpha for S = mu / sigma, via the increasing map S = rho / sqrt(1 - rho^2) of rho = E[r] / sqrt(E[r^2])",
        "null": "none (estimation)", "bounded": "yes: returns lie in [lower, upper] fixed in advance",
        "dependence": "constant conditional mean and second moment (i.i.d. or stationary conditional moments); the two confidence sequences are combined by a union bound (alpha/2 each)",
        "moments": "none (boundedness replaces them); grid resolution applies", "reference": "composition of two Waudby-Smith and Ramdas (2024) confidence sequences; the monotone map is elementary algebra",
    },
}
METHOD_ASSUMPTIONS["confidence_sequence_betting"]["null"] = METHOD_ASSUMPTIONS["confidence_sequence_betting"]["null"].replace("{CS_DRIFT}", _time_varying_figure())

# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- containers


@dataclass
class EProcess:
    """A capital / e-process. ``log_e[t]`` is the log of the e-process after ``t + 1`` observations."""

    log_e: np.ndarray
    alpha_levels: tuple = (0.05, 0.01)
    method: str = "betting_e_process"
    side: str = "greater"
    null_mean: float = float("nan")
    n_clipped: int = 0
    bets: np.ndarray | None = None
    notes: list = field(default_factory=list)

    @property
    def e(self) -> np.ndarray:
        return np.exp(np.clip(self.log_e, -700, 700))

    @property
    def n(self) -> int:
        return int(len(self.log_e))

    def crossing(self, alpha: float) -> int | None:
        """The first index (0-based) at which the e-process reaches 1/alpha, or None."""
        hit = np.nonzero(self.log_e >= -np.log(alpha))[0]
        return int(hit[0]) if len(hit) else None

    def running_max_log(self) -> np.ndarray:
        return np.maximum.accumulate(self.log_e)

    def summary(self) -> dict:
        le = self.log_e
        out = {"method": self.method, "side": self.side, "n": self.n, "final_log10_e": float(le[-1] / np.log(10)) if self.n else None, "final_e": float(np.exp(min(le[-1], 700))) if self.n else None,
               "max_log10_e": float(le.max() / np.log(10)) if self.n else None, "n_clipped": self.n_clipped, "notes": list(self.notes)}
        out["rejections"] = {f"{a:g}": {"rejected": self.crossing(a) is not None, "first_index": self.crossing(a), "e_needed": 1.0 / a} for a in self.alpha_levels}
        out["anytime_valid_p"] = float(min(1.0, np.exp(-self.running_max_log()[-1]))) if self.n else 1.0            # the running-max e-process gives p_t = 1 / max_{s<=t} E_s
        return out


@dataclass
class ConfidenceSequence:
    times: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    estimate: np.ndarray
    alpha: float
    method: str
    notes: list = field(default_factory=list)

    def covers(self, value: float) -> np.ndarray:
        return (self.lower <= value) & (value <= self.upper)

    def to_dict(self) -> dict:
        return {"method": self.method, "alpha": self.alpha, "times": self.times.tolist(), "lower": _nan_to_none(self.lower), "upper": _nan_to_none(self.upper), "estimate": _nan_to_none(self.estimate), "notes": list(self.notes)}


def _array(x, name: str, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """A float vector that is finite and (optionally) within [lo, hi]; anything else is refused with the reason, never read as 'no event' or propagated as NaN."""
    a = np.asarray(x, float).ravel()
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains a missing or infinite value; remove or repair it first (a NaN would otherwise be read as 'no breach'/'no evidence', which understates risk)")
    if lo is not None and np.any(a < lo):
        raise ValueError(f"{name} must be at least {lo:g}")
    if hi is not None and np.any(a > hi):
        raise ValueError(f"{name} must be at most {hi:g}")
    return a


def _real(value, name: str) -> float:
    """A finite real number as a Python float, or ValueError. Refuses bool, str, bytes, None, complex (a numpy complex scalar would otherwise lose its imaginary part in float()), NaN and infinity."""
    if isinstance(value, (str, bytes, bool, np.bool_, complex, np.complexfloating)) or value is None or np.iscomplexobj(value):
        raise ValueError(f"{name} must be a finite real number (got {value!r})")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                           # a ComplexWarning from float() is a refusal, never a silent truncation
            a = float(value)
    except (TypeError, ValueError, ArithmeticError, Warning):                        # OverflowError (10**400), decimal.InvalidOperation (Decimal('sNaN')) are not ValueErrors
        raise ValueError(f"{name} must be a finite real number") from None
    if not np.isfinite(a):
        raise ValueError(f"{name} must be finite (got {value!r})")
    return a


def _alpha(alpha, name: str = "alpha") -> float:
    """A level strictly inside (0, 1): 0 divides by zero, 1 or more rejects at once without evidence (a silent mistake), NaN compares false with everything."""
    try:
        a = _real(alpha, name)
    except ValueError:
        raise ValueError(f"{name} must be a number in (0, 1) (got {alpha!r})") from None
    if not 0.0 < a < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1 (got {alpha!r})")
    return a


def _alpha_levels(levels) -> tuple:
    """The rejection levels reported with an e-process: a non-empty tuple of numbers each strictly inside (0, 1)."""
    try:
        seq = tuple(levels)
    except TypeError:
        raise ValueError("alpha_levels must be a sequence of levels in (0, 1)") from None
    if not seq:
        raise ValueError("alpha_levels must name at least one level in (0, 1)")
    return tuple(_alpha(a, "alpha_levels entry") for a in seq)


_MAX_COUNT = 2**62                                                                   # beyond int64 a count cannot index an array: refused with ValueError, not IndexError later


def _positive_int(value, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum or value > _MAX_COUNT:
        raise ValueError(f"{name} must be an integer between {minimum} and {_MAX_COUNT} (got {value!r})")
    return int(value)


def _nan_to_none(a: np.ndarray) -> list:
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(a, float)]


# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- helpers
def _as_bounded(x, lower: float, upper: float, clip: bool) -> tuple[np.ndarray, int]:
    x = np.asarray(x, float).ravel()
    if not np.all(np.isfinite(x)):
        raise ValueError("observations must be finite (missing values would have to be handled by the caller: dropping them is a choice of the analyst, not of the test)")
    lower, upper = _real(lower, "lower"), _real(upper, "upper")
    if not upper > lower:
        raise ValueError("lower and upper must be finite with upper > lower: the bounds are an assumption of the method and must be stated before the data are seen")
    bad = (x < lower) | (x > upper)
    n_bad = int(bad.sum())
    if n_bad and not clip:
        raise ValueError(f"{n_bad} observation(s) lie outside [{lower}, {upper}]. The bounds are fixed in advance and the guarantee needs them; choose wider bounds or pass clip=True "
                         "(clipping is reported, and the guarantee then concerns the clipped series)")
    return np.clip(x, lower, upper), n_bad


def _unit(x: np.ndarray, m: float, lower: float, upper: float) -> tuple[np.ndarray, float]:
    m = _real(m, "null_mean")
    width = upper - lower
    xs, ms = (x - lower) / width, (m - lower) / width
    if not 0.0 < ms < 1.0:
        raise ValueError("the null mean must lie strictly inside (lower, upper): at or beyond a bound the null is trivial or impossible")
    return xs, ms


def _plugin_moments(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predictable estimates for the bet at step t: the mean and variance of x_1..x_{t-1}, shrunk towards 1/2 and 1/4 (Waudby-Smith and Ramdas 2024), as arrays aligned with t = 1..T."""
    t = np.arange(1, len(xs) + 1)
    mu = (0.5 + np.cumsum(xs)) / (t + 1.0)
    var = (0.25 + np.cumsum((xs - mu) ** 2)) / (t + 1.0)
    return np.concatenate([[0.5], mu[:-1]]), np.concatenate([[0.25], var[:-1]])


def _agrapa(mu_prev: np.ndarray, var_prev: np.ndarray, m: float, cap: float) -> np.ndarray:
    """The aGRAPA bet on x > m: lambda = (mu - m) / (var + (mu - m)^2), truncated to [0, cap / m] so that 1 + lambda (x - m) stays positive for every x in [0, 1]."""
    lam = (mu_prev - m) / (var_prev + (mu_prev - m) ** 2)
    return np.clip(lam, 0.0, cap / m)


# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- betting e-processes
def betting_e_process(x, null_mean: float, lower: float, upper: float, side: str = "greater", bet: str = "agrapa", fixed_lambda: float | None = None, cap: float = 0.75, clip: bool = False,
                      alpha_levels: tuple = (0.05, 0.01)) -> EProcess:
    """The capital process of a gambler betting that the conditional mean exceeds (``side='greater'``) or falls short of (``'less'``) ``null_mean``.

    With observations scaled to [0, 1] and null mean ``m``, the capital after t rounds is ``K_t = prod (1 + lambda_i (x_i - m))``. Every ``lambda_i`` depends only on ``x_1..x_{i-1}`` (it is
    predictable) and lies in ``[0, cap / m]``, so ``K`` is a non-negative supermartingale whenever ``E[x_i | past] <= m`` and ``P(sup K >= 1/alpha) <= alpha``.

    ``bet='agrapa'`` bets the plug-in approximately-growth-rate-optimal fraction; ``'fixed'`` bets ``fixed_lambda`` (in units of the scaled variable) every time.
    """
    if side not in ("greater", "less"):
        raise ValueError("side must be 'greater' or 'less'")
    cap = _alpha(cap, "cap")
    alpha_levels = _alpha_levels(alpha_levels)
    x, n_bad = _as_bounded(x, lower, upper, clip)
    xs, m = _unit(x, null_mean, lower, upper)
    if side == "less":
        xs, m = 1.0 - xs, 1.0 - m
    if bet == "agrapa":
        mu_prev, var_prev = _plugin_moments(xs)
        lam = _agrapa(mu_prev, var_prev, m, cap)
    elif bet == "fixed":
        if fixed_lambda is None or not 0.0 <= _real(fixed_lambda, "fixed_lambda") < 1.0 / m:
            raise ValueError("fixed_lambda must lie in [0, 1/m) of the scaled null mean so that capital stays positive")
        lam = np.full(len(xs), float(fixed_lambda))
    else:
        raise ValueError("bet must be 'agrapa' or 'fixed'")
    log_e = np.cumsum(np.log1p(lam * (xs - m)))
    notes = ["Valid under the conditional null E[X_t | past] <= null_mean with the stated bounds; not valid for a mean that merely *averages* to the null while its conditional mean varies."]
    if n_bad:
        notes.append(f"{n_bad} observation(s) were clipped to the bounds: the guarantee concerns the clipped series.")
    return EProcess(log_e=log_e, alpha_levels=alpha_levels, method="betting_e_process", side=side, null_mean=_real(null_mean, "null_mean"), n_clipped=n_bad, bets=lam, notes=notes)


def mixture_e_process(x, null_mean: float, lower: float, upper: float, side: str = "greater", n_lambda: int = 41, cap: float = 0.75, clip: bool = False,
                      alpha_levels: tuple = (0.05, 0.01)) -> EProcess:
    """A mixture of fixed-bet capital processes over a grid of bets ``lambda`` (uniform prior on ``[0, cap/m]``).

    An average of e-processes is an e-process, so the mixture is valid with no tuning and no look at the data; it is never much worse than the best single bet in hindsight, without having
    to know which that is. The price is a log(grid)-sized cost against the best bet.
    """
    n_lambda = _positive_int(n_lambda, "n_lambda", 2)
    cap = _alpha(cap, "cap")                                                         # cap >= 1 makes 1 + lambda (x - m) negative: log of a negative number gave an all-NaN e-process
    alpha_levels = _alpha_levels(alpha_levels)
    x, n_bad = _as_bounded(x, lower, upper, clip)
    xs, m = _unit(x, null_mean, lower, upper)
    if side == "less":
        xs, m = 1.0 - xs, 1.0 - m
    elif side != "greater":
        raise ValueError("side must be 'greater' or 'less'")
    lams = np.linspace(0.0, cap / m, n_lambda)
    logk = np.cumsum(np.log1p(lams[None, :] * (xs - m)[:, None]), axis=0)          # (T, G)
    log_e = _logmeanexp(logk, axis=1)
    notes = [f"Uniform mixture over {n_lambda} fixed bets in [0, {cap / m:.3g}] (scaled units)."]
    if n_bad:
        notes.append(f"{n_bad} observation(s) were clipped to the bounds.")
    return EProcess(log_e=log_e, alpha_levels=alpha_levels, method="betting_e_process", side=side, null_mean=_real(null_mean, "null_mean"), n_clipped=n_bad, notes=notes)


def _logmeanexp(a: np.ndarray, axis: int) -> np.ndarray:
    mx = np.max(a, axis=axis, keepdims=True)
    return (mx + np.log(np.mean(np.exp(a - mx), axis=axis, keepdims=True))).squeeze(axis)


# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- confidence sequences
def confidence_sequence_betting(x, lower: float, upper: float, alpha: float = 0.05, grid: int = 401, every: int = 1, clip: bool = False, cap: float = 0.75, max_cells: float = 4e7,
                                spacing: str = "linear", block_cells: int = 50_000) -> ConfidenceSequence:
    """The hedged-capital confidence sequence for the mean of bounded observations with a constant conditional mean (Waudby-Smith and Ramdas 2024).

    For each candidate mean ``m`` on a grid, a capital process betting that the mean is above ``m`` and one betting that it is below are run and averaged with weights 1/2. The averaged
    process is a test martingale at the true mean, so ``{m : capital_t(m) < 1/alpha}`` contains the truth at every time with probability >= 1 - alpha. Intersecting the sets over time
    keeps the guarantee and tightens them. The returned interval is the hull of the accepted grid points (so its resolution is ``(upper - lower) / grid``).
    """
    alpha = _alpha(alpha)
    cap = _alpha(cap, "cap")
    grid = _positive_int(grid, "grid", 2)
    every = _positive_int(every, "every", 1)
    x, n_bad = _as_bounded(x, lower, upper, clip)
    xs = (x - lower) / (upper - lower)
    T = len(xs)
    if T == 0:
        raise ValueError("no observations")
    max_cells = _real(max_cells, "max_cells")
    if T * grid > max_cells:
        raise ValueError(f"{T} observations x {grid} grid points is {T * grid:,} cells (limit {int(max_cells):,}); use a smaller grid or analyse a subsample (the confidence sequence stays valid at the retained times only if the bets use every observation, so thin the *output* with every=, not the data)")
    if spacing == "linear":
        ms = np.linspace(0.0, 1.0, grid + 2)[1:-1]
    elif spacing == "log":                                                         # a fixed (data-independent) geometric grid: resolution relative to the value, for quantities near 0 such as a second moment of daily returns
        ms = np.geomspace(1e-7, 1.0 - 1e-7, grid)
    else:
        raise ValueError("spacing must be 'linear' or 'log'")
    mu_prev, var_prev = _plugin_moments(xs)
    thr = np.log(1.0 / alpha)
    idx = np.arange(0, T, max(1, every))
    lo = np.full(len(idx), np.nan)
    hi = np.full(len(idx), np.nan)
    # The (T, G) table of capitals is built in blocks of rows, carrying the running sums and the "rejected at some earlier time" flags from block to block. The arithmetic is the same additions in the same
    # order as one pass over the whole table (the carry is added to the first row of the block before ``cumsum``), so the result is bit-identical; only the peak memory changes, from about ten tables of
    # T x G numbers to about ten blocks of ``block_cells`` numbers.
    rows = max(1, int(block_cells // max(grid, 1)))
    carry_up = np.zeros(grid)
    carry_dn = np.zeros(grid)
    seen = np.zeros(grid, dtype=bool)
    k0 = 0                                                                                              # position in ``idx`` of the first reported time of the block
    for a in range(0, T, rows):
        z = min(T, a + rows)
        mp, vp, xb = mu_prev[a:z, None], var_prev[a:z, None], xs[a:z, None]
        den = vp + (mp - ms[None, :]) ** 2
        lam_up = np.clip((mp - ms[None, :]) / den, 0.0, cap / ms[None, :])
        lam_dn = np.clip((ms[None, :] - mp) / den, 0.0, cap / (1.0 - ms[None, :]))
        d = xb - ms[None, :]
        inc_up, inc_dn = np.log1p(lam_up * d), np.log1p(-lam_dn * d)
        inc_up[0] += carry_up
        inc_dn[0] += carry_dn
        log_up = np.cumsum(inc_up, axis=0)
        log_dn = np.cumsum(inc_dn, axis=0)
        carry_up, carry_dn = log_up[-1].copy(), log_dn[-1].copy()
        log_mix = np.logaddexp(log_up, log_dn) - np.log(2.0)                                           # hedged capital of the block
        rejected = log_mix >= thr
        rejected_ever = np.maximum.accumulate(rejected, axis=0) | seen[None, :]                         # intersection over time of the accepted sets
        seen = rejected_ever[-1].copy()
        k1 = k0 + int(np.count_nonzero((idx >= a) & (idx < z)))
        if k1 > k0:
            accepted = ~rejected_ever[idx[k0:k1] - a]
            any_acc = accepted.any(axis=1)
            first = np.argmax(accepted, axis=1)                                                         # first / last accepted grid point of each reported time (rows with none stay NaN)
            last = accepted.shape[1] - 1 - np.argmax(accepted[:, ::-1], axis=1)
            sl_lo, sl_hi = np.full(k1 - k0, np.nan), np.full(k1 - k0, np.nan)
            # widened to the neighbouring grid point (to the bound at the ends): the hull of the accepted grid points alone can miss a mean in the first/last cell or at a bound
            sl_lo[any_acc] = np.where(first[any_acc] > 0, ms[np.maximum(first[any_acc] - 1, 0)], 0.0)
            sl_hi[any_acc] = np.where(last[any_acc] < len(ms) - 1, ms[np.minimum(last[any_acc] + 1, len(ms) - 1)], 1.0)
            lo[k0:k1], hi[k0:k1] = sl_lo, sl_hi
        k0 = k1
    scale = upper - lower
    est = (np.cumsum(x) / np.arange(1, T + 1))[idx]
    notes = [f"Grid of {grid} candidate means on the scaled interval: resolution {(scale / (grid + 1)):.3g} in the units of the data ({spacing} spacing); the interval is widened to the neighbouring grid point at each end.",
             "Valid when the conditional mean is CONSTANT over the sample (i.i.d. or stationary conditional mean). It carries no guarantee for a mean that changes over time (shown by simulation)."]
    if n_bad:
        notes.append(f"{n_bad} observation(s) were clipped to the bounds.")
    return ConfidenceSequence(times=idx + 1, lower=lower + lo * scale, upper=lower + hi * scale, estimate=est, alpha=alpha, method="confidence_sequence_betting", notes=notes)


def confidence_sequence_subgaussian(x, sigma: float, alpha: float = 0.05, t_opt: int = 250, every: int = 1) -> ConfidenceSequence:
    """The normal-mixture confidence sequence for the mean of conditionally ``sigma``-sub-Gaussian observations (Robbins 1970; Howard et al. 2021).

    With ``S_t`` the sum of centred observations and a ``N(0, v)`` mixing distribution on the exponent, the mixture supermartingale is
    ``(1 + v s^2 t)^(-1/2) exp(v S_t^2 / (2 (1 + v s^2 t)))`` and ``|S_t| <= sqrt((s^2 t + 1/v) (log(1 + v s^2 t) + 2 log(2/alpha)))`` for all t with probability >= 1 - alpha.
    ``v`` is chosen to make the interval narrowest at ``t_opt`` (the interval is valid at every t whatever ``t_opt`` is).
    """
    sigma = _real(sigma, "sigma")
    if not sigma > 0:
        raise ValueError("sigma must be positive")
    alpha = _alpha(alpha)
    every = _positive_int(every, "every", 1)
    t_opt = _real(t_opt, "t_opt")
    if not t_opt > 0:
        raise ValueError("t_opt must be positive")
    x = np.asarray(x, float).ravel()
    if not np.all(np.isfinite(x)) or len(x) == 0:
        raise ValueError("observations must be finite and non-empty")
    L = 2.0 * np.log(2.0 / alpha)

    def width_at(logv: float, t: float) -> float:
        v = np.exp(logv)
        return np.sqrt((sigma**2 * t + 1.0 / v) * (np.log1p(v * sigma**2 * t) + L)) / t

    res = optimize.minimize_scalar(lambda lv: width_at(lv, float(t_opt)), bounds=(-30.0, 30.0), method="bounded")
    v = float(np.exp(res.x))
    T = len(x)
    t = np.arange(1, T + 1, dtype=float)
    half = np.sqrt((sigma**2 * t + 1.0 / v) * (np.log1p(v * sigma**2 * t) + L)) / t
    mean = np.cumsum(x) / t
    idx = np.arange(0, T, max(1, every))
    return ConfidenceSequence(times=idx + 1, lower=(mean - half)[idx], upper=(mean + half)[idx], estimate=mean[idx], alpha=alpha, method="confidence_sequence_subgaussian",
                              notes=[f"Mixing variance v = {v:.4g}, tuned for t = {t_opt}.", "Needs conditionally sigma-sub-Gaussian observations: heavy-tailed returns violate this and the interval then under-covers."])


# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- SPRT
def sprt_gaussian(x, mu0: float, mu1: float, sigma: float, alpha: float = 0.05, beta: float = 0.2) -> dict:
    """Wald's sequential probability ratio test of ``H0: mu = mu0`` against ``H1: mu = mu1`` for i.i.d. ``N(mu, sigma^2)``; returns the decision and the stopping time.

    The log likelihood ratio is accumulated; the test stops accepting H1 when it reaches ``log((1 - beta) / alpha)`` and accepting H0 when it falls to ``log(beta / (1 - alpha))``. The
    likelihood ratio of H1 to H0 is itself a test martingale under H0, so its running maximum is an e-process (reported as ``log_e``).
    """
    mu0, mu1, sigma = _real(mu0, "mu0"), _real(mu1, "mu1"), _real(sigma, "sigma")
    if not sigma > 0 or mu1 == mu0:
        raise ValueError("sigma must be positive and mu1 must differ from mu0")
    alpha, beta = _alpha(alpha), _alpha(beta, "beta")
    if not alpha + beta < 1:
        raise ValueError("alpha and beta must lie in (0, 1) with alpha + beta < 1")
    x = _array(x, "observations")
    llr = np.cumsum((mu1 - mu0) / sigma**2 * (x - 0.5 * (mu0 + mu1)))
    up, dn = np.log((1 - beta) / alpha), np.log(beta / (1 - alpha))
    hit_up, hit_dn = np.nonzero(llr >= up)[0], np.nonzero(llr <= dn)[0]
    t_up, t_dn = (int(hit_up[0]) if len(hit_up) else None), (int(hit_dn[0]) if len(hit_dn) else None)
    if t_up is not None and (t_dn is None or t_up < t_dn):
        decision, stop = "accept_h1", t_up
    elif t_dn is not None:
        decision, stop = "accept_h0", t_dn
    else:
        decision, stop = "continue", None
    return {"decision": decision, "stopping_index": stop, "n_used": None if stop is None else stop + 1, "log_likelihood_ratio": llr, "upper_boundary": float(up), "lower_boundary": float(dn),
            "log_e": llr, "assumptions": METHOD_ASSUMPTIONS["sprt_gaussian"]}


# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- e-values and multiple testing
def p_to_e(p, kappa: float = 0.5):
    """The calibrator ``kappa p^(kappa - 1)`` (kappa in (0, 1)) turns a p-value into an e-value: its integral over [0, 1] is 1, so ``E[e] <= 1`` for any super-uniform ``p``."""
    kappa = _alpha(kappa, "kappa")
    _array(p, "p-values", 0.0, 1.0)                                                      # validation only: the shape of the input (a scalar stays a scalar) is kept
    p = np.clip(np.asarray(p, float), 1e-300, 1.0)
    return kappa * p ** (kappa - 1.0)


def e_to_p(e):
    """``min(1, 1/e)``: a valid p-value from an e-value (Markov's inequality)."""
    e = np.asarray(e, float)
    if np.any(np.isnan(e)) or np.any(e < 0):
        raise ValueError("e-values must be non-negative numbers (a NaN or negative value is not an e-value; mapping it to p = 1 would hide the error)")
    return np.minimum(1.0, 1.0 / np.maximum(e, 1e-300))


def merge_e_values(e, how: str = "mean"):
    """Combine e-values for the SAME hypothesis. ``'mean'`` is valid under arbitrary dependence; ``'product'`` is valid only when the e-values are independent or sequentially conditional
    (each a conditional e-value given the earlier ones), and is then the capital process of the combined bets."""
    e = np.asarray(e, float).ravel()
    if len(e) == 0:
        raise ValueError("need at least one e-value to merge")
    if np.any(np.isnan(e)) or np.any(e < 0):
        raise ValueError("e-values must be non-negative numbers (a NaN would propagate silently)")
    if how == "mean":
        return float(e.mean())
    if how == "product":
        return float(np.prod(e))
    raise ValueError("how must be 'mean' or 'product'")


def e_bh(e, alpha: float = 0.05) -> dict:
    """The e-BH procedure: reject the hypotheses with the ``k*`` largest e-values where ``k* = max{k : e_(k) >= m / (alpha k)}``. FDR <= alpha m0/m under arbitrary dependence."""
    e = _array(e, "e-values", 0.0)
    m = len(e)
    alpha = _alpha(alpha)
    if m == 0:
        raise ValueError("need at least one e-value")
    order = np.argsort(-e)
    ks = np.arange(1, m + 1)
    ok = e[order] >= m / (alpha * ks)
    kstar = int(ks[ok].max()) if ok.any() else 0
    rej = np.zeros(m, bool)
    rej[order[:kstar]] = True
    return {"rejected": rej, "n_rejected": kstar, "threshold_e": (m / (alpha * kstar)) if kstar else None, "guarantee": "FDR <= alpha * m0 / m under any dependence"}


def e_bonferroni(e, alpha: float = 0.05) -> dict:
    """Reject every hypothesis with ``e_i >= m / alpha``: familywise error <= alpha under arbitrary dependence."""
    e = _array(e, "e-values", 0.0)
    alpha = _alpha(alpha)
    if len(e) == 0:
        raise ValueError("need at least one e-value")
    rej = e >= len(e) / alpha
    return {"rejected": rej, "n_rejected": int(rej.sum()), "threshold_e": len(e) / alpha, "guarantee": METHOD_ASSUMPTIONS["e_bonferroni"]["guarantee"]}


_GAMMA_CACHE: dict = {}


GAMMA_HORIZON = 100_000


def gamma_sequence(n: int = GAMMA_HORIZON) -> np.ndarray:
    """The non-negative sequence ``gamma_j`` summing to 1 over ``j = 1..n`` used to spend the error budget online: ``gamma_j`` proportional to ``log(max(j, 2)) / (j exp(sqrt(log j)))``
    (Javanmard and Montanari 2018). Index 0 is unused (so ``gamma[j]`` is ``gamma_j``). Tests beyond ``n`` are refused: the budget is finite. The procedures below always use the FIXED default horizon, so the
    level of hypothesis t does not change when more hypotheses arrive later (a requirement of *online* control)."""
    if n not in _GAMMA_CACHE:
        j = np.arange(1, n + 1, dtype=float)
        g = np.log(np.maximum(j, 2.0)) / (j * np.exp(np.sqrt(np.log(j))))
        _GAMMA_CACHE[n] = np.concatenate([[0.0], g / g.sum()])
    return _GAMMA_CACHE[n]


def lord_plus_plus(p, alpha: float = 0.05, w0: float | None = None, gamma: np.ndarray | None = None) -> dict:
    """LORD++: ``alpha_t = gamma_t W0 + gamma_(t - tau_1) (alpha - W0) + alpha sum_{j >= 2} gamma_(t - tau_j)`` with ``tau_j`` the time of the j-th rejection; reject when ``p_t <= alpha_t``."""
    p = _array(p, "p-values", 0.0, 1.0)
    alpha = _alpha(alpha)
    n = len(p)
    g = gamma_sequence() if gamma is None else gamma
    if n >= len(g):
        raise ValueError("more hypotheses than the gamma sequence covers")
    w0 = alpha / 2.0 if w0 is None else _real(w0, "w0")
    if not 0.0 <= w0 <= alpha:
        raise ValueError("w0 must lie in [0, alpha]")
    taus: list[int] = []
    levels = np.zeros(n)
    rej = np.zeros(n, bool)
    for t in range(1, n + 1):
        a = g[t] * w0
        for i, tau in enumerate(taus):
            a += g[t - tau] * ((alpha - w0) if i == 0 else alpha)
        levels[t - 1] = a
        if p[t - 1] <= a:
            rej[t - 1] = True
            taus.append(t)
    return {"rejected": rej, "levels": levels, "n_rejected": int(rej.sum()), "guarantee": METHOD_ASSUMPTIONS["lord_plus_plus"]["guarantee"]}


def saffron(p, alpha: float = 0.05, lam: float = 0.5, w0: float | None = None, gamma: np.ndarray | None = None) -> dict:
    """SAFFRON: ``alpha_t = min(lambda, W0 gamma_(t - C0+) + ((1 - lambda) alpha - W0) gamma_(t - tau_1 - C1+) + (1 - lambda) alpha sum_{j >= 2} gamma_(t - tau_j - Cj+))`` where
    ``C_j+`` counts the candidates (``p <= lambda``) after the j-th rejection; reject when ``p_t <= alpha_t`` (Ramdas et al. 2018)."""
    p = _array(p, "p-values", 0.0, 1.0)
    alpha = _alpha(alpha)
    n = len(p)
    lam = _alpha(lam, "lam")
    g = gamma_sequence() if gamma is None else gamma
    if n >= len(g):
        raise ValueError("more hypotheses than the gamma sequence covers")
    cap = (1.0 - lam) * alpha                                                       # W0 <= alpha in the paper's parameterisation (alpha_t = min(lambda, (1 - lambda)[W0 ... ])), i.e. w0 <= (1 - lambda) alpha here
    w0 = cap / 2.0 if w0 is None else _real(w0, "w0")
    if not 0.0 <= w0 <= cap:
        raise ValueError(f"w0 must lie in [0, (1 - lambda) * alpha] = [0, {cap:.6g}]")
    cand = (p <= lam).astype(int)
    cum = np.concatenate([[0], np.cumsum(cand)])                                  # cum[i] = candidates among the first i hypotheses
    taus: list[int] = []
    levels = np.zeros(n)
    rej = np.zeros(n, bool)
    for t in range(1, n + 1):
        c0 = cum[t - 1]
        a = w0 * g[t - c0]
        for i, tau in enumerate(taus):
            cj = cum[t - 1] - cum[tau]
            a += g[t - tau - cj] * (((1 - lam) * alpha - w0) if i == 0 else (1 - lam) * alpha)
        a = min(lam, a)
        levels[t - 1] = a
        if p[t - 1] <= a:
            rej[t - 1] = True
            taus.append(t)
    return {"rejected": rej, "levels": levels, "n_rejected": int(rej.sum()), "guarantee": METHOD_ASSUMPTIONS["saffron"]["guarantee"]}


def e_lond(e, alpha: float = 0.05, gamma: np.ndarray | None = None) -> dict:
    """e-LOND: reject hypothesis t when ``e_t >= 1 / (alpha gamma_t (R_(t-1) + 1))`` where ``R`` counts earlier rejections; FDR <= alpha under arbitrary dependence (Xu and Ramdas 2024)."""
    e = _array(e, "e-values", 0.0)
    alpha = _alpha(alpha)
    n = len(e)
    g = gamma_sequence() if gamma is None else gamma
    if n >= len(g):
        raise ValueError("more hypotheses than the gamma sequence covers")
    rej = np.zeros(n, bool)
    levels = np.zeros(n)
    r = 0
    for t in range(1, n + 1):
        levels[t - 1] = alpha * g[t] * (r + 1)                                    # the p-value-scale level: reject iff 1/e <= level
        if e[t - 1] >= 1.0 / levels[t - 1]:
            rej[t - 1] = True
            r += 1
    return {"rejected": rej, "levels": levels, "n_rejected": int(rej.sum()), "guarantee": METHOD_ASSUMPTIONS["e_lond"]["guarantee"]}


def _weights(gamma, n: int) -> np.ndarray:
    """The error-budget weights ``gamma_1..gamma_n`` (index 0 unused as in :func:`gamma_sequence`): finite, non-negative, summing to at most 1 over ALL indices (a larger sum voids the guarantee)."""
    g = gamma_sequence() if gamma is None else np.asarray(gamma, float)
    if g.ndim != 1 or len(g) < 2:
        raise ValueError("gamma must be a vector with an unused index 0 followed by gamma_1, gamma_2, ...")
    if not np.all(np.isfinite(g)) or np.any(g < 0):
        raise ValueError("gamma must be finite and non-negative")
    if g[1:].sum() > 1.0 + 1e-9:
        raise ValueError("the weights gamma_1, gamma_2, ... must sum to at most 1: a larger total spends more error budget than alpha")
    if n >= len(g):
        raise ValueError("more hypotheses than the gamma sequence covers")
    return g


def online_e_bh(e, alpha: float = 0.05, gamma: np.ndarray | None = None) -> dict:
    """Online e-BH of Fischer, Xu and Ramdas (arXiv:2407.20683, Section 2), the base procedure for arbitrarily dependent e-values.

    With weights ``gamma_i >= 0`` (``sum <= 1``) the rejection set after ``t`` hypotheses is ``R_t = {i <= t : E_i >= 1 / (k*_t alpha gamma_i)}`` where
    ``k*_t = max{k in 1..t : #{j <= t : E_j >= 1/(k alpha gamma_j)} >= k}`` (``max(empty) = 0``, ``1/0 = inf``). ``k*_t`` is non-decreasing, so ``R_1 <= R_2 <= ...``: a rejection is
    never retracted, but a hypothesis that was NOT rejected when it arrived can be rejected later ("online with accept-to-reject changes"; the page and the reply say so: this is *not* a
    fully online procedure that must decide at arrival). ``|R_t| = k*_t``. Guarantee: ``E[sup_t FDP_t] <= alpha * pi0``, hence FDR <= alpha at every fixed and every data-adaptive stopping time.
    With ``gamma_i = 1/K`` for ``i <= K`` and ``0`` after, ``R_K`` is exactly the batch :func:`e_bh` rejection set. ``R_t`` contains the e-LOND rejection set at every ``t``.

    Returns ``rejected`` (final set), ``k_star`` (the path ``k*_t``), ``rejection_time`` (the 1-based time at which each rejected hypothesis entered the set, -1 if never; a value greater than its
    own index is an accept-to-reject change), ``n_late`` (how many rejections came after arrival) and ``levels`` (p-scale levels ``alpha gamma_i k*_n``: reject iff ``1/e_i <= level_i``).
    Cost is O(n * kmax) with ``kmax`` the final number of rejections, so streams of 1e5 with a few thousand rejections remain fast.
    """
    e = _array(e, "e-values", 0.0)
    alpha = _alpha(alpha)
    n = len(e)
    if n == 0:
        raise ValueError("need at least one e-value")
    g = _weights(gamma, n)
    w = alpha * g[1:n + 1] * e                                                         # hypothesis i is in R when k * w_i >= 1
    need = np.full(n, np.inf)
    pos = w > 0
    with np.errstate(over="ignore", divide="ignore"):
        k0 = np.ceil(1.0 / w[pos])
    k0 = np.maximum(k0, 1.0)
    k0 = np.where(np.isfinite(k0) & (k0 * w[pos] < 1.0), k0 + 1.0, k0)                  # rounding guards at the boundary k * w == 1
    k0 = np.where(np.isfinite(k0) & (k0 > 1.0) & ((k0 - 1.0) * w[pos] >= 1.0), k0 - 1.0, k0)
    need[pos] = k0                                                                       # the smallest integer k with E_i >= 1 / (k alpha gamma_i)
    finite = np.sort(need[need <= n])
    ks = np.arange(1, len(finite) + 1)
    ok = finite <= ks                                                                    # the final k* is max{k : #{need <= k} >= k}, an upper bound on every k*_t
    kmax = int(ks[ok].max()) if ok.any() else 0
    path = np.zeros(n, dtype=int)
    if kmax:
        counts = np.zeros(kmax + 1, dtype=np.int64)                                    # counts[k] = #{j so far : need_j <= k}
        grid = np.arange(kmax + 1)
        k_now = 0
        for t in range(n):
            v = need[t]
            if v <= kmax:
                counts[int(v):] += 1
                lo = k_now + 1
                hit = np.nonzero(counts[lo:] >= grid[lo:])[0]
                if len(hit):
                    k_now = lo + int(hit[-1])
            path[t] = k_now
    rej_time = np.full(n, -1, dtype=int)
    reach = need <= (path[-1] if n else 0)
    first = np.searchsorted(path, need[reach], side="left") + 1                          # first t (1-based) with k*_t >= need_i
    rej_time[reach] = np.maximum(first, np.nonzero(reach)[0] + 1)
    rejected = rej_time > 0
    kfin = int(path[-1])
    late = int((rej_time[rejected] > np.nonzero(rejected)[0] + 1).sum())
    return {"rejected": rejected, "n_rejected": int(rejected.sum()), "k_star": path, "rejection_time": rej_time, "n_late": late, "levels": alpha * g[1:n + 1] * kfin,
            "guarantee": METHOD_ASSUMPTIONS["online_e_bh"]["guarantee"]}


def _saffron_dependence_figures() -> str:
    """The SAFFRON FDR figures quoted in the dependence warning, READ from the committed simulation report (never hand-typed); empty if the report is unavailable."""
    try:
        import json
        from pathlib import Path
        rep = json.loads((Path(__file__).resolve().parents[2] / "reports" / "sequential_simulations.json").read_text())["online_fdr_dependence"]
        return (f" (SAFFRON simulated FDR {rep['rho_0.9']['procedures']['saffron']['fdr']:.2f} at alpha {rep['alpha']:g} under correlation 0.9 and {rep['copied_nulls']['procedures']['saffron']['fdr']:.2f} "
                "when the null p-values are one repeated draw; reports/sequential_simulations.json, online_fdr_dependence)")
    except Exception:
        return " (see reports/sequential_simulations.json, online_fdr_dependence, for the simulated excess)"


def dependence_diagnostic(p, other_streams=None, tie_min: int = 5, z: float = 4.0, rho_min: float = 0.3, ks_level: float = 1e-3) -> dict:
    """A WARNING about p-value streams that look incompatible with the independence LORD++ and SAFFRON assume. It is a screen for four specific patterns, not a test of independence:
    a failure to flag proves nothing (measured: a common-factor correlation of 0.9 inside ONE stream is not reliably flagged, see the simulation study).

    * ``duplicates``      the same value in (0, 1) repeated at least ``max(tie_min, 2% of n)`` times: independent continuous p-values never tie (discrete tests do: then the ties are expected but the p-values are not uniform either);
    * ``serial``          the largest |autocorrelation| over lags 1..5 of the normal scores ``Phi^-1(p)`` exceeds ``z / sqrt(n)`` (false-alarm probability about 3e-4 per stream at z = 4 under independence);
    * ``null_region``     the p-values above 1/2, which are overwhelmingly nulls, depart from uniformity on (1/2, 1) by a Kolmogorov-Smirnov test at level ``ks_level`` (needs 20 such values). Strong common dependence concentrates them, but so does any non-uniform (conservative or anti-conservative) null: the flag says "look", not "dependent";
    * ``cross_series``    when ``other_streams`` (aligned p-value series for the same positions) are given: the largest |Spearman correlation| between any two series exceeds ``max(rho_min, z / sqrt(n))``.
    Each check has a documented false-alarm rate under independent uniform nulls and is exercised in the tests; none has power against every dependence structure.
    """
    from scipy import stats
    tie_min = _positive_int(tie_min, "tie_min", 1)
    z, rho_min, ks_level = _real(z, "z"), _real(rho_min, "rho_min"), _alpha(ks_level, "ks_level")
    p = _array(p, "p-values", 0.0, 1.0)
    n = len(p)
    flags: list[dict] = []
    checked = ["duplicates", "serial", "null_region"]
    inner = p[(p > 0.0) & (p < 1.0)]
    if len(inner):
        _, counts = np.unique(np.round(inner, 12), return_counts=True)
        top = int(counts.max())
        if top >= max(tie_min, int(np.ceil(0.02 * n))):
            flags.append({"code": "duplicates", "statistic": top, "message": f"{top} p-values are identical (a value repeated {top} times in {n}); independent continuous p-values never tie, so these are copies of one another or come from a discrete test"})
    if n >= 30:
        sc = stats.norm.ppf(np.clip(p, 1e-12, 1 - 1e-12))
        c = sc - sc.mean()
        den = float((c * c).sum())
        if den > 0:
            r = np.array([float((c[:-k] * c[k:]).sum()) / den for k in range(1, 6)])
            worst = int(np.argmax(np.abs(r)))
            if abs(r[worst]) > z / np.sqrt(n):
                flags.append({"code": "serial", "statistic": float(r[worst]), "message": f"the normal scores of the p-values have lag-{worst + 1} autocorrelation {r[worst]:+.2f} (|r| > {z / np.sqrt(n):.2f} = {z:g}/sqrt(n))"})
    upper = p[p > 0.5]
    if len(upper) >= 20:
        ks = stats.kstest(upper, "uniform", args=(0.5, 0.5))
        if ks.pvalue < ks_level:
            flags.append({"code": "null_region", "statistic": float(ks.statistic), "message": f"the {len(upper)} p-values above 1/2 are not uniform on (1/2, 1) (Kolmogorov-Smirnov p = {ks.pvalue:.1e}); that happens under strong common dependence but also when the null p-values are not uniform (conservative or discrete tests)"})
    if other_streams:
        checked.append("cross_series")
        series = [p] + [_array(o, "other_streams entry", 0.0, 1.0) for o in other_streams]
        if any(len(s_) != n for s_ in series):
            raise ValueError("every stream in other_streams must have the same length as the p-values")
        if n >= 10:
            rho = np.corrcoef(np.vstack([stats.rankdata(s_) for s_ in series]))                  # Spearman = Pearson on ranks
            off = np.abs(rho - np.eye(len(series)))
            off[np.isnan(off)] = 0.0
            thr = max(rho_min, z / np.sqrt(n))
            i, j = np.unravel_index(int(np.argmax(off)), off.shape)
            if off[i, j] > thr:
                flags.append({"code": "cross_series", "statistic": float(rho[i, j]), "message": f"series {i} and {j} have Spearman correlation {rho[i, j]:+.2f} over {n} positions (threshold {thr:.2f}); LORD++ and SAFFRON need independence"})
    warning = None
    if flags:
        warning = ("The p-value stream looks dependent or non-uniform (" + "; ".join(f["message"] for f in flags) + f"). LORD++ and SAFFRON assume independent p-values and can exceed their level otherwise{_saffron_dependence_figures()}. "
                   "Where dependence is plausible use e-values with e-LOND or online e-BH (arbitrary dependence). This screen detects only the listed patterns.")
    return {"flags": flags, "checked": checked, "n": n, "warning": warning, "caveat": "A screen for specific patterns (ties, serial correlation of normal scores, a non-uniform null region, cross-series correlation); not a test of independence."}


# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- applications
def sequential_mean_test(x, null_mean: float, lower: float, upper: float, alpha: float = 0.05, side: str = "greater", clip: bool = False, grid: int = 401, every: int = 1) -> dict:
    """The sequential analysis of a mean (excess return, IC, loss difference...): the e-process against ``null_mean``, the confidence sequence around the running mean, and when each crossed."""
    alpha = _alpha(alpha)                                                            # validated BEFORE it is divided or passed on
    ep = mixture_e_process(x, null_mean, lower, upper, side=side, clip=clip, alpha_levels=(alpha, alpha / 5))
    ag = betting_e_process(x, null_mean, lower, upper, side=side, clip=clip, alpha_levels=(alpha, alpha / 5))
    cs = confidence_sequence_betting(x, lower, upper, alpha=alpha, grid=grid, every=every, clip=clip)
    return {"alpha": alpha, "side": side, "null_mean": null_mean, "n": ep.n, "mixture": ep.summary(), "agrapa": ag.summary(), "log_e_mixture": ep.log_e, "log_e_agrapa": ag.log_e,
            "confidence_sequence": cs, "assumptions": {k: METHOD_ASSUMPTIONS[k] for k in ("betting_e_process", "confidence_sequence_betting")}}


def sequential_sharpe_bounds(r, lower: float, upper: float, alpha: float = 0.05, grid: int = 401, every: int = 1, clip: bool = False) -> dict:
    """An anytime-valid interval for the Sharpe ratio ``S = mu / sigma`` of a bounded return series whose conditional mean and second moment are constant (i.i.d. or stationary).

    Write ``rho = mu / sqrt(m2)`` with ``m2 = E[r^2] = mu^2 + sigma^2``. Then ``S = rho / sqrt(1 - rho^2)`` is **strictly increasing in rho**, so exact bounds on ``rho`` give exact bounds on ``S``.
    ``rho`` is bounded by composing a confidence sequence for ``mu`` and one for ``m2`` (``alpha/2`` each, union bound) and taking the extreme values of ``mu / sqrt(m2)`` over the resulting box
    (clipped to [-1, 1]; an upper bound of ``rho >= 1`` gives an unbounded upper Sharpe bound). The interval inherits the confidence sequences' requirement of a constant conditional mean and their grid
    resolution. Returns are per period (not annualised). The earlier description of this bound as a conservative bound on the Sharpe ratio was wrong: ``mu / sqrt(m2)`` is not the Sharpe ratio.
    """
    alpha = _alpha(alpha)                                                            # validated BEFORE halving: alpha = 1.5 or True must not become an effective level in (0.5, 1)
    r, n_bad = _as_bounded(r, lower, upper, clip)
    cs_mean = confidence_sequence_betting(r, lower, upper, alpha=alpha / 2.0, grid=grid, every=every)
    sq_hi = max(lower**2, upper**2)
    cs_sq = confidence_sequence_betting(r**2, 0.0, sq_hi, alpha=alpha / 2.0, grid=grid, every=every, spacing="log")
    m_lo, m_hi, s_lo, s_hi = cs_mean.lower, cs_mean.upper, np.sqrt(np.maximum(cs_sq.lower, 0.0)), np.sqrt(np.maximum(cs_sq.upper, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho_lo = np.where(m_lo >= 0, m_lo / np.where(s_hi > 0, s_hi, np.nan), m_lo / np.where(s_lo > 0, s_lo, np.nan))
        rho_hi = np.where(m_hi >= 0, m_hi / np.where(s_lo > 0, s_lo, np.nan), m_hi / np.where(s_hi > 0, s_hi, np.nan))
    rho_lo, rho_hi = np.clip(np.nan_to_num(rho_lo, nan=-1.0, posinf=1.0, neginf=-1.0), -1.0, 1.0), np.clip(np.nan_to_num(rho_hi, nan=1.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)

    def to_sharpe(rho: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(rho) >= 1.0, np.sign(rho) * np.inf, rho / np.sqrt(1.0 - rho**2))

    lo, hi = to_sharpe(rho_lo), to_sharpe(rho_hi)
    mean_hat = cs_mean.estimate
    m2_hat = np.cumsum(r**2)[cs_mean.times - 1] / cs_mean.times
    rho_hat = np.clip(mean_hat / np.sqrt(np.maximum(m2_hat, 1e-300)), -0.999999, 0.999999)
    est = to_sharpe(rho_hat)
    notes = ["Exact transformation: S = rho / sqrt(1 - rho^2) with rho = E[r] / sqrt(E[r^2]) is increasing, so the bounds on rho are bounds on the Sharpe ratio.",
             "Requires a constant conditional mean and second moment (i.i.d. or stationary); per period, not annualised: multiply by sqrt(periods per year) only if returns are serially uncorrelated.",
             "An infinite upper bound means the data cannot yet exclude a Sharpe ratio of any size."]
    if n_bad:
        notes.append(f"{n_bad} return(s) were clipped to the bounds.")
    return {"alpha": alpha, "times": cs_mean.times, "lower": lo, "upper": hi, "estimate": est, "rho_lower": rho_lo, "rho_upper": rho_hi, "mean": cs_mean, "second_moment": cs_sq, "notes": notes,
            "assumptions": METHOD_ASSUMPTIONS["sequential_sharpe_bounds"]}


def compare_forecasters(loss_a, loss_b, bound: float | None = None, alpha: float = 0.05, grid: int = 401, every: int = 1) -> dict:
    """Sequential comparison of two forecasters from their per-period losses on the same targets.

    ``D_t = loss_A - loss_B`` must satisfy ``|D_t| <= bound`` with ``bound`` fixed in advance. Two one-sided e-processes (A better, B better) and a confidence sequence for the average loss
    difference are returned. If ``bound`` is not given the largest observed |D| is used and the result is marked ``anytime_valid: False`` (the bound then depends on the data).
    """
    alpha = _alpha(alpha)
    a, b = _array(loss_a, "loss_a"), _array(loss_b, "loss_b")
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("the two loss series must have the same non-zero length")
    d = a - b
    declared = bound is not None
    try:
        bnd = _real(bound, "bound") if declared else float(np.max(np.abs(d)))
    except ValueError:
        raise ValueError("bound must be a finite positive number") from None
    if not np.isfinite(bnd) or bnd <= 0:
        raise ValueError("bound must be positive and finite (the losses are identical)")
    a_better = mixture_e_process(d, 0.0, -bnd, bnd, side="less", alpha_levels=(alpha,))          # evidence that the mean difference is below 0: A's loss is smaller
    b_better = mixture_e_process(d, 0.0, -bnd, bnd, side="greater", alpha_levels=(alpha,))
    cs = confidence_sequence_betting(d, -bnd, bnd, alpha=alpha, grid=grid, every=every)
    thr = np.log(2.0 / alpha)                                                     # two one-sided tests: Bonferroni
    ia, ib = np.nonzero(a_better.log_e >= thr)[0], np.nonzero(b_better.log_e >= thr)[0]
    return {"alpha": alpha, "bound": bnd, "anytime_valid": declared, "n": len(d), "mean_loss_difference": float(d.mean()), "log_e_a_better": a_better.log_e, "log_e_b_better": b_better.log_e,
            "a_better_first_index": int(ia[0]) if len(ia) else None, "b_better_first_index": int(ib[0]) if len(ib) else None, "confidence_sequence": cs,
            "verdict": "A better" if len(ia) and not len(ib) else ("B better" if len(ib) and not len(ia) else "no decision"),
            "notes": ([] if declared else ["bound estimated from the data: the guarantee is NOT anytime-valid; declare a bound in advance."]) + ["Two one-sided tests, each at alpha/2."],
            "assumptions": METHOD_ASSUMPTIONS["compare_forecasters"]}


def var_e_process(losses, var_forecast, level: float = 0.99, side: str = "greater", alpha_levels: tuple = (0.05, 0.01), by_previous_breach: bool = False, cap: float = 0.75) -> EProcess:
    """Sequential VaR backtest: betting on the exceedance indicator ``1{L_t > VaR_t}`` against its stated probability ``q = 1 - level``.

    ``side='greater'`` looks for too many exceedances (risk understated); ``'less'`` for too few (capital wasted). The null is on the *conditional* exceedance probability, so the process is
    valid whatever the dependence between breaches. The default bettor learns one exceedance rate and so detects a wrong *rate*; with ``by_previous_breach=True`` it learns a separate
    rate for the day after a breach and the day after a non-breach (predictably, from earlier days only), so it also detects *clustered* breaches whose long-run rate is right.
    ``losses`` are positive for losses; ``var_forecast`` is the VaR made *before* each loss was seen.
    """
    level = _alpha(level, "level")
    cap = _alpha(cap, "cap")
    if side not in ("greater", "less"):                                              # on every path, including by_previous_breach
        raise ValueError("side must be 'greater' or 'less'")
    alpha_levels = _alpha_levels(alpha_levels)
    L, V = _array(losses, "losses"), _array(var_forecast, "var_forecast")
    if L.shape != V.shape or len(L) == 0:
        raise ValueError("losses and var_forecast must have the same non-zero length")
    hit = (L > V).astype(float)
    q = 1.0 - level
    if not by_previous_breach:
        ep = betting_e_process(hit, q, 0.0, 1.0, side=side, alpha_levels=alpha_levels, cap=cap)
        notes = [f"Exceedance rate {hit.mean():.4g} against the stated {q:.4g} ({int(hit.sum())} of {len(hit)}).", "Conditional null; the default bettor detects a wrong rate, not clustering (see by_previous_breach)."]
    else:
        xs, m = (hit, q) if side == "greater" else (1.0 - hit, 1.0 - q)
        state = np.concatenate([[0], hit[:-1]]).astype(int)                          # was yesterday a breach?
        lam = np.zeros(len(xs))
        cnt = np.array([[0.0, 0.0], [0.0, 0.0]])                                      # [state][sum of x, n] built from earlier days only
        for t in range(len(xs)):
            s_t = state[t]
            n_s = cnt[s_t, 1]
            mu = (m + cnt[s_t, 0]) / (n_s + 1.0)                                       # prior mean = the null rate, weight one observation
            var = max(mu * (1.0 - mu), 1e-6)
            lam[t] = float(np.clip((mu - m) / (var + (mu - m) ** 2), 0.0, cap / m))
            cnt[s_t, 0] += xs[t]
            cnt[s_t, 1] += 1.0
        ep = EProcess(log_e=np.cumsum(np.log1p(lam * (xs - m))), alpha_levels=alpha_levels, side=side, null_mean=float(q), bets=lam)
        notes = [f"Exceedance rate {hit.mean():.4g} against the stated {q:.4g} ({int(hit.sum())} of {len(hit)}).", "Bets use separate predictable rate estimates after a breach and after a non-breach: detects clustering."]
    ep.method = "var_e_process"
    ep.notes = notes
    return ep


def _kelly_bets(z: np.ndarray, lam_max: float, n_grid: int = 60) -> np.ndarray:
    """Predictable bets for factors ``1 + lambda (z - 1)``: at each step the grid value of lambda in [0, lam_max] with the best log-growth on the PAST ``z`` (ties to the smallest bet)."""
    lams = np.linspace(0.0, lam_max, n_grid)
    growth = np.cumsum(np.log1p(lams[None, :] * (z[:, None] - 1.0)), axis=0)       # (T, G), growth through step t
    best = np.argmax(growth, axis=1)
    lam = lams[best]
    return np.concatenate([[lams[1] if n_grid > 1 else 0.0], lam[:-1]])           # bet at t uses only z_1..z_{t-1}; the first bet is small but non-zero


def es_e_process(losses, var_forecast, es_forecast, level: float = 0.975, lam_max: float = 0.75, alpha_levels: tuple = (0.05, 0.01)) -> EProcess:
    """Sequential Expected Shortfall backtest by the Rockafellar-Uryasev identity.

    If ``VaR_t`` is the true ``level``-quantile and ``ES_t`` the true expected shortfall then ``E[(L_t - VaR_t)^+] = (1 - level)(ES_t - VaR_t)``, so ``Z_t = (L_t - VaR_t)^+ / ((1 - level)
    (ES_t - VaR_t))`` has conditional mean 1: an e-value for "the ES forecast is not understated". The capital process is ``prod (1 + lambda_t (Z_t - 1))`` with ``lambda_t in [0, lam_max]``
    chosen from the past (growth-optimal on earlier ``Z``). Requires ``ES_t > VaR_t``; the null is conditional on the VaR forecast being the true quantile: combine with
    :func:`var_e_process` (see :func:`joint_var_es_e_process`) to test both.
    """
    level = _alpha(level, "level")
    lam_max = _alpha(lam_max, "lam_max")
    alpha_levels = _alpha_levels(alpha_levels)
    L, V, E = (_array(a, n) for a, n in ((losses, "losses"), (var_forecast, "var_forecast"), (es_forecast, "es_forecast")))
    if not (L.shape == V.shape == E.shape) or len(L) == 0:
        raise ValueError("losses, var_forecast and es_forecast must have the same non-zero length")
    if np.any(E <= V):
        raise ValueError("every ES forecast must exceed its VaR forecast")
    z = np.maximum(L - V, 0.0) / ((1.0 - level) * (E - V))
    lam = _kelly_bets(z, lam_max)
    log_e = np.cumsum(np.log1p(lam * (z - 1.0)))
    notes = [f"Mean of Z_t = {z.mean():.4g} (1 under correct VaR and ES; > 1 means the ES forecast is too low).", "Conditional on the VaR forecast being the true quantile."]
    return EProcess(log_e=log_e, alpha_levels=alpha_levels, method="es_e_process", side="greater", null_mean=1.0, bets=lam, notes=notes)


def joint_var_es_e_process(losses, var_forecast, es_forecast, level: float = 0.975, alpha_levels: tuple = (0.05, 0.01)) -> EProcess:
    """The average of the VaR and ES e-processes: an e-process for the joint null (VaR exceedance probability <= 1 - level, and ES not understated), valid under arbitrary dependence."""
    v = var_e_process(losses, var_forecast, level, alpha_levels=alpha_levels)
    e = es_e_process(losses, var_forecast, es_forecast, level, alpha_levels=alpha_levels)
    log_e = np.logaddexp(v.log_e, e.log_e) - np.log(2.0)
    return EProcess(log_e=log_e, alpha_levels=alpha_levels, method="joint_var_es_e_process", side="greater", notes=["Average of two e-processes: valid with arbitrary dependence between them."] + v.notes + e.notes)


def e_detector(x, reference_mean: float, lower: float, upper: float, delta: float, alpha: float = 0.01, direction: str = "decrease") -> dict:
    """A Shiryaev-Roberts-type e-detector for a persistent shift in the mean (alpha decay: ``direction='decrease'``).

    ``R_t = (R_(t-1) + 1) (1 + lambda (m - x_t))`` with a bet ``lambda`` fixed from the smallest shift ``delta`` worth detecting, ``lambda = delta / (s^2 + delta^2)`` in scaled units with
    ``s^2`` the largest variance a bounded variable can have under the reference (``m (1 - m)``). Under no change each factor has conditional mean <= 1, ``R_t - t`` is a supermartingale
    and the alarm threshold ``1/alpha`` gives an average run length of at least ``1/alpha`` observations. Returns the alarm index (or None) and the estimated change point.
    """
    if direction not in ("decrease", "increase"):
        raise ValueError("direction must be 'decrease' or 'increase'")
    alpha = _alpha(alpha)
    x, _ = _as_bounded(x, lower, upper, False)
    xs, m = _unit(x, reference_mean, lower, upper)
    d = _real(delta, "delta") / (upper - lower)
    if not 0.0 < d < min(m, 1.0 - m):
        raise ValueError("delta must be positive and smaller than the distance from the reference mean to the nearer bound")
    if direction == "increase":
        xs, m = 1.0 - xs, 1.0 - m
    sgn_dev = m - xs                                                              # positive when the series falls below the reference
    lam = min(d / (m * (1.0 - m) + d**2), 0.75 / (1.0 - m))
    f = 1.0 + lam * sgn_dev
    if np.any(f <= 0):
        raise ValueError("internal: bet too large for the data range")
    logf = np.log(f)
    T = len(f)
    R = np.zeros(T)
    r = 0.0
    for t in range(T):
        r = (r + 1.0) * f[t]
        R[t] = r
    thr = 1.0 / alpha
    alarm = np.nonzero(R >= thr)[0]
    ai = int(alarm[0]) if len(alarm) else None
    change = None
    if ai is not None:
        cs = np.cumsum(logf[: ai + 1])
        suffix = cs[-1] - np.concatenate([[0.0], cs[:-1]])                        # log prod_{u=s}^{ai} f_u for s = 0..ai
        change = int(np.argmax(suffix))
    return {"statistic": R, "threshold": thr, "alarm_index": ai, "estimated_change_index": change, "bet": float(lam), "alpha": alpha, "direction": direction,
            "guarantee": f"average run length under no change >= {1 / alpha:.0f} observations", "assumptions": METHOD_ASSUMPTIONS["e_detector"]}
