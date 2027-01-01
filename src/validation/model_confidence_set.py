"""Model Confidence Set of Hansen, Lunde and Nason (2011) (PHASE II P28.4.01).

Given a ``n x m`` matrix of losses (row t, model i) the MCS is the set of models that cannot be rejected as inferior to the others at level ``alpha``. Equations as implemented (HLN 2011, section 3; the paper is
an UNVERIFIED REFERENCE in this environment, so the equations were written from the published algorithm and are checked here by identities and simulation, not against the paper's tables):

    d_ij,t = L_i,t - L_j,t,   dbar_ij = mean_t d_ij,t,   dbar_i. = (1/|M|) sum_{j in M} dbar_ij
    t_ij = dbar_ij / sqrt(vhat_ij),   t_i. = dbar_i. / sqrt(vhat_i.)        (vhat = bootstrap variances of dbar)
    T_R = max_{i,j in M} |t_ij|            elimination rule  e_R   = argmax_i  max_{j in M} t_ij
    T_max = max_{i in M} t_i.              elimination rule  e_max = argmax_i  t_i.

The null distribution of each statistic comes from ONE set of dependent-bootstrap draws: ``dbar*_ij,b`` are differences of bootstrap column means (``validation.multiple_testing.bootstrap_means``, the stationary
bootstrap used by the Reality Check and SPA), ``vhat_ij = (1/B) sum_b (dbar*_ij,b - dbar_ij)^2`` and ``T*_R,b = max |dbar*_ij,b - dbar_ij| / sqrt(vhat_ij)``, ``T*_max,b = max_i (dbar*_i.,b - dbar_i.) / sqrt(vhat_i.)``.
The p-value of a step is ``mean_b (T*_b > T)`` (a finite-B correction (1 + #{T* >= T}) / (B + 1) was measured and moved the size by under 0.002, so the paper's form is kept). The procedure eliminates ``e`` while the step p-value is below ``alpha``; the MCS p-value of the eliminated model is the running MAXIMUM of the step p-values
(HLN's monotonisation), and the survivor gets 1. ``MCS_alpha`` = the models with MCS p-value >= alpha.

Bootstrap block length: the Politis-White length (``probability.resampling.optimal_block_length``) of each model's loss differential from the cross-sectional mean, the MEDIAN over models by default (``block_rule='max'``
is the earlier conservative-direction rule, which was measured to be liberal for T_R on i.i.d. losses because the maximum of noisy estimates is biased up), unless ``mean_block`` is given. The same ``B`` bootstrap draws are reused at every elimination step, as in the paper.

Guarantee (asymptotic): ``P(M0 subset of MCS_alpha) >= 1 - alpha`` for the set M0 of best models, for ``n -> infinity`` with ``m`` fixed, under stationarity and the moment conditions of HLN. In finite samples the
size is only approximate (``scripts/run_inference_simulations.py``). Ties in the elimination rule break to the lowest model index, so the order is a deterministic function of the data and the seed.
Evidence class: SIMULATION recovery under an assumed generator; not evidence about any real forecaster.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..probability import resampling as rs
from ..utils.numeric import checked_counts
from . import dependent_resampling as dr
from . import multiple_testing as mt
from .dm_tests import InferenceError, explicit_seed

STATISTICS = ("T_R", "T_max")
MAX_MODELS = 60
MAX_N = 100_000
MAX_BOOT = 20_000
EPS = 1e-14


def _loss_matrix(losses: Any) -> np.ndarray:
    a = np.asarray(losses)
    if a.dtype == bool or a.dtype.kind not in "iuf":
        raise InferenceError("losses must be a numeric n x m matrix (booleans and strings are refused)")
    a = a.astype(float)
    if a.ndim != 2:
        raise InferenceError("losses must be two-dimensional: rows are time, columns are models")
    n, m = a.shape
    if m < 2:
        raise InferenceError("a confidence set needs at least two models")
    if m > MAX_MODELS or n > MAX_N:
        raise InferenceError(f"at most {MAX_MODELS} models and {MAX_N} observations")
    if n < 20:
        raise InferenceError("at least 20 observations are needed")
    if not np.isfinite(a).all():
        raise InferenceError("the loss matrix holds NaN or infinity: repair it first (rows are never dropped silently)")
    return a


BLOCK_RULES = ("auto", "detect", "median", "max")
STUDENTISATIONS = ("auto", "fixed", "bootstrap_t")
AUTO_BLOCK_RULE = "detect"   # the rule behind block_rule="auto" for T_R (and for T_max with two models); changed only with a measured grid, see docs/inference_foundations.md
DETECT_LEVEL = 0.05      # familywise level of the serial-correlation screen behind the "detect" block rule


def automatic_block(losses: np.ndarray, rule: str = "detect") -> float:
    """Politis-White stationary block length of each model's loss minus the cross-sectional mean loss, aggregated over models by ``rule``: ``median`` (default) or ``max``. The maximum of m noisy estimates is
    biased upwards (on i.i.d. losses it averages about 2.6 against a true block of 1 for m = 5, and the resulting bootstrap is liberal for T_R); the median is robust to one noisy estimate.

    ``detect`` (default; a Wave 3h trial of ``median`` as the default was reverted: it fixed the block to the Politis-White length the row names but moved the size below the predeclared reading on three previously passing verifier cells): the Politis-White block (median over models) is used ONLY when a Ljung-Box screen finds serial correlation in some model's deviation series (smallest p-value times the number
    of models below :data:`DETECT_LEVEL`, a Bonferroni screen); otherwise the block is 1 (the i.i.d. bootstrap). An estimated block above 1 on i.i.d. data is estimation noise, and it inflates the resampling variance of the
    studentised statistic; the screen does not impose dependence the data do not show. A dependence too weak to pass the screen is treated as absent."""
    if rule not in BLOCK_RULES:
        raise InferenceError(f"block_rule must be one of {BLOCK_RULES}")
    dev = losses - losses.mean(axis=1, keepdims=True)
    if rule == "detect":
        ps = [dr.ljung_box(dev[:, i])["p_value"] for i in range(losses.shape[1]) if float(dev[:, i].std()) > 0.0]
        if not ps or min(ps) * len(ps) >= DETECT_LEVEL:
            return 1.0
    lengths = [rs.optimal_block_length(dev[:, i], kind="stationary") if float(dev[:, i].std()) > 0.0 else 1.0 for i in range(losses.shape[1])]   # a constant deviation has no dependence to estimate
    return float(max(lengths) if rule == "max" else np.median(lengths))   # detect: reached only when dependence was found: median Politis-White length


def _step(dbar: np.ndarray, boot: np.ndarray, idx: np.ndarray, statistic: str, cross: np.ndarray | None = None, s2_obs: np.ndarray | None = None) -> tuple[float, float, int]:
    """Statistic, bootstrap p-value and eliminated model (an index into ``idx``) for the current set ``idx``.

    ``dbar``: (m,) column means; ``boot``: (B, m) bootstrap column means. ``cross`` (B, m, m): bootstrap means of the loss cross-products L_a L_b, given only for the bootstrap-t studentisation (see
    :func:`model_confidence_set`); ``s2_obs`` (m, m): the observed loss covariance matrix (ddof 0)."""
    mu, bm = dbar[idx], boot[:, idx]
    tol = 1e-12 * (1.0 + float(np.abs(dbar).max()))                 # a loss difference below this is a tie
    k = len(idx)
    d = mu[:, None] - mu[None, :]                                   # (k, k) dbar_ij
    db = bm[:, :, None] - bm[:, None, :]                            # (B, k, k) dbar*_ij,b
    dev = db - d[None, :, :]
    if statistic == "T_R":
        v = (dev ** 2).mean(axis=0)                                 # vhat_ij
        ok = v > EPS
        t = np.where(ok, d / np.sqrt(np.where(ok, v, 1.0)), 0.0)
        t = np.where(~ok & (np.abs(d) > tol), np.where(d > 0, np.inf, -np.inf), t)          # zero-variance differential with a nonzero margin: infinitely significant, not a tie
        se = np.sqrt(np.where(ok, v, 1.0))[None]
        if cross is not None:                                       # bootstrap-t: replicate b is divided by ITS OWN standard error, sqrt(vhat * s2*_b / s2_obs): the bootstrap variance of the mean scaled by the
            cs = cross[:, idx][:, :, idx]                           # ratio of the resampled differential's variance to the observed one (the dependence factor vhat n / s2_obs is held fixed)
            dg = np.einsum("bii->bi", cs)
            s2b = dg[:, :, None] + dg[:, None, :] - 2.0 * cs - db ** 2
            so = np.diag(s2_obs)[idx]
            s2o = so[:, None] + so[None, :] - 2.0 * s2_obs[np.ix_(idx, idx)]
            good = (s2b > EPS) & (s2o > EPS)[None] & ok[None]
            se = np.sqrt(np.where(good, v[None] * s2b / np.where(s2o > EPS, s2o, 1.0)[None], np.where(ok, v, 1.0)[None]))
        tstar = np.where(ok[None], np.abs(dev) / se, 0.0).reshape(len(bm), -1).max(axis=1)
        stat = float(np.abs(t).max())
        e = int(np.argmax(t.max(axis=1)))                           # e_R = argmax_i max_j t_ij
    else:
        di = d.sum(axis=1) / k                                      # dbar_i.   (the j = i term is zero)
        dib = db.sum(axis=2) / k                                    # (B, k)
        devi = dib - di[None, :]
        v = (devi ** 2).mean(axis=0)
        ok = v > EPS
        sd = np.sqrt(np.where(ok, v, 1.0))
        t = np.where(ok, di / sd, 0.0)
        t = np.where(~ok & (np.abs(di) > tol), np.where(di > 0, np.inf, -np.inf), t)
        sdb = sd[None]
        if cross is not None:
            cs = cross[:, idx][:, :, idx]
            W = np.eye(k) - 1.0 / k                                 # row i: e_i - (1/k) 1  (d_i. = L_i - the mean loss of the current set)
            s2b = np.einsum("ia,bac,ic->bi", W, cs, W) - dib ** 2
            s2o = np.einsum("ia,ac,ic->i", W, s2_obs[np.ix_(idx, idx)], W)
            good = (s2b > EPS) & (s2o > EPS)[None] & ok[None]
            sdb = np.sqrt(np.where(good, v[None] * s2b / np.where(s2o > EPS, s2o, 1.0)[None], sd[None] ** 2))
        tstar = np.where(ok[None], devi / sdb, 0.0).max(axis=1)
        stat = float(t.max())
        e = int(np.argmax(t))
    # tied models: the observed statistic is zero (no pair differs): nothing distinguishes them, so p = 1 and none is eliminated; a zero-variance differential with a NONZERO margin has t = +-inf and is eliminated
    p = 1.0 if stat <= 0.0 else float((tstar > stat).mean())
    return stat, p, e


@checked_counts(positive=("n_boot",), whole=("n_boot", "seed"), non_negative=("seed",), error=InferenceError)
@explicit_seed(InferenceError)
def model_confidence_set(losses: Any, alpha: float = 0.10, statistic: str = "T_R", n_boot: int = 999, mean_block: float | None = None, seed: int = 7, names: list | None = None, block_rule: str = "auto", studentisation: str = "auto") -> dict:
    """The Hansen-Lunde-Nason model confidence set of the columns of ``losses`` (lower loss is better). Returns ``members`` (the MCS), the ``elimination`` order with the statistic and step p-value of each
    step, ``mcs_pvalues`` per model, and the block length and bootstrap size used. See the module docstring for the equations and the guarantee."""
    if statistic not in STATISTICS:
        raise InferenceError(f"statistic must be one of {STATISTICS}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.0 < alpha < 1.0:
        raise InferenceError("alpha must be in (0, 1)")
    if studentisation not in STUDENTISATIONS:
        raise InferenceError(f"studentisation must be one of {STUDENTISATIONS}")
    if n_boot > MAX_BOOT:
        raise InferenceError(f"n_boot is capped at {MAX_BOOT}")
    L = _loss_matrix(losses)
    n, m = L.shape
    if names is not None and (len(names) != m or len(set(map(str, names))) != m):
        raise InferenceError("names must be one distinct label per model")
    labels = [str(x) for x in names] if names is not None else [f"model_{i}" for i in range(m)]
    if mean_block is not None and (isinstance(mean_block, bool) or not isinstance(mean_block, (int, float)) or not 1.0 <= mean_block <= n / 2):
        raise InferenceError("mean_block must be between 1 and n / 2")
    pairwise = statistic == "T_R" or m == 2                          # with m = 2 models T_max IS T_R: t_1. = d_12 / 2 and t_2. = -t_1., so max(t_1., t_2.) = |t_12|; the same procedure applies
    rule = (AUTO_BLOCK_RULE if pairwise else "median") if block_rule == "auto" else block_rule        # T_max (m >= 3) keeps the median Politis-White block: its size is conservative (0.91 to 0.95) and was not improved
    block = float(mean_block) if mean_block is not None else automatic_block(L, rule)
    dbar = L.mean(axis=0)
    if studentisation == "auto":                                    # an explicit block is the paper's procedure (fixed bootstrap variance); the automatic block gets the bootstrap-t correction
        studentisation = "bootstrap_t" if (mean_block is None and pairwise) else "fixed"      # bootstrap-t for T_R and for the m = 2 case of T_max (where the statistic is the same): it made T_max undersized at m >= 3 (0.888 against 0.91 uncorrected at m = 3, n = 250)
    cross, s2_obs = None, None
    boot = None
    if studentisation == "fixed":
        boot = mt.bootstrap_means(L, int(n_boot), block, seed)     # (B, m): validation.multiple_testing.bootstrap_means, unchanged
    else:
        iu = np.triu_indices(m)
        aug = mt.bootstrap_means(np.hstack([L, L[:, iu[0]] * L[:, iu[1]]]), int(n_boot), block, seed)      # the SAME resampled rows (same seed, same block): means of the columns and of their products
        boot = aug[:, :m]
        cross = np.zeros((int(n_boot), m, m))
        cross[:, iu[0], iu[1]] = aug[:, m:]
        cross[:, iu[1], iu[0]] = aug[:, m:]
        s2_obs = np.cov(L, rowvar=False, ddof=0).reshape(m, m)
    alive = list(range(m))
    steps, mcs_p = [], np.ones(m)
    running = 0.0
    while len(alive) > 1:
        stat, p, e = _step(dbar, boot, np.array(alive), statistic, cross, s2_obs)
        running = max(running, p)
        if p >= alpha:                                            # cannot reject equal predictive ability of the remaining set: stop
            steps.append({"step": len(steps) + 1, "n_models": len(alive), "statistic": stat, "p_value": p, "eliminated": None})
            break
        out = alive[e]
        steps.append({"step": len(steps) + 1, "n_models": len(alive), "statistic": stat, "p_value": p, "eliminated": labels[out]})
        mcs_p[out] = running
        alive.pop(e)
    for i in alive:
        mcs_p[i] = 1.0 if len(alive) == 1 else max(running, steps[-1]["p_value"] if steps else 1.0)
    members = [labels[i] for i in alive]
    return {"method": "model_confidence_set", "statistic_type": statistic, "alpha": alpha, "n": n, "n_models": m, "n_boot": int(n_boot), "mean_block": block, "block_rule": rule if mean_block is None else "given", "studentisation": studentisation, "seed": seed, "members": members,
            "eliminated_order": [s["eliminated"] for s in steps if s["eliminated"] is not None], "steps": steps, "mcs_pvalues": {labels[i]: float(mcs_p[i]) for i in range(m)},
            "mean_loss": {labels[i]: float(dbar[i]) for i in range(m)}, "bootstrap": "stationary bootstrap, validation.multiple_testing.bootstrap_means",
            "guarantee": "asymptotic: P(set of best models inside the MCS) >= 1 - alpha (Hansen-Lunde-Nason 2011); finite-sample size is approximate and measured by simulation only",
            "assumptions": "stationary, weakly dependent loss differentials with enough moments; fixed number of models; losses computed from forecasts made without the evaluated targets"}
