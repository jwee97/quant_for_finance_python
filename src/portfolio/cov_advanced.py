"""Advanced covariance estimation (MASTER_SPEC section 8): spectral cleaning, factor/POET, robust and sparse estimators, Bayesian posterior, regime mixtures.

Everything here works on a **T x N array of returns** (rows = dates, oldest first) and returns a **per-period** covariance (no annualisation). Every estimator is a pure function of the rows it is given: the caller
decides the window, so a forecast at date ``t`` that is given ``X[:t+1]`` cannot depend on anything later (tests rewrite the future to prove it). The existing estimators
(``portfolio/covariance.py``, ``riskengine/covariance.py``, ``portfolio/dynamic_covariance.py``) are reused, not duplicated: the registry at the bottom wraps them next to the new ones.

What is implemented, and what each piece rests on (references are listed with their verification status in ``RESEARCH_REGISTRY.md``, rows RC1 onward):

=====================================  ==================================================================================================================================
``linear_shrinkage_reference``         Ledoit and Wolf (2004a, b): independent loop-free-of-the-existing-code transcription of the identity, diagonal and constant-correlation targets
``analytical_nonlinear_shrinkage``     Ledoit and Wolf (2020, Annals of Statistics 48(5)): kernel-estimated sample spectral density and its Hilbert transform, equations (4.3)-(4.8) of the paper
``rie_cleaning``                       Bun, Bouchaud and Potters (2017, Physics Reports 666): rotationally invariant estimator from the Stieltjes transform of the empirical spectrum
``rmt_clip_covariance``                Marchenko and Pastur (1967): eigenvalues below the upper edge ``sigma2 (1 + sqrt(q))^2`` are replaced by their mean; ``q = N / T`` may exceed one
``regularised_eigenvector_covariance`` bootstrap-consensus or soft-thresholded signal subspace + a flat noise floor (the construction is this module's; disclosed in the docstring)
``eigenvector_overlap`` ...            squared-overlap matrices between sample / population / rolling-window / out-of-sample eigenvectors
``poet_covariance``                    Fan, Liao and Mincheva (2013, JRSS B 75(4)): principal orthogonal complement thresholding with entry-adaptive soft / hard thresholds
``factor_informed_covariance``         observed or principal-component factors: ``B Sigma_f B' + D``;  ``dynamic_factor_covariance`` re-estimates the factors on a rolling window
``tyler_scatter``                      Tyler (1987, Annals of Statistics 15(1)): the distribution-free fixed point, trace-normalised; ``huber_covariance`` (Maronna 1976), ``student_t_covariance``
                                       (Lange, Little and Taylor 1989), ``mcd_covariance`` (scikit-learn's FastMCD, Rousseeuw and Van Driessen 1999)
``glasso_stability_selection``         Meinshausen and Buhlmann (2010) subsampling around the existing graphical lasso; a constrained Gaussian MLE on the stable edges
``bayesian_covariance``                normal-inverse-Wishart posterior (conjugate), posterior mean and draws
``regime_mixture_covariance``          mixture of regime covariances weighted by (caller-supplied, filtered) regime probabilities; arithmetic, log-Euclidean or affine-invariant
=====================================  ==================================================================================================================================

**Approximations and honesty clauses** (each repeated where it applies):

* The nonlinear-shrinkage formulas for ``p <= n`` are the paper's. The ``p > n`` (singular) branch follows the authors' reference code as remembered; the appendix that derives it was not available to this
  work, so the branch is marked ``verified=False`` in the returned ``info`` and is tested only by its limits (identity population) and by invariants (positive definiteness).
* The RIE formula is implemented from the review's expression ``xi_i = lambda_i / |1 - q + q z_i g(z_i)|^2``, ``z_i = lambda_i - i / sqrt(N)``; it is checked against the kernel estimator and against the oracle, not against the review's figures.
* ``regularised_eigenvector_covariance`` is a construction of this module (not a published estimator): a documented, PSD-by-construction compromise between a signal subspace that is stabilised and a noise floor.
* A Marchenko-Pastur noise variance ``sigma2`` is fitted by the trace rule (noise eigenvalues average ``sigma2``), not by a density fit.
* Nothing here is evidence that an estimator is better on markets: that needs the out-of-sample comparison with intervals in ``cov_compare.py``.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts, MAX_COUNT, MAX_REPLICATIONS

from dataclasses import dataclass, field

import numpy as np
from scipy import stats as sps
from scipy.special import gammaln

SQRT5 = float(np.sqrt(5.0))


# ======================================================================================================================================================
# helpers
# ======================================================================================================================================================
def _as_array(x, min_rows: int = 3) -> np.ndarray:
    a = np.asarray(getattr(x, "to_numpy", lambda: x)(), dtype=float)
    if a.ndim != 2:
        raise ValueError("returns must be a two-dimensional array (rows = dates, columns = assets)")
    if a.shape[0] < min_rows or a.shape[1] < 1:
        raise ValueError(f"need at least {min_rows} rows and 1 column, got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("returns contain NaN or infinity; remove or fill them before estimating (the estimators do not choose how to treat a gap)")
    return a


def sample_covariance_array(x, ddof: int = 1) -> np.ndarray:
    a = _as_array(x)
    c = a - a.mean(axis=0)
    return c.T @ c / (len(a) - ddof)


def _sym(m: np.ndarray) -> np.ndarray:
    return (m + m.T) / 2.0


def _corr_from_cov(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sd = np.sqrt(np.clip(np.diag(c), 0.0, None))
    safe = np.where(sd > 0, sd, 1.0)
    corr = c / np.outer(safe, safe)
    corr[sd == 0, :] = 0.0
    corr[:, sd == 0] = 0.0
    np.fill_diagonal(corr, np.where(sd > 0, 1.0, 0.0))
    return corr, sd


def _from_spectrum(vectors: np.ndarray, values: np.ndarray) -> np.ndarray:
    return _sym((vectors * values) @ vectors.T)


def mp_edges(q: float, sigma2: float = 1.0) -> tuple[float, float]:
    """Marchenko-Pastur support edges ``sigma2 (1 -+ sqrt(q))^2`` of the sample covariance of ``N`` pure-noise variables of variance ``sigma2`` from ``T`` observations, ``q = N / T``.

    For ``q > 1`` the law also has an atom of mass ``1 - 1/q`` at zero; the interval returned is that of the continuous part.
    """
    if q <= 0 or sigma2 <= 0:
        raise ValueError("q and sigma2 must be positive")
    r = np.sqrt(q)
    return float(sigma2 * (1.0 - r) ** 2), float(sigma2 * (1.0 + r) ** 2)


def mp_density(x, q: float, sigma2: float = 1.0) -> np.ndarray:
    """Density of the continuous part of the Marchenko-Pastur law: ``sqrt((l+ - x)(x - l-)) / (2 pi sigma2 q x)`` on ``[l-, l+]`` (zero elsewhere)."""
    x = np.asarray(x, dtype=float)
    lo, hi = mp_edges(q, sigma2)
    out = np.zeros_like(x)
    ok = (x > lo) & (x < hi)
    out[ok] = np.sqrt((hi - x[ok]) * (x[ok] - lo)) / (2.0 * np.pi * sigma2 * q * x[ok])
    return out


# ======================================================================================================================================================
# validation and repair: reported, never silent
# ======================================================================================================================================================
@dataclass
class MatrixCheck:
    symmetric_error: float
    min_eigenvalue_raw: float
    max_eigenvalue: float
    condition_raw: float
    psd: bool
    repaired: bool
    repair_relative_change: float
    min_eigenvalue: float
    condition: float
    finite: bool = True
    notes: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in self.__dict__.items()}


def check_and_repair(cov: np.ndarray, min_eigenvalue: float = 1e-10, relative: bool = True) -> tuple[np.ndarray, MatrixCheck]:
    """Symmetry, positive semi-definiteness and conditioning of an estimate; a matrix whose smallest eigenvalue is below ``min_eigenvalue`` (times its mean eigenvalue when ``relative``) is repaired by the platform's
    documented repair (clip the spectrum, restore the diagonal: ``portfolio.covariance.nearest_positive_definite``). The check reports whether a repair happened and how large it was: it is never silent."""
    from .covariance import nearest_positive_definite
    import pandas as pd

    c = np.asarray(cov, dtype=float)
    if not np.all(np.isfinite(c)):
        raise ValueError("the estimate contains NaN or infinity")
    sym_err = float(np.abs(c - c.T).max()) if c.size else 0.0
    s = _sym(c)
    w = np.linalg.eigvalsh(s)
    floor = min_eigenvalue * (float(np.mean(w)) if relative and np.mean(w) > 0 else 1.0)
    cond_raw = float(w.max() / w.min()) if w.min() > 0 else float("inf")
    repaired = bool(w.min() <= floor)
    if repaired:
        fixed = nearest_positive_definite(pd.DataFrame(s), floor).to_numpy()
        change = float(np.linalg.norm(fixed - s) / max(np.linalg.norm(s), 1e-300))
        w2 = np.linalg.eigvalsh(fixed)
    else:
        fixed, change, w2 = s, 0.0, w
    notes = []
    if repaired:
        notes.append(f"smallest eigenvalue {w.min():.3e} was at or below the floor {floor:.3e}; the spectrum was clipped and the diagonal restored (relative change {change:.3e})")
    return fixed, MatrixCheck(sym_err, float(w.min()), float(w.max()), cond_raw, bool(w.min() >= -1e-12 * max(abs(w.max()), 1e-300)), repaired, change,
                              float(w2.min()), float(w2.max() / w2.min()) if w2.min() > 0 else float("inf"), True, notes)


@dataclass
class Estimate:
    """A covariance estimate with what produced it. ``cov`` is per period and symmetric; ``info`` carries the estimator's own diagnostics (intensities, eigenvalues before / after, iterations, flags)."""

    method: str
    cov: np.ndarray
    info: dict = field(default_factory=dict)


# ======================================================================================================================================================
# 1. linear shrinkage: independent reference implementation of Ledoit and Wolf (2004)
# ======================================================================================================================================================
def linear_shrinkage_reference(x, target: str = "identity") -> dict:
    """Ledoit-Wolf linear shrinkage written out from the papers, as an *independent check* of ``portfolio.covariance.ledoit_wolf_shrinkage`` (it shares no code with it).

    ``identity`` (Ledoit and Wolf 2004a, JMVA 88(2)): ``Sigma* = (b2/d2) m I + (a2/d2) S`` with ``m = tr(S)/p``, ``d2 = ||S - m I||^2 / p``, ``b2bar = (1/T^2) sum_t ||x_t x_t' - S||^2 / p``, ``b2 = min(b2bar, d2)``, ``a2 = d2 - b2``
    (``||.||`` is the Frobenius norm scaled by ``1/p``; ``S`` has the divisor ``T``; the data are centred).

    ``diagonal`` and ``constant_correlation`` (Ledoit and Wolf 2004b, J. Portfolio Management 30(4)): intensity ``delta = max(0, min(kappa / T, 1))``, ``kappa = (pi - rho) / gamma``, with ``pi`` the sum of the asymptotic variances
    of the entries of ``S``, ``gamma = ||F - S||^2`` and ``rho`` the sum of the asymptotic covariances of the entries of the target and of ``S`` (zero off the diagonal for the diagonal target; the paper's two-term expression
    for the constant-correlation target). ``S`` has the divisor ``T``; the returned matrix is on the divisor ``T - 1`` (the platform's convention), the intensity is the same ratio.

    Returns ``covariance`` (divisor ``T - 1``), ``intensity``, ``target`` matrix and the pieces ``pi, rho, gamma``.
    """
    a = _as_array(x, 5)
    t, p = a.shape
    y = a - a.mean(axis=0)
    s = y.T @ y / t
    if target == "identity":
        m = np.trace(s) / p
        d2 = np.sum((s - m * np.eye(p)) ** 2) / p
        b2bar = 0.0
        for row in y:
            b2bar += np.sum((np.outer(row, row) - s) ** 2) / p
        b2bar /= t ** 2
        b2 = min(b2bar, d2)
        delta = b2 / d2 if d2 > 0 else 1.0
        f = m * np.eye(p)
        return {"covariance": (delta * f + (1.0 - delta) * s) * t / (t - 1.0), "intensity": float(delta), "target": f * t / (t - 1.0), "pi": float(b2bar * p), "rho": float(b2 * p), "gamma": float(d2 * p)}
    if target not in ("diagonal", "constant_correlation"):
        raise ValueError("target must be identity, diagonal or constant_correlation")
    pi_mat = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            pi_mat[i, j] = np.mean((y[:, i] * y[:, j] - s[i, j]) ** 2)
    pi = float(pi_mat.sum())
    if target == "diagonal":
        f = np.diag(np.diag(s))
        rho = float(np.trace(pi_mat))
    else:
        sd = np.sqrt(np.diag(s))
        rbar = (((s / np.outer(sd, sd)).sum() - p) / (p * (p - 1))) if p > 1 else 0.0
        f = rbar * np.outer(sd, sd)
        np.fill_diagonal(f, np.diag(s))
        rho_off = 0.0
        for i in range(p):
            for j in range(p):
                if i == j:
                    continue
                th_ii_ij = np.mean((y[:, i] ** 2 - s[i, i]) * (y[:, i] * y[:, j] - s[i, j]))
                th_jj_ij = np.mean((y[:, j] ** 2 - s[j, j]) * (y[:, i] * y[:, j] - s[i, j]))
                rho_off += rbar / 2.0 * (np.sqrt(s[j, j] / s[i, i]) * th_ii_ij + np.sqrt(s[i, i] / s[j, j]) * th_jj_ij)
        rho = float(np.trace(pi_mat) + rho_off)
    gamma = float(np.sum((f - s) ** 2))
    delta = 1.0 if gamma <= 1e-300 else float(np.clip((pi - rho) / gamma / t, 0.0, 1.0))
    return {"covariance": (delta * f + (1.0 - delta) * s) * t / (t - 1.0), "intensity": float(delta), "target": f * t / (t - 1.0), "pi": pi, "rho": rho, "gamma": gamma}


# ======================================================================================================================================================
# 2. nonlinear shrinkage
# ======================================================================================================================================================
def epanechnikov_hilbert(x) -> np.ndarray:
    """Hilbert transform of the Epanechnikov kernel ``(3 / (4 sqrt5)) (1 - x^2/5)_+`` (Ledoit and Wolf 2020, Proposition 4.1): ``-3x/(10 pi) + (3 / (4 sqrt5 pi)) (1 - x^2/5) log|(sqrt5 - x)/(sqrt5 + x)|``,
    and ``-3x/(10 pi)`` at ``|x| = sqrt5``."""
    x = np.asarray(x, dtype=float)
    out = -3.0 * x / (10.0 * np.pi)
    edge = np.isclose(np.abs(x), SQRT5, rtol=0, atol=1e-12)
    safe = np.where(edge, 0.0, x)
    term = (3.0 / (4.0 * SQRT5 * np.pi)) * (1.0 - safe ** 2 / 5.0) * np.log(np.abs((SQRT5 - safe) / (SQRT5 + safe)))
    return out + np.where(edge, 0.0, term)


def epanechnikov_density(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return (3.0 / (4.0 * SQRT5)) * np.maximum(1.0 - x ** 2 / 5.0, 0.0)


def analytical_nonlinear_shrinkage(x, demean: bool = True, bandwidth_exponent: float = 1.0 / 3.0, normalise_trace: bool = False) -> Estimate:
    """The analytical nonlinear shrinkage estimator of Ledoit and Wolf (2020), Annals of Statistics 48(5):3043-3065, section 4.7.

    With sample eigenvalues ``lambda_i`` (eigenvectors ``u_i``), ``c = p / n`` (``n = T - 1`` when the data are demeaned, as the paper prescribes), the locally adaptive bandwidth ``h_j = lambda_j n^(-1/3)`` and the
    Epanechnikov kernel, the sample spectral density ``f(lambda_i) = (1/p) sum_j (3 / (4 sqrt5 h_j)) (1 - ((lambda_i - lambda_j)/h_j)^2 / 5)_+`` and its Hilbert transform ``Hf`` (``epanechnikov_hilbert``) give

        d_i = lambda_i / ( [pi c lambda_i f(lambda_i)]^2 + [1 - c - pi c lambda_i Hf(lambda_i)]^2 ),        Sigma_hat = sum_i d_i u_i u_i'.

    The estimator keeps the sample eigenvectors (rotation equivariance) and replaces each eigenvalue by a locally attracted value: it is the large-dimensional counterpart of the oracle ``u_i' Sigma u_i``.
    The paper advises against it for ``p < 12`` (the kernel support would reach negative eigenvalues); this function raises below that.

    ``p > n`` (singular sample covariance): the nonzero eigenvalues use the density of the ``n x n`` companion spectrum, the null space gets ``d0 = 1 / (pi (p - n)/n * Hf0)`` with ``Hf0`` the transform at zero, and
    ``d_i = lambda_i / (pi^2 lambda_i^2 (f^2 + Hf^2))`` for the rest (Appendix C of the working paper, eqs C.4, C.5, C.8). This branch was first written from memory of the authors' code; an independent verification
    recomputed it from Appendix C by direct quadrature and agreed to ``rtol = 1e-6`` (``tests/test_cov_adversarial.py::test_nonlinear_shrinkage_singular_branch_equals_appendix_C_evaluated_by_direct_quadrature``), so
    ``info['verified'] = True`` means *agrees with the paper's formulas*, not that published numbers were replicated. ``Hf0`` needs the kernel support to stay positive, ``sqrt5 h < 1`` with ``h = n^-bandwidth_exponent``
    (``n^-e < 1/sqrt5``, e.g. an exponent of at least 0.25 for n > 25): beyond that the principal value is used, ``info['verified']`` is False and ``bandwidth_beyond_paper_regime`` True, and a non-positive null-space
    eigenvalue raises ``ValueError`` (previously ``log`` of a non-positive number returned a silent NaN covariance).
    """
    a = _as_array(x, 5)
    t, p = a.shape
    if p < 12:
        raise ValueError("the analytical nonlinear shrinkage is a large-dimensional formula: use at least 12 assets (Ledoit and Wolf 2020, section 4.6)")
    if demean:
        a = a - a.mean(axis=0)
        n = t - 1
    else:
        n = t
    if n < 12:
        raise ValueError("too few observations for the kernel estimator (need n >= 12)")
    s = _sym(a.T @ a / n)
    lam, u = np.linalg.eigh(s)
    lam = np.clip(lam, 0.0, None)
    c = p / n
    k = min(p, n)
    lam_k = lam[p - k:]
    if np.any(lam_k <= 0):
        raise ValueError("a nonzero sample eigenvalue is not positive: the data are rank deficient beyond the sample size")
    h = n ** (-bandwidth_exponent)
    hj = h * lam_k[None, :]
    xx = (lam_k[:, None] - lam_k[None, :]) / hj
    f = np.mean(epanechnikov_density(xx) / hj, axis=1)
    hf = np.mean(epanechnikov_hilbert(xx) / hj, axis=1)
    verified = True
    beyond = False
    if p <= n:
        d = lam_k / ((np.pi * c * lam_k * f) ** 2 + (1.0 - c - np.pi * c * lam_k * hf) ** 2)
        d_all = d
    else:
        # Hilbert transform at 0 of the smoothed spectral density: every kernel is centred at lambda_j with half-width sqrt5 h lambda_j, so Hf(0) = H_Epa(-1/h) / h * mean(1/lambda_j) (Proposition 4.1 for the kernel).
        # For sqrt5 h < 1 the support stays on the positive axis (the paper's regime). For sqrt5 h >= 1 the pole 0 lies inside the support and the same expression is the principal value (the log of an absolute value),
        # which is finite but outside the regime the paper treats: it is used, flagged ``bandwidth_beyond_paper_regime`` / ``verified = False``, and refused when it gives a non-positive null-space eigenvalue.
        beyond = SQRT5 * h >= 1.0
        hf0 = float(epanechnikov_hilbert(np.array(-1.0 / h))) / h * np.mean(1.0 / lam_k)
        d0 = 1.0 / (np.pi * (p - n) / n * hf0) if hf0 != 0.0 else float("nan")
        if not np.isfinite(d0) or d0 <= 0.0:
            raise ValueError(f"the kernel bandwidth h = n^-{bandwidth_exponent:.3g} = {h:.3g} is too wide for p > n (the kernel reaches the origin; the null-space eigenvalue would be {d0:.3g}): use a bandwidth exponent of at least 0.25")
        d1 = lam_k / (np.pi ** 2 * lam_k ** 2 * (f ** 2 + hf ** 2))
        d_all = np.concatenate([np.full(p - n, d0), d1])
        verified = not beyond
    if normalise_trace:
        d_all = d_all * (lam.sum() / d_all.sum())
    cov = _from_spectrum(u, d_all)
    return Estimate("nonlinear_shrinkage", cov, {"sample_eigenvalues": lam, "shrunk_eigenvalues": d_all, "concentration": c, "bandwidth": h, "n_effective": n, "verified": verified,
                                                 "bandwidth_beyond_paper_regime": bool(beyond),
                                                 "reference": ("Ledoit and Wolf (2020) Annals of Statistics 48(5), eqs (4.3)-(4.8)" if p <= n else
                                                               ("Ledoit and Wolf (2020), working paper (econwp264) Appendix C, eqs (C.4), (C.5), (C.8); the branch is recomputed independently by direct quadrature in tests/test_cov_adversarial.py::"
                                                                "test_nonlinear_shrinkage_singular_branch_equals_appendix_C_evaluated_by_direct_quadrature (rtol 1e-6); not a replication of published numbers" if verified else
                                                                "singular branch with sqrt5 h >= 1: outside the regime the paper treats (principal value at the origin), not verified")),
                                                 "trace_ratio": float(d_all.sum() / max(lam.sum(), 1e-300))})


def oracle_nonlinear_shrinkage(sample_eigenvectors: np.ndarray, population_cov: np.ndarray) -> np.ndarray:
    """The finite-sample optimal (Frobenius) rotation-equivariant estimator ``sum_i (u_i' Sigma u_i) u_i u_i'`` of Ledoit and Wolf (2012, 2020 eq. 2.2): the benchmark that needs the population ``Sigma`` (simulations only)."""
    u = np.asarray(sample_eigenvectors, dtype=float)
    d = np.einsum("ji,jk,ki->i", u, np.asarray(population_cov, dtype=float), u)
    return _from_spectrum(u, d)


def rie_cleaning(x, eta: float | None = None, demean: bool = True) -> Estimate:
    """Rotationally invariant estimator of the correlation matrix (Bun, Bouchaud and Potters 2017) rescaled by the sample volatilities.

    On the sample correlation matrix ``E`` (eigenvalues ``lambda_i``, ``q = N / T``, ``q < 1``) each eigenvalue becomes ``xi_i = lambda_i / |1 - q + q z_i g(z_i)|^2`` with ``z_i = lambda_i - i eta``, ``eta = N^(-1/2)``
    and ``g(z) = (1/N) sum_j 1 / (z - lambda_j)`` the Stieltjes transform of the empirical spectrum at a small distance from the real axis; the cleaned matrix has its diagonal restored to one. It is the
    same oracle function that the kernel estimator targets, reached through the Stieltjes transform instead of the Hilbert transform. Needs ``T > N``.
    """
    a = _as_array(x, 5)
    t, n = a.shape
    if n < 5:
        raise ValueError("at least 5 assets")
    if t <= n + 1:
        raise ValueError("the rotationally invariant estimator as implemented needs more observations than assets (q < 1)")
    c = a - a.mean(axis=0) if demean else a
    cov = c.T @ c / (t - 1 if demean else t)
    corr, sd = _corr_from_cov(cov)
    lam, v = np.linalg.eigh(corr)
    lam = np.clip(lam, 1e-12, None)
    q = n / (t - 1 if demean else t)
    eta = n ** -0.5 if eta is None else float(eta)
    z = lam - 1j * eta
    g = np.mean(1.0 / (z[:, None] - lam[None, :]), axis=1)
    xi = lam / np.abs(1.0 - q + q * z * g) ** 2
    cleaned = _from_spectrum(v, xi)
    dd = np.sqrt(np.diag(cleaned))
    cleaned = cleaned / np.outer(dd, dd)
    out = cleaned * np.outer(sd, sd)
    return Estimate("rie", _sym(out), {"sample_eigenvalues": lam, "cleaned_eigenvalues": xi, "q": q, "eta": eta, "reference": "Bun, Bouchaud and Potters (2017) Physics Reports 666; formula implemented as recalled"})


# ======================================================================================================================================================
# 3. random matrix theory cleaning, eigenvectors
# ======================================================================================================================================================
@checked_counts(positive=('max_iter',), whole=('max_iter',))
def fit_noise_variance(eigenvalues: np.ndarray, q: float, max_iter: int = 100) -> tuple[float, int]:
    """Marchenko-Pastur noise variance by the trace rule: the ``N - k`` eigenvalues inside the bulk average ``sigma2``, and ``k`` is the number of eigenvalues above ``sigma2 (1 + sqrt q)^2``; iterate to a fixed point
    (``k`` can only fall as ``sigma2`` is re-estimated from a larger bulk, so it terminates). Returns ``(sigma2, k)``. Approximation: the eigenvalues of the bulk are not exactly MP once spikes are present."""
    lam = np.sort(np.asarray(eigenvalues, dtype=float))[::-1]
    n = len(lam)
    sigma2 = float(lam.mean())
    k = 0
    for _ in range(max_iter):
        edge = mp_edges(q, sigma2)[1]
        k_new = int(np.sum(lam > edge))
        k_new = min(k_new, n - 1)
        s_new = float(lam[k_new:].mean()) if k_new < n else sigma2
        if k_new == k and abs(s_new - sigma2) <= 1e-12 * max(sigma2, 1e-300):
            return s_new, k_new
        k, sigma2 = k_new, s_new
    return sigma2, k


@checked_counts(finite=('n_signal',))
def rmt_clip_covariance(x, on: str = "correlation", sigma2: float | None = None, n_signal: int | None = None) -> Estimate:
    """Eigenvalue cleaning by Marchenko-Pastur clipping. The eigenvalues of the sample correlation (or covariance) matrix at or below the upper bulk edge ``sigma2 (1 + sqrt q)^2``, ``q = N / T``, are
    replaced by their mean (so the trace is preserved and the result is positive definite whenever at least one eigenvalue is kept in the bulk); eigenvectors are untouched. ``q`` may exceed one (the zero
    eigenvalues are part of the bulk). ``sigma2`` is fitted by ``fit_noise_variance`` unless given; ``n_signal`` overrides the count. With ``on='correlation'`` the diagonal of the cleaned correlation is restored to
    one and the sample volatilities put back."""
    a = _as_array(x, 5)
    t, n = a.shape
    cov = sample_covariance_array(a)
    if on == "correlation":
        base, sd = _corr_from_cov(cov)
    elif on == "covariance":
        base, sd = cov, None
    else:
        raise ValueError("on must be correlation or covariance")
    lam, v = np.linalg.eigh(base)
    order = np.argsort(lam)[::-1]
    lam, v = lam[order], v[:, order]
    lam = np.clip(lam, 0.0, None)
    q = n / (t - 1)
    if sigma2 is None:
        s2, k = fit_noise_variance(lam, q)
    else:
        s2 = float(sigma2)
        k = int(np.sum(lam > mp_edges(q, s2)[1]))
    if n_signal is not None:
        k = int(n_signal)
    k = int(min(max(k, 0), n - 1))
    cleaned = lam.copy()
    cleaned[k:] = lam[k:].mean()
    out = _from_spectrum(v, cleaned)
    if on == "correlation":
        dd = np.sqrt(np.diag(out))
        out = out / np.outer(dd, dd)
        out = out * np.outer(sd, sd)
    edges = mp_edges(q, s2)
    return Estimate("rmt_clipping", _sym(out), {"sample_eigenvalues": lam, "cleaned_eigenvalues": cleaned, "n_signal": k, "sigma2": s2, "q": q, "mp_lower": edges[0], "mp_upper": edges[1],
                                                "noise_floor": float(lam[k:].mean()), "reference": "Marchenko and Pastur (1967); clipping as in Laloux et al. / Bun et al. (2017)"})


@checked_counts(non_negative=('n_boot',), positive=('block',), whole=('n_boot', 'block'))
@checked_counts(positive=('n_boot',), whole=('n_boot',), maximum={'n_boot': MAX_REPLICATIONS})
def bootstrap_signal_subspace(x, k: int, n_boot: int = 50, block: int | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Consensus ``k``-dimensional signal subspace: the leading ``k`` eigenvectors of the average projector ``P_bar = (1/B) sum_b V_b V_b'`` over block-bootstrap resamples (block length ``block``, default ``sqrt(T)``).
    Returns ``(W, stability)`` with ``W`` the ``N x k`` orthonormal basis and ``stability`` the corresponding eigenvalues of ``P_bar`` (1 = the direction is in every resample's top-k subspace)."""
    a = _as_array(x, 10)
    t, n = a.shape
    k = int(min(max(k, 1), n - 1))
    rng = np.random.default_rng(seed)
    block = int(block or max(2, round(np.sqrt(t))))
    pbar = np.zeros((n, n))
    nb = int(np.ceil(t / block))
    for _ in range(int(n_boot)):
        starts = rng.integers(0, t - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:t]
        s = sample_covariance_array(a[idx])
        w, v = np.linalg.eigh(s)
        vk = v[:, np.argsort(w)[::-1][:k]]
        pbar += vk @ vk.T
    pbar /= n_boot
    w, v = np.linalg.eigh(pbar)
    order = np.argsort(w)[::-1][:k]
    return v[:, order], np.clip(w[order], 0.0, 1.0)


def soft_threshold_eigenvectors(v: np.ndarray, tau: float) -> np.ndarray:
    """Soft-threshold the entries of each column of ``v`` at ``tau`` times the column's largest absolute entry, then re-orthonormalise (thin QR, signs aligned with the originals). ``tau = 0`` returns an orthonormalised copy."""
    v = np.asarray(v, dtype=float)
    m = np.max(np.abs(v), axis=0, keepdims=True)
    thr = float(tau) * m
    w = np.sign(v) * np.clip(np.abs(v) - thr, 0.0, None)
    w[:, np.linalg.norm(w, axis=0) == 0] = v[:, np.linalg.norm(w, axis=0) == 0]
    q, r = np.linalg.qr(w)
    sign = np.sign(np.einsum("ij,ij->j", q, v))
    sign[sign == 0] = 1.0
    return q * sign


@checked_counts(positive=('n_boot',), whole=('n_boot',), maximum={'n_boot': MAX_REPLICATIONS})
@checked_counts(finite=('n_signal',))
def regularised_eigenvector_covariance(x, n_signal: int | None = None, method: str = "bootstrap", tau: float = 0.1, n_boot: int = 50, seed: int = 0) -> Estimate:
    """Eigenvector regularisation: stabilise the signal subspace, keep a flat noise floor.

    ``Sigma_hat = W (W' S W) W' + s2 (I - W W')`` with ``W`` the ``N x k`` regularised signal basis and ``s2 = (tr S - tr(W' S W)) / (N - k)``, so the trace of ``S`` is preserved and the result is positive semi-definite
    by construction (``W'SW`` is PSD, ``s2 >= 0``). ``k`` defaults to the number of eigenvalues above the Marchenko-Pastur edge. ``method='bootstrap'`` takes ``W`` as the consensus subspace of ``n_boot`` block-bootstrap
    resamples (``bootstrap_signal_subspace``); ``'soft_threshold'`` soft-thresholds the sample eigenvectors (``tau``) and re-orthonormalises them; ``'none'`` uses the sample eigenvectors (then this is plain
    eigenvalue clipping with a full ``k x k`` block). **This construction is the module's own, not a published estimator**; what is checked is that it is PSD, trace-preserving and that regularising removes
    sampling noise from a known subspace (tests).
    """
    a = _as_array(x, 10)
    t, n = a.shape
    s = sample_covariance_array(a)
    lam, v = np.linalg.eigh(s)
    order = np.argsort(lam)[::-1]
    lam, v = lam[order], v[:, order]
    if n_signal is None:
        corr, _ = _corr_from_cov(s)
        _, k = fit_noise_variance(np.clip(np.linalg.eigvalsh(corr), 0, None), n / (t - 1))
        k = max(k, 1)
    else:
        k = int(n_signal)
    k = int(min(max(k, 1), n - 1))
    stability = None
    if method == "bootstrap":
        w, stability = bootstrap_signal_subspace(a, k, n_boot, seed=seed)
    elif method == "soft_threshold":
        w = soft_threshold_eigenvectors(v[:, :k], tau)
    elif method == "none":
        w = v[:, :k]
    else:
        raise ValueError("method must be bootstrap, soft_threshold or none")
    m = w.T @ s @ w
    s2 = float(max((np.trace(s) - np.trace(m)) / (n - k), 0.0))
    out = _sym(w @ m @ w.T + s2 * (np.eye(n) - w @ w.T))
    overlap = float(np.linalg.norm(v[:, :k].T @ w) ** 2 / k)
    return Estimate("eigenvector_regularised", out, {"n_signal": k, "method": method, "noise_floor": s2, "subspace_overlap_with_sample": overlap,
                                                     "stability": None if stability is None else stability, "trace_preserved": bool(abs(np.trace(out) - np.trace(s)) <= 1e-9 * np.trace(s))})


# ----- eigenvector overlap analysis ---------------------------------------------------------------------------------------------------------------
def eigenvector_overlap(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Squared overlap matrix ``O_ij = (v1_i . v2_j)^2`` between two sets of eigenvectors (columns). Rows and columns of a complete orthonormal pair sum to one."""
    return (np.asarray(v1, float).T @ np.asarray(v2, float)) ** 2


def sorted_eigh(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, v = np.linalg.eigh(_sym(np.asarray(m, float)))
    o = np.argsort(w)[::-1]
    return w[o], v[:, o]


def subspace_overlap(v1: np.ndarray, v2: np.ndarray, k: int) -> float:
    """``||V1_k' V2_k||_F^2 / k`` in ``[0, 1]``: the mean squared cosine of the principal angles between the two leading ``k``-dimensional subspaces."""
    return float(np.linalg.norm(np.asarray(v1)[:, :k].T @ np.asarray(v2)[:, :k]) ** 2 / k)


def spike_overlap_theory(ell: float, q: float) -> dict:
    """Large-dimensional limits for one spike ``ell`` (population eigenvalue; others 1) with ``q = N / T``: above the threshold ``1 + sqrt q`` the top sample eigenvalue tends to ``ell (1 + q/(ell - 1))`` and the squared
    overlap of its eigenvector with the spike direction to ``(1 - q/(ell - 1)^2) / (1 + q/(ell - 1))``; at or below the threshold the overlap is zero (Baik-Ben Arous-Peche 2005; Paul 2007; Benaych-Georges and
    Nadakuditi 2011: the formulas are standard, their statements were not re-read here; they are verified by simulation in the tests)."""
    if ell <= 1.0 + np.sqrt(q):
        return {"detectable": False, "eigenvalue": float((1.0 + np.sqrt(q)) ** 2), "overlap": 0.0}
    return {"detectable": True, "eigenvalue": float(ell * (1.0 + q / (ell - 1.0))), "overlap": float((1.0 - q / (ell - 1.0) ** 2) / (1.0 + q / (ell - 1.0)))}


def eigen_overlap_analysis(x_in, x_out=None, population_cov: np.ndarray | None = None, k: int = 5) -> dict:
    """Overlap analysis of the eigenvectors of a sample covariance:

    * against the **population** eigenvectors when ``population_cov`` is given (simulations): ``O = (U_sample' U_pop)^2`` and its diagonal;
    * against the **out-of-sample** matrix when ``x_out`` is given: the matrix of squared overlaps with the out-of-sample eigenvectors, and the *out-of-sample eigenvalue* ``xi_i = v_i' S_out v_i`` of every in-sample
      eigenvector ``v_i`` against its in-sample eigenvalue ``lambda_i`` (the gap is the overfitting of the sample spectrum; ``xi_i`` is what a cleaning estimator should predict);
    * the Frobenius distance of the overlap matrix from the identity (``0`` = identical eigenbases up to sign), and the subspace overlap of the leading ``k`` directions.
    """
    a = _as_array(x_in, 10)
    lam, v = sorted_eigh(sample_covariance_array(a))
    out: dict = {"n_in": int(a.shape[0]), "n_assets": int(a.shape[1]), "q": float(a.shape[1] / (a.shape[0] - 1)), "sample_eigenvalues": lam}
    k = int(min(k, a.shape[1]))
    if population_cov is not None:
        lp, vp = sorted_eigh(population_cov)
        o = eigenvector_overlap(v, vp)
        out["population"] = {"eigenvalues": lp, "overlap_diagonal": np.diag(o), "frobenius_from_identity": float(np.linalg.norm(o - np.eye(len(o)))), "subspace_overlap_top_k": subspace_overlap(v, vp, k), "k": k}
    if x_out is not None:
        b = _as_array(x_out, 10)
        if b.shape[1] != a.shape[1]:
            raise ValueError("in-sample and out-of-sample data need the same assets")
        s_out = sample_covariance_array(b)
        lo, vo = sorted_eigh(s_out)
        o = eigenvector_overlap(v, vo)
        xi = np.einsum("ji,jk,ki->i", v, s_out, v)
        out["out_of_sample"] = {"overlap_diagonal": np.diag(o), "frobenius_from_identity": float(np.linalg.norm(o - np.eye(len(o)))), "subspace_overlap_top_k": subspace_overlap(v, vo, k), "k": k,
                                "out_of_sample_eigenvalue": xi, "in_sample_over_out_of_sample": lam / np.where(xi > 0, xi, np.nan)}
    return out


@checked_counts(non_negative=('lag',), whole=('lag',))
def rolling_eigenvector_overlap(x, window: int, lag: int, k: int = 3, step: int = 21) -> dict:
    """Overlap between the leading eigenvectors of two windows of the same length separated by ``lag`` days (window ending at ``t`` vs window ending at ``t + lag``), at every ``step`` days. Reports the diagonal
    overlap of each of the first ``k`` eigenvectors and the subspace overlap: a time series of how stable the principal directions are. Each date uses data up to ``t + lag`` only (it is a diagnostic of stability,
    not a forecast; the later window ends at ``t + lag``)."""
    a = _as_array(x, window + lag + 1)
    t = len(a)
    dates, diag, sub = [], [], []
    for end in range(window, t - lag + 1, step):
        l1, v1 = sorted_eigh(sample_covariance_array(a[end - window:end]))
        l2, v2 = sorted_eigh(sample_covariance_array(a[end - window + lag:end + lag]))
        dates.append(end - 1)
        diag.append(np.diag(eigenvector_overlap(v1, v2))[:k])
        sub.append(subspace_overlap(v1, v2, k))
    return {"index": np.array(dates), "diagonal_overlap": np.array(diag), "subspace_overlap": np.array(sub), "window": int(window), "lag": int(lag), "k": int(k)}


# ======================================================================================================================================================
# 4. factor-informed covariance, POET, dynamic factors
# ======================================================================================================================================================
def bai_ng_number_of_factors(x, kmax: int = 10) -> dict:
    """Bai and Ng (2002, Econometrica 70(1)) criterion ``IC_p1(k) = ln V(k) + k (N + T)/(N T) ln(N T/(N + T))`` with ``V(k)`` the mean squared residual of the rank-``k`` principal-components fit of the demeaned data;
    returns the minimising ``k`` (0 allowed) and the criterion path. Valid for large ``N`` and ``T`` and approximate factor structure."""
    a = _as_array(x, 10)
    a = a - a.mean(axis=0)
    t, n = a.shape
    kmax = int(min(kmax, n - 1, t - 1))
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    total = float(np.sum(a ** 2))
    pen = (n + t) / (n * t) * np.log(n * t / (n + t))
    vals = []
    for k in range(kmax + 1):
        resid = total - float(np.sum(s[:k] ** 2))
        vals.append(np.log(max(resid, 1e-300) / (n * t)) + k * pen)
    return {"k": int(np.argmin(vals)), "criterion": np.array(vals), "kmax": kmax}


def _soft(z: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return np.sign(z) * np.clip(np.abs(z) - tau, 0.0, None)


def _poet_parts(a: np.ndarray, k: int, adaptive: bool):
    """Pieces of POET that do not depend on the threshold constant: the rank-``k`` part, the complement ``R``, the entry scales and ``omega_T``."""
    t, n = a.shape
    xc = a - a.mean(axis=0)
    s = xc.T @ xc / (t - 1)
    lam, v = np.linalg.eigh(s)
    order = np.argsort(lam)[::-1]
    lam, v = lam[order], v[:, order]
    low = (v[:, :k] * lam[:k]) @ v[:, :k].T if k else np.zeros((n, n))
    r = s - low
    u = xc - xc @ v[:, :k] @ v[:, :k].T if k else xc
    omega = 1.0 / np.sqrt(n) + np.sqrt(np.log(max(n, 2)) / t)
    if adaptive:
        theta = np.mean((np.einsum("ti,tj->tij", u, u) - r[None, :, :]) ** 2, axis=0)
        scale = np.sqrt(theta)
    else:
        scale = np.sqrt(np.outer(np.diag(r), np.diag(r)))
    return s, low, r, scale, omega


def _poet_build(low: np.ndarray, r: np.ndarray, scale: np.ndarray, omega: float, c: float, threshold: str) -> np.ndarray:
    n = len(r)
    tau = c * omega * scale
    if threshold == "soft":
        rt = _soft(r, tau)
    elif threshold == "hard":
        rt = np.where(np.abs(r) >= tau, r, 0.0)
    else:
        raise ValueError("threshold must be soft or hard")
    off = ~np.eye(n, dtype=bool)
    return _sym(low + np.where(off, rt, np.diag(np.diag(r))))


@checked_counts(finite=('n_factors',))
def poet_covariance(x, n_factors: int | None = None, kmax: int = 10, threshold: str = "soft", c: float | str = "cv", adaptive: bool = True, c_max: float = 5.0,
                    min_eigenvalue_ratio: float = 1e-4, cv_repeats: int = 6, seed: int = 0) -> Estimate:
    """POET: Principal Orthogonal complEment Thresholding (Fan, Liao and Mincheva 2013, JRSS B 75(4):603-680).

    ``S`` (divisor ``T - 1``) is split as ``S = sum_{j<=K} lambda_j xi_j xi_j' + R``; the off-diagonal entries of the complement ``R`` are thresholded and the diagonal kept: ``Sigma_hat = Sigma_K + R^T``.
    Entry-adaptive threshold ``tau_ij = C omega_T sqrt(theta_ij)`` with ``omega_T = 1/sqrt(N) + sqrt(log N / T)`` and ``theta_ij = (1/T) sum_t (u_it u_jt - r_ij)^2`` from the PCA residuals ``u`` (``adaptive=True``), or
    ``tau_ij = C omega_T sqrt(r_ii r_jj)`` otherwise; ``threshold`` is ``soft`` (``sign(r)(|r| - tau)_+``) or ``hard``. ``K`` is Bai-Ng's IC_p1 unless given.

    The constant ``C`` is a number, or chosen from the data: ``'cv'`` (default) minimises, over a grid of 21 values in ``[0, c_max]``, the mean over ``cv_repeats`` random half-splits of the Frobenius distance
    between the estimate from one half and the sample covariance of the other (the standard data-driven choice; this implementation is the module's own), and is never below the smallest ``C`` that makes the
    result positive definite (smallest eigenvalue at least ``min_eigenvalue_ratio`` times the mean eigenvalue); ``'min_pd'`` takes that smallest ``C`` alone (which is ``0``, the sample covariance, when ``T > N``). If no ``C`` on
    the grid is positive definite the largest is used and the caller's ``check_and_repair`` reports the repair.
    """
    a = _as_array(x, 10)
    t, n = a.shape
    k = bai_ng_number_of_factors(a, kmax)["k"] if n_factors is None else int(n_factors)
    k = int(min(max(k, 0), n - 1))
    s, low, r, scale, omega = _poet_parts(a, k, adaptive)
    grid = np.linspace(0.0, c_max, 21 if c == "cv" else 101)

    def pd_ok(cc: float) -> bool:
        w = np.linalg.eigvalsh(_poet_build(low, r, scale, omega, float(cc), threshold))
        return bool(w.min() >= min_eigenvalue_ratio * max(w.mean(), 1e-300))

    c_min = None
    for cc in np.linspace(0.0, c_max, 101):
        if pd_ok(cc):
            c_min = float(cc)
            break
    cv_curve = None
    if isinstance(c, str):
        if c == "min_pd":
            chosen = c_min if c_min is not None else float(c_max)
        elif c == "cv":
            rng = np.random.default_rng(seed)
            loss = np.zeros(len(grid))
            used = 0
            for _ in range(int(cv_repeats)):
                perm = rng.permutation(t)
                ia, ib = perm[: t // 2], perm[t // 2:]
                if len(ia) < n // 2 + 3 or len(ia) < 10:
                    continue
                _, lo_a, r_a, sc_a, om_a = _poet_parts(a[ia], min(k, len(ia) - 2), adaptive)
                sb = sample_covariance_array(a[ib])
                loss += np.array([np.sum((_poet_build(lo_a, r_a, sc_a, om_a, float(cc), threshold) - sb) ** 2) for cc in grid])
                used += 1
            if used:
                cv_curve = loss / used
                chosen = float(grid[int(np.argmin(cv_curve))])
            else:
                chosen = c_min if c_min is not None else float(c_max)
            chosen = max(chosen, c_min if c_min is not None else float(c_max))
        else:
            raise ValueError("c must be a number, 'cv' or 'min_pd'")
    else:
        chosen = float(c)
    cov = _poet_build(low, r, scale, omega, float(chosen), threshold)
    off = ~np.eye(n, dtype=bool)
    sparsity = float(np.mean(np.abs((cov - low)[off]) < 1e-14)) if n > 1 else 0.0
    return Estimate("poet", cov, {"n_factors": k, "C": float(chosen), "C_min_pd": c_min, "omega": float(omega), "threshold": threshold, "adaptive": bool(adaptive), "residual_sparsity": sparsity,
                                  "cv_grid": None if cv_curve is None else grid, "cv_loss": cv_curve,
                                  "reference": "Fan, Liao and Mincheva (2013) JRSS B 75(4); C by cross-validation (this module's implementation)"})


@checked_counts(finite=('n_factors',))
def factor_informed_covariance(x, factors: np.ndarray | str | None = None, n_factors: int | None = None, kmax: int = 10) -> Estimate:
    """``Sigma = B Sigma_f B' + D`` with the loadings ``B`` by OLS of each asset on the factors and ``D`` the diagonal of residual variances (so every asset's own variance is not reproduced exactly unless the fit is perfect:
    the residual variance is the sample variance of the OLS residual, and ``B Sigma_f B' + D`` equals the sample covariance of the fitted-plus-residual decomposition on the diagonal).

    ``factors``: a ``T x K`` array of observed factor returns (``Sigma_f`` = their sample covariance); ``'market'`` the equal-weight average of the assets (a single-index model; Sharpe 1963); ``None`` / ``'pca'`` principal-
    component factors with ``K`` from Bai-Ng IC_p1 (``n_factors`` overrides). The result is positive definite when ``D > 0``.
    """
    a = _as_array(x, 10)
    t, n = a.shape
    ac = a - a.mean(axis=0)
    name = "observed"
    if factors is None or (isinstance(factors, str) and factors == "pca"):
        k = bai_ng_number_of_factors(a, kmax)["k"] if n_factors is None else int(n_factors)
        k = int(min(max(k, 1), n - 1))
        u, sv, _ = np.linalg.svd(ac, full_matrices=False)
        f = u[:, :k] * sv[:k]
        name = "pca"
    elif isinstance(factors, str) and factors == "market":
        f = ac.mean(axis=1, keepdims=True)
        name = "market"
    else:
        f = np.asarray(factors, dtype=float)
        if f.ndim == 1:
            f = f[:, None]
        if f.shape[0] != t or not np.all(np.isfinite(f)):
            raise ValueError("factors must be a finite T x K array with the same rows as the returns")
        f = f - f.mean(axis=0)
    k = f.shape[1]
    coef, *_ = np.linalg.lstsq(f, ac, rcond=None)                     # K x N
    resid = ac - f @ coef
    d = np.var(resid, axis=0, ddof=min(k + 1, t - 1)) if t > k + 1 else np.var(resid, axis=0)
    sf = np.atleast_2d(np.cov(f, rowvar=False, ddof=1))
    cov = _sym(coef.T @ sf @ coef + np.diag(d))
    ss = float(np.sum(ac ** 2) - np.sum(resid ** 2)) / float(np.sum(ac ** 2))
    return Estimate("factor", cov, {"factors": name, "n_factors": int(k), "explained_variance_share": ss})


@checked_counts(non_negative=('window',), whole=('window',))
@checked_counts(finite=('n_factors',))
def dynamic_factor_covariance(x, n_factors: int | None = None, window: int = 252, halflife: float = 60.0, kmax: int = 10) -> Estimate:
    """Dynamic (rolling) factor covariance as of the last row of ``x``: principal-component loadings from the last ``window`` rows; the factor covariance and the residual variances are exponentially weighted
    (``halflife`` days) over the same window, so that they move faster than the loadings. ``Sigma_t = B Sigma_f,t B' + D_t`` with ``Sigma_f,t = sum_s w_s f_s f_s'`` for the factor returns ``f_s = B' x_s`` and ``D_t`` the
    EWMA of the squared residuals (diagonal). Uses only the rows given, so a forecast at ``t`` is a function of rows ``<= t``. ``K`` is Bai-Ng's on the window unless given."""
    a = _as_array(x, 30)
    a = a[-int(window):]
    t, n = a.shape
    mu = a.mean(axis=0)
    ac = a - mu
    k = bai_ng_number_of_factors(a, kmax)["k"] if n_factors is None else int(n_factors)
    k = int(min(max(k, 1), n - 1))
    _, _, vt = np.linalg.svd(ac, full_matrices=False)
    b = vt[:k].T                                                        # N x K orthonormal loadings
    f = ac @ b
    resid = ac - f @ b.T
    w = 0.5 ** (np.arange(t)[::-1] / float(halflife))
    w = w / w.sum()
    fm = np.average(f, axis=0, weights=w)
    fc = f - fm
    sf = np.einsum("t,ti,tj->ij", w, fc, fc) / (1.0 - np.sum(w ** 2))
    d = np.einsum("t,ti->i", w, resid ** 2) / (1.0 - np.sum(w ** 2))
    cov = _sym(b @ sf @ b.T + np.diag(np.maximum(d, 1e-12 * max(d.max(), 1e-300))))
    return Estimate("dynamic_factor", cov, {"n_factors": k, "window": int(t), "halflife": float(halflife), "factor_variances": np.diag(sf)})


# ======================================================================================================================================================
# 6. heavy-tailed and robust scatter
# ======================================================================================================================================================
@checked_counts(positive=('max_iter',), whole=('max_iter',))
def tyler_scatter(x, center: str = "median", tol: float = 1e-10, max_iter: int = 500, scale: str = "trace") -> Estimate:
    """Tyler's M-estimator of scatter (Tyler 1987, Annals of Statistics 15(1):234-251): the fixed point of ``V = (N/T) sum_t z_t z_t' / (z_t' V^-1 z_t)`` with ``z_t = x_t - center``, normalised to ``tr V = N``.

    It is distribution-free over the elliptical class (its asymptotic law does not depend on the radial distribution) and identifies **shape only**: the scale is not identified, so ``scale`` fixes one for the returned
    covariance: ``'trace'`` makes ``tr(Sigma) = tr(S)`` (the sample variance total; sensitive to outliers), ``'median'`` makes the median squared Mahalanobis distance equal that of a Gaussian (a robust, Gaussian-consistent
    scale; under Student-t(nu) it understates the covariance by (nu - 2)/nu). Portfolio weights that depend only on shape (GMV) do not care. ``center``: ``'median'`` (coordinatewise), ``'mean'`` or ``'zero'`` (the data are
    taken as already centred). Existence needs ``T > N`` in general position; the iteration is the paper's constructive algorithm and is reported with its iteration count and convergence flag.
    """
    a = _as_array(x, 5)
    t, n = a.shape
    if t <= n:
        raise ValueError("Tyler's M-estimator needs more observations than assets")
    mu = {"median": np.median(a, axis=0), "mean": a.mean(axis=0), "zero": np.zeros(n)}.get(center)
    if mu is None:
        raise ValueError("center must be median, mean or zero")
    z = a - mu
    keep = np.linalg.norm(z, axis=1) > 0
    z = z[keep]
    m = len(z)
    v = np.eye(n)
    converged = False
    it = 0
    for it in range(1, int(max_iter) + 1):
        d = np.einsum("ti,ij,tj->t", z, np.linalg.inv(v), z)
        vn = (n / m) * (z / d[:, None]).T @ z
        vn = _sym(vn)
        vn *= n / np.trace(vn)
        err = np.linalg.norm(vn - v) / np.linalg.norm(vn)
        v = vn
        if err < tol:
            converged = True
            break
    d = np.einsum("ti,ij,tj->t", z, np.linalg.inv(v), z)
    if scale == "trace":
        s = np.trace(sample_covariance_array(a)) / n
    elif scale == "median":
        s = float(np.median(d) / sps.chi2.ppf(0.5, n))
    else:
        raise ValueError("scale must be trace or median")
    return Estimate("tyler", _sym(v * s), {"shape": v, "iterations": it, "converged": converged, "scale": float(s), "scale_rule": scale, "center": center, "dropped_zero_rows": int((~keep).sum()),
                                           "reference": "Tyler (1987) Annals of Statistics 15(1):234-251"})


@checked_counts(positive=('max_iter',), whole=('max_iter',))
def huber_covariance(x, c2_quantile: float = 0.9, tol: float = 1e-9, max_iter: int = 300) -> Estimate:
    """Huber-weighted M-estimator of location and scatter (Maronna 1976; Huber 1981): ``mu = sum w_t x_t / sum w_t``, ``Sigma = (1/(T beta)) sum w_t (x_t - mu)(x_t - mu)'`` with ``w_t = min(1, c2 / d_t^2)``,
    ``d_t^2`` the squared Mahalanobis distance, ``c2`` the ``c2_quantile`` quantile of ``chi2_N`` and ``beta = [N P(chi2_{N+2} <= c2) + c2 P(chi2_N > c2)] / N`` the constant that makes the estimator consistent for the
    covariance at the Gaussian. Converges by the standard reweighting argument; reports iterations."""
    a = _as_array(x, 5)
    t, n = a.shape
    if t <= n:
        raise ValueError("needs more observations than assets")
    c2 = float(sps.chi2.ppf(c2_quantile, n))
    beta = (n * sps.chi2.cdf(c2, n + 2) + c2 * sps.chi2.sf(c2, n)) / n
    mu = np.median(a, axis=0)
    cov = sample_covariance_array(a)
    converged = False
    for it in range(1, int(max_iter) + 1):
        z = a - mu
        d2 = np.einsum("ti,ij,tj->t", z, np.linalg.inv(cov), z)
        w = np.minimum(1.0, c2 / np.maximum(d2, 1e-300))
        mu_new = (w[:, None] * a).sum(axis=0) / w.sum()
        z = a - mu_new
        cov_new = _sym((w[:, None] * z).T @ z / (t * beta))
        err = max(np.linalg.norm(cov_new - cov) / np.linalg.norm(cov_new), np.linalg.norm(mu_new - mu) / (np.linalg.norm(mu_new) + 1e-12))
        mu, cov = mu_new, cov_new
        if err < tol:
            converged = True
            break
    return Estimate("huber", cov, {"location": mu, "iterations": it, "converged": converged, "c2": c2, "beta": float(beta), "downweighted_share": float(np.mean(w < 1.0)),
                                   "reference": "Maronna (1976) Annals of Statistics 4(1):51-67; Huber (1981) Robust Statistics"})


@checked_counts(positive=('max_iter',), whole=('max_iter',))
def student_t_covariance(x, nu: float | None = None, nu_grid: tuple = (2.5, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100), tol: float = 1e-8, max_iter: int = 500) -> Estimate:
    """Multivariate Student-t maximum likelihood by EM (Lange, Little and Taylor 1989): ``w_t = (nu + N)/(nu + d_t^2)``, ``mu = sum w x / sum w``, ``Psi = (1/T) sum w (x - mu)(x - mu)'``. ``nu`` is estimated by the
    profile likelihood over ``nu_grid`` unless given. The returned **covariance** is ``nu/(nu - 2) Psi`` (finite for ``nu > 2``); ``info['scatter']`` is ``Psi``."""
    a = _as_array(x, 5)
    t, n = a.shape
    if t <= n:
        raise ValueError("needs more observations than assets")

    def fit(nv: float):
        mu = a.mean(axis=0)
        psi = sample_covariance_array(a) * (nv - 2.0) / nv if nv > 2 else sample_covariance_array(a)
        for it in range(1, int(max_iter) + 1):
            z = a - mu
            d2 = np.einsum("ti,ij,tj->t", z, np.linalg.inv(psi), z)
            w = (nv + n) / (nv + d2)
            mu_new = (w[:, None] * a).sum(axis=0) / w.sum()
            z = a - mu_new
            psi_new = _sym((w[:, None] * z).T @ z / t)
            err = np.linalg.norm(psi_new - psi) / np.linalg.norm(psi_new)
            mu, psi = mu_new, psi_new
            if err < tol:
                break
        z = a - mu
        sign, logdet = np.linalg.slogdet(psi)
        d2 = np.einsum("ti,ij,tj->t", z, np.linalg.inv(psi), z)
        ll = (t * (gammaln((nv + n) / 2.0) - gammaln(nv / 2.0) - 0.5 * n * np.log(nv * np.pi)) - 0.5 * t * logdet - 0.5 * (nv + n) * np.sum(np.log1p(d2 / nv)))
        return mu, psi, float(ll), it

    if nu is not None:
        if nu <= 2:
            raise ValueError("nu must exceed 2 for a finite covariance")
        mu, psi, ll, it = fit(float(nu))
        used = float(nu)
        profile = None
    else:
        best = None
        profile = []
        for nv in nu_grid:
            fitted = fit(float(nv))
            profile.append((float(nv), fitted[2]))
            if best is None or fitted[2] > best[1][2]:
                best = (float(nv), fitted)
        used, (mu, psi, ll, it) = best[0], best[1]
    cov = _sym(psi * used / (used - 2.0))
    return Estimate("student_t", cov, {"nu": used, "scatter": psi, "location": mu, "loglik": ll, "em_iterations": it, "nu_profile": profile, "nu_estimated": nu is None,
                                       "reference": "Lange, Little and Taylor (1989) JASA 84(408):881-896"})


def mcd_covariance(x, support_fraction: float | None = None, seed: int = 0) -> Estimate:
    """Minimum covariance determinant (Rousseeuw 1984; FastMCD of Rousseeuw and Van Driessen 1999) through scikit-learn's ``MinCovDet`` (reweighted, consistency-corrected for the Gaussian). Seeded. FastMCD is a heuristic
    search with no guarantee of the global minimum. Needs ``T > 2N`` or so for a stable subset; scikit-learn raises or warns otherwise and the warning is reported in ``info``."""
    import warnings
    try:
        from sklearn.covariance import MinCovDet
    except Exception as error:                                                          # pragma: no cover - sklearn is a platform dependency
        raise RuntimeError(f"scikit-learn is required for the minimum covariance determinant ({error})") from None
    a = _as_array(x, 10)
    t, n = a.shape
    if t <= n + 1:
        raise ValueError("needs more observations than assets")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = MinCovDet(support_fraction=support_fraction, random_state=int(seed)).fit(a)
    return Estimate("mcd", _sym(np.asarray(m.covariance_)), {"location": m.location_, "support_share": float(np.mean(m.support_)), "warnings": [str(w.message) for w in caught],
                                                           "reference": "Rousseeuw and Van Driessen (1999) Technometrics 41(3):212-223; scikit-learn MinCovDet"})


# ----- sparse precision matrices ---------------------------------------------------------------------------------------------------------------
def glasso_kkt_residual(cov_hat: np.ndarray, emp_cov: np.ndarray, alpha: float, tol_zero: float = 1e-5, precision: np.ndarray | None = None) -> dict:
    """Optimality conditions of the graphical lasso ``min -logdet(Theta) + tr(S Theta) + alpha ||Theta||_1,offdiag`` for ``Sigma_hat = Theta^-1`` (scikit-learn's convention: the diagonal is not penalised, so
    ``Sigma_ii = S_ii``; Friedman et al. penalise it too and get ``S_ii + alpha``): for ``Theta_ij != 0``: ``Sigma_ij - S_ij = alpha sign(Theta_ij)``; for ``Theta_ij = 0``: ``|Sigma_ij - S_ij| <= alpha``.
    Returns the largest violation of each condition (all should be ~0)."""
    sig = np.asarray(cov_hat, float)
    s = np.asarray(emp_cov, float)
    theta = np.linalg.inv(sig) if precision is None else np.asarray(precision, float)       # the solver's own precision when given: its covariance and precision agree only to the solver tolerance
    off = ~np.eye(len(sig), dtype=bool)
    nz = off & (np.abs(theta) > tol_zero)
    z = off & ~nz
    diag_err = float(np.abs(np.diag(sig) - np.diag(s)).max())
    eq = float(np.abs(sig[nz] - s[nz] - alpha * np.sign(theta[nz])).max()) if nz.any() else 0.0
    ineq = float(np.clip(np.abs(sig[z] - s[z]) - alpha, 0.0, None).max()) if z.any() else 0.0
    return {"diagonal_violation": diag_err, "nonzero_stationarity": eq, "zero_subgradient": ineq, "n_edges": int(nz.sum() // 2)}


@checked_counts(positive=('max_iter',), whole=('max_iter',))
def constrained_gaussian_mle(emp_cov: np.ndarray, adjacency: np.ndarray, tol: float = 1e-9, max_iter: int = 500) -> np.ndarray:
    """Gaussian maximum-likelihood covariance whose inverse is **zero where ``adjacency`` is False** (off-diagonal): the modified regression algorithm of Hastie, Tibshirani and Friedman, *Elements of Statistical
    Learning* (2nd ed.), section 17.3.1, algorithm 17.1 (the chapter on undirected graphical models; the section number is from memory and was not re-checked). At convergence ``W_ij = S_ij`` on the edges and the diagonal and
    ``(W^-1)_ij = 0`` off them (both tested)."""
    s = np.asarray(emp_cov, float)
    p = len(s)
    adj = np.asarray(adjacency, bool).copy()
    np.fill_diagonal(adj, False)
    w = s.copy()
    for _ in range(max_iter):
        w_old = w.copy()
        for j in range(p):
            idx = np.array([i for i in range(p) if i != j])
            nz = idx[adj[j, idx]]
            beta = np.zeros(p)
            if len(nz):
                beta[nz] = np.linalg.solve(w[np.ix_(nz, nz)], s[nz, j])
            w[idx, j] = w[np.ix_(idx, idx)] @ beta[idx]
            w[j, idx] = w[idx, j]
        if np.abs(w - w_old).max() < tol:
            break
    return _sym(w)


@checked_counts(finite=('n_subsamples', 'max_iter'), maximum={'n_subsamples': MAX_REPLICATIONS, 'max_iter': MAX_COUNT})
def glasso_stability_selection(x, alpha: float | None = None, n_subsamples: int = 50, subsample_fraction: float = 0.5, threshold: float = 0.7, seed: int = 0, max_iter: int = 200) -> Estimate:
    """Stability selection (Meinshausen and Buhlmann 2010, JRSS B 72(4):417-473) around the existing graphical lasso (``riskengine.covariance.graphical_lasso_covariance``, correlation scale): the edge set is
    chosen on ``n_subsamples`` random half-samples (without replacement), an edge is *stable* when it is selected in at least ``threshold`` of them, and the covariance is the Gaussian MLE constrained to the stable edges
    (``constrained_gaussian_mle``) on the correlation scale, rescaled by the sample volatilities. ``alpha=None`` picks the penalty once by cross-validation on the full window (a data-dependent choice, reported).

    The paper's bound on the expected number of false edges, ``E[V] <= q^2 / ((2 pi_thr - 1) P)`` with ``q`` the average number of edges per subsample and ``P`` the number of candidate pairs, holds under
    exchangeability and 'better than random guessing' conditions that cannot be checked here; it is reported as ``expected_false_edges_bound`` for information, not as a guarantee. The subsamples are random, not
    blocks: with serially dependent data the selection frequencies are optimistic."""
    from sklearn.covariance import GraphicalLasso, GraphicalLassoCV, empirical_covariance

    a = _as_array(x, 30)
    t, n = a.shape
    if n < 3:
        raise ValueError("at least 3 assets")
    sd = a.std(axis=0, ddof=1)
    z = (a - a.mean(axis=0)) / sd
    if alpha is None:
        alpha_used = float(GraphicalLassoCV(cv=3, max_iter=max_iter).fit(z).alpha_)
        chosen_by = "cross-validation on the full window"
    else:
        alpha_used = float(alpha)
        chosen_by = "given"
    rng = np.random.default_rng(seed)
    m = max(int(subsample_fraction * t), n + 2)
    count = np.zeros((n, n))
    ok = 0
    iu = np.triu_indices(n, 1)
    import warnings

    nonconverged = 0
    for _ in range(int(n_subsamples)):
        idx = rng.choice(t, size=m, replace=False)
        zz = z[idx]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                g = GraphicalLasso(alpha=alpha_used, max_iter=max_iter).fit(zz)
            except Exception:
                continue
        nonconverged += int(any("converge" in str(w.message).lower() for w in caught))
        sel = np.abs(g.precision_) > 1e-8
        np.fill_diagonal(sel, False)
        count += sel
        ok += 1
    if ok == 0:
        raise ValueError("the graphical lasso failed on every subsample")
    freq = count / ok
    stable = freq >= threshold
    np.fill_diagonal(stable, False)
    s_corr = empirical_covariance(z) * t / (t - 1.0)                    # z is standardised with the unbiased sd, so z'z/(T-1) is the correlation matrix (unit diagonal): no second (T-1)/T deflation
    sig = constrained_gaussian_mle(s_corr, stable)
    cov = sig * np.outer(sd, sd)
    q_bar = float(np.mean([freq[iu].sum()]))
    pairs = n * (n - 1) / 2.0
    bound = q_bar ** 2 / ((2.0 * threshold - 1.0) * pairs) if threshold > 0.5 else None
    return Estimate("glasso_stable", _sym(cov), {"alpha": alpha_used, "alpha_chosen_by": chosen_by, "selection_frequency": freq, "stable_edges": int(stable[iu].sum()), "candidate_pairs": int(pairs),
                                                 "threshold": float(threshold), "n_subsamples_used": int(ok), "subsamples_not_converged": int(nonconverged), "precision": np.linalg.inv(sig) / np.outer(sd, sd),
                                                 "expected_false_edges_bound": bound, "edges_per_subsample": q_bar,
                                                 "reference": "Meinshausen and Buhlmann (2010) JRSS B 72(4); graphical lasso: Friedman, Hastie and Tibshirani (2008) Biostatistics 9(3)"})


# ======================================================================================================================================================
# Bayesian covariance
# ======================================================================================================================================================
def _niw_posterior(a: np.ndarray, prior_obs: float, target: np.ndarray, kappa0: float, mu0: np.ndarray, nu0: float | None):
    t, n = a.shape
    xbar = a.mean(axis=0)
    sc = (a - xbar).T @ (a - xbar)
    nu0 = (n + 1.0 + prior_obs) if nu0 is None else float(nu0)
    psi0 = (nu0 - n - 1.0) * target
    kt = kappa0 + t
    nut = nu0 + t
    d = (xbar - mu0)[:, None]
    psit = psi0 + sc + (kappa0 * t / kt) * (d @ d.T)
    mut = (kappa0 * mu0 + t * xbar) / kt
    return nut, kt, psit, mut, nu0


@checked_counts(non_negative=('n_draws',), whole=('n_draws',))
def bayesian_covariance(x, prior_obs: float | str = 10.0, prior_target: str = "identity", kappa0: float = 0.0, n_draws: int = 0, seed: int = 0, credible: float = 0.9,
                        weights: np.ndarray | None = None) -> Estimate:
    """Conjugate normal-inverse-Wishart posterior for ``x_t ~ N(mu, Sigma)``: prior ``Sigma ~ IW(Psi0, nu0)`` with ``Psi0 = (nu0 - N - 1) Sigma0`` and ``mu | Sigma ~ N(mu0, Sigma / kappa0)``.

    Posterior ``Sigma | data ~ IW(Psi_T, nu0 + T)`` with ``Psi_T = Psi0 + S_c + (kappa0 T/(kappa0 + T)) (xbar - mu0)(xbar - mu0)'`` (``S_c`` the centred scatter), whose **mean** is ``Psi_T / (nu_T - N - 1)``
    = ``(k0 Sigma0 + S_c + ...) / (k0 + T)`` where ``k0 = nu0 - N - 1`` counts the prior pseudo-observations placed on the target ``Sigma0``: the posterior mean is a linear shrinkage of the (maximum-likelihood)
    scatter towards the target with weight ``k0/(k0 + T)``. The target is ``m I`` (``m`` the average sample variance) for ``prior_target='identity'``, the diagonal of ``S`` for ``'diagonal'`` or the
    constant-correlation matrix for ``'constant_correlation'``, or a fixed positive-definite matrix passed as an array (a prior that does not use the data). ``kappa0 = 0`` is the usual non-informative location prior (the shift term then vanishes).

    ``prior_obs`` is a number (the user's prior strength, a **choice**, not estimated) or ``'eb'``: empirical Bayes, ``k0 = delta T / (1 - delta)`` from the Ledoit-Wolf identity intensity, which uses the data twice and is
    therefore not a pure posterior (flagged in ``info``). With ``n_draws > 0`` the result carries inverse-Wishart draws (``info['draws']``, a ``n_draws x N x N`` array) and the elementwise ``credible`` interval, and,
    for ``weights``, the posterior interval of the portfolio variance ``w' Sigma w``.
    """
    a = _as_array(x, 10)
    t, n = a.shape
    if t < 2:
        raise ValueError("at least two observations")
    s_scatter = (a - a.mean(axis=0)).T @ (a - a.mean(axis=0))
    s1 = s_scatter / (t - 1)
    m = float(np.trace(s1) / n)
    if isinstance(prior_target, np.ndarray):
        target = np.asarray(prior_target, dtype=float)
        if target.shape != (n, n) or np.abs(target - target.T).max() > 1e-9 or np.linalg.eigvalsh(target).min() <= 0:
            raise ValueError("a fixed prior target must be a symmetric positive-definite N x N matrix")
        prior_target = "fixed"
    elif prior_target == "identity":
        target = m * np.eye(n)
    elif prior_target == "diagonal":
        target = np.diag(np.diag(s1))
    elif prior_target == "constant_correlation":
        corr, sd = _corr_from_cov(s1)
        rbar = (corr.sum() - np.trace(corr)) / (n * (n - 1)) if n > 1 else 0.0
        target = rbar * np.outer(sd, sd)
        np.fill_diagonal(target, np.diag(s1))
    else:
        raise ValueError("prior_target must be identity, diagonal or constant_correlation")
    eb = False
    if isinstance(prior_obs, str):
        if prior_obs != "eb" or prior_target == "fixed":
            raise ValueError("prior_obs must be a number or 'eb' (empirical Bayes needs a named target)")
        delta = linear_shrinkage_reference(a, "identity")["intensity"] if prior_target == "identity" else linear_shrinkage_reference(a, "diagonal" if prior_target == "diagonal" else "constant_correlation")["intensity"]
        delta = float(min(delta, 0.999))
        k0 = delta * t / (1.0 - delta)
        eb = True
    else:
        k0 = float(prior_obs)
        if k0 <= 0:
            raise ValueError("prior_obs must be positive (use a small number for a weak prior)")
    mu0 = np.zeros(n)
    nut, kt, psit, mut, nu0 = _niw_posterior(a, k0, target, float(kappa0), mu0, None)
    mean = psit / (nut - n - 1.0)
    info = {"posterior_df": float(nut), "prior_pseudo_observations": float(k0), "prior_weight": float(k0 / (k0 + t)), "empirical_bayes": eb, "prior_target": prior_target, "posterior_location": mut,
            "mode": psit / (nut + n + 1.0), "reference": "conjugate normal-inverse-Wishart (standard result: Gelman et al., Bayesian Data Analysis; not re-verified)"}
    if n_draws and n_draws > 0:
        draws = sps.invwishart(df=nut, scale=psit).rvs(size=int(n_draws), random_state=int(seed))
        draws = np.asarray(draws).reshape(int(n_draws), n, n)
        lo, hi = (1 - credible) / 2, 1 - (1 - credible) / 2
        info["draws"] = draws
        info["lower"] = np.quantile(draws, lo, axis=0)
        info["upper"] = np.quantile(draws, hi, axis=0)
        info["draw_mean"] = draws.mean(axis=0)
        info["credible_level"] = float(credible)
        if weights is not None:
            w = np.asarray(weights, float).ravel()
            pv = np.einsum("i,dij,j->d", w, draws, w)
            info["portfolio_variance_interval"] = (float(np.quantile(pv, lo)), float(np.quantile(pv, hi)))
            info["portfolio_variance_mean"] = float(pv.mean())
        ev = np.linalg.eigvalsh(draws)
        info["eigenvalue_interval"] = (np.quantile(ev, lo, axis=0), np.quantile(ev, hi, axis=0))
    return Estimate("bayes_niw", _sym(mean), info)


# ======================================================================================================================================================
# 8. regime mixtures
# ======================================================================================================================================================
def probability_weighted_covariances(x, probabilities, demean_per_regime: bool = True) -> tuple[list, list, np.ndarray]:
    """Regime means and covariances by probability-weighted moments (the M-step of an EM for a Gaussian mixture): for regime ``k`` with weights ``p_tk`` (columns of ``probabilities``, T x K),
    ``mu_k = sum_t p_tk x_t / sum_t p_tk`` and ``Sigma_k = sum_t p_tk (x_t - mu_k)(x_t - mu_k)' / (sum_t p_tk - sum_t p_tk^2 / sum_t p_tk)`` (the reliability-weights unbiased form). The probabilities must be **filtered**
    (use only data up to ``t``) for a point-in-time estimate; smoothed probabilities look ahead and this function cannot tell the difference. Returns ``(means, covariances, effective_sizes)``."""
    a = _as_array(x, 5)
    p = np.asarray(probabilities, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    if p.shape[0] != a.shape[0] or np.any(p < -1e-12) or not np.all(np.isfinite(p)):
        raise ValueError("probabilities must be a finite T x K array of non-negative weights with the same rows as the returns")
    means, covs, eff = [], [], []
    for k in range(p.shape[1]):
        w = np.clip(p[:, k], 0.0, None)
        sw = w.sum()
        if sw <= 0:
            raise ValueError(f"regime {k} has zero total probability")
        mu = (w[:, None] * a).sum(axis=0) / sw
        z = a - mu
        denom = sw - np.sum(w ** 2) / sw
        if denom <= 1e-9:
            raise ValueError(f"regime {k} has too little weight to estimate a covariance")
        covs.append(_sym((w[:, None] * z).T @ z / denom))
        means.append(mu)
        eff.append(float(sw ** 2 / np.sum(w ** 2)))
    return means, covs, np.array(eff)


def regime_mixture_covariance(covariances, probabilities, means=None, kind: str = "arithmetic") -> Estimate:
    """Covariance of a mixture of regimes with weights ``pi`` (the caller's **forecast** regime probabilities: filtered, and propagated through the transition matrix if they are for the next period).

    ``arithmetic``: ``Sigma = sum_k pi_k Sigma_k``, plus, when the regime means are given, the between-regime dispersion ``sum_k pi_k (mu_k - mu_bar)(mu_k - mu_bar)'``: the law of total covariance, so this is the covariance
    of the mixture distribution. PSD and linear in ``pi``. ``log_euclidean`` / ``affine_invariant``: the weighted Frechet mean of the regime covariances in that geometry (``cov_spd``); it is a *summary*, not the mixture's
    covariance (its determinant is the weighted geometric mean of the determinants, never above the arithmetic one's)."""
    covs = [np.asarray(c, float) for c in covariances]
    pi = np.asarray(probabilities, float).ravel()
    if len(pi) != len(covs) or np.any(pi < -1e-12) or abs(pi.sum() - 1.0) > 1e-6:
        raise ValueError("probabilities must be non-negative, sum to one and match the covariances")
    pi = np.clip(pi, 0.0, None) / pi.sum()
    if kind == "arithmetic":
        out = sum(w * c for w, c in zip(pi, covs))
        info = {"between_regime": False}
        if means is not None:
            mu = np.array([np.asarray(m, float) for m in means])
            bar = pi @ mu
            out = out + sum(w * np.outer(m - bar, m - bar) for w, m in zip(pi, mu))
            info["between_regime"] = True
    else:
        from . import cov_spd as spd

        metric = {"log_euclidean": "log_euclidean", "affine_invariant": "affine_invariant"}.get(kind)
        if metric is None:
            raise ValueError("kind must be arithmetic, log_euclidean or affine_invariant")
        out = spd.frechet_mean(covs, pi, metric=metric)["mean"]
        info = {"between_regime": False}
    info.update({"probabilities": pi, "kind": kind})
    return Estimate("regime_mixture", _sym(out), info)


@checked_counts(non_negative=('window',), whole=('window',))
def regime_mixture_forecast(x, filtered_probabilities, transition: np.ndarray | None = None, kind: str = "arithmetic", window: int | None = None) -> Estimate:
    """Mixture covariance forecast as of the **last row**: regime covariances by probability-weighted moments over the (optional) trailing ``window`` rows, weights = the last row of the filtered probabilities, propagated
    one step through ``transition`` (row-stochastic ``K x K``, ``P(next = j | now = i)``) when given. Uses only the rows it is given."""
    a = _as_array(x, 10)
    p = np.asarray(filtered_probabilities, float)
    if p.shape[0] != a.shape[0]:
        raise ValueError("probabilities need one row per return row")
    if window:
        a, p = a[-int(window):], p[-int(window):]
    means, covs, eff = probability_weighted_covariances(a, p)
    pi = p[-1] / p[-1].sum()
    if transition is not None:
        tm = np.asarray(transition, float)
        if tm.shape != (len(pi), len(pi)) or np.any(tm < 0) or not np.allclose(tm.sum(axis=1), 1.0):
            raise ValueError("transition must be a row-stochastic K x K matrix")
        pi = pi @ tm
    est = regime_mixture_covariance(covs, pi, means=None, kind=kind)
    est.info.update({"regime_effective_sizes": eff, "regime_covariances": covs, "regime_means": means})
    return est
