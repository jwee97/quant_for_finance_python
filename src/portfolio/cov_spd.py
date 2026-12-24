"""Riemannian geometry of covariance matrices: the manifold of symmetric positive-definite (SPD) matrices (MASTER_SPEC section 8: Riemannian covariance methods, SPD manifold interpolation).

Two geometries are implemented, with exact formulas:

* **affine-invariant (AIRM)**, Pennec, Fillard and Ayache (2006, IJCV 66(1)): distance ``d(A, B) = ||log(A^-1/2 B A^-1/2)||_F = sqrt(sum_i ln^2 lambda_i)`` with ``lambda_i`` the generalised eigenvalues of ``(B, A)``;
  geodesic ``gamma(t) = A^1/2 (A^-1/2 B A^-1/2)^t A^1/2``. Invariant under congruence ``A -> G A G'`` for every invertible ``G`` and under inversion; a covariance matrix and its inverse are treated alike, and
  the geodesic between positive-definite matrices stays positive definite (the straight line between two covariance matrices does too, but it swells the determinant: ``det`` along the chord is not the geometric mean).
* **log-Euclidean**, Arsigny, Fillard, Pennec and Ayache (2007, SIAM J. Matrix Anal. Appl. 29(1)): ``d(A, B) = ||log A - log B||_F``, geodesic ``exp((1 - t) log A + t log B)``, closed-form mean ``exp(mean log A_i)``.
  Invariant under orthogonal congruence and inversion (not under every congruence); much cheaper.

The **Frechet (Karcher) mean** of ``A_1..A_m`` with weights ``w`` minimises ``sum w_i d^2(M, A_i)``; for AIRM it is the fixed point of ``M <- M^1/2 exp(sum w_i log(M^-1/2 A_i M^-1/2)) M^1/2``
(the gradient step of size one on the manifold), for the log-Euclidean metric it is closed form. Existence and uniqueness hold on this manifold (non-positive curvature, Cartan).

The two means have the same determinant (the weighted geometric mean of the determinants), and both are below the arithmetic mean in the Loewner order (the matrix AM-GM inequality) - tested.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
from scipy.linalg import eigh

METRICS = ("affine_invariant", "log_euclidean")


def _sym(m: np.ndarray) -> np.ndarray:
    return (m + m.T) / 2.0


def _eigfun(a: np.ndarray, f) -> np.ndarray:
    w, v = np.linalg.eigh(_sym(np.asarray(a, dtype=float)))
    return _sym((v * f(w)) @ v.T)


def check_spd(a: np.ndarray, name: str = "matrix", tol: float = 0.0) -> np.ndarray:
    m = np.asarray(a, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"{name} must be square")
    if not np.all(np.isfinite(m)):
        raise ValueError(f"{name} contains NaN or infinity")
    if np.abs(m - m.T).max() > 1e-8 * max(np.abs(m).max(), 1e-300):
        raise ValueError(f"{name} is not symmetric")
    if np.linalg.eigvalsh(_sym(m)).min() <= tol:
        raise ValueError(f"{name} is not positive definite (smallest eigenvalue {np.linalg.eigvalsh(_sym(m)).min():.3e}): repair it first (portfolio.covariance.nearest_positive_definite)")
    return _sym(m)


def logm_spd(a: np.ndarray) -> np.ndarray:
    return _eigfun(check_spd(a), np.log)


def expm_sym(s: np.ndarray) -> np.ndarray:
    return _eigfun(s, np.exp)


def powm_spd(a: np.ndarray, p: float) -> np.ndarray:
    return _eigfun(check_spd(a), lambda w: w ** p)


def airm_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Affine-invariant distance ``sqrt(sum ln^2 lambda_i)``, ``lambda_i`` the eigenvalues of ``A^-1 B``."""
    lam = eigh(check_spd(b, "B"), check_spd(a, "A"), eigvals_only=True)
    return float(np.sqrt(np.sum(np.log(lam) ** 2)))


def log_euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(logm_spd(a) - logm_spd(b)))


def distance(a: np.ndarray, b: np.ndarray, metric: str = "affine_invariant") -> float:
    if metric == "affine_invariant":
        return airm_distance(a, b)
    if metric == "log_euclidean":
        return log_euclidean_distance(a, b)
    raise ValueError(f"metric must be one of {METRICS}")


def airm_geodesic(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """``A^1/2 (A^-1/2 B A^-1/2)^t A^1/2``: at ``t = 0`` A, at ``t = 1`` B, at ``t = 1/2`` the geometric mean ``A # B``. ``t`` outside ``[0, 1]`` extrapolates along the same geodesic."""
    a = check_spd(a, "A")
    b = check_spd(b, "B")
    ah = powm_spd(a, 0.5)
    ai = powm_spd(a, -0.5)
    inner = _sym(ai @ b @ ai)
    return _sym(ah @ _eigfun(inner, lambda w: w ** t) @ ah)


def log_euclidean_geodesic(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return expm_sym((1.0 - t) * logm_spd(a) + t * logm_spd(b))


def geodesic(a: np.ndarray, b: np.ndarray, t: float, metric: str = "affine_invariant") -> np.ndarray:
    if metric == "affine_invariant":
        return airm_geodesic(a, b, t)
    if metric == "log_euclidean":
        return log_euclidean_geodesic(a, b, t)
    raise ValueError(f"metric must be one of {METRICS}")


def geometric_mean_two(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``A # B`` (the matrix geometric mean of two matrices, the AIRM midpoint): the unique SPD solution of the Riccati equation ``X A^-1 X = B``."""
    return airm_geodesic(a, b, 0.5)


@checked_counts(positive=('max_iter',), whole=('max_iter',))
def frechet_mean(matrices, weights=None, metric: str = "affine_invariant", tol: float = 1e-12, max_iter: int = 200) -> dict:
    """Weighted Frechet (Karcher) mean. Returns ``mean``, ``iterations``, ``gradient_norm`` (the norm of ``sum w_i log(M^-1/2 A_i M^-1/2)``, zero at the mean) and ``converged``.

    Weights are non-negative and normalised; a single matrix (or identical matrices) returns that matrix. The affine-invariant iteration starts from the log-Euclidean mean (which has the right determinant) and
    uses unit steps; for matrices that are far apart in the metric it can in principle need damping, which is not implemented: ``converged`` says whether the gradient fell below ``tol``.
    """
    mats = [check_spd(m, f"matrix {i}") for i, m in enumerate(matrices)]
    if not mats:
        raise ValueError("need at least one matrix")
    n = mats[0].shape[0]
    if any(m.shape != (n, n) for m in mats):
        raise ValueError("matrices must have the same size")
    w = np.full(len(mats), 1.0 / len(mats)) if weights is None else np.asarray(weights, dtype=float).ravel()
    if len(w) != len(mats) or np.any(w < 0) or w.sum() <= 0 or not np.all(np.isfinite(w)):
        raise ValueError("weights must be non-negative, finite, not all zero and match the matrices")
    w = w / w.sum()
    logs = [logm_spd(m) for m in mats]
    mean = expm_sym(sum(wi * li for wi, li in zip(w, logs)))
    if metric == "log_euclidean":
        grad = np.linalg.norm(sum(wi * li for wi, li in zip(w, logs)) - logm_spd(mean))
        return {"mean": mean, "iterations": 0, "gradient_norm": float(grad), "converged": True, "metric": metric}
    if metric != "affine_invariant":
        raise ValueError(f"metric must be one of {METRICS}")
    converged = False
    gnorm = float("inf")
    it = 0
    for it in range(1, int(max_iter) + 1):
        mh = powm_spd(mean, 0.5)
        mi = powm_spd(mean, -0.5)
        g = sum(wi * _eigfun(_sym(mi @ m @ mi), np.log) for wi, m in zip(w, mats))
        gnorm = float(np.linalg.norm(g))
        if gnorm < tol:
            converged = True
            break
        mean = _sym(mh @ expm_sym(g) @ mh)
    return {"mean": mean, "iterations": it, "gradient_norm": gnorm, "converged": converged, "metric": metric}


def spd_interpolate(times, matrices, query, metric: str = "affine_invariant", extrapolate: str = "clamp") -> list:
    """Interpolate a path of covariance matrices at ``query`` times: piecewise geodesic between the two neighbouring knots (``times`` strictly increasing). Outside the knots the nearest end is held
    (``'clamp'``) or the end geodesic is continued (``'geodesic'``; stays positive definite but can drift far). Entrywise (linear) interpolation of the matrices, by contrast, gives a determinant above the
    geodesic's (the chord swells the volume): ``cov_compare`` and the tests report that gap."""
    t = np.asarray(times, dtype=float)
    if len(t) != len(matrices) or len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("times must be strictly increasing and match the matrices (at least two)")
    out = []
    for q in np.atleast_1d(np.asarray(query, dtype=float)):
        if q <= t[0] or q >= t[-1]:
            if extrapolate == "clamp":
                out.append(np.asarray(matrices[0 if q <= t[0] else -1], dtype=float).copy())
                continue
            if extrapolate != "geodesic":
                raise ValueError("extrapolate must be clamp or geodesic")
            i = 0 if q <= t[0] else len(t) - 2
        else:
            i = min(max(int(np.searchsorted(t, q, side="right")) - 1, 0), len(t) - 2)       # inside the knots here: the branch above takes the ends
        s = (q - t[i]) / (t[i + 1] - t[i])
        out.append(geodesic(matrices[i], matrices[i + 1], s, metric))
    return out


def metric_axioms_report(matrices, metric: str = "affine_invariant", n_congruence: int = 5, seed: int = 0) -> dict:
    """Numerical check of the distance axioms on the given matrices: largest asymmetry ``|d(A,B) - d(B,A)|``, identity (``d(A, A)``), largest triangle violation ``d(A,C) - d(A,B) - d(B,C)`` (negative or zero is
    fine) over all triples, and the largest change of the distance under congruence by random invertible ``G`` (``affine_invariant``) or random orthogonal ``G`` (``log_euclidean``) and under inversion."""
    mats = [check_spd(m) for m in matrices]
    n = mats[0].shape[0]
    rng = np.random.default_rng(seed)
    m = len(mats)
    d = np.array([[distance(mats[i], mats[j], metric) for j in range(m)] for i in range(m)])
    asym = float(np.abs(d - d.T).max())
    ident = float(np.abs(np.diag(d)).max())
    tri = -np.inf
    for i in range(m):
        for j in range(m):
            for k in range(m):
                tri = max(tri, d[i, k] - d[i, j] - d[j, k])
    cong = 0.0
    for _ in range(n_congruence):
        g = rng.standard_normal((n, n)) + 3.0 * np.eye(n)
        if metric == "log_euclidean":
            g, _ = np.linalg.qr(g)
        for i in range(m):
            for j in range(i + 1, m):
                cong = max(cong, abs(distance(g @ mats[i] @ g.T, g @ mats[j] @ g.T, metric) - d[i, j]))
    inv = max(abs(distance(np.linalg.inv(mats[i]), np.linalg.inv(mats[j]), metric) - d[i, j]) for i in range(m) for j in range(i + 1, m)) if m > 1 else 0.0
    return {"symmetry_max_error": asym, "identity_max_error": ident, "triangle_max_violation": float(tri), "congruence_max_error": float(cong), "inversion_max_error": float(inv), "metric": metric,
            "n_matrices": m}


def interpolation_summary(a: np.ndarray, b: np.ndarray, n: int = 11, metric: str = "affine_invariant") -> dict:
    """Along the segment from ``A`` to ``B``: the log-determinant of the geodesic (linear in ``t`` for both geometries) against that of the straight chord (``(1-t) A + t B``, above it), the distances to the ends
    and the largest condition number."""
    ts = np.linspace(0.0, 1.0, int(n))
    geo = [geodesic(a, b, t, metric) for t in ts]
    chord = [(1 - t) * np.asarray(a) + t * np.asarray(b) for t in ts]
    return {"t": ts, "logdet_geodesic": np.array([np.linalg.slogdet(g)[1] for g in geo]), "logdet_chord": np.array([np.linalg.slogdet(c)[1] for c in chord]),
            "distance_from_a": np.array([distance(a, g, metric) for g in geo]), "condition_geodesic": np.array([np.linalg.cond(g) for g in geo]), "metric": metric}
