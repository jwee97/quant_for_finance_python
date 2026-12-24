"""Koopman operators, dynamic mode decomposition and kernel methods (MASTER_SPEC 17.5): exact DMD, extended DMD with a dictionary of observables, continuous-time eigen-decomposition, forecasting, reproducing-kernel
methods (kernel ridge regression, kernel mean embeddings, the maximum mean discrepancy with a permutation test) and the learning of the Koopman operator as operator learning.

Definitions and assumptions
---------------------------
* The Koopman operator K of a map x -> F(x) acts on observables g by (K g)(x) = g(F(x)): linear but infinite-dimensional. DMD (Schmid 2010; Tu et al. 2014) fits the best linear map A with Y ~ A X on snapshot
  pairs and returns its eigenvalues (Koopman eigenvalues if the observables span an invariant subspace), modes and amplitudes; **exact DMD** uses the SVD of X truncated at ``rank``. EDMD (Williams, Kevrekidis and Rowley 2015)
  applies the same least-squares fit to a *dictionary* psi(x) of observables: K_hat = argmin ||Psi(Y) - Psi(X) K||_F, eigenfunctions phi = psi v.
* Discrete eigenvalue lambda with time step dt corresponds to the continuous-time exponent omega = log(lambda)/dt: growth rate Re(omega), frequency Im(omega)/(2 pi).
* The least-squares fit is **biased by noise in the snapshots** (errors-in-variables: eigenvalues are pulled towards the origin); with noise-free data from a linear system the eigenvalues are recovered exactly
  up to rounding. Spectra of nonlinear systems are recovered only when the dictionary spans (approximately) an invariant subspace; spurious eigenvalues appear otherwise. A forecast is a conditional expectation
  statement for the fitted dynamics, not a trading signal; financial series are noisy and non-stationary, so the demonstrations on generated data say what the method can do when its assumptions hold.
* Kernel methods: for a positive-definite kernel k the RKHS H_k is a Hilbert space of functions with f(x) = <f, k(x,.)>; kernel ridge regression f(x) = k(x, X)(K + n lambda I)^-1 y is the minimiser of the
  regularised empirical risk (representer theorem); the mean embedding of P is mu_P = E k(X, .), and MMD^2(P, Q) = ||mu_P - mu_Q||^2 is zero iff P = Q for characteristic kernels (the Gaussian is one). For two Gaussians
  and the Gaussian kernel of bandwidth l the population value is known in closed form (``gaussian_mmd2``).
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np

MAX_SNAPSHOTS = 5000


# ------------------------------------------------------------------------------------------------------------------------------------------ DMD
def dmd(X, rank: int | None = None, dt: float = 1.0, Y=None) -> dict:
    """Exact dynamic mode decomposition of snapshots. X is (n_features, m+1) (columns are consecutive snapshots) unless Y is given, in which case X and Y are the (n_features, m) pairs x_k -> y_k.

    Returns eigenvalues, modes (exact DMD modes, columns), amplitudes b (least-squares fit of the first snapshot), continuous-time exponents omega = log(lambda)/dt, frequencies (cycles per unit time), growth rates and
    the reduced operator. Truncation rank defaults to the numerical rank.
    """
    X = np.asarray(X, float)
    if X.ndim != 2 or not np.all(np.isfinite(X)) or X.shape[1] > MAX_SNAPSHOTS:
        raise ValueError("snapshots must be a finite 2-d array (features x time) with at most %d columns" % MAX_SNAPSHOTS)
    if Y is None:
        if X.shape[1] < 3:
            raise ValueError("at least 3 snapshots are needed")
        X0, Y0 = X[:, :-1], X[:, 1:]
    else:
        Y = np.asarray(Y, float)
        if Y.shape != X.shape:
            raise ValueError("X and Y must have the same shape")
        X0, Y0 = X, Y
    if dt <= 0:
        raise ValueError("dt must be positive")
    U, s, Vh = np.linalg.svd(X0, full_matrices=False)
    num_rank = int(np.sum(s > s[0] * 1e-10)) if s[0] > 0 else 0
    r = num_rank if rank is None else min(int(rank), num_rank)
    if r < 1:
        raise ValueError("the snapshots have numerical rank zero")
    U, s, Vh = U[:, :r], s[:r], Vh[:r]
    Atilde = U.conj().T @ Y0 @ Vh.conj().T @ np.diag(1.0 / s)
    lam, W = np.linalg.eig(Atilde)
    modes = Y0 @ Vh.conj().T @ np.diag(1.0 / s) @ W
    first = X0[:, 0].astype(complex)
    b = np.linalg.lstsq(modes, first, rcond=None)[0]
    omega = np.log(lam.astype(complex)) / dt
    return {"eigenvalues": lam, "modes": modes, "amplitudes": b, "omega": omega, "frequency": omega.imag / (2 * np.pi), "growth_rate": omega.real, "rank": r, "singular_values": s, "dt": dt, "Atilde": Atilde}


@checked_counts(positive=('steps',), whole=('steps',))
def dmd_forecast(model: dict, steps: int, start=None) -> np.ndarray:
    """x_k = Phi Lambda^k b for k = 0..steps (real part): the DMD reconstruction and extrapolation from the first snapshot (or from ``start``, a state vector, refitting the amplitudes)."""
    modes, lam = model["modes"], model["eigenvalues"]
    b = model["amplitudes"] if start is None else np.linalg.lstsq(modes, np.asarray(start, complex), rcond=None)[0]
    k = np.arange(steps + 1)
    return (modes @ (b[:, None] * lam[:, None] ** k[None, :])).real


# ------------------------------------------------------------------------------------------------------------------------------------------ EDMD
def monomial_dictionary(degree: int):
    """psi(x) = all monomials of the state coordinates up to ``degree`` (constant excluded), the coordinates themselves first; returns (callable, names) for a state dimension fixed at first call."""
    def make(d: int):
        from itertools import combinations_with_replacement
        combos = [c for k in range(1, degree + 1) for c in combinations_with_replacement(range(d), k)]
        names = ["*".join(f"x{i}" for i in c) for c in combos]

        def psi(Xs):
            Xs = np.asarray(Xs, float)
            return np.stack([np.prod(Xs[:, list(c)], axis=1) for c in combos], axis=1)
        return psi, names
    return make


def edmd(X, Y, psi, dt: float = 1.0, ridge: float = 1e-10) -> dict:
    """Extended DMD: K = (Psi_X^T Psi_X + ridge I)^-1 Psi_X^T Psi_Y on snapshot pairs X -> Y (rows are states), eigenvalues/eigenvectors of K and the Koopman eigenfunctions phi(x) = psi(x) v.
    Also returns the linear readout B with x ~ psi(x) B, for forecasting by iterating K in feature space."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if X.shape != Y.shape or X.ndim != 2 or len(X) < 10 or not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))):
        raise ValueError("X and Y must be finite arrays of the same shape (rows are states), at least 10 rows")
    PX, PY = psi(X), psi(Y)
    G = PX.T @ PX + ridge * np.eye(PX.shape[1])
    K = np.linalg.solve(G, PX.T @ PY)
    lam, V = np.linalg.eig(K)
    B = np.linalg.lstsq(PX, X, rcond=None)[0]
    omega = np.log(lam.astype(complex)) / dt
    return {"K": K, "eigenvalues": lam, "eigenvectors": V, "B": B, "omega": omega, "psi": psi, "dt": dt, "frequency": omega.imag / (2 * np.pi), "growth_rate": omega.real,
            "train_residual": float(np.linalg.norm(PX @ K - PY) / np.linalg.norm(PY))}


@checked_counts(positive=('steps',), whole=('steps',))
def edmd_forecast(model: dict, x0, steps: int) -> np.ndarray:
    """Iterate psi(x_{k+1}) = psi(x_k) K from x0 and read the state out with B: shape (steps+1, d)."""
    z = model["psi"](np.atleast_2d(np.asarray(x0, float)))
    out = [z @ model["B"]]
    for _ in range(steps):
        z = z @ model["K"]
        out.append(z @ model["B"])
    return np.concatenate(out, axis=0).real


def sorted_by_modulus(lam, n: int | None = None) -> np.ndarray:
    lam = np.asarray(lam)
    out = lam[np.argsort(-np.abs(lam))]
    return out if n is None else out[:n]


# ------------------------------------------------------------------------------------------------------------------------------------------ kernels
def _cols(a) -> np.ndarray:
    a = np.asarray(a, float)
    return a[:, None] if a.ndim == 1 else a


def kernel_matrix(A, B=None, kind: str = "gaussian", length: float | None = None, degree: int = 3) -> np.ndarray:
    """Gram matrix of a positive-definite kernel: gaussian exp(-|x-y|^2/(2 l^2)), laplace exp(-|x-y|/l) or polynomial (1 + x.y/l^2)^degree; default l is the median heuristic on A."""
    A = _cols(A)
    B2 = A if B is None else _cols(B)
    if length is None:
        d = np.sqrt(np.maximum(((A[:, None, :] - A[None]) ** 2).sum(-1), 0))
        v = d[np.triu_indices(len(A), 1)]
        v = v[v > 0]
        length = float(np.median(v)) if len(v) else 1.0
    if length <= 0:
        raise ValueError("the length scale must be positive")
    d2 = ((A[:, None, :] - B2[None]) ** 2).sum(-1)
    if kind == "gaussian":
        return np.exp(-d2 / (2 * length ** 2))
    if kind == "laplace":
        return np.exp(-np.sqrt(d2) / length)
    if kind == "polynomial":
        return (1 + A @ B2.T / length ** 2) ** degree
    raise ValueError("kind must be gaussian, laplace or polynomial")


def kernel_ridge_fit(X, y, lam: float = 1e-3, kind: str = "gaussian", length: float | None = None) -> dict:
    """Kernel ridge regression: alpha = (K + n lam I)^-1 (y - mean), f(x) = mean + k(x, X) alpha."""
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    y = np.asarray(y, float)
    if len(X) != len(y) or len(X) > 3000 or lam <= 0:
        raise ValueError("X and y need equal length (at most 3000) and lam must be positive")
    if length is None:
        length = float(np.median(np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))[np.triu_indices(len(X), 1)]) or 1.0)
    K = kernel_matrix(X, None, kind, length)
    n = len(X)
    mu = float(y.mean())
    alpha = np.linalg.solve(K + n * lam * np.eye(n), y - mu)
    return {"X": X, "alpha": alpha, "mean": mu, "kind": kind, "length": length, "lam": lam, "K": K}


def kernel_ridge_predict(model: dict, Xnew) -> np.ndarray:
    Xnew = np.asarray(Xnew, float)
    Xnew = Xnew[:, None] if Xnew.ndim == 1 else Xnew
    return model["mean"] + kernel_matrix(Xnew, model["X"], model["kind"], model["length"]) @ model["alpha"]


def kernel_ridge_loo(model: dict, y, refit_mean: bool = False) -> np.ndarray:
    """Leave-one-out residuals of ``kernel_ridge_fit``, computed without refitting; two exact definitions are offered and the default is the cheaper one.

    ``refit_mean=False`` (default): the *hat-matrix shortcut*. The centring mean y-bar of the full sample is held fixed and only the kernel coefficients are re-estimated without row i (penalty n lambda, n the
    full sample size): e_i / (1 - H_ii) with H = K (K + n lambda I)^-1 is then exact for that definition (tested against brute force to 1e-10). It differs slightly from a true refit because dropping a row also moves the mean.
    ``refit_mean=True``: the *true* leave-one-out residual, with the centring mean re-estimated from the other n-1 rows as well (penalty still n lambda), computed exactly through the block-inverse (Schur)
    identity (A_-i)^-1 = B_-i,-i - B_-i,i B_i,-i / B_ii for B = (K + n lambda I)^-1 (tested against brute force to 1e-8). Cost O(n^3) in total.
    """
    y = np.asarray(y, float)
    n = len(y)
    K = model["K"]
    if n != len(K):
        raise ValueError("y must be the response the model was fitted to")
    B = np.linalg.inv(K + n * model["lam"] * np.eye(n))
    if not refit_mean:
        H = K @ B
        resid = (y - model["mean"]) - H @ (y - model["mean"])
        return resid / (1 - np.diag(H))
    total = y.sum()
    out = np.empty(n)
    for i in range(n):
        mask = np.ones(n)
        mask[i] = 0.0
        mu_i = (total - y[i]) / (n - 1)
        w = K[i] * mask
        u = (y - mu_i) * mask
        Bu, Bw = B @ u, B @ w
        out[i] = y[i] - (mu_i + w @ Bu - Bw[i] * Bu[i] / B[i, i])
    return out


def mmd2(X, Y, length: float | None = None, unbiased: bool = True) -> float:
    """Squared maximum mean discrepancy with the Gaussian kernel: mean k(x,x') + mean k(y,y') - 2 mean k(x,y); the unbiased version excludes the diagonal terms of the within-sample sums (Gretton et al. 2012)."""
    X, Y = _cols(X), _cols(Y)
    if X.shape[1] != Y.shape[1] or len(X) < 4 or len(Y) < 4 or len(X) + len(Y) > 4000:
        raise ValueError("X and Y need the same columns and between 4 and 4000 rows in all")
    Z = np.vstack([X, Y])
    if length is None:
        d = np.sqrt(np.maximum(((Z[:, None] - Z[None]) ** 2).sum(-1), 0))
        v = d[np.triu_indices(len(Z), 1)]
        length = float(np.median(v[v > 0]))
    Kxx, Kyy, Kxy = kernel_matrix(X, X, "gaussian", length), kernel_matrix(Y, Y, "gaussian", length), kernel_matrix(X, Y, "gaussian", length)
    m, n = len(X), len(Y)
    if unbiased:
        return float((Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1)) - 2 * Kxy.mean())
    return float(Kxx.mean() + Kyy.mean() - 2 * Kxy.mean())


def gaussian_mmd2(m1: float, s1: float, m2: float, s2: float, length: float) -> float:
    """Population MMD^2 between N(m1, s1^2) and N(m2, s2^2) with the Gaussian kernel exp(-(x-y)^2/(2 l^2)): E k(X,Y) = l / sqrt(l^2 + sx^2 + sy^2) exp(-(mx-my)^2 / (2 (l^2 + sx^2 + sy^2)))."""
    def e(ma, sa, mb, sb):
        v = length ** 2 + sa ** 2 + sb ** 2
        return length / np.sqrt(v) * np.exp(-((ma - mb) ** 2) / (2 * v))
    return float(e(m1, s1, m1, s1) + e(m2, s2, m2, s2) - 2 * e(m1, s1, m2, s2))


@checked_counts(positive=('block',), whole=('block',))
def mmd_test(X, Y, n_perm: int = 199, length: float | None = None, block: int = 1, seed: int = 0) -> dict:
    """Permutation test of P = Q with the unbiased MMD^2. Labels are permuted in contiguous blocks of length ``block`` (block = 1: i.i.d. permutation, valid for exchangeable data; longer blocks keep short-range dependence)."""
    X, Y = _cols(X), _cols(Y)
    Z = np.vstack([X, Y])
    n, m = len(Z), len(X)
    if length is None:
        d = np.sqrt(np.maximum(((Z[:, None] - Z[None]) ** 2).sum(-1), 0))
        v = d[np.triu_indices(n, 1)]
        length = float(np.median(v[v > 0]))
    K = kernel_matrix(Z, Z, "gaussian", length)

    def stat(idx_x, idx_y):
        a, b = len(idx_x), len(idx_y)
        Kxx, Kyy, Kxy = K[np.ix_(idx_x, idx_x)], K[np.ix_(idx_y, idx_y)], K[np.ix_(idx_x, idx_y)]
        return (Kxx.sum() - np.trace(Kxx)) / (a * (a - 1)) + (Kyy.sum() - np.trace(Kyy)) / (b * (b - 1)) - 2 * Kxy.mean()

    obs = stat(np.arange(m), np.arange(m, n))
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    null = np.empty(n_perm)
    for i in range(n_perm):
        order = rng.permutation(nb)
        perm = np.concatenate([np.arange(o * block, min((o + 1) * block, n)) for o in order]) if block > 1 else rng.permutation(n)
        null[i] = stat(perm[:m], perm[m:])
    return {"mmd2": float(obs), "p_value": float((1 + np.sum(null >= obs)) / (1 + n_perm)), "null_mean": float(null.mean()), "null_quantile_95": float(np.quantile(null, 0.95)), "length": length, "block": block, "n_perm": n_perm}
