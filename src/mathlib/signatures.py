"""Path signatures and rough-path features (MASTER_SPEC 17.2): signature and log-signature of piecewise-linear paths to any small depth, the lead-lag transform, truncated and Goursat-PDE signature kernels,
signature features for irregularly sampled series, a signature regression, a neural controlled differential equation (PyTorch) and rough-volatility tools (fractional Brownian motion, Hurst scaling).

Definitions
-----------
For a path X: [0,T] -> R^d of bounded variation the signature is the sequence S(X) = (1, S^1, S^2, ...) with S^k = integral over s_1<...<s_k of dX_{s_1} (x) ... (x) dX_{s_k} in (R^d)^{(x)k}
(Chen 1958; Lyons 1998). For a piecewise-linear path through points x_0..x_n it is the tensor product of the segment exponentials exp(x_{i+1} - x_i) = sum_k (x_{i+1}-x_i)^{(x)k}/k! (Chen's identity: the
signature of a concatenation is the tensor product of the signatures), so it is exact for the *linear interpolation* of the observations and nothing else. The signature is invariant to translation and to
reparametrisation of time (inserting a point on a segment changes nothing) and, up to tree-like equivalence, characterises the path; to keep the starting level and the clock, prepend a base point and add a
time channel (``signature_features``).
The log-signature log S in the truncated tensor algebra lies in the free Lie algebra; ``log_signature`` returns its coordinates in the Lyndon-word bracket basis (dimension by Witt's formula, e.g. 2, 1, 2, 3 for
d = 2 up to depth 4) and the redundant tensor form.

Everything is exact arithmetic on the given points: nothing is estimated except by the regression and the neural network.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np

MAX_DIM, MAX_DEPTH = 6, 6


# ------------------------------------------------------------------------------------------------------------------------------------------ tensor algebra
def _check_path(path, min_points: int = 2) -> np.ndarray:
    x = np.asarray(path, float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) < min_points or not np.all(np.isfinite(x)):
        raise ValueError(f"a path needs at least {min_points} finite points (rows) and one or more coordinates (columns)")
    if x.shape[1] > MAX_DIM:
        raise ValueError(f"at most {MAX_DIM} coordinates")
    return x


def _check_depth(depth: int) -> int:
    if not 1 <= int(depth) <= MAX_DEPTH or int(depth) != depth:
        raise ValueError(f"depth must be a whole number between 1 and {MAX_DEPTH}")
    return int(depth)


def tensor_mul(A: list, B: list, depth: int) -> list:
    """Truncated tensor product of two elements given as lists of levels 0..depth: (A (x) B)_k = sum_{i+j=k} A_i (x) B_j."""
    return [sum(np.multiply.outer(A[i], B[k - i]) for i in range(k + 1)) for k in range(depth + 1)]


def tensor_exp(v: np.ndarray, depth: int) -> list:
    """exp of a vector v in the tensor algebra: levels v^{(x)k}/k!."""
    out, term = [np.array(1.0)], np.array(1.0)
    for k in range(1, depth + 1):
        term = np.multiply.outer(term, v) / k
        out.append(term)
    return out


def signature(path, depth: int = 3) -> list:
    """Signature levels 0..depth (list of arrays; level k has shape (d,)*k) of the piecewise-linear path through the given points, by Chen's identity."""
    x = _check_path(path)
    depth = _check_depth(depth)
    d = x.shape[1]
    S = [np.array(1.0)] + [np.zeros((d,) * k) for k in range(1, depth + 1)]
    for inc in np.diff(x, axis=0):
        S = tensor_mul(S, tensor_exp(inc, depth), depth)
    return S


def flatten(S: list) -> np.ndarray:
    """Levels 1..depth concatenated into one vector."""
    return np.concatenate([np.asarray(s).ravel() for s in S[1:]])


def tensor_log(S: list, depth: int) -> list:
    """log S = sum_{n>=1} (-1)^(n+1) (S - 1)^n / n in the truncated tensor algebra."""
    X = [np.zeros_like(S[0])] + [np.asarray(s) for s in S[1:]]
    out = [np.zeros_like(np.asarray(S[0], float))] + [np.zeros_like(np.asarray(s)) for s in S[1:]]
    power = X
    for n in range(1, depth + 1):
        out = [o + ((-1) ** (n + 1) / n) * p for o, p in zip(out, power)]
        power = tensor_mul(power, X, depth)
    return out


def tensor_exp_element(L: list, depth: int) -> list:
    """exp of a general element of the tensor algebra with zero level 0."""
    out = [np.array(1.0)] + [np.zeros_like(np.asarray(s)) for s in L[1:]]
    power = [np.array(1.0)] + [np.zeros_like(np.asarray(s)) for s in L[1:]]
    for n in range(1, depth + 1):
        power = [p / n for p in tensor_mul(power, L, depth)]
        out = [o + p for o, p in zip(out, power)]
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------ log-signature in the Lyndon basis
def lyndon_words(d: int, depth: int) -> list[tuple]:
    """All Lyndon words over {0..d-1} of length <= depth (Duval's algorithm), in lexicographic order of generation."""
    words, w = [], [-1]
    while w:
        w[-1] += 1
        words.append(tuple(w))
        m = len(w)
        while len(w) < depth:
            w.append(w[len(w) - m])
        while w and w[-1] == d - 1:
            w.pop()
    return [t for t in words if 1 <= len(t) <= depth]


def witt_dimension(d: int, n: int) -> int:
    """Dimension of the degree-n part of the free Lie algebra on d generators: (1/n) sum_{k | n} mu(k) d^(n/k)."""
    def mu(k):
        res, m, p = 1, k, 2
        while p * p <= m:
            if m % p == 0:
                m //= p
                if m % p == 0:
                    return 0
                res = -res
            p += 1
        return -res if m > 1 else res
    return sum(mu(k) * d ** (n // k) for k in range(1, n + 1) if n % k == 0) // n


def _is_lyndon(w: tuple) -> bool:
    return all(w < w[i:] for i in range(1, len(w))) if len(w) > 0 else False


def _bracket_basis(d: int, depth: int) -> tuple[list, list]:
    """Lie bracket basis P_w (as truncated tensors) for the Lyndon words w, by the standard factorisation w = u v (v the longest proper Lyndon suffix): P_w = [P_u, P_v]."""
    words = lyndon_words(d, depth)
    P: dict = {}

    def zero():
        return [np.zeros(())] + [np.zeros((d,) * k) for k in range(1, depth + 1)]

    for w in sorted(words, key=lambda t: (len(t), t)):
        if len(w) == 1:
            e = zero()
            v = np.zeros(d)
            v[w[0]] = 1.0
            e[1] = v
            P[w] = e
            continue
        for cut in range(1, len(w)):
            u, v = w[:cut], w[cut:]
            if _is_lyndon(v):
                break
        A, B = P[u], P[v]
        AB, BA = tensor_mul(A, B, depth), tensor_mul(B, A, depth)
        P[w] = [a - b for a, b in zip(AB, BA)]
    return words, [P[w] for w in words]


def log_signature(path, depth: int = 3) -> dict:
    """Log-signature of the path: its coordinates in the Lyndon-word bracket basis (``coordinates``, with the ``words``), the redundant tensor form and the residual of the basis fit (zero up to rounding, because log S is a Lie element)."""
    x = _check_path(path)
    depth = _check_depth(depth)
    d = x.shape[1]
    S = signature(x, depth)
    L = tensor_log(S, depth)
    words, basis = _bracket_basis(d, depth)
    M = np.stack([flatten(b) for b in basis], axis=1)
    y = flatten(L)
    coef = np.linalg.lstsq(M, y, rcond=None)[0]
    return {"coordinates": coef, "words": words, "tensor": L, "residual": float(np.linalg.norm(M @ coef - y)), "dimension": [witt_dimension(d, n) for n in range(1, depth + 1)]}


# ------------------------------------------------------------------------------------------------------------------------------------------ transforms
def lead_lag(x) -> np.ndarray:
    """Lead-lag transform of a series x_0..x_n (n+1 values, d columns): the piecewise-linear path of 2n+1 points in R^{2d} that moves first the lead copy and then the lag copy, columns (lead, lag)."""
    x = _check_path(x)
    n = len(x) - 1
    pts = []
    for i in range(n):
        pts.append(np.concatenate([x[i], x[i]]))
        pts.append(np.concatenate([x[i + 1], x[i]]))
    pts.append(np.concatenate([x[n], x[n]]))
    return np.array(pts)


def time_augment(t, x) -> np.ndarray:
    """Add the (strictly increasing) observation times as a channel in front: the path (t_i, x_i)."""
    t = np.asarray(t, float)
    x = _check_path(x)
    if t.shape != (len(x),) or np.any(np.diff(t) <= 0):
        raise ValueError("times must be strictly increasing, one per observation")
    return np.column_stack([t, x])


def levy_area(path2d, i: int = 0, j: int = 1) -> float:
    """Signed Levy area of two coordinates: (S^{ij} - S^{ji}) / 2 from the depth-2 signature."""
    S = signature(path2d, 2)
    return float(0.5 * (S[2][i, j] - S[2][j, i]))


def signature_features(values, times=None, depth: int = 3, lead_lag_transform: bool = False, time_channel: bool = True, base_point: bool = True) -> dict:
    """Signature features of an (irregularly sampled) multivariate series, with its piecewise-linear interpolation as the path.

    ``base_point`` prepends a zero point (so the starting level enters, since the signature is translation invariant), ``time_channel`` adds the times rescaled to [0,1] (so the signature depends on *when* observations
    were made: without it, the features are invariant to the sampling times), ``lead_lag_transform`` applies the lead-lag transform first (to capture quadratic variation). Returns the flat feature vector and its names.
    """
    x = _check_path(values)
    if times is not None:
        t = np.asarray(times, float)
        if t.shape != (len(x),) or np.any(np.diff(t) <= 0):
            raise ValueError("times must be strictly increasing, one per observation")
    else:
        t = np.arange(len(x), dtype=float)
    depth = _check_depth(depth)
    if base_point:
        x = np.vstack([np.zeros((1, x.shape[1])), x])
        t = np.concatenate([[t[0]], t])
        # the base point is reached "instantly": it shares the first observation time, which keeps the time channel strictly increasing in the augmented path below
    tt = (t - t[0]) / (t[-1] - t[0]) if t[-1] > t[0] else np.zeros_like(t)
    if lead_lag_transform:
        p = lead_lag(x)
        tt2 = np.interp(np.arange(len(p)) / 2.0, np.arange(len(tt)), tt)
        p = np.column_stack([tt2, p]) if time_channel else p
    else:
        p = np.column_stack([tt, x]) if time_channel else x
    S = signature(p, depth)
    d = p.shape[1]
    names = []
    for k in range(1, depth + 1):
        for idx in np.ndindex(*(d,) * k):
            names.append("S(" + ",".join(str(i) for i in idx) + ")")
    return {"features": flatten(S), "names": names, "dimension": d, "depth": depth}


# ------------------------------------------------------------------------------------------------------------------------------------------ kernels
def signature_kernel_truncated(x, y, depth: int = 6) -> float:
    """<S(x), S(y)> truncated at ``depth``, including level 0 (= 1): the truncated signature kernel (Kiraly and Oberhauser 2019)."""
    x, y = _check_path(x), _check_path(y)
    if x.shape[1] != y.shape[1]:
        raise ValueError("the two paths need the same number of coordinates")
    Sx, Sy = signature(x, depth), signature(y, depth)
    return float(1.0 + sum(np.sum(a * b) for a, b in zip(Sx[1:], Sy[1:])))


def signature_kernel_pde(x, y, refine: int = 4, order: int = 2) -> float:
    """The signature kernel k(T,T) as the solution of the Goursat PDE d^2 k / ds dt = <x'(s), y'(t)> k with k = 1 on the boundary (Salvi et al. 2021), by a finite-difference scheme on the grid obtained
    by cutting every linear segment into ``refine`` pieces. ``order`` 1: k_{i+1,j+1} = k_{i+1,j} + k_{i,j+1} - k_{ij} + a k_{ij}; ``order`` 2 adds the second-order corrections
    (k_{i+1,j} + k_{i,j+1})(1 + a/2 + a^2/12) - k_{ij}(1 - a^2/12), a = <dx_i, dy_j>. Converges to the exact value as ``refine`` grows (checked against the truncated sum in the tests)."""
    x, y = _check_path(x), _check_path(y)
    if x.shape[1] != y.shape[1] or refine < 1 or order not in (1, 2):
        raise ValueError("paths need the same coordinates; refine >= 1; order 1 or 2")
    dx = np.repeat(np.diff(x, axis=0) / refine, refine, axis=0)
    dy = np.repeat(np.diff(y, axis=0) / refine, refine, axis=0)
    if len(dx) * len(dy) > 250_000:
        raise ValueError("the refined grid has more than 250000 cells")
    A = dx @ dy.T
    n, m = A.shape
    k = np.ones((n + 1, m + 1))
    for i in range(n):
        for j in range(m):
            a = A[i, j]
            if order == 1:
                k[i + 1, j + 1] = k[i + 1, j] + k[i, j + 1] - k[i, j] + a * k[i, j]
            else:
                k[i + 1, j + 1] = (k[i + 1, j] + k[i, j + 1]) * (1 + a / 2 + a * a / 12) - k[i, j] * (1 - a * a / 12)
    return float(k[n, m])


def signature_kernel_gram(paths: list, depth: int = 5) -> np.ndarray:
    """Gram matrix of the truncated signature kernel (symmetric positive semi-definite by construction: an inner product of feature vectors)."""
    F = np.stack([np.concatenate([[1.0], flatten(signature(p, depth))]) for p in paths])
    return F @ F.T


# ------------------------------------------------------------------------------------------------------------------------------------------ regression on signatures
def ridge_fit(F: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (F - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * len(F) * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return np.concatenate([[y.mean()], w, mu, sd])


def ridge_predict(model: np.ndarray, F: np.ndarray) -> np.ndarray:
    p = F.shape[1]
    b, w, mu, sd = model[0], model[1:1 + p], model[1 + p:1 + 2 * p], model[1 + 2 * p:]
    return b + ((F - mu) / sd) @ w


def r_squared(y, pred) -> float:
    y, pred = np.asarray(y), np.asarray(pred)
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


@checked_counts(positive=('n_paths',), whole=('n_paths',))
def make_path_dataset(n_paths: int, length: int, target: str, seed: int = 0, dim: int = 2):
    """Synthetic random-walk paths and path-dependent targets (labelled synthetic wherever shown): ``levy_area`` of a 2-d walk, ``integral`` (the trapezoid integral of a 1-d walk against time), ``max`` (the running maximum
    of a 1-d walk, not linear in the signature), ``quadratic_variation`` (sum of squared increments)."""
    r = np.random.default_rng(seed)
    d = 2 if target == "levy_area" else 1
    steps = r.standard_normal((n_paths, length, d)) / np.sqrt(length)
    paths = np.concatenate([np.zeros((n_paths, 1, d)), np.cumsum(steps, axis=1)], axis=1)
    tgrid = np.linspace(0, 1, length + 1)
    if target == "levy_area":
        y = np.array([levy_area(p) for p in paths])
    elif target == "integral":
        y = np.trapezoid(paths[:, :, 0], tgrid, axis=1)
    elif target == "max":
        y = paths[:, :, 0].max(1)
    elif target == "quadratic_variation":
        y = (np.diff(paths[:, :, 0], axis=1) ** 2).sum(1)
    else:
        raise ValueError("target must be levy_area, integral, max or quadratic_variation")
    return paths, tgrid, y


def signature_regression(target: str = "levy_area", n_train: int = 400, n_test: int = 400, length: int = 30, depth: int = 3, seed: int = 0, lam_grid=(1e-6, 1e-4, 1e-2)) -> dict:
    """Ridge regression of a path-dependent target on signature features (time channel included), against a baseline that sees only the path's end point and a mean forecast. All data are synthetic."""
    paths, tgrid, y = make_path_dataset(n_train + n_test, length, target, seed)
    use_ll = target == "quadratic_variation"
    def feats(p):
        return signature_features(p, tgrid, depth, lead_lag_transform=use_ll, time_channel=True, base_point=False)["features"]
    F = np.stack([feats(p) for p in paths])
    Fe = np.column_stack([paths[:, -1, :], paths[:, -1, :] ** 2])
    tr, te = slice(0, n_train), slice(n_train, None)
    # choose the ridge penalty on the last quarter of the training rows
    cut = int(n_train * 0.75)
    best = min(lam_grid, key=lambda lam: np.mean((y[cut:n_train] - ridge_predict(ridge_fit(F[:cut], y[:cut], lam), F[cut:n_train])) ** 2))
    model = ridge_fit(F[tr], y[tr], best)
    base = ridge_fit(Fe[tr], y[tr], 1e-6)
    return {"r2_signature": r_squared(y[te], ridge_predict(model, F[te])), "r2_end_point": r_squared(y[te], ridge_predict(base, Fe[te])), "r2_mean_forecast": r_squared(y[te], np.full(n_test, y[tr].mean())),
            "n_features": int(F.shape[1]), "lambda": float(best), "target": target, "synthetic": True, "y_test": y[te], "pred_test": ridge_predict(model, F[te])}


# ------------------------------------------------------------------------------------------------------------------------------------------ controlled differential equations
def cde_solve(F, z0, X, substeps: int = 1):
    """Solve dz = F(z) dX for the piecewise-linear control X (shape (..., L, C)) by the explicit midpoint method on each segment, ``substeps`` steps per segment. F(z) returns (..., H, C). Works with numpy arrays and torch tensors."""
    z = z0
    for i in range(X.shape[-2] - 1):
        dX = (X[..., i + 1, :] - X[..., i, :]) / substeps
        for _ in range(substeps):
            k1 = (F(z) @ dX[..., None])[..., 0]
            k2 = (F(z + 0.5 * k1) @ dX[..., None])[..., 0]
            z = z + k2
    return z


try:                                                                              # PyTorch is optional: the neural CDE is offered only where it is installed
    import torch
    HAS_TORCH = True
except Exception:                                                                 # pragma: no cover
    torch, HAS_TORCH = None, False


def train_neural_cde(target: str = "max", n_train: int = 96, n_test: int = 128, length: int = 10, hidden: int = 8, epochs: int = 50, substeps: int = 1, seed: int = 0, lr: float = 0.03) -> dict:
    """Train a small neural controlled differential equation dz = f_theta(z) dX on synthetic paths (time-augmented, linearly interpolated), z_0 = g(X_0), prediction = linear read-out of z_T (Kidger et al. 2020).

    Full-batch Adam, seeded. Returns the training curve, test R^2 against a mean forecast and an end-point baseline. The data are synthetic; the point is that the model learns a path-dependent target a function of the end point cannot.
    """
    if not HAS_TORCH:
        raise ValueError("PyTorch is not installed: the neural controlled differential equation is unavailable")
    paths, tgrid, y = make_path_dataset(n_train + n_test, length, target, seed)
    X = np.concatenate([np.broadcast_to(tgrid[None, :, None], (len(paths), length + 1, 1)), paths], axis=2)
    Xt, yt = torch.tensor(X, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    torch.manual_seed(seed)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)                                                       # tiny matrices: threading only adds overhead (and contention with the web server)
    C = Xt.shape[2]

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.init = torch.nn.Linear(C, hidden).double()
            self.f1 = torch.nn.Linear(hidden, 24).double()
            self.f2 = torch.nn.Linear(24, hidden * C).double()
            self.out = torch.nn.Linear(hidden, 1).double()

        def field(self, z):
            return torch.tanh(self.f2(torch.tanh(self.f1(z)))).reshape(*z.shape[:-1], hidden, C)

        def forward(self, X):
            z0 = self.init(X[:, 0, :])
            return self.out(cde_solve(self.field, z0, X, substeps))[:, 0]

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ys = (yt - yt[:n_train].mean()) / yt[:n_train].std()
    curve = []
    for ep in range(epochs):
        opt.zero_grad()
        loss = torch.mean((net(Xt[:n_train]) - ys[:n_train]) ** 2)
        loss.backward()
        opt.step()
        curve.append(float(loss.detach()))
    with torch.no_grad():
        pred = net(Xt[n_train:]).numpy() * float(yt[:n_train].std()) + float(yt[:n_train].mean())
    torch.set_num_threads(threads)
    Fe = np.column_stack([paths[:, -1, :], paths[:, -1, :] ** 2])
    base = ridge_fit(Fe[:n_train], y[:n_train], 1e-6)
    return {"r2_neural_cde": r_squared(y[n_train:], pred), "r2_end_point": r_squared(y[n_train:], ridge_predict(base, Fe[n_train:])), "r2_mean_forecast": r_squared(y[n_train:], np.full(n_test, y[:n_train].mean())),
            "training_loss": curve, "target": target, "synthetic": True, "parameters": int(sum(p.numel() for p in net.parameters())), "seed": seed}


# ------------------------------------------------------------------------------------------------------------------------------------------ rough volatility
def fbm_cholesky(H: float, n: int, T: float = 1.0, seed: int = 0, n_paths: int = 1) -> np.ndarray:
    """Exact simulation of fractional Brownian motion on n equally spaced points of (0, T] (B_0 = 0 prepended) by Cholesky factorisation of Cov(B_s, B_t) = (s^2H + t^2H - |t-s|^2H)/2. Shape (n_paths, n+1). n <= 1500."""
    if not 0 < H < 1 or not 2 <= n <= 1500 or not 1 <= n_paths <= 500:
        raise ValueError("H in (0,1), 2 <= n <= 1500, 1 <= n_paths <= 500")
    t = np.arange(1, n + 1) * T / n
    cov = 0.5 * (t[:, None] ** (2 * H) + t[None] ** (2 * H) - np.abs(t[:, None] - t[None]) ** (2 * H))
    Lc = np.linalg.cholesky(cov + 1e-14 * np.eye(n))
    z = np.random.default_rng(seed).standard_normal((n, n_paths))
    return np.concatenate([np.zeros((n_paths, 1)), (Lc @ z).T], axis=1)


def hurst_scaling(x, q: float = 2.0, max_lag: int = 20) -> dict:
    """Hurst exponent from the scaling of increments, E|x_{t+D} - x_t|^q ~ D^(qH): the slope of log m(q, D) on log D over D = 1..max_lag, divided by q (the method of Gatheral, Jaisson and Rosenbaum 2018 applied to a log-volatility proxy)."""
    x = np.asarray(x, float)
    if x.ndim != 1 or len(x) < 5 * max_lag or not np.all(np.isfinite(x)) or q <= 0:
        raise ValueError("x must be a finite one-dimensional series of at least 5 x max_lag points, q > 0")
    lags = np.arange(1, max_lag + 1)
    m = np.array([np.mean(np.abs(x[l:] - x[:-l]) ** q) for l in lags])
    slope, intercept = np.polyfit(np.log(lags), np.log(m), 1)
    return {"H": float(slope / q), "lags": lags, "log_moment": np.log(m), "slope": float(slope), "intercept": float(intercept)}
