"""Hawkes processes: model, exact likelihood with analytic gradient, estimation and stability diagnostics.

**Model (all components i = 1..D, counting processes N_i with conditional intensity)**

    lambda_i(t) = b_i(t) + sum_j sum_{s in N_j, s < t}  alpha_ij^{z(t)}  w_j(m_s)  g_ij(t - s)

* ``g_ij`` is a probability density on (0, inf) (the *normalised* kernel), so ``alpha_ij`` is the **branching coefficient**: the expected number of direct offspring of type ``i`` of one type-``j`` event
  (times the mark weight).  The matrix ``Phi = (alpha_ij E[w_j])`` is the *kernel-integral matrix*; its spectral radius is the **branching ratio** and the process is stationary iff it is below 1
  (Hawkes 1971; Bacry, Mastromatteo & Muzy 2015).  The stationary mean intensity solves ``lambda = (I - Phi)^{-1} mu``.
* Exponential kernel ``g(t) = beta exp(-beta t)`` (per-pair ``beta_ij``): the intensity obeys a Markovian recursion, so the log-likelihood and its gradient cost O(n) per pair (Ozaki 1979).  Here the
  recursion is *vectorised* (block cumulative sums with exact rescaling, see :class:`_Decay`); :func:`loglik_exp_recursive` is the plain sequential recursion kept as an independent implementation,
  and the tests compare both with the brute-force O(n^2) double sum.
* Power-law kernel ``g(t) = (eta-1) c^(eta-1) (t + c)^(-eta)`` (a shifted Pareto/Lomax density, ``eta > 1``): not Markovian, so the likelihood is O(n * m) where ``m`` is the number of past events inside
  an optional truncation window ``H`` (``H = inf`` is exact O(n^2)).  With truncation the kernel is ``g(t) 1[t <= H]`` and the branching coefficient is ``alpha * G(H)``.  ``eta, c`` are shared by all
  pairs.  For ``eta <= 2`` the kernel has an infinite mean (long memory); near ``eta = 1`` estimation is poorly conditioned.
* **Marked** Hawkes: ``w_j(m) = (m / m_ref_j)^gamma_j`` with ``m_ref_j`` the sample mean mark of type ``j`` (so ``gamma = 0`` is the unmarked model); marks are assumed independent of the past given the type.
* **State-dependent** Hawkes: an observable piecewise-constant state ``z(t) in {0..Z-1}`` selects the baseline ``mu^{z}`` and the branching matrix ``alpha^{z}`` in force when the intensity is evaluated
  (the state at the time of the *offspring* event).  State must be known at time t (point-in-time).  Stability of a switching system is not implied by each regime's radius being below 1;
  the occupancy-weighted matrix and every regime's radius are reported.
* **Common-factor (Cox-immigration) baseline**: ``b_i(t) = mu_i^{z(t)} exp(kappa_i . x(t))`` with ``x(t)`` an *observable* piecewise-constant exogenous factor (K columns) shared by all components.
  If common information shocks drive several components, omitting ``x`` makes a plain Hawkes fit attribute the co-movement to cross-excitation; including it removes that (see
  :mod:`src.microstructure.hawkes_diag`).  A latent common factor that is *not* observed is not identified from second-order information (Jung & Lee 2026).
* **Cox benchmark**: the same model with ``alpha = 0`` (inhomogeneous Poisson with a factor-driven baseline).

**Likelihood.**  ``ell = sum_i [ sum_k log lambda_i(t_k^i) - int_{t0}^T lambda_i(t) dt ]`` (events before ``t0`` only act as history; ``t0 = 0`` assumes an empty history).  The compensator uses
``int_a^b sum_{s<t} w g(t-s) dt = Phi(b) - Phi(a)`` with ``Phi(x) = sum_{s<=x} w G(x-s)``, ``G`` the kernel's integral, so the same code serves every kernel.  Simultaneous events (ties) do not
excite each other (strictly-before convention).

**Not claimed.**  Nothing here is calibrated to a market: event-level data (timestamped trades/quotes/book messages) are required for that, and none ships with the platform.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import optimize

from ..utils.threads import serial_blas

EXP_MAX = 300.0                                    # largest exponent used in a block's rescaling (e^300 ~ 2e130 is far inside double precision)


# ============================================================================================================================================== data containers
@dataclass
class EventData:
    """Event times of ``D`` components on ``[0, T]`` (history before 0 is taken to be empty), optional positive marks, and the provenance label of the events (``simulated`` or ``user_file``)."""

    times: list
    T: float
    marks: list | None = None
    names: list | None = None
    source: str = "simulated"

    def __post_init__(self):
        self.times = [np.asarray(t, dtype=float).ravel() for t in self.times]
        if not self.times:
            raise ValueError("at least one component is needed")
        self.T = float(self.T)
        if not np.isfinite(self.T) or self.T <= 0:
            raise ValueError("T must be positive and finite")
        for i, t in enumerate(self.times):
            if len(t) and (not np.all(np.isfinite(t)) or t.min() < 0 or t.max() > self.T):
                raise ValueError(f"component {i}: event times must be finite and lie in [0, T]")
            if len(t) > 1 and np.any(np.diff(t) < 0):
                raise ValueError(f"component {i}: event times must be sorted")
        if self.marks is not None:
            self.marks = [np.asarray(m, dtype=float).ravel() for m in self.marks]
            if len(self.marks) != len(self.times) or any(len(m) != len(t) for m, t in zip(self.marks, self.times)):
                raise ValueError("marks must align with the event times component by component")
            if any(len(m) and (not np.all(np.isfinite(m)) or m.min() <= 0) for m in self.marks):
                raise ValueError("marks must be positive and finite (for example trade sizes)")
        self.names = list(self.names) if self.names is not None else [f"type{i}" for i in range(len(self.times))]
        if len(self.names) != len(self.times):
            raise ValueError("names must have one entry per component")

    @property
    def D(self) -> int:
        return len(self.times)

    @property
    def counts(self) -> np.ndarray:
        return np.array([len(t) for t in self.times])

    @property
    def n(self) -> int:
        return int(self.counts.sum())

    @classmethod
    def from_stream(cls, times, types, T: float, D: int | None = None, marks=None, names=None, source: str = "simulated") -> "EventData":
        """From one time-ordered stream: ``types[k]`` in ``0..D-1`` is the component of the event at ``times[k]`` (a stable sort by time is applied; ties keep their order)."""
        t, ty = np.asarray(times, float).ravel(), np.asarray(types).ravel()
        if len(t) != len(ty):
            raise ValueError("times and types must have the same length")
        if len(ty) and (ty.min() < 0 or not np.all(ty == np.round(ty))):
            raise ValueError("types must be non-negative integers")
        D = int(D if D is not None else (ty.max() + 1 if len(ty) else 1))
        if len(ty) and ty.max() >= D:
            raise ValueError("a type exceeds D - 1")
        order = np.argsort(t, kind="stable")
        t, ty = t[order], ty[order].astype(int)
        mk = None if marks is None else np.asarray(marks, float).ravel()[order]
        return cls([t[ty == i] for i in range(D)], T, None if mk is None else [mk[ty == i] for i in range(D)], names, source)

    def stream(self):
        """``(times, types, marks)`` of all events merged in time order (stable)."""
        t = np.concatenate(self.times) if self.n else np.zeros(0)
        ty = np.concatenate([np.full(len(x), i) for i, x in enumerate(self.times)]) if self.n else np.zeros(0, int)
        mk = np.concatenate(self.marks) if self.marks is not None and self.n else None
        o = np.argsort(t, kind="stable")
        return t[o], ty[o], (None if mk is None else mk[o])

    def truncate(self, t_end: float) -> "EventData":
        """Only the events at or before ``t_end`` (the past as known at ``t_end``)."""
        k = [int(np.searchsorted(t, t_end, side="right")) for t in self.times]
        return EventData([t[:n] for t, n in zip(self.times, k)], float(t_end), None if self.marks is None else [m[:n] for m, n in zip(self.marks, k)], self.names, self.source)


@dataclass
class Covariates:
    """Observable piecewise-constant inputs on ``[0, T]``: ``edges`` (P+1 increasing, first 0 and last T), the integer ``state`` of every piece and the ``factors`` (P x K) of every piece.
    Both must be known at the time they apply (point-in-time); they are not estimated here."""

    edges: np.ndarray
    state: np.ndarray
    factors: np.ndarray

    def __post_init__(self):
        self.edges = np.asarray(self.edges, float).ravel()
        P = len(self.edges) - 1
        self.state = np.asarray(self.state, int).ravel() if np.size(self.state) else np.zeros(P, int)
        f = np.asarray(self.factors, float)
        self.factors = f.reshape(P, -1) if f.size else np.zeros((P, 0))
        if P < 1 or np.any(np.diff(self.edges) <= 0) or not np.all(np.isfinite(self.edges)):
            raise ValueError("edges must be finite, increasing, with at least one piece")
        if len(self.state) != P or self.factors.shape[0] != P:
            raise ValueError("state and factors need one row per piece")
        if self.state.min() < 0:
            raise ValueError("state labels are 0, 1, ..., Z-1")
        if not np.all(np.isfinite(self.factors)):
            raise ValueError("factors must be finite")

    @property
    def Z(self) -> int:
        return int(self.state.max()) + 1

    @property
    def K(self) -> int:
        return self.factors.shape[1]

    @property
    def P(self) -> int:
        return len(self.state)

    def at(self, q) -> np.ndarray:
        """Piece in force at each time ``q``.  Pieces are **left-open, right-closed** ``(edges[p], edges[p+1]]``, so the value in force *at* a change time is the one before the change: a covariate that
        jumps at an event (a queue size) is seen by that event as it was just before it (predictable).  Times beyond the last edge use the last piece, times at or before 0 the first."""
        return np.clip(np.searchsorted(self.edges, np.asarray(q, float), side="left") - 1, 0, self.P - 1)

    def truncate(self, t_end: float) -> "Covariates":
        """The pieces on ``[0, t_end]`` (the last piece is cut at ``t_end``)."""
        k = int(np.searchsorted(self.edges, t_end, side="left"))
        k = min(max(k, 1), self.P)
        e = np.r_[self.edges[:k], t_end]
        return Covariates(e, self.state[:k], self.factors[:k])

    def occupancy(self) -> np.ndarray:
        d = np.diff(self.edges)
        return np.bincount(self.state, weights=d, minlength=self.Z) / d.sum()


def make_covariates(T: float, state_edges=None, state_values=None, factor_edges=None, factor_values=None) -> Covariates:
    """Merge a piecewise-constant state (``state_values[p]`` on ``[state_edges[p], state_edges[p+1])``) and a piecewise-constant factor matrix on their own grids into one :class:`Covariates`."""
    se = np.array([0.0, T]) if state_edges is None else np.asarray(state_edges, float)
    sv = np.zeros(len(se) - 1, int) if state_values is None else np.asarray(state_values, int)
    fe = np.array([0.0, T]) if factor_edges is None else np.asarray(factor_edges, float)
    fv = np.zeros((len(fe) - 1, 0)) if factor_values is None else np.asarray(factor_values, float).reshape(len(fe) - 1, -1)
    for e in (se, fe):
        if abs(e[0]) > 1e-12 or abs(e[-1] - T) > 1e-9 * max(1.0, T) or np.any(np.diff(e) <= 0):
            raise ValueError("a grid must start at 0, end at T and be increasing")
        if len(e) < 2:
            raise ValueError("a grid needs at least one piece")
    if len(sv) != len(se) - 1:
        raise ValueError("state_values needs one value per state piece")
    edges = np.unique(np.concatenate([se, fe]))
    mid = 0.5 * (edges[:-1] + edges[1:])
    ps = np.clip(np.searchsorted(se, mid, side="left") - 1, 0, len(sv) - 1)
    pf = np.clip(np.searchsorted(fe, mid, side="left") - 1, 0, len(fe) - 2)
    return Covariates(edges, sv[ps], fv[pf])


def _trivial_cov(T: float) -> Covariates:
    return Covariates(np.array([0.0, T]), np.zeros(1, int), np.zeros((1, 0)))


# ============================================================================================================================================== parameters
@dataclass
class HawkesParams:
    """``mu`` (Z x D), ``alpha`` (Z x D x D; ``alpha[z, i, j]`` is the effect of a ``j`` event on ``i``), ``beta`` (D x D decay rates, exponential kernel), ``kappa`` (D x K factor loadings),
    ``gamma`` (D mark exponents by source type), ``mark_ref`` (D normalising marks), and for the power-law kernel ``eta``, ``c`` and the truncation ``H``."""

    mu: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    kappa: np.ndarray = None
    gamma: np.ndarray = None
    mark_ref: np.ndarray = None
    kernel: str = "exp"
    eta: float = 2.5
    c: float = 1.0
    H: float = math.inf

    def __post_init__(self):
        self.mu = np.atleast_2d(np.asarray(self.mu, float))
        Z, D = self.mu.shape
        a = np.asarray(self.alpha, float)
        self.alpha = a.reshape(Z, D, D) if a.size == Z * D * D else np.broadcast_to(a.reshape(D, D), (Z, D, D)).copy()
        b = np.asarray(self.beta, float)
        self.beta = np.full((D, D), float(b)) if b.ndim == 0 else (np.tile(b.reshape(1, D), (D, 1)) if b.shape == (D,) else b.reshape(D, D).copy())
        self.kappa = np.zeros((D, 0)) if self.kappa is None else np.asarray(self.kappa, float).reshape(D, -1)
        self.gamma = np.zeros(D) if self.gamma is None else np.asarray(self.gamma, float).ravel()
        self.mark_ref = np.ones(D) if self.mark_ref is None else np.asarray(self.mark_ref, float).ravel()
        if self.kernel not in ("exp", "power"):
            raise ValueError("kernel must be 'exp' or 'power'")
        if np.any(self.mu <= 0) or np.any(self.alpha < 0):
            raise ValueError("mu must be positive and alpha non-negative (excitatory)")
        if self.kernel == "exp" and np.any(self.beta <= 0):
            raise ValueError("beta must be positive")
        if self.kernel == "power" and (self.eta <= 1 or self.c <= 0 or self.H <= 0):
            raise ValueError("the power-law kernel needs eta > 1, c > 0, H > 0")
        if len(self.gamma) != D or len(self.mark_ref) != D:
            raise ValueError("gamma and mark_ref need one entry per component")

    @property
    def Z(self) -> int:
        return self.mu.shape[0]

    @property
    def D(self) -> int:
        return self.mu.shape[1]

    @property
    def K(self) -> int:
        return self.kappa.shape[1]

    @property
    def nk(self) -> int:
        return 1 if self.kernel == "exp" else 2

    def kp(self) -> np.ndarray:
        """Kernel parameters per pair, shape (D, D, nk)."""
        D = self.D
        if self.kernel == "exp":
            return self.beta[:, :, None].copy()
        return np.broadcast_to(np.array([self.eta, self.c]), (D, D, 2)).copy()

    def copy(self, **kw) -> "HawkesParams":
        return replace(self, **{**dict(mu=self.mu.copy(), alpha=self.alpha.copy(), beta=self.beta.copy(), kappa=self.kappa.copy(), gamma=self.gamma.copy(), mark_ref=self.mark_ref.copy()), **kw})

    @classmethod
    def simple(cls, mu, alpha, beta, **kw) -> "HawkesParams":
        """Single-state, unmarked, factor-free parameters from ``mu`` (D), ``alpha`` (D x D or scalar), ``beta`` (scalar, D or D x D)."""
        mu = np.atleast_1d(np.asarray(mu, float))
        D = len(mu)
        return cls(mu.reshape(1, D), np.asarray(alpha, float).reshape(1, D, D) if np.size(alpha) == D * D else np.full((1, D, D), float(alpha)) if np.size(alpha) == 1 else np.asarray(alpha), beta, **kw)


def mark_weights(data: EventData, p: HawkesParams):
    """Per source type: ``(w, dw)`` with ``w = (m / m_ref)^gamma`` and ``dw = w ln(m / m_ref)`` (``dw`` is the derivative in gamma); unmarked data give ``w = 1``."""
    out = []
    for j in range(data.D):
        n = len(data.times[j])
        if data.marks is None or n == 0:
            out.append((np.ones(n), np.zeros(n)))
        else:
            lm = np.log(data.marks[j] / p.mark_ref[j])
            w = np.exp(p.gamma[j] * lm)
            out.append((w, w * lm))
    return out


def default_mark_ref(data: EventData) -> np.ndarray:
    """Sample mean mark of each type (1 where a type has no events or the data are unmarked)."""
    if data.marks is None:
        return np.ones(data.D)
    return np.array([float(m.mean()) if len(m) else 1.0 for m in data.marks])


def kernel_integral(p: HawkesParams) -> np.ndarray:
    """Total mass of one kernel (the factor multiplying ``alpha``): 1, or ``G(H)`` for a truncated power law."""
    if p.kernel == "exp" or not math.isfinite(p.H):
        return 1.0
    return 1.0 - (p.c / (p.H + p.c)) ** (p.eta - 1.0)


def branching_matrix(p: HawkesParams, data: EventData | None = None, state: int | None = None, occupancy: np.ndarray | None = None, mean_weights=None) -> np.ndarray:
    """Kernel-integral matrix ``Phi_ij = alpha_ij E[w_j] G(H)``: for state ``z`` its own ``alpha[z]``; ``state=None`` uses the ``occupancy``-weighted average of the states (uniform if not given).
    ``E[w_j]`` is the sample mean of the mark weights of type ``j`` (1 when unmarked); ``mean_weights`` (D values) overrides it with the *theoretical* mean weight of the mark distribution, which is what a
    simulated scenario with known marks needs (``data`` is then not used for it)."""
    ew = np.ones(p.D)
    if mean_weights is not None:
        ew = np.asarray(mean_weights, float).reshape(p.D)
    elif data is not None and data.marks is not None:
        ew = np.array([float(w.mean()) if len(w) else 1.0 for w, _ in mark_weights(data, p)])
    if state is not None:
        a = p.alpha[state]
    else:
        occ = np.full(p.Z, 1.0 / p.Z) if occupancy is None else np.asarray(occupancy, float)
        a = np.tensordot(occ, p.alpha, axes=(0, 0))
    return a * ew[None, :] * kernel_integral(p)


def spectral_radius(M: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(np.atleast_2d(M)))))


def stability_report(p: HawkesParams, data: EventData | None = None, cov: Covariates | None = None, margin: float = 0.05, mean_weights=None) -> dict:
    """Branching ratio (spectral radius of Phi), per-state radii, the verdict, the implied stationary mean intensity ``(I - Phi)^{-1} mu`` and the distance to criticality.

    For a single state the process is stationary iff the radius is below 1; for several states the occupancy-weighted matrix is reported with each state's radius: a switching system can be unstable
    even if each radius is below 1 (and stable if one is above), so the verdict is only a screen.  ``margin`` flags near-criticality (radius above ``1 - margin``), where estimates are fragile and the
    sampling variability of the radius is large."""
    occ = cov.occupancy() if cov is not None and cov.Z == p.Z else np.full(p.Z, 1.0 / p.Z)
    Phi = branching_matrix(p, data, None, occ, mean_weights)
    rho = spectral_radius(Phi)
    per_state = [spectral_radius(branching_matrix(p, data, z, None, mean_weights)) for z in range(p.Z)]
    base = np.tensordot(occ, p.mu, axes=(0, 0))
    out = {"branching_ratio": rho, "per_state_branching_ratio": per_state, "occupancy": occ.tolist(), "stable": bool(rho < 1.0 and max(per_state) < 1.0 + 1e-12),
           "near_critical": bool(rho > 1.0 - margin), "kernel_integral_matrix": Phi.tolist(), "mean_baseline": base.tolist(), "distance_to_criticality": 1.0 - rho,
           "notes": []}
    if rho < 1.0:
        out["stationary_mean_intensity"] = np.linalg.solve(np.eye(p.D) - Phi, base).tolist()
        if p.K:
            out["notes"].append("with a factor the mean baseline is taken at its average over the occupancy only if the factor has mean zero; use mean_intensity_of_fit for the in-sample average")
    else:
        out["stationary_mean_intensity"] = None
        out["notes"].append("radius >= 1: no stationary version exists; the intensity explodes")
    if p.Z > 1:
        out["notes"].append("several states: a switching system is not guaranteed stable by each state's radius; see the docstring")
    if p.kernel == "power" and p.eta <= 2.0:
        out["notes"].append("power-law exponent eta <= 2: infinite-mean kernel (long memory); finite-sample behaviour near criticality is slow")
    if rho > 1.0 - margin:
        out["notes"].append("near-critical branching ratio: estimates of alpha and beta are strongly correlated and the radius is imprecise")
    if p.D > 1 and p.kernel == "exp":
        out["notes"].append("self-excitation = diagonal of Phi; cross-excitation = off-diagonal")
    return out


# ============================================================================================================================================== exponential kernel sums
class _Decay:
    """Exact vectorised evaluation of ``R(x) = sum_{s <= x} w e^{-beta (x - s)}`` and ``B(x) = sum_{s <= x} w (x - s) e^{-beta (x - s)}`` for sorted source times ``s`` and several weight columns.

    The sequential recursion ``S_l = w_l + e^{-beta d_l} S_{l-1}`` is evaluated by blocks: inside a block of time-span at most ``300/beta`` the sums are cumulative sums of ``w e^{beta u}`` rescaled by
    ``e^{-beta u}`` (no overflow), and the block's last value is carried forward exactly.  Cost O(n) per call, independent of ``beta``."""

    def __init__(self, s: np.ndarray, W: np.ndarray, beta: float, want_B: bool = False):
        self.s, self.beta, self.want_B = s, float(beta), want_B
        n, m = W.shape
        S = np.empty((n, m))
        Tt = np.empty((n, m)) if want_B else None
        w0 = EXP_MAX / self.beta
        carry_S = np.zeros(m)
        carry_T = np.zeros(m)
        s_prev = None
        start = 0
        while start < n:
            end = max(int(np.searchsorted(s, s[start] + w0, side="right")), start + 1)
            u = s[start:end] - s[start]
            we = W[start:end] * np.exp(self.beta * u)[:, None]
            dec = np.exp(-self.beta * u)[:, None]
            P0 = np.cumsum(we, axis=0)
            Sl = dec * P0
            if want_B:
                P1 = np.cumsum(we * u[:, None], axis=0)
                Tl = dec * (u[:, None] * P0 - P1)
            if s_prev is not None:
                d = s[start:end] - s_prev
                f = np.exp(-self.beta * d)[:, None]
                if want_B:
                    Tl = Tl + f * (carry_T + d[:, None] * carry_S)
                Sl = Sl + f * carry_S
            S[start:end] = Sl
            carry_S = Sl[-1]
            if want_B:
                Tt[start:end] = Tl
                carry_T = Tl[-1]
            s_prev = s[end - 1]
            start = end
        self.S, self.T = S, Tt
        self.cumW = np.vstack([np.zeros((1, m)), np.cumsum(W, axis=0)])

    def at(self, q: np.ndarray, strict: bool):
        """``(R, B, Wcum)`` at times ``q``: sources ``< q`` if ``strict`` else ``<= q``."""
        q = np.asarray(q, float)
        k = np.searchsorted(self.s, q, side="left" if strict else "right")
        m = self.S.shape[1]
        idx = np.maximum(k - 1, 0)
        valid = (k > 0)[:, None]
        if len(self.s) == 0:
            z = np.zeros((len(q), m))
            return z, (z if self.want_B else None), z
        dt = np.where(k > 0, q - self.s[idx], 0.0)
        f = np.exp(-self.beta * dt)[:, None]
        R = np.where(valid, f * self.S[idx], 0.0)
        B = np.where(valid, f * (self.T[idx] + dt[:, None] * self.S[idx]), 0.0) if self.want_B else None
        return R, B, self.cumW[k]


class _ExpPair:
    """Source ``j`` seen through a ``beta`` exponential kernel: intensity factors and the integral ``Phi``, with derivatives (beta, gamma)."""

    nk = 1

    def __init__(self, s, w, dw, beta, want_grad):
        self.beta, self.want_grad = beta, want_grad
        W = np.column_stack([w, dw]) if want_grad else w[:, None]
        self.dec = _Decay(s, W, beta, want_B=want_grad)

    def intensity(self, q):
        R, B, _ = self.dec.at(q, True)
        b = self.beta
        f = b * R[:, 0]
        if not self.want_grad:
            return f, None, None
        return f, [R[:, 0] - b * B[:, 0]], b * R[:, 1]

    def Phi(self, x):
        R, B, Wc = self.dec.at(x, False)
        P = Wc[:, 0] - R[:, 0]
        if not self.want_grad:
            return P, None, None
        return P, [B[:, 0]], Wc[:, 1] - R[:, 1]


def _pl_g(u, eta, c):
    g = (eta - 1.0) * c ** (eta - 1.0) * (u + c) ** (-eta)
    return g, g * (1.0 / (eta - 1.0) + np.log(c) - np.log(u + c)), g * ((eta - 1.0) / c - eta / (u + c))


def _pl_G(u, eta, c):
    r = (c / (u + c)) ** (eta - 1.0)
    return 1.0 - r, r * np.log((u + c) / c), -(eta - 1.0) * c ** (eta - 2.0) * u * (u + c) ** (-eta)


class _PowerPair:
    """Source ``j`` through the (optionally truncated) power-law kernel; O(pairs) with chunking."""

    nk = 2
    MAX_PAIRS = 1_500_000

    def __init__(self, s, w, dw, eta, c, H, want_grad):
        self.s, self.w, self.dw, self.eta, self.c, self.H, self.want_grad = s, w, dw, eta, c, H, want_grad
        self.cw, self.cdw = np.r_[0.0, np.cumsum(w)], np.r_[0.0, np.cumsum(dw)]

    def _windows(self, q, strict, lo_from_H=True):
        hi = np.searchsorted(self.s, q, side="left" if strict else "right")
        lo = np.searchsorted(self.s, q - self.H, side="left") if (lo_from_H and math.isfinite(self.H)) else np.zeros(len(q), int)
        return np.minimum(lo, hi), hi

    def _chunks(self, lo, hi):
        counts = hi - lo
        cum = np.cumsum(counts)
        n, start = len(counts), 0
        while start < n:
            base = cum[start - 1] if start else 0
            end = max(int(np.searchsorted(cum, base + self.MAX_PAIRS, side="right")), start + 1)
            yield start, min(end, n)
            start = min(end, n)

    def _pairs(self, q, lo, hi, a, b):
        reps = hi[a:b] - lo[a:b]
        tot = int(reps.sum())
        qi = np.repeat(np.arange(a, b), reps)
        first = np.cumsum(reps) - reps
        idx = np.repeat(lo[a:b], reps) + np.arange(tot) - np.repeat(first, reps)
        return qi, idx, q[qi] - self.s[idx]

    def intensity(self, q):
        q = np.asarray(q, float)
        lo, hi = self._windows(q, True)
        n = len(q)
        f, fe, fc, fg = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        for a, b in self._chunks(lo, hi):
            qi, idx, u = self._pairs(q, lo, hi, a, b)
            if len(u) == 0:
                continue
            keep = (u > 0) & (u <= self.H)                                               # strict past only; the truncation window
            qi, idx, u = qi[keep], idx[keep], u[keep]
            g, ge, gc = _pl_g(u, self.eta, self.c)
            loc = qi - a
            w = self.w[idx]
            f[a:b] += np.bincount(loc, w * g, b - a)
            if self.want_grad:
                fe[a:b] += np.bincount(loc, w * ge, b - a)
                fc[a:b] += np.bincount(loc, w * gc, b - a)
                fg[a:b] += np.bincount(loc, self.dw[idx] * g, b - a)
        return f, ([fe, fc] if self.want_grad else None), (fg if self.want_grad else None)

    def Phi(self, x):
        x = np.asarray(x, float)
        lo, hi = self._windows(x, False)
        n = len(x)
        far = lo                                                                         # sources older than the window contribute w G(H)
        if math.isfinite(self.H):
            GH, GHe, GHc = (float(v) for v in _pl_G(self.H, self.eta, self.c))
        else:
            GH = GHe = GHc = 0.0
        P = self.cw[far] * GH
        Pe = self.cw[far] * GHe
        Pc = self.cw[far] * GHc
        Pg = self.cdw[far] * GH
        for a, b in self._chunks(lo, hi):
            qi, idx, u = self._pairs(x, lo, hi, a, b)
            if len(u) == 0:
                continue
            uu = np.minimum(u, self.H)
            G, Ge, Gc = _pl_G(uu, self.eta, self.c)
            loc = qi - a
            w = self.w[idx]
            P[a:b] += np.bincount(loc, w * G, b - a)
            if self.want_grad:
                Pe[a:b] += np.bincount(loc, w * Ge, b - a)
                Pc[a:b] += np.bincount(loc, w * Gc, b - a)
                Pg[a:b] += np.bincount(loc, self.dw[idx] * G, b - a)
        return P, ([Pe, Pc] if self.want_grad else None), (Pg if self.want_grad else None)


def _make_pair(p: HawkesParams, i: int, j: int, s, w, dw, want_grad, cache):
    if p.kernel == "exp":
        key = (j, float(p.beta[i, j]))
        if key not in cache:
            cache[key] = _ExpPair(s, w, dw, p.beta[i, j], want_grad)
        return cache[key]
    if ("power", j) not in cache:
        cache[("power", j)] = _PowerPair(s, w, dw, p.eta, p.c, p.H, want_grad)
    return cache[("power", j)]


# ============================================================================================================================================== likelihood
def _window_cov(data: EventData, cov: Covariates | None, p: HawkesParams) -> Covariates:
    cov = cov if cov is not None else _trivial_cov(data.T)
    if abs(cov.edges[-1] - data.T) > 1e-6 * max(1.0, data.T) or abs(cov.edges[0]) > 1e-9:
        raise ValueError("covariates must span exactly [0, T]")
    if cov.Z > p.Z:
        raise ValueError(f"the covariates have {cov.Z} states but the parameters only {p.Z}")
    if cov.K != p.K:
        raise ValueError(f"the covariates have {cov.K} factor column(s) but the parameters have {p.K}")
    return cov


def loglik(data: EventData, p: HawkesParams, cov: Covariates | None = None, t_start: float = 0.0, grad: bool = False):
    """Log-likelihood of the events in ``[t_start, T]`` given the history before ``t_start`` (and, with ``grad=True``, a dict of analytic gradients ``mu, alpha, kernel (D,D,nk), kappa, gamma``).

    ``t_start > 0`` gives the *conditional* (out-of-sample, predictive) log-likelihood used to score forecasts; the covariates must be point-in-time."""
    if data.D != p.D:
        raise ValueError(f"data have {data.D} components, parameters {p.D}")
    if not 0.0 <= t_start < data.T:
        raise ValueError("t_start must lie in [0, T)")
    cov = _window_cov(data, cov, p)
    D, Z, K, P = p.D, p.Z, p.K, cov.P
    if p.kernel == "power" and (Z > 1 or cov.Z > 1):
        raise ValueError("the power-law kernel is implemented for a single state (Z = 1)")
    wts = mark_weights(data, p)
    Ec = np.clip(cov.edges, t_start, data.T)
    dl = np.diff(Ec)
    zp = cov.state
    Xp = cov.factors
    ex_p = np.exp(Xp @ p.kappa.T) if K else np.ones((P, D))                              # (P, D) exp(kappa_i . x_p)
    base_p = p.mu[zp, :] * ex_p                                                           # baseline of every piece and component
    ll = 0.0
    g = None
    if grad:
        g = {"mu": np.zeros((Z, D)), "alpha": np.zeros((Z, D, D)), "kernel": np.zeros((D, D, p.nk)), "kappa": np.zeros((D, K)), "gamma": np.zeros(D)}
    cache: dict = {}
    pairs = [[_make_pair(p, i, j, data.times[j], wts[j][0], wts[j][1], grad, cache) for j in range(D)] for i in range(D)]
    for i in range(D):
        tk = data.times[i]
        sel = tk >= t_start
        tk = tk[sel]
        pk = cov.at(tk)
        zk = zp[pk]
        bk = base_p[pk, i]
        lam = bk.copy()
        parts = []
        for j in range(D):
            pr = pairs[i][j]
            f, fk, fg = pr.intensity(tk)                                                  # evaluated at the window's events (strictly earlier sources)
            parts.append((f, fk, fg))
            lam += p.alpha[zk, i, j] * f
        if np.any(lam <= 0):
            return (-np.inf, g) if grad else -np.inf
        ll += float(np.log(lam).sum())
        ll -= float((base_p[:, i] * dl).sum())
        inv = 1.0 / lam
        if grad:
            g["mu"][:, i] += np.bincount(zk, inv * ex_p[pk, i], Z) - np.bincount(zp, ex_p[:, i] * dl, Z)
            if K:
                g["kappa"][i] += (inv * bk) @ Xp[pk] - (base_p[:, i] * dl) @ Xp
        for j in range(D):
            pr = pairs[i][j]
            Pa, Pak, Pag = pr.Phi(Ec)                                                     # Phi at the clipped piece edges
            C = np.diff(Pa)
            ll -= float((p.alpha[zp, i, j] * C).sum())
            f, fk, fg = parts[j]
            if grad:
                g["alpha"][:, i, j] += np.bincount(zk, inv * f, Z) - np.bincount(zp, C, Z)
                for r in range(p.nk):
                    g["kernel"][i, j, r] += float((inv * p.alpha[zk, i, j] * fk[r]).sum()) - float((p.alpha[zp, i, j] * np.diff(Pak[r])).sum())
                g["gamma"][j] += float((inv * p.alpha[zk, i, j] * fg).sum()) - float((p.alpha[zp, i, j] * np.diff(Pag)).sum())
    return (ll, g) if grad else ll


def loglik_exp_recursive(data: EventData, p: HawkesParams) -> float:
    """Ozaki's sequential recursion for the single-state, unmarked, factor-free exponential Hawkes log-likelihood: ``R_ij`` is decayed and incremented event by event (O(n D^2)).  Independent of the
    vectorised implementation; used as its reference."""
    if p.kernel != "exp" or p.Z != 1 or p.K:
        raise ValueError("reference recursion: exponential kernel, one state, no factors")
    D, T = p.D, data.T
    t, ty, _ = data.stream()
    R = np.zeros((D, D))                                                                 # R[i, j] = sum_{s in j, s < t} e^{-beta_ij (t - s)}
    ll = 0.0
    last = 0.0
    a, b = p.alpha[0], p.beta
    for tk, i in zip(t, ty):
        R *= np.exp(-b * (tk - last))
        last = tk
        ll += math.log(p.mu[0, i] + float((a[i] * b[i] * R[i]).sum()))
        R[:, i] += 1.0                                                                   # events at the same time do not excite each other: increments applied after the intensity
    ll -= float(p.mu[0].sum() * T)
    for j in range(D):
        tj = data.times[j]
        ll -= float((a[:, j][:, None] * (1.0 - np.exp(-b[:, j][:, None] * (T - tj[None, :])))).sum())
    return ll


def loglik_bruteforce(data: EventData, p: HawkesParams, cov: Covariates | None = None, t_start: float = 0.0) -> float:
    """O(n^2) direct evaluation of the definition (no recursion, no cumulative sums): the ground truth for every kernel, state and factor configuration.  For tests and small data only."""
    cov = _window_cov(data, cov, p)
    D = p.D
    wts = mark_weights(data, p)
    ll = 0.0
    for i in range(D):
        for tk in data.times[i]:
            if tk < t_start:
                continue
            z = cov.state[cov.at(tk)]
            b = p.mu[z, i] * (math.exp(float(cov.factors[cov.at(tk)] @ p.kappa[i])) if p.K else 1.0)
            lam = b
            for j in range(D):
                s = data.times[j]
                u = tk - s[s < tk]
                w = wts[j][0][s < tk]
                lam += p.alpha[z, i, j] * float((w * _kernel_pdf(u, p, i, j)).sum())
            ll += math.log(lam)
    # compensator by fine quadrature of the intensity between pieces is avoided: use the closed forms piece by piece
    for i in range(D):
        for pc in range(cov.P):
            a, b = max(cov.edges[pc], t_start), cov.edges[pc + 1]
            if b <= a:
                continue
            z = cov.state[pc]
            ex = math.exp(float(cov.factors[pc] @ p.kappa[i])) if p.K else 1.0
            ll -= p.mu[z, i] * ex * (b - a)
            for j in range(D):
                s = data.times[j]
                w = wts[j][0]
                m1 = s <= b
                m0 = s <= a
                ll -= p.alpha[z, i, j] * (float((w[m1] * _kernel_cdf(b - s[m1], p, i, j)).sum()) - float((w[m0] * _kernel_cdf(a - s[m0], p, i, j)).sum()))
    return ll


def _kernel_pdf(u, p, i, j):
    u = np.asarray(u, float)
    if p.kernel == "exp":
        b = p.beta[i, j]
        return b * np.exp(-b * u)
    g = _pl_g(u, p.eta, p.c)[0]
    return np.where(u <= p.H, g, 0.0)


def _kernel_cdf(u, p, i, j):
    u = np.asarray(u, float)
    if p.kernel == "exp":
        return 1.0 - np.exp(-p.beta[i, j] * u)
    return _pl_G(np.minimum(u, p.H), p.eta, p.c)[0]


# ============================================================================================================================================== intensity paths and compensators
def intensity_at(data: EventData, p: HawkesParams, q, cov: Covariates | None = None, strict_past: bool = True) -> np.ndarray:
    """Conditional intensity ``lambda_i(q)`` (shape len(q) x D) from the events strictly before each ``q`` (their effect at ``q`` only: this is the *filtered* intensity, no future event is used).  Covariate
    values beyond ``T`` use the last piece."""
    q = np.atleast_1d(np.asarray(q, float))
    if cov is None and p.K:
        raise ValueError("the parameters carry a factor loading: covariates are required")
    cov = cov if cov is not None else _trivial_cov(data.T)
    pk = cov.at(q)
    zk = cov.state[pk]
    ex = np.exp(cov.factors[pk] @ p.kappa.T) if p.K else np.ones((len(q), p.D))
    lam = p.mu[zk, :] * ex
    wts = mark_weights(data, p)
    cache: dict = {}
    for i in range(p.D):
        for j in range(p.D):
            pr = _make_pair(p, i, j, data.times[j], wts[j][0], wts[j][1], False, cache)
            f, _, _ = pr.intensity(q)
            lam[:, i] += p.alpha[zk, i, j] * f
    return lam


def compensator_at(data: EventData, p: HawkesParams, q, cov: Covariates | None = None, components=None) -> np.ndarray:
    """``Lambda_i(q) = int_0^q lambda_i(t) dt`` for every component (shape len(q) x D) using the events up to ``q`` only: the integrated intensity of the time-rescaling theorem."""
    q = np.atleast_1d(np.asarray(q, float))
    cov = _window_cov(data, cov, p)
    order = np.argsort(q, kind="stable")
    qs = q[order]
    pk = cov.at(qs)
    wts = mark_weights(data, p)
    cache: dict = {}
    out = np.zeros((len(q), p.D))
    comps = range(p.D) if components is None else list(components)
    ex_p = np.exp(cov.factors @ p.kappa.T) if p.K else np.ones((cov.P, p.D))
    base_p = p.mu[cov.state, :] * ex_p
    full = np.diff(cov.edges)
    cum_full = np.vstack([np.zeros((1, p.D)), np.cumsum(base_p * full[:, None], axis=0)])
    part = (qs - cov.edges[pk])
    for i in comps:
        tot = cum_full[pk, i] + base_p[pk, i] * part
        for j in range(p.D):
            pr = _make_pair(p, i, j, data.times[j], wts[j][0], wts[j][1], False, cache)
            Pe, _, _ = pr.Phi(cov.edges)
            cum_e = np.r_[0.0, np.cumsum(p.alpha[cov.state, i, j] * np.diff(Pe))]
            Pq, _, _ = pr.Phi(qs)
            Pa, _, _ = pr.Phi(cov.edges[pk])
            tot = tot + cum_e[pk] + p.alpha[cov.state[pk], i, j] * (Pq - Pa)
        out[order, i] = tot
    return out


# ============================================================================================================================================== estimation
@dataclass
class _Layout:
    """Mapping between a flat optimisation vector and :class:`HawkesParams`: ``log mu``, free ``alpha`` entries, ``log`` kernel parameters (tied by pair/source/shared), ``kappa``, ``gamma``."""

    D: int
    Z: int
    K: int
    kernel: str
    alpha_mask: np.ndarray                                  # (D, D) bool: free alpha entries
    kernel_tie: str                                         # exp: 'pair' | 'source' | 'shared' | 'fixed' ; power: 'shared' | 'fixed'
    fit_kappa: bool
    fit_gamma: bool
    template: HawkesParams
    kappa_mask: np.ndarray = None                           # (D, K) bool: free loadings (default all)
    gamma_mask: np.ndarray = None                           # (D,) bool: free mark exponents (default all)

    def __post_init__(self):
        D = self.D
        self.kmask = np.ones((D, self.K), bool) if self.kappa_mask is None else np.asarray(self.kappa_mask, bool).reshape(D, self.K)
        self.ik = np.flatnonzero(self.kmask.ravel())
        self.ig = np.flatnonzero(np.ones(D, bool) if self.gamma_mask is None else np.asarray(self.gamma_mask, bool))
        if self.kernel == "exp":
            if self.kernel_tie == "pair":
                self.kidx = np.arange(D * D).reshape(D, D)
            elif self.kernel_tie == "source":
                self.kidx = np.tile(np.arange(D)[None, :], (D, 1))
            elif self.kernel_tie == "shared":
                self.kidx = np.zeros((D, D), int)
            elif self.kernel_tie == "fixed":
                self.kidx = None
            else:
                raise ValueError("kernel_tie for the exponential kernel: pair, source, shared or fixed")
            self.nkfree = 0 if self.kidx is None else int(self.kidx.max()) + 1
        else:
            if self.kernel_tie not in ("shared", "fixed"):
                raise ValueError("kernel_tie for the power-law kernel: shared or fixed")
            self.nkfree = 0 if self.kernel_tie == "fixed" else 2
        self.n_mu = self.Z * D
        self.ia = np.flatnonzero(np.broadcast_to(self.alpha_mask, (self.Z, D, D)).ravel())
        self.n_alpha = len(self.ia)
        self.n_kappa = len(self.ik) if self.fit_kappa else 0
        self.n_gamma = len(self.ig) if self.fit_gamma else 0
        self.size = self.n_mu + self.n_alpha + self.nkfree + self.n_kappa + self.n_gamma

    def pack(self, p: HawkesParams) -> np.ndarray:
        parts = [np.log(p.mu).ravel(), p.alpha.ravel()[self.ia]]
        if self.nkfree:
            if self.kernel == "exp":
                v = np.zeros(self.nkfree)
                for i in range(self.D):
                    for j in range(self.D):
                        v[self.kidx[i, j]] = math.log(p.beta[i, j])
                parts.append(v)
            else:
                parts.append(np.array([math.log(p.eta - 1.0), math.log(p.c)]))
        if self.n_kappa:
            parts.append(p.kappa.ravel()[self.ik])
        if self.n_gamma:
            parts.append(p.gamma[self.ig])
        return np.concatenate(parts)

    def unpack(self, th: np.ndarray) -> HawkesParams:
        t = self.template
        o = 0
        mu = np.exp(th[o:o + self.n_mu]).reshape(self.Z, self.D)
        o += self.n_mu
        a = t.alpha.copy().ravel()
        a[self.ia] = th[o:o + self.n_alpha]
        o += self.n_alpha
        a = np.maximum(a.reshape(self.Z, self.D, self.D), 0.0)
        beta, eta, c = t.beta.copy(), t.eta, t.c
        if self.nkfree:
            if self.kernel == "exp":
                lb = th[o:o + self.nkfree]
                beta = np.exp(lb[self.kidx])
            else:
                eta, c = 1.0 + math.exp(th[o]), math.exp(th[o + 1])
            o += self.nkfree
        kappa = t.kappa
        if self.n_kappa:
            kk = np.zeros(self.D * self.K)
            kk[self.ik] = th[o:o + self.n_kappa]
            kappa = kk.reshape(self.D, self.K)
            o += self.n_kappa
        gamma = t.gamma
        if self.n_gamma:
            gamma = t.gamma.copy()
            gamma[self.ig] = th[o:o + self.n_gamma]
        return t.copy(mu=mu, alpha=a, beta=beta, eta=eta, c=c, kappa=kappa, gamma=gamma)

    def grad(self, p: HawkesParams, g: dict) -> np.ndarray:
        parts = [(g["mu"] * p.mu).ravel(), g["alpha"].ravel()[self.ia]]
        if self.nkfree:
            if self.kernel == "exp":
                v = np.zeros(self.nkfree)
                for i in range(self.D):
                    for j in range(self.D):
                        v[self.kidx[i, j]] += g["kernel"][i, j, 0] * p.beta[i, j]
                parts.append(v)
            else:
                ge, gc = g["kernel"][:, :, 0].sum(), g["kernel"][:, :, 1].sum()
                parts.append(np.array([ge * (p.eta - 1.0), gc * p.c]))
        if self.n_kappa:
            parts.append(g["kappa"].ravel()[self.ik])
        if self.n_gamma:
            parts.append(g["gamma"][self.ig])
        return np.concatenate(parts)

    def bounds(self, rate: float, T: float):
        b = [(math.log(1e-10), math.log(1e6))] * self.n_mu + [(0.0, 50.0)] * self.n_alpha
        if self.nkfree:
            b += [(math.log(0.05 / T), math.log(1e4 * max(rate, 1e-12) + 1.0 / 1e-3))] * self.nkfree if self.kernel == "exp" else [(math.log(1e-3), math.log(30.0)), (math.log(1e-8 * T), math.log(T))]
        b += [(-20.0, 20.0)] * self.n_kappa + [(-5.0, 5.0)] * self.n_gamma
        return b


@dataclass
class HawkesFit:
    """Result of a maximum-likelihood fit."""

    params: HawkesParams
    loglik: float
    n_events: int
    n_params: int
    aic: float
    bic: float
    converged: bool
    message: str
    stability: dict
    t_start: float
    penalty: dict | None = None
    standard_errors: dict | None = None
    notes: list = field(default_factory=list)

    @property
    def branching_ratio(self) -> float:
        return self.stability["branching_ratio"]


def _initial_params(data: EventData, kernel: str, Z: int, K: int, init_beta: float | None, self_ratio: float = 0.3, cross_ratio: float = 0.05, init_kernel=None) -> HawkesParams:
    D, T = data.D, data.T
    rate = np.maximum(data.counts / T, 1e-6)
    alpha = np.full((D, D), cross_ratio / max(D, 1))
    np.fill_diagonal(alpha, self_ratio)
    mu = rate * (1.0 - self_ratio - cross_ratio)
    mu = np.maximum(mu, 0.05 * rate)
    beta0 = float(init_beta) if init_beta else float(max(2.0 * rate.sum() / D, 5.0 / T))
    ref = default_mark_ref(data)
    return HawkesParams(np.tile(mu, (Z, 1)), np.tile(alpha, (Z, 1, 1)), beta0, np.zeros((D, K)), np.zeros(D), ref, kernel=kernel, eta=2.5, c=max(1.0 / (4.0 * rate.sum() / D), 1e-6) if kernel == "power" else 1.0, **(init_kernel or {}))


@serial_blas
def fit_mle(data: EventData, kernel: str = "exp", cov: Covariates | None = None, t_start: float = 0.0, kernel_tie: str | None = None, alpha_mask=None, marked: bool = False,
            fit_factor: bool | None = None, kappa_mask=None, gamma_mask=None, init: HawkesParams | None = None, init_beta: float | None = None, H: float = math.inf, max_branching: float | None = 0.99,
            n_starts: int = 3, maxiter: int = 400, std_errors: bool = False) -> HawkesFit:
    """Maximum likelihood by L-BFGS-B on ``(log mu, alpha, log kernel parameters, kappa, gamma)`` with the analytic gradient; ``mu, alpha, beta`` are positive/non-negative by construction.

    ``kernel_tie`` (exponential): ``pair`` (one ``beta_ij`` per pair), ``source`` (one per source type), ``shared`` (one overall; the default) or ``fixed`` (use ``init``).  ``alpha_mask`` restricts the free
    branching entries (a zero entry is a structural zero).  ``marked`` also estimates ``gamma`` (needs marks).  ``fit_factor`` defaults to True when the covariates carry a factor.
    ``max_branching``: if the unconstrained optimum has a spectral radius above it, the fit is repeated with an SLSQP constraint ``rho(Phi) <= max_branching`` (stability); set ``None`` to
    skip.  Several starting decay rates are tried (``n_starts``) and the best likelihood kept: the likelihood in the decay rate is multimodal for short samples.
    Standard errors (optional) are Wald from a finite-difference Jacobian of the analytic gradient; parameters on the boundary (``alpha = 0``) get no standard error."""
    D = data.D
    cov = cov if cov is not None else _trivial_cov(data.T)
    Z, K = cov.Z, cov.K
    if marked and data.marks is None:
        raise ValueError("marked fit requires marks")
    fit_kappa = (K > 0) if fit_factor is None else (bool(fit_factor) and K > 0)
    tie = kernel_tie or ("shared" if kernel == "exp" else "shared")
    mask = np.ones((D, D), bool) if alpha_mask is None else np.asarray(alpha_mask, bool).reshape(D, D)
    if data.n < 5:
        raise ValueError("too few events to fit")
    rate = data.n / data.T
    starts = []
    if init is not None:
        starts.append(init)
    else:
        scales = [1.0, 6.0, 0.25, 25.0][:max(1, n_starts)] if init_beta is None else [1.0]
        base_beta = float(init_beta) if init_beta else None
        for sc in scales:
            b0 = base_beta if base_beta else max(2.0 * rate / D, 5.0 / data.T) * sc
            ic = {"H": H} if kernel == "power" else None
            q = _initial_params(data, kernel, Z, K, b0, init_kernel=ic)
            if kernel == "power":
                q = q.copy(c=max(1.0 / (4.0 * rate / D) * sc ** 0.5, 1e-6))
            starts.append(q)
    if kernel == "power":
        starts = [s.copy(H=H) for s in starts]
    best = None
    for s0 in starts:
        template = s0.copy(alpha=np.where(np.broadcast_to(mask, s0.alpha.shape), s0.alpha, 0.0), gamma=s0.gamma if marked else np.zeros(D))
        lay = _Layout(D, Z, K, kernel, mask, tie, fit_kappa, marked, template, kappa_mask, gamma_mask)
        if lay.size == 0:
            raise ValueError("nothing to estimate")
        th0 = lay.pack(template)

        def fg(th, lay=lay):
            p = lay.unpack(th)
            try:
                ll, g = loglik(data, p, cov, t_start, grad=True)
            except FloatingPointError:
                return 1e12, np.zeros_like(th)
            if not np.isfinite(ll):
                return 1e12, np.zeros_like(th)
            return -ll, -lay.grad(p, g)

        res = optimize.minimize(fg, th0, jac=True, method="L-BFGS-B", bounds=lay.bounds(rate, data.T), options={"maxiter": maxiter, "maxfun": 4 * maxiter, "ftol": 1e-12, "gtol": 1e-7})
        cand = (-res.fun, res, lay)
        if best is None or cand[0] > best[0]:
            best = cand
    ll, res, lay = best
    p = lay.unpack(res.x)
    notes = []
    st = stability_report(p, data, cov)
    converged = bool(res.success)
    msg = str(res.message)
    binding = None
    if max_branching is not None and st["branching_ratio"] > max_branching:
        binding = {"unconstrained_branching_ratio": st["branching_ratio"], "unconstrained_loglik": float(ll), "limit": float(max_branching)}
        notes.append(f"unconstrained branching ratio {st['branching_ratio']:.4f} exceeds {max_branching}: refitted under the stability constraint")

        def fg2(th):
            return fg(th, lay)

        def cons(th):
            return max_branching - spectral_radius(branching_matrix(lay.unpack(th), data, None, cov.occupancy() if cov.Z == lay.Z else None))

        r2 = optimize.minimize(fg2, res.x, jac=True, method="SLSQP", bounds=lay.bounds(rate, data.T), constraints=[{"type": "ineq", "fun": cons}], options={"maxiter": 300, "ftol": 1e-10})
        p2 = lay.unpack(r2.x)
        if cons(r2.x) >= -1e-6:
            p, ll, converged, msg = p2, -r2.fun, bool(r2.success), str(r2.message)
            st = stability_report(p, data, cov)
            binding["loglik_cost_of_constraint"] = float(binding["unconstrained_loglik"] - ll)
        else:
            notes.append("the constrained refit did not reach a feasible point; the unconstrained estimate is returned and flagged unstable")
    n = int(sum(int((t >= t_start).sum()) for t in data.times))
    k = lay.size
    ll_final = loglik(data, p, cov, t_start)
    st["constraint_binding"] = binding is not None
    st["stationarity_supported"] = binding is None
    if binding is not None:
        st["unconstrained"] = binding
        st["non_stationarity_warning"] = (f"the stationarity constraint binds: the unconstrained maximum has branching ratio {binding['unconstrained_branching_ratio']:.3f} (limit {binding['limit']:g}); the reported parameters are the best "
                                          "STABLE ones, not what the data prefer. A branching ratio at or above 1 usually means the data are not stationary (a trend or regime shift in the event rate, or a missing baseline "
                                          "factor), not that the process is critical. Do not read 'stable' as evidence of stationarity.")
        st["notes"] = list(st.get("notes", [])) + [st["non_stationarity_warning"]]
    fit = HawkesFit(p, ll_final, n, k, 2 * k - 2 * ll_final, k * math.log(max(n, 1)) - 2 * ll_final, converged, msg, st, t_start, None, None, notes)
    if std_errors:
        fit.standard_errors = _standard_errors(data, p, cov, t_start, lay)
    return fit


def _standard_errors(data, p, cov, t_start, lay: _Layout) -> dict:
    """Wald standard errors on the natural scale from the observed information: finite-difference Jacobian of the analytic gradient on the optimisation scale, then the delta method."""
    th = lay.pack(p)

    def gr(x):
        q = lay.unpack(x)
        return lay.grad(q, loglik(data, q, cov, t_start, grad=True)[1])

    n = len(th)
    H = np.zeros((n, n))
    for a in range(n):
        h = 1e-5 * max(1.0, abs(th[a]))
        e = np.zeros(n)
        e[a] = h
        H[:, a] = (gr(th + e) - gr(th - e)) / (2 * h)
    H = 0.5 * (H + H.T)
    at_edge = np.zeros(n, bool)
    at_edge[lay.n_mu:lay.n_mu + lay.n_alpha] = th[lay.n_mu:lay.n_mu + lay.n_alpha] < 1e-8              # alpha on the boundary: no Wald interval, and it is dropped from the information matrix
    keep = ~at_edge
    se_th = np.full(n, np.nan)
    try:
        v = np.diag(np.linalg.inv(-H[np.ix_(keep, keep)]))
        if not np.all(np.isfinite(v)) or np.any(v < 0):
            raise np.linalg.LinAlgError
        se_th[keep] = np.sqrt(v)
    except np.linalg.LinAlgError:
        return {"available": False, "reason": "the observed information is singular or not positive definite (an unidentified parameter)"}
    D, Z = lay.D, lay.Z
    o = 0
    mu_se = (se_th[o:o + lay.n_mu] * p.mu.ravel()).reshape(Z, D)
    o += lay.n_mu
    a_se = np.full(Z * D * D, np.nan)
    a_se[lay.ia] = se_th[o:o + lay.n_alpha]
    a_se = a_se.reshape(Z, D, D)
    at_bound = p.alpha < 1e-8
    a_se = np.where(at_bound, np.nan, a_se)
    o += lay.n_alpha
    out = {"available": True, "mu": mu_se.tolist(), "alpha": a_se.tolist(), "alpha_at_boundary": at_bound.tolist(), "note": "Wald, from the observed information; invalid for parameters at the boundary (alpha = 0) and near criticality"}
    if lay.nkfree:
        kse = se_th[o:o + lay.nkfree]
        out["kernel_log_scale"] = kse.tolist()
        if lay.kernel == "exp":
            out["beta"] = (kse[lay.kidx] * p.beta).tolist()
        o += lay.nkfree
    if lay.n_kappa:
        kk = np.full(D * lay.K, np.nan)
        kk[lay.ik] = se_th[o:o + lay.n_kappa]
        out["kappa"] = kk.reshape(D, lay.K).tolist()
        o += lay.n_kappa
    if lay.n_gamma:
        gg = np.full(D, np.nan)
        gg[lay.ig] = se_th[o:o + lay.n_gamma]
        out["gamma"] = gg.tolist()
    return out


# ============================================================================================================================================== regularised estimation
@serial_blas
def fit_penalised(data: EventData, l1: float, l2: float = 0.0, beta=None, penalise_diagonal: bool = False, max_branching: float = 0.95, maxiter: int = 400, tol: float = 1e-7, t_start: float = 0.0,
                  init: HawkesParams | None = None) -> HawkesFit:
    """Elastic-net estimation of ``mu`` and the branching matrix ``alpha`` with the decay rates ``beta`` held fixed (exponential kernel, one state, unmarked).

    Minimises ``-ell/n + l1 sum |alpha_ij| + (l2/2) sum alpha_ij^2`` over ``mu >= 0, alpha >= 0`` by proximal gradient with backtracking (the prox of the elastic net restricted to the non-negative orthant is
    ``max(v - s l1, 0) / (1 + s l2)``).  The diagonal (self-excitation) is unpenalised unless ``penalise_diagonal``.  Stability is restored after each step by scaling ``alpha`` down so that the spectral radius is at
    most ``max_branching`` (a feasibility heuristic: the stable set is not convex in ``alpha``, so this is not an exact projection and convergence to a stationary point of the constrained problem is not
    guaranteed; the final iterate is always feasible).  ``beta`` defaults to the shared decay rate of an unpenalised fit.  The penalty shrinks the estimates towards zero (biased by design): refit
    the selected support without penalty to debias."""
    D, T = data.D, data.T
    if data.n < 5:
        raise ValueError("too few events")
    if l1 < 0 or l2 < 0:
        raise ValueError("penalties must be non-negative")
    if beta is None:
        base = fit_mle(data, "exp", t_start=t_start, kernel_tie="shared", max_branching=None, n_starts=3)
        bmat = base.params.beta
    else:
        b = np.asarray(beta, float)
        bmat = np.full((D, D), float(b)) if b.ndim == 0 else (np.tile(b.reshape(1, D), (D, 1)) if b.shape == (D,) else b.reshape(D, D))
    n_ev = max(sum(int((t >= t_start).sum()) for t in data.times), 1)
    p = init.copy(beta=bmat) if init is not None else _initial_params(data, "exp", 1, 0, None).copy(beta=bmat)
    pen = np.full((D, D), l1)
    if not penalise_diagonal:
        np.fill_diagonal(pen, 0.0)
    pen2 = np.full((D, D), l2)
    if not penalise_diagonal:
        np.fill_diagonal(pen2, 0.0)

    def smooth(q):
        ll, g = loglik(data, q, None, t_start, grad=True)
        return -ll / n_ev, -g["mu"][0] / n_ev, -g["alpha"][0] / n_ev

    def objective(f, q):
        return f + float((pen * q.alpha[0]).sum() + 0.5 * (pen2 * q.alpha[0] ** 2).sum())

    def feasible(q):
        r = spectral_radius(q.alpha[0])
        if r > max_branching:
            q = q.copy(alpha=q.alpha * (max_branching / r))
        return q

    f, gm, ga = smooth(p)
    step = 1.0 / max(1.0, float(np.abs(ga).max()), float(np.abs(gm).max()))
    hist = []
    converged = False
    for it in range(maxiter):
        while True:
            mu_new = np.maximum(p.mu[0] - step * gm, 1e-10)
            v = p.alpha[0] - step * ga
            a_new = np.maximum(v - step * pen, 0.0) / (1.0 + step * pen2)
            q = feasible(p.copy(mu=mu_new[None, :], alpha=a_new[None]))
            fq, gmq, gaq = smooth(q)
            dm, da = q.mu[0] - p.mu[0], q.alpha[0] - p.alpha[0]
            quad = f + float((gm * dm).sum() + (ga * da).sum()) + (float((dm ** 2).sum() + (da ** 2).sum())) / (2.0 * step)
            if np.isfinite(fq) and fq <= quad + 1e-12 * abs(f):
                break
            step *= 0.5
            if step < 1e-14:
                break
        if step < 1e-14:
            break
        rel = abs(objective(f, p) - objective(fq, q)) / max(1.0, abs(objective(f, p)))
        p, f, gm, ga = q, fq, gmq, gaq
        hist.append(objective(f, p))
        step *= 1.5
        if rel < tol and it > 5:
            converged = True
            break
    ll = loglik(data, p, None, t_start)
    k = int((p.alpha > 1e-10).sum()) + D
    st = stability_report(p, data)
    fit = HawkesFit(p, ll, n_ev, k, 2 * k - 2 * ll, k * math.log(n_ev) - 2 * ll, converged, f"proximal gradient, {len(hist)} iterations", st, t_start, {"l1": l1, "l2": l2, "penalise_diagonal": penalise_diagonal, "max_branching": max_branching, "objective": hist[-1] if hist else None},
                    None, ["penalised estimates are biased towards zero; the AIC/BIC counts the non-zero alpha entries as parameters"])
    return fit


def penalty_path(data: EventData, l1_grid, split: float = 0.7, **kw) -> list[dict]:
    """Regularisation path with temporal validation: fit on events before ``split * T`` (history only) for each ``l1``, score the conditional log-likelihood of the later part (events after the split, history
    from the training segment), and report the support, branching ratio and validation score.  The largest validation score marks the penalty to prefer (a choice made on validation data only)."""
    t_cut = split * data.T
    train = data.truncate(t_cut)
    rows = []
    for l1 in l1_grid:
        f = fit_penalised(train, float(l1), **kw)
        n_val = sum(int((t >= t_cut).sum()) for t in data.times)
        ll_val = loglik(data, f.params, None, t_cut)
        rows.append({"l1": float(l1), "support": (f.params.alpha[0] > 1e-8).tolist(), "n_nonzero": int((f.params.alpha[0] > 1e-8).sum()), "branching_ratio": f.branching_ratio,
                     "validation_loglik_per_event": ll_val / max(n_val, 1), "train_loglik": f.loglik, "alpha": f.params.alpha[0].tolist()})
    return rows


def mean_intensity_of_fit(data: EventData, p: HawkesParams, cov: Covariates | None = None, n_grid: int = 2000) -> np.ndarray:
    """Time-average of the fitted conditional intensity over the sample (one value per component): equals ``N_i(T)/T`` at the MLE of a model with free baselines (a score identity)."""
    q = np.linspace(0, data.T, n_grid, endpoint=False) + 0.5 * data.T / n_grid
    return intensity_at(data, p, q, cov).mean(axis=0)
