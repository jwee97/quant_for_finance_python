"""Event simulation for Hawkes and Cox processes, with two independent constructions of the Hawkes process and the theory they are checked against.

* :func:`simulate_hawkes` -- **Ogata's modified thinning** (Ogata 1981): the total intensity just after the current time bounds the intensity until the next event (the excitation only decays between events and
  baselines are bounded by their maximum over the remaining pieces), so candidate times are exponential at the bound and accepted with probability ``lambda / bound``.  Exponential and (truncated) power-law kernels,
  marks, states, and piecewise-constant factors.
* :func:`simulate_cluster` -- the **branching (cluster) representation** (Hawkes & Oakes 1974): immigrants from the baseline, each event generating Poisson offspring at lags drawn from the normalised kernel.  It
  shares no code with the thinning algorithm, so agreement of their moments is a real check of both and of the likelihood.
* :func:`simulate_cox_loggaussian`, :func:`simulate_cox_shotnoise` -- **Cox process benchmarks**: Poisson events given an exogenous random intensity ``mu_i exp(kappa_i x(t))`` driven by a factor ``x`` that
  is common to all components (an Ornstein-Uhlenbeck path, or a shot-noise path of exponentially decaying shocks).  The factor is held constant on a grid of width ``dt`` and events are exactly Poisson given that
  piecewise-constant intensity; the returned :class:`Covariates` carry the realised factor so that a fit may condition on it (an *oracle* factor in a simulation, an observable in practice).
* :func:`simulate_book_events` -- a six-type order-book event stream (limit/market/cancel on each side) with Hawkes excitation, marked market orders and **queue-dependent cancellation** (cancellation
  intensity proportional to the queue at the touch).
* Theory: :func:`theory_mean_intensity`, :func:`theory_count_covariance_rate` (the asymptotic covariance of the counts per unit time, ``(I-Phi)^-1 diag(lambda) (I-Phi)^-T``).

Everything here is **synthetic**: the events carry the label ``simulated``.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import math

import numpy as np

from .hawkes import Covariates, EventData, HawkesParams, _pl_g, _trivial_cov, branching_matrix, kernel_integral, make_covariates, spectral_radius


class SimulationError(RuntimeError):
    """The simulation exceeded its event budget (typically a supercritical process)."""


def lognormal_marks(sigma: float = 0.5):
    """A mark sampler ``(rng, type) -> size`` with unit mean: ``LogNormal(-sigma^2/2, sigma)``.  Pass the same ``mark_ref = 1`` in the parameters to use it unnormalised."""
    def draw(rng, j):
        return float(rng.lognormal(-0.5 * sigma ** 2, sigma))
    draw.mean = 1.0
    return draw


def _weight(p: HawkesParams, j: int, m: float) -> float:
    return float((m / p.mark_ref[j]) ** p.gamma[j]) if p.gamma[j] != 0.0 else 1.0


def _suffix_max(base: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(base[::-1], axis=0)[::-1]


def _baseline_pieces(p: HawkesParams, cov: Covariates) -> np.ndarray:
    ex = np.exp(cov.factors @ p.kappa.T) if p.K else np.ones((cov.P, p.D))
    return p.mu[cov.state, :] * ex


def simulate_hawkes(p: HawkesParams, T: float, seed: int = 0, cov: Covariates | None = None, mark_sampler=None, max_events: int = 200_000, names=None, R0: np.ndarray | None = None,
                    t0: float = 0.0, history: EventData | None = None) -> EventData:
    """Ogata thinning on ``[t0, T]``.  ``R0`` (D x D, exponential kernel) is the decayed-sum state at ``t0`` (the effect of events before ``t0``), which lets a forecast continue from an observed past;
    ``history`` (power-law kernel) supplies the past events themselves.  The returned events are those in ``(t0, T]`` only."""
    if T <= t0:
        raise ValueError("T must exceed t0")
    rng = np.random.default_rng(seed)
    D = p.D
    cov = cov if cov is not None else _trivial_cov(T)
    if cov.Z > p.Z or cov.K != p.K:
        raise ValueError("covariates do not match the parameters")
    if p.kernel == "power" and (p.Z > 1):
        raise ValueError("the power-law kernel is implemented for one state")
    base = _baseline_pieces(p, cov)
    suf = _suffix_max(base)
    amax = p.alpha.max(axis=0)
    times = [[] for _ in range(D)]
    marks = [[] for _ in range(D)]
    t = float(t0)
    n_ev = 0
    if p.kernel == "exp":
        R = np.zeros((D, D)) if R0 is None else np.array(R0, float)
        beta = p.beta
        while True:
            pc = int(cov.at(t))
            lam_bar = suf[pc] + (amax * beta * R).sum(axis=1)
            M = float(lam_bar.sum())
            if M <= 0:
                break
            dt = rng.exponential(1.0 / M)
            t_new = t + dt
            if t_new > T:
                break
            R *= np.exp(-beta * dt)
            t = t_new
            pc = int(cov.at(t))
            z = cov.state[pc]
            lam = base[pc] + (p.alpha[z] * beta * R).sum(axis=1)
            if rng.random() * M <= lam.sum():
                i = int(np.searchsorted(np.cumsum(lam), rng.random() * lam.sum(), side="right"))
                i = min(i, D - 1)
                m = mark_sampler(rng, i) if mark_sampler is not None else None
                R[:, i] += _weight(p, i, m) if m is not None else 1.0
                times[i].append(t)
                if m is not None:
                    marks[i].append(m)
                n_ev += 1
                if n_ev > max_events:
                    raise SimulationError(f"more than {max_events} events: the process is probably supercritical or the window too long")
    else:
        past_t = [list(history.times[j][history.times[j] <= t0]) for j in range(D)] if history is not None else [[] for _ in range(D)]
        past_w = [[1.0] * len(x) for x in past_t]
        if history is not None and history.marks is not None:
            past_w = [list(((history.marks[j][history.times[j] <= t0] / p.mark_ref[j]) ** p.gamma[j])) for j in range(D)]
        pt = [np.array(x, float) for x in past_t]
        pw = [np.array(x, float) for x in past_w]
        while True:
            pc = int(cov.at(t))

            def intens(tt, pt=pt, pw=pw):
                out = np.zeros((D, D))
                for j in range(D):
                    if len(pt[j]):
                        u = tt - pt[j]
                        k = (u >= 0) & (u <= p.H)
                        out[:, j] = (pw[j][k] * _pl_g(u[k], p.eta, p.c)[0]).sum()
                return (p.alpha[0] * out).sum(axis=1)

            lam_bar = suf[pc] + intens(t)
            M = float(lam_bar.sum())
            if M <= 0:
                break
            t_new = t + rng.exponential(1.0 / M)
            if t_new > T:
                break
            t = t_new
            pc = int(cov.at(t))
            lam = base[pc] + intens(t)
            if rng.random() * M <= lam.sum():
                i = min(int(np.searchsorted(np.cumsum(lam), rng.random() * lam.sum(), side="right")), D - 1)
                m = mark_sampler(rng, i) if mark_sampler is not None else None
                w = _weight(p, i, m) if m is not None else 1.0
                pt[i] = np.append(pt[i], t)
                pw[i] = np.append(pw[i], w)
                times[i].append(t)
                if m is not None:
                    marks[i].append(m)
                n_ev += 1
                if n_ev > max_events:
                    raise SimulationError(f"more than {max_events} events")
    return EventData([np.array(x) for x in times], T, [np.array(m) for m in marks] if mark_sampler is not None else None, names, "simulated")


def _lags(rng, p: HawkesParams, i: int, j: int, n: int) -> np.ndarray:
    if p.kernel == "exp":
        return rng.exponential(1.0 / p.beta[i, j], n)
    s_h = (p.c / (p.H + p.c)) ** (p.eta - 1.0) if math.isfinite(p.H) else 0.0
    s = s_h + (1.0 - s_h) * rng.random(n)                                                 # survival value, uniform on (S(H), 1]
    return p.c * (s ** (-1.0 / (p.eta - 1.0)) - 1.0)


def simulate_cluster(p: HawkesParams, T: float, seed: int = 0, cov: Covariates | None = None, mark_sampler=None, max_events: int = 200_000, names=None) -> EventData:
    """Branching construction on ``[0, T]``: immigrants of type ``i`` from the (piecewise-constant) baseline, then generation after generation each event of type ``j`` and weight ``w`` begets
    ``Poisson(alpha_ij^max w G(H))`` children of type ``i`` at lags from the normalised kernel; a child at time ``t`` is kept with probability ``alpha_ij^{z(t)} / alpha_ij^max`` (state thinning)."""
    rng = np.random.default_rng(seed)
    D = p.D
    cov = cov if cov is not None else _trivial_cov(T)
    base = _baseline_pieces(p, cov)
    amax = p.alpha.max(axis=0)
    mass = kernel_integral(p)
    if spectral_radius(branching_matrix(p, None, None, cov.occupancy() if cov.Z == p.Z else None)) >= 1.0 and p.Z == 1:
        raise SimulationError("the branching ratio is at least 1")
    gt, gty, gm, gw = [], [], [], []
    d = np.diff(cov.edges)
    for i in range(D):
        cnt = rng.poisson(base[:, i] * d)
        if cnt.sum():
            starts = np.repeat(cov.edges[:-1], cnt)
            spans = np.repeat(d, cnt)
            gt.append(starts + spans * rng.random(int(cnt.sum())))
            gty.append(np.full(int(cnt.sum()), i))
    if not gt:
        return EventData([np.zeros(0)] * D, T, [np.zeros(0)] * D if mark_sampler else None, names, "simulated")
    cur_t, cur_ty = np.concatenate(gt), np.concatenate(gty)
    cur_m = np.array([mark_sampler(rng, int(j)) for j in cur_ty]) if mark_sampler is not None else None
    cur_w = np.array([_weight(p, int(j), m) for j, m in zip(cur_ty, cur_m)]) if mark_sampler is not None else np.ones(len(cur_t))
    all_t, all_ty, all_m = [cur_t], [cur_ty], [cur_m]
    total = len(cur_t)
    while len(cur_t):
        nt, nty, nm = [], [], []
        for j in range(D):
            sel = np.flatnonzero(cur_ty == j)
            if len(sel) == 0:
                continue
            for i in range(D):
                if amax[i, j] <= 0:
                    continue
                k = rng.poisson(amax[i, j] * cur_w[sel] * mass)
                if k.sum() == 0:
                    continue
                parent_t = np.repeat(cur_t[sel], k)
                child = parent_t + _lags(rng, p, i, j, int(k.sum()))
                keep = child < T
                if p.Z > 1 or amax[i, j] != p.alpha[0, i, j]:
                    z = cov.state[cov.at(child)]
                    keep &= rng.random(len(child)) * amax[i, j] <= p.alpha[z, i, j]
                child = child[keep]
                nt.append(child)
                nty.append(np.full(len(child), i))
        if not nt:
            break
        cur_t, cur_ty = np.concatenate(nt), np.concatenate(nty)
        total += len(cur_t)
        if total > max_events:
            raise SimulationError(f"more than {max_events} events")
        if len(cur_t) == 0:
            break
        if mark_sampler is not None:
            cur_m = np.array([mark_sampler(rng, int(j)) for j in cur_ty])
            cur_w = np.array([_weight(p, int(j), m) for j, m in zip(cur_ty, cur_m)])
        else:
            cur_m, cur_w = None, np.ones(len(cur_t))
        all_t.append(cur_t)
        all_ty.append(cur_ty)
        all_m.append(cur_m)
    t = np.concatenate(all_t)
    ty = np.concatenate(all_ty)
    m = np.concatenate(all_m) if mark_sampler is not None else None
    o = np.argsort(t, kind="stable")
    t, ty = t[o], ty[o]
    return EventData([t[ty == i] for i in range(D)], T, None if m is None else [m[o][ty == i] for i in range(D)], names, "simulated")


# ----------------------------------------------------------------------------------------------------------------------------------------------------- Cox processes
def _poisson_on_grid(rng, lam: np.ndarray, edges: np.ndarray, max_events: int | None = None) -> list:
    """Exact Poisson events given a piecewise-constant intensity ``lam`` (P x D) on ``edges``.  The expected total is checked against ``max_events`` BEFORE any draw (a huge rate would otherwise ask the
    allocator for terabytes)."""
    d = np.diff(edges)
    if not np.all(np.isfinite(lam)):
        raise SimulationError("the intensity overflowed: the factor loadings are too large for the factor's range")
    if max_events is not None and float((lam * d[:, None]).sum()) > max_events:
        raise SimulationError(f"the expected number of events ({float((lam * d[:, None]).sum()):.3g}) exceeds {max_events}")
    out = []
    for i in range(lam.shape[1]):
        cnt = rng.poisson(lam[:, i] * d)
        n = int(cnt.sum())
        t = np.repeat(edges[:-1], cnt) + np.repeat(d, cnt) * rng.random(n)
        out.append(np.sort(t))
    return out


@checked_counts(positive=('dt',))
def simulate_cox_loggaussian(T: float, mu, loadings, sd: float = 0.7, theta: float = 1.0, dt: float | None = None, seed: int = 0, names=None, marks=None, max_events: int | None = None) -> tuple:
    """Log-Gaussian Cox process with a **common** Ornstein-Uhlenbeck factor: ``lambda_i(t) = mu_i exp(kappa_i x(t) - kappa_i^2 sd^2 / 2)`` with ``dx = -theta x dt + sd sqrt(2 theta) dW`` (stationary variance
    ``sd^2``; exact discretisation on the grid), so ``E lambda_i = mu_i``.  Returns ``(EventData, Covariates, info)``; the covariates carry ``x`` (so a fit with ``kappa`` free recovers ``kappa_i`` and a baseline
    ``mu_i exp(-kappa_i^2 sd^2/2)``; ``info`` has the true values)."""
    rng = np.random.default_rng(seed)
    mu, kap = np.atleast_1d(np.asarray(mu, float)), np.atleast_1d(np.asarray(loadings, float))
    D = len(mu)
    if len(kap) != D:
        raise ValueError("one loading per component")
    dt = float(dt) if dt else min(0.25 / theta, T / 50.0)
    n = max(int(math.ceil(T / dt)), 1)
    edges = np.linspace(0.0, T, n + 1)
    rho = math.exp(-theta * (T / n))
    x = np.empty(n)
    x[0] = sd * rng.standard_normal()
    eps = rng.standard_normal(n)
    for k in range(1, n):
        x[k] = rho * x[k - 1] + sd * math.sqrt(1 - rho ** 2) * eps[k]
    with np.errstate(over="ignore"):
        lam = mu[None, :] * np.exp(np.outer(x, kap) - 0.5 * kap[None, :] ** 2 * sd ** 2)
    ev = EventData(_poisson_on_grid(rng, lam, edges, max_events), T, None, names, "simulated")
    cov = Covariates(edges, np.zeros(n, int), x[:, None])
    return ev, cov, {"mu": mu.tolist(), "kappa": kap.tolist(), "baseline_for_fit": (mu * np.exp(-0.5 * kap ** 2 * sd ** 2)).tolist(), "sd": sd, "theta": theta, "dt": T / n, "kind": "log-Gaussian Cox, OU factor"}


@checked_counts(positive=('dt',))
def simulate_cox_shotnoise(T: float, mu, loadings, shock_rate: float = 0.5, decay: float = 2.0, jump_mean: float = 1.0, dt: float | None = None, seed: int = 0, names=None, max_events: int | None = None) -> tuple:
    """Shot-noise Cox process: the log-intensity is driven by ``x(t) = sum_k h_k e^{-decay (t - tau_k)}`` (Poisson shocks at rate ``shock_rate``, ``Exp(jump_mean)`` sizes): ``lambda_i = mu_i exp(kappa_i x) / c_i``
    with ``c_i`` the time average of ``exp(kappa_i x)`` over the realised path (so the average intensity is ``mu_i``).  The factor is evaluated at piece midpoints.  Returns ``(EventData, Covariates, info)``."""
    rng = np.random.default_rng(seed)
    mu, kap = np.atleast_1d(np.asarray(mu, float)), np.atleast_1d(np.asarray(loadings, float))
    D = len(mu)
    dt = float(dt) if dt else min(0.25 / decay, T / 50.0)
    n = max(int(math.ceil(T / dt)), 1)
    edges = np.linspace(0.0, T, n + 1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    k = rng.poisson(shock_rate * T)
    tau = rng.random(k) * T
    h = rng.exponential(jump_mean, k)
    x = np.zeros(n)
    for a, b in zip(tau, h):
        m = mid >= a
        x[m] += b * np.exp(-decay * (mid[m] - a))
    expo = np.outer(x, kap)
    if np.max(expo) > 600:
        raise SimulationError("the factor loadings are too large for the shot-noise factor's range (the intensity would overflow)")
    norm = np.exp(expo).mean(axis=0)
    lam = mu[None, :] * np.exp(expo) / norm[None, :]
    ev = EventData(_poisson_on_grid(rng, lam, edges, max_events), T, None, names, "simulated")
    cov = Covariates(edges, np.zeros(n, int), x[:, None])
    return ev, cov, {"mu": mu.tolist(), "kappa": kap.tolist(), "baseline_for_fit": (mu / norm).tolist(), "kind": "shot-noise Cox", "n_shocks": int(k), "dt": T / n}


# ----------------------------------------------------------------------------------------------------------------------------------------------------- order-book event stream
BOOK_TYPES = ["limit_bid", "limit_ask", "market_sell", "market_buy", "cancel_bid", "cancel_ask"]


def book_default_params(excitation: float = 0.35) -> dict:
    """A stylised excitation structure for the six order-book event types (0 limit_bid, 1 limit_ask, 2 market_sell [hits the bid], 3 market_buy, 4 cancel_bid, 5 cancel_ask): same-type clustering, market
    orders of one side followed by market orders of that side (herding) and by cancellations on the opposite side's queue... (illustrative values, not estimates from any market)."""
    a = np.zeros((6, 6))
    for k in range(6):
        a[k, k] = excitation
    a[2, 3] = a[3, 2] = 0.03
    a[4, 2] = 0.20                    # a market sell is followed by cancellations of bids (the queue is under pressure)
    a[5, 3] = 0.20
    a[1, 2] = 0.12                    # liquidity replenishment on the other side after a market sell
    a[0, 3] = 0.12
    return {"alpha": a, "mu_limit": 0.8, "mu_market": 0.25, "theta_cancel": 0.06, "beta": 6.0}


def simulate_book_events(T: float, seed: int = 0, alpha=None, mu_limit: float = 0.8, mu_market: float = 0.25, theta_cancel: float = 0.06, beta: float = 6.0, gamma_size: float = 0.3,
                         size_sigma: float = 0.5, q0: int = 6, max_events: int = 100_000) -> tuple:
    """Six-type order-book event stream by thinning: baselines ``mu_limit`` (limit orders), ``mu_market`` (market orders) and **``theta_cancel * q(t)`` for cancellations**, where ``q`` is the queue at the touch of
    the side (+1 for a limit order on the side, -1 for a market order against it or a cancellation of it; ``q >= 1`` always: when a queue would empty the next level steps up, a stylised simplification).
    Market-order sizes are log-normal marks that scale the excitation by ``(size/mean)^gamma_size``.  Returns ``(EventData, Covariates, info)`` where the covariates hold ``[log q_bid, log q_ask]`` as piecewise-constant
    factors (changing at every event), the observable a fit needs to estimate the queue dependence of cancellation."""
    rng = np.random.default_rng(seed)
    a = book_default_params()["alpha"] if alpha is None else np.asarray(alpha, float)
    D = 6
    if a.shape != (D, D) or np.any(a < 0):
        raise ValueError("alpha must be a non-negative 6 x 6 matrix")
    if spectral_radius(a) >= 1.0:
        raise ValueError("branching ratio of the supplied excitation matrix is at least 1")
    R = np.zeros((D, D))
    q = np.array([q0, q0], float)
    t = 0.0
    times = [[] for _ in range(D)]
    marks = [[] for _ in range(D)]
    pieces_t, pieces_q = [0.0], [q.copy()]
    bmat = np.full((D, D), float(beta))
    sizes = lognormal_marks(size_sigma)

    def baseline():
        return np.array([mu_limit, mu_limit, mu_market, mu_market, theta_cancel * q[0], theta_cancel * q[1]])

    n_ev = 0
    while True:
        b = baseline()
        lam_bar = b + (a * bmat * R).sum(axis=1)
        M = float(lam_bar.sum())
        dt = rng.exponential(1.0 / M)
        t_new = t + dt
        if t_new > T:
            break
        R *= np.exp(-bmat * dt)
        t = t_new
        lam = b + (a * bmat * R).sum(axis=1)
        if rng.random() * M <= lam.sum():
            i = min(int(np.searchsorted(np.cumsum(lam), rng.random() * lam.sum(), side="right")), D - 1)
            w = 1.0
            if i in (2, 3):
                m = sizes(rng, i)
                marks[i].append(m)
                w = m ** gamma_size
            R[:, i] += w
            times[i].append(t)
            if i == 0:
                q[0] += 1
            elif i == 1:
                q[1] += 1
            elif i == 2 or i == 4:
                q[0] = max(q[0] - 1, 1)
            else:
                q[1] = max(q[1] - 1, 1)
            pieces_t.append(t)
            pieces_q.append(q.copy())
            n_ev += 1
            if n_ev > max_events:
                raise SimulationError("too many events")
    edges = np.array(pieces_t + [T])
    keep = np.r_[True, np.diff(edges) > 1e-12]                                            # drop zero-length pieces (ties)
    pq = np.array(pieces_q)
    edges2 = np.r_[edges[:-1][keep[:len(pq)]], T]
    pq2 = pq[keep[:len(pq)]]
    cov = Covariates(edges2, np.zeros(len(pq2), int), np.log(pq2))
    mk = [np.array(marks[i]) if i in (2, 3) else np.zeros(0) for i in range(D)]
    ev = EventData([np.array(x) for x in times], T, None, BOOK_TYPES, "simulated")
    sized = EventData(ev.times, T, [mk[i] if i in (2, 3) else np.ones(len(ev.times[i])) for i in range(D)], BOOK_TYPES, "simulated")
    return sized, cov, {"alpha": a.tolist(), "mu_limit": mu_limit, "mu_market": mu_market, "theta_cancel": theta_cancel, "beta": beta, "gamma_size": gamma_size, "types": BOOK_TYPES,
                        "note": "stylised synthetic order-book events; queue floor 1; sizes are marks of market orders (limit/cancel marks are 1)"}


# ----------------------------------------------------------------------------------------------------------------------------------------------------- theory
def theory_mean_intensity(p: HawkesParams, data: EventData | None = None, mean_weights=None, occupancy=None) -> np.ndarray:
    """Stationary mean intensity ``(I - Phi)^{-1} mu`` (no factor).  Several states: the occupancy-weighted ``Phi`` and ``mu`` (exact when the state changes slowly relative to the kernel memory, an approximation
    otherwise).  ``mean_weights`` is the theoretical mean mark weight per type (marked scenarios)."""
    if p.K:
        raise ValueError("closed form for no factor")
    if p.Z != 1:
        occ = np.full(p.Z, 1.0 / p.Z) if occupancy is None else np.asarray(occupancy, float)
        Phi = branching_matrix(p, data, None, occ, mean_weights)
        if spectral_radius(Phi) >= 1:
            raise ValueError("branching ratio >= 1: no stationary intensity")
        return np.linalg.solve(np.eye(p.D) - Phi, np.tensordot(occ, p.mu, axes=(0, 0)))
    Phi = branching_matrix(p, data, None, None, mean_weights)
    if spectral_radius(Phi) >= 1:
        raise ValueError("branching ratio >= 1: no stationary intensity")
    return np.linalg.solve(np.eye(p.D) - Phi, p.mu[0])


def theory_count_covariance_rate(p: HawkesParams, data: EventData | None = None) -> np.ndarray:
    """Asymptotic covariance of the counts per unit time of a stationary multivariate Hawkes process (Daley & Vere-Jones): ``(I - Phi)^{-1} diag(lambda) (I - Phi)^{-T}``.  For the univariate case
    ``lambda / (1 - n)^2`` (the variance-to-mean ratio of counts is ``1 / (1 - n)^2``)."""
    Phi = branching_matrix(p, data)
    lam = theory_mean_intensity(p, data)
    A = np.linalg.inv(np.eye(p.D) - Phi)
    return A @ np.diag(lam) @ A.T
