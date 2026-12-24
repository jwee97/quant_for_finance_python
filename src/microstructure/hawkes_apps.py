"""Applications built on a fitted Hawkes intensity: forecasting, liquidity-shock probabilities, cancellation modelling, excitation networks, market making, execution timing, and adapters to the existing
order-flow, impact and limit-order-book tools.

Everything here runs on **simulated** events (labelled) or on events the user supplies.  No result is a statement about any market: the platform ships no event-level data, so the empirical calibration of
these models is *blocked* on timestamped trades/quotes/book messages (see ``docs/hawkes_microstructure.md``).

Point-in-time: every forecast and every strategy decision at time ``t`` uses only events strictly before ``t`` (plus the covariate values at ``t``); the tests rewrite the future to prove it.

**Forecast.**  With exponential kernels the conditional expectation of the intensity solves a linear ODE in the decayed sums ``y_ij = E[R_ij]`` (``y' = A y + c``, ``m = b + L y``) started from the observed
``R_ij(t0)``: the expected counts over any horizon are a linear function of the current state, computed with a matrix exponential (Van Loan block).  The baseline and the state are held at their values at
``t0`` (future covariates are unknown).  The count distribution is *not* Poisson (clustering); distributional statements use simulation from the fitted model.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np
import pandas as pd
from scipy import linalg, stats

from ..validation.sequential_sim import wilson
from . import market_making as mm
from . import order_flow as of
from .hawkes import (Covariates, EventData, HawkesParams, _Decay, _trivial_cov, branching_matrix, fit_mle, loglik, mark_weights, spectral_radius, stability_report)
from .hawkes_sim import BOOK_TYPES, lognormal_marks, simulate_book_events, simulate_cluster, simulate_hawkes
from src.utils.timeparse import as_timestamp


# ============================================================================================================================================== forecasting
def decayed_states(data: EventData, p: HawkesParams, q) -> np.ndarray:
    """``R_ij(q)`` (len(q) x D x D): the effect of every event at or before ``q`` on the intensity of ``i`` through the exponential kernel of pair ``(i, j)``, divided by ``beta_ij alpha_ij`` (the raw
    decayed mark-weighted count).  This is the Markovian state of the process at ``q``."""
    if p.kernel != "exp":
        raise ValueError("the Markovian state exists for the exponential kernel only")
    q = np.atleast_1d(np.asarray(q, float))
    wts = mark_weights(data, p)
    out = np.zeros((len(q), p.D, p.D))
    cache = {}
    for j in range(p.D):
        for i in range(p.D):
            key = (j, float(p.beta[i, j]))
            if key not in cache:
                cache[key] = _Decay(data.times[j], wts[j][0][:, None], p.beta[i, j], False)
            out[:, i, j] = cache[key].at(q, strict=False)[0][:, 0]
    return out


def mean_weights(data: EventData, p: HawkesParams) -> np.ndarray:
    return np.array([float(w.mean()) if len(w) else 1.0 for w, _ in mark_weights(data, p)])


def baseline_at(p: HawkesParams, cov: Covariates | None, t: float) -> tuple:
    """``(b, z)``: the baseline vector and state in force at time ``t`` (held for a forecast)."""
    if cov is None:
        return p.mu[0].copy(), 0
    pc = int(cov.at(t))
    z = int(cov.state[pc])
    ex = np.exp(cov.factors[pc] @ p.kappa.T) if p.K else np.ones(p.D)
    return p.mu[z] * ex, z


def _ode(p: HawkesParams, wbar: np.ndarray, b: np.ndarray, z: int):
    D = p.D
    n = D * D
    A = np.zeros((n, n))
    c = np.zeros(n)
    L = np.zeros((D, n))
    ab = p.alpha[z] * p.beta
    for i in range(D):
        for j in range(D):
            r = i * D + j
            A[r, r] -= p.beta[i, j]
            for k in range(D):
                A[r, j * D + k] += wbar[j] * ab[j, k]
            c[r] = wbar[j] * b[j]
            L[i, r] = ab[i, j]
    return A, c, L


def _augmented(p, wbar, b, z):
    D = p.D
    n = D * D
    A, c, L = _ode(p, wbar, b, z)
    M = np.zeros((n + 1 + D, n + 1 + D))
    M[:n, :n] = A
    M[:n, n] = c
    M[n + 1:, :n] = L
    M[n + 1:, n] = b
    return M, n


def expected_counts_operator(p: HawkesParams, tau: float, wbar: np.ndarray, b: np.ndarray, z: int = 0) -> tuple:
    """``(Wy, w1)`` such that the expected number of events in ``(t0, t0 + tau]`` is ``counts = Y0 @ Wy.T + w1`` for a decayed-state vector ``Y0`` (rows ``R_ij(t0)`` flattened, shape (m, D^2))."""
    M, n = _augmented(p, wbar, b, z)
    E = linalg.expm(M * tau)
    return E[n + 1:, :n], E[n + 1:, n]


def forecast_intensity(data: EventData, p: HawkesParams, t0: float, horizon: float, n_grid: int = 100, cov: Covariates | None = None) -> dict:
    """Conditional mean intensity ``E[lambda_i(t0 + s) | events <= t0]`` on a grid of ``s in [0, horizon]``, the expected counts over the horizon, and the stationary mean for comparison.  Exponential kernel."""
    if horizon <= 0 or n_grid < 2:
        raise ValueError("horizon > 0 and n_grid >= 2")
    hist = data.truncate(t0)
    D = p.D
    y0 = decayed_states(hist, p, [t0])[0].reshape(-1)
    wbar = mean_weights(hist, p)
    b, z = baseline_at(p, cov, t0)
    M, n = _augmented(p, wbar, b, z)
    ds = horizon / (n_grid - 1)
    step = linalg.expm(M * ds)
    u = np.r_[y0, 1.0, np.zeros(D)]
    L = M[n + 1:, :n]
    path = np.empty((n_grid, D))
    counts = np.zeros((n_grid, D))
    for k in range(n_grid):
        path[k] = b + L @ u[:n]
        counts[k] = u[n + 1:]
        u = step @ u
    return {"t0": float(t0), "s": np.linspace(0, horizon, n_grid).tolist(), "mean_intensity": path.tolist(), "expected_counts_by_s": counts.tolist(), "expected_counts": counts[-1].tolist(),
            "current_intensity": (b + L @ y0).tolist(), "state_held": {"baseline": b.tolist(), "state": z}, "source": "events up to t0 only"}


def poisson_benchmark_params(data: EventData, t_end: float) -> HawkesParams:
    """Homogeneous Poisson with the rate of each component over ``[0, t_end]`` (a Hawkes model with alpha = 0)."""
    h = data.truncate(t_end)
    return HawkesParams.simple(np.maximum(h.counts / t_end, 1e-9), np.zeros((data.D, data.D)), 1.0)


def fit_benchmarks(data: EventData, t_split: float, cov: Covariates | None = None, tie: str = "shared", n_starts: int = 2) -> dict:
    """Fit on events before ``t_split`` only: ``poisson`` (homogeneous), ``cox`` (alpha = 0, factor-driven baseline, needs ``cov``), ``hawkes`` (no factor) and ``hawkes_adjusted`` (factor in the baseline, needs ``cov``).
    Returns ``{name: (params, covariates-or-None)}``; the covariates are the full-sample object (used out of sample, so they must be observable in real time)."""
    D = data.D
    train = data.truncate(t_split)
    out = {"poisson": (poisson_benchmark_params(data, t_split), None)}
    mask0 = np.zeros((D, D), bool)
    out["hawkes"] = (fit_mle(train, "exp", kernel_tie=tie, n_starts=n_starts, max_branching=0.99).params, None)
    if cov is not None and cov.K == 0 and cov.Z > 1:                                    # a state path without a factor: the state-dependent model
        ctr = cov.truncate(t_split)
        out["hawkes_state"] = (fit_mle(train, "exp", cov=ctr, kernel_tie=tie, n_starts=n_starts, max_branching=0.99).params, cov)
    if cov is not None and cov.K:
        ctr = cov.truncate(t_split)
        out["cox"] = (fit_mle(train, "exp", cov=ctr, alpha_mask=mask0, n_starts=1, max_branching=None).params, cov)
        out["hawkes_adjusted"] = (fit_mle(train, "exp", cov=ctr, kernel_tie=tie, n_starts=n_starts, max_branching=0.99).params, cov)
    return out


def predictive_scores(data: EventData, models: dict, t_split: float, block: float | None = None, reference: str = "poisson") -> dict:
    """Out-of-sample **log predictive likelihood** of the events in ``[t_split, T]`` given the past, for every model (the exact one-step-ahead predictive density of the whole path, the proper score for a
    point process), split into consecutive blocks so that differences carry a standard error.  ``models`` maps a name to ``(params, covariates or None)``.  Models must have been estimated on data
    before ``t_split``.  The difference to ``reference`` is reported per event with a block-based standard error (blocks are treated as independent, which is approximate for clustered flow)."""
    if not 0 < t_split < data.T:
        raise ValueError("t_split must lie inside (0, T)")
    block = block or (data.T - t_split) / 10.0
    edges = np.arange(t_split, data.T + 1e-9, block)
    if edges[-1] < data.T - 1e-9:
        edges = np.r_[edges, data.T]
    n_test = sum(int((t >= t_split).sum()) for t in data.times)
    per_block = {}
    totals = {}
    for name, (p, cov) in models.items():
        lls = []
        for a, b in zip(edges[:-1], edges[1:]):
            d = data.truncate(b)
            c = cov.truncate(b) if cov is not None else None
            lls.append(loglik(d, p, c, t_start=a))                                    # events in [a, b] given the past before a (an event exactly at a block edge is a measure-zero tie)
        per_block[name] = np.array(lls)
        totals[name] = float(np.sum(lls))
    ref = per_block[reference]
    n_blocks = len(ref)
    rows = {}
    for name, lls in per_block.items():
        diff = lls - ref
        se = float(diff.std(ddof=1) / math.sqrt(n_blocks)) if n_blocks > 1 else float("nan")
        rows[name] = {"loglik": totals[name], "loglik_per_event": totals[name] / max(n_test, 1), "gain_vs_reference": float(diff.sum()), "gain_per_event": float(diff.sum() / max(n_test, 1)),
                      "gain_per_event_se": se / max(n_test / n_blocks, 1e-9) if np.isfinite(se) else None, "blocks_better": int((diff > 0).sum()), "n_blocks": n_blocks}
    return {"reference": reference, "n_test_events": n_test, "t_split": t_split, "models": rows, "block_scores": {k: v.tolist() for k, v in per_block.items()}, "block_edges": edges.tolist(),
            "note": "log predictive likelihood of the test-segment events given their past: higher is better; simulated data unless the events were supplied"}


@checked_counts(positive=('horizon',))
def forecast_evaluation(data: EventData, p: HawkesParams, t_split: float, horizon: float, components=None, cov: Covariates | None = None, max_origins: int = 200) -> dict:
    """Out-of-sample **count forecasts**: at origins ``t0 = t_split + k * horizon`` forecast the number of events of each component in ``(t0, t0 + horizon]`` from the past only (the Hawkes expected counts) and
    from the homogeneous Poisson rate of the training segment, and compare with the realised counts (MAE, RMSE and the ratio of Hawkes to Poisson squared error)."""
    D = data.D
    comps = list(range(D)) if components is None else list(components)
    origins = []
    t0 = t_split
    while t0 + horizon <= data.T + 1e-12 and len(origins) < max_origins:
        origins.append(t0)
        t0 += horizon
    if len(origins) < 3:
        raise ValueError("the test segment is too short for three forecast origins")
    origins = np.array(origins)
    Y0 = decayed_states(data, p, origins).reshape(len(origins), -1)                    # R at t0 uses events <= t0 only
    f = np.zeros((len(origins), D))
    for k, t in enumerate(origins):
        b, z = baseline_at(p, cov.truncate(t) if cov is not None else None, t)
        Wy, w1 = expected_counts_operator(p, horizon, mean_weights(data.truncate(t), p), b, z)
        f[k] = Y0[k] @ Wy.T + w1
    base_rate = data.truncate(t_split).counts / t_split
    real = np.array([[int(((tt > t) & (tt <= t + horizon)).sum()) for tt in data.times] for t in origins])
    pois = np.tile(base_rate * horizon, (len(origins), 1))
    res = {}
    for i in comps:
        e_h, e_p = real[:, i] - f[:, i], real[:, i] - pois[:, i]
        res[data.names[i]] = {"mae_hawkes": float(np.abs(e_h).mean()), "mae_poisson": float(np.abs(e_p).mean()), "rmse_hawkes": float(np.sqrt((e_h ** 2).mean())), "rmse_poisson": float(np.sqrt((e_p ** 2).mean())),
                              "mse_ratio_hawkes_to_poisson": float((e_h ** 2).mean() / max((e_p ** 2).mean(), 1e-300)), "mean_realised": float(real[:, i].mean()), "mean_forecast": float(f[:, i].mean())}
    return {"origins": origins.tolist(), "horizon": horizon, "components": {data.names[i]: {"forecast": f[:, i].tolist(), "poisson": pois[:, i].tolist(), "realised": real[:, i].tolist()} for i in comps}, "metrics": res,
            "note": "forecast for the window after each origin uses only events up to the origin"}


@checked_counts(positive=('horizon',))
def burst_probability(data: EventData, p: HawkesParams, t0: float, horizon: float, count_threshold: int, components=None, n_sims: int = 400, seed: int = 0, cov: Covariates | None = None) -> dict:
    """Probability that the number of events (of the chosen components, summed) in ``(t0, t0 + horizon]`` reaches ``count_threshold``: Monte Carlo from the fitted model started at the observed state
    (a *liquidity shock* is a burst of order flow; the count is observable, the intensity is not).  Wilson interval for the Monte Carlo error.  Exponential kernel."""
    hist = data.truncate(t0)
    comps = list(range(p.D)) if components is None else list(components)
    R0 = decayed_states(hist, p, [t0])[0]
    c = cov.truncate(t0 + horizon) if cov is not None and cov.edges[-1] >= t0 + horizon else cov
    hits = 0
    counts = np.empty(n_sims, int)
    for s in range(n_sims):
        ev = simulate_hawkes(p, t0 + horizon, seed=seed + s, cov=c, R0=R0, t0=t0, max_events=50_000, mark_sampler=None)
        counts[s] = sum(len(ev.times[i]) for i in comps)
    hits = int((counts >= count_threshold).sum())
    w = wilson(hits, n_sims)
    return {"probability": w[0], "wilson95": [w[1], w[2]], "n_sims": n_sims, "mean_count": float(counts.mean()), "count_threshold": int(count_threshold), "t0": t0, "horizon": horizon}


@checked_counts(positive=('horizon',))
def liquidity_shock_evaluation(data: EventData, p: HawkesParams, t_split: float, horizon: float, quantile: float = 0.9, components=None, n_sims: int = 200, max_origins: int = 40, seed: int = 0,
                               cov: Covariates | None = None) -> dict:
    """Out-of-sample forecast of the event ``{count in the next window >= c}`` where ``c`` is the ``quantile`` of the window counts in the **training** segment.  The Hawkes model's Monte Carlo probability at
    each origin is scored (Brier, log-loss, reliability bins) against the realised outcome, next to the training base rate (climatology) and the homogeneous-Poisson probability."""
    comps = list(range(data.D)) if components is None else list(components)
    train_edges = np.arange(0.0, t_split + 1e-9, horizon)
    tr = np.array([sum(int(((data.times[i] >= a) & (data.times[i] < b)).sum()) for i in comps) for a, b in zip(train_edges[:-1], train_edges[1:])])
    if len(tr) < 10:
        raise ValueError("fewer than 10 training windows")
    c = int(max(np.ceil(np.quantile(tr, quantile)), 1))
    base_rate = float((tr >= c).mean())
    rate = sum(len(data.times[i][data.times[i] < t_split]) for i in comps) / t_split
    pois_p = float(stats.poisson.sf(c - 1, rate * horizon))
    origins = []
    t0 = t_split
    while t0 + horizon <= data.T + 1e-12 and len(origins) < max_origins:
        origins.append(t0)
        t0 += horizon
    if len(origins) < 5:
        raise ValueError("fewer than 5 forecast origins")
    pf, y = [], []
    for k, t in enumerate(origins):
        pb = burst_probability(data, p, t, horizon, c, comps, n_sims, seed + 7919 * k, cov)
        pf.append(pb["probability"])
        y.append(int(sum(int(((data.times[i] > t) & (data.times[i] <= t + horizon)).sum()) for i in comps) >= c))
    pf, y = np.array(pf), np.array(y)

    def brier(q):
        return float(((np.asarray(q) - y) ** 2).mean())

    def logloss(q):
        q = np.clip(np.asarray(q, float), 1e-3, 1 - 1e-3)
        return float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())

    bins = np.linspace(0, 1, 6)
    rel = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (pf >= a) & ((pf < b) | (b == 1.0))
        if m.any():
            rel.append({"forecast_mean": float(pf[m].mean()), "observed_frequency": float(y[m].mean()), "n": int(m.sum())})
    d = (pf - y) ** 2 - (base_rate - y) ** 2
    return {"count_threshold": c, "quantile": quantile, "horizon": horizon, "n_origins": len(origins), "realised_frequency": float(y.mean()), "base_rate_train": base_rate, "poisson_probability": pois_p,
            "brier": {"hawkes": brier(pf), "climatology": brier(np.full(len(y), base_rate)), "poisson": brier(np.full(len(y), pois_p))},
            "logloss": {"hawkes": logloss(pf), "climatology": logloss(np.full(len(y), base_rate)), "poisson": logloss(np.full(len(y), pois_p))},
            "brier_difference_vs_climatology": {"mean": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d)))}, "reliability": rel, "forecasts": pf.tolist(), "outcomes": y.tolist(), "origins": origins,
            "note": "origins are non-overlapping windows; the sample is small by construction (capped for speed): read the standard error, not only the point difference"}


# ============================================================================================================================================== order cancellation
def cancellation_study(T: float = 250.0, seed: int = 0, theta_cancel: float = 0.06, gamma_size: float = 0.3, std_errors: bool = True, **book_kw) -> dict:
    """Marked order-book Hawkes model with queue-dependent cancellation on a synthetic event stream: the cancellation baseline is ``mu_c q(t)^kappa`` (``kappa = 1`` is the 'each resting order is cancelled at
    rate theta' model of the zero-intelligence book), with the queue ``q`` observed.  The six event types are fitted jointly with free excitation (shared decay), size marks on the market orders, and loadings
    ``kappa`` free for the two cancellation types only.  Reports the estimated ``kappa`` and ``theta = mu_c`` against the truth, a Wald test of ``kappa = 1``, and the likelihood-ratio test against a
    *queue-independent* cancellation rate (kappa = 0), and the same fit with the queue ignored."""
    ev, cov, info = simulate_book_events(T, seed, theta_cancel=theta_cancel, gamma_size=gamma_size, **book_kw)
    D = 6
    kmask = np.zeros((D, 2), bool)
    kmask[4, 0] = True
    kmask[5, 1] = True
    gmask = np.zeros(D, bool)
    gmask[[2, 3]] = True
    init = HawkesParams.simple(np.full(D, 0.3), np.full((D, D), 0.02), 6.0, kappa=np.zeros((D, 2)), gamma=np.zeros(D), mark_ref=np.array([1.0 if k not in (2, 3) else float(ev.marks[k].mean()) for k in range(D)]))
    full = fit_mle(ev, "exp", cov=cov, kernel_tie="shared", marked=True, kappa_mask=kmask, gamma_mask=gmask, init=init, n_starts=1, std_errors=std_errors, max_branching=0.99)
    nocov = fit_mle(ev, "exp", cov=None, kernel_tie="shared", marked=True, gamma_mask=gmask, init=init.copy(kappa=np.zeros((D, 0))), n_starts=1, max_branching=0.99)
    k = full.params.kappa
    se = full.standard_errors["kappa"] if full.standard_errors and full.standard_errors.get("available") else None
    kap_est = [float(k[4, 0]), float(k[5, 1])]
    kap_se = [se[4][0], se[5][1]] if se else [None, None]
    lr = 2.0 * (full.loglik - nocov.loglik)
    out = {"label": "simulated", "T": T, "n_events": ev.n, "counts": dict(zip(BOOK_TYPES, ev.counts.tolist())), "true": {"theta_cancel": theta_cancel, "kappa": 1.0, "gamma_size": gamma_size},
           "estimated": {"kappa_bid": kap_est[0], "kappa_ask": kap_est[1], "kappa_se": kap_se, "theta_bid": float(full.params.mu[0, 4]), "theta_ask": float(full.params.mu[0, 5]),
                         "gamma_market_sell": float(full.params.gamma[2]), "gamma_market_buy": float(full.params.gamma[3])},
           "wald_kappa_equals_1": [None if s is None or not s else float((e - 1.0) / s) for e, s in zip(kap_est, kap_se)],
           "lr_queue_dependence": {"statistic": float(lr), "df": 2, "p_value": float(stats.chi2.sf(max(lr, 0.0), 2)), "loglik_with_queue": full.loglik, "loglik_queue_ignored": nocov.loglik},
           "branching_ratio": full.branching_ratio, "types": BOOK_TYPES,
           "note": "kappa = 1 means the cancellation intensity of a side is proportional to the number of resting orders at its touch; the queue is an observable in this synthetic stream"}
    return out


# ============================================================================================================================================== networks
def excitation_network(p: HawkesParams, names, data: EventData | None = None, standard_errors: dict | None = None, threshold: float = 0.02, truth: np.ndarray | None = None, occupancy=None) -> dict:
    """Directed excitation graph from the kernel-integral matrix ``Phi``: an edge ``j -> i`` has weight ``Phi_ij`` (expected direct offspring of type ``i`` per ``j`` event).  Node summaries: in/out
    strength (self-loops excluded), self-excitation, Perron eigenvector (the long-run share of the endogenous activity attributed to each node), density and reciprocity of the edges above ``threshold``,
    and, when standard errors of ``alpha`` are supplied, the z-statistic of each edge.  With ``truth`` (a known ``Phi``) precision and recall of the detected edge set are reported."""
    Phi = branching_matrix(p, data, None, occupancy)
    D = p.D
    off = ~np.eye(D, dtype=bool)
    edges = []
    se_a = np.array(standard_errors["alpha"][0]) if standard_errors and standard_errors.get("available") else None
    for i in range(D):
        for j in range(D):
            if i == j:
                continue
            e = {"source": names[j], "target": names[i], "weight": float(Phi[i, j]), "detected": bool(Phi[i, j] > threshold)}
            if se_a is not None and np.isfinite(se_a[i, j]) and p.alpha[0, i, j] > 0:
                e["z"] = float(p.alpha[0, i, j] / se_a[i, j])
            edges.append(e)
    w, v = np.linalg.eig(Phi)
    k = int(np.argmax(w.real))
    perron = np.abs(v[:, k].real)
    perron = perron / perron.sum() if perron.sum() > 0 else perron
    det = (Phi > threshold) & off
    n_edges = int(det.sum())
    recip = float((det & det.T).sum() / max(n_edges, 1))
    nodes = [{"name": names[i], "self_excitation": float(Phi[i, i]), "in_strength": float(Phi[i, :][off[i]].sum()), "out_strength": float(Phi[:, i][off[:, i]].sum()), "perron_share": float(perron[i])} for i in range(D)]
    out = {"nodes": nodes, "edges": edges, "phi": Phi.tolist(), "names": list(names), "branching_ratio": spectral_radius(Phi), "n_edges_detected": n_edges, "density": n_edges / max(D * (D - 1), 1), "reciprocity": recip,
           "threshold": threshold}
    if truth is not None:
        t = (np.asarray(truth) > threshold) & off
        tp, fp, fn = int((det & t).sum()), int((det & ~t).sum()), int((~det & t & off).sum())
        out["edge_recovery"] = {"true_edges": int(t.sum()), "true_positive": tp, "false_positive": fp, "false_negative": fn, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}
    return out


def cross_asset_study(n_assets: int = 4, T: float = 400.0, seed: int = 0, common_factor_sd: float = 0.0, theta: float = 0.7, edges=((0, 1, 0.25), (1, 2, 0.2)), self_exc: float = 0.25, threshold: float = 0.05,
                      beta: float = 6.0, base_rate: float = 0.7, std_errors: bool = True) -> dict:
    """Multi-asset trade-arrival model with a known cross-excitation network ``edges = ((source, target, branching), ...)`` and, if ``common_factor_sd > 0``, a common market-wide factor entering all
    baselines.  Fits the plain multivariate Hawkes model and (if there is a factor) the factor-adjusted model on the same events and summarises each as an excitation network, with edge recovery against
    the truth.  Synthetic."""
    D = n_assets
    alpha = np.eye(D) * self_exc
    for s, t, w in edges:
        if not (0 <= s < D and 0 <= t < D and s != t):
            raise ValueError("an edge needs distinct assets inside the universe")
        alpha[t, s] = w
    if spectral_radius(alpha) >= 0.95:
        raise ValueError("the requested network is too close to critical")
    names = [f"asset{i}" for i in range(D)]
    kap = np.linspace(1.0, 0.7, D).reshape(D, 1)
    rng_seed = seed
    if common_factor_sd > 0:
        from .hawkes_sim import simulate_cox_loggaussian
        _, cov0, info = simulate_cox_loggaussian(T, np.full(D, base_rate), np.ones(D), sd=common_factor_sd, theta=theta, seed=rng_seed)
        cov = Covariates(cov0.edges, cov0.state, cov0.factors)
        p = HawkesParams.simple(np.full(D, base_rate) * np.exp(-0.5 * kap.ravel() ** 2 * common_factor_sd ** 2) * (1 - 0.0), alpha, beta, kappa=kap)
        ev = simulate_hawkes(p, T, seed=seed + 1, cov=cov, names=names)
    else:
        cov = None
        p = HawkesParams.simple(np.full(D, base_rate), alpha, beta)
        ev = simulate_hawkes(p, T, seed=seed + 1, names=names)
    truth = alpha
    res = {"label": "simulated", "T": T, "n_events": ev.n, "true_network": excitation_network(p, names, None, None, threshold, truth)["edges"], "specifications": {}}
    plain = fit_mle(ev, "exp", kernel_tie="shared", n_starts=2, std_errors=std_errors, max_branching=0.99)
    res["specifications"]["plain"] = excitation_network(plain.params, names, ev, plain.standard_errors, threshold, truth)
    res["specifications"]["plain"]["branching_ratio_fit"] = plain.branching_ratio
    if cov is not None:
        adj = fit_mle(ev, "exp", cov=cov, kernel_tie="shared", n_starts=2, std_errors=std_errors, max_branching=0.99)
        res["specifications"]["factor_adjusted"] = excitation_network(adj.params, names, ev, adj.standard_errors, threshold, truth)
        res["specifications"]["factor_adjusted"]["branching_ratio_fit"] = adj.branching_ratio
    res["notes"] = ["the factor path used by the adjusted fit is the true simulated factor treated as observed (oracle)", "edge weights are Phi_ij = alpha_ij: expected direct offspring in i per event in j"]
    return res


def order_book_network_study(T: float = 250.0, seed: int = 0, threshold: float = 0.05) -> dict:
    """Excitation network among the six order-book event types of a synthetic stream (limit/market/cancel on each side), fitted with size marks and the queue covariates, next to the known generating network."""
    ev, cov, info = simulate_book_events(T, seed)
    D = 6
    kmask = np.zeros((D, 2), bool)
    kmask[4, 0] = kmask[5, 1] = True
    gmask = np.zeros(D, bool)
    gmask[[2, 3]] = True
    init = HawkesParams.simple(np.full(D, 0.3), np.full((D, D), 0.02), 6.0, kappa=np.zeros((D, 2)), gamma=np.zeros(D), mark_ref=np.array([1.0 if k not in (2, 3) else float(ev.marks[k].mean()) for k in range(D)]))
    f = fit_mle(ev, "exp", cov=cov, kernel_tie="shared", marked=True, kappa_mask=kmask, gamma_mask=gmask, init=init, n_starts=1, std_errors=False, max_branching=0.99)
    truth = np.array(info["alpha"])
    net = excitation_network(f.params, BOOK_TYPES, ev, None, threshold, truth)
    net["label"] = "simulated"
    net["n_events"] = ev.n
    net["true_phi"] = truth.tolist()
    net["note"] = "illustrative synthetic structure (see book_default_params); the recovered network is a statement about the simulator, not about any exchange"
    return net


# ============================================================================================================================================== synthetic flow world (market making and execution)
class FlowWorld:
    """Synthetic order-flow world used by the two strategy studies: market sell and market buy orders form a bivariate Hawkes process (one-sided bursts are the 'toxic' flow); every market order moves
    the mid by ``iota`` in its direction (permanent signed impact), plus a diffusion ``sigma``.  ``iota = 0`` removes the information content of the flow (a placebo)."""

    def __init__(self, mu: float = 0.6, self_exc: float = 0.5, cross_exc: float = 0.05, beta: float = 5.0, iota: float = 0.1, sigma: float = 0.3, s0: float = 100.0):
        self.params = HawkesParams.simple([mu, mu], [[self_exc, cross_exc], [cross_exc, self_exc]], beta, )
        self.iota, self.sigma, self.s0 = iota, sigma, s0
        if spectral_radius(branching_matrix(self.params)) >= 0.95:
            raise ValueError("flow too close to critical")

    def flow(self, T: float, seed: int) -> EventData:
        return simulate_cluster(self.params, T, seed=seed, names=["market_sell", "market_buy"])


def _impact_drift_forecast(ev: EventData, p: HawkesParams, grid: np.ndarray, horizon_tau: float) -> tuple:
    """Causal inputs on a decision grid: for every decision time ``q`` the current intensities (events strictly before ``q``) and the expected net signed flow over the next ``horizon_tau`` from the
    forecast operator, ``E[N_buy - N_sell]``."""
    Y0 = decayed_states(ev, p, grid - 1e-12).reshape(len(grid), -1)                    # state from events strictly before each decision time
    wbar = np.ones(p.D)
    Wy, w1 = expected_counts_operator(p, horizon_tau, wbar, p.mu[0], 0)
    cnt = Y0 @ Wy.T + w1
    from .hawkes import intensity_at
    lam = intensity_at(ev, p, grid)
    return lam, cnt


@checked_counts(positive=('forecast_horizon', 'dt'))
def market_making_study(n_paths: int = 100, T: float = 40.0, dt: float = 0.1, gamma: float = 0.1, k: float = 1.5, seed: int = 0, fit_T: float = 300.0, world: FlowWorld | None = None, forecast_horizon: float = 0.5,
                        max_inventory: float | None = None) -> dict:
    """Avellaneda-Stoikov quoting against Hawkes-driven synthetic flow, with three policies on common random numbers:

    * ``as_naive``: the existing :func:`~src.microstructure.market_making.as_quotes` with the diffusive volatility only;
    * ``as_unconditional``: the same with the *unconditional* variance of the price including the flow, ``sigma^2 + iota^2 (lambda_buy + lambda_sell)`` at the stationary mean intensity;
    * ``as_intensity_aware``: the variance uses the *current* fitted intensities and the reservation price is shifted by the expected impact of the forecast net flow ``iota E[N_buy - N_sell]`` over
      ``forecast_horizon`` (flow that is about to push the price against a resting quote).

    The Hawkes parameters used by the intensity-aware policy are **fitted by maximum likelihood on an independent synthetic path** (``fit_T``), not read off the generating model.  A market order
    of the opposite side reaches a quote at distance ``delta`` with probability ``exp(-k delta)``.  The study reports the mean and standard deviation of terminal wealth, inventory risk and fills, and paired
    differences with standard errors.  It is a synthetic comparison of quoting rules under stated assumptions; it makes no claim about profit in any market."""
    w = world or FlowWorld()
    train = w.flow(fit_T, seed + 10_000)
    fit = fit_mle(train, "exp", kernel_tie="shared", n_starts=2, max_branching=0.99)
    p_hat = fit.params
    lam_bar = np.linalg.solve(np.eye(2) - branching_matrix(p_hat), p_hat.mu[0])
    sig_u2 = w.sigma ** 2 + w.iota ** 2 * lam_bar.sum()
    steps = int(round(T / dt))
    grid = np.arange(steps) * dt
    names = ["as_naive", "as_unconditional", "as_intensity_aware"]
    out = {n: {"wealth": np.zeros(n_paths), "mean_abs_q": np.zeros(n_paths), "fills": np.zeros(n_paths), "final_q": np.zeros(n_paths), "max_abs_q": np.zeros(n_paths)} for n in names}
    for r in range(n_paths):
        ev = w.flow(T, seed + r)
        rng = np.random.default_rng(seed + 500_000 + r)
        z = rng.standard_normal(steps)
        u = rng.random((steps, 2, 2))                                                   # acceptance uniforms (per step, per order slot): sell/buy first-arrival draws
        lam, cnt = _impact_drift_forecast(ev, p_hat, grid, forecast_horizon)
        sell_idx = np.searchsorted(ev.times[0], grid, side="left")
        buy_idx = np.searchsorted(ev.times[1], grid, side="left")
        sell_end = np.searchsorted(ev.times[0], grid + dt, side="left")
        buy_end = np.searchsorted(ev.times[1], grid + dt, side="left")
        accept_u = rng.random(len(ev.times[0]) + len(ev.times[1]) + 2)                  # one acceptance draw per market order (same across policies)
        for name in names:
            S, q, cash, fills, absq, maxq = w.s0, 0.0, 0.0, 0, 0.0, 0.0
            for s in range(steps):
                tl = T - grid[s]
                if name == "as_naive":
                    bid, ask = mm.as_quotes(S, q, gamma, w.sigma, k, tl)
                elif name == "as_unconditional":
                    bid, ask = mm.as_quotes(S, q, gamma, math.sqrt(sig_u2), k, tl)
                else:
                    var_now = w.sigma ** 2 + w.iota ** 2 * lam[s].sum()
                    shift = w.iota * (cnt[s, 1] - cnt[s, 0])
                    bid, ask = mm.as_quotes(S + shift, q, gamma, math.sqrt(var_now), k, tl)
                d_b, d_a = max(S - bid, 1e-6), max(ask - S, 1e-6)
                if max_inventory is not None:
                    pb_ok, pa_ok = q < max_inventory, q > -max_inventory
                else:
                    pb_ok = pa_ok = True
                for e in range(sell_idx[s], sell_end[s]):                                 # market sells hit our bid
                    if pb_ok and accept_u[e] < math.exp(-k * d_b):
                        q += 1.0
                        cash -= bid
                        fills += 1
                for e in range(buy_idx[s], buy_end[s]):
                    if pa_ok and accept_u[len(ev.times[0]) + e] < math.exp(-k * d_a):
                        q -= 1.0
                        cash += ask
                        fills += 1
                S = S + w.sigma * math.sqrt(dt) * z[s] + w.iota * ((buy_end[s] - buy_idx[s]) - (sell_end[s] - sell_idx[s]))
                absq += abs(q)
                maxq = max(maxq, abs(q))
            out[name]["wealth"][r] = cash + q * S - 0.0
            out[name]["mean_abs_q"][r] = absq / steps
            out[name]["fills"][r] = fills
            out[name]["final_q"][r] = q
            out[name]["max_abs_q"][r] = maxq
    summary = {}
    for name in names:
        o = out[name]
        summary[name] = {"mean_wealth": float(o["wealth"].mean()), "sd_wealth": float(o["wealth"].std(ddof=1)), "mean_wealth_se": float(o["wealth"].std(ddof=1) / math.sqrt(n_paths)), "mean_abs_inventory": float(o["mean_abs_q"].mean()),
                         "sd_terminal_inventory": float(o["final_q"].std(ddof=1)), "mean_fills": float(o["fills"].mean()), "mean_max_abs_inventory": float(o["max_abs_q"].mean())}
    paired = {}
    for a, b in (("as_intensity_aware", "as_naive"), ("as_intensity_aware", "as_unconditional")):
        for key, label in (("wealth", "wealth"), ("mean_abs_q", "mean_abs_inventory"), ("max_abs_q", "max_abs_inventory")):
            d = out[a][key] - out[b][key]
            paired[f"{a}_minus_{b}:{label}"] = {"mean": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(n_paths))}
        d2 = (out[a]["wealth"] - out[a]["wealth"].mean()) ** 2 - (out[b]["wealth"] - out[b]["wealth"].mean()) ** 2
        paired[f"{a}_minus_{b}:wealth_variance"] = {"mean": float(d2.mean()), "se": float(d2.std(ddof=1) / math.sqrt(n_paths))}
    return {"label": "simulated", "n_paths": n_paths, "T": T, "design": {"gamma": gamma, "k": k, "dt": dt, "iota": w.iota, "sigma": w.sigma, "forecast_horizon": forecast_horizon, "flow": "bivariate Hawkes market sell/buy"},
            "fitted_flow": {"branching_ratio": fit.branching_ratio, "mu": p_hat.mu[0].tolist(), "true_branching_ratio": spectral_radius(branching_matrix(w.params)), "stationary_intensity": lam_bar.tolist()},
            "policies": summary, "paired_differences": paired, "wealth_samples": {n: out[n]["wealth"].tolist() for n in names},
            "notes": ["synthetic comparison on common random numbers; the sign and size of every difference depends on the assumed impact iota and flow clustering, and no profit claim is made",
                      "quotes are held fixed within a step; the maker sees only events strictly before the step; the Hawkes parameters are fitted on an independent simulated sample",
                      "set iota = 0 for the placebo in which flow carries no price information"]}


@checked_counts(positive=('n_paths',), whole=('n_paths',))
def execution_timing_study(n_paths: int = 150, T: float = 20.0, n_slices: int = 20, shares: float = 100.0, eta: float = 0.02, gamma_perm: float = 0.0005, seed: int = 0, fit_T: float = 300.0,
                           world: FlowWorld | None = None, sensitivity: float = 1.0, lo: float = 0.25, hi: float = 4.0, depletion: float = 1.0, risk_aversion: float = 3e-4) -> dict:
    """Sell ``shares`` over ``n_slices`` equal slices of ``[0, T]`` and compare, on common random numbers, three rules that decide the size of each slice from the fitted Hawkes forecast made at the slice
    start (events strictly before it):

    * ``twap``: equal slices;
    * ``avoid_intensity``: size proportional to ``clip((lambda_bar_total / lambda_hat_total)^s, lo, hi)`` -- trade less while the *total* market-order intensity is forecast to be high (low predicted
      toxic/competing flow), more when it is calm;
    * ``accelerate_adverse``: size proportional to ``clip((lambda_hat_sell / lambda_bar_sell)^s, lo, hi)`` -- trade MORE ahead of forecast sell pressure (the opposite reaction);
    * ``ac_discrete``: the exact discrete-time Almgren-Chriss schedule (``eta~ = eta - gamma tau / 2``, discrete ``kappa``; non-adaptive, risk aversion ``risk_aversion``) as a benchmark that does not use the flow forecast.

    The last slice always completes the order.  **Two channels** make intensity matter in the synthetic world and the study isolates them in four scenarios: *depletion* (the temporary impact of our
    slice is multiplied by ``1 + depletion * max(realised total intensity / mean - 1, 0)`` -- a hit book costs more) and *information* (every market order moves the mid by ``iota`` in its direction, so
    forecast sell pressure predicts a falling price).  The two reactions have opposite signs for the information channel, which is why 'avoid toxic flow' is not a free lunch: in a world where flow
    moves the price permanently the profitable reaction for a seller is to trade before the adverse flow.  Reports the shortfall (price units per share, positive = cost) with paired differences and
    standard errors in each scenario, including the placebo with neither channel.  Synthetic; the TWAP arm is cross-checked against :func:`src.microstructure.execution.implementation_shortfall`."""
    w = world or FlowWorld(iota=0.15, sigma=0.4)
    train = w.flow(fit_T, seed + 20_000)
    p_hat = fit_mle(train, "exp", kernel_tie="shared", n_starts=2, max_branching=0.99).params
    lam_bar = np.linalg.solve(np.eye(2) - branching_matrix(p_hat), p_hat.mu[0])
    tau = T / n_slices
    grid = np.arange(n_slices) * tau
    Wy, w1 = expected_counts_operator(p_hat, tau, np.ones(2), p_hat.mu[0], 0)
    scenarios = {"placebo": (0.0, 0.0), "depletion_only": (0.0, depletion), "information_only": (w.iota, 0.0), "both": (w.iota, depletion)}
    policies = ("twap", "avoid_intensity", "accelerate_adverse", "ac_discrete")
    from .execution import almgren_chriss_schedule

    ac_trades = almgren_chriss_schedule(shares, T, n_slices, w.sigma, eta, risk_aversion, gamma=gamma_perm, discrete=True)["trade"].to_numpy()[1:]
    res = {}
    for label, (iota, dep) in scenarios.items():
        sf = {k: np.zeros(n_paths) for k in policies}
        for r in range(n_paths):
            ev = w.flow(T, seed + r)
            rng = np.random.default_rng(seed + 900_000 + r)
            zz = rng.standard_normal(n_slices)
            Y0 = decayed_states(ev, p_hat, grid - 1e-12).reshape(n_slices, -1)
            cnt = Y0 @ Wy.T + w1                                                      # forecast of events in the coming slice (sell, buy), from the past only
            f_tot, f_sell = cnt.sum(axis=1) / tau, cnt[:, 0] / tau
            n_s = np.searchsorted(ev.times[0], grid + tau, side="left") - np.searchsorted(ev.times[0], grid, side="left")
            n_b = np.searchsorted(ev.times[1], grid + tau, side="left") - np.searchsorted(ev.times[1], grid, side="left")
            real_ratio = (n_s + n_b) / tau / lam_bar.sum()
            for name in policies:
                S, remaining, proceeds = w.s0, shares, 0.0
                for s in range(n_slices):
                    if s == n_slices - 1:
                        x = remaining
                    elif name == "twap":
                        x = remaining / (n_slices - s)
                    elif name == "ac_discrete":
                        x = min(remaining, float(ac_trades[s]))
                    elif name == "avoid_intensity":
                        x = min(remaining, float(np.clip((lam_bar.sum() / max(f_tot[s], 1e-9)) ** sensitivity, lo, hi)) * remaining / (n_slices - s))
                    else:
                        x = min(remaining, float(np.clip((max(f_sell[s], 1e-9) / lam_bar[0]) ** sensitivity, lo, hi)) * remaining / (n_slices - s))
                    mult = 1.0 + dep * max(real_ratio[s] - 1.0, 0.0)
                    proceeds += x * (S - eta * mult * x / tau)
                    remaining -= x
                    S = S + w.sigma * math.sqrt(tau) * zz[s] + iota * (n_b[s] - n_s[s]) - gamma_perm * x
                sf[name][r] = (shares * w.s0 - proceeds) / shares
        entry = {k: {"mean_shortfall": float(v.mean()), "sd": float(v.std(ddof=1))} for k, v in sf.items()}
        for k in ("avoid_intensity", "accelerate_adverse", "ac_discrete"):
            d = sf[k] - sf["twap"]
            entry[k]["minus_twap"] = {"mean": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(n_paths)), "share_paths_cheaper": float((d < 0).mean())}
        entry["iota"], entry["depletion"] = iota, dep
        res[label] = entry
    return {"label": "simulated", "n_paths": n_paths, "n_slices": n_slices, "T": T, "shares": shares, "design": {"eta": eta, "gamma_perm": gamma_perm, "sensitivity": sensitivity, "clip": [lo, hi], "iota": w.iota, "depletion": depletion, "risk_aversion": risk_aversion},
            "exact_twap_expected_shortfall_without_flow": (0.5 * gamma_perm * (shares ** 2 - shares ** 2 / n_slices) + eta * shares ** 2 / T) / shares,
            "fitted_branching_ratio": float(spectral_radius(branching_matrix(p_hat))), "scenarios": res,
            "notes": ["shortfall = (shares * arrival mid - proceeds) / shares: positive is a cost; lower is better; negative differences favour the rule over TWAP",
                      "unequal slices pay a convexity penalty on the temporary impact (the placebo shows it), so a rule must earn more than that",
                      "synthetic: any gain exists only because the simulated flow depletes or moves the simulated book; the placebo shows the rules do nothing when intensity carries no information about cost",
                      "the Hawkes parameters used by the rules are fitted on an independent simulated sample, and every decision uses events strictly before the slice"]}


# ============================================================================================================================================== adapters to the existing microstructure tools
def trades_to_events(times, price, size=None, sign=None, bid=None, ask=None, T: float | None = None, origin=None, source: str = "user_file") -> EventData:
    """User-supplied trade records to a two-component event set ``[sell, buy]`` with size marks.  Direction comes from ``sign`` if given, else the Lee-Ready rule (``bid``/``ask`` quotes prevailing just before each
    trade) or the tick rule; trades whose direction is undefined (the first, under the tick rule) are dropped and counted in ``info``.  ``times`` are numbers (seconds) or datetimes (converted to seconds
    since ``origin`` or the first trade)."""
    t = pd.Series(times)
    if np.issubdtype(t.dtype, np.datetime64):
        o = as_timestamp(origin) if origin is not None else t.iloc[0]
        tt = (t - o).dt.total_seconds().to_numpy()
    else:
        tt = t.to_numpy(float) - (float(origin) if origin is not None else 0.0)
    px = pd.Series(np.asarray(price, float))
    if len(tt) != len(px):
        raise ValueError("times and price must have the same length")
    if np.any(np.diff(tt) < 0):
        raise ValueError("trades must be time-ordered")
    if sign is not None:
        sg = pd.Series(np.asarray(sign, float))
        if not set(np.unique(sg.dropna())) <= {-1.0, 1.0}:
            raise ValueError("sign must be +1 / -1")
    elif bid is not None and ask is not None:
        sg = of.lee_ready(px, pd.Series(np.asarray(bid, float)), pd.Series(np.asarray(ask, float)))
    else:
        sg = of.tick_rule(px)
    ok = sg.notna().to_numpy()
    sz = np.ones(len(tt)) if size is None else np.asarray(size, float)
    if np.any(sz <= 0):
        raise ValueError("sizes must be positive")
    horizon = float(T) if T is not None else float(tt.max()) + 1e-9
    ev = EventData.from_stream(tt[ok], (sg[ok].to_numpy() > 0).astype(int), horizon, 2, sz[ok], ["market_sell", "market_buy"], source)
    return ev


def lob_frame_to_events(df: pd.DataFrame, source: str = "simulated") -> EventData:
    """Events of :func:`src.microstructure.lob.simulate_lob` as five components ``limit_buy, limit_sell, cancel, market_buy, market_sell`` (``none`` events dropped)."""
    kinds = ["limit_buy", "limit_sell", "cancel", "market_buy", "market_sell"]
    d = df[df["event"].isin(kinds)]
    typ = d["event"].map({k: i for i, k in enumerate(kinds)}).to_numpy()
    return EventData.from_stream(d["time"].to_numpy(), typ, float(df["time"].iloc[-1]) + 1e-9, len(kinds), None, kinds, source)


def intensity_order_flow_table(lob: pd.DataFrame, events: EventData, p: HawkesParams, bin_width: float, market_components=(3, 4)) -> dict:
    """Join the **causal** fitted market-order intensity at the start of each time bin with what the existing order-flow tools measure over that bin: order-flow imbalance (``ofi``), signed volume,
    mid-price change, mean quoted spread, the mean effective spread of the bin's trades (``effective_spread``), and the Kyle lambda of the whole sample; VPIN is added on the bin series.  The intensity at the bin start uses events before the bin only, so correlations with the
    bin's flow are *predictive*.  Returns the table and Spearman correlations with p-values.  ``events`` must come from the same frame (e.g. :func:`lob_frame_to_events`)."""
    t = lob["time"].to_numpy()
    edges = np.arange(0.0, t[-1] + bin_width, bin_width)
    b = np.searchsorted(edges, t, side="right") - 1
    flow = of.ofi(lob["bid"], lob["bid_size"], lob["ask"], lob["ask_size"]).to_numpy()
    sgn = lob["sign"].to_numpy().astype(float)
    prev_mid = lob["mid"].shift(1)                                                      # the mid prevailing just before each event: the effective spread of a trade is measured against it
    eff = of.effective_spread(lob["trade_price"], prev_mid, lob["sign"].astype(float), relative=False).to_numpy()
    n_b = len(edges) - 1
    rows = []
    lam = _intensity_for(events, p, edges[:-1])
    for k in range(n_b):
        m = b == k
        if not m.any():
            continue
        rows.append({"t": float(edges[k]), "intensity_market": float(lam[k, list(market_components)].sum()), "market_orders": int((sgn[m] != 0).sum()), "signed_volume": float(sgn[m].sum()),
                     "ofi": float(flow[m].sum()), "effective_spread": float(np.nanmean(eff[m & (sgn != 0)])) if (m & (sgn != 0)).any() else float("nan"), "dmid": float(lob["mid"].to_numpy()[m][-1] - lob["mid"].to_numpy()[m][0]), "spread": float(lob["spread"].to_numpy()[m].mean())})
    tab = pd.DataFrame(rows)
    kyle = of.kyle_lambda(tab["dmid"], tab["signed_volume"]) if len(tab) > 10 else None
    vp = None
    if len(tab) > 30:
        px = pd.Series(np.cumsum(tab["dmid"].to_numpy()), index=tab["t"])
        vol = pd.Series(np.maximum(tab["market_orders"].to_numpy(), 1e-9), index=tab["t"])
        vp = of.vpin(px, vol, bucket_volume=float(vol.mean() * 2), n_buckets=10).dropna()
    corr = {}
    for col in ("ofi", "signed_volume", "dmid", "spread", "effective_spread"):
        if len(tab) > 10 and tab["intensity_market"].std() > 0 and tab[col].notna().sum() > 10 and tab[col].std() > 0:
            ok = tab[col].notna()
            r = stats.spearmanr(tab.loc[ok, "intensity_market"], tab.loc[ok, col].abs() if col in ("ofi", "signed_volume", "dmid") else tab.loc[ok, col])
            corr[("abs_" if col in ("ofi", "signed_volume", "dmid") else "") + col] = {"spearman": float(r.statistic), "p_value": float(r.pvalue)}
    return {"table": tab.round(6).to_dict(orient="list"), "correlations_with_causal_intensity": corr, "kyle_lambda": kyle, "vpin_last": None if vp is None or len(vp) == 0 else float(vp.iloc[-1]), "n_bins": int(len(tab)),
            "note": "intensity at a bin's start uses only earlier events; correlations are predictive, not causal; Kyle lambda is the existing estimator on the bin series"}


def _intensity_for(events: EventData, p: HawkesParams, q) -> np.ndarray:
    from .hawkes import intensity_at
    return intensity_at(events, p, q)


def intensity_scaled_impact(model, intensity_ratio: float, sensitivity: float = 0.5):
    """An :class:`src.engine.costs.ImpactModel` whose coefficient (``y`` for sqrt, ``k`` for linear) is multiplied by ``1 + sensitivity * max(ratio - 1, 0)``, ``ratio`` being the current to the average
    market-order intensity: the same order costs more when the book is being hit faster than usual.  The multiplier is an assumption (the sensitivity is a user input), not an estimate."""
    from dataclasses import replace

    if intensity_ratio < 0 or sensitivity < 0:
        raise ValueError("ratio and sensitivity must be non-negative")
    mult = 1.0 + sensitivity * max(intensity_ratio - 1.0, 0.0)
    if model.kind == "sqrt":
        return replace(model, y=model.y * mult)
    if model.kind == "linear":
        return replace(model, k=model.k * mult)
    return model
