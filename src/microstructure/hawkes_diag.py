"""Goodness of fit, parameter recovery, bootstrap intervals and the spurious-cross-excitation investigation for Hawkes models.

**Time-rescaling** (Papangelou 1972; Brown, Barbieri, Ventura, Kass & Frank 2002): if the fitted conditional intensity of component ``i`` is correct, the integrated intensities between consecutive events
``tau_k = Lambda_i(t_k) - Lambda_i(t_{k-1})`` are i.i.d. ``Exp(1)``.  :func:`time_rescaling` reports, per component and pooled, the Kolmogorov-Smirnov distance to ``Exp(1)``, the Q-Q points, the mean and variance
of ``tau`` (both 1 under the model) and the Ljung-Box statistic of ``tau`` (independence).  The parameters were estimated from the same events, which makes the KS p-value *conservative* (too large; measured: it rejects a true model far less often than its nominal level, see the docs);
:func:`time_rescaling_bootstrap` gives a parametric-bootstrap p-value that accounts for the estimation.

**Parameter recovery** (:func:`parameter_recovery`): bias, standard deviation and RMSE of the maximum-likelihood estimates against sample size on simulated data with known parameters, with Wilson
intervals for the coverage of Wald intervals.  **Parametric bootstrap** intervals for a fit: :func:`parametric_bootstrap`.

**Spurious cross-excitation** (:func:`spurious_excitation_study`): events whose co-movement is produced *only* by a common exogenous factor (a Cox process) are fitted by a plain multivariate Hawkes model.
The model has no other way to express that several components burst together than excitation, so it reports positive branching coefficients between components.  The same events are then fitted by the
factor-adjusted model (the factor enters the baseline), by a Cox model (no excitation at all) and by an adjusted model that sees only a *proxy* of the factor.  Everything is reported as measured: the
off-diagonal branching estimates, the rejection rate of a likelihood-ratio test of "no cross-excitation" with a Wilson interval (should be near the nominal 5% under the truth, and is not for the plain
fit), and the fit criteria.  Latent common signals that are not observed are not identifiable from second-order information alone (Jung & Lee 2026), so the adjusted fit needs an observable factor or proxy.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np
from scipy import stats

from ..validation.sequential_sim import wilson
from .hawkes import (EventData, HawkesFit, HawkesParams, branching_matrix, compensator_at, fit_mle, loglik, spectral_radius, stability_report, Covariates)
from .hawkes_sim import simulate_cox_loggaussian, simulate_hawkes


# ============================================================================================================================================== time rescaling
@checked_counts(positive=('lags',), whole=('lags',))
def ljung_box(x: np.ndarray, lags: int = 10) -> dict:
    """Ljung-Box ``Q = n (n+2) sum_k r_k^2 / (n - k)`` on the first ``lags`` autocorrelations, referred to ``chi2(lags)`` (no adjustment for the fitted parameters; its power against a Poisson misfit of clustered data is low in small samples, see the docs)."""
    x = np.asarray(x, float)
    n = len(x)
    lags = int(min(lags, max(n - 2, 1)))
    if n < 5:
        return {"statistic": float("nan"), "p_value": float("nan"), "lags": lags}
    xc = x - x.mean()
    den = float((xc ** 2).sum())
    if den <= 0:
        return {"statistic": float("nan"), "p_value": float("nan"), "lags": lags}
    r = np.array([float((xc[k:] * xc[:-k]).sum()) / den for k in range(1, lags + 1)])
    q = n * (n + 2) * float((r ** 2 / (n - np.arange(1, lags + 1))).sum())
    return {"statistic": q, "p_value": float(stats.chi2.sf(q, lags)), "lags": lags, "autocorrelations": r.tolist()}


def rescaled_times(data: EventData, p: HawkesParams, cov: Covariates | None = None) -> list:
    """``tau`` per component: the increments of the compensator between consecutive events (the first from time 0)."""
    out = []
    for i in range(data.D):
        t = data.times[i]
        if len(t) == 0:
            out.append(np.zeros(0))
            continue
        lam = compensator_at(data, p, t, cov, components=[i])[:, i]
        out.append(np.diff(np.r_[0.0, lam]))
    return out


def time_rescaling(data: EventData, p: HawkesParams, cov: Covariates | None = None, lags: int = 10, qq_points: int = 200, alpha: float = 0.05) -> dict:
    """Time-rescaling diagnostics per component and pooled (see the module docstring).  ``reject`` uses a Bonferroni split of ``alpha`` over components for each of the two tests."""
    taus = rescaled_times(data, p, cov)
    comps = []
    for i, tau in enumerate(taus):
        if len(tau) < 5:
            comps.append({"name": data.names[i], "n": int(len(tau)), "note": "too few events to test"})
            continue
        ks = stats.kstest(tau, "expon")
        lb = ljung_box(tau, lags)
        pr = (np.arange(1, qq_points + 1) - 0.5) / qq_points
        comps.append({"name": data.names[i], "n": int(len(tau)), "mean_tau": float(tau.mean()), "var_tau": float(tau.var(ddof=1)), "ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue),
                      "ljung_box": lb, "qq": {"theoretical": (-np.log1p(-pr)).tolist(), "empirical": np.quantile(tau, pr).tolist()},
                      "min_tau": float(tau.min())})
    tested = [c for c in comps if "ks_p_value" in c]
    thr = alpha / max(len(tested), 1)
    pooled = np.concatenate([t for t in taus if len(t)]) if any(len(t) for t in taus) else np.zeros(0)
    out = {"components": comps, "reject_ks": bool(any(c["ks_p_value"] < thr for c in tested)), "reject_independence": bool(any(c["ljung_box"]["p_value"] < thr for c in tested)),
           "alpha_per_test": thr, "notes": ["KS p-values use parameters estimated from the same events: they are conservative; see time_rescaling_bootstrap",
                                            "under a correct model tau is i.i.d. Exp(1): mean 1, variance 1, no autocorrelation"]}
    if len(pooled) >= 5:
        out["pooled"] = {"n": int(len(pooled)), "mean_tau": float(pooled.mean()), "ks_statistic": float(stats.kstest(pooled, "expon").statistic)}
    return out


@checked_counts(non_negative=('n_boot',), whole=('n_boot',))
def time_rescaling_bootstrap(data: EventData, fit: HawkesFit, cov: Covariates | None = None, n_boot: int = 20, seed: int = 0, tie: str = "shared", max_events: int = 100_000) -> dict:
    """Parametric-bootstrap p-value of the pooled-over-components maximum KS distance: simulate from the fitted model, refit with the same specification, recompute the statistic.  Valid for the
    single-state, factor-free exponential model (the fit's own family); the p-value is ``(1 + #{boot >= obs}) / (1 + n_boot)``."""
    from .hawkes_sim import simulate_hawkes as sim

    p = fit.params
    obs = max(c["ks_statistic"] for c in time_rescaling(data, p, cov)["components"] if "ks_statistic" in c)
    stat = []
    for b in range(n_boot):
        ev = sim(p, data.T, seed=seed + b, cov=cov, max_events=max_events)
        if ev.n < 5:
            continue
        f = fit_mle(ev, kernel=p.kernel, cov=cov, kernel_tie=tie, n_starts=2, max_branching=None)
        tr = time_rescaling(ev, f.params, cov)
        ks = [c["ks_statistic"] for c in tr["components"] if "ks_statistic" in c]
        if ks:
            stat.append(max(ks))
    stat = np.array(stat)
    return {"observed_max_ks": float(obs), "bootstrap_max_ks": stat.tolist(), "p_value": float((1 + (stat >= obs).sum()) / (1 + len(stat))), "n_boot": int(len(stat))}


# ============================================================================================================================================== recovery and bootstrap
def _summ(est: np.ndarray, truth: float | np.ndarray) -> dict:
    est = np.asarray(est, float)
    return {"mean": float(est.mean()), "bias": float((est - truth).mean()), "sd": float(est.std(ddof=1)) if len(est) > 1 else float("nan"), "rmse": float(np.sqrt(((est - truth) ** 2).mean()))}


@checked_counts(positive=('n_rep',), whole=('n_rep',))
def parameter_recovery(p_true: HawkesParams, horizons, n_rep: int = 20, seed: int = 0, tie: str = "shared", n_starts: int = 2, max_events: int = 100_000) -> dict:
    """Simulate ``n_rep`` datasets at each horizon ``T``, refit by maximum likelihood, and report bias, standard deviation and RMSE of ``mu``, ``alpha``, the decay rate(s) and the branching ratio, and the
    coverage (with Wilson interval) of Wald 95% intervals for the non-boundary branching coefficients.  ``tie`` is the decay-rate tying of the fit (it should match the truth to be a fair test)."""
    if p_true.kernel != "exp" or p_true.Z != 1 or p_true.K:
        raise ValueError("recovery study: exponential kernel, one state, no factor")
    rows = []
    D = p_true.D
    rho_true = spectral_radius(branching_matrix(p_true))
    for T in horizons:
        mu_e, al_e, be_e, rho_e, n_e = [], [], [], [], []
        cover_hits = cover_n = 0
        failures = 0
        for r in range(n_rep):
            ev = simulate_hawkes(p_true, float(T), seed=seed + 1000 * int(T) + r, max_events=max_events)
            try:
                f = fit_mle(ev, "exp", kernel_tie=tie, n_starts=n_starts, std_errors=True, max_branching=None)
            except ValueError:
                failures += 1
                continue
            mu_e.append(f.params.mu[0])
            al_e.append(f.params.alpha[0])
            be_e.append(f.params.beta)
            rho_e.append(f.branching_ratio)
            n_e.append(ev.n)
            se = f.standard_errors
            if se and se.get("available"):
                a_se = np.array(se["alpha"][0])
                ok = np.isfinite(a_se) & (f.params.alpha[0] > 1e-6)
                z = 1.959964
                cover_hits += int(((np.abs(f.params.alpha[0] - p_true.alpha[0]) <= z * a_se) & ok).sum())
                cover_n += int(ok.sum())
        mu_e, al_e, be_e = np.array(mu_e), np.array(al_e), np.array(be_e)
        cov_rate = wilson(cover_hits, cover_n) if cover_n else (float("nan"),) * 3
        rows.append({"T": float(T), "n_rep": len(rho_e), "failures": failures, "mean_events": float(np.mean(n_e)) if n_e else float("nan"),
                     "mu": [_summ(mu_e[:, i], p_true.mu[0, i]) for i in range(D)],
                     "alpha": [[_summ(al_e[:, i, j], p_true.alpha[0, i, j]) for j in range(D)] for i in range(D)],
                     "beta": _summ(be_e.reshape(len(be_e), -1).mean(axis=1), float(p_true.beta.mean())) if len(be_e) else None,
                     "branching_ratio": _summ(rho_e, rho_true),
                     "alpha_wald_coverage": {"rate": cov_rate[0], "wilson95": [cov_rate[1], cov_rate[2]], "n": cover_n}})
    return {"true_branching_ratio": rho_true, "rows": rows, "tie": tie, "n_rep": n_rep, "label": "simulated",
            "notes": ["Wald coverage counts only estimates away from the boundary; coverage below nominal at small T reflects the asymptotic nature of the Wald interval",
                      "the bias of the branching ratio at small T is typically negative (finite-sample truncation of long clusters)"]}


@checked_counts(non_negative=('n_boot',), whole=('n_boot',))
def parametric_bootstrap(data: EventData, fit: HawkesFit, n_boot: int = 30, seed: int = 0, level: float = 0.95, tie: str = "shared", max_events: int = 100_000) -> dict:
    """Percentile intervals for the branching ratio and the branching coefficients from refits of data simulated at the fitted parameters (single state, no factor, exponential kernel)."""
    p = fit.params
    rhos, alphas = [], []
    for b in range(n_boot):
        ev = simulate_hawkes(p, data.T, seed=seed + b, max_events=max_events)
        if ev.n < 5:
            continue
        f = fit_mle(ev, p.kernel, kernel_tie=tie, n_starts=2, max_branching=None)
        rhos.append(f.branching_ratio)
        alphas.append(f.params.alpha[0])
    rhos, alphas = np.array(rhos), np.array(alphas)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return {"level": level, "n_boot": int(len(rhos)), "branching_ratio": {"estimate": fit.branching_ratio, "interval": [float(np.quantile(rhos, lo)), float(np.quantile(rhos, hi))]},
            "alpha": {"estimate": p.alpha[0].tolist(), "lower": np.quantile(alphas, lo, axis=0).tolist(), "upper": np.quantile(alphas, hi, axis=0).tolist()}, "label": "parametric bootstrap, simulated from the fit"}


# ============================================================================================================================================== spurious cross-excitation
def offdiag_mask(D: int) -> np.ndarray:
    return ~np.eye(D, dtype=bool)


def cross_excitation_lr(data: EventData, cov: Covariates | None = None, tie: str = "shared", n_starts: int = 2) -> dict:
    """Likelihood-ratio test of H0 'no cross-excitation' (off-diagonal branching coefficients zero) against the full model, with the same baseline specification (and factor, if ``cov`` carries one).  The null
    lies on the boundary of the parameter space, so ``chi2(D(D-1))`` is not the exact null distribution; the *measured* size of this test under homogeneous-Poisson data is close to nominal (an independent check found 37 rejections in 700 at 5%, 9.4% at 10%; see ``docs/hawkes_microstructure.md``), so it is not described as conservative.  The statistic is also returned."""
    D = data.D
    full = fit_mle(data, "exp", cov=cov, kernel_tie=tie, n_starts=n_starts, max_branching=None)
    restr = fit_mle(data, "exp", cov=cov, kernel_tie=tie, n_starts=n_starts, alpha_mask=np.eye(D, dtype=bool), max_branching=None)
    lr = max(2.0 * (full.loglik - restr.loglik), 0.0)
    df = D * (D - 1)
    Phi = branching_matrix(full.params, data)
    off = Phi[offdiag_mask(D)]
    return {"lr": lr, "df": df, "p_value": float(stats.chi2.sf(lr, df)), "mean_offdiag_branching": float(off.mean()), "max_offdiag_branching": float(off.max()),
            "mean_diag_branching": float(np.diag(Phi).mean()), "branching_ratio": spectral_radius(Phi), "phi": Phi.tolist(), "loglik": full.loglik, "loglik_restricted": restr.loglik, "bic": full.bic,
            "converged": bool(full.converged and restr.converged)}


def trailing_count_proxy(events: np.ndarray, edges: np.ndarray, window: float) -> np.ndarray:
    """A **causal** proxy of a common intensity from an observable event stream: for the piece starting at ``edges[p]`` the log of the count rate over ``[edges[p] - window, edges[p])`` (with +0.5 smoothing).
    It uses only events strictly before the piece begins, so it is available in real time; it lags the factor by about ``window / 2``."""
    ev = np.sort(np.asarray(events, float))
    lo = np.searchsorted(ev, edges[:-1] - window, side="left")
    hi = np.searchsorted(ev, edges[:-1], side="left")
    return np.log((hi - lo + 0.5) / window)[:, None]                                       # the first window is under-filled (counts since time 0 over the full window): causal, mildly biased low


def _fit_row(name, data, cov, tie, n_starts):
    r = cross_excitation_lr(data, cov, tie, n_starts)
    r["specification"] = name
    return r


@checked_counts(positive=('n_rep',), whole=('n_rep',))
def spurious_excitation_study(D: int = 2, T: float = 600.0, mu=None, loadings=None, sd: float = 0.8, theta: float = 0.7, n_rep: int = 4, seed: int = 0, true_cross: float = 0.0,
                              proxy_rate_multiple: float = 3.0, proxy_window: float | None = None, tie: str = "shared", n_starts: int = 2, include_poisson_control: bool = True) -> dict:
    """The investigation.  ``D`` components are Cox processes driven by ONE common log-Gaussian OU factor (loadings ``loadings``); optionally (``true_cross > 0``) a genuine excitation from component 0 to
    component 1 of that branching coefficient is added with decay rate ``2 / (1 / theta)`` (a fast, clearly different timescale), so the study can show that the adjusted model still finds a real edge.

    For each replication the same events are fitted by: ``plain`` (multivariate Hawkes, no factor), ``adjusted_oracle`` (factor path known: what a perfect observable would give), ``adjusted_proxy`` (the
    factor replaced by the causal trailing count rate of an extra *index* stream that responds to the same factor), and ``cox`` (the factor, no excitation).  Reports, per specification, the mean and sd
    across replications of the off-diagonal and diagonal branching coefficients and of the branching ratio, the rejection rate (Wilson interval) of the likelihood-ratio test of no cross-excitation, and the
    BIC.  With ``include_poisson_control`` a homogeneous-Poisson dataset is also fitted by the plain model (its test size should be near 5%).  All data are synthetic."""
    mu = np.full(D, 0.9) if mu is None else np.asarray(mu, float)
    kap = np.linspace(1.0, 0.7, D) if loadings is None else np.asarray(loadings, float)
    if len(mu) != D or len(kap) != D:
        raise ValueError("mu and loadings need D entries")
    window = proxy_window if proxy_window is not None else 2.0 / theta
    rows = {k: [] for k in ("plain", "adjusted_oracle", "adjusted_proxy")}
    cox_ll, adj_ll, plain_ll = [], [], []
    cox_bic, adj_bic = [], []
    control = []
    for r in range(n_rep):
        s = seed + 17 * r
        ev0, cov0, info = simulate_cox_loggaussian(T, np.r_[mu, proxy_rate_multiple * mu.mean()], np.r_[kap, 1.0], sd=sd, theta=theta, seed=s)
        x = cov0.factors[:, [0]]
        if true_cross > 0:
            base = np.array(info["baseline_for_fit"])[:D]
            alpha = np.zeros((D, D))
            alpha[1, 0] = true_cross
            p = HawkesParams.simple(base, alpha, 4.0 * theta, kappa=kap.reshape(D, 1))
            ev_d = simulate_hawkes(p, T, seed=s + 1, cov=Covariates(cov0.edges, cov0.state, x))
            times = ev_d.times
        else:
            times = ev0.times[:D]
        data = EventData(times, T, None, [f"asset{i}" for i in range(D)], "simulated")
        proxy_events = ev0.times[D]
        fac_proxy = trailing_count_proxy(proxy_events, cov0.edges, window)
        cov_or = Covariates(cov0.edges, cov0.state, x)
        cov_px = Covariates(cov0.edges, cov0.state, fac_proxy - fac_proxy.mean())
        rows["plain"].append(_fit_row("plain", data, None, tie, n_starts))
        rows["adjusted_oracle"].append(_fit_row("adjusted_oracle", data, cov_or, tie, n_starts))
        rows["adjusted_proxy"].append(_fit_row("adjusted_proxy", data, cov_px, tie, n_starts))
        cox = fit_mle(data, "exp", cov=cov_or, alpha_mask=np.zeros((D, D), bool), n_starts=1, max_branching=None)
        full = fit_mle(data, "exp", cov=cov_or, kernel_tie=tie, n_starts=n_starts, max_branching=None)
        cox_ll.append(cox.loglik)
        adj_ll.append(full.loglik)
        cox_bic.append(cox.bic)
        adj_bic.append(full.bic)
        if include_poisson_control:
            rng = np.random.default_rng(s + 5)
            pois = EventData([np.sort(rng.uniform(0, T, rng.poisson(m * T))) for m in mu], T, None, None, "simulated")
            control.append(cross_excitation_lr(pois, None, tie, n_starts))
    out = {"label": "simulated", "D": D, "T": T, "n_rep": n_rep, "seed": seed, "true_cross_branching": true_cross,
           "design": f"{D} components driven by one common log-Gaussian Cox factor (sd {sd}, mean-reversion {theta}), loadings {np.round(kap, 3).tolist()}"
                     + (f"; plus a true excitation 0 -> 1 of {true_cross}" if true_cross > 0 else "; NO excitation of any kind in the data-generating process"),
           "specifications": {}}
    for name, lst in list(rows.items()):
        rej = sum(1 for x in lst if x["p_value"] < 0.05)
        w = wilson(rej, len(lst))
        out["specifications"][name] = {"mean_offdiag_branching": {"mean": float(np.mean([x["mean_offdiag_branching"] for x in lst])), "sd": float(np.std([x["mean_offdiag_branching"] for x in lst], ddof=1)) if len(lst) > 1 else None},
                                       "mean_diag_branching": float(np.mean([x["mean_diag_branching"] for x in lst])), "mean_branching_ratio": float(np.mean([x["branching_ratio"] for x in lst])),
                                       "cross_excitation_lr_rejection": {"rate": w[0], "wilson95": [w[1], w[2]], "n": len(lst)}, "mean_bic": float(np.mean([x["bic"] for x in lst])),
                                       "converged_fraction": float(np.mean([x["converged"] for x in lst])), "phi_mean": np.mean([np.array(x["phi"]) for x in lst], axis=0).tolist()}
    out["cox_benchmark"] = {"mean_loglik": float(np.mean(cox_ll)), "mean_bic": float(np.mean(cox_bic)), "factor_adjusted_hawkes_mean_loglik": float(np.mean(adj_ll)), "factor_adjusted_hawkes_mean_bic": float(np.mean(adj_bic)),
                            "reading": "BIC lower = preferred; with no true excitation the Cox model (factor, no excitation) should be preferred to the factor-adjusted Hawkes model; the plain Hawkes model has no factor"
                            if true_cross == 0 else "with a true excitation the adjusted Hawkes model should beat the Cox model"}
    if control:
        rej = sum(1 for x in control if x["p_value"] < 0.05)
        w = wilson(rej, len(control))
        out["poisson_control"] = {"description": "homogeneous Poisson events (no factor, no excitation) fitted by the plain model", "cross_excitation_lr_rejection": {"rate": w[0], "wilson95": [w[1], w[2]], "n": len(control)},
                                  "mean_offdiag_branching": float(np.mean([x["mean_offdiag_branching"] for x in control]))}
    out["notes"] = ["oracle = the true latent factor path, treated as observed; proxy = causal trailing count rate of an extra stream that responds to the same factor (lags the factor and carries Poisson noise, so removal is partial)",
                    "a latent factor with no observable proxy cannot be separated from excitation by second-order information (Jung and Lee 2026): the adjusted model needs an observable factor",
                    "the LR test's null is on the parameter boundary, so the chi-square reference is approximate; its measured size under Poisson data is near nominal (docs), and the rejection rate of the plain model is far above it"]
    return out
