"""Dynamic factor model route of the Forecast Lab (PHASE II Wave 4x: the api/ui part of P29.4.01), mixed into ``TsResearchApi``.

``POST /api/tsresearch/dfm``  ``{n_series, n, r_true, rho, kmax, criterion, n_factors, factor_order, missing_frac, nowcast_h, replications, seed}``

A SIMULATED panel ``x_t = Lambda f_t + e_t`` (``r_true`` AR(``rho``) factors, standard-normal loadings and noise) is generated; the route returns

* the Bai-Ng (2002) criteria IC1, IC2, IC3 for 1..``kmax`` factors and the number each selects (all three are shown on equal footing; IC3's penalty ``k log(min(N,T)) / min(N,T)`` is the
  paper's, it is weak and over-selects at moderate panels: measured rates are reported when ``replications > 0``);
* the two-step dynamic factor fit with ``n_factors`` (null = the number selected by ``criterion``): loglik, the principal angle between the estimated and true factor space, the share of
  idiosyncratic variance;
* a ragged-edge NOWCAST: the last ``nowcast_h`` values of series 0 (and, with ``missing_frac > 0``, a share of all cells completely at random) are removed, the model is fitted on the
  incomplete panel and the removed values are filled from the common component. The error is compared with the unconditional-mean benchmark.

Causality: the FILTERED factors (and the nowcast) at ``t`` use data up to ``t`` given the fitted loadings and VAR; those parameters are estimated on the WHOLE panel, a hyper-parameter
leak (``causal.parameters_estimated_on_full_sample: true``): a point-in-time nowcast must refit on the prefix. The smoothed factors use all data and are not causal.

Every reply says ``source: simulated``, is exploratory, never promotion eligible, and is not a statement about real data. Strict body; duplicate JSON keys refused by the server.
"""

from __future__ import annotations

from src.utils.numeric import MAX_COUNT, checked_counts
import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

from ..econometrics import factor as fa
from .api import ApiError
from .payload import clean
from .tsresearch_multi import EVIDENCE, STATUS
from .typed import choice, num, only, whole

CRITERIA = ("ic1", "ic2", "ic3")
MAX_FILTER_COST = 60_000_000                         # n_series^3 * n: cost of the dense Kalman filter/smoother (measured: n_series 50, n 200 = 25e6 in 1.7 s)
MAX_REP_COST = 20_000_000                             # replications * n_series * n * min(n_series, n): cost of the SVD replications. Reachable (the largest request the other caps allow is about 6e7: n_series 50, n 480, 50 replications took 116 s at load average 20 and is now refused; 2e7 is about 40 s at that load)


@checked_counts(positive=('n_series', 'n', 'r'), whole=('n_series', 'n', 'r'), maximum={'n_series': MAX_COUNT, 'n': MAX_COUNT, 'r': MAX_COUNT})
def simulate_panel(n_series: int, n: int, r: int, rho: float, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = np.zeros((n + 50, r))
    e = rng.standard_normal((n + 50, r))
    for t in range(1, n + 50):
        f[t] = rho * f[t - 1] + e[t]
    f = f[50:]
    L = rng.standard_normal((n_series, r))
    return f, L, f @ L.T + rng.standard_normal((n, n_series))


@checked_counts(positive=('n_series', 'n', 'r', 'kmax', 'reps'), whole=('n_series', 'n', 'r', 'kmax', 'reps'), maximum={'n_series': MAX_COUNT, 'n': MAX_COUNT, 'r': MAX_COUNT, 'kmax': MAX_COUNT, 'reps': MAX_COUNT})
def ic_selection_rates(n_series: int, n: int, r: int, rho: float, kmax: int, reps: int, seed: int) -> dict:
    rng = np.random.default_rng(seed + 7919)
    hit = {c: 0 for c in CRITERIA}
    for _ in range(reps):
        X = simulate_panel(n_series, n, r, rho, rng)[2]
        t = fa.bai_ng_criteria(pd.DataFrame(X, index=pd.bdate_range("2005-01-03", periods=n)), kmax)
        for c in CRITERIA:
            hit[c] += int(t[c].idxmin()) == r
    return {c: hit[c] / reps for c in CRITERIA}


class FactorRoutes:
    def factor_post_routes(self) -> dict:
        return {"/api/tsresearch/dfm": self.dfm}

    def dfm(self, body: dict) -> dict:
        only(body, {"n_series", "n", "r_true", "rho", "kmax", "criterion", "n_factors", "factor_order", "missing_frac", "nowcast_h", "replications", "seed"}, "/api/tsresearch/dfm")
        N = whole(body, "n_series", 60, 10, 300)
        T = whole(body, "n", 200, 80, 600)
        r_true = whole(body, "r_true", 3, 1, 5)
        rho = num(body, "rho", 0.5, -0.9, 0.9)
        kmax = whole(body, "kmax", 8, 2, 10)
        criterion = choice(body, "criterion", CRITERIA, "ic2")
        has_k = "n_factors" in body                                                              # an explicit null is refused by ``whole``: a fixed request never silently becomes "chosen by the criterion"
        factor_order = whole(body, "factor_order", 1, 1, 3)
        miss = num(body, "missing_frac", 0.1, 0.0, 0.3)
        h = whole(body, "nowcast_h", 3, 0, 10)
        reps = whole(body, "replications", 0, 0, 50)
        seed = whole(body, "seed", 0, 0, 2 ** 31 - 1)
        n_fac = whole(body, "n_factors", 3, 1, 8) if has_k else None
        if kmax >= min(N, T):
            raise ApiError(f"kmax ({kmax}) must be smaller than min(n_series, n) = {min(N, T)}: at k = min(N, T) the residual variance is zero and the criteria are degenerate")
        if n_fac is not None and n_fac >= min(N, T):
            raise ApiError(f"n_factors ({n_fac}) must be smaller than min(n_series, n) = {min(N, T)}")
        if N ** 3 * T > MAX_FILTER_COST:
            raise ApiError(f"the panel is too large for the compute budget: n_series^3 * n = {N ** 3 * T} exceeds {MAX_FILTER_COST} (the Kalman filter inverts an N x N matrix at every date; n_series 50, n 200 takes about 2 s, n_series 100 and above is several times slower on a loaded machine); reduce n_series or n")
        if reps * N * T * min(N, T) > MAX_REP_COST:
            raise ApiError(f"replications * n_series * n * min(n_series, n) = {reps * N * T * min(N, T)} exceeds the compute budget {MAX_REP_COST}; reduce the replications or the panel")
        rng = np.random.default_rng(seed)
        f, L, X = simulate_panel(N, T, r_true, rho, rng)
        idx = pd.bdate_range("2005-01-03", periods=T)
        D = pd.DataFrame(X, index=idx, columns=[f"s{i}" for i in range(N)])
        try:
            bn = fa.bai_ng_criteria(D, kmax)
            picks = {c: int(bn[c].idxmin()) for c in CRITERIA}
            k = picks[criterion] if n_fac is None else n_fac
            mask = np.random.default_rng(seed + 1).random(X.shape) < miss
            if h:
                mask[-h:, 0] = True
            M = D.mask(mask)
            fit = fa.fit_dynamic_factor(M, k, factor_order)
            full = fa.fit_dynamic_factor(D, k, factor_order)
            nc = fa.nowcast(fit, "s0", M)
        except (ValueError, np.linalg.LinAlgError, IndexError) as exc:
            raise ApiError(str(exc)) from None
        truth_common = f @ L.T
        ang = lambda m: float(np.degrees(subspace_angles(f, m.smoothed_factors.to_numpy()).max()))  # noqa: E731
        out = {"n_series_panel": N, "n_obs": T, "criterion": criterion, "n_factors_fitted": k, "n_factors_selected_by_criterion": picks[criterion], "factor_order": factor_order,
               "bai_ng": [{"k": int(i), "ic1": float(r_["ic1"]), "ic2": float(r_["ic2"]), "ic3": float(r_["ic3"]), "variance_share": float(r_["variance_share"])} for i, r_ in bn.iterrows()],
               "selected": picks, "selected_all_equal_truth": all(v == r_true for v in picks.values()),
               "ic_note": "IC1 and IC2 carry the (N+T)/(NT) penalty; IC3 the paper's k log(min(N,T))/min(N,T) (verified against the definition, not tuned): it is weak and over-selects at moderate N, T. No criterion is promoted by this report",
               "loglik": float(fit.loglik), "loglik_dense_panel": float(full.loglik), "max_principal_angle_degrees_missing_panel": ang(fit), "max_principal_angle_degrees_dense_panel": ang(full),
               "idiosyncratic_variance_mean": float(fit.idio_var.mean()), "missing_cells": int(mask.sum()), "missing_share": float(mask.mean()),
               "nowcast": {"series": "s0", "h": h, "values": [{"date": str(i.date()), "nowcast": float(nc.loc[i]), "truth": float(D.loc[i, "s0"])} for i in idx[-h:]] if h else [],
                           "rmse": float(np.sqrt(np.mean((nc.iloc[-h:].to_numpy() - D["s0"].iloc[-h:].to_numpy()) ** 2))) if h else None,
                           "rmse_unconditional_mean_benchmark": float(np.sqrt(np.mean((M["s0"].mean() - D["s0"].iloc[-h:].to_numpy()) ** 2))) if h else None,
                           "common_component_corr_on_removed_cells": float(np.corrcoef(fit.common_component().to_numpy()[mask], truth_common[mask])[0, 1]) if mask.any() else None},
               "causal": {"filtered": True, "smoothed": False, "parameters_estimated_on_full_sample": True,
                          "note": "filtered factors and the nowcast at t use data up to t given the fitted loadings/VAR, which are estimated on the whole panel (leak): refit on the prefix for a point-in-time nowcast"},
               "truth": {"process": f"{r_true} AR({rho:g}) factors, standard-normal loadings and noise", "r_true": r_true, "seed": seed}}
        if reps:
            out["selection_rates"] = {"replications": reps, "n_series": N, "n_obs": T, "r_true": r_true, "rates": ic_selection_rates(N, T, r_true, rho, kmax, reps, seed),
                                      "note": "share of replications in which each criterion selects exactly r_true; the requirement asks for at least 95 percent over 200 replications (offline suite: IC1 and IC2 meet it at N=T=200, IC3 only from about N=T=400)"}
        return clean({**out, "status": STATUS, "source": "simulated", "evidence_class": EVIDENCE})
