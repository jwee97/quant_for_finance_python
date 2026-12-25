#!/usr/bin/env python
"""Wave 4 time-series Monte Carlo summary -> reports/ts_wave4_simulations.json (SYNTHETIC: simulation recovery under stated generators, not empirical validation).

Re-uses the generators of the test modules so the report and the tests cannot drift apart. Fixed seeds; the numbers are what the assertions in tests/test_ts_econometrics_*.py bound.
    python scripts/run_ts_simulations.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from scipy.linalg import subspace_angles                                    # noqa: E402

from src.econometrics.arima import fit_arima                                # noqa: E402
from src.econometrics.factor import bai_ng_criteria, fit_bvar, fit_dynamic_factor   # noqa: E402
from src.econometrics.garch import fit_garch                                # noqa: E402
from src.econometrics.var import fit_var, irf_bootstrap, johansen           # noqa: E402
from src.research.ts_forecast import comparison_report, evaluate_fair                   # noqa: E402
from src.stats import timeseries as ts                                      # noqa: E402
from tests import test_ts_econometrics_arima as ta                          # noqa: E402
from tests import test_ts_econometrics_bvar_dfm as tb                       # noqa: E402
from tests import test_ts_econometrics_garch as tg                          # noqa: E402
from tests import test_ts_econometrics_tests as tt                          # noqa: E402
from tests import test_ts_econometrics_var as tv                            # noqa: E402


def main() -> dict:
    out: dict = {"source": "synthetic", "evidence_class": "simulation recovery under assumed generators; not empirical validation"}
    # ARIMA: AR(1) CI coverage
    R, phi, n = 200, 0.6, 400
    cover = est = 0
    ests = []
    for s in range(R):
        m = fit_arima(ta.sim([phi], [], n, 1000 + s), (1, 0, 0))
        cover += abs(m.ar[0] - phi) < 1.96 * np.sqrt((1 - m.ar[0] ** 2) / n)
        ests.append(m.ar[0])
    out["arima_ar1"] = {"replications": R, "n": n, "true_phi": phi, "mean_estimate": float(np.mean(ests)), "ci95_coverage": cover / R}
    # VAR: IRF bootstrap coverage, Johansen
    A = np.array([[0.5, 0.1], [0.2, 0.4]]); S = np.array([[1.0, 0.3], [0.3, 1.0]])
    phis = np.zeros((4, 2, 2)); phis[0] = np.eye(2)
    for h in range(1, 4):
        phis[h] = A @ phis[h - 1]
    true_irf = np.einsum("hij,jk->hik", phis, np.linalg.cholesky(S))
    irf_cov = {}
    for T in (100, 250):
        for flag in (True, False):
            hit = tot = 0
            for s in range(200):
                df = tv.sim_var(T, 7000 + s, A, S, 0.0).iloc[:, :2]
                b = irf_bootstrap(fit_var(df, 1), 4, 99, 0.90, seed=s, bias_correct=flag)
                ok = (true_irf >= b["lower"]) & (true_irf <= b["upper"])
                hit += ok[1:].sum(); tot += ok[1:].size
            irf_cov[f"T{T}_{'bias_corrected' if flag else 'plain_percentile'}"] = hit / tot
    out["var_irf_bootstrap"] = {"replications": 200, "nominal": 0.90, "bootstrap_draws": 99, "coverage": irf_cov, "note": "coverage averaged over horizons 1-3, responses and shocks; Monte Carlo SE about 0.01 on the pooled rate (cells are dependent within a replication)"}
    ranks = [johansen(tv.make_coint(400, s, alpha=-0.2), 1, 0)["rank"] for s in range(150)]
    nulls = {}
    for name, drift in (("driftless_auto", 0.0), ("drift0.3_auto", 0.3)):
        nulls[name] = float(np.mean([johansen(pd.DataFrame(np.cumsum(drift + np.random.default_rng(s).standard_normal((400, 3)), axis=0), columns=list("xyz")), 1, 0)["rank"] > 0 for s in range(300)]))
    nulls["driftless_statsmodels_drift_table"] = float(np.mean([johansen(pd.DataFrame(np.cumsum(np.random.default_rng(s).standard_normal((400, 3)), axis=0), columns=list("xyz")), 1, 0, drift="present")["rank"] > 0 for s in range(300)]))
    out["johansen"] = {"replications_null": 300, "replications_rank": 150, "n": 400, "k_null": 3, "planted_rank": 1, "right_rank_rate": float(np.mean(np.array(ranks) == 1)), "rank_error_rate": float(np.mean(np.array(ranks) != 1)),
                       "null_rank0_false_positive_rate_nominal_0.05": nulls}
    # GARCH recovery
    est = [fit_garch(tg.sim_gjr(1500, 100 + s, ga=0.0, al=0.08, be=0.88, om=1e-6)[0], "garch", "normal").params for s in range(200)]
    a = np.array([e["alpha"] for e in est]); b = np.array([e["beta"] for e in est])
    out["garch_normal"] = {"replications": 200, "n": 1500, "true": {"alpha": 0.08, "beta": 0.88}, "mean_alpha": float(a.mean()), "sd_alpha": float(a.std()), "mean_beta": float(b.mean()), "sd_beta": float(b.std())}
    # test battery size / power
    rng = np.random.default_rng(10)
    r = lambda k: k / 200
    out["adf"] = {"size_random_walk_n250": r(sum(ts.adf_test(np.cumsum(rng.standard_normal(250)), "c").reject() for _ in range(200))),
                  "power_ar0.9_n250": r(sum(ts.adf_test(tt.ar1(250, 0.9, rng), "c").reject() for _ in range(200))), "power_ar0.5_n250": r(sum(ts.adf_test(tt.ar1(250, 0.5, rng), "c").reject() for _ in range(200)))}
    out["kpss"] = {"size_ar0.3_n300": r(sum(ts.kpss_test(tt.ar1(300, 0.3, rng), "c").reject() for _ in range(200))), "power_random_walk_n300": r(sum(ts.kpss_test(np.cumsum(rng.standard_normal(300)), "c").reject() for _ in range(200)))}
    out["phillips_perron"] = {"size_random_walk_n250": r(sum(ts.phillips_perron(np.cumsum(rng.standard_normal(250)), "c").reject() for _ in range(200))), "power_ar0.5_n250": r(sum(ts.phillips_perron(tt.ar1(250, 0.5, rng), "c").reject() for _ in range(200)))}
    lp = lambda x: np.exp(np.cumsum(x * 0.01))
    out["variance_ratio_q5_n1000"] = {"size_iid": r(sum(ts.variance_ratio(lp(rng.standard_normal(1000)), 5)["p_robust"] < 0.05 for _ in range(200))),
                                      "power_ar-0.15": r(sum(ts.variance_ratio(lp(tt.ar1(1000, -0.15, rng)), 5)["p_robust"] < 0.05 for _ in range(200))),
                                      "power_ar+0.15": r(sum(ts.variance_ratio(lp(tt.ar1(1000, 0.15, rng)), 5)["p_robust"] < 0.05 for _ in range(200)))}
    out["ljung_box_n500_lag10"] = {"size": r(sum(ts.ljung_box(rng.standard_normal(500), 10)["pvalue"] < 0.05 for _ in range(200))), "power_ar0.2": r(sum(ts.ljung_box(tt.ar1(500, 0.2, rng), 10)["pvalue"] < 0.05 for _ in range(200)))}
    raw = {n_: np.mean([tt._raw_rs_slope(x) for x in [rng.standard_normal(n_) for _ in range(40)]]) for n_ in (100, 400, 2000)}
    cor = {n_: np.mean([ts.hurst_exponent(x) for x in [rng.standard_normal(n_) for _ in range(40)]]) for n_ in (100, 400, 2000)}
    out["hurst_rs_white_noise_true_0.5"] = {"uncorrected_textbook": {str(k): float(v) for k, v in raw.items()}, "platform_anis_lloyd_corrected": {str(k): float(v) for k, v in cor.items()}}
    # BVAR vs OLS, DFM
    wins, ratio = 0, []
    for s in range(100):
        df, _ = tb.sim_var1(70, 20, 100 + s, rho=0.6)
        tr, nxt = df.iloc[:60], df.iloc[60:70].to_numpy()
        e = []
        for m in (fit_var(tr, 1), fit_bvar(tr, p=1, lam=0.2, random_walk_mean=0.0)):
            f = [m.intercept + m.coefs[0] @ df.iloc[t].to_numpy() for t in range(59, 69)]
            e.append(np.mean((np.array(f) - nxt) ** 2))
        ratio.append(e[1] / e[0]); wins += e[1] < e[0]
    out["bvar_vs_ols_N20_T60"] = {"replications": 100, "bvar_wins": wins, "median_msfe_ratio": float(np.median(ratio))}
    hits = {"ic1": 0, "ic2": 0, "ic3": 0}
    for s in range(200):
        t = bai_ng_criteria(pd.DataFrame(tb.factor_panel(100, 200, 3, s)[2]), 8)
        for c in hits:
            hits[c] += int(t[c].idxmin()) == 3
    out["bai_ng_N100_T200_true_r3"] = {"replications": 200, **{k: v / 200 for k, v in hits.items()}}
    small = sum(int(bai_ng_criteria(pd.DataFrame(tb.factor_panel(10, 20, 3, s)[2]), 6)["ic2"].idxmin()) == 3 for s in range(60))
    out["bai_ng_N10_T20_true_r3_ic2"] = {"replications": 60, "rate": small / 60}
    ang = {}
    for N, T in [(15, 40), (40, 100), (100, 250)]:
        ang[f"{N}x{T}"] = float(np.mean([np.degrees(subspace_angles(tb.factor_panel(N, T, 2, s)[0], fit_dynamic_factor(pd.DataFrame(tb.factor_panel(N, T, 2, s)[2]), 2, 1).pca_factors.to_numpy()).max()) for s in range(6)]))
    out["dfm_factor_space_max_angle_degrees"] = ang
    # comparison report null size and power
    rej = 0
    for s in range(300):
        rr = np.random.default_rng(s)
        base = np.abs(rr.standard_normal(200)) + 1
        L = np.column_stack([base + 0.1 * rr.standard_normal(200) for _ in range(4)])
        fair = {"models": ["random_walk", "a", "b", "c"], "candidates": ["a", "b", "c"], "loss": L, "horizon": 1, "identity": {"hash": "x"}, "status": {}, "evidence_class": "synthetic"}
        rej += any(c["dm_p_holm"] < 0.05 for c in comparison_report(fair, step=1, n_boot=49)["comparisons"])
    out["comparison_report_null_3_candidates_n200"] = {"replications": 300, "familywise_rejection_rate_holm_5pct": rej / 300}
    return out


if __name__ == "__main__":
    res = main()
    dest = ROOT / "reports" / "ts_wave4_simulations.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(res, indent=1, sort_keys=True, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, sort_keys=True, default=float))
