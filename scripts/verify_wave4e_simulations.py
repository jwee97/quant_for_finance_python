#!/usr/bin/env python
"""Independent verifier Monte Carlo for Phase II rows P29.2.02-05, P29.3.02, P29.4.01 (Wave 4e) -> reports/verify_wave4e_simulations.json.

SYNTHETIC: simulation recovery under stated generators, never empirical validation. Written by the independent verifier: generators and planted truths are re-derived here and do not import the
implementer's test modules. Every rate carries a Monte Carlo standard error ``se = sqrt(p (1 - p) / R)``. One worker, fixed seeds.
    OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python scripts/verify_wave4e_simulations.py <section> [<section> ...]
sections: irf johansen unitroot bai bvar garch garch200 arima
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "verify_wave4e_simulations.json"


def rate(k: int, n: int) -> dict:
    p = k / n
    return {"rate": p, "se": float(np.sqrt(max(p * (1 - p), 1e-12) / n)), "R": n}


def sim_var1(n, A, S, rng, burn=100):
    L = np.linalg.cholesky(S)
    k = len(S)
    Y = np.zeros((n + burn, k))
    for t in range(1, n + burn):
        Y[t] = A @ Y[t - 1] + L @ rng.standard_normal(k)
    return Y[burn:]


def irf_truth(A, S, steps):
    P = np.linalg.cholesky(S)
    out, M = [], np.eye(len(S))
    for _ in range(steps):
        out.append(M @ P)
        M = A @ M
    return np.stack(out)


def sec_irf(R=400, n_boot=299):
    from src.econometrics.var import fit_var, irf_bootstrap
    res = {}
    for label, A, T in (("A_mid_T250", np.array([[0.5, 0.1], [0.2, 0.4]]), 250), ("A_mid_T100", np.array([[0.5, 0.1], [0.2, 0.4]]), 100), ("A_persistent_T250", np.array([[0.9, 0.05], [0.1, 0.8]]), 250)):
        S = np.array([[1.0, 0.3], [0.3, 1.0]])
        steps = 6
        tr = irf_truth(A, S, steps)
        rng = np.random.default_rng(424242)
        for level in (0.90, 0.95):
            pass
        cover = {0.90: [], 0.95: []}
        for r in range(R):
            Y = sim_var1(T, A, S, rng)
            fit = fit_var(pd.DataFrame(Y, columns=["x", "y"]), 1)
            for level in (0.90, 0.95):
                b = irf_bootstrap(fit, steps, n_boot, level, seed=r)
                ok = (tr >= b["lower"]) & (tr <= b["upper"])
                cover[level].append(ok[1:].mean())            # horizons 1..5, all (response, shock) cells
        d = {}
        for level, v in cover.items():
            v = np.array(v)
            d[f"level_{level}"] = {"coverage": float(v.mean()), "se_over_replications": float(v.std(ddof=1) / np.sqrt(R)), "R": R, "n_boot": n_boot, "T": T, "z_vs_nominal": float((v.mean() - level) / (v.std(ddof=1) / np.sqrt(R)))}
        res[label] = d
        print("irf", label, d, flush=True)
    return res


def coint_dgp(n, rng, alpha=-0.2):
    e = rng.standard_normal((n, 3))
    x = np.cumsum(e[:, 0]) + 0.2 * rng.standard_normal(n)
    z = np.cumsum(e[:, 1])
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = y[t - 1] + alpha * (y[t - 1] - 2.0 * x[t - 1]) + 0.5 * e[t, 2]
    return pd.DataFrame({"y": y, "x": x, "z": z})


def sec_johansen():
    from src.econometrics.var import johansen
    res = {}
    for k in (2, 3):
        for n in (100, 200, 400, 1000, 4000):
            R = 1000 if n <= 1000 else 400
            rng = np.random.default_rng(7 + n + k)
            tr = mx = 0
            for _ in range(R):
                Y = pd.DataFrame(np.cumsum(rng.standard_normal((n, k)), axis=0))
                j = johansen(Y, 1, 0)
                tr += j["trace"][0] > j["trace_cv"][0, 1]
                mx += j["max_eig"][0] > j["max_eig_cv"][0, 1]
            res[f"null_k{k}_n{n}"] = {"trace_rejects_rank0_at_5pct": rate(tr, R), "maxeig_rejects_rank0_at_5pct": rate(mx, R)}
            print("johansen", k, n, res[f"null_k{k}_n{n}"], flush=True)
    # planted rank 1
    for n in (200, 400, 1000):
        R = 500
        rng = np.random.default_rng(99 + n)
        ranks = [johansen(coint_dgp(n, rng), 1, 0)["rank"] for _ in range(R)]
        ranks = np.array(ranks)
        res[f"planted_rank1_n{n}"] = {"right": rate(int((ranks == 1).sum()), R), "under": rate(int((ranks < 1).sum()), R), "over": rate(int((ranks > 1).sum()), R)}
        print("johansen planted", n, res[f"planted_rank1_n{n}"], flush=True)
    return res


def sec_unitroot():
    from src.stats import timeseries as ts
    res = {}

    def ar1(n, phi, rng, burn=100):
        e = rng.standard_normal(n + burn)
        x = np.zeros(n + burn)
        for t in range(1, n + burn):
            x[t] = phi * x[t - 1] + e[t]
        return x[burn:]

    for n in (100, 250, 500):
        R = 1000
        rng = np.random.default_rng(1000 + n)
        rej = {k: 0 for k in ("adf_rw_size", "pp_rw_size", "adf_ar09_power", "pp_ar09_power", "adf_ar05_power", "kpss_ar03_size", "kpss_rw_power", "kpss_ar09_size",
                              "adf_ct_rwdrift_size", "adf_ct_trendstat_power", "kpss_ct_trendstat_size", "kpss_ct_rwdrift_power", "lb_size", "lb_ar02_power", "lb_arma_df_size",
                              "archlm_size", "archlm_garch_power", "vr_size", "vr_ar015_power")}
        for _ in range(R):
            rw = np.cumsum(rng.standard_normal(n))
            rej["adf_rw_size"] += ts.adf_test(rw, "c").pvalue < 0.05
            rej["pp_rw_size"] += ts.phillips_perron(rw, "c").pvalue < 0.05
            a9 = ar1(n, 0.9, rng)
            rej["adf_ar09_power"] += ts.adf_test(a9, "c").pvalue < 0.05
            rej["pp_ar09_power"] += ts.phillips_perron(a9, "c").pvalue < 0.05
            rej["adf_ar05_power"] += ts.adf_test(ar1(n, 0.5, rng), "c").pvalue < 0.05
            rej["kpss_ar03_size"] += ts.kpss_test(ar1(n, 0.3, rng), "c").pvalue < 0.05
            rej["kpss_rw_power"] += ts.kpss_test(rw, "c").pvalue < 0.05
            rej["kpss_ar09_size"] += ts.kpss_test(a9, "c").pvalue < 0.05
            tt = np.arange(n)
            rwd = np.cumsum(0.2 + rng.standard_normal(n))
            rej["adf_ct_rwdrift_size"] += ts.adf_test(rwd, "ct").pvalue < 0.05
            tsr = 0.05 * tt + ar1(n, 0.5, rng)
            rej["adf_ct_trendstat_power"] += ts.adf_test(tsr, "ct").pvalue < 0.05
            rej["kpss_ct_trendstat_size"] += ts.kpss_test(tsr, "ct").pvalue < 0.05
            rej["kpss_ct_rwdrift_power"] += ts.kpss_test(rwd, "ct").pvalue < 0.05
            wn = rng.standard_normal(n)
            rej["lb_size"] += ts.ljung_box(wn, 10)["pvalue"] < 0.05
            rej["lb_ar02_power"] += ts.ljung_box(ar1(n, 0.2, rng), 10)["pvalue"] < 0.05
            # ARMA(1,1) residual df adjustment: Ljung-Box on residuals of a fitted AR(1) to a true AR(1) series, df = lags - 1
            x = ar1(n, 0.5, rng)
            phi = float(x[1:] @ x[:-1] / (x[:-1] @ x[:-1]))
            res_ = x[1:] - phi * x[:-1]
            rej["lb_arma_df_size"] += ts.ljung_box(res_, 10, model_df=1)["pvalue"] < 0.05
            rej["archlm_size"] += ts.arch_lm(wn, 5)["pvalue"] < 0.05
            g = np.zeros(n)
            s2 = np.full(n, 1.0)
            for t in range(1, n):
                s2[t] = 0.2 + 0.5 * g[t - 1] ** 2 + 0.3 * s2[t - 1]
                g[t] = np.sqrt(s2[t]) * rng.standard_normal()
            rej["archlm_garch_power"] += ts.arch_lm(g, 5)["pvalue"] < 0.05
            lp = np.cumsum(0.01 * rng.standard_normal(n))
            rej["vr_size"] += ts.variance_ratio(np.exp(lp), 5)["p_robust"] < 0.05
            rej["vr_ar015_power"] += ts.variance_ratio(np.exp(np.cumsum(0.01 * ar1(n, 0.15, rng))), 5)["p_robust"] < 0.05
        res[f"n{n}"] = {k: rate(v, R) for k, v in rej.items()}
        print("unitroot", n, {k: round(v["rate"], 3) for k, v in res[f"n{n}"].items()}, flush=True)
    return res


def sec_bai():
    from scipy.linalg import subspace_angles
    from src.econometrics.factor import bai_ng_criteria
    res = {}
    for (N, T, r) in ((100, 200, 3), (50, 100, 3), (40, 100, 3), (200, 200, 3), (20, 50, 3), (100, 200, 1), (100, 200, 5), (300, 100, 3)):
        R = 200
        rng = np.random.default_rng(31 + N + T + r)
        hits = {"ic1": 0, "ic2": 0, "ic3": 0}
        ang = []
        for _ in range(R):
            F = rng.standard_normal((T, r))
            for t in range(1, T):
                F[t] += 0.5 * F[t - 1]
            L = rng.standard_normal((N, r))
            X = F @ L.T + rng.standard_normal((T, N))
            tab = bai_ng_criteria(pd.DataFrame(X), 8)
            for c in hits:
                hits[c] += int(tab[c].idxmin() == r)
            Z = (X - X.mean(0)) / X.std(0)
            u, s, vt = np.linalg.svd(Z, full_matrices=False)
            ang.append(np.degrees(subspace_angles(F, u[:, :r]).max()))
        res[f"N{N}_T{T}_r{r}"] = {**{k: rate(v, R) for k, v in hits.items()}, "mean_max_angle_deg": float(np.mean(ang)), "se_angle": float(np.std(ang, ddof=1) / np.sqrt(R))}
        print("bai", N, T, r, {k: round(v['rate'], 3) for k, v in res[f'N{N}_T{T}_r{r}'].items() if isinstance(v, dict)}, flush=True)
    return res


def sec_bvar():
    from src.econometrics.factor import fit_bvar
    from src.econometrics.var import fit_var
    res = {}
    for (N, T, rho) in ((20, 60, 0.7), (10, 60, 0.7), (5, 100, 0.5), (3, 400, 0.5)):
        R = 200
        rng = np.random.default_rng(555 + N + T)
        ratios = {"legacy": [], "ar_residual": []}
        for _ in range(R):
            A = np.zeros((N, N))
            M = rng.standard_normal((N, N)) * 0.15 / np.sqrt(N)
            A = rho * np.eye(N) + M * 0.5
            ev = np.max(np.abs(np.linalg.eigvals(A)))
            if ev > 0.95:
                A *= 0.95 / ev
            Y = sim_var1(T + 1, A, np.eye(N), rng)
            tr, te = Y[:T], Y[T]
            df = pd.DataFrame(tr)
            try:
                ols = fit_var(df, 1).forecast(1).to_numpy()[0]
            except Exception:
                continue
            e_ols = float(((ols - te) ** 2).sum())
            for sc in ratios:
                b = fit_bvar(df, 1, lam=0.2, random_walk_mean=0.0, scale=sc).forecast(1).to_numpy()[0]
                ratios[sc].append(float(((b - te) ** 2).sum()) / e_ols)
        res[f"N{N}_T{T}"] = {sc: {"win_rate_vs_ols": rate(int((np.array(v) < 1).sum()), len(v)), "median_msfe_ratio": float(np.median(v)), "mean_log_ratio": float(np.mean(np.log(v))),
                                  "se_mean_log_ratio": float(np.std(np.log(v), ddof=1) / np.sqrt(len(v)))} for sc, v in ratios.items()}
        print("bvar", N, T, {sc: (round(v["win_rate_vs_ols"]["rate"], 3), round(v["median_msfe_ratio"], 3)) for sc, v in res[f'N{N}_T{T}'].items()}, flush=True)
    return res


def sec_garch(full: bool = False):
    from src.econometrics.garch import fit_garch
    res = {}
    R2 = 200 if full else 100
    cases = (("garch", "normal", dict(omega=0.05, alpha=0.08, beta=0.88), (500, 1000, 2000, 4000), 150),
             ("gjr", "normal", dict(omega=0.05, alpha=0.04, gamma=0.08, beta=0.88), (2000,), R2),
             ("egarch", "normal", dict(omega=-0.1, alpha=0.15, gamma=-0.05, beta=0.97), (2000,), R2),
             ("garch", "t", dict(omega=0.05, alpha=0.08, beta=0.88, nu=6.0), (2000,), R2))
    if full:
        cases = cases[1:]
    for model, dist, par, ns, R in cases:
        for n in ns:
            rng = np.random.default_rng(77 + n)
            est = {k: [] for k in par}
            for _ in range(R):
                z = rng.standard_normal(n + 200) if dist == "normal" else rng.standard_t(par["nu"], n + 200) * np.sqrt((par["nu"] - 2) / par["nu"])
                x = np.zeros(n + 200)
                if model == "egarch":
                    ls = par["omega"] / (1 - par["beta"])
                    zp = 0.0
                    for t in range(n + 200):
                        ls = par["omega"] + par["alpha"] * (abs(zp) - np.sqrt(2 / np.pi)) + par["gamma"] * zp + par["beta"] * ls
                        x[t] = np.exp(0.5 * ls) * z[t]
                        zp = z[t]
                else:
                    s2 = par["omega"] / (1 - par["alpha"] - par["beta"] - 0.5 * par.get("gamma", 0.0))
                    xp = 0.0
                    for t in range(n + 200):
                        s2 = par["omega"] + (par["alpha"] + par.get("gamma", 0.0) * (xp < 0)) * xp ** 2 + par["beta"] * s2
                        x[t] = np.sqrt(s2) * z[t]
                        xp = x[t]
                try:
                    f = fit_garch(pd.Series(x[200:]), model, dist, "zero")
                except Exception:
                    continue
                for k in est:
                    est[k].append(f.params[k])
            d = {}
            for k, v in est.items():
                v = np.array(v)
                d[k] = {"true": par[k], "mean": float(v.mean()), "bias": float(v.mean() - par[k]), "mc_se_of_mean": float(v.std(ddof=1) / np.sqrt(len(v))), "sd": float(v.std(ddof=1)), "n_fits": int(len(v))}
            res[f"{model}_{dist}_n{n}"] = d
            print("garch", model, dist, n, {k: (round(v["bias"], 4), round(v["mc_se_of_mean"], 4)) for k, v in d.items()}, flush=True)
    return res


def sec_arima():
    from src.econometrics.arima import fit_arima
    res = {}
    for n in (50, 100, 200, 400, 1000):
        R = 200
        rng = np.random.default_rng(900 + n)
        est = []
        for _ in range(R):
            e = rng.standard_normal(n + 100)
            x = np.zeros(n + 100)
            for t in range(1, n + 100):
                x[t] = 0.6 * x[t - 1] + e[t]
            est.append(fit_arima(pd.Series(x[100:]), (1, 0, 0)).ar[0])
        est = np.array(est)
        res[f"ar1_phi0.6_n{n}"] = {"mean": float(est.mean()), "bias": float(est.mean() - 0.6), "mc_se_of_mean": float(est.std(ddof=1) / np.sqrt(R)), "sd": float(est.std(ddof=1)), "asymptotic_sd": float(np.sqrt((1 - 0.36) / n)), "R": R}
        print("arima", n, res[f"ar1_phi0.6_n{n}"], flush=True)
    return res


def sec_garch200():
    return sec_garch(full=True)


SECTIONS = {"garch200": sec_garch200, "irf": sec_irf, "johansen": sec_johansen, "unitroot": sec_unitroot, "bai": sec_bai, "bvar": sec_bvar, "garch": sec_garch, "arima": sec_arima}

if __name__ == "__main__":
    data = json.loads(OUT.read_text()) if OUT.exists() else {"source": "synthetic", "evidence_class": "simulation recovery under assumed generators (independent verifier); not empirical validation"}
    for name in sys.argv[1:]:
        t0 = time.time()
        data[name] = SECTIONS[name]()
        data[name]["_seconds"] = round(time.time() - t0, 1)
        OUT.write_text(json.dumps(data, indent=1, default=float))
