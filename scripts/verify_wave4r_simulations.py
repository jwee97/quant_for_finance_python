#!/usr/bin/env python
"""Independent verifier Monte Carlo (Wave 4r re-verification) -> reports/verify_wave4r_simulations.json. SYNTHETIC: simulation under stated generators, never empirical validation.

Written by the verifier; does not import the implementer's table generator. Sections: jtab (driftless Johansen limit quantiles by batched canonical correlations, n=3000, R=20000, m=1..4),
jsize (rejection rate of the rank-0 trace and max-eig tests vs drift magnitude, k=3, n=400), irf (bootstrap-after-bootstrap band coverage, R=500, 299 draws), bai (Bai-Ng IC1-3 selection).
    OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python scripts/verify_wave4r_simulations.py jtab jsize irf bai
Each reported rate carries se = sqrt(p(1-p)/R).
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
OUT = ROOT / "reports" / "verify_wave4r_simulations.json"


def rate(k, n):
    p = k / n
    return {"rate": float(p), "se": float(np.sqrt(max(p * (1 - p), 1e-12) / n)), "R": int(n)}


def batched_eigs(Y):
    """Johansen eigenvalues without lagged differences, unrestricted constant: squared canonical correlations between demeaned diff(Y) and demeaned lagged level. Y: (B, n, m)."""
    dY, Z = np.diff(Y, axis=1), Y[:, :-1]
    R0, R1 = dY - dY.mean(1, keepdims=True), Z - Z.mean(1, keepdims=True)
    T = R0.shape[1]
    S00, S11, S01 = (np.einsum("bti,btj->bij", R0, R0) / T, np.einsum("bti,btj->bij", R1, R1) / T, np.einsum("bti,btj->bij", R0, R1) / T)
    # eigenvalues of S11^{-1} S10 S00^{-1} S01 = those of the symmetric  L^{-1} S10 S00^{-1} S01 L^{-T}, S11 = L L'
    L = np.linalg.cholesky(S11)
    M = np.linalg.solve(S00, S01)                                        # S00^{-1} S01
    G = np.einsum("bji,bjk->bik", S01, M)                                # S10 S00^{-1} S01
    Li = np.linalg.inv(L)
    A = Li @ G @ np.swapaxes(Li, 1, 2)
    return np.sort(np.linalg.eigvalsh(0.5 * (A + np.swapaxes(A, 1, 2))), axis=1)[:, ::-1], T


def sec_jtab(R=20000, n=3000, batch=500):
    rng = np.random.default_rng(777)
    out = {"n": n, "R": R, "levels": [0.90, 0.95, 0.99], "trace": {}, "max_eig": {}}
    for m in (1, 2, 3, 4):
        tr, mx = [], []
        for _ in range(R // batch):
            Y = np.cumsum(rng.standard_normal((batch, n, m)), axis=1)
            ev, T = batched_eigs(Y)
            tr.append(-T * np.log(1 - ev).sum(1))
            mx.append(-T * np.log(1 - ev[:, 0]))
        tr, mx = np.concatenate(tr), np.concatenate(mx)
        q = [0.90, 0.95, 0.99]
        out["trace"][str(m)] = [float(np.quantile(tr, x)) for x in q]
        out["max_eig"][str(m)] = [float(np.quantile(mx, x)) for x in q]
        # bootstrap SE of the 95 percent quantile
        bs = [np.quantile(rng.choice(tr, len(tr)), 0.95) for _ in range(100)]
        out.setdefault("se95_trace", {})[str(m)] = float(np.std(bs))
        print("jtab", m, out["trace"][str(m)], out["max_eig"][str(m)], flush=True)
    return out


def sec_jsize():
    from src.econometrics.var import johansen
    res = {}
    for (k, n, kd) in ((3, 400, 1), (2, 200, 1)):
        for mu in (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
            R = 1000
            rng = np.random.default_rng(int(1000 * (mu + 1)) + 10 * k + n)
            c = {"auto": 0, "present": 0, "absent": 0, "auto_max": 0, "present_max": 0, "absent_max": 0, "drift_detected": 0}
            for _ in range(R):
                Y = pd.DataFrame(np.cumsum(mu + rng.standard_normal((n, k)), axis=0))
                j = johansen(Y, kd, 0)
                det = j["drift_test_p"] < 0.01
                c["drift_detected"] += int(det)
                for name, cv, cvm in (("present", j["trace_cv_drift"], j["max_eig_cv_drift"]), ("absent", j["trace_cv_nodrift"], j["max_eig_cv_nodrift"]),
                                      ("auto", j["trace_cv"], j["max_eig_cv"])):
                    c[name] += int(j["trace"][0] > cv[0, 1])
                    c[name + "_max"] += int(j["max_eig"][0] > cvm[0, 1])
            res[f"k{k}_n{n}_mu{mu}"] = {key: rate(v, R) for key, v in c.items()}
            print("jsize", k, n, mu, {key: round(v["rate"], 3) for key, v in res[f"k{k}_n{n}_mu{mu}"].items()}, flush=True)
    return res


def sec_jrank():
    from src.econometrics.var import johansen
    res = {}
    for n in (200, 400, 1000):
        R = 500
        rng = np.random.default_rng(99 + n)
        ranks = []
        for _ in range(R):
            e = rng.standard_normal((n, 3))
            x = np.cumsum(e[:, 0]) + 0.2 * rng.standard_normal(n)
            z = np.cumsum(e[:, 1])
            y = np.zeros(n)
            for t in range(1, n):
                y[t] = y[t - 1] - 0.2 * (y[t - 1] - 2.0 * x[t - 1]) + 0.5 * e[t, 2]
            ranks.append(johansen(pd.DataFrame({"y": y, "x": x, "z": z}), 1, 0)["rank"])
        r = np.array(ranks)
        res[f"planted_rank1_auto_n{n}"] = {"right": rate(int((r == 1).sum()), R), "under": rate(int((r < 1).sum()), R), "over": rate(int((r > 1).sum()), R)}
        print("jrank", n, res[f"planted_rank1_auto_n{n}"], flush=True)
    return res


def sim_var1(n, A, S, rng, burn=100):
    L = np.linalg.cholesky(S)
    Y = np.zeros((n + burn, len(S)))
    for t in range(1, n + burn):
        Y[t] = A @ Y[t - 1] + L @ rng.standard_normal(len(S))
    return Y[burn:]


def irf_truth(A, S, steps):
    P = np.linalg.cholesky(S)
    out, M = [], np.eye(len(S))
    for _ in range(steps):
        out.append(M @ P)
        M = A @ M
    return np.stack(out)


def sec_irf(R=500, n_boot=299):
    from src.econometrics.var import fit_var, irf_bootstrap
    S = np.array([[1.0, 0.3], [0.3, 1.0]])
    res = {}
    for label, A, T in (("mid_T100", np.array([[0.5, 0.1], [0.2, 0.4]]), 100), ("mid_T250", np.array([[0.5, 0.1], [0.2, 0.4]]), 250),
                        ("persistent_T100", np.array([[0.9, 0.05], [0.1, 0.8]]), 100), ("persistent_T250", np.array([[0.9, 0.05], [0.1, 0.8]]), 250)):
        tr = irf_truth(A, S, 6)
        rng = np.random.default_rng(424243)
        cell, joint = [], []
        for r in range(R):
            fit = fit_var(pd.DataFrame(sim_var1(T, A, S, rng), columns=["x", "y"]), 1)
            b = irf_bootstrap(fit, 6, n_boot, 0.90, seed=r)
            ok = (tr >= b["lower"]) & (tr <= b["upper"])
            cell.append(ok[1:].mean())
            joint.append(ok[1:].all())
        cell = np.array(cell)
        res[label] = {"pointwise_coverage": float(cell.mean()), "se": float(cell.std(ddof=1) / np.sqrt(R)), "joint_all_cells": rate(int(np.sum(joint)), R), "R": R, "n_boot": n_boot, "T": T, "nominal": 0.90}
        print("irf", label, res[label], flush=True)
    return res


def sec_bai():
    from src.econometrics.factor import bai_ng_criteria
    res = {}
    for (N, T, r) in ((100, 200, 3), (200, 200, 3), (300, 300, 3), (50, 100, 3), (100, 200, 1), (100, 200, 5)):
        R = 200
        rng = np.random.default_rng(31 + N + T + r)
        hits, over = {"ic1": 0, "ic2": 0, "ic3": 0}, {"ic3": 0}
        for _ in range(R):
            F = rng.standard_normal((T, r))
            for t in range(1, T):
                F[t] += 0.5 * F[t - 1]
            X = F @ rng.standard_normal((N, r)).T + rng.standard_normal((T, N))
            tab = bai_ng_criteria(pd.DataFrame(X), 8)
            for c in hits:
                hits[c] += int(tab[c].idxmin() == r)
            over["ic3"] += int(tab["ic3"].idxmin() > r)
        res[f"N{N}_T{T}_r{r}"] = {**{k: rate(v, R) for k, v in hits.items()}, "ic3_overestimates": rate(over["ic3"], R)}
        print("bai", N, T, r, {k: round(v["rate"], 3) for k, v in res[f"N{N}_T{T}_r{r}"].items()}, flush=True)
    return res


SECTIONS = {"jrank": sec_jrank, "jtab": sec_jtab, "jsize": sec_jsize, "irf": sec_irf, "bai": sec_bai}

if __name__ == "__main__":
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out["source"] = "simulated (synthetic generators); verifier-written; not empirical"
    for s in sys.argv[1:]:
        out[s] = SECTIONS[s]()
        OUT.write_text(json.dumps(out, indent=1))
