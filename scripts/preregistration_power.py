"""Power arithmetic and Monte-Carlo for the semiconductor prospective-holdout pre-registration (docs/preregistration/semis_prospective_holdout_v1.md).

SYNTHETIC ONLY. No market data, no NVDA/MU outcome and no candidate holdout window is read: the simulated unit is the per-decision cross-sectional rank IC
``IC_t = delta + s * e_t`` with ``e_t`` a unit-variance AR(1) series (parameter ``rho``), clipped to [-1, 1]. Under a null of no skill and ``n`` assets with no ties the exact standard deviation of the
Spearman IC of one decision is ``1/sqrt(n-1)``, so the scale ``s = k / sqrt(n-1)`` needs no data (``k`` >= 1 is a stated inflation for heterogeneous signals and cross-sectional dependence).

Procedures simulated (each is the procedure the plan pre-registers):
* ``fixed_hac``: one-sided studentised mean with a Bartlett (Newey-West) long-run variance, lag ``L = floor(T**(1/3))``, critical value 1.645, evaluated once at ``T``.
* ``eprocess_final``: the betting e-process (``betting_e_process``, ``agrapa``) on IC mapped from [-1, 1], null mean 0, rejecting when ``E_T >= 1/alpha``, evaluated once at ``T``.
* ``eprocess_any``: the same e-process rejecting at any look ``t <= T`` (anytime-valid; this is the pre-registered stopping rule, so this is the power that matters).
Paired H2 (model minus best baseline) is the same code with the difference series: its scale is ``s * sqrt(2 (1 - r))`` with ``r`` the assumed correlation of the two IC series.

Usage: ``python scripts/preregistration_power.py [--reps N] [--out PATH]`` (seeded; reports the Monte-Carlo standard error of every power figure).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.validation.sequential import betting_e_process  # noqa: E402

SEED = 20261222
ALPHA = 0.05
Z_ALPHA, Z_BETA = 1.6448536269514722, 0.8416212335729143      # one-sided 5% and 80% power
GRID_T = (52, 78, 104, 130, 156, 208, 260)


def analytic_weeks(n_assets: int, delta: float, k: float = 1.0, rho: float = 0.0, diff_corr: float | None = None) -> float:
    """Closed-form number of independent decisions for 80% power of a one-sided z test: ((z_a + z_b) * sd_eff / delta)^2, with sd_eff inflated by the AR(1) variance factor (1+rho)/(1-rho)."""
    sd = k / math.sqrt(n_assets - 1)
    if diff_corr is not None:
        sd *= math.sqrt(2.0 * (1.0 - diff_corr))
    infl = (1 + rho) / (1 - rho)
    return float(((Z_ALPHA + Z_BETA) * sd / delta) ** 2 * infl)


def _series(rng, reps: int, T: int, delta: float, sd: float, rho: float) -> np.ndarray:
    e = np.empty((reps, T))
    e[:, 0] = rng.standard_normal(reps)
    inn = rng.standard_normal((reps, T)) * math.sqrt(1 - rho ** 2)
    for t in range(1, T):
        e[:, t] = rho * e[:, t - 1] + inn[:, t]
    return np.clip(delta + sd * e, -1.0, 1.0)


def _hac_reject(x: np.ndarray) -> np.ndarray:
    reps, T = x.shape
    L = int(math.floor(T ** (1 / 3)))
    xc = x - x.mean(axis=1, keepdims=True)
    lrv = (xc ** 2).sum(axis=1) / T
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        lrv += 2.0 * w * (xc[:, lag:] * xc[:, :-lag]).sum(axis=1) / T
    t = x.mean(axis=1) / np.sqrt(np.maximum(lrv, 1e-300) / T)
    return t > Z_ALPHA


def _eproc(x: np.ndarray):
    final = np.zeros(len(x), bool)
    anyl = np.zeros(len(x), bool)
    thr = -math.log(ALPHA)
    for i, row in enumerate(x):
        ep = betting_e_process(row, 0.0, -1.0, 1.0, side="greater")
        final[i] = ep.log_e[-1] >= thr
        anyl[i] = bool(np.max(ep.log_e) >= thr)
    return final, anyl


def _boot_reject(x: np.ndarray, rng, B: int) -> np.ndarray:
    """Stationary bootstrap (Politis-Romano style, mean block length ceil(T**(1/3))) percentile test of H0: mean <= 0 on the centred series: reject when P*(mean* - mean >= mean) <= 0.05."""
    reps, T = x.shape
    b = max(2, int(math.ceil(T ** (1 / 3))))
    out = np.zeros(reps, bool)
    for i in range(reps):
        start = rng.integers(0, T, size=(B, T))
        new = rng.random((B, T)) < 1.0 / b
        new[:, 0] = True
        idx = np.where(new, start, 0)
        for t in range(1, T):                                  # continue the block: previous index + 1 (circular) unless a new block starts
            idx[:, t] = np.where(new[:, t], start[:, t], (idx[:, t - 1] + 1) % T)
        means = x[i][idx].mean(axis=1)
        m = x[i].mean()
        out[i] = np.mean(means - m >= m) <= ALPHA
    return out


def bootstrap_cell(n_assets: int, delta: float, T: int, reps: int, rho: float, k: float = 1.0, B: int = 399, seed: int = SEED) -> dict:
    sd = k / math.sqrt(n_assets - 1)
    rng = np.random.default_rng([seed, 7, n_assets, int(round(delta * 1e4)), T, int(round(rho * 100)), int(round(k * 100))])
    x = _series(rng, reps, T, delta, sd, rho)
    p = float(_boot_reject(x, rng, B).mean())
    return {"n_assets": n_assets, "delta": delta, "T": T, "rho": rho, "k": k, "B": B, "reps": reps, "rejection_rate": p, "mc_se": math.sqrt(max(p * (1 - p), 1e-12) / reps)}


def simulate(n_assets: int, delta: float, T: int, reps: int, rho: float = 0.0, k: float = 1.0, diff_corr: float | None = None, seed: int = SEED) -> dict:
    sd = k / math.sqrt(n_assets - 1)
    if diff_corr is not None:
        sd *= math.sqrt(2.0 * (1.0 - diff_corr))
    rng = np.random.default_rng([seed, n_assets, int(round(delta * 1e4)), T, int(round(rho * 100)), int(round(k * 100)), 0 if diff_corr is None else 1 + int(round(diff_corr * 100))])
    x = _series(rng, reps, T, delta, sd, rho)
    hac = _hac_reject(x)
    ef, ea = _eproc(x)
    out = {}
    for name, r in (("fixed_hac", hac), ("eprocess_final", ef), ("eprocess_any", ea)):
        p = float(r.mean())
        out[name] = {"power": p, "mc_se": math.sqrt(max(p * (1 - p), 1e-12) / reps)}
    return out


def run(reps: int) -> dict:
    cells = []
    # size under the null (delta = 0), AR(1) rho in {0, 0.3}, to show that the pre-registered procedures hold their level
    size = []
    for n in (30,):
        for rho in (0.0, 0.3):
            for T in (104, 156):
                size.append({"n_assets": n, "rho": rho, "T": T, "delta": 0.0, **simulate(n, 0.0, T, reps, rho=rho)})
    for n in (20, 30, 45):
        for delta in (0.03, 0.05):
            for rho in (0.0, 0.3):
                for k in (1.0, 1.25):
                    row = {"n_assets": n, "delta": delta, "rho": rho, "k": k, "analytic_weeks_80pct": analytic_weeks(n, delta, k, rho), "by_T": {}}
                    for T in GRID_T:
                        row["by_T"][str(T)] = simulate(n, delta, T, reps, rho=rho, k=k)
                    cells.append(row)
    diff = []
    for n in (30,):
        for delta in (0.03, 0.05):
            for r in (0.5, 0.7):
                row = {"n_assets": n, "delta_diff": delta, "ic_correlation_model_vs_baseline": r, "rho": 0.0, "k": 1.0,
                       "analytic_weeks_80pct": analytic_weeks(n, delta, 1.0, 0.0, diff_corr=r), "by_T": {}}
                for T in GRID_T:
                    row["by_T"][str(T)] = simulate(n, delta, T, reps, diff_corr=r)
                diff.append(row)
    boot = [bootstrap_cell(30, d, 156, max(reps // 4, 200), rho) for rho in (0.0, 0.3) for d in (0.0, 0.05)]
    return {"kind": "simulated power arithmetic (no market data read)", "seed": SEED, "reps": reps, "stationary_bootstrap_checks_T156": boot, "alpha_one_sided": ALPHA, "grid_T_weekly_decisions": list(GRID_T),
            "size_under_null": size, "power_h1": cells, "power_h2_difference_vs_baseline": diff}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "docs" / "preregistration" / "semis_prospective_holdout_v1.power.json"))
    a = ap.parse_args()
    res = run(a.reps)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
