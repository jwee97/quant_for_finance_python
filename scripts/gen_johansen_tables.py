"""Simulate the asymptotic critical values of the Johansen trace and max-eigenvalue tests for the model with an UNRESTRICTED CONSTANT when the data have NO drift (Wave 4c).

The statsmodels/MacKinnon-Haug-Michelis table paired with ``det_order=0`` is valid when the series DO drift (the unrestricted constant then absorbs a linear trend in levels). On driftless random walks the
limit law is different and larger (rejection rate about 0.12-0.14 at a nominal 5 percent). The limit of the rank-r-versus-k test depends only on m = k - r (the number of common stochastic trends), so
one table per m suffices: m independent driftless Gaussian random walks, ``k_ar_diff = 0`` (the limit does not depend on the lag order), the production reduced-rank routine on n = 1500 observations,
R = 10000 replications, 90/95/99 percent quantiles of the trace statistic for rank 0 against m and the max-eigenvalue statistic. Monte Carlo and finite-n error: about +-0.15 on the 95 percent value.
Output: ``src/econometrics/johansen_nodrift.json`` (deterministic, seed 20261225). Run: ``python scripts/gen_johansen_tables.py``.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.econometrics.var import _johansen_core      # noqa: E402,F401

N, R, MMAX = 1500, 10000, 8


def _eig(Y):
    """Eigenvalues of the reduced-rank problem with an unrestricted constant and no lagged differences (the same quantity ``_johansen_core(Y, 0, 'co')`` returns, without its n-by-n projector)."""
    dY, Z = np.diff(Y, axis=0), Y[:-1]
    R0, R1 = dY - dY.mean(axis=0), Z - Z.mean(axis=0)
    T = len(R0)
    S00, S11, S01 = R0.T @ R0 / T, R1.T @ R1 / T, R0.T @ R1 / T
    L = np.linalg.cholesky(S11)
    Li = np.linalg.inv(L)
    A = Li @ S01.T @ np.linalg.inv(S00) @ S01 @ Li.T
    return np.sort(np.linalg.eigvalsh(0.5 * (A + A.T)))[::-1]


def main() -> None:
    rng = np.random.default_rng(20261225)
    out = {"model": "unrestricted constant, driftless data", "n": N, "replications": R, "levels": [0.90, 0.95, 0.99], "trace": {}, "max_eig": {}}
    for m in range(1, MMAX + 1):
        tr, mx = [], []
        for _ in range(R):
            Y = np.cumsum(rng.standard_normal((N, m)), axis=0)
            ev = _eig(Y)
            T = N - 1
            tr.append(-T * np.sum(np.log(1 - ev)))
            mx.append(-T * np.log(1 - ev[0]))
        out["trace"][str(m)] = [float(np.quantile(tr, q)) for q in out["levels"]]
        out["max_eig"][str(m)] = [float(np.quantile(mx, q)) for q in out["levels"]]
        print(m, out["trace"][str(m)], flush=True)
    (ROOT / "src" / "econometrics" / "johansen_nodrift.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
