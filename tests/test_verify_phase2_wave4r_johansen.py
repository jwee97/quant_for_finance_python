"""Wave 4r re-verification of P29.2.03 Johansen drift handling and IRF bias-corrected bands (small-R in-test checks; the large-R numbers are in scripts/verify_wave4r_simulations.py). Fresh oracles."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from scripts.verify_wave4r_simulations import batched_eigs
from src.econometrics.var import irf_bootstrap, fit_var, johansen

TAB = json.loads((pathlib.Path(__file__).resolve().parents[1] / "src" / "econometrics" / "johansen_nodrift.json").read_text())


def test_my_batched_eigenvalues_equal_production_johansen_without_lagged_differences():
    Y = np.cumsum(np.random.default_rng(1).standard_normal((300, 3)), axis=0)
    ev, T = batched_eigs(Y[None])
    j = johansen(pd.DataFrame(Y), 0, 0)
    assert np.allclose(ev[0], j["eigenvalues"], atol=1e-10)
    assert np.allclose(j["trace"], [-T * np.log(1 - ev[0][i:]).sum() for i in range(3)], atol=1e-8)


@pytest.mark.parametrize("m", [1, 2, 3])
def test_driftless_table_agrees_with_an_independent_simulation(m):
    """R=4000, n=2000 independent re-simulation vs the shipped table (n=1500, R=10000). Tolerance: 4 bootstrap SE of my quantile plus 0.2 for the finite-n difference."""
    rng = np.random.default_rng(900 + m)
    tr, mx = [], []
    for _ in range(8):
        Y = np.cumsum(rng.standard_normal((500, 2000, m)), axis=1)
        ev, T = batched_eigs(Y)
        tr.append(-T * np.log(1 - ev).sum(1))
        mx.append(-T * np.log(1 - ev[:, 0]))
    tr, mx = np.concatenate(tr), np.concatenate(mx)
    for i, q in enumerate((0.90, 0.95, 0.99)):
        for name, sample, tab in (("trace", tr, TAB["trace"][str(m)][i]), ("max_eig", mx, TAB["max_eig"][str(m)][i])):
            mine = np.quantile(sample, q)
            se = np.std([np.quantile(rng.choice(sample, len(sample)), q) for _ in range(60)])
            assert abs(mine - tab) < 4 * se + 0.2, (name, m, q, mine, tab, se)


def test_drift_option_semantics_and_reporting():
    Y = pd.DataFrame(np.cumsum(np.random.default_rng(3).standard_normal((400, 3)), axis=0))
    from statsmodels.tsa.coint_tables import c_sjt
    a, p, ab = johansen(Y, 1, 0, drift="absent"), johansen(Y, 1, 0, drift="present"), johansen(Y, 1, 0)
    assert np.allclose(p["trace_cv"], np.array([c_sjt(3 - i, 0) for i in range(3)]))                      # 'present' is exactly the statsmodels table
    assert np.allclose(a["trace_cv"], a["trace_cv_nodrift"]) and np.all(a["trace_cv"] >= p["trace_cv"] - 1e-9)
    assert np.allclose(a["trace"], p["trace"]) and np.allclose(a["eigenvalues"], p["eigenvalues"])      # the statistic never depends on the option
    assert ab["drift_assumed"] in ("present", "absent") and 0 <= ab["drift_test_p"] <= 1 and ab["warnings"] is not None
    assert johansen(Y, 1, -1)["drift_assumed"] is None                                                   # det_order=-1 has no drift question
    with pytest.raises(ValueError):
        johansen(Y, 1, 0, drift="maybe")
    wide = pd.DataFrame(np.cumsum(np.random.default_rng(4).standard_normal((300, 9)), axis=0))
    w = johansen(wide, 1, 0, drift="absent")
    assert w["drift_assumed"] == "present" and any("more than 8" in x for x in w["warnings"])             # honest fallback with a warning


def test_driftless_size_of_trace_test_k2_n400_is_nominal_with_absent_and_auto_but_not_with_present_table():
    R = 500
    rng = np.random.default_rng(31)
    c = {"present": 0, "absent": 0, "auto": 0}
    for _ in range(R):
        j = johansen(pd.DataFrame(np.cumsum(rng.standard_normal((400, 2)), axis=0)), 1, 0)
        c["present"] += j["trace"][0] > j["trace_cv_drift"][0, 1]
        c["absent"] += j["trace"][0] > j["trace_cv_nodrift"][0, 1]
        c["auto"] += j["trace"][0] > j["trace_cv"][0, 1]
    se = np.sqrt(0.05 * 0.95 / R)
    assert c["absent"] / R <= 0.05 + 3.5 * se and c["auto"] / R <= 0.05 + 3.5 * se, c
    assert c["present"] / R > 0.05 + 3 * se, c                                                            # the oversizing the Wave 4e pin documented is real and still present for that table


def test_irf_bias_corrected_default_api_and_stability_rule():
    rng = np.random.default_rng(5)
    A, S = np.array([[0.5, 0.1], [0.2, 0.4]]), np.array([[1.0, 0.3], [0.3, 1.0]])
    L = np.linalg.cholesky(S)
    Y = np.zeros((200, 2))
    for t in range(1, 200):
        Y[t] = A @ Y[t - 1] + L @ rng.standard_normal(2)
    f = fit_var(pd.DataFrame(Y, columns=["x", "y"]), 1)
    a, b = irf_bootstrap(f, 6, 199, 0.9, seed=3), irf_bootstrap(f, 6, 199, 0.9, seed=3)
    assert a["bias_corrected"] is True and np.array_equal(a["lower"], b["lower"]) and (a["lower"] <= a["upper"]).all() and np.allclose(a["irf"], f.irf(6))
    plain = irf_bootstrap(f, 6, 199, 0.9, seed=3, bias_correct=False)
    assert plain["bias_corrected"] is False and not np.array_equal(plain["lower"], a["lower"])
    w99 = irf_bootstrap(f, 6, 199, 0.99, seed=3)
    assert ((w99["upper"] - w99["lower"]) >= (a["upper"] - a["lower"]) - 1e-12).all()
    # near-unit-root: the bias correction must not push the corrected VAR across the unit circle (stable correction rule), and nothing may crash
    Yp = np.zeros((120, 2))
    for t in range(1, 120):
        Yp[t] = np.array([[0.98, 0.0], [0.0, 0.5]]) @ Yp[t - 1] + rng.standard_normal(2)
    r = irf_bootstrap(fit_var(pd.DataFrame(Yp, columns=["x", "y"]), 1), 6, 99, 0.9, seed=1)
    assert np.isfinite(r["lower"]).all() and 0.0 <= r["bias_shrink_delta"] <= 1.0


def _coint(n, rng, alpha=-0.2):
    e = rng.standard_normal((n, 3))
    x = np.cumsum(e[:, 0]) + 0.2 * rng.standard_normal(n)
    z = np.cumsum(e[:, 1])
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = y[t - 1] + alpha * (y[t - 1] - 2.0 * x[t - 1]) + 0.5 * e[t, 2]
    return pd.DataFrame({"y": y, "x": x, "z": z})


@pytest.mark.parametrize("det", [-1, 0])
def test_replacement_for_the_retired_statsmodels_equality_test_holds_for_both_det_orders(det):
    """The retired tests/test_econometrics.py test asserted equality with statsmodels for det in (-1, 0), rank 1 and a refused det=1. Equality of the STATISTICS holds for both; the critical values equal
    statsmodels for det=-1 (default) and for det=0 with drift='present'; det=0 with the default 'auto' pre-test may legitimately use the larger driftless table."""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    Y = _coint(300, np.random.default_rng(11))
    cj = coint_johansen(Y, det, 1)
    j = johansen(Y, 1, det, drift="present") if det == 0 else johansen(Y, 1, det)
    assert np.allclose(j["trace"], cj.lr1, atol=1e-6) and np.allclose(j["max_eig"], cj.lr2, atol=1e-6) and np.allclose(j["eigenvalues"], cj.eig, atol=1e-9)
    assert np.allclose(j["trace_cv"], cj.cvt) and np.allclose(j["max_eig_cv"], cj.cvm)
    assert j["rank"] == 1 and johansen(Y[["x", "z"]], 1, det)["rank"] == 0
    a = johansen(Y, 1, det)
    assert a["rank"] == 1                                                                                 # the default (auto) also finds the planted rank on this sample
    with pytest.raises(ValueError):
        johansen(Y, 1, 1)


def test_irf_bootstrap_argument_validation_kept_after_the_retirement():
    f = fit_var(pd.DataFrame(np.random.default_rng(2).standard_normal((120, 2)), columns=["x", "y"]), 1)
    for bad in (dict(n_boot=10), dict(level=1.5), dict(steps=0)):
        with pytest.raises(ValueError):
            irf_bootstrap(f, **{"steps": 6, "n_boot": 199, **bad})
