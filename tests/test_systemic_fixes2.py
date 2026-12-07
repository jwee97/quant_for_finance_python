"""Author-side regression tests for the round-2 verification of S12: a failed SLSQP run must not discard the secular solution, a capped static LRMES is disclosed, n_boot = 1 is refused at module level."""

from __future__ import annotations

import numpy as np
import pytest

from src.systemic import measures as ms
from src.systemic import stress as st
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe


def test_a_failed_solver_does_not_discard_the_secular_solution_and_is_reported(monkeypatch):
    S = np.array([[4e-4, -9e-4], [-9e-4, 2.7e-3]])
    d, G, L = np.array([1e-9, -2.26]), -855728.5 * np.eye(2), 2474.0
    ok = st.reverse_stress_quadratic(S, d, G, L)
    assert ok["mahalanobis"] == pytest.approx(1.3859, abs=2e-4)

    class Fail:
        success = False
        x = np.zeros(2)
        fun = 0.0

    monkeypatch.setattr(st.optimize, "minimize", lambda *a, **k: Fail())
    out = st.reverse_stress_quadratic(S, d, G, L)
    assert out["solver_converged"] is False and out["numeric"] is None and out["selected"] == "secular" and out["agreement"] is None
    assert out["mahalanobis"] == pytest.approx(ok["mahalanobis"], rel=1e-9) and out["loss_achieved"] == pytest.approx(L, rel=1e-8)
    # with neither solution (a long-gamma, delta-neutral book cannot lose) the refusal stays
    with pytest.raises(st.SystemicError, match="no shock"):
        st.reverse_stress_quadratic(np.eye(2) * 1e-4, np.zeros(2), np.eye(2) * 1e6, 100.0)
    # with bounds there is no secular solution: a failed solver is still a refusal
    with pytest.raises(st.SystemicError, match="no shock"):
        st.reverse_stress_quadratic(S, d, G, L, bounds=[0.5, 0.5])


def test_mes_bootstrap_counts_and_the_srisk_route_discloses_a_capped_lrmes(tmp_path):
    z = np.random.default_rng(3).standard_normal((300, 2))
    with pytest.raises(ms.SystemicError, match="at least 2"):
        ms.mes_empirical(z[:, 0], z[:, 1], 0.05, 1, 1)
    assert np.isfinite(ms.mes_empirical(z[:, 0], z[:, 1], 0.05, 2, 1)["bootstrap_se"]) and "bootstrap_se" not in ms.mes_empirical(z[:, 0], z[:, 1], 0.05)
    app = _app(tmp_path, lambda config: make_bundle(n_assets=6, n=500, seed=3, alpha=0.0, macro=False), root=tmp_path)
    firms = [{"name": "C", "equity": 50, "debt": 800, "sd_i": 0.03, "rho": 0.9}, {"name": "D", "equity": 50, "debt": 800, "lrmes": 0.5}]
    r = _safe(app.extra_post["/api/systemic/measure"]({"kind": "srisk", "lrmes_method": "static_normal", "sd_m": 0.01, "h": 1, "decline": 0.4, "firms": firms}))
    assert r["result"]["rows"][0]["lrmes"] == 1.0 and len(r["lrmes_capped"]) == 1 and r["lrmes_capped"][0]["formula_value"] > 1.0 and any("CAPPED" in w for w in r["warnings"])
