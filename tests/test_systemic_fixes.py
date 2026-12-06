"""Regression tests (author side) for the defects found by the independent verification of S12: delta-gamma reverse stress near a pole, calibration labelling, pro-rata cash-flow sales, the static LRMES underflow,
the bootstrap count and the overlap cost."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from src.systemic import firesale as fs
from src.systemic import funding as fd
from src.systemic import measures as ms
from src.systemic import scenario as sc
from src.systemic import stress as st
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe


def _ray(S, d, G, L, n=40000):
    vals, vecs = np.linalg.eigh(S)
    C = vecs * np.sqrt(vals)
    g, H = C.T @ d, C.T @ ((G + G.T) / 2) @ C
    ang = np.linspace(0, 2 * np.pi, n)
    U = np.column_stack([np.cos(ang), np.sin(ang)])
    a, b = 0.5 * np.einsum("ni,ij,nj->n", U, H, U), U @ g
    best = np.inf
    for ai, bi in zip(a, b):
        r = np.roots([ai, bi, L]) if abs(ai) > 1e-300 else np.array([-L / bi if bi else np.nan])
        pos = [x.real for x in np.atleast_1d(r) if abs(np.imag(x)) < 1e-12 and x.real > 0]
        if pos:
            best = min(best, min(pos))
    return best


@pytest.mark.parametrize("eps", [1e-12, 1e-9, 1e-6, 1e-3])
def test_reverse_stress_finds_the_root_next_to_the_pole_when_the_exposure_in_the_concave_direction_is_tiny(eps):
    S, G = np.diag([1e-4, 4e-4]), np.diag([-2e6, -1e5])
    d = np.array([eps, 3e3])
    out = st.reverse_stress_quadratic(S, d, G, 800.0)
    assert out["mahalanobis"] == pytest.approx(_ray(S, d, G, 800.0), rel=2e-4)
    assert out["agreement"] < 1e-6 and out["selected"] in ("secular", "numeric") and out["loss_achieved"] == pytest.approx(800.0, rel=1e-8)


def test_the_headline_is_never_larger_than_either_route():
    rng = np.random.default_rng(3)
    for _ in range(25):
        A = rng.standard_normal((3, 3))
        S = A @ A.T * 1e-3 + 1e-4 * np.eye(3)
        G = -np.abs(np.diag(rng.uniform(1e5, 3e6, 3)))
        d = rng.standard_normal(3) * 10.0 ** rng.uniform(-9, 3)
        L = float(rng.uniform(100, 5000))
        out = st.reverse_stress_quadratic(S, d, G, L)
        assert out["mahalanobis"] <= out["numeric"]["mahalanobis"] * (1 + 1e-12) and (out["secular"] is None or out["mahalanobis"] <= out["secular"]["mahalanobis"] * (1 + 1e-12))


def test_evidence_must_be_a_structured_record():
    good = {"source": "own study", "data_window": "2019-2023", "method": "regression", "error": "se 5%"}
    assert sc.evidence_ok(good) and sc.evidence_ok({**good, "error": 0.004})
    for bad in ({**good, "source": True}, {**good, "data_window": 1}, {**good, "method": ["x"]}, {**good, "error": False}, {**good, "error": float("nan")}, {**good, "error": -1.0}, {**good, "error": ""}, {**good, "source": "  "}, "x", None, {}):
        assert not sc.evidence_ok(bad)
    row = next(r for r in sc.build({"depth_total": 30000.0}, {"depth_total": {"source": True, "data_window": 1, "method": 1, "error": False}})["table"] if r["name"] == "depth_total")
    assert row["status"] == "hypothetical"


def test_a_user_chosen_value_is_not_relabelled_calibrated_by_the_platform_checkbox(tmp_path):
    app = _app(tmp_path, lambda config: make_bundle(n_assets=6, n=500, seed=3, alpha=0.0, macro=False), root=tmp_path)
    call = lambda body: _safe(app.extra_post["/api/systemic/scenario"](body))
    r = call({"values": {"vol_daily": 0.1}, "calibrate_from_platform": True, "include_engine": False})
    st_ = {p["name"]: p["status"] for p in r["parameters"]}
    assert st_["vol_daily"] == "hypothetical" and st_["correlation"] == "calibrated" and r["calibration"]["overridden_by_user"] == ["vol_daily"] and any("stays HYPOTHETICAL" in c for c in r["caveats"])
    est = call({"calibrate_from_platform": True, "include_engine": False})["calibration"]["vol_daily"]
    same = call({"values": {"vol_daily": est}, "calibrate_from_platform": True, "include_engine": False})                   # the user retypes the platform's own number: still calibrated, with the platform's evidence
    assert {p["name"]: p["status"] for p in same["parameters"]}["vol_daily"] == "calibrated" and same["calibration"]["overridden_by_user"] == []
    own = {"source": "my file", "data_window": "2020", "method": "sample sd", "error": "se 1e-3"}
    mine = call({"values": {"vol_daily": 0.1}, "evidence": {"vol_daily": own}, "calibrate_from_platform": True, "include_engine": False})
    assert next(p for p in mine["parameters"] if p["name"] == "vol_daily")["evidence"] == own                                  # evidence the user supplied for the value the user chose is kept


def test_pro_rata_sells_the_same_share_of_each_position_value_when_capacity_does_not_bind():
    v, adv, sig = np.array([1e6, 1e6]), np.array([1e6, 1e8]), np.array([0.02, 0.02])
    r = fd.cashflow_waterfall(v, adv, sig, [3e5], participation=0.5, policy="pro_rata", spread=0.0)
    assert r["days"][0]["paid"] == pytest.approx(3e5)
    # equal values and ample capacity: equal gross sales from each (what src/cashflow pro_rata does), whatever the ADV
    held_after = r["days"][0]["assets_end"]
    assert 2e6 - held_after == pytest.approx(r["days"][0]["sold_gross"])
    # with a binding capacity the less liquid position is capped and the other makes up the rest
    cap = fd.cashflow_waterfall([1e6, 1e6], [1e5, 1e8], [0.02, 0.02], [6e5], participation=0.5, policy="pro_rata", spread=0.0)
    assert cap["days"][0]["paid"] == pytest.approx(6e5, rel=1e-9) and cap["days"][0]["sold_gross"] > 6e5


def test_static_lrmes_is_finite_far_in_the_tail_and_unchanged_elsewhere():
    v = ms.lrmes_static_normal(0.01, 0.02, 0.7, 1, 0.4)                                                            # about 51 standard deviations: the plain ratio underflowed to NaN
    assert math.isfinite(v) and v > 0
    c = math.log(0.6)
    assert v == pytest.approx(0.7 * 0.02 / 0.01 * (-c) * (1 + 1 / (c / 0.01) ** 2), rel=1e-3)                        # inverse Mills ratio ~ |z| (1 + 1/z^2 ...) in the far tail
    assert ms.lrmes_static_normal(0.015, 0.02, 0.7, 126, 0.4) == pytest.approx(0.5208867436471084, rel=1e-12)


def test_bootstrap_counts_below_two_are_refused_and_small_counts_are_answered(tmp_path):
    x = np.random.default_rng(0).standard_normal(300) * 0.01
    with pytest.raises(ms.SystemicError, match="at least 2"):
        ms.bootstrap_covar(x, 0.5 * x, 0.05, "empirical", 1, 0)
    assert ms.bootstrap_covar(x, 0.5 * x + 0.001, 0.05, "empirical", 5, 0)["n_boot_ok"] >= 2
    app = _app(tmp_path, lambda config: make_bundle(n_assets=6, n=500, seed=3, alpha=0.0, macro=False), root=tmp_path)
    r = _safe(app.extra_post["/api/systemic/measure"]({"kind": "covar", "n_obs": 300, "method": "empirical_band", "n_boot": 5, "seed": 1}))
    assert "bootstrap" in r["estimates"]
    with pytest.raises(ApiError, match="at least 2"):
        app.extra_post["/api/systemic/measure"]({"kind": "covar", "n_boot": 1})


def test_overlap_of_a_large_book_is_vectorised():
    H = np.random.default_rng(0).uniform(1, 10, (2000, 20))
    t = time.time()
    o = fs.overlap_matrices(H)
    assert time.time() - t < 3.0 and o["min_overlap"].shape == (2000, 2000)
    W = H / H.sum(axis=1, keepdims=True)
    assert o["min_overlap"][3, 7] == pytest.approx(np.minimum(W[3], W[7]).sum())
