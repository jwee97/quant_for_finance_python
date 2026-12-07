"""Round-3 independent verification of the S12.0.15 and S12.0.14 fixes: the secular solution is returned when SLSQP fails (semantics of solver_converged / selected / agreement), the delta-hedged short-gamma sweeps, refusal only when no
solution exists, the API's linear numeric check tolerating a missing solver result, the warm start leaving the round-1/2 adversarial results intact, the LRMES cap disclosure, and n_boot refusals of mes_empirical."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.systemic import measures as ms
from src.systemic import stress as st
from src.webapp.api import ApiError
from tests.test_verify_systemic_api import app, call  # noqa: F401  (module fixture)
from tests.test_verify_systemic_stress import random_cov, ray_search
from tests.test_webapp_assets_ml import _safe

MINIMAL = dict(S=[[4e-4, -9e-4], [-9e-4, 2.7e-3]], d=[1e-9, -2.26], G=[[-855728.5, 0.0], [0.0, -855728.5]], L=2474.0)


def feasible(out, S, d, G, L):
    s = np.asarray(out["shock"])
    assert -(d @ s + 0.5 * s @ G @ s) == pytest.approx(L, rel=1e-6)
    assert math.sqrt(s @ np.linalg.pinv(S) @ s) == pytest.approx(out["mahalanobis"], rel=1e-6)


# ------------------------------------------------------------------------------------------------------------------------------------ S12.0.15
def test_the_minimal_round_two_case_is_answered_with_the_global_minimum_and_consistent_semantics():
    S, d, G, L = np.array(MINIMAL["S"]), np.array(MINIMAL["d"]), np.array(MINIMAL["G"]), MINIMAL["L"]
    out = st.reverse_stress_quadratic(S, d, G, L)
    ref = ray_search(S, d, G, L, 60_000, 1)
    assert out["mahalanobis"] == pytest.approx(ref, rel=1e-5) and out["mahalanobis"] == pytest.approx(1.3859, abs=2e-4)
    feasible(out, S, d, G, L)
    assert out["secular"] is not None and out["selected"] in ("secular", "numeric")
    if out["solver_converged"]:
        assert out["numeric"] is not None and out["agreement"] is not None and out["agreement"] < 1e-5 and out["numeric"]["mahalanobis"] == pytest.approx(ref, rel=1e-5)
    else:
        assert out["numeric"] is None and out["agreement"] is None and out["selected"] == "secular"
    assert out["mahalanobis"] <= out["secular"]["mahalanobis"] * (1 + 1e-12)


def test_semantics_hold_in_both_branches_when_the_solver_is_forced_to_fail(monkeypatch):
    """Force SLSQP to report failure for every start: the secular solution must be returned with numeric None, solver_converged False, agreement None, selected 'secular'."""
    class Failed:
        success = False
        x = np.zeros(2)
        fun = 0.0

    monkeypatch.setattr(st.optimize, "minimize", lambda *a, **k: Failed())
    S, d, G, L = np.array(MINIMAL["S"]), np.array(MINIMAL["d"]), np.array(MINIMAL["G"]), MINIMAL["L"]
    out = st.reverse_stress_quadratic(S, d, G, L)
    assert out["solver_converged"] is False and out["numeric"] is None and out["agreement"] is None and out["selected"] == "secular"
    assert out["mahalanobis"] == pytest.approx(1.3859, abs=2e-4)
    feasible(out, S, d, G, L)
    # and with no secular solution either (long gamma, delta neutral) the refusal is kept
    with pytest.raises(st.SystemicError):
        st.reverse_stress_quadratic(np.eye(2) * 1e-4, np.zeros(2), np.diag([4e6, 4e6]), 10.0)


@pytest.mark.parametrize("scale", [1e-9, 1e-6, 1e-3, 1e-1, 1.0])
@pytest.mark.parametrize("family", ["uniform", "diag"])
def test_hedged_short_gamma_sweep_has_zero_refusals_and_the_headline_equals_the_ray_search_minimum(family, scale):
    rng = np.random.default_rng(int(round(10 * (9 + math.log10(scale)))) * 100 + (7 if family == "uniform" else 13))
    refused, worse, infeasible = [], [], []
    n_draw = 40
    for i in range(n_draw):
        n = int(rng.integers(2, 6))
        S = random_cov(rng, n, 0.02, 10)
        G = -(10 ** rng.uniform(5.5, 6.5)) * np.eye(n) if family == "uniform" else -np.diag(10 ** rng.uniform(5.5, 6.5, n))
        d = rng.standard_normal(n) * scale
        L = float(rng.uniform(0.2, 2.0)) * 5e3
        ref = ray_search(S, d, G, L, 25_000, i)
        try:
            out = st.reverse_stress_quadratic(S, d, G, L)
        except st.SystemicError:
            refused.append(i)
            continue
        s = np.asarray(out["shock"])
        if abs(-(d @ s + 0.5 * s @ G @ s) - L) > 1e-5 * L:
            infeasible.append(i)
        if out["mahalanobis"] > ref * (1 + 1e-5) or out["mahalanobis"] < ref * (1 - 5e-3):
            worse.append((i, out["mahalanobis"], ref))
        assert (out["numeric"] is None) == (not out["solver_converged"]) and (out["agreement"] is None) == (out["numeric"] is None or out["secular"] is None)
    assert not refused and not infeasible and not worse, (refused, infeasible, worse[:3])


def test_refusal_is_kept_only_when_no_solution_exists():
    S = np.diag([1e-4, 4e-4])
    for d in (np.zeros(2), np.array([1e-9, 1e-9]), np.array([1e-3, 0.0])):
        with pytest.raises(st.SystemicError):                      # long gamma: the loss is bounded by g'H^-1 g / 2, far below the target
            st.reverse_stress_quadratic(S, d, np.diag([4e6, 4e6]), 10.0)
    # mixed signs with a tiny delta: the concave direction gives a solution, which must be returned
    G = np.diag([4e6, -3e6])
    out = st.reverse_stress_quadratic(S, np.array([1e-9, 1e-9]), G, 100.0)
    assert out["mahalanobis"] == pytest.approx(ray_search(S, np.array([1e-9, 1e-9]), G, 100.0, 30_000, 1), rel=1e-5)
    # bounds so tight that no shock produces the loss: refused
    with pytest.raises(st.SystemicError):
        st.reverse_stress_quadratic(S, np.array([1e5, 5e4]), np.diag([-1e6, -1e6]), 5e3, bounds=[1e-6, 1e-6])


def test_the_warm_start_leaves_round_one_and_two_adversarial_results_intact():
    from tests.test_verify_systemic_round2 import REFUSED_CASES
    from tests.test_verify_systemic_stress import FROZEN
    for c in list(FROZEN.values()) + list(REFUSED_CASES.values()):
        S, d, G, L = np.array(c["S"]), np.array(c["d"]), np.array(c["G"]), c["L"]
        out = st.reverse_stress_quadratic(S, d, G, L)
        assert out["mahalanobis"] == pytest.approx(ray_search(S, d, G, L, 60_000, 1), rel=1e-4)
        feasible(out, S, d, G, L)
    # the hard case and a linear-gamma-free book (gamma 0): the quadratic route equals the linear closed form
    S = np.diag([1e-4, 1e-4, 4e-4])
    assert st.reverse_stress_quadratic(S, np.zeros(3), np.diag([-2e6, -2e6, -1e5]), 400.0)["mahalanobis"] == pytest.approx(math.sqrt(2 * 400.0 / 200.0), rel=1e-6)
    Sg = np.array([[1e-4, 3e-5], [3e-5, 4e-4]])
    w = np.array([1e6, -2e5])
    lin = st.reverse_stress_linear(Sg, w, 3e4)
    quad = st.reverse_stress_quadratic(Sg, w, np.zeros((2, 2)), 3e4)
    assert quad["mahalanobis"] == pytest.approx(lin["mahalanobis"], rel=1e-6)


def test_the_api_linear_numeric_check_tolerates_a_missing_solver_result(app, monkeypatch):  # noqa: F811
    body = {"kind": "reverse", "exposures": [1e6, -2e5], "vols": [0.01, 0.02], "correlation": 0.3, "loss": 5e4}
    normal = _safe(call(app, "stress", body))
    assert normal["result"]["numeric_check"]["max_abs_shock_difference"] < 1e-8
    from src.webapp import systemic_api
    real = systemic_api.st.reverse_stress_linear_numeric

    def failing(*a, **k):
        r = real(*a, **k)
        return {**r, "numeric": None, "solver_converged": False}
    monkeypatch.setattr(systemic_api.st, "reverse_stress_linear_numeric", failing)
    r = _safe(call(app, "stress", body))
    assert r["result"]["numeric_check"] is None and r["result"]["loss_achieved"] == pytest.approx(5e4)


def test_the_api_quadratic_route_answers_the_minimal_case_with_json_safe_nulls(app):  # noqa: F811
    S = np.array(MINIMAL["S"])
    vols = list(np.sqrt(np.diag(S)))
    corr = float(S[0, 1] / (vols[0] * vols[1]))
    body = {"kind": "reverse", "mode": "quadratic", "exposures": [1e-9, -2.26], "delta": [1e-9, -2.26], "vols": vols, "correlation": corr if corr > -0.05 else 0.0, "loss": 2474.0, "gamma": MINIMAL["G"]}
    if corr < -0.05:                                                      # the API's correlation helper does not take negative values below -0.05: pass the covariance directly
        body.pop("vols"), body.pop("correlation")
        body["cov"] = MINIMAL["S"]
    r = _safe(call(app, "stress", body))
    assert r["result"]["mahalanobis"] == pytest.approx(1.3859, abs=3e-4) and r["result"]["loss_achieved"] == pytest.approx(2474.0, rel=1e-6)
    assert "solver_converged" in r["result"] and r["result"]["selected"] in ("secular", "numeric")


# ------------------------------------------------------------------------------------------------------------------------------------ S12.0.14
SRISK_BASE = {"kind": "srisk", "k": 0.08, "lrmes_method": "static_normal", "sd_m": 0.01, "h": 1, "decline": 0.4}


def test_a_capped_lrmes_is_disclosed_in_the_reply_the_warning_and_the_number_used(app):  # noqa: F811
    firms = [{"name": "big", "equity": 50.0, "debt": 800.0, "sd_i": 0.03, "rho": 0.9}, {"name": "small", "equity": 50.0, "debt": 800.0, "sd_i": 0.02, "rho": 0.7}]
    r = _safe(call(app, "measure", {**SRISK_BASE, "firms": firms}))
    raw_big, raw_small = ms.lrmes_static_normal(0.01, 0.03, 0.9, 1, 0.4), ms.lrmes_static_normal(0.01, 0.02, 0.7, 1, 0.4)
    assert raw_big > 1 > raw_small
    assert [c["name"] for c in r["lrmes_capped"]] == ["big"] and r["lrmes_capped"][0]["formula_value"] == pytest.approx(raw_big, rel=1e-12) and r["lrmes_capped"][0]["used"] == 1.0
    assert any("CAPPED" in w and "LRMES of big CAPPED" in w and "LRMES of small" not in w and "smaller" in w for w in r["warnings"])
    rows = {x["name"]: x for x in r["result"]["rows"]}
    assert rows["big"]["lrmes"] == 1.0 and rows["small"]["lrmes"] == pytest.approx(raw_small, rel=1e-12)
    # SRISK numbers are what the formula gives for the numbers used (capped 1.0 -> kD; uncapped -> the formula): recomputed here
    assert rows["big"]["srisk"] == pytest.approx(0.08 * 800 - 0.92 * 50 * (1 - 1.0)) and rows["small"]["srisk"] == pytest.approx(0.08 * 800 - 0.92 * 50 * (1 - raw_small), rel=1e-12)
    assert r["result"]["aggregate_srisk"] == pytest.approx(rows["big"]["srisk"] + rows["small"]["srisk"])


def test_srisk_numbers_and_replies_are_unchanged_when_nothing_is_capped(app):  # noqa: F811
    firms = [{"name": "A", "equity": 100.0, "debt": 900.0, "lrmes": 0.5}, {"name": "B", "equity": 400.0, "debt": 100.0, "lrmes": 0.3}]
    r = _safe(call(app, "measure", {"kind": "srisk", "k": 0.08, "firms": firms}))
    assert r["lrmes_capped"] == [] and not any("CAPPED" in w for w in r["warnings"]) and r["result"]["rows"][0]["srisk"] == pytest.approx(26.0) and r["result"]["aggregate_srisk"] == pytest.approx(26.0)
    for method in ("exact_normal", "static_normal"):
        f = [{"name": "C", "equity": 50.0, "debt": 800.0, "sd_i": 0.02, "rho": 0.7}]
        r2 = _safe(call(app, "measure", {"kind": "srisk", "lrmes_method": method, "sd_m": 0.015, "h": 126, "decline": 0.4, "firms": f}))
        fn = ms.lrmes_exact_normal if method == "exact_normal" else ms.lrmes_static_normal
        assert r2["lrmes_capped"] == [] and r2["result"]["rows"][0]["lrmes"] == pytest.approx(fn(0.015, 0.02, 0.7, 126, 0.4), rel=1e-12)
    # exact LRMES is an arithmetic loss and never needs a cap
    assert call(app, "measure", {**SRISK_BASE, "lrmes_method": "exact_normal", "firms": [{"name": "big", "equity": 50.0, "debt": 800.0, "sd_i": 0.3, "rho": 0.99}]})["lrmes_capped"] == []
    # a negative static value (negative correlation) is floored at 0 and flagged too
    neg = _safe(call(app, "measure", {**SRISK_BASE, "firms": [{"name": "hedge", "equity": 50.0, "debt": 800.0, "sd_i": 0.02, "rho": -0.5}]}))
    assert neg["lrmes_capped"] and neg["lrmes_capped"][0]["used"] == 0.0 and neg["result"]["rows"][0]["lrmes"] == 0.0 and any("CAPPED" in w for w in neg["warnings"])
    # user-supplied lrmes above 1 is still refused rather than capped
    with pytest.raises(ApiError):
        call(app, "measure", {"kind": "srisk", "firms": [{"name": "C", "equity": 50, "debt": 800, "lrmes": 1.5}]})


def test_mes_empirical_n_boot_semantics_zero_or_two_and_up_refuse_the_rest():
    rng = np.random.default_rng(3)
    z = rng.standard_normal((300, 2))
    m, f = z[:, 0], 0.6 * z[:, 0] + 0.8 * z[:, 1]
    base = ms.mes_empirical(m, f, 0.05)
    assert "bootstrap_se" not in base
    for bad in (1, -1, -5, 2.5, 2.0, True, False, None, "3", [2]):
        with pytest.raises(ms.SystemicError):
            ms.mes_empirical(m, f, 0.05, bad, 1)
    for nb in (0, 2, 3, 20):
        out = ms.mes_empirical(m, f, 0.05, nb, 1)
        if nb:
            assert math.isfinite(out["bootstrap_se"]) and out["bootstrap_interval"][0] <= out["bootstrap_interval"][1]
        else:
            assert "bootstrap_se" not in out
        assert out["mes"] == pytest.approx(base["mes"])                                       # the point estimate does not depend on the bootstrap setting
    assert ms.mes_empirical(m, f, 0.05, 20, 4) == ms.mes_empirical(m, f, 0.05, 20, 4)           # seeded


def test_the_fixers_edit_of_my_mes_test_was_legitimate_but_vacuous_so_it_is_restated_strictly():
    """The edit made the old test return early on SystemicError (its own docstring allowed 'refused or omitted'): legitimate, but it no longer checks anything once n_boot = 1 is refused. The strict form above (parametrised refusals)
    and this one-liner pin the behaviour."""
    rng = np.random.default_rng(3)
    z = rng.standard_normal((300, 2))
    with pytest.raises(ms.SystemicError, match="at least 2"):
        ms.mes_empirical(z[:, 0], z[:, 1], 0.05, 1, 1)
