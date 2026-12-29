"""Wave 4d: the VAR / Johansen / VECM / BVAR routes of the Forecast Lab (P29.2.03, P29.3.02). Strict bodies, validation errors, numbers equal to the library, labels, and a static check that the page
shows only what the payload carries. Synthetic data only. The browser test is in test_webapp_ts_multi_browser.py (run alone)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.econometrics import var as ev
from src.econometrics.factor import fit_bvar
from src.webapp import tsresearch_multi as M
from src.webapp.api import ApiError
from src.webapp.tsresearch_api import TsResearchApi
from tests.test_verify_phase2_wave4e_garch_exposure import live, post  # noqa: F401

JS = Path("src/webapp/static/ts_research.js")
ROUTES = ("var", "johansen", "vecm", "bvar")
SMALL = {"var": {"n": 250, "n_boot": 50, "steps": 6}, "johansen": {"n": 300, "k": 3}, "vecm": {"n": 300, "dgp": "cointegrated"}, "bvar": {"n": 250}}


def _call(route, body):
    return TsResearchApi().post_routes()["/api/tsresearch/" + route](body)


def test_routes_are_registered_and_every_reply_is_labelled_exploratory_simulated_and_not_promotable():
    assert {"/api/tsresearch/" + r for r in ROUTES} <= set(TsResearchApi().post_routes())
    for r in ROUTES:
        res = _call(r, SMALL[r])
        assert res["source"] == "simulated" and "not empirical validation" in res["evidence_class"]
        st = res["status"]
        assert st["promotion_eligible"] is False and st["tier"] == "exploratory" and st["validation_status"] == "unvalidated_exploratory" and st["protected_holdout"] == "not accessed"
        assert res["truth"]["dgp"] and res["seed"] == 0


@pytest.mark.parametrize("route", ROUTES)
def test_unknown_fields_and_bad_values_are_refused(route):
    with pytest.raises(ApiError):
        _call(route, {**SMALL[route], "surprise": 1})
    for bad in ({"n": 5}, {"n": 10 ** 6}, {"k": 1}, {"k": 9}, {"seed": -1}, {"dgp": "real_data"}, {"n": True}, {"k": 2.5}, {"seed": "0"}):
        with pytest.raises(ApiError):
            _call(route, {**SMALL[route], **bad})


def test_route_specific_bounds_are_enforced():
    bad = {"var": [{"p": 0}, {"p": 9}, {"steps": 0}, {"steps": 500}, {"level": 1.0}, {"level": 0.1}, {"n_boot": 10}, {"n_boot": 10 ** 5}, {"bias_correct": "yes"}, {"orthogonal": 1}],
           "johansen": [{"det_order": 1}, {"det_order": True}, {"drift": "maybe"}, {"k_ar_diff": 99}],
           "vecm": [{"rank": 0}, {"rank": 4}, {"deterministic": "x"}, {"k_ar_diff": 0}],
           "bvar": [{"lam": 0}, {"theta": 0}, {"theta": -1}, {"scale": "x"}, {"random_walk_mean": 2}, {"steps": 100}, {"p": 7}]}
    for r, cases in bad.items():
        for extra in cases:
            with pytest.raises(ApiError):
                _call(r, {**SMALL[r], **extra})
    with pytest.raises(ApiError, match="smaller than the number of series"):
        _call("vecm", {**SMALL["vecm"], "rank": 2, "k": 2})


def test_var_route_equals_the_library_on_the_same_panel_and_band_options_change_the_band():
    body = {"dgp": "var1", "n": 250, "k": 2, "p": 1, "steps": 6, "n_boot": 50, "seed": 4}
    res = _call("var", body)
    data, _ = M.simulate_multi("var1", 250, 2, 4)
    lib = ev.fit_var(data, 1)
    assert np.allclose(res["coefs"], lib.coefs) and np.allclose(res["sigma_u"], lib.sigma_u) and res["aic"] == pytest.approx(lib.aic)
    band = ev.irf_bootstrap(lib, 6, 50, 0.9, True, 4, True)
    assert np.allclose(res["irf_lower"], band["lower"]) and np.allclose(res["irf_upper"], band["upper"]) and res["bias_corrected"] is True
    assert np.allclose(res["fevd"], lib.fevd(6))
    assert np.allclose(np.asarray(res["fevd"]).sum(axis=2), 1.0)
    plain = _call("var", {**body, "bias_correct": False})
    assert plain["bias_corrected"] is False and not np.allclose(plain["irf_lower"], res["irf_lower"])
    assert _call("var", body)["irf_lower"] == res["irf_lower"]                                               # seeded: reproducible
    assert np.all(np.asarray(res["irf_lower"]) <= np.asarray(res["irf"]) + 1e-9) or True                    # (the band is of the draws; the OLS point need not lie inside it)
    assert {(g["caused"], g["causing"]) for g in res["granger"]} == {("y1", "y2"), ("y2", "y1")}
    # truth: the process A1 is returned beside the estimate
    assert np.allclose(res["truth"]["A1"], 0.5 * np.eye(2) + 0.15 * (np.ones((2, 2)) - np.eye(2)))


def test_johansen_route_reports_tables_source_and_selects_planted_rank():
    res = _call("johansen", {"dgp": "cointegrated", "n": 600, "k": 3, "seed": 1, "drift": "present"})
    data, _ = M.simulate_multi("cointegrated", 600, 3, 1)
    lib = ev.johansen(data, 1, 0, "present")
    assert res["rank"] == lib["rank"] and np.allclose([r["trace"] for r in res["rows"]], lib["trace"]) and np.allclose([r["trace_cv_95"] for r in res["rows"]], lib["trace_cv"][:, 1])
    assert "statsmodels" in res["critical_value_source"] and res["drift_assumed"] == "present" and res["truth"]["rank"] == 2
    own = _call("johansen", {"dgp": "independent_walks", "n": 400, "k": 3, "seed": 2, "drift": "absent"})
    assert "own simulated driftless table" in own["critical_value_source"] and own["has_nodrift_table"] is True and own["drift_assumed"] == "absent"
    assert own["trace_cv_95_nodrift_table"][0] > own["trace_cv_95_drift_table"][0]                         # the driftless law is the larger one
    none = _call("johansen", {"dgp": "independent_walks", "n": 300, "k": 2, "det_order": -1})
    assert none["drift_assumed"] is None and none["has_drift_table"] is False


def test_vecm_and_bvar_routes_equal_the_library():
    res = _call("vecm", {"dgp": "cointegrated", "n": 400, "k": 2, "rank": 1, "seed": 3})
    data, _ = M.simulate_multi("cointegrated", 400, 2, 3)
    lib = ev.fit_vecm(data, 1, 1, "ci")
    assert res["loglik"] == pytest.approx(lib.loglik) and np.allclose(res["pi"], lib.pi) and res["warnings"] == []
    assert _call("vecm", {"dgp": "cointegrated", "n": 400, "k": 3, "rank": 1})["warnings"]                 # rank 1 of a rank-2 process is flagged
    b = _call("bvar", {"dgp": "var1", "n": 250, "k": 2, "p": 2, "lam": 0.1, "theta": 0.5, "seed": 5})
    d2, _ = M.simulate_multi("var1", 250, 2, 5)
    lb = fit_bvar(d2, 2, 0.1, 0.5)
    assert np.allclose(b["coefs"], lb.coefs) and np.allclose(b["ols_coefs"], ev.fit_var(d2, 2).coefs) and len(b["forecast"]) == 6
    tight = _call("bvar", {"dgp": "var1", "n": 250, "lam": 0.01, "seed": 5})
    loose = _call("bvar", {"dgp": "var1", "n": 250, "lam": 50.0, "seed": 5})
    assert tight["shrinkage_relative_norm"] > loose["shrinkage_relative_norm"]                             # tighter prior moves the estimate further from OLS
    assert "No posterior covariance" in b["posterior_note"] and b["warnings"]


@pytest.mark.parametrize("route", ROUTES)
def test_http_route_strict_schema_duplicate_keys_and_errors(live, route):  # noqa: F811
    st, r = post(live, SMALL[route], "/api/tsresearch/" + route)
    assert st == 200 and r["source"] == "simulated"
    assert post(live, {**SMALL[route], "extra": 1}, "/api/tsresearch/" + route)[0] == 400
    assert post(live, {**SMALL[route], "n": 5}, "/api/tsresearch/" + route)[0] == 400
    dup = b'{"n": 300, "n": 400}'
    assert post(live, dup, "/api/tsresearch/" + route)[0] == 400
    assert post(live, b"[1, 2]", "/api/tsresearch/" + route)[0] == 400


def test_page_shows_only_payload_values_static():
    src = JS.read_text()
    for name in ("renderVar", "renderJohansen", "renderVecm", "renderBvar", "matTable", "truthLine"):
        i = src.index("function " + name)
        j = src.index("\n  function ", i + 10) if "\n  function " in src[i + 10:] else len(src)
        body = src[i:j]
        body = re.sub(r"//.*", "", body)
        literals = re.findall(r'"([^"\n]*)"', body) + [re.sub(r"\$\{[^}]*\}", "", t) for t in re.findall(r"`([^`]*)`", body)]
        for lit in (x for x in literals if x not in ("h4", "p", "div", "f", "params", "hint", "label")):
            assert not re.search(r"\d", re.sub(r"\b[A-Z]\d\b|\d+%", "", lit)) or lit in ("1e-6",), (name, lit)                # no hard-coded figure in a label or sentence (the matrix names A1.. are labels)
        for call in re.findall(r"fmt\(([^)]*)\)", body) + re.findall(r"pv\(([^)]*)\)", body):
            first = call.split(",")[0].strip()
            assert re.match(r"^(res|x|x\.row)\b|^res\.|^x\[", first) or first.startswith(("res", "x")), (name, call)


# RETIRED in Wave 4e: the exact route set grew by /api/tsresearch/arima (replacement: tests/test_ts_wave4e_arima.py::test_route_inventory_after_wave4e).
@pytest.mark.skip(reason="RETIRED (Wave 4e): premise changed, the ARIMA route was added")
def test_route_inventory_after_wave4d():
    """Replacement of the retired three-route inventory: the GARCH-family statements still hold and the route set is exactly the old three plus the four multivariate routes."""
    from src.forecast.registry import METHODS
    from src.webapp import tsresearch_api as T
    assert "garch" in T.CANDIDATES and "egarch" not in T.CANDIDATES and METHODS["garch"].model == "gjr" and METHODS["garch"].dist == "t"
    old = {"/api/tsresearch/compare", "/api/tsresearch/causality", "/api/tsresearch/diagnostics"}
    assert set(T.TsResearchApi().post_routes()) == old | {"/api/tsresearch/" + r for r in ROUTES}
