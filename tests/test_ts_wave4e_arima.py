"""Wave 4e: the ARIMA route of the Forecast Lab (P29.2.02). Numbers are checked against statsmodels SARIMAX (a different implementation from the Kalman code under test), bodies are strict, and the page
shows only payload figures. Synthetic data only. The browser test is in test_webapp_ts_arima_browser.py (run alone)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.webapp.api import ApiError
from src.webapp.tsresearch_api import TsResearchApi
from src.webapp.tsresearch_arima import simulate_arma
from tests.test_verify_phase2_wave4e_garch_exposure import live, post  # noqa: F401


def _call(body):
    return TsResearchApi().post_routes()["/api/tsresearch/arima"](body)


def test_route_labels_and_registration():
    assert "/api/tsresearch/arima" in TsResearchApi().post_routes()
    r = _call({"n": 300})
    assert r["source"] == "simulated" and "not empirical validation" in r["evidence_class"]
    st = r["status"]
    assert st["promotion_eligible"] is False and st["tier"] == "exploratory" and st["protected_holdout"] == "not accessed" and r["truth"]["phi"] == 0.6


@pytest.mark.parametrize("body,order,trend", [({"dgp": "arma", "n": 500, "phi": 0.6, "theta": 0.3, "p": 1, "q": 1, "seed": 2}, (1, 0, 1), "c"),
                                                ({"dgp": "arma", "n": 500, "phi": 0.7, "theta": 0.0, "p": 1, "q": 0, "seed": 3}, (1, 0, 0), "c"),
                                                ({"dgp": "integrated", "n": 500, "phi": 0.5, "theta": 0.2, "p": 1, "d": 1, "q": 1, "trend": "n", "seed": 4}, (1, 1, 1), "n")])
def test_route_equals_statsmodels_sarimax(body, order, trend):
    res = _call(body)
    y, _ = simulate_arma(body["dgp"], body["n"], body["phi"], body.get("theta", 0.3), body["seed"])
    sm = SARIMAX(y.to_numpy(), order=order, trend="c" if trend == "c" and order[1] == 0 else "n", enforce_stationarity=True, enforce_invertibility=True).fit(disp=False, maxiter=200)
    assert res["loglik"] == pytest.approx(sm.llf, abs=0.05)
    mine = {p["name"]: p["value"] for p in res["params"]}
    sm_params = dict(zip(sm.param_names, sm.params))
    pairs = [("mean", "intercept"), ("ar1", "ar.L1"), ("ma1", "ma.L1"), ("sigma2", "sigma2")]
    if "mean" in mine:                                                                                      # SARIMAX's intercept c is the drift of the AR form; the process mean is c / (1 - phi)
        phi_sm = sm_params.get("ar.L1", 0.0)
        assert mine["mean"] == pytest.approx(sm_params["intercept"] / (1 - phi_sm), abs=0.06)
    for a, b in pairs:
        if a in mine and b in sm_params and a != "mean":
            assert mine[a] == pytest.approx(sm_params[b], abs=0.03 if a != "sigma2" else 0.03), (a, mine[a], sm_params[b])
    fc = sm.get_forecast(10)
    f = res["forecast"]
    assert np.allclose([x["mean"] for x in f], fc.predicted_mean, atol=0.08, rtol=0)
    assert np.allclose([x["se"] for x in f], fc.se_mean, rtol=0.03)
    ci = fc.conf_int(alpha=0.05)
    assert np.allclose([x["lower"] for x in f], ci[:, 0], atol=0.2) and np.allclose([x["upper"] for x in f], ci[:, 1], atol=0.2)


def test_information_criteria_and_ljung_box_are_consistent_and_match_statsmodels():
    res = _call({"n": 500, "seed": 5, "lags": 12})
    k = len(res["params"])
    assert res["aic"] == pytest.approx(-2 * res["loglik"] + 2 * k) and res["bic"] == pytest.approx(-2 * res["loglik"] + np.log(res["nobs"]) * k)
    y, _ = simulate_arma("arma", 500, 0.6, 0.3, 5)
    from src.econometrics.arima import fit_arima
    r = fit_arima(y, (1, 0, 1), "c")
    lb = acorr_ljungbox(r.residuals.to_numpy(), lags=[12], model_df=2)
    assert res["ljung_box"]["statistic"] == pytest.approx(float(lb["lb_stat"].iloc[0]), rel=1e-6) and res["ljung_box"]["pvalue"] == pytest.approx(float(lb["lb_pvalue"].iloc[0]), rel=1e-4)
    assert res["ljung_box"]["pvalue"] > 0.01                                                              # a correctly specified model leaves white residuals (seeded: fixed outcome)


def test_forecast_intervals_widen_and_missing_data_rule():
    r = _call({"n": 300, "steps": 20, "alpha": 0.1, "seed": 1})
    ses = [x["se"] for x in r["forecast"]]
    assert all(b >= a - 1e-12 for a, b in zip(ses, ses[1:])) and all(x["lower"] < x["mean"] < x["upper"] for x in r["forecast"])
    e = _call({"n": 300, "missing": "edges", "seed": 1})
    assert e["n_trimmed_missing"] == 8 and e["nobs"] == 292
    with pytest.raises(ApiError, match="inside the sample"):
        _call({"n": 300, "missing": "interior"})


def test_strict_body_integer_fields_refuse_float_bool_null_string():
    for key in ("n", "p", "d", "q", "steps", "lags", "seed"):
        for bad in (5.0, 5.5, True, None, "5", [5]):
            with pytest.raises(ApiError):
                _call({"n": 300, key: bad} if key != "n" else {"n": bad})
    for bad in ({"surprise": 1}, {"dgp": "real"}, {"trend": "ct"}, {"missing": "all"}, {"n": 10}, {"p": 4}, {"d": 3}, {"steps": 0}, {"steps": 61}, {"alpha": 0.0}, {"alpha": 0.9}, {"phi": 1.0}, {"theta": -1.5}, {"lags": 41}):
        with pytest.raises(ApiError):
            _call({"n": 300, **bad})


def test_every_integer_field_of_every_tsresearch_route_refuses_a_float():
    """One shared validator: a JSON float 5.0 (equal to an integer) is refused by all integer fields of the compare, causality, diagnostics, VAR, Johansen, VECM, BVAR and ARIMA routes."""
    api = TsResearchApi().post_routes()
    cases = {"compare": ["n", "horizon", "n_origins", "n_paths", "seed"], "causality": ["origin", "seed"], "diagnostics": ["n", "seed"], "var": ["n", "k", "p", "steps", "n_boot", "seed"],
             "johansen": ["n", "k", "k_ar_diff", "det_order", "seed"], "vecm": ["n", "k", "rank", "k_ar_diff", "seed"], "bvar": ["n", "k", "p", "steps", "seed"]}
    good = {"n": 500, "k": 2, "p": 1, "steps": 3, "n_boot": 50, "seed": 1, "horizon": 5, "n_origins": 25, "n_paths": 100, "origin": 700, "k_ar_diff": 1, "det_order": 0, "rank": 1}
    for route, keys in cases.items():
        for key in keys:
            for bad in (float(good[key]), True, None):
                with pytest.raises(ApiError):
                    api["/api/tsresearch/" + route]({key: bad})


def test_http_strictness_duplicate_keys_and_errors(live):  # noqa: F811
    st, r = post(live, {"n": 300}, "/api/tsresearch/arima")
    assert st == 200 and r["source"] == "simulated"
    assert post(live, {"n": 300.0}, "/api/tsresearch/arima")[0] == 400
    assert post(live, b'{"n": 300, "n": 400}', "/api/tsresearch/arima")[0] == 400
    assert post(live, {"n": 300, "missing": "interior"}, "/api/tsresearch/arima")[0] == 400
    assert post(live, b"[1]", "/api/tsresearch/arima")[0] == 400


def test_page_arima_renderer_shows_only_payload_values_static():
    src = Path("src/webapp/static/ts_research.js").read_text()
    i = src.index("function renderArima")
    j = src.index("\n  function ", i + 10)
    body = re.sub(r"//.*", "", src[i:j])
    literals = re.findall(r'"([^"\n]*)"', body) + [re.sub(r"\$\{[^}]*\}", "", t) for t in re.findall(r"`([^`]*)`", body)]
    for lit in (x for x in literals if x not in ("h4", "p", "hint")):
        assert not re.search(r"\d", re.sub(r"\b[A-Z]\d\b|\d+%", "", lit)), lit
    for call in re.findall(r"(?:fmt|pv)\(([^)]*)\)", body):
        assert call.split(",")[0].strip().startswith(("res", "x")), call


def test_route_inventory_after_wave4e():
    """Replacement of the retired exact-route-set inventories: the original three, the four multivariate routes of Wave 4d and the ARIMA route."""
    old = {"/api/tsresearch/compare", "/api/tsresearch/causality", "/api/tsresearch/diagnostics"}
    multi = {"/api/tsresearch/" + r for r in ("var", "johansen", "vecm", "bvar")}
    assert set(TsResearchApi().post_routes()) == old | multi | {"/api/tsresearch/arima"}
