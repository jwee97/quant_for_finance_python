"""The /api/systemic endpoints: strict typing (no bool/str/None as numbers), caps before work, no 500 on garbage, labelled sources, no NaN in JSON, jobs for long requests, closed-form truth beside the
estimates, point-in-time results, the calibrated/hypothetical refusal and a catalog that lists every S12 requirement with verified-or-not references."""

from __future__ import annotations

import json
import re
import time

import numpy as np
import pytest

from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

P = "/api/systemic/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("systemic_api")
    bundle = make_bundle(n_assets=6, n=500, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def post(app, name, body):
    return _safe(app.extra_post[P + name](body))


def refused(app, name, body, fragment=None):
    with pytest.raises(ApiError) as e:
        app.extra_post[P + name](body)
    if fragment:
        assert fragment in str(e.value), str(e.value)
    return str(e.value)


# ------------------------------------------------------------------------------------------------------------------------------ catalog
def test_catalog_lists_all_twenty_one_rows_references_parameters_and_limits(app):
    c = _safe(app.extra_get[P + "catalog"]({}))
    assert c["source"] == "platform" and [r["id"] for r in c["rows"]] == [f"S12.0.{i:02d}" for i in range(1, 22)]
    assert {"almgren_chriss", "adrian_brunnermeier", "acharya_et_al", "brownlees_engle", "eisenberg_noe", "glasserman_young_2015", "greenwood_landier_thesmar", "bangia_et_al"} <= set(c["references"])
    assert all(r["status"].startswith("verified") or "NOT" in r["status"] or "not verified" in r["status"] for r in c["references"].values())
    assert c["references"]["battiston"]["status"].count("NOT checked") == 1
    names = {p["name"] for p in c["parameters"]}
    assert {"depth_total", "haircut", "penalty", "adv_dollars", "shock"} <= names and c["platform_tickers"] == ["A00", "A01", "A02", "A03", "A04", "A05"]
    assert c["limitations"] and any("predictions" in x for x in c["limitations"]) and c["evidence_keys"] == ["source", "data_window", "method", "error"]
    assert any("prediction" in n for n in c["notes"])


# ------------------------------------------------------------------------------------------------------------------------------ measures
def test_covar_on_a_simulated_normal_world_returns_estimates_beside_the_closed_form(app):
    r = post(app, "measure", {"kind": "covar", "n_obs": 3000, "rho": 0.6, "sd_x": 0.01, "sd_y": 0.02, "seed": 1, "q": 0.05})
    assert r["source"] == "simulated" and "SIMULATED" in r["description"] and set(r["estimates"]) == {"quantreg", "empirical_band", "empirical_exceed"}
    t = r["truth"]
    assert abs(r["estimates"]["quantreg"]["delta_covar"] - t["delta_covar"]) < 0.004 and t["family"] == "normal" and t["exceed_event_covar"] < t["covar"]
    assert any("ASSOCIATIONS" in w for w in r["warnings"])
    r2 = post(app, "measure", {"kind": "covar", "family": "student", "nu": 4, "method": "empirical_band", "n_boot": 30, "seed": 2})
    assert "bootstrap" in r2["estimates"] and len(r2["estimates"]["bootstrap"]["empirical_band"]["delta_covar"]) == 2 and r2["truth"]["family"] == "student"
    again = post(app, "measure", {"kind": "covar", "family": "student", "nu": 4, "method": "empirical_band", "n_boot": 30, "seed": 2})
    assert again["estimates"] == r2["estimates"]                                                                  # seeded


def test_platform_data_is_labelled_historical_and_user_data_user_file(app):
    r = post(app, "measure", {"kind": "mes", "source": "platform", "x_ticker": "EW", "y_ticker": "A00", "q": 0.05})
    assert r["source"] == "platform" and "HISTORICAL" in r["description"] and r["result"]["n_tail"] >= 5
    x = list(np.random.default_rng(0).standard_normal(120) * 0.01)
    y = [0.5 * a + 0.001 for a in x]
    u = post(app, "measure", {"kind": "covar", "source": "user", "x": x, "y": y, "method": "empirical_band"})
    assert u["source"] == "user_file"
    refused(app, "measure", {"kind": "mes", "source": "platform", "x_ticker": "A00", "y_ticker": "A00"}, "different tickers")
    refused(app, "measure", {"kind": "mes", "source": "platform", "x_ticker": "ZZZ"})


def test_rolling_covar_endpoint_is_point_in_time(app):
    rng = np.random.default_rng(4)
    x = rng.standard_normal(700) * 0.01
    y = 0.5 * x + rng.standard_normal(700) * 0.01
    body = {"kind": "rolling_covar", "source": "user", "x": list(x), "y": list(y), "window": 250, "step": 25}
    a = post(app, "measure", body)["result"]
    x2, y2 = x.copy(), y.copy()
    x2[500:], y2[500:] = rng.standard_normal(200) * 0.05, rng.standard_normal(200) * 0.05
    b = post(app, "measure", {**body, "x": list(x2), "y": list(y2)})["result"]
    keep = [i for i, t in enumerate(a["index"]) if t <= 499]
    assert keep and [a["covar"][i] for i in keep] == [b["covar"][i] for i in keep]
    assert a["covar"] != b["covar"]


def test_lrmes_and_srisk_endpoints(app):
    r = post(app, "measure", {"kind": "lrmes", "n_sim": 300000, "seed": 1})
    res = r["result"]
    assert abs(res["simulated"]["lrmes"] - res["exact_normal"]) < 4 * res["simulated"]["se"] and res["static_minus_exact"] > 0 and r["source"] == "simulated"
    s = post(app, "measure", {"kind": "srisk", "k": 0.08, "firms": [{"name": "A", "equity": 100, "debt": 900, "lrmes": 0.5}, {"name": "B", "equity": 400, "debt": 100, "lrmes": 0.3}]})
    assert s["source"] == "user_file" and s["result"]["rows"][0]["srisk"] == pytest.approx(26.0) and "USER-SUPPLIED" in s["inputs_status"]
    d = post(app, "measure", {"kind": "srisk", "firms": [{"name": "C", "equity": 50, "debt": 800, "sd_i": 0.02, "rho": 0.7}], "h": 126})
    assert 0 < d["result"]["rows"][0]["lrmes"] < 1
    refused(app, "measure", {"kind": "srisk", "firms": [{"name": "C", "equity": 50, "debt": 800}]}, "give lrmes")
    refused(app, "measure", {"kind": "srisk", "firms": [{"name": "C", "equity": 50, "debt": 800, "lrmes": 1.5}]})
    refused(app, "measure", {"kind": "srisk", "firms": []})
    refused(app, "measure", {"kind": "srisk", "firms": [{"name": "C", "equity": 50, "debt": 800, "lrmes": 0.5, "extra": 1}]})


# ------------------------------------------------------------------------------------------------------------------------------ liquidity and stress
def test_lvar_and_horizon_endpoints(app):
    r = post(app, "liquidity", {"kind": "lvar", "mode": "exogenous", "values": [1e6, 2e6], "vols": [0.01, 0.02], "correlation": 0.3})
    assert r["result"]["lvar"] > r["result"]["var"] and "USER-SUPPLIED" in r["spread_moments_status"]
    e = post(app, "liquidity", {"kind": "lvar", "mode": "endogenous", "values": [3e6, 2e6], "vols": [0.01, 0.02], "adv": [1e6, 1e6], "adv_haircut": 0.5})
    assert e["result"]["days"] >= 1 and e["result"]["lvar_endogenous"] > 0
    h = post(app, "liquidity", {"kind": "horizon", "values": [1e6, 2e6, -3e6], "adv": [1e6, 5e6, 2e7], "shares": [0.5, 0.99]})
    assert h["verification"]["max_relative_gap"] < 1e-9 and h["with_limits"]["horizon_days"]["0.5"] > 0
    inf = post(app, "liquidity", {"kind": "horizon", "values": [1e6, 2e6], "adv": [1e6, 0.0]})
    assert inf["with_limits"]["horizon_days"]["1.0"] is None                                                       # infinity is null in JSON, never NaN
    refused(app, "liquidity", {"kind": "lvar", "mode": "endogenous", "values": [1e12], "vols": [0.01], "adv": [1e3]}, "days")


def test_reverse_stress_linear_with_numeric_check_and_quadratic_modes(app):
    r = post(app, "stress", {"kind": "reverse", "exposures": [1e6, -2e5, 3e5], "vols": [0.01, 0.02, 0.015], "correlation": 0.3, "loss": 5e4})
    x = r["result"]
    assert x["loss_achieved"] == pytest.approx(5e4) and x["numeric_check"]["max_abs_shock_difference"] < 1e-8 and "Gaussian" in r["assumption"] and "HYPOTHETICAL" in r["status"]
    q = post(app, "stress", {"kind": "reverse", "mode": "quadratic", "exposures": [1e6, -2e5], "vols": [0.01, 0.02], "gamma": [[-1e7, 0], [0, -1e7]], "loss": 4e4})
    assert q["result"]["agreement"] < 1e-6 and q["result"]["secular"]["n_stationary_points"] >= 1
    b = post(app, "stress", {"kind": "reverse", "exposures": [1e6, 1e6], "vols": [0.01, 0.01], "correlation": 0.0, "loss": 3e4, "bounds": [0.01, 1.0]})
    assert b["result"]["numeric"]["bounds_active"]
    refused(app, "stress", {"kind": "reverse", "exposures": [0, 0], "vols": [0.1, 0.1], "loss": 1}, "no variance")
    refused(app, "stress", {"kind": "reverse", "exposures": [1, 1], "vols": [0.1, 0.1], "loss": 0})
    refused(app, "stress", {"kind": "reverse", "exposures": [1, 1], "vols": [0.1, 0.1], "loss": 1, "mode": "quadratic", "gamma": [[1, 2, 3]]})


def test_correlation_copula_mixture_and_forbes_rigobon_endpoints(app):
    c = post(app, "stress", {"kind": "correlation", "n_obs": 4000, "rho": 0.6, "seed": 3})
    assert c["truth"]["conditional"] < 0.6 and c["result"]["lower_tail"] < c["result"]["unconditional"] and "CONSTANT" in c["truth"]["note"]
    k = post(app, "stress", {"kind": "copula", "rho": 0.5, "nu": 4})
    assert k["result"]["rows"][2]["ratio"] > k["result"]["rows"][0]["ratio"] > 1
    m = post(app, "stress", {"kind": "mixture", "weights": [0.8, 0.2], "regimes": [{"vols": [0.01, 0.01], "correlation": 0.2}, {"vols": [0.03, 0.03], "correlation": 0.7}]})
    assert m["result"]["mixture_corr"][0][1] > m["result"]["average_corr"][0][1]
    f = post(app, "stress", {"kind": "forbes_rigobon", "rho_conditional": 0.6, "variance_ratio": 3.0})
    assert f["result"]["adjusted"] < 0.6
    refused(app, "stress", {"kind": "mixture", "weights": [0.5, 0.6], "regimes": [{"vols": [0.01, 0.01], "correlation": 0.2}, {"vols": [0.03, 0.03], "correlation": 0.7}]})


# ------------------------------------------------------------------------------------------------------------------------------ fire sales, clearing, agents, collateral
def test_firesale_endpoints_agree_with_each_other(app):
    sysd = {"n_agents": 30, "n_assets": 3, "seed": 5, "depth_total": 30000.0}
    lin = post(app, "firesale", {"kind": "linear", "system": sysd, "shock_first": -0.04})
    eq = post(app, "firesale", {"kind": "equilibrium", "system": sysd, "shock_first": -0.04})
    assert lin["regime"] == "stable" and eq["status"] == "converged" and np.allclose(lin["total"], eq["linear_total"]) and abs(eq["returns"][0] - lin["total"][0]) < 2e-3
    assert lin["source"] == "simulated" and any("not a prediction" in w for w in lin["warnings"])
    ov = post(app, "firesale", {"kind": "overlap", "system": sysd})
    assert 0 < ov["mean_min_overlap"] <= 1 and len(ov["min_overlap"]) == 30
    typed = post(app, "firesale", {"kind": "linear", "system": {"holdings": [[10, 20], [30, 5]], "debt": [20, 25], "depth": [200, 300]}, "shock": [-0.03, 0.0]})
    assert typed["source"] == "user_file"
    unstable = post(app, "firesale", {"kind": "linear", "system": {**sysd, "depth_total": 300.0}, "shock_first": -0.02})
    assert unstable["regime"] == "unstable" and unstable["total"] == [None, None, None] and any("UNSTABLE" in w for w in unstable["warnings"])
    sp = post(app, "firesale", {"kind": "spiral", "n_agents": 10, "position": 100, "margin": 0.25, "depth": 4000, "shock": -0.05})
    assert sp["result"]["closed_form"]["price"] == pytest.approx(sp["result"]["equilibrium_price"], rel=1e-9)
    en = post(app, "firesale", {"kind": "endogenous", "B0": 0.5, "phi": 2.0, "x0": 0.07})
    assert en["result"]["closed_form"]["exists"] is False and en["result"]["iteration"]["status"] == "diverged"
    fm = post(app, "firesale", {"kind": "funding_market", "n_agents": 10, "position": 100, "margin": 0.25, "depth": 6000, "shock": -0.03, "margin_increase": 0.03, "depth_factor": 0.7})
    assert fm["result"]["interaction"] > 0
    ind = post(app, "firesale", {"kind": "induced", "B": [[0.2, 0.1], [0.1, 0.2]], "sigma0": [[1, 0], [0, 1]]})
    assert ind["result"]["corr"][0][1] > 0 and ind["result"]["corr_before"][0][1] == 0
    refused(app, "firesale", {"kind": "equilibrium", "system": {"holdings": [[10, 20]], "debt": [40], "depth": [100, 100]}}, "positive equity")


def test_clearing_endpoints_and_the_glasserman_young_example(app):
    c = post(app, "clearing", {"kind": "clearing", "network": {"n": 8, "seed": 2}, "node": 0, "shock": 5.0})
    assert c["iteration_check"]["max_abs_difference"] < 1e-9 and c["iteration_check"]["converged"] and c["source"] == "simulated" and len(c["payments"]) == 8
    u = post(app, "clearing", {"kind": "uniqueness", "liabilities": [[0, 5], [5, 0]], "external_liabilities": [0, 0], "outside_assets": [0, 0]})
    assert u["result"]["unique"] is False and u["result"]["greatest"] == [5.0, 5.0] and u["result"]["least"] == [0.0, 0.0]
    gy = post(app, "clearing", {"kind": "gy", "network": {"n": 8, "seed": 3}, "node": 1, "shock": 3.0})
    assert gy["result"]["holds"] is True and "network" not in gy["contagion_index"]
    star = [[0, 10, 10, 10, 10], [0] * 5, [0] * 5, [0] * 5, [0] * 5]
    star = star + [[0] * 5]
    star = star[:5]
    g = post(app, "clearing", {"kind": "gy", "liabilities": star, "external_liabilities": [100, 60, 60, 60, 60], "outside_assets": [150, 55, 55, 55, 55], "node": 0, "shock": 81.0})
    assert g["result"]["contagion_defaults"] == [1, 2, 3, 4] and g["result"]["holds"] and g["result"]["rhs"] == pytest.approx(2 / 7 * 71)
    f = post(app, "clearing", {"kind": "furfine", "exposures": [[0, 0, 0], [3, 0, 0], [0, 3, 0]], "capital": [2, 2, 2], "initial_failures": [0]})
    assert f["result"]["n_failed"] == 3 and f["single_failures"]["max_cascade"] == 2
    d = post(app, "clearing", {"kind": "debtrank", "exposures": [[0, 0, 0], [3, 0, 0], [0, 3, 0]], "capital": [4, 4, 4], "distress": [1, 0, 0]})
    assert d["result"]["distress"] == pytest.approx([1.0, 0.75, 0.5625])
    refused(app, "clearing", {"kind": "gy", "network": {"n": 8, "seed": 3}, "node": 99, "shock": 1.0})
    refused(app, "clearing", {"kind": "clearing", "liabilities": [[0, 1, 2], [0, 0, 1]]})


def test_agents_endpoint_conservation_and_job_for_a_large_population(app):
    r = post(app, "agents", {"n_agents": 60, "n_assets": 4, "seed": 3, "depth_total": 60000.0, "shock": -0.05})
    assert r["conservation"]["units_max_relative_error"] < 1e-12 and r["aggregate_solver"]["max_abs_difference_to_clearing_run"] < 1e-9 and r["source"] == "simulated"
    assert any("never a prediction" in w for w in r["warnings"])
    seq = post(app, "agents", {"mode": "sequential", "n_agents": 60, "n_assets": 4, "seed": 3, "depth_total": 60000.0})
    assert seq["mode"] == "sequential" and seq["rounds"] >= 1
    big = app.extra_post[P + "agents"]({"n_agents": 2000, "n_assets": 20, "rounds": 500, "depth_total": 400000.0})
    assert "job" in big                                                                                            # estimated above the synchronous limit: it runs as a job, not on the request thread
    done = wait(app, big, 120)
    assert done["status"] == "done" and done["result"]["n_agents"] == 2000 and done["result"]["conservation"]["units_max_relative_error"] < 1e-12


def test_collateral_and_cashflow_endpoints(app):
    f = post(app, "collateral", {"kind": "forced", "value": 100, "debt": 90, "haircut": 0.2, "penalty": 0.05})
    assert f["result"]["sale"] == pytest.approx(10 / 0.15) and f["source"] == "user_file"
    spiral = post(app, "collateral", {"kind": "forced", "value": 100, "debt": 96, "haircut": 0.05, "penalty": 0.10})
    assert spiral["result"]["feasible"] is False and spiral["result"]["sale"] is None
    mc = post(app, "collateral", {"kind": "margin_call", "units": 10, "debt": 500, "haircut": 0.25})
    assert mc["result"]["call_price"] == pytest.approx(500 / 7.5)
    st = post(app, "collateral", {"kind": "state", "values": [100, 50], "haircuts": [0.2, 0.3], "debt": 90})
    assert st["result"]["excess"] == pytest.approx(25.0)
    cf = post(app, "collateral", {"kind": "cashflow", "values": [1e6], "adv": [1e6], "sigma": [0.0], "demands": [150000, 150000], "cash": 100000, "spread": 0.0})
    assert cf["result"]["survived"] is False and any("CANNOT" in w for w in cf["warnings"]) and cf["result"]["identities"]["cash_balance"] < 1e-6
    rd = post(app, "collateral", {"kind": "redemption", "weights": [0.5, 0.5], "aum": 1e7, "redemption": 0.1, "adv": [1e6, 5e6], "sigma": [0.01, 0.02]})
    assert rd["result"]["raised"] == pytest.approx(1e6)
    refused(app, "collateral", {"kind": "cashflow", "values": [1e6], "adv": [1e6], "sigma": [0.0], "demands": [1e5] * 501})


# ------------------------------------------------------------------------------------------------------------------------------ the integration scenario
def test_scenario_endpoint_labels_parameters_and_refuses_the_forecast_reading(app):
    r = post(app, "scenario", {})
    assert r["presentation"]["claim_level"] == "hypothetical" and r["presentation"]["may_be_presented_as_forecast"] is False and r["source"] == "simulated"
    assert any("cannot be presented as a forecast" in w for w in r["warnings"]) and r["engine_crosscheck"]["abs_difference"] < 1e-9
    c = post(app, "scenario", {"calibrate_from_platform": True, "tickers": ["A00", "A01", "A02"], "rows": 300})
    rows = {p["name"]: p for p in c["parameters"]}
    assert rows["vol_daily"]["status"] == "calibrated" and rows["correlation"]["status"] == "calibrated" and "300 daily returns" in rows["vol_daily"]["evidence"]["data_window"]
    assert rows["depth_total"]["status"] == "hypothetical" and c["presentation"]["claim_level"] == "hypothetical" and "vol_daily" in c["presentation"]["calibrated_parameters"]
    ev = {"source": "own study", "data_window": "2019-2023", "method": "regression", "error": "se 5%"}
    own = post(app, "scenario", {"values": {"depth_total": 25000.0}, "evidence": {"depth_total": ev}, "include_engine": False})
    assert {p["name"]: p["status"] for p in own["parameters"]}["depth_total"] == "calibrated" and "engine_crosscheck" not in own
    broken = post(app, "scenario", {"evidence": {"haircut": {"source": "x", "data_window": "", "method": "y", "error": "z"}}, "include_engine": False})
    assert {p["name"]: p["status"] for p in broken["parameters"]}["haircut"] == "hypothetical" and any("DOWNGRADED" in p["note"] for p in broken["parameters"] if p["name"] == "haircut")
    refused(app, "scenario", {"values": {"depth_total": "x"}})
    refused(app, "scenario", {"values": {"nope": 1}})
    refused(app, "scenario", {"evidence": {"haircut": {"source": "x", "bogus": 1}}})
    refused(app, "scenario", {"calibrate_from_platform": True, "tickers": ["A00", "ZZZ"]})


# ------------------------------------------------------------------------------------------------------------------------------ strictness, garbage and caps
@pytest.mark.parametrize("name,body", [
    ("measure", {"kind": "covar", "q": True}), ("measure", {"kind": "covar", "q": "0.05"}), ("measure", {"kind": "covar", "q": None}), ("measure", {"kind": "covar", "n_obs": 1500.5}), ("measure", {"kind": "covar", "n_obs": 10 ** 6}),
    ("measure", {"kind": "covar", "n_boot": 5000}), ("measure", {"kind": "covar", "rho": 1.0}), ("measure", {"kind": "covar", "bogus": 1}), ("measure", {"kind": "nope"}), ("measure", {"kind": "covar", "seed": -1}),
    ("measure", {"kind": "covar", "source": "user", "x": [1, 2, 3], "y": [1, 2, 3]}), ("measure", {"kind": "covar", "source": "user", "x": [True] * 60, "y": [1.0] * 60}), ("measure", {"kind": "covar", "source": "user", "x": ["a"] * 60, "y": [1.0] * 60}),
    ("measure", {"kind": "lrmes", "h": 100000}), ("measure", {"kind": "lrmes", "h": 5, "decline": 0.4, "n_sim": 5000}), ("measure", {"kind": "lrmes", "n_sim": 10 ** 9}),
    ("liquidity", {"kind": "lvar", "values": []}), ("liquidity", {"kind": "lvar", "values": [1e6], "vols": [0.01], "alpha": 1.5}), ("liquidity", {"kind": "lvar", "values": [True], "vols": [0.01]}),
    ("liquidity", {"kind": "horizon", "values": [1e6], "adv": [1e6], "participation": 5}), ("liquidity", {"kind": "horizon", "values": [1e6] * 61, "adv": [1e6] * 61}),
    ("stress", {"kind": "reverse", "exposures": [1] * 31, "vols": [0.1] * 31, "loss": 1}), ("stress", {"kind": "copula", "rho": 1.0}), ("stress", {"kind": "copula", "nu": 1.0}), ("stress", {"kind": "correlation", "q": 0.5}),
    ("firesale", {"kind": "linear", "system": {"n_agents": 5000}}), ("firesale", {"kind": "linear", "system": {"n_agents": 3.5}}), ("firesale", {"kind": "linear", "system": {"holdings": [[1, "a"]], "debt": [0], "depth": [1, 1]}}),
    ("firesale", {"kind": "spiral", "margin": 1.5}), ("firesale", {"kind": "spiral", "shock": 0.1}), ("firesale", {"kind": "linear", "shock": [-1.5, 0, 0, 0]}), ("firesale", {"kind": "endogenous", "B0": 1.2}),
    ("clearing", {"kind": "clearing", "network": {"n": 10000}}), ("clearing", {"kind": "clearing", "network": {"n": 8}, "alpha": 2}), ("clearing", {"kind": "furfine", "exposures": [[0, 1], [1, 0]], "capital": [1, 1], "initial_failures": [5]}),
    ("agents", {"n_agents": 1}), ("agents", {"shock": 0.05}), ("agents", {"rounds": 100000}), ("agents", {"mode": True}), ("agents", {"depth_total": float("inf")}),
    ("collateral", {"kind": "forced", "value": 100, "debt": 90, "haircut": 1.5}), ("collateral", {"kind": "nope"}), ("collateral", {"kind": "cashflow", "values": [1e6], "adv": [1e6], "sigma": [0.01], "demands": [1e5], "participation": 0}),
    ("scenario", {"values": {"depth_total": None}}), ("scenario", {"values": {"n_agents": 100000}}), ("scenario", {"include_engine": "yes"}), ("scenario", {"values": []}),
])
def test_garbage_is_refused_with_a_message_never_an_internal_error(app, name, body):
    refused(app, name, body)


@pytest.mark.parametrize("name", ["measure", "liquidity", "stress", "firesale", "clearing", "agents", "collateral", "scenario"])
@pytest.mark.parametrize("body", [[], "x", 5, None])
def test_a_non_object_body_is_refused(app, name, body):
    refused(app, name, body, "JSON object")


def test_random_fuzz_of_every_route_never_raises_anything_but_apierror(app):
    rng = np.random.default_rng(0)
    junk = [None, True, False, "", "x", -1, 0, 1, 2.5, 1e300, float("nan"), [], [1, 2], {}, {"a": 1}, [[1, 2], [3]], "kind", [None]]
    keys = ["kind", "q", "source", "values", "vols", "adv", "loss", "exposures", "shock", "system", "network", "liabilities", "exposures", "capital", "firms", "x", "y", "n_obs", "n_agents", "rounds", "mode", "depth", "margin"]
    for name in ("measure", "liquidity", "stress", "firesale", "clearing", "agents", "collateral", "scenario"):
        for _ in range(120):
            body = {keys[int(rng.integers(len(keys)))]: junk[int(rng.integers(len(junk)))] for _ in range(int(rng.integers(0, 4)))}
            try:
                res = app.extra_post[P + name](body)
                if "job" not in res:
                    json.dumps(res, allow_nan=False)
            except ApiError:
                pass


def test_over_cap_requests_are_refused_before_any_work_is_done(app):
    t = time.time()
    refused(app, "agents", {"n_agents": 100000, "n_assets": 20})
    refused(app, "measure", {"kind": "covar", "n_obs": 5000, "n_boot": 100000})
    refused(app, "firesale", {"kind": "linear", "system": {"n_agents": 2000, "n_assets": 400}})
    refused(app, "stress", {"kind": "reverse", "mode": "quadratic", "exposures": [1.0] * 31, "vols": [0.01] * 31, "gamma": [[0.0] * 31] * 31, "loss": 1.0})
    assert time.time() - t < 2.0


def test_every_response_is_strict_json_with_a_source_label(app):
    bodies = [("measure", {"kind": "covar", "n_obs": 400}), ("measure", {"kind": "lrmes", "n_sim": 300000}), ("liquidity", {"kind": "horizon", "values": [1e6, 2e6], "adv": [1e6, 0.0]}),
              ("firesale", {"kind": "linear", "system": {"n_agents": 20, "n_assets": 3, "depth_total": 100.0}}), ("clearing", {"kind": "clearing", "network": {"n": 6}}), ("agents", {"n_agents": 20}), ("scenario", {"include_engine": False})]
    for name, body in bodies:
        r = post(app, name, body)
        assert r["source"] in ("simulated", "platform", "user_file", "mixed") and isinstance(r["warnings"], list) and isinstance(r["notes"], list)


# ------------------------------------------------------------------------------------------------------------------------------ the documented numbers are reproducible
def test_documented_numbers_equal_the_committed_script_output():
    import importlib.util
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_systemic_studies", root / "scripts" / "run_systemic_studies.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    block = mod.markdown(mod.studies())
    doc = (root / "docs" / "systemic_risk.md").read_text()
    m = re.search(r"<!-- numbers:begin -->\n(.*?)\n<!-- numbers:end -->", doc, re.S)
    assert m and m.group(1).strip() == block.strip()
