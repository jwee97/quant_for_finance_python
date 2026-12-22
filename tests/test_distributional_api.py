"""The distributional endpoints: every route answers with labelled provenance and JSON without NaN, requests are strictly typed (no booleans, strings, nulls or fractions as numbers), garbage is a 400 and never
a 500, sizes are capped BEFORE anything is computed, long requests become jobs, synchronous ones answer within seconds, and the point-in-time audit runs through the API."""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pytest

from src.webapp.api import ApiError
from src.webapp.distributional_api import ALLOWED
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

warnings.filterwarnings("ignore")
P = "/api/distribution/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dist_api")
    bundle = make_bundle(n_assets=6, n=1800, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def post(app, name, body):
    t0 = time.time()
    out = _safe(app.extra_post[P + name](body))
    out["_seconds"] = time.time() - t0
    return out


def result(app, name, body):
    r = post(app, name, body)
    if "job" in r:
        job = wait(app, r)
        assert job["status"] == "done", job
        return _safe(job["result"])
    return r


def test_catalog_lists_models_worlds_limits_and_references(app):
    c = _safe(app.extra_get[P + "catalog"]({}))
    assert {"linear_qr", "quantile_gbm", "dboost_normal", "mdn", "pnn_t", "bayes_linear", "cde_kde"} <= {m["id"] for m in c["models"]}
    assert {w["id"] for w in c["worlds"]} == {"hetero", "student", "bimodal", "regime", "noise"}
    assert c["limits"]["rows"] == 8000 and "NGBoost not installed" in " ".join(m["label"] for m in c["models"]) and any("SYNTHETIC" in n for n in c["notes"])


def test_score_simulated_oracle_is_calibrated_and_a_narrow_forecast_is_caught(app):
    ok = post(app, "score", {"world": "hetero", "n": 1500, "forecast": "oracle", "stride": 1})
    assert ok["source"] == "simulated" and ok["data_kind"] == "synthetic" and ok["truth_known"] is True and "SIMULATED" in ok["source_description"]
    assert abs(ok["scoreboard"]["coverage"]["0.9"]["coverage"] - 0.9) < 0.03 and "per_forecast" not in ok["scoreboard"] and len(ok["pit_values"]) <= 2000
    bad = post(app, "score", {"world": "hetero", "n": 1500, "forecast": "too_narrow"})
    assert bad["scoreboard"]["pit"]["ks"]["p_value"] < 1e-6 and "narrow" in " ".join(bad["reading"]) and bad["scoreboard"]["crps"] > ok["scoreboard"]["crps"]
    uncond = post(app, "score", {"world": "bimodal", "n": 1200, "forecast": "unconditional_normal"})
    assert uncond["scoreboard"]["log_score"] > uncond["oracle"]["log_score"]


def test_score_user_data_is_labelled_user_and_validated(app):
    rng = np.random.default_rng(0)
    y = rng.standard_normal(200)
    r = post(app, "score", {"source": "user", "y": y.tolist(), "mu": [0.0] * 200, "sigma": [1.0] * 200})
    assert r["source"] == "user_file" and r["data_kind"] == "user-supplied" and r["truth_known"] is False
    t = post(app, "score", {"source": "user", "y": y.tolist(), "mu": [0.0] * 200, "sigma": [1.0] * 200, "family": "student_t", "nu": 5})
    assert t["scoreboard"]["family"] == "student_t"
    for bad in ({"sigma": [0.0] * 200}, {"sigma": [1.0] * 199}, {"mu": [0.0] * 199 + [None]}, {"mu": [True] * 200}, {"mu": ["0"] * 200}, {"y": y.tolist()[:10]}):
        with pytest.raises(ApiError):
            post(app, "score", {"source": "user", "y": y.tolist(), "mu": [0.0] * 200, "sigma": [1.0] * 200, **bad})


def test_propriety_route_shows_the_proper_rules_minimised_at_one_and_the_improper_one_not(app):
    for s in ("crps", "log", "pinball05", "interval90"):
        r = post(app, "propriety", {"score": s, "n": 40000})
        assert r["proper"] and abs(r["argmin"] - 1.0) <= 0.1 and r["source"] == "simulated"
    bad = post(app, "propriety", {"score": "squared_error_of_sigma", "n": 40000})
    assert not bad["proper"] and abs(bad["argmin"] - 1.0) > 0.15 and "IMPROPER" in bad["reading"]


def test_worlds_route_scores_models_against_the_oracle_and_the_null_world_is_labelled(app):
    r = post(app, "worlds", {"world": "hetero", "n_train": 1500, "n_test": 1500, "models": ["constant_normal", "linear_qr", "dboost_normal", "bayes_linear"]})
    m = r["models"]
    assert r["source"] == "simulated" and m["dboost_normal"]["crps"] < m["constant_normal"]["crps"] and m["dboost_normal"]["crps_excess_over_oracle"] < 0.06
    assert "oracle_same_levels_crps" in m["linear_qr"] and m["linear_qr"]["log_score"] is None and "per_forecast_crps" in m["dboost_normal"]
    null = post(app, "worlds", {"world": "noise", "n_train": 1000, "n_test": 1000, "models": ["constant_normal", "dboost_normal"]})
    assert any("NULL WORLD" in n for n in null["notes"]) and null["models"]["dboost_normal"]["crps"] >= null["models"]["constant_normal"]["crps"] * 0.99


def test_walkforward_simulated_historical_and_user_sources_with_evidence_and_labels(app):
    sim = result(app, "walkforward", {"source": "simulated", "n_obs": 1800, "horizon": 1, "models": ["constant_normal", "vol_scaled_normal", "bayes_linear"], "min_train": 600, "refit_every": 200, "stride": 3})
    assert sim["source"] == "simulated" and sim["oracle_available"] is True and "oracle" in sim["models"] and sim["models"]["oracle"]["crps"] < sim["models"]["vol_scaled_normal"]["crps"]
    ev = sim["evidence_vs_baseline"]
    assert ev["bound"] > 0 and "fixed before the first forecast" in ev["bound_rule"] and set(ev["models"]) == {"constant_normal", "bayes_linear"}
    assert ev["models"]["constant_normal"]["verdict"] in ("A better", "B better", "no decision") and ev["models"]["constant_normal"]["anytime_valid"] is True
    hist = result(app, "walkforward", {"source": "platform", "rows": 1400, "horizon": 5, "models": ["constant_normal", "vol_scaled_normal"], "min_train": 600, "refit_every": 100})
    assert hist["source"] == "platform" and hist["data_kind"] == "historical" and "HISTORICAL" in hist["source_description"] and hist["as_of"] and hist["oracle_available"] is False
    r = np.random.default_rng(1).standard_normal(1500) * 0.01
    usr = result(app, "walkforward", {"source": "user", "returns": r.tolist(), "horizon": 5, "models": ["constant_normal", "vol_scaled_normal"], "min_train": 600, "refit_every": 100, "evidence": False})
    assert usr["source"] == "user_file" and "evidence_vs_baseline" not in usr


def test_conformal_route_reports_the_aci_bound_and_the_post_shift_misses(app):
    r = post(app, "conformal", {"n_obs": 3000, "gamma": 0.005, "window": 500})
    assert r["source"] == "simulated" and r["methods"]["aci"]["aci_bound_met"] is True and "guarantee" in r["methods"]["split"]
    assert r["methods"]["split"]["miss_rate_first_50_after_shift"] > 0.4 and len(r["x"]) <= 900 and len(r["series"]["aci"]["rolling_coverage"]) == len(r["x"])
    u = post(app, "conformal", {"source": "user", "y": np.random.default_rng(2).standard_normal(300).tolist(), "mid": [0.0] * 300, "methods": ["split"]})
    assert u["source"] == "user_file" and set(u["methods"]) == {"split"}


def test_ensemble_pooling_shows_the_overdispersed_pool_and_the_uncertainty_job_runs(app):
    r = post(app, "ensemble", {"kind": "pooling", "n": 6000, "seed": 1})
    f = r["forecasters"]
    assert r["method_kind"] == "pooling" and r["source"] == "simulated" and f["linear_pool"]["pit_variance"] < f["member_1"]["pit_variance"] and f["linear_pool"]["coverage_90"] > 0.93 and f["ideal"]["crps"] < f["linear_pool"]["crps"]
    u = result(app, "ensemble", {"kind": "uncertainty", "n_train": 600, "n_members": 4, "epochs": 40, "research_mode": "exploratory"})  # a bootstrap ensemble of ProbabilisticNN on simulated data: no formal benchmark runner for this variant (policy dist.mdn_pnn), so the explicit exploratory mode
    assert u["summary"]["epistemic_outside"] > u["summary"]["epistemic_inside"] and len(u["grid"]) == 60


def test_tail_route_simulated_truth_and_returns_sources(app):
    r = post(app, "tail", {"source": "simulated", "nu": 4, "n_train": 4000, "n_test": 20000})
    q = {row["level"]: row for row in r["quantiles"]}
    assert abs(q[0.005]["evt"] / q[0.005]["truth"] - 1) < 0.15 and abs(q[0.005]["gaussian"] / q[0.005]["truth"] - 1) > 0.15
    assert r["backtest"]["gaussian"]["0.005"]["kupiec_p"] < 0.01 and r["backtest"]["evt"]["0.005"]["kupiec_p"] > 0.001
    h = post(app, "tail", {"source": "platform", "rows": 1500})
    assert h["source"] == "platform" and h["quantiles"][0]["level"] == 0.05 and "truth" not in h["quantiles"][0]


def test_joint_and_multivariate_routes(app):
    j = result(app, "joint", {"n_obs": 2000, "horizon": 10, "n_origins": 6, "n_paths": 600, "refit_every": 6, "window": 600})
    assert j["source"] == "simulated" and {"joint", "independent", "unconditional", "oracle"} <= set(j["energy_score"]) and len(j["scatter"]) == 500 and j["summary_latest"]["corr_R_logV"] < 0.2
    m = result(app, "multivariate", {"dimension": 8, "window": 100, "max_origins": 60})
    assert m["source"] == "simulated" and m["models"]["student_t_lw"]["log_score"] < m["models"]["gaussian_sample"]["log_score"] + 5 and "per_origin_log_score" not in m["models"]["gaussian_lw"]
    p = result(app, "multivariate", {"source": "platform", "tickers": ["A00", "A01", "A02", "A03"], "window": 100, "max_origins": 60})
    assert p["source"] == "platform" and p["dimension"] == 4


def test_bayes_routes(app):
    sbc = post(app, "bayes", {"kind": "sbc", "n_rep": 120, "n": 25, "p": 2})
    assert sbc["method_kind"] == "sbc" and sbc["min_p_value"] > 1e-3 and "ranks" in sbc["reading"]
    ppc = post(app, "bayes", {"kind": "ppc", "misfit": "heteroskedastic", "n": 400})
    assert ppc["statistics"]["heteroskedasticity_in_x0"]["flag"] is True
    ok = post(app, "bayes", {"kind": "ppc", "misfit": "none", "n": 400})
    assert not any(v["flag"] for v in ok["statistics"].values())
    d = post(app, "bayes", {"kind": "decompose"})
    assert d["epistemic"][2] > d["epistemic"][0] and abs(d["aleatoric"][0] - d["aleatoric"][2]) < 1e-9


def test_portfolio_routes_report_the_gaussian_null_and_the_changed_decision(app):
    g = result(app, "portfolio", {"kind": "study", "world": "gaussian", "n_train": 2000, "n_rep": 6})
    assert g["method_kind"] == "study" and g["source"] == "simulated" and abs(g["utility_minus_point_ce"]["mean"]) < 1e-4 and "cvar" not in g["books"]
    d = post(app, "portfolio", {"kind": "decision", "margins": [{"family": "normal", "mean": 0.012, "sd": 0.05}, {"family": "crash", "crash": "skew"}, {"family": "normal", "mean": 0.006, "sd": 0.03}], "n_scenarios": 6000})
    assert d["method_kind"] == "decision" and d["source"] == "user_file" and d["decision_differs_from_point_forecast"] is True and abs(sum(d["books"]["utility"]) - 1) < 1e-6
    with pytest.raises(ApiError):
        post(app, "portfolio", {"kind": "decision", "margins": [{"family": "normal"}]})
    with pytest.raises(ApiError):
        post(app, "portfolio", {"kind": "decision", "margins": [{"family": "normal", "mean": True}, {"family": "normal"}]})


def test_audit_route_passes_and_reports_the_effective_cut(app):
    a = result(app, "audit", {"n_obs": 1600, "horizon": 5, "models": ["constant_normal", "vol_scaled_normal", "bayes_linear"], "min_train": 500, "refit_every": 40})
    assert a["passed"] is True and a["origins_compared"] > 20 and a["max_abs_difference"] == 0 and a["cut_effective"] <= a["cut"]


def test_evidence_route(app):
    rng = np.random.default_rng(3)
    base = np.abs(rng.standard_normal(400)) + 1.0
    r = post(app, "evidence", {"score_a": (base - 0.2).tolist(), "score_b": base.tolist(), "bound": 1.5})
    assert r["verdict"] == "A better" and r["anytime_valid"] is True and r["source"] == "user_file"
    assert post(app, "evidence", {"score_a": (base - 0.2).tolist(), "score_b": base.tolist()})["anytime_valid"] is False


ROUTE_BODIES = {"score": {"n": 300}, "propriety": {"n": 3000}, "worlds": {"n_train": 300, "n_test": 300, "models": ["constant_normal"]}, "walkforward": {"n_obs": 900, "min_train": 400, "models": ["constant_normal"]},
                "conformal": {"n_obs": 400}, "ensemble": {"n": 1500}, "tail": {"n_train": 600, "n_test": 1000}, "joint": {"n_obs": 1400, "n_origins": 4, "n_paths": 300, "window": 500}, "multivariate": {"dimension": 3, "window": 60, "max_origins": 50},
                "bayes": {"n_rep": 50}, "portfolio": {"n_train": 400, "n_rep": 3}, "audit": {"n_obs": 900, "min_train": 400, "models": ["constant_normal"]}, "evidence": {"score_a": [1.0] * 30, "score_b": [2.0] * 30}}


@pytest.mark.parametrize("route", sorted(ROUTE_BODIES))
def test_a_valid_body_for_every_route_answers_with_json_and_provenance(app, route):
    r = result(app, route, ROUTE_BODIES[route])
    json.dumps(r, allow_nan=False)
    assert r["source"] in ("simulated", "platform", "user_file") and r["kind"].startswith("distribution_") and "provenance" in r


@pytest.mark.parametrize("route", sorted(ROUTE_BODIES))
def test_garbage_is_a_400_never_a_500(app, route):
    fn = app.extra_post[P + route]
    for body in ([], "x", 3, None, {"nonexistent_setting": 1}):
        with pytest.raises(ApiError):
            fn(body)
    keys = [k for k in {"n", "n_obs", "n_train", "n_rep", "horizon", "seed", "alpha", "window", "dimension", "min_train", "n_test"} if k in ALLOWED[route]]
    for k in keys:
        for bad in (True, "5", None, float("nan"), float("inf"), -1, 10 ** 12, 2.5 if k in ("n", "n_obs", "n_train", "horizon", "seed", "window", "dimension", "min_train", "n_test", "n_rep") else "x"):
            body = {**ROUTE_BODIES[route], k: bad}
            try:
                fn(body)
            except ApiError:
                pass


def test_a_setting_of_the_wrong_type_names_the_setting(app):
    for body, word in (({"n": True}, "n"), ({"n": "100"}, "n"), ({"n": None}, "n"), ({"n": 100.5}, "n"), ({"world": "mars"}, "world"), ({"seed": 1e12}, "seed")):
        with pytest.raises(ApiError) as e:
            post(app, "score", body)
        assert word in str(e.value)


def test_requests_over_the_caps_are_refused_before_anything_is_computed(app):
    t0 = time.time()
    with pytest.raises(ApiError) as e:
        post(app, "walkforward", {"n_obs": 8000, "horizon": 1, "stride": 1, "refit_every": 1, "min_train": 250, "models": ["mdn", "pnn_t", "pnn_normal", "quantile_gbm", "cde_kde"]})
    assert "would take" in str(e.value) and time.time() - t0 < 2.0
    for route, body in (("worlds", {"n_train": 10 ** 6}), ("walkforward", {"n_obs": 10 ** 6}), ("conformal", {"n_obs": 10 ** 7}), ("evidence", {"score_a": [1.0] * 6000, "score_b": [1.0] * 6000}), ("portfolio", {"n_rep": 500}), ("joint", {"n_origins": 1000})):
        with pytest.raises(ApiError):
            post(app, route, body)


def test_a_medium_request_becomes_a_job_and_a_small_one_answers_within_seconds(app):
    big = post(app, "walkforward", {"n_obs": 2600, "horizon": 5, "models": ["linear_qr", "dboost_normal", "bayes_linear", "quantile_gbm"], "min_train": 700, "refit_every": 20, "evidence": False})
    assert "job" in big
    job = wait(app, big, timeout=300)
    assert job["status"] == "done" and job["result"]["n_origins"] > 100
    small = post(app, "walkforward", {"n_obs": 1200, "horizon": 5, "models": ["constant_normal", "bayes_linear"], "min_train": 600, "refit_every": 100})
    assert "job" not in small and small["_seconds"] < 10


def test_unknown_ticker_and_short_series_are_400s(app):
    with pytest.raises(ApiError):
        post(app, "walkforward", {"source": "platform", "ticker": "NOPE"})
    with pytest.raises(ApiError):
        post(app, "walkforward", {"source": "user", "returns": [0.01] * 100})
    with pytest.raises(ApiError):
        post(app, "walkforward", {"source": "user", "returns": [0.01] * 700 + [float("nan")]})
    with pytest.raises(ApiError):
        post(app, "walkforward", {"source": "user", "returns": "abc"})
    with pytest.raises(ApiError):
        post(app, "multivariate", {"source": "platform", "tickers": ["A00", "A00", "A01"]})
