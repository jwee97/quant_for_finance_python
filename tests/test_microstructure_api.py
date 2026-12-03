"""The microstructure endpoints: validated requests, results that come from the actual computation, every payload labelled simulated or user_file, no NaN in JSON, and the capped sizes."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from src.microstructure import hawkes_sim as hs
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

warnings.filterwarnings("ignore")
P = "/api/microstructure/"
HAWKES = {"model": "hawkes", "D": 2, "mu": [0.5, 0.4], "alpha": [[0.4, 0.15], [0.05, 0.3]], "beta": 6.0, "T": 250.0, "seed": 3}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("micro_api")
    bundle = make_bundle(n_assets=3, n=300, seed=7, alpha=1.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def post(app, name, body):
    return _safe(app.extra_post[P + name](body))


def job(app, name, body):
    r = app.extra_post[P + name](body)
    j = wait(app, r)
    assert j["status"] == "done", j["error"]
    return _safe(j["result"])


def test_the_catalogue_states_assumptions_references_caps_and_the_event_data_a_calibration_needs(app):
    cat = _safe(app.extra_get[P + "catalog"]({}))
    assert {"hawkes_exp", "hawkes_power", "marked", "state_dependent", "factor_adjusted", "cox", "penalised"} <= set(cat["models"])
    assert all(m["assumptions"] and m["formula"] for m in cat["models"].values())
    assert cat["event_data_available"] is False and "OHLCV" in cat["event_data"]["not_sufficient"] and len(cat["event_data"]["needed"]) >= 4
    assert any("Jung and Lee" in r for r in cat["references"])


def test_simulate_returns_events_theory_and_an_intensity_path_labelled_simulated(app):
    out = post(app, "simulate", {"scenario": HAWKES})
    assert out["source"] == "simulated" and out["event_source"] == "simulated" and out["n_events"] > 100
    assert out["info"]["branching_ratio"] == pytest.approx(max(abs(np.linalg.eigvals([[0.4, 0.15], [0.05, 0.3]]))))
    assert len(out["intensity"]["t"]) == len(out["intensity"]["true"][0]) == 300
    cox = post(app, "simulate", {"scenario": {"model": "cox_loggaussian", "D": 2, "T": 100.0, "seed": 1}})
    assert "factor" in cox and cox["info"]["model"] == "cox_loggaussian"
    book = post(app, "simulate", {"scenario": {"model": "book", "T": 30.0}})
    assert book["names"] == hs.BOOK_TYPES


def test_fit_recovers_the_simulated_model_and_reports_the_network_stability_and_kernels(app):
    out = post(app, "fit", {"scenario": HAWKES, "tie": "pair"})
    assert out["converged"] and abs(out["stability"]["branching_ratio"] - out["truth"]["branching_ratio"]) < 0.12
    assert out["stability"]["stable"] and len(out["intensity"]["fitted"]) == 2 and out["kernels"] and out["network"]["edges"]
    assert out["standard_errors"]["available"] and out["network"]["edge_recovery"]["recall"] >= 0.5
    pen = post(app, "fit", {"scenario": HAWKES, "l1": 0.05, "std_errors": False})
    assert pen["penalty"]["l1"] == 0.05 and pen["params"]["alpha"][0][0][1] <= out["params"]["alpha"][0][0][1] + 0.2
    pw = post(app, "fit", {"scenario": {**HAWKES, "D": 1, "mu": [0.4], "alpha": [[0.4]], "kernel": "power", "eta": 2.6, "c": 0.5, "T": 150.0}, "kernel": "power", "std_errors": False, "n_starts": 1})
    assert pw["params"]["eta"] is not None and pw["options"]["kernel"] == "power"


def test_user_supplied_events_are_labelled_user_file_and_are_fitted_exactly_as_given(app):
    ev = hs.simulate_cluster(hs.HawkesParams.simple([0.5], [[0.4]], 5.0), 200.0, seed=2)
    body = {"source": "user_file", "events": {"times": ev.times[0].tolist(), "types": [0] * len(ev.times[0]), "T": 200.0}}
    out = post(app, "fit", body)
    assert out["event_source"] == "user_file" and out["source"] == "user_file" and out["n_events"] == ev.n
    assert 0.1 < out["stability"]["branching_ratio"] < 0.7


def test_diagnostics_report_time_rescaling_for_every_component(app):
    out = post(app, "diagnostics", {"scenario": HAWKES})
    tr = out["time_rescaling"]
    assert len(tr["components"]) == 2 and all(len(c["qq"]["empirical"]) == 200 for c in tr["components"]) and not tr["reject_ks"]


def test_forecast_scores_out_of_sample_and_compares_with_poisson(app):
    out = post(app, "forecast", {"scenario": {**HAWKES, "T": 300.0}, "split": 0.7, "horizon": 2.0, "n_sims": 30, "max_origins": 8})
    assert {"poisson", "hawkes"} <= set(out["predictive_scores"]["models"]) and out["predictive_scores"]["models"]["hawkes"]["gain_per_event"] > 0
    assert len(out["forecast"]["mean_intensity"]) == 60 and out["liquidity_shock"]["n_origins"] == 8


def test_invalid_requests_are_refused_with_a_reason(app):
    for name, body in [("fit", {"scenario": {**HAWKES, "alpha": [[0.9, 0.5], [0.5, 0.9]]}}), ("fit", {"scenario": {**HAWKES, "T": 5000.0, "mu": [3.0, 3.0]}}), ("fit", {"scenario": HAWKES, "kernel": "gauss"}),
                       ("fit", {"scenario": HAWKES, "marked": True}), ("fit", {"scenario": HAWKES, "use_factor": True}), ("fit", {"source": "user_file"}), ("fit", {"source": "user_file", "events": {"times": [1.0] * 3, "types": [0] * 3}}),
                       ("fit", {"scenario": HAWKES, "bogus": 1}), ("simulate", {"source": "user_file"}), ("fit", {"scenario": {**HAWKES, "mu": [-1, 1]}}), ("fit", {"source": "user_file", "events": {"times": [-1.0] + [5.0] * 11, "types": [0] * 12}}),
                       ("spurious", {"D": 7}), ("recovery", {"horizons": [5]}), ("network", {"kind": "x"})]:
        with pytest.raises(ApiError):
            app.extra_post[P + name](body)


def test_the_spurious_study_job_shows_the_plain_fit_attributing_a_common_factor_to_cross_excitation(app):
    r = job(app, "spurious", {"D": 2, "T": 400.0, "n_rep": 2, "seed": 4})
    s = r["specifications"]
    assert r["event_source"] == "simulated" and s["plain"]["mean_offdiag_branching"]["mean"] > 2 * s["adjusted_oracle"]["mean_offdiag_branching"]["mean"]
    json.dumps(r, allow_nan=False)


def test_recovery_cancellation_network_and_strategy_jobs_return_labelled_results(app):
    rec = job(app, "recovery", {"horizons": [100, 300], "n_rep": 3, "seed": 1})
    assert len(rec["rows"]) == 2 and rec["label"] == "simulated"
    net = job(app, "network", {"kind": "cross_asset", "n_assets": 3, "T": 200.0, "seed": 2})
    assert "plain" in net["specifications"] and "factor_adjusted" in net["specifications"]
    mm = job(app, "market_making", {"n_paths": 20, "T": 15.0, "seed": 1})
    assert set(mm["policies"]) == {"as_naive", "as_unconditional", "as_intensity_aware"} and "wealth_samples" not in mm
    ex = job(app, "execution", {"n_paths": 50, "seed": 1})
    assert set(ex["scenarios"]) == {"placebo", "depletion_only", "information_only", "both"}


def test_studies_endpoint_reports_whether_the_precomputed_report_exists(app):
    out = _safe(app.extra_get[P + "studies"]({}))
    assert "available" in out


def test_the_stored_studies_are_served_and_labelled_when_the_report_exists(app):
    from pathlib import Path

    out = _safe(app.extra_get[P + "studies"]({}))
    if (Path(__file__).resolve().parents[1] / "reports" / "microstructure_hawkes_studies.json").exists():
        assert out["available"] and out["label"] == "simulated, precomputed" and {"spurious_no_excitation", "parameter_recovery", "market_making", "execution_timing"} <= set(out["studies"])
