"""The Bayesian regimes endpoints: validated requests, results that come from the computation, probability kinds stated, protected segments refused, sizes capped, every reply JSON-safe."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from src.models import regime_hmm as rh
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_ml_portfolio_allocation_api import BASE
from tests.test_webapp_assets_ml import _app, _safe, finished

warnings.filterwarnings("ignore")
P = "/api/regimes/bayes/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("regimes_api")
    bundle = make_bundle(n_assets=3, n=1500, seed=7, alpha=1.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


@pytest.fixture(scope="module")
def exp_id(app):
    return finished(app, app.extra_post["/api/ml/train"]({**BASE, "name": "base", "mode": "development"}))["id"]


def post(app, name, body):
    return _safe(app.extra_post[P + name](body))


@pytest.fixture(scope="module")
def series():
    s, y = rh.simulate_hmm(600, [0.5, 0.5], [[0.97, 0.03], [0.05, 0.95]], [0, 0], [1, 3], seed=1)
    return y.tolist()


def test_the_catalogue_states_the_assumptions_limits_and_kinds(app):
    cat = _safe(app.extra_get[P + "catalog"]({}))
    assert {"bocpd", "hmm", "hsmm", "tvtp", "hierarchical", "switching", "smc", "breaks"} <= set(cat["methods"])
    assert all(m["assumptions"] and m["reference"] and m["kind"] for m in cat["methods"].values())
    assert cat["segments"] == ["train", "validation"] and "SPY" in cat["tickers"] and cat["limits"]["bocpd"] > 0
    with pytest.raises(ApiError):
        app.extra_get[P + "catalog"]({"x": 1})


def test_bocpd_is_filtered_and_shows_the_hazard_effect(app):
    x = np.concatenate([np.random.default_rng(0).normal(0, 1, 200), np.random.default_rng(1).normal(4, 1, 100)]).tolist()
    out = post(app, "bocpd", {"values": x, "mean_run": 100, "short_run": 5})
    assert out["probability_kind"] == "filtered" and out["source"] == "user_file"
    assert np.allclose(out["change_probability"], 0.01) and out["informative_change_probability"] is False
    assert any(200 <= a["index"] <= 215 for a in out["alarms"])
    assert max(out["short_run_mass"][10:150]) < 0.5 and len(out["heatmap"]["rows"]) == len(out["short_run_mass"])
    assert np.allclose(np.sum(out["heatmap"]["rows"], axis=1), 1.0, atol=1e-6)
    w = post(app, "bocpd", {"values": x, "hazard": "weibull", "shape": 2.0, "scale": 80})
    assert w["informative_change_probability"] is True and np.ptp(w["change_probability"]) > 1e-3
    for model in ("gaussian", "student_t"):
        assert post(app, "bocpd", {"values": x, "model": model})["model"]["model"] == model
    assert out["retrain_recommendation"]["kind"] == "recommendation"


def test_learned_hazard_reports_its_grid_and_marks_hindsight(app):
    x = np.concatenate([np.random.default_rng(2).normal(m, 1, 60) for m in (0, 3, -2, 1, 4, 0)]).tolist()
    out = post(app, "bocpd", {"values": x, "hazard": "learned_constant", "lambdas": [10, 40, 160]})
    L = out["hazard_learning"]
    assert len(L["log_marginal"]) == 3 and abs(sum(L["weights_final"]) - 1) < 1e-9 and "hindsight" in L["note"]
    assert out["probability_kind"] == "filtered"


def test_multivariate_bocpd_on_a_matrix_and_on_offline_tickers(app):
    rng = np.random.default_rng(3)
    M = np.vstack([rng.normal(0, 1, (150, 2)), rng.normal(3, 1, (100, 2))]).tolist()
    out = post(app, "bocpd", {"model": "multivariate", "matrix": M})
    assert any(150 <= a["index"] <= 165 for a in out["alarms"])
    t = post(app, "bocpd", {"model": "multivariate", "tickers": ["SPY", "TLT"], "start": "2018-01-01", "end": "2020-12-31"})
    assert t["source"] == "platform" and t["dates"][0] >= "2018-01-01"
    with pytest.raises(ApiError, match="tickers"):
        app.extra_post[P + "bocpd"]({"model": "multivariate", "tickers": ["SPY"]})


def test_an_offline_ticker_is_the_platform_source_and_unknown_tickers_are_refused(app):
    out = post(app, "bocpd", {"ticker": "SPY", "start": "2019-01-01", "end": "2020-12-31"})
    assert out["source"] == "platform" and out["units"] == "percent" and out["dates"][0] >= "2019-01-01"
    with pytest.raises(ApiError, match="offline price store"):
        app.extra_post[P + "bocpd"]({"ticker": "NOPE"})


def test_a_saved_experiment_offers_only_train_and_validation(app, exp_id):
    out = post(app, "hmm", {"experiment": exp_id, "segment": "validation", "model": "hmm"})
    assert out["source"] == "platform" and "validation segment" in out["source_description"]
    for seg in ("test", "forward"):
        with pytest.raises(ApiError, match="protected"):
            app.extra_post[P + "hmm"]({"experiment": exp_id, "segment": seg})
    with pytest.raises(ApiError):
        app.extra_post[P + "hmm"]({"experiment": "nope", "segment": "validation"})


@pytest.mark.parametrize("model", ["hmm", "sticky", "tvtp", "hsmm"])
def test_every_hmm_variant_returns_filtered_and_smoothed_probabilities_labelled(app, series, model):
    out = post(app, "hmm", {"values": series[:400], "model": model, "kappa": 30, "max_duration": 25, "fit_fraction": 0.6})
    f, s = out["filtered"], out["smoothed"]
    assert f["probability_kind"] == "filtered" and s["probability_kind"] == "smoothed" and s["realtime"] is False
    assert f["parameters"] == "estimated_before" and out["fit_window"]["out_of_sample_from"] == 240
    n = len(out["series"])
    assert len(f["probabilities"]) == n and np.allclose(np.sum(f["probabilities"], axis=1), 1.0, atol=1e-6) and np.allclose(np.sum(s["probabilities"], axis=1), 1.0, atol=1e-6)
    assert out["durations"]["filtered_labels"]["states"] and 0.0 <= out["agreement_filtered_smoothed"] <= 1.0


def test_fitting_on_the_whole_series_is_marked_as_parameter_lookahead(app, series):
    out = post(app, "hmm", {"values": series[:300], "model": "hmm"})
    assert out["filtered"]["parameters"] == "estimated_full_sample" and out["filtered"]["realtime"] is False and "parameter look-ahead" in out["filtered"]["note"]


def test_the_filtered_output_does_not_change_when_the_future_changes_but_the_smoothed_one_does(app, series):
    a = series[:300]
    b = series[:250] + [float(v) * 6 for v in series[250:300]]
    ra = post(app, "hmm", {"values": a, "model": "hmm", "fit_fraction": 0.5})
    rb_ = post(app, "hmm", {"values": b, "model": "hmm", "fit_fraction": 0.5})
    # same fit window (first 150 rows) -> same parameters; filtered rows before 250 are identical, smoothed rows before 250 are not
    pa, pb = np.array(ra["filtered"]["probabilities"]), np.array(rb_["filtered"]["probabilities"])
    sa, sb = np.array(ra["smoothed"]["probabilities"]), np.array(rb_["smoothed"]["probabilities"])
    assert np.array_equal(pa[:250], pb[:250]) and np.abs(sa[200:250] - sb[200:250]).max() > 1e-6


def test_hierarchical_gibbs_is_smoothed_and_capped(app, series):
    out = post(app, "hierarchical", {"values": series[:200], "L": 3, "n_iter": 80, "burn": 30})
    assert out["probability_kind"] == "smoothed" and abs(sum(out["n_active_states"].values()) - 1) < 1e-9 and len(out["probability_by_variance_rank"]) == 200
    with pytest.raises(ApiError):
        app.extra_post[P + "hierarchical"]({"values": series[:200], "n_iter": 50, "burn": 60})
    with pytest.raises(ApiError, match="between"):
        app.extra_post[P + "hierarchical"]({"values": series * 2})


def test_switching_filters_compare_the_three_approximations(app, series):
    out = post(app, "switching", {"values": series[:300], "method": "imm"})
    assert out["probability_kind"] == "filtered" and set(out["loglik_by_method"]) == {"gpb1", "gpb2", "imm"} and "mixed" in out["approximation"]
    assert len(out["high_state_probability"]) == 300 and all(0 <= p <= 1 for p in out["high_state_probability"])


def test_smc_filters_stochastic_volatility_with_and_without_regimes(app, series):
    sv = post(app, "smc", {"values": series[:300], "n_particles": 300, "repeats": 2, "method": "auxiliary"})
    assert sv["probability_kind"] == "filtered" and len(sv["volatility"]) == 300 and sv["loglik_mc_se"] is not None and sv["regime_probabilities"] is None
    rg = post(app, "smc", {"values": series[:300], "model": "regime_sv", "n_particles": 300})
    assert len(rg["regime_probabilities"]) == 300 and all(0 <= p <= 1 for p in rg["regime_probabilities"])
    with pytest.raises(ApiError, match="6 million"):
        app.extra_post[P + "smc"]({"values": series[:500], "n_particles": 5000, "repeats": 5})


def test_structural_break_tests_find_a_shift_and_say_which_are_retrospective(app):
    x = np.concatenate([np.random.default_rng(4).normal(0, 1, 200), np.random.default_rng(5).normal(1.5, 1, 150)]).tolist()
    out = post(app, "breaks", {"values": x, "tests": ["chow", "supf", "cusum", "page", "bai_perron"], "reps": 300, "h": 8.0, "ref_n": 100})
    r = out["results"]
    assert r["supf"]["reject_5pct"] is True and abs(r["supf"]["break_index"] - 200) < 15 and r["supf"]["kind"] == "retrospective"
    assert r["cusum"]["p_value"] < 0.01 and r["page"]["kind"] == "online" and 200 <= r["page"]["alarm_index"] < 230
    assert r["bai_perron"]["selected"]["bic"] == 1 and abs(r["bai_perron"]["breaks_by_number"]["1"][0] - 200) < 15
    assert r["chow"]["p_value"] < 1e-6 and out["probability_kind"] == "none"
    with pytest.raises(ApiError, match="tests"):
        app.extra_post[P + "breaks"]({"values": x, "tests": ["magic"]})


def test_policy_returns_recommendations_with_bounds_and_makes_no_profit_claim(app):
    s, y = rh.simulate_hmm(600, [0.5, 0.5], [[0.97, 0.03], [0.05, 0.95]], [0, 0], [1, 3], seed=9)
    out = post(app, "policy", {"values": y.tolist(), "budgets": [1.0, 0.4], "lo": 0.3, "hi": 1.2})
    assert out["probability_kind"] == "filtered" and 0.3 <= out["risk_scale"]["scale"] <= 1.2 and out["retrain"]["action"] in ("none", "watch", "propose")
    assert 0.5 <= out["execution_urgency"]["multiplier"] <= 2.0 and abs(sum(out["regime_probabilities_now"].values()) - 1) < 1e-9
    assert "No improvement in profit" in out["claim"] and out["volatility_target"]["bounds"] == [0.25, 1.5]
    with pytest.raises(ApiError, match="two risk multipliers"):
        app.extra_post[P + "policy"]({"values": y.tolist(), "budgets": [1.0]})


def test_the_simulation_study_endpoint_is_synthetic_and_capped(app):
    out = post(app, "simulate", {"study": "smoothing_bias", "n_sims": 12, "T": 300})
    assert out["source"] == "simulated" and out["study"] == "smoothing_bias" and out["smoothed_minus_filtered"]["mean"] is not None
    det = post(app, "simulate", {"study": "detection", "n_sims": 4, "T": 300})
    assert det["source"] == "simulated" and "false_alarms_per_1000_null" in det
    with pytest.raises(ApiError, match="between"):
        app.extra_post[P + "simulate"]({"study": "calibration", "n_sims": 500})
    with pytest.raises(ApiError, match="study"):
        app.extra_post[P + "simulate"]({"study": "alpha"})


def test_the_historical_illustration_is_unscored(app):
    out = post(app, "illustration", {"ticker": "SPY", "start": "2014-01-01", "end": "2018-12-31"})
    assert out["source"] == "platform" and "nothing is scored" in " ".join(out["notes"]) and out["bocpd"]["probability_kind"] == "filtered"
    assert out["hmm"]["smoothed_high_vol"]["probability_kind"] == "smoothed"
    json.dumps(out)


def test_invalid_requests_are_refused_with_the_reason(app):
    for name, body, text in (("bocpd", {"values": [1.0, 2.0]}, "between"), ("bocpd", {"values": [1.0] * 100, "mystery": 1}, "no setting 'mystery'"), ("bocpd", {"values": [1.0] * 100, "hazard": "x"}, "hazard"),
                             ("bocpd", {"values": ["a"] * 100}, "only numbers"), ("bocpd", {}, "values"), ("hmm", {"values": [0.1] * 200, "model": "lstm"}, "model"), ("hmm", {"values": [0.1] * 200, "n_states": 9}, "n_states"),
                             ("smc", {"values": [0.1] * 100, "n_particles": 5}, "n_particles"), ("breaks", {"values": [float("nan")] * 100}, "missing")):
        with pytest.raises(ApiError, match=text):
            app.extra_post[P + name](body)


def test_a_series_longer_than_the_cap_is_refused_not_silently_truncated(app):
    with pytest.raises(ApiError, match="between"):
        app.extra_post[P + "bocpd"]({"values": [0.1] * 5001})
