"""The Statistical Evidence Lab's endpoints: validated requests, results that come from the actual computation, the protected segments refused, and every reply JSON-safe."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_ml_portfolio_allocation_api import BASE
from tests.test_webapp_assets_ml import _app, _safe, finished

warnings.filterwarnings("ignore")
P = "/api/evidence/sequential/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("seq_api")
    bundle = make_bundle(n_assets=3, n=1500, seed=7, alpha=1.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


@pytest.fixture(scope="module")
def runs(app):
    parent = finished(app, app.extra_post["/api/ml/train"]({**BASE, "name": "base", "mode": "development"}))
    other = finished(app, app.extra_post["/api/ml/rebacktest"]({"id": parent["id"], "name": "inverse vol", "signal": {"method": "portfolio_allocation", "holding_period": 1, "allocation": {"allocator": "inverse_vol"}}}))
    return parent["id"], other["id"]


def post(app, name, body):
    return _safe(app.extra_post[P + name](body))


def test_the_catalogue_states_the_assumptions_of_every_method(app):
    cat = _safe(app.extra_get[P + "catalog"]({}))
    assert {"betting_e_process", "e_bh", "white_reality_check", "pbo_cscv", "var_e_process"} <= set(cat["methods"])
    assert all(m["null"] and m["dependence"] and m["bounded"] and m["moments"] for m in cat["methods"].values())
    assert cat["segments"] == ["train", "validation"]


def test_a_series_returns_the_e_process_and_a_confidence_sequence_that_come_from_the_computation(app):
    x = (np.random.default_rng(1).uniform(-1, 1, 300) + 0.2).tolist()
    out = post(app, "series", {"values": x, "bound": 1.5, "alpha": 0.05})
    assert out["source"] == "user_file" and out["n"] == 300 and out["mixture"]["rejections"]["0.05"]["rejected"] is True
    cs = out["confidence_sequence"]
    assert cs["lower"][-1] < np.mean(x) < cs["upper"][-1] and len(cs["times"]) == len(cs["lower"]) and "anytime-valid" in out["reading"]
    assert out["log_e_mixture"][-1] == pytest.approx(np.log(out["mixture"]["final_e"]))


def test_invalid_series_requests_are_refused_with_the_reason(app):
    for body, text in (({"values": [0.1, 0.2, 5.0, 0.1, 0.1, 0.1], "bound": 1.0}, "outside"), ({"values": [0.1, float("nan"), 0.2, 0.1, 0.1, 0.1]}, "missing or infinite"), ({"values": [0.1] * 3}, "between 5"),
                       ({"values": [0.1] * 10, "side": "up"}, "side"), ({"values": [0.1] * 10, "alpha": 3}, "alpha"), ({"values": [0.1] * 10, "mystery": 1}, "no setting 'mystery'"),
                       ({"values": [0.1] * 10, "null_mean": 5.0, "bound": 1.0}, "strictly inside")):
        with pytest.raises(ApiError, match=text):
            app.extra_post[P + "series"](body)


def test_a_saved_experiment_is_read_from_its_train_or_validation_segment_only(app, runs):
    exp, _ = runs
    out = post(app, "series", {"experiment": exp, "segment": "validation", "bound": 0.2, "column": "net"})
    assert out["n"] > 100 and "validation segment" in out["source_description"]
    assert post(app, "series", {"experiment": exp, "segment": "validation", "column": "excess", "bound": 0.2})["n"] == out["n"]
    for seg in ("test", "forward", "holdout"):
        with pytest.raises(ApiError, match="protected"):
            app.extra_post[P + "series"]({"experiment": exp, "segment": seg, "bound": 0.2})
    with pytest.raises(ApiError, match="column"):
        app.extra_post[P + "series"]({"experiment": exp, "column": "magic"})
    with pytest.raises(ApiError):
        app.extra_post[P + "series"]({"experiment": "../etc/passwd"})


def test_forecasters_are_compared_with_a_declared_bound_and_flagged_without_one(app):
    rng = np.random.default_rng(2)
    a, b = rng.uniform(0, 1, 400), rng.uniform(0, 1, 400)
    out = post(app, "compare", {"loss_a": (a * 0.7).tolist(), "loss_b": b.tolist(), "bound": 1.0})
    assert out["verdict"] == "A better" and out["anytime_valid"] is True
    assert post(app, "compare", {"loss_a": a.tolist(), "loss_b": b.tolist()})["anytime_valid"] is False
    with pytest.raises(ApiError, match="same length"):
        app.extra_post[P + "compare"]({"loss_a": [1.0] * 10, "loss_b": [1.0] * 11})


def test_two_experiments_are_compared_on_their_shared_dates(app, runs):
    a, b = runs
    out = post(app, "compare", {"experiment_a": a, "experiment_b": b, "bound": 0.2})
    assert out["n"] > 100 and out["verdict"] in ("A better", "B better", "no decision") and "minus the daily net return" in out["source_description"]


def test_var_and_es_are_backtested_from_user_forecasts_and_from_a_saved_experiment(app, runs):
    rng = np.random.default_rng(3)
    L = rng.standard_normal(750)
    out = post(app, "risk", {"losses": L.tolist(), "var": [1.96 * 0.65] * 750, "es": [2.34 * 0.65] * 750, "level": 0.975})
    assert out["var"]["rejections"]["0.05"]["rejected"] is True and out["es"]["rejections"]["0.05"]["rejected"] is True and out["exceedances"] > 40
    exp, _ = runs
    out = post(app, "risk", {"experiment": exp, "segment": "validation", "level": 0.95, "window": 120})
    assert out["n"] > 100 and out["var"]["n"] == out["n"] and "rolling 120-day" in out["source_description"] and "es" in out
    with pytest.raises(ApiError, match="exceed"):
        app.extra_post[P + "risk"]({"losses": [1.0] * 10, "var": [1.0] * 10, "es": [0.5] * 10})
    with pytest.raises(ApiError, match="too few"):
        app.extra_post[P + "risk"]({"experiment": exp, "window": 2000})


def test_experiments_as_candidates_get_sequential_and_fixed_sample_evidence_side_by_side(app, runs):
    out = post(app, "candidates", {"experiments": list(runs), "segment": "validation", "bound": 0.2, "n_boot": 200})
    assert out["n_candidates"] == 2 and len(out["rows"]) == 2
    fs = out["fixed_sample"]
    assert fs["white_reality_check"]["p_value"] is not None and fs["hac_t_bh"]["lag"] >= 1 and "e_bh" in out["sequential"]
    assert {"white_reality_check", "hansen_spa", "e_bh", "pbo_cscv", "cpcv_selection", "permutation_max_t"} <= set(out["assumptions"])
    assert fs["permutation_max_t"]["p_value"] is not None and (fs["cpcv_selection"] is None or "n_paths" in fs["cpcv_selection"] or "unavailable" in fs["cpcv_selection"])
    assert all("log10_e" in r and "hac_p_one_sided" in r for r in out["rows"]) and len(out["dates"]) == len(out["log_e_index"])
    with pytest.raises(ApiError, match="between 2 and 30"):
        app.extra_post[P + "candidates"]({"experiments": [runs[0]]})


def test_a_ledger_with_no_settled_decisions_says_so_instead_of_inventing_evidence(app):
    out = post(app, "ledger", {"strategy_version": "no-such-strategy", "horizon": 5})
    assert out["eligibility"] == "insufficient" and "at least five" in out["reason"] and out["classification"] == "prospective"
    with pytest.raises(ApiError, match="strategy_version"):
        app.extra_post[P + "ledger"]({})


def test_simulations_are_capped_labelled_synthetic_and_reproducible(app):
    a = post(app, "simulate", {"study": "peeking", "n_sims": 60, "seed": 4})
    b = post(app, "simulate", {"study": "peeking", "n_sims": 60, "seed": 4})
    assert a["source"] == "simulated" and a["t_test_with_peeking"] == b["t_test_with_peeking"] and "Synthetic" in " ".join(a["notes"])
    with pytest.raises(ApiError, match="study must be one of"):
        app.extra_post[P + "simulate"]({"study": "magic"})
    with pytest.raises(ApiError, match="n_sims"):
        app.extra_post[P + "simulate"]({"study": "peeking", "n_sims": 10**6})
    json.dumps(post(app, "simulate", {"study": "var_es", "n_sims": 20, "seed": 1}), allow_nan=False)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ online FDR, SPRT, decay, Sharpe, ledger
def test_online_fdr_procedures_run_on_p_values_and_e_values_and_refuse_the_wrong_input(app):
    rng = np.random.default_rng(5)
    p = np.r_[rng.uniform(size=150) * 1e-4, rng.uniform(size=350)].tolist()
    for proc in ("lord_pp", "saffron"):
        out = post(app, "fdr", {"procedure": proc, "values": p, "alpha": 0.1})
        assert out["n_rejected"] >= 100 and len(out["rejected"]) == 500 and len(out["levels"]) == 500 and out["guarantee"]
    e = [1000.0] * 30 + [1.0] * 70
    assert post(app, "fdr", {"procedure": "e_bh", "values": e, "alpha": 0.1})["n_rejected"] == 30
    assert post(app, "fdr", {"procedure": "e_bonferroni", "values": e, "alpha": 0.1})["n_rejected"] == 30
    out = post(app, "fdr", {"procedure": "e_lond", "values": p, "input": "p", "alpha": 0.1, "kappa": 0.1})
    assert out["method_notes"] and "calibrated" in out["method_notes"][0]
    for body, text in (({"procedure": "lord_pp", "values": [0.5, 2.0, 0.1, 0.1, 0.1]}, "p-values in"), ({"procedure": "e_bh", "values": [1.0, -1.0, 1.0, 1.0, 1.0]}, "non-negative"), ({"procedure": "magic", "values": [1.0] * 5}, "procedure must be"),
                       ({"procedure": "lord_pp", "values": [0.5] * 5, "input": "e"}, "p-values in")):
        with pytest.raises(ApiError, match=text):
            app.extra_post[P + "fdr"](body)


def test_sprt_stops_at_a_boundary_or_says_to_continue(app):
    rng = np.random.default_rng(6)
    out = post(app, "sprt", {"values": rng.normal(0.5, 1, 300).tolist(), "mu0": 0.0, "mu1": 0.5, "sigma": 1.0, "alpha": 0.05, "beta": 0.2})
    assert out["decision"] in ("accept_h1", "accept_h0") and out["n_used"] <= 300 and out["upper_boundary"] > 0 > out["lower_boundary"] and "independent Gaussian" in out["reading"]
    assert post(app, "sprt", {"values": [0.0] * 6, "mu0": 0.0, "mu1": 0.5, "sigma": 1.0, "alpha": 0.001, "beta": 0.001})["decision"] == "continue"
    with pytest.raises(ApiError):
        app.extra_post[P + "sprt"]({"values": [0.0] * 6, "mu0": 0.5, "mu1": 0.5, "sigma": 1.0})


def test_the_decay_detector_uses_a_reference_from_the_first_days_and_refuses_too_short_a_series(app, runs):
    exp, _ = runs
    out = post(app, "decay", {"experiment": exp, "segment": "validation", "reference_days": 150, "alpha": 0.001, "bound": 0.2})
    assert out["reference_days"] == 150 and out["monitored_days"] > 100 and "reference" in out["reading"] and len(out["statistic"]) == len(out["statistic_index"]) and "e_detector" in out["assumptions"]
    with pytest.raises(ApiError, match="too few"):
        app.extra_post[P + "decay"]({"experiment": exp, "reference_days": 5000})
    with pytest.raises(ApiError, match="protected"):
        app.extra_post[P + "decay"]({"experiment": exp, "segment": "test"})


def test_sharpe_bounds_are_returned_on_request_with_the_transformation_stated(app):
    x = np.clip(np.random.default_rng(9).normal(0.01, 0.01, 1500), -0.2, 0.2).tolist()
    out = post(app, "series", {"values": x, "bound": 0.2, "sharpe": True})
    sh = out["sharpe_bounds"]
    assert len(sh["times"]) == len(sh["lower"]) == len(sh["upper"]) and any("Exact transformation" in n for n in sh["notes"])
    lo = [v for v in sh["lower"] if v is not None]
    assert lo and lo[-1] > 0 and lo[-1] < 1.0 < (sh["upper"][-1] or 1e9), "the interval around the true Sharpe ratio of 1 is finite and excludes 0"
    assert "sharpe_bounds" not in post(app, "series", {"values": x, "bound": 0.2})


def _fill_ledger(app, version, skill, n=40, replays=0, seed=0):
    import pandas as pd

    from src.ml import prospective as pr

    rng = np.random.default_rng(seed)
    assets = [f"A{i}" for i in range(10)]
    for i in range(n + replays):
        d = pd.Timestamp("2030-01-02") + pd.tseries.offsets.BDay(i)
        out = rng.normal(0, 0.02, 10)
        fc = skill * out + rng.normal(0, 0.02, 10)
        at = d.normalize().timestamp() + 9 * 3600 if i < n else d.normalize().timestamp() + 3 * 86400                 # a commitment made after the first day of its label window is a replay
        reg = app.extra_post["/api/ml/train"].__self__.registry
        c = pr.commit(reg, strategy_version=version, decision_ts=d, universe_version="u1", horizon=1, forecasts=dict(zip(assets, fc)), data_cutoff="2030-01-01", fit_cutoff="2029-12-28",
                      model_created="2029-12-29", actor="tester", now=at)
        pr.settle(reg, c["commitment_id"], dict(zip(assets, out)), actor="settler", now=at + 3 * 86400)


def test_the_prospective_ledger_gives_sequential_evidence_only_from_prospective_decisions(app):
    _fill_ledger(app, "seq-skilled", skill=1.0, n=60, replays=15, seed=1)
    out = post(app, "ledger", {"strategy_version": "seq-skilled", "horizon": 1, "alpha": 0.05, "reference_ic": 0.1, "delta": 0.05})
    assert out["eligibility"] == "ok" and out["n_settled"] == 60 and out["n_used"] == 60, "the 15 replayed decisions are not counted"
    assert out["analysis"]["mixture"]["rejections"]["0.05"]["rejected"] is True and out["analysis"]["fixed_sample_reference"]["mean"] > 0.1
    assert out["decay_monitor"]["reference_ic"] == 0.1 and len(out["decay_monitor"]["statistic"]) == 60
    thin = post(app, "ledger", {"strategy_version": "seq-skilled", "horizon": 5})
    assert thin["n_used"] == 12 and thin["thinning"] == 5, "decisions are thinned to non-overlapping outcome windows"
    _fill_ledger(app, "seq-noskill", skill=0.0, n=60, seed=2)
    none = post(app, "ledger", {"strategy_version": "seq-noskill", "horizon": 1, "alpha": 0.01})
    assert none["analysis"]["mixture"]["rejections"]["0.01"]["rejected"] is False, "a forecast with no skill does not accumulate evidence"
    few = post(app, "ledger", {"strategy_version": "seq-skilled", "horizon": 20})
    assert few["eligibility"] == "insufficient" and "non-overlapping" in few["reason"]
