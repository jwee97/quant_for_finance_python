"""The mathematical library's endpoints: a catalogue that states assumptions and verified references for every method, validated requests, results that come from the computation, provenance labels
(simulated / user_file), capped sizes, and JSON that never carries NaN. Methods are discovered from the catalogue, so a newly registered method is covered automatically."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.mathlib import catalog, refs
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe

P = "/api/mathlib/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mathlib_api")
    bundle = make_bundle(n_assets=3, n=300, seed=7, alpha=1.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def post(app, area, body):
    return _safe(app.extra_post[P + area](body))


def test_the_catalogue_lists_every_method_with_assumptions_and_verified_references(app):
    cat = _safe(app.extra_get[P + "catalog"]({}))
    ids = {a["id"] for a in cat["areas"]}
    assert "infotheory" in ids and cat["notes"]
    n = 0
    for a in cat["areas"]:
        assert a["section"].startswith("17.") and a["blurb"] and a["methods"]
        for m in a["methods"]:
            n += 1
            assert m["assumptions"] and m["references"] and m["summary"] and m["requirement"].startswith("S17."), m["key"]
            for r in m["references"]:
                assert r["citation"] and "verified" in r["status"] and ("not replicated" in r["status"] or "not seen" in r["status"]), r["id"]
            for p in m["params"]:
                assert p["type"] in ("number", "int", "select", "series") and p["label"]
    assert n == len(catalog.METHODS)
    assert set(refs.REFERENCES) >= {r for m in catalog.METHODS.values() for r in m["references"]}


def test_every_method_runs_on_its_defaults_and_answers_with_provenance_and_no_nan(app):
    for key, spec in catalog.METHODS.items():
        out = post(app, spec["area"], {"method": spec["id"]})
        assert out["source"] == "simulated" and out["sources"] == {"mathlib": "simulated"} and out["kind"] == f"mathlib_{spec['area']}", key
        assert out["summary"] and out["assumptions"] == spec["assumptions"] and out["requirement"] == spec["requirement"], key
        assert any("Mathematical demonstration" in n for n in out["notes"]), key
        json.dumps(out, allow_nan=False)
        for c in out["checks"]:
            assert c["ok"], (key, c)


def test_user_supplied_series_are_labelled_as_the_users_and_change_the_result(app):
    r = np.random.default_rng(0)
    x = r.standard_normal(200)
    y = 0.8 * x + 0.6 * r.standard_normal(200)
    out = post(app, "infotheory", {"method": "mi", "params": {"x": x.tolist(), "y": y.tolist(), "n_perm": 19}})
    assert out["source"] == "user_file" and out["summary"][0]["value"] == "your data"
    ksg = next(s["value"] for s in out["summary"] if s["label"].startswith("KSG"))
    assert 0.2 < ksg < 0.6
    with pytest.raises(ApiError, match="same length"):
        app.extra_post[P + "infotheory"]({"method": "mi", "params": {"x": [1.0] * 50, "y": [1.0] * 40}})


def test_invalid_requests_are_refused_with_the_reason(app):
    f = app.extra_post[P + "infotheory"]
    for body, text in (({"method": "nope"}, "method must be one of"), ({"method": "mi", "params": {"mystery": 1}}, "no setting 'mystery'"), ({"method": "mi", "params": {"n": 10 ** 7}}, "between"),
                       ({"method": "mi", "params": {"n": 100.5}}, "whole number"), ({"method": "mi", "params": {"system": "magic"}}, "must be one of"), ({"method": "mi", "params": {"x": [1, "a"]}}, "only numbers"),
                       ({"method": "mi", "params": {"x": [1.0, float("nan")]}}, "missing or infinite"), ({"method": "mi", "params": "x"}, "params must be an object"), ({"method": "mi", "extra": 1}, "no setting 'extra'"),
                       ({"method": "mi", "params": {"n": "abc"}}, "must be a number"), ({"method": "mi", "params": {"x": [0.0] * 6000}}, "at most")):
        with pytest.raises(ApiError, match=text):
            f(body)
    with pytest.raises(ApiError, match="no settings"):
        app.extra_get[P + "catalog"]({"a": 1})


def test_results_are_reproducible_with_the_seed(app):
    a = post(app, "infotheory", {"method": "te", "params": {"n": 300, "n_surrogates": 19, "seed": 3, "method": "gaussian"}})
    b = post(app, "infotheory", {"method": "te", "params": {"n": 300, "n_surrogates": 19, "seed": 3, "method": "gaussian"}})
    assert a == b
    c = post(app, "infotheory", {"method": "te", "params": {"n": 300, "n_surrogates": 19, "seed": 4, "method": "gaussian"}})
    assert c["summary"] != a["summary"]


def test_the_feature_selection_demo_proves_the_selection_is_leak_free(app):
    out = post(app, "infotheory", {"method": "feature_selection", "params": {"train_end": 700, "horizon": 5}})
    assert out["checks"][0]["ok"] and any(s["value"] == "yes" for s in out["summary"] if s["label"].startswith("Selection unchanged"))
    with pytest.raises(ApiError, match="usable rows"):
        app.extra_post[P + "infotheory"]({"method": "feature_selection", "params": {"n": 300, "train_end": 500, "horizon": 1}})


def test_transport_endpoints_report_the_known_answers_and_refuse_impossible_requests(app):
    f = app.extra_post[P + "transport"]
    out = post(app, "transport", {"method": "mot", "params": {"payoff": "fwd_call", "steps": 6}})
    lo, bs, hi = (next(s["value"] for s in out["summary"] if s["label"].startswith(k)) for k in ("Lower", "Black-Scholes", "Upper"))
    assert lo < bs < hi and all(c["ok"] for c in out["checks"])
    var = post(app, "transport", {"method": "mot", "params": {"payoff": "var", "steps": 5}})
    assert var["summary"][1]["value"] == pytest.approx(var["summary"][3]["value"], abs=1e-8)                    # the bounds collapse for the variance identity
    with pytest.raises(ApiError, match="later than the first"):
        f({"method": "mot", "params": {"T1": 1.0, "T2": 0.5}})
    sh = post(app, "transport", {"method": "shift", "params": {"system": "mean", "n_perm": 99}})
    assert next(s["value"] for s in sh["summary"] if s["label"].startswith("Block")) <= 0.02
    same = post(app, "transport", {"method": "shift", "params": {"system": "none", "n_perm": 99}})
    assert next(s["value"] for s in same["summary"] if s["label"].startswith("Block")) > 0.05
    w = post(app, "transport", {"method": "wasserstein", "params": {"x": [0.0] * 10 + [1.0] * 20, "y": [0.5] * 25}})
    assert w["source"] == "user_file"
    with pytest.raises(ApiError, match="at least 20"):
        f({"method": "wasserstein", "params": {"x": [1.0, 2.0], "y": [1.0] * 30}})


def test_survival_causal_and_optimisation_endpoints_agree_with_the_known_answers(app):
    f = app.extra_post
    comp = post(app, "survival", {"method": "competing", "params": {"n": 8000}})
    assert all(c["ok"] for c in comp["checks"]) and comp["tables"][0]["rows"][0][2] > comp["tables"][0]["rows"][0][1]          # the naive 1 - KM overstates the incidence
    user = post(app, "survival", {"method": "hazard", "params": {"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], "y": [1, 1, 0, 1, 1, 0, 1, 1, 1, 0]}})
    assert user["source"] == "user_file"
    sens = post(app, "causal", {"method": "sensitivity", "params": {"rr": 3.9, "rr_ci": 0.0}})
    assert sens["summary"][0]["value"] == pytest.approx(3.9 + (3.9 * 2.9) ** 0.5) and all(c["ok"] for c in sens["checks"])
    orth = post(app, "causal", {"method": "orthogonal", "params": {}})
    assert 1.6 < orth["summary"][0]["value"] < 2.4 and 0.8 < orth["summary"][1]["value"] < 1.2
    hid = post(app, "causal", {"method": "confounding", "params": {"hidden": "hidden", "n": 600}})
    assert abs(hid["summary"][3]["value"] - 1.0) > 0.3                                                                          # hidden confounding: DML is still biased
    with pytest.raises(ApiError, match="price > cost"):
        f[P + "optimisation"]({"method": "newsvendor", "params": {"price": 3.0, "cost": 4.0}})
    with pytest.raises(ApiError, match="same length"):
        f[P + "survival"]({"method": "hazard", "params": {"x": [1.0] * 12, "y": [1] * 11}})


def test_strict_validation_and_degenerate_monte_carlo_inputs_get_client_errors_or_answers_not_500s(app):
    f = app.extra_post
    for bad in ([], {}, [1], {"a": 1}, 3, None, True):
        with pytest.raises(ApiError):
            f[P + "infotheory"]({"method": "mi", "params": {"system": bad}})
    for bad in ([], {}, True):
        with pytest.raises(ApiError):
            f[P + "infotheory"]({"method": "mi", "params": {"n": bad}})
    assert post(app, "calculus", {"method": "girsanov", "params": {"S0": 1.0, "n": 2000}})["checks"]
    assert post(app, "calculus", {"method": "feynman_kac", "params": {"lam": 0.0, "n": 2000}})["checks"]
    t = np.random.default_rng(0).exponential(1, 40).tolist()
    for codes in ([0] * 40, [-1] * 40, [0.5] * 40):
        with pytest.raises(ApiError):
            f[P + "survival"]({"method": "competing", "params": {"x": t, "y": codes}})
    with pytest.raises(ApiError, match="0 \\(censored\\) or 1"):
        f[P + "survival"]({"method": "hazard", "params": {"x": t, "y": [2.0] * 20 + [0.0] * 20}})
    mu0 = post(app, "optimisation", {"method": "chance", "params": {"mu": -0.001}})
    assert mu0["summary"][0]["value"] == pytest.approx(0.0, abs=1e-6) and all(c["ok"] for c in mu0["checks"])


def test_i_i_d_permutation_defaults_carry_a_prominent_warning_in_the_reply(app):
    r = np.random.default_rng(0)
    z = np.zeros(300)
    for t in range(1, 300):
        z[t] = 0.9 * z[t - 1] + r.standard_normal()
    out = post(app, "transport", {"method": "shift", "params": {"x": z[:150].tolist(), "y": z[150:].tolist(), "n_perm": 19}})
    assert out["warnings"] and "i.i.d. permutation" in out["warnings"][0] and "autocorrelation detected" in out["warnings"][0]
    assert not post(app, "dynamics", {"method": "mmd", "params": {"block": 20, "n_perm": 19}})["warnings"]
    assert post(app, "dynamics", {"method": "mmd", "params": {"n_perm": 19}})["warnings"]


def test_wave_two_areas_answer_with_their_known_answers_and_labels(app):
    cat = _safe(app.extra_get[P + "catalog"]({}))
    assert {"bayes", "extremes", "optimisation", "causal", "calculus"} <= {a["id"] for a in cat["areas"]}
    ppc = post(app, "bayes", {"method": "ppc", "params": {"data": "student", "n": 500}})
    row = {r[0]: r for r in ppc["tables"][0]["rows"]}
    assert row["max"][4] < 0.02 and row["excess_kurtosis"][4] < 0.01 and ppc["source"] == "simulated"
    vi = post(app, "bayes", {"method": "vi", "params": {}})
    assert all(c["ok"] for c in vi["checks"])
    assert all(c["ok"] for c in post(app, "optimisation", {"method": "diffqp", "params": {"loss": "variance"}})["checks"])
    assert all(c["ok"] for c in post(app, "optimisation", {"method": "adjoint", "params": {"payoff": "asian", "n": 20000}})["checks"])
    tail = post(app, "extremes", {"method": "tail_dependence", "params": {"family": "gaussian", "rho": 0.7}})
    assert tail["summary"][0]["value"] == 0.0 and all(c["ok"] for c in tail["checks"])
    user = post(app, "causal", {"method": "forest", "params": {"x": np.linspace(-1, 1, 500).tolist(), "y": np.random.default_rng(0).standard_normal(500).tolist(), "z": [0, 1] * 250, "trees": 40}})
    assert user["source"] == "user_file" and user["warnings"] and "unconfounded" in user["warnings"][0]
    with pytest.raises(ApiError, match="0 or 1"):
        app.extra_post[P + "causal"]({"method": "forest", "params": {"x": [0.0] * 500, "y": [0.0] * 500, "z": [2] * 500}})
    with pytest.raises(ApiError, match="transitions x epochs"):
        app.extra_post[P + "calculus"]({"method": "neural_sde", "params": {"paths": 20, "steps": 4000, "epochs": 500}})
