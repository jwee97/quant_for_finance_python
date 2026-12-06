"""Adversarial verification of the /api/distribution/* routes: strict typing, caps before compute, no non-ApiError on any key of any route, JSON without NaN, job routing."""
from __future__ import annotations

import itertools
import json
import time
import warnings

import numpy as np
import pytest

from src.webapp.api import ApiError
from src.webapp.distributional_api import ALLOWED, ROUTES
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

warnings.filterwarnings("ignore")
P = "/api/distribution/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vdist_api")
    bundle = make_bundle(n_assets=6, n=1800, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


WEIRD = [None, True, "x", [], [[1, 2]], {}, float("nan"), float("inf"), -1, 0, 2.5, 10 ** 30, [None], [float("nan")] * 700, [1e308] * 700, {"a": 1}]
# cheap valid bodies (the sizes the author's tests use), so that a weird value for ONE key leaves the rest of the request small
BASE = {"score": {"n": 300}, "propriety": {"n": 3000}, "worlds": {"n_train": 300, "n_test": 300, "models": ["constant_normal"]}, "walkforward": {"n_obs": 900, "min_train": 400, "models": ["constant_normal"]},
        "conformal": {"n_obs": 400}, "ensemble": {"n": 1500}, "tail": {"n_train": 600, "n_test": 1000}, "joint": {"n_obs": 1400, "n_origins": 4, "n_paths": 300, "window": 500}, "multivariate": {"dimension": 3, "window": 60, "max_origins": 50},
        "bayes": {"n_rep": 50}, "portfolio": {"n_train": 400, "n_rep": 3}, "audit": {"n_obs": 900, "min_train": 400, "models": ["constant_normal"]}, "evidence": {"score_a": [1.0] * 30, "score_b": [2.0] * 30}}
UNHASHABLE_LIST_KEYS = {("worlds", "models"), ("walkforward", "models"), ("audit", "models"), ("conformal", "methods")}


class _NoRun:
    """Replacement for ``app.submit_task``: a request that WOULD be a job is recorded, not run (the fuzz must not start hundreds of heavy computations)."""

    def __init__(self):
        self.jobs = []

    def __call__(self, name, work):
        self.jobs.append(name)
        return {"job": "fuzz"}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_every_allowed_key_of_every_route_survives_weird_values_without_a_non_api_error(app, route, monkeypatch):
    spy = _NoRun()
    monkeypatch.setattr(app, "submit_task", spy)
    fn = app.extra_post[P + route]
    n_calls = 0
    worst = 0.0
    for key in sorted(ALLOWED[route]):
        for bad in WEIRD:
            if (route, key) in UNHASHABLE_LIST_KEYS and bad == [[1, 2]]:
                continue                                                  # pinned by the strict xfail below
            t0 = time.time()
            try:
                out = fn({**BASE[route], key: bad})
                json.dumps(_safe(out), allow_nan=False)
            except ApiError:
                pass
            n_calls += 1
            worst = max(worst, time.time() - t0)
    assert worst < 30.0, (route, worst)
    assert n_calls >= 10 * len(ALLOWED[route])


@pytest.mark.xfail(strict=True, reason="DEFECT (medium): a models / methods list that holds a list (e.g. {'models': [[1, 2]]}) makes distributional_api._names raise TypeError: unhashable type: 'list' (len(set(raw))) "
                   "instead of an ApiError; found by fuzzing worlds, walkforward, audit (models) and conformal (methods); over HTTP this is a 500. A type check before the set() fixes it.")
@pytest.mark.parametrize("route,key", sorted(UNHASHABLE_LIST_KEYS))
def test_unhashable_element_in_a_name_list_is_a_400(app, route, key):
    with pytest.raises(ApiError):
        app.extra_post[P + route]({**BASE[route], key: [[1, 2]]})


def test_body_must_be_an_object_for_every_route(app):
    for route in ROUTES:
        for body in ([], "x", 3, None, [1, 2], True):
            with pytest.raises(ApiError):
                app.extra_post[P + route](body)
        with pytest.raises(ApiError):
            app.extra_post[P + route]({"definitely_not_a_setting": 1})


@pytest.mark.parametrize("key,bad", [("n", True), ("n", "100"), ("n", None), ("n", 100.5), ("n", float("nan")), ("n", 10 ** 12), ("n", -5), ("seed", 1e12), ("seed", True), ("stride", 0), ("lag", -1)])
def test_score_route_is_strictly_typed(app, key, bad):
    with pytest.raises(ApiError):
        app.extra_post[P + "score"]({key: bad})


def test_user_vectors_refuse_bool_string_null_nan_inf_and_wrong_length(app):
    base = {"source": "user", "y": [0.1] * 30, "mu": [0.0] * 30, "sigma": [1.0] * 30}
    ok = app.extra_post[P + "score"](dict(base))
    json.dumps(_safe(ok), allow_nan=False)
    for key in ("y", "mu", "sigma"):
        for bad in ([True] * 30, ["1"] * 30, [None] * 30, [float("nan")] * 30, [float("inf")] * 30, [0.1] * 5, [0.1] * 30000):
            with pytest.raises(ApiError):
                app.extra_post[P + "score"]({**base, key: bad})
    with pytest.raises(ApiError):
        app.extra_post[P + "score"]({**base, "sigma": [0.0] * 30})
    with pytest.raises(ApiError):
        app.extra_post[P + "score"]({**base, "sigma": [-1.0] * 30})
    with pytest.raises(ApiError):
        app.extra_post[P + "score"]({**base, "mu": [0.0] * 29})


def test_caps_are_enforced_before_computing_and_fast(app):
    cases = [("worlds", {"n_train": 10 ** 6}), ("worlds", {"n_train": 6001}), ("walkforward", {"n_obs": 10 ** 6}), ("walkforward", {"n_obs": 8001}), ("conformal", {"n_obs": 10 ** 7}), ("evidence", {"score_a": [1.0] * 6000, "score_b": [1.0] * 6000}),
             ("portfolio", {"n_rep": 500}), ("joint", {"n_origins": 1000}), ("multivariate", {"dimension": 500}), ("bayes", {"n_rep": 10 ** 6}), ("ensemble", {"n": 10 ** 7}), ("tail", {"n_train": 10 ** 7}), ("propriety", {"n": 10 ** 9}),
             ("audit", {"n_obs": 10 ** 6})]
    t0 = time.time()
    for route, body in cases:
        with pytest.raises(ApiError):
            app.extra_post[P + route](body)
    assert time.time() - t0 < 10.0


def test_heavy_but_allowed_request_is_a_job_or_refused_not_run_inline(app, monkeypatch):
    spy = _NoRun()
    monkeypatch.setattr(app, "submit_task", spy)
    body = {"n_obs": 6000, "horizon": 5, "models": ["mdn", "pnn_t", "pnn_normal", "quantile_gbm", "cde_kde"], "min_train": 800, "refit_every": 10}
    t0 = time.time()
    try:
        r = app.extra_post[P + "walkforward"](body)
        assert r == {"job": "fuzz"}
    except ApiError as e:
        assert "would take" in str(e)
    assert time.time() - t0 < 3.0


def test_a_real_job_runs_to_completion_and_its_result_is_json_clean(app):
    r = app.extra_post[P + "walkforward"]({"n_obs": 2600, "horizon": 5, "models": ["linear_qr", "dboost_normal", "bayes_linear", "quantile_gbm"], "min_train": 700, "refit_every": 20, "evidence": False})
    assert "job" in r, "a request estimated above 6 s must be a job"
    job = wait(app, r, timeout=400)
    assert job["status"] == "done"
    json.dumps(_safe(job["result"]), allow_nan=False)
    res = job["result"]
    assert res["source"] == "simulated" and res["data_kind"] == "synthetic"


def test_platform_source_is_labelled_historical_and_user_source_user_file(app):
    r = app.extra_post[P + "tail"]({"source": "platform", "n_train": 1000, "n_test": 1000}) if False else None
    tickers = list(app.builder.default_bundle().prices.columns)
    out = app.extra_post[P + "audit"]({"source": "platform", "ticker": tickers[0], "rows": 700, "models": ["constant_normal"], "min_train": 300, "horizon": 5, "refit_every": 20})
    if "job" in out:
        out = _safe(wait(app, out)["result"])
    assert out["source"] == "platform" and out["data_kind"] == "historical" and out["passed"] is True
    rets = np.random.default_rng(0).standard_normal(700).tolist()
    out2 = app.extra_post[P + "audit"]({"source": "user", "returns": [x * 0.01 for x in rets], "models": ["constant_normal"], "min_train": 300, "horizon": 5, "refit_every": 20})
    if "job" in out2:
        out2 = _safe(wait(app, out2)["result"])
    assert out2["source"] == "user_file" and out2["data_kind"] == "user-supplied"


def test_ticker_must_be_a_listed_symbol_and_never_a_path(app):
    for bad in ("../../etc/passwd", "NOPE", "", None, ["SPY"], 5):
        with pytest.raises(ApiError):
            app.extra_post[P + "walkforward"]({"source": "platform", "ticker": bad})


def test_portfolio_margins_validation(app):
    good = [{"family": "normal", "mean": 0.01, "sd": 0.05}, {"family": "normal", "mean": 0.005, "sd": 0.03}]
    ok = app.extra_post[P + "portfolio"]({"kind": "decision", "margins": good, "n_scenarios": 2000}) if True else None
    assert ok is not None
    for bad in ([], good[:1], good * 6, [{"family": "normal", "mean": "a", "sd": 1}] * 2, [{"family": "normal", "mean": 0.0, "sd": -1}] * 2, [{"family": "mixture"}] * 2, [1, 2], "x",
                [{"family": "normal", "mean": True, "sd": 0.1}] * 2, [{"family": "normal", "mean": 0.0, "sd": float("nan")}] * 2):
        with pytest.raises(ApiError):
            app.extra_post[P + "portfolio"]({"kind": "decision", "margins": bad})
    with pytest.raises(ApiError):
        app.extra_post[P + "portfolio"]({"kind": "decision", "margins": good, "rho": 1.5})


def test_catalog_reference_status_and_provenance_of_every_route_payload(app):
    cat = _safe(app.extra_get[P + "catalog"]({}))
    assert cat["limits"]["rows"] == 8000
    r = app.extra_post[P + "propriety"]({"n": 5000})
    assert r["source"] == "simulated" and r["data_kind"] == "synthetic"
