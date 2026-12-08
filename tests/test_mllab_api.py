"""The /api/mllab endpoints (S14): every analysis runs on both sources and says which; strict typing, caps before allocation, no 500 on garbage, jobs for slow requests, no NaN in JSON, protected segments unread,
numbers that agree with the identities the backend is tested against, reproducible manifests, and a catalog that lists every row with verified-or-not references."""

from __future__ import annotations

import random
import time

import numpy as np
import pandas as pd
import pytest

from src.webapp.alpha_ml_common import Fld, Kind, LabRoutes, Result
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

P = "/api/mllab/"
SMALL = {"n_assets": 20, "n_days": 300, "n_boot": 20, "reps": 8, "n_trials": 4, "n_subsamples": 15, "n_perm": 30, "n_features": 5}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mllab_api")
    bundle = make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


@pytest.fixture(scope="module")
def catalog(app):
    return _safe(app.extra_get[P + "catalog"]({}))


def post(app, tab, body, timeout=900.0):
    res = app.extra_post[P + tab](body)
    if "job" in res and "blocks" not in res:
        job = wait(app, res, timeout)
        assert job["status"] == "done", job.get("error")
        return _safe(job["result"])
    return _safe(res)


def refused(app, tab, body, fragment=None):
    with pytest.raises(ApiError) as e:
        app.extra_post[P + tab](body)
    if fragment:
        assert fragment in str(e.value), str(e.value)
    return str(e.value)


def kv(res, part):
    for b in res["blocks"]:
        if b["type"] == "kv" and part in b["title"]:
            return {k: v for k, v in b["items"]}
    raise AssertionError(f"no kv block {part!r}: {[b.get('title') for b in res['blocks']]}")


def _kinds(catalog):
    return [(t, k["id"], {f["key"]: f for f in k["fields"]}) for t, ks in catalog["tabs"].items() for k in ks]


def _small(fields):
    return {k: min(max(v, fields[k]["lo"]), fields[k]["hi"]) for k, v in SMALL.items() if k in fields and fields[k]["type"] in ("int", "number")}


# -------------------------------------------------------------------------------------------------------------------- catalog
def test_catalog_lists_all_27_rows_each_covered_with_references_limits_and_the_protected_segment_statement(catalog):
    assert [r["id"] for r in catalog["rows"]] == [f"S14.0.{i:02d}" for i in range(1, 28)]
    assert {r for ks in catalog["tabs"].values() for k in ks for r in k["rows"]} == {r["id"] for r in catalog["rows"]}
    assert set(catalog["tabs"]) == {"ablation", "transfer", "evaluation", "stability", "training"}
    assert all(("verified" in r["status"]) or ("not" in r["status"].lower()) for r in catalog["references"].values())
    assert any("protected test and forward" in x and "NVDA/MU" in x for x in catalog["limitations"]) and any("No empirical alpha" in x for x in catalog["limitations"]) and len(catalog["limitations"]) >= 10


# -------------------------------------------------------------------------------------------------------------------- every analysis
def test_every_analysis_runs_on_each_source_and_labels_it(app, catalog):
    n = 0
    for tab, kid, fields in _kinds(catalog):
        for src in ("simulated", "platform"):
            body = {"kind": kid, **_small(fields)}
            if "source" in fields:
                body["source"] = src
            elif src == "platform":
                continue
            if kid == "leakage":
                body["audit"] = "graph"
            if kid == "prospective":
                body["action"] = "status"
            r = post(app, tab, body)
            assert r["view"] == kid and r["blocks"] and r["source"] in ("simulated", "platform") and r["source_text"] and r["manifest"] is not None
            if "source" in fields:
                assert r["source"] == src, (tab, kid)
            if src == "platform":
                assert "HISTORICAL" in r["source_text"] and "protected test segment starts" in r["description"], (tab, kid, r["description"][:100])
            n += 1
    assert n >= 40


def test_platform_panels_end_before_the_protected_segments(app):
    r = post(app, "ablation", {"kind": "feature_ablation", "source": "platform", "n_boot": 20})
    d = r["description"]
    last = pd.Timestamp(d.split(" to ")[1].split(" ")[0])
    start = pd.Timestamp(d.split("protected test segment starts ")[1].split(" ")[0])
    assert last < start


def test_platform_source_refuses_a_history_too_short_to_leave_the_protected_segments(tmp_path):
    a = _app(tmp_path, lambda config: make_bundle(n_assets=9, n=500, seed=1, alpha=0.0, macro=False), root=tmp_path)
    assert "too short" in refused(a, "stability", {"kind": "features", "source": "platform"})


# -------------------------------------------------------------------------------------------------------------------- identities through the API
def test_ensemble_identity_and_ladder_gate_through_the_api(app):
    e = post(app, "evaluation", {"kind": "ensemble", "models": "ridge, forest", "n_assets": 20, "n_days": 300, "truth": "mixed", "strength": 0.4})
    d = kv(e, "Ambiguity decomposition")
    assert d["identity gap"] < 1e-10 and d["ensemble mse"] <= d["mean member mse"] + 1e-12 and d["ambiguity"] > 0
    nl = post(app, "ablation", {"kind": "ladder", "models": "naive, ridge, gbm", "truth": "nonlinear", "strength": 0.6, "n_assets": 30, "n_days": 500, "seed": 16})
    t = [b for b in nl["blocks"] if b["type"] == "table"][0]
    cols = t["columns"]
    row = {r[0]: dict(zip(cols, r)) for r in t["rows"]}
    assert row["gbm"]["earns_complexity"] == "yes" and row["gbm"]["ic"] > 0.2
    lin = post(app, "ablation", {"kind": "ladder", "models": "naive, ridge, gbm", "truth": "linear", "strength": 0.3, "n_assets": 30, "n_days": 500, "seed": 15})
    t2 = [b for b in lin["blocks"] if b["type"] == "table"][0]
    r2 = {r[0]: dict(zip(t2["columns"], r)) for r in t2["rows"]}
    assert r2["gbm"]["earns_complexity"] == "no" and r2["ridge"]["earns_complexity"] == "yes"


def test_leakage_audit_through_the_api_shows_honest_near_nominal_and_leaky_inflated(app):
    r = post(app, "training", {"kind": "leakage", "audit": "selection", "reps": 16, "seed": 1})
    t = [b for b in r["blocks"] if b["type"] == "table"][0]
    rows = {x[0]: dict(zip(t["columns"], x)) for x in t["rows"]}
    assert rows["honest"]["share with t > 1.96"] <= 0.2 and rows["leaky"]["share with t > 1.96"] >= 0.25 and rows["leaky"]["mean IC"] > rows["honest"]["mean IC"] + 0.02


def test_continual_ewc_beats_finetuning_on_forgetting_through_the_api(app):
    r = post(app, "training", {"kind": "continual", "n_tasks": 3, "lam": 200.0})
    t = [b for b in r["blocks"] if b["type"] == "table"][0]
    f = {x[0]: x[1] for x in t["rows"]}
    assert f["ewc"] < 0.5 * f["finetune"] and f["joint"] < f["finetune"]


def test_repro_runs_twice_and_agrees_and_the_manifest_is_stable(app):
    body = {"kind": "repro", "n_assets": 20, "n_days": 300, "seed": 4}
    a, b = post(app, "training", body), post(app, "training", body)
    assert "Identical" in a["reading"] and a["manifest"]["data_hash"] == b["manifest"]["data_hash"] and a["manifest"]["request_hash"] == b["manifest"]["request_hash"]
    c = post(app, "training", {**body, "seed": 5})
    assert c["manifest"]["data_hash"] != a["manifest"]["data_hash"] and c["manifest"]["request_hash"] != a["manifest"]["request_hash"]
    assert a["blocks"] == b["blocks"]


def test_prospective_model_ledger_labels_bundled_history_a_replay(app):
    c = post(app, "training", {"kind": "prospective", "action": "commit", "name": "m_test", "version": "1", "model": "ridge", "horizon": 5})
    assert "replay" in c["reading"]
    s = post(app, "training", {"kind": "prospective", "action": "status", "name": "m_test", "version": "1", "horizon": 5})
    counts = kv(s, "Ledger counts")
    assert counts["replay / committed"] == 1 and counts["prospective / committed"] == 0
    again = post(app, "training", {"kind": "prospective", "action": "commit", "name": "m_test", "version": "1", "model": "ridge", "horizon": 5})
    assert any(v == "unchanged" for _, v in again["blocks"][0]["items"])
    w = post(app, "training", {"kind": "prospective", "action": "settle_due", "name": "m_test", "version": "1", "horizon": 5})
    assert kv(w, "Settlement")["still waiting"] + kv(w, "Settlement")["settled now"] == 1


# -------------------------------------------------------------------------------------------------------------------- validation
BAD = [True, False, "1", None, float("nan"), float("inf"), -float("inf"), [1], {"a": 1}, 1e300, -1e300]


def test_every_numeric_field_refuses_bool_string_null_nan_inf_and_out_of_range(app, catalog):
    n = 0
    for tab, kid, fields in _kinds(catalog):
        for key, f in fields.items():
            if f["type"] not in ("number", "int"):
                continue
            for bad in BAD:
                with pytest.raises(ApiError):
                    app.extra_post[P + tab]({"kind": kid, key: bad})
                n += 1
            if f["type"] == "int":
                with pytest.raises(ApiError):
                    app.extra_post[P + tab]({"kind": kid, key: f["lo"] + 0.5})
    assert n > 600


def test_selects_checks_text_lists_and_bodies_are_strict(app, catalog):
    for tab, kid, fields in _kinds(catalog):
        for key, f in fields.items():
            cases = {"select": (True, 5, None, "nonsense", ["x"]), "check": (1, "true", None, "yes"), "text": (5, None, True, "x" * 500, "a'DROP", "<script>", "a\nb"), "nums": ("1,2", None, [], [True, 2], [float("nan")] * 3, [1] * 99, [1e99] * 3, 5)}.get(f["type"], ())
            for bad in cases:
                with pytest.raises(ApiError):
                    app.extra_post[P + tab]({"kind": kid, key: bad})
    for tab in catalog["tabs"]:
        for body in ([], "x", 5, None, {"kind": None}, {"kind": True}, {"kind": "nope"}, {}, {"kind": ["x"]}):
            with pytest.raises(ApiError):
                app.extra_post[P + tab](body)
        refused(app, tab, {"kind": catalog["tabs"][tab][0]["id"], "no_such_setting": 1}, "no setting")


def test_garbage_fuzz_never_crashes_with_anything_but_a_clean_refusal(app, catalog):
    rng = random.Random(1)
    junk = [0, 1, -1, 2 ** 40, 0.5, 1e-9, "", "abc", "ridge", "simulated", "platform", True, None, [], [1, 2, 3], {"x": 1}, float("nan")]
    kinds = _kinds(catalog)
    ok = 0
    for _ in range(300):
        tab, kid, fields = rng.choice(kinds)
        body = {"kind": kid}
        for key in rng.sample(list(fields), k=min(len(fields), rng.randint(1, 3))):
            body[key] = rng.choice(junk)
        try:
            res = app.extra_post[P + tab](body)
        except ApiError:
            continue
        ok += 1
        if "job" in res and "blocks" not in res:
            wait(app, res, 900)
    assert ok < 300


def test_caps_are_checked_before_anything_is_allocated(app):
    t0 = time.time()
    for tab, body in (("ablation", {"kind": "feature_ablation", "n_assets": 101}), ("ablation", {"kind": "feature_ablation", "n_days": 10 ** 7}), ("training", {"kind": "hpo", "model": "mlp", "n_trials": 40, "n_assets": 100, "n_days": 1500}),
                      ("training", {"kind": "leakage", "reps": 10 ** 6}), ("training", {"kind": "hpo", "n_trials": 41}), ("transfer", {"kind": "shift_detection", "n_perm": 10 ** 6})):
        refused(app, tab, body)
    assert time.time() - t0 < 5.0


def test_slow_requests_run_as_jobs_and_absurd_ones_are_refused_with_the_estimate(app):
    res = app.extra_post[P + "training"]({"kind": "leakage", "audit": "tuning", "reps": 20})
    assert "job" in res
    wait(app, res, 900)
    dummy = Kind("slow", "slow", ("X",), [Fld("a", "a", "int", 1, 1, 5)], lambda a, p: Result([]), lambda p: 1000.0)
    lab = LabRoutes(app, "dummy", "d", {"t": [dummy]}, [], {}, [], {})
    with pytest.raises(ApiError) as e:
        lab.post_routes()["/api/dummy/t"]({"kind": "slow"})
    assert "1000 s" in str(e.value)


def test_no_nan_or_infinity_reaches_a_payload(app, catalog):
    for tab, kid, fields in _kinds(catalog):
        body = {"kind": kid, **_small(fields)}
        if "source" in fields:
            body["source"] = "platform"
        if kid == "prospective":
            body["action"] = "status"
        try:
            _safe(post(app, tab, body))
        except ApiError:
            continue


def test_cost_estimates_are_honest_actual_time_never_exceeds_twice_the_estimate_plus_a_second(app, catalog):
    from src.webapp.alpha_ml_common import validate
    from src.webapp.ml_lab_api import ml_routes

    lab = ml_routes(app)
    checked = 0
    for tab, kid, fields in _kinds(catalog):
        kind = lab.index[tab][kid]
        body = {"kind": kid, **_small(fields)}
        if kid == "prospective":
            body["action"] = "status"
        params = validate(kind, body)
        est = kind.est(params)
        t0 = time.time()
        lab._reply(tab, kind, params)
        actual = time.time() - t0
        assert actual <= 2 * est + 1.0, (tab, kid, actual, est)
        checked += 1
    assert checked == 25


def test_every_ml_lab_result_carries_a_manifest_including_the_views_without_a_panel(app):
    for tab, body in (("transfer", {"kind": "cross_market", "similarity": 0.9, "n_days": 400}), ("transfer", {"kind": "domain_adaptation"}), ("training", {"kind": "continual"}), ("training", {"kind": "leakage", "audit": "graph", "reps": 8})):
        m = post(app, tab, body).get("manifest") or {}
        assert m.get("request_hash") and m.get("versions"), (body["kind"], m)
    a, b = post(app, "transfer", {"kind": "domain_adaptation"})["manifest"], post(app, "transfer", {"kind": "domain_adaptation"})["manifest"]
    assert a == b                                                                                         # same request, same manifest
    assert post(app, "transfer", {"kind": "domain_adaptation", "delta": 0.5})["manifest"]["request_hash"] != a["request_hash"]


def test_a_platform_ladder_run_is_recorded_for_the_neural_training_gate(app):
    from src.mllab import gate

    assert gate.find(app.root, 5) is None
    post(app, "ablation", {"kind": "ladder", "source": "platform", "models": "naive, ridge", "horizon": 5})
    rec = gate.find(app.root, 5)
    assert rec and rec["horizon"] == 5 and "ridge" in rec["models"] and rec["source"] == "platform"
    post(app, "ablation", {"kind": "ladder", "source": "simulated", "models": "naive, ridge", "horizon": 3, "n_assets": 20, "n_days": 300})
    assert gate.find(app.root, 3) is None                                                                  # a ladder on simulated data is not a benchmark of the platform's data


def test_the_calibration_vol_shock_note_says_the_label_volatility_is_multiplied(app):
    r = post(app, "evaluation", {"kind": "calibration", "source": "simulated", "vol_shock": 3.0, "n_assets": 20, "n_days": 400})
    text = " ".join(str(b) for b in r["blocks"]) + " " + r["reading"] + " " + " ".join(r.get("notes", []))
    assert "standard deviation is x3" in text
