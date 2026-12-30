"""S14.0.27 round-5 fixer tests (A-001): retrained is evidence not a flag, the sequential evidence routes, the retraining search, governance registration (library level, status in the identity), promotion-status,
and every labelled / refused ML GET and POST surface over REAL saved experiments (a ridge and a one-epoch LSTM trained under the flag gate, with their saved panels). Synthetic data only; isolated roots."""
from __future__ import annotations

import json
import os
import warnings

import pytest

from src.benchmarks import validation_status as vs
from src.ml import experiments as xp
from src.ml import gates, governance as gv
from src.ml.registry import Registry, fit_evidence_of, fit_evidence_valid
from src.mllab import gate
from tests.ml_helpers import make_bundle
from tests.test_verify_s14027_r5_surfaces import BASE, ENV, _log, _st, isolated, live, reg  # noqa: F401  (fixtures and the synthetic logger of the independent verification)

S = "/api/evidence/sequential/"


def _post(app, path, body):
    import time

    out = app.extra_post[path](body)
    if isinstance(out, dict) and "job" in out:
        for _ in range(1800):
            j = app.job(out["job"])
            if j["status"] in ("done", "error"):
                if j["status"] == "error":
                    raise RuntimeError(str(j.get("error")))
                return j["result"]
            time.sleep(0.1)
    return out


# ------------------------------------------------------------------------------------------------------------------ retrained is evidence
@pytest.mark.skip(reason="RETIRED (round 6): premise changed: a retrained claim needs ATTESTED fit evidence (a run_id registered by fit_evidence_of in this process), not a well-formed dict; replaced by tests/test_s14027_fixer_round6.py::test_a_retrained_claim_needs_attested_fit_evidence")
def test_a_retrained_claim_without_fit_evidence_is_treated_as_derived(reg, monkeypatch):
    _log(reg, "claim", "ridge", "enforce", monkeypatch, parent_id="lstm_unval", retrained=True)
    assert _st(reg, "claim") == "unvalidated"
    cfg = {"name": "ev", "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": "lstm", "params": {}}, "signal": {"method": "rank"}}
    monkeypatch.setenv(ENV, "enforce")
    for bad in ({}, {"n_models": 0, "folds_fitted": 0, "digest": ""}, {"n_models": 3, "folds_fitted": 3}, "yes"):
        reg.log_experiment("ev", cfg, "h", "k", 0, parent_id="lstm_unval", retrained=True, fit_evidence=bad)
        assert _st(reg, "ev") == "unvalidated", bad
    reg.log_experiment("ev", cfg, "h", "k", 0, parent_id="lstm_unval", retrained=True, fit_evidence={"n_models": 3, "folds_fitted": 3, "digest": "abc"})
    assert _st(reg, "ev") == "benchmark_recorded"


def test_a_genuine_fit_is_distinguished_from_loaded_predictions():
    import types

    loaded = types.SimpleNamespace(folds=[{"skipped": False}], models=[])
    fitted = types.SimpleNamespace(folds=[{"skipped": False, "train_rows_hash": "a"}, {"skipped": True}], models=[object(), None])
    assert not fit_evidence_valid(fit_evidence_of(loaded)) and fit_evidence_valid(fit_evidence_of(fitted))
    assert fit_evidence_of(fitted)["folds_fitted"] == 1


def test_an_unrecognised_inherited_status_reads_as_unvalidated_everywhere(reg, monkeypatch):
    from pathlib import Path

    _log(reg, "g", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    p = Path(reg.get_experiment("g")["artifact_dir"]) / "benchmark_status.json"
    rec = json.loads(p.read_text())
    p.write_text(json.dumps({**rec, "validation_status": None, "inherited_status": ["junk"]}))
    assert _st(reg, "g") == "unvalidated"
    assert gates.benchmark_promotion_block(reg, "g")
    with pytest.raises(ValueError):
        gates.downstream_benchmark_status(reg, "g")
    assert vs.inherit("not_applicable", ["junk"]) == "unvalidated"


def test_the_promotion_block_honours_an_inherited_status_for_a_non_neural_child(reg, monkeypatch):
    _log(reg, "kid", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    assert "UNVALIDATED" in gates.benchmark_promotion_block(reg, "kid")


# ------------------------------------------------------------------------------------------------------------------ the retraining search and governance registration (library level)
def test_the_retraining_search_refuses_an_unvalidated_incumbent_in_the_library(reg):
    from src.ml import adaptive_retrain as ar

    with pytest.raises(ar.AdaptiveError, match="UNVALIDATED"):
        ar.search(reg, "lstm_unval", actor="t")
    with pytest.raises(ar.AdaptiveError, match="UNVALIDATED"):
        ar.search(reg, "lstm_unval", actor="t", acknowledge_unvalidated="true")


def test_governance_register_version_refuses_in_the_library_and_the_status_is_in_the_identity(reg, monkeypatch):
    with pytest.raises(gv.GovernanceError, match="UNVALIDATED"):
        gv.register_version(reg, "lstm_unval", actor="t")
    with pytest.raises(gv.GovernanceError):
        gv.register_version(reg, "lstm_unval", actor="t", acknowledge_unvalidated=1)
    monkeypatch.setattr(gv, "identity", lambda registry, eid, lh=None: {"schema": "x", "experiment_id": eid, "settings": {}})
    a = gv.register_version(reg, "lstm_unval", actor="t", acknowledge_unvalidated=True)
    b = gv.register_version(reg, "lstm_rec", actor="t")
    assert a["content"]["validation_status"] == "unvalidated" and b["content"]["validation_status"] == "benchmark_recorded"
    assert a["version_id"] != b["version_id"]                                                         # identical settings, different status: different versions
    assert gv.register_version(reg, "ridge1" if False else "lstm_unval", actor="t", acknowledge_unvalidated=True)["created"] is False


# ------------------------------------------------------------------------------------------------------------------ the sequential evidence routes
SEQ = [("series", {"experiment": "exp_unval"}), ("compare", {"experiment_a": "exp_unval", "experiment_b": "exp_rec"}), ("risk", {"experiment": "exp_unval", "window": 60}),
       ("candidates", {"experiments": ["exp_unval", "exp_rec"]}), ("sprt", {"experiment": "exp_unval"}), ("decay", {"experiment": "exp_unval", "reference_days": 60})]


@pytest.mark.parametrize("route,body", SEQ)
def test_every_sequential_route_refuses_an_unvalidated_experiment_and_labels_the_acknowledged_result(live, route, body):
    from src.webapp.api import ApiError

    body = {**body, "segment": "validation"}
    if route in ("series", "compare", "candidates", "decay"):
        body["bound"] = 0.1
    with pytest.raises(ApiError, match="UNVALIDATED"):
        _post(live, S + route, body)
    with pytest.raises(ApiError):
        _post(live, S + route, {**body, "acknowledge_unvalidated": "true"})
    out = _post(live, S + route, {**body, "acknowledge_unvalidated": True})
    assert out["validation_status"] == "unvalidated" and out["validation"]["exploratory"] is True and out["validation"]["formal_evidence"] is False


def test_a_recorded_experiment_is_not_refused_by_the_sequential_routes(live):
    out = _post(live, S + "series", {"experiment": "exp_rec", "segment": "validation", "bound": 0.1})
    assert out["validation_status"] == "benchmark_recorded" and out["validation"]["exploratory"] is False


# ------------------------------------------------------------------------------------------------------------------ real saved experiments: every GET view labels, every POST refuses
@pytest.fixture(scope="module")
def real(tmp_path_factory):
    from src.utils.config import load_config
    from src.webapp.api import App
    from src.webapp.universe import TickerStore, UniverseBuilder
    from tests.app_roots import isolated_root
    from tests.test_webapp import _default, _fetch

    root = tmp_path_factory.mktemp("r5real")
    old = {k: os.environ.get(k) for k in (ENV, "QUANT_APP_ROOT")}
    prior = gate.ROOT
    os.environ["QUANT_APP_ROOT"] = str(root)
    gate.configure(root)
    warnings.filterwarnings("ignore")
    try:
        config = load_config()
        app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("r5rpx"), fetch=_fetch), default_loader=_default), root=isolated_root(root / "app", config))
        bundle = make_bundle(8, 1250, seed=33, alpha=1.0)
        r = app.research.ml.registry
        os.environ[ENV] = "flag"
        ids = {}
        for name, model in (("ridge", {"kind": "ridge", "params": {"alpha": 10.0}}), ("lstm", {"kind": "lstm", "params": {"epochs": 1}})):
            ids[name] = xp.run_experiment({**BASE, "name": name, "model": model}, bundle=bundle, registry=r, explain=False, robustness=False, final_model=False).id
        os.environ[ENV] = "enforce"
        yield app, ids, bundle
    finally:
        gate.ROOT = prior
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


GET_LABELLED = ["/api/ml/lineage", "/api/ml/promotion-status", "/api/ml/statistical-diagnostics", "/api/ml/trading-diagnostics", "/api/ml/governance", "/api/ml/alpha-diagnostics", "/api/ml/portfolio-diagnostics",
                "/api/ml/delay-report", "/api/ml/plan-readiness", "/api/ml/prospective-readiness", "/api/ml/allocation/readiness", "/api/ml/evidence", "/api/ml/drift", "/api/ml/retraining",
                "/api/ml/uncertainty-monitor", "/api/ml/reports", "/api/ml/forward"]


@pytest.mark.parametrize("path", GET_LABELLED)
def test_every_labelled_get_view_carries_the_status_of_a_real_saved_experiment(real, path):
    app, ids, _ = real
    from src.webapp.api import ApiError

    try:
        out = app.extra_get[path]({"id": ids["lstm"]})
        ridge = app.extra_get[path]({"id": ids["ridge"]})
    except ApiError as exc:                                                                           # a view that needs more than an id (data, a policy) is reported, never silently skipped
        pytest.fail(f"{path}: {exc}")
    assert out["validation_status"] == "unvalidated" and out["validation"]["exploratory"] is True, path
    assert ridge["validation_status"] == "not_applicable", path


def test_promotion_status_names_the_benchmark_block(real):
    app, ids, _ = real
    lstm = app.extra_get["/api/ml/promotion-status"]({"id": ids["lstm"]})
    ridge = app.extra_get["/api/ml/promotion-status"]({"id": ids["ridge"]})
    assert lstm["benchmark"]["promotion_eligible"] is False and "UNVALIDATED" in lstm["benchmark"]["block"] and lstm["benchmark"]["validation_status"] == "unvalidated"
    assert ridge["benchmark"]["promotion_eligible"] is True and ridge["benchmark"]["block"] is None


POST_REFUSED = [("/api/ml/statistical-diagnostics/run", {}), ("/api/ml/multiseed/run", {"seeds": [1, 2]}), ("/api/ml/meta-label", {}), ("/api/ml/report/build", {}), ("/api/ml/allocation/calibration", {}),
                ("/api/ml/retraining/action", {"action": "evaluate"})]


@pytest.mark.parametrize("path,extra", POST_REFUSED)
def test_every_refused_post_surface_refuses_a_real_unvalidated_experiment(real, path, extra):
    app, ids, _ = real
    from src.webapp.api import ApiError

    with pytest.raises(ApiError, match="UNVALIDATED"):
        app.extra_post[path]({"id": ids["lstm"], **extra})
    with pytest.raises(ApiError):
        app.extra_post[path]({"id": ids["lstm"], **extra, "acknowledge_unvalidated": "yes"})


def test_a_child_of_the_real_unvalidated_run_is_unvalidated_for_every_later_view(real, monkeypatch):
    app, ids, bundle = real
    monkeypatch.delenv(ENV, raising=False)
    r = app.research.ml.registry
    kid = xp.rebacktest(r, ids["lstm"], {"name": "kid"}, bundle=bundle).id
    assert _st(r, kid) == "unvalidated"
    assert app.extra_get["/api/ml/evidence"]({"id": kid})["validation_status"] == "unvalidated"
    assert gates.benchmark_promotion_block(r, kid)


# RETIRED (S14.0.27 round 8): a stripped seal on a child of an unvalidated parent no longer reads not_applicable (R8-2: the lineage comes from the registry); replacement in tests/test_s14027_forward_clock_order.py
@pytest.mark.skip(reason="RETIRED: a stripped seal on a child of an unvalidated parent no longer reads not_applicable (R8-2: the lineage comes from the registry); see tests/test_s14027_forward_clock_order.py")
def test_an_edited_sealed_status_record_fails_closed(reg, monkeypatch):
    from pathlib import Path

    from src.ml.registry import seal_ok

    _log(reg, "f", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    p = Path(reg.get_experiment("f")["artifact_dir"]) / "benchmark_status.json"
    rec = json.loads(p.read_text())
    assert seal_ok("f", rec) is True and _st(reg, "f") == "unvalidated"
    forged = {**rec, "validation_status": None, "inherited_status": "benchmark_passed"}
    p.write_text(json.dumps(forged))
    assert seal_ok("f", forged) is False and _st(reg, "f") == "unvalidated"                          # detected: the sealed record no longer verifies
    del forged["seal"]
    p.write_text(json.dumps(forged))
    assert seal_ok("f", forged) is None and _st(reg, "f") == "not_applicable"                         # a stripped seal reads as an unsealed (pre-seal) record: the documented limit of a host-local key
