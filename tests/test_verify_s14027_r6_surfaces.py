"""INDEPENDENT re-verification (round 6) of S14.0.27 vs amended A-001 (docs/spec_amendments.md): the round-5 status policy table and the sealed status record attacked again. Controls pass today. Pins are strict
xfail: each fails under --runxfail for the stated reason and must flip by decorator removal only. Synthetic data only; isolated roots (nothing is written to the repository); no protected holdout."""
from __future__ import annotations

import inspect
import json
import re
import warnings
from pathlib import Path

import pytest

from src.benchmarks import validation_status as vs
from src.ml import gates
from src.ml.registry import Registry
from src.webapp import status_policy as sp
from tests.test_verify_s14027_r5_surfaces import ENV, REPO, _log, _post, _refused_or_labelled, _st, isolated, live, reg, trained  # noqa: F401


def _rec_path(r, eid) -> Path:
    return Path(r.get_experiment(eid)["artifact_dir"]) / "benchmark_status.json"


# ------------------------------------------------------------------------------------------------------------------ seal: controls
def test_control_an_edited_sealed_record_fails_closed(reg, monkeypatch):
    p = _rec_path(reg, "lstm_unval")
    rec = json.loads(p.read_text())
    p.write_text(json.dumps({**rec, "validation_status": None}))                                     # seal kept, status edited
    assert _st(reg, "lstm_unval") == "unvalidated"


def test_control_a_sealed_record_replayed_onto_another_experiment_id_fails_closed(reg, monkeypatch):
    _log(reg, "other", "lstm", "flag", monkeypatch)
    donor = json.loads(_rec_path(reg, "lstm_rec").read_text())                                        # a genuine sealed benchmark_recorded record
    _rec_path(reg, "other").write_text(json.dumps(donor))
    assert _st(reg, "other") == "unvalidated"                                                         # the seal binds the experiment id


def test_control_a_null_or_empty_or_wrong_type_seal_fails_closed(reg):
    p = _rec_path(reg, "lstm_unval")
    rec = json.loads(p.read_text())
    for seal in (None, "", 0, [], {}, "00"):
        p.write_text(json.dumps({**rec, "validation_status": None, "seal": seal}))
        assert _st(reg, "lstm_unval") == "unvalidated", seal


def test_control_the_host_key_is_not_in_any_response_label_or_registry_row(reg):
    from src.ml.deep import integrity

    k = integrity.key().hex()
    blob = json.dumps(reg.get_experiment("lstm_unval"), default=str) + json.dumps(reg.leaderboard(), default=str) + _rec_path(reg, "lstm_unval").read_text()
    assert k not in blob


# ------------------------------------------------------------------------------------------------------------------ seal: pins
@pytest.mark.xfail(strict=True, reason="PIN R6-1: the seal is verified only when present (registry.seal_ok returns None for a record with no `seal`, which benchmark_status_of reads 'as before'). Deleting the `seal` field and clearing "
                   "`validation_status` of an UNVALIDATED neural experiment's benchmark_status.json (a plain file edit, no host key needed) makes it read `benchmark_recorded`: the unvalidated label is laundered by two JSON edits. A "
                   "record written by this code always has a seal, so a sealed-era record without one must fail closed (a seal-presence marker kept outside the file, e.g. in the registry database)")
def test_pin_deleting_the_seal_field_and_clearing_the_status_does_not_launder(reg):
    p = _rec_path(reg, "lstm_unval")
    rec = json.loads(p.read_text())
    rec.pop("seal")
    rec["validation_status"] = None
    p.write_text(json.dumps(rec))
    assert _st(reg, "lstm_unval") == "unvalidated", _st(reg, "lstm_unval")


@pytest.mark.xfail(strict=True, reason="PIN R6-2: deleting benchmark_status.json of an UNVALIDATED neural experiment turns it into `unknown/legacy` (rank 2), which gates.downstream_benchmark_status and governance.approve_deployment do not refuse "
                   "(only rank 3 is refused): one file deletion (no key) removes the refusal for deployment approval, strategy-version registration and every `refuse` route. The registry database knows the experiment was logged "
                   "after records existed; a missing record of such a row must read unvalidated, not legacy")
def test_pin_deleting_the_status_file_of_an_unvalidated_experiment_does_not_launder(reg):
    _rec_path(reg, "lstm_unval").unlink()
    assert vs.rank(_st(reg, "lstm_unval")) == vs.UNKNOWN_RANK, _st(reg, "lstm_unval")


@pytest.mark.xfail(strict=True, reason="PIN R6-2b: same root as R6-2, observed at the refusal point: after the status file of an UNVALIDATED experiment is deleted, gates.downstream_benchmark_status (the check behind every `label` / native route) "
                   "returns a label instead of refusing")
def test_pin_downstream_refuses_after_the_status_file_is_deleted(reg):
    _rec_path(reg, "lstm_unval").unlink()
    with pytest.raises(ValueError):
        gates.downstream_benchmark_status(reg, "lstm_unval")


# ------------------------------------------------------------------------------------------------------------------ status policy table: controls
def _ack_routes():
    return [(m, p) for (m, p), (rule, _k) in sp.ROUTES.items() if rule == "refuse"]


def test_control_every_refuse_route_refuses_a_non_boolean_acknowledgement_and_a_missing_one(live):
    from src.webapp.api import ApiError

    for method, path in _ack_routes():
        for ack in (None, "true", "True", "yes", 1, [], {}, [True]):
            key = next(k for k in sp.ROUTES[(method, path)][1])
            body = {key: ["exp_unval", "exp_rec"] if key == "experiments" else "exp_unval", "segment": "validation", "bound": 0.1}
            if ack is not None:
                body["acknowledge_unvalidated"] = ack
            with pytest.raises((ApiError, ValueError)) as e:
                live.extra_post[path](body)
            assert "nvalidated" in str(e.value) or "must be true or false" in str(e.value), (path, ack, str(e.value)[:120])


def test_control_a_nested_or_misspelled_acknowledgement_is_not_one(live):
    from src.webapp.api import ApiError

    for path in ("/api/evidence/sequential/series", "/api/ml/meta-label"):
        for body in ({"experiment": "exp_unval", "id": "exp_unval", "params": {"acknowledge_unvalidated": True}}, {"experiment": "exp_unval", "id": "exp_unval", "Acknowledge_Unvalidated": True},
                     {"experiment": "exp_unval", "id": "exp_unval", "acknowledge_unvalidated ": True}):
            with pytest.raises((ApiError, ValueError)):
                live.extra_post[path]({**body, "segment": "validation", "bound": 0.1})


def test_control_the_server_rejects_duplicate_json_keys_in_a_body():
    from src.webapp import server

    with pytest.raises(Exception):
        json.loads('{"acknowledge_unvalidated": false, "acknowledge_unvalidated": true}', object_pairs_hook=server._refuse_duplicate_keys)


def test_control_an_id_with_a_trailing_newline_or_space_is_not_a_way_around_the_wrapper(live):
    from src.webapp.api import ApiError

    for ident in ("exp_unval\n", " exp_unval", "exp_unval ", "exp_unval\x00"):
        try:
            out = live.extra_post["/api/ml/meta-label"]({"id": ident})
        except (ApiError, ValueError, KeyError) as e:
            assert "valid identifier" in str(e) or "nknown" in str(e) or "UNVALIDATED" in str(e), (ident, str(e)[:100])
        else:
            pytest.fail(f"{ident!r} produced {str(out)[:100]}")


def test_control_label_routes_carry_the_status_of_a_real_unvalidated_experiment(live):
    out = live.extra_get["/api/ml/lineage"]({"id": "exp_unval"})
    assert out["validation_status"] == "unvalidated"


# ------------------------------------------------------------------------------------------------------------------ status policy table: coverage of routes outside the four prefixes
_TOKENS = ('registry.root / "experiments"', "_experiment_returns", "registry.report(", "registry.get_experiment(", "returns.parquet", "ml.registry.report", "list_experiments(")


def _helper_source(fn, depth=3) -> str:
    f = inspect.unwrap(fn)
    try:
        src = inspect.getsource(f)
    except (OSError, TypeError):
        return ""
    if depth:                                                                                           # a handler wrapped in a closure (datacontracts_api.guard): read the wrapped callable too
        for cell in getattr(f, "__closure__", None) or ():
            try:
                inner = cell.cell_contents
            except ValueError:
                continue
            if callable(inner) and (inspect.isfunction(inner) or inspect.ismethod(inner)) and inner is not f:
                src += _helper_source(inner, depth - 1)
    owner = getattr(f, "__self__", None)
    if depth and owner is not None:
        for name in set(re.findall(r"self\.(_?\w+)\(", src)):
            m = getattr(owner, name, None)
            if m is not None and inspect.ismethod(m):
                src += _helper_source(m, depth - 1)
    return src


def _experiment_readers(app) -> list:
    out = []
    for method, table in (("GET", app.extra_get), ("POST", app.extra_post)):
        for path, fn in table.items():
            if path.startswith(sp.PREFIXES) or (method, path) in sp.ROUTES:
                continue
            if any(t in _helper_source(fn) for t in _TOKENS):
                out.append((method, path))
    return sorted(out)


@pytest.mark.xfail(strict=True, reason="PIN R6-3: the route guard enumerates only routes under /api/ml/, /api/research/, /api/evidence/ and /api/mllab/ (status_policy.PREFIXES). A route anywhere else that reads a saved experiment is outside the table, so "
                   "the 'a new route cannot ship without a decision' guarantee does not cover it: today POST /api/regimes/bayes/{bocpd,hmm,hierarchical,switching,smc,breaks,policy,...} (regimes_api._series -> _experiment_returns "
                   "reads returns.parquet of any experiment) and POST /api/datacontracts/adapt (source=experiment: registry.report) read an experiment with no classification, no refusal and no label. The guard must scan the whole "
                   "dispatch table (or the table must classify every route that reaches the experiment store)")
def test_pin_no_route_outside_the_guarded_prefixes_reads_an_experiment_without_a_decision(live):
    assert _experiment_readers(live) == []


def test_control_the_scan_finds_the_known_outside_readers_so_the_pin_is_not_vacuous(live):
    found = _experiment_readers(live)
    assert ("POST", "/api/regimes/bayes/bocpd") in found and ("POST", "/api/datacontracts/adapt") in found, found


@pytest.mark.xfail(strict=True, reason="PIN R6-4: POST /api/regimes/bayes/bocpd {experiment: <UNVALIDATED>} analyses the saved returns of an unvalidated experiment (a regime hand-off) and returns no validation_status, no refusal and no "
                   "exploratory label (regimes_api._experiment_returns never consults the status)")
def test_pin_a_regime_analysis_of_an_unvalidated_experiment_is_refused_or_labelled(live):
    assert _refused_or_labelled(lambda: _post(live, "/api/regimes/bayes/bocpd", {"experiment": "exp_unval", "segment": "validation"}))


@pytest.mark.xfail(strict=True, reason="PIN R6-5: POST /api/datacontracts/adapt {source: experiment, id: <UNVALIDATED>} builds the research-contract manifest / ModelArtifact of an unvalidated experiment with no validation_status "
                   "(a contract that downstream consumers read as the experiment's identity): the status must travel with it")
def test_pin_the_contract_adapter_of_an_unvalidated_experiment_carries_the_status(live):
    d = Path(live.research.ml.registry.get_experiment("exp_unval")["artifact_dir"]) / "report.json"
    rep = json.loads(d.read_text())
    d.write_text(json.dumps({**rep, "id": "exp_unval", "config_hash": "habc", "dataset_key": "k", "created": "2020-01-01 00:00:00"}))      # the minimal fixture report lacks the identity fields a real report carries
    out = _post(live, "/api/datacontracts/adapt", {"source": "experiment", "id": "exp_unval"})
    assert "unvalidated" in json.dumps(out, default=str).lower()


# ------------------------------------------------------------------------------------------------------------------ CLI / library parity with HTTP
@pytest.mark.xfail(strict=True, reason="PIN R6-6: POST /api/ml/statistical-diagnostics/run and /api/ml/multiseed/run REFUSE an UNVALIDATED experiment (status table: refuse), but the library functions the CLI commands `ml-diagnostics` and "
                   "`ml-multiseed` call (src.ml.diagnostics.run / multiseed) never consult the status: the same request over the CLI computes and STORES the diagnostics (formal evidence) with no refusal and no label")
def test_pin_library_diagnostics_refuse_an_unvalidated_experiment_like_http(trained):
    from src.ml import diagnostics as dx

    r, lid, _ = trained
    assert _st(r, lid) == "unvalidated"                                                                # a REAL one-epoch LSTM trained under the flag gate
    try:
        out = dx.run(r, lid, actor="r6", n_boot=50, seed=0)
    except Exception as e:
        assert "nvalidated" in str(e), str(e)[:200]
        return
    assert "unvalidated" in json.dumps(out, default=str).lower(), "diagnostics computed and stored with no refusal and no label"


@pytest.mark.xfail(strict=True, reason="PIN R6-7: POST /api/ml/allocation/calibration REFUSES an unvalidated experiment, but ml.experiments.calibration_saved / compare_saved (called by scripts/nvda_mu_allocation_study.py and "
                   "scripts/allocator_robustness_study.py, the repository's own studies) read the saved run and publish a selection (`select_on`) with no refusal and no label")
def test_pin_library_allocation_selection_refuses_an_unvalidated_run_like_http(trained):
    from src.ml import experiments as xp

    r, lid, _ = trained
    assert _st(r, lid) == "unvalidated"
    try:
        out = xp.compare_saved(r, lid)
    except Exception as e:
        assert "nvalidated" in str(e), str(e)[:200]
        return
    assert "unvalidated" in json.dumps(out, default=str).lower()


# ------------------------------------------------------------------------------------------------------------------ exempt reasons: are they true?
_STUDY_TOKENS = ("evaluate_study(", "trial_matrix(", "sel.evaluate_study")


def _exempt_routes_reaching_study_evidence(app) -> list:
    out = []
    for (method, path), (rule, _arg) in sp.ROUTES.items():
        if rule != "exempt":
            continue
        fn = (app.extra_get if method == "GET" else app.extra_post)[path]
        if any(t in _helper_source(fn) for t in _STUDY_TOKENS):
            out.append((method, path))
    return sorted(out)


@pytest.mark.xfail(strict=True, reason="PIN R6-8: POST /api/ml/selection-tests/run is `exempt` with the reason 'trains fresh from a configuration ... or edits metadata', which is false: it applies the formal selection-bias procedures (deflated "
                   "Sharpe, PBO, Reality Check, SPA, FDR) to the RECORDED trial return streams of a study (ml.selection.evaluate_study -> trial_matrix), and persists the result as selection evidence. A study's trials include "
                   "opted-down (unvalidated) networks, the trial record carries no validation status, and the evidence is neither refused nor labelled. (Excluding the trial would understate the search; the evidence must be labelled "
                   "with the weakest status among its trials.)")
def test_pin_no_exempt_route_applies_formal_selection_procedures_to_recorded_trials(live):
    assert _exempt_routes_reaching_study_evidence(live) == []


def test_control_the_exempt_scan_sees_the_selection_route_so_the_pin_is_not_vacuous(live):
    assert ("POST", "/api/ml/selection-tests/run") in _exempt_routes_reaching_study_evidence(live)


# ------------------------------------------------------------------------------------------------------------------ native routes: each is refused for an unvalidated experiment, dynamically
@pytest.mark.parametrize("path,body", [
    ("/api/ml/rebacktest", {"id": "exp_unval"}),
    ("/api/ml/allocation/compare", {"id": "exp_unval"}),
    ("/api/ml/strategy/controls", {"id": "exp_unval"}),
    ("/api/ml/champion/register", {"champion": "exp_unval", "challenger": "exp_rec", "universe_version": "u1", "horizon": 5, "looks": [10, 20], "actor": "t"}),
    ("/api/ml/champion/register", {"champion": "exp_rec", "challenger": "exp_unval", "universe_version": "u1", "horizon": 5, "looks": [10, 20], "actor": "t"}),
    ("/api/ml/select", {"experiments": ["exp_unval"]}),
    ("/api/ml/combine", {"ids": ["exp_rec", "exp_unval"], "methods": ["equal"]}),
    ("/api/ml/forward/step", {"id": "exp_unval"}),
    ("/api/ml/governance/version", {"id": "exp_unval", "actor": "t"}),
    ("/api/research/artifact/save", {"new_session": "r6", "experiment": "exp_unval"}),
])
def test_control_native_routes_refuse_or_label_an_unvalidated_experiment(live, path, body):
    assert _refused_or_labelled(lambda: _post(live, path, body)), (path, body)


@pytest.mark.parametrize("path,body", [
    ("/api/ml/rebacktest", {"id": "exp_unval", "acknowledge_unvalidated": "true"}),
    ("/api/ml/allocation/compare", {"id": "exp_unval", "acknowledge_unvalidated": 1}),
    ("/api/ml/champion/register", {"champion": "exp_unval", "challenger": "exp_rec", "universe_version": "u1", "horizon": 5, "looks": [10, 20], "actor": "t", "acknowledge_unvalidated": "true"}),
    ("/api/ml/select", {"experiments": ["exp_unval"], "acknowledge_unvalidated": [True]}),
    ("/api/ml/combine", {"ids": ["exp_rec", "exp_unval"], "methods": ["equal"], "acknowledge_unvalidated": "yes"}),
    ("/api/ml/forward/step", {"id": "exp_unval", "acknowledge_unvalidated": 1}),
    ("/api/ml/governance/version", {"id": "exp_unval", "actor": "t", "acknowledge_unvalidated": "true"}),
])
def test_control_native_routes_do_not_accept_a_truthy_non_boolean_acknowledgement(live, path, body):
    from src.webapp.api import ApiError

    with pytest.raises((ApiError, ValueError)):
        _post(live, path, body)


# ------------------------------------------------------------------------------------------------------------------ an earlier acknowledged (or pre-change) version is reused without a new check
@pytest.mark.xfail(strict=True, reason="PIN R6-9: monitoring.ForwardTracker._ledger_version uses `governance.current_version(...) or register_version(..., acknowledge_unvalidated=...)`: when ANY version of the experiment already exists "
                   "(registered by an earlier acknowledged exploratory run, or before this change under the old identity that carried no status) the tracker commits to the immutable prospective ledger without "
                   "consulting the status or the acknowledgement. The HTTP route and the CLI refuse before reaching it, the library class does not (the ledger is the record a promotion reads)")
def test_pin_the_forward_tracker_does_not_reuse_an_existing_version_of_an_unvalidated_experiment_without_acknowledgement(reg, monkeypatch):
    from src.ml import governance as gv
    from src.ml.monitoring import ForwardTracker

    monkeypatch.setattr(gv, "identity", lambda registry, eid, lh=None: {"schema": "x", "experiment_id": eid, "settings": {}})
    gv.register_version(reg, "lstm_unval", actor="t", acknowledge_unvalidated=True)                    # an earlier exploratory registration
    t = object.__new__(ForwardTracker)
    t.registry, t.id, t._version, t.acknowledge_unvalidated = reg, "lstm_unval", None, False
    with pytest.raises(Exception) as e:
        t._ledger_version()
    assert "nvalidated" in str(e.value) or "UNVALIDATED" in str(e.value)


# ------------------------------------------------------------------------------------------------------------------ promotion clause: round-4/5 defence-in-depth call broke two older tests
@pytest.mark.xfail(strict=True, reason="PIN R6-10: gates.benchmark_promotion_block calls `registry.benchmark_status_of(exp)` before the model-kind clause. A registry object that serves get_experiment but not that method (the duck type the "
                   "function was written and tested against) now raises AttributeError instead of returning the kind-based refusal. An exception is not an eligibility decision: the status read must fail closed to the kind clause "
                   "(or to a refusal), never turn a refusable neural kind into a crash. tests/test_benchmark_policy.py::test_the_promotion_clause_blocks_a_neural_model_kind_and_leaves_linear_kinds_alone is red for this reason")
def test_pin_the_promotion_clause_survives_a_registry_without_benchmark_status_of():
    class Reg:
        def __init__(self, kind):
            self.kind = kind

        def get_experiment(self, _id):
            return {"model_kind": self.kind}

    msg = gates.benchmark_promotion_block(Reg("lstm"), "e1")
    assert msg and "ml.forward_return.neural" in msg
    assert gates.benchmark_promotion_block(Reg("ridge"), "e1") is None


@pytest.mark.xfail(strict=True, reason="PIN R6-11: for a real Registry the UNVALIDATED short-circuit in benchmark_promotion_block returns before the kind clause, so the refusal no longer names the neural kinds (the ensemble member 'lstm'): "
                   "an auditor reading the promotion refusal cannot see which architecture it concerns. tests/test_benchmark_policy.py::test_a_logged_ensemble_records_its_members_and_promotion_refuses_a_neural_member is red for this reason")
def test_pin_the_unvalidated_promotion_refusal_still_names_the_neural_kind(reg, monkeypatch):
    _log(reg, "u1", "lstm", "flag", monkeypatch)
    msg = gates.benchmark_promotion_block(reg, "u1")
    assert msg and "lstm" in msg, msg                                                                   # the id is u1: the kind must come from the clause
