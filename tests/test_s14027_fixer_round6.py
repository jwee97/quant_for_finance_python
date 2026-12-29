"""S14.0.27 (A-001), round 6 fixer tests (synthetic, isolated roots): unsealed or missing neural status records fail closed, the integrity key never falls back to a guessable one, library parity for
diagnostics / multi-seed / allocation selection / selection tests / forward tracking, the whole-dispatch-table experiment-reader guard, attested fit evidence, the legacy sealing tool."""
from __future__ import annotations

import ast
import inspect
import json
import re
import textwrap
from pathlib import Path

import pytest

from src.benchmarks import validation_status as vs
from src.ml import gates, governance as gv
from src.ml import registry as rg
from src.webapp import status_policy as sp
from tests.test_verify_s14027_r5_surfaces import ENV, _log, _st, isolated, reg  # noqa: F401


def _p(r, eid) -> Path:
    return Path(r.get_experiment(eid)["artifact_dir"]) / "benchmark_status.json"


# ------------------------------------------------------------------------------------------------------------------ R6-1 / R6-2: no seal, no trust (neural kinds only)
def test_an_unsealed_neural_record_reads_unvalidated_whatever_it_says(reg):
    sealed = json.loads(_p(reg, "lstm_rec").read_text())
    for edit in ({"validation_status": None}, {"validation_status": "benchmark_passed"}, {"validation_status": None, "neural_kinds": [], "model_kinds": []}):
        rec = dict(sealed)
        rec.pop("seal")
        _p(reg, "lstm_rec").write_text(json.dumps({**rec, **edit}))
        assert _st(reg, "lstm_rec") == "unvalidated", edit
    rec = json.loads(_p(reg, "lstm_unval").read_text())
    rec.pop("seal")
    rec["validation_status"] = None
    _p(reg, "lstm_unval").write_text(json.dumps(rec))
    assert _st(reg, "lstm_unval") == "unvalidated"


def test_a_deleted_record_of_a_neural_or_ensemble_experiment_reads_unvalidated_but_a_linear_one_is_not_applicable(reg, monkeypatch):
    _log(reg, "lin", "ridge", "enforce", monkeypatch)
    _log(reg, "ens", "model_ensemble", "enforce", monkeypatch)
    for eid in ("lstm_rec", "lstm_unval", "ens", "lin"):
        _p(reg, eid).unlink()
    assert [_st(reg, i) for i in ("lstm_rec", "lstm_unval", "ens", "lin")] == ["unvalidated", "unvalidated", "unvalidated", "not_applicable"]


def test_an_unsealed_linear_record_is_still_not_applicable_and_a_sealed_one_is_untouched(reg, monkeypatch):
    _log(reg, "lin", "ridge", "enforce", monkeypatch)
    assert _st(reg, "lin") == "not_applicable" and _st(reg, "lstm_rec") == "benchmark_recorded"
    rec = json.loads(_p(reg, "lin").read_text())
    rec.pop("seal")
    _p(reg, "lin").write_text(json.dumps(rec))
    assert _st(reg, "lin") == "not_applicable"


def test_every_downstream_consumer_refuses_after_the_record_is_deleted(reg, monkeypatch):
    _p(reg, "lstm_rec").unlink()
    with pytest.raises(ValueError, match="nvalidated|UNVALIDATED"):
        gates.downstream_benchmark_status(reg, "lstm_rec")
    assert gates.benchmark_promotion_block(reg, "lstm_rec")
    monkeypatch.setattr(gv, "identity", lambda registry, eid, lh=None: {"schema": "x", "experiment_id": eid, "settings": {}})
    with pytest.raises(Exception, match="nvalidated|UNVALIDATED"):
        gv.register_version(reg, "lstm_rec", actor="t")
    out = gates.downstream_benchmark_status(reg, "lstm_rec", allow_unvalidated=True)
    assert out["validation_status"] == "unvalidated" and out["promotion_eligible"] is False


def test_approve_deployment_refuses_a_version_whose_experiment_lost_its_record(reg, monkeypatch):
    monkeypatch.setattr(gv, "identity", lambda registry, eid, lh=None: {"schema": "x", "experiment_id": eid, "settings": {}})
    made = gv.register_version(reg, "lstm_rec", actor="t")                                         # registered while sealed (benchmark_recorded)
    _p(reg, "lstm_rec").unlink()
    monkeypatch.setenv("QUANT_LAB_LEDGER_POLICY", "local_dev")
    with pytest.raises(Exception, match="nvalidated|UNVALIDATED|refus"):
        gv.approve_deployment(reg, made["version_id"], actor="t", note="n", stage="production", gate_seqs={})


# ------------------------------------------------------------------------------------------------------------------ the integrity key never falls back to a guessable one for seals
def test_an_unwritable_key_location_gives_no_durable_key_and_the_checkpoint_fallback_stays_available(tmp_path, monkeypatch):
    from src.ml.deep import integrity

    blocker = tmp_path / "afile"
    blocker.write_text("x")
    kp = blocker / "sub" / ".k"                                                                        # a path below a regular file: it can never be created
    monkeypatch.delenv(integrity.ENV, raising=False)
    monkeypatch.setattr(integrity, "key_path", lambda: kp)
    integrity._cache.pop(str(kp), None)
    try:
        assert len(integrity.key()) == 32                                                              # the per-process fallback still serves local checkpoint tags
        with pytest.raises(integrity.KeyUnavailable):
            integrity.durable_key()
        with pytest.raises(integrity.KeyUnavailable):
            integrity.sign_durable(b"x")
        monkeypatch.setenv(integrity.ENV, "ab" * 16)                                                   # an operator-supplied key is durable
        assert integrity.durable_key() == bytes.fromhex("ab" * 16)
    finally:
        integrity._cache.pop(str(kp), None)
        integrity._volatile.discard(str(kp))


def test_a_registry_logged_without_a_durable_key_writes_no_seal_and_reads_unvalidated(tmp_path, monkeypatch):
    from src.ml.deep import integrity

    r = rg.Registry(tmp_path / "reg3")
    monkeypatch.setattr(rg, "status_seal", lambda *a, **k: (_ for _ in ()).throw(integrity.KeyUnavailable("no key")))
    _log(r, "n1", "lstm", "enforce", monkeypatch)
    rec = json.loads(_p(r, "n1").read_text())
    assert "seal" not in rec
    monkeypatch.undo()
    assert _st(r, "n1") == "unvalidated"


def test_seal_verification_without_a_durable_key_is_false_never_true(reg, monkeypatch):
    from src.ml.deep import integrity

    rec = json.loads(_p(reg, "lstm_rec").read_text())
    assert rg.seal_ok("lstm_rec", rec) is True
    monkeypatch.setattr(rg, "status_seal", lambda *a, **k: (_ for _ in ()).throw(integrity.KeyUnavailable("x")))
    assert rg.seal_ok("lstm_rec", rec) is False


# ------------------------------------------------------------------------------------------------------------------ R6-10 / R6-11
def test_the_promotion_clause_fails_closed_for_a_registry_without_the_status_method():
    class Reg:
        def get_experiment(self, _id):
            return {"model_kind": "lstm"}

    msg = gates.benchmark_promotion_block(Reg(), "e")
    assert msg and "lstm" in msg and "ml.forward_return.neural" in msg


def test_the_unvalidated_promotion_refusal_names_the_kind_and_the_status(reg, monkeypatch):
    msg = gates.benchmark_promotion_block(reg, "lstm_unval")
    assert msg and "lstm" in msg and "unvalidated" in msg.lower() and "status" in msg


# ------------------------------------------------------------------------------------------------------------------ R6-9: forward tracker reuses no version unchecked
def test_the_forward_tracker_checks_the_status_on_every_commit_even_with_a_version_cached(reg, monkeypatch):
    from src.ml.monitoring import ForwardTracker

    monkeypatch.setattr(gv, "identity", lambda registry, eid, lh=None: {"schema": "x", "experiment_id": eid, "settings": {}})
    gv.register_version(reg, "lstm_unval", actor="t", acknowledge_unvalidated=True)
    t = object.__new__(ForwardTracker)
    t.registry, t.id, t.acknowledge_unvalidated = reg, "lstm_unval", False
    t._version = {"version_id": "cached"}                                                              # a version cached on the object earlier
    with pytest.raises(Exception, match="nvalidated|UNVALIDATED"):
        t._ledger_version()
    t.acknowledge_unvalidated = True
    assert t._ledger_version() == "cached"
    t.acknowledge_unvalidated = "true"                                                                 # a truthy non-boolean is not an acknowledgement
    with pytest.raises(Exception, match="nvalidated|UNVALIDATED"):
        t._ledger_version()


# ------------------------------------------------------------------------------------------------------------------ R6-6 / R6-7 library parity (refusal happens before any heavy work)
def test_library_functions_refuse_an_unvalidated_experiment_before_computing(reg):
    from src.ml import diagnostics as dx, experiments as xp

    for call in (lambda: dx.run(reg, "lstm_unval", n_boot=50), lambda: dx.multiseed(reg, "lstm_unval", [1, 2, 3]), lambda: xp.compare_saved(reg, "lstm_unval"),
                 lambda: xp.calibration_saved(reg, "lstm_unval", {})):
        with pytest.raises(ValueError, match="UNVALIDATED"):
            call()
    for flag in ("true", 1, [True], "True"):                                                          # not the JSON boolean: still refused
        with pytest.raises(ValueError, match="UNVALIDATED"):
            xp.compare_saved(reg, "lstm_unval", acknowledge_unvalidated=flag)


def test_the_library_signatures_stay_compatible_with_the_repository_studies():
    from src.ml import experiments as xp

    sig = inspect.signature(xp.compare_saved)
    assert list(sig.parameters)[:3] == ["registry", "exp_id", "allocators"] and sig.parameters["acknowledge_unvalidated"].default is False
    assert inspect.signature(xp.calibration_saved).parameters["acknowledge_unvalidated"].default is False


def test_cli_commands_carry_the_acknowledgement_flag():
    text = (Path(__file__).resolve().parents[1] / "src" / "ml" / "cli.py").read_text()
    for cmd in ("ml-diagnostics", "ml-multiseed", "ml-selection-tests"):
        block = text[text.index(f'"{cmd}"'):]
        block = block[:block.index("p.set_defaults(func=")]
        assert "--acknowledge-unvalidated" in block, cmd


# ------------------------------------------------------------------------------------------------------------------ R6-8: selection tests over a study with an unvalidated trial
def _fake_study(monkeypatch, members):
    import pandas as pd
    from src.ml import research_controls as rc, selection as sel

    monkeypatch.setattr(rc, "study_family", lambda registry, sid: [sid])
    monkeypatch.setattr(rc, "_latest", lambda registry, ids: [{"op_key": f"op{i}", "experiment_id": m, "counts": True, "study_id": "s", "state": "done", "kind": "model_choice"} for i, m in enumerate(members)])
    monkeypatch.setattr(sel, "trial_matrix", lambda registry, sid: (pd.DataFrame(), len(members), ["no streams"]))
    return sel


def test_selection_tests_over_a_study_with_an_unvalidated_trial_are_refused_then_labelled(reg, monkeypatch, tmp_path):
    reg2 = rg.Registry(tmp_path / "reg4")
    sel = _fake_study(monkeypatch, ["lstm_unval", "lstm_rec"])
    with pytest.raises(ValueError, match="UNVALIDATED"):
        sel.evaluate_study(reg, "s", persist_rows=False)
    with pytest.raises(ValueError, match="UNVALIDATED"):
        sel.evaluate_study(reg, "s", persist_rows=False, acknowledge_unvalidated="true")
    out = sel.evaluate_study(reg, "s", persist_rows=False, acknowledge_unvalidated=True)
    assert out["exploratory"] is True and out["validation_status"] == "unvalidated" and "EXPLORATORY" in out["statement"]
    assert reg2 is not None


def test_selection_tests_over_validated_trials_are_not_labelled_exploratory(reg, monkeypatch):
    sel = _fake_study(monkeypatch, ["lstm_rec"])
    out = sel.evaluate_study(reg, "s", persist_rows=False)
    assert out["exploratory"] is False and out["validation_status"] == "benchmark_recorded"


def test_the_selection_route_is_classified_native_not_exempt():
    assert sp.ROUTES[("POST", "/api/ml/selection-tests/run")][0] == "native"


# ------------------------------------------------------------------------------------------------------------------ R6-3/4/5: the guard scans the WHOLE dispatch table, transitively, by AST
STORE_CALLS = {"load_run", "_experiment_returns", "benchmark_status_of", "get_experiment", "list_experiments", "experiment_dir"}
REGISTRY_ONLY = {"report"}                                                                         # a generic name: counts only on a receiver that is a registry
STORE_STRINGS = ("returns.parquet", "predictions.parquet", "benchmark_status.json", "report.json")


def _calls_and_strings(src: str):
    tree = ast.parse(textwrap.dedent(src))
    calls, strings, names = set(), set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in REGISTRY_ONLY and not (isinstance(f, ast.Attribute) and "registry" in ast.unparse(f.value)):
                continue
            calls.add(name)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            strings.add(n.value)
        elif isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
    return calls, strings, names


def reaches_experiment_store(fn, depth: int = 5, seen: set | None = None) -> bool:
    """AST/transitive: the handler, the ``self`` methods and module functions it calls, and the callables closed over, reach a call that reads a saved experiment (independent of any route prefix)."""
    seen = set() if seen is None else seen
    f = inspect.unwrap(fn)
    if id(f) in seen or depth < 0:
        return False
    seen.add(id(f))
    try:
        src = inspect.getsource(f)
    except (OSError, TypeError):
        return False
    calls, strings, _ = _calls_and_strings(src)
    if calls & (STORE_CALLS | REGISTRY_ONLY) or any(s in x for s in STORE_STRINGS for x in strings) or (("experiments" in strings) and "root" in src):
        return True
    owner = getattr(f, "__self__", None)
    nxt = []
    for name in calls:
        if owner is not None and hasattr(owner, name) and inspect.ismethod(getattr(owner, name)):
            nxt.append(getattr(owner, name))
        g = getattr(inspect.getmodule(f), name, None)
        if inspect.isfunction(g):
            nxt.append(g)
    for cell in getattr(f, "__closure__", None) or ():
        try:
            c = cell.cell_contents
        except ValueError:
            continue
        if inspect.isfunction(c) or inspect.ismethod(c):
            nxt.append(c)
    return any(reaches_experiment_store(g, depth - 1, seen) for g in nxt)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    import warnings

    from src.utils.config import load_config
    from src.webapp.api import App
    from src.webapp.universe import TickerStore, UniverseBuilder
    from tests.app_roots import isolated_root
    from tests.test_webapp import _default, _fetch

    warnings.filterwarnings("ignore")
    config = load_config()
    root = tmp_path_factory.mktemp("r6app")
    return App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("r6px"), fetch=_fetch), default_loader=_default), root=isolated_root(root / "app", config))


def _readers(app) -> list:
    out = []
    for method, table in (("GET", app.extra_get), ("POST", app.extra_post)):
        for path, fn in table.items():
            if reaches_experiment_store(fn):
                out.append((method, path))
    return sorted(out)


# routes that reach the experiment store but are decided elsewhere: every one needs a reason (nothing here is silent)
READERS_DECIDED_ELSEWHERE = {}


def test_every_route_in_the_whole_dispatch_table_that_reaches_the_experiment_store_has_a_status_decision(app):
    undecided = [r for r in _readers(app) if r not in sp.ROUTES and r not in READERS_DECIDED_ELSEWHERE]
    assert undecided == [], "classify these in webapp/status_policy.ROUTES (refuse / label / native / exempt with a reason)"


def test_the_scan_is_not_vacuous_and_finds_the_outside_routes(app):
    found = _readers(app)
    assert ("POST", "/api/regimes/bayes/bocpd") in found and ("POST", "/api/datacontracts/adapt") in found and ("POST", "/api/ml/rebacktest") in found


def test_a_planted_route_outside_every_prefix_that_reads_an_experiment_is_caught(app):
    class Planted:
        def __init__(self, registry):
            self.registry = registry

        def helper(self, i):
            return self.registry.get_experiment(i)

        def handler(self, body):
            return self.helper(body["x"])

    fake = Planted(app.research.ml.registry)
    assert reaches_experiment_store(fake.handler)
    app.extra_post["/api/zzz/planted"] = fake.handler
    try:
        assert ("POST", "/api/zzz/planted") in _readers(app)
        assert [r for r in _readers(app) if r not in sp.ROUTES] == [("POST", "/api/zzz/planted")]
    finally:
        del app.extra_post["/api/zzz/planted"]


def test_a_planted_closure_wrapped_route_is_caught(app):
    registry_ = app.research.ml.registry

    def make():
        def inner(body):
            return registry_.report(body["id"])

        def outer(body):
            return inner(body)

        return outer

    assert reaches_experiment_store(make())


def test_a_route_with_no_experiment_access_is_not_flagged(app):
    def handler(body):
        return {"ok": True}

    assert not reaches_experiment_store(handler)


def test_the_outside_routes_are_wrapped_with_the_right_rule(app):
    for n in ("bocpd", "hmm", "hierarchical", "switching", "smc", "breaks", "policy"):
        assert getattr(app.extra_post[f"/api/regimes/bayes/{n}"], "status_rule", None) == "refuse", n
    assert getattr(app.extra_post["/api/datacontracts/adapt"], "status_rule", None) == "label"


def test_the_label_condition_applies_only_to_the_experiment_source():
    assert sp._ids_of({"source": "experiment", "id": "e1"}, ("id@source=experiment",)) == ["e1"]
    assert sp._ids_of({"source": "signal", "id": "e1"}, ("id@source=experiment",)) == []


# ------------------------------------------------------------------------------------------------------------------ fit evidence is attested, not merely well-formed
def test_a_hand_written_fit_evidence_is_not_attested_and_a_real_training_result_is():
    import types

    forged = {"n_models": 3, "folds_fitted": 3, "digest": "abc", "run_id": "deadbeef"}
    assert rg.fit_evidence_valid(forged) and not rg.fit_evidence_attested(forged)
    assert not rg.fit_evidence_attested({"n_models": 3, "folds_fitted": 3, "digest": "abc"})

    TrainResult = type("TrainResult", (), {})
    t = TrainResult()
    t.folds, t.models = [{"skipped": False, "train_rows_hash": "a"}], [object()]
    ev = rg.fit_evidence_of(t)
    assert rg.fit_evidence_attested(ev)
    assert not rg.fit_evidence_attested({**ev, "digest": "other"})
    stub = types.SimpleNamespace(folds=t.folds, models=t.models)
    assert not rg.fit_evidence_attested(rg.fit_evidence_of(stub))                                      # a stub that is not a TrainResult is never registered


def test_a_retrained_claim_with_unattested_evidence_still_inherits_the_parent_status(reg, monkeypatch):
    cfg = {"name": "c", "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": "ridge", "params": {}}, "signal": {"method": "rank"}}
    monkeypatch.setenv(ENV, "enforce")
    reg.log_experiment("c", cfg, "h", "k", 0, parent_id="lstm_unval", retrained=True, fit_evidence={"n_models": 3, "folds_fitted": 3, "digest": "abc", "run_id": "x"})
    assert _st(reg, "c") == "unvalidated"


# ------------------------------------------------------------------------------------------------------------------ the one-off legacy sealing tool
def _script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("seal_legacy_status", Path(__file__).resolve().parents[1] / "scripts" / "seal_legacy_status.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_sealing_tool_is_a_dry_run_by_default_and_never_upgrades(reg, monkeypatch, tmp_path):
    mod = _script()
    rec = json.loads(_p(reg, "lstm_rec").read_text())
    rec.pop("seal")
    _p(reg, "lstm_rec").write_text(json.dumps(rec))                                                    # a legacy unsealed record (enforce gate, no inherited status)
    _p(reg, "lstm_unval").unlink()                                                                     # and a missing one
    assert _st(reg, "lstm_rec") == "unvalidated"
    items = mod.plan(reg, tmp_path)
    acts = {i["id"]: i["action"] for i in items}
    assert acts == {"lstm_rec": "seal_unvalidated", "lstm_unval": "seal_unvalidated"}                  # no ladder at the root: no evidence, so nothing is upgraded
    assert mod.main(["--registry", str(reg.root)]) == 0 and _st(reg, "lstm_rec") == "unvalidated"       # dry run wrote nothing
    assert mod.apply(items, reg, seal_unvalidated=False) == 0
    assert mod.apply(items, reg, seal_unvalidated=True) == 2
    assert _st(reg, "lstm_rec") == "unvalidated" and _st(reg, "lstm_unval") == "unvalidated"
    assert rg.seal_ok("lstm_rec", json.loads(_p(reg, "lstm_rec").read_text())) is True


def test_the_sealing_tool_seals_as_is_only_with_a_recorded_ladder(reg, monkeypatch, tmp_path):
    mod = _script()
    from src.mllab import gate

    rec = json.loads(_p(reg, "lstm_rec").read_text())
    rec.pop("seal")
    _p(reg, "lstm_rec").write_text(json.dumps(rec))
    monkeypatch.setattr(gate, "find", lambda root, horizon, identity=None, models_required=(): {"horizon": horizon})
    items = [i for i in mod.plan(reg, tmp_path) if i["id"] == "lstm_rec"]
    assert items[0]["action"] == "seal_as_is"
    assert mod.apply(items, reg, seal_unvalidated=False) == 1
    assert _st(reg, "lstm_rec") == "benchmark_recorded"                                                # sealed with its current (enforce, ladder-evidenced) content
    assert _p(reg, "lstm_rec").with_name("benchmark_status.json.pre_seal").exists()


# ------------------------------------------------------------------------------------------------------------------ replacements of two retired premises
def test_the_ml_leaderboard_ranks_a_recordless_neural_run_as_unvalidated(tmp_path, monkeypatch):
    r = rg.Registry(tmp_path / "r")
    _log(r, "unval", "lstm", "flag", monkeypatch, sharpe=9.0)
    _log(r, "rec", "lstm", "enforce", monkeypatch, sharpe=2.0)
    _log(r, "plain", "ridge", "flag", monkeypatch, sharpe=1.0)
    _log(r, "leg", "lstm", "enforce", monkeypatch, sharpe=6.0)
    _p(r, "leg").unlink()
    rows = r.leaderboard("validation.sharpe", 10)
    assert [x["id"] for x in rows] == ["plain", "rec", "unval", "leg"] and [x["validation_status"] for x in rows] == ["not_applicable", "benchmark_recorded", "unvalidated", "unvalidated"]
    assert [x["id"] for x in r.leaderboard("validation.sharpe", 2)] == ["plain", "rec"]


def test_a_retrained_claim_needs_attested_fit_evidence(reg, monkeypatch):
    cfg = {"name": "ev", "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": "lstm", "params": {}}, "signal": {"method": "rank"}}
    monkeypatch.setenv(ENV, "enforce")
    for bad in ({}, {"n_models": 0, "folds_fitted": 0, "digest": ""}, {"n_models": 3, "folds_fitted": 3}, "yes", {"n_models": 3, "folds_fitted": 3, "digest": "abc"}):
        reg.log_experiment("ev", cfg, "h", "k", 0, parent_id="lstm_unval", retrained=True, fit_evidence=bad)
        assert _st(reg, "ev") == "unvalidated", bad
    T = type("TrainResult", (), {})
    t = T()
    t.folds, t.models = [{"skipped": False, "train_rows_hash": "a"}], [object()]
    reg.log_experiment("ev", cfg, "h", "k", 0, parent_id="lstm_unval", retrained=True, fit_evidence=rg.fit_evidence_of(t))
    assert _st(reg, "ev") == "benchmark_recorded"                                                     # a genuine fit of this process under the enforce gate
