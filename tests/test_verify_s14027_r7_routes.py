"""INDEPENDENT re-verification (round 7) of S14.0.27 vs amended A-001, HTTP layer: hostile `acknowledge_unvalidated` values and key spellings on EVERY `refuse` route and on the native routes that take it, id shapes that the status wrapper
reads differently from the handler, label stickiness through the research save / compare / export chain, an unreadable status record at route level, and the ops model registry's promotion check. Controls pass today. Pins are strict
xfail: each fails today for the stated reason and must flip by decorator removal only. Synthetic data only; isolated roots; no protected holdout; nothing is trained."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from src.webapp import status_policy as sp
from src.webapp.api import ApiError
from tests.test_verify_s14027_r5_surfaces import ENV, _log, _post, isolated, live, reg  # noqa: F401

REFUSE = sorted((m, p, keys) for (m, p), (rule, keys) in sp.ROUTES.items() if rule == "refuse")


def _body(keys, ack=None, ack_key="acknowledge_unvalidated"):
    b = {k: ("exp_unval" if k not in ("experiments",) else ["exp_unval"]) for k in keys}
    if ack is not None:
        b[ack_key] = ack
    return b


def _outcome(live, path, body):
    """``('refused', message)`` for an ApiError / ValueError that names UNVALIDATED, ``('error', message)`` for any other error, ``('ok', output)`` for a reply."""
    try:
        out = _post(live, path, body)
    except (ApiError, ValueError, RuntimeError) as exc:
        return ("refused" if "unvalidated" in str(exc).lower() else "error"), str(exc)
    return "ok", out


def test_control_the_refuse_table_is_not_empty_and_the_routes_are_registered(live):
    assert len(REFUSE) >= 19
    assert all(p in live.extra_post for _, p, _ in REFUSE)


# ------------------------------------------------------------------------------------------------------------------ hostile acknowledge values on every refuse route
HOSTILE = ["true", "True", " true", "yes", "1", 1, 1.0, 2, -1, [True], [1], {"v": True}, {"acknowledge_unvalidated": True}, [[True]], "\u0074rue", None, 0, False, [], {}, ""]


@pytest.mark.parametrize("method,path,keys", REFUSE)
def test_control_no_hostile_acknowledge_value_unlocks_any_refuse_route(live, method, path, keys):
    for v in HOSTILE:
        kind, msg = _outcome(live, path, _body(keys, v))
        assert kind == "refused", (path, repr(v), kind, str(msg)[:160])


@pytest.mark.parametrize("method,path,keys", REFUSE)
def test_control_acknowledge_key_spelling_variants_do_not_unlock_any_refuse_route(live, method, path, keys):
    for k in ("Acknowledge_Unvalidated", "acknowledge-unvalidated", "acknowledgeUnvalidated", "ACKNOWLEDGE_UNVALIDATED", " acknowledge_unvalidated", "acknowledge_unvalidated ", "acknowledge_unvalidated\u200b", "acknowledge"):
        kind, msg = _outcome(live, path, _body(keys, True, k))
        assert kind == "refused", (path, k, kind, str(msg)[:160])


@pytest.mark.parametrize("method,path,keys", REFUSE)
def test_control_the_literal_true_is_the_only_unlock_and_the_reply_is_then_labelled_exploratory(live, method, path, keys):
    kind, out = _outcome(live, path, _body(keys, True))
    assert kind != "refused", (path, str(out)[:200])                                           # the literal True unlocks the gate
    if kind == "ok":
        s = json.dumps(out, default=str).lower()
        assert "unvalidated" in s and ("exploratory" in s or "validation_status" in s), path


NATIVE = [
    ("/api/ml/rebacktest", {"id": "exp_unval"}), ("/api/ml/allocation/compare", {"id": "exp_unval"}), ("/api/ml/strategy/controls", {"id": "exp_unval"}),
    ("/api/ml/champion/register", {"champion": "exp_unval", "challenger": "exp_rec", "universe_version": "u1", "horizon": 5, "looks": [10, 20], "actor": "t"}),
    ("/api/ml/select", {"experiments": ["exp_unval"]}), ("/api/ml/combine", {"ids": ["exp_rec", "exp_unval"], "methods": ["equal"]}), ("/api/ml/forward/step", {"id": "exp_unval"}),
    ("/api/ml/governance/version", {"id": "exp_unval", "actor": "t"}), ("/api/research/artifact/save", {"new_session": "r7h", "experiment": "exp_unval"}),
    ("/api/ml/selection-tests/run", {"study": "nonexistent"}),
]


@pytest.mark.parametrize("path,body", [x for x in NATIVE if x[0] != "/api/ml/selection-tests/run"])
def test_control_native_routes_refuse_every_hostile_acknowledge_value(live, path, body):
    for v in ["true", 1, 1.0, [True], {"v": True}, {"acknowledge_unvalidated": True}, "yes", 2]:
        kind, msg = _outcome(live, path, {**body, "acknowledge_unvalidated": v})
        assert kind in ("refused", "error") and kind != "ok", (path, repr(v), kind, str(msg)[:200])
        if kind == "error":                                                    # a schema refusal of the hostile value is acceptable; a different failure must not hide a computed reply
            assert "acknowledge" in str(msg).lower() or "boolean" in str(msg).lower() or "does not take" in str(msg).lower(), (path, repr(v), str(msg)[:200])


# ------------------------------------------------------------------------------------------------------------------ id shapes the wrapper reads differently from the handler
SHAPES = [(" exp_unval", "leading space"), ("exp_unval ", "trailing space"), ("EXP_UNVAL", "upper case"), ("exp_unval,exp_rec", "comma list in a single-id key"), ("exp_rec,exp_unval", "comma list, clean first"),
          ("exp_unval\x00", "NUL suffix"), ("exp_unval\u200b", "zero width suffix"), ("./exp_unval", "relative path"), ("../experiments/exp_unval", "path traversal"), ("exp_unval/", "slash suffix"),
          ({"id": "exp_unval"}, "dict"), (["exp_rec", "exp_unval"], "list with a clean first member"), (("exp_unval",), "tuple")]


@pytest.mark.parametrize("value,label", SHAPES)
def test_control_no_refuse_route_computes_over_an_unvalidated_experiment_named_in_another_shape(live, value, label):
    for method, path, keys in REFUSE:
        body = {k: value for k in keys}
        kind, out = _outcome(live, path, body)
        if kind == "ok":
            s = json.dumps(out, default=str).lower()
            assert "unvalidated" in s, (path, label, "computed with no label", s[:200])


# ------------------------------------------------------------------------------------------------------------------ an unreadable record at route level
@pytest.fixture()
def deep_experiment(live):
    r = live.research.ml.registry
    mp = pytest.MonkeyPatch()
    _log(r, "exp_deep", "lstm", "flag", mp, sharpe=7.0)
    p = Path(r.get_experiment("exp_deep")["artifact_dir"]) / "benchmark_status.json"
    p.write_text("[" * 200000)
    mp.setenv(ENV, "enforce")
    yield live
    mp.undo()


@pytest.mark.xfail(strict=True, reason="PIN R7-4: route-level consequence of PIN R7-1. POST /api/evidence/sequential/risk {experiment: <unvalidated, record replaced by deeply nested JSON>} is not refused: statuses_of reports 'unknown/legacy' (rank 2) and the handler "
                   "computes the formal sequential-evidence series from returns.parquet. The same file edit on a truncated record is refused today")
def test_pin_a_sequential_evidence_request_over_an_unreadable_record_is_refused(deep_experiment):
    kind, out = _outcome(deep_experiment, "/api/evidence/sequential/risk", {"experiment": "exp_deep"})
    assert kind == "refused", (kind, str(out)[:300])


@pytest.mark.xfail(strict=True, reason="PIN R7-5: route-level consequence of PIN R7-1 at the SAVE surface: POST /api/research/artifact/save {experiment: <unvalidated, unreadable record>} saves a study with refs.validation_status 'unknown/legacy' and no EXPLORATORY note "
                   "(extract.ml_artifact adds the note only for 'unvalidated'); the saved study then enters every comparison and export labelled legacy")
def test_pin_saving_a_study_over_an_unreadable_record_is_refused_or_labelled_unvalidated(deep_experiment):
    kind, out = _outcome(deep_experiment, "/api/research/artifact/save", {"new_session": "r7deep", "experiment": "exp_deep"})
    if kind == "ok":
        assert "unvalidated" in json.dumps(out, default=str).lower()
    else:
        assert kind == "refused"


# ------------------------------------------------------------------------------------------------------------------ label stickiness: save -> compare -> export
@pytest.fixture()
def saved_exploratory(live):
    out = _post(live, "/api/research/artifact/save", {"new_session": "r7sticky", "experiment": "exp_unval", "acknowledge_unvalidated": True})
    return out["session"], out["artifact"]["id"]


def test_control_the_exploratory_label_survives_compare_csv_and_markdown_exports(live, saved_exploratory):
    session, aid = saved_exploratory
    cmp = _post(live, "/api/research/compare", {"artifacts": [aid], "session": session})
    assert "unvalidated" in json.dumps(cmp, default=str).lower()
    csv_ = _post(live, "/api/research/export", {"artifacts": [aid], "session": session, "format": "csv"})["text"]
    assert any(line.startswith("validation,") and "unvalidated" in line for line in csv_.splitlines()), csv_[:400]
    md = _post(live, "/api/research/export", {"artifacts": [aid], "session": session, "format": "markdown"})["text"]
    assert "validation: unvalidated" in md and "validation_status `unvalidated`" in md


def test_control_the_saved_study_carries_an_exploratory_note_and_the_status_in_its_refs(live, saved_exploratory):
    session, aid = saved_exploratory
    art = live.extra_get["/api/research/artifact"]({"id": aid})
    assert art["refs"]["validation_status"] == "unvalidated" and any("EXPLORATORY" in n for n in art["notes"])


def test_control_a_clean_and_an_unvalidated_study_compared_together_keep_a_per_result_validation_row(live, saved_exploratory):
    session, aid = saved_exploratory
    clean = _post(live, "/api/research/artifact/save", {"session": session, "experiment": "exp_rec"})["artifact"]["id"]
    csv_ = _post(live, "/api/research/export", {"artifacts": [aid, clean], "session": session, "format": "csv"})["text"]
    row = [line for line in csv_.splitlines() if line.startswith("validation,")][0]
    assert "unvalidated" in row and row.count(",") == 2, row                                  # one cell per result: the unvalidated one is not averaged away by its clean companion


def test_observation_the_csv_evidence_row_still_names_the_walk_forward_class_beside_the_validation_row(live, saved_exploratory):
    """OBSERVATION (not a pin): the exported CSV has `evidence,walk-forward (out-of-sample)` and, one line below, `validation,unvalidated`. The label requirement is met by the validation row; a consumer that reads only the evidence row would not see it."""
    session, aid = saved_exploratory
    lines = _post(live, "/api/research/export", {"artifacts": [aid], "session": session, "format": "csv"})["text"].splitlines()
    assert [i for i, l in enumerate(lines) if l.startswith("evidence,")] and [i for i, l in enumerate(lines) if l.startswith("validation,") and "unvalidated" in l]


# ------------------------------------------------------------------------------------------------------------------ the ops model registry (library / CLI promotion path)
def _ops(tmp_path):
    from src.ops.store import ModelRegistry

    return ModelRegistry(tmp_path / "ops")


def _promotable(r, name, params, metrics=None):
    v = r.register(name, params=params, metrics=metrics or {})
    ok, why = r.promotion_check(name, v)
    return ok, why


def test_control_the_ops_registry_refuses_a_plainly_named_neural_spec_and_an_unvalidated_run_label(tmp_path):
    r = _ops(tmp_path)
    assert _promotable(r, "a", {"model": {"kind": "lstm"}})[0] is False
    assert _promotable(r, "b", {"name": "deep_window"})[0] is False
    assert _promotable(r, "c", {"x": 1}, {"validation_status": "unvalidated"})[0] is False
    assert _promotable(r, "d", {"kind": "ridge"})[0] is True


@pytest.mark.xfail(strict=True, reason="PIN R7-7: ops.store._names_neural compares the spec's kind with an EXACT, case-sensitive string. A spec registered as {'model': {'kind': 'LSTM'}} (or ' lstm') names the same architecture but is classed non-neural, so "
                   "promotion_check returns eligible with no benchmark record. The spellings the ML lab accepts are lower-case, but a library caller registering a spec by hand (register(...) takes any params dict) is not normalised")
def test_pin_a_differently_cased_or_padded_neural_kind_is_still_neural_for_promotion(tmp_path):
    r = _ops(tmp_path)
    for i, kind in enumerate(("LSTM", " lstm", "Lstm", "lstm\n")):
        assert _promotable(r, f"n{i}", {"model": {"kind": kind}})[0] is False, kind


@pytest.mark.xfail(strict=True, reason="PIN R7-8: _names_neural looks only at the keys 'name', 'kind', 'model', 'architecture'. The ML registry's own column and the experiment report use `model_kind`; specs that name the network under `model_kind`, "
                   "`estimator`, `net`, `type` or `family` are classed non-neural and are promotable with no benchmark record. The neural inventory is a deny-list of key names AND values, checked only for the shapes the authors thought of")
def test_pin_a_neural_architecture_named_under_another_key_is_still_neural_for_promotion(tmp_path):
    r = _ops(tmp_path)
    for i, key in enumerate(("model_kind", "estimator", "net", "type", "family", "algo")):
        assert _promotable(r, f"k{i}", {key: "lstm"})[0] is False, key


def test_control_a_forged_passed_label_with_a_planted_experiment_database_is_the_documented_limit(tmp_path):
    """CHARACTERISATION, not a pin: `register(metrics=...)` takes the experiment database path from the caller, so a library caller with file access can point it at a database they wrote. The docstring says 'a policy control, not a security
    boundary'. This test records the behaviour so the limit is on the record; software alone cannot fix it (it needs a signed record store the caller cannot write)."""
    db = tmp_path / "forged.sqlite"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, validation_label TEXT, validation_json TEXT)")
        c.execute("INSERT INTO runs VALUES ('r1', 'benchmark_passed', ?)", (json.dumps({"promotion_eligible": True}),))
    r = _ops(tmp_path)
    ok, _ = _promotable(r, "forged", {"model": {"kind": "lstm"}}, {"validation_status": "benchmark_passed", "validation_experiment_db": str(db), "run_id": "r1"})
    assert ok is True                                                                           # documented: forgeable by whoever can write the file; see the report's 'what software alone cannot fix'
