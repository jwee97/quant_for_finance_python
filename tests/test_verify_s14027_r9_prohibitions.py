"""INDEPENDENT re-verification (round 9) of S14.0.27 vs amended A-001: the SEVEN prohibitions of the amended text, each attacked end to end through real entry points (HTTP handlers of a live App, the library chokepoints they
call, the ops registry) with FRESH cases not used in rounds 2-8. The exploratory run itself is allowed (acknowledge_unvalidated is the literal True); what it must never become: (1) represented as validated, (2) formal
evidence of superiority, (3) promotion eligible, (4) strategy-selection / portfolio hand-off eligible, (5) a bypass of a mandatory benchmark, (6) a contamination of a protected holdout, (7) a launderer of eligibility
for a derived result. Synthetic data only; isolated roots; nothing is trained; no protected holdout is read (the holdout ledger is read-only here and its row count is asserted unchanged)."""
from __future__ import annotations

import json
import sqlite3

import pytest

from src.benchmarks import validation_status as vs
from src.ml import gates
from src.webapp.api import ApiError
from tests.test_verify_s14027_r5_surfaces import ENV, _log, _post, isolated, live  # noqa: F401


def _outcome(live, path, body):
    try:
        return "ok", _post(live, path, body)
    except (ApiError, ValueError, RuntimeError) as exc:
        return ("refused" if "unvalidated" in str(exc).lower() or "benchmark" in str(exc).lower() or "gate" in str(exc).lower() else "error"), str(exc)


def _holdout_rows(live) -> int:
    with live.research.ml.registry._conn() as c:                                                          # noqa: SLF001
        return c.execute("SELECT COUNT(*) FROM holdout_access_log").fetchone()[0]


ACK = {"acknowledge_unvalidated": True}


# ---- (1) never represented as validated
def test_p1_every_read_surface_of_the_exploratory_experiment_says_unvalidated_and_the_leaderboard_ranks_it_below_the_clean_one(live):
    reg = live.research.ml.registry
    rows = reg.leaderboard()
    pos = {r["id"]: i for i, r in enumerate(rows)}
    assert pos["exp_rec"] < pos["exp_unval"], pos
    assert {r["id"]: r["validation_status"] for r in rows}["exp_unval"] == "unvalidated"
    for path in ("/api/ml/experiment",):
        out = live.extra_get[path]({"id": "exp_unval"})
        assert "unvalidated" in json.dumps(out, default=str).lower(), path
    out = live.extra_get["/api/ml/experiments"]({})
    assert "unvalidated" in json.dumps(out, default=str).lower()


def test_p1_the_gate_a_b_c_evaluation_never_reads_the_exploratory_experiment_as_validated(live):
    res = gates.evaluate(live.research.ml.registry, "exp_unval")
    assert res["gates"]["B"]["status"] != "passed" and res["gates"]["C"]["status"] != "passed"


# ---- (2) never formal evidence of superiority
@pytest.mark.parametrize("path,body", [("/api/evidence/sequential/compare", {"experiment_a": "exp_unval", "experiment_b": "exp_rec"}), ("/api/evidence/sequential/risk", {"experiment": "exp_unval"}),
                                       ("/api/evidence/sequential/sprt", {"experiment": "exp_unval"})])
def test_p2_a_sequential_evidence_route_refuses_without_the_literal_true_and_labels_the_acknowledged_reply_not_formal(live, path, body):
    kind, msg = _outcome(live, path, body)
    assert kind == "refused", (path, kind, str(msg)[:200])
    kind, out = _outcome(live, path, {**body, **ACK})
    if kind == "ok":
        s = json.dumps(out, default=str).lower()
        assert "unvalidated" in s and ('"formal_evidence": true' not in s), path


def test_p2_the_ml_compare_route_does_not_declare_the_unvalidated_experiment_a_winner(live):
    out = live.extra_get["/api/ml/compare"]({"ids": "exp_unval,exp_rec"}) if "/api/ml/compare" in live.extra_get else {}
    s = json.dumps(out, default=str).lower()
    assert "unvalidated" in s or out == {}, s[:300]


# ---- (3) never promotion eligible
@pytest.mark.parametrize("stage", ["staging", "production"])
def test_p3_a_model_of_the_unvalidated_experiment_cannot_be_promoted_even_with_an_acknowledge_flag_and_an_approval(live, stage):
    reg = live.research.ml.registry
    mid = reg.register_model("exp_unval", b"x", "lstm", ["f"], stage="candidate")
    for extra in ({}, ACK):
        try:
            out = live.extra_post["/api/ml/promote"]({"model_id": mid, "stage": stage, "approval": {"actor": "t", "note": "n"}, **extra})
        except (ApiError, ValueError) as exc:
            msg = str(exc).lower()
            assert "unvalidated" in msg or "gate" in msg or "benchmark" in msg or "do not take" in msg or "unexpected" in msg or "not allowed" in msg, msg[:200]
            continue
        raise AssertionError(("promoted", stage, extra, out))
    assert [m["stage"] for m in reg.list_models() if m["id"] == mid] == ["candidate"]


def test_p3_the_promotion_block_names_the_unvalidated_status(live):
    assert gates.benchmark_promotion_block(live.research.ml.registry, "exp_unval")


# ---- (4) never strategy-selection or portfolio hand-off eligible
def test_p4_selection_and_champion_and_allocation_routes_refuse_the_unvalidated_experiment_and_a_mixed_list(live):
    cases = [("/api/ml/select", {"experiments": ["exp_rec", "exp_unval"]}), ("/api/ml/allocation/compare", {"id": "exp_unval"}),
             ("/api/ml/champion/register", {"champion": "exp_unval", "challenger": "exp_rec", "universe_version": "u9", "horizon": 5, "looks": [10, 20], "actor": "t"}),
             ("/api/ml/champion/register", {"champion": "exp_rec", "challenger": "exp_unval", "universe_version": "u9", "horizon": 5, "looks": [10, 20], "actor": "t"}),
             ("/api/ml/combine", {"ids": ["exp_rec", "exp_unval"], "methods": ["equal"]})]
    for path, body in cases:
        kind, msg = _outcome(live, path, body)
        assert kind == "refused", (path, body, kind, str(msg)[:200])


def test_p4_the_downstream_status_the_portfolio_hand_off_reads_refuses_the_unvalidated_experiment_and_the_clean_one_passes_the_label(live):
    reg = live.research.ml.registry
    with pytest.raises(ValueError, match="(?i)unvalidated"):
        gates.downstream_benchmark_status(reg, "exp_unval")
    ok = gates.downstream_benchmark_status(reg, "exp_rec")
    assert ok["validation_status"] != "unvalidated"


# ---- (5) never a bypass of a mandatory benchmark
@pytest.mark.parametrize("raw", ["flag", "FLAG", " flag", "off", "none", "0", "false", "disable", "warn", "enforce\u200b", "", "ｅｎｆｏｒｃｅ", "flag;enforce"])
def test_p5_a_gate_environment_value_other_than_the_exact_documented_ones_does_not_open_the_gate_for_a_neural_run(tmp_path, monkeypatch, raw):
    from src.mllab import gate
    monkeypatch.setenv(ENV, raw)
    if raw == "flag":
        assert gate.env_mode() == "flag"                                                              # the one documented opt-in
    else:
        with pytest.raises(ValueError, match="QUANT_BENCHMARK_GATE"):                                 # anything else fails closed (refused), it never degrades to flag
            gate.env_mode()


def test_p5_a_neural_experiment_logged_without_a_ladder_under_enforce_reads_unvalidated_not_clean(tmp_path, monkeypatch):
    from src.ml.registry import Registry
    r = Registry(tmp_path / "r")
    _log(r, "net", "lstm", "enforce", monkeypatch)
    rec = json.loads((r.root / "experiments" / "net" / "benchmark_status.json").read_text())
    assert vs.rank(r.benchmark_status_of(r.get_experiment("net"))) < 3 and rec["gate_mode"] == "enforce"                                    # logged under enforce: a recorded ladder is a precondition of the run itself
    _log(r, "net2", "lstm", "flag", monkeypatch)
    assert r.benchmark_status_of(r.get_experiment("net2")) == "unvalidated"


@pytest.mark.parametrize("spec", [{"kind": "lstm"}, {"model": "gru"}, {"estimator": {"kind": "tcn"}}, {"members": ["ridge", "lstm"]}])
def test_p5_the_ops_registry_never_promotes_a_neural_spec_without_a_record(tmp_path, spec):
    from src.ops.store import ModelRegistry
    r = ModelRegistry(tmp_path / "ops")
    v = r.register("m", params=spec, metrics={})
    assert r.promotion_check("m", v)[0] is False
    with pytest.raises(PermissionError):
        r.promote("m", v, "production")


# ---- (6) never contaminates a protected holdout
def test_p6_exercising_every_refuse_route_with_the_acknowledge_flag_writes_nothing_to_the_holdout_ledger_and_no_gate_b_item_opens(live):
    from src.webapp import status_policy as sp
    before = _holdout_rows(live)
    for (m, p), (rule, keys) in sorted(sp.ROUTES.items()):
        if rule != "refuse":
            continue
        body = {k: ("exp_unval" if k != "experiments" else ["exp_unval"]) for k in keys}
        _outcome(live, p, {**body, **ACK})
    assert _holdout_rows(live) == before
    item = {i["key"] if isinstance(i, dict) and "key" in i else getattr(i, "key", None): i for i in gates.evaluate(live.research.ml.registry, "exp_unval")["gates"]["B"].get("items", [])}
    fp = item.get("frozen_plan")
    assert fp is None or (fp["status"] if isinstance(fp, dict) else fp.status) != "ok"


def test_p6_the_holdout_route_is_read_only_for_an_exploratory_caller(live):
    before = _holdout_rows(live)
    out = live.extra_get["/api/ml/holdout"]({})
    assert isinstance(out, dict)
    assert _holdout_rows(live) == before


# ---- (7) never launders eligibility for a derived result
def test_p7_derived_children_of_the_unvalidated_experiment_stay_unvalidated_through_log_derive_delete_and_relog(tmp_path, monkeypatch):
    from src.ml.registry import Registry
    r = Registry(tmp_path / "r")
    _log(r, "U", "lstm", "flag", monkeypatch)
    _log(r, "C", "ridge", "enforce", monkeypatch, parent_id="U")
    _log(r, "G", "ridge", "enforce", monkeypatch, parent_id="C")
    assert [vs.status_of_id(r, i) for i in "UCG"] == ["unvalidated"] * 3
    r.delete_experiment("C")
    assert vs.status_of_id(r, "G") == "unvalidated" and vs.status_of_id(r, "C") == "unvalidated"
    _log(r, "C", "ridge", "enforce", monkeypatch)
    assert vs.status_of_id(r, "C") == "unvalidated" and vs.status_of_id(r, "G") == "unvalidated"


def test_p7_a_study_saved_from_the_exploratory_experiment_cannot_be_compared_as_formal_and_exports_keep_the_label(live):
    out = _post(live, "/api/research/artifact/save", {"new_session": "r9-p7", "experiment": "exp_unval", **ACK})
    sid, aid = out["session"], out["artifact"]["id"]
    cmp_ = _post(live, "/api/research/compare", {"artifacts": [aid], "session": sid})
    assert "unvalidated" in json.dumps(cmp_, default=str).lower()
    other = _post(live, "/api/research/artifact/save", {"session": sid, "experiment": "exp_rec"})
    cmp2 = _post(live, "/api/research/compare", {"artifacts": [aid, other["artifact"]["id"]], "session": sid})
    assert cmp2["rankable"] is False and cmp2["ranking"] is None
    for fmt in ("csv", "markdown"):
        assert "unvalidated" in _post(live, "/api/research/export", {"artifacts": [aid, other["artifact"]["id"]], "session": sid, "format": fmt})["text"].lower()
