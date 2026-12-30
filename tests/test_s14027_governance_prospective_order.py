"""RETIRED-premise replacements (S14.0.27 round 8 fixer): two tests of tests/test_ml_validation_policy_governance.py built a commitment whose fit cutoff (decision - 30 days) is AFTER the model's creation (decision - 60
days), an impossible timeline: the ledger's prospective-order rule (Section 5 round 18, commit 8eac5c1: 'a model cannot be fitted on data that arrived after it was created') correctly classifies it as a replay. The clock
changes of round 19 (commit 97cac13) are NOT the cause: these tests already passed aware-free naive timestamps through the same gate. The replacements below keep every assertion of the originals and only give the model a
creation time AFTER its fit cutoff (decision - 20 days). Nothing is weakened: the ordering rule is unchanged and is exercised by its own tests."""
import pandas as pd
import pytest

from src.ml import gates, governance as gv, policy as pol, prospective as pr
from tests.test_ml_validation_policy_governance import bundle, committed_kwargs as _old, items, pass_all_checks, world  # noqa: F401


def committed_kwargs(day, now_offset_hours=20.0, **over):
    d = pd.Timestamp("2024-03-01") + pd.Timedelta(days=day)
    return _old(day, now_offset_hours, **{"model_created": d - pd.Timedelta(days=20), **over})


def test_the_service_function_refuses_a_breach_a_halt_and_a_rollback_and_records_every_refusal_with_a_valid_model_timeline(world):
    reg, exp = world
    v = gv.register_version(reg, exp.id, actor="jo", risk_limits=gv.RiskLimits({"max_gross": 1.2, "max_position": 0.6, "max_turnover": 1.5}))["version_id"]
    ok = gv.commit_forecast(reg, v, **committed_kwargs(0))
    assert ok["status"] == "committed" and ok["classification"] == "prospective"
    with pytest.raises(gv.LimitBreach, match="max_position") as exc:
        gv.commit_forecast(reg, v, **committed_kwargs(1, weights={"A": 0.9, "B": -0.1}))
    assert exc.value.breaches[0]["limit"] == "max_position"
    with pytest.raises(gv.LimitBreach, match="max_turnover"):
        gv.commit_forecast(reg, v, **committed_kwargs(2, weights={"A": -0.5, "B": 0.5}), previous_weights={"A": 0.5, "B": -0.5})
    assert gv.check_weights(gv.get_limits(reg, gv.get_version(reg, v)["risk_limits_hash"]), {"A": 0.5, "B": -0.5}) == []
    refused = [e for e in gv.events(reg, v, "limit_breach_refused")]
    assert len(refused) == 2 and refused[0]["detail"]["breaches"], "each refusal is in the audit with the numbers"
    with reg._conn() as c:
        assert c.execute("SELECT COUNT(*) FROM commitments WHERE strategy_version=?", (v,)).fetchone()[0] == 1, "a refused book was never committed"
    gv.halt(reg, v, "drawdown review", "jo")
    with pytest.raises(gv.StrategyHalted, match="halted"):
        gv.commit_forecast(reg, v, **committed_kwargs(4))
    assert gv.events(reg, v, "commitment_refused")[0]["detail"]["reason"].startswith("the version is halted")
    assert gv.resume(reg, v, "review done", "jo")["state"] == "active" and gv.commit_forecast(reg, v, **committed_kwargs(4))["status"] == "committed"
    alt = gv.register_version(reg, exp.id, actor="jo", risk_limits=gv.RiskLimits({"max_gross": 1.0}))["version_id"]
    rb = gv.rollback(reg, v, alt, "limits were too loose", "jo")
    assert rb["state"] == "rolled_back" and gv.state(reg, v)["state"] == "rolled_back"
    with pytest.raises(gv.StrategyHalted, match="rolled_back"):
        gv.commit_forecast(reg, v, **committed_kwargs(5))
    with pytest.raises(gv.GovernanceError, match="cannot be resumed"):
        gv.resume(reg, v, "oops", "jo")
    with pytest.raises(gv.GovernanceError, match="rolled back"):
        gv.halt(reg, v, "again", "jo")
    with pytest.raises(gv.GovernanceError, match="not active"):
        gv.rollback(reg, alt, v, "back again", "jo")


def test_gate_c_reads_the_operating_controls_and_genuine_prospective_evidence_with_a_valid_model_timeline(world):
    reg, exp = world
    pol.adopt(reg, pol.ValidationPolicy("ops", "v1", {"prospective_min_days": 2, "prospective_min_settled": 2, "monitoring_max_age_days": 30}), "jo", "operations bar, declared in advance")
    v = gv.register_version(reg, exp.id, actor="jo", risk_limits=gv.RiskLimits({"max_gross": 1.5, "max_drawdown": 0.5}))["version_id"]
    c = items(gates.evaluate(reg, exp.id), "C")
    assert c["governance_machinery"]["status"] == "missing" and c["ledger_machinery"]["status"] == "missing", "the controls themselves must be verified before their records count"
    pass_all_checks(reg, extra=("P1-24", "P1-25"))
    c = items(gates.evaluate(reg, exp.id), "C")
    assert c["governance_machinery"]["status"] == "ok" and c["ledger_machinery"]["status"] == "ok"
    assert c["strategy_version"]["status"] == "ok" and c["risk_limits"]["status"] == "ok" and c["operating_state"]["status"] == "ok"
    assert c["recovery_plan"]["status"] == "missing" and c["monitoring"]["status"] == "missing"
    assert c["dx:prospective_days"]["status"] == "missing" and "Elapsed time cannot be manufactured" in c["dx:prospective_days"]["reason"]
    with pytest.raises(gv.GovernanceError, match="substance"):
        gv.document_recovery(reg, v, "todo", "jo")
    gv.document_recovery(reg, v, "Halt the version, flatten the paper book at the next close, return to the previous version and reconcile the ledger.", "jo")
    gv.monitor(reg, v, returns=pd.Series([0.001, 0.0, 0.001], index=pd.date_range("2024-03-01", periods=3)), drift={"n_alert": 0, "prediction_psi": 0.01})
    c = items(gates.evaluate(reg, exp.id), "C")
    assert c["recovery_plan"]["status"] == "ok" and c["monitoring"]["status"] == "ok" and "no alert" in c["monitoring"]["reason"]
    # a replay never counts; two prospective days settled do
    replay = gv.commit_forecast(reg, v, **committed_kwargs(0, now=pd.Timestamp("2025-01-01").timestamp()))
    assert replay["classification"] == "replay"
    pr.settle(reg, replay["commitment_id"], {"A": 0.01, "B": 0.0, "C": -0.01}, actor="t")
    c = items(gates.evaluate(reg, exp.id), "C")
    assert c["dx:prospective_days"]["status"] == "missing" and "1 replay commitment(s) are not counted" in c["dx:prospective_days"]["reason"]
    for day in (10, 11):
        res = gv.commit_forecast(reg, v, **committed_kwargs(day))
        assert res["classification"] == "prospective"
        pr.settle(reg, res["commitment_id"], {"A": 0.01, "B": 0.0, "C": -0.01}, actor="t")
    c = items(gates.evaluate(reg, exp.id), "C")
    assert c["dx:prospective_days"]["status"] == "ok" and c["dx:prospective_settled"]["status"] == "ok"
    res = gates.evaluate(reg, exp.id)
    assert res["gates"]["C"]["status"] != "passed" or res["gates"]["B"]["status"] == "passed", "Gate C never passes over a Gate B that has not"
    gv.monitor(reg, v, returns=pd.Series([0.0, -0.4, -0.4], index=pd.date_range("2024-03-01", periods=3)))
    c = items(gates.evaluate(reg, exp.id), "C")
    assert c["operating_state"]["status"] == "failed" and c["monitoring"]["status"] == "failed", "a halted version with a breaching check is not operationally ready"
