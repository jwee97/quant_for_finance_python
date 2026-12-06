"""The execution-assumption registry (S19.0.25): a same-close fill is an optimistic assumption and is refused as realistic; the platform's own engines are audited from their real objects."""

from __future__ import annotations

import pandas as pd
import pytest

from src.backtest.engine import BacktestEngine
from src.engine import CommissionModel, CostSchedule, EngineConfig, LiquidityModel, SpreadModel
from src.execution_sim import assumptions as A
from src.ml import execution as ex
from src.ml import realism as rz
from src.research.contracts import FILL_CONVENTIONS, ExecutionPlan

FULL = [A.Setting("spread", "assumed", 2.0), A.Setting("fees", "assumed", 1.0), A.Setting("impact", "assumed", 0.5), A.Setting("participation", "assumed", 0.1)]


def test_a_same_close_fill_is_optimistic_and_is_refused_as_realistic_whatever_else_is_modelled():
    r = A.audit_assumptions("same_close_assumed", 0, FULL)
    assert r.claim_level == "optimistic" and not r.realistic_claim_allowed
    assert "NOT REALISTIC" in r.statement and "OPTIMISTIC" in A.presentation_label(r)
    with pytest.raises(A.ExecutionRealismError, match="cannot be presented as realistic"):
        A.require_realistic(r, "this backtest")


def test_arrival_price_as_a_fill_is_also_optimistic_and_every_obtainable_convention_can_reach_modelled():
    assert A.audit_assumptions("arrival_price", 0, FULL).claim_level == "optimistic"
    for c in ("next_open", "next_close", "vwap_window", "twap_window", "limit_queue"):
        assert A.audit_assumptions(c, 1, FULL).claim_level == "modelled", c


def test_a_lag_of_zero_under_a_later_fill_convention_is_treated_as_same_close_and_says_so():
    r = A.audit_assumptions("next_close", 0, FULL)
    assert r.fill["effective"] == "same_close_assumed" and r.claim_level == "optimistic"
    assert any("treated as a same-close fill" in w for w in r.warnings)


def test_missing_required_frictions_cap_the_claim_at_simplified_and_name_what_is_missing():
    r = A.audit_assumptions("next_close", 1, [A.Setting("spread", "assumed", 2.0), A.Setting("fees", "assumed", 1.0)])
    assert r.claim_level == "simplified" and set(r.missing_required) == {"impact_or_slippage", "participation_or_volume"} and not r.realistic_claim_allowed


def test_context_adds_required_components_and_a_short_book_without_borrow_is_not_modelled():
    r = A.audit_assumptions("next_close", 1, FULL, {"has_shorts": True, "multi_currency": True})
    assert "borrow" in r.missing_required and "fx" in r.missing_required and r.claim_level == "simplified"
    ev = {"source": "securities-lending table", "date": "2024-01-31"}
    ok = A.audit_assumptions("next_close", 1, FULL + [A.Setting("borrow", "data", evidence=ev), A.Setting("fx", "data", evidence=ev)], {"has_shorts": True, "multi_currency": True})
    assert ok.claim_level == "modelled"


def test_calibrated_needs_its_evidence_else_it_is_reported_as_an_assumption():
    bad = A.audit_assumptions("next_close", 1, [A.Setting("impact", "calibrated", 0.5, evidence={"sample": "n=1"})])
    row = next(c for c in bad.components if c["component"] == "impact")
    assert row["status"] == "assumed" and row["declared_status"] == "calibrated" and any("evidence lacks" in w for w in bad.warnings)
    ev = {"sample": "5000 fills", "date": "2025-01-01", "method": "OLS on sqrt participation", "error": 0.05}
    dev = {"source": "recorded quotes of the venue", "date": "2024-01-31"}
    allcal = [A.Setting("spread", "data", evidence=dev), A.Setting("fees", "data", evidence=dev), A.Setting("impact", "calibrated", 0.5, evidence=ev), A.Setting("participation", "data", evidence=dev)]
    assert A.audit_assumptions("next_close", 1, allcal).claim_level == "calibrated"


def test_every_assumed_component_is_listed_as_a_simulated_assumption_and_every_unmodelled_one_as_not_modelled():
    r = A.audit_assumptions("next_close", 1, FULL)
    assert any("Bid-ask spread" in s for s in r.simulated_assumptions) and any("Fill convention" in s for s in r.simulated_assumptions)
    assert "Queue position" in r.not_modelled and "Latency" in r.not_modelled
    assert r.calibrated == []


def test_inputs_are_validated():
    with pytest.raises(ValueError):
        A.audit_assumptions("close", 1)
    with pytest.raises(ValueError):
        A.audit_assumptions("next_close", 1, [A.Setting("nonsense", "assumed")])
    with pytest.raises(ValueError):
        A.audit_assumptions("next_close", 1, [A.Setting("spread", "maybe")])


def test_the_vectorised_engine_with_lag_zero_is_a_same_close_study_and_with_lag_one_is_next_close_and_simplified():
    assert A.from_backtest_engine(BacktestEngine(signal_lag=0)).claim_level == "optimistic"
    r = A.from_backtest_engine(BacktestEngine(signal_lag=1))
    assert r.claim_level == "simplified" and r.fill["effective"] == "next_close" and "participation_or_volume" in r.missing_required
    impact = next(c for c in r.components if c["component"] == "impact")
    assert impact["status"] == "not_modelled"


def test_a_backtest_result_config_is_read_the_same_way():
    assert A.from_backtest_config({"signal_lag": 0, "cost_bps": 10.0}).claim_level == "optimistic"
    assert A.from_backtest_config({"signal_lag": 2, "cost_bps": 10.0}).fill["effective"] == "next_close"


def test_the_realistic_adapter_with_volume_and_default_costs_is_modelled_and_without_volume_it_is_not():
    spec = ex.ExecutionSpec()
    with_vol = A.from_execution_spec(spec, has_volume=True)
    assert with_vol.claim_level == "modelled" and any("ASSUMED" in s for s in with_vol.simulated_assumptions)
    no_vol = A.from_execution_spec(spec, has_volume=False)
    assert no_vol.claim_level == "simplified" and "participation_or_volume" in no_vol.missing_required
    assert A.from_execution_spec(ex.ExecutionSpec(max_participation=None), has_volume=True).components[0]["status"] in ("assumed", "not_modelled")


def test_a_measured_impact_calibration_in_the_adapter_is_seen_as_calibrated_and_an_assumed_one_is_not():
    cal = {"status": "measured", "sample": "s", "date": "d", "method": "m", "error": 0.1}
    spec = ex.ExecutionSpec(impact=rz.ImpactSpec(coefficient=0.4, calibration=cal))
    row = next(c for c in A.from_execution_spec(spec).components if c["component"] == "impact")
    assert row["status"] == "calibrated"
    row = next(c for c in A.from_execution_spec(ex.ExecutionSpec()).components if c["component"] == "impact")
    assert row["status"] == "assumed"


def test_the_event_engine_defaults_are_read_from_its_config_and_cost_schedule():
    r = A.from_engine_config(EngineConfig(), CostSchedule(), LiquidityModel(max_participation=0.1))
    status = {c["component"]: c["status"] for c in r.components}
    assert status["participation"] == "assumed" and status["impact"] == "not_modelled" and status["settlement"] == "not_modelled"
    costed = CostSchedule().set("equity", commission=CommissionModel(bps=1.0), spread=SpreadModel(fallback_bps=2.0))
    assert {c["component"]: c["status"] for c in A.from_engine_config(EngineConfig(), costed).components}["fees"] == "assumed"


def test_the_registry_conventions_are_the_contract_conventions_and_the_plan_is_built_from_an_audit():
    assert {c.plan_convention for c in A.CONVENTIONS.values()} <= set(FILL_CONVENTIONS)
    d, f = pd.Timestamp("2024-03-01 16:00"), pd.Timestamp("2024-03-04 16:00")
    plan = A.plan_from_report(A.audit_assumptions("next_close", 1, FULL), "p1", "d1", d, f)
    assert isinstance(plan, ExecutionPlan) and plan.fill_convention == "next_close" and plan.assumed_costs["spread"] == 2.0
    assert any("Bid-ask spread" in s for s in plan.simulated_assumptions)
    same = A.plan_from_report(A.audit_assumptions("same_close_assumed", 0, FULL), "p2", "d2", d, d)                  # the contract demands the optimistic assumption to be declared: it is
    assert same.fill_convention == "same_close_assumed" and any("same-close" in s for s in same.simulated_assumptions)
    with pytest.raises(A.ExecutionRealismError):                                                                           # a next-close plan whose fill is not after the decision is refused
        A.plan_from_report(A.audit_assumptions("next_close", 1, FULL), "p3", "d3", d, d)


def test_a_plan_read_back_gives_the_same_classification():
    d, f = pd.Timestamp("2024-03-01 16:00"), pd.Timestamp("2024-03-04 16:00")
    plan = A.plan_from_report(A.audit_assumptions("next_open", 1, FULL), "p", "d", d, f)
    back = A.from_execution_plan(plan)
    assert back.fill["effective"] == "next_open" and back.claim_level == "modelled"
    same = A.plan_from_report(A.audit_assumptions("same_close_assumed", 0, FULL), "p", "d", d, d)
    assert A.from_execution_plan(same).claim_level == "optimistic"


def test_data_needs_provenance_like_calibrated_and_placeholders_do_not_count():
    four = ("spread", "impact", "fees", "participation")
    bare = A.audit_assumptions("next_close", 1, [A.Setting(c, "data") for c in four])
    assert bare.claim_level == "modelled" and any("claimed from data" in w for w in bare.warnings) and all(r["status"] == "assumed" for r in bare.components if r["component"] in four)
    good = A.audit_assumptions("next_close", 1, [A.Setting(c, "data", evidence={"source": "venue quotes", "date": "2024-01"}) for c in four])
    assert good.claim_level == "calibrated"
    for filler in ("   ", "none", "N/A", "TBD", "unknown", None, float("nan"), True):
        assert A.audit_assumptions("next_close", 1, [A.Setting(c, "data", evidence={"source": filler, "date": filler}) for c in four]).claim_level == "modelled", filler
    for bad_sample in (0, -3, float("inf"), "-"):
        ev = {"sample": bad_sample, "date": "2024-01", "method": "OLS", "error": 0.1}
        assert A.audit_assumptions("next_close", 1, [A.Setting(c, "calibrated", evidence=ev) for c in four]).claim_level == "modelled", bad_sample
    assert A.audit_assumptions("next_close", 1, [A.Setting(c, "calibrated", evidence={"sample": 500, "date": "2024-01", "method": "OLS", "error": 0.0}) for c in four]).claim_level == "calibrated"


def test_the_readers_give_provenance_for_the_data_they_read():
    from src.ml import execution as ex
    r = A.from_execution_spec(ex.ExecutionSpec(), has_borrow=True, has_shorts=True)
    assert next(c for c in r.components if c["component"] == "borrow")["status"] == "data" and r.claim_level == "modelled"
    assert next(c for c in A.from_backtest_config({"signal_lag": 1, "cost_bps": 5}, True, short_carry=True).components if c["component"] == "borrow")["status"] == "data"


def test_malformed_lags_and_evidence_are_clean_errors_and_nan_is_not_a_lag():
    with pytest.raises(ValueError):
        A.audit_assumptions("next_close", "1", FULL)
    with pytest.raises(ValueError):
        A.audit_assumptions("next_close", float("inf"), FULL)
    with pytest.raises(ValueError):
        A.audit_assumptions("next_close", 1, [A.Setting("impact", "calibrated", evidence="ran a regression")])
    r = A.audit_assumptions("next_close", float("nan"), FULL)
    assert r.claim_level == "optimistic" and any("NaN" in w for w in r.warnings)


def test_the_event_engine_fill_policy_and_latency_are_read_from_its_configuration():
    liq = LiquidityModel(max_participation=0.1)
    costs = CostSchedule().set("equity", commission=CommissionModel(bps=1.0), spread=SpreadModel(fallback_bps=2.0))
    nxt = A.from_engine_config(EngineConfig(fill_policy="next_event"), costs, liq)
    zero = A.from_engine_config(EngineConfig(fill_policy="latency", latency="0s"), costs, liq)
    short = A.from_engine_config(EngineConfig(fill_policy="latency", latency="2h"), costs, liq)
    day = A.from_engine_config(EngineConfig(fill_policy="latency", latency="1D"), costs, liq)
    assert nxt.fill["effective"] == "next_close"
    assert zero.claim_level == "optimistic" and short.claim_level == "optimistic" and any("same-close" in w for w in zero.warnings)
    assert day.fill["effective"] == "next_close" and day.lag_sessions == 1
    assert A.from_engine_config(EngineConfig(fill_policy="latency", latency="3h"), costs, liq, bar_interval="1h").fill["effective"] == "next_close"
    with pytest.raises(ValueError):
        A.from_engine_config(EngineConfig(fill_policy="teleport"), costs, liq)
    with pytest.raises(ValueError):
        A.from_engine_config(EngineConfig(fill_policy="latency", latency="soon"), costs, liq)
