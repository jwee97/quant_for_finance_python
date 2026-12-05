"""Independent verification of the execution-assumption registry (S19.0.25) and its readers of the platform's engines.

Written by the verifier, not the implementer. Each test tries to find a loophole by which a study could be presented as realistic although it uses a same-close fill, a lag of 0, partial parameters or
unsupported "calibrated" claims. Defects that were found are pinned with ``xfail(strict=True)``: when the code is fixed the test starts to pass, the strict xfail fails, and the marker must be removed.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from src.execution_sim import assumptions as asm

S = asm.Setting
GOOD_EVIDENCE = {"sample": "2023 fills, 1200 orders", "date": "2024-01-31", "method": "OLS of slippage on sqrt participation", "error": 0.12}


def full(status="assumed", evidence=None):
    """The four base-required components, all with the same status."""
    return [S(c, status, evidence=evidence) for c in ("spread", "impact", "fees", "participation")]


def level(conv, lag, comps, **kw):
    r = asm.audit_assumptions(conv, lag, comps, **kw)
    return r.claim_level, r.realistic_claim_allowed


# ---------------------------------------------------------------------------------------------------------------------------------- the ladder and the same-close rule
@pytest.mark.parametrize("conv", ["same_close_assumed", "arrival_price"])
@pytest.mark.parametrize("lag", [None, 0, 1, 5])
@pytest.mark.parametrize("status", ["assumed", "data"])
def test_optimistic_conventions_are_never_realistic_whatever_the_lag_and_frictions(conv, lag, status):
    """A same-close or arrival-price convention is refused even with a full friction set (and a stated lag of 1: the declared convention, not the lag, defines the fill)."""
    comps = full(status) + [S(c, status) for c in ("borrow", "financing", "margin", "roll", "exercise", "funding", "liquidation", "fx", "corporate_actions")]
    ctx = {k: True for k in asm.CONTEXT_REQUIRED}
    lv, allowed = level(conv, lag, comps, context=ctx)
    assert lv == "optimistic" and not allowed
    with pytest.raises(asm.ExecutionRealismError):
        asm.require_realistic(asm.audit_assumptions(conv, lag, comps, ctx), "a study")


@pytest.mark.parametrize("conv", ["next_open", "next_close", "vwap_window", "twap_window", "limit_queue"])
@pytest.mark.parametrize("lag", [0, -1, -100, 0.0, 0.5, False])
def test_lag_below_the_minimum_is_read_as_same_close(conv, lag):
    r = asm.audit_assumptions(conv, lag, full())
    assert r.claim_level == "optimistic" and not r.realistic_claim_allowed
    assert r.fill["effective"] == "same_close_assumed" and r.fill["declared"] == conv
    assert any("same-close" in w for w in r.warnings)


@pytest.mark.parametrize("conv", ["next_open", "next_close", "vwap_window", "twap_window", "limit_queue"])
def test_lag_one_with_every_required_friction_is_modelled_not_calibrated(conv):
    lv, allowed = level(conv, 1, full("assumed"))
    assert (lv, allowed) == ("modelled", True)


@pytest.mark.parametrize("missing", ["spread", "impact", "fees", "participation"])
def test_dropping_any_one_required_friction_falls_to_simplified(missing):
    comps = [c for c in full() if c.component != missing]
    if missing == "impact":                                                       # impact OR slippage satisfies the requirement: replace by nothing
        comps = [c for c in comps]
    lv, allowed = level("next_close", 1, comps)
    assert lv == "simplified" and not allowed


def test_slippage_substitutes_for_impact_and_volume_limit_for_participation():
    comps = [S("spread", "assumed"), S("slippage", "assumed"), S("fees", "assumed"), S("volume_limit", "assumed")]
    assert level("next_close", 1, comps) == ("modelled", True)


@pytest.mark.parametrize("flag,needs", [("has_shorts", ["borrow"]), ("has_leverage", ["financing", "margin"]), ("has_futures", ["roll"]), ("has_options", ["exercise"]),
                                         ("has_perpetuals", ["funding", "liquidation"]), ("multi_currency", ["fx"]), ("has_dividends_or_splits", ["corporate_actions"])])
def test_context_flags_require_their_components(flag, needs):
    lv, allowed = level("next_close", 1, full(), context={flag: True})
    assert lv == "simplified" and not allowed
    lv, allowed = level("next_close", 1, full() + [S(c, "assumed") for c in needs], context={flag: True})
    assert (lv, allowed) == ("modelled", True)
    # one of two missing is still missing
    if len(needs) == 2:
        assert level("next_close", 1, full() + [S(needs[0], "assumed")], context={flag: True})[0] == "simplified"


def test_not_modelled_component_with_a_value_is_still_not_modelled():
    comps = [S("spread", "not_modelled", value=2.0), S("impact", "assumed"), S("fees", "assumed"), S("participation", "assumed")]
    assert level("next_close", 1, comps)[0] == "simplified"


def test_unknown_component_status_and_convention_are_refused():
    with pytest.raises(ValueError):
        asm.audit_assumptions("next_close", 1, [S("sprad", "assumed")])
    with pytest.raises(ValueError):
        asm.audit_assumptions("next_close", 1, [S("spread", "estimated")])
    with pytest.raises(ValueError):
        asm.audit_assumptions("close", 1, [])
    with pytest.raises(ValueError):
        asm.audit_assumptions("next_close", 1, [{"component": "spread", "status": None}])
    with pytest.raises(ValueError):
        asm.audit_assumptions("next_close", 1, ["spread"])


def test_empty_study_is_simplified_and_lists_everything_as_not_modelled():
    r = asm.audit_assumptions("next_close", 1, [])
    assert r.claim_level == "simplified" and set(r.missing_required) == set(asm.BASE_REQUIRED)
    assert len(r.not_modelled) == len(asm.COMPONENTS)
    assert asm.presentation_label(r).startswith("Simplified")


def test_every_report_lists_every_assumed_component_as_simulated():
    comps = [S("spread", "assumed", 2.0), S("impact", "assumed"), S("fees", "data"), S("participation", "calibrated", evidence=GOOD_EVIDENCE), S("latency", "assumed", 3)]
    r = asm.audit_assumptions("next_close", 1, comps)
    text = " | ".join(r.simulated_assumptions)
    for label in ("Bid-ask spread", "Market impact", "Latency", "Fill convention"):
        assert label in text
    assert "Commissions" not in text and "Participation" not in text            # data and calibrated components are not simulated
    assert sorted(r.calibrated) == ["Commissions and exchange fees", "Participation constraint"]


# ---------------------------------------------------------------------------------------------------------------------------------- calibrated needs evidence
@pytest.mark.parametrize("missing", ["sample", "date", "method", "error"])
@pytest.mark.parametrize("empty", [None, ""])
def test_calibrated_without_complete_evidence_is_reported_as_assumed(missing, empty):
    ev = dict(GOOD_EVIDENCE)
    ev[missing] = empty
    r = asm.audit_assumptions("next_close", 1, full("calibrated", ev))
    assert r.claim_level == "modelled"                                         # not 'calibrated'
    assert any("claimed calibrated" in w for w in r.warnings)
    assert all(c["status"] == "assumed" and c["declared_status"] == "calibrated" for c in r.components if c["component"] in ("spread", "impact", "fees", "participation"))


@pytest.mark.parametrize("ev", [None, {}])
def test_calibrated_with_no_evidence_at_all_is_assumed(ev):
    assert level("next_close", 1, full("calibrated", ev))[0] == "modelled"


def test_calibrated_with_full_evidence_reaches_calibrated_only_if_every_required_component_is():
    comps = full("calibrated", GOOD_EVIDENCE)
    assert level("next_close", 1, comps)[0] == "calibrated"
    comps[0] = S("spread", "assumed")
    assert level("next_close", 1, comps)[0] == "modelled"


def test_zero_error_in_evidence_counts_as_present():
    ev = dict(GOOD_EVIDENCE, error=0.0)
    assert level("next_close", 1, full("calibrated", ev))[0] == "calibrated"


def test_calibrated_does_not_override_an_optimistic_convention():
    assert level("same_close_assumed", 0, full("calibrated", GOOD_EVIDENCE)) == ("optimistic", False)


@pytest.mark.xfail(strict=True, reason="DEFECT A1 (medium): status 'data' needs no evidence, yet it counts as strong exactly like 'calibrated': five components declared {'status': 'data'} with no source "
                   "reach the claim level 'calibrated'. The rule 'calibrated requires evidence' is bypassed by relabelling the status.")
def test_data_status_without_any_provenance_must_not_reach_calibrated():
    assert level("next_close", 1, full("data"))[0] != "calibrated"


@pytest.mark.xfail(strict=True, reason="DEFECT A2 (low): the evidence check is presence only: blank or placeholder strings ('   ', 'none') satisfy sample/date/method/error and the claim reaches 'calibrated'.")
@pytest.mark.parametrize("filler", ["   ", "none", "n/a", "TBD"])
def test_placeholder_evidence_must_not_count_as_calibration(filler):
    ev = {"sample": filler, "date": filler, "method": filler, "error": filler}
    assert level("next_close", 1, full("calibrated", ev))[0] != "calibrated"


# ---------------------------------------------------------------------------------------------------------------------------------- lag semantics loopholes
@pytest.mark.xfail(strict=True, reason="DEFECT A3 (low, library only; the API refuses non-finite numbers): lag_sessions = NaN passes every comparison (nan < 1 is False), so a next_close study with lag NaN is called 'modelled' and realistic.")
def test_nan_lag_must_not_pass_as_realistic():
    r = asm.audit_assumptions("next_close", float("nan"), full())
    assert not r.realistic_claim_allowed


@pytest.mark.xfail(strict=True, reason="DEFECT A4 (low, library only): evidence that is not a mapping (a string) raises AttributeError from deep inside audit_assumptions instead of the ValueError / ExecutionRealismError of the other malformed inputs.", raises=AttributeError)
def test_string_evidence_is_a_clean_error():
    with pytest.raises((ValueError, asm.ExecutionRealismError)):
        asm.audit_assumptions("next_close", 1, full("calibrated", "ran a regression"))


@pytest.mark.xfail(strict=True, reason="DEFECT A5 (low, library only): a string lag raises TypeError ('<' not supported) instead of a ValueError.", raises=TypeError)
def test_string_lag_is_a_clean_error():
    with pytest.raises(ValueError):
        asm.audit_assumptions("next_close", "1", full())


def test_unknown_lag_is_documented_not_silently_realistic_when_declared_through_the_api_default():
    """Documenting behaviour: lag None (unknown) is accepted for an obtainable convention (the convention itself carries the obtainability). A later fill still needs a stated convention."""
    assert level("next_close", None, full()) == ("modelled", True)
    assert level("same_close_assumed", None, full()) == ("optimistic", False)


def test_duplicate_component_declarations_last_one_wins_and_cannot_improve_a_claim_by_order():
    comps = [S("spread", "assumed"), S("spread", "not_modelled"), S("impact", "assumed"), S("fees", "assumed"), S("participation", "assumed")]
    assert level("next_close", 1, comps)[0] == "simplified"
    comps2 = list(reversed(comps[:2])) + comps[2:]
    assert level("next_close", 1, comps2)[0] == "modelled"          # documented: order matters. A duplicate is not refused (informational)


# ---------------------------------------------------------------------------------------------------------------------------------- the ExecutionPlan contract
def test_plan_from_report_always_declares_same_close_as_optimistic():
    d = pd.Timestamp("2024-03-01 16:00")
    for conv in ("same_close_assumed", "arrival_price"):
        rep = asm.audit_assumptions(conv, 0, full())
        p = asm.plan_from_report(rep, "p", "d", d, d)
        assert p.fill_convention == "same_close_assumed"
        assert "optimistic" in p.simulated_assumptions[0]


def test_plan_refuses_a_later_fill_convention_with_the_fill_not_after_the_decision():
    d = pd.Timestamp("2024-03-01 16:00")
    rep = asm.audit_assumptions("next_close", 1, full())
    with pytest.raises(asm.ExecutionRealismError):
        asm.plan_from_report(rep, "p", "d", d, d)
    with pytest.raises(asm.ExecutionRealismError):
        asm.plan_from_report(rep, "p", "d", d, d - pd.Timedelta(days=1))
    p = asm.plan_from_report(rep, "p", "d", d, d + pd.Timedelta(days=1))
    assert p.fill_convention == "next_close"


def test_lag_zero_study_gets_a_same_close_plan_even_though_it_declared_next_close():
    d = pd.Timestamp("2024-03-01 16:00")
    rep = asm.audit_assumptions("next_close", 0, full())
    p = asm.plan_from_report(rep, "p", "d", d, d)
    assert p.fill_convention == "same_close_assumed"


# ---------------------------------------------------------------------------------------------------------------------------------- readers of the platform's own engines
def test_vectorised_engine_lag0_is_optimistic_lag1_is_simplified_never_modelled():
    cfg = {"signal_lag": 0, "cost_bps": 10.0}
    assert asm.from_backtest_config(cfg).claim_level == "optimistic"
    for lag in (1, 2, 5):
        r = asm.from_backtest_config({"signal_lag": lag, "cost_bps": 10.0}, has_shorts=True, short_carry=True)
        assert r.claim_level == "simplified"                   # no participation / volume limit: a linear cost has no capacity
        assert "participation_or_volume" in r.missing_required


def test_vectorised_engine_from_a_real_engine_object():
    from src.backtest.costs import LinearCostModel
    from src.backtest.engine import BacktestEngine

    for lag, want in ((0, "optimistic"), (1, "simplified")):
        e = BacktestEngine(signal_lag=lag, cost_model=LinearCostModel(cost_bps=5.0))
        r = asm.from_backtest_engine(e)
        assert r.claim_level == want
        assert r.lag_sessions == lag


def test_vectorised_zero_cost_is_missing_spread_fees_slippage():
    r = asm.from_backtest_config({"signal_lag": 1, "cost_bps": 0.0})
    assert {"spread", "fees", "impact_or_slippage"} <= set(r.missing_required)


def test_ml_adapter_delay_zero_is_optimistic_for_every_convention():
    from src.ml import execution as ex

    for conv in ("next_close", "next_open", "same_close_auction"):
        spec = ex.ExecutionSpec(convention=conv, delay=0)
        r = asm.from_execution_spec(spec)
        assert r.claim_level == "optimistic" and not r.realistic_claim_allowed, conv


def test_ml_adapter_default_is_modelled_and_its_default_impact_is_listed_as_assumed():
    from src.ml import execution as ex

    r = asm.from_execution_spec(ex.ExecutionSpec())
    assert r.claim_level == "modelled"
    assert any("Market impact" in s and "ASSUMED" in s for s in r.simulated_assumptions)
    # without volume there is no impact / volume limit: simplified
    assert asm.from_execution_spec(ex.ExecutionSpec(), has_volume=False).claim_level == "simplified"
    # a short book without borrow data cannot be realistic
    assert asm.from_execution_spec(ex.ExecutionSpec(), has_shorts=True).claim_level == "simplified"


def test_ml_adapter_unknown_convention_is_not_realistic():
    from src.ml import execution as ex

    spec = ex.ExecutionSpec()
    object.__setattr__(spec, "convention", "teleport")
    r = asm.from_execution_spec(spec)
    assert r.claim_level == "optimistic"


def _engine_costs(**kw):
    from src.engine import CommissionModel, CostSchedule, SlippageModel, SpreadModel
    from src.engine.costs import ImpactModel

    return CostSchedule().set("equity", commission=CommissionModel(bps=kw.get("comm", 1.0)), spread=SpreadModel(fallback_bps=kw.get("spread", 2.0)), slippage=SlippageModel(bps=kw.get("slip", 1.0)),
                              impact=ImpactModel(kind=kw.get("impact", "sqrt")))


def test_event_engine_default_policy_is_next_close_and_modelled_with_all_frictions():
    from src.engine import EngineConfig, LiquidityModel

    r = asm.from_engine_config(EngineConfig(), _engine_costs(), LiquidityModel(max_participation=0.1))
    assert r.claim_level == "modelled" and r.fill["effective"] == "next_close"


@pytest.mark.xfail(strict=True, reason="DEFECT A6 (medium): from_engine_config ignores EngineConfig.fill_policy / latency. With fill_policy='latency' and latency='0s' the event engine fills an order decided at the close at that SAME "
                   "close price (verified by running the engine, see test_event_engine_latency_zero_really_fills_at_the_decision_close) but the audit hard-codes 'next_close', lag 1, and the study is called 'modelled' and "
                   "realistic.")
def test_event_engine_latency_zero_fill_policy_must_not_be_called_realistic():
    from src.engine import EngineConfig, LiquidityModel

    cfg = EngineConfig(fill_policy="latency", latency="0s")
    r = asm.from_engine_config(cfg, _engine_costs(), LiquidityModel(max_participation=0.1))
    assert not r.realistic_claim_allowed


def test_event_engine_latency_zero_really_fills_at_the_decision_close():
    """The fact behind defect A6 (kept as a passing test so that the defect is demonstrated, not assumed)."""
    from src.engine import CommissionModel, CostSchedule, Engine, EngineConfig, FinancingModel, Schedule, SpreadModel, Strategy, Target
    from src.instruments import Instrument, InstrumentRegistry
    from src.marketdata import events_from_prices

    warnings.filterwarnings("ignore")
    idx = pd.bdate_range("2024-01-02", periods=8)
    px = pd.DataFrame({"A": 100.0 * np.exp(np.cumsum(np.r_[0.0, 0.02 * np.ones(7)]))}, index=idx)
    reg = InstrumentRegistry([Instrument(instrument_id="A", asset_class="equity", instrument_type="equity", currency="USD", calendar="WEEKDAY", lot_size=1e-6)])

    class Strat(Strategy):
        name = "s"
        schedule = Schedule("daily", "16:30", 4, "WEEKDAY")

        def on_schedule(self, ctx):
            if pd.Timestamp(ctx.ts).normalize() == idx[2]:
                ctx.set_targets([Target("A", weight=0.5)])

    out = {}
    for pol, lat in (("next_event", "0s"), ("latency", "0s")):
        cfg = EngineConfig(start=idx[0], end=idx[-1] + pd.Timedelta(hours=23, minutes=59), initial_cash={"USD": 1e6}, fill_policy=pol, latency=lat)
        costs = CostSchedule().set("equity", commission=CommissionModel(bps=0.0), spread=SpreadModel(fallback_bps=0.0, min_half_ticks=0.0))
        res = Engine(reg, events_from_prices(px, "bar", "16:00"), [Strat()], cfg, costs, FinancingModel(borrow_spread=0.0)).run()
        out[(pol, lat)] = float(res.fills.reset_index(drop=True).iloc[0]["price"])
    assert out[("next_event", "0s")] == pytest.approx(px["A"].iloc[3], rel=1e-12)             # the next close
    assert out[("latency", "0s")] == pytest.approx(px["A"].iloc[2], rel=1e-12)                # the decision close itself


def test_execution_plan_reader_maps_conventions():
    from src.research.contracts import ExecutionPlan

    d = pd.Timestamp("2024-03-01 16:00")
    p = ExecutionPlan("p", "d", d, d + pd.Timedelta(days=1), "next_close", (), {"spread": 2.0, "unknown_cost": 1.0}, ("a",))
    r = asm.from_execution_plan(p)
    assert r.fill["effective"] == "next_close"
    assert [c["status"] for c in r.components if c["component"] == "spread"] == ["assumed"]
    p0 = ExecutionPlan("p", "d", d, d, "same_close_assumed", (), {"spread": 2.0}, ("same-close: optimistic",))
    assert asm.from_execution_plan(p0).claim_level == "optimistic"


def test_presentation_label_never_says_realistic_for_optimistic():
    for conv, lag in (("same_close_assumed", 0), ("next_close", 0), ("arrival_price", 1)):
        label = asm.presentation_label(asm.audit_assumptions(conv, lag, full("calibrated", GOOD_EVIDENCE)))
        assert "OPTIMISTIC" in label and "ealistic" not in label.replace("NOT REALISTIC", "")


def test_statement_for_optimistic_says_not_realistic():
    r = asm.audit_assumptions("same_close_assumed", 0, full())
    assert r.statement.startswith("NOT REALISTIC")
    assert r.blockers


def test_synthetic_data_status_adds_a_warning_but_does_not_change_the_level():
    r = asm.audit_assumptions("next_close", 1, full(), data_status="Synthetic demo")
    assert r.claim_level == "modelled" and any("not a market" in w for w in r.warnings)


def test_conventions_registry_is_consistent_with_the_plan_contract():
    from src.research.contracts import FILL_CONVENTIONS

    for c in asm.CONVENTIONS.values():
        assert c.plan_convention in FILL_CONVENTIONS
        assert (c.realism == "optimistic") == (not c.obtainable)
        assert (c.min_lag_sessions == 0) == (c.realism == "optimistic")
    assert math.isfinite(1.0)
