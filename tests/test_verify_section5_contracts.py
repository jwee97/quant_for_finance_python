"""Independent verification of the section 5.2 contracts: each documented rule at its boundary, both sides, plus the 'every forecast carries horizon, timestamp, uncertainty, model version, provenance and assumptions' requirement."""
from __future__ import annotations

import pandas as pd
import pytest

from src.research import contracts as C

P = C.Provenance(source="platform", content_hash="h", observed_through="2030-02-27", available_through="2030-02-28")
SIM = C.Provenance(source="simulated")


def alpha(**kw):
    base = dict(asset="A", as_of="2030-03-01", horizon_days=5, value=0.01, unit="simple_return", model_version="m1", provenance=P, uncertainty_sd=0.02)
    base.update(kw)
    return C.AlphaForecast(**base)


def test_alpha_forecast_boundaries():
    alpha()
    alpha(provenance=C.Provenance(source="platform", content_hash="h", observed_through="2030-02-28", available_through="2030-03-01"))      # available exactly at as_of: allowed
    with pytest.raises(C.ContractError):
        alpha(provenance=C.Provenance(source="platform", content_hash="h", observed_through="2030-02-28", available_through="2030-03-01 00:00:01"))
    for kw in (dict(horizon_days=0), dict(horizon_days=-1), dict(horizon_days=float("nan")), dict(value=float("inf")), dict(unit="vibes"), dict(uncertainty_sd=-0.0001), dict(uncertainty_status="guess"),
               dict(uncertainty_status="not_estimated"), dict(uncertainty_sd=None), dict(scale="ppm"), dict(unit="rank_score", scale="bps"), dict(asset=""), dict(model_version="")):
        with pytest.raises((C.ContractError, ValueError, TypeError)):
            alpha(**kw)
    assert alpha(uncertainty_status="not_estimated", uncertainty_sd=None).uncertainty_status == "not_estimated"
    assert alpha(value=150.0, scale="bps").value_decimal == pytest.approx(0.015) and alpha(value=1.5, scale="percent").value_decimal == pytest.approx(0.015)
    assert alpha().target_time == pd.Timestamp("2030-03-06")
    with pytest.raises(Exception):
        alpha().value = 1.0                                                                       # immutable


def test_distribution_and_risk_forecast_rules():
    ok = dict(asset="A", as_of="2030-03-01", horizon_days=5, model_version="m", provenance=SIM)
    C.DistributionForecast(**ok, levels=(0.1, 0.5, 0.9), values=(-0.02, 0.0, 0.03))
    C.DistributionForecast(**ok, levels=(0.1, 0.5), values=(0.0, 0.0))                           # ties allowed, crossing not
    for lv, vs in (((0.1, 0.5, 0.9), (0.0, -0.01, 0.03)), ((0.5, 0.1), (0.0, 1.0)), ((0.0, 0.5), (0.0, 1.0)), ((0.1, 1.0), (0.0, 1.0)), ((0.1,), (0.0,)), ((0.1, 0.5), (0.0, float("nan")))):
        with pytest.raises(C.ContractError):
            C.DistributionForecast(**ok, levels=lv, values=vs)
    with pytest.raises(C.ContractError):
        C.DistributionForecast(**ok, levels=(0.1, 0.5), values=(0.0, 1.0), samples=tuple(range(20)))
    r = dict(as_of="2030-03-01", horizon_days=1, volatility=0.01, model_version="m", provenance=SIM)
    C.RiskForecast(**r, var={0.95: 0.02}, es={0.95: 0.02})                                    # ES == VaR allowed
    for var, es in (({0.95: 0.02}, {0.95: 0.0199}), ({0.95: 0.02}, {0.99: 0.05}), ({0.4: 0.02}, {}), ({0.95: -0.02}, {})):
        with pytest.raises(C.ContractError):
            C.RiskForecast(**r, var=var, es=es)


def test_market_state_filtered_vs_smoothed_and_probability_sum():
    C.MarketState("2030-03-01", {"a": 0.5, "b": 0.5}, "filtered")
    C.MarketState("2030-03-01", {"a": 0.5, "b": 0.5}, "smoothed", intended_use="retrospective")
    for kw in (dict(regime_probabilities={"a": 0.5, "b": 0.5}, probability_kind="smoothed"), dict(regime_probabilities={"a": 0.5, "b": 0.6}, probability_kind="filtered"), dict(regime_probabilities={"a": -0.1, "b": 1.1}, probability_kind="filtered"),
               dict(regime_probabilities={}, probability_kind="filtered"), dict(regime_probabilities={"a": 1.0}, probability_kind="oracle")):
        with pytest.raises(C.ContractError):
            C.MarketState("2030-03-01", **kw)


def test_feature_set_lookahead_boundary():
    C.FeatureSet("f", "s", "2030-03-01", {"x": "2030-03-01"})
    with pytest.raises(C.ContractError):
        C.FeatureSet("f", "s", "2030-03-01", {"x": "2030-03-01 00:00:01"})
    with pytest.raises(C.ContractError):
        C.FeatureSet("f", "s", "2030-03-01", {})


def test_snapshot_rules():
    C.DataSnapshot("s", "2030-03-01", ("A",), ("close",), P)
    with pytest.raises(C.ContractError):
        C.DataSnapshot("s", "2030-02-27", ("A",), ("close",), P)                                  # as_of before the data became available
    with pytest.raises(C.ContractError):
        C.DataSnapshot("s", "2030-03-01", ("A",), ("close",), C.Provenance(source="platform"))   # real data needs a hash
    with pytest.raises(C.ContractError):
        C.DataSnapshot("s", "2030-03-01", (), ("close",), P)
    with pytest.raises(C.ContractError):
        C.Provenance(source="platform", content_hash="h", observed_through="2030-03-02", available_through="2030-03-01")


def test_decision_constraints_notional_and_currency():
    D = dict(decision_id="d", as_of="2030-03-01", objective="mv", solver_status="optimal")
    C.PortfolioDecision(**D, weights={"A": 0.6, "B": 0.4}, constraints={"long_only": True, "fully_invested": True, "max_weight": 0.6}, currency="USD", notional=1e6)
    for w, c, extra in (({"A": 1.2, "B": -0.2}, {"long_only": True}, {}), ({"A": 0.7, "B": 0.3}, {"max_weight": 0.6}, {}), ({"A": 0.6, "B": 0.5}, {"max_gross": 1.0}, {}), ({"A": 0.5, "B": 0.4}, {"fully_invested": True}, {}),
                        ({"A": 1.0}, {}, {"notional": 100.0}), ({"A": 1.0}, {}, {"currency": "USD"}), ({"A": 1.0}, {}, {"currency": "usd", "notional": 1.0}), ({"A": 1.0}, {}, {"currency": "USD", "notional": -5.0}),
                        ({}, {}, {}), ({"A": float("nan")}, {}, {})):
        with pytest.raises(C.ContractError):
            C.PortfolioDecision(**D, weights=w, constraints=c, **extra)
    C.PortfolioDecision(**{**D, "solver_status": "infeasible"}, weights={"A": 5.0}, constraints={"long_only": True, "max_weight": 0.1})   # constraints are checked only for a solved decision


def test_execution_plan_conventions():
    base = dict(plan_id="p", decision_id="d", decision_time="2030-03-01 16:00", orders=())
    C.ExecutionPlan(**base, first_fill_time="2030-03-04 16:00", fill_convention="next_close")
    C.ExecutionPlan(**base, first_fill_time="2030-03-01 16:00", fill_convention="same_close_assumed", simulated_assumptions=("same close fill assumed",))
    for kw in (dict(first_fill_time="2030-03-01 16:00", fill_convention="next_close"), dict(first_fill_time="2030-03-01 15:59", fill_convention="next_close"), dict(first_fill_time="2030-03-04", fill_convention="vibes"),
               dict(first_fill_time="2030-03-01 16:00", fill_convention="same_close_assumed")):
        with pytest.raises(C.ContractError):
            C.ExecutionPlan(**base, **kw)


def test_outcome_and_model_artifact_time_rules():
    f = alpha()
    C.RealisedOutcome("o", "d", "2030-03-06", {"r": 0.01}).check_after(f)
    with pytest.raises(C.ContractError):
        C.RealisedOutcome("o", "d", "2030-03-05 23:59", {"r": 0.01}).check_after(f)
    with pytest.raises(C.ContractError):
        C.RealisedOutcome("o", "d", "2030-03-06", {"r": float("nan")})
    art = C.ModelArtifact("m", "ridge", "v1", "2030-02-28", "cfg")
    art.check_can_forecast(alpha(model_version="v1"))
    with pytest.raises(C.ContractError):
        art.check_can_forecast(alpha(model_version="v2"))


@pytest.mark.xfail(strict=True, reason="DEFECT: ModelArtifact.fit_cutoff is 'the last day of data' but check_can_forecast compares it as midnight, so a forecast stamped 09:00 on the cutoff day (before that day's close, which the fit already used) passes as if no look-ahead")
def test_forecast_on_the_cutoff_day_before_the_close_is_look_ahead():
    art = C.ModelArtifact("m", "ridge", "v1", "2030-02-28", "cfg")
    with pytest.raises(C.ContractError):
        art.check_can_forecast(alpha(model_version="v1", as_of="2030-02-28 09:00", provenance=SIM))


def test_evidence_kinds_and_assumptions():
    kw = dict(claim="c", method="m", statistic={}, n_observations=10, as_of="2030-03-01")
    C.ResearchEvidence(**kw, kind="historical", assumptions=("a",), provenance=P)
    with pytest.raises(C.ContractError):
        C.ResearchEvidence(**kw, kind="historical", assumptions=(), provenance=P)
    with pytest.raises(C.ContractError):
        C.ResearchEvidence(**kw, kind="prospective", assumptions=("a",), provenance=SIM)
    with pytest.raises(C.ContractError):
        C.ResearchEvidence(**kw, kind="oracle", assumptions=("a",), provenance=P)


@pytest.mark.xfail(strict=True, reason="DEFECT (S5.2.13): a forecast 'carries data provenance' only nominally: Provenance(source='platform') with no hash, dataset key, lineage or times is accepted on an AlphaForecast (DataSnapshot demands a hash, forecasts do not), and assumptions may be empty")
def test_a_forecast_from_real_data_must_identify_its_data():
    with pytest.raises(C.ContractError):
        alpha(provenance=C.Provenance(source="platform"))


@pytest.mark.xfail(strict=True, reason="DEFECT (S5.2.06): RiskForecast.var/es need numeric level keys but JSON object keys are always strings, so a RiskForecast with VaR/ES can never be validated through the API or the UI (the card's own RiskForecast sample is refused: 'level must be a number, got '0.95'')")
def test_riskforecast_with_var_and_es_validates_through_the_json_api():
    from src.webapp.datacontracts_api import DataContractsApi
    rec = {"as_of": "2030-03-01", "horizon_days": 1, "volatility": 0.012, "model_version": "r1", "provenance": {"source": "simulated"}, "var": {"0.95": 0.02}, "es": {"0.95": 0.027}}
    assert DataContractsApi().validate({"contract": "RiskForecast", "record": rec})["valid"] is True
