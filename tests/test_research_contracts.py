"""The research contracts: every rule rejects the record that breaks it with a message naming the rule, valid records round-trip to JSON-safe dictionaries, and the adapters build valid contracts from the
platform's own records (an ML experiment report, ledger commitments and settlements, sequential evidence)."""

from __future__ import annotations

import json
import warnings

import pandas as pd
import pytest

from src.ml import prospective as pr
from src.ml import registry as rg
from src.research import contracts as C
from tests.ml_helpers import make_bundle
from tests.test_ml_portfolio_allocation_api import BASE
from tests.test_webapp_assets_ml import _app, finished

warnings.filterwarnings("ignore")
T0 = pd.Timestamp("2030-03-01")
PROV = C.Provenance(source="platform", content_hash="abc", observed_through="2030-02-27", available_through="2030-02-28")


def alpha(**kw):
    base = dict(asset="A", as_of=T0, horizon_days=5, value=0.01, unit="simple_return", model_version="m1", provenance=PROV, uncertainty_sd=0.02, assumptions=("test fixture: Gaussian forecast error",))
    return C.AlphaForecast(**{**base, **kw})


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ time-integrity rules
def test_data_cannot_be_available_before_it_was_observed_nor_after_the_decision():
    with pytest.raises(C.ContractError, match="before it was observed"):
        C.Provenance(source="platform", observed_through="2030-02-28", available_through="2030-02-27")
    with pytest.raises(C.ContractError, match="look-ahead"):
        C.DataSnapshot(snapshot_id="s", as_of="2030-02-27", universe=("A",), fields=("close",), provenance=PROV)
    assert C.DataSnapshot(snapshot_id="s", as_of=T0, universe=("A",), fields=("close",), provenance=PROV).as_of == T0
    with pytest.raises(C.ContractError, match="content hash"):
        C.DataSnapshot(snapshot_id="s", as_of=T0, universe=("A",), fields=("close",), provenance=C.Provenance(source="platform"))
    assert C.DataSnapshot(snapshot_id="s", as_of=T0, universe=("A",), fields=("x",), provenance=C.Provenance(source="simulated"))


def test_a_feature_known_after_the_decision_is_look_ahead():
    with pytest.raises(C.ContractError, match="look-ahead.*\\['f2'\\]"):
        C.FeatureSet(feature_set_id="f", snapshot_id="s", as_of=T0, known_at={"f1": "2030-02-28", "f2": "2030-03-02"})
    assert C.FeatureSet(feature_set_id="f", snapshot_id="s", as_of=T0, known_at={"f1": "2030-03-01"}).leakage_checked is False


def test_a_smoothed_regime_probability_cannot_drive_a_decision():
    with pytest.raises(C.ContractError, match="smoothed.*cannot be used for a decision"):
        C.MarketState(as_of=T0, regime_probabilities={"calm": 0.7, "stress": 0.3}, probability_kind="smoothed")
    assert C.MarketState(as_of=T0, regime_probabilities={"calm": 0.7, "stress": 0.3}, probability_kind="smoothed", intended_use="retrospective")
    assert C.MarketState(as_of=T0, regime_probabilities={"calm": 0.7, "stress": 0.3}, probability_kind="filtered")
    with pytest.raises(C.ContractError, match="sum to one"):
        C.MarketState(as_of=T0, regime_probabilities={"a": 0.5, "b": 0.2}, probability_kind="filtered")


def test_every_forecast_carries_horizon_uncertainty_version_and_provenance():
    f = alpha()
    assert f.target_time == T0 + pd.Timedelta(days=5)
    for kw, text in (({"horizon_days": 0}, "positive"), ({"model_version": ""}, "model_version"), ({"unit": "vibes"}, "unit"), ({"value": float("nan")}, "finite"), ({"uncertainty_sd": None}, "uncertainty"),
                     ({"uncertainty_sd": -1.0}, "non-negative"), ({"as_of": "2030-02-27"}, "look-ahead")):
        with pytest.raises(C.ContractError, match=text):
            alpha(**kw)
    assert alpha(uncertainty_status="not_estimated", uncertainty_sd=None).uncertainty_status == "not_estimated"
    with pytest.raises(C.ContractError, match="not_estimated"):
        alpha(uncertainty_status="not_estimated", uncertainty_sd=0.1)


def test_quantile_forecasts_cannot_cross_and_risk_forecasts_keep_es_above_var():
    ok = dict(asset="A", as_of=T0, horizon_days=1, model_version="m", provenance=PROV, assumptions=("test fixture: quantiles of a fixed density",))
    C.DistributionForecast(**ok, levels=(0.1, 0.5, 0.9), values=(-0.02, 0.0, 0.03))
    with pytest.raises(C.ContractError, match="not decrease"):
        C.DistributionForecast(**ok, levels=(0.1, 0.5, 0.9), values=(-0.02, 0.01, 0.0))
    with pytest.raises(C.ContractError, match="strictly increase"):
        C.DistributionForecast(**ok, levels=(0.5, 0.1), values=(0.0, 0.1))
    with pytest.raises(C.ContractError, match="either quantiles"):
        C.DistributionForecast(**ok, levels=(0.1, 0.9), values=(0.0, 0.1), samples=tuple(range(20)))
    C.RiskForecast(as_of=T0, horizon_days=1, volatility=0.01, model_version="m", provenance=PROV, assumptions=("test fixture: normal innovations",), var={0.99: 0.03}, es={0.99: 0.04})
    with pytest.raises(C.ContractError, match="at least the VaR"):
        C.RiskForecast(as_of=T0, horizon_days=1, volatility=0.01, model_version="m", provenance=PROV, assumptions=("test fixture: normal innovations",), var={0.99: 0.03}, es={0.99: 0.02})
    with pytest.raises(C.ContractError, match="needs the VaR"):
        C.RiskForecast(as_of=T0, horizon_days=1, volatility=0.01, model_version="m", provenance=PROV, assumptions=("test fixture: normal innovations",), var={0.99: 0.03}, es={0.975: 0.04})


def test_evidence_is_labelled_and_simulated_data_is_never_prospective():
    kw = dict(claim="mean > 0", method="betting_e_process", statistic={"final_e": 30.0}, assumptions=("bounded",), n_observations=100, as_of=T0)
    C.ResearchEvidence(**kw, kind="historical", provenance=PROV)
    with pytest.raises(C.ContractError, match="simulated data cannot be prospective"):
        C.ResearchEvidence(**kw, kind="prospective", provenance=C.Provenance(source="simulated"))
    with pytest.raises(C.ContractError, match="kind must be"):
        C.ResearchEvidence(**kw, kind="backtest", provenance=PROV)
    with pytest.raises(C.ContractError, match="assumptions"):
        C.ResearchEvidence(**{**kw, "assumptions": ()}, kind="historical", provenance=PROV)


def test_a_decision_must_satisfy_the_constraints_it_declares():
    ok = dict(decision_id="d", as_of=T0, objective="min var", solver_status="optimal")
    C.PortfolioDecision(**ok, weights={"A": 0.6, "B": 0.4}, constraints={"long_only": True, "max_weight": 0.7, "fully_invested": True})
    for w, c, text in (({"A": 1.2, "B": -0.2}, {"long_only": True}, "long-only"), ({"A": 0.8, "B": 0.2}, {"max_weight": 0.7}, "maximum-weight"), ({"A": 0.9, "B": 0.9}, {"max_gross": 1.0}, "gross"),
                       ({"A": 0.3, "B": 0.3}, {"fully_invested": True}, "fully invested")):
        with pytest.raises(C.ContractError, match=text):
            C.PortfolioDecision(**ok, weights=w, constraints=c)
    C.PortfolioDecision(**{**ok, "solver_status": "infeasible"}, weights={"A": 1.2, "B": -0.2}, constraints={"long_only": True})                # an infeasible run reports what it has; it does not claim the constraints hold
    with pytest.raises(C.ContractError, match="solver_status"):
        C.PortfolioDecision(**{**ok, "solver_status": "great"}, weights={"A": 1.0})


def test_execution_never_assumes_the_close_that_generated_the_signal_without_saying_so():
    ok = dict(plan_id="p", decision_id="d", decision_time=T0, orders=())
    C.ExecutionPlan(**ok, first_fill_time=T0 + pd.Timedelta(days=1), fill_convention="next_open")
    with pytest.raises(C.ContractError, match="before the decision|precede"):
        C.ExecutionPlan(**ok, first_fill_time=T0 - pd.Timedelta(hours=1), fill_convention="next_open")
    with pytest.raises(C.ContractError, match="executes after the decision"):
        C.ExecutionPlan(**ok, first_fill_time=T0, fill_convention="next_close")
    with pytest.raises(C.ContractError, match="optimistic"):
        C.ExecutionPlan(**ok, first_fill_time=T0, fill_convention="same_close_assumed")
    C.ExecutionPlan(**ok, first_fill_time=T0, fill_convention="same_close_assumed", simulated_assumptions=("fills at the same close that generated the signal",))
    with pytest.raises(C.ContractError, match="fill_convention"):
        C.ExecutionPlan(**ok, first_fill_time=T0, fill_convention="teleport")


def test_an_outcome_cannot_precede_its_horizon_and_a_model_cannot_forecast_its_own_training_period():
    f = alpha()
    C.RealisedOutcome(outcome_id="o", subject_id="s", realised_at=f.target_time, outcomes={"A": 0.01}).check_after(f)
    with pytest.raises(C.ContractError, match="not yet observable"):
        C.RealisedOutcome(outcome_id="o", subject_id="s", realised_at=f.target_time - pd.Timedelta(days=1), outcomes={"A": 0.01}).check_after(f)
    m = C.ModelArtifact(artifact_id="a", kind="ridge", version="m1", fit_cutoff="2030-02-28", config_hash="h")
    m.check_can_forecast(f)
    with pytest.raises(C.ContractError, match="not after it"):
        C.ModelArtifact(artifact_id="a", kind="ridge", version="m1", fit_cutoff="2030-03-01", config_hash="h").check_can_forecast(f)
    with pytest.raises(C.ContractError, match="not this artifact's version"):
        C.ModelArtifact(artifact_id="a", kind="ridge", version="m2", fit_cutoff="2030-02-28", config_hash="h").check_can_forecast(f)


def test_contracts_are_immutable_and_round_trip_to_json():
    f = alpha()
    with pytest.raises(Exception):
        f.value = 5.0                                                                                       # frozen
    d = C.to_dict(f)
    assert json.loads(json.dumps(d, allow_nan=False))["asset"] == "A" and d["as_of"].startswith("2030-03-01")
    cat = C.catalog()
    assert {c["name"] for c in cat} >= {"DataSnapshot", "FeatureSet", "MarketState", "AlphaForecast", "DistributionForecast", "RiskForecast", "ResearchEvidence", "PortfolioDecision", "ExecutionPlan", "RealisedOutcome",
                                        "ModelArtifact", "ExperimentManifest"} and all(c["fields"] and c["doc"] for c in cat)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ adapters over the platform's own records
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("contracts")
    bundle = make_bundle(n_assets=3, n=900, seed=3, alpha=1.0, macro=False)
    app = _app(tmp, lambda config: bundle, root=tmp)
    exp = finished(app, app.extra_post["/api/ml/train"]({**BASE, "name": "contract run", "mode": "development"}))
    return app, exp


def test_an_experiment_report_becomes_a_valid_manifest(trained):
    app, exp = trained
    m = C.manifest_from_report(exp["report"])
    assert m.experiment_id == exp["id"] and m.config_hash == exp["report"]["config_hash"] and m.evidence_kind == "historical" and m.dataset_key == exp["report"]["dataset_key"]
    json.dumps(C.to_dict(m), allow_nan=False)


def test_ledger_commitments_and_settlements_become_forecasts_decisions_and_outcomes(tmp_path):
    reg = rg.Registry(tmp_path / "ml")
    d = pd.Timestamp("2030-01-02")
    at = d.normalize().timestamp() + 9 * 3600
    forecasts = {"A": 0.01, "B": -0.02, "C": 0.005}
    c = pr.commit(reg, strategy_version="s-v1", decision_ts=d, universe_version="u1", horizon=5, forecasts=forecasts, weights={"A": 0.6, "B": 0.0, "C": 0.4}, data_cutoff="2030-01-01", fit_cutoff="2029-12-28",
                  model_created="2029-12-29", actor="t", now=at)
    s = pr.settle(reg, c["commitment_id"], {"A": 0.02, "B": -0.01, "C": 0.0}, actor="t", now=at + 9 * 86400)
    rows = pr._rows(reg, "s-v1")
    sets = pr._settlements(reg, [rows[0]["commitment_id"]])[rows[0]["commitment_id"]]
    fs = C.forecasts_from_commitment(rows[0])
    assert len(fs) == 3 and all(f.unit == "rank_score" and f.uncertainty_status == "not_estimated" and f.horizon_days == 5 and f.model_version == "s-v1" for f in fs)
    dec = C.decision_from_commitment(rows[0])
    assert abs(sum(dec.weights.values()) - 1.0) < 1e-9 and dec.solver_status == "not_applicable"
    out = C.outcome_from_settlement(rows[0], sets[0])
    assert out.vintage == "first" and out.subject_id == rows[0]["commitment_id"] and s["status"] == "settled"
    assert C.forecasts_from_commitment({**rows[0], "weights": None})[0] and C.decision_from_commitment({**rows[0], "weights": None}) is None


def test_sequential_evidence_becomes_research_evidence_with_the_methods_own_assumptions():
    import numpy as np

    from src.validation import evidence_engine as ee

    out = ee.series_evidence(np.random.default_rng(1).uniform(-1, 1, 200) + 0.2, -1.5, 1.5)
    ev = C.evidence_from_sequential({**out["mixture"], "method": "betting_e_process"}, "mean excess return is positive", T0)
    assert ev.kind == "historical" and ev.n_observations == 200 and any("conditional mean" in a for a in ev.assumptions) and ev.statistic["final_e"] > 20
    with pytest.raises(C.ContractError, match="simulated data cannot be prospective"):
        C.evidence_from_sequential({**out["mixture"]}, "x", T0, source="simulated", kind="prospective")
