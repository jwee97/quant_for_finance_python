"""Section 5 round-4 independent verification: split-ratio validation (library, HTTP), typed statistic / constraints / metrics / outcomes values, manifest_from_report, and the TRUTH of the assumptions the portfolio
engine states for each scenario generator (each claim is checked against what the engine computes). Strict xfails pin defects found in round 4; never weaken them."""
from __future__ import annotations

import copy
import decimal
import fractions
import warnings

import numpy as np
import pandas as pd
import pytest

from src.data import health as h
from src.portfolio.engine import distributional as dist
from src.research import contracts as C
from src.research import datalayer as dl
from src.research import integrity as it
from tests.test_pfe_api import app, post  # noqa: F401
from tests.test_verify_section5_round3_api import CLEAN, SEEDS, _call

warnings.filterwarnings("ignore")
P = C.Provenance(source="simulated")
IDX = pd.bdate_range("2020-01-01", periods=10)
CLOSE = pd.Series(np.arange(10.0, 20.0), index=IDX)
BAD_RATIOS = [0, -2, float("nan"), float("inf"), -float("inf"), 1e9, 1e6 + 1, 1e-300 * 0 - 1, None]


# ------------------------------------------------------------------------------------------------------------------------------ split ratio: finite, > 0, <= 1e6
@pytest.mark.parametrize("ratio", BAD_RATIOS, ids=repr)
def test_integrity_corporate_actions_library_refuses_bad_ratios(ratio):
    with pytest.raises(ValueError):
        it.corporate_actions(CLOSE, pd.DataFrame({"date": [IDX[5]], "ratio": [ratio]}))


@pytest.mark.parametrize("ratio", [0, -2, float("nan"), float("inf"), 1e9, 1e6 + 1, True, "2", None, [2], {"a": 1}, 10 ** 400, "1e400"], ids=repr)
def test_integrity_corporate_actions_http_route_refuses_bad_ratios_with_a_400_never_a_500(ratio):
    body = copy.deepcopy(SEEDS[("dc", "integrity", "corp")])
    body["splits"][0]["ratio"] = ratio
    with pytest.raises(CLEAN):
        _call(("dc", "integrity", "corp"), body)


@pytest.mark.parametrize("ratio", [1e-9, 0.5, 2.0, 20.0, 1e6])
def test_integrity_corporate_actions_accepts_legitimate_ratios(ratio):
    body = copy.deepcopy(SEEDS[("dc", "integrity", "corp")])
    body["splits"][0]["ratio"] = ratio
    assert _call(("dc", "integrity", "corp"), body)["check"] == "corporate_actions"


@pytest.mark.parametrize("ratio", [0, -2, float("inf"), 1e9, 1e6 + 1])
def test_health_check_corporate_actions_refuses_bad_ratios(ratio):
    with pytest.raises(ValueError, match="split ratio"):
        h.check_corporate_actions(CLOSE, None, pd.DataFrame({"date": [IDX[5]], "ratio": [ratio]}))


@pytest.mark.parametrize("ratio", [float("nan"), float("inf"), True, 1e9, 1e6 + 1])
def test_adjust_prices_library_refuses_non_finite_or_absurd_split_values(ratio):
    with pytest.raises(ValueError):
        dl.adjust_prices(CLOSE, pd.DataFrame({"ex_date": [IDX[5]], "kind": ["split"], "value": [ratio]}))


@pytest.mark.parametrize("ratio", [float("nan"), float("inf"), True, 1e9, 1e6 + 1])
def test_adjust_http_route_refuses_non_finite_or_absurd_split_values(ratio):
    body = copy.deepcopy(SEEDS[("dl", "adjust", "a")])
    body["actions"][0]["value"] = ratio
    with pytest.raises(CLEAN):
        _call(("dl", "adjust", "a"), body)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_adjust_prices_refuses_non_finite_dividends(value):
    with pytest.raises(ValueError):
        dl.adjust_prices(CLOSE, pd.DataFrame({"ex_date": [IDX[5]], "kind": ["dividend"], "value": [value]}))


@pytest.mark.parametrize("ratio", [2.0, 3.0, 0.5, 10.0])
def test_adjust_prices_split_factor_is_exact(ratio):
    out = dl.adjust_prices(CLOSE, pd.DataFrame({"ex_date": [IDX[5]], "kind": ["split"], "value": [ratio]}))
    assert out["factor"].iloc[:5].tolist() == pytest.approx([1.0 / ratio] * 5) and out["factor"].iloc[5:].tolist() == [1.0] * 5


def test_split_ratio_types_are_strict_in_the_library():
    refused = 0
    for r in ("2", True, None, float("nan")):
        for call in (lambda r=r: it.corporate_actions(CLOSE, pd.DataFrame({"date": [IDX[5]], "ratio": [r]})), lambda r=r: h.check_corporate_actions(CLOSE, None, pd.DataFrame({"date": [IDX[5]], "ratio": [r]}))):
            try:
                call()
            except ValueError:
                refused += 1
    assert refused == 8


# ------------------------------------------------------------------------------------------------------------------------------ typed statistic / constraints / metrics / outcomes
def _evidence(v):
    return C.ResearchEvidence(claim="c", kind="historical", method="m", statistic={"e": v}, assumptions=("a",), n_observations=10, as_of="2030-03-01", provenance=P)


def _decision(v):
    return C.PortfolioDecision(decision_id="d", as_of="2030-03-01", weights={"A": 1.0}, objective="o", solver_status="optimal", constraints={"long_only": True, "x": v})


def _artifact(v):
    return C.ModelArtifact(artifact_id="m", kind="k", version="v", fit_cutoff="2030-01-01", config_hash="h", metrics={"m": v})


def _outcome(v):
    return C.RealisedOutcome(outcome_id="o", subject_id="s", realised_at="2030-03-02", outcomes={"A": v})


MAKERS = {"statistic": _evidence, "constraints": _decision, "metrics": _artifact}
ACCEPTED = [3, 3.5, np.float64(3.5), np.float32(3.5), np.int64(3), decimal.Decimal("3.5"), fractions.Fraction(1, 2), 0, -0.0, 1e308]
FLAGS = [True, False, None, np.bool_(True)]
REFUSED = ["3.5", "", float("nan"), float("inf"), -float("inf"), np.float64("nan"), {"a": 1}, [1], (1,), np.array([1.0, 2.0]), 1 + 2j, pd.Timedelta(1), pd.Timestamp("2030-01-01"), decimal.Decimal("NaN"), decimal.Decimal("Infinity")]


@pytest.mark.parametrize("name", MAKERS)
@pytest.mark.parametrize("v", ACCEPTED, ids=repr)
def test_finite_numbers_of_every_numeric_type_are_accepted_in_maps(name, v):
    MAKERS[name](v)


@pytest.mark.parametrize("name", MAKERS)
@pytest.mark.parametrize("v", FLAGS, ids=repr)
def test_flags_and_none_are_legitimate_map_values(name, v):
    MAKERS[name](v)


@pytest.mark.parametrize("name", MAKERS)
@pytest.mark.parametrize("v", REFUSED, ids=repr)
def test_non_numbers_in_statistic_constraints_metrics_are_refused_with_a_contract_error(name, v):
    with pytest.raises(C.ContractError):
        MAKERS[name](v)


@pytest.mark.parametrize("name", list(MAKERS) + ["outcomes"])
def test_huge_integers_give_a_contract_error(name):
    with pytest.raises(C.ContractError):
        ({**MAKERS, "outcomes": _outcome})[name](10 ** 400)


@pytest.mark.parametrize("v", ["0.1", "1e-2", "", True, None, float("nan"), float("inf"), [0.1], {"a": 1}])
def test_realised_outcome_numeric_strings_and_non_numbers_are_refused(v):
    with pytest.raises(C.ContractError):
        _outcome(v)


@pytest.mark.parametrize("v", [0.1, 0, np.float64(0.1), decimal.Decimal("0.1"), -0.0])
def test_realised_outcome_accepts_numbers(v):
    _outcome(v)


def test_realised_outcome_refuses_numpy_bool_like_python_bool():
    with pytest.raises(C.ContractError):
        _outcome(np.bool_(True))


@pytest.mark.parametrize("created", [None, "", 0, False])
def test_manifest_from_report_refuses_a_missing_created(created):
    with pytest.raises(C.ContractError, match="creation time"):
        C.manifest_from_report({"id": "e", "config_hash": "h", "dataset_key": "k", "provenance": {"source": "simulated"}, "created": created})


def test_manifest_from_report_refuses_an_absent_created_key_and_bad_created_values():
    rep = {"id": "e", "config_hash": "h", "dataset_key": "k", "provenance": {"source": "simulated"}}
    with pytest.raises(C.ContractError, match="creation time"):
        C.manifest_from_report(rep)
    for bad in (20300228, "now", "NaT", float("nan"), "  "):
        with pytest.raises(C.ContractError):
            C.manifest_from_report({**rep, "created": bad})
    assert C.manifest_from_report({**rep, "created": "2030-03-01"}).created == "2030-03-01"


def test_ledger_forecast_assumptions_state_the_rank_score_semantics():
    row = {"decision_ts": "2030-03-01", "horizon": 5, "forecasts": '{"A": 0.1, "B": 0.2, "C": 0.3}', "strategy_version": "s", "data_cutoff": "2030-03-01", "universe_version": "u"}
    fs = C.forecasts_from_commitment(row)
    text = " ".join(fs[0].assumptions).lower()
    assert fs[0].unit == "rank_score" and fs[0].uncertainty_status == "not_estimated"
    assert "ordinal" in text and "cross-sectional" in text and "rank information coefficient" in text and "business days" in text


# ------------------------------------------------------------------------------------------------------------------------------ distribution_contracts: every assumption checked against the engine
PLAT = {"source": "platform", "tickers": "A00, A01, A02, A03", "n_obs": 600}


def _text(app, scenarios, **kw):
    res, _ = post(app, "construct", {"kind": "distributional", **PLAT, "horizon": 5, "scenarios": scenarios, "n_scenarios": 800, **kw})
    c = res["contracts"]
    return " ".join(c["distribution_forecasts"][0]["assumptions"]).lower(), c


def _returns(n=600, d=3, seed=5):
    return pd.DataFrame(np.random.default_rng(seed).standard_t(5, size=(n, d)) * 0.01 + 0.0003)


def test_historical_scenarios_are_overlapping_sums_with_empirical_dependence_and_no_copula(app):
    text, _ = _text(app, "historical")
    R = _returns()
    S = dist.historical_scenarios(R, 5)
    assert len(S) == len(R) - 5 + 1                                             # overlapping windows
    assert np.allclose(S[0], R.iloc[:5].sum().to_numpy())                       # sums of the daily returns
    assert "overlapping" in text and "no copula" in text and "gaussian copula" not in text.replace("no copula", "")


def test_student_t_scenarios_are_t_margins_joined_by_a_gaussian_copula_with_the_sample_correlation(app):
    text, _ = _text(app, "student_t_copula")
    R = _returns()
    S, info = dist.student_t_copula_scenarios(R, 5, 6000, seed=1)
    assert set(info["0"]) == {"mean", "sd", "nu"}
    assert np.corrcoef(S, rowvar=False)[0, 1] == pytest.approx(np.corrcoef(R.to_numpy(), rowvar=False)[0, 1], abs=0.05)
    assert "student-t" in text and "gaussian copula" in text and "sample correlation" in text


def test_density_forecast_assumption_names_the_density_model_fitted_on_the_window_only(app):
    text, c = _text(app, "density_forecast", density_model="vol_scaled_normal", n_obs=700)
    assert "vol_scaled_normal" in text and "gaussian copula" in text and "window only" in text
    assert c["model_version"].startswith("vol_scaled_normal-")


def test_student_t_assumption_does_not_overstate_the_estimator(app):
    text, _ = _text(app, "student_t_copula")
    R = _returns()
    _, info = dist.student_t_copula_scenarios(R, 5, 800, seed=1)
    x = R[0].to_numpy()
    assert info["0"]["mean"] == x.mean() and info["0"]["sd"] == x.std(ddof=1)        # moments, not a likelihood fit
    assert "maximum likelihood" not in text or "degrees of freedom" in text


def test_historical_values_are_not_described_as_compounded_simple_returns(app):
    text, _ = _text(app, "historical")
    R = _returns()
    S = dist.historical_scenarios(R, 5)
    compounded = (1 + R).rolling(5).apply(np.prod, raw=True).dropna().to_numpy() - 1
    assert not np.allclose(S, compounded)                                              # the values are sums...
    assert "simple returns over the horizon" not in text                                # ...so the text must not call them that


def test_center_sample_note_is_true_for_a_generator_without_a_predictive_density(app):
    text, _ = _text(app, "historical", center="sample")
    assert "predictive means of the density" not in text


# ------------------------------------------------------------------------------------------------------------------------------ S19.0.21 regression: the ledger's own split
@pytest.mark.parametrize("ratio", [float("nan"), float("inf")])
def test_ledger_split_refuses_a_non_finite_ratio(ratio):
    from tests.test_ledger_operations import T0, Fill, make_ledger
    _, led = make_ledger()
    led.apply_fill(T0, Fill(T0, "STK", 100.0, 50.0), mid=50.0)
    try:
        led.split(T0, "STK", ratio)
    except Exception:                                                   # noqa: BLE001  (any refusal is the fix)
        return
    assert np.isfinite(led.positions["STK"].quantity), "position quantity is now %r" % led.positions["STK"].quantity
    pytest.fail("a non-finite split ratio was accepted")
