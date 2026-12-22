"""Section 5 round-3 independent verification of the research contracts: field coverage by introspection, a wrong-type probe for EVERY field of EVERY contract written from this verifier's own reading of the
dataclasses (not from FIELD_KINDS), the assumptions rule, whitespace provenance, backward compatibility for in-repo callers, and the producers' assumptions being real statements."""
from __future__ import annotations

import dataclasses
import inspect

import numpy as np
import pandas as pd
import pytest

from src.research import adapters as ad
from src.research import contracts as C
from src.webapp.api import ApiError
from src.webapp.datacontracts_api import DataContractsApi

PROV = C.Provenance(source="simulated")
A = ("a stated assumption",)

# the verifier's own reading of what each field must be (ident = non-blank str, text = str, enum, time, num, int, bool, map, seq/strs, prov); '?' = may be None
MY_KINDS = {
    "Provenance": dict(source="enum", dataset_key="text", content_hash="text", observed_through="time?", available_through="time?", lineage="strs", label="text"),
    "DataSnapshot": dict(snapshot_id="ident", as_of="time", universe="strs", fields="strs", provenance="prov", quality="map", assumptions="strs"),
    "FeatureSet": dict(feature_set_id="ident", snapshot_id="ident", as_of="time", known_at="map", feature_hash="text", leakage_checked="bool", assumptions="strs"),
    "MarketState": dict(as_of="time", regime_probabilities="map", probability_kind="enum", intended_use="enum", model_version="text", assumptions="strs"),
    "AlphaForecast": dict(asset="ident", as_of="time", horizon_days="num", value="num", unit="enum", model_version="ident", provenance="prov", uncertainty_status="enum", uncertainty_sd="num?", quantiles="map?", assumptions="strs", scale="enum"),
    "DistributionForecast": dict(asset="ident", as_of="time", horizon_days="num", model_version="ident", provenance="prov", levels="seq", values="seq", samples="seq", calibration="map", assumptions="strs", scale="enum"),
    "RiskForecast": dict(as_of="time", horizon_days="num", volatility="num", model_version="ident", provenance="prov", covariance_hash="text", var="map", es="map", assumptions="strs", scale="enum"),
    "ResearchEvidence": dict(claim="ident", kind="enum", method="ident", statistic="map", assumptions="strs", n_observations="int", as_of="time", provenance="prov", limitations="strs"),
    "PortfolioDecision": dict(decision_id="ident", as_of="time", weights="map", objective="ident", solver_status="enum", constraints="map", forecast_ids="strs", assumed_cost_bps="num?", assumptions="strs", currency="text", notional="num?"),
    "ExecutionPlan": dict(plan_id="ident", decision_id="ident", decision_time="time", first_fill_time="time", fill_convention="enum", orders="seq", assumed_costs="map", simulated_assumptions="strs", currency="text"),
    "RealisedOutcome": dict(outcome_id="ident", subject_id="ident", realised_at="time", outcomes="map", vintage="enum"),
    "ModelArtifact": dict(artifact_id="ident", kind="ident", version="ident", fit_cutoff="time", config_hash="ident", artifact_hash="text", metrics="map"),
    "ExperimentManifest": dict(experiment_id="ident", config_hash="ident", dataset_key="ident", created="time", evidence_kind="enum", provenance="prov", parent="text", code_hash="text", segments="map", holdout_status="text", warnings="strs"),
}

VALID = {
    "Provenance": dict(source="platform", dataset_key="k", content_hash="h", observed_through="2030-01-01", available_through="2030-01-02", lineage=("l",), label="x"),
    "DataSnapshot": dict(snapshot_id="s", as_of="2030-03-01", universe=("A",), fields=("close",), provenance=C.Provenance(source="platform", content_hash="h"), quality={"n": 1}, assumptions=("a",)),
    "FeatureSet": dict(feature_set_id="f", snapshot_id="s", as_of="2030-03-01", known_at={"x": "2030-02-01"}, feature_hash="h", leakage_checked=True, assumptions=("a",)),
    "MarketState": dict(as_of="2030-03-01", regime_probabilities={"bull": 0.6, "bear": 0.4}, probability_kind="filtered", intended_use="decision", model_version="m", assumptions=("a",)),
    "AlphaForecast": dict(asset="A", as_of="2030-03-01", horizon_days=5, value=0.01, unit="simple_return", model_version="m", provenance=PROV, uncertainty_status="estimated", uncertainty_sd=0.02, quantiles=None, assumptions=A, scale="decimal"),
    "DistributionForecast": dict(asset="A", as_of="2030-03-01", horizon_days=5, model_version="m", provenance=PROV, levels=(0.1, 0.9), values=(-1.0, 1.0), samples=(), calibration={}, assumptions=A, scale="decimal"),
    "RiskForecast": dict(as_of="2030-03-01", horizon_days=1, volatility=0.1, model_version="m", provenance=PROV, covariance_hash="c", var={0.95: 0.02}, es={0.95: 0.03}, assumptions=A, scale="decimal"),
    "ResearchEvidence": dict(claim="c", kind="historical", method="m", statistic={"e": 3.0}, assumptions=("a",), n_observations=10, as_of="2030-03-01", provenance=PROV, limitations=("l",)),
    "PortfolioDecision": dict(decision_id="d", as_of="2030-03-01", weights={"A": 1.0}, objective="o", solver_status="optimal", constraints={"long_only": True}, forecast_ids=("f",), assumed_cost_bps=1.0, assumptions=("a",), currency="USD", notional=100.0),
    "ExecutionPlan": dict(plan_id="p", decision_id="d", decision_time="2030-03-01", first_fill_time="2030-03-02", fill_convention="next_open", orders=({"asset": "A"},), assumed_costs={"c": 1.0}, simulated_assumptions=("s",), currency="USD"),
    "RealisedOutcome": dict(outcome_id="o", subject_id="s", realised_at="2030-03-01", outcomes={"r": 0.1}, vintage="first"),
    "ModelArtifact": dict(artifact_id="a", kind="k", version="v", fit_cutoff="2030-01-01", config_hash="c", artifact_hash="h", metrics={"m": 1.0}),
    "ExperimentManifest": dict(experiment_id="e", config_hash="c", dataset_key="d", created="2030-01-01", evidence_kind="historical", provenance=PROV, parent="p", code_hash="c", segments={"a": 1}, holdout_status="sealed", warnings=("w",)),
}

CANDIDATES = {"int5": 5, "float": 3.5, "true": True, "text": "text", "date": "2030-03-01", "list": ["a"], "dict": {"a": 1.0}, "none": None, "empty": "", "blank": "   ", "bytes": b"x", "nan": float("nan"), "obj": object(), "nplist": np.array([1.0, 2.0])}
# for each kind, the candidates that are WRONG TYPES (must raise ContractError). Candidates not listed are values the kind may legitimately take, so nothing is asserted for them.
WRONG = {
    "ident": {"int5", "float", "true", "list", "dict", "none", "empty", "blank", "bytes", "nan", "obj", "nplist"},
    "text": {"int5", "float", "true", "list", "dict", "none", "bytes", "nan", "obj", "nplist"},
    "enum": {"int5", "float", "true", "list", "dict", "none", "bytes", "nan", "obj", "nplist", "text", "date", "empty", "blank"},
    "time": {"int5", "float", "true", "list", "dict", "none", "bytes", "nan", "obj", "nplist", "text", "empty", "blank"},
    "time?": {"int5", "float", "true", "list", "dict", "bytes", "nan", "obj", "nplist", "text", "empty", "blank"},
    "num": {"true", "text", "date", "list", "dict", "none", "empty", "blank", "bytes", "obj", "nplist"},
    "num?": {"true", "text", "date", "list", "dict", "empty", "blank", "bytes", "obj", "nplist"},
    "int": {"float", "true", "text", "date", "list", "dict", "none", "empty", "blank", "bytes", "nan", "obj", "nplist"},
    "bool": {"int5", "float", "text", "date", "list", "dict", "none", "empty", "blank", "bytes", "nan", "obj", "nplist"},
    "map": {"int5", "float", "true", "text", "date", "list", "none", "empty", "blank", "bytes", "nan", "obj", "nplist"},
    "map?": {"int5", "float", "true", "text", "date", "list", "empty", "blank", "bytes", "nan", "obj", "nplist"},
    "seq": {"int5", "float", "true", "text", "date", "dict", "none", "empty", "blank", "bytes", "nan", "obj"},
    "strs": {"int5", "float", "true", "text", "date", "dict", "none", "empty", "blank", "bytes", "nan", "obj", "nplist"},
    "prov": set(CANDIDATES),
}


def test_the_verifiers_reading_of_every_field_matches_the_module_table_and_the_dataclasses():
    for name, cls in C.CONTRACTS.items():
        assert {f.name for f in dataclasses.fields(cls)} == set(MY_KINDS[name]) == set(C.FIELD_KINDS[name]) == set(VALID[name]), name
        assert MY_KINDS[name] == C.FIELD_KINDS[name], (name, {k: (v, C.FIELD_KINDS[name].get(k)) for k, v in MY_KINDS[name].items() if v != C.FIELD_KINDS[name].get(k)})
    assert set(C.CONTRACTS) == {n for n, c in vars(C).items() if dataclasses.is_dataclass(c) and isinstance(c, type)}


@pytest.mark.parametrize("name", sorted(VALID))
def test_the_valid_base_records_are_valid(name):
    C.CONTRACTS[name](**VALID[name])


CASES = [(n, f, k) for n in sorted(MY_KINDS) for f, k in MY_KINDS[n].items()]


@pytest.mark.parametrize("name,field,kind", CASES, ids=lambda x: str(x))
def test_every_field_of_every_contract_refuses_every_wrong_type_with_a_ContractError(name, field, kind):
    cls = C.CONTRACTS[name]
    failures = []
    for label in sorted(WRONG[kind]):
        kw = dict(VALID[name])
        kw[field] = CANDIDATES[label]
        try:
            cls(**kw)
        except C.ContractError:
            continue
        except Exception as error:                                                  # a raw TypeError/AttributeError is a refusal but not the stated contract error
            failures.append((label, f"raw {type(error).__name__}"))
            continue
        failures.append((label, "ACCEPTED"))
    assert not failures, f"{name}.{field} ({kind}): {failures}"


@pytest.mark.parametrize("name", sorted(VALID))
def test_a_missing_required_field_is_a_clean_python_error_not_a_silent_default(name):
    cls = C.CONTRACTS[name]
    required = [f.name for f in dataclasses.fields(cls) if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
    for r in required:
        kw = {k: v for k, v in VALID[name].items() if k != r}
        with pytest.raises(TypeError):
            cls(**kw)


# ------------------------------------------------------------------------------------------------------------------------------ element-level typing (maps' and sequences' contents)
def test_map_and_sequence_contents_are_checked_where_a_value_rule_reads_them():
    with pytest.raises(C.ContractError):
        C.MarketState(**{**VALID["MarketState"], "regime_probabilities": {"a": "0.5", "b": 0.5}})
    with pytest.raises(C.ContractError):
        C.MarketState(**{**VALID["MarketState"], "regime_probabilities": {"a": True, "b": 0.0}})
    with pytest.raises(C.ContractError):
        C.FeatureSet(**{**VALID["FeatureSet"], "known_at": {"x": 20300101}})
    with pytest.raises(C.ContractError):
        C.PortfolioDecision(**{**VALID["PortfolioDecision"], "weights": {"A": "1.0"}})
    with pytest.raises(C.ContractError):
        C.DistributionForecast(**{**VALID["DistributionForecast"], "values": (-1.0, "1.0")})
    with pytest.raises(C.ContractError):
        C.RiskForecast(**{**VALID["RiskForecast"], "var": {0.95: "0.02"}, "es": {}})
    with pytest.raises(C.ContractError):
        C.DataSnapshot(**{**VALID["DataSnapshot"], "universe": ("A", 5)})


@pytest.mark.xfail(strict=True, reason="OBSERVATION pinned (low): RealisedOutcome.outcomes values are converted with float(), so the string '0.1' is accepted as an outcome (every other numeric field in the contracts refuses a string); a unit/type mistake in a realised outcome is echoed back as valid")
def test_realised_outcome_refuses_a_string_outcome_value():
    with pytest.raises(C.ContractError):
        C.RealisedOutcome(**{**VALID["RealisedOutcome"], "outcomes": {"r": "0.1"}})


@pytest.mark.xfail(strict=True, reason="OBSERVATION pinned (low): ResearchEvidence.statistic, PortfolioDecision.constraints and ModelArtifact.metrics values are not typed (a nested list or string is stored as a 'statistic'); only the keys that a rule reads are checked")
def test_statistic_values_must_be_numbers():
    with pytest.raises(C.ContractError):
        C.ResearchEvidence(**{**VALID["ResearchEvidence"], "statistic": {"final_e": "three"}})


# ------------------------------------------------------------------------------------------------------------------------------ (4) assumptions rule
@pytest.mark.parametrize("src", list(C.SOURCES))
@pytest.mark.parametrize("bad", [(), [], ("",), ("  ",), (5,), "text", None, ("ok", " "), (None,), ("ok", ""), [True], {"a"}.__class__(), 5])
def test_assumptions_must_be_non_empty_non_blank_strings_for_every_source_and_forecast_class(src, bad):
    prov = C.Provenance(source=src, content_hash="h", dataset_key="k")
    for name in ("AlphaForecast", "DistributionForecast", "RiskForecast"):
        kw = {**VALID[name], "provenance": prov, "assumptions": bad}
        with pytest.raises(C.ContractError):
            C.CONTRACTS[name](**kw)


@pytest.mark.parametrize("src", list(C.SOURCES))
def test_stated_assumptions_pass_for_every_source(src):
    prov = C.Provenance(source=src, content_hash="h", dataset_key="k")
    for name in ("AlphaForecast", "DistributionForecast", "RiskForecast"):
        C.CONTRACTS[name](**{**VALID[name], "provenance": prov})


@pytest.mark.parametrize("field", ["content_hash", "dataset_key"])
@pytest.mark.parametrize("blank", ["", " ", "   ", "\t", "\n", "\u00a0", "\u2003"])
def test_whitespace_only_identification_is_rejected_for_real_sources(field, blank):
    for src in ("platform", "user_file", "downloaded", "mixed"):
        prov = C.Provenance(source=src, **{field: blank})
        for name in ("AlphaForecast", "DistributionForecast", "RiskForecast"):
            with pytest.raises(C.ContractError):
                C.CONTRACTS[name](**{**VALID[name], "provenance": prov})


@pytest.mark.parametrize("lineage", [(" ",), ("",), ("  ", "\t")])
def test_whitespace_only_lineage_does_not_identify_data(lineage):
    prov = C.Provenance(source="platform", lineage=lineage)
    with pytest.raises(C.ContractError):
        C.AlphaForecast(**{**VALID["AlphaForecast"], "provenance": prov})


def test_a_snapshot_of_real_data_with_whitespace_hash_is_refused():
    with pytest.raises(C.ContractError):
        C.DataSnapshot(**{**VALID["DataSnapshot"], "provenance": C.Provenance(source="platform", content_hash="   ")})


@pytest.mark.parametrize("name", ["AlphaForecast", "DistributionForecast", "RiskForecast"])
def test_the_api_requires_assumptions_for_every_forecast_contract(name):
    rec = {k: v for k, v in dict(VALID[name], provenance={"source": "simulated"}).items()}
    rec = _jsonable(rec)
    for bad in (None, [], [""], ["  "], [5], "text"):
        r = {k: v for k, v in rec.items() if k != "assumptions"} if bad is None else {**rec, "assumptions": bad}
        with pytest.raises(ApiError):
            DataContractsApi().validate({"contract": name, "record": r})
    assert DataContractsApi().validate({"contract": name, "record": rec})["assumptions_stated"] is True


def _jsonable(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, tuple):
            v = list(v)
        if isinstance(v, dict):
            v = {str(a): b for a, b in v.items()}
        out[k] = v
    out = {k: v for k, v in out.items() if not (k in ("samples", "quantiles", "uncertainty_status") and (v in ((), [], None)) and k != "uncertainty_status")}
    return out


# ------------------------------------------------------------------------------------------------------------------------------ producers supply real assumptions
def test_no_in_repo_producer_uses_a_placeholder_assumption():
    """Read every literal assumption string handed to a forecast contract in src/: none is empty, a bare 'n/a', 'none', 'todo', 'test', 'placeholder' or the producer's own name."""
    import pathlib
    import re

    pat = re.compile(r"(?:assumptions\s*=\s*\(|\"assumptions\":\s*\[)([^\n]*)")
    suspicious = {"", "n/a", "none", "todo", "tbd", "test", "placeholder", "assumption", "assumptions", "default", "unknown", "x", "a", "stated"}
    hits = []
    for p in list(pathlib.Path("src/research").glob("*.py")) + [pathlib.Path("src/webapp/datacontracts_api.py"), pathlib.Path("src/webapp/portfolio_engine_integration.py"), pathlib.Path("src/webapp/static/datacontracts.js")]:
        for line in p.read_text().splitlines():
            for m in pat.finditer(line):
                for s in re.findall(r"[\"']([^\"']*)[\"']", m.group(1)):
                    if s.strip().lower() in suspicious:
                        hits.append((str(p), s))
    assert not hits, hits


def test_forecasts_from_commitment_states_assumptions_that_are_true_of_the_ledger():
    row = {"commitment_id": "cm-1", "decision_ts": "2030-03-01", "horizon": 5, "forecasts": {"A": 0.3, "B": -0.1}, "data_cutoff": "2030-03-01", "universe_version": "u", "strategy_version": "sv"}
    fc = C.forecasts_from_commitment(row)
    assert all(f.assumptions and all(a.strip() for a in f.assumptions) and f.unit == "rank_score" and f.uncertainty_status == "not_estimated" for f in fc)


@pytest.mark.xfail(strict=True, reason="OBSERVATION pinned (low): the single assumption on a ledger forecast says only that no uncertainty is estimated; it does not state what the score assumes (a rank score: ordinal, cross-sectional, horizon in business days): the rule is met by the letter, the statement is thin")
def test_ledger_forecast_assumptions_say_what_the_score_is():
    row = {"commitment_id": "cm-1", "decision_ts": "2030-03-01", "horizon": 5, "forecasts": {"A": 0.3, "B": -0.1}, "data_cutoff": "2030-03-01", "universe_version": "u", "strategy_version": "sv"}
    text = " ".join(C.forecasts_from_commitment(row)[0].assumptions).lower()
    assert "rank" in text or "ordinal" in text or "cross-sectional" in text


def test_adapter_forecasts_from_panel_requires_the_caller_to_state_assumptions_and_keeps_them():
    panel = pd.DataFrame({"A": [0.1, 0.2], "B": [0.3, 0.4]}, index=pd.to_datetime(["2030-02-27", "2030-02-28"]))
    for bad in ((), [], (" ",), "text", ("a", ""), None):
        with pytest.raises(ad.AdapterError):
            ad.forecasts_from_panel(panel, "2030-03-01", 5, "m", PROV, assumptions=bad if bad is not None else ())
    out = ad.forecasts_from_panel(panel, "2030-03-01", 5, "m", PROV, assumptions=("my model assumes X",))
    assert all(f.assumptions[0] == "my model assumes X" for f in out)
    assert inspect.signature(ad.forecasts_from_panel).parameters["assumptions"].default == ()      # defaulting to empty refuses at run time (no invented default text)


def test_the_ui_samples_state_assumptions_and_the_api_accepts_them_as_posted():
    import json
    import pathlib
    import re

    js = pathlib.Path("src/webapp/static/datacontracts.js").read_text()
    m = re.search(r"const PROV = (\{[^;]*\});", js)
    assert m, "PROV sample not found"
    prov = json.loads(re.sub(r"(\w+):", r'"\1":', m.group(1)))
    for name in ("AlphaForecast", "DistributionForecast", "RiskForecast"):
        line = [ln for ln in js.splitlines() if ln.strip().startswith(name + ":")][0]
        assert "assumptions: [" in line and '""' not in line.split("assumptions:")[1].split("]")[0]
    # one concrete posted sample per forecast class, as the page posts it
    samples = {
        "AlphaForecast": {"asset": "A", "as_of": "2030-03-01", "horizon_days": 5, "value": 0.01, "unit": "simple_return", "model_version": "m1", "provenance": prov, "uncertainty_sd": 0.02, "scale": "decimal",
                          "assumptions": ["forecast error is roughly Gaussian with the stated sd", "return is simple, decimal, over the horizon"]},
        "DistributionForecast": {"asset": "A", "as_of": "2030-03-01", "horizon_days": 5, "model_version": "m1", "provenance": prov, "levels": [0.1, 0.5, 0.9], "values": [-0.02, 0.01, 0.04],
                                 "assumptions": ["quantiles of a fixed illustrative density", "return is simple, decimal, over the horizon"]},
        "RiskForecast": {"as_of": "2030-03-01", "horizon_days": 1, "volatility": 0.012, "model_version": "r1", "provenance": prov, "var": {"0.95": 0.02}, "es": {"0.95": 0.027}, "assumptions": ["conditionally normal innovations"]},
    }
    for n, rec in samples.items():
        DataContractsApi().validate({"contract": n, "record": rec})


# ------------------------------------------------------------------------------------------------------------------------------ backward compatibility
def test_old_positional_construction_still_works_where_assumptions_is_not_required():
    """Positional constructors of the unchanged contracts keep working (field ORDER is unchanged: compare with the round-1 tip)."""
    import subprocess

    old = subprocess.run(["git", "show", "7f602c3:src/research/contracts.py"], capture_output=True, text=True).stdout
    assert old, "git history not available"
    ns: dict = {}
    import ast

    tree = ast.parse(old)
    old_fields = {n.name: [t.target.id for t in n.body if isinstance(t, ast.AnnAssign)] for n in tree.body if isinstance(n, ast.ClassDef) and any(getattr(d, "id", "") == "dataclass" or getattr(getattr(d, "func", None), "id", "") == "dataclass" for d in n.decorator_list)}
    for name, flds in old_fields.items():
        if name in C.CONTRACTS:
            assert [f.name for f in dataclasses.fields(C.CONTRACTS[name])] == flds, f"field order changed for {name}"
    del ns


def test_in_repo_callers_that_build_contracts_still_pass_their_own_tests_with_a_float_count():
    """A caller that passed a float count of observations (e.g. 252.0) used to work through int(); the typed rule is stricter. Record the behaviour."""
    with pytest.raises(C.ContractError):
        C.ResearchEvidence(**{**VALID["ResearchEvidence"], "n_observations": 252.0})
    assert C.ResearchEvidence(**{**VALID["ResearchEvidence"], "n_observations": np.int64(252)}).n_observations == 252


@pytest.mark.xfail(strict=True, reason="OBSERVATION pinned (low): manifest_from_report fills a missing report 'created' with the placeholder '1970-01-01', so a manifest of a report that never recorded its creation time claims a 1970 creation (a fabricated timestamp that passes every time rule); it should be refused or left unknown")
def test_manifest_from_report_does_not_invent_a_creation_time():
    rep = {"id": "e1", "config_hash": "c", "dataset_key": "ds", "provenance": {"source": "platform"}}
    try:
        m = C.manifest_from_report(rep)
    except C.ContractError:
        return
    assert pd.Timestamp(m.created).year != 1970
