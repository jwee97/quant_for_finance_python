"""Section 5 round-2 fixes: numeric timestamps refused at every entry point (table-driven audit), the pipeline lag bound shares the ledger's function, every contract field is type-checked (introspection),
forecast assumptions are a rule, and two API cost/range holes."""
from __future__ import annotations

import dataclasses
import datetime as dt
import itertools
import random
import time

import numpy as np
import pandas as pd
import pytest

from src.ml import prospective as ledger
from src.research import adapters as ad
from src.research import compare
from src.research import contracts as C
from src.research import datalayer as dl
from src.research import integrity as it
from src.research import pipeline as pl
from src.research import units as un
from src.research.universe_pit import PitUniverse, UniverseHistoryError
from src.webapp.api import ApiError
from src.webapp.datacontracts_api import DataContractsApi
from src.webapp.datalayer_api import DataLayerApi

NUMBERS = [20300228, 20300228.0, np.int64(20300228), np.float64(1.5e18), 0, True]
GOOD_TIMES = ["2030-02-28", "2030-02-28 16:00", dt.datetime(2030, 2, 28), dt.date(2030, 2, 28), pd.Timestamp("2030-02-28"), pd.Timestamp("2030-02-28 16:00", tz="UTC"), np.datetime64("2030-02-28")]
SIM = C.Provenance(source="simulated")


def _prices():
    return pd.Series([1.0, 1.1, 1.2], index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]))


def _store():
    s = dl.BitemporalStore()
    s.append("s", "e", "2020-01-01", "2020-01-02", 1.0)
    return s


def _book():
    b = un.FxRateBook("USD")
    b.add("EUR", "2020-01-01", 1.1)
    return b


def _universe():
    u = PitUniverse("u")
    u.record("A", "add", "2020-01-01")
    u.declare_coverage("2019-01-01", "complete")
    return u


def _panel():
    return pd.DataFrame(np.arange(8.0).reshape(2, 4), index=pd.to_datetime(["2020-01-01", "2020-01-02"]), columns=list("ABCD"))


def _stages(decision, recorded=None):
    r = pl.PipelineRun("r", decision, "prospective")
    r.add("data", "d1", decision, recorded_at=recorded)
    return r


# Every library entry point that takes a time. Each takes ONE time value and must refuse a number (never read it as nanoseconds since 1970).
ENTRY_POINTS = {
    "contracts.ts": lambda x: C.ts(x),
    "Provenance.observed_through": lambda x: C.Provenance(source="simulated", observed_through=x),
    "ModelArtifact.fit_cutoff": lambda x: C.ModelArtifact("m", "k", "v", x, "c"),
    "AlphaForecast.as_of": lambda x: C.AlphaForecast(asset="A", as_of=x, horizon_days=1, value=0.0, unit="simple_return", model_version="v", provenance=SIM, uncertainty_status="not_estimated", assumptions=("a",)),
    "RealisedOutcome.realised_at": lambda x: C.RealisedOutcome("o", "s", x, {"r": 0.1}),
    "datalayer._utc": lambda x: dl._utc(x),
    "datalayer._iso": lambda x: dl._iso(x),
    "BitemporalStore.append valid": lambda x: dl.BitemporalStore().append("s", "e", x, "2031-01-01", 1.0),
    "BitemporalStore.append known": lambda x: dl.BitemporalStore().append("s", "e", "2020-01-01", x, 1.0),
    "BitemporalStore.as_of": lambda x: _store().as_of("s", "e", x),
    "BitemporalStore.all_revisions": lambda x: _store().all_revisions("s", "e", x),
    "BitemporalStore.history": lambda x: _store().history("s", "e", x),
    "BitemporalStore.revisions": lambda x: _store().revisions("s", x, "2031-01-01"),
    "BitemporalStore.snapshot": lambda x: _store().snapshot("s", x),
    "adjust_prices.known_at": lambda x: dl.adjust_prices(_prices(), None, x),
    "adjust_prices.ex_date": lambda x: dl.adjust_prices(_prices(), pd.DataFrame({"ex_date": [x], "kind": ["split"], "value": [2.0]})),
    "adjust_prices.recorded_at": lambda x: dl.adjust_prices(_prices(), pd.DataFrame({"ex_date": ["2020-01-02"], "kind": ["split"], "value": [2.0], "recorded_at": [x]}), "2020-01-03"),
    "apply_delisting": lambda x: dl.apply_delisting(_prices().pct_change().dropna(), x, "zero_optimistic"),
    "align_asof.decision": lambda x: dl.align_asof({"s": pd.DataFrame({"available_at": ["2020-01-01"], "value": [1.0]})}, [x]),
    "align_asof.available_at": lambda x: dl.align_asof({"s": pd.DataFrame({"available_at": [x], "value": [1.0]})}, ["2020-01-02"]),
    "PitUniverse.record effective": lambda x: PitUniverse("u").record("A", "add", x),
    "PitUniverse.record known": lambda x: PitUniverse("u").record("A", "add", "2020-01-01", x),
    "PitUniverse.declare_coverage": lambda x: PitUniverse("u").declare_coverage(x, "complete"),
    "PitUniverse.eligible dates": lambda x: _universe().eligible([x], ["A"]),
    "PitUniverse.eligible known_at": lambda x: _universe().eligible(["2020-02-01"], ["A"], known_at=x),
    "PitUniverse.coverage_on": lambda x: _universe().coverage_on([x]),
    "FxRateBook.add valid": lambda x: un.FxRateBook("USD").add("EUR", x, 1.1),
    "FxRateBook.add available": lambda x: un.FxRateBook("USD").add("EUR", "2020-01-01", 1.1, x),
    "FxRateBook.convert at": lambda x: _book().convert(un.Money(1.0, "EUR"), "USD", x, un.StalePolicy("refuse", pd.Timedelta(days=1), pd.Timedelta(days=5))),
    "quality_score.as_of": lambda x: dl.quality_score(_prices().to_frame("close"), "s", as_of=x),
    "adapters.forecasts_from_panel": lambda x: ad.forecasts_from_panel(_panel(), x, 5, "m", SIM, assumptions=("a",)),
    "adapters.pit_frame_snapshot as_of": lambda x: ad.pit_frame_snapshot(pd.DataFrame({"available_at": pd.to_datetime(["2020-01-01"]), "value": [1.0]}), x, "n"),
    "adapters.pit_frame_snapshot column": lambda x: ad.pit_frame_snapshot(pd.DataFrame({"available_at": [x], "value": [1.0]}), "2021-01-01", "n"),
    "adapters.vintage_snapshot column": lambda x: ad.vintage_snapshot(pd.DataFrame({"reference_date": pd.to_datetime(["2020-01-01"]), "value": [1.0], "available_at": [x]}), "2021-01-01", "n"),
    "integrity.truncation_invariance cuts": lambda x: it.truncation_invariance(lambda d: d, _prices().to_frame("c"), [x]),
    "integrity.survivorship start": lambda x: it.survivorship(_prices().to_frame("A"), start=x),
    "integrity.delisting": lambda x: it.delisting(_prices(), x),
    "pipeline.decision_time": lambda x: pl.PipelineRun("r", x),
    "pipeline.add as_of": lambda x: pl.PipelineRun("r", "2020-01-01").add("data", "d", x),
    "pipeline.add recorded_at": lambda x: pl.PipelineRun("r", "2020-01-01", "prospective").add("data", "d", "2020-01-01", recorded_at=x),
    "prospective.record_deadline": lambda x: ledger.record_deadline(x),
    "compare.start": lambda x: compare._strict_ts(x, "start"),
}


@pytest.mark.parametrize("name", sorted(ENTRY_POINTS))
@pytest.mark.parametrize("number", NUMBERS, ids=lambda n: f"{type(n).__name__}-{n}")
def test_every_library_time_entry_point_refuses_a_number(name, number):
    with pytest.raises((C.ContractError, dl.DataLayerError, UniverseHistoryError, un.UnitError, ad.AdapterError, pl.PipelineError, ledger.LedgerError), match="timestamp|number|numbers|nanosecond"):
        ENTRY_POINTS[name](number)


@pytest.mark.parametrize("value", GOOD_TIMES, ids=lambda v: type(v).__name__)
def test_the_accepted_time_forms_still_work(value):
    assert C.ts(value).year == 2030
    assert dl._utc(value).year == 2030 and dl._iso(value).startswith("2030-02-28")
    PitUniverse("u").record("A", "add", value)
    un.FxRateBook("USD").add("EUR", value, 1.1)
    assert ledger.record_deadline(value).year == 2030
    assert pl.PipelineRun("r", value).decision_time.year == 2030
    C.ModelArtifact("m", "k", "v", value, "c")


def test_the_entry_point_table_covers_every_time_taking_public_function_of_the_data_layer():
    """If a new function that takes a time is added to the data layer it must be added to ENTRY_POINTS: list the parameter names that carry times and require a table entry per function that has one."""
    import inspect

    TIME_PARAMS = {"valid_time", "known_time", "known_at", "known_from", "known_to", "decision_time", "decision_times", "delist_date", "as_of", "available_at", "effective", "known", "at", "fit_cutoff"}
    modules = {"datalayer": dl, "universe_pit": __import__("src.research.universe_pit", fromlist=["x"]), "units": un}
    seen = set()
    for mod in modules.values():
        for _, fn in inspect.getmembers(mod, inspect.isfunction):
            if fn.__module__ == mod.__name__ and not fn.__name__.startswith("_") and TIME_PARAMS & set(inspect.signature(fn).parameters):
                seen.add(fn.__name__)
        for _, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__ == mod.__name__:
                for n, fn in inspect.getmembers(cls, inspect.isfunction):
                    if not n.startswith("_") and TIME_PARAMS & set(inspect.signature(fn).parameters):
                        seen.add(f"{cls.__name__}.{n}")
    covered = " ".join(ENTRY_POINTS) + " " + " ".join(inspect.getsource(f) for f in ENTRY_POINTS.values())
    # functions whose time parameter is only forwarded to an entry point already in the table (documented here, not hidden)
    forwarded = {"BitemporalStore.append_frame", "FeatureStore.put", "FeatureStore.matrix", "DatasetVersions.commit", "snapshot_contract", "PitUniverse.record_snapshot", "PitUniverse.delisted_on", "PitUniverse.history",
                 "PitUniverse.to_membership", "FxRateBook.quote_pair", "FxRateBook.base_rate", "FxRateBook.convert", "FxRateBook.converter", "roundtrip_error", "value_portfolio", "PitUniverse.securities", "FxRateBook.rate", "FxRateBook.to_base", "FxRateBook.amount_to_base"}
    missing = sorted(n for n in seen - forwarded if n.split(".")[-1] not in covered)
    assert not missing, f"time-taking functions with no entry in ENTRY_POINTS: {missing}"


def test_forwarding_entry_points_refuse_numbers_too():
    u = _universe()
    for call in (lambda: u.record_snapshot(["A"], 20300228), lambda: u.delisted_on("A", 20300228), lambda: u.history("A", 20300228), lambda: u.to_membership(20300228),
                 lambda: un.FxRateBook("USD").quote_pair("EUR", "USD", 20300228, 1.1), lambda: dl.BitemporalStore().append_frame("s", pd.DataFrame({"entity": ["e"], "valid_time": [20200101], "known_time": [20200102], "value": [1.0]}))):
        with pytest.raises(Exception, match="timestamp|number|nanosecond"):
            call()


# ------------------------------------------------------------------------------------------------------------------------------------------------------ the HTTP surfaces
def _dl_bodies(x):
    """Bodies for every data-layer route with the number ``x`` in each time position (one at a time)."""
    ok = {"dates": ["2020-01-01", "2020-01-02", "2020-01-03"], "close": [1.0, 1.1, 1.2]}
    return [
        ("bitemporal", {"records": [{"entity": "e", "valid_time": x, "known_time": "2020-01-02", "value": 1.0}], "query": {"kind": "snapshot", "known_at": "2020-02-01"}}),
        ("bitemporal", {"records": [{"entity": "e", "valid_time": "2020-01-01", "known_time": x, "value": 1.0}], "query": {"kind": "snapshot", "known_at": "2020-02-01"}}),
        ("bitemporal", {"records": [{"entity": "e", "valid_time": "2020-01-01", "known_time": "2020-01-02", "value": 1.0}], "query": {"kind": "as_of", "known_at": x}}),
        ("bitemporal", {"records": [{"entity": "e", "valid_time": "2020-01-01", "known_time": "2020-01-02", "value": 1.0}], "query": {"kind": "history", "entity": "e", "valid_time": x}}),
        ("adjust", {**ok, "dates": [x, "2020-01-02", "2020-01-03"]}),
        ("adjust", {**ok, "known_at": x}),
        ("adjust", {**ok, "actions": [{"ex_date": x, "kind": "split", "value": 2.0}]}),
        ("delisting", {"dates": ok["dates"], "returns": [0.1, 0.1, 0.1], "delist_date": x, "policy": "zero_optimistic"}),
        ("align", {"series": {"s": [{"available_at": x, "value": 1.0}]}, "decision_times": ["2020-01-02"]}),
        ("align", {"series": {"s": [{"available_at": "2020-01-01", "value": 1.0}]}, "decision_times": [x]}),
        ("quality", {**ok, "dates": [x, "2020-01-02", "2020-01-03"]}),
        ("pipeline", {"decision_time": x, "mode": "batch", "records": [{"stage": "data", "artifact_id": "d", "as_of": "2020-01-01"}]}),
        ("pipeline", {"decision_time": "2020-01-01", "mode": "batch", "records": [{"stage": "data", "artifact_id": "d", "as_of": x}]}),
        ("pipeline", {"decision_time": "2020-01-01", "mode": "prospective", "records": [{"stage": "data", "artifact_id": "d", "as_of": "2020-01-01", "recorded_at": x}]}),
    ]


@pytest.mark.parametrize("number", [20300228, 20300228.0, 0, 1.5e18])
def test_every_data_layer_route_refuses_a_number_in_a_time_position(number):
    api = DataLayerApi()
    for route, body in _dl_bodies(number):
        with pytest.raises(ApiError):
            getattr(api, route)(body)


def test_data_layer_routes_still_accept_the_same_bodies_with_date_strings():
    api = DataLayerApi()
    for route, body in _dl_bodies("2020-01-02"):
        if route == "adjust" and "actions" not in body and "known_at" not in body and body["dates"][0] == "2020-01-02":
            continue                                                                                          # duplicate dates are a different, legitimate refusal
        if route == "quality" and body["dates"][0] == "2020-01-02":
            continue
        try:
            getattr(api, route)(body)
        except ApiError as error:
            assert not any(w in str(error) for w in ("nanosecond", "not a timestamp")), (route, str(error))


def _dc_bodies(x):
    return [
        ("validate", {"contract": "ModelArtifact", "record": {"artifact_id": "m", "kind": "k", "version": "v", "fit_cutoff": x, "config_hash": "h"}}),
        ("validate", {"contract": "AlphaForecast", "record": {"asset": "A", "as_of": x, "horizon_days": 1, "value": 0.0, "unit": "simple_return", "model_version": "v", "provenance": {"source": "simulated"}, "uncertainty_status": "not_estimated", "assumptions": ["a"]}}),
        ("validate", {"contract": "AlphaForecast", "record": {"asset": "A", "as_of": "2030-03-01", "horizon_days": 1, "value": 0.0, "unit": "simple_return", "model_version": "v", "provenance": {"source": "platform", "observed_through": x}, "uncertainty_status": "not_estimated", "assumptions": ["a"]}}),
        ("universe", {"name": "u", "events": [{"security": "A", "kind": "add", "effective": x}], "query": {"dates": ["2020-01-01"], "securities": ["A"]}}),
        ("universe", {"name": "u", "events": [{"security": "A", "kind": "add", "effective": "2010-01-01", "known": x}], "query": {"dates": ["2020-01-01"], "securities": ["A"]}}),
        ("universe", {"name": "u", "events": [{"security": "A", "kind": "add", "effective": "2010-01-01"}], "query": {"dates": [x], "securities": ["A"]}}),
        ("fx", {"base": "USD", "rates": [{"currency": "EUR", "valid_time": x, "base_per_unit": 1.1}], "policy": {"mode": "refuse", "fresh_within_hours": 24, "max_age_hours": 120}, "at": "2024-03-01", "positions": [], "cash": [{"amount": 5, "currency": "USD"}]}),
        ("fx", {"base": "USD", "rates": [{"currency": "EUR", "valid_time": "2024-03-01", "base_per_unit": 1.1}], "policy": {"mode": "refuse", "fresh_within_hours": 24, "max_age_hours": 120}, "at": x, "positions": [], "cash": [{"amount": 5, "currency": "USD"}]}),
        ("calendar", {"calendar": "US", "start": x, "end": "2024-02-01", "check_dates": ["2024-01-15"]}),
        ("calendar", {"calendar": "US", "start": "2024-01-01", "end": "2024-02-01", "check_dates": [x]}),
        ("adapt", {"source": "pit_frame", "rows": [{"entity": "A", "available_at": x, "value": 1.0}], "as_of": "2020-01-03", "name": "s"}),
        ("adapt", {"source": "pit_frame", "rows": [{"entity": "A", "available_at": "2020-01-01", "value": 1.0}], "as_of": x, "name": "s"}),
    ]


@pytest.mark.parametrize("number", [20300228, 20300228.0, 0])
def test_every_datacontracts_route_refuses_a_number_in_a_time_position(number):
    api = DataContractsApi()
    for route, body in _dc_bodies(number):
        with pytest.raises(ApiError):
            getattr(api, route)(body)


def test_numeric_timestamp_is_the_documented_fix_for_the_round_two_repro():
    """The round-2 repro: ModelArtifact(fit_cutoff=20300228) made the look-ahead guard vacuous. It cannot be built; the same date as an ISO string works and the guard bites."""
    with pytest.raises(C.ContractError):
        C.ModelArtifact("m", "k", "v1", 20300228, "c")
    art = C.ModelArtifact("m", "k", "v1", "2030-02-28", "c")
    early = C.AlphaForecast(asset="A", as_of="2030-01-01", horizon_days=1, value=0.0, unit="simple_return", model_version="v1", provenance=SIM, uncertainty_status="not_estimated", assumptions=("a",))
    with pytest.raises(C.ContractError):
        art.check_can_forecast(early)


# ------------------------------------------------------------------------------------------------------------------------------------------------------ introspection of the contract fields
def _valid_instances():
    prov = C.Provenance(source="platform", content_hash="h", observed_through="2030-02-27", available_through="2030-02-28")
    return {
        "Provenance": prov,
        "DataSnapshot": C.DataSnapshot("s", "2030-03-01", ("A",), ("close",), prov, assumptions=("a",)),
        "FeatureSet": C.FeatureSet("f", "s", "2030-03-01", {"x": "2030-02-28"}, assumptions=("a",)),
        "MarketState": C.MarketState("2030-03-01", {"a": 0.5, "b": 0.5}, "filtered", model_version="m"),
        "AlphaForecast": C.AlphaForecast(asset="A", as_of="2030-03-01", horizon_days=1, value=0.0, unit="simple_return", model_version="v", provenance=prov, uncertainty_status="not_estimated", assumptions=("a",)),
        "DistributionForecast": C.DistributionForecast(asset="A", as_of="2030-03-01", horizon_days=1, model_version="v", provenance=prov, levels=(0.1, 0.9), values=(-1.0, 1.0), assumptions=("a",)),
        "RiskForecast": C.RiskForecast(as_of="2030-03-01", horizon_days=1, volatility=0.1, model_version="v", provenance=prov, var={0.95: 0.02}, es={0.95: 0.03}, assumptions=("a",)),
        "ResearchEvidence": C.ResearchEvidence(claim="c", kind="historical", method="m", statistic={"e": 1.0}, assumptions=("a",), n_observations=5, as_of="2030-03-01", provenance=prov),
        "PortfolioDecision": C.PortfolioDecision("d", "2030-03-01", {"A": 1.0}, "obj", "optimal"),
        "ExecutionPlan": C.ExecutionPlan("p", "d", "2030-03-01 16:00", "2030-03-04 16:00", "next_close", ()),
        "RealisedOutcome": C.RealisedOutcome("o", "s", "2030-03-10", {"r": 0.1}),
        "ModelArtifact": C.ModelArtifact("m", "k", "v", "2030-02-28", "c"),
        "ExperimentManifest": C.ExperimentManifest("e", "c", "d", "2030-03-01", "historical", prov),
    }


def test_field_kinds_cover_every_field_of_every_contract():
    assert set(C.FIELD_KINDS) == set(C.CONTRACTS)
    for name, cls in C.CONTRACTS.items():
        assert set(C.FIELD_KINDS[name]) == {f.name for f in dataclasses.fields(cls)}, f"{name}: FIELD_KINDS and the dataclass fields differ: a new field must declare its kind"


# values that are the WRONG type for each kind
WRONG = {"ident": [5, 3.5, ["x"], {"a": 1}, None, "", "   ", True], "text": [5, ["x"], {"a": 1}, None, True], "enum": [5, ["x"], None], "time": [20300228, 3.5, None, "not a date", ["x"]], "time?": [20300228, 3.5, "not a date", ["x"]],
         "num": ["0.1", True, None, ["x"], {"a": 1}], "num?": ["0.1", True, ["x"]], "int": ["5", 2.5, True, None], "bool": ["yes", 1, None], "map": [5, ["x"], "x", None], "map?": [5, ["x"], "x"],
         "seq": ["abc", 5, {"a": 1}, None], "strs": ["abc", 5, {"a": 1}, None, [5], [None]], "prov": [{"source": "simulated"}, "simulated", None, 5]}


def _cases():
    for name, kinds in C.FIELD_KINDS.items():
        for field, kind in kinds.items():
            for bad in WRONG[kind]:
                yield pytest.param(name, field, kind, bad, id=f"{name}.{field}[{kind}]={bad!r}"[:90])


@pytest.mark.parametrize("name,field,kind,bad", list(_cases()))
def test_every_contract_field_refuses_a_value_of_the_wrong_type(name, field, kind, bad):
    inst = _valid_instances()[name]
    kw = {f.name: getattr(inst, f.name) for f in dataclasses.fields(inst) if f.init}
    kw[field] = bad
    with pytest.raises((C.ContractError, TypeError, ValueError)):
        type(inst)(**kw)


def test_the_remaining_text_fields_named_in_the_round_two_report():
    inst = _valid_instances()
    for field in ("claim", "method"):
        for bad in (["x"], {"a": 1}, 5, "", "  "):
            kw = {f.name: getattr(inst["ResearchEvidence"], f.name) for f in dataclasses.fields(C.ResearchEvidence)}
            kw[field] = bad
            with pytest.raises(C.ContractError):
                C.ResearchEvidence(**kw)
    for bad in (5, ["x"], {"a": 1}, "", "  "):
        kw = {f.name: getattr(inst["ExperimentManifest"], f.name) for f in dataclasses.fields(C.ExperimentManifest)}
        kw["dataset_key"] = bad
        with pytest.raises(C.ContractError):
            C.ExperimentManifest(**kw)


def test_whitespace_only_identifiers_do_not_count_as_identifying_provenance():
    for kw in (dict(content_hash="   "), dict(dataset_key="\t"), dict(lineage=(" ",)), dict(content_hash="  ", dataset_key=" ", lineage=("", " "))):
        with pytest.raises(C.ContractError, match="nothing identifies"):
            C.AlphaForecast(asset="A", as_of="2030-03-01", horizon_days=1, value=0.0, unit="simple_return", model_version="v", provenance=C.Provenance(source="platform", **kw), uncertainty_status="not_estimated", assumptions=("a",))
    with pytest.raises(C.ContractError, match="content hash"):
        C.DataSnapshot("s", "2030-03-01", ("A",), ("close",), C.Provenance(source="platform", content_hash="  "))


def test_manifest_from_report_without_a_dataset_key_is_refused_not_given_an_empty_key():
    rep = {"id": "e1", "config_hash": "c", "created": "2030-01-01", "provenance": {"source": "platform"}}
    with pytest.raises(C.ContractError, match="dataset_key"):
        C.manifest_from_report(rep)
    assert C.manifest_from_report({**rep, "dataset_key": "ds1"}).dataset_key == "ds1"


# ------------------------------------------------------------------------------------------------------------------------------------------------------ assumptions are a rule
@pytest.mark.parametrize("src", C.SOURCES)
def test_all_three_forecast_contracts_require_non_blank_assumptions_for_every_source(src):
    prov = C.Provenance(source=src, content_hash="h")
    alpha = dict(asset="A", as_of="2030-03-01", horizon_days=1, value=0.0, unit="simple_return", model_version="v", provenance=prov, uncertainty_status="not_estimated")
    dist = dict(asset="A", as_of="2030-03-01", horizon_days=1, model_version="v", provenance=prov, levels=(0.1, 0.9), values=(-1.0, 1.0))
    risk = dict(as_of="2030-03-01", horizon_days=1, volatility=0.1, model_version="v", provenance=prov)
    for cls, kw in ((C.AlphaForecast, alpha), (C.DistributionForecast, dist), (C.RiskForecast, risk)):
        for bad in ((), [], ("",), ("  ",), ("ok", "\n"), (None,), (5,), "text"):
            with pytest.raises(C.ContractError):
                cls(**kw, assumptions=bad)
        assert cls(**kw, assumptions=("residuals are Gaussian",)).assumptions == ("residuals are Gaussian",)
        assert cls(**kw, assumptions=["a list is stored as a tuple"]).assumptions == ("a list is stored as a tuple",)


def test_no_in_repo_producer_relies_on_a_default_assumption():
    """Producers that build forecasts state their own assumptions: the ledger adapter, the portfolio-engine integration, the panel adapter (caller-supplied, required) and the API samples."""
    import json
    import re
    from pathlib import Path

    fc = C.forecasts_from_commitment({"forecasts": json.dumps({"A": 0.1}), "decision_ts": "2020-01-01", "horizon": 5, "data_cutoff": "2020-01-01", "strategy_version": "s", "universe_version": "u"})
    assert fc and all(f.assumptions and all(a.strip() for a in f.assumptions) for f in fc)
    src = Path("src/webapp/static/datacontracts.js").read_text()
    for name in ("AlphaForecast", "DistributionForecast", "RiskForecast"):
        line = re.search(rf"^\s*{name}: \{{.*$", src, re.M).group(0)
        assert "assumptions:" in line, f"the UI sample for {name} must state assumptions"
    with pytest.raises(ad.AdapterError, match="assumptions"):
        ad.forecasts_from_panel(_panel(), "2020-01-02", 5, "m", SIM)


def test_rules_catalog_lists_the_new_rules():
    cat = {c["name"]: c for c in C.catalog()}
    for n in ("AlphaForecast", "DistributionForecast", "RiskForecast"):
        assert any("assumptions" in r for r in cat[n]["rules"])
    assert any("dataset_key" in r for r in cat["ExperimentManifest"]["rules"])


# ------------------------------------------------------------------------------------------------------------------------------------------------------ prospective lag: one function
def _run(recorded, decision):
    r = pl.PipelineRun("r", decision, "prospective")
    prev = None
    for st in pl.STAGES:
        asof = decision if st in pl.PRE_DECISION else pd.Timestamp(decision) + pd.Timedelta(days=12)
        r.add(st, f"{st}-1", asof, () if prev is None else (prev,), content={"s": st}, recorded_at=recorded)
        prev = f"{st}-1"
    return r


def _lagged(r):
    return any("business day" in p for p in r.problems())


def test_pipeline_lag_is_the_ledger_function_not_a_copy():
    assert pl.record_deadline is ledger.record_deadline and pl.MAX_RECORD_LAG_BDAYS == ledger.MAX_FILL_LAG_BDAYS
    src = open(pl.__file__).read()
    assert "pd.Timedelta(days=1)      #" not in src and "normalize() + pd.offsets.BDay" not in src            # the round-2 +1 day / normalize copy is gone


# RETIRED round 17: the strict scalar-time gate (owner directive: refuse zone-less clock times at strict research boundaries) legitimately changed this test's premise (it feeds zone-less clock times). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_section5_round16_legacy_policy.py; skip is applied by tests/retired_round17.txt.
def test_property_pipeline_never_laxer_than_the_ledger_for_any_declared_label_start():
    """For random decisions, record times and DECLARED label starts: whenever the ledger calls a commitment a replay because of the time rule, the pipeline flags it, for every label start the ledger may trust
    (earlier than its cap); and for the capped case both agree exactly."""
    rng = random.Random(5)
    for _ in range(600):
        dts = pd.Timestamp("2019-01-01") + pd.Timedelta(minutes=rng.randrange(0, 60 * 24 * 900))
        created = dts + pd.Timedelta(minutes=rng.randrange(-60 * 12, 60 * 24 * 7))
        label = dts + pd.Timedelta(minutes=rng.randrange(1, 60 * 24 * 6))
        cls, _ = ledger.classify(created, dts, label, dts, dts, "2000-01-01")
        lagged = _lagged(_run(str(created), str(dts)))
        if cls == "prospective":
            assert not lagged, (dts, created, label)                                                         # the ledger accepts => the pipeline accepts (it only knows the cap)
        if not lagged:
            far = ledger.classify(created, dts, dts + pd.Timedelta(days=3650), dts, dts, "2000-01-01")[0]
            assert far == "prospective", (dts, created)                                                      # the pipeline accepts => the ledger accepts at the cap
    for dts, created in itertools.product(pd.date_range("2020-06-01", periods=7), (pd.Timedelta(hours=h) for h in (-1, 0, 23, 24, 25, 47, 48, 72))):
        t = dts + pd.Timedelta(hours=9)
        assert _lagged(_run(str(t + created), str(t))) == (t + created >= ledger.record_deadline(t))


# ------------------------------------------------------------------------------------------------------------------------------------------------------ API range and cost
@pytest.mark.parametrize("day", ["0001-01-01", "1600-12-31", "1677-01-01", "2400-01-01", "9999-12-31"])
def test_calendar_dates_outside_the_supported_range_are_a_clean_400(day):
    base = {"calendar": "US", "start": "2024-01-01", "end": "2024-02-01", "check_dates": ["2024-01-15"], "convention": "following"}
    for k in ("start", "end"):
        with pytest.raises(ApiError, match="between"):
            DataContractsApi().calendar({**base, k: day})
    with pytest.raises(ApiError, match="between"):
        DataContractsApi().calendar({**base, "check_dates": [day]})


def test_quality_span_cap_refuses_before_any_work_and_the_estimate_is_measured():
    body = {"dates": ["0001-01-01", "2020-01-03", "2020-01-06"], "close": [1.0, 1.1, 1.2], "asset_class": "equity"}
    t0 = time.perf_counter()
    with pytest.raises(ApiError, match="spans 2019 years"):
        DataLayerApi().quality(body)
    assert time.perf_counter() - t0 < 1.0
    # the cap sits at a span whose cost is below ~1 s on this machine: measure the largest accepted span rather than assuming it
    idx = pd.DatetimeIndex(["1925-01-04", "2021-01-04", "2021-01-05"])
    t0 = time.perf_counter()
    dl.quality_score(pd.DataFrame({"close": [1.0, 1.1, 1.2]}, index=idx), "x")
    cost = time.perf_counter() - t0
    assert cost < 2.0, f"a span of 96 years took {cost:.2f}s; MAX_QUALITY_SPAN_YEARS={dl.MAX_QUALITY_SPAN_YEARS} is too large for this machine"
    assert dl.QUALITY_SECONDS_PER_YEAR * dl.MAX_QUALITY_SPAN_YEARS < 1.0
    with pytest.raises(dl.DataLayerError):
        dl.quality_score(pd.DataFrame({"close": [1.0, 1.1]}, index=pd.DatetimeIndex(["1900-01-01", "2020-01-01"])), "x")


def test_ml_prospective_time_guard_matches_the_research_contracts_one():
    # ml must not import research (architecture ratchet), so prospective.py carries its own copy of the numeric-time guard: they must agree.
    import numpy as np

    from src.ml import prospective as pr
    from src.research import contracts as rc

    assert pr._NUMERIC_TIME_MESSAGE == rc.NUMERIC_TIME_MESSAGE
    for v in (20300228, 1.5, True, np.int64(3), np.float32(2.0), np.bool_(True)):
        assert rc.is_numeric_time(v)
        with pytest.raises(pr.LedgerError):
            pr._ts(v)
    for v in ("2030-02-28", pd.Timestamp("2030-02-28"), np.datetime64("2030-02-28")):
        assert not rc.is_numeric_time(v)
        assert pr._ts(v) == pd.Timestamp(v)
