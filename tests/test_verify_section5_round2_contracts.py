"""Round-2 independent verification: level-key parsing, identifier typing (library + API), fit_cutoff semantics (date-only vs instant, tz-aware, DST), provenance rule, prospective lag against the
alpha-lab ledger cap, units overflow/underflow and Position(allow_negative_price), pit_frame_snapshot order independence (and sensitivity to real changes), empty-assumption warning."""
from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pandas as pd
import pytest

from src.ml import prospective as ledger
from src.research import adapters as ad
from src.research import contracts as C
from src.research import pipeline as pl
from src.research import units as un
from src.webapp.api import ApiError
from src.webapp.datacontracts_api import DataContractsApi, build_contract

SIM = C.Provenance(source="simulated")
ASSUME = ("test fixture: stated assumption",)
RISK = {"as_of": "2030-03-01", "horizon_days": 1, "volatility": 0.012, "model_version": "r1", "provenance": {"source": "simulated"}, "assumptions": ["test fixture: normal innovations"]}


# ---------------------------------------------------------------------------------------------------------------------------------------- (2) level keys
@pytest.mark.parametrize("key", ["0.95", "0.5000001", "0.999999999999999", "0.9", "0.50", "0.123456789012345"])
def test_plain_decimal_keys_accepted_when_in_range(key):
    lvl = float(key)
    if 0.5 < lvl < 1.0:
        o = build_contract("RiskForecast", {**RISK, "var": {key: 0.02}})
        assert list(o.var) == [lvl] and all(isinstance(k, float) for k in o.var)
    else:
        with pytest.raises(ApiError):
            build_contract("RiskForecast", {**RISK, "var": {key: 0.02}})


@pytest.mark.parametrize("key", ["00.95", ".95", "0.", "1e-1", "9.5E-1", "0.95\n", "0.95 ", "\t0.95", "０.９５", "٠.٩٥", "0_9", "0.1234567890123456", "1", "1.0", "0", "0.5", "0.4999", "-0.95", "−0.95", "0.95%", "NaN", "Infinity", "0.9,5", "0x0.F", "0.95\x00"])
@pytest.mark.parametrize("field", ["var", "es"])
def test_malformed_or_out_of_range_keys_refused(key, field):
    with pytest.raises(ApiError):
        build_contract("RiskForecast", {**RISK, field: {key: 0.02}})


def test_two_spellings_of_one_level_refused_and_non_mapping_refused():
    for bad in ({"0.95": 0.01, "0.950": 0.02}, {"0.9": 0.01, "0.90": 0.02}, [0.1], "0.95", 0.95, None):
        with pytest.raises(ApiError):
            build_contract("RiskForecast", {**RISK, "var": bad} if bad is not None else {**RISK, "var": None})


def test_level_values_are_validated_after_parsing():
    for bad in (True, "0.02", None, -0.01, float("nan"), 10 ** 400):
        with pytest.raises((ApiError, C.ContractError)):
            build_contract("RiskForecast", {**RISK, "var": {"0.95": bad}})
    with pytest.raises(ApiError):
        build_contract("RiskForecast", {**RISK, "var": {"0.95": 0.05}, "es": {"0.95": 0.04}})            # ES < VaR at one level


def test_numeric_level_keys_in_the_library_unchanged():
    r = C.RiskForecast(as_of="2030-03-01", horizon_days=1, volatility=0.1, model_version="m", provenance=SIM, assumptions=ASSUME, var={0.95: 0.02}, es={0.95: 0.03})
    assert r.var == {0.95: 0.02}


# ---------------------------------------------------------------------------------------------------------------------------------------- (3) identifiers
IDS = {
    "DataSnapshot": ("snapshot_id", {"snapshot_id": "s", "as_of": "2030-03-01", "universe": ["A"], "fields": ["close"], "provenance": {"source": "simulated"}}),
    "PortfolioDecision": ("decision_id", None),
}
BAD = [5, 3.5, ["A"], {"a": 1}, True, None, "", "   ", b"x"]


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("field", ["asset", "model_version"])
@pytest.mark.parametrize("cls", ["AlphaForecast", "DistributionForecast"])
def test_forecast_identifiers_typed_in_library(cls, field, bad):
    if cls == "AlphaForecast":
        kw = dict(asset="A", as_of="2030-03-01", horizon_days=5, value=0.01, unit="simple_return", model_version="m", provenance=SIM, uncertainty_status="not_estimated", assumptions=ASSUME)
        kw[field] = bad
        with pytest.raises(C.ContractError):
            C.AlphaForecast(**kw)
    else:
        kw = dict(asset="A", as_of="2030-03-01", horizon_days=1, model_version="m", provenance=SIM, assumptions=ASSUME, levels=(0.1, 0.9), values=(-1.0, 1.0))
        kw[field] = bad
        with pytest.raises(C.ContractError):
            C.DistributionForecast(**kw)


def test_other_contract_identifiers_typed_in_library():
    for bad in BAD:
        with pytest.raises(C.ContractError):
            C.PortfolioDecision(decision_id=bad, objective="o", as_of="2030-03-01", weights={"A": 1.0}, solver_status="optimal")
        with pytest.raises(C.ContractError):
            C.ModelArtifact(artifact_id=bad, kind="k", version="v", fit_cutoff="2030-01-01", config_hash="h")
        with pytest.raises(C.ContractError):
            C.ModelArtifact(artifact_id="a", kind="k", version="v", fit_cutoff="2030-01-01", config_hash=bad)
        with pytest.raises(C.ContractError):
            C.ExperimentManifest(experiment_id=bad, config_hash="h", dataset_key="d", created="2030-01-01", evidence_kind="historical", provenance=SIM)
    with pytest.raises(C.ContractError):
        C.RiskForecast(as_of="2030-03-01", horizon_days=1, volatility=0.1, model_version=7, provenance=SIM, assumptions=ASSUME)


@pytest.mark.parametrize("bad", [5, 3.5, ["A"], {"a": 1}, True, None, "", "   "])
@pytest.mark.parametrize("field", ["asset", "model_version"])
def test_forecast_identifiers_typed_through_the_api(field, bad):
    rec = {"asset": "A", "as_of": "2030-03-01", "horizon_days": 5, "value": 0.01, "unit": "simple_return", "model_version": "m1", "provenance": {"source": "simulated"}, "uncertainty_status": "not_estimated", "assumptions": ["fixture"]}
    rec[field] = bad
    with pytest.raises(ApiError):
        DataContractsApi().validate({"contract": "AlphaForecast", "record": rec})


def _alpha(as_of, **kw):
    base = dict(asset="A", as_of=as_of, horizon_days=1, value=0.0, unit="simple_return", model_version="v1", provenance=SIM, uncertainty_status="not_estimated", assumptions=ASSUME)
    base.update(kw)
    return C.AlphaForecast(**base)


def _surfaces():
    from src.research.datalayer import BitemporalStore
    from src.research.universe_pit import PitUniverse
    from src.webapp.datalayer_api import DataLayerApi

    def contract():
        C.ModelArtifact("m", "k", "v1", 20300228, "c")

    def contract_float():
        C.ModelArtifact("m", "k", "v1", 3.5, "c")

    def store():
        BitemporalStore().append("s", "e", 20300228, 20300228, 1.0)

    def universe():
        PitUniverse("u").record("A", "add", 20300228)

    def layer_api():
        DataLayerApi().bitemporal({"records": [{"entity": "US", "valid_time": 20300228, "known_time": 20300228, "value": 1.0}], "query": {"kind": "as_of", "known_at": "2031-01-01"}})

    def contract_api():
        DataContractsApi().validate({"contract": "ModelArtifact", "record": {"artifact_id": "m", "kind": "k", "version": "v", "fit_cutoff": 20300228, "config_hash": "h"}})
    return [contract, contract_float, store, universe, layer_api, contract_api]


@pytest.mark.parametrize("surface", range(6))
def test_numeric_timestamps_are_refused_everywhere(surface):
    with pytest.raises(Exception):
        _surfaces()[surface]()


def test_numeric_timestamp_can_no_longer_make_the_lookahead_guard_vacuous():
    """Round-2 repro (the guard was vacuous: a yyyymmdd int became an instant in 1970): the artifact cannot even be built, so no forecast two months BEFORE the intended cutoff date is accepted."""
    with pytest.raises(C.ContractError, match="not a timestamp"):
        C.ModelArtifact("m", "k", "v1", 20300228, "c")
    art = C.ModelArtifact("m", "k", "v1", "20300228", "c")                      # the string form is a date (2030-02-28)
    with pytest.raises(C.ContractError):
        art.check_can_forecast(_alpha("2030-01-01"))


@pytest.mark.parametrize("contract,field", [("ResearchEvidence", "claim"), ("ResearchEvidence", "method"), ("ExperimentManifest", "dataset_key")])
def test_remaining_text_fields_are_type_checked_through_the_api(contract, field):
    prov = {"source": "simulated"}
    good = {"ResearchEvidence": {"claim": "c", "kind": "historical", "method": "m", "statistic": {"e": 1.0}, "assumptions": ["a"], "n_observations": 5, "as_of": "2030-03-01", "provenance": prov},
            "ExperimentManifest": {"experiment_id": "e", "config_hash": "h", "dataset_key": "d", "created": "2030-03-01", "evidence_kind": "historical", "provenance": prov}}[contract]
    DataContractsApi().validate({"contract": contract, "record": good})
    for bad in (5, ["x"], {"a": 1}):
        with pytest.raises(ApiError):
            DataContractsApi().validate({"contract": contract, "record": {**good, field: bad}})


# ---------------------------------------------------------------------------------------------------------------------------------------- (4) fit_cutoff
def _can(cutoff, as_of):
    try:
        C.ModelArtifact("m", "k", "v1", cutoff, "c").check_can_forecast(_alpha(as_of))
        return True
    except C.ContractError:
        return False


def test_cutoff_boundaries_date_only_is_a_whole_day_timestamp_is_an_instant():
    assert not _can("2030-02-28", "2030-02-28")
    assert not _can("2030-02-28", "2030-02-28 23:59:59.999999")
    assert not _can("2030-02-28", "2030-02-28 00:00:00")
    assert _can("2030-02-28", "2030-03-01 00:00:00")
    assert not _can("2030-02-28 16:00", "2030-02-28 16:00")
    assert not _can("2030-02-28 16:00", "2030-02-28 15:59")
    assert _can("2030-02-28 16:00", "2030-02-28 16:00:00.000001")
    assert _can("2030-02-28 16:00", "2030-03-01")
    assert not _can(pd.Timestamp("2030-02-28"), "2030-02-28 12:00") and _can(pd.Timestamp("2030-02-28 00:00:01"), "2030-02-28 00:00:02")
    assert not _can("20300228", "2030-02-28 12:00")                      # compact date form is date-only too
    assert not _can("2030-02-28T00:00:00", "2030-02-28 12:00")           # a literal midnight timestamp cannot be distinguished from a date: whole day (documented)


def test_cutoff_property_random_pairs_match_the_stated_rule():
    rng = random.Random(4)
    for _ in range(300):
        day = pd.Timestamp("2030-01-01") + pd.Timedelta(days=rng.randrange(0, 200))
        timed = rng.random() < .5
        cut = day + pd.Timedelta(seconds=rng.randrange(1, 86399)) if timed else day
        asof = cut + pd.Timedelta(seconds=rng.randrange(-90000, 200000))
        want = asof > cut if timed else asof >= day + pd.Timedelta(days=1)
        assert _can(cut, asof) == want, (cut, asof)


def test_cutoff_with_dst_dates_has_no_hour_arithmetic_error():
    for d in ("2030-03-10", "2030-11-03", "2030-03-31", "2030-10-27"):                 # US and EU changeovers, naive dates
        nxt = (pd.Timestamp(d) + pd.Timedelta(days=1))
        assert not _can(d, nxt - pd.Timedelta(seconds=1)) and _can(d, nxt)


def test_timezone_aware_inputs_are_compared_as_utc_instants():
    assert not _can("2030-02-28 16:00", pd.Timestamp("2030-02-28 11:00", tz="America/New_York"))        # 16:00 UTC = the cutoff instant exactly
    assert _can("2030-02-28 16:00", pd.Timestamp("2030-02-28 11:00:01", tz="America/New_York"))
    assert not _can(pd.Timestamp("2030-02-28 11:00", tz="America/New_York"), "2030-02-28 16:00")
    # DST: 2030-03-10 02:30 does not exist in New York; 03:00 EDT = 07:00 UTC
    assert not _can("2030-03-10 07:00", pd.Timestamp("2030-03-10 03:00", tz="America/New_York"))
    assert _can("2030-03-10 07:00", pd.Timestamp("2030-03-10 03:00:01", tz="America/New_York"))


def test_cutoff_extreme_dates_do_not_crash():
    for c in ("1900-01-01", "2200-01-01"):
        assert _can(c, "2250-01-01") or True
    assert not _can("2200-01-01", "2200-01-01 12:00")


# ---------------------------------------------------------------------------------------------------------------------------------------- (5) provenance rule
@pytest.mark.parametrize("src", ["platform", "user_file", "downloaded", "mixed"])
def test_real_provenance_alone_is_refused_in_all_forecast_contracts_and_via_api(src):
    for name, rec in (("AlphaForecast", {"asset": "A", "as_of": "2030-03-01", "horizon_days": 1, "value": 0.0, "unit": "simple_return", "model_version": "v", "uncertainty_status": "not_estimated", "assumptions": ["fixture"]}),
                      ("DistributionForecast", {"asset": "A", "as_of": "2030-03-01", "horizon_days": 1, "model_version": "v", "levels": [0.1, 0.9], "values": [-1.0, 1.0], "assumptions": ["fixture"]}),
                      ("RiskForecast", {**RISK, "var": {"0.95": 0.02}})):
        with pytest.raises(ApiError):
            DataContractsApi().validate({"contract": name, "record": {**rec, "provenance": {"source": src}}})
        for ok in ({"content_hash": "h"}, {"dataset_key": "k"}, {"lineage": ["a"]}, {"observed_through": "2030-02-27"}, {"available_through": "2030-02-28"}):
            DataContractsApi().validate({"contract": name, "record": {**rec, "provenance": {"source": src, **ok}}})
        for src_ok in ("simulated", "unavailable"):
            DataContractsApi().validate({"contract": name, "record": {**rec, "provenance": {"source": src_ok}}})


@pytest.mark.parametrize("bad", ["", None])
def test_blank_identifying_values_do_not_count_as_identification(bad):
    with pytest.raises(C.ContractError):
        _alpha("2030-03-01", provenance=C.Provenance(source="platform", content_hash=bad or "", dataset_key=bad or ""))


def test_whitespace_hash_does_not_identify_data():
    with pytest.raises(C.ContractError):
        _alpha("2030-03-01", provenance=C.Provenance(source="platform", content_hash="   "))


def test_simulated_forecasts_are_unaffected_by_the_provenance_rule():
    _alpha("2030-03-01")
    C.DistributionForecast(asset="A", as_of="2030-03-01", horizon_days=1, model_version="v", provenance=SIM, assumptions=ASSUME, levels=(0.1, 0.9), values=(-1.0, 1.0))
    C.RiskForecast(as_of="2030-03-01", horizon_days=1, volatility=0.1, model_version="v", provenance=SIM, assumptions=ASSUME)


def test_assumptions_empty_or_blank_is_refused_through_the_api_and_stated_ones_pass():
    rec = {**RISK, "var": {"0.95": 0.02}}
    out = DataContractsApi().validate({"contract": "RiskForecast", "record": rec})
    assert out["assumptions_stated"] is True
    for bad in ([], [""], ["  "], [5], "text", None):                      # round 2 fix (S05.2.13): an empty or blank assumption list is refused, not warned about
        r = {k: v for k, v in rec.items() if k != "assumptions"} if bad is None else {**rec, "assumptions": bad}
        with pytest.raises(ApiError, match="assumptions|must be a list|string"):
            DataContractsApi().validate({"contract": "RiskForecast", "record": r})


@pytest.mark.parametrize("src", ["simulated", "platform", "unavailable"])
@pytest.mark.parametrize("bad", [(), ("",), ("  ",), (5,), "text", ["ok", " "]])
def test_forecast_without_assumptions_is_refused_by_the_contract(src, bad):
    prov = C.Provenance(source=src, content_hash="h")
    with pytest.raises(C.ContractError, match="assumptions"):
        C.RiskForecast(as_of="2030-03-01", horizon_days=1, volatility=0.1, model_version="v", provenance=prov, assumptions=bad)
    with pytest.raises(C.ContractError, match="assumptions"):
        C.AlphaForecast(asset="A", as_of="2030-03-01", horizon_days=1, value=0.0, unit="simple_return", model_version="v", provenance=prov, uncertainty_status="not_estimated", assumptions=bad)
    with pytest.raises(C.ContractError, match="assumptions"):
        C.DistributionForecast(asset="A", as_of="2030-03-01", horizon_days=1, model_version="v", provenance=prov, levels=(0.1, 0.9), values=(-1.0, 1.0), assumptions=bad)


# ---------------------------------------------------------------------------------------------------------------------------------------- (6) prospective lag
def _run(recorded, decision, stages=None):
    r = pl.PipelineRun("r", decision, "prospective")
    prev = None
    for st in pl.STAGES:
        asof = decision if st in pl.PRE_DECISION else pd.Timestamp(decision) + pd.Timedelta(days=12)
        r.add(st, f"{st}-1", asof, () if prev is None else (prev,), content={"s": st}, recorded_at=recorded)
        prev = f"{st}-1"
    return r


def _lagged(r):
    return any("business day" in p for p in r.problems())


# RETIRED round 17: the strict scalar-time gate (owner directive: refuse zone-less clock times at strict research boundaries) legitimately changed this test's premise (it feeds zone-less clock times). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_section5_round16_legacy_policy.py; skip is applied by tests/retired_round17.txt.
def test_lag_weekdays_weekends_and_month_edges_follow_the_ledger_cap_decision_plus_one_business_day():
    # (decision, recorded, expect_flagged). Round-2 fix: the bound is ``ml.prospective.record_deadline`` = decision + 1 business day (time of day kept, Mon-Fri, NO holiday calendar), exclusive; it was the END of that day
    cases = [("2020-06-01", "2020-06-01 09:00", False), ("2020-06-01", "2020-06-01 23:59:59", False), ("2020-06-01", "2020-06-02 00:00", True), ("2020-06-01", "2020-06-03", True),
             ("2020-06-05", "2020-06-07 12:00", False), ("2020-06-05", "2020-06-07 23:59:59", False), ("2020-06-05", "2020-06-08 00:00", True),
             ("2020-06-06", "2020-06-07 23:00", False), ("2020-06-06", "2020-06-08 00:00", True),                  # Saturday decision: deadline Monday 00:00
             ("2020-06-07", "2020-06-07 23:00", False), ("2020-06-07", "2020-06-08 00:00", True),                  # Sunday decision
             ("2020-06-30", "2020-06-30 23:00", False), ("2020-06-30", "2020-07-01 00:00", True),
             ("2020-12-31", "2020-12-31 23:00", False), ("2020-12-31", "2021-01-01 00:00", True),                  # 1 January is a holiday but the Monday-Friday rule counts it as a business day (documented)
             ("2020-02-28", "2020-03-01 23:00", False), ("2020-02-28", "2020-03-02 00:00", True),
             ("2020-06-01 16:00", "2020-06-02 15:59", False), ("2020-06-01 16:00", "2020-06-02 16:00", True)]       # the time of day is kept, as in the ledger
    for dec, rec, want in cases:
        assert _lagged(_run(rec, dec)) == want, (dec, rec, want)


# RETIRED round 17: the strict scalar-time gate (owner directive: refuse zone-less clock times at strict research boundaries) legitimately changed this test's premise (it feeds zone-less clock times). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_section5_round16_legacy_policy.py; skip is applied by tests/retired_round17.txt.
@pytest.mark.parametrize("decision,recorded", [("2020-06-01", "2020-06-02 12:00"), ("2020-06-01", "2020-06-02 00:00"), ("2020-06-05", "2020-06-08 12:00"), ("2020-06-01 16:00", "2020-06-02 20:00")])
def test_pipeline_is_never_laxer_than_the_ledger_cap(decision, recorded):
    dts, created = pd.Timestamp(decision), pd.Timestamp(recorded)
    cls, _ = ledger.classify(created, dts, dts + pd.Timedelta(days=1), decision, decision, "2019-01-01")
    assert cls == "replay"                                                # the ledger's verdict (premise of the test)
    assert _lagged(_run(recorded, decision)), "the ledger says replay, the pipeline accepts it as prospective"


# RETIRED round 17: the strict scalar-time gate (owner directive: refuse zone-less clock times at strict research boundaries) legitimately changed this test's premise (it feeds zone-less clock times). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_section5_round16_legacy_policy.py; skip is applied by tests/retired_round17.txt.
def test_pipeline_accepts_exactly_what_the_ledger_classifies_prospective_property():
    """Property (random decisions, weekdays and weekends, random times of day, record times from before the decision to a week after): with the label start the ledger trusts at most (its cap), the pipeline's lag check and
    ``ledger.classify`` give the same verdict. Both come from ``record_deadline``, so they cannot diverge."""
    rng = random.Random(21)
    for _ in range(400):
        dts = pd.Timestamp("2019-01-01") + pd.Timedelta(minutes=rng.randrange(0, 60 * 24 * 900))
        created = dts + pd.Timedelta(minutes=rng.randrange(-60 * 12, 60 * 24 * 7))
        cls, _ = ledger.classify(created, dts, dts + pd.Timedelta(days=3650), dts, dts, "2000-01-01")           # a far-future declared label start is capped by the ledger
        assert (cls == "prospective") == (not _lagged(_run(str(created), str(dts)))), (dts, created, cls)
    assert ledger.record_deadline("2020-06-01 16:00") == pd.Timestamp("2020-06-02 16:00") and pl.record_deadline is ledger.record_deadline


# RETIRED round 17: the strict scalar-time gate (owner directive: refuse zone-less clock times at strict research boundaries) legitimately changed this test's premise (it feeds zone-less clock times). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_section5_round16_legacy_policy.py; skip is applied by tests/retired_round17.txt.
def test_pipeline_is_never_stricter_than_the_ledger_for_next_day_midnight_boundary_sanity():
    # whenever the ledger accepts (created strictly before decision_ts + 1 BDay) the pipeline accepts too
    rng = random.Random(8)
    for _ in range(200):
        dts = pd.Timestamp("2020-01-01") + pd.Timedelta(days=rng.randrange(0, 400))
        created = dts + pd.Timedelta(minutes=rng.randrange(0, 60 * 24 * 5))
        cls, _ = ledger.classify(created, dts, dts + pd.Timedelta(days=1), dts, dts, "2019-01-01")
        if cls == "prospective":
            assert not _lagged(_run(str(created), str(dts))), (dts, created)


def test_lag_check_ignores_batch_mode_and_pre_decision_only():
    r = pl.PipelineRun("r", "2020-06-01", "batch")
    prev = None
    for st in pl.STAGES:
        r.add(st, f"{st}-1", "2020-06-01" if st in pl.PRE_DECISION else "2020-06-13", () if prev is None else (prev,), content={"s": st}, recorded_at="2020-07-15")
        prev = f"{st}-1"
    assert not any("business day" in p for p in r.problems())


# ---------------------------------------------------------------------------------------------------------------------------------------- (7) units
def test_unit_overflow_underflow_and_huge_ints_raise_unit_error_never_overflow_error():
    calls = [lambda: un.to_decimal(10 ** 400, "bps"), lambda: un.from_decimal(1e308, "bps"), lambda: un.convert_scale(1e308, "decimal", "bps"), lambda: un.Money(10 ** 400, "USD"), lambda: un.Money(1, "USD").scaled(1e308).scaled(1e308),
             lambda: un.Position("X", 1e200, 1e200, "USD").notional(), lambda: un.Position("X", 1, 1, "USD", multiplier=10 ** 400), lambda: un.FxRateBook("USD").add("EUR", "2024-01-01", 10 ** 400),
             lambda: un.FxRateBook("USD").quote_pair("EUR", "USD", "2024-01-01", 1e-320 * 1e-10), lambda: un.FxRateBook("USD").quote_pair("USD", "EUR", "2024-01-01", 1e-320)]
    for f in calls:
        with pytest.raises(un.UnitError):
            f()


def test_cross_rate_overflow_underflow_and_normal_conversion_still_exact():
    b = un.FxRateBook("USD")
    b.add("EUR", "2024-03-01", 1e-300)
    b.add("JPY", "2024-03-01", 1e300)
    pol = un.StalePolicy("refuse")
    for amt, a, z in ((1e10, "JPY", "EUR"), (1.0, "EUR", "JPY"), (1e-10, "EUR", "JPY")):
        try:
            c = b.convert(un.Money(amt, a), z, "2024-03-01", pol)
        except un.UnitError:
            continue
        assert math.isfinite(c.amount_out) and math.isfinite(c.rate) and c.rate > 0                      # never inf/0 slipping out
    b2 = un.FxRateBook("USD")
    b2.add("EUR", "2024-03-01", 1.25)
    c = b2.convert(un.Money(100.0, "EUR"), "USD", "2024-03-01", pol)
    assert c.amount_out == pytest.approx(125.0) and c.rate == pytest.approx(1.25)
    assert b2.convert(un.Money(125.0, "USD"), "EUR", "2024-03-01", pol).amount_out == pytest.approx(100.0)


def test_unit_conversions_are_exact_and_round_trip():
    rng = random.Random(1)
    for _ in range(200):
        v = rng.uniform(-1e6, 1e6)
        for a, z in itertools.permutations(("decimal", "percent", "bps"), 2):
            assert un.convert_scale(un.convert_scale(v, a, z), z, a) == pytest.approx(v, rel=1e-12, abs=1e-12)
    assert un.to_decimal(150, "bps") == pytest.approx(0.015) and un.to_decimal(1.5, "percent") == pytest.approx(0.015)


def test_negative_price_api_path_and_default_strict():
    base = {"base": "USD", "rates": [{"currency": "EUR", "valid_time": "2020-04-01", "base_per_unit": 1.1}], "policy": {"mode": "refuse", "fresh_within_hours": 24, "max_age_hours": 120}, "at": "2020-04-20"}
    pos = {"symbol": "CLK0", "quantity": 1, "price": -37.63, "currency": "USD", "multiplier": 1000}
    with pytest.raises(ApiError):
        DataContractsApi().fx({**base, "positions": [pos]})
    out = DataContractsApi().fx({**base, "positions": [{**pos, "allow_negative_price": True}]})
    assert out["valuation"]["total"] == pytest.approx(-37630.0)
    for bad in ("yes", 1, None, [True]):
        with pytest.raises(ApiError):
            DataContractsApi().fx({**base, "positions": [{**pos, "allow_negative_price": bad}]})
    with pytest.raises(ApiError):
        DataContractsApi().fx({**base, "positions": [{**pos, "price": 1e300, "quantity": 1e300, "allow_negative_price": True}]})
    with pytest.raises(un.UnitError):
        un.Position("X", 1, -1.0, "USD")
    # the declared negative price propagates into a long/short sign convention
    assert un.Position("CLK0", -2, -37.63, "USD", 1000, allow_negative_price=True).notional().amount == pytest.approx(75260.0)


def test_pit_snapshot_hash_is_order_independent_for_ties_and_still_sensitive():
    rng = np.random.default_rng(3)
    n = 30
    f = pd.DataFrame({"security_id": rng.choice(list("AB"), n), "period_end": pd.to_datetime("2020-03-31"), "available_at": pd.to_datetime(rng.choice(["2020-05-01", "2020-05-02"], n)),
                      "value": np.round(rng.normal(size=n), 2), "tag": rng.choice(["x", "y", None], n)})
    kw = dict(entity_col="security_id", observed_col="period_end")
    ref = ad.pit_frame_snapshot(f, "2020-06-01", "n", **kw)[1]["sha256"]
    for seed in range(15):
        g = f.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        assert ad.pit_frame_snapshot(g, "2020-06-01", "n", **kw)[1]["sha256"] == ref
    h = f.copy()
    h.loc[7, "value"] += 1e-6                                              # a real, tiny change
    assert ad.pit_frame_snapshot(h, "2020-06-01", "n", **kw)[1]["sha256"] != ref
    h2 = f.copy()
    h2.loc[3, "tag"] = "zzz"
    assert ad.pit_frame_snapshot(h2, "2020-06-01", "n", **kw)[1]["sha256"] != ref
    h3 = f.iloc[:-1]
    assert ad.pit_frame_snapshot(h3, "2020-06-01", "n", **kw)[1]["sha256"] != ref                  # a dropped row
    dup = pd.concat([f, f.iloc[[0]]], ignore_index=True)
    assert ad.pit_frame_snapshot(dup, "2020-06-01", "n", **kw)[1]["sha256"] != ref                 # a duplicated row is a different dataset
    # rewrite the future: a row available after as_of changes nothing
    fut = pd.concat([f, f.iloc[[0]].assign(available_at=pd.Timestamp("2021-01-01"), value=99.0)], ignore_index=True)
    assert ad.pit_frame_snapshot(fut, "2020-06-01", "n", **kw)[1]["sha256"] == ref


def test_forecasts_from_panel_duplicate_dates_refused_cleanly_and_unique_still_works():
    idx = pd.bdate_range("2021-01-04", periods=30)
    panel = pd.DataFrame(np.random.default_rng(2).standard_normal((30, 3)), index=idx, columns=list("ABC"))
    dup = pd.concat([panel, panel.iloc[[-1]]])
    with pytest.raises(ad.AdapterError):
        ad.forecasts_from_panel(dup, idx[-1], 5, "m", SIM, assumptions=ASSUME)
    assert len(ad.forecasts_from_panel(panel, idx[-1], 5, "m", SIM, assumptions=ASSUME)) == 3
