"""Regression and boundary tests for the fixes after the independent Section 5 verification (store revisions, decision-time membership, level keys, cutoff semantics, provenance, units, pipeline lag, ordering)."""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest

from src.research import adapters as ad
from src.research import contracts as C
from src.research import pipeline as pl
from src.research import units as un
from src.research.datalayer import BitemporalStore
from src.research.universe_pit import PitUniverse
from src.universelab import membership as mb
from src.webapp.api import ApiError
from src.webapp.datacontracts_api import DataContractsApi, build_contract

SIM = C.Provenance(source="simulated")


def test_store_all_revisions_keeps_superseded_rows_and_as_of_is_unchanged():
    s = BitemporalStore()
    s.append("s", "X", "2020-01-01", "2020-01-01", 1.0)
    s.append("s", "X", "2020-01-01", "2021-01-01", 0.0)
    rev = s.all_revisions("s", None, "2022-01-01")
    assert rev["value"].tolist() == [1.0, 0.0] and rev["revision"].tolist() == [0, 1]
    assert s.all_revisions("s", None, "2020-06-01")["value"].tolist() == [1.0]
    assert s.as_of("s", None, "2022-01-01")["value"].tolist() == [0.0]                     # existing readers still see only the latest revision


def test_decision_mode_three_revisions_and_final_reading():
    u = PitUniverse("u")
    u.record("X", "add", "2020-01-01")
    u.record("X", "remove", "2020-01-01", "2021-01-01")
    u.record("X", "add", "2020-01-01", "2022-01-01")                                       # corrected back
    d = pd.DatetimeIndex(["2020-06-01", "2021-06-01", "2022-06-01"])
    assert u.eligible(d, ["X"], as_known="decision")[0]["X"].tolist() == [True, False, True]
    assert u.eligible(d, ["X"], as_known="final")[0]["X"].tolist() == [True, True, True]
    assert u.eligible(d, ["X"], known_at="2021-06-01", as_known="final")[0]["X"].tolist() == [False, False, False]
    assert u.history("X").shape[0] == 1                                                    # history() still shows the final view


def test_run_study_passes_the_reading_and_a_valid_time_table_refuses_it():
    import inspect

    from src.ml.realism import Listing, Membership
    from src.universelab import study

    assert {"known_at", "as_known"} <= set(inspect.signature(study.run_study).parameters)
    u = PitUniverse("u")
    u.record("X", "add", "2020-01-01")
    u.record("X", "remove", "2020-01-01", "2021-01-01")
    u.declare_coverage("2019-01-01", "complete")
    el, info = mb.eligibility(pd.DatetimeIndex(["2020-06-01"]), ["X"], u, as_known="decision")
    assert bool(el.iat[0, 0]) is True and info["as_known"] == "decision"
    table = Membership([Listing("X", "X", pd.Timestamp("2019-01-01"), None, "active")], coverage="complete")
    with pytest.raises(mb.MembershipError):
        mb.eligibility(pd.DatetimeIndex(["2020-06-01"]), ["X"], table, as_known="decision")
    assert mb.eligibility(pd.DatetimeIndex(["2020-06-01"]), ["X"], table)[0].iat[0, 0]


@pytest.mark.parametrize("bad", ["0.95e0", "+0.95", " 0.95", "0,95", "inf", "nan", "", "0.95.1", "-0.9", "0x1"])
def test_level_keys_are_parsed_strictly(bad):
    rec = {"as_of": "2030-03-01", "horizon_days": 1, "volatility": 0.01, "model_version": "r", "provenance": {"source": "simulated"}, "var": {bad: 0.02}}
    with pytest.raises(ApiError):
        build_contract("RiskForecast", rec)


def test_level_keys_duplicates_and_good_keys():
    base = {"as_of": "2030-03-01", "horizon_days": 1, "volatility": 0.01, "model_version": "r", "provenance": {"source": "simulated"}, "assumptions": ["normal innovations"]}
    with pytest.raises(ApiError):
        build_contract("RiskForecast", {**base, "var": {"0.95": 0.02, "0.950": 0.03}})
    with pytest.raises(ApiError):
        build_contract("RiskForecast", {**base, "var": [0.02]})
    with pytest.raises(ApiError):                                              # ES below VaR is still refused by the contract
        build_contract("RiskForecast", {**base, "var": {"0.99": 0.05}, "es": {"0.99": 0.04}})
    o = build_contract("RiskForecast", {**base, "var": {"0.95": 0.02, "0.99": 0.03}, "es": {"0.95": 0.03}})
    assert o.var == {0.95: 0.02, 0.99: 0.03}
    out = DataContractsApi().validate({"contract": "RiskForecast", "record": {**base, "var": {"0.95": 0.02}}})
    assert out["record"]["var"] == {"0.95": 0.02} and out["assumptions_stated"] is True


@pytest.mark.parametrize("kw", [{"asset": 5}, {"asset": ["A"]}, {"asset": ""}, {"model_version": 7}, {"model_version": None}])
def test_identifiers_must_be_strings_in_the_library(kw):
    base = dict(asset="A", as_of="2030-03-01", horizon_days=5, value=0.01, unit="simple_return", model_version="m", provenance=SIM, uncertainty_sd=0.02)
    base.update(kw)
    with pytest.raises(C.ContractError):
        C.AlphaForecast(**base)


def _alpha(as_of):
    return C.AlphaForecast(asset="A", as_of=as_of, horizon_days=1, value=0.0, unit="simple_return", model_version="v1", provenance=SIM, uncertainty_status="not_estimated", assumptions=("test fixture",))


def test_cutoff_date_only_covers_the_whole_day_and_a_timed_cutoff_is_an_instant():
    day = C.ModelArtifact("m", "k", "v1", "2030-02-28", "c")
    for bad in ("2030-02-28", "2030-02-28 09:00", "2030-02-28 23:59:59"):
        with pytest.raises(C.ContractError):
            day.check_can_forecast(_alpha(bad))
    day.check_can_forecast(_alpha("2030-03-01"))                                            # start of the next day: allowed
    timed = C.ModelArtifact("m", "k", "v1", "2030-02-28 16:00", "c")
    with pytest.raises(C.ContractError):
        timed.check_can_forecast(_alpha("2030-02-28 16:00"))
    timed.check_can_forecast(_alpha("2030-02-28 16:00:01"))


@pytest.mark.parametrize("src", ["platform", "user_file", "downloaded", "mixed"])
def test_real_data_forecast_must_identify_its_data(src):
    kw = dict(asset="A", as_of="2030-03-01", horizon_days=1, value=0.0, unit="simple_return", model_version="v", uncertainty_status="not_estimated", assumptions=("test fixture",))
    with pytest.raises(C.ContractError):
        C.AlphaForecast(provenance=C.Provenance(source=src), **kw)
    for ok in (dict(content_hash="h"), dict(dataset_key="k"), dict(lineage=("a",)), dict(available_through="2030-02-28")):
        C.AlphaForecast(provenance=C.Provenance(source=src, **ok), **kw)
    for cls_kw in (dict(levels=(0.1, 0.9), values=(-1.0, 1.0)),):
        with pytest.raises(C.ContractError):
            C.DistributionForecast(asset="A", as_of="2030-03-01", horizon_days=1, model_version="v", provenance=C.Provenance(source=src), assumptions=("test fixture",), **cls_kw)
    with pytest.raises(C.ContractError):
        C.RiskForecast(as_of="2030-03-01", horizon_days=1, volatility=0.1, model_version="v", provenance=C.Provenance(source=src), assumptions=("test fixture",))
    C.AlphaForecast(provenance=SIM, **kw)                                                  # simulated needs none


def test_negative_price_needs_the_declaration_and_notional_overflow_refuses():
    with pytest.raises(un.UnitError):
        un.Position("CLK0", 1, -37.63, "USD", 1000)
    assert un.Position("CLK0", 1, -37.63, "USD", 1000, allow_negative_price=True).notional().amount == pytest.approx(-37630.0)
    with pytest.raises(un.UnitError):
        un.Position("X", 1, 1.0, "USD", allow_negative_price="yes")
    with pytest.raises(un.UnitError):
        un.Position("X", 1e200, 1e200, "USD").notional()
    for f in (lambda: un.to_decimal(10 ** 400, "bps"), lambda: un.from_decimal(10 ** 400, "bps"), lambda: un.Position("X", 10 ** 400, 1, "USD"), lambda: un.Money(1.0, "USD").scaled(10 ** 400)):
        with pytest.raises(un.UnitError):
            f()
    b = un.FxRateBook("USD")
    with pytest.raises(un.UnitError):
        b.quote_pair("USD", "EUR", "2024-01-01", 10 ** 400)
    b.add("EUR", "2024-03-01", 1e-300)
    b.add("JPY", "2024-03-01", 1e300)
    with pytest.raises(un.UnitError):
        b.convert(un.Money(1e10, "JPY"), "EUR", "2024-03-01", un.StalePolicy("refuse"))


# RETIRED in round 15: the premise changed (a zone-less clock-time known time is refused by default; a prospective run no longer records outcome stages ahead of their as-of; a child of a stamped version needs its own known_at). Replacement in tests/test_section5_round15_replacements.py.
@pytest.mark.skip(reason="RETIRED round 15: premise changed, see tests/test_section5_round15_replacements.py")
def test_prospective_run_lag_boundary_is_one_business_day():
    def run(recorded, decision="2020-06-01"):                                               # Monday
        r = pl.PipelineRun("r", decision, "prospective")
        prev = None
        for st in pl.STAGES:
            asof = decision if st in pl.PRE_DECISION else pd.Timestamp(decision) + pd.Timedelta(days=10)
            r.add(st, f"{st}-1", asof, () if prev is None else (prev,), content={"s": st}, recorded_at=recorded)
            prev = f"{st}-1"
        return r
    assert not run("2020-06-01 10:00").problems()
    assert not run("2020-06-01 23:59").problems()                                          # before decision + 1 business day (the ledger's cap, same function)
    assert any("business day" in p for p in run("2020-06-02 00:00").problems())            # at the cap: the ledger calls it a replay, so does the pipeline (round 2: was one day looser)
    assert not run("2020-06-06 12:00", decision="2020-06-05").problems()                    # Friday decision, Saturday record: before Monday 00:00
    assert any("business day" in p for p in run("2020-06-08", decision="2020-06-05").problems())


def test_pit_snapshot_hash_independent_of_tied_row_order_with_nans():
    f = pd.DataFrame({"security_id": ["A", "A", "A"], "period_end": pd.to_datetime(["2020-03-31"] * 3), "available_at": pd.to_datetime(["2020-05-01"] * 3), "value": [1.0, np.nan, 2.0]})
    kw = dict(entity_col="security_id", observed_col="period_end", value_cols=("value",))
    ref = ad.pit_frame_snapshot(f, "2020-06-01", "n", **kw)[1]["sha256"]
    for perm in ([2, 1, 0], [1, 0, 2], [1, 2, 0]):
        assert ad.pit_frame_snapshot(f.iloc[perm].reset_index(drop=True), "2020-06-01", "n", **kw)[1]["sha256"] == ref


def test_huge_ints_refused_by_the_api_scan():
    body = {"contract": "AlphaForecast", "record": {"asset": "A", "as_of": "2030-03-01", "horizon_days": 5, "value": 10 ** 400, "unit": "simple_return", "model_version": "m", "provenance": {"source": "simulated"}, "uncertainty_sd": 0.1}}
    with pytest.raises(ApiError):
        DataContractsApi().validate(copy.deepcopy(body))
    assert math.isfinite(1.0)
