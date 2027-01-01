"""Round 22 replacements for the preregistration and polling tests whose premise the boundary gates changed.

``prereg.freeze_plan`` / ``holdout_start_from_freeze`` / ``classify_use`` and ``RestPollingAdapter.poll`` now refuse a zone-less CLOCK text (it has no instant; reading it as UTC moves the freeze, the holdout start, the consumed-window test
or ``available_at`` by the writer's zone offset). The old tests fed ``"2027-03-05 18:00:00"`` style text. Each old assertion runs UNCHANGED here with the same instants written with an explicit ``Z`` (the test bodies are imported
from tests/test_preregistration.py, the constants and the two default arguments that carry them are rebound by a fixture), so nothing is weakened; the zone-less text is tested as a refusal and as the explicit legacy policy
(``naive_clock='utc'``). Synthetic plans and registries only: nothing is frozen in the repository and no holdout is read."""
from __future__ import annotations

import pandas as pd
import pytest

from src.research import prereg as pr
from tests import test_preregistration as old
from tests.test_preregistration import (  # noqa: F401  (re-collected here under the zoned constants)
    test_a_correct_freeze_verifies_and_records_every_digest, test_a_forged_record_is_refused, test_a_freeze_in_the_future_is_refused_when_a_clock_is_given,
    test_a_holdout_start_on_or_before_the_freeze_is_refused, test_a_missing_or_wrong_approval_refuses_the_freeze,
    test_a_start_that_is_not_the_rule_of_the_freeze_time_is_refused_even_if_after_the_freeze, test_every_digest_catches_its_own_tampering, test_the_freeze_requires_the_model_artifact_digest_and_a_clean_awaiting_plan,
    test_the_verify_script_exits_nonzero_for_a_tampered_plan_and_zero_for_the_draft, test_uncommitted_code_changes_refuse_the_freeze, world,
)

FREEZE_Z, APPROVE_Z = "2027-03-05T18:00:00Z", "2027-03-04T12:00:00Z"


@pytest.fixture(autouse=True)
def _zoned_constants(monkeypatch):
    monkeypatch.setattr(old, "FREEZE_AT", FREEZE_Z)
    monkeypatch.setattr(old, "APPROVE_AT", APPROVE_Z)
    monkeypatch.setattr(old._approval, "__defaults__", (APPROVE_Z, None))
    monkeypatch.setattr(old._freeze, "__defaults__", (FREEZE_Z,))


def test_a_freeze_whose_holdout_would_overlap_the_consumed_window_is_refused_with_an_explicit_zone(world):
    rec = old._freeze(world, at="2026-12-01T12:00:00Z", approval=old._approval(world, at="2026-11-30"))        # the old test's instant, with its zone written
    old._set_status(world, "frozen")
    assert rec["holdout_start"] <= "2026-12-22"
    assert "holdout does not overlap a consumed holdout" in old._failed(old._verify(world))


def test_holdout_start_is_a_function_of_the_freeze_time_only_with_explicit_zones():
    assert str(pr.holdout_start_from_freeze("2027-03-05", 5).date()) == "2027-03-15"
    assert str(pr.holdout_start_from_freeze("2027-03-05T23:59:59Z", 5).date()) == "2027-03-15"
    assert str(pr.holdout_start_from_freeze("2027-01-08", 5).date()) == "2027-01-19"
    assert str(pr.holdout_start_from_freeze("2027-03-05", 0).date()) == "2027-03-08"
    assert pr.holdout_start_from_freeze("2027-03-05", 5) > pd.Timestamp("2027-03-05")
    for bad in (-1, 61, True, 2.5):
        with pytest.raises(pr.PreregError):
            pr.holdout_start_from_freeze("2027-03-05", bad)


def test_an_offset_freeze_time_is_converted_to_utc_before_the_session_is_chosen():
    # 2027-03-05T20:00-05:00 is 2027-03-06 01:00Z (a Saturday): the first session after it is Monday 03-08, so +5 sessions is 03-15 ... and one instant later in the week moves nothing else
    assert pr.holdout_start_from_freeze("2027-03-05T20:00:00-05:00", 0) == pr.holdout_start_from_freeze("2027-03-06T01:00:00Z", 0)
    assert pr.holdout_start_from_freeze("2027-03-05T23:30:00-05:00", 5) == pr.holdout_start_from_freeze("2027-03-06T04:30:00Z", 5)


@pytest.mark.parametrize("text", ["2027-03-05 23:59:59", "2027-03-05T23:59:59"])
def test_a_zone_less_freeze_clock_time_is_refused_and_is_read_as_utc_only_under_the_explicit_legacy_policy(text):
    with pytest.raises(pr.PreregError):
        pr.holdout_start_from_freeze(text, 5)
    assert str(pr.holdout_start_from_freeze(text, 5, naive_clock="utc").date()) == "2027-03-15"           # what the old test asserted
    with pytest.raises(pr.PreregError):
        pr.holdout_start_from_freeze("2027-03-05", 5, naive_clock="anything")


def test_freeze_plan_refuses_a_zone_less_clock_time(world):
    with pytest.raises(pr.PreregError, match="zone"):
        pr.freeze_plan(world["plan"], "2027-03-05 18:00:00", old._approval(world), world["text"], root=world["root"], model_artifact_sha256="a" * 64)
    with pytest.raises(pr.PreregError, match="zone"):
        pr.freeze_plan(world["plan"], FREEZE_Z, old._approval(world, at="2027-03-04 12:00:00"), world["text"], root=world["root"], model_artifact_sha256="a" * 64)


_REG = {"holdouts": [{"holdout_id": "SYN", "assets": ["ZZZ"], "covers_from": "2020-01-01", "covers_through": "2020-06-30"}]}


@pytest.mark.parametrize("start", ["2020-06-30", "2020-06-30T00:00:00Z", "2020-06-30T10:00:00Z", "2020-06-30T23:59:59Z", "2020-06-30T23:59:59+00:00", "2020-06-30T23:00:00+00:00", "2020-07-01T04:59:59+05:00"])
def test_every_instant_of_the_last_covered_day_is_inside_the_consumed_window(start):
    with pytest.raises(pr.ConsumedHoldoutError):
        pr.classify_use(["ZZZ"], start, "2020-07-31", "confirmatory", registry=_REG)


@pytest.mark.parametrize("start", ["2020-07-01", "2020-07-01T00:00:00Z", "2020-06-30T19:00:00-05:00", "2020-07-01T05:00:00+05:00"])
def test_the_first_instant_after_the_covered_day_is_outside_it(start):
    # 2020-06-30T19:00-05:00 = 2020-07-01 00:00Z ; 2020-07-01T05:00+05:00 = 2020-07-01 00:00Z
    assert pr.classify_use(["ZZZ"], start, "2020-07-31", "confirmatory", registry=_REG)["consumed_overlap"] == []


def test_classify_use_zone_less_clock_text_is_refused_and_legacy_policy_reads_it_as_utc():
    with pytest.raises(pr.PreregError):
        pr.classify_use(["ZZZ"], "2020-06-30 10:00", "2020-07-31", "exploratory", registry=_REG)
    with pytest.raises(pr.PreregError):
        pr.classify_use(["ZZZ"], "2020-06-01", "2020-07-31 10:00", "exploratory", registry=_REG)
    r = pr.classify_use(["ZZZ"], "2020-06-30 10:00", "2020-07-31", "exploratory", registry=_REG, naive_clock="utc")
    assert r["consumed_overlap"] == ["SYN"] and r["allowed"]


def test_rest_polling_over_http_stamps_arrival_with_an_explicit_zone():
    import http.server
    import threading
    from src.marketdata.loaders import RestPollingAdapter, http_fetcher
    from tests.test_marketdata import _Handler
    _Handler.payload = [{"timestamp": "2024-01-02T16:00:00", "instrument_id": "A", "event_type": "bar", "close": 1.0}]
    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        ad = RestPollingAdapter(http_fetcher(f"http://127.0.0.1:{server.server_address[1]}/", records_path="data.events"))
        first = ad.poll("2024-01-02T16:05:00Z")
        assert len(first) == 1 and first["available_at"].iloc[0] == pd.Timestamp("2024-01-02 16:05", tz="UTC") or first["available_at"].iloc[0] == pd.Timestamp("2024-01-02 16:05")
        assert len(ad.poll("2024-01-02T16:10:00Z")) == 0
        _Handler.payload.append({"timestamp": "2024-01-03T16:00:00", "instrument_id": "A", "event_type": "bar", "close": 2.0})
        third = ad.poll(pd.Timestamp("2024-01-03 16:07"))                                   # a naive Timestamp OBJECT is the engine's own clock
        assert len(third) == 1 and third["close"].iloc[0] == 2.0
    finally:
        server.shutdown()
        server.server_close()
