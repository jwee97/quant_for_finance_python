"""Round-17 replacements (NEW file; older tests untouched). The allowlist grammar of src/utils/timeparse.py and the strict scalar-time gate refuse inputs that older tests fed to the library
('2030', '2030Q1', '2030/02/28', 'Feb 2030', '2030-1-1', slash and two-digit-year forms, zone-less clock times at the gated writes). Each wrapper runs the OLDER test body UNCHANGED under an
EXPLICIT policy: ``legacy_naive_clock`` (zone-less clock time = UTC, the documented ``naive_clock='utc'``) for the gated writes, and ``stated_text_order`` (the call itself states how the text is read, the
route ``format=`` / ``dayfirst=`` uses: the grammar leaves the text to pandas). Parametrised tests keep the same cases. The fixtures are test-only: no src code reads the legacy text route."""
from __future__ import annotations

import importlib
import inspect

import pytest

from src.utils import timeparse as tp
from tests.test_section5_round16_legacy_policy import legacy_naive_clock  # noqa: F401  (fixture)


@pytest.fixture
def stated_text_order():
    tok = tp._EXPLICIT_ORDER.set(True)
    try:
        yield
    finally:
        tp._EXPLICIT_ORDER.reset(tok)


def _wrap(module: str, name: str, fixtures: tuple[str, ...]):
    old = getattr(importlib.import_module(f"tests.{module}"), name)
    names = [n for n in inspect.signature(old).parameters]
    ns = {"old": old}
    exec(f"def t({', '.join([*fixtures, *names])}):\n    old({', '.join(names)})\n", ns)
    t = ns["t"]
    for m in getattr(old, "pytestmark", []):
        if m.name != "skip":
            t = pytest.MarkDecorator(m)(t)
    return t


GATED = ("legacy_naive_clock",)
TEXT = ("stated_text_order",)
CASES = [
    ("test_verify_section5_units", "test_conversion_matches_independent_reference_and_never_uses_future_rates", GATED),
    ("test_verify_section5_units", "test_stale_policy_edges", GATED),
    ("test_verify_section5_units", "test_rate_described_in_past_but_published_late_is_not_used_early", GATED),
    ("test_verify_section5_round6_rows", "test_valuation_with_a_stale_leg_is_flagged_and_a_missing_currency_refuses", GATED),
    ("test_verify_section5_round6_rows", "test_valuation_reconciles_and_matches_hand_arithmetic", GATED),
    ("test_verify_section5_round6_rows", "test_tz_aware_query_instants_are_converted_not_compared_naively", GATED),
    ("test_verify_section5_round6_rows", "test_the_latest_described_rate_wins_over_an_older_one_published_later", GATED),
    ("test_verify_section5_round6_rows", "test_stale_boundary_and_policies", GATED),
    ("test_verify_section5_round6_rows", "test_policy_is_mandatory_and_bad_rates_are_refused", GATED),
    ("test_verify_section5_round6_rows", "test_no_double_conversion_and_the_base_is_never_looked_up", GATED),
    ("test_verify_section5_round6_rows", "test_cross_rate_goes_through_the_base_and_round_trips", GATED),
    ("test_verify_section5_round6_rows", "test_a_rate_is_not_usable_before_it_is_public", GATED),
    ("test_verify_section5_round6_rows", "test_a_later_revision_is_used_only_from_its_own_availability_time", GATED),
    ("test_research_pipeline", "test_stage_order_and_parent_rules", GATED),
    ("test_research_pipeline", "test_lookahead_before_the_decision_is_flagged", GATED),
    ("test_research_pipeline", "test_orphans_are_flagged", GATED),
    ("test_time_parse_sweep_phase2", "test_revision_store_reads_a_naive_clock_time_as_utc_by_documented_convention", GATED),
    ("test_units_fx", "test_valuation_equals_the_sum_of_converted_parts_and_the_per_currency_route", GATED),
    ("test_units_fx", "test_the_portfolio_exposure_table_converts_each_instrument_once_in_the_base_currency", GATED),
    ("test_units_fx", "test_the_conversion_is_stamped_with_the_rate_s_observation_and_availability_times", GATED),
    ("test_units_fx", "test_the_book_bridges_to_the_existing_fx_table_and_the_ledger_converter", GATED),
    ("test_units_fx", "test_stale_policy_refuse_carry_forward_and_hard_limit", GATED),
    ("test_units_fx", "test_round_trip_a_to_b_to_a_is_the_identity_within_rounding", GATED),
    ("test_units_fx", "test_rewriting_future_rates_changes_nothing_that_was_converted_earlier", GATED),
    ("test_units_fx", "test_hand_computed_conversions_and_triangulation", GATED),
    ("test_units_fx", "test_a_value_already_in_the_target_currency_is_not_converted_twice", GATED),
    ("test_units_fx", "test_a_short_position_and_a_negative_cash_balance_net_in_the_base_currency", GATED),
    ("test_units_fx", "test_a_missing_currency_is_an_error_and_never_assumed_to_be_the_base", GATED),
    ("test_units_fx", "test_a_conversion_never_uses_a_rate_published_after_the_instant", GATED),
    ("test_verify_section5_round8_time", "test_forms_that_state_a_year_are_read_as_pandas_reads_them", TEXT),
    ("test_verify_section5_round9_time", "test_digit_only_rule_edges", TEXT),
    ("test_section5_round7_fixes", "test_every_valid_text_reads_exactly_as_pandas_reads_it", TEXT),
    ("test_section5_round9_fixes", "test_valid_dates_are_still_read_like_pandas", TEXT),
    ("test_section5_round8_fixes", "test_a_year_and_compact_dates_are_still_read", TEXT),
    ("test_verify_section5_round5_actions_text", "test_every_ordinary_time_representation_is_still_accepted", TEXT),
    ("test_verify_section5_round10_time", "test_market_store_end_bare_date_spellings_agree", TEXT),
    ("test_section5_round8_fixes", "test_slash_dates_are_not_intervals", TEXT),
]
for _m, _n, _f in CASES:
    globals()[f"test_legacy17_{_m}__{_n}"] = _wrap(_m, _n, _f)


# ------------------------------------------------------------------------------------------------------------------------------ premise changes that cannot run unchanged (the body also asserts the refusal)
import pandas as pd  # noqa: E402

from src.research import pipeline as pl  # noqa: E402
from src.research import units as un  # noqa: E402
from src.research.universe_pit import PitUniverse, UniverseHistoryError  # noqa: E402


def test_a_two_digit_year_numeric_date_is_refused_and_an_explicit_format_reads_it():
    for text in ("1/2/30", "13/2/30", "2/28/30", "15.05.14"):
        with pytest.raises(ValueError):
            tp.parse_time(text)
    assert tp.as_timestamp("13/2/30", format="%d/%m/%y") == pd.Timestamp("2030-02-13")
    assert tp.as_timestamp("2/28/30", format="%m/%d/%y") == pd.Timestamp("2030-02-28")


def test_the_zone_less_clock_form_of_the_old_accepted_forms_test_is_refused_without_the_explicit_policy():
    text = "2030-02-28 16:00"
    with pytest.raises(UniverseHistoryError):
        PitUniverse("u").record("A", "add", text)
    with pytest.raises(ValueError):
        un.FxRateBook("USD").add("EUR", text, 1.1)
    with pytest.raises(ValueError):
        pl.PipelineRun("r", text)


def test_the_zone_less_clock_form_is_read_as_utc_only_under_the_explicit_policy(legacy_naive_clock):
    text = "2030-02-28 16:00"
    PitUniverse("u").record("A", "add", text)
    un.FxRateBook("USD").add("EUR", text, 1.1)
    assert pl.PipelineRun("r", text).decision_time == pd.Timestamp(text)


def test_year_only_year_quarter_slash_iso_and_month_year_texts_are_refused_and_an_explicit_format_reads_them():
    for text in ("2030", "2030Q1", "2030/02/28", "Feb 2030", "2030-1-1", "Sept 2030"):
        with pytest.raises(ValueError):
            tp.parse_time(text)
    assert tp.as_timestamp("2030/02/28", format="%Y/%m/%d") == pd.Timestamp("2030-02-28")
    assert tp.as_timestamp("Feb 2030", format="%b %Y") == pd.Timestamp("2030-02-01")
    assert tp.as_timestamp("2030-1-1", format="%Y-%m-%d") == pd.Timestamp("2030-01-01")


# ------------------------------------------------------------------------------------------------------------------------------ the vector strict gate
import numpy as np  # noqa: E402


@pytest.mark.parametrize("bad", [["2030-01-02", "2030-01-03 10:30"], pd.Series(["2030-01-02T10:30:00", "2030-01-03"]), pd.DatetimeIndex(["2030-01-02 10:30", "2030-01-03"]),
                                 np.array(["2030-01-02T10:30", "2030-01-03T00:00"], dtype="datetime64[m]"), ["20300102103000"], ["2030-01-02", "10 Mar 2020 10pm"]])
def test_the_vector_gate_refuses_a_zone_less_clock_in_any_element(bad):
    with pytest.raises(ValueError):
        tp.refuse_naive_clock_times(bad, "available_at", ValueError)


@pytest.mark.parametrize("good", [["2030-01-02", "2030-01-03"], ["2030-01-02T10:30:00Z", "2030-01-03 10:30+01:00"], pd.DatetimeIndex(["2030-01-02", "2030-01-03"]),
                                  pd.date_range("2030-01-02 10:30", periods=2, tz="UTC"), pd.Series(["2030-01-02", None]), None])
def test_the_vector_gate_accepts_dates_explicit_zones_and_missing(good):
    assert tp.refuse_naive_clock_times(good, "available_at", ValueError) is good


def test_fx_set_series_applies_the_vector_gate_unless_the_legacy_policy_is_passed():
    from src.ml.alloc_fx import FxError, FxTable
    idx = pd.date_range("2030-01-02", periods=3)
    avail = pd.Series(pd.DatetimeIndex(["2030-01-02 10:30", "2030-01-03 10:30", "2030-01-04 10:30"]), index=idx)
    rates = pd.Series([1.1, 1.1, 1.1], index=idx)
    with pytest.raises(FxError):
        FxTable("USD").set_series("EUR", rates, available_at=avail)
    FxTable("USD").set_series("EUR", rates, available_at=avail, naive_clock="utc")
