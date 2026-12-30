"""Round-19 replacements (NEW file; older tests untouched). Round 19 extends the strict clock-time gate to the FX rate book reads (``at``), the contracts' ``as_of``, ``PointInTimeStore.latest/history`` (``ts``) and the
intraday bounds of ``MarketStore.read_bars``. Each wrapper runs the OLDER test body UNCHANGED under an EXPLICIT policy: ``legacy_fx_at`` (a zone-less ``at`` = UTC, ``naive_clock='utc'``), ``legacy_contract_as_of``
(the contract ``as_of`` gate off), ``legacy_pit_ts`` and ``legacy_read_bars`` (``naive_clock='utc'`` passed to every call). The fixtures are test-only: no src code reads the legacy route unless its caller states the policy."""
from __future__ import annotations

import importlib
import inspect
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.test_section5_round16_legacy_policy import legacy_naive_clock  # noqa: F401  (fixture)
from tests.test_section5_round18_legacy_replacements import legacy_align  # noqa: F401  (fixture)
from tests.test_verify_section5_adapters import dataset  # noqa: F401  (fixture used by a wrapped test)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def legacy_fx_at(monkeypatch):
    from src.research import units as un
    orig = un.FxRateBook._gate_at
    monkeypatch.setattr(un.FxRateBook, "_gate_at", staticmethod(lambda at, naive_clock="refuse", __o=orig: __o(at, "utc")))


@pytest.fixture
def legacy_contract_as_of(monkeypatch):
    from src.research import contracts as C
    monkeypatch.setattr(C, "_gate_as_of", lambda v, label: None)


@pytest.fixture
def legacy_pit_ts(monkeypatch):
    from src.marketdata import store
    for meth in ("latest", "history"):
        orig = getattr(store.PointInTimeStore, meth)
        monkeypatch.setattr(store.PointInTimeStore, meth, lambda self, *a, __o=orig, **k: __o(self, *a, **{"naive_clock": "utc", **k}))


@pytest.fixture
def legacy_read_bars(monkeypatch):
    from src.marketdata import storage
    orig = storage.MarketStore.read_bars
    monkeypatch.setattr(storage.MarketStore, "read_bars", lambda self, *a, __o=orig, **k: __o(self, *a, **{"naive_clock": "utc", **k}))


def _wrap(module: str, name: str, fixtures: tuple[str, ...]):
    old = getattr(importlib.import_module(f"tests.{module}"), name)
    names = list(inspect.signature(old).parameters)
    ns = {"old": old}
    exec(f"def t({', '.join([*fixtures, *names])}):\n    old({', '.join(names)})\n", ns)
    t = ns["t"]
    for m in getattr(old, "pytestmark", []):
        if m.name != "skip":
            t = pytest.MarkDecorator(m)(t)
    return t


GATED_FX = ("legacy_naive_clock", "legacy_fx_at")
CASES = [
    ("test_units_fx", "test_the_fx_return_of_a_multi_currency_holding_follows_the_documented_identity", ("legacy_fx_at",)),
    ("test_section5_fixes", "test_cutoff_date_only_covers_the_whole_day_and_a_timed_cutoff_is_an_instant", ("legacy_contract_as_of",)),
    ("test_verify_section5_adapters", "test_as_of_at_a_non_trading_instant_uses_last_trading_day_and_pre_start_is_refused", ("legacy_contract_as_of",)),
    ("test_verify_section5_round2_contracts", "test_cutoff_boundaries_date_only_is_a_whole_day_timestamp_is_an_instant", ("legacy_contract_as_of",)),
    ("test_verify_section5_round2_contracts", "test_cutoff_property_random_pairs_match_the_stated_rule", ("legacy_contract_as_of",)),
    ("test_marketdata", "test_history_excludes_unpublished_points", ("legacy_pit_ts",)),
    ("test_marketdata", "test_max_age_makes_stale_data_unavailable", ("legacy_pit_ts",)),
    ("test_section5_round6_fixes", "test_read_bars_intraday_bounds_use_the_stored_form", ("legacy_read_bars",)),
    ("test_verify_section5_round11_lookahead", "test_market_store_read_bars_before_the_cutoff_is_unchanged_when_later_bars_are_rewritten", ("legacy_read_bars",)),
    ("test_verify_section5_round7_time", "test_read_bars_intraday_bounds_match_brute_force_on_stored_rows", ("legacy_read_bars",)),
    # the round-17 wrappers of the FX tests (they ran under legacy_naive_clock only)
    ("test_verify_section5_units", "test_conversion_matches_independent_reference_and_never_uses_future_rates", GATED_FX),
    ("test_verify_section5_units", "test_stale_policy_edges", GATED_FX),
    ("test_verify_section5_units", "test_rate_described_in_past_but_published_late_is_not_used_early", GATED_FX),
    ("test_verify_section5_round6_rows", "test_valuation_with_a_stale_leg_is_flagged_and_a_missing_currency_refuses", GATED_FX),
    ("test_verify_section5_round6_rows", "test_valuation_reconciles_and_matches_hand_arithmetic", GATED_FX),
    ("test_verify_section5_round6_rows", "test_the_latest_described_rate_wins_over_an_older_one_published_later", GATED_FX),
    ("test_verify_section5_round6_rows", "test_stale_boundary_and_policies", GATED_FX),
    ("test_verify_section5_round6_rows", "test_no_double_conversion_and_the_base_is_never_looked_up", GATED_FX),
    ("test_verify_section5_round6_rows", "test_cross_rate_goes_through_the_base_and_round_trips", GATED_FX),
    ("test_verify_section5_round6_rows", "test_a_rate_is_not_usable_before_it_is_public", GATED_FX),
    ("test_verify_section5_round6_rows", "test_a_later_revision_is_used_only_from_its_own_availability_time", GATED_FX),
    ("test_units_fx", "test_valuation_equals_the_sum_of_converted_parts_and_the_per_currency_route", GATED_FX),
    ("test_units_fx", "test_the_portfolio_exposure_table_converts_each_instrument_once_in_the_base_currency", GATED_FX),
    ("test_units_fx", "test_the_conversion_is_stamped_with_the_rate_s_observation_and_availability_times", GATED_FX),
    ("test_units_fx", "test_the_book_bridges_to_the_existing_fx_table_and_the_ledger_converter", GATED_FX),
    ("test_units_fx", "test_stale_policy_refuse_carry_forward_and_hard_limit", GATED_FX),
    ("test_units_fx", "test_round_trip_a_to_b_to_a_is_the_identity_within_rounding", GATED_FX),
    ("test_units_fx", "test_rewriting_future_rates_changes_nothing_that_was_converted_earlier", GATED_FX),
    ("test_units_fx", "test_hand_computed_conversions_and_triangulation", GATED_FX),
    ("test_units_fx", "test_a_value_already_in_the_target_currency_is_not_converted_twice", GATED_FX),
    ("test_units_fx", "test_a_short_position_and_a_negative_cash_balance_net_in_the_base_currency", GATED_FX),
    ("test_units_fx", "test_a_conversion_never_uses_a_rate_published_after_the_instant", GATED_FX),
]
for _m, _n, _f in CASES:
    globals()[f"test_legacy19_{_m}__{_n}"] = _wrap(_m, _n, _f)


def test_market_store_read_bars_does_not_depend_on_the_process_time_zone_with_explicit_policy_or_zone(tmp_path):
    """Replacement for the round-10 subprocess test (a subprocess cannot take a fixture): the zone-less text bound states ``naive_clock='utc'``, the other two bounds carry their own zone."""
    code = textwrap.dedent(f"""
        import warnings; warnings.simplefilter('ignore')
        import numpy as np, pandas as pd
        from src.marketdata.storage import MarketStore
        st = MarketStore({str(tmp_path)!r})
        idx = pd.date_range('2030-01-01', periods=72, freq='h', tz='UTC')
        f = pd.DataFrame({{'open': 1.0, 'high': 1.0, 'low': 1.0, 'close': np.arange(72) * 1.0, 'volume': 1.0}}, index=idx)
        k = st.key('p', 'equity', 'X', 'hour', 1); st.upsert_bars(k, f)
        r = [len(st.read_bars(k, start=a, end=b, naive_clock='utc')) for a, b in (('2030-01-01T05:00', '2030-01-02'), (pd.Timestamp('2030-01-01 05:00', tz='Asia/Tokyo'), None), (None, pd.Timestamp('2030-01-01 19:00', tz='America/New_York')))]
        print(r)
    """)
    outs = {}
    for tz in ("UTC", "Asia/Tokyo", "America/New_York"):
        env = {**os.environ, "TZ": tz, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=120)
        assert r.returncode == 0, r.stderr[-400:]
        outs[tz] = r.stdout.strip().splitlines()[-1]
    assert len(set(outs.values())) == 1, outs
