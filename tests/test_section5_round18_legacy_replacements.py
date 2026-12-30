"""Round-18 replacements (NEW file; older tests untouched). Round 18 extends the strict clock-time gate to READS (``as_of`` / ``all_revisions`` / ``revisions``), to ``align_asof`` (availability column and
decision times) and to the vector and route stamps of the contracts API. Each wrapper runs the OLDER test body UNCHANGED under an EXPLICIT policy: ``legacy_naive_clock`` + ``align_asof(naive_clock='utc')``
for the library, and ``utc_route_text`` (a zone-less clock string in a request body is sent with an explicit ``Z``: the statement a client must make now) for the routes. Fixtures are test-only.
Also: the weekday of a dated text must agree with its date; 18 Oct 2031 is a Saturday, so the round-17 pin text 'Sunday 18 OCTOBER 2031 ...' (a contradictory weekday, now refused) is replaced by the Saturday form."""
from __future__ import annotations

import importlib
import inspect
import re

import pandas as pd
import pytest

from src.research import datalayer as dl
from src.webapp import datacontracts_api as dca
from src.webapp import datalayer_api as dla
from tests.test_section5_round16_legacy_policy import legacy_naive_clock  # noqa: F401  (fixture)
from tests.test_ml_prospective_commitments import reg  # noqa: F401  (fixture used by a wrapped test)

_CLOCK = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?$")


def _zone(v):
    if isinstance(v, str) and _CLOCK.match(v):
        return v + "Z"
    if isinstance(v, list):
        return [_zone(x) for x in v]
    if isinstance(v, dict):
        return {k: _zone(x) for k, x in v.items()}
    return v


@pytest.fixture
def legacy_align(legacy_naive_clock, monkeypatch):  # noqa: F811
    f = dl.align_asof                                                    # the explicit legacy policy as the function's own default, so every importer sees it
    monkeypatch.setattr(f, "__defaults__", tuple("utc" if d == "refuse" else d for d in f.__defaults__))


@pytest.fixture
def utc_route_text(monkeypatch):
    # the route functions are exposed as attributes of the test modules' ``A``: patch where they are resolved
    from src.webapp import api as _api  # noqa: F401
    import tests.test_datacontracts_api as tdc
    import tests.test_datalayer_api as tdl
    import tests.test_verify_section5_round2_api as tr2
    for holder, names in ((tdc.A, ("fx", "integrity")), (tdl.A, ("align",)), (tr2.DL, ("align",))):
        for n in names:
            o = getattr(holder, n)
            monkeypatch.setattr(holder, n, lambda body, __o=o: __o(_zone(body)))


@pytest.fixture
def legacy_fit_order(monkeypatch):
    """The explicit legacy policy ``check_fit_order=False``: the older bodies commit a model whose creation time precedes its fit cutoff; round 18 calls that a replay."""
    from src.ml import prospective as pr
    orig = pr.classify
    monkeypatch.setattr(pr, "classify", lambda *a, **k: orig(*a, **{"check_fit_order": False, **k}))


@pytest.fixture
def legacy_pit(monkeypatch):
    """The explicit legacy policy ``naive_clock='utc'`` on the DuckDB point-in-time store read."""
    from src.fundamentals import pitstore
    orig = pitstore.PitStore.as_of
    monkeypatch.setattr(pitstore.PitStore, "as_of", lambda self, *a, **k: orig(self, *a, **{"naive_clock": "utc", **k}))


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


CASES = [
    ("test_datalayer", "test_nothing_known_before_first_release", ("legacy_align",)),
    ("test_datalayer", "test_align_asof_uses_availability_not_calendar_day", ("legacy_align",)),
    ("test_datalayer_api", "test_align_and_quality", ("utc_route_text",)),
    ("test_datacontracts_api", "test_fx_route_values_reconciles_and_flags_stale", ("utc_route_text",)),
    ("test_datacontracts_api", "test_fx_route_refuses_future_rates_stale_under_refuse_and_unknown_currencies", ("utc_route_text",)),
    ("test_dataplatform_revisions", "test_invalid_input_is_refused_and_nothing_is_written", ("legacy_naive_clock",)),
    ("test_ml_prospective_commitments", "test_a_commitment_with_every_cutoff_in_order_is_prospective", ("legacy_fit_order",)),
    ("test_section5_round12_fixes", "test_the_differential_battery_matches_the_tree_before_the_round", ("legacy_naive_clock", "legacy_fit_order")),
    ("test_section5_round2_fixes", "test_property_pipeline_never_laxer_than_the_ledger_for_any_declared_label_start", ("legacy_naive_clock", "legacy_fit_order")),
    ("test_verify_section5_round2_contracts", "test_pipeline_accepts_exactly_what_the_ledger_classifies_prospective_property", ("legacy_naive_clock", "legacy_fit_order")),
    ("test_verify_section5_round3_time", "test_pipeline_and_ledger_classify_give_identical_verdicts_on_random_decisions_and_record_times", ("legacy_naive_clock", "legacy_fit_order")),
    ("test_verify_section5_round3_time", "test_pipeline_and_ledger_agree_at_the_boundary_for_every_weekday_and_time_of_day", ("legacy_naive_clock", "legacy_fit_order")),
    ("test_verify_section5_round3_time", "test_through_a_real_registry_commit_the_class_matches_the_pipeline_verdict", ("legacy_naive_clock", "legacy_fit_order")),
    ("test_research_integrity", "test_joining_markets_on_the_calendar_date_is_caught_and_availability_alignment_passes", ("legacy_align",)),
    ("test_research_integrity", "test_an_older_value_than_necessary_is_also_a_defect", ("legacy_align",)),
    ("test_verify_section5_integrity", "test_alignment_dst_shift_close_time_assumed_fixed_is_caught", ("legacy_align",)),
    ("test_verify_section5_integrity", "test_alignment_publication_one_second_after_decision_is_caught_and_equal_is_clean", ("legacy_align",)),
    ("test_verify_section5_integrity", "test_alignment_holiday_carry_forward_is_clean_but_zero_fill_is_caught", ("legacy_align",)),
    ("test_verify_section5_datalayer_pipeline", "test_align_asof_matches_brute_force_and_max_age", ("legacy_align",)),
    ("test_verify_section5_round6_rows", "test_align_asof_uses_only_what_was_public_and_ages_out", ("legacy_align",)),
    ("test_verify_section5_round7_time", "test_pit_store_as_of_does_not_depend_on_the_duckdb_session_zone", ("legacy_pit",)),
    ("test_verify_section5_round6_time", "test_pit_store_real_duckdb_naive_queries_are_correct_whatever_the_session_zone", ("legacy_pit",)),
    ("test_datacontracts_api", "test_integrity_route_catches_planted_defects_and_passes_clean_ones", ("utc_route_text",)),
]
for _m, _n, _f in CASES:
    globals()[f"test_legacy18_{_m}__{_n}"] = _wrap(_m, _n, _f)


@pytest.mark.parametrize("text", ["OCTOBER 12, 2023 10:30+01:00", "28th oct 2017 10:30+01:00", "Saturday 18 OCTOBER 2031 10:30+01:00"])
def test_every_parse_entry_point_reads_the_same_text_as_the_same_instant_with_a_consistent_weekday(text):
    from tests.test_verify_phase2_section5r17_pins import ENTRY

    def utc(v):
        v = pd.Timestamp(v)
        return v.tz_convert("UTC").tz_localize(None) if v.tzinfo is not None else v
    got = {k: utc(f(text)) for k, f in ENTRY.items()}
    assert len(set(got.values())) == 1, got


def test_the_contradictory_weekday_form_of_the_retired_pin_text_is_refused_everywhere():
    from tests.test_verify_phase2_section5r17_pins import ENTRY
    for k, f in ENTRY.items():
        with pytest.raises(ValueError):
            f("Sunday 18 OCTOBER 2031 10:30+01:00")


def test_legacy18_garbage_fuzz_the_align_route_stays_inside_the_400_contract(legacy_naive_clock, utc_route_text):  # noqa: F811
    """The older body (tests/test_verify_section5_round2_api.py) run unchanged on the align route; the good body's zone-less clock strings carry an explicit Z (the statement the route now requires)."""
    import tests.test_verify_section5_round2_api as tr2
    tr2.test_garbage_fuzz_every_route_stays_inside_the_400_contract(tr2.DL, "align")


def test_pit_store_duckdb_answer_does_not_depend_on_the_process_time_zone_with_explicit_zones(tmp_path):
    """Replacement for the round-10 subprocess test (a subprocess cannot take a fixture): the same four queries, each clock time written with an explicit zone."""
    import os
    import subprocess
    import sys
    import textwrap
    from pathlib import Path
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    from tests.test_verify_section5_round6_time import _pit_dir
    root = Path(__file__).resolve().parents[1]
    d = _pit_dir(tmp_path)
    code = textwrap.dedent(f"""
        import warnings; warnings.simplefilter('ignore')
        from src.fundamentals.pitstore import PitStore
        import pandas as pd
        st = PitStore({str(d)!r})
        print([len(st.as_of('2030-02-15T06:00:00Z')), st.as_of('2030-02-15T13:00:00Z')['value'].tolist(), st.as_of(pd.Timestamp('2030-02-15 06:00', tz='Asia/Tokyo'))['value'].tolist(), st.as_of('2030-06-02')['value'].tolist()])
    """)
    outs = {}
    for tz in ("UTC", "Asia/Tokyo", "America/New_York"):
        env = {**os.environ, "TZ": tz, "PYTHONPATH": str(root), "OMP_NUM_THREADS": "1"}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(root), timeout=120)
        assert r.returncode == 0, r.stderr[-400:]
        outs[tz] = r.stdout.strip().splitlines()[-1]
    assert len(set(outs.values())) == 1, outs


def test_a_prospective_run_with_observed_stages_recorded_when_observed_keeps_the_lag_semantics():
    """Replacement for the round-15 prospective test: the observed stages (data, features, market_state) are dated the day BEFORE the decision and recorded at or after that instant (a record cannot precede the
    instant it observes); the decision-side stages and the outcome rules are those of the older test."""
    import pandas as pd
    from src.research import pipeline as pl

    def run(recorded, decision="2020-06-01", realised_days=10):
        r = pl.PipelineRun("r", decision, "prospective")
        prev = None
        for st in pl.STAGES:
            post = st not in pl.PRE_DECISION
            asof = pd.Timestamp(decision) + pd.Timedelta(days=realised_days) if post else (pd.Timestamp(decision) - pd.Timedelta(days=1) if st in pl.OBSERVED_STAGES else pd.Timestamp(decision))
            rec = (asof if post else recorded) if recorded is not None else None
            r.add(st, f"{st}-1", asof, () if prev is None else (prev,), content={"s": st}, recorded_at=rec)
            prev = f"{st}-1"
        return r
    assert not run("2020-06-01T10:00:00Z").problems()
    assert not run("2020-06-01T23:59:00Z").problems()
    assert any("business day" in p for p in run("2020-06-02T00:00:00Z").problems())
    assert any("no recorded_at" in p for p in run(None).problems())


@pytest.mark.parametrize("fn", ["as_timestamp", "as_datetime", "parse_time", "time_index", "time_list"])
def test_a_month_precision_numpy_date_is_refused_by_every_entry_point_where_it_was_read_as_the_first_of_the_month(fn):
    """Replacement for the np.datetime64('2020-01') cases of the older pandas-equivalence tests: month, year and week units state a period, not an instant, so every entry point refuses them identically."""
    import numpy as np
    from src.utils import timeparse as tp
    v = np.datetime64("2020-01")
    arg = [v] if fn in ("time_index", "time_list") else v
    with pytest.raises(ValueError):
        getattr(tp, fn)(arg)
