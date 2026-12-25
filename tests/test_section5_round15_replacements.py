"""Round-15 replacements for older tests whose PREMISE the round-15 fixes legitimately changed (the old tests are marked skip with a RETIRED comment; their assertions are untouched).

Premise changes:
1. A zone-less clock-time STRING as a knowledge time is refused by default at the bitemporal/universe/dataset-version boundary (round-15 pin); the legacy reading (naive text = UTC) is an explicit,
   documented policy ``naive_clock='utc'``. The replacements run the SAME old test bodies unchanged under that explicit legacy policy, so every assertion they made still holds.
2. A prospective run may record ahead of its as-of only for the decision-side stages; an outcome/evaluation stage recorded before its realised time is flagged.
3. A child version of a stamped parent must carry its own known_at.
4. An ambiguous slash date ('01/02/2020') is refused by the strict parser; the explicit-format route reads it exactly as pandas does."""
from __future__ import annotations

import importlib

import pandas as pd
import pytest

from src.research import datalayer as dl
from src.research import pipeline as pl
from src.utils import timeparse as tp


@pytest.fixture
def legacy_naive_clock(monkeypatch):
    for cls in (dl.BitemporalStore, dl.DatasetVersions):
        orig = cls.__init__

        def init(self, *a, __o=orig, **k):
            k.setdefault("naive_clock", "utc")
            __o(self, *a, **k)
        monkeypatch.setattr(cls, "__init__", init)


OLD = [
    ("test_datalayer", "test_feature_store_reads_only_what_was_known", ()),
    ("test_section5_round6_fixes", "test_bitemporal_known_time_is_never_early_below_a_millisecond", ()),
    ("test_research_temporal_bridge", "test_contract_view_over_the_store_equals_store_as_of_at_every_grid_time", ()),
    ("test_research_temporal_bridge", "test_store_revision_is_visible_only_from_its_known_time", ()),
    ("test_research_temporal_bridge", "test_bridge_is_read_only_and_replay_of_store_rows_matches_batch_views", ()),
    ("test_verify_section5_datalayer_pipeline", "test_feature_store_never_returns_a_value_known_after_the_decision", ()),
    ("test_verify_section5_round2_universe", "test_all_revisions_respects_the_known_cap_to_the_second_and_is_read_only", ()),
    ("test_verify_section5_round6_rows", "test_bitemporal_as_of_boundaries_revisions_and_append_only", ()),
    ("test_verify_section5_round6_rows", "test_feature_store_never_leaks_a_late_value_or_a_recomputed_version", ()),
    ("test_verify_phase2_section5r14_criteria", "test_the_strict_research_boundary_refuses_a_tz_naive_and_a_dst_ambiguous_time_while_the_legacy_store_reads_naive_as_utc", ()),
]


@pytest.mark.parametrize("mod,name,_", OLD, ids=[o[1] for o in OLD])
def test_the_old_body_still_holds_under_the_explicit_legacy_naive_clock_policy(legacy_naive_clock, mod, name, _):
    getattr(importlib.import_module(f"tests.{mod}"), name).__wrapped__() if hasattr(getattr(importlib.import_module(f"tests.{mod}"), name), "__wrapped__") else getattr(importlib.import_module(f"tests.{mod}"), name)()


def test_the_default_store_refuses_a_zone_less_clock_time_and_the_utc_policy_is_explicit_and_validated():
    with pytest.raises(dl.DataLayerError):
        dl.BitemporalStore().append("x", "A", "2020-01-01", "2020-01-10 21:00", 1.0)
    s = dl.BitemporalStore(naive_clock="utc")
    s.append("x", "A", "2020-01-01", "2020-01-10 21:00", 1.0)
    assert len(s.as_of("x", "A", "2020-01-10T21:00:00Z")) == 1 and s.as_of("x", "A", "2020-01-10T20:59:59Z").empty
    with pytest.raises(dl.DataLayerError):
        dl.BitemporalStore(naive_clock="local")


def test_versions_a_child_of_a_stamped_parent_carries_its_own_known_at_replaces_the_old_unstamped_child(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.date_range("2020-01-01", periods=3))
    m1 = v.commit("px", df, known_at="2020-01-05")
    assert v.commit("px", df, known_at="2020-01-05")["version"] == m1["version"]
    with pytest.raises(dl.DataLayerError):
        v.commit("px", df.assign(a=[1.0, 2.0, 4.0]), parent=m1["version"])
    m2 = v.commit("px", df.assign(a=[1.0, 2.0, 4.0]), parent=m1["version"], known_at="2020-01-06")
    assert m2["version"] != m1["version"] and v.verify("px", m1["version"])["ok"]
    assert [x["version"] for x in v.lineage("px", m2["version"])] == [m2["version"], m1["version"]]
    pd.testing.assert_frame_equal(v.load("px", m1["version"]), df, check_freq=False)
    assert len(v.versions("px")) == 2


def _run(mode, recorded_pre, decision="2020-06-01", realised_days=5):
    r = pl.PipelineRun("r", decision, mode)
    prev = None
    for st in pl.STAGES:
        post = st not in pl.PRE_DECISION
        asof = pd.Timestamp(decision) + pd.Timedelta(days=realised_days) if post else decision
        rec = (asof if post else recorded_pre) if recorded_pre is not None else None
        r.add(st, f"{st}-1", asof, () if prev is None else (prev,), content={"s": st}, recorded_at=rec)
        prev = f"{st}-1"
    return r


def test_prospective_run_must_be_recorded_before_the_first_outcome_with_outcomes_recorded_when_realised():
    r = _run("prospective", "2020-05-31")
    assert r.complete and not r.problems()
    late = _run("prospective", "2020-06-07")
    assert any("historical, not prospective" in p for p in late.problems())
    assert any("no recorded_at" in p for p in _run("prospective", None).problems())


def test_prospective_lag_boundary_is_one_business_day_with_outcomes_recorded_when_realised():
    def run(recorded, decision="2020-06-01"):
        return _run("prospective", recorded, decision=decision, realised_days=10)
    assert not run("2020-06-01T10:00:00Z").problems()
    assert not run("2020-06-01T23:59:00Z").problems()
    assert any("business day" in p for p in run("2020-06-02T00:00:00Z").problems())
    assert not run("2020-06-06T12:00:00Z", decision="2020-06-05").problems()
    assert any("business day" in p for p in run("2020-06-08", decision="2020-06-05").problems())


def test_an_outcome_recorded_before_it_was_realised_is_flagged_even_in_a_prospective_run():
    r = pl.PipelineRun("r", "2020-06-01", "prospective")
    prev = None
    for st in pl.STAGES:
        asof = "2020-06-01" if st in pl.PRE_DECISION else "2020-06-11"
        r.add(st, f"{st}-1", asof, () if prev is None else (prev,), content={"s": st}, recorded_at="2020-06-01T10:00:00Z")
        prev = f"{st}-1"
    assert any("before the moment its data is as of" in p for p in r.problems())


@pytest.mark.parametrize("text", ["01/02/2020", "08/03/2142", "1/2/30"])
def test_an_ambiguous_slash_date_is_refused_and_the_explicit_format_route_reads_it_as_pandas_does(text):
    with pytest.raises(ValueError):
        tp.as_timestamp(text)
    fmt = "%m/%d/%y" if len(text.split("/")[-1]) == 2 else "%m/%d/%Y"
    assert tp.as_datetime(text, format=fmt) == pd.to_datetime(text, format=fmt)


def test_generated_valid_dates_read_as_pandas_reads_them_and_only_ambiguous_slash_forms_are_refused():
    import datetime as dt
    import random
    forms = ["%Y%m%d", "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%Y-%m-%d %H:%M:%S", "%d %b %Y", "%b %d, %Y", "%m/%d/%Y", "%d/%m/%Y", "%m/%d/%y", "%d/%m/%y", "%Y-%m-%dT%H:%M:%SZ", "%B %Y", "%Y-%m", "%Y"]
    rng = random.Random(15)
    n = refused = 0
    for i in range(600):
        d = dt.datetime(rng.randint(1990, 2060), rng.randint(1, 12), rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59))
        s = d.strftime(forms[i % len(forms)])
        ref = pd.Timestamp(s)
        ref = ref.tz_convert("UTC").tz_localize(None) if ref.tzinfo is not None else ref
        n += 1
        try:
            got = tp.parse_time(s)
        except ValueError as e:
            assert "ambiguous slash date" in str(e), (s, str(e))
            a, b = s.split(" ")[0].split("/")[:2]
            assert int(a) <= 12 and int(b) <= 12 and a != b, s
            refused += 1
            continue
        assert got == ref, s
    assert n == 600 and refused > 0


def test_an_unambiguous_slash_date_still_reads_as_pandas_reads_it():
    assert tp.parse_time("13/02/2020") == pd.Timestamp("2020-02-13") and tp.parse_time("02/28/2030") == pd.Timestamp("2030-02-28") and tp.parse_time("03/03/2020") == pd.Timestamp("2020-03-03")
