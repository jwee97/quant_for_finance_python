"""Section 5 round 18 (independent verifier): defects found in the round-17 fixes, each a STRICT xfail pin whose body asserts the correct behaviour and fails today for the stated reason under ``--runxfail``.
Positive controls (ordinary assertions) prove the legitimate inputs still work. When a defect is fixed its pin flips and strict xfail forces its removal.

Classes: INCOMPLETE-TIME-BYPASS = a precision-truncated instant that the text grammar refuses is accepted as a numpy scalar; READ-GAP = the decision / known-at argument of a point-in-time READ takes a zone-less
clock time that the writes refuse; SILENT-IGNORE = an idempotent write drops a conflicting argument without a word; PROSPECTIVE-FUTURE = a prospective classification believes data / a fit that cannot yet exist;
PROSPECTIVE-DATA-BEFORE-ASOF = a prospective run records observed data before the instant it describes; GRAMMAR = the allowlist time grammar accepts a form it should not (non-ASCII digit, contradictory weekday,
year 0); AUDIT-MISS = the count-guard audit counts a conditional or swallowed raise as a guard."""
from __future__ import annotations

import ast
import contextlib
import tempfile
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ml import prospective as pr
from src.ml import registry as rg
from src.research import datalayer as dl
from src.research import pipeline as pl
from src.research import universe_pit as up
from src.utils import timeparse as tp

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]


def _ds_commit(**kw):
    return dl.DatasetVersions(tempfile.mkdtemp()).commit("x", pd.DataFrame({"a": [1.0]}), **kw)


# ------------------------------------------------------------------------------------------------------------------------------ controls
def test_control_month_and_year_texts_are_refused_and_a_day_precision_numpy_date_is_read():
    for text in ("2020-03", "2030"):
        with pytest.raises(ValueError):
            tp.parse_time(text)
    assert tp.parse_time(np.datetime64("2020-03-10")) == pd.Timestamp("2020-03-10")
    dl.BitemporalStore().append("s", "e", "2020-01-01", np.datetime64("2020-03-10"), 1.0)


def test_control_a_zone_less_clock_is_refused_by_a_write_and_an_explicit_zone_query_works():
    with pytest.raises(ValueError):
        dl.BitemporalStore().append("s", "e", "2020-01-01", "2020-03-10 10:30", 1.0)
    s = dl.BitemporalStore()
    s.append("s", "e", "2020-01-01", "2020-03-10T10:30:00Z", 1.0)
    assert len(s.as_of("s", "e", "2020-03-10T10:30:00Z")) == 1 and len(s.as_of("s", "e", "2020-03-10T10:29:59Z")) == 0


def test_control_a_first_commit_and_a_distinct_content_commit_work_and_keep_their_stamps():
    dv = dl.DatasetVersions(tempfile.mkdtemp())
    a = dv.commit("x", pd.DataFrame({"a": [1.0]}), known_at="2020-01-01T00:00:00Z")
    b = dv.commit("x", pd.DataFrame({"a": [2.0]}), known_at="2020-02-01T00:00:00Z")
    assert a["known_at"].startswith("2020-01-01") and b["known_at"].startswith("2020-02-01") and a["version"] != b["version"]


def test_control_a_prospective_commit_with_past_cutoffs_is_prospective_and_a_future_model_is_a_replay():
    base = dict(strategy_version="s", decision_ts="2027-06-01T00:00:00Z", universe_version="u", horizon=1, forecasts={"A": 0.1}, label_start="2027-06-02T00:00:00Z", actor="x")
    ok = pr.commit(rg.Registry(tempfile.mkdtemp()), data_cutoff="2026-01-01T00:00:00Z", fit_cutoff="2026-01-01T00:00:00Z", model_created="2026-01-02T00:00:00Z", **base)
    assert ok["classification"] == "prospective"
    late = pr.commit(rg.Registry(tempfile.mkdtemp()), data_cutoff="2026-01-01T00:00:00Z", fit_cutoff="2026-01-01T00:00:00Z", model_created="2027-05-29T00:00:00Z", **base)
    assert late["classification"] == "replay"


# ------------------------------------------------------------------------------------------------------------------------------ INCOMPLETE-TIME-BYPASS
def _bt_known(v): dl.BitemporalStore().append("s", "e", "2000-01-01", v, 1.0)
def _bt_valid(v): dl.BitemporalStore().append("s", "e", v, "2262-01-01", 1.0)
def _ds_known(v): _ds_commit(known_at=v)
def _pit_known(v): up.PitUniverse().record("A", "add", "2020-01-01", known=v)
def _pit_eff(v): up.PitUniverse().record("A", "add", v)
def _pipe_asof(v): pl.PipelineRun("r", "2020-01-05").add("data", "d", v)


@pytest.mark.parametrize("entry", [_bt_known, _bt_valid, _ds_known, _pit_known, _pit_eff, _pipe_asof], ids=lambda f: f.__name__)
@pytest.mark.parametrize("value", [np.datetime64("2020-03"), np.datetime64("2020"), np.datetime64("2020-03-10", "W")], ids=["month", "year", "week"])
def test_pin_a_precision_truncated_numpy_instant_is_refused_like_the_incomplete_text(entry, value):
    with pytest.raises(ValueError):
        entry(value)


# ------------------------------------------------------------------------------------------------------------------------------ READ-GAP
CLOCK = "2020-03-10 10:30"


@pytest.mark.parametrize("which", ["as_of", "all_revisions", "snapshot", "feature_matrix", "universe_eligible", "universe_coverage_known_at"])
def test_pin_a_zone_less_clock_decision_time_is_refused_by_a_point_in_time_read(which):
    s = dl.BitemporalStore()
    s.append("s", "e", "2020-01-01", "2020-03-10T10:30:00Z", 1.0)
    fs = dl.FeatureStore()
    fs.put("n", "1", "e", "2020-03-10", "2020-03-10T00:00:00Z", 1.0)
    u = up.PitUniverse()
    u.record("A", "add", "2020-01-01")
    calls = {"as_of": lambda: s.as_of("s", "e", CLOCK), "all_revisions": lambda: s.all_revisions("s", "e", CLOCK), "snapshot": lambda: s.snapshot("s", CLOCK), "feature_matrix": lambda: fs.matrix({"n": "1"}, CLOCK),
             "universe_eligible": lambda: u.eligible(["2020-03-10"], ["A"], known_at=CLOCK), "universe_coverage_known_at": lambda: u.coverage_on(["2020-03-10"], known_at=CLOCK)}
    with pytest.raises(ValueError):
        calls[which]()


def test_pin_the_bitemporal_route_refuses_a_zone_less_clock_known_at():
    from src.webapp.api import ApiError
    from src.webapp.datalayer_api import DataLayerApi

    rec = [{"entity": "US", "valid_time": "2020-03-31", "known_time": "2020-04-30T00:00:00Z", "value": 100.0}]
    with pytest.raises(ApiError):
        DataLayerApi().bitemporal({"records": rec, "query": {"kind": "as_of", "known_at": "2020-05-31 10:30"}})


# ------------------------------------------------------------------------------------------------------------------------------ SILENT-IGNORE
@pytest.mark.parametrize("first,second", [("2025-01-01T00:00:00Z", "2020-01-01T00:00:00Z"), (None, "2020-01-01T00:00:00Z") ], ids=["later_then_earlier", "unstamped_then_stamped"])
def test_pin_a_recommit_with_a_conflicting_known_at_is_not_silently_ignored(first, second):
    dv = dl.DatasetVersions(tempfile.mkdtemp())
    df = pd.DataFrame({"a": [1.0, 2.0]})
    dv.commit("x", df, known_at=first)
    try:
        got = dv.commit("x", df, known_at=second)
    except dl.DataLayerError:
        return
    want = None if second is None else pd.Timestamp(second).tz_convert("UTC")
    have = None if got["known_at"] is None else pd.Timestamp(got["known_at"]).tz_convert("UTC")
    assert have == want, f"asked known_at={second}, got {got['known_at']}"


# ------------------------------------------------------------------------------------------------------------------------------ PROSPECTIVE
def _commit(registry=None, **over):
    kw = dict(strategy_version="s", decision_ts="2027-06-01T00:00:00Z", universe_version="u", horizon=1, forecasts={"A": 0.1}, data_cutoff="2026-01-01T00:00:00Z", fit_cutoff="2026-01-01T00:00:00Z",
              model_created="2026-01-02T00:00:00Z", label_start="2027-06-02T00:00:00Z", actor="x")
    kw.update(over)
    return pr.commit(registry or rg.Registry(tempfile.mkdtemp()), **kw)


@pytest.mark.parametrize("over", [dict(data_cutoff="2027-05-31T00:00:00Z"), dict(fit_cutoff="2027-05-30T00:00:00Z"), dict(data_cutoff="2027-05-31T00:00:00Z", fit_cutoff="2027-05-30T00:00:00Z"),
                                  dict(fit_cutoff="2026-06-01T00:00:00Z", model_created="2026-01-02T00:00:00Z")], ids=["data_future", "fit_future", "both_future", "fit_after_model_created"])
def test_pin_a_cutoff_after_the_commitment_time_or_after_the_model_was_created_is_not_prospective(over):
    try:
        got = _commit(**over)
    except (pr.LedgerError, ValueError):
        return
    assert got["classification"] == "replay", got["why"]


def test_pin_a_prospective_data_record_cannot_be_recorded_before_the_instant_it_observes():
    r = pl.PipelineRun("r", "2020-01-10T00:00:00Z", mode="prospective")
    r.add("data", "d", "2020-01-09T12:00:00Z", recorded_at="2020-01-01T00:00:00Z")
    r.add("forecasts", "f", "2020-01-10T00:00:00Z", parents=["d"], recorded_at="2020-01-01T00:00:01Z")
    r.add("outcomes", "o", "2020-01-20T00:00:00Z", parents=["f"])
    assert r.problems(), "a data record dated after its own recording instant must be a problem"


# ------------------------------------------------------------------------------------------------------------------------------ GRAMMAR
@pytest.mark.parametrize("text", ["\u0662\u0660\u0662\u0660-03-10", "\uff12\uff10\uff12\uff10-\uff10\uff13-\uff11\uff10", "2020-03-10T\u0661\u0660:30:00Z"], ids=["arabic_indic_year", "fullwidth_date", "arabic_indic_hour"])
def test_pin_a_non_ascii_digit_text_is_outside_the_allowlist_grammar(text):
    with pytest.raises(ValueError):
        tp.parse_time(text)


@pytest.mark.parametrize("text", ["Mon 10 Mar 2020", "Sun 10 Mar 2020", "Wednesday, March 10, 2020", "Fri 10 March 2020 10:30Z"], ids=["mon", "sun", "wednesday_long", "fri_clock"])
def test_pin_a_weekday_that_contradicts_the_date_is_refused(text):
    with pytest.raises(ValueError):
        tp.parse_time(text)


def test_control_a_weekday_that_agrees_with_the_date_is_read():
    assert tp.parse_time("Tue 10 Mar 2020") == pd.Timestamp("2020-03-10")
    assert tp.parse_time("Tuesday, March 10, 2020") == pd.Timestamp("2020-03-10")


def test_pin_year_zero_is_a_domain_error_at_every_entry_point():
    from src.webapp.api import ApiError
    from src.webapp.datalayer_api import DataLayerApi

    for f in (lambda: tp.parse_time("0000-12-31"), lambda: pl.PipelineRun("r", "0000-12-31"),
              lambda: dl.BitemporalStore().append("s", "e", "0000-12-31", "2020-01-01T00:00:00Z", 1.0), lambda: up.PitUniverse().record("A", "add", "0000-12-31")):
        with pytest.raises((ValueError, dl.DataLayerError, up.UniverseHistoryError)):
            f()
    rec = [{"entity": "US", "valid_time": "0000-12-31", "known_time": "2020-04-30T00:00:00Z", "value": 1.0}]
    with pytest.raises(ApiError):
        DataLayerApi().bitemporal({"records": rec, "query": {"kind": "as_of", "known_at": "2020-05-31"}})


# ------------------------------------------------------------------------------------------------------------------------------ AUDIT-MISS
def _audit(tmp_path, body: str):
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts import count_guard_audit as a

    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "planted.py").write_text(textwrap.dedent(body), encoding="utf-8")
    return set(a.unguarded(a.audit(tmp_path)))


GUARD_EVASIONS = {
    "nested_flag": "def f(x, lag, strict=False):\n    if strict:\n        if lag < 0:\n            raise ValueError('neg')\n    return x.shift(lag)\n",
    "else_branch_only": "def f(x, lag, strict=False):\n    if strict:\n        pass\n    else:\n        if lag < 0:\n            raise ValueError('neg')\n    return x.shift(lag)\n",
    "walrus_flag": "def f(x, lag, strict=False):\n    if (s := strict):\n        if lag < 0:\n            raise ValueError('neg')\n    return x.shift(lag)\n",
    "contextlib_suppress": "import contextlib\ndef f(x, lag):\n    with contextlib.suppress(ValueError):\n        if lag < 0:\n            raise ValueError('neg')\n    return x.shift(lag)\n",
}


@pytest.mark.parametrize("name", sorted(GUARD_EVASIONS))
def test_pin_the_count_audit_flags_a_conditional_or_swallowed_raise(tmp_path, name):
    assert "src/planted.py:f:lag" in _audit(tmp_path, GUARD_EVASIONS[name])


def test_control_the_count_audit_flags_the_one_line_conditional_and_accepts_an_unconditional_raise(tmp_path):
    assert "src/planted.py:f:lag" in _audit(tmp_path, "def f(x, lag, strict=False):\n    if strict and lag < 0:\n        raise ValueError('neg')\n    return x.shift(lag)\n")
    assert "src/planted.py:f:lag" not in _audit(tmp_path, "def f(x, lag):\n    if lag < 0:\n        raise ValueError('neg')\n    return x.shift(lag)\n")


# ------------------------------------------------------------------------------------------------------------------------------ UI-SEED
def _seed(js: str, key: str, label: str) -> str:
    """The default value of a card field, read from the shipped script (the exact text a user sees before typing anything)."""
    import json
    import re

    text = (ROOT / "src" / "webapp" / "static" / js).read_text(encoding="utf-8")
    m = re.search(r'\{ k: "%s", label: "%s[^"]*"[^}]*?\bv: "((?:[^"\\]|\\.)*)"' % (re.escape(key), re.escape(label)), text)
    assert m, f"seed {key} not found in {js}"
    return json.loads('"' + m.group(1) + '"')


def _rows(text: str):
    return [[c.strip() for c in ln.split(",")] for ln in text.splitlines() if ln.strip()]


def test_pin_the_default_seed_of_the_pipeline_card_is_accepted_by_its_route():
    from src.webapp.datalayer_api import DataLayerApi

    recs = []
    for r in _rows(_seed("data_layer.js", "records", "Stages:")):
        o = {"stage": r[0], "artifact_id": r[1], "as_of": r[2], "parents": [p for p in (r[3] if len(r) > 3 else "").split() if p]}
        if len(r) > 4 and r[4]:
            o["recorded_at"] = r[4]
        recs.append(o)
    out = DataLayerApi().pipeline({"decision_time": "2030-01-02", "mode": "batch", "records": recs})
    assert "problems" in out or "complete" in out


def test_pin_the_default_seed_of_the_fx_card_is_accepted_by_its_route():
    from src.webapp.datacontracts_api import DataContractsApi

    rates = [{"currency": r[0], "valid_time": r[1], "base_per_unit": float(r[2]), **({"available_at": r[3]} if len(r) > 3 and r[3] else {})} for r in _rows(_seed("datacontracts.js", "rates", "Rates:"))]
    DataContractsApi().fx({"base": "USD", "at": "2024-01-03T09:00:00Z", "policy": {"mode": "carry_forward", "fresh_within_hours": 24, "max_age_hours": 120}, "rates": rates, "positions": [{"symbol": "SAP", "quantity": 10, "price": 100, "currency": "EUR"}]})


@pytest.mark.parametrize("where", ["available_at", "decision_times"])
def test_pin_the_align_asof_refuses_zone_less_clock_availability_and_decision_times(where):
    ok_at, ok_dec = ["2020-01-02T21:00:00Z", "2020-01-03T21:00:00Z"], ["2020-01-03T08:00:00Z"]
    good = dl.align_asof({"us": pd.DataFrame({"available_at": ok_at, "value": [1.0, 2.0]})}, ok_dec)
    assert good["us"].iloc[0] == 1.0
    bad_at = ["2020-01-02 21:00", "2020-01-03 21:00"]
    with pytest.raises(ValueError):
        dl.align_asof({"us": pd.DataFrame({"available_at": bad_at if where == "available_at" else ok_at, "value": [1.0, 2.0]})}, ok_dec if where == "available_at" else ["2020-01-03 08:00"])


@pytest.mark.parametrize("field", ["available_through", "observed_through"])
def test_pin_a_provenance_availability_stamp_refuses_a_zone_less_clock_time(field):
    from src.research import contracts as C

    C.Provenance(source="user_file", content_hash="x", **{field: "2024-01-02T17:00:00Z"})
    with pytest.raises(ValueError):
        C.Provenance(source="user_file", content_hash="x", **{field: "2024-01-02 17:00"})


# ------------------------------------------------------------------------------------------------------------------------------ BLIND-RAW-CRASH (packages not blind-probed before round 18)
def _df():
    r = np.random.default_rng(0).normal(size=400)
    return pd.DataFrame({"a": r, "b": r * 0.5})


def _chain_end_year1():
    from src.instruments import futures as fu
    fu.build_chain("ES", "2020-01-01", "0001-01-01")


def _funding_nat():
    from src.instruments import crypto as cr
    cr.CryptoPerp(instrument_id="X", base_currency="BTC", quote_currency="USD").funding_times(pd.NaT, "2021-01-01")


def _bootstrap_zero():
    from src.cashflow import spending as sp
    sp.bootstrap_annual_returns(_df()["a"].values, 5, 10, periods_per_year=0)


def _rolling_var_huge():
    from src.risk import var as rv
    rv.rolling_var(_df()["a"], lookback=2 ** 70)


def _forward_returns_huge():
    from src.signals import alpha_engine as ae
    ae.forward_returns(_df(), 2 ** 70)


def _nth_weekday_huge():
    from src.instruments import calendars as cal
    cal.nth_weekday(2020, 1, 0, 2 ** 70)


BLIND = {"build_chain(end=0001-01-01)->KeyError": _chain_end_year1, "CryptoPerp.funding_times(start=NaT)->AttributeError": _funding_nat, "bootstrap_annual_returns(periods_per_year=0)->IndexError": _bootstrap_zero,
         "rolling_var(lookback=2**70)->OverflowError": _rolling_var_huge, "forward_returns(horizon=2**70)->OverflowError": _forward_returns_huge, "nth_weekday(n=2**70)->OverflowError": _nth_weekday_huge}


@pytest.mark.parametrize("name", sorted(BLIND))
def test_pin_a_hostile_boundary_value_gives_a_domain_error_not_a_raw_exception(name):
    with pytest.raises((ValueError, TypeError)):
        BLIND[name]()


def test_pin_the_shipped_fx_study_script_still_runs_under_the_strict_gate():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_research_architecture_studies_r18", ROOT / "scripts" / "run_research_architecture_studies.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.fx_study(1, 5)["conversions"] == 5
