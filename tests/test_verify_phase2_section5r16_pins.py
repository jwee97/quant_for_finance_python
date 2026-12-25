"""Section 5 round 16 (independent verifier): defects found in the round-15 fixes, each a STRICT xfail pin whose body asserts the correct behaviour and fails today for the stated reason under ``--runxfail``.
Positive controls (ordinary assertions) prove the legitimate inputs still work. When a defect is fixed its pin flips and strict xfail forces its removal.

Classes: NAIVE-OBJECT = a zone-less clock time passed as a Timestamp/datetime/numpy object (or at the pipeline / prospective ledger) is accepted although the same instant as TEXT is refused (an evasion by
str -> Timestamp laundering); AMBIGUOUS-SEPARATOR = the ambiguous-date refusal only looks at '/' with single separators, so '03-04-2020' / '04 03 2020' / '01//02/2020' are read by VALUE-dependent order;
OVER-REFUSAL = a legitimate input is refused; LEDGER-LOOSE = the shrink-only count ledger can be loosened by editing the data file."""
from __future__ import annotations

import datetime as dt
import shutil
import subprocess
import sys
import tempfile
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.research import datalayer as dl
from src.research import universe_pit as up
from src.utils import timeparse as tp

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
CLOCK = "2020-01-01 10:30"
LAUNDERED = {"Timestamp": pd.Timestamp(CLOCK), "datetime": dt.datetime(2020, 1, 1, 10, 30), "datetime64": np.datetime64(CLOCK)}
REFUSALS = (dl.DataLayerError, up.UniverseHistoryError, ValueError)


def _bitemporal(v):
    dl.BitemporalStore().append("s", "e", "2020-01-01", v, 1.0)


def _feature(v):
    dl.FeatureStore().put("n", "1", "e", "2020-01-01", v, 1.0)


def _versions(v):
    dl.DatasetVersions(tempfile.mkdtemp()).commit("x", pd.DataFrame({"a": [1.0]}), known_at=v)


def _pit_record(v):
    up.PitUniverse().record("A", "add", "2020-01-01", known=v)


def _pit_coverage(v):
    up.PitUniverse().declare_coverage("2020-01-01", "complete", known=v)


def _pit_snapshot(v):
    up.PitUniverse().record_snapshot(["A"], "2020-01-01", known=v)


STORES = {"BitemporalStore.append": _bitemporal, "FeatureStore.put": _feature, "DatasetVersions.commit": _versions, "PitUniverse.record": _pit_record, "PitUniverse.declare_coverage": _pit_coverage,
          "PitUniverse.record_snapshot": _pit_snapshot}


# ------------------------------------------------------------------------------------------------------------------------------ controls
@pytest.mark.parametrize("store", sorted(STORES))
def test_control_the_text_form_is_refused_and_an_aware_instant_is_accepted(store):
    with pytest.raises(REFUSALS):
        STORES[store](CLOCK)
    STORES[store](pd.Timestamp(CLOCK, tz="UTC"))
    STORES[store]("2020-01-01T10:30:00Z")


def test_control_the_known_exactly_at_the_forever_sentinel_is_visible_and_a_later_one_is_refused():
    u = up.PitUniverse()
    u.record("A", "add", "2020-01-01", known="2020-01-01")
    u.record("A", "remove", "2020-06-01", known="2262-01-01")
    assert not bool(u.eligible(pd.DatetimeIndex(["2021-01-01"]), ["A"])[0].iloc[0, 0])
    with pytest.raises(up.UniverseHistoryError):
        u.record("A", "remove", "2020-06-01", known="2262-01-02")


def test_control_a_prospective_run_refuses_an_outcome_recorded_before_it_was_realised_but_allows_a_decision_stage_ahead():
    from src.research import pipeline as pl
    r = pl.PipelineRun("r", "2020-06-01", "prospective")
    prev = None
    for st in pl.STAGES:
        post = st not in pl.PRE_DECISION
        r.add(st, f"{st}-1", "2020-06-11" if post else "2020-06-01", () if prev is None else (prev,), content={"s": st}, recorded_at="2020-06-01T10:00:00Z" if post else "2020-05-31T10:00:00Z")
        prev = f"{st}-1"
    assert any("before the moment its data is as of" in p for p in r.problems())


def test_control_unambiguous_slash_dates_and_iso_dates_still_read():
    assert tp.parse_time("13/02/2020") == pd.Timestamp("2020-02-13") and tp.parse_time("02/28/2030") == pd.Timestamp("2030-02-28") and tp.parse_time("2020-03-04") == pd.Timestamp("2020-03-04")
    for bad in ("01/02/2020", "03/04/2020", "1/2/20"):
        with pytest.raises(ValueError):
            tp.parse_time(bad)


# ------------------------------------------------------------------------------------------------------------------------------ NAIVE-OBJECT pins
@pytest.mark.xfail(strict=True, reason="NAIVE-OBJECT: BitemporalStore.append / FeatureStore.put / DatasetVersions.commit / PitUniverse.record|declare_coverage|record_snapshot refuse the TEXT '2020-01-01 10:30' as a knowledge time "
                   "but accept pd.Timestamp('2020-01-01 10:30'), a naive datetime and a naive numpy datetime64 of the same instant (read as UTC): one pd.Timestamp(str) call evades the round-15 refusal")
@pytest.mark.parametrize("kind", sorted(LAUNDERED))
@pytest.mark.parametrize("store", sorted(STORES))
def test_pin_a_naive_clock_time_object_is_refused_as_a_knowledge_time_like_the_same_text(store, kind):
    with pytest.raises(REFUSALS):
        STORES[store](LAUNDERED[kind])


@pytest.mark.xfail(strict=True, reason="NAIVE-STRING-AT-PIPELINE: PipelineRun.add accepts a zone-less clock STRING as as_of / recorded_at ('2020-01-01 10:30', read as UTC) although the same text is refused by every store; "
                   "the recorded_at of a stage is the availability claim the prospective rule is judged on")
def test_pin_the_pipeline_run_refuses_a_zone_less_clock_string_as_recorded_at():
    from src.research import pipeline as pl
    r = pl.PipelineRun("r", "2020-01-02", "batch")
    with pytest.raises(ValueError):
        r.add("data", "a", "2020-01-01", recorded_at=CLOCK)


@pytest.mark.xfail(strict=True, reason="NAIVE-STRING-AT-LEDGER: src.ml.prospective.commit accepts decision_ts / data_cutoff as zone-less clock strings ('2021-11-07 01:30', a DST-ambiguous New York time) and keys the immutable "
                   "commitment on the reading as UTC; the prospective ledger is the strictest boundary of the platform and applies no zone-less refusal")
def test_pin_the_prospective_ledger_refuses_a_zone_less_clock_string_as_a_decision_time():
    from src.ml import prospective as pr, registry as rg
    reg = rg.Registry(tempfile.mkdtemp())
    with pytest.raises(ValueError):
        pr.commit(reg, strategy_version="sv", decision_ts="2021-11-07 01:30", universe_version="u", horizon=5, forecasts={"A": 0.1}, data_cutoff="2021-11-07 01:30", actor="x")


# ------------------------------------------------------------------------------------------------------------------------------ AMBIGUOUS-SEPARATOR pins
AMBIGUOUS_OTHER = ["03-04-2020", "04 03 2020", "03.04.2020", "3.4.2020", "03-04-20", "01//02/2020", "01 / 02 / 2020", "01.02/2020", "01-02/2020", "03\t04\t2020"]


@pytest.mark.xfail(strict=True, reason="AMBIGUOUS-SEPARATOR: only a single-'/' date is refused when ambiguous; the same two-field-order ambiguity with '-', '.', ' ', a double slash or spaces around the slash is read month-first "
                   "while '13-02-2020' / '13.02.2020' / '13 02 2020' are read day-first, so the order again depends on the VALUE (a months-off as_of / known_at)")
@pytest.mark.parametrize("text", AMBIGUOUS_OTHER)
def test_pin_an_ambiguous_date_with_another_separator_is_refused_not_guessed(text):
    with pytest.raises(ValueError):
        tp.parse_time(text)


@pytest.mark.xfail(strict=True, reason="WRONG-DATE: parse_time('03,04,2020') returns 2020-03-01: the comma form silently drops a field (neither March 4 nor April 3)")
def test_pin_a_comma_separated_date_is_not_read_as_a_wrong_day():
    try:
        got = tp.parse_time("03,04,2020")
    except ValueError:
        return
    assert got in (pd.Timestamp("2020-03-04"), pd.Timestamp("2020-04-03"))


@pytest.mark.xfail(strict=True, reason="OVER-REFUSAL: as_timestamp(text, format='%d/%m/%Y') and as_datetime_index([text], format=...) refuse an ambiguous date although the explicit format states the order "
                   "(as_datetime(text, format=...) reads it): the documented 'explicit-format route' works at one entry point only")
@pytest.mark.parametrize("fn", [lambda s: tp.as_timestamp(s, format="%d/%m/%Y"), lambda s: tp.as_datetime_index([s], format="%d/%m/%Y")], ids=["as_timestamp", "as_datetime_index"])
def test_pin_the_explicit_format_route_works_at_every_entry_point(fn):
    assert pd.Timestamp(fn("01/02/2020")[0] if isinstance(fn("01/02/2020"), pd.DatetimeIndex) else fn("01/02/2020")) == pd.Timestamp("2020-02-01")


@pytest.mark.xfail(strict=True, reason="OVER-REFUSAL: as_datetime(text, dayfirst=True) refuses the ambiguous date although dayfirst states the order (pandas honours it)")
def test_pin_an_explicit_dayfirst_states_the_order():
    assert tp.as_datetime("01/02/2020", dayfirst=True) == pd.Timestamp("2020-02-01")


# ------------------------------------------------------------------------------------------------------------------------------ over-refusals of legitimate inputs (differential run, defaults and legitimate values)
@pytest.mark.xfail(strict=True, reason="OVER-REFUSAL (present since before round 15): bayesian_covariance(x, n_draws=0) -- the DEFAULT value, documented as 'no draws' -- is refused by checked_counts(positive=('n_draws',)); "
                   "the guard only sees explicit arguments, so the default hides it")
def test_pin_the_default_value_n_draws_zero_is_accepted_when_given_explicitly():
    from src.portfolio import cov_advanced as ca
    x = np.random.default_rng(0).normal(size=(200, 3))
    ca.bayesian_covariance(x, n_draws=0)


@pytest.mark.xfail(strict=True, reason="OVER-REFUSAL (present since before round 15): Latency(data=np.int64(3)) / np.float32 is refused: isinstance(v, (int, float)) is False for numpy integers and float32")
def test_pin_a_numpy_number_is_a_valid_latency():
    from src.execution_sim.book import Latency
    Latency(data=np.int64(3), submit=np.float32(1.5))


# ------------------------------------------------------------------------------------------------------------------------------ LEDGER-LOOSE
@pytest.mark.xfail(strict=True, reason="LEDGER-LOOSE: the dated detected tier is capped only by the COUNT in its OWN header (same editable data file) and any new '# TIER <date> ...' header is accepted: a copy of the repo with a NEW "
                   "unguarded count parameter listed under a new tier header passes tests/test_count_guard_audit.py; no literal in a test or script freezes the 102 entries")
def test_pin_a_new_unguarded_count_cannot_be_hidden_under_a_new_detected_tier_header():
    tmp = Path(tempfile.mkdtemp())
    for sub, pats in (("src", "*.py"),):
        for p in (ROOT / sub).rglob(pats):
            q = tmp / p.relative_to(ROOT)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
    (tmp / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts" / "count_guard_audit.py", tmp / "scripts" / "count_guard_audit.py")
    shutil.copytree(ROOT / "tests", tmp / "tests", ignore=shutil.ignore_patterns("*.py", "__pycache__", "*.gz", "*.json", "*.csv"))
    shutil.copy2(ROOT / "tests" / "test_count_guard_audit.py", tmp / "tests" / "test_count_guard_audit.py")
    (tmp / "src" / "zz_planted.py").write_text("def f(x, window=5):\n    return x.rolling(window).mean()\n", encoding="utf-8")
    det = tmp / "tests" / "count_guard_count_ledger_detected.txt"
    det.write_text(det.read_text(encoding="utf-8") + "# TIER 2026-12-25 planted by the verifier COUNT 1\nsrc/zz_planted.py:f:window\n", encoding="utf-8")
    alw = tmp / "tests" / "count_guard_allowlist.txt"
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_count_guard_audit.py", "-q", "-o", "addopts=", "--noconftest", "-p", "no:cacheprovider", "-x"], cwd=tmp, capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(tmp)})
    assert r.returncode != 0, "the planted unguarded 'window' hidden under a new self-dated tier header was accepted"


# ------------------------------------------------------------------------------------------------------------------------------ count-guard audit: fresh planted evasions (round 16)
def _flagged(body: str) -> bool:
    import importlib.util
    spec = importlib.util.spec_from_file_location("cga_r16", ROOT / "scripts" / "count_guard_audit.py")
    cga = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cga)
    d = Path(tempfile.mkdtemp())
    (d / "src").mkdir()
    (d / "src" / "m.py").write_text(body, encoding="utf-8")
    return any(r["reaches_sink"] and r["guard"] == "none" for r in cga.audit(d))


AUDIT_MISSES = {
    "N17_assert_as_guard": ("def f(x, lag=1):\n    assert lag >= 0\n    return x.shift(lag)\n", "an `assert` counts as the guard: it is removed under `python -O` (round 15 itself pinned ASSERT-AS-GUARD in marketdata.store), so lag=-5 shifts the wrong way"),
    "N20_guard_only_under_a_flag": ("def f(x, lag=1, strict=False):\n    if strict and lag < 0:\n        raise ValueError('lag')\n    return x.shift(lag)\n", "the refusal fires only when another flag is set: lag=-5 passes by default"),
    "N51_lambda_closure_called_with_param": ("def f(x, lag=1):\n    g = lambda k: x.shift(k)\n    return g(lag)\n", "the parameter reaches the sink through a local lambda called with it"),
    "N52_nested_def_called_with_param": ("def f(x, lag=1):\n    def g(k):\n        return x.shift(k)\n    return g(lag)\n", "the parameter reaches the sink through a local def called with it"),
}


@pytest.mark.xfail(strict=True, reason="AUDIT-MISS (not in the documented list of limits except where noted in the reason): count_guard_audit does not flag the unguarded negative-lag path")
@pytest.mark.parametrize("name", sorted(AUDIT_MISSES))
def test_pin_the_audit_flags_this_fresh_evasion(name):
    body, why = AUDIT_MISSES[name]
    assert _flagged(body), why


# ------------------------------------------------------------------------------------------------------------------------------ the groups the round-15 fixer left open (blind harness, round 16)
def _bounded(fn, seconds=4):
    import signal

    def boom(*a):
        raise TimeoutError("hang")
    old = signal.signal(signal.SIGALRM, boom)
    signal.alarm(seconds)
    try:
        return fn()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


@pytest.mark.xfail(strict=True, reason="RAW-ERROR: algo.basket.random_basket(size=None) raises AttributeError ('float' object has no attribute 'sum') and size=-1 a numpy 'negative dimensions' error: the count is never validated (strict-tier ledger entry)")
@pytest.mark.parametrize("size", [None, -1])
def test_pin_random_basket_refuses_a_bad_size_with_a_domain_error(size):
    from src.algo.basket import random_basket
    with pytest.raises(ValueError, match="size"):
        random_basket(size=size)


@pytest.mark.xfail(strict=True, reason="UNBOUNDED-COUNT: simulate_etf_arbitrage(days=1_700_000_000) (an epoch number passed as a day count) tries to allocate 4.8 TiB and dies with MemoryError; simulate_nav_arbitrage(n_days=1_700_000_000) hangs: "
                   "no ceiling on the day count")
@pytest.mark.parametrize("which", ["etf", "nav"])
def test_pin_an_epoch_number_as_a_day_count_is_refused_not_simulated(which):
    from src.algo.blackbox import simulate_etf_arbitrage
    from src.strategies.statarb import simulate_nav_arbitrage
    call = (lambda: simulate_etf_arbitrage(days=1_700_000_000)) if which == "etf" else (lambda: simulate_nav_arbitrage(n_days=1_700_000_000))
    with pytest.raises(ValueError):
        _bounded(call)
