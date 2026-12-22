"""Section 5 round-3 independent verification: numeric timestamps (entry points the fixer's table did not list), the shared prospective deadline against an INDEPENDENT oracle, and the decision-time universe
membership against a brute-force oracle. Strict xfails pin defects found by this verifier (each one names its repro); they are never to be weakened."""
from __future__ import annotations

import datetime as dt
import random

import numpy as np
import pandas as pd
import pytest

from src.ml import prospective as ledger
from src.ml import registry as rg
from src.research import adapters as ad
from src.research import contracts as C
from src.research import datalayer as dl
from src.research import integrity as it
from src.research import pipeline as pl
from src.research.universe_pit import PitUniverse

NUMBERS = [20300228, 20300228.0, np.int64(20300228), np.float32(2.0), 0, 1.5e18, float("nan"), float("inf"), True, np.bool_(True), 10**30]
GOOD = ["2030-02-28", "2030-02-28 16:00:00", "2030-02-28T16:00:00Z", dt.datetime(2030, 2, 28, 16), dt.date(2030, 2, 28), pd.Timestamp("2030-02-28"), pd.Timestamp("2030-02-28", tz="UTC"), np.datetime64("2030-02-28")]
SIM = C.Provenance(source="simulated")


# ------------------------------------------------------------------------------------------------------------------------------ (1) numeric timestamps: contracts.ts and the typed forms
@pytest.mark.parametrize("n", NUMBERS, ids=lambda n: f"{type(n).__name__}-{n}")
def test_ts_refuses_every_numeric_form_with_a_clear_message(n):
    with pytest.raises(C.ContractError, match="not a timestamp|nanoseconds"):
        C.ts(n)


@pytest.mark.parametrize("v", GOOD, ids=lambda v: type(v).__name__)
def test_ts_accepts_the_documented_forms_and_drops_the_zone_after_converting_to_utc(v):
    out = C.ts(v)
    assert out.year == 2030 and out.tzinfo is None


def test_ts_zone_conversion_is_to_utc_not_wall_clock():
    assert C.ts("2030-02-28T16:00:00-05:00") == pd.Timestamp("2030-02-28 21:00")


@pytest.mark.parametrize("bad", [None, "", "  ", "nan", "NaT", pd.NaT, np.datetime64("NaT"), [2020], (2020, 1, 1), b"2030-01-01", complex(1, 1), pd.Timedelta(days=1), "not a date", "2030-13-45"])
def test_ts_refuses_missing_and_non_time_objects(bad):
    with pytest.raises(C.ContractError):
        C.ts(bad)


@pytest.mark.parametrize("bad", ["now", "today"])
@pytest.mark.xfail(strict=True, reason="DEFECT (low): ts('now') / ts('today') read the WALL CLOCK: a record whose as_of is 'now' is different every time it is read, so it is not point-in-time and not reproducible; the contract should refuse relative words")
def test_ts_refuses_relative_words_that_read_the_wall_clock(bad):
    with pytest.raises(C.ContractError):
        C.ts(bad)


@pytest.mark.xfail(strict=True, reason="DEFECT (low): np.str_ is a str subclass but ts(np.str_('2030-02-28')) says 'not a timestamp' (pandas rejects it and the guard does not convert); a pandas/numpy-produced date string is refused with a misleading message")
def test_ts_accepts_numpy_strings():
    assert C.ts(np.str_("2030-02-28")).year == 2030


# ------------------------------------------------------------------------------------------------------------------------------ (1b) entry points the fixer's ENTRY_POINTS table did not list
def _vintage(rec_avail=None, used_ref=None, used_dec=None):
    used = pd.DataFrame({"reference_date": [used_ref or "2020-01-01"], "decision_date": [used_dec or "2020-01-05"], "value": [1.0]})
    recs = pd.DataFrame({"reference_date": ["2020-01-01"], "value": [1.0], "available_at": [rec_avail or "2020-01-02"]})
    return used, recs


@pytest.mark.parametrize("which", ["rec_avail", "used_ref", "used_dec"])
@pytest.mark.xfail(strict=True, reason="DEFECT (medium, library only; the HTTP route types its dates as strings): integrity.vintage_use reads a NUMBER in reference_date / decision_date / available_at as nanoseconds since 1970: "
                                       "records with available_at=20300228 count as public in 1970, so a used value passes the vintage check (passed=True) and used numbers are reported as '1970-01-01'. The fixer's table has no entry for integrity.vintage_use")
def test_vintage_use_refuses_numeric_dates(which):
    used, recs = _vintage(**{which: 20300228})
    with pytest.raises(Exception, match="timestamp|number|nanosecond"):
        it.vintage_use(used, recs)


def test_vintage_use_still_works_with_strings():
    used, recs = _vintage()
    assert it.vintage_use(used, recs)["passed"] is True


def _num_index_series():
    return pd.Series(np.linspace(1, 2, 30), index=[20200101 + i for i in range(30)])


@pytest.mark.parametrize("check", ["stale_prices", "closed_market", "corporate_actions"])
@pytest.mark.xfail(strict=True, reason="DEFECT (low, library only): integrity checks given a price series whose INDEX holds numbers (yyyymmdd) read it as 1970 nanoseconds and return a verdict (stale_prices passed, closed_market 'observations fall on closed days'); "
                                       "no refusal. The HTTP routes type the dates as strings so they are not reachable")
def test_integrity_checks_refuse_a_numeric_index(check):
    s = _num_index_series()
    with pytest.raises(Exception):
        {"stale_prices": lambda: it.stale_prices(s), "closed_market": lambda: it.closed_market(s.index, "US"), "corporate_actions": lambda: it.corporate_actions(s)}[check]()


@pytest.mark.xfail(strict=True, reason="DEFECT (low, library only): dl.quality_score on a frame with a numeric (yyyymmdd) index returns score 100 (completeness 1.0): the index is read as 1970; the HTTP route refuses numbers but the library function does not (the fixer tested quality_score(as_of=...) only)")
def test_quality_score_refuses_a_numeric_index():
    frame = pd.DataFrame({"close": np.linspace(1, 2, 30)}, index=[20200101 + i for i in range(30)])
    with pytest.raises(Exception):
        dl.quality_score(frame, "s")


def test_fundamentals_is_off_the_section5_paths_but_three_data_health_functions_are_on_them():
    """The fixer says fundamentals and data.health are out of scope. Fundamentals: no Section-5 module imports it. data.health: ``research.datalayer.quality_score`` (S05.1.03 data quality) calls
    ``data.health.check_series``, and ``research.integrity`` calls ``check_series`` and ``check_corporate_actions``: those functions ARE on Section-5 paths (the fixer's 'out of scope' statement is wrong for them; their INDEX handling is
    the numeric-index gap pinned above). No other function of data.health is imported by a Section-5 module."""
    import ast
    import pathlib

    health_names = set()
    for f in ["src/research/contracts.py", "src/research/adapters.py", "src/research/datalayer.py", "src/research/universe_pit.py", "src/research/units.py", "src/research/pipeline.py", "src/research/integrity.py",
              "src/webapp/datacontracts_api.py", "src/webapp/datalayer_api.py", "src/ml/prospective.py"]:
        tree = ast.parse(pathlib.Path(f).read_text())
        for n in ast.walk(tree):
            mod = (n.module or "") if isinstance(n, ast.ImportFrom) else ""
            if "fundamentals" in mod or (isinstance(n, ast.Import) and any("fundamentals" in a.name for a in n.names)):
                pytest.fail(f"{f} imports fundamentals")
            if isinstance(n, ast.ImportFrom) and mod.endswith("health"):
                health_names |= {(f, a.name) for a in n.names}
    assert health_names == {("src/research/datalayer.py", "check_series"), ("src/research/integrity.py", "check_series"), ("src/research/integrity.py", "check_corporate_actions")}, health_names


# ------------------------------------------------------------------------------------------------------------------------------ (6) the ml -> research guard copy
def test_ml_local_numeric_guard_is_a_copy_with_the_same_message_and_the_same_classification():
    assert ledger._NUMERIC_TIME_MESSAGE == C.NUMERIC_TIME_MESSAGE
    for n in NUMBERS:
        with pytest.raises(ledger.LedgerError, match="nanoseconds"):
            ledger.record_deadline(n)
        assert C.is_numeric_time(n)
    for g in GOOD:
        assert ledger.record_deadline(g).year == 2030


def test_ml_guard_parity_is_checked_by_something_that_would_fail_on_drift():
    """Meaningfulness of the fixer's parity test: it must read BOTH constants. Change one in a copy and the comparison fails."""
    import inspect

    from tests import test_section5_round2_fixes as fx

    src = inspect.getsource(fx)
    assert "_NUMERIC_TIME_MESSAGE" in src and "NUMERIC_TIME_MESSAGE" in src
    assert "ledger._NUMERIC_TIME_MESSAGE == C.NUMERIC_TIME_MESSAGE" in src.replace("lg.", "ledger.") or "_NUMERIC_TIME_MESSAGE ==" in src


def test_ml_does_not_import_research():
    import ast
    import pathlib

    for p in pathlib.Path("src/ml").glob("*.py"):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.ImportFrom) and n.level >= 2 and (n.module or "").startswith("research"):
                pytest.fail(f"{p} imports research")
            if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("src.research"):
                pytest.fail(f"{p} imports research")


# ------------------------------------------------------------------------------------------------------------------------------ (2) the shared deadline against an independent oracle
def oracle_deadline(decision: pd.Timestamp) -> pd.Timestamp:
    """One calendar day later, then forward to Monday if that is a weekend day; time of day kept. No holidays."""
    d = decision + pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d


def _run(recorded, decision):
    r = pl.PipelineRun("r", decision, "prospective")
    r.add("data", "d1", decision, recorded_at=recorded)
    return r


def _lagged(r):
    return any("business day" in p for p in r.problems())


def test_record_deadline_equals_an_independent_oracle_on_random_instants():
    rng = random.Random(33)
    for _ in range(3000):
        d = pd.Timestamp("2015-01-01") + pd.Timedelta(minutes=rng.randrange(0, 60 * 24 * 365 * 12)) + pd.Timedelta(seconds=rng.randrange(60))
        assert ledger.record_deadline(d) == oracle_deadline(d), d


def test_pipeline_and_ledger_classify_give_identical_verdicts_on_random_decisions_and_record_times():
    rng = random.Random(34)
    far = pd.Timedelta(days=4000)
    for _ in range(1500):
        dts = pd.Timestamp("2016-01-01") + pd.Timedelta(minutes=rng.randrange(0, 60 * 24 * 365 * 8))
        created = dts + pd.Timedelta(minutes=rng.randrange(-60 * 24, 60 * 24 * 6))
        cls, _ = ledger.classify(created, dts, dts + far, dts, dts, "2000-01-01")
        lag_flag = _lagged(_run(str(created), str(dts)))
        want = created < oracle_deadline(dts)
        assert (cls == "prospective") == want == (not lag_flag), (dts, created, cls, lag_flag)


def test_pipeline_and_ledger_agree_at_the_boundary_for_every_weekday_and_time_of_day():
    for day in pd.date_range("2020-06-01", "2020-06-14"):                     # two full weeks: Mon..Sun twice
        for tod in ("00:00:00", "09:30:00", "16:00:00", "23:59:59"):
            dts = pd.Timestamp(f"{day.date()} {tod}")
            edge = oracle_deadline(dts)
            for created, expect_prospective in ((edge - pd.Timedelta(seconds=1), True), (edge, False), (edge + pd.Timedelta(seconds=1), False)):
                cls, _ = ledger.classify(created, dts, dts + pd.Timedelta(days=3000), dts, dts, "2000-01-01")
                assert (cls == "prospective") == expect_prospective, (dts, created)
                assert (not _lagged(_run(str(created), str(dts)))) == expect_prospective, (dts, created)


def test_through_a_real_registry_commit_the_class_matches_the_pipeline_verdict(tmp_path):
    reg = rg.Registry(tmp_path / "ml")
    rng = random.Random(35)
    for i in range(40):
        dts = pd.Timestamp("2022-01-03") + pd.Timedelta(days=rng.randrange(0, 300)) + pd.Timedelta(minutes=rng.randrange(0, 1440))
        created = dts + pd.Timedelta(minutes=rng.randrange(-600, 60 * 24 * 4))
        out = ledger.commit(reg, strategy_version=f"sv{i}", decision_ts=dts, universe_version="u", horizon=5, forecasts={"A": 0.1, "B": -0.1}, data_cutoff=dts, fit_cutoff=dts - pd.Timedelta(days=30),
                            model_created=dts - pd.Timedelta(days=60), label_start=dts + pd.Timedelta(days=3000), actor="v", now=created.timestamp())
        assert (out["classification"] == "prospective") == (not _lagged(_run(str(created), str(dts)))) == (created < oracle_deadline(dts)), (dts, created, out["why"])


def test_deadline_with_a_dst_zone_is_taken_in_utc_by_the_pipeline_documented():
    """Decision Fri 2020-03-06 16:00 America/New_York (21:00 UTC). The pipeline converts to naive UTC first, so the deadline is Monday 2020-03-09 21:00 UTC (17:00 EDT): the rule is 'one business day of UTC wall clock'
    across the 8 March DST change (an hour later in New York local time). This is the behaviour; it is stated, not asserted to be the only reasonable one."""
    decision = pd.Timestamp("2020-03-06 16:00", tz="America/New_York")
    r = _run(str(pd.Timestamp("2020-03-09 20:59:59")), decision)
    assert not _lagged(r)
    assert _lagged(_run(str(pd.Timestamp("2020-03-09 21:00:00")), decision))


@pytest.mark.xfail(strict=True, reason="DEFECT (low, library only; not reachable by an HTTP route, the ML Lab commits with a panel date): ml.prospective.commit with a timezone-aware decision_ts raises a raw TypeError "
                                       "('Cannot compare tz-naive and tz-aware timestamps') out of classify instead of a LedgerError or a UTC conversion, while research.pipeline accepts the same instant (it converts to UTC)")
def test_ledger_commit_accepts_or_cleanly_refuses_a_timezone_aware_decision(tmp_path):
    reg = rg.Registry(tmp_path / "ml")
    dts = pd.Timestamp("2022-01-03 16:00", tz="America/New_York")
    try:
        ledger.commit(reg, strategy_version="sv", decision_ts=dts, universe_version="u", horizon=5, forecasts={"A": 0.1}, data_cutoff=dts, fit_cutoff=dts, model_created=dts - pd.Timedelta(days=9), actor="v",
                      now=(dts + pd.Timedelta(hours=2)).timestamp())
    except ledger.LedgerError:
        return
    # accepted: fine too


# ------------------------------------------------------------------------------------------------------------------------------ (7) S05.1.07 decision-time membership against a brute force
def _brute(events, secs, dates, as_known, known_at):
    """events: list of (sec, kind, eff, known). The state on d: among events with eff<=d (and known<=d in decision mode, known<=known_at when given) the one with the LATEST effective date, ties by the LATEST known."""
    out = {}
    for s in secs:
        for d in dates:
            best = None
            for (sec, kind, eff, kn) in events:
                if sec != s or eff > d:
                    continue
                if as_known == "decision" and kn > d:
                    continue
                if known_at is not None and kn > known_at:
                    continue
                if best is None or (eff, kn) > (best[0], best[1]):
                    best = (eff, kn, kind)
            out[(s, d)] = best is not None and best[2] == "add"
    return out


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("as_known", ["final", "decision"])
def test_membership_matches_a_brute_force_oracle_on_random_event_histories(seed, as_known):
    rng = random.Random(seed * 7 + (1 if as_known == "decision" else 0))
    secs = ["A", "B", "C", "D"]
    base = pd.Timestamp("2020-01-01")
    events, seen = [], set()
    u = PitUniverse("u")
    u.declare_coverage("2019-12-01", "complete")
    for _ in range(rng.randrange(8, 25)):
        s = rng.choice(secs)
        kind = rng.choice(["add", "add", "remove", "delist"])
        eff = base + pd.Timedelta(days=rng.randrange(0, 60))
        kn = eff + pd.Timedelta(days=rng.randrange(0, 15))
        if (s, eff, kn) in seen or any(e[0] == s and e[2] == eff and e[3] == kn for e in events):
            continue
        seen.add((s, eff, kn))
        events.append((s, kind, eff, kn))
        u.record(s, kind, eff, kn)
    dates = [base + pd.Timedelta(days=i) for i in range(0, 80, 3)]
    known_at = None if rng.random() < 0.5 else base + pd.Timedelta(days=rng.randrange(10, 70))
    got, _ = u.eligible(dates, secs, known_at=known_at, as_known=as_known)
    want = _brute(events, secs, dates, as_known, known_at)
    for s in secs:
        for d in dates:
            assert bool(got.loc[d, s]) == want[(s, d)], (seed, as_known, s, d, known_at, [e for e in events if e[0] == s])


def test_a_late_correction_does_not_rewrite_what_a_decision_maker_believed_earlier():
    u = PitUniverse("u")
    u.declare_coverage("2019-01-01", "complete")
    u.record("A", "add", "2020-01-01", "2020-01-01")
    u.record("A", "remove", "2020-01-01", "2020-03-01")             # a correction of the same effective date, learnt on 1 March
    d, _ = u.eligible(["2020-02-01", "2020-03-02"], ["A"], as_known="decision")
    assert list(d["A"]) == [True, False]
    f, _ = u.eligible(["2020-02-01", "2020-03-02"], ["A"], as_known="final")
    assert list(f["A"]) == [False, False]


@pytest.mark.parametrize("bad", [__import__("decimal").Decimal("20300228"), __import__("fractions").Fraction(20300228), np.array(20300228), dt.timedelta(days=3), [2020], "not a date"], ids=lambda v: type(v).__name__)
@pytest.mark.xfail(strict=True, reason="DEFECT (low): ml.prospective._ts refuses a non-time object (Decimal, Fraction, array, timedelta, list, 'not a date') with a raw pandas TypeError/ValueError instead of the module's LedgerError; contracts.ts and datalayer._utc give their own clean error for the same inputs")
def test_ledger_time_helper_refuses_non_time_objects_with_its_own_error(bad):
    with pytest.raises(ledger.LedgerError):
        ledger.record_deadline(bad)


@pytest.mark.parametrize("bad", [__import__("decimal").Decimal("20300228"), __import__("fractions").Fraction(20300228), np.array(20300228), np.float16(2), np.uint8(3), np.longdouble(1.5), dt.timedelta(days=3)], ids=lambda v: type(v).__name__)
def test_exotic_numeric_like_values_are_refused_by_the_contract_and_the_data_layer(bad):
    with pytest.raises(C.ContractError):
        C.ts(bad)
    with pytest.raises(dl.DataLayerError):
        dl._utc(bad)
