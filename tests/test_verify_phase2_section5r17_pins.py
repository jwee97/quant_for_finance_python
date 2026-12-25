"""Section 5 round 17 (independent verifier): defects found in the round-16 fixes, each a STRICT xfail pin whose body asserts the correct behaviour and fails today for the stated reason under ``--runxfail``.
Positive controls (ordinary assertions) prove the legitimate inputs still work. When a defect is fixed its pin flips and strict xfail forces its removal.

Classes: OVER-REFUSAL = a legitimate (explicit-zone) input is refused by the strict gate; GATE-GAP = a zone-less clock time reaches a strict store through a form or an argument the gate does not look at;
AMBIGUOUS-BYPASS / WRONG-DATE = an ambiguous or misread date is accepted by every parse entry point; ENTRY-POINT-DISAGREEMENT = two public parse entry points read the same text as different instants;
MECHANISM-WEAK = the mechanism-level test counts a function as gated on a substring; AUDIT-MISS = a count/direction parameter reaches a sink unguarded and the audit does not flag it."""
from __future__ import annotations

import datetime as dt
import importlib.util
import re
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
CLOCK = "2020-03-10 10:30"
AWARE_CLOCK = ["2020-03-10 10:30Z", "2020-03-10T10:30:00+05:30", pd.Timestamp("2020-03-10 10:30", tz="UTC"), dt.datetime(2020, 3, 10, 10, 30, tzinfo=dt.timezone.utc)]
FAR = "2100-01-01T00:00:00Z"


# ------------------------------------------------------------------------------------------------------------------------------ entry points
def _bt_known(v): dl.BitemporalStore().append("s", "e", "2020-01-01", v, 1.0)
def _ft_known(v): dl.FeatureStore().put("n", "1", "e", "2020-01-01", v, 1.0)
def _ds_known(v): dl.DatasetVersions(tempfile.mkdtemp()).commit("x", pd.DataFrame({"a": [1.0]}), known_at=v)
def _pit_rec_known(v): up.PitUniverse().record("A", "add", "2020-01-01", known=v)
def _pit_cov_known(v): up.PitUniverse().declare_coverage("2020-01-01", "complete", known=v)
def _pit_snap_known(v): up.PitUniverse().record_snapshot(["A"], "2020-01-01", known=v)
def _pipe_asof(v): pl.PipelineRun("r", "2020-01-05").add("data", "d", v)
def _pipe_recorded(v): pl.PipelineRun("r", "2020-01-05").add("data", "d", "2020-01-01", recorded_at=v)


def _commit(**over):
    kw = dict(strategy_version="s", decision_ts="2020-01-01T00:00:00Z", universe_version="u", horizon=1, forecasts={"A": 0.1}, data_cutoff="2019-12-31T00:00:00Z", fit_cutoff="2019-12-31T00:00:00Z",
              model_created="2019-12-01T00:00:00Z", label_start="2020-01-02T00:00:00Z", actor="x")
    kw.update(over)
    pr.commit(rg.Registry(tempfile.mkdtemp()), **kw)


KNOWN = {"BitemporalStore.append": _bt_known, "FeatureStore.put": _ft_known, "DatasetVersions.commit": _ds_known, "PitUniverse.record": _pit_rec_known, "PitUniverse.declare_coverage": _pit_cov_known,
         "PitUniverse.record_snapshot": _pit_snap_known, "PipelineRun.add(as_of)": _pipe_asof, "PipelineRun.add(recorded_at)": _pipe_recorded,
         "prospective.commit(decision_ts)": lambda v: _commit(decision_ts=v), "prospective.commit(data_cutoff)": lambda v: _commit(data_cutoff=v),
         "prospective.commit(fit_cutoff)": lambda v: _commit(fit_cutoff=v), "prospective.commit(label_start)": lambda v: _commit(label_start=v)}


# ------------------------------------------------------------------------------------------------------------------------------ controls
@pytest.mark.parametrize("name", sorted(KNOWN))
def test_control_the_zone_less_clock_text_is_refused_and_an_explicit_zone_is_accepted(name):
    with pytest.raises(ValueError):
        KNOWN[name](CLOCK)
    KNOWN[name]("2020-03-10T10:30:00+00:00" if "decision" not in name else "2020-03-10T10:30:00+00:00")


def test_control_a_date_only_effective_works_and_a_clock_effective_with_an_explicit_known_works():
    up.PitUniverse().record("A", "add", "2020-03-10")
    up.PitUniverse().record("A", "add", "2020-03-10 10:30Z", known="2020-03-11T00:00:00Z")


# ------------------------------------------------------------------------------------------------------------------------------ OVER-REFUSAL
@pytest.mark.xfail(strict=True, reason="OVER-REFUSAL: PitUniverse.record / declare_coverage / record_snapshot with a non-midnight effective time that carries an EXPLICIT zone ('...10:30Z', '+05:30', tz-aware Timestamp or datetime) and the "
                   "default known time are refused ('known_time: a naive datetime with a clock time has no zone'): the default known = the effective instant is handed on as a naive UTC Timestamp (the zone was dropped by _t) and the "
                   "round-16 gate then refuses it. Legitimate input refused; three older tests (test_section5_round2_fixes::test_the_accepted_time_forms_still_work[str1|Timestamp1], r15_universe::test_timezone_aware_effective_dates_are_converted_to_utc) are red for this reason and the legacy-policy replacement hides it by switching the gate off")
@pytest.mark.parametrize("value", AWARE_CLOCK, ids=["str_Z", "str_offset", "Timestamp_utc", "datetime_utc"])
@pytest.mark.parametrize("which", ["record", "declare_coverage", "record_snapshot"])
def test_pin_an_effective_time_with_an_explicit_zone_and_the_default_known_time_is_accepted(which, value):
    u = up.PitUniverse()
    {"record": lambda: u.record("A", "add", value), "declare_coverage": lambda: u.declare_coverage(value, "complete"), "record_snapshot": lambda: u.record_snapshot(["A"], value)}[which]()


# ------------------------------------------------------------------------------------------------------------------------------ GATE-GAP
COMPACT = ["202003101030", "20200310103000", "10 Mar 2020 10pm", "2020-03-10 10h"]


@pytest.mark.xfail(strict=True, reason="GATE-GAP: refuse_naive_clock_time only looks for ':' or 'T' in a text, so a zone-less clock written as '202003101030', '20200310103000', '10 Mar 2020 10pm' or '2020-03-10 10h' passes every strict "
                   "boundary and is read as UTC (the same instant as '2020-03-10 10:30', which is refused)")
@pytest.mark.parametrize("text", COMPACT)
@pytest.mark.parametrize("name", sorted(KNOWN))
def test_pin_a_zone_less_clock_without_a_colon_is_refused_at_every_strict_store(name, text):
    with pytest.raises(ValueError):
        KNOWN[name](text)


def _bt_valid(v): dl.BitemporalStore().append("s", "e", v, FAR, 1.0)
def _ft_valid(v): dl.FeatureStore().put("n", "1", "e", v, FAR, 1.0)
def _pit_eff(v): up.PitUniverse().record("A", "add", v, known=FAR)
def _pit_cov_eff(v): up.PitUniverse().declare_coverage(v, "complete", known=FAR)
def _pit_snap_eff(v): up.PitUniverse().record_snapshot(["A"], v, known=FAR)


VALID = {"BitemporalStore.append(valid_time)": _bt_valid, "FeatureStore.put(valid_time)": _ft_valid, "PitUniverse.record(effective)": _pit_eff, "PitUniverse.declare_coverage(effective)": _pit_cov_eff,
         "PitUniverse.record_snapshot(effective)": _pit_snap_eff}


@pytest.mark.xfail(strict=True, reason="GATE-GAP (judgement: the valid-time / effective argument, not the knowledge time): the strict store refuses a zone-less clock as a knowledge time but accepts '2020-03-10 10:30', a naive Timestamp, "
                   "a datetime and a datetime64 as the valid_time / effective instant, read as UTC (the valid time decides which period a value describes and the known >= valid check)")
@pytest.mark.parametrize("kind", ["str", "Timestamp", "datetime", "datetime64"])
@pytest.mark.parametrize("name", sorted(VALID))
def test_pin_a_zone_less_clock_time_is_refused_as_a_valid_time_or_effective_instant(name, kind):
    v = {"str": CLOCK, "Timestamp": pd.Timestamp(CLOCK), "datetime": dt.datetime(2020, 3, 10, 10, 30), "datetime64": np.datetime64("2020-03-10T10:30")}[kind]
    with pytest.raises(ValueError):
        VALID[name](v)


@pytest.mark.xfail(strict=True, reason="GATE-GAP: prospective.commit gates decision_ts / data_cutoff / fit_cutoff / label_start but NOT model_created, which decides the 'model existed before the commitment' criterion of the prospective class: "
                   "model_created='2019-12-31 23:00' (zone-less, any representation) is read as UTC; likewise PipelineRun(decision_time=<zone-less clock>) is accepted")
@pytest.mark.parametrize("which", ["model_created_str", "model_created_Timestamp", "pipeline_decision_time_str", "pipeline_decision_time_Timestamp"])
def test_pin_model_created_and_the_pipeline_decision_time_refuse_a_zone_less_clock(which):
    call = {"model_created_str": lambda: _commit(model_created="2019-12-01 10:30"), "model_created_Timestamp": lambda: _commit(model_created=pd.Timestamp("2019-12-01 10:30")),
            "pipeline_decision_time_str": lambda: pl.PipelineRun("r", CLOCK), "pipeline_decision_time_Timestamp": lambda: pl.PipelineRun("r", pd.Timestamp(CLOCK))}[which]
    with pytest.raises(ValueError):
        call()


@pytest.mark.xfail(strict=True, reason="GATE-GAP: two knowledge-time WRITES are on the exempt list with the reason 'not a knowledge-time WRITE': dataplatform.revisions.RevisionStore.append(known_time, received_at) and research.units.FxRateBook."
                   "add(available_at) accept a zone-less clock time ('2020-03-10 10:30', read as UTC) while BitemporalStore.append refuses it")
@pytest.mark.parametrize("which", ["RevisionStore.append", "FxRateBook.add"])
def test_pin_the_exempt_knowledge_time_writes_refuse_a_zone_less_clock_time(which):
    if which == "RevisionStore.append":
        from src.dataplatform.revisions import RevisionStore
        st = RevisionStore(tempfile.mkdtemp() + "/raw", "simulated", "fundamentals")
        call = lambda: st.append("s", "2020-01-01", CLOCK, 1.0)                                                                         # noqa: E731
    else:
        from src.research import units as un
        call = lambda: un.FxRateBook("USD").add("EUR", "2020-01-01", 1.1, available_at=CLOCK)                                          # noqa: E731
    with pytest.raises(ValueError):
        call()


# ------------------------------------------------------------------------------------------------------------------------------ AMBIGUOUS-BYPASS / WRONG-DATE
AMBIGUOUS_WITH_TIME = ["03-04-2020  10:30", "03.04.2020  10:30Z", "3-4-2020, 10:30", "03-04-2020 at 10:30", "3/4/2020 10pm", "03 04 2020 10pm", "03-04-2020 1030", "03/04/2020\u00a0 10:30"]
ENTRY = {"parse_time": lambda s: tp.parse_time(s), "as_timestamp": lambda s: tp.as_timestamp(s), "as_datetime": lambda s: tp.as_datetime(s), "time_index": lambda s: tp.time_index([s])[0],
         "as_datetime_index": lambda s: tp.as_datetime_index([s])[0]}


@pytest.mark.xfail(strict=True, reason="AMBIGUOUS-BYPASS: the ambiguous-date refusal only matches a date followed by at most ONE blank and an 'hh:mm'; '03-04-2020  10:30' (two blanks), '03.04.2020  10:30Z', '3-4-2020, 10:30', "
                   "'03-04-2020 at 10:30', '3/4/2020 10pm', '03 04 2020 10pm' and '03-04-2020 1030' are read month-first (March 4) by every entry point although '03-04-2020' and '03-04-2020 10:30' are refused")
@pytest.mark.parametrize("text", AMBIGUOUS_WITH_TIME)
@pytest.mark.parametrize("entry", sorted(ENTRY))
def test_pin_an_ambiguous_numeric_date_is_refused_whatever_follows_it(entry, text):
    with pytest.raises(ValueError):
        ENTRY[entry](text)


@pytest.mark.parametrize("entry", sorted(ENTRY))
def test_control_the_plain_ambiguous_date_is_refused_and_an_unambiguous_one_is_read(entry):
    with pytest.raises(ValueError):
        ENTRY[entry]("03-04-2020")
    assert pd.Timestamp(ENTRY[entry]("13-02-2020")).normalize() == pd.Timestamp("2020-02-13")


COMMA = {"12,27,2038": (2038, 12, 27), "06,17,2014": (2014, 6, 17), "2022,01,10": (2022, 1, 10), "1996,08,07": (1996, 8, 7), "2026,05,05 00:00": (2026, 5, 5)}


@pytest.mark.xfail(strict=True, reason="WRONG-DATE: a comma-separated numeric date whose first two fields are not both <= 12, or whose year is first, is silently misread: '12,27,2038' -> 2038-12-01, '06,17,2014' -> 2014-06-01, '2022,01,10' -> "
                   "2022-10-01 (the fixer only refused the both-<=-12 case; pandas drops the field after the comma)")
@pytest.mark.parametrize("text", sorted(COMMA))
@pytest.mark.parametrize("entry", sorted(ENTRY))
def test_pin_a_comma_separated_date_is_refused_or_read_correctly(entry, text):
    y, m, d = COMMA[text]
    try:
        got = ENTRY[entry](text)
    except ValueError:
        return
    assert pd.Timestamp(got).normalize() == pd.Timestamp(y, m, d)


TWO_DIGIT = ["15.05.14", "20/06/17", "17-02-07", "25 01 28"]


@pytest.mark.xfail(strict=True, reason="AMBIGUOUS-BYPASS: a two-digit-year numeric date whose three fields are all valid days or months in two orders ('15.05.14' = 15 May 2014 or 14 May 2015; '20/06/17', '17-02-07') is read "
                   "day-first with a guessed century by every entry point; the ambiguity rule only looks at the first two fields being <= 12")
@pytest.mark.parametrize("text", TWO_DIGIT)
@pytest.mark.parametrize("entry", sorted(ENTRY))
def test_pin_a_two_digit_year_numeric_date_with_two_valid_orders_is_refused(entry, text):
    with pytest.raises(ValueError):
        ENTRY[entry](text)


@pytest.mark.xfail(strict=True, reason="ENTRY-POINT-DISAGREEMENT: 'OCTOBER 12, 2023 10:30+01:00' and '28th oct 2017 10:30+01:00' are 09:30 UTC at parse_time / as_timestamp but as_datetime and time_index return 00:30+01:00 / 23:30 UTC "
                   "of the PREVIOUS day (pd.to_datetime and pd.Timestamp read the text differently): the same text is a different instant, and a different date, depending on the entry point")
@pytest.mark.parametrize("text", ["OCTOBER 12, 2023 10:30+01:00", "28th oct 2017 10:30+01:00", "Sunday 18 OCTOBER 2031 10:30+01:00"])
def test_pin_every_parse_entry_point_reads_the_same_text_as_the_same_instant(text):
    def utc(v):
        v = pd.Timestamp(v)
        return v.tz_convert("UTC").tz_localize(None) if v.tzinfo is not None else v
    got = {k: utc(f(text)) for k, f in ENTRY.items()}
    assert len(set(got.values())) == 1, got


# ------------------------------------------------------------------------------------------------------------------------------ MECHANISM-WEAK
def _planted_scan(source: str):
    """Run the round-16 mechanism scan (``_functions`` of tests/test_section5_round16_replacements.py) on a temp tree holding one planted module."""
    code = (ROOT / "tests" / "test_section5_round16_replacements.py").read_text(encoding="utf-8")
    code = code[code.index("TIME_PARAMS"):code.index("def test_every_scalar")].replace("Path(__file__).resolve().parents[1]", "ROOT")
    tmp = Path(tempfile.mkdtemp())
    for pkg in ("src/research", "src/dataplatform", "src/marketdata", "src/ml", "src/fundamentals"):
        (tmp / pkg).mkdir(parents=True)
    (tmp / "src/ml/prospective.py").write_text("", encoding="utf-8")
    (tmp / "src/fundamentals/pit.py").write_text("", encoding="utf-8")
    (tmp / "src/research/planted.py").write_text(textwrap.dedent(source), encoding="utf-8")
    ns: dict = {}
    exec("import re\nfrom pathlib import Path\nROOT = Path(%r)\n" % str(tmp) + code, ns)                                              # noqa: S102
    return {k: (names, gated) for k, names, gated in ns["_functions"]()}


@pytest.mark.xfail(strict=True, reason="MECHANISM-WEAK: a function counts as 'on the gate path' when its source TEXT contains '_stamp(', 'strict_', 'time_fields' or 'store.append': a function that only mentions 'strict_' in a comment, or "
                   "parses with the naive-UTC primitive '_stamp(' and stores the result, is treated as gated and needs no exempt-list entry")
@pytest.mark.parametrize("name,body", [("by_comment", "def by_comment(known_at):\n    # strict_ gate to be added\n    return known_at\n"),
                                       ("by_stamp", "def by_stamp(store, known_at):\n    k = _stamp(known_at)\n    return k\n"),
                                       ("by_string", "def by_string(known_at):\n    note = 'store.append'\n    return known_at\n")])
def test_pin_the_mechanism_test_does_not_count_a_mention_as_a_gate(name, body):
    found = _planted_scan(body)
    key = f"src/research/planted.py:{name}"
    assert key in found and found[key][1] is False, found


@pytest.mark.xfail(strict=True, reason="MECHANISM-WEAK: the time-name pattern lists 16 names; a NEW public function with a time-named parameter outside it (created_at, timestamp, known_ts, event_time, effective_date, decision_time, valid_time, "
                   "model_created, fit_cutoff, label_start) is not scanned at all, so it needs neither the gate nor an exempt-list entry")
@pytest.mark.parametrize("param", ["created_at", "timestamp", "known_ts", "event_time", "effective_date", "decision_time", "valid_time", "model_created", "fit_cutoff", "label_start"])
def test_pin_the_mechanism_test_scans_other_time_named_parameters(param):
    found = _planted_scan(f"def writer(store, {param}):\n    return store.put({param})\n")
    assert "src/research/planted.py:writer" in found, found


@pytest.mark.xfail(strict=True, reason="MECHANISM-WEAK: the 45 exempt-list entries all carry the SAME generic reason text ('reads the instant through the shared naive-UTC primitive ... not a knowledge-time WRITE') although at least "
                   "RevisionStore.append, append_many and FxRateBook.add ARE knowledge-time writes; a per-entry justification is not recorded")
def test_pin_every_exempt_entry_carries_its_own_justification():
    reasons = []
    for ln in (ROOT / "tests" / "strict_time_gate_exempt.txt").read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            reasons.append(re.sub(r"\(.*\)$", "", ln.split(" | ", 1)[1]).strip())
    assert len(set(reasons)) > len(reasons) // 2, f"{len(reasons)} entries, {len(set(reasons))} distinct reason(s)"


# ------------------------------------------------------------------------------------------------------------------------------ count-guard audit
def _audit_flags(body: str) -> bool:
    spec = importlib.util.spec_from_file_location("cga_r17", ROOT / "scripts" / "count_guard_audit.py")
    cga = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cga)
    d = Path(tempfile.mkdtemp())
    (d / "src").mkdir()
    (d / "src" / "m.py").write_text(body, encoding="utf-8")
    return any(r["reaches_sink"] and r["guard"] == "none" for r in cga.audit(d))


AUDIT_R17 = {
    "W1_for_loop_over_a_lags_parameter": ("def f(x, lags=(1, 2, 3)):\n    out = []\n    for l in lags:\n        out.append(x.shift(l))\n    return out\n", "an iterable of lags reaches shift through the loop variable: lags=(-1,) shifts the wrong way"),
    "W2_dict_comprehension_over_lags": ("def f(x, lags=(1, 2, 3)):\n    return {l: x.shift(l) for l in lags}\n", "the same through a comprehension variable"),
    "V35_comprehension_over_one_element_list": ("def f(x, lag=1):\n    return [x.shift(i) for i in [lag]]\n", "the parameter reaches shift through a comprehension variable"),
    "W3_min_with_an_upper_bound_is_not_a_guard": ("def f(x, lag=1):\n    return x.shift(min(lag, 10))\n", "min(lag, 10) keeps a negative lag: it is classified 'clamp' (accepted) although only max/abs drop the sign"),
    "V57_nested_public_def_inside_a_public_function": ("def outer(x):\n    def inner(lag=1):\n        return x.shift(lag)\n    return inner\n", "a public closure returned to the caller is never audited"),
}


@pytest.mark.xfail(strict=True, reason="AUDIT-MISS: the count/direction audit does not flag the planted unguarded parameter (see the per-case why)")
@pytest.mark.parametrize("name", sorted(AUDIT_R17))
def test_pin_the_audit_flags_this_round_17_evasion(name):
    body, why = AUDIT_R17[name]
    assert _audit_flags(body), why


@pytest.mark.parametrize("body", ["def f(x, lag=1):\n    if lag < 0:\n        raise ValueError('l')\n    return x.shift(lag)\n", "def f(x, lag=1):\n    return x.shift(max(lag, 0))\n"])
def test_control_a_guarded_or_sign_clamped_lag_is_not_flagged_as_unguarded(body):
    assert not _audit_flags(body)


@pytest.mark.xfail(strict=True, reason="RATCHET-RED-AT-TIP: at the merged tip 05b99ad tests/test_count_guard_audit.py::test_the_count_ledger_only_shrinks FAILS: src/forecast/protocol.py:samples_from_quantiles:n is an unguarded count "
                   "(np.arange(int(n)) runs before the 'int(n) < 2' check) that is in no ledger tier; the round-16 fixer did not run the ratchet after merging the tip's forecast code")
def test_pin_the_count_ledger_ratchet_is_green_at_the_tip():
    spec = importlib.util.spec_from_file_location("cga_r17b", ROOT / "scripts" / "count_guard_audit.py")
    cga = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cga)
    now = set(cga.unguarded(cga.audit(), "count"))
    ledger = set()
    for name in ("count_guard_count_ledger.txt", "count_guard_count_ledger_detected.txt"):
        ledger |= {ln.strip() for ln in (ROOT / "tests" / name).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
    assert not now - ledger, sorted(now - ledger)


# ------------------------------------------------------------------------------------------------------------------------------ blind harness, packages not probed before (round 17)
# tests/verify_r14_blind_harness.py driver over src/forecast, src/research, src/dataplatform, src/validation, src/probability, src/econometrics (430 callables, 323 probed parameters).
def _data(n=120, k=4):
    rng = np.random.default_rng(2)
    return pd.DataFrame(rng.normal(size=(n, k)), columns=list("ABCD")[:k], index=pd.bdate_range("2020-01-01", periods=n))


@pytest.mark.xfail(strict=True, reason="BLIND-NEGATIVE-HORIZON: a negative horizon is accepted and returns garbage instead of a domain error: simulate_gbm(horizon=-1) returns NaN paths, expected_max_drawdown(horizon=-1) returns NaN, "
                   "brownian_max_drawdown_probability(horizon=-1) returns 0.0 (a probability computed for a negative time)")
@pytest.mark.parametrize("which", ["simulate_gbm", "expected_max_drawdown", "brownian_max_drawdown_probability"])
def test_pin_a_negative_horizon_is_refused_not_simulated(which):
    from src.probability import montecarlo as mc, ruin
    call = {"simulate_gbm": lambda: mc.simulate_gbm(100, 0.05, 0.2, -1, 10, 5), "expected_max_drawdown": lambda: ruin.expected_max_drawdown(0.05, 0.2, -1, n_sim=200, steps=50),
            "brownian_max_drawdown_probability": lambda: ruin.brownian_max_drawdown_probability(0.05, 0.2, 0.2, -1, n_sim=200, steps=50)}[which]
    with pytest.raises(ValueError):
        call()


@pytest.mark.xfail(strict=True, reason="BLIND-NEGATIVE-COUNT: cpcv.group_bounds(n=-1, n_groups=2) returns the bounds [0, 0, -1]; robustness.multiple_testing_penalty accepts n_trials=-1 and n_obs=-1 and returns a deflated-Sharpe probability "
                   "(a negative number of trials or observations is not a count)")
@pytest.mark.parametrize("which", ["group_bounds_n", "mtp_n_trials", "mtp_n_obs"])
def test_pin_a_negative_count_is_refused_by_the_validation_helpers(which):
    from src.validation import cpcv, robustness as rb
    call = {"group_bounds_n": lambda: cpcv.group_bounds(-1, 2), "mtp_n_trials": lambda: rb.multiple_testing_penalty(1.0, -1, 252), "mtp_n_obs": lambda: rb.multiple_testing_penalty(1.0, 10, -1)}[which]
    with pytest.raises(ValueError):
        call()


@pytest.mark.xfail(strict=True, reason="BLIND-RAW-CRASH: a boundary count raises a raw KeyError / ZeroDivisionError / OverflowError / IndexError instead of the module's domain error: bai_ng_criteria(k_max=0 or -1) KeyError 'k'; "
                   "select_var_order(max_lag=0) KeyError 'p' and (max_lag=2**70) ZeroDivisionError; samples_from_mean_variance(n=inf) OverflowError; gkx_panel(n_chars=1) IndexError")
@pytest.mark.parametrize("which", ["bai_ng_0", "bai_ng_neg", "var_order_0", "var_order_huge", "samples_inf", "gkx_one_char"])
def test_pin_a_boundary_count_gives_a_domain_error_not_a_raw_exception(which):
    from src.econometrics import factor, var
    from src.forecast import protocol
    from src.validation import replication
    d = _data()
    call = {"bai_ng_0": lambda: factor.bai_ng_criteria(d, k_max=0), "bai_ng_neg": lambda: factor.bai_ng_criteria(d, k_max=-1), "var_order_0": lambda: var.select_var_order(d, max_lag=0),
            "var_order_huge": lambda: var.select_var_order(d, max_lag=2 ** 70), "samples_inf": lambda: protocol.samples_from_mean_variance(0.0, 1.0, n=float("inf")),
            "gkx_one_char": lambda: replication.gkx_panel(n_stocks=50, n_months=24, n_chars=1)}[which]
    try:
        call()
    except ValueError:
        return
    except Exception as exc:                                                                                          # noqa: BLE001
        pytest.fail(f"raw {type(exc).__name__}: {exc}")


@pytest.mark.xfail(strict=True, reason="BLIND-HANG: an astronomically large count is not bounded and the call does not return (bai_ng_criteria(k_max=2**70), fit_dynamic_factor(n_factors=2**70), johansen(k_ar_diff=2**70)); a domain error "
                   "or an upper bound is expected")
@pytest.mark.parametrize("which", ["bai_ng", "dynamic_factor", "johansen"])
def test_pin_an_absurdly_large_count_is_refused_not_hung(which):
    import signal

    from src.econometrics import factor, var

    def boom(*a):
        raise TimeoutError("hang")
    d = _data()
    call = {"bai_ng": lambda: factor.bai_ng_criteria(d, k_max=2 ** 70), "dynamic_factor": lambda: factor.fit_dynamic_factor(d, n_factors=2 ** 70), "johansen": lambda: var.johansen(d, k_ar_diff=2 ** 70)}[which]
    old = signal.signal(signal.SIGALRM, boom)
    signal.alarm(4)
    try:
        with pytest.raises((ValueError, OverflowError, MemoryError)):
            call()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
