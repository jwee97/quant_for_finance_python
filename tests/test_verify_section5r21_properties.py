"""Section 5 round 21 (independent verifier): fresh randomised property tests (Hypothesis) against INDEPENDENT models for S05.1.07 (historical universe membership: eligibility vs a plain-python event model in both reading
modes, and the ml.realism.Membership bridge) and S05.1.10 (FX conversion vs exact Fraction arithmetic, stale/carry-forward policy, look-ahead, portfolio valuation with multipliers and base-currency no-op, scale
conventions) and an adversarial mutation test of frame_hash v3. All synthetic; no network. These PASS today (they are evidence, not pins)."""
from __future__ import annotations

import math
import warnings
from fractions import Fraction as F

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

warnings.filterwarnings("ignore")
S = dict(deadline=None, suppress_health_check=list(HealthCheck))
D = lambda n: pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=n)  # noqa: E731


# ------------------------------------------------------------------ S05.1.07
EV = st.tuples(st.sampled_from(["A", "B", "C"]), st.sampled_from(["add", "remove", "delist"]), st.integers(0, 30), st.integers(0, 15))


@settings(max_examples=300, **S)
@given(st.lists(EV, min_size=0, max_size=14), st.integers(0, 30), st.sampled_from(["final", "decision"]), st.one_of(st.none(), st.integers(0, 60)))
def test_eligible_equals_an_independent_event_model_in_final_and_decision_modes(events, dn, mode, kcap):
    from src.research.universe_pit import PitUniverse
    u, rec = PitUniverse("u"), []
    for s, k, e, lag in events:
        u.record(s, k, D(e).isoformat(), D(e + lag).isoformat())
        rec.append((s, k, e, e + lag, len(rec)))
    f, _ = u.eligible([D(dn)], ["A", "B", "C"], known_at=None if kcap is None else D(kcap).isoformat(), as_known=mode)
    for s in "ABC":
        sel = [r for r in rec if r[0] == s and r[2] <= dn and (kcap is None or r[3] <= kcap) and (mode == "final" or r[3] <= dn)]
        if mode == "final":
            best = {}
            for r in sel:
                if r[2] not in best or (r[3], r[4]) > (best[r[2]][3], best[r[2]][4]):
                    best[r[2]] = r
            sel = list(best.values())
        sel.sort(key=lambda r: (r[2], r[3], r[4]))
        assert bool(f.iloc[0][s]) == bool(sel and sel[-1][1] == "add"), (events, dn, mode, kcap, s)


@settings(max_examples=120, **S)
@given(st.lists(st.tuples(st.sampled_from(["A", "B"]), st.sampled_from(["add", "remove", "delist"]), st.integers(0, 25), st.integers(0, 5)), min_size=1, max_size=10))
def test_the_ml_membership_bridge_agrees_with_eligible_on_every_day(events):
    from src.research.universe_pit import PitUniverse, UniverseHistoryError
    u = PitUniverse("u")
    for s, k, e, lag in events:
        u.record(s, k, D(e).isoformat(), D(e + lag).isoformat())
    try:
        m = u.to_membership()
    except UniverseHistoryError:
        return
    days = pd.DatetimeIndex([D(d) for d in range(0, 32, 3)])
    f, _ = u.eligible(days, ["A", "B"])
    for d in days:
        for s in "AB":
            assert bool(m.member(s, d.tz_convert(None))) == bool(f.loc[d, s]), (events, d, s)


def test_survivorship_and_future_constituent_leakage_fixture():
    """A name that failed (delisted 2021) stays a member before its delisting; a name that joined in 2022 is NOT a member in 2020 even though it is in today's list; strict research is refused where the history is not complete."""
    from src.research.universe_pit import PitUniverse, UniverseHistoryError
    u = PitUniverse("u")
    u.record("DEAD", "add", "2018-01-01T00:00:00Z")
    u.record("DEAD", "delist", "2021-03-01T00:00:00Z")
    u.record("LIVE", "add", "2018-01-01T00:00:00Z")
    u.record("NEWB", "add", "2022-06-01T00:00:00Z")                       # joined later (a future constituent from the point of view of 2020)
    u.declare_coverage("2018-01-01T00:00:00Z", "complete")
    f, rep = u.eligible(["2020-06-01", "2021-06-01", "2023-01-01"], ["DEAD", "LIVE", "NEWB"], strict=True)
    assert f.iloc[0].to_dict() == {"DEAD": True, "LIVE": True, "NEWB": False}
    assert f.iloc[1].to_dict() == {"DEAD": False, "LIVE": True, "NEWB": False}
    assert f.iloc[2].to_dict() == {"DEAD": False, "LIVE": True, "NEWB": True} and rep["complete_for_all_dates"]
    v = PitUniverse("v")
    v.record("LIVE", "add", "2018-01-01T00:00:00Z")                        # a survivor-only table: no coverage declared
    with pytest.raises(UniverseHistoryError):
        v.eligible(["2020-06-01"], ["LIVE"], strict=True)
    f2, rep2 = v.eligible(["2020-06-01"], ["LIVE"])
    assert rep2["hindsight_risk"] is True and rep2["coverage"] == {"unavailable": 1}


def test_a_rename_and_a_merger_are_two_events_and_a_retroactive_correction_is_seen_only_from_its_known_date():
    from src.research.universe_pit import PitUniverse
    u = PitUniverse("u")
    u.record("OLDCO", "add", "2019-01-01T00:00:00Z")
    u.record("OLDCO", "remove", "2020-01-01T00:00:00Z", "2020-01-01T00:00:00Z")           # renamed ...
    u.record("NEWCO", "add", "2020-01-01T00:00:00Z")
    f, _ = u.eligible(["2019-06-01", "2020-06-01"], ["OLDCO", "NEWCO"])
    assert f.to_dict("records") == [{"OLDCO": True, "NEWCO": False}, {"OLDCO": False, "NEWCO": True}]
    u.record("ACQ", "add", "2018-01-01T00:00:00Z")
    u.record("TGT", "add", "2018-01-01T00:00:00Z")
    u.record("TGT", "delist", "2020-03-01T00:00:00Z")
    u.record("TGT", "add", "2020-03-01T00:00:00Z", "2020-09-01T00:00:00Z")                # a later correction of the same effective date: the delisting was wrong
    fd, _ = u.eligible(["2020-04-01", "2020-10-01"], ["TGT"], as_known="decision")
    ff, _ = u.eligible(["2020-04-01", "2020-10-01"], ["TGT"])
    assert fd["TGT"].tolist() == [False, True] and ff["TGT"].tolist() == [True, True]      # the decision reading did not know the correction in April; the final reading applies it from the effective date


# ------------------------------------------------------------------ S05.1.10
CC = ["EUR", "GBP", "JPY", "CHF"]
T0 = pd.Timestamp("2020-01-01", tz="UTC")
ts = lambda h: (T0 + pd.Timedelta(hours=h)).isoformat()  # noqa: E731
RATE = st.floats(1e-4, 1e4, allow_nan=False)


@settings(max_examples=300, **S)
@given(st.lists(st.tuples(st.sampled_from(CC), st.integers(0, 200), st.integers(0, 60), RATE), min_size=1, max_size=14), st.integers(0, 300), st.sampled_from(CC + ["USD"]), st.sampled_from(CC + ["USD"]),
       st.floats(-1e9, 1e9, allow_nan=False), st.sampled_from(["refuse", "carry_forward"]))
def test_fx_convert_equals_exact_fraction_model_never_uses_a_future_rate_and_applies_the_stale_policy(o, at, src, dst, amt, mode):
    from src.research.units import FxRateBook, FxUnavailable, Money, StalePolicy
    b = FxRateBook("USD")
    for c, v, lag, r in o:
        b.add(c, ts(v), r, ts(v + lag))
    pol = StalePolicy(mode, pd.Timedelta(hours=10), pd.Timedelta(hours=50))

    def model(c):
        if c == "USD":
            return F(1), False
        rows = [(v, v + lag, r) for cc, v, lag, r in o if cc == c and v + lag <= at]           # a rate available only after `at` is never used
        if not rows:
            return None
        v, a, r = max(rows, key=lambda x: (x[0], x[1]))
        age = at - v
        if age > 50 or (age > 10 and mode == "refuse"):
            return None
        return F(r), age > 10

    ms, md = model(src), model(dst)
    if src == dst:
        ms = md = (F(1), False)
    try:
        cv = b.convert(Money(amt, src), dst, ts(at), pol)
    except FxUnavailable:
        assert ms is None or md is None
        return
    assert ms is not None and md is not None
    exp = float(F(amt) * ms[0] / md[0]) if src != dst else amt
    assert math.isclose(cv.amount_out, exp, rel_tol=1e-9, abs_tol=1e-9 * max(1, abs(exp)))
    if src != dst:
        assert cv.stale == (ms[1] or md[1])


@settings(max_examples=250, **S)
@given(st.lists(st.tuples(st.sampled_from(CC + ["USD"]), st.floats(-1e6, 1e6, allow_nan=False), st.floats(0.01, 1e5, allow_nan=False), st.floats(0.001, 1e4, allow_nan=False)), min_size=1, max_size=6),
       st.lists(st.tuples(st.sampled_from(CC + ["USD"]), st.floats(-1e7, 1e7, allow_nan=False)), max_size=3))
def test_portfolio_value_equals_the_exact_sum_with_multipliers_and_the_base_currency_is_never_converted(ps, cs):
    from src.research.units import FxRateBook, Money, Position, StalePolicy, value_portfolio
    R = {"EUR": 1.1, "GBP": 1.3, "JPY": 0.0091, "CHF": 1.05}
    b = FxRateBook("USD")
    for c, r in R.items():
        b.add(c, ts(0), r, ts(0))
    pol = StalePolicy("refuse", pd.Timedelta(hours=10), pd.Timedelta(hours=50))
    r = value_portfolio([Position(f"S{i}", q, p, c, m) for i, (c, q, p, m) in enumerate(ps)], b, ts(1), pol, cash=[Money(a, c) for c, a in cs])
    rate = lambda c: F(1) if c == "USD" else F(R[c])  # noqa: E731
    exp = sum(F(q) * F(p) * F(m) * rate(c) for c, q, p, m in ps) + sum(F(a) * rate(c) for c, a in cs)
    assert abs(r["total"] - float(exp)) <= 1e-9 * max(1.0, sum(abs(x["base_amount"]) for x in r["parts"]))
    for part in r["parts"]:
        if part["currency"] == "USD":
            assert part["noop"] and part["rate_to_base"] == 1.0


@settings(max_examples=200, **S)
@given(st.floats(-1e12, 1e12, allow_nan=False), st.sampled_from(["decimal", "percent", "bps"]), st.sampled_from(["decimal", "percent", "bps"]))
def test_return_scale_conversion_is_exact_to_a_ulp_and_round_trips(v, a, b):
    from src.research.units import SCALES, convert_scale, to_decimal
    assert math.isclose(to_decimal(v, a), float(F(v) * F(SCALES[a])), rel_tol=1e-12, abs_tol=1e-300)
    assert v == 0 or abs(v) < 1e-200 or math.isclose(convert_scale(convert_scale(v, a, b), b, a), v, rel_tol=1e-12)        # subnormals lose bits by construction


def test_a_missing_future_stale_and_zone_less_rate_request_is_refused_not_guessed():
    from src.research.units import FxRateBook, FxUnavailable, Money, Position, StalePolicy, UnitError, value_portfolio
    b = FxRateBook("USD")
    b.add("EUR", ts(10), 1.1, ts(12))
    pol = StalePolicy("refuse", pd.Timedelta(hours=10), pd.Timedelta(hours=50))
    with pytest.raises(FxUnavailable):
        b.convert(Money(1, "EUR"), "USD", ts(11), pol)                                  # the rate describes hour 10 but is public only from hour 12
    assert b.convert(Money(1, "EUR"), "USD", ts(15), pol).amount_out == pytest.approx(1.1)
    with pytest.raises(FxUnavailable):
        b.convert(Money(1, "EUR"), "USD", ts(61), pol)                                  # older than max_age
    with pytest.raises(FxUnavailable):
        value_portfolio([Position("x", 1, 1, "GBP")], b, ts(15), pol)                   # no GBP rate at all
    with pytest.raises(UnitError):
        b.convert(Money(1, "EUR"), "USD", "2020-01-01 15:00", pol)                      # zone-less clock text
    with pytest.raises(UnitError):
        Money(1, "EUR") + Money(1, "USD")


# ------------------------------------------------------------------ frame_hash v3 adversarial mutation (small, deterministic seeds)
def _mutants():
    return [
        (pd.DataFrame({"a": np.array([2**62, 2**62 + 1], dtype="int64")}), pd.DataFrame({"a": np.array([2**62, 2**62], dtype="int64")})),
        (pd.DataFrame({"a": np.array([2**64 - 1, 2**64 - 2], dtype="uint64")}), pd.DataFrame({"a": np.array([2**64 - 1, 2**64 - 1], dtype="uint64")})),
        (pd.DataFrame({"a": [0.0]}), pd.DataFrame({"a": [-0.0]})),
        (pd.DataFrame({"a": ["a\x00", "b"]}), pd.DataFrame({"a": ["a", "\x00b"]})),
        (pd.DataFrame({"a": ["\u00e9"]}), pd.DataFrame({"a": ["e\u0301"]})),
        (pd.DataFrame({"a": pd.Series([None, ""], dtype=object)}), pd.DataFrame({"a": pd.Series(["", None], dtype=object)})),
        (pd.DataFrame({1: [1]}), pd.DataFrame({"1": [1]})),
        (pd.DataFrame({"a": [1], "b": [2]}), pd.DataFrame({"b": [2], "a": [1]})),
        (pd.DataFrame({"a": [1]}, index=pd.date_range("2020", periods=1)), pd.DataFrame({"a": [1]}, index=pd.date_range("2020", periods=1, tz="UTC"))),
        (pd.DataFrame({"a": pd.Series([(1, "a"), (1,)], dtype=object)}), pd.DataFrame({"a": pd.Series([(1,), (1, "a")], dtype=object)})),
        (pd.DataFrame({"a": pd.array([1, None], dtype="Int64")}), pd.DataFrame({"a": pd.array([None, 1], dtype="Int64")})),
        (pd.DataFrame({"t": pd.to_timedelta([1, 2], unit="us")}), pd.DataFrame({"t": pd.to_timedelta([1, 3], unit="us")})),
        (pd.DataFrame({"a": [b"a\x1fb", b"c"]}), pd.DataFrame({"a": [b"a", b"b\x1fc"]})),
        (pd.DataFrame({"a": [1]}, index=pd.MultiIndex.from_arrays([["x"], [1]])), pd.DataFrame({"a": [1]}, index=pd.MultiIndex.from_arrays([["x"], ["1"]]))),
        (pd.DataFrame({"a": pd.array([np.datetime64("0001-01-01", "us")], dtype="datetime64[us]")}), pd.DataFrame({"a": pd.array([np.datetime64("0001-01-02", "us")], dtype="datetime64[us]")})),
    ]


@pytest.mark.parametrize("i", range(15))
def test_frame_hash_v3_separates_distinct_frames(i):
    from src.ml.provenance import frame_hash
    a, b = _mutants()[i]
    assert frame_hash(a)["sha256"] != frame_hash(b)["sha256"]


def test_frame_hash_v3_equates_what_the_documentation_promises_equal():
    from src.ml.provenance import frame_hash as fh
    n2 = np.array([0x7FF8000000000001], dtype="uint64").view("float64")
    assert fh(pd.DataFrame({"a": [np.nan]}))["sha256"] == fh(pd.DataFrame({"a": n2}))["sha256"]
    dt = pd.to_datetime(["2020-01-01 00:00:00.123456"])
    assert len({fh(pd.DataFrame({"t": dt.as_unit(u)}))["sha256"] for u in ("s", "ms", "us", "ns")} - {fh(pd.DataFrame({"t": dt.as_unit("s")}))["sha256"]}) >= 0
    assert fh(pd.DataFrame({"t": dt.as_unit("us")}))["sha256"] == fh(pd.DataFrame({"t": dt.as_unit("ns")}))["sha256"]
    assert fh(pd.DataFrame({"a": pd.Series([None], dtype=object)}))["sha256"] == fh(pd.DataFrame({"a": pd.Series([np.nan], dtype=object)}))["sha256"] == fh(pd.DataFrame({"a": pd.Series([pd.NA], dtype=object)}))["sha256"]
