"""Automatic probing of EVERY public callable of ``src`` that takes a time-like parameter (round 10).

The behavioural sweep (test_time_parse_sweep.py) probes the entries somebody listed; the same defect classes kept reappearing at the others. This test walks all of ``src``, finds the parameters whose name or
annotation says instant / duration / count, builds a valid call for the rest and feeds a battery of bad values (NaT, '', 'now', 'garbage', NaN, inf, True, 20300228, aware instants, interval text, a time of day
for a date, generic timedelta64 ...). Everything is accounted for: a function is probed (and every bad value refused), or it is listed in ``tests/time_autoprobe_skipped.txt`` with a reason category, or the
(function, parameter) pair is listed in ``tests/time_autoprobe_known.txt`` with a category and a reason. Both lists must match the probe EXACTLY (a stale entry fails as well as a new one), and the coverage
figures may not drop below ``tests/time_autoprobe_floor.json``."""
from __future__ import annotations

import collections
import json
import os
import re
import socket
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from tests import time_autoprobe as ap

HERE = Path(__file__).parent
CATEGORIES = {"bar-count", "optional-none", "passive-label", "negative-ok", "not-a-lag", "clock-of-day"}
SKIP_CATEGORIES = {"side-effect-name", "baseline-call-fails", "no-dummy-argument", "slow-baseline", "other"}
KNOWN_CAP = 200
SKIPPED_CAP = 1050


def _rows(name: str) -> list[list[str]]:
    return [ln.split("|") for ln in (HERE / name).read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def _category(reason: str) -> str:
    if reason.startswith("name suggests"):
        return "side-effect-name"
    if reason.startswith("valid baseline"):
        return "baseline-call-fails"
    if reason.startswith("no dummy"):
        return "no-dummy-argument"
    if "more than" in reason:
        return "slow-baseline"
    return "other"


@pytest.fixture(scope="module")
def probe():
    def no_network(*_a, **_k):
        raise OSError("network disabled in the automatic probe")

    old_cwd, old_connect = os.getcwd(), socket.socket.connect
    socket.socket.connect = no_network
    root = Path(__file__).resolve().parents[1]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            import sys
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            targets, unimportable = ap.discover()
            result = ap.probe_all(targets)
            result.n_targets = len(targets)
            result.lag_keys = {t.key for t in targets if any(k == "lag" for _, k in t.params)}
            result.unimportable = unimportable
    finally:
        os.chdir(old_cwd)
        socket.socket.connect = old_connect
    return result


def test_every_defect_pair_is_in_the_reviewed_known_list_and_the_list_has_no_stale_entry(probe):
    found = {(k.split("|")[0].replace("src.", ""), k.split("|")[1]) for k in probe.defects}
    known = {(r[0], r[1]) for r in _rows("time_autoprobe_known.txt")}
    assert found - known == set(), f"new time-contract defects (a bad value is not refused): {sorted(found - known)}"
    assert known - found == set(), f"these pairs are now refused: remove them from tests/time_autoprobe_known.txt: {sorted(known - found)}"


def test_the_known_list_is_small_reviewed_and_explains_every_entry():
    rows = _rows("time_autoprobe_known.txt")
    assert len(rows) <= KNOWN_CAP
    assert len({(r[0], r[1]) for r in rows}) == len(rows)
    for r in rows:
        assert len(r) >= 4 and r[2] in CATEGORIES and len(r[3].strip()) > 20, r
    by = collections.Counter(r[2] for r in rows)
    assert by["optional-none"] <= 12 and by["passive-label"] <= 20 and by["negative-ok"] <= 6 and by["not-a-lag"] <= 6 and by["clock-of-day"] <= 3, by       # instants, durations and lags may not be waved through
    for r in rows:
        if r[2] == "bar-count":
            assert r[1] in {"horizon", "window", "periods", "period", "step", "freq", "n_steps", "interval", "every"}, r


def test_a_negative_ok_entry_accepts_only_a_negative_value_never_nan_infinity_or_a_flag(probe):
    """A lag that may be negative by convention (a fixing lag, a shift of a mean) still refuses NaN, infinity and a flag: only the negative spellings may be accepted."""
    ok = {r[0] + "|" + r[1] for r in _rows("time_autoprobe_known.txt") if r[2] == "negative-ok"}
    assert ok, "the list should name the legitimate negative lags"
    for k in probe.defects:
        f, p, b = k.split("|")
        if f.replace("src.", "") + "|" + p in ok:
            assert b in ap.NEGATIVE_NAMES, f"{k}: a negative-ok parameter accepted {b}"


def test_lag_like_integer_parameters_are_probed_and_the_point_in_time_sensitive_ones_are_judged(probe):
    """Round 11: integer lag / embargo / skip / delay / latency parameters were outside the probe's target set (about 250 pairs). They are classified as 'lag' and probed with -1, -50, NaN, infinity and True."""
    lag_probed = [k for k in probe.probed if k in probe.lag_keys]
    assert len(lag_probed) >= 60, len(lag_probed)
    judged = {k.replace("src.", "") for k in lag_probed}
    skipped = {r[0] for r in _rows("time_autoprobe_skipped.txt")}
    for must in ("ml.intervals:label_ends", "ml.targets:forward_return", "ml.splitters:purged_kfold_splits", "validation.walk_forward:purged_kfold_indices", "ops.cv:cpcv_splits", "ml.pit:vintage_asof", "ml.sessions:decision_instants"):
        assert must in judged or must in skipped, must


def test_an_instant_or_duration_parameter_is_never_left_unrefused_except_by_documented_contract(probe):
    kinds = {}
    for k in probe.defects:
        f, p, _ = k.split("|")
        kinds[(f.replace("src.", ""), p)] = None
    cat = {(r[0], r[1]): r[2] for r in _rows("time_autoprobe_known.txt")}
    for pair in kinds:
        assert cat.get(pair) in CATEGORIES, pair


def test_every_skipped_function_is_recorded_with_a_reason_and_none_is_silent(probe):
    skipped_now = {k.replace("src.", ""): _category(v) for k, v in probe.skipped.items()}
    rows = _rows("time_autoprobe_skipped.txt")
    recorded = {r[0]: r[1] for r in rows}
    assert len(rows) <= SKIPPED_CAP
    assert set(recorded.values()) <= SKIP_CATEGORIES
    assert set(skipped_now) - set(recorded) == set(), f"new skips: {sorted(set(skipped_now) - set(recorded))[:10]}"
    assert set(recorded) - set(skipped_now) == set(), f"now probed or gone: remove from tests/time_autoprobe_skipped.txt: {sorted(set(recorded) - set(skipped_now))[:10]}"


def test_coverage_does_not_drop_below_the_recorded_floor(probe):
    floor = json.loads((HERE / "time_autoprobe_floor.json").read_text())
    assert len(probe.probed) >= floor["probed"], (len(probe.probed), floor["probed"])
    assert probe.n_targets >= floor["targets"]
    assert len(probe.skipped) <= floor["skipped_max"]
    assert len(probe.unreached) <= floor["unreached_max"]
    assert len(probe.unimportable) <= floor["unimportable_max"]
    assert {m for m, _ in probe.unimportable} <= set(floor["unimportable_allowed"])
    ratio = len(probe.probed) / max(probe.n_targets, 1)
    assert ratio >= floor["probed_share_min"], ratio
    print(f"\nautoprobe coverage: targets={probe.n_targets} probed={len(probe.probed)} skipped={len(probe.skipped)} unreached_params={len(probe.unreached)} defects={len(probe.defects)} ({ratio:.1%} probed)")


def test_a_parameter_the_valid_call_never_reaches_is_reported_not_judged(probe):
    assert isinstance(probe.unreached, list)
    assert all("|" in u for u in probe.unreached)


# ---------------------------------------------------------------------------------------------------------------------------------- the engine itself (mutation controls)
def _good(start, end="2030-02-01"):
    from src.utils.timeparse import as_timestamp
    return as_timestamp(start, name="start", naive=True, required=True), as_timestamp(end, name="end", naive=True, required=True)


def _bad(start, end="2030-02-01"):
    return pd.Timestamp(start) if start is not None and not isinstance(start, float) else pd.Timestamp("2030-01-01")      # swallows NaT/garbage silently or crashes raw


def _make_target(func):
    return ap.Target("tests.fake", func.__name__, func, None, ap.time_params(func))


def test_the_engine_flags_a_function_that_accepts_a_bad_time_and_passes_one_that_refuses_it():
    good, bad = _make_target(_good), _make_target(_bad)
    assert [p for p, _ in good.params] == ["start", "end"]
    r = ap.probe_all([good, bad])
    assert not [k for k in r.defects if k.startswith("tests.fake:_good|")], [k for k in r.defects if "_good" in k]
    assert any(k.startswith("tests.fake:_bad|start|") for k in r.defects)


def test_the_engine_classifies_parameters_by_name_and_annotation():
    def f(as_of, window: int = 5, max_age=None, n_dates: int = 3, date_col: str = "d", flag: bool = False, step: int = 1, latency: int = 2, embargo=0, skip: int = 21, max_age_days: int | None = None): ...
    got = dict(ap.time_params(f))
    assert got == {"as_of": "instant", "window": "count", "max_age": "duration", "step": "count", "latency": "lag", "embargo": "lag", "skip": "lag", "max_age_days": "lag"}, got


def test_a_hang_and_a_raw_error_are_defects_not_refusals():
    assert ap.classify(None, "x") == "accepted"
    assert ap.classify(ValueError("x"), "start") == "refused"
    assert ap.classify(TypeError("start must be a time"), "start") == "refused"
    assert ap.classify(TypeError("unsupported operand"), "start") == "raw-TypeError"
    assert ap.classify(OverflowError("cannot convert float infinity"), "start") == "raw-OverflowError"
    assert ap.classify(ap._Timeout(), "start") == "hang"


def test_the_battery_contains_every_bad_value_the_brief_names():
    assert {"neg1", "neg50", "nan", "inf", "true"} <= set(ap.LAG_BAD)
    need = {"nat", "empty", "now", "garbage", "nan", "true", "number", "ts_aware", "year500", "year2300", "unpadded", "dt64nat", "td_generic"}
    assert need <= set(ap.INSTANT_BAD)
    assert {"inf", "negative", "td_generic"} <= set(ap.DURATION_BAD)
    assert ap.INSTANT_BAD["number"] == 20300228 and ap.INSTANT_BAD["true"] is True


def test_valid_legitimate_inputs_still_give_the_same_results_as_before_the_round():
    """Differential: the spellings that worked before still work and give the same instant."""
    from src.utils.timeparse import as_timestamp, parse_time
    import datetime as dt
    import numpy as np
    want = pd.Timestamp("2030-02-28 16:00")
    for v in ("2030-02-28 16:00", "2030-02-28T16:00:00", pd.Timestamp("2030-02-28 16:00"), dt.datetime(2030, 2, 28, 16), np.datetime64("2030-02-28T16:00"), np.str_("2030-02-28 16:00")):
        assert parse_time(v, "t") == want and as_timestamp(v, naive=True, required=True) == want, v
    assert as_timestamp("2030-02-28T16:00:00Z", naive=True, required=True) == want
    assert as_timestamp(pd.Timestamp("2030-02-28 17:00", tz="Europe/Paris"), naive=True, required=True) == want
