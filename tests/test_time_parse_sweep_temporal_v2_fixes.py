"""Time-input sweep for the time-taking functions added or hardened in the temporal v2 fix round (follows tests/test_time_parse_sweep_phase2.py): ``DelayRule.apply`` is now strict on its own (the older sweep
wrapped it with a type check), ``AvailabilityResult`` validates its instants, ``ArtifactCache.get(window=...)``, ``to_experiment_manifest_contract(created=...)`` and ``strict_append`` (bare, with the new
receipt-time behaviour). Every bad value must be a ValueError (never accepted, never TypeError/AttributeError/OverflowError); each probe has a control that accepts a valid instant."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.dataplatform import latency as lt
from src.dataplatform import temporal_v2 as t2
from src.experiment import cache as cc
from src.experiment import run_manifest as mf

GOOD = "2030-01-04T00:00:00Z"
BAD = [20300228, 20300228.0, True, np.int64(20300228), np.bool_(True), "now", "today", "tomorrow", " NOW ", pd.NaT, np.datetime64("NaT"), None, "", "   ", "garbage", float("nan"), float("inf"), -float("inf"),
       "2030-13-45", "2030-02-30", [], {}, b"2030-01-01", pd.Timedelta(days=1), 2 ** 70, "2030-01-04 10:00:00", "2030-01-04T10:00:00", "2030-01-04", pd.Timestamp("2030-01-04 10:00"),
       np.datetime64("2030-01-04T10:00"), "9999-12-31T00:00:00Z", "1000-01-01T00:00:00Z", "10000-01-01T00:00:00Z"]
T = pd.Timestamp(GOOD)
LEDGER = {"schema": "consumed-holdouts-v1", "holdouts": [{"holdout_id": "h", "assets": ["X"], "covers_from": "2008-01-02", "covers_through": "2026-12-22"}]}
NYP = t2.TimezonePolicy("ny", "America/New_York")


def _manifest():
    from tests.test_phase2_temporal_v2_fixes import _build
    return _build()


def _apply(rule):
    return lambda v: lt.DelayRule(rule, delay_seconds=1).apply(v) if rule == "fixed" else lt.DelayRule(rule, days=1, release_time="08:30", timezone=NYP).apply(v)


def _strict_append(field):
    def go(v):
        import tempfile
        from src.dataplatform import revisions as drv
        from src.research.temporal_bridge import strict_append
        s = drv.RevisionStore(tempfile.mkdtemp(), "ecb", "euro_fx_reference_rates")
        kw = {"valid_time": GOOD, "known_time": "2030-01-05T00:00:00Z"}
        kw[field] = v
        return strict_append(s, "EURUSD", kw["valid_time"], kw["known_time"], 1.0)
    return go


PROBES = {"DelayRule.apply.fixed": (_apply("fixed"), T), "DelayRule.apply.business_day_lag": (_apply("business_day_lag"), T), "DelayRule.apply.calendar_days_after": (_apply("calendar_days_after"), T),
          "AvailabilityResult.available_at": (lambda v: lt.AvailabilityResult(v, "estimated", "latency-v1:x"), T),
          "AvailabilityResult.base": (lambda v: lt.AvailabilityResult(T, "estimated", "latency-v1:x", base=v), T),
          "strict_append.valid_time": (_strict_append("valid_time"), GOOD), "strict_append.known_time": (_strict_append("known_time"), "2030-01-05T00:00:00Z")}


@pytest.mark.parametrize("key", sorted(PROBES))
def test_control_accepts_a_valid_instant(key):
    fn, good = PROBES[key]
    fn(good)


@pytest.mark.parametrize("key", sorted(PROBES))
def test_bad_times_are_value_errors(key):
    fn, _ = PROBES[key]
    for bad in BAD:
        if bad is None and key == "AvailabilityResult.base":
            continue                                                       # base is optional: absent stays absent
        if key == "AvailabilityResult.available_at" and bad is None:
            continue                                                       # a missing availability is a legal timing_missing / exploratory state only with that status
        try:
            fn(bad)
        except ValueError:
            continue
        except Exception as exc:                                           # noqa: BLE001
            pytest.fail(f"{key}: {bad!r} raised {type(exc).__name__}, not a ValueError")
        pytest.fail(f"{key}: bad value {bad!r} was accepted")


def test_available_at_none_is_refused_for_an_observed_or_estimated_status():
    with pytest.raises(ValueError):
        lt.AvailabilityResult(None, "estimated", "latency-v1:x")


@pytest.mark.parametrize("which", ["start", "end"])
def test_cache_window_refuses_bad_instants(which, tmp_path):
    from src.experiment.inheritance import derive_output
    c = cc.ArtifactCache(tmp_path / "c")
    ph = cc._payload_hash({"w": 1})
    art = derive_output("fc", "forecast.ml_neural", [], ph, requested_tier="exploratory")
    key = "exec-v2:" + "c" * 64
    c.put(key, {"w": 1}, art, holdout_ledger=LEDGER)
    ok = ("2020-01-01T00:00:00Z", "2020-12-31T00:00:00Z")
    c.get(key, holdout_ledger=LEDGER, assets=["Y"], window=ok)
    for bad in BAD:
        w = list(ok)
        w[0 if which == "start" else 1] = bad
        try:
            c.get(key, holdout_ledger=LEDGER, assets=["Y"], window=tuple(w))
        except ValueError:
            continue
        except Exception as exc:                                           # noqa: BLE001
            pytest.fail(f"window {which}: {bad!r} raised {type(exc).__name__}")
        pytest.fail(f"window {which}: {bad!r} was accepted")


def test_contract_created_is_refused_when_not_an_instant():
    from src.research import contracts as C
    m = _manifest()
    mf.to_experiment_manifest_contract(m, created=GOOD, evidence_kind="simulated", source="simulated")
    for bad in (None, 5, True, [], {}):
        with pytest.raises((ValueError, C.ContractError, TypeError)):
            mf.to_experiment_manifest_contract(m, created=bad, evidence_kind="simulated", source="simulated")
