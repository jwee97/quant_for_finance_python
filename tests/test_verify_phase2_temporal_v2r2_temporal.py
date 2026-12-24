"""INDEPENDENT RE-VERIFICATION round 2 of src/dataplatform/temporal_v2.py, src/research/temporal_bridge.py and the DatasetVersions schema_version (P24.08.01, P24.11.01).

The verifier wrote none of the code and none of the fixes. Controls pass; defects found in round 2 are strict xfail pins (each fails for its stated reason under --runxfail).
Oracle for every DST rule: the standard-library ``zoneinfo`` database, scanned independently of the code under test (a second-resolution bisection over ``datetime.astimezone`` offsets).
Synthetic data only; no network.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.dataplatform import temporal_v2 as tv
from src.dataplatform.temporal import TemporalError

REPO = Path(__file__).resolve().parents[1]
BASE = "ed7136e"
UTC = timezone.utc


# ------------------------------------------------------------------------------------------------------------------ an independent oracle for the tz database
def transitions(zone: str, year0: int, year1: int) -> list:
    """``[(T_utc_datetime, offset_before, offset_after)]``: every UTC offset change of ``zone`` in ``[year0, year1)``, T to the SECOND (stdlib only, scanned in 5-minute steps then bisected)."""
    z = ZoneInfo(zone)
    t, end = datetime(year0, 1, 1, tzinfo=UTC), datetime(year1, 1, 1, tzinfo=UTC)
    prev = t.astimezone(z).utcoffset()
    out = []
    while t < end:
        n = t + timedelta(minutes=5)
        o = n.astimezone(z).utcoffset()
        if o != prev:
            lo, hi = t, n
            while (hi - lo).total_seconds() > 1:
                mid = lo + (hi - lo) / 2
                mid = mid.replace(microsecond=0)
                if mid == lo:
                    break
                if mid.astimezone(z).utcoffset() == prev:
                    lo = mid
                else:
                    hi = mid
            out.append((hi, prev, o))
            prev = o
        t = n
    return out


# (zone, year0, year1): eight zones incl. a skipped calendar day, a 30-minute and a 45-minute shift, a 2-hour gap, historical DST (Brazil), Ramadan suspension (Morocco)
ZONES = [("Pacific/Apia", 2011, 2012), ("Australia/Lord_Howe", 2024, 2025), ("Europe/London", 2024, 2025), ("America/New_York", 2024, 2025), ("America/Sao_Paulo", 2018, 2019),
         ("Africa/Casablanca", 2024, 2025), ("Pacific/Chatham", 2024, 2025), ("Antarctica/Troll", 2024, 2025)]
CASES = [(z, a, b, T, o1, o2) for z, a, b in ZONES for (T, o1, o2) in transitions(z, a, b)]
GAPS = [c for c in CASES if c[5] > c[4]]
FOLDS = [c for c in CASES if c[5] < c[4]]


def _id(c):
    return f"{c[0]}@{c[3]:%Y-%m-%dT%H:%MZ}"


def test_the_oracle_found_the_expected_transitions():
    names = {c[0] for c in GAPS}
    assert names == {z for z, *_ in ZONES}                                          # every zone has at least one gap
    got = {(c[0], c[3].isoformat()) for c in GAPS}
    assert ("Pacific/Apia", "2011-12-30T10:00:00+00:00") in got                     # the skipped day
    assert ("Australia/Lord_Howe", "2024-10-05T15:30:00+00:00") in got              # the REAL end of the Lord Howe gap: 02:00 -> 02:30 local, 15:30Z (a 30-minute shift, not 16:00Z)
    assert ("Europe/London", "2024-03-31T01:00:00+00:00") in got and ("America/New_York", "2024-03-10T07:00:00+00:00") in got
    assert ("America/Sao_Paulo", "2018-11-04T03:00:00+00:00") in got                # DST historical (midnight gap)
    assert ("Africa/Casablanca", "2024-04-14T02:00:00+00:00") in got                # the post-Ramadan resumption: the clocks went back at 2024-03-10T02:00Z (a fold) and forward here (a gap)
    assert ("Africa/Casablanca", "2024-03-10T02:00:00+00:00") in {(c[0], c[3].isoformat()) for c in FOLDS}


@pytest.mark.parametrize("case", GAPS, ids=_id)
@pytest.mark.parametrize("frac", [0.0, 0.5, 0.999])
@pytest.mark.parametrize("unit", ["s", "us", "ns"])
def test_gap_rules_match_the_tz_database_for_every_resolution_and_the_text_form(case, frac, unit):
    zone, _, _, T, o1, o2 = case
    first_missing = (T + o1).replace(tzinfo=None)                                    # first local time that does not exist
    w = first_missing + (o2 - o1) * frac
    w = w.replace(microsecond=0) if unit == "s" else w
    ts = pd.Timestamp(w).as_unit(unit)
    end = pd.Timestamp(T).as_unit("ns")
    for pol, want in (("shift_forward", end), ("shift_backward", end - pd.Timedelta(1, "ns"))):
        p = tv.TimezonePolicy("p", zone, nonexistent=pol)
        got = tv.to_utc_ns(ts, policy=p)
        assert got == want, (zone, str(w), unit, pol, got, want)
        assert tv.to_utc_ns(str(w), policy=p) == tv.to_utc_ns(pd.Timestamp(str(w)).as_unit("ns"), policy=p)   # text and ns Timestamp agree
        assert tv.to_utc_ns(ts, policy=p) == tv.to_utc_ns(ts.as_unit("ns"), policy=p)                       # the input resolution is irrelevant
    with pytest.raises(TemporalError, match="does not exist"):
        tv.to_utc_ns(ts, policy=tv.TimezonePolicy("p", zone))


@pytest.mark.parametrize("case", FOLDS, ids=_id)
def test_fold_rules_match_the_tz_database(case):
    zone, _, _, T, o1, o2 = case
    z = ZoneInfo(zone)
    amb = (T + o2).replace(tzinfo=None) + timedelta(seconds=1)                       # a local time inside the repeated hour (it occurs twice)
    first = amb.replace(tzinfo=z, fold=0).astimezone(UTC)
    second = amb.replace(tzinfo=z, fold=1).astimezone(UTC)
    assert first != second and second - first == (o1 - o2)
    for text_or_ts in (str(amb), pd.Timestamp(amb), pd.Timestamp(amb).as_unit("ns")):
        assert tv.to_utc_ns(text_or_ts, policy=tv.TimezonePolicy("p", zone, ambiguous="earlier")) == pd.Timestamp(first)
        assert tv.to_utc_ns(text_or_ts, policy=tv.TimezonePolicy("p", zone, ambiguous="later")) == pd.Timestamp(second)
        with pytest.raises(TemporalError, match="ambiguous"):
            tv.to_utc_ns(text_or_ts, policy=tv.TimezonePolicy("p", zone))


def test_far_future_and_historic_gaps_use_the_tz_database_rules():
    """A gap in 2100 or 1918 (beyond the stdlib's transition table / before modern DST): the answer is the zone's own transition, equal to the oracle."""
    z = ZoneInfo("America/New_York")
    for y in (1918, 2037, 2050, 2100, 2200):
        T = next(t for t in (x[0] for x in transitions("America/New_York", y, y + 1)) if t.month in (3, 4) and t.astimezone(z).utcoffset() > (t - timedelta(seconds=1)).astimezone(z).utcoffset())
        local = (T + (t_off := (T - timedelta(seconds=1)).astimezone(z).utcoffset())).replace(tzinfo=None) + timedelta(minutes=30)
        assert tv.to_utc_ns(pd.Timestamp(local), policy=tv.TimezonePolicy("p", "America/New_York", nonexistent="shift_forward")) == pd.Timestamp(T)


def test_a_gap_choice_never_unlocks_a_fold_and_vice_versa():
    gap = GAPS[2]
    zone, _, _, T, o1, o2 = gap
    w = (T + o1).replace(tzinfo=None) + timedelta(seconds=1)
    with pytest.raises(TemporalError):
        tv.to_utc_ns(w.isoformat(), policy=tv.TimezonePolicy("p", zone, ambiguous="earlier"))      # an ambiguity rule does not shift a gap


# ------------------------------------------------------------------------------------------------------------------ R1: the receipt time of strict_append
def _store(tmp_path):
    from src.dataplatform import revisions as drv
    return drv.RevisionStore(str(tmp_path / "raw"), "ecb", "euro_fx_reference_rates")


def test_strict_append_without_received_at_marks_the_receipt_as_not_recorded_and_never_copies_known_time(tmp_path):
    from src.research.temporal_bridge import NO_RECEIPT_PLACEHOLDER, strict_append
    s = _store(tmp_path)
    r = strict_append(s, "EURUSD", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.1)
    (rec,) = s.raw.records()
    assert rec.params["receipt_recorded"] is False
    assert rec.retrieved_at == NO_RECEIPT_PLACEHOLDER == "1970-01-01T00:00:00.000Z" and rec.retrieved_at != r.known_time
    assert NO_RECEIPT_PLACEHOLDER < r.valid_time and NO_RECEIPT_PLACEHOLDER < r.known_time                # the sentinel sorts before any real datum: it can never look like a late receipt
    r2 = strict_append(s, "EURUSD", "2024-01-02T00:00:00Z", "2024-01-04T00:00:00Z", 1.2, received_at="2024-01-04T01:00:00Z")
    rec2 = [x for x in s.raw.records() if x.fetch_id == r2.fetch_id][0]
    assert "receipt_recorded" not in rec2.params and rec2.retrieved_at.startswith("2024-01-04T01:00:00")


def test_a_naive_received_at_is_refused_by_strict_append(tmp_path):
    from src.research.temporal_bridge import strict_append
    with pytest.raises(TemporalError):
        strict_append(_store(tmp_path), "EURUSD", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.1, received_at="2024-01-04 01:00:00")
    with pytest.raises(TemporalError):
        strict_append(_store(tmp_path), "EURUSD", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.1, received_at=0)             # a number is not an instant


@pytest.mark.xfail(strict=True, reason="PIN R1b: research_provenance/asset_provenance publish the NO_RECEIPT_PLACEHOLDER 1970-01-01 as available_through/observed_at of a record whose receipt_recorded is False")
def test_pin_a_reader_of_retrieved_at_must_not_report_the_placeholder_as_a_receipt_time(tmp_path):
    """PIN R1b: research.dataplatform_bridge.research_provenance reads ``rec.retrieved_at`` as the instant the platform received the data (``available_through``) WITHOUT looking at ``receipt_recorded=False``, so the
    sentinel 1970-01-01 is published as a real receipt time (the data are then 'available since 1970': optimistic and false). asset_provenance does the same with ``observed_at``."""
    from src.research.dataplatform_bridge import asset_provenance, research_provenance
    from src.research.temporal_bridge import strict_append
    s = _store(tmp_path)
    strict_append(s, "EURUSD", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.1)
    (rec,) = s.raw.records()
    assert rec.params["receipt_recorded"] is False
    p = research_provenance(rec)
    assert str(p.available_through) != "1970-01-01T00:00:00.000Z" and "1970" not in asset_provenance(rec)["observed_at"]


# ------------------------------------------------------------------------------------------------------------------ typed refusals for instants outside the nanosecond range
RANGE_CASES = ["3000-01-01T00:00:00Z", "0001-01-01T00:00:00Z", "9999-12-31T23:59:59Z", "2262-04-12T00:00:00Z", "1677-09-21T00:00:00Z"]
EDGE_CASES = ["2262-04-11T23:47:16.854775808Z", "1677-09-21T00:12:43.145224192Z"]


@pytest.mark.parametrize("text", EDGE_CASES)
def test_instants_one_nanosecond_outside_the_range_are_a_temporal_error(text):
    with pytest.raises(TemporalError):
        tv.to_utc_ns(text)


@pytest.mark.xfail(strict=True, reason="PIN D1: to_utc_ns leaks pandas OutOfBoundsDatetime (ValueError) for an aware instant far outside 1677..2262 instead of the documented TemporalError")
@pytest.mark.parametrize("text", RANGE_CASES)
def test_pin_an_aware_instant_far_outside_the_nanosecond_range_is_a_temporal_error(text):
    """PIN D1 (new in round 2): ``to_utc_ns`` documents 'an instant outside the nanosecond range ... is refused with ``error``' but the final ``.as_unit('ns')`` is outside its try block, so an AWARE instant in the
    year 3000 or 1 (text, datetime, Timestamp, np.datetime64 under a policy) leaks pandas ``OutOfBoundsDatetime`` (a ValueError, not a TemporalError). The same leak reaches TemporalRecordV2, instant_key, read_record
    and DelayRule.apply (as OutOfBoundsDatetime instead of LatencyError)."""
    try:
        tv.to_utc_ns(text)
    except TemporalError:
        return
    except BaseException as exc:                                                                     # noqa: BLE001
        pytest.fail(f"{type(exc).__name__} leaked instead of TemporalError: {exc}")
    pytest.fail("accepted")


# ------------------------------------------------------------------------------------------------------------------ schema versions
def _run_commit(root, cwd):
    code = textwrap.dedent("""
        import sys, json, pandas as pd
        from src.research import datalayer as dl
        vs = dl.DatasetVersions(sys.argv[1])
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "z"]}, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"], utc=True))
        i1 = vs.commit("px", df, known_at="2024-01-05", source="simulated")
        v1 = i1["version"] if isinstance(i1, dict) else i1
        i2 = vs.commit("px", df.assign(a=df.a * 2), known_at="2024-01-06", source="simulated", parent=v1)
        v2 = i2["version"] if isinstance(i2, dict) else i2
        em = dl.experiment_manifest({"d": ("px", v2)}, vs, code_hash="abc", seed=3, params={"k": 1})
        m = vs.manifest("px", v1)
        print(json.dumps({"v1": v1, "v2": v2, "content": m["content"], "keys": sorted(m), "em": em["manifest_id"], "verify": vs.verify("px", v2)["ok"]}))
    """)
    env = {**os.environ, "PYTHONPATH": str(cwd), "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"}
    p = subprocess.run([sys.executable, "-c", code, str(root)], cwd=cwd, capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def base_tree(tmp_path_factory):
    d = tmp_path_factory.mktemp("base_tree")
    arch = subprocess.run(["git", "archive", BASE, "src"], cwd=REPO, capture_output=True)
    if arch.returncode != 0:
        pytest.skip(f"base commit {BASE} not available")
    subprocess.run(["tar", "-x", "-C", str(d)], input=arch.stdout, check=True)
    return d


def test_version_0_and_version_1_dataset_manifests_have_identical_ids_content_and_experiment_manifest_ids(tmp_path, base_tree):
    old = _run_commit(tmp_path / "old", base_tree)                                                  # the code at the base commit: no schema_version in the manifest (version 0)
    new = _run_commit(tmp_path / "new", REPO)
    assert "schema_version" not in old["keys"] and "schema_version" in new["keys"]
    assert (old["v1"], old["v2"], old["content"], old["em"]) == (new["v1"], new["v2"], new["content"], new["em"])
    assert old["verify"] and new["verify"]


def test_a_manifest_written_by_the_base_commit_still_verifies_and_is_never_rewritten(tmp_path, base_tree):
    from src.research import datalayer as dl
    old = _run_commit(tmp_path / "old", base_tree)
    vs = dl.DatasetVersions(tmp_path / "old")
    mp = tmp_path / "old" / "px" / old["v2"] / "manifest.json"
    before = mp.read_bytes()
    assert vs.verify("px", old["v2"])["ok"] and dl.manifest_schema_version(vs.manifest("px", old["v2"])) == 0
    assert mp.read_bytes() == before
    assert dl.experiment_manifest({"d": ("px", old["v2"])}, vs, code_hash="abc", seed=3, params={"k": 1})["manifest_id"] == old["em"]


@pytest.mark.parametrize("bad", [2, 99, -1, "1", True, False, None, 1.0, [1], {"v": 1}])
def test_unknown_future_or_malformed_manifest_schema_versions_are_a_named_error_and_fail_verification(bad, tmp_path):
    from src.research import datalayer as dl
    with pytest.raises(dl.DataLayerError, match="schema_version"):
        dl.manifest_schema_version({"schema_version": bad})
    vs = dl.DatasetVersions(tmp_path / "v")
    df = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True))
    info = vs.commit("px", df, known_at="2024-01-05", source="simulated")
    v = info["version"] if isinstance(info, dict) else info
    mp = tmp_path / "v" / "px" / v / "manifest.json"
    m = json.loads(mp.read_text())
    m["schema_version"] = bad
    os.chmod(mp, 0o644)
    mp.write_text(json.dumps(m))
    res = vs.verify("px", v)
    assert not res["ok"] and any("schema_version" in p for p in res["problems"])


def test_adding_a_schema_version_to_a_version_0_manifest_is_detected_by_the_seal(tmp_path, base_tree):
    from src.research import datalayer as dl
    old = _run_commit(tmp_path / "old", base_tree)
    mp = tmp_path / "old" / "px" / old["v1"] / "manifest.json"
    m = json.loads(mp.read_text())
    m["schema_version"] = 1
    os.chmod(mp, 0o644)
    mp.write_text(json.dumps(m))
    assert not dl.DatasetVersions(tmp_path / "old").verify("px", old["v1"])["ok"]                   # a version-0 manifest cannot be silently upgraded


def test_temporal_records_version_0_1_and_2_read_and_migrate_idempotently():
    v1 = {"event_time": "2024-01-02T00:00:00Z", "publication_time": "2024-01-02T01:00:00Z", "receipt_time": "2024-01-02T02:00:00Z"}
    a = tv.read_record(v1)
    b = tv.read_record({**v1, "schema_version": 1})
    assert a == b and a.as_dict() == b.as_dict()
    assert tv.read_record(a.as_dict()) == a and tv.read_record(tv.read_record(a.as_dict()).as_dict()) == a      # migrating twice equals migrating once
    for bad in (0, 3, 99, "2", True, None, 2.0, -1):
        with pytest.raises(TemporalError):
            tv.read_record({**v1, "schema_version": bad})


def test_the_run_manifest_carries_a_manifest_version_that_no_reader_checks():
    """Control for the pin below: manifest_version exists (1)."""
    from src.experiment import run_manifest as mf
    assert mf.MANIFEST_VERSION == 1


@pytest.mark.xfail(strict=True, reason="PIN S1 (P24.11.01 'readers ... refuse unknown future versions' for every manifest): run_manifest.build_report / verify_manifest_seal / to_experiment_manifest_contract never read manifest_version; a manifest of version 99 is reported and sealed as if it were version 1")
def test_pin_a_run_manifest_of_an_unknown_version_is_refused_by_its_readers():
    from src.experiment import run_manifest as mf
    from src.experiment.verdict import EnvironmentRestrictions, judge
    from src.experiment import REGISTRY, validate_spec
    env = EnvironmentRestrictions.from_environ({})
    spec = {"spec_version": 1, "name": "d", "notes": "", "root_seed": 1, "nodes": [{"id": "s", "kind": "data", "component": "data.snapshot", "gate": REGISTRY.get("data.snapshot").gate(),
                                                                                    "config": {"dataset": "d1", "assets": ["SPY"], "start": "2015-01-01", "end": "2016-01-01", "as_of": "2016-01-02"}}], "edges": []}
    v = validate_spec(spec)
    assert v.ok, v.issues
    verdicts = {"s": judge("s", "data.snapshot", [], "h", None, env=env)[0]}
    m = mf.build_manifest(v.spec, verdicts, dataset_hashes={"p": "dataset-v2:" + "a" * 64}, code_revision="abc", dependency_versions={"numpy": "2"}, seed=1, research_tier="exploratory", env=env)
    m2 = {**m, "manifest_version": 99}
    with pytest.raises(Exception):
        mf.build_report(m2)
