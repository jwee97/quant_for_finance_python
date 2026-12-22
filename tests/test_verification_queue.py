"""The verification queue generator (scripts/verification_queue.py): its flags follow the stated rules (an 'established' flag needs a Verified status AND a named independent artefact that exists), every
unverified section 6-23 row is queued exactly once in (priority class, dependency depth) order, waves respect their size bounds, and the committed doc/JSON are fresh within the documented tolerance
(strict on the row-id set and the rendering, tolerant of a few rows changing state, so a verifier round or a new test file does not break it).  Read-only: nothing is written."""
from __future__ import annotations

import copy
import csv
import json

import pytest

from scripts import verification_queue as vq


@pytest.fixture(scope="module")
def live():
    return vq.build()


def test_committed_artefacts_are_fresh_within_tolerance(live):
    assert vq.check(live=live) == []


def test_every_row_of_sections_6_to_23_is_analysed(live):
    with vq.TRACKER.open(encoding="utf-8", newline="") as f:
        ids = [r["id"] for r in csv.DictReader(f) if 6 <= int(r["id"][1:3]) <= 23]
    assert sorted(ids) == [x["id"] for x in live["rows"]]
    assert sum(live["totals"].values()) == len(ids)
    assert sum(c["rows"] for c in live["sections"].values()) == len(ids)


def test_established_flags_need_a_verified_status_and_an_existing_independent_artefact(live):
    for x in live["rows"]:
        if x["math"]:
            assert x["status"] in vq.VERIFIED
            assert x["verifier_tests"] or x["prior_verified_in"]
        else:
            assert not x["numerical"] and not x["integration"]
        for t in x["verifier_tests"]:
            assert (vq.ROOT / t).exists() and t.split("/")[-1].startswith("test_verify_")
        if x["numerical"] or x["integration"]:
            assert x["layers"]["numerical" if x["numerical"] else "integration_test"] == "yes"
        if x["status"] not in vq.VERIFIED:
            assert not (x["math"] or x["numerical"] or x["integration"])


def test_empirical_is_never_inferred(live):
    for x in live["rows"]:
        assert x["empirical"] == {"yes": "established", "n/a": "n/a (no real data)", "no": "open"}[x["layers"]["empirical"]]


def test_blocked_rows_are_external_data_with_a_named_need(live):
    blocked = [x for x in live["rows"] if x["status"] == "Blocked"]
    assert blocked
    for x in blocked:
        assert x["external_data"] and x["data_needed"]
    assert all(not x["data_needed"] for x in live["rows"] if not x["external_data"])


def test_each_unverified_row_is_queued_exactly_once_in_priority_then_depth_order(live):
    queued = [i for w in live["waves"] for i in w["rows"]]
    by = {x["id"]: x for x in live["rows"]}
    expect = {x["id"] for x in live["rows"] if x["status"] not in vq.VERIFIED and x["status"] != "Blocked"}
    assert sorted(queued) == sorted(expect) and len(queued) == len(set(queued))
    # waves are in non-decreasing primary-class order across wave starts, and rv rows are listed but flagged
    firsts = [vq.order_key(by[w["rows"][0]])[0] for w in live["waves"]]
    assert firsts == sorted(firsts)
    for w in live["waves"]:
        assert set(w["rv_rows"]) | set(w["new_rows"]) == set(w["rows"]) and not set(w["rv_rows"]) & set(w["new_rows"])
        assert all(by[i]["rv"] for i in w["rv_rows"])


def test_wave_size_bounds(live):
    sizes = [w["n_rows"] for w in live["waves"]]
    assert max(sizes) <= vq.WAVE_MAX
    assert sum(s < vq.WAVE_MIN for s in sizes) <= 1       # at most the unavoidable tail wave


def test_depth_orders_foundations_first():
    d = vq.package_depths()
    assert d["utils"] <= d["marketdata"] <= d["portfolio"] or d["utils"] <= d["portfolio"]
    assert d["utils"] < d["webapp"]


def test_demoted_rows_are_flagged_rv_only_while_unverified(live):
    dem = vq.demoted_rows()
    for x in live["rows"]:
        assert x["rv"] == (x["id"] in dem and x["status"] not in vq.VERIFIED)


def test_staleness_check_is_tolerant_of_small_drift_but_not_of_structure_or_rendering(live, monkeypatch):
    committed = copy.deepcopy(live)
    # a few rows changing state: tolerated
    for x in committed["rows"][:3]:
        x["status"] = "Verified" if x["status"] != "Verified" else "In progress"
    assert [p for p in vq.check(committed, live) if "differ from the live" in p] == []
    # many rows changing: stale
    big = copy.deepcopy(live)
    for x in big["rows"][: int(len(big["rows"]) * 0.2)]:
        x["status"] = "zzz"
    assert any("differ from the live" in p for p in vq.check(big, live))
    # structure: a missing row
    gone = copy.deepcopy(live)
    gone["rows"].pop()
    assert any("row id sets" in p for p in vq.check(gone, live))
    gone = copy.deepcopy(live)
    gone["rules_version"] = -1
    assert any("rules_version" in p for p in vq.check(gone, live))


def test_render_is_deterministic_and_states_its_limits(live):
    a = vq.render(live)
    assert a == vq.render(copy.deepcopy(live))
    assert "What this queue does NOT know" in a and "no real historical" in a.lower()
    assert json.loads(vq.OUT.read_text(encoding="utf-8"))["rules_version"] == vq.RULES_VERSION
