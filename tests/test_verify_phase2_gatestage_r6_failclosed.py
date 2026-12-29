"""INDEPENDENT verification (gate stage round 6): fail-closed activation record, attacked over real HTTP. NOT written by the implementer.

Synthetic activation records only, inside temporary git repositories reached through ``gate_testing.use_root`` (the test-only helper). No ``config/gate_activation.json`` is created in the repository.
Strict ``xfail`` pins state a defect found by this verifier; each fails under ``--runxfail`` for the reason given.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from src.dataplatform import gate, gate_stages as S, gate_testing, registry
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_gatestage_r5_enforce import Client, make_activated_tree, _run

EXPORT = ("POST", "/api/health/export", {})
INTERNAL = ("GET", "/api/health/snapshots", None)


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.AUDIT_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()
    yield
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()


def _git(t, *a):
    return _run(t, "git", "-c", "user.email=a@b.c", "-c", "user.name=v", *a)


def _rec(t):
    return json.loads((t / "config" / "gate_activation.json").read_text())


def _put(t, text=None, raw=None):
    f = t / "config" / "gate_activation.json"
    if raw is not None:
        f.write_bytes(raw)
    else:
        f.write_text(text)


def _variants():
    big = lambda t: _put(t, raw=json.dumps(_rec(t)).encode() + b" " * (40 * 1024 * 1024))
    return {
        "truncated": lambda t: _put(t, (t / "config" / "gate_activation.json").read_text()[:30]),
        "empty": lambda t: _put(t, ""),
        "future": lambda t: _put(t, json.dumps({**_rec(t), "activated_on": "2999-01-01"})),
        "stale_digest": lambda t: _put(t, json.dumps({**_rec(t), "mapping_digest": "f" * 64})),
        "report_deleted": lambda t: (t / "report.md").unlink(),
        "report_untracked": lambda t: _git(t, "rm", "--cached", "-q", "report.md"),
        "report_symlink": lambda t: (shutil.copy(t / "report.md", t / "real.md"), (t / "report.md").unlink(), (t / "report.md").symlink_to(t / "real.md")),
        "report_working_edited_no_digest": lambda t: (t / "report.md").write_text("Verifier: r5-verifier\n"),
        "unknown_field": lambda t: _put(t, json.dumps({**_rec(t), "x": 1})),
        "garbage": lambda t: _put(t, raw=b"\x00\xff garbage"),
        "wrong_type_commit": lambda t: _put(t, json.dumps({**_rec(t), "commit": ["a"]})),
        "wrong_type_verifier": lambda t: _put(t, json.dumps({**_rec(t), "independent_verifier": 5})),
        "wrong_type_report": lambda t: _put(t, json.dumps({**_rec(t), "verification_report": ["report.md"]})),
        "wrong_type_date": lambda t: _put(t, json.dumps({**_rec(t), "activated_on": 20261225})),
        "list_root": lambda t: _put(t, "[1,2]"),
        "null_root": lambda t: _put(t, "null"),
        "bom": lambda t: _put(t, raw=b"\xef\xbb\xbf" + (t / "config" / "gate_activation.json").read_bytes()),
        "duplicate_keys": lambda t: _put(t, (t / "config" / "gate_activation.json").read_text().replace('"mode": "enforce"', '"mode": "shadow", "mode": "enforce"')),
        "nul_bytes": lambda t: _put(t, raw=(t / "config" / "gate_activation.json").read_bytes() + b"\x00\x00"),
        "non_utf8": lambda t: _put(t, raw=b'{"activated_on": "\xff\xfe"}'),
        "deep_nesting": lambda t: _put(t, "[" * 100000),
        "huge": big,
        "surrogate": lambda t: _put(t, '{"verification_report": "\\ud800"}'),
        "record_is_directory": lambda t: ((t / "config" / "gate_activation.json").unlink(), (t / "config" / "gate_activation.json").mkdir()),
        "record_is_symlink": lambda t: (shutil.copy(t / "config" / "gate_activation.json", t / "real.json"), (t / "config" / "gate_activation.json").unlink(), (t / "config" / "gate_activation.json").symlink_to(t / "real.json")),
    }


VARIANTS = _variants()
# a variant that may legitimately still validate (the record is intact in meaning): the check is only that exports are refused and nothing lowers
MAY_VALIDATE = {"report_working_edited_no_digest"}


@pytest.fixture()
def server_for(app, tmp_path):  # noqa: F811
    running = []

    def go(tree):
        r = server.start(app, "127.0.0.1", 0)
        running.append(r)
        return Client(r), r

    yield go
    for r in running:
        r.stop()


@pytest.mark.parametrize("how", sorted(VARIANTS))
def test_every_unvalidatable_record_variant_refuses_exports_keeps_internal_and_audits(how, tmp_path, monkeypatch, server_for):
    t = tmp_path / "t"
    t.mkdir()
    make_activated_tree(t)
    VARIANTS[how](t)
    audit = tmp_path / "audit.jsonl"
    monkeypatch.setenv(gate.AUDIT_ENV, str(audit))
    with gate_testing.use_root(t):
        t0 = time.time()
        c, run = server_for(t)
        st, body = c.call(*EXPORT)
        assert st == 403 and json.loads(body).get("code") == "licence_refused", (how, st, body[:200])
        assert time.time() - t0 < 60
        st2, b2 = c.call(*INTERNAL)
        assert st2 == 200, (how, st2, b2[:200])                                                   # internal workflows continue
        cur = gate.current_mode()
        assert cur["mode"] == "enforce"
        if how not in MAY_VALIDATE:
            # NB: variants that are valid JSON of the same meaning (bom, duplicate_keys) must still not LOWER; a duplicate key / BOM is judged separately below
            assert cur["source"] in ("activation_record", "activation_record_invalid"), how
    text = audit.read_text() if audit.exists() else ""
    rows = [json.loads(x) for x in text.splitlines() if x.strip()]
    assert not any(run.token in x for x in text.splitlines())                                      # no secrets in the audit
    if cur["source"] == "activation_record_invalid":
        assert any(r.get("event") == "activation_record_invalid" for r in rows), how


@pytest.mark.parametrize("how", ["bom", pytest.param("duplicate_keys", marks=pytest.mark.xfail(strict=True, reason="V6-V1: a record with a repeated key ('mode' twice) is accepted as valid: json.loads keeps the last value. A record that governs every export is "
                                                        "two meanings for one key; the web server's own request parser rejects duplicate keys (DuplicateKeyError) and the record validator should be at least as strict."))])
def test_a_record_that_is_not_strict_json_is_invalid_not_silently_accepted(how, tmp_path):
    t = tmp_path / "t"
    t.mkdir()
    make_activated_tree(t)
    VARIANTS[how](t)
    with gate_testing.use_root(t):
        # a BOM or a repeated key is two meanings for one record: the server refuses such request bodies (DuplicateKeyError); a record that governs every export should be at least as strict
        assert gate.current_mode()["source"] == "activation_record_invalid", how


def test_absent_record_is_shadow_and_exports_still_work(tmp_path, server_for):
    t = tmp_path / "t"
    t.mkdir()
    make_activated_tree(t)
    (t / "config" / "gate_activation.json").unlink()
    with gate_testing.use_root(t):
        assert gate.current_mode()["source"] == "default"
        c, _ = server_for(t)
        st, _b = c.call(*EXPORT)
        assert st == 200


@pytest.mark.xfail(strict=True, reason="V6-W1: a record that is COMMITTED at HEAD but missing from the working tree (deleted, checked out sparsely, lost in a rebase or a 'git clean') is treated as ABSENT: the gate silently returns to shadow "
                                       "and every export is served. A deletion that is not committed is a damaged record, not a deactivation; with .git present a record that HEAD tracks must keep the gate closed.")
def test_a_record_tracked_at_head_but_deleted_from_the_working_tree_does_not_return_to_shadow(tmp_path):
    t = tmp_path / "t"
    t.mkdir()
    make_activated_tree(t)
    _git(t, "add", "-A")
    _git(t, "commit", "-qm", "activate")
    (t / "config" / "gate_activation.json").unlink()
    with gate_testing.use_root(t):
        assert gate.current_mode()["mode"] == "enforce"


def test_mapping_edits_after_activation_fail_closed(tmp_path, monkeypatch):
    t = tmp_path / "t"
    t.mkdir()
    make_activated_tree(t)
    with gate_testing.use_root(t):
        assert gate.current_mode()["source"] == "activation_record"
        for what in ("ops", "class", "owner_map", "inventory_ds", "inventory_ops", "locators"):
            gate._ACTIVATION_CACHE.clear()
            if what == "ops":
                monkeypatch.setitem(S.PATH_OWNER_OPERATIONS, "route.health_export", ("internal_display",))
            elif what == "class":
                monkeypatch.setitem(S.GATE_CLASS, "route.health_export", "internal")
            elif what == "owner_map":
                monkeypatch.setitem(registry.OWNER_OPERATION_MAP, "derived_result_export", ())
            elif what == "inventory_ds":
                p = gate._BY_ID["route.health_export"]
                from dataclasses import replace
                monkeypatch.setitem(gate._BY_ID, "route.health_export", replace(p, datasets=("simulated/fundamentals",)))
            elif what == "inventory_ops":
                p = gate._BY_ID["route.research_export"]
                from dataclasses import replace
                monkeypatch.setitem(gate._BY_ID, "route.research_export", replace(p, operations=()))
            elif what == "locators":
                p = gate._BY_ID["route.research_export"]
                from dataclasses import replace
                monkeypatch.setitem(gate._BY_ID, "route.research_export", replace(p, locators=()))
            assert gate.current_mode()["source"] == "activation_record_invalid", what
            monkeypatch.undo()


@pytest.mark.xfail(strict=True, reason="V6-M1: the mapping digest covers PATH_OWNER_OPERATIONS, GATE_CLASS, OWNER_OPERATION_MAP and the inventory entries, but NOT INTERNAL_ROUTE_URLS, DYNAMIC_ROUTE_PREFIXES, ROUTE_CLASS or the route-denial verb pattern "
                                       "(_EXPORTISH / _EXPORTISH_EXEMPT): after a stage-4 verification a code change that adds a URL to INTERNAL_ROUTE_URLS (waving an export through route_precheck/route_guard) or widens _EXPORTISH_EXEMPT leaves the record 'valid'. "
                                       "The verified surface that decides which URL is refused is not what the independent verifier digested.")
def test_the_digest_covers_the_internal_url_set_and_the_route_denial_pattern(tmp_path, monkeypatch):
    t = tmp_path / "t"
    t.mkdir()
    make_activated_tree(t)
    with gate_testing.use_root(t):
        assert gate.current_mode()["source"] == "activation_record"
        monkeypatch.setitem(gate.INTERNAL_ROUTE_URLS, "/api/health/export", "waved through")
        gate._ACTIVATION_CACHE.clear()
        assert gate.current_mode()["source"] == "activation_record_invalid"


@pytest.mark.parametrize("what", ["internal_urls_in_digest_route_class", "exportish_exempt"])
@pytest.mark.xfail(strict=True, reason="V6-M1 (same family): ROUTE_CLASS / _EXPORTISH_EXEMPT edits after activation do not invalidate the record.")
def test_other_route_surface_edits_invalidate_the_record(what, tmp_path, monkeypatch):
    t = tmp_path / "t"
    t.mkdir()
    make_activated_tree(t)
    with gate_testing.use_root(t):
        assert gate.current_mode()["source"] == "activation_record"
        if what == "exportish_exempt":
            monkeypatch.setattr(gate, "_EXPORTISH_EXEMPT", ("/api/",))
        else:
            monkeypatch.setitem(gate.ROUTE_CLASS, "route.health_export", "publication")
        gate._ACTIVATION_CACHE.clear()
        assert gate.current_mode()["source"] == "activation_record_invalid"


def test_git_failures_missing_binary_corrupt_git_and_slow_git(tmp_path, monkeypatch):
    t = tmp_path / "t"
    t.mkdir()
    make_activated_tree(t)
    with gate_testing.use_root(t):
        assert gate.current_mode()["source"] == "activation_record"
        # corrupt .git: HEAD unreadable. A CHANGED/never-validated state must fail closed, never shadow
        gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear()
        (t / ".git" / "HEAD").write_text("garbage")
        m = gate.current_mode()
        assert m["mode"] == "enforce" and m["source"] in ("activation_record", "activation_record_invalid")
    t2 = tmp_path / "t2"
    t2.mkdir()
    make_activated_tree(t2)
    with gate_testing.use_root(t2):
        gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear()
        monkeypatch.setenv("PATH", "/nonexistent")                                                   # no git binary
        m = gate.current_mode()
        assert m["mode"] == "enforce" and m["source"] == "activation_record_invalid"


def test_slow_git_is_bounded_by_the_timeout_and_fails_closed(tmp_path, monkeypatch):
    t = tmp_path / "t"
    t.mkdir()
    make_activated_tree(t)
    calls = []

    def slow(*a, **k):
        calls.append(a)
        raise subprocess.TimeoutExpired(a[0], 30)

    with gate_testing.use_root(t):
        gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear()
        monkeypatch.setattr(S.subprocess, "run", slow)
        m = gate.current_mode()
        assert m["mode"] == "enforce" and m["source"] == "activation_record_invalid"
        assert len(calls) <= 2                                                                          # stops at the first failure, not one timeout per check


def test_the_cache_window_does_not_let_a_changed_record_through(tmp_path):
    t = tmp_path / "t"
    t.mkdir()
    make_activated_tree(t)
    with gate_testing.use_root(t):
        assert gate.current_mode()["source"] == "activation_record"
        _put(t, "{")                                                                                  # change within the 20 s window: the stat key changes
        assert gate.current_mode()["source"] == "activation_record_invalid"


def test_swapping_and_deleting_the_record_while_requests_are_in_flight_never_serves_an_export_during_invalid(tmp_path, server_for):
    import threading
    t = tmp_path / "t"
    t.mkdir()
    make_activated_tree(t)
    good = (t / "config" / "gate_activation.json").read_text()
    with gate_testing.use_root(t):
        c, _ = server_for(t)
        out, stop = [], False

        def hammer():
            while not stop:
                out.append(c.call(*EXPORT)[0])

        th = [threading.Thread(target=hammer) for _ in range(4)]
        [x.start() for x in th]
        f = t / "config" / "gate_activation.json"
        for i in range(25):
            f.write_text("{" if i % 2 else good)                                                      # swap valid / invalid
            time.sleep(0.02)
            tmp = t / "config" / "x.tmp"
            tmp.write_text(good)
            os.replace(tmp, f)                                                                         # atomic replace with the valid record
        stop = True
        [x.join() for x in th]
    assert out and set(out) == {403}, set(out)
