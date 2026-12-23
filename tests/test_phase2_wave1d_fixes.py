"""Wave 1d fixer round: the extra hardening that no verifier pin covers (double-encoded names, multipart fields, scheme-less userinfo, NFKC names, header-line scrub details), the shadow wiring of the export routes,
the audit bound, the spec size rule, the instrument-key rule. Synthetic secrets only."""
from __future__ import annotations

import json

import pytest

from src.dataplatform import gate
from src.dataplatform.rawstore import RawStore, is_credential_name, normalise_name
from src.instruments.master import InstrumentMaster, security_key

SECRET = "SECRETVAL123"
KW = dict(provider="simulated", dataset="fundamentals", retrieved_at="2026-12-23T10:00:00Z")


def stored(tmp_path, params=None, endpoint="sim://x"):
    rec = RawStore(tmp_path / "s").put(b"b", endpoint=endpoint, params=params or {}, **KW)
    return json.dumps([rec.endpoint, rec.params])


@pytest.mark.parametrize("name,expected", [("client.secret", "client_secret"), (" api_key ", "api_key"), ("clientSecret", "client_secret"), ("X-API-Key", "x_api_key"), ("\uff21\uff30\uff29_\uff2b\uff25\uff39", "api_key"), ("oauth:client/secret", "oauth_client_secret")])
def test_names_are_normalised_by_one_helper(name, expected):
    assert normalise_name(name) == expected
    assert is_credential_name(name)


@pytest.mark.parametrize("value", [
    {"u": "https://h/p?api%255Fkey=SECRETVAL123"},
    {"b": '--b\r\nContent-Disposition: form-data; name="api_key"\r\n\r\nSECRETVAL123\r\n--b--'},
    {"u": "user:SECRETVAL123@h.com/p"},
    {"\uff21\uff30\uff29_\uff2b\uff25\uff39": SECRET},
    {"s\u0435cret": SECRET},
])
def test_formerly_stated_limits_are_closed(tmp_path, value):
    assert SECRET not in stored(tmp_path, value)


def test_quoted_value_is_masked_whole_and_non_secret_text_is_untouched(tmp_path):
    out = stored(tmp_path, {"v": "failed: client_secret='SECRETVAL123' retry", "w": "see https://h/page#section and HTTPS://H/Path ok", "e": "mail bob@x.com at 12:30 k:v"})
    assert SECRET not in out and "client_secret=***" in out and "'***'" not in out
    assert "https://h/page#section" in out and "HTTPS://H/Path" in out and "bob@x.com" in out


def test_url_with_a_secret_is_still_cleaned_in_text(tmp_path):
    out = stored(tmp_path, {"v": "go https://u:SECRETVAL123@h/p?token=SECRETVAL123#f now"})
    assert SECRET not in out


def test_audit_bounds_depth_and_never_raises(tmp_path):
    import os
    s = RawStore(tmp_path / "s")
    s.put(b"x", endpoint="sim://x", **KW)
    cwd = os.getcwd()
    os.chdir(s.root)
    try:
        os.mkdir("deep")
        os.chdir("deep")
        for _ in range(2100):
            os.mkdir("a")
            os.chdir("a")
        open("leaf", "wb").write(b"x")
    finally:
        os.chdir(cwd)
    rep = s.audit()
    assert rep["ok"] is False and any(p["kind"] in ("too_deep", "unreadable", "stray_file") for p in rep["problems"])


def test_one_size_rule_library_and_http_cap_agree():
    from src.experiment.validate import MAX_SPEC_BYTES, validate_spec
    from src.webapp import server
    assert MAX_SPEC_BYTES == server.MAX_BODY == 200_000
    v = validate_spec('{"spec_version": 1, "name": "' + "a" * (MAX_SPEC_BYTES + 1) + '"}')
    assert not v.ok and [i.code for i in v.issues] == ["size"] and "spec too large" in v.issues[0].message


def test_generated_security_key_never_spells_an_explicit_id():
    m = InstrumentMaster()
    for i in ("ABC", "abc", "ABC~1", "ABC~1~"):
        m.add_instrument("equity", "iss" + i, "2020-01-01", i)
    keys = [security_key(m, i).upper() for i in ("ABC", "abc", "ABC~1", "ABC~1~")]
    assert len(set(keys)) == 4
    assert security_key(m, "ABC~1") == "ABC~1" and security_key(m, "ABC") == "ABC"


def test_shadow_route_logs_export_routes_only_in_shadow_mode(monkeypatch):
    log = gate.ShadowLog()
    monkeypatch.setenv(gate.MODE_ENV, "enforce")                                                 # even a configured enforce does not make the route wiring enforce
    d = gate.shadow_route("/api/storage/backup", log)
    assert d is not None and d.mode == "shadow" and d.would_refuse and d.effective_allowed
    assert gate.shadow_route("/api/not/an/export", log) is None
    (entry,) = log.entries()
    assert entry["export_class"] == "repository_bundling" and entry["provenance"] == "observed_call"
    classes = {gate.ROUTE_CLASS[i] for i in gate.ROUTE_CLASS}
    assert classes <= set(gate.EXPORT_CLASSES)
    assert set(gate.ROUTE_CLASS) <= {p.id for p in gate.PATHS}


def test_every_route_class_entry_is_reachable_through_the_index():
    idx = gate._route_index()
    assert set(idx.values()) == set(gate.ROUTE_CLASS)
