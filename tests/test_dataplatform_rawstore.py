"""Raw store (P24.02.01): byte-for-byte, content-addressed, write-once, tamper-evident, secret-free metadata, licence-gated export, bridge to the research contracts. Fixtures are synthetic or recorded
fixtures already in the repository (SEC, licence not established: they are only read in memory here, never exported)."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.dataplatform import registry as R
from src.dataplatform.rawstore import FetchRecord, RawStore, RawStoreCorruption, RawStoreError, sha256_hex

ROOT = Path(__file__).resolve().parents[1]
SIM = dict(provider="simulated", dataset="fundamentals", endpoint="sim://fundamentals", retrieved_at="2026-12-23T10:00:00Z")   # synthetic, redistributable
SEC = dict(provider="sec_edgar", dataset="companyfacts", endpoint="https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json", retrieved_at="2026-12-23T10:00:00Z")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_put_returns_the_sha256_and_get_returns_the_exact_bytes(tmp_path):
    s = RawStore(tmp_path)
    body = b'{"a": 1,\r\n "b":  [1, 2]}\x00\xff'                                          # not normalised: bytes as received
    rec = s.put(body, **SIM)
    assert rec.sha256 == hashlib.sha256(body).hexdigest() and rec.size == len(body)
    assert s.get(rec.sha256) == body
    assert (tmp_path / "objects" / rec.sha256[:2] / rec.sha256).read_bytes() == body
    assert s.record(rec.fetch_id) == rec and rec.origin == "synthetic"


def test_identical_bytes_are_idempotent_and_a_new_fetch_gets_its_own_record(tmp_path):
    s = RawStore(tmp_path)
    a = s.put(b"same", **SIM)
    b = s.put(b"same", **SIM)
    assert a == b and len(list((tmp_path / "objects").rglob("*"))) == 2          # one dir + one file
    c = s.put(b"same", **{**SIM, "retrieved_at": "2026-12-24"})
    assert c.sha256 == a.sha256 and c.fetch_id != a.fetch_id and len(s.records()) == 2
    assert s.audit()["ok"]


def test_get_refuses_a_changed_object_and_audit_finds_it(tmp_path):
    s = RawStore(tmp_path)
    rec = s.put(b"hello world", **SIM)
    p = tmp_path / "objects" / rec.sha256[:2] / rec.sha256
    os.chmod(p, 0o644)
    raw = bytearray(p.read_bytes())
    raw[0] ^= 1                                                                   # flip one byte
    p.write_bytes(bytes(raw))
    with pytest.raises(RawStoreCorruption):
        s.get(rec.sha256)
    with pytest.raises(RawStoreCorruption):
        s.put(b"hello world", **SIM)                                              # the put of the same bytes does not paper over the damage
    rep = s.audit()
    assert not rep["ok"] and any(x["kind"] == "object_corrupt" for x in rep["problems"])


def test_audit_finds_each_planted_defect_and_passes_a_clean_store(tmp_path):
    s = RawStore(tmp_path)
    r1 = s.put(b"one", **SIM)
    r2 = s.put(b"two", **{**SIM, "retrieved_at": "2026-12-25"})
    assert s.audit() == {"root": str(tmp_path), "objects": 2, "fetch_records": 2, "problems": [], "ok": True, "errors": 0}
    (tmp_path / "objects" / r1.sha256[:2] / r1.sha256).unlink()                      # object removed
    (tmp_path / "stray.txt").write_text("x")                                         # stray file
    (tmp_path / "objects" / "ab").mkdir(exist_ok=True)
    (tmp_path / "objects" / "ab" / ".tmp-deadbeef").write_bytes(b"half")             # interrupted write
    fp = tmp_path / "fetches" / f"{r2.fetch_id}.json"
    os.chmod(fp, 0o644)
    d = json.loads(fp.read_text())
    d["endpoint"] = "https://elsewhere"                                              # record edited
    fp.write_text(json.dumps(d))
    kinds = {x["kind"] for x in s.audit()["problems"]}
    assert {"object_missing", "stray_file", "temporary_file", "record_corrupt"} <= kinds
    with pytest.raises(RawStoreCorruption):
        s.record(r2.fetch_id)


def test_no_update_or_delete_code_path_and_a_replacement_is_not_possible(tmp_path):
    s = RawStore(tmp_path)
    for name in dir(s):
        assert not any(w in name.lower() for w in ("delete", "remove", "update", "overwrite", "unlink", "replace")), name
    rec = s.put(b"original", **SIM)
    p = tmp_path / "objects" / rec.sha256[:2] / rec.sha256
    assert (p.stat().st_mode & 0o222) == 0                                           # read-only on disk
    assert RawStore._create(p, b"replacement") is False and p.read_bytes() == b"original"      # the write-once primitive refuses
    q = tmp_path / "fetches" / f"{rec.fetch_id}.json"
    before = q.read_bytes()
    assert RawStore._create(q, b"{}") is False and q.read_bytes() == before


def test_the_body_must_be_bytes_and_the_provider_must_be_registered(tmp_path):
    s = RawStore(tmp_path)
    with pytest.raises(RawStoreError):
        s.put("text", **SIM)
    with pytest.raises(R.RegistryError):
        s.put(b"x", **{**SIM, "provider": "nowhere"})
    for bad in (20261223, True, "now", "today"):
        with pytest.raises(ValueError):
            s.put(b"x", **{**SIM, "retrieved_at": bad})
    for bad in (True, 99, "200", 700):
        with pytest.raises(RawStoreError):
            s.put(b"x", **SIM, http_status=bad)
    with pytest.raises(RawStoreError):
        s.get("../../etc/passwd")
    with pytest.raises(RawStoreError):
        s.get("0" * 64)
    assert not (tmp_path / "objects").exists()


def test_origin_comes_from_the_registry_not_the_caller(tmp_path):
    s = RawStore(tmp_path)
    assert s.put(b"x", **SIM).origin == "synthetic"
    assert s.put(b"x", **SEC).origin == "historical"
    with pytest.raises(TypeError):
        s.put(b"x", **SIM, origin="historical")


# ------------------------------------------------------------------------------------------------------------- secrets
def test_a_configured_secret_never_reaches_the_metadata(tmp_path, monkeypatch):
    key = "sk_live_ABCDEF1234567890"
    monkeypatch.setenv("MASSIVE_API_KEY", key)
    s = RawStore(tmp_path)
    rec = s.put(b'{"results": []}', provider="massive", dataset="stocks_bars", retrieved_at="2026-12-23",
                endpoint=f"https://api.massive.com/v2/aggs/ticker/AAPL/range/1/day/2024-01-01/2024-02-01?apiKey={key}&adjusted=true",
                params={"apiKey": key, "ticker": "AAPL", "note": f"debug {key}", "Authorization": f"Bearer {key}", "limit": 5})
    blob = "".join(p.read_text() for p in (tmp_path / "fetches").glob("*.json")) + json.dumps(rec.as_dict())
    assert key not in blob and "ABCDEF1234567890" not in blob
    assert rec.params["apiKey"] == "***" and rec.params["Authorization"] == "***" and "***" in rec.params["note"] and rec.params["limit"] == 5
    assert "adjusted=true" in rec.endpoint and "apiKey=***" in rec.endpoint


def test_explicit_secrets_credential_parameter_names_and_url_userinfo_are_redacted(tmp_path):
    s = RawStore(tmp_path)
    rec = s.put(b"x", **{**SIM, "endpoint": "https://user:hunter2hunter2@host.example/path?token=abc&q=1&sig=zzz"}, params={"password": "p", "X-Api-Key": "k", "plain": "visible"}, secrets=("hunter2hunter2",))
    text = json.dumps(rec.as_dict())
    for leak in ("hunter2hunter2", "token=abc", "sig=zzz"):
        assert leak not in text
    assert rec.params["password"] == "***" and rec.params["X-Api-Key"] == "***" and rec.params["plain"] == "visible" and "q=1" in rec.endpoint


@given(secret=st.text(alphabet=st.characters(min_codepoint=48, max_codepoint=122, blacklist_characters="\\"), min_size=8, max_size=24))
@settings(max_examples=40, deadline=None)
def test_property_no_secret_appears_in_any_stored_file(secret, tmp_path_factory):
    d = tmp_path_factory.mktemp("rs")
    s = RawStore(d)
    s.put(b"body", **{**SIM, "endpoint": f"https://h/p?x={secret}"}, params={"k": secret, "a": f"pre{secret}post"}, secrets=(secret,))
    for p in (d / "fetches").glob("*.json"):
        assert secret not in p.read_text()


# ------------------------------------------------------------------------------------------------------------- time facts kept apart
def test_temporal_fields_are_kept_separate_and_impossible_orders_refused(tmp_path):
    s = RawStore(tmp_path)
    rec = s.put(b"x", **SIM, temporal={"event_time": "2026-12-01", "valid_time": "2026-09-30", "publication_time": "2026-12-20T09:00:00Z", "known_time": "2026-12-20T09:00:00Z", "available_at": "2026-12-20T09:05:00Z",
                                       "revision": 2, "ingestion_time": "2026-12-23T10:00:05Z"})
    t = rec.temporal
    assert t["valid_time"].startswith("2026-09-30") and t["publication_time"].startswith("2026-12-20") and rec.retrieved_at.startswith("2026-12-23T10:00") and t["revision"] == 2
    assert len({t["valid_time"], t["publication_time"], rec.retrieved_at, t["ingestion_time"]}) == 4
    for bad in ({"publication_time": "2026-12-24"},                                  # received before published (delayed publication reversed)
                {"publication_time": "2026-12-20", "available_at": "2026-12-19"},
                {"ingestion_time": "2026-12-23T09:00:00Z"}, {"revision": True}, {"mystery": "2026-01-01"}, {"valid_time": 20260930}):
        with pytest.raises(ValueError):
            s.put(b"y", **SIM, temporal=bad)


def test_timezone_offsets_are_normalised_to_utc_and_a_revision_is_a_new_record(tmp_path):
    s = RawStore(tmp_path)
    a = s.put(b"v1", **{**SIM, "retrieved_at": "2026-12-23T12:00:00+02:00"}, temporal={"revision": 1})
    assert a.retrieved_at == "2026-12-23T10:00:00.000Z"
    b = s.put(b"v2", **SIM, temporal={"revision": 2})                                 # the revised response: another object and record; the first is untouched
    assert a.sha256 != b.sha256 and s.get(a.sha256) == b"v1" and len(s.records()) == 2


def test_historical_replay_returns_records_in_receipt_order(tmp_path):
    s = RawStore(tmp_path)
    for day, body in (("2026-12-25", b"c"), ("2026-12-23", b"a"), ("2026-12-24", b"b")):
        s.put(body, **{**SIM, "retrieved_at": day})
    assert [s.get(r.sha256) for r in s.records()] == [b"a", b"b", b"c"]
    s2 = RawStore(tmp_path)
    assert [r.fetch_id for r in s2.records()] == [r.fetch_id for r in s.records()]


# ------------------------------------------------------------------------------------------------------------- concurrency / property
def test_concurrent_identical_puts_are_idempotent(tmp_path):
    s = RawStore(tmp_path)
    out, errors = [], []

    def work():
        try:
            out.append(s.put(b"x" * 100000, **SIM))
        except Exception as e:                                                       # noqa: BLE001
            errors.append(e)
    ts = [threading.Thread(target=work) for _ in range(16)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors and len({r.fetch_id for r in out}) == 1 and s.audit()["ok"] and len(list((tmp_path / "objects").rglob(".tmp-*"))) == 0


@given(body=st.binary(max_size=2000))
@settings(max_examples=60, deadline=None)
def test_property_roundtrip_is_byte_exact_and_hash_is_sha256(body, tmp_path_factory):
    s = RawStore(tmp_path_factory.mktemp("rt"))
    rec = s.put(body, **SIM)
    assert s.get(rec.sha256) == body and rec.sha256 == sha256_hex(body) and s.audit()["ok"]


def test_a_recorded_real_fixture_is_stored_byte_for_byte(tmp_path):
    raw = (ROOT / "tests" / "fixtures" / "sec" / "AAPL.json.gz").read_bytes()
    s = RawStore(tmp_path)
    rec = s.put(raw, **SEC, content_type="application/json", temporal={"revision": "as_filed"})
    assert s.get(rec.sha256) == raw and json.loads(gzip.decompress(s.get(rec.sha256)))


# ------------------------------------------------------------------------------------------------------------- licence gate on export
def test_export_of_a_quarantined_provider_is_refused_and_writes_nothing(tmp_path):
    s = RawStore(tmp_path / "s")
    s.put(b"x", **SEC)
    s.put(b"y", **SIM)
    with pytest.raises(R.LicenceError):
        s.export_bundle(tmp_path / "out")
    assert not (tmp_path / "out").exists()
    only_sim = [r.fetch_id for r in s.records("simulated")]
    out = s.export_bundle(tmp_path / "out", only_sim)
    assert out["records"] == 1 and RawStore(tmp_path / "out").audit()["ok"]


def test_an_unknown_permission_is_denied_even_for_a_publicly_reachable_provider(tmp_path):
    s = RawStore(tmp_path / "s")
    rec = s.put(b"x", provider="treasury_fiscaldata", dataset="average_interest_rates", endpoint="https://api.fiscaldata.treasury.gov/x", retrieved_at="2026-12-23")
    assert RawStore(tmp_path / "t") and s.export_bundle(tmp_path / "ok", [rec.fetch_id])["records"] == 1
    r2 = s.put(b"y", provider="sec_edgar", dataset="companyfacts", endpoint="e", retrieved_at="2026-12-23")
    with pytest.raises(R.LicenceError):
        s.export_bundle(tmp_path / "no", [r2.fetch_id])
    assert rec.licence_ref["quarantined"] is False and r2.licence_ref["quarantined"] is True


# ------------------------------------------------------------------------------------------------------------- CLI and bridge
def test_audit_command_exit_codes(tmp_path):
    s = RawStore(tmp_path)
    rec = s.put(b"abc", **SIM)
    run = lambda: subprocess.run([sys.executable, "-m", "src.dataplatform", "audit", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)   # noqa: E731
    r = run()
    assert r.returncode == 0 and json.loads(r.stdout)["ok"] is True
    p = tmp_path / "objects" / rec.sha256[:2] / rec.sha256
    os.chmod(p, 0o644)
    p.write_bytes(b"abd")
    r = run()
    assert r.returncode == 1 and json.loads(r.stdout)["ok"] is False


def test_bridge_to_research_contracts_and_asset_provenance(tmp_path):
    from src.research import contracts as C
    from src.research import dataplatform_bridge as B

    s = RawStore(tmp_path)
    h = s.put(b"x", **SEC, temporal={"valid_time": "2025-09-30", "publication_time": "2025-10-30", "revision": 1})
    p = B.research_provenance(h)
    assert isinstance(p, C.Provenance) and p.source == "downloaded" and p.content_hash == h.sha256 and p.lineage == (h.fetch_id,) and "publication_time=2025-10-30" in p.label
    assert str(p.observed_through).startswith("2025-09-30") and p.available_through == h.retrieved_at
    sy = s.put(b"s", **SIM)
    assert B.research_provenance(sy).source == "simulated"
    a = B.asset_provenance(sy)
    assert a["kind"] == "synthetic" and B.asset_provenance(h)["kind"] == "historical_observed" and any("Quarantined" in w for w in B.asset_provenance(h)["warnings"])
    live = s.put(b"l", provider="deribit", dataset="dated_futures", endpoint="e", retrieved_at="2026-12-23")
    assert B.asset_provenance(live)["kind"] == "observed_live"
    snap = C.DataSnapshot(snapshot_id="s1", as_of="2026-12-24", universe=("AAPL",), fields=("x",), provenance=p)           # the contract accepts it: hash present, availability not after as_of
    assert snap.provenance.content_hash == h.sha256
    with pytest.raises(ValueError):
        C.DataSnapshot(snapshot_id="s2", as_of="2026-12-01", universe=("AAPL",), fields=("x",), provenance=p)              # look-ahead: receipt after as_of
