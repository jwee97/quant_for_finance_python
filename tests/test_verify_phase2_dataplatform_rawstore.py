"""Independent verification of P24.02.01: append-only content-addressed raw store. Attack-oriented: tamper, delete, concurrency (threads and processes), interrupted writes, secrets, time facts."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import stat
import threading
from pathlib import Path

import pytest

from src.dataplatform import rawstore as RS
from src.dataplatform.rawstore import RawStore, RawStoreCorruption, RawStoreError

KW = dict(provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23T10:00:00Z")
ROOT = Path(__file__).resolve().parents[1]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def obj_path(store: RawStore, h: str) -> Path:
    return store.root / "objects" / h[:2] / h


def kinds(store) -> set:
    return {p["kind"] for p in store.audit()["problems"]}


# ------------------------------------------------------------------ content addressing, idempotence
@pytest.mark.parametrize("body", [b"", b"a", b"\x00\xff" * 5, "caf\u00e9".encode("utf-8"), b"\r\n", os.urandom(300000)])
def test_put_returns_sha256_of_the_exact_bytes_and_get_round_trips(tmp_path, body):
    s = RawStore(tmp_path)
    rec = s.put(body, **KW)
    assert rec.sha256 == sha(body) and rec.size == len(body)
    assert s.get(rec.sha256) == body and s.exists(rec.sha256)
    assert s.audit()["ok"]


def test_a_large_payload_and_a_bytearray_are_stored_byte_for_byte(tmp_path):
    s = RawStore(tmp_path)
    big = os.urandom(8 * 1024 * 1024)
    rec = s.put(big, **KW)
    assert s.get(rec.sha256) == big
    assert s.put(bytearray(b"abc"), **KW).sha256 == sha(b"abc")
    for bad in ("text", None, 5, [1], {"a": 1}):
        with pytest.raises(RawStoreError):
            s.put(bad, **KW)


def test_identical_put_is_idempotent_and_does_not_rewrite_the_object_or_record(tmp_path):
    s = RawStore(tmp_path)
    a = s.put(b"same", **KW)
    p = obj_path(s, a.sha256)
    before = (p.stat().st_ino, p.stat().st_mtime_ns)
    b = s.put(b"same", **KW)
    assert a == b and (p.stat().st_ino, p.stat().st_mtime_ns) == before
    assert len(list((tmp_path / "objects").rglob("*"))) == 2 and len(list((tmp_path / "fetches").glob("*.json"))) == 1
    c = s.put(b"same", **{**KW, "retrieved_at": "2026-12-23T11:00:00Z"})                          # a new fetch of the same bytes: the same object, a new record
    assert c.sha256 == a.sha256 and c.fetch_id != a.fetch_id
    assert len(list((tmp_path / "fetches").glob("*.json"))) == 2 and s.audit()["objects"] == 1


def test_objects_are_read_only_and_there_is_no_update_or_delete_method(tmp_path):
    s = RawStore(tmp_path)
    rec = s.put(b"x", **KW)
    mode = stat.S_IMODE(obj_path(s, rec.sha256).stat().st_mode)
    assert mode & 0o222 == 0, oct(mode)
    public = {n for n in dir(RawStore) if not n.startswith("_")}
    assert not {n for n in public if any(w in n.lower() for w in ("delete", "remove", "update", "overwrite", "unlink", "purge", "clear", "rewrite", "set", "replace", "pop"))}, public
    for fn in ("put", "get", "exists", "record", "records", "audit", "export_bundle"):
        assert fn in public


def test_a_put_of_different_bytes_never_changes_an_earlier_object(tmp_path):
    s = RawStore(tmp_path)
    first = s.put(b"one", **KW)
    snap = {p: p.read_bytes() for p in (tmp_path / "objects").rglob("*") if p.is_file()}
    s.put(b"two", **KW)
    s.put(b"one", **{**KW, "retrieved_at": "2026-12-24"})
    for p, content in snap.items():
        assert p.read_bytes() == content
    assert s.get(first.sha256) == b"one"


# ------------------------------------------------------------------ tamper, corrupt, delete: detection
def test_flipping_one_byte_in_an_object_is_refused_by_get_and_found_by_audit(tmp_path):
    s = RawStore(tmp_path)
    rec = s.put(b"abcdefgh", **KW)
    p = obj_path(s, rec.sha256)
    p.chmod(0o644)
    data = bytearray(p.read_bytes())
    data[3] ^= 0x01
    p.write_bytes(bytes(data))
    with pytest.raises(RawStoreCorruption):
        s.get(rec.sha256)
    a = s.audit()
    assert not a["ok"] and "object_corrupt" in kinds(s)
    with pytest.raises(RawStoreCorruption):
        s.put(b"abcdefgh", **{**KW, "retrieved_at": "2026-12-25"})                                  # a corrupt stored object is never silently accepted as the duplicate


@pytest.mark.parametrize("mutate,expect", [
    (lambda b: b[:-1], "object_corrupt"), (lambda b: b + b"x", "object_corrupt"), (lambda b: b"", "object_corrupt"), (lambda b: b[::-1], "object_corrupt")])
def test_truncation_append_and_blanking_of_an_object_are_detected(tmp_path, mutate, expect):
    s = RawStore(tmp_path)
    rec = s.put(b"payload-123", **KW)
    p = obj_path(s, rec.sha256)
    p.chmod(0o644)
    p.write_bytes(mutate(p.read_bytes()))
    assert expect in kinds(s) and not s.audit()["ok"]


def test_deleting_an_object_is_detected_as_missing(tmp_path):
    s = RawStore(tmp_path)
    rec = s.put(b"to-be-lost", **KW)
    obj_path(s, rec.sha256).unlink()
    assert "object_missing" in kinds(s) and not s.audit()["ok"]
    with pytest.raises(RawStoreError):
        s.get(rec.sha256)


def test_editing_a_fetch_record_is_detected_and_get_by_id_refuses_it(tmp_path):
    s = RawStore(tmp_path)
    rec = s.put(b"abc", **KW)
    rp = tmp_path / "fetches" / f"{rec.fetch_id}.json"
    rp.chmod(0o644)
    d = json.loads(rp.read_text())
    for key, val in (("http_status", 500), ("provider", "yahoo"), ("size", 99), ("retrieved_at", "2020-01-01T00:00:00.000Z"), ("origin", "historical")):
        e = dict(d)
        e[key] = val
        rp.write_text(json.dumps(e))
        assert not s.audit()["ok"], key
        with pytest.raises(RawStoreCorruption):
            s.record(rec.fetch_id)
    rp.write_text("{truncated")
    assert "record_unreadable" in kinds(s)
    rp.write_text(json.dumps(d))
    assert s.audit()["ok"]


def test_a_record_that_points_at_another_objects_hash_or_size_is_found(tmp_path):
    s = RawStore(tmp_path)
    a = s.put(b"aaaa", **KW)
    s.put(b"bb", **{**KW, "endpoint": "sim://y"})
    # shrink the object file but keep its name: size mismatch and corruption
    p = obj_path(s, a.sha256)
    p.chmod(0o644)
    p.write_bytes(b"aaa")
    k = kinds(s)
    assert "object_corrupt" in k and "size_mismatch" in k


def test_stray_files_and_temporary_leftovers_are_reported(tmp_path):
    s = RawStore(tmp_path)
    s.put(b"x", **KW)
    (tmp_path / "objects" / "zz").mkdir()
    (tmp_path / "objects" / "zz" / "notasha").write_bytes(b"!")
    (tmp_path / "fetches" / ".tmp-deadbeef").write_bytes(b"half")
    (tmp_path / "README").write_text("hi")
    assert {"stray_file", "temporary_file"} <= kinds(s) and not s.audit()["ok"]


def test_a_misplaced_object_in_the_wrong_shard_directory_is_a_stray(tmp_path):
    s = RawStore(tmp_path)
    h = sha(b"misplaced")
    wrong = tmp_path / "objects" / ("00" if h[:2] != "00" else "01")
    wrong.mkdir(parents=True)
    (wrong / h).write_bytes(b"misplaced")
    assert "stray_file" in kinds(s)


def test_deleting_a_fetch_record_is_only_an_orphan_note_not_an_audit_failure__documented_limit(tmp_path):
    """Characterisation, not a pin: with no journal the store cannot tell an interrupted put (object written first) from a deleted record, so audit reports ``orphan_object`` and stays ok."""
    s = RawStore(tmp_path)
    rec = s.put(b"abc", **KW)
    (tmp_path / "fetches" / f"{rec.fetch_id}.json").unlink()
    a = s.audit()
    assert "orphan_object" in kinds(s) and a["ok"] is True
    assert s.records() == []


# ------------------------------------------------------------------ path traversal and hostile keys
@pytest.mark.parametrize("hostile", ["../../etc/passwd", "../" + "a" * 64, "A" * 64, "g" * 64, "a" * 63, "a" * 65, "", " " + "a" * 63, "a" * 62 + "/.", None, 5, b"x", "ab/" + "c" * 61])
def test_get_exists_and_record_refuse_anything_but_a_lowercase_hex_digest(tmp_path, hostile):
    s = RawStore(tmp_path)
    s.put(b"x", **KW)
    with pytest.raises(RawStoreError):
        s.get(hostile)
    with pytest.raises(RawStoreError):
        s.exists(hostile)
    with pytest.raises(RawStoreError):
        s.record(hostile)


def test_hostile_provider_dataset_endpoint_and_params_never_touch_the_filesystem_outside_the_root(tmp_path):
    s = RawStore(tmp_path / "root")
    for prov, ds in (("../x", "fundamentals"), ("simulated", "../../fundamentals"), ("simulated\x00", "fundamentals"), ("", ""), ("simulated", "fundamentals/../..")):
        with pytest.raises(Exception) as e:
            s.put(b"x", provider=prov, dataset=ds, endpoint="e", retrieved_at="2026-12-23")
        assert isinstance(e.value, ValueError)
    rec = s.put(b"x", provider="simulated", dataset="fundamentals", endpoint="../../../etc/passwd?x=../..", params={"../k": "../v", "a\x00b": "c"}, retrieved_at="2026-12-23")
    assert s.audit()["ok"]
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert all((tmp_path / "root") in p.parents for p in files), files
    assert rec.endpoint.startswith("../../../etc/passwd")                                           # kept as text metadata, never used as a path
    assert not s.root.parent.joinpath("etc").exists()


def test_a_symlinked_object_directory_is_not_followed_out_of_the_store_by_get(tmp_path):
    s = RawStore(tmp_path / "root")
    rec = s.put(b"inside", **KW)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / rec.sha256).write_bytes(b"not the same bytes")
    shard = obj_path(s, rec.sha256).parent
    for p in shard.iterdir():
        p.chmod(0o644)
        p.unlink()
    shard.rmdir()
    os.symlink(outside, shard)
    with pytest.raises(RawStoreCorruption):
        s.get(rec.sha256)                                                                          # the bytes behind the link do not hash to the name: refused


# ------------------------------------------------------------------ atomicity under an interrupted write
def test_a_crash_after_the_temporary_write_leaves_no_visible_partial_object_and_is_audited(tmp_path, monkeypatch):
    s = RawStore(tmp_path)

    def killed(*a, **k):
        raise KeyboardInterrupt("simulated kill between write and link")
    monkeypatch.setattr(os, "link", killed)
    with pytest.raises(KeyboardInterrupt):
        s.put(b"half-done", **KW)
    monkeypatch.undo()
    assert not obj_path(s, sha(b"half-done")).exists()                                              # nothing at the content address
    assert not s.exists(sha(b"half-done"))
    # the temporary file is cleaned by the finally clause; if a hard kill (SIGKILL) left one, audit reports it
    (tmp_path / "objects" / sha(b"half-done")[:2] / ".tmp-abc").write_bytes(b"half")
    assert "temporary_file" in kinds(s)
    ok = s.put(b"half-done", **KW)                                                                  # the next put succeeds: a stale temporary file blocks nothing
    assert s.get(ok.sha256) == b"half-done"


def test_a_crash_between_the_object_and_the_fetch_record_leaves_an_orphan_that_a_retry_completes(tmp_path, monkeypatch):
    s = RawStore(tmp_path)
    real = RawStore._create
    calls = {"n": 0}

    def flaky(path, data):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("killed before the record")
        return real(path, data)
    monkeypatch.setattr(RawStore, "_create", staticmethod(flaky))
    with pytest.raises(KeyboardInterrupt):
        s.put(b"obj-first", **KW)
    monkeypatch.undo()
    assert s.exists(sha(b"obj-first")) and s.records() == []
    a = s.audit()
    assert a["ok"] and any(p["kind"] == "orphan_object" for p in a["problems"])
    rec = s.put(b"obj-first", **KW)
    assert s.audit()["problems"] == [] and s.record(rec.fetch_id).sha256 == rec.sha256


def test_the_object_is_hashed_after_a_full_write_a_short_write_cannot_be_linked_under_the_right_name(tmp_path, monkeypatch):
    s = RawStore(tmp_path)
    real_fdopen = os.fdopen

    class Short:
        def __init__(self, fh):
            self.fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.fh.close()

        def write(self, data):
            return self.fh.write(data[: len(data) // 2])

        def flush(self):
            self.fh.flush()

        def fileno(self):
            return self.fh.fileno()
    monkeypatch.setattr(os, "fdopen", lambda fd, mode: Short(real_fdopen(fd, mode)))
    s.put(b"0123456789", **KW)                                                                      # a (simulated) short write is not noticed at put time ...
    monkeypatch.undo()
    assert not s.audit()["ok"] and "object_corrupt" in kinds(s)                                     # ... but it is always found by audit and get
    with pytest.raises(RawStoreCorruption):
        s.get(sha(b"0123456789"))


# ------------------------------------------------------------------ concurrency
def _proc_put(args):
    root, i = args
    s = RawStore(root)
    return s.put(b"shared-body", provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23T10:00:00Z", params={"w": i}).fetch_id


def test_threads_writing_the_same_and_different_bytes_leave_a_consistent_store(tmp_path):
    s = RawStore(tmp_path)
    errors, out = [], []

    def work(i):
        try:
            for j in range(15):
                out.append(s.put(b"shared" if j % 2 else f"own-{i}-{j}".encode(), **{**KW, "params": {"t": i}}).sha256)
        except BaseException as e:      # noqa: BLE001
            errors.append(e)
    ts = [threading.Thread(target=work, args=(i,)) for i in range(12)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    a = s.audit()
    assert a["ok"] and not [p for p in a["problems"] if p["kind"] != "orphan_object"] and a["objects"] == 1 + 12 * 8 and a["fetch_records"] >= a["objects"]
    assert all(s.get(h) for h in set(out))


def test_processes_writing_identical_bytes_converge_on_one_object_and_leave_no_temporary_files(tmp_path):
    ctx = mp.get_context("fork")
    with ctx.Pool(4) as pool:
        ids = pool.map(_proc_put, [(str(tmp_path), i) for i in range(24)])
    s = RawStore(tmp_path)
    a = s.audit()
    assert a["ok"] and a["problems"] == [] and a["objects"] == 1 and a["fetch_records"] == len(set(ids)) == 24
    assert s.get(sha(b"shared-body")) == b"shared-body"


def test_racing_identical_complete_puts_return_equal_records(tmp_path):
    s = RawStore(tmp_path)
    res = []
    bar = threading.Barrier(8)

    def go():
        bar.wait()
        res.append(s.put(b"same-everything", **KW))
    ts = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len({r.fetch_id for r in res}) == 1 and s.audit()["problems"] == []


# ------------------------------------------------------------------ metadata: secrets, time facts, status
def test_configured_secrets_never_reach_metadata_in_endpoint_params_or_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("MASSIVE_API_KEY", "ENVSECRET-9f3a77")
    s = RawStore(tmp_path)
    secret = "ENVSECRET-9f3a77"
    rec = s.put(b"body", provider="massive", dataset="stocks_bars", retrieved_at="2026-12-23",
                endpoint=f"https://api.example.invalid/v2/{secret}/bars?apiKey={secret}&x=1&token=abc12345", params={"k": secret, "apiKey": secret, "note": f"prefix-{secret}-suffix", secret: 1, "n": 5, "flag": True},
                secrets=("EXTRA-SECRET-1", ))
    text = Path(tmp_path / "fetches" / f"{rec.fetch_id}.json").read_text()
    assert secret not in text and "abc12345" not in text and "EXTRA-SECRET" not in text
    assert rec.params["n"] == 5 and rec.params["flag"] is True
    from urllib.parse import quote
    rec2 = s.put(b"body2", provider="massive", dataset="stocks_bars", retrieved_at="2026-12-23", endpoint="https://h.invalid/?q=x", params={"p": quote("a b&c=d/e", safe="")}, secrets=("a b&c=d/e",))
    assert "a b" not in json.dumps(rec2.as_dict()) and "a%20b" not in json.dumps(rec2.as_dict())


def test_userinfo_and_fragment_credentials_in_the_endpoint_are_dropped(tmp_path):
    s = RawStore(tmp_path)
    rec = s.put(b"b", endpoint="https://user:pa55w0rd@host.invalid/p?a=1#access_token=zzz", **{k: v for k, v in KW.items() if k != "endpoint"})
    d = json.dumps(rec.as_dict())
    assert "pa55w0rd" not in d and "zzz" not in d and "user:" not in d


@pytest.mark.parametrize("name", ["api_key", "apikey", "api-key", "token", "access_token", "password", "secret", "signature", "Authorization", "bearer", "sig", "X-API-KEY"])
def test_credential_named_parameters_are_masked(tmp_path, name):
    s = RawStore(tmp_path)
    rec = s.put(b"b", params={name: "VALUE-LEAK-123456"}, **KW)
    assert "VALUE-LEAK" not in json.dumps(rec.as_dict())


def test_time_facts_stay_separate_and_impossible_orders_are_refused(tmp_path):
    s = RawStore(tmp_path)
    t = {"event_time": "2026-12-20T15:00:00Z", "valid_time": "2026-12-19T00:00:00Z", "publication_time": "2026-12-21T08:00:00Z", "known_time": "2026-12-21T09:00:00Z",
         "available_at": "2026-12-21T09:30:00Z", "revision": 2, "ingestion_time": "2026-12-23T12:00:00Z"}
    rec = s.put(b"b", temporal=t, **KW)
    assert rec.temporal["event_time"].startswith("2026-12-20T15") and rec.temporal["publication_time"].startswith("2026-12-21T08") and rec.retrieved_at.startswith("2026-12-23T10")
    assert len({rec.temporal[k] for k in ("event_time", "valid_time", "publication_time", "known_time", "available_at")}) == 5          # never conflated or defaulted from one another
    assert "known_time" not in s.put(b"c", temporal={"event_time": "2026-12-20T00:00:00Z"}, **KW).temporal                              # a missing fact is not filled from another
    for bad in ({"publication_time": "2026-12-24T00:00:00Z"}, {"publication_time": "2026-12-22T00:00:00Z", "available_at": "2026-12-21T00:00:00Z"}, {"ingestion_time": "2026-12-23T09:00:00Z"},
                {"revision": True}, {"revision": 1.5}, {"revision": None, "bogus": 1}, {"event_time": "yesterday"}, {"event_time": 1700000000}, {"event_time": 1.5e9}, {"valid_time": "2026-13-45"}):
        with pytest.raises(RawStoreError):
            s.put(b"d", temporal=bad, **KW)


@pytest.mark.parametrize("bad", ["now", "today", "", None, True, 1700000000, 1.7e9, "not a time", "2026-02-30", [], {}])
def test_retrieved_at_is_required_and_wall_clock_words_and_numbers_are_refused(tmp_path, bad):
    s = RawStore(tmp_path)
    with pytest.raises(RawStoreError):
        s.put(b"x", **{**KW, "retrieved_at": bad})


def test_retrieved_at_is_normalised_to_utc(tmp_path):
    s = RawStore(tmp_path)
    rec = s.put(b"x", **{**KW, "retrieved_at": "2026-12-23T10:00:00+05:00"})
    assert rec.retrieved_at == "2026-12-23T05:00:00.000Z"


@pytest.mark.parametrize("st", [99, 600, True, "200", 200.0, None, -1])
def test_http_status_must_be_an_integer_status_code(tmp_path, st):
    with pytest.raises(RawStoreError):
        RawStore(tmp_path).put(b"x", http_status=st, **KW)


def test_origin_comes_from_the_registry_and_an_unregistered_provider_cannot_store(tmp_path):
    s = RawStore(tmp_path)
    assert s.put(b"x", **KW).origin == "synthetic"
    assert s.put(b"x", provider="yahoo", dataset="equity_etf_daily", endpoint="https://x.invalid", retrieved_at="2026-12-23").origin == "historical"
    with pytest.raises(ValueError):
        s.put(b"x", provider="nobody", dataset="nothing", endpoint="e", retrieved_at="2026-12-23")
    assert s.audit()["objects"] == 1


def test_audit_of_an_absent_root_is_an_empty_ok_store_and_audit_is_read_only(tmp_path):
    s = RawStore(tmp_path / "nothing-here")
    a = s.audit()
    assert a["ok"] and a["objects"] == 0 and not (tmp_path / "nothing-here").exists()
    s2 = RawStore(tmp_path / "x")
    s2.put(b"x", **KW)
    snap = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in (tmp_path / "x").rglob("*") if p.is_file()}
    s2.audit()
    assert snap == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in (tmp_path / "x").rglob("*") if p.is_file()}


def test_cli_audit_exit_codes(tmp_path, capsys):
    from src.dataplatform.__main__ import main
    s = RawStore(tmp_path)
    rec = s.put(b"abc", **KW)
    assert main(["audit", str(tmp_path)]) == 0
    p = obj_path(s, rec.sha256)
    p.chmod(0o644)
    p.write_bytes(b"abd")
    assert main(["audit", str(tmp_path)]) == 1
    assert json.loads(capsys.readouterr().out.split("\n}\n")[-2] + "\n}")["ok"] is False


def test_records_listing_is_ordered_and_filters_work(tmp_path):
    s = RawStore(tmp_path)
    s.put(b"a", **{**KW, "retrieved_at": "2026-12-23T12:00:00Z"})
    s.put(b"b", **{**KW, "retrieved_at": "2026-12-23T09:00:00Z"})
    s.put(b"c", provider="yahoo", dataset="equity_etf_daily", endpoint="e", retrieved_at="2026-12-23")
    r = s.records("simulated")
    assert [x.retrieved_at for x in r] == sorted(x.retrieved_at for x in r) and len(r) == 2 and len(s.records()) == 3
