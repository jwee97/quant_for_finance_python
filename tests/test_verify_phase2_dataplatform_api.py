"""Independent verification of the /api/dataplatform/* routes (P24.01.01 route, P24.06.01 labels, rawstore audit) over REAL HTTP, with hostile-input fuzzing (>= 500 payloads, never a 500)."""
from __future__ import annotations

import copy
import json
import random
import urllib.error
import urllib.parse
import urllib.request

import pytest

from src.dataplatform import quality as Q
from src.dataplatform import registry as R
from src.dataplatform.rawstore import RawStore
from src.webapp import server
from tests.test_data_health import app  # noqa: F401  (fixture: an App over a temporary root)

D = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11"]
C = [100.0, 101.0, 100.5, 101.5, 102.0, 101.0, 101.2, 101.9]
BASE = {"dates": D, "close": C, "high": [c + 1 for c in C], "low": [c - 1 for c in C], "open": C, "volume": [1000.0] * 8, "asset_class": "equity", "as_of": "2024-01-12", "max_age_days": 5, "jump": 0.4, "stale_run": 5}


@pytest.fixture()
def live(app):  # noqa: F811
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def call(running, method, path, body=None, raw=None, headers=None):
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    req = urllib.request.Request(running.url.rstrip("/") + path, data=data, method=method, headers={"X-Token": running.token, "Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        txt = e.read()
        try:
            return e.code, json.loads(txt)
        except ValueError:
            return e.code, {"raw": txt[:200].decode("utf-8", "replace")}


def test_the_routes_require_the_token_and_the_routes_exist(live):
    req = urllib.request.Request(live.url.rstrip("/") + "/api/dataplatform/registry")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=10)
    assert e.value.code == 403
    for p in ("/api/dataplatform/registry", "/api/dataplatform/rawstore", "/api/dataplatform/quality"):
        assert call(live, "GET", p)[0] == 200
    assert call(live, "POST", "/api/dataplatform/registry", {})[0] in (404, 405)                    # no write route on the registry
    assert call(live, "POST", "/api/dataplatform/rawstore", {})[0] in (404, 405)                    # nor on the raw store: the API cannot put, update or delete
    for m in ("PUT", "DELETE", "PATCH"):
        assert call(live, m, "/api/dataplatform/rawstore", {})[0] in (404, 405, 501, 400)


def test_registry_route_returns_the_full_registry_and_labels_with_rights_and_quarantine(live):
    st, r = call(live, "GET", "/api/dataplatform/registry?as_of=2026-12-23")
    assert st == 200 and len(r["rows"]) == len(R.rows())
    for row in r["rows"]:
        assert set(row["rights"]) == set(R.OPERATIONS) and "licence" in row and row["origin"] in R.ORIGINS and row["capability_status"] in R.STATUSES
        assert row["quarantined"] == (not row["rights"]["redistribution"]["allowed"])
        for op, cell in row["rights"].items():
            if cell["value"] == "unknown":
                assert cell["allowed"] is False
    assert any("not legal advice" in n for n in r["notes"])


@pytest.mark.parametrize("as_of", ["now", "today", "garbage", "1700000000", "2026-13-40", "2026-12-23T25:00", "x" * 500, "%00", "2026-12-23\n", "٢٠٢٦-١٢-٢٣"])
def test_registry_as_of_hostile_values_are_400_not_500(live, as_of):
    st, _ = call(live, "GET", "/api/dataplatform/registry?as_of=" + urllib.parse.quote(as_of))
    assert st in (200, 400), st


def test_rawstore_route_is_read_only_and_reports_tampering(live, app):  # noqa: F811
    s = RawStore(app.root / "data" / "user" / "rawstore")
    rec = s.put(b"abc", provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23")
    st, r = call(live, "GET", "/api/dataplatform/rawstore")
    assert st == 200 and r["audit"]["ok"] and r["audit"]["objects"] == 1 and r["audit"]["root"] == "data/user/rawstore"
    p = app.root / "data" / "user" / "rawstore" / "objects" / rec.sha256[:2] / rec.sha256
    p.chmod(0o644)
    p.write_bytes(b"abd")
    st, r = call(live, "GET", "/api/dataplatform/rawstore")
    assert st == 200 and r["audit"]["ok"] is False and r["audit"]["problems"][0]["kind"] == "object_corrupt"
    p.unlink()
    assert call(live, "GET", "/api/dataplatform/rawstore")[1]["audit"]["problems"][0]["kind"] == "object_missing"


def test_quality_get_matrix_has_no_composite_score_and_the_uncalibrated_label_on_every_surface(live):
    st, r = call(live, "GET", "/api/dataplatform/quality?dataset=platform")
    assert st == 200 and r["composite_score"] is None and r["legacy_quality_score_label"] == "uncalibrated heuristic" and list(r["matrix"]) == list(Q.DIMENSIONS)
    for d in r["matrix"].values():
        assert len(d) in (3, 7, 3, 4, 6, 2)
    st, r = call(live, "POST", "/api/dataplatform/quality", BASE)
    assert st == 200 and r["composite_score"] is None and r["legacy_quality_score_label"] == "uncalibrated heuristic" and "uncalibrated" in json.dumps(r["legacy_quality_score"]).lower()
    assert r["source_class"] == "user_provided" and len(r["checks"]) == 25
    assert call(live, "GET", "/api/dataplatform/quality?dataset=nosuch")[0] == 400
    assert call(live, "GET", "/api/dataplatform/quality?dataset=platform&series=nosuch")[0] == 400


def test_quality_post_flags_planted_defects_end_to_end_and_changes_nothing_on_disk(live, app):  # noqa: F811
    assert not (app.root / "data" / "user" / "rawstore").exists()
    body = copy.deepcopy(BASE)
    body["close"][3] = -1.0
    body["volume"][2] = -4.0
    st, r = call(live, "POST", "/api/dataplatform/quality", body)
    flagged = {c["check"] for c in r["checks"] if c["applicable"] and c["n_flagged"]}
    assert st == 200 and {"non_positive_price", "negative_volume"} <= flagged
    assert not (app.root / "data" / "user" / "rawstore").exists() and not list(app.root.rglob("*quality*"))        # posting data stores nothing


STRICT = [
    ({"close": [1, True, 3, 4, 5, 6, 7, 8]}, "bool in a number list"), ({"close": C[:-1]}, "length"), ({"close": "abc"}, "string"), ({"close": [float("nan")] + C[1:]}, "NaN"),
    ({"close": [None] + C[1:]}, None), ({"dates": [20240102] + D[1:]}, "numeric date"), ({"dates": D[:-1] + ["2024-02-30"]}, "bad date"), ({"dates": []}, "empty"), ({"unknown_key": 1}, "unknown key"),
    ({"asset_class": "bitcoin"}, "choice"), ({"jump": True}, "bool"), ({"jump": 0}, "range"), ({"jump": "0.4"}, "type"), ({"stale_run": 1.5}, "int"), ({"stale_run": 10 ** 30}, "huge"),
    ({"max_age_days": -1}, "range"), ({"as_of": "now"}, "wall clock"), ({"as_of": 5}, "number"), ({"calendar": "MARS"}, "calendar"), ({"close": [10 ** 400] + C[1:]}, "huge number"),
    ({"close": [float("inf")] + C[1:]}, "inf"), ({"dates": D[:-1] + [None]}, "null date"), ({"dates": "2024-01-01"}, "scalar dates"),
]


@pytest.mark.parametrize("patch,why", STRICT)
def test_quality_post_strict_schema(live, patch, why):
    body = {**copy.deepcopy(BASE), **patch}
    raw = json.dumps(body).replace("[null", "[NaN") if (why == "NaN") else None
    if why == "inf":
        raw = json.dumps(body, allow_nan=True).encode()
    st, r = call(live, "POST", "/api/dataplatform/quality", None if raw else body, raw=raw.encode() if isinstance(raw, str) else raw)
    if why is None:
        assert st == 200                                                                           # null is the one spelling of a missing value
    else:
        assert st == 400 and "error" in r, (why, st, r)


def test_quality_post_caps_size_and_refuses_bodies_that_are_not_objects(live):
    big = {"dates": ["2024-01-02"] * 20001, "close": [1.0] * 20001}
    assert call(live, "POST", "/api/dataplatform/quality", big)[0] in (400, 413)
    for raw in (b"[]", b"5", b'"x"', b"null", b"{", b"\xff\xfe", b"[" * 100000, b'{"dates":' + b"[" * 5000 + b"]" * 5000 + b"}"):
        st, _ = call(live, "POST", "/api/dataplatform/quality", raw=raw)
        assert st in (400, 413), (raw[:20], st)


def _mutate(rng: random.Random, obj, depth=0):
    hostile = [None, True, False, 0, -1, 1.5, 10 ** 30, 1e308, -1e308, "", " ", "x" * 5000, "\u0000", "\n", "../..", "NaN", [], {}, [None], {"a": {"b": []}}, "2024-02-30", "now", "\u202e", 2 ** 63, -2 ** 63 - 1, "٣"]
    if isinstance(obj, dict) and obj and rng.random() < 0.8:
        k = rng.choice(sorted(obj))
        out = dict(obj)
        out[k] = _mutate(rng, obj[k], depth + 1) if rng.random() < 0.5 else rng.choice(hostile)
        if rng.random() < 0.2:
            out[rng.choice(["x", "__proto__", "\u0000", "close ", "constructor"])] = rng.choice(hostile)
        return out
    if isinstance(obj, list) and obj and rng.random() < 0.8:
        out = list(obj)
        out[rng.randrange(len(out))] = rng.choice(hostile)
        if rng.random() < 0.3:
            out = out[: rng.randrange(len(out))]
        return out
    return rng.choice(hostile)


def test_fuzz_700_hostile_quality_payloads_never_produce_a_500_and_the_server_survives(live):
    rng = random.Random(20261223)
    bad = []
    statuses = {}
    for i in range(700):
        body = _mutate(rng, copy.deepcopy(BASE))
        if rng.random() < 0.3:
            body = _mutate(rng, body)
        raw = json.dumps(body, allow_nan=True).encode() if rng.random() < 0.95 else None
        if raw is None:
            raw = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 60)))
        st, r = call(live, "POST", "/api/dataplatform/quality", raw=raw)
        statuses[st] = statuses.get(st, 0) + 1
        if st >= 500:
            bad.append((i, st, str(r)[:150], raw[:120]))
    assert not bad, bad[:5]
    assert set(statuses) <= {200, 400, 413}, statuses
    assert statuses.get(200, 0) > 0 and statuses.get(400, 0) > 100
    assert call(live, "GET", "/api/dataplatform/registry")[0] == 200


def test_fuzz_600_hostile_get_queries_never_produce_a_500(live):
    rng = random.Random(7)
    vals = ["", "x" * 3000, "%00", "../../etc/passwd", "platform", "market", "nosuch", "2026-12-23", "now", "\u202e", "a&b=c", "[]", "{}", "NaN", "%ff%fe", "' OR 1=1 --", "\n", "٣"]
    bad = []
    for i in range(600):
        path = rng.choice(["/api/dataplatform/registry", "/api/dataplatform/rawstore", "/api/dataplatform/quality"])
        q = "&".join(f"{rng.choice(['dataset', 'series', 'as_of', 'x', 'dataset', 'asset_class'])}={urllib.parse.quote(rng.choice(vals))}" for _ in range(rng.randrange(0, 4)))
        st, r = call(live, "GET", path + ("?" + q if q else ""))
        if st >= 500:
            bad.append((path, q[:100], st, str(r)[:100]))
    assert not bad, bad[:5]


def test_a_hostile_raw_store_on_disk_cannot_crash_the_audit_route(live, app):  # noqa: F811
    root = app.root / "data" / "user" / "rawstore"
    (root / "objects" / "aa").mkdir(parents=True)
    (root / "objects" / "aa" / ("a" * 64)).write_bytes(b"junk")
    (root / "fetches").mkdir()
    (root / "fetches" / (("b" * 64) + ".json")).write_text("{not json")
    (root / "fetches" / (("c" * 64) + ".json")).write_text(json.dumps({"fetch_id": "c" * 64, "record_sha256": "x"}))
    (root / "fetches" / (("e" * 64) + ".json")).write_bytes(b"\xff\xfe\x00")
    st, r = call(live, "GET", "/api/dataplatform/rawstore")
    assert st == 200 and not r["audit"]["ok"] and r["audit"]["errors"] >= 3
