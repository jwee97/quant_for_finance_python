"""Independent verification of the Research Observatory API (MASTER_SPEC sections 20 and 23): strict typing and fuzz over real HTTP, pagination and sorting against an independent expectation, the
background scan under concurrency and failure, and the invented-year defect.  Written by the verifier."""

from __future__ import annotations

import json
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest

from src.research import observatory as ob
from src.research import verification_coverage as vc
from src.utils.config import load_config
from src.webapp import observatory_api as oapi
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch

P = "/api/observatory/"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("vobs_root"), config)
    bundle = make_bundle(n_assets=3, n=300, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("vobs_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    running.app = app
    yield running
    running.stop()


def _strict(raw: bytes):
    def refuse(token):
        raise AssertionError(f"non-JSON number {token} in a reply")
    return json.loads(raw, parse_constant=refuse)


def call(live, path, body=None, raw=None, headers=None, method=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    h = {"X-Token": live.token, **(headers or {})}
    if data is not None and "Content-Type" not in h:
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(live.url.rstrip("/") + path, data=data, headers=h, method=method or ("POST" if data is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, _strict(r.read())
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, _strict(body)
        except ValueError:
            return e.code, body


def all_rows(live, **params):
    rows, off = [], 0
    while True:
        s, out = call(live, P + "papers?" + urllib.parse.urlencode({**params, "limit": 200, "offset": off}))
        assert s == 200
        rows += out["rows"]
        off += 200
        if off >= out["total"]:
            return out["total"], rows


# ---------------------------------------------------------------------------------------------------------------------- strict typing
def test_every_json_type_confusion_on_every_numeric_and_boolean_field_is_a_400_never_a_500(live):
    nums = ["limit", "offset", "section"]
    junk = [True, False, None, "5", "", 5.5, 5.0, 1e300, -1, 0, 10 ** 30, [5], {"a": 5}, [], {}, "NaN", "Infinity", "٣", " 5", "5 ", "+5", "05"]
    n_400 = 0
    for key in nums:
        for v in junk:
            s, out = call(live, P + "papers", {key: v})
            assert s in (200, 400), (key, v, s, out)
            if key == "limit" and v in (0, -1) or not (isinstance(v, int) and not isinstance(v, bool)):
                assert s == 400, (key, v, s)
            n_400 += s == 400
    for key in ("has_tests", "has_implementation"):
        for v in [1, 0, "true", "false", "True", None, [], {}, 1.0, "yes"]:
            assert call(live, P + "papers", {key: v})[0] == 400, (key, v)
    for key in ("q", "reading_depth", "maturity", "publication_status", "replication_status", "topic", "sort", "order"):
        for v in [True, 1, 1.5, None, [], {}, ["a"], {"a": 1}]:
            assert call(live, P + "papers", {key: v})[0] == 400, (key, v)
    assert n_400 > 40


def test_raw_json_edge_cases_never_500(live):
    deep = ("[" * 150_000).encode()
    cases = [b'{"limit": 1e999}', b'{"limit": -1e999}', b'{"limit": NaN}', b'{"limit": 5, "limit": "x"}', b'{"q": "\\ud800"}', b'{"q": "\\u0000"}', b'{"q": "\xff\xfe"}', b"", b"   ", b"{}", b"[]", b'"x"', b"123",
             b'{"limit": 00005}', b'{"limit": 5e0}', b'{"limit": 0x10}', b"{'limit': 5}", b'{"limit": 5,}', deep, b"\x00" * 10, b'{"q": "' + b"a" * 190_000 + b'"}']
    for raw in cases:
        s, out = call(live, P + "papers", raw=raw)
        assert s in (200, 400, 413), (raw[:40], s)
    assert call(live, P + "papers", raw=b'{"limit": 5, "limit": 7}')[1]["limit"] == 7                           # a duplicated key: the last wins, as in every JSON parser
    assert call(live, P + "papers", raw=b'{"q": "hawkes"}', headers={"Content-Type": "text/plain"})[0] == 415
    assert call(live, P + "papers", raw=b'{"q": "hawkes"}', headers={"Content-Type": "application/json; charset=utf-16"})[0] in (200, 400)
    big = call(live, P + "papers", raw=b'{"q": "' + b"a" * 250_000 + b'"}')
    assert big[0] == 413


def test_query_string_edge_cases_duplicates_unicode_digits_and_encodings(live):
    ok = call(live, P + "papers?limit=1&limit=2")
    assert ok[0] == 200 and ok[1]["limit"] == 2                                                              # the server keeps the last value
    for bad in ("limit=%D9%A3", "limit=+5", "limit=%205", "limit=5%20", "limit=5.0", "limit=1e2", "limit=0x10", "limit=-1", "limit=0", "limit=201", "limit=1000000", "limit=", "offset=-0",
                "section=0", "section=41", "section=%EF%BC%91%EF%BC%92", "has_tests=True", "has_tests=1", "has_tests=", "sort=ID", "order=ASC", "topic=", "q=%00", "q=%1f", "q=" + "a" * 201):
        s, out = call(live, P + "papers?" + bad)
        assert s == 400, (bad, s, out if s != 400 else "")
    for fine in ("limit=000005", "limit=200", "offset=0", "offset=100000", "q=" + "a" * 200, "q=%E2%98%83", "q=Cand%C3%A8s", "q=%20%20", "section=20"):
        s, out = call(live, P + "papers?" + fine)
        assert s == 200, (fine, s, out)
    assert call(live, P + "papers?offset=100001")[0] == 400
    s, out = call(live, P + "papers?offset=100000")
    assert s == 200 and out["rows"] == []


def test_fuzz_of_all_routes_with_random_parameter_soup_never_returns_5xx(live):
    rnd = random.Random(20261214)
    paths = ["catalog", "papers", "paper", "coverage", "verification", "verification/family", "nonexistent", "papers/", "paper/RC4", "../papers", "papers%00"]
    keys = ["q", "limit", "offset", "section", "sort", "order", "topic", "reading_depth", "maturity", "publication_status", "replication_status", "has_tests", "has_implementation", "id", "name", "x", "", "q ", "Q"]
    vals = ["", "0", "-1", "1e9", "NaN", "inf", "true", "false", "null", "%00", "%ff%fe", "%EF%BF%BD", "a" * 400, "RC4", "R9", "derivatives", "(root)", "webapp", "year", "asc", "desc", "99999999999999999999999",
            "5.5", "☃", "' OR 1=1 --", "<script>alert(1)</script>", "../../etc/passwd", "{{7*7}}", "${jndi:x}", "%", "%zz", "+", "&&&", "=", "a=b=c"]
    seen = {}
    for _ in range(300):
        p = rnd.choice(paths)
        q = "&".join(f"{urllib.parse.quote(rnd.choice(keys), safe='%')}={urllib.parse.quote(rnd.choice(vals), safe='%+')}" for _ in range(rnd.randint(0, 5)))
        s, out = call(live, P + p + ("?" + q if q else ""))
        seen[s] = seen.get(s, 0) + 1
        assert s < 500, (p, q, s, out)
    assert seen.get(200) and seen.get(400)


def test_wrong_methods_and_missing_token_are_refused_not_served(live):
    s, _ = call(live, P + "papers", raw=b"{}", method="PUT")
    assert s in (400, 404, 405, 501)
    req = urllib.request.Request(live.url.rstrip("/") + P + "papers?limit=1")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=30)
    assert e.value.code in (401, 403)
    s, _ = call(live, P + "catalog", raw=b"{}")
    assert s in (404, 405)                                                      # catalog is GET-only


# ------------------------------------------------------------------------------------------------------- search semantics and pagination
def test_pagination_covers_the_whole_registry_exactly_once_and_totals_are_consistent(live):
    total, rows = all_rows(live)
    assert total == 240 and len(rows) == 240 and len({r["id"] for r in rows}) == 240
    pieces, off = [], 0
    while True:
        s, out = call(live, P + f"papers?limit=37&offset={off}")
        pieces += out["rows"]
        off += 37
        if off >= out["total"]:
            break
    assert [r["id"] for r in pieces] == [r["id"] for r in rows]
    s, out = call(live, P + "papers?limit=200&offset=239")
    assert len(out["rows"]) == 1 and out["total"] == 240


def test_filters_agree_with_the_facets_and_with_an_independent_count(live):
    cat = call(live, P + "catalog")[1]["facets"]
    for key in ("reading_depth", "maturity", "publication_status", "replication_status"):
        for val, n in cat[key].items():
            s, out = call(live, P + f"papers?{key}={val}&limit=1")
            assert s == 200 and out["total"] == n, (key, val)
    for val, n in cat["topics"].items():
        assert call(live, P + "papers?" + urllib.parse.urlencode({"topic": val, "limit": 1}))[1]["total"] == n
    for sec, n in cat["spec_sections"].items():
        assert call(live, P + f"papers?section={sec}&limit=1")[1]["total"] == n
    both = call(live, P + "papers?reading_depth=abstract_only&maturity=preliminary&limit=200")[1]
    assert all(r["reading_depth"] == "abstract_only" and r["maturity"] == "preliminary" for r in both["rows"])
    assert call(live, P + "papers?has_tests=true&limit=1")[1]["total"] + call(live, P + "papers?has_tests=false&limit=1")[1]["total"] == 240


def test_spec_sections_of_each_record_follow_the_registry_heading_independently():
    text = open(ob.REGISTRY, encoding="utf-8").read()
    group = None
    mismatches = []
    for line in text.split("\n"):
        if line.startswith("## "):
            group = line[3:]
        m = re.match(r"\|\s*([A-Z]{1,3}\d{1,3})\s*\|", line)
        if m and group:
            sec = sorted({int(x) for x in re.findall(r"[Ss]ections? (\d+)", group)} | {int(x) for x in re.findall(r"(?:Sections? \d+ and )(\d+)", group)})
            got = ob.get(m.group(1))["spec_sections"]
            if sec and got != sec:
                mismatches.append((m.group(1), group[:40], sec, got))
    assert mismatches == [], mismatches[:5]


def test_search_terms_are_and_ed_case_insensitive_and_whitespace_is_harmless(live):
    a = call(live, P + "papers?" + urllib.parse.urlencode({"q": "HAWKES  processes", "limit": 200}))[1]
    b = call(live, P + "papers?" + urllib.parse.urlencode({"q": "processes hawkes", "limit": 200}))[1]
    assert a["total"] == b["total"] > 0
    only = call(live, P + "papers?" + urllib.parse.urlencode({"q": "hawkes", "limit": 200}))[1]
    assert a["total"] <= only["total"]
    assert call(live, P + "papers?" + urllib.parse.urlencode({"q": "hawkes zzzzqqqq", "limit": 5}))[1]["total"] == 0
    assert call(live, P + "papers?" + urllib.parse.urlencode({"q": "   ", "limit": 1}))[1]["total"] == 240
    assert call(live, P + "papers?q=OB1&limit=5")[1]["rows"][0]["id"] == "OB1"


def test_every_sort_is_ordered_by_its_key_in_both_directions(live):
    rank = {k: i for i, k in enumerate(ob.READING)}
    for sort in ob.SORTS:
        for order in ("asc", "desc"):
            total, rows = all_rows(live, sort=sort, order=order)
            assert total == 240
            if sort == "reading_depth":
                keys = [rank[r["reading_depth"]] for r in rows]
            elif sort == "completeness":
                keys = [-r["recorded_fields"] for r in rows]
            elif sort == "maturity":
                keys = [r["maturity"] for r in rows]
            elif sort == "section":
                keys = [min(r["spec_sections"]) if r["spec_sections"] else 999 for r in rows]
            elif sort == "id":
                keys = [(re.sub(r"\d", "", r["id"]), int(re.sub(r"\D", "", r["id"]))) for r in rows]
            else:
                continue
            assert keys == sorted(keys, reverse=(order == "desc")), (sort, order)


@pytest.mark.xfail(strict=True, reason="DEFECT: sorting by year DESCENDING lists the three records with no year (DL2, X8, SY18) FIRST (the key is (year is None, year) and reverse=True flips it), so "
                   "'newest first' starts with undated rows.")
def test_sorting_by_year_descending_does_not_put_undated_rows_first(live):
    total, rows = all_rows(live, sort="year", order="desc")
    assert rows[0]["year"] is not None


def test_sorting_by_year_ascending_puts_undated_rows_last(live):
    total, rows = all_rows(live, sort="year", order="asc")
    ys = [r["year"] for r in rows]
    dated = [y for y in ys if y is not None]
    assert ys[: len(dated)] == dated == sorted(dated) and all(y is None for y in ys[len(dated):])


@pytest.mark.xfail(strict=True, reason="DEFECT (invented facts): the displayed publication year is the MINIMUM four-digit number 16xx-20xx anywhere in the reference text, so arXiv identifiers and page numbers become "
                   "years: RC6 'arXiv:1610.08104' shows year 1610, ML23 1601, ML24 1603, AM10 1610, N7 1609, SY1 1705 ... (13 records show a year before 1800) and 35 records show a year that is not a "
                   "year in their reference (R1 2010 for a 2024 paper, OB4 2017 for RFS 2020). The year badge in the list and the 'year' sort are wrong for them; the registry states no such year.")
def test_no_record_shows_a_year_that_is_an_arxiv_number_or_a_page_number(live):
    total, rows = all_rows(live)
    absurd = [(r["id"], r["year"]) for r in rows if r["year"] and r["year"] < 1800]
    assert absurd == [], absurd


def test_most_years_are_right_but_the_number_that_are_wrong_is_known():
    """The measured extent of the year defect: 35 of 237 dated rows have a year that does not occur as a stand-alone year in the reference (arXiv id / page number / earliest of several)."""
    wrong = 0
    for r in ob.records():
        ref = r["fields"]["bibliographic_information"]["value"]
        if r["year"] is None:
            continue
        stripped = re.sub(r"arXiv[: ]\s*\d{4}\.\d{4,5}", "", ref)
        if not re.search(r"(?<![\d.:\-–])" + str(r["year"]) + r"(?![\d.])", stripped):
            wrong += 1
    assert wrong == 35


# ------------------------------------------------------------------------------------------------------------------------ record detail
def test_record_ids_are_validated_and_unknown_ids_are_400s(live):
    for bad in ("", "r9", "R9;", "R9\n", "R 9", "R9 ", "ZZZ999", "R" * 50, "../etc", "%00", "R1000", "A", "9", "R9&id=R10", "R٩"):
        s, out = call(live, P + "paper?id=" + urllib.parse.quote(bad, safe=""))
        assert s == 400, (bad, s)
    s, out = call(live, P + "paper?id=ZZ99")
    assert s == 400 and "no registry row" in out["error"]
    ok = call(live, P + "paper?id=RC4")
    assert ok[0] == 200 and ok[1]["record"]["id"] == "RC4" and len(ok[1]["record"]["fields"]) == 20


def test_a_record_over_http_equals_the_module_record_and_carries_the_not_a_statement_about_the_paper_note(live):
    for rid in ("R9", "OB1", "DL2", "RC1", "AM8"):
        rec = call(live, P + f"paper?id={rid}")[1]["record"]
        assert rec == json.loads(json.dumps(ob.get(rid)))
        assert "does not establish" in rec["limitations_notice"]


# ---------------------------------------------------------------------------------------------- background scan, concurrency and failure
class _Req:
    pass


def _fresh_api():
    return oapi.ObservatoryApi(None, None)


def _quiesce():
    """Earlier tests hit the live server's /verification, which starts a background scan in the live API; wait for any such thread so one instance's behaviour is measured alone."""
    for t in [t for t in threading.enumerate() if t.name == "observatory-scan"]:
        t.join(timeout=180)


def test_a_cold_cache_answers_computing_at_once_starts_exactly_one_scan_and_ends_ready():
    _quiesce()
    vc._scan.cache_clear()
    vc._LAST[0] = None
    api = _fresh_api()
    replies, t0 = [], time.time()

    def hit():
        replies.append(api.verification({}))

    threads = [threading.Thread(target=hit) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    first = time.time() - t0
    states = [r["state"] if "state" in r else r["data"]["state"] if "data" in r else None for r in replies]
    assert first < 3.0, first                                                   # nobody waited for the scan
    assert all(s == "computing" for s in states) or states.count("ready") <= 1, states
    scans = [t for t in threading.enumerate() if t.name == "observatory-scan"]
    assert len(scans) <= 1
    deadline = time.time() + 120
    while time.time() < deadline:
        r = api.verification({})
        if (r.get("state") or r.get("data", {}).get("state")) == "ready":
            break
        time.sleep(0.5)
    else:
        pytest.fail("the scan never finished")
    took = api._job["seconds"]
    assert took is not None and took < 60, took                                    # the docs say about 12 s on a loaded machine; measured here: see the verification report
    again = time.time()
    r = api.verification({})
    assert time.time() - again < 2.0
    d = r.get("data", r)
    assert d["state"] == "ready" and d["totals"]["tests_scanned"] >= 10101 and d["measured_precision"]["categories"]["judged"] == 60


def test_a_failing_scan_is_reported_as_error_and_stays_error_until_the_files_change(monkeypatch):
    _quiesce()
    vc._scan.cache_clear()
    vc._LAST[0] = None
    calls = []

    def boom():
        calls.append(1)
        raise OSError("disk went away")

    monkeypatch.setattr(vc, "scan", boom)
    api = _fresh_api()
    r = api.verification({})
    d = r.get("data", r)
    assert d["state"] in ("computing", "error")
    for _ in range(100):
        time.sleep(0.1)
        if api._job["state"] != "computing":
            break
    d = api.verification({})
    d = d.get("data", d)
    assert d["state"] == "error" and "OSError" in d["error"] and "disk went away" in d["error"]
    fam = api.verification_family({"name": "webapp"})
    fam = fam.get("data", fam)
    assert fam["state"] == "error"
    n = len(calls)
    for _ in range(3):
        api.verification({})
    assert len(calls) == n, "a deterministic failure must not be retried in a loop"
    # recovery: the signature changes (a test file was touched) -> the scan is attempted again
    monkeypatch.setattr(vc, "_signature", lambda: ("changed", 1, "x"))
    api.verification({})
    for _ in range(100):
        time.sleep(0.1)
        if len(calls) > n:
            break
    assert len(calls) == n + 1


def test_a_transient_failure_is_not_retried_until_a_file_changes_documented_limit(monkeypatch):
    """The module says 'the scan is deterministic', so an error is sticky.  A transient I/O error (a test file being rewritten during the scan) therefore blocks the card until some file changes or the
    server restarts.  This test pins the behaviour so a later change is noticed; it is reported as a limitation, not as a failure."""
    _quiesce()
    vc._scan.cache_clear()
    vc._LAST[0] = None
    state = {"n": 0}
    real = vc.scan

    def flaky():
        state["n"] += 1
        if state["n"] == 1:
            raise OSError("transient")
        return real()

    monkeypatch.setattr(vc, "scan", flaky)
    api = _fresh_api()
    api.verification({})
    for _ in range(100):
        time.sleep(0.1)
        if api._job["state"] == "error":
            break
    for _ in range(3):
        api.verification({})
        time.sleep(0.2)
    assert state["n"] == 1 and api._job["state"] == "error"


def test_family_endpoint_validates_names_and_returns_an_existing_family(live):
    api = live.app.extra_get[P + "catalog"].__self__
    assert api._ready(block=True)
    for bad in ("", "x" * 41, "web app", "../x", "web;app", "WEBAPP", "nope", "webapp%00", "(root", "ml/ml", "ml\n"):
        s, out = call(live, P + "verification/family?name=" + urllib.parse.quote(bad, safe=""))
        assert s == 400, (bad, s)
    s, out = call(live, P + "verification/family?name=%28root%29")
    assert s == 200 and out["family_detail"]["family"] == "(root)"
    s, out = call(live, P + "verification/family?name=webapp")
    d = out["family_detail"]
    assert s == 200 and d["tests_direct"] > 1000 and set(d["examples"]) == set(vc.CATEGORY_KEYS) and all(len(v) <= 5 for v in d["examples"].values())
    assert call(live, P + "verification/family")[0] == 400 and call(live, P + "verification/family?name=ml&x=1")[0] == 400


def test_the_verification_payload_carries_the_reading_and_the_precision_so_counts_are_never_shown_alone(live):
    api = live.app.extra_get[P + "catalog"].__self__
    assert api._ready(block=True)
    s, v = call(live, P + "verification")
    assert s == 200 and v["state"] == "ready"
    assert "upper bound" in v["reading"] and "adequacy" in v["reading"] and "Only independent verification" in v["reading"]
    mp = v["measured_precision"]
    assert mp["note"].startswith("one judge") and mp["category_recall"]["recall"] is not None
    assert any("not a verdict" in n for n in v.get("notes", []))
    kinds = {f["kind"] for f in v["families"]}
    assert kinds == {"model", "infrastructure"}
