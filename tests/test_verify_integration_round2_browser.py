"""Independent re-verification (round 2) of the browser side of S22.0.05: the content-hash marker of long carried texts ('#sha256:<hex>:<characters>') against Python on adversarial inputs, the sender fingerprint of the
EXACT posted {path, body} for the regime and execution hand-offs, and the legacy marker's listing. Written by the re-verifier. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import hashlib
import json
import re

import pytest

from src.webapp import handoff as hd
from tests import ux_probe as ux
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_handoffs_browser import PFE, _banner, _exec_run, _go, _regime_run  # noqa: F401
from tests.test_webapp_workspaces_browser import _start

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = _start(tmp_path_factory, "r2hand")
    yield running
    running.stop()


ADVERSARIAL = {
    "empty": "", "ascii": "a", "len55": "x" * 55, "len56": "x" * 56, "len63": "x" * 63, "len64": "x" * 64, "len65": "x" * 65, "len119": "y" * 119, "len120": "y" * 120, "len200": "z" * 200, "len201": "z" * 201,
    "unicode": "héllo wörld ñandú Ωμέγα 日本語テキスト العربية עברית " * 7, "emoji": "😀👨‍👩‍👧‍👦🇨🇭🏳️‍🌈" * 30, "crlf": "line1\r\nline2\r\n" * 40, "lone_cr": "a\rb\r" * 100, "nul": "a\x00b\x00" * 80,
    "combining": "e\u0301" * 150, "bom": "\ufeff" + "abc" * 70, "astral_edge": "\U0010ffff" * 150, "tabs": "\t \u00a0 \u2003 " * 40, "panel": "2020-01-02|SPY:0.5,TLT:-0.25,GLD:0.125;" * 400, "huge": "0123456789abcdef" * 62500,
}


def _py_hex(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def test_browser_sha256_equals_python_on_adversarial_inputs(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url, width=1000, height=700)
    try:
        got = pg.evaluate("(m) => Object.fromEntries(Object.entries(m).map(([k, v]) => [k, QL.handoff.sha256(v)]))", ADVERSARIAL)
        bad = {k: (got[k], _py_hex(v)) for k, v in ADVERSARIAL.items() if got[k] != _py_hex(v)}
        assert not bad, bad
        assert len(ADVERSARIAL["huge"]) == 1_000_000
    finally:
        pg.close()


def test_payload_marker_counts_code_points_like_python_and_the_server_compares_content(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url, width=1000, height=700)
    try:
        for name in ("emoji", "unicode", "crlf", "nul", "panel", "astral_edge", "combining", "len201", "huge"):
            text = ADVERSARIAL[name]
            pay = pg.evaluate("(t) => QL.handoffPayload({ id: 'fund_to_alpha', provenance: 'platform', fields: { ext_signal_text: t }, label: 'x' }, [['ext_signal_text', t]])", text)
            marker = pay["fields"]["ext_signal_text"]
            assert marker == f"#sha256:{_py_hex(text)}:{len(text)}", (name, marker[:100])               # Python len() is in code points, as the browser counts them
            assert hd.LONG_RE.match(marker)
            edited = text[:-1] + ("\u0661" if text[-1] != "\u0661" else "b")                           # a same-length, same-code-point-count edit of the last character
            for posted, want_modified in ((text, False), (edited, True)):
                out = hd.enforce({"id": "fund_to_alpha", "provenance": "platform", "sender_fingerprint": "", "fields": {"ext_signal_text": marker}, "label": "x", "expect": {}}, "alphaexp", "ic", "cross_section",
                                 {"source": "platform"}, {"ext_signal_text": posted, "source": "platform"})
                assert (out["fields_modified_after_hand_off"] == ["ext_signal_text"]) is want_modified, name
    finally:
        pg.close()


def test_short_texts_travel_verbatim_and_a_200_char_boundary_text_is_still_compared_by_value(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url, width=1000, height=700)
    try:
        for t in ("", "a", "z" * 200):
            pay = pg.evaluate("(t) => QL.handoffPayload({ id: 'x', provenance: 'platform', fields: { k: t }, label: '' }, [['k', t]])", t)
            assert pay["fields"]["k"] == t
        pay = pg.evaluate("(t) => QL.handoffPayload({ id: 'x', provenance: 'platform', fields: { k: t }, label: '' }, [['k', t]])", "z" * 201)
        assert pay["fields"]["k"].startswith("#sha256:") and pay["fields"]["k"].endswith(":201")
    finally:
        pg.close()


def _fingerprint_of(pg, path, body):
    return pg.evaluate("([p, b]) => QL.handoff.fingerprint({ path: p, body: b })", [path, body])


def _posted(pg, needle):
    box = []

    def grab(request):
        if request.method == "POST" and needle in request.url:
            try:
                box.append((request.url.split("//", 1)[1].split("/", 1)[1], json.loads(request.post_data or "null")))
            except ValueError:
                pass
    pg.on("request", grab)
    return box


def _request_fp(text):
    m = re.search(r"request ([0-9a-f]{14})\)", text)
    assert m, text[:300]
    return m.group(1)


@pytest.mark.parametrize("width", [1400, 390])
def test_execution_sender_fingerprint_is_of_the_exact_posted_path_and_body(browser, live, width):  # noqa: F811
    pg = ux.new_page(browser, live.url + "#/strategy", width=width, height=900)
    try:
        box = _posted(pg, "/api/execsim/participation")
        pg.wait_for_selector("[data-role=exec-card] button[data-tab=participation]", timeout=60000)
        _exec_run(pg, "participation", "session limit 0.05", {"max_adv_share": "0.05", "adv": "100000"})
        assert box, "no POST seen"
        path, body = box[-1]
        pg.click("[data-role=exec-handoff] [data-role=handoff-send]")
        text = _banner(pg)
        shown = _request_fp(text)
        assert shown == _fingerprint_of(pg, "/" + path, body), (shown, path)
        assert shown != _fingerprint_of(pg, "/" + path, {**body, "max_adv_share": 0.06})                    # sensitive to the posted body (not a summary of it)
        assert shown != _fingerprint_of(pg, "/" + path + "x", body)
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()


@pytest.mark.parametrize("width", [1400, 390])
def test_regime_sender_fingerprint_is_of_the_exact_posted_path_and_body(browser, live, width):  # noqa: F811
    pg = ux.new_page(browser, live.url + "#/regime", width=width, height=900)
    try:
        box = _posted(pg, "/api/regimes/bayes/")
        _regime_run(pg)
        assert box, "no POST seen"
        pg.click("[data-role=rb-handoffs] [data-handoff=regime_to_pfe] [data-role=handoff-send]")
        text = _banner(pg)
        shown = _request_fp(text)
        hits = [(p, b) for p, b in box if _fingerprint_of(pg, "/" + p, b) == shown]
        assert hits, ("no posted {path, body} reproduces the fingerprint", shown, [p for p, _ in box])
        p, b = hits[0]
        assert shown != _fingerprint_of(pg, "/" + p, {**b, "zz": 1})
        assert not [x for x in pg.problems if "Failed to load" not in x], pg.problems
    finally:
        pg.close()


def test_datacontracts_card_is_mounted_exactly_once_and_only_on_the_data_health_page(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url, width=1400, height=900)
    try:
        tabs = pg.eval_on_selector_all("nav.tabs [role=tab]", "(e) => e.map((x) => x.id.slice(4))")
        assert "datahealth" in tabs
        count = "(t) => { const v = document.querySelector('#view-' + t); return v ? v.querySelectorAll('[data-role=datacontracts-card]').length : -1; }"
        where = {}
        for t in tabs:
            pg.click(f"#tab-{t}")
            if t == "datahealth":
                pg.wait_for_selector("#view-datahealth [data-role=datacontracts-card]", timeout=60000)
            else:
                pg.wait_for_timeout(600)
            where[t] = pg.evaluate(count, t)
        assert all(n >= 0 for n in where.values()), where
        assert {t: n for t, n in where.items() if n} == {"datahealth": 1}, where
        pg.click("#tab-datahealth")                                                                               # leave and come back: still exactly one
        pg.wait_for_timeout(800)
        assert pg.evaluate("document.querySelectorAll('[data-role=datacontracts-card]').length") == 1
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()
