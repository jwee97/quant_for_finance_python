"""Independent browser verification of MASTER_SPEC section 22 (frontend), written without reusing the implementer's probe verdicts: own state probes (with vacuity checks of the implementer's regular-expression
detectors), every-control request checks that compare the exact JSON key, own contrast pass over every text node, exported-versus-displayed data comparison, and a geometric check of what the new chart blocks
(heatmap, scatter, histogram, ranges) draw against the data they were given.

Set ``VERIFY_UX_ONLY=name1,name2`` to run a subset and ``VERIFY_UX_OUT=path`` to dump the raw findings as JSON."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from src.webapp import server
from tests import ux_probe as ux
from tests.test_fund_api import make_app
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _start

sync_api = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("VERIFY_UX_OUT", "")) if os.environ.get("VERIFY_UX_OUT") else None
ONLY = [s for s in os.environ.get("VERIFY_UX_ONLY", "").split(",") if s]
FINDINGS: dict = {}

LOADING_RE = re.compile(r"(running|computing|loading|working|calculating)", re.I)                     # the implementer's busy-word regex (tests/ux_probe.py::injected_state)
UNAVAIL_RE = re.compile(r"(fail|unavailable|could not|network|error|not reach|refused)", re.I)           # the implementer's 'failure reported' regex


@pytest.fixture(scope="module")
def apps(tmp_path_factory):
    default = _start(tmp_path_factory, "vux")
    fund = server.start(make_app(tmp_path_factory.mktemp("vux_fund")), "127.0.0.1", 0)
    yield {"default": default, "fundamentals": fund}
    default.stop()
    fund.stop()


@pytest.fixture(scope="module", autouse=True)
def _dump():
    yield
    if OUT:
        OUT.write_text(json.dumps(FINDINGS, indent=1, default=str), encoding="utf-8")


def _card_state(pg, ws):
    return pg.evaluate("""([card, run, results]) => { const c = document.querySelector(card), b = c.querySelector(run), r = c.querySelector(results);
      return { disabled: !!b.disabled, busy: !!c.querySelector('[aria-busy=true]'), spinner: !!c.querySelector('.spinner, progress, [role=progressbar]'), results: r ? r.textContent.trim().slice(0, 300) : null, text: c.textContent || '' }; }""", [ws.card, ws.run, ws.results])


def _heavy_post(route):
    r = route.request
    return r.method == "POST" and "/api/" in r.url and "/catalog" not in r.url and "/api/jobs" not in r.url


# ============================================================================================================== states
def probe_states(browser, url, ws):  # noqa: F811
    out = {}
    pg = ux.new_page(browser, url)
    try:
        ux.open_workspace(pg, ws)
        before = _card_state(pg, ws)
        body_before = pg.evaluate("document.body.innerText")
        out["vacuity"] = {"loading_regex_matches_card_before_any_run": bool(LOADING_RE.search(before["text"])), "failure_regex_matches_card_before_any_run": bool(UNAVAIL_RE.search(before["text"])),
                          "failure_regex_matches_page_before_any_run": bool(UNAVAIL_RE.search(body_before)), "empty_text": before["results"]}
        # slow answer: busy sign that was NOT there before the click
        state = {}

        def slow(route):
            if _heavy_post(route):
                pg.wait_for_timeout(2500)
            route.continue_()

        pg.route("**/api/**", slow)
        pg.click(f"{ws.card} {ws.run}")
        pg.wait_for_timeout(1000)
        mid = _card_state(pg, ws)
        out["loading"] = {"disabled": mid["disabled"] and not before["disabled"], "busy_attr": mid["busy"] and not before["busy"], "spinner": mid["spinner"] and not before["spinner"], "results_text_changed": mid["results"] != before["results"],
                          "new_busy_words": bool(LOADING_RE.search(mid["text"])) and not bool(LOADING_RE.search(before["text"]))}
        out["loading"]["shows_new_busy_sign"] = any(out["loading"].values())
        ux.wait_settled(pg, ws, 90)
        pg.unroute("**/api/**")
        out["first_run_settled"] = ux.wait_settled(pg, ws, 5)
        ran = _card_state(pg, ws)
        # an error: marker must be visible INSIDE the card, run button usable, and the stale result must not look current
        marker = "MARKER-ERR-7391"

        def err(route):
            if _heavy_post(route):
                route.fulfill(status=400, content_type="application/json", body=json.dumps({"error": marker}))
            else:
                route.continue_()

        pg.route("**/api/**", err)
        pg.click(f"{ws.card} {ws.run}")
        pg.wait_for_timeout(2500)
        st = _card_state(pg, ws)
        out["error"] = {"marker_in_card": marker in st["text"], "marker_anywhere": marker in pg.evaluate("document.body.innerText"), "run_enabled": not st["disabled"],
                        "previous_result_still_shown": bool(ran["results"]) and ran["results"][:80] in st["text"] and marker in st["text"]}
        pg.unroute("**/api/**")
        # unavailable: only NEW text counts
        def abort(route):
            route.abort("failed") if _heavy_post(route) else route.continue_()

        pg.route("**/api/**", abort)
        pre = pg.evaluate("([c]) => document.querySelector(c).textContent", [ws.card]) + pg.evaluate("document.body.innerText")
        pg.click(f"{ws.card} {ws.run}")
        pg.wait_for_timeout(2500)
        post = _card_state(pg, ws)
        post_all = post["text"] + pg.evaluate("document.body.innerText")
        new_banner = pg.evaluate("([c]) => [...document.querySelector(c).querySelectorAll('.banner, [role=alert], .err, [data-role$=error]')].map((e) => e.textContent.trim().slice(0, 120))", [ws.card])
        out["unavailable"] = {"new_failure_words_in_card_or_page": bool(UNAVAIL_RE.search(post_all)) and not bool(UNAVAIL_RE.search(pre)), "failure_words_already_present_before": bool(UNAVAIL_RE.search(pre)), "banners": new_banner, "run_enabled": not post["disabled"]}
        pg.unroute("**/api/**")
        out["page_errors"] = [p for p in pg.problems if "Failed to load resource" not in p and "net::ERR" not in p and marker not in p]
    finally:
        pg.close()
    return out


# ============================================================================================================== controls
FIELDS = """([card]) => { const c = document.querySelector(card);
  return [...c.querySelectorAll('input, select, textarea')].filter((e) => e.offsetParent !== null && !e.disabled && !e.readOnly && e.type !== 'hidden' && e.type !== 'file' && e.dataset.key)
    .map((e) => ({ key: e.dataset.key, tag: e.tagName.toLowerCase(), type: e.type, value: e.value, checked: e.checked, options: e.tagName === 'SELECT' ? [...e.options].map((o) => o.value) : null, min: e.min, max: e.max, step: e.step })); }"""


SET_JS = """([card, key, value, kind]) => { const c = document.querySelector(card);
  const el = [...c.querySelectorAll('input, select, textarea')].find((e) => e.dataset.key === key && e.offsetParent !== null && !e.disabled);
  if (!el) return false;
  if (kind === 'checkbox') { el.click(); return true; }
  const proto = Object.getPrototypeOf(el), set = Object.getOwnPropertyDescriptor(proto, 'value').set;
  set.call(el, String(value)); el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true })); return true; }"""


def _set(pg, ws, f):
    """Change one field to a different value that is valid (set through the DOM so a re-rendered card cannot make the selector stale); returns the new value as the page should send it, or None."""
    if f["tag"] == "select":
        alt = next((o for o in f["options"] if o != f["value"] and o != ""), None)
        if alt is None:
            return None
        return alt if pg.evaluate(SET_JS, [ws.card, f["key"], alt, "select"]) else None
    if f["type"] == "checkbox":
        return (not f["checked"]) if pg.evaluate(SET_JS, [ws.card, f["key"], "", "checkbox"]) else None
    if f["type"] == "number":
        cur = float(f["value"]) if f["value"] not in ("", None) else 3.0
        lo = float(f["min"]) if f["min"] not in ("", None) else None
        hi = float(f["max"]) if f["max"] not in ("", None) else None
        isint = re.fullmatch(r"-?\d+", f["value"] or "3") is not None
        v = cur - 1 if isint else round(cur * 0.7, 6)
        if lo is not None and v < lo:
            v = cur + 1 if isint else round(cur * 1.3 + 0.1, 6)
        if hi is not None and v > hi:
            return None
        if v == cur:
            v = cur + 1
        v = int(v) if isint else v
        return v if pg.evaluate(SET_JS, [ws.card, f["key"], v, "number"]) else None
    return None


def _find(body, key):
    """Value of ``key`` anywhere in a nested request body (the page may nest settings)."""
    if isinstance(body, dict):
        if key in body:
            return True, body[key]
        for v in body.values():
            ok, val = _find(v, key)
            if ok:
                return True, val
    elif isinstance(body, list):
        for v in body:
            ok, val = _find(v, key)
            if ok:
                return True, val
    return False, None


def _last_post(pg, n0):
    posts = pg.evaluate("(n) => window.__fetches.slice(n).filter((x) => x.method === 'POST' && x.body && !x.url.includes('/api/jobs')).map((x) => x.body)", n0)
    for b in reversed(posts):
        try:
            return json.loads(b)
        except ValueError:
            continue
    return None


def probe_controls(browser, url, ws, limit=6):  # noqa: F811
    """Change each of up to ``limit`` controls (numbers first, then a checkbox, then selects), run, and require that (a) the exact key carries the new value, OR (b) when the page renames the key, the request body
    differs from the previous run's body at all. Controls whose change leaves the request identical are reported as ``dead``; runs that sent no request report the card's reaction text."""
    pg = ux.new_page(browser, url)
    out = {"verified_exact_key": [], "verified_by_body_change": [], "dead": [], "no_request": [], "no_alternative": [], "n_fields": 0}
    try:
        ux.open_workspace(pg, ws)
        fields = pg.evaluate(FIELDS, [ws.card])
        out["n_fields"] = len(fields)
        n0 = pg.evaluate("window.__fetches.length")
        pg.click(f"{ws.card} {ws.run}")
        ux.wait_settled(pg, ws, 90)
        prev = _last_post(pg, n0)
        picked = [f for f in fields if f["type"] == "number"][: limit - 1] + [f for f in fields if f["type"] == "checkbox"][:1] + [f for f in fields if f["tag"] == "select"][:2]
        for f0 in picked[: limit + 1]:
            now = {x["key"]: x for x in pg.evaluate(FIELDS, [ws.card])}
            f = now.get(f0["key"])
            if f is None:
                out["no_alternative"].append(f0["key"] + " (gone after an earlier change)")
                continue
            new = _set(pg, ws, f)
            if new is None:
                out["no_alternative"].append(f["key"])
                continue
            before_text = pg.evaluate("([c, r]) => document.querySelector(c + ' ' + r).textContent.slice(0, 300)", [ws.card, ws.results])
            n0 = pg.evaluate("window.__fetches.length")
            pg.click(f"{ws.card} {ws.run}")
            ux.wait_settled(pg, ws, 90)
            body = _last_post(pg, n0)
            if body is None:
                after_text = pg.evaluate("([c]) => document.querySelector(c).textContent.slice(-300)", [ws.card])
                out["no_request"].append({"key": f["key"], "new": new, "card_text_tail": after_text[-160:]})
                continue
            ok, val = _find(body, f["key"])
            exact = ok and (val == new or str(val) == str(new) or (isinstance(new, (int, float)) and not isinstance(new, bool) and isinstance(val, (int, float)) and abs(float(val) - float(new)) < 1e-9))
            if exact:
                out["verified_exact_key"].append(f["key"])
            elif prev is not None and body != prev:
                out["verified_by_body_change"].append({"key": f["key"], "new": new})
            else:
                out["dead"].append({"key": f["key"], "new": new})
            prev = body
    finally:
        pg.close()
    return out


# ============================================================================================================== layout
CONTRAST_ALL = """(card) => {
  const c = document.querySelector(card);
  const parse = (s) => { const m = s.match(/rgba?\\(([^)]+)\\)/); if (!m) return null; const p = m[1].split(",").map((x) => parseFloat(x)); return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 }; };
  const lin = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
  const lum = (x) => 0.2126 * lin(x.r) + 0.7152 * lin(x.g) + 0.0722 * lin(x.b);
  const over = (fg, bg) => ({ r: fg.r * fg.a + bg.r * (1 - fg.a), g: fg.g * fg.a + bg.g * (1 - fg.a), b: fg.b * fg.a + bg.b * (1 - fg.a) });
  const bgOf = (el) => { const stack = []; let e = el; while (e) { const col = parse(getComputedStyle(e).backgroundColor); if (col && col.a > 0) { stack.push(col); if (col.a >= 0.99) break; } e = e.parentElement; }
    let base = { r: 255, g: 255, b: 255 }; const body = parse(getComputedStyle(document.body).backgroundColor); if (body && body.a > 0) base = { r: body.r, g: body.g, b: body.b };
    for (const col of stack.reverse()) base = over(col, base); return base; };
  const out = []; const w = document.createTreeWalker(c, NodeFilter.SHOW_TEXT);
  while (w.nextNode()) { const n = w.currentNode; if (!n.textContent.trim()) continue; const el = n.parentElement; if (!el || el.offsetParent === null || el.closest('svg')) continue;
    const cs = getComputedStyle(el); if (cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) continue; const fg = parse(cs.color); if (!fg) continue; const bg = bgOf(el);
    const a = lum(over(fg, bg)), b = lum(bg); const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05); out.push({ ratio, size: parseFloat(cs.fontSize), bold: parseInt(cs.fontWeight) >= 700, text: n.textContent.trim().slice(0, 28) }); }
  const low = out.filter((x) => x.ratio < ((x.size >= 24 || (x.size >= 18.66 && x.bold)) ? 3 : 4.5));
  return { n: out.length, min: out.length ? Math.min(...out.map((x) => x.ratio)) : null, low: low.length, examples: low.slice(0, 4).map((x) => `${x.text} ${x.ratio.toFixed(2)}`) }; }"""


def probe_layout(browser, url, ws):  # noqa: F811
    pg = ux.new_page(browser, url)
    out = {}
    try:
        ux.open_workspace(pg, ws)
        ux.run_and_wait(pg, ws)
        for theme in ("light", "dark"):
            pg.evaluate("(t) => QL.setTheme(t)", theme)
            pg.wait_for_timeout(400)
            out[f"contrast_{theme}"] = pg.evaluate(CONTRAST_ALL, ws.card)
        pg.evaluate("(t) => QL.setTheme(t)", "light")
        pg.set_viewport_size({"width": 390, "height": 800})
        pg.wait_for_timeout(500)
        out["phone"] = pg.evaluate("""(card) => { const c = document.querySelector(card); const cr = c.getBoundingClientRect();
          const wide = [...c.querySelectorAll('*')].filter((e) => { const b = e.getBoundingClientRect(); return b.width > 0 && b.right > 392 && !e.closest('.scroll, pre, .ec-chart, svg') && getComputedStyle(e).position !== 'fixed'; });
          return { doc: document.documentElement.scrollWidth, card_right: Math.round(cr.right), wide: wide.slice(0, 4).map((e) => e.tagName.toLowerCase() + '.' + String(e.className).split(' ')[0]) }; }""", ws.card)
        out["phone_chart_widths"] = pg.evaluate("(card) => [...document.querySelector(card).querySelectorAll('svg.chart, .ec-chart, canvas')].map((e) => Math.round(e.getBoundingClientRect().width))", ws.card)
    finally:
        pg.close()
    return out


# ============================================================================================================== export
def _norm(s):
    return re.sub(r"\s+", " ", s.strip())


def probe_export(browser, url, ws):  # noqa: F811
    pg = ux.new_page(browser, url)
    out = {"tables": [], "charts": []}
    try:
        ux.open_workspace(pg, ws)
        ux.run_and_wait(pg, ws)
        n_tables = pg.locator(f"{ws.card} [data-role=table-csv]").count()
        for i in range(min(n_tables, 4)):
            btn = pg.locator(f"{ws.card} [data-role=table-csv]").nth(i)
            if not btn.is_visible():
                out["tables"].append({"index": i, "skipped": "button not visible (table in an inactive Chart/Table view)"})
                continue
            # displayed rows of the table that owns the button (the table sits in the next scroll wrapper of the same tools bar)
            shown = pg.evaluate("""(args) => { const [card, i] = args; const b = document.querySelectorAll(card + ' [data-role=table-csv]')[i]; const tools = b.parentElement; const t = tools.nextElementSibling && tools.nextElementSibling.querySelector('table');
              if (!t) return null; return [...t.rows].filter((r) => !r.querySelector('td.none')).map((r) => [...r.cells].map((c) => c.textContent.trim())); }""", [ws.card, i])
            try:
                with pg.expect_download(timeout=8000) as d:
                    btn.click()
                text = Path(d.value.path()).read_text(encoding="utf-8")
                rows = list(csv.reader(io.StringIO(text)))
                ok = shown is not None and len(rows) == len(shown) and all([_norm(x) for x in a] == [_norm(x) for x in b] for a, b in zip(rows[1:], shown[1:])) and [_norm(x) for x in rows[0]] == [_norm(x) for x in shown[0]]
                out["tables"].append({"rows": len(rows), "shown_rows": None if shown is None else len(shown), "equal_to_displayed": bool(ok), "name": d.value.suggested_filename})
            except Exception as e:      # noqa: BLE001
                out["tables"].append({"error": str(e).splitlines()[0][:150]})
        cards = pg.locator(f"{ws.card} .chartcard")
        for i in range(min(cards.count(), 8)):
            card = cards.nth(i)
            rec = {}
            for kind, label in (("csv", "Save numbers (CSV)"), ("svg", "Save as SVG"), ("png", "Save as PNG")):
                try:
                    card.locator("button[aria-label='Save chart']").click()
                    with pg.expect_download(timeout=8000) as d:
                        pg.locator(f".savemenu button:text-is('{label}')").first.click()
                    data = Path(d.value.path()).read_bytes()
                    rec[kind] = data
                except Exception as e:      # noqa: BLE001
                    rec[kind] = None
                    rec[kind + "_error"] = str(e).splitlines()[0][:100]
                    pg.keyboard.press("Escape")
            info = {"index": i, "title": card.locator("h3, h4").first.text_content()[:50] if card.locator("h3, h4").count() else "", "png_magic": bool(rec.get("png") and rec["png"][:8] == b"\x89PNG\r\n\x1a\n"),
                    "errors": {k: rec[k] for k in ("csv_error", "svg_error", "png_error") if k in rec}}
            try:
                root = ET.fromstring(rec["svg"].decode("utf-8")) if rec.get("svg") else None
                info["svg_valid_xml"] = root is not None and root.tag.endswith("svg")
                info["svg_marks"] = 0 if root is None else sum(1 for e in root.iter() if e.tag.split("}")[-1] in ("path", "rect", "circle", "line", "polyline"))
            except ET.ParseError:
                info["svg_valid_xml"] = False
            # CSV vs the chart's own Table view
            try:
                rows = list(csv.reader(io.StringIO(rec["csv"].decode("utf-8")))) if rec.get("csv") else []
                card.locator("button:text-is('Table')").first.click()
                tshown = card.evaluate("(el) => { const t = el.querySelector('table'); return t ? [...t.rows].map((r) => [...r.cells].map((c) => c.textContent.trim())) : null; }")
                card.locator("button:text-is('Chart')").first.click()
                info["csv_rows"] = len(rows)
                info["table_view_rows"] = None if tshown is None else len(tshown)
                if tshown and rows:
                    def num(x):
                        try:
                            return float(x.replace(",", "").replace("%", "").replace("−", "-"))
                        except ValueError:
                            return None
                    cmp = 0
                    agree = 0
                    flat_csv = [num(x) for r in rows[1:] for x in r]
                    flat_tbl = [num(x) for r in tshown[1:] for x in r]
                    nums_csv = [x for x in flat_csv if x is not None]
                    nums_tbl = [x for x in flat_tbl if x is not None]
                    if nums_tbl and nums_csv:
                        # every number displayed in the table view must occur in the CSV to the precision displayed
                        for v in nums_tbl[:400]:
                            cmp += 1
                            agree += any(abs(v - w) <= max(1e-9, 0.006 * abs(v), 5e-4) for w in nums_csv)
                        info["table_numbers_found_in_csv"] = f"{agree}/{cmp}"
                        info["csv_matches_table_view"] = agree == cmp
            except Exception as e:      # noqa: BLE001
                info["compare_error"] = str(e).splitlines()[0][:150]
            out["charts"].append(info)
    finally:
        pg.close()
    return out


# ============================================================================================================== provenance
def probe_provenance(browser, url, ws):  # noqa: F811
    pg = ux.new_page(browser, url)
    out = {}
    try:
        got = []
        pg.on("response", lambda r: got.append(r) if r.request.method in ("POST", "GET") and "/api/" in r.url else None)
        ux.open_workspace(pg, ws)
        ux.run_and_wait(pg, ws)
        pg.wait_for_timeout(500)
        payloads = []
        for r in got:
            try:
                j = r.json()
            except Exception:      # noqa: BLE001
                continue
            if isinstance(j, dict):
                body = j.get("result") if isinstance(j.get("result"), dict) else j
                if any(k in body for k in ("source", "source_text", "provenance")):
                    payloads.append(body)
        text = pg.evaluate("([c]) => document.querySelector(c).textContent", [ws.card])
        out["payloads_with_source"] = len(payloads)
        shown = []
        for body in payloads[-3:]:
            st = body.get("source_text") or ""
            src = body.get("source") or ""
            shown.append({"source": src, "source_text_shown": bool(st) and _norm(st)[:50] in _norm(text), "source_word_shown": bool(src) and str(src).lower().replace("_", " ") in text.lower()})
        out["checks"] = shown
    finally:
        pg.close()
    return out


NAMES = ["Alpha Lab", "Machine Learning Lab", "Options and Volatility Lab", "Portfolio Construction Lab", "Covariance Research Lab", "Regime Research Lab", "Market Microstructure Lab", "Systemic Risk Lab", "Fundamentals Lab",
         "Statistical Evidence Lab", "Mathematical Research Lab"]


def _selected():
    return [n for n in NAMES if not ONLY or n in ONLY]


@pytest.mark.parametrize("name", _selected())
def test_independent_probe_of_the_workspace_records_findings(browser, apps, name):  # noqa: F811
    ws = ux.WORKSPACES[name]
    url = apps[ws.app].url
    res = {"states": probe_states(browser, url, ws), "controls": probe_controls(browser, url, ws), "layout": probe_layout(browser, url, ws), "export": probe_export(browser, url, ws), "provenance": probe_provenance(browser, url, ws)}
    FINDINGS[name] = res
    s = res["states"]
    assert not s["page_errors"], s["page_errors"]
    assert s["first_run_settled"], "the card did not settle after its first run"
    assert s["error"]["marker_in_card"] or s["error"]["marker_anywhere"], "the refusal message is not shown anywhere"
    assert s["error"]["run_enabled"]
    assert res["layout"]["phone"]["doc"] <= 392, res["layout"]["phone"]


# ============================================================================================================== the new blocks
BLOCKS_DATA = {
    "heatmap": {"type": "heatmap", "title": "Corr", "rows": ["a", "b", "c", "d"], "cols": ["a", "b", "c", "d"], "values": [[1, 0.3, -0.2, 0.9], [0.3, 1, 0.1, -0.7], [-0.2, 0.1, 1, 0.0], [0.9, -0.7, 0.0, 1]], "diverging": True, "mid": 0, "note": "n", "truncated": False},
    "scatter": {"type": "scatter", "title": "Calibration", "points": [{"x": 0.1, "y": 0.2, "label": ""}, {"x": 0.3, "y": 0.25, "label": ""}, {"x": 0.5, "y": 0.6, "label": ""}, {"x": 0.9, "y": 0.8, "label": ""}, {"x": 0.7, "y": 0.1, "label": ""}], "xlabel": "nominal", "ylabel": "observed", "diagonal": True, "note": None},
    "histogram": {"type": "histogram", "title": "Null", "counts": [2, 8, 16, 8, 1], "edges": [-2, -1, 0, 1, 2, 3], "xlabel": "stat", "n": 35, "markers": [{"label": "observed", "x": 1.5}], "note": None},
    "ranges": {"type": "ranges", "title": "Valuation", "rows": [{"label": "DCF", "low": 80, "high": 120, "point": 100}, {"label": "Multiples", "low": 90, "high": 110, "point": 95}, {"label": "Wide", "low": 50, "high": 200, "point": 100}], "ref": {"value": 105, "label": "price"}, "note": None},
}


@pytest.fixture(scope="module")
def block_page(browser, apps):  # noqa: F811
    ws = ux.WORKSPACES["Alpha Lab"]
    pg = ux.new_page(browser, apps["default"].url)

    def answer(route):
        if route.request.method == "POST" and route.request.url.endswith("/api/alphaexp/ic"):
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"kind": "x", "source": "simulated", "source_text": "SIMULATED (injected)", "description": "d", "reading": "r", "blocks": list(BLOCKS_DATA.values()), "notes": [], "warnings": []}))
        else:
            route.continue_()

    pg.route("**/api/alphaexp/ic", answer)
    ux.open_workspace(pg, ws)
    pg.click(f"{ws.card} {ws.run}")
    try:
        pg.wait_for_selector(f"{ws.card} [data-role=aml-chart][data-kind=ranges]", timeout=30000)
    except Exception:      # noqa: BLE001
        print("RESULTS TEXT:", pg.evaluate("(c) => document.querySelector(c).textContent.slice(-1500)", ws.card), "ERRORS:", pg.locator(f"{ws.card} [data-role=aml-error]").all_inner_texts(), pg.problems)
        raise
    yield pg, ws
    pg.close()


def _option(pg, ws, kind):
    """The ECharts option the card's chart was built with (what is drawn is a function of it), plus pixel positions of data points from the live chart."""
    return pg.evaluate("""([card, kind]) => { const el = document.querySelector(card + ' [data-role=aml-chart][data-kind=' + kind + '] .ec-chart'); const ch = echarts.getInstanceByDom(el); const o = ch.getOption();
      const ml = (s) => (s.markLine && s.markLine.data) ? JSON.parse(JSON.stringify(s.markLine.data)) : null;
      return { series: o.series.map((s) => ({ type: s.type, data: JSON.parse(JSON.stringify(s.data || [])), markLine: ml(s) })), x: (o.xAxis || []).map((a) => ({ type: a.type, min: a.min, max: a.max, data: a.data })), y: (o.yAxis || []).map((a) => ({ type: a.type, min: a.min, max: a.max, data: a.data, inverse: a.inverse })),
               marks: el.querySelectorAll('svg path, svg rect, svg circle').length, w: el.getBoundingClientRect().width, h: el.getBoundingClientRect().height }; }""", [ws.card, kind])


def test_scatter_series_holds_exactly_the_points_given_and_the_diagonal_joins_the_extremes(block_page):
    pg, ws = block_page
    o = _option(pg, ws, "scatter")
    pts = BLOCKS_DATA["scatter"]["points"]
    got = [d["value"] for d in o["series"][0]["data"]]
    assert got == [[p["x"], p["y"]] for p in pts]
    lo, hi = min(min(p["x"], p["y"]) for p in pts), max(max(p["x"], p["y"]) for p in pts)
    (a, b), = o["series"][0]["markLine"]
    assert a["coord"] == [lo, lo] and b["coord"] == [hi, hi]
    assert o["marks"] > len(pts)


@pytest.mark.xfail(strict=True, reason="DEFECT (minor, visual): the scatter block scales each axis to its own data, so with unequal extents the 'diagonal' is not at 45 degrees and its end (hi, hi) lies OUTSIDE the y axis range (here y axis max 0.87 < 0.9): the line is clipped and the picture suggests a miscalibration that is not in the data")
def test_scatter_diagonal_end_points_lie_inside_both_axes_so_the_line_is_the_45_degree_line(block_page):
    pg, ws = block_page
    o = _option(pg, ws, "scatter")
    (a, b), = o["series"][0]["markLine"]
    for axis, idx in ((o["x"][0], 0), (o["y"][0], 1)):
        assert axis["min"] <= a["coord"][idx] and b["coord"][idx] <= axis["max"], (axis, a, b)


def test_histogram_step_heights_are_the_normalised_counts_over_bin_widths_and_the_marker_is_where_given(block_page):
    pg, ws = block_page
    o = _option(pg, ws, "histogram")
    counts, edges = BLOCKS_DATA["histogram"]["counts"], BLOCKS_DATA["histogram"]["edges"]
    total = float(sum(counts))
    data = o["series"][0]["data"]
    assert len(data) == 2 * len(counts)
    for i, c in enumerate(counts):
        (x0, y0), (x1, y1) = data[2 * i], data[2 * i + 1]
        assert x0 == edges[i] and x1 == edges[i + 1]
        assert y0 == y1 == pytest.approx(c / total / (edges[i + 1] - edges[i]), rel=1e-9)             # a density: the area of the steps is 1
    assert sum((e1 - e0) * c / total / (e1 - e0) for e0, e1, c in zip(edges, edges[1:], counts)) == pytest.approx(1.0)
    assert [m["xAxis"] for m in o["series"][0]["markLine"]] == [1.5]
    assert o["x"][0]["min"] == edges[0] and o["x"][0]["max"] == edges[-1]


def test_histogram_with_unequal_bins_is_a_density_not_raw_counts(browser, apps):  # noqa: F811
    ws = ux.WORKSPACES["Alpha Lab"]
    pg = ux.new_page(browser, apps["default"].url)
    try:
        blk = {"type": "histogram", "title": "unequal", "counts": [10, 10], "edges": [0, 1, 5], "xlabel": "s", "n": 20, "markers": []}

        def answer(route):
            if route.request.method == "POST" and route.request.url.endswith("/api/alphaexp/ic"):
                route.fulfill(status=200, content_type="application/json", body=json.dumps({"kind": "x", "source": "simulated", "blocks": [blk], "notes": [], "warnings": []}))
            else:
                route.continue_()

        pg.route("**/api/alphaexp/ic", answer)
        ux.open_workspace(pg, ws)
        pg.click(f"{ws.card} {ws.run}")
        pg.wait_for_selector(f"{ws.card} [data-role=aml-chart][data-kind=histogram]", timeout=30000)
        o = _option(pg, ws, "histogram")
        d = o["series"][0]["data"]
        assert d[0][1] == pytest.approx(0.5) and d[2][1] == pytest.approx(0.125)       # equal counts, a bin four times wider: a quarter of the density
    finally:
        pg.close()


def test_heatmap_cells_sit_at_column_row_of_the_matrix_and_axes_carry_the_labels(block_page):
    pg, ws = block_page
    o = _option(pg, ws, "heatmap")
    vals, rows, cols = BLOCKS_DATA["heatmap"]["values"], BLOCKS_DATA["heatmap"]["rows"], BLOCKS_DATA["heatmap"]["cols"]
    cells = {(d[0], d[1]): d[2] for d in o["series"][0]["data"]}
    assert len(cells) == len(rows) * len(cols)
    for i in range(len(rows)):
        for j in range(len(cols)):
            assert cells[(j, i)] == vals[i][j], (i, j)
    assert o["x"][0]["data"] == cols and o["y"][0]["data"] == rows and o["y"][0]["inverse"] is True         # row 0 at the top, like the matrix as written
    assert o["marks"] >= len(rows) * len(cols)


def test_ranges_rows_carry_low_high_point_in_order_and_the_reference_is_where_given(block_page):
    pg, ws = block_page
    o = _option(pg, ws, "ranges")
    rows = BLOCKS_DATA["ranges"]["rows"]
    assert [d for d in o["series"][0]["data"]] == [[i, r["low"], r["high"], r["point"]] for i, r in enumerate(rows)]
    assert o["y"][0]["data"] == [r["label"] for r in rows]
    assert [m["xAxis"] for m in o["series"][0]["markLine"]] == [BLOCKS_DATA["ranges"]["ref"]["value"]]
    assert o["x"][0]["min"] <= min(r["low"] for r in rows) and o["x"][0]["max"] >= max(r["high"] for r in rows)


def test_block_table_views_and_csv_equal_the_data_given(block_page):
    pg, ws = block_page
    import numpy as np
    for kind in ("heatmap", "scatter", "histogram", "ranges"):
        card = pg.locator(f"{ws.card} [data-role=aml-chart][data-kind={kind}]")
        card.locator("button[aria-label='Save chart']").click()
        with pg.expect_download(timeout=8000) as d:
            pg.locator(".savemenu button:text-is('Save numbers (CSV)')").first.click()
        rows = list(csv.reader(io.StringIO(Path(d.value.path()).read_text(encoding="utf-8"))))
        nums = [float(x) for r in rows[1:] for x in r if re.fullmatch(r"-?\d+(\.\d+)?(e-?\d+)?", x.strip())]
        data = BLOCKS_DATA[kind]
        if kind == "heatmap":
            expect = [v for r in data["values"] for v in r]
        elif kind == "scatter":
            expect = [v for p in data["points"] for v in (p["x"], p["y"])]
        elif kind == "histogram":
            expect = list(data["counts"])
        else:
            expect = [v for r in data["rows"] for v in (r["low"], r["high"])]
        got = np.array(nums)
        for v in expect:
            assert np.any(np.abs(got - v) < 1e-6 + 1e-3 * abs(v)), (kind, v, rows[:3])


def test_blocks_with_degenerate_data_do_not_draw_nonsense_or_crash(browser, apps):  # noqa: F811
    """Edge cases the server could send: a single-value scatter, an all-zero histogram, a one-cell heat map, a range with low > high, NaN-like nulls."""
    ws = ux.WORKSPACES["Alpha Lab"]
    pg = ux.new_page(browser, apps["default"].url)
    try:
        blocks = [
            {"type": "scatter", "title": "one point", "points": [{"x": 1, "y": 1, "label": ""}], "xlabel": "x", "ylabel": "y", "diagonal": True},
            {"type": "scatter", "title": "empty", "points": [], "xlabel": "x", "ylabel": "y", "diagonal": True},
            {"type": "histogram", "title": "zeros", "counts": [0, 0, 0], "edges": [0, 1, 2, 3], "xlabel": "s", "n": 0, "markers": []},
            {"type": "heatmap", "title": "one cell", "rows": ["a"], "cols": ["a"], "values": [[1]], "diverging": True, "mid": 0},
            {"type": "heatmap", "title": "nulls", "rows": ["a", "b"], "cols": ["a", "b"], "values": [[1, None], [None, 1]], "diverging": False, "mid": 0},
            {"type": "ranges", "title": "inverted", "rows": [{"label": "bad", "low": 120, "high": 80, "point": 100}, {"label": "same", "low": 5, "high": 5, "point": 5}], "ref": None},
            {"type": "ranges", "title": "half null", "rows": [{"label": "h", "low": 1, "high": None, "point": None}], "ref": None},
        ]

        def answer(route):
            if route.request.method == "POST" and route.request.url.endswith("/api/alphaexp/ic"):
                route.fulfill(status=200, content_type="application/json", body=json.dumps({"kind": "x", "source": "simulated", "blocks": blocks, "notes": [], "warnings": []}))
            else:
                route.continue_()

        pg.route("**/api/alphaexp/ic", answer)
        ux.open_workspace(pg, ws)
        pg.click(f"{ws.card} {ws.run}")
        pg.wait_for_timeout(3000)
        drawn = pg.locator(f"{ws.card} [data-role=aml-chart]").count()
        errors = pg.locator(f"{ws.card} [data-role=aml-error]").count()
        nan_text = pg.evaluate("([c]) => /NaN|undefined|Infinity/.test(document.querySelector(c).textContent)", [ws.card])
        fx = FINDINGS.setdefault("blocks_degenerate", {})
        fx.update({"drawn": drawn, "errors": errors, "NaN_or_undefined_text": nan_text, "page_errors": [p for p in pg.problems if "Failed to load" not in p]})
        assert not fx["page_errors"], fx
        assert drawn + errors >= len(blocks) - 1
        assert not nan_text, "NaN / undefined / Infinity is shown on the card"
    finally:
        pg.close()


@pytest.mark.xfail(strict=True, reason="DEFECT (minor, robustness): a ranges block whose `ref` is a bare number (the contract is {value, label}) is caught by drawBlock's try/catch (an error banner appears) but the chart kit then raises an UNCAUGHT page error ('Cannot read properties of undefined (reading coord)')")
def test_a_ranges_block_with_a_numeric_ref_shows_a_banner_without_an_uncaught_page_error(browser, apps):  # noqa: F811
    ws = ux.WORKSPACES["Alpha Lab"]
    pg = ux.new_page(browser, apps["default"].url)
    try:
        blocks = [{"type": "ranges", "title": "bad ref", "rows": [{"label": "DCF", "low": 80, "high": 120, "point": 100}], "ref": 105}]

        def answer(route):
            if route.request.method == "POST" and route.request.url.endswith("/api/alphaexp/ic"):
                route.fulfill(status=200, content_type="application/json", body=json.dumps({"kind": "x", "source": "simulated", "blocks": blocks, "notes": [], "warnings": []}))
            else:
                route.continue_()

        pg.route("**/api/alphaexp/ic", answer)
        ux.open_workspace(pg, ws)
        pg.click(f"{ws.card} {ws.run}")
        pg.wait_for_timeout(2500)
        assert pg.locator(f"{ws.card} [data-role=aml-error]").count() == 1
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()


@pytest.mark.xfail(strict=True, reason="DEFECT: in the Regime Research Lab the chart 'Run-length posterior (filtered)' offers Save as SVG / Save as PNG but no download is produced (Playwright times out at 8 s); CSV works. The implementer's export probe only exercises the FIRST chart card of each workspace, so its 'charts save as SVG and PNG: yes' for the Regime lab does not cover this chart")
def test_regime_lab_every_chart_saves_as_svg_and_png(browser, apps):  # noqa: F811
    ws = ux.WORKSPACES["Regime Research Lab"]
    pg = ux.new_page(browser, apps["default"].url)
    try:
        ux.open_workspace(pg, ws)
        ux.run_and_wait(pg, ws)
        cards = pg.locator(f"{ws.card} .chartcard")
        failures = []
        for i in range(cards.count()):
            card = cards.nth(i)
            title = (card.locator("h3, h4").first.text_content() or "")[:40] if card.locator("h3, h4").count() else str(i)
            for label in ("Save as SVG", "Save as PNG"):
                try:
                    card.locator("button[aria-label='Save chart']").click()
                    with pg.expect_download(timeout=8000) as d:
                        pg.locator(f".savemenu button:text-is('{label}')").first.click()
                    assert Path(d.value.path()).stat().st_size > 100
                except Exception as e:      # noqa: BLE001
                    failures.append((title, label, str(e).splitlines()[0][:80]))
                    pg.keyboard.press("Escape")
        assert not failures, failures
    finally:
        pg.close()


def test_the_background_jobs_page_draws_a_progress_bar_that_follows_the_reported_fraction_and_the_cancel_button_stops_the_job(browser, tmp_path_factory):  # noqa: F811
    """The implementer states the progress bar was not covered by a browser test: cover it. A job reports 0.25, the page must show a <progress> with value 0.25 (running only), later 0.8; a finished job has no bar; Cancel stops it."""
    import threading
    import time

    from src.utils.config import load_config
    from src.webapp.api import App
    from src.webapp.universe import TickerStore, UniverseBuilder
    from tests.app_roots import isolated_root
    from tests.test_webapp import _default, _fetch
    config = load_config()
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("vjobs_prices"), fetch=_fetch), default_loader=_default), root=isolated_root(tmp_path_factory.mktemp("vjobs_root"), config))
    run = server.start(app, "127.0.0.1", 0)
    pg = None
    try:
        step1, step2 = threading.Event(), threading.Event()

        def work(progress):
            progress("quarter", 0.25)
            step1.wait(60)
            progress("most", 0.8)
            step2.wait(60)
            progress("still going", 0.81)
            time.sleep(0.2)
            return {"ok": 1}

        jid = app.submit_task("visible progress", work)["job"]
        pg = ux.new_page(browser, run.url)
        pg.click("#tab-jobs")
        row = f"tr[data-job='{jid}']"
        pg.wait_for_selector(row, timeout=30000)
        pg.wait_for_selector(f"{row} progress[data-role=job-progress]", timeout=30000)
        v = pg.evaluate("(s) => { const p = document.querySelector(s + ' progress'); return { value: p.value, max: p.max, title: p.title, label: p.getAttribute('aria-label') }; }", row)
        assert v["max"] == 1 and v["value"] == pytest.approx(0.25) and "25%" in v["title"] and v["label"], v
        step1.set()
        pg.wait_for_function("(s) => { const p = document.querySelector(s + ' progress'); return p && Math.abs(p.value - 0.8) < 1e-6; }", arg=row, timeout=45000)           # the page polls the list
        cancel = pg.locator(f"{row} button:text-matches('Cancel|Stop', 'i')")
        assert cancel.count() == 1, "a running job must offer Cancel"
        cancel.first.click()
        step2.set()
        pg.wait_for_function("(s) => { const r = document.querySelector(s); return r && /cancelled/.test(r.textContent) && !r.querySelector('progress'); }", arg=row, timeout=45000)
        assert app.job(jid)["status"] == "cancelled" and app.job(jid)["result"] is None
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        if pg:
            pg.close()
        run.stop()
