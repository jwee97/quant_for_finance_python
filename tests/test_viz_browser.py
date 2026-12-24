"""P31.1.01-06 in a real browser. Layer 2 of the genuine-calculation proof (every number the page shows, and the geometry of the drawn marks, against the server payload), the mutation controls
(patched scripts that round, swap or rescale a series must FAIL the same check), origin badges and fail-closed banners, chart/table parity, export provenance (SVG, PNG, CSV, JSON), the
server-driven controls (debounce, cancellation, a late answer discarded, loading / empty / error / partial states, reproducible seeds), both themes and a 390 px phone.

Screenshots (device scale factor 2) go to reports/viz/. Run alone, one worker: ``python -m pytest tests/test_viz_browser.py -q -o addopts=""``. Skipped without Playwright or Chromium."""

from __future__ import annotations

import io
import json
import re
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from src.webapp.viz import registry
from src.webapp.viz.spec import export_header
from tests.test_webapp_browser import browser  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_workspaces_browser import _page, _wait_until
from tests.viz_helpers import READ_DOM, close_enough, display, open_figure, parity, post, scales, start_app

sync_api = pytest.importorskip("playwright.sync_api")
SHOTS = Path(__file__).resolve().parents[1] / "reports" / "viz"
MATH, SEQ = "[data-role=viz-math]", "[data-role=viz-sequential]"
STATIC = Path(__file__).resolve().parents[1] / "src" / "webapp" / "static"
PAGES = [("modelcompare", "viz-math", MATH, b) for b in ("ou_paths", "normal_density", "normal_cdf")] + [("evidence", "viz-sequential", SEQ, "sequential_eprocess")]


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = start_app(tmp_path_factory)
    yield running
    running.stop()


def _open(browser, live, tab, role, builder, scheme="dark", width=1400, height=1000, scale=1):  # noqa: F811
    ctx = browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme, device_scale_factor=scale, accept_downloads=True)
    pg = ctx.new_page()
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(f"pageerror: {e}"))
    pg.on("console", lambda m: pg.problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    pg.evaluate("(s) => window.QL.setTheme(s)", scheme)                                  # the app stores its own theme (default dark): select it explicitly
    assert pg.evaluate("document.documentElement.getAttribute('data-theme')") == scheme
    if width < 700:
        pg.evaluate("(t) => window.QL.showTab(t)", tab)                                  # the tab bar is behind the menu button on a phone
    else:
        pg.click(f"#tab-{tab}")
    pg.wait_for_selector(f"[data-role={role}] [data-role=viz-figure]", timeout=60000)
    if builder != "sequential_eprocess":
        pg.select_option(f"[data-role={role}] select[data-key=builder]", builder)
    _settle(pg, role, builder)
    return pg


def _settle(pg, role, builder):
    _wait_until(pg, f"(() => {{ const r = document.querySelector('[data-role={role}]'); const f = r.querySelector('[data-role=viz-figure]'); return !!f && f.dataset.builder === '{builder}' && !r.hasAttribute('aria-busy') && !!f.querySelector('svg.chart'); }})()", timeout=60.0)


def _spec_of(live, pg, root, builder):
    """The payload for the figure the page shows: asked from the API with the page's own control values, and tied to the DOM through the specification hash."""
    params = pg.evaluate("(r) => Object.fromEntries([...document.querySelectorAll(r + ' input[type=number]')].map((i) => [i.dataset.key, Number(i.value)]))", root)
    reply = post(live, "/api/viz/render", {"builder": builder, "params": params})
    assert pg.evaluate("(r) => document.querySelector(r + ' [data-role=viz-figure]').dataset.specHash", root) == reply["spec_hash"], "the figure on the page is not the one the API gives for these parameters"
    return reply


def _dom(pg, root):
    return pg.evaluate(f"(r) => ({READ_DOM})(r)", root)


def _table(pg, root):
    pg.click(f"{root} [data-role=viz-chart] .seg button:nth-child(2)")
    pg.wait_for_selector(f"{root} [data-role=viz-chart] table.data")
    rows = pg.evaluate("(r) => [...document.querySelectorAll(r + ' [data-role=viz-chart] table.data')[0].querySelectorAll('tr')].map((tr) => [...tr.children].map((c) => c.textContent))", root)
    heads, body = rows[0], rows[1:]
    return heads, body


def _back_to_chart(pg, root):
    pg.click(f"{root} [data-role=viz-chart] .seg button:nth-child(1)")
    pg.wait_for_selector(f"{root} [data-role=viz-chart] svg.chart")


def _stats(pg, root):
    return pg.evaluate("(r) => [...document.querySelectorAll(r + ' [data-role=viz-stats] table.data tbody tr')].map((tr) => [...tr.children].map((c) => c.textContent))", root)


# ------------------------------------------------------------------------------------------------------------------------------------ layer 2: every displayed number against the payload
def table_problems(heads, body, spec) -> list[str]:
    """Every cell of the Table view against the payload (to the 8-digit display rule)."""
    cols = [("x", spec["series"][0]["x"])]
    for s in spec["series"]:
        cols.append((s["id"], s["y"]))
        if s["lo"]:
            cols += [(s["id"] + "_lo", s["lo"]), (s["id"] + "_hi", s["hi"])]
    cols += [("annotation", [a["value"]] * len(spec["series"][0]["x"])) for a in spec["annotations"]]
    out = []
    if len(heads) != len(cols) or len(body) != len(cols[0][1]):
        return [f"table shape {len(body)} x {len(heads)}, payload {len(cols[0][1])} x {len(cols)}"]
    for j, (name, values) in enumerate(cols):
        for i, v in enumerate(values):
            if not close_enough(body[i][j], v):
                out.append(f"table[{i}][{name}] shows {body[i][j]!r}, payload {v!r}")
                break
    return out


def stats_problems(rows, spec) -> list[str]:
    want = {s["key"]: s for s in spec["statistics"]}
    out = []
    if sorted(r[3] for r in rows) != sorted(want):
        return ["the statistics table lists different quantities"]
    for label, value, unit, key in rows:
        if not close_enough(value, want[key]["value"]) or label != want[key]["label"] or unit != want[key]["unit"]:
            out.append(f"statistic {key}: shows {value!r} {unit!r}, payload {want[key]['value']!r} {want[key]['unit']!r}")
    return out


def full_check(pg, live, root, builder, restore_chart=True):
    reply = _spec_of(live, pg, root, builder)
    spec = reply["spec"]
    problems = [f"geometry: {p}" for p in parity(_dom(pg, root), spec)]
    problems += [f"stats: {p}" for p in stats_problems(_stats(pg, root), spec)]
    heads, body = _table(pg, root)
    problems += [f"table: {p}" for p in table_problems(heads, body, spec)]
    if restore_chart:
        _back_to_chart(pg, root)
    return problems, reply


@pytest.mark.parametrize("scheme", ["dark", "light"])
@pytest.mark.parametrize("tab,role,root,builder", PAGES)
def test_every_displayed_number_and_mark_equals_the_payload(browser, live, tab, role, root, builder, scheme):  # noqa: F811
    pg = _open(browser, live, tab, role, builder, scheme)
    problems, reply = full_check(pg, live, root, builder)
    assert not problems, problems[:5]
    dom = _dom(pg, root)
    (xa, xb, _), (ya, yb, _), nx, ny = scales(dom)
    assert nx >= 3 and ny >= 3 and xb != 0 and yb != 0                                   # the scale was fitted from the drawn tick labels
    assert not pg.problems, pg.problems
    pg.context.close()


@pytest.mark.parametrize("seed", [3, 11])
def test_the_parity_holds_after_a_control_change_and_for_another_seed(browser, live, seed):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "ou_paths")
    pg.fill(f"{MATH} input[type=number][data-key=seed]", str(seed))
    pg.fill(f"{MATH} input[type=number][data-key=theta]", "3.25")
    _wait_until(pg, "document.querySelector('[data-role=viz-math] [data-role=viz-figure]').dataset.specHash !== undefined && !document.querySelector('[data-role=viz-math]').hasAttribute('aria-busy') && document.querySelector('[data-role=viz-math] [data-role=viz-provenance]').textContent.includes('Seed " + str(seed) + "')")
    problems, reply = full_check(pg, live, MATH, "ou_paths")
    assert not problems and reply["spec"]["parameters"]["theta"] == 3.25 and reply["spec"]["provenance"]["seed"] == seed
    pg.context.close()


def test_a_band_that_crosses_zero_is_drawn_between_lo_and_hi(browser, live):  # noqa: F811
    """Regression found by the parity proof: ECharts stacked a band's positive difference on a zero floor when lo < 0 (the band was drawn from 0 to hi - lo)."""
    pg = _open(browser, live, "modelcompare", "viz-math", "ou_paths")
    reply = _spec_of(live, pg, MATH, "ou_paths")
    band = next(s for s in reply["spec"]["series"] if s["lo"])
    assert min(band["lo"]) < 0 < max(band["hi"])
    assert parity(_dom(pg, MATH), reply["spec"]) == []
    pg.context.close()


# ------------------------------------------------------------------------------------------------------------------------------------ layer 2 mutation controls
def _patched(browser, live, filename, old, new, tab="modelcompare", role="viz-math", builder="ou_paths"):  # noqa: F811
    text = (STATIC / filename).read_text(encoding="utf-8")
    assert old in text, f"the mutation target {old!r} is not in {filename}"
    ctx = browser.new_context(viewport={"width": 1400, "height": 1000}, color_scheme="dark")
    pg = ctx.new_page()
    pg.problems = []
    pg.route(f"**/static/{filename}", lambda route: route.fulfill(status=200, content_type="text/javascript; charset=utf-8", body=text.replace(old, new)))
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    pg.click(f"#tab-{tab}")
    pg.wait_for_selector(f"[data-role={role}] [data-role=viz-figure]", timeout=60000)
    if builder != "sequential_eprocess":
        pg.select_option(f"[data-role={role}] select[data-key=builder]", builder)
    _settle(pg, role, builder)
    return pg


MUTANTS = {
    "round the plotted series to two decimals": ("viz.js", "values: s.y, opacity: 0.55", "values: s.y.map((v) => Math.round(v * 100) / 100), opacity: 0.55"),
    "round every aggregate series": ("viz.js", "drawn.push({ id: s.id, name: s.name, color: c, width: 2, values: s.y,", "drawn.push({ id: s.id, name: s.name, color: c, width: 2, values: s.y.map((v) => Math.round(v * 10) / 10),"),
    "swap the last two series": ("viz.js", "const { drawn, bands } = seriesFor(spec), xs", "const { drawn, bands } = seriesFor(spec); { const a = drawn[drawn.length - 1], b = drawn[drawn.length - 2], t = a.values; a.values = b.values; b.values = t; } const xs"),
    "shift one value in the Table view": ("viz.js", "cols.push({ label: s.name, num: true, get: (i) => fmt(s.y[i]) });", "cols.push({ label: s.name, num: true, get: (i) => fmt(i === 7 ? s.y[i] * 1.0001 : s.y[i]) });"),
    "scale a statistic": ("viz.js", "get: (s) => fmt(s.value) }, { label: \"Unit\"", "get: (s) => fmt(s.value * 1.01) }, { label: \"Unit\""),
    "drop the zero-crossing band fix": ("charts_ec.js", 'stack, stackStrategy: "all", data', "stack, data"),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutation_control_a_patched_script_fails_the_browser_parity_check(browser, live, name):  # noqa: F811
    filename, old, new = MUTANTS[name]
    pg = _patched(browser, live, filename, old, new)
    problems, _ = full_check(pg, live, MATH, "ou_paths", restore_chart=False)
    assert problems, f"the mutant {name!r} was NOT detected: the parity check is blind to it"
    pg.context.close()


def test_the_unmodified_script_passes_the_same_check_the_control(browser, live):  # noqa: F811
    filename, old, new = MUTANTS["round the plotted series to two decimals"]
    pg = _patched(browser, live, filename, old, old)                                      # the identical text served through the same route
    problems, _ = full_check(pg, live, MATH, "ou_paths", restore_chart=False)
    assert not problems
    pg.context.close()


# ------------------------------------------------------------------------------------------------------------------------------------ P31.1.02 origin badge and fail-closed banners
@pytest.mark.parametrize("tab,role,root,builder", PAGES)
def test_every_viz_card_carries_the_exact_origin_word_and_the_provenance(browser, live, tab, role, root, builder):  # noqa: F811
    pg = _open(browser, live, tab, role, builder)
    reply = _spec_of(live, pg, root, builder)
    badge = pg.locator(f"{root} [data-role=origin-badge]")
    assert badge.count() == 1 and badge.text_content() == "synthetic" and badge.get_attribute("data-origin") == "synthetic_simulation" and badge.get_attribute("title").startswith("synthetic_simulation:")
    prov = pg.locator(f"{root} [data-role=viz-provenance]").text_content()
    p = reply["spec"]["provenance"]
    assert f"Seed {p['seed']}" in prov and p["request_hash"][:16] in prov and reply["spec_hash"][:16] in prov and "not market data" in prov and f"{p['code_identity']['builder']} v1" in prov
    pg.context.close()


def _draw_in_page(pg, spec_json, reply_extra="{}"):
    return pg.evaluate("""([spec, extra]) => { const host = document.createElement('div'); host.id = 'probe'; document.body.appendChild(host);
        window.QL.vizDraw(host, Object.assign({ spec, spec_hash: 'f'.repeat(64), export_header: [['origin', 'x']] }, extra));
        return { error: (host.querySelector('[data-role=viz-error]') || {}).textContent || null, svg: !!host.querySelector('svg.chart'), origin: host.querySelector('[data-role=viz-figure]').dataset.origin }; }""", [json.loads(spec_json), json.loads(reply_extra)])


def test_a_figure_without_a_valid_origin_is_an_error_banner_never_a_chart(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "normal_cdf")
    base = post(live, "/api/viz/render", {"builder": "normal_cdf", "params": {}})["spec"]
    good = _draw_in_page(pg, json.dumps(base))
    assert good["error"] is None and good["svg"] and good["origin"] == "synthetic_simulation"

    def variant(fn):
        s = json.loads(json.dumps(base))
        fn(s)
        return _draw_in_page(pg, json.dumps(s))
    cases = {
        "no origin": lambda s: s.pop("origin"),
        "unknown class": lambda s: s["origin"].__setitem__("class", "empirical"),
        "synthetic labelled historical": lambda s: s["origin"].update({"class": "historical_descriptive", "data_source": "simulator"}),
        "simulation without seed": lambda s: s["provenance"].__setitem__("seed", None),
        "dataset class without dataset id": lambda s: s["origin"].update({"class": "retrospective_oos", "data_source": "dataset"}),
        "series without origin": lambda s: s["series"][0].pop("origin"),
        "band without declared uncertainty": lambda s: s.__setitem__("uncertainty", []),
        "non-finite number": lambda s: s["series"][0]["y"].__setitem__(4, None),
        "no request hash": lambda s: s["provenance"].__setitem__("request_hash", "abc"),
    }
    for name, fn in cases.items():
        got = variant(fn)
        assert got["svg"] is False and got["error"] and got["error"].startswith("This figure is not drawn"), (name, got)
    pg.context.close()


def test_blocks_carry_an_origin_badge_and_a_contradictory_origin_is_an_error_banner(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "normal_cdf")
    blocks = {"heatmap": {"type": "heatmap", "title": "H", "rows": ["a", "b"], "cols": ["a", "b"], "values": [[1, 0.2], [0.2, 1]]},
              "scatter": {"type": "scatter", "title": "S", "points": [{"x": 1, "y": 2}, {"x": 2, "y": 3}, {"x": 3, "y": 5}]},
              "histogram": {"type": "histogram", "title": "Hi", "edges": [0, 1, 2], "counts": [3, 4], "n": 7},
              "ranges": {"type": "ranges", "title": "R", "rows": [{"label": "a", "low": 0, "high": 1, "point": 0.5}]}}
    probe = """([block, origin]) => { const out = document.createElement('div'); document.body.appendChild(out); const b = Object.assign({}, block); if (origin !== null) b.origin = origin;
        window.QL.drawBlock(out, b, 'probe'); const badge = out.querySelector('[data-role=origin-badge]'); return { badge: badge ? badge.textContent : null, flagged: badge ? badge.title : null, err: (out.querySelector('.banner.err') || {}).textContent || null, chart: !!out.querySelector('.chartcard') }; }"""
    for kind, b in blocks.items():
        legacy = pg.evaluate(probe, [b, None])
        assert legacy["badge"] == "unlabelled" and "origin not declared" in legacy["flagged"].lower() and legacy["chart"] and legacy["err"] is None, (kind, legacy)
        ok = pg.evaluate(probe, [b, {"class": "synthetic_simulation", "data_source": "simulator", "seed": 5}])
        assert ok["badge"] == "synthetic" and ok["chart"] and ok["err"] is None, (kind, ok)
        word = pg.evaluate(probe, [b, "analytical"])
        assert word["badge"] == "analytical", (kind, word)
        for bad in ({"class": "historical_descriptive", "data_source": "simulator"}, {"class": "synthetic_simulation", "data_source": "simulator"}, {"class": "empirical"}, {"class": "live", "data_source": "live_feed"}):
            got = pg.evaluate(probe, [b, bad])
            assert got["chart"] is False and got["badge"] is None and got["err"] and "is not drawn" in got["err"], (kind, bad, got)
    pg.context.close()


# ------------------------------------------------------------------------------------------------------------------------------------ P31.1.05 chart / table parity, accessibility
@pytest.mark.parametrize("tab,role,root,builder", PAGES)
def test_the_table_view_has_the_same_numbers_and_the_figure_is_accessible(browser, live, tab, role, root, builder):  # noqa: F811
    pg = _open(browser, live, tab, role, builder)
    reply = _spec_of(live, pg, root, builder)
    svg = pg.locator(f"{root} svg.chart")
    assert svg.get_attribute("role") == "img" and svg.get_attribute("aria-label") == reply["spec"]["title"]
    alt = pg.locator(f"{root} [data-role=viz-alt]").text_content()
    assert alt.startswith("Text alternative:") and reply["spec"]["axes"]["x"]["label"] in alt
    seg = pg.locator(f"{root} [data-role=viz-chart] .seg button")
    assert seg.count() == 2 and seg.nth(0).get_attribute("aria-pressed") == "true"
    heads, body = _table(pg, root)
    assert not table_problems(heads, body, reply["spec"])
    assert pg.locator(f"{root} [data-role=viz-chart] table.data th").count() == len(heads)
    assert pg.locator(f"{root} [data-role=viz-chart] .seg button").nth(1).get_attribute("aria-pressed") == "true"
    # keyboard: the Chart / Table buttons are reachable with Tab and operable with Enter
    pg.focus(f"{root} [data-role=viz-chart] .seg button:nth-child(1)")
    pg.keyboard.press("Enter")
    pg.wait_for_selector(f"{root} [data-role=viz-chart] svg.chart")
    pg.keyboard.press("Tab")
    assert pg.evaluate("document.activeElement.textContent") == "Table"
    pg.keyboard.press("Enter")
    pg.wait_for_selector(f"{root} [data-role=viz-chart] table.data")
    assert pg.locator(f"{root} [data-role=viz-chart] svg.chart").count() == 0
    pg.context.close()


def test_a_log_scale_option_appears_only_when_the_quantity_spans_decades(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "normal_density")
    reply = _spec_of(live, pg, MATH, "normal_density")
    ys = [v for s in reply["spec"]["series"] for v in s["y"]]
    spans = min(ys) > 0 and max(ys) / min(ys) >= 100
    assert (pg.locator(f"{MATH} [data-role=viz-log]").count() == 1) == spans
    pg.context.close()


# ------------------------------------------------------------------------------------------------------------------------------------ P31.1.04 exports
def _download(pg, root, label):
    pg.click(f"{root} [data-role=viz-chart] button[aria-label='Save chart']")
    with pg.expect_download() as d:
        pg.click(f"{root} [data-role=viz-chart] .savemenu button:has-text('{label}')")
    path = d.value.path()
    return Path(path).read_bytes(), d.value.suggested_filename


@pytest.mark.parametrize("tab,role,root,builder", PAGES)
def test_every_export_format_carries_origin_request_seed_code_and_uncertainty(browser, live, tab, role, root, builder):  # noqa: F811
    pg = _open(browser, live, tab, role, builder)
    reply = _spec_of(live, pg, root, builder)
    spec, header = reply["spec"], dict((k, v) for k, v in reply["export_header"] if k != "uncertainty")
    assert reply["export_header"] == export_header(spec)
    wanted = [f"origin: {spec['origin']['class']}", f"request_hash: {header['request_hash']}", f"seed: {header['seed']}", f"code_identity: {header['code_identity']}"]

    # SVG: parses as XML, title / desc / metadata carry the header
    raw, name = _download(pg, root, "Save as SVG")
    assert name.endswith(".svg")
    tree = ET.fromstring(raw.decode("utf-8"))
    ns = "{http://www.w3.org/2000/svg}"
    title, desc, meta = tree.find(ns + "title"), tree.find(ns + "desc"), tree.find(ns + "metadata")
    assert title is not None and title.text == spec["title"] and all(w in desc.text for w in wanted)
    assert json.loads(meta.text)["spec_hash"] == reply["spec_hash"] and json.loads(meta.text)["origin"] == spec["origin"]["class"]
    for u in spec["uncertainty"]:
        assert u["type"] in desc.text and u["method"] in desc.text
    if not spec["uncertainty"]:
        assert "uncertainty: none declared" in desc.text

    # PNG: a real image with a caption strip, and the header as text chunks
    from PIL import Image
    raw, name = _download(pg, root, "Save as PNG")
    img = Image.open(io.BytesIO(raw))
    assert name.endswith(".png") and img.format == "PNG"
    assert img.text["viz-origin"] == spec["origin"]["class"] and img.text["viz-request_hash"] == header["request_hash"] and img.text["viz-seed"] == header["seed"] and img.text["viz-spec_hash"] == reply["spec_hash"]
    svg_h = pg.evaluate("(r) => document.querySelector(r + ' svg.chart').getBoundingClientRect().height", root)
    assert img.height > svg_h * 2 + 20                                                  # the caption strip is under the picture (scale 2 plus the strip)
    strip = img.convert("RGB").crop((0, int(svg_h * 2) + 4, img.width, img.height))
    assert len({strip.getpixel((x, y)) for x in range(0, 400, 3) for y in range(0, strip.height, 2)}) > 3        # the strip holds drawn text, not an empty margin

    # CSV: comment lines, then a parseable table equal to the Table view and to the server's export
    raw, name = _download(pg, root, "Save numbers (CSV)")
    text = raw.decode("utf-8")
    lines = text.splitlines()
    comments = [ln for ln in lines if ln.startswith("# ")]
    assert all(any(w in c for c in comments) for w in wanted) and any(c.startswith("# uncertainty: ") for c in comments)
    import csv
    rows = list(csv.reader(io.StringIO("\n".join(ln for ln in lines if not ln.startswith("#")))))
    heads, body = _table(pg, root)
    assert rows[0] == heads and len(rows) - 1 == len(body)
    for r, t in zip(rows[1:], body):
        assert r == t                                                                   # the saved numbers ARE the displayed numbers
    server = post(live, "/api/viz/export", {"builder": builder, "params": spec["parameters"], "format": "csv"})["content"]
    srows = list(csv.reader(io.StringIO("\n".join(ln for ln in server.splitlines() if not ln.startswith("#")))))[1:]
    assert len(srows) == len(rows) - 1 and all(close_enough(a, float(b)) for ra, rb in zip(rows[1:], srows) for a, b in zip(ra[:len(rb)], rb) if a != "n/a")   # export equals display, to display precision

    _back_to_chart(pg, root)
    # JSON: the full specification with its hash
    raw, name = _download(pg, root, "Save specification (JSON)")
    doc = json.loads(raw)
    assert name.endswith(".json") and doc["spec_hash"] == reply["spec_hash"] and doc["spec"] == spec and doc["export_header"] == reply["export_header"]
    pg.context.close()


# ------------------------------------------------------------------------------------------------------------------------------------ P31.1.06 server-driven controls
def _watch(pg):
    seen = {"sent": [], "failed": [], "done": []}
    pg.on("request", lambda r: seen["sent"].append(r) if "/api/viz/render" in r.url and r.method == "POST" else None)
    pg.on("requestfailed", lambda r: seen["failed"].append(r) if "/api/viz/render" in r.url else None)
    pg.on("requestfinished", lambda r: seen["done"].append(r) if "/api/viz/render" in r.url else None)
    return seen


def test_controls_come_from_the_server_schema(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "ou_paths")
    cat = post_get(live, "/api/viz/catalog")
    ou = next(b for b in cat["builders"] if b["key"] == "ou_paths")
    for p in ou["params"]:
        for kind in ("number", "range"):
            sel = f"{MATH} input[type={kind}][data-key={p['key']}{'__range' if kind == 'range' else ''}]"
            assert pg.locator(sel).count() == 1, sel
            assert float(pg.get_attribute(sel, "min")) == p["min"] and float(pg.get_attribute(sel, "max")) == p["max"], sel
        assert float(pg.input_value(f"{MATH} input[type=number][data-key={p['key']}]")) == p["default"]
    pg.context.close()


def post_get(live, path):
    import urllib.request
    req = urllib.request.Request(live.url.rstrip("/") + path, headers={"X-Token": live.token})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def test_typing_into_a_control_sends_exactly_one_request_after_the_debounce(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "ou_paths")
    seen = _watch(pg)
    box = pg.locator(f"{MATH} input[type=number][data-key=sigma]")
    box.click()
    box.fill("")
    for ch in "1.25":
        pg.keyboard.type(ch, delay=40)                                                  # four keystrokes inside the debounce window
    assert len(seen["sent"]) == 0, "a request left before the debounce elapsed"
    _wait_until(pg, "document.querySelector('[data-role=viz-math] [data-role=viz-provenance]') !== null && document.querySelector('[data-role=viz-math] [data-role=viz-figure]').querySelector('[data-role=viz-provenance]').textContent.length > 0 && !document.querySelector('[data-role=viz-math]').hasAttribute('aria-busy')")
    pg.wait_for_timeout(800)
    assert len(seen["sent"]) == 1, [r.post_data for r in seen["sent"]]
    assert json.loads(seen["sent"][0].post_data)["params"]["sigma"] == 1.25
    reply = _spec_of(live, pg, MATH, "ou_paths")                                        # the plotted figure equals a direct API call with the same parameters
    assert reply["spec"]["parameters"]["sigma"] == 1.25
    pg.context.close()


def test_the_slider_and_the_box_stay_in_step_and_the_server_refuses_what_the_slider_cannot_send(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "ou_paths")
    pg.locator(f"{MATH} input[type=range][data-key=theta__range]").fill("4")
    assert pg.input_value(f"{MATH} input[type=number][data-key=theta]") == "4"
    box = pg.locator(f"{MATH} input[type=number][data-key=theta]")
    box.fill("999")                                                                      # outside the server's range: the number box allows typing it
    _wait_until(pg, "document.querySelector('[data-role=viz-math] [data-role=viz-error]') !== null")
    assert "between 0.05 and 10.0" in pg.locator(f"{MATH} [data-role=viz-error]").text_content()
    assert pg.locator(f"{MATH} svg.chart").count() == 0                                  # an error state, not a stale chart
    box.fill("2")
    _settle(pg, "viz-math", "ou_paths")
    assert pg.locator(f"{MATH} [data-role=viz-error]").count() == 0
    pg.context.close()


def test_a_superseded_request_is_cancelled_and_the_last_one_wins(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "ou_paths")
    held = []
    pg.route("**/api/viz/render", lambda route: held.append(route) if json.loads(route.request.post_data)["params"].get("seed") == 101 else route.continue_())
    pg.fill(f"{MATH} input[type=number][data-key=seed]", "101")
    _wait_until(pg, "document.querySelector('[data-role=viz-math]').hasAttribute('aria-busy')")
    assert "Computing" in pg.locator(f"{MATH} [data-role=viz-status]").text_content()          # the loading state
    pg.fill(f"{MATH} input[type=number][data-key=seed]", "102")
    _settle(pg, "viz-math", "ou_paths")
    _wait_until(pg, "document.querySelector('[data-role=viz-math] [data-role=viz-provenance]').textContent.includes('Seed 102')")
    assert len(held) == 1
    try:
        held[0].continue_()                                                              # releasing the first one late: the browser had already aborted it
    except Exception:
        pass
    pg.wait_for_timeout(500)
    assert "Seed 102" in pg.locator(f"{MATH} [data-role=viz-provenance]").text_content()
    pg.context.close()


def test_a_late_answer_is_discarded_even_when_the_abort_is_removed(browser, live):  # noqa: F811
    """With the AbortController line patched out, the stale response DOES arrive; the sequence number must still drop it."""
    pg = _patched(browser, live, "viz.js", "if (S.ctrl) S.ctrl.abort();", "")
    stale = {}
    pg.route("**/api/viz/render", lambda route: stale.setdefault("route", route) if json.loads(route.request.post_data)["params"].get("seed") == 201 else route.continue_())
    pg.fill(f"{MATH} input[type=number][data-key=seed]", "201")
    _wait_until(pg, "document.querySelector('[data-role=viz-math]').hasAttribute('aria-busy')")
    pg.fill(f"{MATH} input[type=number][data-key=seed]", "202")
    _wait_until(pg, "document.querySelector('[data-role=viz-math] [data-role=viz-provenance]').textContent.includes('Seed 202')")
    stale["route"].continue_()                                                           # the slow first answer arrives last
    pg.wait_for_timeout(1500)
    assert "Seed 202" in pg.locator(f"{MATH} [data-role=viz-provenance]").text_content(), "a stale answer overwrote the newer figure"
    pg.context.close()


def test_the_partial_empty_and_error_states_and_reproducible_seeds(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "ou_paths")
    assert "Partial view: 8 of 400 simulated paths" in pg.locator(f"{MATH} [data-role=viz-partial]").text_content()
    h0 = pg.evaluate("document.querySelector('[data-role=viz-math] [data-role=viz-figure]').dataset.specHash")
    pg.click(f"{MATH} [data-role=viz-next-seed]")
    _wait_until(pg, f"document.querySelector('[data-role=viz-math] [data-role=viz-figure]').dataset.specHash !== '{h0}'")
    _settle(pg, "viz-math", "ou_paths")
    assert pg.input_value(f"{MATH} input[type=number][data-key=seed]") == "8"
    pg.fill(f"{MATH} input[type=number][data-key=seed]", "7")                            # back to the first seed: the identical figure, hash for hash
    _wait_until(pg, f"document.querySelector('[data-role=viz-math] [data-role=viz-figure]').dataset.specHash === '{h0}'")
    pg.fill(f"{MATH} input[type=number][data-key=n_paths]", "8")                          # n_display (8) now equals n_paths: no partial banner
    _wait_until(pg, "document.querySelector('[data-role=viz-math] [data-role=viz-partial]') === null && !document.querySelector('[data-role=viz-math]').hasAttribute('aria-busy')")
    pg.fill(f"{MATH} input[type=number][data-key=n_paths]", "")                           # an empty box is refused on the page, not sent as zero
    _wait_until(pg, "document.querySelector('[data-role=viz-math] [data-role=viz-error]') !== null")
    pg.context.close()
    # the empty state: the catalogue has not answered yet
    ctx = browser.new_context(viewport={"width": 1400, "height": 1000})
    pg = ctx.new_page()
    pg.route("**/api/viz/catalog", lambda route: None)
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    pg.click("#tab-modelcompare")
    pg.wait_for_selector(f"{MATH} [data-role=viz-empty]")
    assert "Loading the figure" in pg.locator(f"{MATH} [data-role=viz-empty]").text_content()
    ctx.close()


def test_the_page_never_computes_a_number_it_displays_a_tampered_server_value(browser, live):  # noqa: F811
    """If the server answers 100.0 for a statistic the page shows 100, whatever the maths says: the page formats what it is given."""
    pg = browser.new_context(viewport={"width": 1400, "height": 1000}).new_page()

    def tamper(route):
        r = route.fetch()
        body = r.json()
        body["spec"]["statistics"][0]["value"] = 123.456
        route.fulfill(response=r, body=json.dumps(body))
    pg.route("**/api/viz/render", tamper)
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    pg.click("#tab-modelcompare")
    pg.wait_for_selector(f"{MATH} [data-role=viz-stats]")
    assert "123.456" in pg.locator(f"{MATH} [data-role=viz-stats]").text_content()
    pg.context.close()


# ------------------------------------------------------------------------------------------------------------------------------------ both themes, phone, screenshots
@pytest.mark.parametrize("scheme", ["dark", "light"])
def test_screenshots_of_both_themes_at_device_scale_factor_2(browser, live, scheme):  # noqa: F811
    SHOTS.mkdir(parents=True, exist_ok=True)
    for tab, role, root, builder in [PAGES[0], PAGES[3]]:
        pg = _open(browser, live, tab, role, builder, scheme, scale=2)
        pg.add_style_tag(content="header.top { position: static !important; }")
        pg.locator(f"{root} [data-role=viz-figure]").scroll_into_view_if_needed()
        pg.locator(f"{root} [data-role=viz-figure]").screenshot(path=str(SHOTS / f"{builder}_{scheme}.png"))
        assert not pg.problems, pg.problems
        pg.context.close()


@pytest.mark.parametrize("tab,role,root,builder", [PAGES[0], PAGES[3]])
def test_the_figure_fits_a_390_px_phone(browser, live, tab, role, root, builder):  # noqa: F811
    pg = _open(browser, live, tab, role, builder, "dark", width=390, height=800, scale=2)
    assert pg.evaluate("document.documentElement.scrollWidth") <= 390 + 1
    box = pg.locator(f"{root} svg.chart").bounding_box()
    assert box["width"] <= 390
    SHOTS.mkdir(parents=True, exist_ok=True)
    pg.locator(f"{root} [data-role=viz-chart]").screenshot(path=str(SHOTS / f"{builder}_phone.png"))
    assert not pg.problems, pg.problems
    pg.context.close()


def test_the_figure_redraws_on_a_theme_change_and_stays_in_parity(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "normal_cdf", "dark")
    pg.evaluate("window.QL.setTheme('light')")
    assert pg.evaluate("getComputedStyle(document.body).backgroundColor") != "rgb(13, 13, 13)"
    pg.wait_for_timeout(600)
    problems, _ = full_check(pg, live, MATH, "normal_cdf")
    assert not problems
    pg.context.close()
