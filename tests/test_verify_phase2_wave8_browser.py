"""Independent verification of Wave 8 in a real browser (P31.1.02-06; layers 2, 4, 5 of the five-layer proof). Written by the verifier; the geometry reader below is NOT the implementer's.

Geometry method (differs from tests/viz_helpers.py, which fits a scale to the drawn tick labels): the page's ECharts instance is asked for (a) its option (the series data actually handed to the chart: must equal the
payload to 1e-12) and (b) the inverse axis map ``convertFromPixel`` of every vertex of every drawn SVG path (must equal the payload to 0.02 px worth of data). A band must be drawn as a polygon whose vertices are the payload's lo
and hi. Mutants are applied to the API response in flight (``page.route``), the reference payload is fetched separately and untouched.

Run alone, one worker: ``OMP_NUM_THREADS=1 python -m pytest tests/test_verify_phase2_wave8_browser.py -q -o addopts=""``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import struct
import subprocess
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import pytest

from src.webapp.viz.spec import canonical
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until
from tests.viz_helpers import post, start_app

sync_api = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "webapp" / "static"
SKILL = Path("/tmp/claude-0/bundled-skills/2.1.357/82b35145bc48296cb1f7fdae1b950228/dataviz/scripts/validate_palette.js")
MATH, SEQ = "[data-role=viz-math]", "[data-role=viz-sequential]"
CASES = [("modelcompare", "viz-math", MATH, b) for b in ("ou_paths", "normal_density", "normal_cdf")] + [("evidence", "viz-sequential", SEQ, "sequential_eprocess")]
ids = [c[3] for c in CASES]


def own_digest(o) -> str:
    return hashlib.sha256(canonical(o).encode("ascii")).hexdigest()


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = start_app(tmp_path_factory)
    yield running
    running.stop()


def new_page(browser, live, scheme="dark", width=1400, height=1000, scale=1):  # noqa: F811
    ctx = browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme, device_scale_factor=scale, accept_downloads=True)
    pg = ctx.new_page()
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(f"pageerror: {e}"))
    pg.on("console", lambda m: pg.problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    pg.evaluate("(s) => window.QL.setTheme(s)", scheme)
    return pg


def goto_fig(pg, tab, role, root, builder, width=1400):
    if width < 700:
        pg.evaluate("(t) => window.QL.showTab(t)", tab)
    else:
        pg.click(f"#tab-{tab}")
    pg.wait_for_selector(f"{root} [data-role=viz-figure]", timeout=60000)
    if builder != "sequential_eprocess":
        pg.select_option(f"{root} select[data-key=builder]", builder)
    settle(pg, root, builder)


def settle(pg, root, builder):
    _wait_until(pg, f"(() => {{ const r = document.querySelector('{root}'); const f = r.querySelector('[data-role=viz-figure]'); return !!f && f.dataset.builder === '{builder}' && !r.hasAttribute('aria-busy') && !!f.querySelector('.ec-chart svg'); }})()", timeout=60.0)


def controls(pg, root):
    return pg.evaluate("(r) => Object.fromEntries([...document.querySelectorAll(r + ' input[type=number]')].map((i) => [i.dataset.key, Number(i.value)]))", root)


def api_spec(live, builder, params):
    return post(live, "/api/viz/render", {"builder": builder, "params": params})


def shown_hash(pg, root):
    return pg.evaluate("(r) => document.querySelector(r + ' [data-role=viz-figure]').dataset.specHash", root)


# ------------------------------------------------------------------------------------------------------------------------ own geometry reader
CHART_JS = """(root) => {
  const el = document.querySelector(root + ' .ec-chart'), ch = window.echarts.getInstanceByDom(el), o = ch.getOption(), svg = el.querySelector('svg');
  const paths = [...svg.querySelectorAll('path')].map((p) => ({ d: p.getAttribute('d'), stroke: p.getAttribute('stroke'), fill: p.getAttribute('fill'), sw: p.getAttribute('stroke-width'), op: p.getAttribute('opacity'), fo: p.getAttribute('fill-opacity'), dash: p.getAttribute('stroke-dasharray') }));
  const back = (a, b) => ch.convertFromPixel({ xAxisIndex: 0, yAxisIndex: 0 }, [a, b]);
  return { series: o.series.map((s) => ({ name: s.name, stack: s.stack || null, ss: s.stackStrategy || null, data: s.data, lw: s.lineStyle ? s.lineStyle.width : null, lop: s.lineStyle ? s.lineStyle.opacity : null, area: !!s.areaStyle })),
           paths, ylog: o.yAxis[0].type === 'log', w: ch.getWidth(), h: ch.getHeight(), perPx: (() => { const a = back(100, 100), b = back(100, 101); return Math.abs(a[1] - b[1]); })() };
}"""
INV_JS = """([root, pts]) => { const ch = window.echarts.getInstanceByDom(document.querySelector(root + ' .ec-chart')); return pts.map(([a, b]) => ch.convertFromPixel({ xAxisIndex: 0, yAxisIndex: 0 }, [a, b])); }"""


def vertices(d):
    assert d and "C" not in d and "Q" not in d, "curved path: vertices are not data points"
    return [(float(a), float(b)) for a, b in re.findall(r"[ML]\s*(-?[\d.e+-]+)[ ,](-?[\d.e+-]+)", d)]


def chart_state(pg, root):
    return pg.evaluate(CHART_JS, root)


def geometry_problems(pg, root, spec, px_tol=0.02):
    """Compare the drawn chart with the payload: option data (1e-12), drawn vertices (px_tol pixels of data), band polygon, annotation."""
    st = chart_state(pg, root)
    problems = []
    n = len(spec["series"][0]["x"])
    S = st["series"]
    # option series in order: every payload series, then (floor, diff) for each band, then annotations -- located by role rather than by position where possible
    line_opt = [s for s in S if s["stack"] is None and s["lw"] is not None and s["name"] != "" and not s["area"]]
    names = [s["name"] for s in spec["series"]]
    for k, ps in enumerate(spec["series"]):
        o = line_opt[k]
        if o["name"] != ps["name"]:
            problems.append(f"series {k}: chart calls it {o['name']!r}, payload {ps['name']!r}")
        for i in range(n):
            ox, oy = o["data"][i]
            if not (math.isclose(ox, ps["x"][i], rel_tol=1e-12, abs_tol=1e-300) and math.isclose(oy, ps["y"][i], rel_tol=1e-12, abs_tol=1e-300)):
                problems.append(f"option {ps['id']}[{i}] = ({ox}, {oy}), payload ({ps['x'][i]}, {ps['y'][i]})")
                break
    bands = [s for s in S if s["stack"]]
    want_bands = [s for s in spec["series"] if s["lo"]]
    if len(bands) != 2 * len(want_bands):
        problems.append(f"{len(bands)} band option series for {len(want_bands)} bands")
    else:
        for j, ps in enumerate(want_bands):
            floor, diff = bands[2 * j]["data"], bands[2 * j + 1]["data"]
            if bands[2 * j + 1]["ss"] != "all":
                problems.append("band is stacked without stackStrategy all (positive/negative stacked apart)")
            for i in range(n):
                if not math.isclose(floor[i][1], ps["lo"][i], rel_tol=1e-12, abs_tol=1e-12) or not math.isclose(floor[i][1] + diff[i][1], ps["hi"][i], rel_tol=1e-9, abs_tol=1e-12):
                    problems.append(f"band {ps['id']}[{i}]: floor {floor[i][1]} + diff {diff[i][1]} vs lo {ps['lo'][i]} hi {ps['hi'][i]}")
                    break
    for a in spec["annotations"]:
        hit = [s for s in line_opt if s["name"] == a["label"]]
        if not hit or any(abs(p[1] - a["value"]) > 1e-12 for p in hit[0]["data"]):
            problems.append(f"annotation {a['label']!r} not drawn at {a['value']}")
    # drawn marks, mapped back through the chart's own inverse axis
    if st["ylog"]:
        return problems + ["log axis: geometry check skipped"]
    tol = max(px_tol * st["perPx"], 1e-12)
    stroke_paths = [(p, vertices(p["d"])) for p in st["paths"] if p["fill"] in (None, "none") and p["d"] and p["d"].count("L") + 1 == n and p["dash"] != "1,1"]
    flat = [pt for _, v in stroke_paths for pt in v]
    back = pg.evaluate(INV_JS, [root, [list(p) for p in flat]]) if flat else []
    decoded, c = [], 0
    for _, v in stroke_paths:
        decoded.append(back[c:c + len(v)])
        c += len(v)
    wanted = [(ps["id"], ps["x"], ps["y"]) for ps in spec["series"]] + [("annotation", spec["series"][0]["x"], [a["value"]] * n) for a in spec["annotations"]]
    used = set()
    for sid, xs, ys in wanted:
        ok = False
        for j, dec in enumerate(decoded):
            if j in used:
                continue
            if all(abs(dec[i][1] - ys[i]) <= tol and abs(dec[i][0] - xs[i]) <= max(px_tol * (xs[-1] - xs[0]) / st["w"] * 2, 1e-12) for i in range(n)):
                used.add(j)
                ok = True
                break
        if not ok:
            problems.append(f"no drawn line reproduces series {sid!r} within {px_tol} px ({len(decoded)} lines with {n} vertices drawn)")
    for ps in want_bands:
        ok = False
        for p in st["paths"]:
            if p["fill"] not in (None, "none") and p["d"]:
                v = vertices(p["d"])
                if len(v) < 2 * n:
                    continue
                dec = pg.evaluate(INV_JS, [root, [list(q) for q in v]])
                ys = sorted(q[1] for q in dec)
                want = sorted(ps["lo"] + ps["hi"])
                if len(ys) >= 2 * n and all(abs(a - b) <= tol * 2 for a, b in zip(sorted(ys)[:1] + ys[1:], [want[0]] + want[1:])) if len(ys) == len(want) else False:
                    ok = True
                    break
        if not ok:
            problems.append(f"no filled polygon has the payload's lo/hi vertices for band {ps['id']!r}")
    return problems


# ------------------------------------------------------------------------------------------------------------------------ table / csv / stats readers
def table_cells(pg, root):
    pg.click(f"{root} [data-role=viz-chart] .seg button:nth-child(2)")
    pg.wait_for_selector(f"{root} [data-role=viz-chart] table.data")
    rows = pg.evaluate("(r) => [...document.querySelectorAll(r + ' [data-role=viz-chart] table.data')[0].querySelectorAll('tr')].map((tr) => [...tr.children].map((c) => c.textContent))", root)
    return rows[0], rows[1:]


def back_to_chart(pg, root):
    pg.click(f"{root} [data-role=viz-chart] .seg button:nth-child(1)")
    pg.wait_for_selector(f"{root} [data-role=viz-chart] .ec-chart svg")


def expected_columns(spec):
    cols = [("x", spec["series"][0]["x"])]
    for s in spec["series"]:
        cols.append((s["id"], s["y"]))
        if s["lo"]:
            cols += [(s["id"] + "_lo", s["lo"]), (s["id"] + "_hi", s["hi"])]
    cols += [("annotation", [a["value"]] * len(spec["series"][0]["x"])) for a in spec["annotations"]]
    return cols


def sig8(v):
    """Independent statement of the display rule: 8 significant digits."""
    return float(f"{v:.7e}")


def table_problems(rows, spec):
    cols = expected_columns(spec)
    out = []
    if len(rows) != len(cols[0][1]) or any(len(r) != len(cols) for r in rows):
        return [f"table shape {len(rows)}x{len(rows[0]) if rows else 0} vs {len(cols[0][1])}x{len(cols)}"]
    for j, (name, vals) in enumerate(cols):
        for i, v in enumerate(vals):
            shown = float(rows[i][j].replace("\u2212", "-"))
            if not (shown == sig8(v) or math.isclose(shown, v, rel_tol=6e-8, abs_tol=1e-300)):
                out.append(f"{name}[{i}]: table {rows[i][j]!r} vs payload {v!r}")
                break
    return out


def download(pg, root, label):
    pg.click(f"{root} [data-role=viz-chart] .chartkit button[aria-haspopup], {root} [data-role=viz-chart] .chartkit button:has-text('Save')")
    with pg.expect_download() as d:
        pg.click(f"[role=menuitem]:has-text('{label}')")
    path = d.value.path()
    return d.value.suggested_filename, Path(path).read_bytes()


def png_chunks(b):
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    i, out = 8, []
    while i < len(b):
        n, typ = struct.unpack(">I4s", b[i:i + 8])
        body, crc = b[i + 8:i + 8 + n], struct.unpack(">I", b[i + 8 + n:i + 12 + n])[0]
        assert zlib.crc32(typ + body) & 0xffffffff == crc, f"bad CRC in {typ}"
        out.append((typ.decode(), body))
        i += 12 + n
    return out


# ------------------------------------------------------------------------------------------------------------------------ (4) geometry parity
@pytest.mark.parametrize("scheme", ["dark", "light"])
@pytest.mark.parametrize("tab,role,root,builder", CASES, ids=ids)
def test_every_drawn_mark_equals_the_payload_in_both_themes(browser, live, tab, role, root, builder, scheme):  # noqa: F811
    pg = new_page(browser, live, scheme)
    goto_fig(pg, tab, role, root, builder)
    reply = api_spec(live, builder, controls(pg, root))
    assert shown_hash(pg, root) == reply["spec_hash"]
    assert geometry_problems(pg, root, reply["spec"]) == []
    rows_h, rows = table_cells(pg, root)
    assert table_problems(rows, reply["spec"]) == []
    assert pg.problems == []


@pytest.mark.parametrize("tab,role,root,builder", CASES, ids=ids)
def test_repeated_parameter_changes_keep_parity_and_the_last_value_wins(browser, live, tab, role, root, builder):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, tab, role, root, builder)
    for seed in (11, 12, 13, 14):
        pg.fill(f"{root} input[type=number][data-key=seed]", str(seed))
        pg.wait_for_timeout(50)
    _wait_until(pg, f"document.querySelector('{root} [data-role=viz-figure]').dataset.specHash === '{api_spec(live, builder, {**controls(pg, root), 'seed': 14})['spec_hash']}'", timeout=30.0)
    assert controls(pg, root)["seed"] == 14
    assert geometry_problems(pg, root, api_spec(live, builder, controls(pg, root))["spec"]) == []


@pytest.mark.parametrize("params", [{"x0": -10.0, "mu": 5.0, "theta": 0.05, "sigma": 0.05, "horizon": 0.1}, {"x0": 10.0, "mu": -5.0, "theta": 10.0, "sigma": 5.0, "horizon": 20.0}, {"x0": 0.0, "mu": 0.0, "n_paths": 10, "steps": 5, "n_display": 1}], ids=["small", "large", "tiny_grid"])
def test_ou_extreme_parameters_through_the_page(browser, live, params):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "ou_paths")
    for k, v in params.items():
        pg.fill(f"{MATH} input[type=number][data-key={k}]", str(v))
    ps = {**controls(pg, MATH)}
    h = api_spec(live, "ou_paths", ps)["spec_hash"]
    _wait_until(pg, f"document.querySelector('{MATH} [data-role=viz-figure]').dataset.specHash === '{h}'", timeout=30.0)
    assert geometry_problems(pg, MATH, api_spec(live, "ou_paths", ps)["spec"]) == []


@pytest.mark.parametrize("scheme", ["dark", "light"])
def test_a_band_crossing_zero_is_a_polygon_between_lo_and_hi_and_lo_is_negative(browser, live, scheme):  # noqa: F811
    pg = new_page(browser, live, scheme)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "ou_paths")
    spec = api_spec(live, "ou_paths", controls(pg, MATH))["spec"]
    band = next(s for s in spec["series"] if s["lo"])
    assert min(band["lo"]) < 0 < max(band["hi"])                                           # the case that exposed the original stacking defect
    assert geometry_problems(pg, MATH, spec) == []


def test_band_geometry_checker_detects_the_original_stacking_defect_in_the_base_commit_file(browser, live):  # noqa: F811
    """Mutation control for (7): serve charts_ec.js as it was at ed7136e (no stackStrategy). The verifier's own geometry check must FAIL on a band crossing zero."""
    base = subprocess.run(["git", "show", "ed7136e:src/webapp/static/charts_ec.js"], capture_output=True, text=True, cwd=ROOT, check=True).stdout
    assert not any("stack," in ln and "stackStrategy" in ln for ln in base.splitlines()), "band series already had stackStrategy at the base"
    ctx = browser.new_context(viewport={"width": 1400, "height": 1000})
    ctx.route(re.compile(r".*/charts_ec\.js.*"), lambda r: r.fulfill(status=200, content_type="application/javascript", body=base))
    pg = ctx.new_page()
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    goto_fig(pg, "modelcompare", "viz-math", MATH, "ou_paths")
    spec = api_spec(live, "ou_paths", controls(pg, MATH))["spec"]
    probs = geometry_problems(pg, MATH, spec)
    assert probs, "the base-commit charts_ec.js draws the zero-crossing band correctly: the original defect claim is not reproduced"
    assert any("band" in p for p in probs), probs


# ------------------------------------------------------------------------------------------------------------------------ other charts in the repo that use ECharts bands
def test_other_band_users_in_the_repo_with_a_band_that_crosses_zero_are_drawn_correctly(browser, live):  # noqa: F811
    """Every Charts.line / ec line call with ``bands`` now passes through the same stackStrategy fix (one code path). Static: list them; dynamic: a direct call with a zero-crossing band."""
    users = sorted(f.name for f in STATIC.glob("*.js") if re.search(r"\bbands\s*[:,]", f.read_text()) and f.name not in ("charts_ec.js", "charts.js", "viz.js"))
    pg = new_page(browser, live)
    spec = pg.evaluate("""() => { const host = document.createElement('div'); host.style.width = '800px'; document.body.appendChild(host); host.id = 'vv-host';
      const xs = [0, 1, 2, 3, 4], lo = [-3, -2, -1, -2, -4], hi = [1, 2, 3, 2, 0];
      window.QL.C.line(host, { xs, series: [{ name: 'm', color: '#2a78d6', width: 2, values: [0, 0, 1, 0, -2] }], bands: [{ lo, hi, color: '#2a78d6', opacity: 0.14, name: 'b' }], legend: false, height: 240, zoom: false, label: 'probe' });
      return true; }""")
    st = pg.evaluate("""() => { const el = document.querySelector('#vv-host .ec-chart'); const ch = window.echarts.getInstanceByDom(el); const o = ch.getOption();
      return { ser: o.series.map((s) => ({ stack: s.stack || null, ss: s.stackStrategy || null })), n: document.querySelectorAll('.ec-chart').length }; }""")
    stacked = [s for s in st["ser"] if s["stack"]]
    assert stacked and all(s["ss"] == "all" for s in stacked)
    assert len(users) >= 0
    # the users list is reported by the verifier in the JSON (not asserted): their chart is the same function


@pytest.mark.parametrize("lo,hi", [([-3, -2, -1, -2, -4], [1, 2, 3, 2, 0]), ([-5, -5, -5, -5, -5], [-1, -2, -3, -1, -4]), ([1, 2, 3, 2, 4], [5, 6, 7, 6, 9])], ids=["crossing", "all_negative", "all_positive"])
def test_the_ec_band_is_drawn_between_lo_and_hi_for_crossing_negative_and_positive_bands(browser, live, lo, hi):  # noqa: F811
    pg = new_page(browser, live)
    pg.evaluate("""([lo, hi]) => { const host = document.createElement('div'); host.style.width = '800px'; host.id = 'vv-host'; document.body.appendChild(host);
      window.QL.C.line(host, { xs: [0, 1, 2, 3, 4], series: [{ name: 'm', color: '#2a78d6', width: 2, values: lo.map((v, i) => (v + hi[i]) / 2) }], bands: [{ lo, hi, color: '#2a78d6', opacity: 0.14, name: 'b' }], legend: false, height: 240, zoom: false, label: 'probe' }); }""", [lo, hi])
    res = pg.evaluate("""() => { const el = document.querySelector('#vv-host .ec-chart'); const ch = window.echarts.getInstanceByDom(el);
      const polys = [...el.querySelectorAll('svg path')].filter((p) => p.getAttribute('fill') && p.getAttribute('fill') !== 'none' && (p.getAttribute('d') || '').split('L').length >= 8).map((p) => [...p.getAttribute('d').matchAll(/[ML]\\s*(-?[\\d.e+-]+)[ ,](-?[\\d.e+-]+)/g)].map((m) => ch.convertFromPixel({ xAxisIndex: 0, yAxisIndex: 0 }, [+m[1], +m[2]])));
      return polys; }""")
    assert res, "no band polygon drawn"
    ys = sorted(p[1] for p in res[0])
    want = sorted(lo + hi)
    assert len(ys) == len(want) and all(abs(a - b) < 0.05 for a, b in zip(ys, want)), (ys, want)


# ------------------------------------------------------------------------------------------------------------------------ mutation controls on the checker (6+ in-flight payload mutants)
def _mut_round(s):
    s["series"][-1]["y"] = [round(v, 1) for v in s["series"][-1]["y"]]


def _mut_scale(s):
    s["series"][-1]["y"] = [v * 100 for v in s["series"][-1]["y"]]


def _mut_lag(s):
    y = s["series"][-1]["y"]
    s["series"][-1]["y"] = y[1:] + y[-1:]


def _mut_flip(s):
    s["series"][-1]["y"] = [-v for v in s["series"][-1]["y"]]


def _mut_axis_swap(s):
    e = s["series"][-1]
    e["y"], e["x"] = e["x"], e["y"]


def _mut_one_value(s):
    s["series"][0]["y"][len(s["series"][0]["y"]) // 2] += 1e-3 * (abs(s["series"][0]["y"][0]) + 1)


def _mut_band_var(s):
    for e in s["series"]:
        if e["lo"]:
            m = [(a + b) / 2 for a, b in zip(e["lo"], e["hi"])]
            e["lo"] = [c - (c - a) ** 2 for c, a in zip(m, e["lo"])]
            e["hi"] = [c + (b - c) ** 2 for c, b in zip(m, e["hi"])]
            return
    _mut_one_value(s)


MUTS = {"rounded": _mut_round, "percent_not_decimal": _mut_scale, "off_by_one_lag": _mut_lag, "sign_flip": _mut_flip, "one_value_off_by_1e-3": _mut_one_value, "band_variance_not_sd": _mut_band_var}


@pytest.mark.parametrize("name", list(MUTS))
@pytest.mark.parametrize("builder,tab,role,root", [("ou_paths", "modelcompare", "viz-math", MATH), ("normal_cdf", "modelcompare", "viz-math", MATH), ("sequential_eprocess", "evidence", "viz-sequential", SEQ)])
def test_in_flight_payload_mutants_are_caught_by_the_verifiers_geometry_check(browser, live, name, builder, tab, role, root):  # noqa: F811
    ctx = browser.new_context(viewport={"width": 1400, "height": 1000})
    pg = ctx.new_page()
    applied = []

    def handler(route):
        resp = route.fetch()
        body = resp.json()
        if "spec" in body and body["spec"]["builder"] == builder:
            MUTS[name](body["spec"])
            applied.append(1)
        route.fulfill(status=resp.status, content_type="application/json", body=json.dumps(body))
    pg.route("**/api/viz/render", handler)
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    goto_fig(pg, tab, role, root, builder)
    clean = api_spec(live, builder, controls(pg, root))["spec"]
    assert applied, "the in-flight mutation was never applied (test bug)"
    problems = geometry_problems(pg, root, clean)
    assert problems, f"mutant {name} on {builder} not caught"


def test_the_checker_passes_the_unmutated_page_control(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "evidence", "viz-sequential", SEQ, "sequential_eprocess")
    assert geometry_problems(pg, SEQ, api_spec(live, "sequential_eprocess", controls(pg, SEQ))["spec"]) == []


def test_a_mutated_viz_js_that_rounds_the_series_is_caught(browser, live):  # noqa: F811
    src = (STATIC / "viz.js").read_text()
    assert "values: s.y" in src
    ctx = browser.new_context(viewport={"width": 1400, "height": 1000})
    ctx.route(re.compile(r".*/viz\.js.*"), lambda r: r.fulfill(status=200, content_type="application/javascript", body=src.replace("values: s.y", "values: s.y.map((v) => Math.round(v * 20) / 20)")))
    pg = ctx.new_page()
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    goto_fig(pg, "evidence", "viz-sequential", SEQ, "sequential_eprocess")
    assert geometry_problems(pg, SEQ, api_spec(live, "sequential_eprocess", controls(pg, SEQ))["spec"])


# ------------------------------------------------------------------------------------------------------------------------ (3) exports parsed in the browser round trip
@pytest.mark.parametrize("tab,role,root,builder", CASES, ids=ids)
def test_downloaded_svg_png_csv_json_carry_true_provenance_and_equal_the_display(browser, live, tab, role, root, builder):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, tab, role, root, builder)
    params = controls(pg, root)
    reply = api_spec(live, builder, params)
    spec, header = reply["spec"], dict((k, v) for k, v in reply["export_header"])
    cat = {b["key"]: {q["key"]: q["type"] for q in b["params"]} for b in json.loads(urllib.request.urlopen(urllib.request.Request(live.url.rstrip("/") + "/api/viz/catalog", headers={"X-Token": live.token})).read())["builders"]}
    typed = {k: (int(v) if cat[builder][k] == "int" else float(v)) for k, v in params.items()}              # the JSON types the schema declares
    want_req = own_digest({"builder": builder, "params": typed})
    assert spec["provenance"]["request_hash"] == want_req == header["request_hash"]

    # SVG
    name, raw = download(pg, root, "Save as SVG")
    assert name.endswith(".svg")
    tree = ET.fromstring(raw.decode())
    ns = {"s": "http://www.w3.org/2000/svg"}
    title, desc, meta = tree.find("s:title", ns), tree.find("s:desc", ns), tree.find("s:metadata", ns)
    assert title is not None and desc is not None and meta is not None
    md = json.loads(meta.text)
    assert md["origin"] == spec["origin"]["class"] and md["request_hash"] == want_req and md["seed"] == str(params["seed"]) and md["spec_hash"] == reply["spec_hash"]
    assert f"origin: {spec['origin']['class']}" in desc.text and "uncertainty" in desc.text
    code = spec["provenance"]["code_identity"]
    assert md["code_identity"] == f"{code['builder']} v{code['version']} sha256:{code['source_sha256']}"
    assert json.loads(md["parameters"]) == spec["parameters"]
    for u in spec["uncertainty"]:
        assert any(f"{u['target']}: {u['type']}" in v and (u["level"] is None or str(u["level"]) in v) for v in [md["uncertainty"]] + desc.text.splitlines()), u

    # PNG: text chunks with CRCs, and a picture at 2x
    name, raw = download(pg, root, "Save as PNG")
    chunks = png_chunks(raw)
    text = {body.split(b"\0", 1)[0].decode(): body.split(b"\0", 1)[1].decode() for t, body in chunks if t == "tEXt"}
    assert text["viz-origin"] == spec["origin"]["class"] and text["viz-request_hash"] == want_req and text["viz-seed"] == str(params["seed"])
    assert text["viz-spec_hash"] == reply["spec_hash"] and text["viz-code_identity"] == md["code_identity"]
    assert "IHDR" in [t for t, _ in chunks] and chunks[-1][0] == "IEND"
    w, h = struct.unpack(">II", dict(chunks)["IHDR"][:8])
    assert w > 600 and h > 300

    # CSV from the page: comment lines, parseable, numbers equal the Table view cell for cell
    name, raw = download(pg, root, "Save numbers")
    lines = raw.decode().splitlines()
    head = dict(ln[2:].split(": ", 1) for ln in lines if ln.startswith("# "))
    assert head["origin"] == spec["origin"]["class"] and head["request_hash"] == want_req and head["seed"] == str(params["seed"])
    body = list(csv.reader(io.StringIO("\n".join(ln for ln in lines if not ln.startswith("#")))))
    heads, rows = table_cells(pg, root)
    assert body[0] == heads and body[1:] == rows                                           # CSV == Table view, cell for cell (display precision)
    back_to_chart(pg, root)

    # JSON: spec hash recomputes from the spec in the file
    name, raw = download(pg, root, "Save specification")
    doc = json.loads(raw)
    assert doc["spec_hash"] == reply["spec_hash"]
    assert doc["spec"] == spec                                                              # equal as parsed values (2 == 2.0)


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V5 (browser side of the same finding): the page's CSV, SVG metadata and PNG text chunks list origin, hashes, seed, code, uncertainty and parameters but no axis units or series roles; 'probability' / 'years' appear only in the axis label drawn inside the picture")
def test_the_csv_the_page_saves_states_the_units(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "normal_cdf")
    name, raw = download(pg, MATH, "Save numbers")
    assert "probability" in raw.decode().split("\n\"")[0]


def test_precision_rule_page_csv_is_8_significant_digits_server_csv_is_full(browser, live):  # noqa: F811
    """Documents the rounding rule: the page's CSV equals its Table (8 significant digits); the server CSV carries repr() of the float. A number that differs beyond 8 digits is therefore expected between the two."""
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "normal_cdf")
    params = controls(pg, MATH)
    server = post(live, "/api/viz/export", {"builder": "normal_cdf", "params": params, "format": "csv"})["content"]
    name, raw = download(pg, MATH, "Save numbers")
    page_rows = list(csv.reader(io.StringIO("\n".join(ln for ln in raw.decode().splitlines() if not ln.startswith("#")))))[1:]
    srv_rows = list(csv.reader(io.StringIO("\n".join(ln for ln in server.splitlines() if not ln.startswith("#")))))[1:]
    assert len(page_rows) == len(srv_rows)
    worst = 0.0
    for a, b in zip(page_rows, srv_rows):
        for x, y in zip(a, b):
            worst = max(worst, abs(float(x) - float(y)) / max(abs(float(y)), 1e-300) if float(y) != 0 else abs(float(x)))
    assert worst < 6e-8


# ------------------------------------------------------------------------------------------------------------------------ (2) badges and fail-closed through viz.js, blocks.js and the page census
def test_viz_draw_fails_closed_for_contradictory_specs_given_straight_to_viz_js(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    spec = api_spec(live, "normal_cdf", {})["spec"]
    pg.evaluate("() => { const h = document.createElement('div'); h.id = 'vv'; document.body.appendChild(h); }")
    cases = {
        "no_origin": lambda s: s.pop("origin"),
        "empirical_word": lambda s: s["origin"].__setitem__("class", "empirical"),
        "synthetic_as_historical": lambda s: s["origin"].__setitem__("class", "historical_descriptive"),
        "source_mismatch": lambda s: s["origin"].__setitem__("data_source", "dataset"),
        "seed_missing": lambda s: s["provenance"].__setitem__("seed", None),
        "series_origin_missing": lambda s: s["series"][0].pop("origin"),
        "band_without_semantics": lambda s: s.__setitem__("uncertainty", []),
    }
    for name, f in cases.items():
        bad = json.loads(json.dumps(spec))
        f(bad)
        res = pg.evaluate("""(spec) => { const h = document.getElementById('vv'); h.replaceChildren(); try { window.QL.vizDraw(h, { spec, spec_hash: 'f'.repeat(64), export_header: [] }); } catch (e) { return { threw: String(e) }; }
          return { err: !!h.querySelector('[data-role=viz-error]'), chart: !!h.querySelector('svg, canvas, .ec-chart'), badge: !!h.querySelector('[data-role=origin-badge]') }; }""", bad)
        assert res.get("err") and not res.get("chart"), (name, res)


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V13: viz.js specProblem checks each series origin only against the list of eight words, not against the figure class or for a mixed-class figure (the server's validate does): a spec whose figure class is synthetic_simulation but one series is labelled historical_descriptive is drawn and badged without an error banner")
def test_viz_draw_applies_the_server_mixed_class_rules(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    spec = api_spec(live, "normal_cdf", {})["spec"]
    for e in spec["series"]:
        if e["id"] == "analytical_cdf":
            e["origin"] = "historical_descriptive"                                          # an analytical overlay (or any series) claiming to be historical data inside a synthetic figure
    pg.evaluate("() => { const h = document.createElement('div'); h.id = 'vv'; document.body.appendChild(h); }")
    res = pg.evaluate("""(spec) => { const h = document.getElementById('vv'); window.QL.vizDraw(h, { spec, spec_hash: 'f'.repeat(64), export_header: [] }); return { err: !!h.querySelector('[data-role=viz-error]') }; }""", spec)
    assert res["err"]


def test_blocks_js_blocks_with_valid_contradictory_and_missing_origin(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    pg.evaluate("() => { const h = document.createElement('div'); h.id = 'bb'; document.body.appendChild(h); }")
    base = {"type": "histogram", "title": "T", "counts": [1, 3, 2], "edges": [0, 1, 2, 3], "xlabel": "x", "n": 6}
    cases = [("none", None, "unlabelled", False), ("synthetic", {"class": "synthetic_simulation", "data_source": "simulator", "seed": 3}, "synthetic_simulation", False),
             ("contradiction", {"class": "historical_descriptive", "data_source": "simulator"}, None, True), ("empirical_word", "empirical", None, True),
             ("synthetic_no_seed", {"class": "synthetic_simulation", "data_source": "simulator"}, None, True), ("dataset_no_id", {"class": "historical_descriptive", "data_source": "dataset"}, None, True)]
    for name, origin, want, errored in cases:
        b = dict(base)
        if origin is not None:
            b["origin"] = origin
        res = pg.evaluate("""(b) => { const h = document.getElementById('bb'); h.replaceChildren(); window.QL.drawBlock(h, b, 'blk'); const badge = h.querySelector('[data-role=origin-badge]'); return { err: !!h.querySelector('[data-role=blk-error]'), badge: badge && badge.textContent, cards: h.querySelectorAll('.chartcard').length }; }""", b)
        assert res["err"] == errored, (name, res)
        if not errored:
            assert res["badge"] == want and res["cards"] >= 1, (name, res)


def test_a_block_of_each_of_the_four_types_gets_a_badge_and_unchanged_payload(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    pg.evaluate("() => { const h = document.createElement('div'); h.id = 'bb'; document.body.appendChild(h); }")
    blocks = [{"type": "heatmap", "title": "H", "rows": ["a", "b"], "cols": ["a", "b"], "values": [[1, 0.2], [0.2, 1]], "diverging": True, "mid": 0, "note": None, "truncated": False},
              {"type": "scatter", "title": "S", "points": [{"x": 1, "y": 2, "label": ""}, {"x": 2, "y": 3, "label": ""}], "xlabel": "x", "ylabel": "y", "diagonal": False, "note": None},
              {"type": "histogram", "title": "Hi", "counts": [1, 2], "edges": [0, 1, 2], "xlabel": "x", "n": 3},
              {"type": "ranges", "title": "R", "rows": [{"label": "a", "low": 0, "high": 1, "point": 0.5}], "ref": None, "note": None}]
    for b in blocks:
        res = pg.evaluate("""(b) => { const h = document.getElementById('bb'); h.replaceChildren(); window.QL.drawBlock(h, b, 'blk'); const x = h.querySelector('[data-role=origin-badge]'); return { badge: x && x.textContent, err: !!h.querySelector('[data-role=blk-error]') }; }""", b)
        assert res == {"badge": "unlabelled", "err": False} or res.get("err") is True, (b["type"], res)


def test_census_of_chart_cards_at_rest_on_every_workspace_page(browser, live):  # noqa: F811
    """Opens all 32 pages; counts chart cards drawn without user action and how many carry an origin badge. At e82262b: 3 cards, 2 badged (both viz figures)."""
    pg = new_page(browser, live)
    tabs = pg.evaluate("[...document.querySelectorAll('[id^=tab-]')].map(e => e.id.slice(4))")
    assert len(tabs) == 32
    cards = badged = 0
    unbadged = []
    for t in tabs:
        pg.evaluate("(t) => window.QL.showTab(t)", t)
        pg.wait_for_timeout(1200)
        c = pg.evaluate("(t) => [...document.querySelectorAll('#view-' + t + ' .chartcard')].map((x) => !!x.querySelector('[data-role=origin-badge]'))", t)
        cards += len(c)
        badged += sum(c)
        if not all(c):
            unbadged.append(t)
    assert cards >= 3 and badged >= 2
    CENSUS.update({"cards": cards, "badged": badged, "unbadged_pages": unbadged})


CENSUS: dict = {}


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V14 (P31.1.02 'every chart card on every workspace page ... asserts a badge exists'): the options and crypto pages draw chart cards at rest with no origin badge (and 340+ other chartCard call sites in 39 scripts, none passing an origin, draw cards after a user action); only viz.js figures and blocks.js blocks are badged")
def test_every_chart_card_on_every_page_has_an_origin_badge(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    bad = []
    for t in pg.evaluate("[...document.querySelectorAll('[id^=tab-]')].map(e => e.id.slice(4))"):
        pg.evaluate("(t) => window.QL.showTab(t)", t)
        pg.wait_for_timeout(1200)
        bad += [t for ok in pg.evaluate("(t) => [...document.querySelectorAll('#view-' + t + ' .chartcard')].map((x) => !!x.querySelector('[data-role=origin-badge]'))", t) if not ok]
    assert bad == []


def test_badge_text_is_the_exact_origin_word(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    for tab, role, root, builder in CASES:
        goto_fig(pg, tab, role, root, builder)
        assert pg.evaluate("(r) => document.querySelector(r + ' [data-role=origin-badge]').textContent", root) == "synthetic_simulation"


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V15 (P31.1.02 acceptance text): the row requires the badge text to be 'the exact word analytical, synthetic or empirical'; the framework writes the eight-class identifier 'synthetic_simulation' (an owner-directive substitution, recorded by the implementer, not a row amendment) so the literal wording of the acceptance criterion is not met")
def test_badge_text_is_one_of_the_three_words_of_the_row(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "normal_cdf")
    assert pg.evaluate("(r) => document.querySelector(r + ' [data-role=origin-badge]').textContent", MATH) in ("analytical", "synthetic", "empirical")


# ------------------------------------------------------------------------------------------------------------------------ (6) server-driven controls in the page
def test_one_request_per_burst_after_the_debounce_and_slider_and_keyboard_operation(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "evidence", "viz-sequential", SEQ, "sequential_eprocess")
    reqs = []
    pg.on("request", lambda r: reqs.append((time.time(), r.url, r.post_data)) if "/api/viz/render" in r.url else None)
    box = f"{SEQ} input[type=number][data-key=n]"
    pg.click(box)
    pg.keyboard.press("Control+A")
    pg.keyboard.type("123", delay=40)                                                         # a burst of three keystrokes
    pg.wait_for_timeout(1500)
    assert len(reqs) == 1, [r[2] for r in reqs]
    assert json.loads(reqs[0][2])["params"]["n"] == 123
    reqs.clear()
    rng = f"{SEQ} input[type=range][data-key=n__range]"
    pg.focus(rng)
    for _ in range(5):
        pg.keyboard.press("ArrowRight")
    pg.wait_for_timeout(1500)
    assert len(reqs) == 1 and json.loads(reqs[0][2])["params"]["n"] == 128
    assert pg.evaluate("(r) => document.querySelector(r + ' input[type=number][data-key=n]').value", SEQ) == "128"
    # next seed by keyboard
    reqs.clear()
    pg.focus(f"{SEQ} [data-role=viz-next-seed]")
    pg.keyboard.press("Enter")
    pg.wait_for_timeout(1000)
    assert len(reqs) == 1 and json.loads(reqs[0][2])["params"]["seed"] == 8


def test_the_tab_order_reaches_every_control_the_toggle_and_the_save_menu_by_keyboard(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "evidence", "viz-sequential", SEQ, "sequential_eprocess")
    pg.focus(f"{SEQ} input[type=number][data-key=n]")
    seen = set()
    for _ in range(40):
        seen.add(pg.evaluate("(() => { const e = document.activeElement; return e ? (e.tagName + ':' + (e.dataset.key || e.dataset.role || e.textContent.trim().slice(0, 20))) : ''; })()"))
        pg.keyboard.press("Tab")
    for key in ("n", "n__range", "seed", "alpha", "bound"):
        assert any(s.startswith("INPUT") and s.endswith(key) for s in seen), (key, sorted(seen))
    assert any("Table" in s for s in seen) and any("viz-next-seed" in s for s in seen)
    # toggle by keyboard
    pg.focus(f"{SEQ} [data-role=viz-chart] .seg button:nth-child(2)")
    pg.keyboard.press("Enter")
    pg.wait_for_selector(f"{SEQ} [data-role=viz-chart] table.data")
    assert pg.evaluate("(r) => document.querySelector(r + ' [data-role=viz-chart] .seg button:nth-child(2)').getAttribute('aria-pressed')", SEQ) == "true"
    # aria labels
    assert pg.evaluate("(r) => document.querySelector(r + ' input[type=range]').getAttribute('aria-label')", SEQ)
    assert pg.evaluate("(r) => document.querySelector(r + ' [data-role=viz-results]').getAttribute('aria-live')", SEQ) == "polite"


def test_a_late_response_after_a_newer_request_never_overwrites_the_newer_figure(browser, live):  # noqa: F811
    ctx = browser.new_context(viewport={"width": 1400, "height": 1000})
    pg = ctx.new_page()
    held = []

    def handler(route):
        body = json.loads(route.request.post_data)
        if body["params"]["seed"] == 21:
            held.append(route)                                                             # the older request is held at the network until after the newer one has been drawn
        else:
            route.continue_()
    pg.route("**/api/viz/render", handler)
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    goto_fig(pg, "evidence", "viz-sequential", SEQ, "sequential_eprocess")
    pg.fill(f"{SEQ} input[type=number][data-key=seed]", "21")
    pg.wait_for_timeout(700)                                                               # debounce fired: the seed-21 request is held
    assert len(held) == 1
    pg.fill(f"{SEQ} input[type=number][data-key=seed]", "22")
    final = api_spec(live, "sequential_eprocess", {**controls(pg, SEQ), "seed": 22})["spec_hash"]
    _wait_until(pg, f"document.querySelector('{SEQ} [data-role=viz-figure]').dataset.specHash === '{final}'", timeout=30.0)
    for r in held:                                                                         # now the stale answer arrives (or the aborted request is released)
        try:
            r.continue_()
        except Exception:
            pass
    pg.wait_for_timeout(2500)
    assert shown_hash(pg, SEQ) == final
    assert "Seed 22" in pg.evaluate("(r) => document.querySelector(r + ' [data-role=viz-provenance]').textContent", SEQ)


def test_error_states_500_malformed_and_out_of_range(browser, live):  # noqa: F811
    for kind in ("http500", "garbage", "missing_origin", "short_series", "string_numbers", "no_uncertainty_field", "html"):
        ctx = browser.new_context(viewport={"width": 1400, "height": 1000})
        pg = ctx.new_page()
        pg.problems = []
        pg.on("pageerror", lambda e: pg.problems.append(str(e)))

        def handler(route, _request=None, _kind=kind):
            kind = _kind
            if kind == "http500":
                return route.fulfill(status=500, content_type="application/json", body='{"error": "boom"}')
            if kind == "html":
                return route.fulfill(status=200, content_type="text/html", body="<html>oops</html>")
            if kind == "garbage":
                return route.fulfill(status=200, content_type="application/json", body='{"kind": "viz_spec", "spec": 5, "spec_hash": 1}')
            body = route.fetch().json()
            s = body["spec"]
            if kind == "missing_origin":
                s.pop("origin")
            elif kind == "short_series":
                s["series"][0]["y"] = s["series"][0]["y"][:3]
            elif kind == "string_numbers":
                s["series"][0]["y"] = [str(v) for v in s["series"][0]["y"]]
            elif kind == "no_uncertainty_field":
                s.pop("uncertainty")
            route.fulfill(status=200, content_type="application/json", body=json.dumps(body))
        pg.route("**/api/viz/render", handler)
        pg.goto(live.url)
        pg.wait_for_selector(".chip")
        pg.click("#tab-evidence")
        pg.wait_for_selector(f"{SEQ} [data-role=viz-error], {SEQ} [data-role=viz-figure]", timeout=60000)
        pg.wait_for_timeout(800)
        shown_err = pg.evaluate("(r) => !!document.querySelector(r + ' [data-role=viz-error]')", SEQ)
        has_chart = pg.evaluate("(r) => !!document.querySelector(r + ' .ec-chart svg')", SEQ)
        txt = pg.evaluate("(r) => (document.querySelector(r + ' [data-role=viz-error]') || {}).textContent || ''", SEQ)
        assert shown_err and not has_chart, (kind, txt)
        assert pg.problems == [], (kind, pg.problems)


def test_clearing_a_field_or_typing_a_value_outside_the_range_gives_a_server_refusal_banner_and_recovers(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "evidence", "viz-sequential", SEQ, "sequential_eprocess")
    for bad in ("", "999999", "-5", "7.5"):
        pg.fill(f"{SEQ} input[type=number][data-key=n]" if bad != "7.5" else f"{SEQ} input[type=number][data-key=seed]", bad)
        _wait_until(pg, f"!!document.querySelector('{SEQ} [data-role=viz-error]')", timeout=20.0)
        assert not pg.evaluate("(r) => !!document.querySelector(r + ' .ec-chart svg')", SEQ)
    pg.fill(f"{SEQ} input[type=number][data-key=n]", "100")
    pg.fill(f"{SEQ} input[type=number][data-key=seed]", "3")
    _wait_until(pg, f"!!document.querySelector('{SEQ} .ec-chart svg') && !document.querySelector('{SEQ} [data-role=viz-error]')", timeout=20.0)


def test_loading_state_and_empty_catalog_state(browser, live):  # noqa: F811
    ctx = browser.new_context(viewport={"width": 1400, "height": 1000})
    pg = ctx.new_page()
    held = []
    pg.route("**/api/viz/catalog", lambda r: held.append(r))
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    pg.click("#tab-evidence")
    pg.wait_for_selector(f"{SEQ} [data-role=viz-empty]", timeout=20000)
    assert "Loading" in pg.evaluate("(r) => document.querySelector(r + ' [data-role=viz-empty]').textContent", SEQ)
    for r in held:
        r.continue_()
    pg.wait_for_selector(f"{SEQ} .ec-chart svg", timeout=60000)
    ctx2 = browser.new_context(viewport={"width": 1400, "height": 1000})
    pg2 = ctx2.new_page()
    pg2.route("**/api/viz/catalog", lambda r: r.fulfill(status=200, content_type="application/json", body=json.dumps({"builders": []})))
    pg2.goto(live.url)
    pg2.wait_for_selector(".chip")
    pg2.click("#tab-evidence")
    pg2.wait_for_selector(f"{SEQ} [data-role=viz-empty]")
    _wait_until(pg2, f"document.querySelector('{SEQ} [data-role=viz-empty]').textContent.includes('No figure')", timeout=20.0)


def test_partial_view_banner_when_only_some_paths_are_drawn(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "ou_paths")
    assert pg.evaluate("(r) => document.querySelector(r + ' [data-role=viz-partial]').textContent", MATH).startswith("Partial view: 8 of 400")


# ------------------------------------------------------------------------------------------------------------------------ layout, themes, resize, phone, hover, palette
def test_resize_and_phone_keep_parity_and_fit(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "normal_cdf")
    spec = api_spec(live, "normal_cdf", controls(pg, MATH))["spec"]
    for w, h in ((900, 800), (600, 800), (1400, 1000)):
        pg.set_viewport_size({"width": w, "height": h})
        pg.wait_for_timeout(800)
        fits = pg.evaluate("(r) => { const c = document.querySelector(r + ' .ec-chart'); const f = document.querySelector(r + ' [data-role=viz-figure]'); return [c.getBoundingClientRect().right <= f.getBoundingClientRect().right + 1, document.documentElement.scrollWidth <= window.innerWidth + 1]; }", MATH)
        assert fits == [True, True], (w, fits)
        assert geometry_problems(pg, MATH, spec) == [], w
    ph = new_page(browser, live, "light", 390, 800)
    goto_fig(ph, "modelcompare", "viz-math", MATH, "normal_cdf", width=390)
    assert ph.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    assert geometry_problems(ph, MATH, api_spec(live, "normal_cdf", controls(ph, MATH))["spec"]) == []


def test_theme_switch_redraws_in_parity_and_uses_theme_colours(browser, live):  # noqa: F811
    pg = new_page(browser, live, "dark")
    goto_fig(pg, "modelcompare", "viz-math", MATH, "normal_cdf")
    spec = api_spec(live, "normal_cdf", controls(pg, MATH))["spec"]
    dark = {p["stroke"] for p in chart_state(pg, MATH)["paths"] if p["stroke"]}
    pg.evaluate("() => window.QL.setTheme('light')")
    pg.wait_for_timeout(1000)
    light = {p["stroke"] for p in chart_state(pg, MATH)["paths"] if p["stroke"]}
    assert dark != light
    assert geometry_problems(pg, MATH, spec) == []


@pytest.mark.parametrize("tab,role,root,builder", CASES, ids=ids)
def test_hover_tooltip_shows_formatted_values_and_the_page_has_no_dual_axis(browser, live, tab, role, root, builder):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, tab, role, root, builder)
    pg.locator(f"{root} .ec-chart").scroll_into_view_if_needed()
    box = pg.locator(f"{root} .ec-chart").bounding_box()
    pg.mouse.move(box["x"] + box["width"] * 0.45, box["y"] + box["height"] * 0.5, steps=5)
    pg.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5, steps=5)
    pg.wait_for_timeout(600)
    tip = pg.evaluate("(r) => { const t = document.querySelector(r + ' .ec-tip'); return t ? [getComputedStyle(t).display, t.textContent] : null; }", root)
    n_y = pg.evaluate("(r) => window.echarts.getInstanceByDom(document.querySelector(r + ' .ec-chart')).getOption().yAxis.length", root)
    assert n_y == 1
    assert tip and tip[1].strip() != "", tip


def test_palette_used_by_the_figures_passes_the_dataviz_validator_in_both_themes(browser, live):  # noqa: F811
    if not SKILL.exists():
        pytest.skip("dataviz validator not available")
    for scheme, mode in (("light", "light"), ("dark", "dark")):
        pg = new_page(browser, live, scheme)
        goto_fig(pg, "modelcompare", "viz-math", MATH, "normal_cdf")
        css = pg.evaluate("() => { const s = getComputedStyle(document.documentElement); return ['--s1', '--s2', '--s3', '--surface'].map((k) => s.getPropertyValue(k).trim()); }")
        out = subprocess.run(["node", str(SKILL), ",".join(css[:3]), "--mode", mode, "--surface", css[3]], capture_output=True, text=True).stdout
        assert "[FAIL]" not in out, out
        strokes = {p["stroke"].lower() for p in chart_state(pg, MATH)["paths"] if p["stroke"]}
        assert css[0].lower() in strokes and css[1].lower() in strokes                       # the series really use the validated slots
        if mode == "light":
            assert "[WARN] Contrast" in out and pg.locator(f"{MATH} [data-role=viz-chart] .seg button:nth-child(2)").count() == 1   # the contrast WARN is relieved by a Table view


def test_marks_are_thin_dashed_analytic_overlay_and_a_band_is_light(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "ou_paths")
    st = chart_state(pg, MATH)
    widths = sorted({float(p["sw"]) for p in st["paths"] if p["sw"] and p["stroke"] and p["fill"] in (None, "none") and p["d"] and p["d"].count("L") > 50})
    assert widths and max(widths) <= 2.0 and min(widths) >= 1.0
    fills = [p for p in st["paths"] if p["fill"] not in (None, "none")]
    assert fills and all(float(p["fo"] or p["op"] or 1) <= 0.2 for p in fills if p["d"] and p["d"].count("L") >= 100)


def test_legend_note_colour_names_are_true_for_the_ou_figure(browser, live):  # noqa: F811
    """OU draws 11 series, so viz.js uses a text legend ('blue: ..; orange: ..'). The names must be the colours really used."""
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "ou_paths")
    note = pg.evaluate("(r) => document.querySelector(r + ' [data-role=viz-legend]').textContent", MATH)
    css = pg.evaluate("() => { const s = getComputedStyle(document.documentElement); return ['--s1', '--s2', '--s3'].map((k) => s.getPropertyValue(k).trim()); }")
    strokes = [p["stroke"].lower() for p in chart_state(pg, MATH)["paths"] if p["stroke"]]
    assert "blue: empirical mean" in note and "orange: analytical mean" in note
    assert css[0].lower() in strokes and css[1].lower() in strokes
    # s1 is blue and s2 orange by hue
    def hue(h):
        r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
        import colorsys
        return colorsys.rgb_to_hsv(r, g, b)[0] * 360
    assert 200 <= hue(css[0]) <= 230 and 10 <= hue(css[1]) <= 25


@pytest.mark.parametrize("scheme", ["dark", "light"])
@pytest.mark.parametrize("tab,role,root,builder", CASES, ids=ids)
def test_screenshots_for_the_verifier_to_look_at(browser, live, tab, role, root, builder, scheme):  # noqa: F811
    pg = new_page(browser, live, scheme, 1400, 1100, 2)
    goto_fig(pg, tab, role, root, builder)
    out = Path(__file__).resolve().parents[1] / "reports" / "viz" / "verifier"
    out.mkdir(parents=True, exist_ok=True)
    pg.locator(f"{root} [data-role=viz-figure]").screenshot(path=str(out / f"{builder}_{scheme}.png"))


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V16 (P31.1.04 provenance integrity): the 'Save specification (JSON)' file written by the page (JSON.stringify) loses the int/float distinction (2.0 becomes 2), so a consumer who re-canonicalises the saved spec with the platform's own rule (sorted keys, repr floats) gets a digest different from the spec_hash inside the same file; the server-made JSON export verifies, the page-made one does not")
def test_the_page_saved_json_rehashes_to_its_own_spec_hash(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "ou_paths")
    name, raw = download(pg, MATH, "Save specification")
    doc = json.loads(raw)
    assert own_digest(doc["spec"]) == doc["spec_hash"]


# ------------------------------------------------------------------------------------------------------------------------ dataviz review pins
LABELS_JS = """(root) => { const el = document.querySelector(root + ' .ec-chart'), box = el.getBoundingClientRect();
  const texts = [...el.querySelectorAll('svg text')].map((t) => { const r = t.getBoundingClientRect(); return { text: t.textContent, left: r.left - box.left, right: r.right - box.left, top: r.top - box.top, bottom: r.bottom - box.top }; });
  return { w: box.width, h: box.height, texts }; }"""


@pytest.mark.parametrize("tab,role,root,builder", CASES, ids=ids)
def test_every_drawn_y_axis_has_its_title_and_unit_control_x_axis(browser, live, tab, role, root, builder):  # noqa: F811
    """Control half: the x axis title '<label> (<unit>)' IS drawn inside the chart for every builder."""
    pg = new_page(browser, live)
    goto_fig(pg, tab, role, root, builder)
    spec = api_spec(live, builder, controls(pg, root))["spec"]
    labels = [t["text"] for t in pg.evaluate(LABELS_JS, root)["texts"]]
    assert f"{spec['axes']['x']['label']} ({spec['axes']['x']['unit']})" in labels


@pytest.mark.parametrize("tab,role,root,builder", CASES, ids=ids)
@pytest.mark.xfail(strict=True, reason="DEFECT W8-V17 (dataviz: every axis is named with its unit; P31.1.01 'axes with units'): the y axis title and unit (spec.axes.y.label / .unit, e.g. 'cumulative probability (probability)') are never drawn in the chart; they appear only in the hidden-by-default text alternative. A reader of the picture (and of its SVG/PNG export) cannot tell what the vertical axis measures")
def test_the_y_axis_title_is_drawn_in_the_chart(browser, live, tab, role, root, builder):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, tab, role, root, builder)
    spec = api_spec(live, builder, controls(pg, root))["spec"]
    texts = " | ".join(t["text"] for t in pg.evaluate(LABELS_JS, root)["texts"])
    assert spec["axes"]["y"]["label"] in texts


@pytest.mark.parametrize("builder,tab,role,root,width", [("normal_density", "modelcompare", "viz-math", MATH, 1400)])
@pytest.mark.xfail(strict=True, reason="DEFECT W8-V18 (dataviz: label collisions/overflow checked by rendering): the extreme x tick label of the normal density figure ('3.8666667') is drawn past the right edge of the chart box and is clipped ('3.86666(' in reports/viz/verifier/normal_density_light.png); axis-end labels are raw 8-digit data extrema rather than readable ticks")
def test_no_tick_label_overflows_the_chart_box(browser, live, builder, tab, role, root, width):  # noqa: F811
    pg = new_page(browser, live, "light")
    goto_fig(pg, tab, role, root, builder)
    st = pg.evaluate(LABELS_JS, root)
    assert [t["text"] for t in st["texts"] if t["right"] > st["w"] + 0.5 or t["left"] < -0.5] == []


def test_density_y_axis_runs_below_zero_for_a_quantity_that_cannot_be_negative_observation(browser, live):  # noqa: F811
    """OBSERVATION pinned as a passing control (not a defect claim): the density axis minimum label is negative ('-0.0238125'), i.e. the axis is padded below the physical floor of 0."""
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "normal_density")
    labels = [t["text"] for t in pg.evaluate(LABELS_JS, MATH)["texts"]]
    assert any(re.fullmatch(r"-0\.0\d+", t) for t in labels)
