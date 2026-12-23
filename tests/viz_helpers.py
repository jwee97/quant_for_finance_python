"""Shared helpers of the visualisation-framework tests (tests/test_viz_*.py): a live app, a page that has opened a figure, and the browser-versus-payload parity reader (layer 2)."""

from __future__ import annotations

import json
import math
import re
import urllib.request

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_workspaces_browser import _page, _wait_until

PRECISION = 8                                         # the framework's display rule: 8 significant digits (viz.js DIGITS)


def start_app(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("viz_root"), config)
    bundle = make_bundle(n_assets=3, n=300, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("viz_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    return server.start(app, "127.0.0.1", 0)


def post(running, path, body):
    req = urllib.request.Request(running.url.rstrip("/") + path, data=json.dumps(body).encode(), method="POST", headers={"X-Token": running.token, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def display(v) -> str:
    """The text viz.js writes for a number: ``String(Number(v.toPrecision(8)))`` (JavaScript's number-to-string rules for the common ranges)."""
    if v is None:
        return "n/a"
    r = float(f"{v:.{PRECISION - 1}e}")
    return repr(int(r)) if r == int(r) and abs(r) < 1e21 else repr(r)


def close_enough(shown: str, value, rtol: float = 6e-8) -> bool:
    """A displayed number equals the payload's to the display precision (half a unit of the 8th significant digit is at most 5e-8 relative; small absolute floor for zero)."""
    if value is None:
        return shown == "n/a"
    try:
        s = float(shown.replace("\u2212", "-").replace(",", ""))
    except ValueError:
        return False
    return math.isclose(s, value, rel_tol=rtol, abs_tol=1e-12)


def open_figure(browser, running, tab: str, role: str, builder: str | None = None):
    pg = _page(browser, running)
    pg.click(f"#tab-{tab}")
    pg.wait_for_selector(f"[data-role={role}] [data-role=viz-figure]", timeout=60000)
    if builder:
        pg.select_option(f"[data-role={role}] select[data-key=builder]", builder)
    _wait_until(pg, f"document.querySelector('[data-role={role}] [data-role=viz-figure]') !== null && !document.querySelector('[data-role={role}]').hasAttribute('aria-busy')", timeout=60.0)
    return pg


# ------------------------------------------------------------------------------------------------------------------------------------ layer 2: browser versus payload
READ_DOM = """(root) => {
  const fig = document.querySelector(root + ' [data-role=viz-figure]');
  const svg = fig.querySelector('svg.chart');
  const texts = [...svg.querySelectorAll('text')].map((t) => ({ text: t.textContent, transform: t.getAttribute('transform'), anchor: t.getAttribute('text-anchor') }));
  const paths = [...svg.querySelectorAll('path')].map((p) => ({ d: p.getAttribute('d'), stroke: p.getAttribute('stroke'), fill: p.getAttribute('fill'), fillOpacity: p.getAttribute('fill-opacity') }));
  return { texts, paths, origin: fig.dataset.origin, badge: (fig.querySelector('[data-role=origin-badge]') || {}).textContent || null };
}"""
NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.I)


def _fit(pairs):
    """Least-squares line px = a + b * value through (value, px) pairs; returns (a, b, worst residual in px)."""
    n = len(pairs)
    mv = sum(v for v, _ in pairs) / n
    mp = sum(p for _, p in pairs) / n
    b = sum((v - mv) * (p - mp) for v, p in pairs) / sum((v - mv) ** 2 for v, _ in pairs)
    a = mp - b * mv
    return a, b, max(abs(a + b * v - p) for v, p in pairs)


def scales(dom: dict):
    """The linear maps value -> pixel of both axes, FITTED FROM THE DRAWN TICK LABELS (text and position) and not from anything the framework says about its own scale."""
    xs, ys = [], []
    for t in dom["texts"]:
        m = re.match(r"translate\(([-\d.e]+) ([-\d.e]+)\)", t["transform"] or "")
        if not m or not re.fullmatch(NUM.pattern, t["text"].replace("\u2212", "-"), re.I):
            continue
        v = float(t["text"].replace("\u2212", "-"))
        (ys if t["anchor"] == "end" else xs).append((v, float(m.group(2 if t["anchor"] == "end" else 1))))
    return _fit(xs), _fit(ys), len(xs), len(ys)


def polylines(dom: dict, n: int):
    """The drawn data lines in document order: (stroke, [(px, py)...]) for every path with ``n`` points."""
    out = []
    for p in dom["paths"]:
        pts = re.findall(r"[ML]\s*(-?[\d.e+-]+)[ ,](-?[\d.e+-]+)", p["d"] or "")
        if len(pts) == n and p["fill"] in (None, "none"):
            out.append((p["stroke"], [(float(a), float(b)) for a, b in pts]))
    return out


def parity(dom: dict, spec: dict, tol_px: float = 0.05) -> list[str]:
    """Every discrepancy between the drawn SVG and the payload, as text (an empty list means parity). Geometry: the x and y of every vertex of every series line, mapped through the scale fitted from the
    drawn tick labels, must equal the payload to ``tol_px`` pixels (the path's own coordinates are rounded to 1e-4 px)."""
    problems = []
    (xa, xb, xres), (ya, yb, yres), nx, ny = scales(dom)
    if nx < 2 or ny < 2:
        return [f"too few numeric tick labels to fit a scale ({nx} x, {ny} y)"]
    if xres > 0.6 or yres > 0.6:
        problems.append(f"the tick labels are not linear in their positions (residual {xres:.2f} / {yres:.2f} px)")
    series = spec["series"]
    n = len(series[0]["x"])
    drawn = polylines(dom, n)
    want = [s for s in series] + [{"id": "annotation:" + a["label"], "x": series[0]["x"], "y": [a["value"]] * n} for a in spec["annotations"] if a["kind"] == "hline"]
    lines = [ln for ln in drawn]
    if len(lines) < len(want):
        problems.append(f"{len(want)} series expected, {len(lines)} lines drawn")
    for k, s in enumerate(want):
        if k >= len(lines):
            break
        for i, (px, py) in enumerate(lines[k][1]):
            ex, ey = xa + xb * s["x"][i], ya + yb * s["y"][i]
            if abs(px - ex) > tol_px or abs(py - ey) > tol_px:
                problems.append(f"series {s['id']!r} vertex {i}: drawn ({px:.3f}, {py:.3f}) px, payload says ({ex:.3f}, {ey:.3f}) px")
                break
    rest = lines[len(want):]
    for s in series:                                                                   # a band is drawn as two edge lines after the series lines: each edge must equal the payload's lo / hi
        for field in ("lo", "hi"):
            if s[field] is None:
                continue
            ok = False
            for j, (_, pts) in enumerate(rest):
                if all(abs(px - (xa + xb * s["x"][i])) <= tol_px and abs(py - (ya + yb * s[field][i])) <= tol_px for i, (px, py) in enumerate(pts)):
                    ok = True
                    rest.pop(j)
                    break
            if not ok:
                problems.append(f"the band edge {field!r} of series {s['id']!r} is not drawn where the payload says")
    return problems
