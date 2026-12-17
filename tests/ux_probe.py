"""Browser probes for the frontend conformance suite (MASTER_SPEC section 22; ``tests/test_webapp_ux_conformance_browser.py``, ``scripts/frontend_conformance_report.py``).

Everything here measures what a real Chromium shows: nothing is claimed from reading the source. A *workspace* is a lab card on an existing page (``WORKSPACES``); a probe opens its page, drives the
card's own controls and records what appeared. The probes do not know what a "correct" result is (the labs' own tests do); they ask whether the page behaves the way section 22 asks:

* states: ``empty`` (before anything is run the card says what to do), ``loading`` (a slow answer shows a busy sign), ``error`` (a refused request shows its message on the page), ``unavailable`` (a
  request that never reaches the server is reported, not swallowed), ``partial`` (an answer with half of its fields missing does not crash the page);
* ``controls``: changing a control changes the request that is sent, and the run button can be reached and used from the keyboard;
* ``provenance``: the result says whether it is simulated, historical, from a user file, ...; ``explanations``: assumptions, references, parameter descriptions are on the page;
* ``phone`` (390 px wide: no horizontal scroll) and ``themes`` (text contrast in light and dark); ``export`` (a chart's numbers can be saved as CSV, a chart as SVG / PNG);
* ``charts``: which chart-kit functions the card called (``window.Charts`` is wrapped before the page loads and every call is recorded), which families that makes, and which tables.

A probe returns plain data. Heuristics (the chart families from the kit function and the words of a chart's title and series names; the contrast sampled from the first 80 text elements) are documented
in ``docs/frontend_conformance.md`` and can be wrong at the margins; the numbers are what the browser reported.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

INIT_SCRIPT = r"""
(() => {
  window.__fetches = []; window.__calls = [];
  const origFetch = window.fetch;
  window.fetch = function (url, init) {
    const rec = { url: String(url), method: (init && init.method) || "GET", body: init && typeof init.body === "string" ? init.body.slice(0, 30000) : null, t: Date.now() };
    window.__fetches.push(rec);
    return origFetch.apply(this, arguments).then((r) => { rec.status = r.status; return r; }, (e) => { rec.status = "network"; throw e; });
  };
  const KIT = ["line", "columns", "mirror", "hbars", "ranges", "stack", "heatmap", "matrix", "scatter", "histogram"];
  let raw, proxy, cache = {};
  const wrap = (name, fn) => cache[name] && cache[name].fn === fn ? cache[name].w : (cache[name] = { fn, w: function (host, opts) {
    try { const o = opts || {}; window.__calls.push({ fn: name, host, keys: Object.keys(o).slice(0, 40), label: typeof o.label === "string" ? o.label : "", series: Array.isArray(o.series) ? o.series.map((s) => (s && s.name) || "").slice(0, 12) : [], n: Array.isArray(o.series) ? o.series.length : 0 }); } catch (e) {}
    return fn.apply(this, arguments); } }).w;
  Object.defineProperty(window, "Charts", { configurable: true, get() { return proxy; }, set(v) { raw = v; proxy = new Proxy(raw, { get(t, p) { const x = t[p]; return typeof x === "function" && KIT.includes(p) ? wrap(p, x) : x; }, set(t, p, v) { t[p] = v; return true; } }); } });
})();
"""


@dataclass
class Workspace:
    name: str
    tab: str
    card: str                                   # CSS selector of the lab card on its page
    run: str                                    # the card's run button
    results: str                                # where the card shows what a run produced
    prep: list = field(default_factory=list)    # steps that bring the card to a runnable view: a CSS selector to click, or a function of the page
    numeric: str = "input[type=number]"         # a control whose value is changed to check that the request follows it
    timeout: float = 120.0
    page_run: str = ""                          # the page's own primary run button (CSS, inside the page's view): its charts are part of the workspace too
    page_timeout: float = 150.0
    page_views: list = field(default_factory=list)   # further views of the page to open after the run (CSS selectors to click, in order); the charts of each are recorded
    tabs: str = ""                              # catalogue-driven cards: CSS selector of the view buttons (``data-tab``); with it ``probe_kinds`` runs every analysis of every view
    app: str = "default"                        # which test application serves it: "default" (synthetic prices) or "fundamentals" (the fundamentals tests' application)


def _wait(selector):
    return lambda pg: pg.wait_for_selector(selector, timeout=60000)


def _evidence_values(pg):
    """The sequential evidence card needs something to analyse: typed numbers with their bound (what the card's own browser test does). The card redraws when its list of experiments arrives, so the choice is
    made again until it sticks."""
    sel = "[data-role=sequential-card]"
    pg.wait_for_selector(sel + " select[data-key=source]", timeout=60000)
    for _ in range(8):
        pg.select_option(sel + " select[data-key=source]", "values")
        pg.wait_for_timeout(600)
        if pg.locator(sel + " textarea[data-key=values]").count():
            break
    pg.fill(sel + " textarea[data-key=values]", ", ".join(f"{0.2 + 0.8 * ((i * 37) % 100 - 50) / 50:.4f}" for i in range(250)))
    pg.fill(sel + " input[data-key=bound]", "1.5")


WORKSPACES: dict[str, Workspace] = {w.name: w for w in [
    Workspace("Alpha Lab", "alphalab", "[data-role=aml-card][data-lab=aml-alpha]", "[data-role=aml-run]", "[data-role=aml-results]", tabs=".aml-tabs button", page_run="[data-role=run-factors]"),
    Workspace("Machine Learning Lab", "ml", "[data-role=aml-card][data-lab=aml-ml]", "[data-role=aml-run]", "[data-role=aml-results]", tabs=".aml-tabs button"),
    Workspace("Options and Volatility Lab", "options", "[data-role=ovl-card]", "[data-role=ovl-run]", "[data-role=ovl-results]", page_views=["[data-role=allow-model]", ".tabsmall button:text-is('Smile and skew')", ".tabsmall button:text-is('Surface and term')", ".tabsmall button:text-is('Volatility surface')", ".tabsmall button:text-is('Implied distribution')", ".tabsmall button:text-is('Hedging cost')", ".tabsmall button:text-is('Greeks and risk')", ".tabsmall button:text-is('Structure payoff')"]),
    Workspace("Portfolio Construction Lab", "alphalab", "[data-role=pfe-card]", "[data-role=pfe-run]", "[data-role=pfe-results]", tabs=".pfe-tabs button"),
    Workspace("Covariance Research Lab", "universe", "[data-role=cov-card]", "[data-role=cov-run]", "[data-role=cov-results]", page_run="button.btn.primary:text-is('Run the universe study')"),
    Workspace("Regime Research Lab", "regime", "[data-role=regime-bayes-card]", "[data-role=rb-run]", "[data-role=rb-results]", page_run="button.btn.primary:text-is('Estimate regimes')"),
    Workspace("Market Microstructure Lab", "exec", "[data-role=micro-card]", "[data-role=micro-run]", "[data-role=micro-results]", page_run="button.btn.primary:text-is('Run the algorithms')"),
    Workspace("Systemic Risk Lab", "scenarios", "[data-role=sys-card]", "[data-role=sys-run]", "[data-role=sys-results]", page_run="button.btn.primary:text-is('Generate the scenarios')"),
    Workspace("Fundamentals Lab", "fundamentals", "#view-fundamentals", ".runbar button.btn.primary", "#fundamentals-results", prep=[_wait("#fundamentals .panel"), "#fundamentals .labtop button[data-mode=lab15]", _wait("[data-role=lab15-inputs]")], app="fundamentals"),
    Workspace("Statistical Evidence Lab", "evidence", "[data-role=sequential-card]", "[data-role=seq-run]", "[data-role=seq-results]", prep=[_evidence_values], page_run="button.btn.primary:text-is('Run the feature study')"),
    Workspace("Mathematical Research Lab", "modelcompare", "[data-role=mathlib-card]", "[data-role=ml-run]", "[data-role=ml-results]", page_run="button.btn.primary:text-is('Run the comparison')"),
]}

PROVENANCE = re.compile(r"\b(simulated|synthetic|historical|platform data|your file|user file|replicated|prospective|typed|illustrat|generated|demonstration)", re.I)
ASSUMPTIONS = re.compile(r"(assum|relies on|rely on|what this (?:relies|shows|means)|valid (?:when|if|under)|limitation|caveat|null hypothesis)", re.I)
REFERENCES = re.compile(r"(\b[A-Z][a-z]+(?: and [A-Z][a-z]+| et al\.?)?,? \(?(?:19|20)\d\d\)?|\breferences?\b|\barXiv\b|\bdoi\b)", re.I)
BUSY = re.compile(r"(running|computing|loading|working|calculating|please wait|…|\.\.\.)", re.I)


# ----------------------------------------------------------------------------------------------------------------------------------- helpers
def new_page(browser, url: str, width: int = 1400, height: int = 1000):
    pg = browser.new_page(viewport={"width": width, "height": height})
    pg.add_init_script(INIT_SCRIPT)
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(f"pageerror: {e}"))
    pg.on("console", lambda m: pg.problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
    pg.goto(url)
    pg.wait_for_selector(".chip", timeout=60000, state="attached")                                # attached, not visible: a deep link opens a page in which the first chip may be hidden
    return pg


def open_workspace(pg, ws: Workspace) -> None:
    pg.click(f"#tab-{ws.tab}")
    pg.wait_for_selector(ws.card, timeout=60000)
    for step in ws.prep:
        step(pg) if callable(step) else pg.click(step)
    pg.wait_for_selector(f"{ws.card} {ws.run}", timeout=60000)
    pg.evaluate("(s) => document.querySelector(s).scrollIntoView()", ws.card)


SETTLED = """([card, results, run]) => {
  const c = document.querySelector(card), r = c && c.querySelector(results), b = c && c.querySelector(run);
  if (!r || !b) return false;
  const t = r.textContent || "";
  if (b.disabled) return false;
  if (/Computing|Running…|running it as a background job|^\\s*$/.test(t)) return false;
  return r.children.length > 0 && !/Nothing run yet|Run it to see/.test(t);
}"""


def wait_settled(pg, ws: Workspace, timeout: float | None = None) -> bool:
    try:
        pg.wait_for_function(SETTLED, arg=[ws.card, ws.results, ws.run], timeout=1000 * (timeout or ws.timeout))
        return True
    except Exception:                                                                                      # noqa: BLE001 - a timeout is a finding, not a crash of the suite
        return False


def run_and_wait(pg, ws: Workspace, timeout: float | None = None) -> dict:
    t0 = time.time()
    n0 = pg.evaluate("window.__fetches.length")
    pg.click(f"{ws.card} {ws.run}")
    ok = wait_settled(pg, ws, timeout)
    return {"settled": ok, "request_sent": pg.evaluate("(n) => window.__fetches.length > n", n0), "seconds": round(time.time() - t0, 1), "requests": pg.evaluate("(n) => window.__fetches.slice(n).map(f => ({url: f.url, method: f.method, status: f.status}))", n0)}


# ----------------------------------------------------------------------------------------------------------------------------------- static probes
CARD_FACTS = """(card) => {
  const c = document.querySelector(card);
  const text = c.textContent || "";
  const q = (s) => [...c.querySelectorAll(s)];
  const controls = q("input, select, textarea").filter((e) => e.offsetParent !== null && e.type !== "hidden");
  const named = (e) => !!((e.getAttribute("aria-label") || "").trim() || (e.title || "").trim() || (e.labels && e.labels.length && e.labels[0].textContent.trim()) || e.closest("label") || (e.placeholder || "").trim());
  return { text: text.slice(0, 60000), controls: controls.length, controls_named: controls.filter(named).length, hints: q("p.hint, p.note, .hint").length, details: q("details").length,
           titles: controls.filter((e) => (e.title || "").trim() || (e.closest("label") && (e.closest("label").title || "").trim())).length };
}"""


def static_facts(pg, ws: Workspace) -> dict:
    f = pg.evaluate(CARD_FACTS, ws.card)
    text = f.pop("text")
    return {**f, "provenance": bool(PROVENANCE.search(text)), "assumptions": bool(ASSUMPTIONS.search(text)), "references": bool(REFERENCES.search(text)), "text_length": len(text)}


def empty_state(pg, ws: Workspace) -> dict:
    t = pg.evaluate("([c, r]) => { const e = document.querySelector(c + ' ' + r); return e ? e.textContent.trim() : null; }", [ws.card, ws.results])
    return {"results_region": t is not None, "says_what_to_do": bool(t) and len(t) > 10, "text": (t or "")[:120]}


# ----------------------------------------------------------------------------------------------------------------------------------- after a run
RESULT_FACTS = """(card) => {
  const c = document.querySelector(card);
  const calls = (window.__calls || []).filter((k) => k.host && c.contains(k.host)).map((k) => ({ fn: k.fn, keys: k.keys, label: k.label, series: k.series, n: k.n, title: ((k.host.closest(".chartcard") || {}).querySelector ? ((k.host.closest(".chartcard").querySelector("h3,h4") || {}).textContent || "") : "") }));
  const ecs = [...c.querySelectorAll(".ec-chart")].map((el) => { let o = {}; try { o = echarts.getInstanceByDom(el).getOption(); } catch (e) {} return { label: el.getAttribute("aria-label") || "", types: (o.series || []).map((s) => s.type), names: (o.series || []).map((s) => s.name || ""), stacked: (o.series || []).some((s) => s.stack), area: (o.series || []).some((s) => s.areaStyle), marks: (o.series || []).some((s) => (s.markPoint && s.markPoint.data && s.markPoint.data.length) || (s.markArea && s.markArea.data && s.markArea.data.length)), title: ((el.closest(".chartcard") || {}).querySelector ? ((el.closest(".chartcard").querySelector("h3,h4") || {}).textContent || "") : "") }; });
  const svgs = [...c.querySelectorAll("svg")].filter((s) => !s.closest(".ec-chart") || s.classList.contains("chart")).map((s) => ({ label: s.getAttribute("aria-label") || "", circles: s.querySelectorAll("circle").length, lines: s.querySelectorAll("line, path").length, rects: s.querySelectorAll("rect").length, cls: s.getAttribute("class") || "" }));
  const tables = [...c.querySelectorAll("table")].map((t) => ({ rows: t.rows.length, cols: t.rows[0] ? t.rows[0].cells.length : 0, title: ((t.closest(".card") || {}).querySelector ? ((t.closest(".card").querySelector("h3,h4") || {}).textContent || "") : ""), head: [...(t.rows[0] ? t.rows[0].cells : [])].map((x) => x.textContent.trim()).slice(0, 8) }));
  const canvases = c.querySelectorAll("canvas").length, plotly = c.querySelectorAll(".js-plotly-plot").length;
  return { calls, ecs, svgs, tables, canvases, plotly, chartcards: c.querySelectorAll(".chartcard").length, text: (c.textContent || "").slice(0, 80000), banners: [...c.querySelectorAll(".banner")].map((b) => b.textContent.trim().slice(0, 200)), sources: [...c.querySelectorAll("[data-source]")].map((e) => e.dataset.source) };
}"""


def result_facts(pg, ws: Workspace) -> dict:
    f = pg.evaluate(RESULT_FACTS, ws.card)
    text = f.pop("text")
    f["provenance_after"] = bool(PROVENANCE.search(text))
    f["assumptions_after"] = bool(ASSUMPTIONS.search(text))
    f["references_after"] = bool(REFERENCES.search(text))
    f["quality_words"] = bool(re.search(r"(data quality|missing|coverage|diagnos|stationar|leakage|sample size|effective sample)", text, re.I))
    f["text_length"] = len(text)
    return f


FAMILIES = ["time series", "scatter", "correlation matrix", "heatmap", "network graph", "volatility surface", "distribution", "confidence band", "evidence accumulation", "exposure", "factor attribution", "waterfall",
            "football field", "trade markers", "stacked or mirrored", "scenario comparison", "model comparison table", "experiment controls", "data quality diagnostics", "parameter sensitivity", "exportable results"]


def families(facts: dict, controls: int, exportable: bool) -> dict[str, list[str]]:
    """Which section-22 chart families the probe saw in a card, with the evidence for each (kit function, series type or words). Heuristic: see the module docstring."""
    ev: dict[str, list[str]] = {k: [] for k in FAMILIES}
    words = lambda *parts: " ".join(str(p) for p in parts).lower()                                          # noqa: E731

    def add(fam, why):
        if why not in ev[fam]:
            ev[fam].append(why)

    items = [(c["fn"], words(c["label"], c["title"], " ".join(c["series"])), c) for c in facts["calls"]]
    for e in facts["ecs"]:
        for t in set(e["types"]):
            items.append(("ec:" + t, words(e["label"], e["title"], " ".join(e["names"])), {"keys": [], "stacked": e["stacked"], "area": e["area"], "marks": e["marks"]}))
    for s in facts["svgs"]:
        items.append(("svg", words(s["label"]), {"keys": [], "circles": s["circles"], "lines": s["lines"]}))
    for fn, w, c in items:
        base = fn.split(":")[-1]
        if base == "line":
            add("time series", fn)
            if "bands" in c.get("keys", []) or c.get("area") or re.search(r"(band|interval|confidence|lower|upper|\bci\b|quantile)", w):
                add("confidence band", fn + (" with bands" if "bands" in c.get("keys", []) else " (name/area)"))
            if "events" in c.get("keys", []) or c.get("marks"):
                add("trade markers", fn + " with events/markers")
        if base == "scatter":
            add("scatter", fn)
        if base == "matrix":
            add("correlation matrix" if re.search(r"correl|covari", w) else "heatmap", fn)
            add("heatmap", fn)
        if base == "heatmap":
            add("heatmap", fn)
        if base == "histogram":
            add("distribution", fn)
        if base in ("stack", "mirror", "columns", "hbars") and (base in ("stack", "mirror") or c.get("stacked")):
            add("stacked or mirrored", fn)
        if base == "ranges":
            add("football field", fn)
            add("confidence band", fn)
        if base == "hbars" and re.search(r"(waterfall|bridge|cumulative contribution)", w):
            add("waterfall", fn)
        if fn == "svg" and c.get("circles", 0) >= 3 and c.get("lines", 0) >= 3 and re.search(r"(network|graph|edge|node)", w):
            add("network graph", "svg nodes and edges")
        # the words of a title count ONLY together with a chart of a shape that can show the thing (a heuristic, but no longer a title alone)
        line_like, bar_like, grid_like = base in ("line", "ec"), base in ("hbars", "columns", "stack", "mirror", "bar"), base in ("matrix", "heatmap")
        if re.search(r"\b(e-?process|e-?values?|wealth|capital process|likelihood ratio|evidence against)\b", w) and line_like:
            add("evidence accumulation", fn + " titled " + w[:40])
        if re.search(r"\b(exposures?|weights?|allocations?|leverage|gross|net position|holdings)\b", w) and (line_like or bar_like):
            add("exposure", fn + " titled " + w[:40])
        if re.search(r"\b(attribution|contributions?|factor (?:returns?|exposures?|contributions?))\b", w) and bar_like:
            add("factor attribution", fn + " titled " + w[:40])
        if re.search(r"\b(waterfall|bridge)\b", w) and base == "hbars":
            add("waterfall", fn + " titled " + w[:40])
        if re.search(r"\b(football|valuation range|fair value)\b", w) and base == "ranges":
            add("football field", fn + " titled " + w[:40])
        if re.search(r"\b(scenarios?|stress)\b", w) and (line_like or bar_like) and (c.get("n", 0) >= 2 or len(c.get("series", []) or []) >= 2 or bar_like):
            add("scenario comparison", fn + " titled " + w[:40])
        if re.search(r"\bsensitiv", w) and (grid_like or line_like or bar_like):
            add("parameter sensitivity", fn + " titled " + w[:40])
        if re.search(r"\b(surface|smile|skew|term structure)\b", w) and (grid_like or line_like):
            add("volatility surface", fn + " titled " + w[:40])
        if re.search(r"\b(histogram|density|distribution|quantiles?)\b", w) and bar_like:
            add("distribution", fn + " titled " + w[:40])
    if facts["canvases"] or facts["plotly"]:
        add("volatility surface" if facts["plotly"] else "heatmap", "canvas/plotly element")
    for t in facts["tables"]:
        h = words(t["title"], " ".join(t["head"]))
        if t["rows"] >= 3 and t["cols"] >= 3 and re.search(r"(model|method|estimator|compar|rank|candidate|benchmark|variant)", h):
            add("model comparison table", f'table "{t["title"][:40]}" {t["rows"]}x{t["cols"]}')
    if controls >= 3:
        add("experiment controls", f"{controls} controls on the card")
    if facts.get("quality_words"):
        add("data quality diagnostics", "diagnostic words in the result")
    if exportable:
        add("exportable results", "chart menu saves CSV / SVG / PNG")
    return {k: v for k, v in ev.items() if v}


# ----------------------------------------------------------------------------------------------------------------------------------- controls, keyboard, export
def control_probe(pg, ws: Workspace) -> dict:
    """Change the first number field of the card to a value it did not hold, run, and check that the new value is in the request that was sent."""
    info = pg.evaluate("""([card, sel]) => {
      const c = document.querySelector(card);
      const el = [...c.querySelectorAll(sel)].find((e) => e.offsetParent !== null && !e.disabled && !e.readOnly);
      if (!el) return null;
      const lo = el.min === "" ? null : Number(el.min), hi = el.max === "" ? null : Number(el.max), cur = Number(el.value);
      let v = Number.isFinite(cur) && cur !== 0 ? Math.round(cur * 0.7 * 1000) / 1000 : 3;
      if (lo !== null && v < lo) v = lo + (hi !== null ? (hi - lo) / 3 : 1);
      if (el.step === "1" || /^\\d+$/.test(el.value)) v = Math.max(Math.round(v), lo !== null ? lo : 1);
      if (v === cur) v = cur + (el.step === "1" ? 1 : 0.5);
      const proto = Object.getPrototypeOf(el), set = Object.getOwnPropertyDescriptor(proto, "value").set;
      set.call(el, String(v)); el.dispatchEvent(new Event("input", { bubbles: true })); el.dispatchEvent(new Event("change", { bubbles: true }));
      return { key: el.dataset.key || el.name || el.id || "", value: v, before: cur };
    }""", [ws.card, ws.numeric])
    if info is None:
        return {"tested": False, "reason": "no number field on the card"}
    n0 = pg.evaluate("window.__fetches.length")
    pg.click(f"{ws.card} {ws.run}")
    wait_settled(pg, ws)
    posts = pg.evaluate("(n) => window.__fetches.slice(n).filter((f) => f.method === 'POST' && f.body).map((f) => f.body)", n0)
    sent = any(_body_has(b, info["key"], info["value"]) for b in posts)
    return {"tested": True, "field": info["key"], "changed_to": info["value"], "request_follows_control": bool(sent), "posts": len(posts)}


def _body_has(raw: str, key: str, value) -> bool:
    """The request body (JSON text) holds ``key`` (anywhere in the object tree) with a value equal to ``value`` (numbers compared as numbers, other values as text): a diff on the field, not a substring match."""
    try:
        tree = json.loads(raw)
    except ValueError:
        return False

    def same(a, b):
        if isinstance(a, bool) or isinstance(b, bool):
            return a is b or (isinstance(a, bool) and isinstance(b, bool) and a == b)
        try:
            return float(a) == float(b)
        except (TypeError, ValueError):
            return str(a) == str(b)

    def norm(k):
        return str(k).replace("_", "").lower()

    def named(k):   # a control's data-key and the request's field name may differ in case/underscores or by a suffix (burn / burn_in); the VALUE must still be the one set
        a, b = norm(k), norm(key)
        return a == b or (len(b) >= 3 and (a.startswith(b) or b.startswith(a)))

    def walk(x):
        if isinstance(x, dict):
            return any((named(k) and same(v, value)) or walk(v) for k, v in x.items())
        if isinstance(x, list):
            return any(walk(v) for v in x)
        return False

    return walk(tree)


def control_sweep(pg, ws: Workspace, limit: int = 40) -> dict:
    """Change EVERY keyed control of the card's current view (up to ``limit``), one at a time, to a value it did not hold, run the card, and check that the request sent carries that value under that key. A control
    whose change produces no request (the card refused it on the page) is counted as refused, not as a failure; one whose request lacks the new value is a failure."""
    pairs = pg.evaluate("""(card) => [...document.querySelector(card).querySelectorAll("[data-key]")].filter((e) => e.offsetParent !== null && !e.disabled).map((e) => [e.dataset.key, e.tagName === "SELECT"])""", ws.card)
    keys = list(dict.fromkeys([k for k, sel in sorted(pairs, key=lambda x: x[1])]))[:limit]               # selects last: choosing another source or mode hides the fields of the view being swept
    out = {"controls": len(keys), "followed": [], "refused": [], "not_followed": [], "unchanged": []}
    for key in keys:
        info = pg.evaluate("""([card, key]) => { const el = [...document.querySelector(card).querySelectorAll("[data-key]")].find((e) => e.dataset.key === key && e.offsetParent !== null && !e.disabled); if (!el) return null;
          const fire = (t) => el.dispatchEvent(new Event(t, { bubbles: true }));
          if (el.tagName === "SELECT") { const o = [...el.options].map((x) => x.value); const i = (o.indexOf(el.value) + 1) % o.length; if (o.length < 2) return { skip: "one option" }; el.value = o[i]; fire("change"); return { value: o[i] }; }
          if (el.type === "checkbox") { el.checked = !el.checked; fire("change"); return { value: el.checked }; }
          if (el.type === "number") { const lo = el.min === "" ? null : Number(el.min), hi = el.max === "" ? null : Number(el.max), cur = Number(el.value); let v = Number.isFinite(cur) && cur !== 0 ? cur * 0.7 : 3; if (el.step === "1" || /^\\d+$/.test(el.value)) v = Math.round(v); if (lo !== null && v < lo) v = lo + (hi !== null ? (hi - lo) / 3 : 1); if (hi !== null && v > hi) v = hi; if (v === cur) v = cur + (el.step === "1" ? 1 : 0.5); if (hi !== null && v > hi) v = cur - 1;
            Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), "value").set.call(el, String(v)); fire("input"); fire("change"); return { value: v }; }
          if (el.tagName === "TEXTAREA" || el.type === "text" || el.type === "date" || el.type === "search") return { skip: "free text" };
          return { skip: "kind " + el.type }; }""", [ws.card, key])
        if info is None or "skip" in info:
            out["unchanged"].append(key)
            continue
        n0 = pg.evaluate("window.__fetches.length")
        pg.click(f"{ws.card} {ws.run}")
        wait_settled(pg, ws, 60)
        posts = pg.evaluate("(n) => window.__fetches.slice(n).filter((f) => f.method === 'POST' && f.body).map((f) => f.body)", n0)
        if not posts:
            out["refused"].append(key)
        elif any(_body_has(b, key, info["value"]) for b in posts):
            out["followed"].append(key)
        else:
            out["not_followed"].append(key)
    return out


def keyboard_probe(pg, ws: Workspace) -> dict:
    pg.evaluate("(c) => { const el = document.querySelector(c); el.setAttribute('tabindex', '-1'); el.focus(); el.removeAttribute('tabindex'); }", ws.card)
    reached, steps = False, 0
    for steps in range(1, 121):
        pg.keyboard.press("Tab")
        if pg.evaluate("([c, r]) => document.activeElement === document.querySelector(c + ' ' + r)", [ws.card, ws.run]):
            reached = True
            break
    n0 = pg.evaluate("window.__fetches.length")
    activated = False
    if reached:
        pg.keyboard.press("Enter")
        pg.wait_for_timeout(600)
        activated = pg.evaluate("(n) => window.__fetches.length > n", n0)
        wait_settled(pg, ws)
    unnamed = pg.evaluate("""(card) => { const c = document.querySelector(card); const bad = [...c.querySelectorAll("button, input, select, textarea, a[href], summary")].filter((e) => e.offsetParent !== null && e.type !== "hidden" &&
      !((e.getAttribute("aria-label") || "").trim() || (e.textContent || "").trim() || (e.title || "").trim() || (e.labels && e.labels.length && e.labels[0].textContent.trim()) || (e.closest("label") && e.closest("label").textContent.trim()) || (e.placeholder || "").trim()));
      return bad.map((e) => e.tagName.toLowerCase() + (e.dataset.key ? "[" + e.dataset.key + "]" : "")).slice(0, 10); }""", ws.card)
    traps = pg.evaluate("(c) => [...document.querySelector(c).querySelectorAll('[tabindex=\"-1\"]')].filter((e) => e.matches('button, input, select, a[href]')).length", ws.card)
    return {"run_reached_by_tab": reached, "tab_presses": steps, "enter_runs_it": bool(activated), "unnamed_controls": unnamed, "controls_removed_from_tab_order": traps}


def export_probe(pg, ws: Workspace) -> dict:
    """Open the save menu of the first chart card of the result and download its CSV and SVG, then check what arrived."""
    n = pg.locator(f"{ws.card} .chartcard").count()
    out = {"chart_cards": n, "csv": None, "svg": None, "png": None, "table_view": None, "table_csv": None}
    btn = pg.locator(f"{ws.card} [data-role=table-csv]")
    if btn.count():
        try:
            with pg.expect_download(timeout=8000) as d:
                btn.first.click()
            data = open(d.value.path(), "rb").read()
            rows = [r for r in data.decode("utf-8", "replace").splitlines() if r.strip()]
            out["table_csv"] = {"ok": len(rows) >= 2, "bytes": len(data), "name": d.value.suggested_filename, "tables_with_csv": btn.count()}
        except Exception as e:                                                                              # noqa: BLE001
            out["table_csv"] = {"ok": False, "error": str(e).splitlines()[0][:120]}
    if not n:
        return out
    card = pg.locator(f"{ws.card} .chartcard").first
    for kind, label in (("csv", "Save numbers (CSV)"), ("svg", "Save as SVG"), ("png", "Save as PNG")):
        try:
            card.locator("button[aria-label='Save chart']").click()
            with pg.expect_download(timeout=8000) as d:
                pg.locator(f".savemenu button:text-is('{label}')").first.click()
            path = d.value.path()
            data = open(path, "rb").read() if path else b""
            ok = len(data) > (40 if kind != "png" else 200)
            if kind == "csv":
                text = data.decode("utf-8", "replace")
                rows = [r for r in text.splitlines() if r.strip()]
                ok = ok and len(rows) >= 2 and len({r.count(",") for r in rows}) <= 2
            out[kind] = {"ok": bool(ok), "bytes": len(data), "name": d.value.suggested_filename}
        except Exception as e:                                                                                # noqa: BLE001
            out[kind] = {"ok": False, "error": str(e).splitlines()[0][:120]}
            try:
                pg.keyboard.press("Escape")
            except Exception:                                                                                  # noqa: BLE001
                pass
    try:
        card.locator("button:text-is('Table')").first.click()
        out["table_view"] = card.locator("table").count() > 0
        card.locator("button:text-is('Chart')").first.click()
    except Exception:                                                                                          # noqa: BLE001
        out["table_view"] = False
    out["every_card"] = export_every_card(pg, ws)
    return out


def export_every_card(pg, ws: Workspace, limit: int = 12) -> dict:
    """Every chart card of the result (up to ``limit``): open its save menu, then download EACH item it offers and check that a non-trivial file arrives. An item that is offered and produces nothing is a failure."""
    cards = pg.locator(f"{ws.card} .chartcard")
    n = cards.count()
    tried, failures = 0, []
    for i in range(min(n, limit)):
        card = cards.nth(i)
        title = ((card.locator("h3, h4").first.text_content() or "") if card.locator("h3, h4").count() else str(i))[:50]
        try:
            card.locator("button[aria-label='Save chart']").click()
            labels = pg.locator(".savemenu button").all_inner_texts()
            pg.keyboard.press("Escape")
        except Exception as e:                                                                                  # noqa: BLE001
            failures.append((title, "menu", str(e).splitlines()[0][:80]))
            continue
        for label in labels:
            tried += 1
            try:
                card.locator("button[aria-label='Save chart']").click()
                with pg.expect_download(timeout=8000) as d:
                    pg.locator(f".savemenu button:text-is('{label}')").first.click()
                size = len(open(d.value.path(), "rb").read())
                if size < 40:
                    failures.append((title, label, f"{size} bytes"))
            except Exception as e:                                                                              # noqa: BLE001
                failures.append((title, label, str(e).splitlines()[0][:80]))
                pg.keyboard.press("Escape")
    return {"chart_cards": n, "checked": min(n, limit), "downloads_tried": tried, "failures": failures}


# ----------------------------------------------------------------------------------------------------------------------------------- layout and themes
CONTRAST = """(card) => {
  const c = document.querySelector(card);
  const parse = (s) => { const m = s.match(/rgba?\\(([^)]+)\\)/); if (!m) return null; const p = m[1].split(",").map((x) => parseFloat(x)); return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 }; };
  const lum = (x) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }; return 0.2126 * f(x.r) + 0.7152 * f(x.g) + 0.0722 * f(x.b); };
  const bgOf = (el) => { let e = el; const stack = []; while (e) { const col = parse(getComputedStyle(e).backgroundColor); if (col && col.a > 0) { stack.push(col); if (col.a >= 0.99) break; } e = e.parentElement; }
    let base = { r: 255, g: 255, b: 255 }; const body = parse(getComputedStyle(document.body).backgroundColor); if (body && body.a > 0) base = body; for (const col of stack.reverse()) base = { r: col.r * col.a + base.r * (1 - col.a), g: col.g * col.a + base.g * (1 - col.a), b: col.b * col.a + base.b * (1 - col.a) }; return base; };
  const out = []; const walker = document.createTreeWalker(c, NodeFilter.SHOW_TEXT);
  while (walker.nextNode() && out.length < 80) { const n = walker.currentNode; if (!n.textContent.trim()) continue; const el = n.parentElement; if (!el || el.offsetParent === null || el.closest("svg")) continue;
    const cs = getComputedStyle(el); if (cs.visibility === "hidden" || parseFloat(cs.opacity) === 0) continue; const fg = parse(cs.color); if (!fg) continue; const bg = bgOf(el);
    const a = lum({ r: fg.r * fg.a + bg.r * (1 - fg.a), g: fg.g * fg.a + bg.g * (1 - fg.a), b: fg.b * fg.a + bg.b * (1 - fg.a) }), b = lum(bg); const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    out.push({ ratio, size: parseFloat(cs.fontSize), text: n.textContent.trim().slice(0, 30) }); }
  const low = out.filter((x) => x.ratio < (x.size >= 18.6 ? 3 : 4.5));
  return { sampled: out.length, min_ratio: out.length ? Math.min(...out.map((x) => x.ratio)) : null, below_aa: low.length, examples: low.slice(0, 3).map((x) => x.text + " " + x.ratio.toFixed(2)) };
}"""


def theme_and_phone_probe(pg, ws: Workspace) -> dict:
    out: dict = {"themes": {}}
    for theme in ("light", "dark"):
        pg.evaluate("(t) => QL.setTheme(t)", theme)
        pg.wait_for_timeout(400)
        pg.evaluate("(s) => document.querySelector(s).scrollIntoView()", ws.card)
        out["themes"][theme] = pg.evaluate(CONTRAST, ws.card)
        out["themes"][theme]["blank_charts"] = pg.evaluate("(card) => [...document.querySelector(card).querySelectorAll('.ec-chart, svg.chart')].filter((e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && e.querySelectorAll('path, rect, circle, line, text').length === 0; }).length", ws.card)
    pg.set_viewport_size({"width": 390, "height": 800})
    pg.wait_for_timeout(600)
    out["phone"] = pg.evaluate("""(card) => { const c = document.querySelector(card); const r = c.getBoundingClientRect();
      const wide = [...c.querySelectorAll("*")].filter((e) => { const b = e.getBoundingClientRect(); return b.width > 0 && b.right > 394 && !e.closest(".scroll, pre, [style*='overflow']") && getComputedStyle(e).position !== "fixed"; });
      return { document_scroll_width: document.documentElement.scrollWidth, card_right: Math.round(r.right), overflowing_elements: wide.slice(0, 5).map((e) => e.tagName.toLowerCase() + (e.className ? "." + String(e.className).split(" ")[0] : "")) }; }""", ws.card)
    pg.set_viewport_size({"width": 1400, "height": 1000})
    pg.evaluate("QL.setTheme('light')")
    return out


SIGNS_JS = r'''([card, run]) => { const c = document.querySelector(card); const b = c.querySelector(run);
              return { disabled: !!b.disabled, aria_busy: !!c.querySelector("[aria-busy=true]"), spinner: !!c.querySelector(".spinner, progress, [role=progressbar]"), text: /(running|computing|loading|working|calculating)/i.test(c.textContent || "") }; }'''


# ----------------------------------------------------------------------------------------------------------------------------------- injected states
def _drop_half(obj, depth=0):
    if isinstance(obj, dict) and depth < 2:
        keys = sorted(obj)
        return {k: (_drop_half(obj[k], depth + 1) if i % 2 == 0 else None) for i, k in enumerate(keys) if i % 3 != 2}
    return obj


def injected_state(browser, url: str, ws: Workspace, kind: str) -> dict:
    """Run the card with the network tampered with: ``slow`` (answers after 2.5 s), ``error`` (HTTP 400 with a message), ``unavailable`` (the request is dropped), ``partial`` (a third of the fields of the
    answer removed and another third nulled)."""
    pg = new_page(browser, url)
    try:
        open_workspace(pg, ws)
        marker = "probe: injected failure xyz"
        n_calls = {"n": 0}

        def handler(route):
            req = route.request
            u = req.url
            heavy = req.method == "POST" and "/api/" in u and "/catalog" not in u and "/api/jobs" not in u
            job = "/api/job/" in u
            if not (heavy or job):
                route.continue_()
                return
            n_calls["n"] += 1
            if kind == "slow":
                pg.wait_for_timeout(2500)
                route.continue_()
            elif kind == "error":
                if job:
                    route.continue_()
                else:
                    route.fulfill(status=400, content_type="application/json", body=json.dumps({"error": marker}))
            elif kind == "unavailable":
                route.abort("failed") if heavy else route.continue_()
            elif kind == "partial":
                resp = route.fetch()
                try:
                    data = resp.json()
                except Exception:                                                                         # noqa: BLE001
                    route.fulfill(response=resp)
                    return
                if job and isinstance(data, dict) and data.get("status") == "done" and isinstance(data.get("result"), dict):
                    data["result"] = _drop_half(data["result"])
                elif heavy and isinstance(data, dict) and "job" not in data:
                    data = _drop_half(data)
                route.fulfill(response=resp, body=json.dumps(data))
            else:
                route.continue_()

        pg.route("**/api/**", handler)
        out: dict = {"kind": kind}
        baseline = pg.evaluate("(" + SIGNS_JS + ")", [ws.card, ws.run])
        base_errors = pg.evaluate("(card) => document.querySelector(card).querySelectorAll('.banner.err, [data-role$=error]').length", ws.card)
        base_lines = pg.evaluate("() => (document.body.innerText || '').split('\\n').map((x) => x.trim()).filter(Boolean)")
        pg.click(f"{ws.card} {ws.run}")
        if kind == "slow":
            pg.wait_for_timeout(900)
            busy = pg.evaluate("(" + SIGNS_JS + ")", [ws.card, ws.run])
            out["busy_sign"] = busy
            out["busy_before_the_click"] = baseline
            out["shows_busy"] = any(v and not baseline[k] for k, v in busy.items())                       # a sign that was NOT already there before the click (diff, not a regex on static text)
            out["settled_after"] = wait_settled(pg, ws, 60)
            after = pg.evaluate("(" + SIGNS_JS + ")", [ws.card, ws.run])
            out["busy_sign_gone_after"] = not any(v and not baseline[k] for k, v in after.items())
        else:
            pg.wait_for_timeout(2500)
            wait_settled(pg, ws, 30)
            shown = pg.evaluate("""([card, run, marker]) => { const c = document.querySelector(card); const text = document.body.innerText || ""; const b = c.querySelector(run);
              return { marker_visible: text.includes(marker), error_elements: c.querySelectorAll(".banner.err, [data-role$=error]").length, run_enabled: !b.disabled, card_text: (c.textContent || "").slice(0, 400) }; }""", [ws.card, ws.run, marker])
            out.update(shown)
            out["error_banner"] = shown["error_elements"] > base_errors
            new_lines = [x for x in pg.evaluate("() => (document.body.innerText || '').split('\\n').map((x) => x.trim()).filter(Boolean)") if x not in set(base_lines)]
            out["new_text"] = [x[:120] for x in new_lines][:6]
            if kind == "unavailable":
                out["failure_reported"] = bool(out["error_banner"] or any(re.search(r"(fail|unavailable|could not|network|error|not reach|refused)", x, re.I) for x in new_lines))
            if kind == "partial":
                out["rendered_something"] = bool(pg.evaluate("([c, r]) => (document.querySelector(c + ' ' + r).textContent || '').trim().length > 0", [ws.card, ws.results]))
        out["requests_tampered"] = n_calls["n"]
        out["page_errors"] = [p for p in pg.problems if "Failed to load resource" not in p and "net::ERR" not in p and marker not in p]
        return out
    finally:
        pg.close()



# ----------------------------------------------------------------------------------------------------------------------------------- the checks
CHECKS = [
    ("empty_state", "empty state before a run", lambda r: r["empty_state"]["says_what_to_do"]),
    ("result", "run produced a result", lambda r: bool(r["first_run"]["settled"] and r["first_run"].get("request_sent"))),
    ("loading", "loading sign during a slow answer", lambda r: bool(r["states"]["slow"].get("shows_busy"))),
    ("error_shown", "error message shown on the page (HTTP 400)", lambda r: bool(r["states"]["error"].get("marker_visible"))),
    ("error_recover", "run button usable again after an error", lambda r: bool(r["states"]["error"].get("run_enabled"))),
    ("unavailable", "unavailable backend reported (request dropped)", lambda r: bool(r["states"]["unavailable"].get("failure_reported"))),
    ("partial", "partial answer does not crash the page", lambda r: not r["states"]["partial"]["page_errors"]),
    ("control_effect", "a changed control changes the request", lambda r: bool(r["controls"].get("request_follows_control"))),
    ("controls_follow", "every changed control of the card's view changes the request (sweep)", lambda r: not (r.get("control_sweep") or {}).get("not_followed")),
    ("keyboard_run", "run button reachable and usable from the keyboard", lambda r: bool(r["keyboard"]["run_reached_by_tab"] and r["keyboard"]["enter_runs_it"])),
    ("control_names", "every control has an accessible name", lambda r: not r["keyboard"]["unnamed_controls"]),
    ("provenance", "provenance (simulated / historical / ...) stated", lambda r: bool(r["static"]["provenance"] or r["result"]["provenance_after"])),
    ("assumptions", "assumptions stated", lambda r: bool(r["static"]["assumptions"] or r["result"]["assumptions_after"])),
    ("references", "references stated", lambda r: bool(r["static"]["references"] or r["result"]["references_after"])),
    ("phone", "fits a 390 px phone (no horizontal scroll)", lambda r: r["layout"]["phone"]["document_scroll_width"] <= 392),
    ("contrast_light", "text contrast AA in light", lambda r: r["layout"]["themes"]["light"]["below_aa"] == 0),
    ("contrast_dark", "text contrast AA in dark", lambda r: r["layout"]["themes"]["dark"]["below_aa"] == 0),
    ("export_csv", "numbers save as CSV (chart or table)", lambda r: bool((r["export"].get("csv") or {}).get("ok") or (r["export"].get("table_csv") or {}).get("ok"))),
    ("export_every_card", "every offered save of every chart card produces a file", lambda r: not (r["export"].get("every_card") or {}).get("failures")),
    ("export_image", "charts save as SVG and PNG (n/a without a chart)", lambda r: r["export"]["chart_cards"] == 0 or bool((r["export"].get("svg") or {}).get("ok") and (r["export"].get("png") or {}).get("ok"))),
    ("no_page_error", "no uncaught page error during the probes", lambda r: not r["page_errors"]),
]


def failed_checks(result: dict) -> list[str]:
    """The keys of ``CHECKS`` that a probe result does not satisfy."""
    return [key for key, _, fn in CHECKS if not fn(result)]


# ----------------------------------------------------------------------------------------------------------------------------------- every analysis of a catalogue card
def probe_kinds(pg, ws: Workspace, per_run_timeout: float = 90.0) -> dict:
    """For a card built from a server catalogue (views and, in each, a list of analyses): run EVERY analysis with its default settings and record whether it ran, how long it took, which chart-kit
    functions and tables it produced and the families they make. This is what the chart coverage of such a card really is; the default analysis alone says little."""
    out: dict = {"analyses": {}, "families": {}}
    tab_buttons = pg.locator(f"{ws.card} {ws.tabs}")
    tabs = [tab_buttons.nth(i).get_attribute("data-tab") or tab_buttons.nth(i).inner_text() for i in range(tab_buttons.count())]
    for tab in tabs:
        pg.click(f"{ws.card} {ws.tabs}[data-tab='{tab}']") if pg.locator(f"{ws.card} {ws.tabs}[data-tab='{tab}']").count() else pg.click(f"{ws.card} {ws.tabs}:text-is('{tab}')")
        kinds = pg.eval_on_selector_all(f"{ws.card} select[data-key=kind] option", "(o) => o.map((x) => x.value)")
        for kind in kinds:
            key = f"{tab}/{kind}"
            try:
                pg.select_option(f"{ws.card} select[data-key=kind]", kind)
                pg.wait_for_timeout(150)
                run = run_and_wait(pg, ws, per_run_timeout)
                facts = result_facts(pg, ws)
                fam = families(facts, 3, False)
                err = [b for b in facts["banners"] if b][:1] if not run["settled"] or any(r["status"] != 200 for r in run["requests"]) else []
                out["analyses"][key] = {"settled": run["settled"], "seconds": run["seconds"], "charts": [c["fn"] for c in facts["calls"]], "tables": len(facts["tables"]), "families": sorted(k for k in fam if k not in ("experiment controls", "exportable results")), "problem": err}
                for f_ in fam:
                    out["families"].setdefault(f_, []).append(key)
            except Exception as e:                                                                              # noqa: BLE001 - recorded
                out["analyses"][key] = {"settled": False, "problem": [str(e).splitlines()[0][:160]]}
    out["n_analyses"] = len(out["analyses"])
    out["n_with_a_chart"] = sum(1 for a in out["analyses"].values() if a.get("charts"))
    out["n_failed"] = sum(1 for a in out["analyses"].values() if not a.get("settled") or a.get("problem"))
    return out


# ----------------------------------------------------------------------------------------------------------------------------------- the page around the card
def page_probe(pg, ws: Workspace) -> dict | None:
    """Run the page's own primary analysis (the card is only one part of a workspace) and record the charts and tables it produced, so that the coverage of a workspace is the union of its page and its card."""
    if not ws.page_run and not ws.page_views:
        return None
    view = f"#view-{ws.tab}"
    pg.click(f"#tab-{ws.tab}")
    t0 = time.time()
    n0 = pg.evaluate("window.__fetches.length")
    stable = 3
    if ws.page_run:
        pg.wait_for_selector(f"{view} {ws.page_run}", timeout=60000)
        pg.click(f"{view} {ws.page_run}")
        stable = 0
    while ws.page_run and time.time() - t0 < ws.page_timeout:
        pg.wait_for_timeout(700)
        busy = pg.evaluate("""(view) => { const v = document.querySelector(view); return !!(v.querySelector(".spinner, [aria-busy=true]") || /Running|Computing|Generating|Loading/.test((v.querySelector("#results, [id$=-results]") || {}).textContent || "")); }""", view)
        try:
            busy = busy or pg.locator(f"{view} {ws.page_run}").first.is_disabled(timeout=1000)
        except Exception:                                                                                  # noqa: BLE001
            pass
        stable = 0 if busy else stable + 1
        if stable >= 3 and pg.evaluate("(n) => window.__fetches.length > n", n0):
            break
    facts = pg.evaluate(RESULT_FACTS, view)
    facts.pop("text", None)
    fam = families(facts, 0, False)
    charts, tables, cards, canvases = [c["fn"] for c in facts["calls"]], len(facts["tables"]), facts["chartcards"], facts["canvases"]
    opened = []
    for sel in ws.page_views:                                                                                 # more views of the same page: each is opened, given time to draw, and read
        try:
            pg.click(f"{view} {sel}", timeout=5000)
            pg.wait_for_timeout(3500)
            f2 = pg.evaluate(RESULT_FACTS, view)
            f2.pop("text", None)
            for k, v in families(f2, 0, False).items():
                fam.setdefault(k, []).extend(x for x in v if x not in fam.get(k, []))
            charts += [c["fn"] for c in f2["calls"]]
            tables += len(f2["tables"])
            cards += f2["chartcards"]
            canvases += f2["canvases"]
            opened.append(sel)
        except Exception:                                                                                      # noqa: BLE001 - a view that cannot be opened is a finding
            pass
    return {"seconds": round(time.time() - t0, 1), "settled": stable >= 3, "charts": sorted(set(charts)), "tables": tables, "chartcards": cards, "canvases": canvases, "families": fam, "views_opened": len(opened), "views_asked": len(ws.page_views),
            "banners": facts["banners"][:2], "page_errors": [p for p in pg.problems if "Failed to load resource" not in p]}


# ----------------------------------------------------------------------------------------------------------------------------------- the whole workspace
def probe_workspace(browser, url: str, ws: Workspace, all_analyses: bool = False) -> dict:
    pg = new_page(browser, url)
    result: dict = {"workspace": ws.name, "tab": ws.tab}
    try:
        open_workspace(pg, ws)
        result["static"] = static_facts(pg, ws)
        result["empty_state"] = empty_state(pg, ws)
        result["first_run"] = run_and_wait(pg, ws)
        result["result"] = result_facts(pg, ws)
        result["keyboard"] = keyboard_probe(pg, ws)
        result["export"] = export_probe(pg, ws)                                           # before the control probe: that one changes a setting and may leave the card with an error
        result["controls"] = control_probe(pg, ws)
        result["control_sweep"] = control_sweep(pg, ws)
        exportable = bool(result["export"].get("csv", {}) and result["export"]["csv"].get("ok"))
        result["layout"] = theme_and_phone_probe(pg, ws)
        result["families"] = families(result["result"], result["static"]["controls"], exportable)
        result["page_errors"] = [p for p in pg.problems if "Failed to load resource" not in p]
    finally:
        pg.close()
    result["states"] = {k: injected_state(browser, url, ws, k) for k in ("slow", "error", "unavailable", "partial")}
    if all_analyses and (ws.page_run or ws.page_views):
        pg = new_page(browser, url)
        try:
            result["page"] = page_probe(pg, ws)
        except Exception as e:                                                                                # noqa: BLE001 - recorded, not hidden
            result["page"] = {"error": str(e).splitlines()[0][:200]}
        finally:
            pg.close()
    if all_analyses and ws.tabs:
        pg = new_page(browser, url)
        try:
            open_workspace(pg, ws)
            result["all_analyses"] = probe_kinds(pg, ws)
            result["page_errors_all_analyses"] = [p for p in pg.problems if "Failed to load resource" not in p]
        finally:
            pg.close()
    return result
