/* Result blocks for the catalogue-driven cards (Alpha Lab, Machine Learning Lab, Portfolio construction): the chart families beyond lines and bars. MASTER_SPEC section 22.

   The cards (alpha_ml.js, portfolio_engine.js) draw a result from a list of blocks the server builds. They know kv, table, line, bars and text. This file adds heatmap (a labelled matrix, e.g. a correlation
   matrix), scatter (with an optional 45-degree line), histogram (with vertical markers) and ranges (a football-field chart), drawn by the platform's own chart kit (window.Charts), so each one has the same
   Chart / Table switch, the same Save as SVG / PNG / CSV menu and the same tooltips as every other chart. ``Q.drawBlock(out, block, prefix)`` returns true when it drew the block and false for a type it
   does not know (the card then ignores it as before). Server text goes in through the kit and textContent only. */
(() => {
  "use strict";
  const Q = window.QL;
  if (!Q || !Q.h || !Q.chartCard) return;
  const { h } = Q, C = Q.C;
  const n4 = (v) => (v === null || v === undefined || !isFinite(v) ? "n/a" : Math.abs(v) >= 1e6 || (v !== 0 && Math.abs(v) < 1e-4) ? v.toExponential(2) : String(Math.round(v * 1e4) / 1e4));

  function heatmap(out, b, prefix) {
    const rows = b.rows || [], cols = b.cols || [], values = b.values || [];
    const c = Q.chartCard(out, b.title, (b.note || "") + (b.truncated ? " Only the first rows and columns are drawn." : ""), {
      wide: true,
      draw: (box) => C.matrix(box, { rows, cols, values: values.map((r) => r.map((v) => (v === null ? NaN : v))), diverging: !!b.diverging, mid: b.mid || 0, format: n4, label: b.title, name: "Value" }),
      table: (box) => Q.simpleTable(box, [{ label: "", get: (i) => rows[i] }, ...cols.map((cl, j) => ({ label: cl, num: true, get: (i) => n4(values[i][j]) }))], rows.map((_, i) => i)),
    });
    c.dataset.role = prefix + "-chart"; c.dataset.kind = "heatmap";
  }

  function scatter(out, b, prefix) {
    const pts = (b.points || []).filter((p) => p.x !== null && p.y !== null);
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y), lo = Math.min(...xs, ...ys), hi = Math.max(...xs, ...ys), pad = (hi - lo) * 0.08 || 0.5;
    const common = b.diagonal && pts.length ? [lo - pad, hi + pad] : null;                    // the reference line y = x is only a diagonal, and only inside the plot, when both axes use the SAME scale
    const c = Q.chartCard(out, b.title, b.note || "", {
      draw: (box) => C.scatter(box, { points: pts.map((p) => ({ x: p.x, y: p.y, label: p.label || "", color: Q.css("--s1"), r: 3, tip: [[b.xlabel || "x", n4(p.x)], [b.ylabel || "y", n4(p.y)]] })), xLabel: b.xlabel || "", yLabel: b.ylabel || "", label: b.title,
        labels: "none", xRange: common || undefined, yRange: common || undefined, lines: b.diagonal && pts.length ? [{ x1: lo, y1: lo, x2: hi, y2: hi, dash: true, name: "y = x" }] : [] }),
      table: (box) => Q.simpleTable(box, [{ label: b.xlabel || "x", num: true, get: (i) => n4(pts[i].x) }, { label: b.ylabel || "y", num: true, get: (i) => n4(pts[i].y) }], pts.map((_, i) => i)),
    });
    c.dataset.role = prefix + "-chart"; c.dataset.kind = "scatter";
  }

  function histogram(out, b, prefix) {
    const counts = b.counts || [], edges = b.edges || [];
    const c = Q.chartCard(out, b.title, (b.note || "") + (b.n ? ` (${b.n} values)` : ""), {
      draw: (box) => C.histogram(box, { series: [{ name: b.xlabel || "values", edges, counts, color: Q.css("--s1") }], markers: (b.markers || []).map((m) => ({ x: m.x, label: m.label })), xFormat: n4, label: b.title }),
      table: (box) => Q.simpleTable(box, [{ label: "from", num: true, get: (i) => n4(edges[i]) }, { label: "to", num: true, get: (i) => n4(edges[i + 1]) }, { label: "count", num: true, get: (i) => String(counts[i]) }], counts.map((_, i) => i)),
    });
    c.dataset.role = prefix + "-chart"; c.dataset.kind = "histogram";
  }

  const refOf = (r) => { if (r === null || r === undefined) return undefined; if (typeof r === "object" && typeof r.value === "number" && isFinite(r.value)) return { value: r.value, label: typeof r.label === "string" ? r.label : "" }; throw new Error("the reference line must be {value, label}"); };   // a malformed ref is a banner, not a crash

  function ranges(out, b, prefix) {
    const rows = b.rows || [];
    const c = Q.chartCard(out, b.title, b.note || "", {
      draw: (box) => C.ranges(box, { rows: rows.map((r) => ({ label: r.label, low: r.low, high: r.high, point: r.point, missing: r.low === null ? "no value" : undefined })), ref: refOf(b.ref), format: n4, label: b.title }),
      table: (box) => Q.simpleTable(box, [{ label: "", get: (i) => rows[i].label }, { label: "low", num: true, get: (i) => n4(rows[i].low) }, { label: "point", num: true, get: (i) => n4(rows[i].point) }, { label: "high", num: true, get: (i) => n4(rows[i].high) }], rows.map((_, i) => i)),
    });
    c.dataset.role = prefix + "-chart"; c.dataset.kind = "ranges";
  }

  /* References, assumptions and limitations of a lab card, from the catalogue its own service publishes (``references``: a dict of {ref, status}, a dict of strings or a list of strings; ``limitations``: a list;
     ``methods`` or ``models``: a dict of {label, assumptions, references}). Q.refsBox(parent, getCatalog) appends a collapsed section and fills it as soon as the catalogue has arrived (it may still be loading
     when the card is first drawn). Text goes in with textContent only. */
  Q.refsBox = (parent, getCatalog, title) => {
    const d = h("details", "", parent); d.dataset.role = "references"; h("summary", "", d, title || "References, assumptions and limitations");
    const body = h("div", "", d);
    let tries = 0;
    const fill = () => {
      const c = typeof getCatalog === "function" ? getCatalog() : getCatalog;
      if (!c || typeof c !== "object") { if (d.isConnected && tries++ < 20) setTimeout(fill, 400); else if (d.isConnected) h("p", "hint", body, "The catalogue of this service has not loaded."); return; }
      body.replaceChildren();
      const group = c.methods || c.models;
      if (group && typeof group === "object") {
        for (const [k, m] of Object.entries(group)) {
          if (!m || typeof m !== "object") continue;
          const as = Array.isArray(m.assumptions) ? m.assumptions : [];
          if (as.length) h("p", "hint", body, `${m.label || k}: assumes ${as.join("; ")}.`);
          const rs = Array.isArray(m.references) ? m.references : (m.reference ? [m.reference] : []);
          if (rs.length) h("p", "hint", body, `${m.label || k}: ${rs.join("; ")}.`);
        }
      }
      for (const l of Array.isArray(c.limitations) ? c.limitations : []) h("p", "hint", body, "Limitation: " + l);
      const refs = c.references;
      const items = Array.isArray(refs) ? refs.map((r) => String(r)) : refs && typeof refs === "object" ? Object.values(refs).map((r) => (r && typeof r === "object" ? `${r.ref || ""}${r.status ? " — " + r.status : ""}` : String(r))) : [];
      for (const r of items) h("p", "hint", body, "Reference: " + r);
      if (!body.children.length) h("p", "hint", body, "This service publishes no references or limitations.");
    };
    fill();
    return d;
  };

  const DRAW = { heatmap, scatter, histogram, ranges };
  Q.drawBlock = (out, b, prefix) => {
    const f = b && DRAW[b.type];
    if (!f) return false;
    const inh = out.closest ? out.closest("[data-origin-class]") : null, problem = Q.originProblem ? Q.originProblem(b.origin, true, inh ? inh.dataset.originClass : undefined) : null;                    // P31.1.02: a block that DECLARES a contradictory origin is an error banner, never a chart (a block with no origin is legacy: drawn, badged "unlabelled")
    if (problem) { h("div", "banner err", out, `The ${b.type} "${b.title || ""}" is not drawn: ${problem}`).dataset.role = (prefix || "blk") + "-error"; return true; }
    const before = out.lastElementChild;
    try { f(out, b, prefix || "blk"); if (Q.originBadge && out.lastElementChild !== before && (b.origin != null || !out.lastElementChild.querySelector("[data-role=origin-badge]"))) Q.originBadge(out.lastElementChild, b.origin); } catch (e) { h("div", "banner err", out, `The ${b.type} "${b.title || ""}" could not be drawn: ${e.message}`).dataset.role = (prefix || "blk") + "-error"; }
    return true;
  };
})();
