/* Mathematical visualisation framework (PHASE_II P31.1.01-06; docs/mathematical_visualisation.md).

   The server (src/webapp/viz_api.py) builds a typed VIZ SPEC: series with units and axis semantics, the declared transformations and uncertainty semantics, statistics, assumptions, caveats and a mandatory
   ORIGIN class (analytical, numerical, synthetic_simulation, simulation_recovery, historical_descriptive, retrospective_oos, user_supplied, live) with the request hash, code identity, seed and dataset id.
   This file only DRAWS a spec through the platform's chart kit (Q.chartCard, window.Charts) and generates parameter controls from the server's schema: it formats numbers, it never computes a research
   number (the static lint in src/webapp/viz/lint.py rejects Math.random / exp / log / sqrt / pow and ** in this file). A spec without an origin, or one whose origin contradicts its data, is an error banner,
   not a chart. A change of a control is a new server request (debounced; a superseded request is aborted and a late answer is discarded). Exports (SVG, PNG, CSV, JSON) carry the provenance header.
   Whatever the server sends goes in with textContent only. Also defines Q.originProblem / Q.originBadge, which blocks.js uses to label every heatmap, scatter, histogram and ranges block. */
(() => {
  "use strict";
  const Q = window.QL;
  if (!Q || !Q.h || !Q.chartCard) return;
  const { h, api, css } = Q, C = Q.C;
  const ORIGINS = ["analytical", "numerical", "synthetic_simulation", "simulation_recovery", "historical_descriptive", "retrospective_oos", "user_supplied", "live"];
  const SOURCES = { closed_form: ["analytical", "numerical"], simulator: ["synthetic_simulation", "simulation_recovery"], dataset: ["historical_descriptive", "retrospective_oos"], user_input: ["user_supplied"], live_feed: ["live"] };
  const NEEDS_SEED = ["synthetic_simulation", "simulation_recovery"], NEEDS_DATASET = ["historical_descriptive", "retrospective_oos", "live"];
  const MEANING = { analytical: "a closed-form formula at the request parameters", numerical: "a deterministic numerical method", synthetic_simulation: "pseudo-random draws from a model with a known law (not market data)",
    simulation_recovery: "a method run on simulated data to recover a known truth", historical_descriptive: "a description of stored historical data", retrospective_oos: "a retrospective out-of-sample result on stored history",
    user_supplied: "numbers you supplied (shown as empirical because they are not generated here; the platform cannot check whether they are observed or invented)", live: "live observations (empirical)" };
  const QUALIFIER = { numerical: "numerical", simulation_recovery: "recovery", retrospective_oos: "retrospective", user_supplied: "user-supplied", live: "live" };      // classes whose badge word hides a distinction a reader needs
  const DIGITS = 8;                                                                     // every number is shown to 8 significant digits: the Table view, the CSV and the tests all use this one rule
  const fmt = (v) => (v === null || v === undefined || typeof v !== "number" || !isFinite(v) ? "n/a" : String(Number(v.toPrecision(DIGITS))));
  /* Axis tick labels: at most six digits in all (so a label at a padded data extreme reads -0.02381, not -0.0238125). The label still names its tick position to well under a pixel; every number in the Table,
     the tooltips and the exports keeps the full 8 significant digits. */
  const tickFmt = (v) => { if (typeof v !== "number" || !isFinite(v)) return "n/a"; const d = Math.max(0, 6 - String(Math.floor(Math.abs(v))).length); return String(Number(v.toFixed(d))); };

  /* ---- origin: the fail-closed check (the same rules as src/webapp/viz/spec.py) ---- */
  const FAMILY = (cls) => Object.keys(SOURCES).find((k) => SOURCES[k].includes(cls));
  Q.originProblem = (o, optional, inherited) => {
    if (o === undefined || o === null) return optional ? null : "it declares no origin class";
    const cls = typeof o === "string" ? o : o && o.class;
    if (!ORIGINS.includes(cls)) return `its origin class ${JSON.stringify(cls)} is not one of ${ORIGINS.join(", ")}`;
    if (typeof o === "object") {
      if (o.data_source !== undefined && !(SOURCES[o.data_source] || []).includes(cls)) return `its origin class ${cls} contradicts its data source ${JSON.stringify(o.data_source)}: a synthetic result can never be labelled empirical`;
      if (NEEDS_SEED.includes(cls) && !Number.isInteger(o.seed)) return `an origin of class ${cls} needs a seed`;
      if (NEEDS_DATASET.includes(cls) && !(typeof o.dataset_id === "string" && o.dataset_id)) return `an origin of class ${cls} needs a dataset id`;
    }
    if (inherited && ORIGINS.includes(inherited) && FAMILY(inherited) !== FAMILY(cls)) return `its origin class ${cls} contradicts the origin ${inherited} that the page's own payload declares (data source ${FAMILY(cls)} against ${FAMILY(inherited)}): a block cannot be re-labelled inside a payload of another origin`;
    return null;
  };
  /* The badge shows ONE of the three words the row asks for (analytical, synthetic, empirical); the technical class (one of the eight) is the tooltip and the data-origin attribute, so no class is hidden.
     analytical, numerical -> analytical (closed form or deterministic numerical method; no data); synthetic_simulation, simulation_recovery -> synthetic (generated by a simulator with a known law);
     historical_descriptive, retrospective_oos, live, user_supplied -> empirical (numbers that were not generated by this platform; for user_supplied the tooltip adds that the platform cannot check them). */
  const WORD = { analytical: "analytical", numerical: "analytical", synthetic_simulation: "synthetic", simulation_recovery: "synthetic", historical_descriptive: "empirical", retrospective_oos: "empirical", user_supplied: "empirical", live: "empirical" };
  Q.originWord = (cls) => WORD[cls] || "unlabelled";
  Q.originBadge = (card, origin, mixed) => {
    const bar = card && card.querySelector && card.querySelector(".bar"); if (!bar) return null;
    const cls = origin === undefined || origin === null ? "unlabelled" : typeof origin === "string" ? origin : origin.class;
    const old = bar.querySelector("[data-role=origin-badge]"); if (old) { if (old.dataset.origin === cls && old.dataset.mixed === String(!!mixed)) return old; old.remove(); }       // a more specific declaration replaces the default "unlabelled" one
    const b = h("span", "pill", bar, Q.originWord(cls)); b.dataset.role = "origin-badge"; b.dataset.origin = cls; b.dataset.mixed = String(!!mixed);
    b.title = cls === "unlabelled" ? "Origin not declared: this chart card does not say whether its numbers are analytical, synthetic, empirical or typed in. It is flagged until its origin class is declared." : `${cls}: ${MEANING[cls] || ""}`;
    if (cls === "unlabelled") b.style.borderColor = css("--warn");
    b.setAttribute("aria-label", `${b.textContent}: ${cls === "unlabelled" ? "origin not declared" : `${cls.replace(/_/g, " ")}, ${MEANING[cls] || ""}`}`);       // the tooltip text is not hover-only: assistive technology reads it
    const old2 = bar.querySelector("[data-role=origin-qualifier]"); if (old2) old2.remove();
    if (QUALIFIER[cls]) { const q = h("span", "pill", bar, QUALIFIER[cls]); q.dataset.role = "origin-qualifier"; q.dataset.origin = cls; q.title = MEANING[cls]; q.style.fontSize = "0.85em"; q.style.opacity = "0.85"; }       // the three words are coarse: a visible chip next to the badge (never replacing it) names the finer class
    if (mixed && WORD[cls]) { const m = h("span", "pill", bar, "mixed"); m.dataset.role = "origin-qualifier"; m.dataset.origin = cls; m.title = "the payload mixes generated and observed parts: the badge shows the weakest class present (" + cls.replace(/_/g, " ") + "), not a claim about every number"; m.style.fontSize = "0.85em"; m.style.opacity = "0.85"; }
    card._origin = { cls, word: b.textContent, mixed: !!mixed };                                         // the saved SVG, PNG and CSV of any card (a viz figure or not) carry this
    return b;
  };

  /* ---- a spec is drawn only when it is fully labelled ---- */
  function specProblem(spec) {
    if (!spec || typeof spec !== "object") return "there is no figure specification";
    if (spec.schema !== "viz-spec/1" || spec.kind !== "line") return "the specification schema or kind is not supported";
    const p = spec.provenance || {}, o = Q.originProblem(spec.origin && typeof spec.origin === "object" ? { ...spec.origin, seed: p.seed, dataset_id: p.dataset_id } : spec.origin, false); if (o) return o;
    if (!/^[0-9a-f]{64}$/.test(p.request_hash || "") || !p.code_identity) return "the provenance has no request hash or code identity";
    if (!Array.isArray(spec.series) || !spec.series.length) return "it has no data series";
    const n = spec.series[0].x.length, NEUTRAL = ["analytical", "numerical"], classes = new Set(), cls = spec.origin.class;
    for (const s of spec.series) {
      if (typeof s.origin !== "string" || Q.originProblem(s.origin, false)) return `series ${s.id} declares no valid origin class`;
      if (!NEUTRAL.includes(s.origin)) classes.add(s.origin);
      for (const k of ["x", "y", "lo", "hi"]) if (s[k] !== null && (!Array.isArray(s[k]) || s[k].length !== n || s[k].some((v) => typeof v !== "number" || !isFinite(v)))) return `series ${s.id} has a missing or non-finite number in ${k}`;
      if (s.lo !== null && !(spec.uncertainty || []).some((u) => u.target === s.id)) return `series ${s.id} draws a band without declaring what the band means`;
    }
    if (classes.size > 1) return `the figure mixes origin classes ${[...classes].sort().join(", ")}: a figure carries one class`;            // the same rules as spec.validate on the server
    if (classes.size && !classes.has(cls)) return `its origin class ${cls} differs from the class of its data series ${[...classes].join(", ")}`;
    if (!classes.size && !NEUTRAL.includes(cls)) return `its origin class ${cls} but every series is labelled analytical or numerical`;
    if (NEUTRAL.includes(cls) && classes.size) return `its origin class ${cls} but a series is labelled ${[...classes].join(", ")}`;
    return null;
  }

  const PATH_COLOR = () => css("--muted");
  function seriesFor(spec) {
    const col = [css("--s1"), css("--s2"), css("--s3")];
    let k = 0, drawn = [], bands = [];
    for (const s of spec.series) {
      if (s.role === "simulated_path") { drawn.push({ id: s.id, name: s.name, legendName: `simulated paths (${spec.series.filter((t) => t.role === "simulated_path").length} drawn)`, color: PATH_COLOR(), width: 1, values: s.y, opacity: 0.55 }); continue; }
      const c = col[k++ % col.length];
      drawn.push({ id: s.id, name: s.name, color: c, width: 2, values: s.y, dash: s.role === "analytical" && spec.series.some((t) => t !== s && t.role !== "analytical" && t.role !== "simulated_path") ? "6 3" : undefined });
      if (s.lo) { const u = (spec.uncertainty || []).find((x) => x.target === s.id); bands.push({ lo: s.lo, hi: s.hi, color: c, opacity: 0.14, name: `${u.type.replace(/_/g, " ")}${u.level === null ? "" : ", level " + fmt(u.level)}` }); }
    }
    for (const a of spec.annotations || []) if (a.kind === "hline") drawn.push({ id: "annotation", name: a.label, color: css("--ink-2"), width: 1.25, dash: "5 4", values: spec.series[0].x.map(() => a.value) });
    return { drawn, bands };
  }

  function drawSpec(parent, reply) {
    const spec = reply.spec, fig = h("div", "vizfig stack", parent); fig.dataset.role = "viz-figure";
    const problem = specProblem(spec);
    if (problem) { h("div", "banner err", fig, `This figure is not drawn: ${problem}.`).dataset.role = "viz-error"; fig.dataset.origin = "none"; return fig; }
    fig.dataset.origin = spec.origin.class; fig.dataset.builder = spec.builder; fig.dataset.specHash = reply.spec_hash;
    const { drawn, bands } = seriesFor(spec), xs = spec.series[0].x, ax = spec.axes, pv = spec.provenance;
    const n = xs.length, ys = spec.series.flatMap((s) => s.y), positive = ys.every((v) => v > 0), decades = positive && Math.max(...ys) / Math.min(...ys) >= 100;
    let log = ax.y.scale === "log";
    const allY = spec.series.flatMap((s) => [...s.y, ...(s.lo || []), ...(s.hi || [])]).filter((v) => typeof v === "number" && isFinite(v));
    const outside = ax.y.unit === "probability" && allY.some((v) => v < 0 || v > 1);          // numbers outside [0, 1] on a probability axis: the axis is NOT clamped (it would cut them off without a word), the figure says so
    const prob = ax.y.unit === "probability" && !outside;           // a probability lives on [0, 1]: the axis is clamped there with ticks at 0 and 1 when every number is inside it; any other y axis shows round ticks only, never its padded data extremes
    const card = Q.chartCard(fig, spec.title, spec.subtitle, {
      wide: true, origin: { ...spec.origin, seed: (spec.provenance || {}).seed, dataset_id: (spec.provenance || {}).dataset_id },
      draw: (box) => { C.line(box, { xs, xLabel: `${ax.x.label} (${ax.x.unit})`, yLabel: `${ax.y.label} (${ax.y.unit})`, xEdges: false, yEdges: prob && !log, ylim: prob && !log ? [0, 1] : undefined, series: drawn, bands, log, legend: true, yFormat: tickFmt, xFormat: tickFmt, tipFormat: fmt, height: 300, zoom: false, label: spec.title }); if (outside) { const n = h("div", "banner err", box); n.dataset.role = "prob-outside"; n.textContent = `Some numbers are outside [0, 1] (${fmt(Math.min(...allY))} to ${fmt(Math.max(...allY))}) on an axis whose unit is probability: the axis is widened to show them; a probability cannot be outside [0, 1], so the figure's numbers are wrong.`; box.prepend(n); } if (drawn.length > 4) legendNote(box, spec); },
      table: (box) => {
        const cols = [{ label: `${ax.x.label} (${ax.x.unit})`, num: true, get: (i) => fmt(xs[i]) }];
        for (const s of spec.series) { cols.push({ label: s.name, num: true, get: (i) => fmt(s.y[i]) }); if (s.lo) cols.push({ label: s.name + " lower", num: true, get: (i) => fmt(s.lo[i]) }, { label: s.name + " upper", num: true, get: (i) => fmt(s.hi[i]) }); }
        for (const a of spec.annotations || []) cols.push({ label: a.label, num: true, get: () => fmt(a.value) });
        Q.simpleTable(box, cols, xs.map((_, i) => i));
      },
    });
    card.dataset.role = "viz-chart"; card.dataset.kind = "viz-line"; card.setAttribute("tabindex", "-1");
    card._prov = reply.export_header;
    card._caption = [`origin: ${spec.origin.class} | seed: ${pv.seed === null ? "none" : pv.seed} | request ${pv.request_hash.slice(0, 16)} | spec ${reply.spec_hash.slice(0, 16)}`,
      `code: ${pv.code_identity.builder} v${pv.code_identity.version} sha256:${pv.code_identity.source_sha256.slice(0, 16)} | ${(spec.uncertainty[0] ? spec.uncertainty[0].type + " " + (spec.uncertainty[0].level === null ? "" : fmt(spec.uncertainty[0].level)) : "no band drawn")}`];
    // The saved specification carries the SERVER'S canonical text of the spec verbatim (reply.spec_canonical): the page never re-serialises a number (JSON.stringify would write 2.0 as 2 and the file would not rehash to its spec_hash).
    card._exports = typeof reply.spec_canonical === "string" ? [["json", "Save specification (JSON)", () => `{\n "export_header": ${JSON.stringify(reply.export_header)},\n "spec": ${reply.spec_canonical},\n "spec_hash": ${JSON.stringify(reply.spec_hash)}\n}\n`]] : [];
    if (decades) { const l = h("label", "f inline", card._extra || card, ""); const cb = h("input", "", l); cb.type = "checkbox"; cb.checked = log; cb.dataset.role = "viz-log"; l.appendChild(document.createTextNode(" log scale")); cb.addEventListener("change", () => { log = cb.checked; card._draw(); }); }

    const meta = h("p", "hint", fig); meta.dataset.role = "viz-provenance";
    meta.textContent = `Origin ${spec.origin.class} (${MEANING[spec.origin.class]}). Data source ${spec.origin.data_source}. Seed ${pv.seed === null ? "none" : pv.seed}. Request ${pv.request_hash.slice(0, 16)}. Specification ${reply.spec_hash.slice(0, 16)}. Code ${pv.code_identity.builder} v${pv.code_identity.version} (${pv.code_identity.source_sha256.slice(0, 12)}). Method ${pv.method_key}.`;
    const alt = h("p", "hint", fig); alt.dataset.role = "viz-alt";
    alt.textContent = `Text alternative: ${spec.title}. ${spec.series.length} series of ${n} points; ${ax.x.label} from ${fmt(xs[0])} to ${fmt(xs[n - 1])} ${ax.x.unit}; ${ax.y.label} (${ax.y.unit}). ${(spec.uncertainty || []).map((u) => `${u.target}: ${u.type.replace(/_/g, " ")}${u.level === null ? "" : " at level " + fmt(u.level)} (${u.method})`).join("; ") || "No interval or band is drawn."}`;
    if ((spec.statistics || []).length) {
      const sc = h("div", "card", fig); sc.dataset.role = "viz-stats"; h("h4", "", sc, "Statistics");
      Q.simpleTable(sc, [{ label: "Quantity", get: (s) => s.label }, { label: "Value", num: true, get: (s) => fmt(s.value) }, { label: "Unit", get: (s) => s.unit }, { label: "Key", get: (s) => s.key }], spec.statistics);
    }
    const tr = h("details", "card", fig); tr.dataset.role = "viz-transforms"; h("summary", "", tr, "Transformations, assumptions and caveats");
    const ul = h("ul", "", tr);
    for (const t of spec.transforms || []) h("li", "", ul, `${t.target}: ${t.op.replace(/_/g, " ")}: ${t.detail}`);
    for (const t of spec.assumptions || []) h("li", "", ul, "Assumes: " + t);
    for (const t of spec.caveats || []) h("li", "", ul, "Caveat: " + t);
    return fig;
  }
  function legendNote(box, spec) {
    const k = spec.series.filter((s) => s.role === "simulated_path").length, p = h("p", "hint", box); p.dataset.role = "viz-legend";                      // the drawn legend is the chart's own; this text restates it for assistive technology
    p.style.cssText = "position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap";
    p.textContent = `Grey lines: ${k} simulated paths. ` + spec.series.filter((s) => s.role !== "simulated_path").map((s, i) => `${["blue", "orange", "green"][i % 3]}: ${s.name}`).join("; ") + ".";
  }

  /* ---- the card: controls generated from the server's schema, debounced server-side recomputation ---- */
  const DEBOUNCE = 300;
  Q.vizCard = (root, opts) => {
    const o = opts || {}, card = h("div", "card", root); card.dataset.role = o.role || "viz-card";
    h("h3", "", card, o.title || "Verifiable mathematical figures");
    h("p", "note", card, o.note || "Each figure is calculated on the server from the parameters below and carries its origin class, request hash, seed and code identity. Moving a control asks the server again; this page never recomputes a number.");
    const form = h("div", "params", card), status = h("span", "hint", card, ""), out = h("div", "stack", card); status.dataset.role = "viz-status"; out.dataset.role = "viz-results"; out.setAttribute("aria-live", "polite");
    const S = { catalog: null, key: null, values: {}, seq: 0, timer: null, ctrl: null, requests: 0 };
    const empty = () => { h("p", "hint", out, "Loading the figure…").dataset.role = "viz-empty"; };
    const builder = () => S.catalog.builders.find((b) => b.key === S.key);
    const schedule = (now) => { clearTimeout(S.timer); S.timer = setTimeout(run, now ? 0 : DEBOUNCE); status.textContent = "Waiting for you to stop…"; };
    const control = (p) => {
      const l = h("label", "f", form, p.label); if (p.help) l.title = p.help;
      const num = h("input", "", l); num.type = "number"; num.dataset.key = p.key; num.min = p.min; num.max = p.max; num.step = p.type === "int" ? "1" : "any"; num.value = S.values[p.key];
      const rng = h("input", "", l); rng.type = "range"; rng.dataset.key = p.key + "__range"; rng.min = p.min; rng.max = p.max; rng.step = p.type === "int" ? "1" : "any"; rng.value = S.values[p.key];
      rng.setAttribute("aria-label", p.label + " slider");
      const set = (src, other) => { S.values[p.key] = src.value === "" ? "" : Number(src.value); other.value = src.value; schedule(false); };
      num.addEventListener("input", () => set(num, rng)); rng.addEventListener("input", () => set(rng, num));
      if (p.key === "seed") { const b = h("button", "btn", l, "Next seed"); b.type = "button"; b.dataset.role = "viz-next-seed"; b.addEventListener("click", () => { const v = Number(S.values.seed) + 1; S.values.seed = v; num.value = v; rng.value = v; schedule(true); }); }
    };
    const mk = () => {
      form.replaceChildren();
      if (!S.catalog) return;
      const bs = S.catalog.builders.filter((b) => !o.builders || o.builders.includes(b.key));
      if (bs.length > 1) {
        const l = h("label", "f", form, "Figure"), s = h("select", "", l); s.dataset.key = "builder";
        for (const b of bs) { const op = h("option", "", s, b.title); op.value = b.key; if (b.key === S.key) op.selected = true; }
        s.addEventListener("change", () => { S.key = s.value; S.values = {}; for (const p of builder().params) S.values[p.key] = p.default; mk(); schedule(true); });
      }
      for (const p of builder().params) control(p);
    };
    const show = (reply) => {
      out.replaceChildren();
      for (const w of reply.warnings || []) { const b = h("div", "banner", out, w); b.dataset.role = "viz-partial"; b.style.borderLeftColor = css("--warn"); }
      drawSpec(out, reply);
    };
    async function run() {
      const b = builder(); if (!b) return;
      if (S.ctrl) S.ctrl.abort();                                                         // the superseded request is cancelled; a late answer that still arrives is dropped by the sequence number
      const mine = ++S.seq, ctrl = (S.ctrl = new AbortController()); S.requests++; card.dataset.requests = String(S.requests);
      status.textContent = "Computing on the server…"; card.setAttribute("aria-busy", "true");
      const params = {}; for (const p of b.params) params[p.key] = S.values[p.key];
      try {
        const reply = await api("/api/viz/render", { builder: b.key, params }, undefined, ctrl.signal);
        if (mine !== S.seq) return;
        show(reply); status.textContent = "";
      } catch (e) {
        if (mine !== S.seq || (e && e.name === "AbortError")) return;
        out.replaceChildren(); h("div", "banner err", out, "The figure could not be calculated: " + e.message).dataset.role = "viz-error"; status.textContent = "";
      } finally { if (mine === S.seq) card.removeAttribute("aria-busy"); }
    }
    empty();
    api("/api/viz/catalog").then((c) => {
      S.catalog = c; const bs = c.builders.filter((b) => !o.builders || o.builders.includes(b.key));
      if (!bs.length) { out.replaceChildren(); h("p", "hint", out, "No figure is available.").dataset.role = "viz-empty"; return; }
      S.key = bs[0].key; for (const p of bs[0].params) S.values[p.key] = p.default; mk(); schedule(true);
    }, (e) => { out.replaceChildren(); h("div", "banner err", out, e.status === 404 ? "The app behind this page is older than the page and has no visualisation service. " + (Q.RESTART || "") : e.message).dataset.role = "viz-error"; });
    return card;
  };
  Q.vizDraw = drawSpec;
})();
