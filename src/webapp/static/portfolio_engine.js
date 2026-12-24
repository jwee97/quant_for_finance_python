/* Portfolio construction and investment decision engine (MASTER_SPEC section 18): a card built from the catalogue the server publishes (/api/pfengine/catalog).

   Every control is generated from the field declaration the server also validates against, so form and validation cannot drift apart. Every result is a list of blocks (key-value tables, tables, line charts, bar
   charts, notes) that the server builds from src/portfolio/engine; this file adds no optimiser. The card is mounted under the Alpha, Risk and Portfolio Lab page (#alphalab) without changing that page's script: a
   MutationObserver puts it back whenever the page redraws, and the card's state (tab, inputs, last results) survives the redraws. Sources are always shown: SIMULATED worlds have a known truth, HISTORICAL results use
   the bundled prices (train and validation segments only: the protected test and forward segments are never read). Server text goes in with textContent. */
(() => {
  "use strict";
  const Q = window.QL;
  if (!Q || !Q.h) return;
  const { h, api } = Q, C = Q.C;
  const num = (v, d = 4) => (v === null || v === undefined ? "n/a" : typeof v !== "number" ? String(v) : !isFinite(v) ? "n/a" : Math.abs(v) >= 1e7 || (v !== 0 && Math.abs(v) < 1e-4) ? v.toExponential(2) : Q.num(v, d));
  const ST = { cat: null, catError: null, tab: null, kinds: {}, vals: {}, results: {}, errors: {}, busy: false, loading: false };
  const STYLE_ID = "pfe-style";
  function style() {
    if (document.getElementById(STYLE_ID)) return;
    const st = document.createElement("style"); st.id = STYLE_ID;
    st.textContent = "[data-role=pfe-card] .params > label { min-width: 0; } [data-role=pfe-card] .params input, [data-role=pfe-card] .params select { width: 100%; min-width: 0; box-sizing: border-box; }"
      + " [data-role=pfe-card] .pfe-tabs { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 8px; } [data-role=pfe-card] .pfe-tabs button { background: none; border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; cursor: pointer; font-size: 12px; color: var(--ink-2); }"
      + " [data-role=pfe-card] .pfe-tabs button[aria-current=true] { background: var(--ghost); color: var(--ink); border-color: var(--axis); font-weight: 600; } [data-role=pfe-card] table { max-width: 100%; display: block; overflow-x: auto; } [data-role=pfe-card] .card { min-width: 0; }"
      + " [data-role=pfe-card] details > summary { cursor: pointer; } @media (max-width: 480px) { [data-role=pfe-card] .params { grid-template-columns: 1fr; } }";
    document.head.appendChild(st);
  }
  const SRC = { simulated: "SIMULATED: a seeded synthetic world with a known truth; not a market", platform: "HISTORICAL: the platform's bundled daily prices, train and validation segments only", user_file: "Numbers you typed" };
  const visible = (f, v) => !f.show || (f.show[1] || []).map(String).includes(String(v[f.show[0]]));
  const kindOf = () => { const tab = ST.cat.tabs[ST.tab]; const kid = ST.kinds[ST.tab] || tab[0].id; return [tab.find((k) => k.id === kid) || tab[0], kid]; };
  const valsOf = (kid) => (ST.vals[ST.tab + ":" + kid] = ST.vals[ST.tab + ":" + kid] || {});

  function control(parent, f, v, redraw) {
    if (!(f.key in v)) v[f.key] = f.default;
    const wide = f.type === "text" && (f.hi || 0) > 60;
    const l = h("label", "f" + (wide ? " wide" : ""), parent, f.label); if (f.help) l.title = f.help;
    if (f.type === "select") { const s = h("select", "", l); s.dataset.key = f.key; for (const o of f.options) { const op = h("option", "", s, o); op.value = o; if (String(v[f.key]) === String(o)) op.selected = true; } s.addEventListener("change", () => { v[f.key] = s.value; redraw(); }); return; }
    if (f.type === "check") { const i = h("input", "", l); i.type = "checkbox"; i.dataset.key = f.key; i.checked = !!v[f.key]; i.addEventListener("change", () => { v[f.key] = i.checked; redraw(); }); return; }
    const i = h("input", "", l); i.dataset.key = f.key; i.type = f.type === "number" || f.type === "int" ? "number" : "text";
    if (i.type === "number") { i.step = f.type === "int" ? "1" : "any"; if (f.lo !== undefined && f.lo !== null) i.min = String(f.lo); if (f.hi !== undefined && f.hi !== null) i.max = String(f.hi); }
    i.value = v[f.key]; i.addEventListener("input", () => { v[f.key] = i.value; });
  }
  function body(kind, v) {
    const b = { kind: kind.id };
    for (const f of kind.fields) {
      if (!visible(f, v)) continue;
      const x = v[f.key];
      if (f.type === "select" || f.type === "text") b[f.key] = String(x);
      else if (f.type === "check") b[f.key] = !!x;
      else { const n = Number(x); if (x === "" || x === null || x === undefined || !isFinite(n)) throw new Error(`${f.label} must be a number`); b[f.key] = n; }
    }
    return b;
  }

  /* the hand-off the receiving API is asked to check: only when this card was filled by one, for the analysis it targeted, claiming only the settings that were applied and are still sent */
  function handoffFor(kind) {
    const hd = ST.handoff; if (!hd || !Q.handoffPayload) return null;
    const t = hd.ho.target || { tab: "construct", kind: null };
    if (t.tab !== ST.tab || (t.kind && t.kind !== kind.id)) return null;
    const sent = new Set(kind.fields.map((f) => f.key));
    return Q.handoffPayload(hd.ho, hd.applied.filter(([k]) => sent.has(k)));
  }
  const lineCard = (out, b) => {
    const xs0 = b.x || []; const numeric = xs0.length && xs0.every((x) => typeof x === "number");
    const xs = numeric ? xs0 : xs0.map((_, i) => i);
    const series = (b.series || []).map((s, i) => ({ name: s.name, color: Q.css(`--s${(i % 8) + 1}`) || ["#2a6fdb", "#d98a1c", "#2f9e6b", "#a04bd0"][i % 4], values: s.values.map((v) => (v === null ? NaN : v)) }));
    const c = Q.chartCard(out, b.title, b.note || "", { wide: true, draw: (box) => C.line(box, { xs, xFormat: numeric ? (v) => num(v, 3) : (v) => String(xs0[Math.max(0, Math.min(xs0.length - 1, Math.round(v)))] ?? ""), xLabel: b.xlabel || "", series }),
      table: (box) => Q.simpleTable(box, [{ label: b.xlabel || "x", get: (i) => (numeric ? num(xs0[i], 4) : String(xs0[i])) }, ...series.map((s) => ({ label: s.name, num: true, get: (i) => num(s.values[i], 5) }))], xs0.map((_, i) => i).filter((i) => i % Math.max(1, Math.floor(xs0.length / 40)) === 0)) });
    c.dataset.role = "pfe-chart"; return c;
  };
  function show(out, r) {
    window.QL.declareOrigin(out, r);
    const p = h("p", "note", out, r.source_text || SRC[r.source] || r.source); p.dataset.role = "pfe-source"; p.dataset.source = r.source;
    if (r.description) h("p", "hint", out, r.description);
    for (const w of r.warnings || []) h("div", "banner", out, w).dataset.role = "pfe-warning";
    if (r.reading) h("p", "", out, r.reading).dataset.role = "pfe-reading";
    for (const b of r.blocks || []) {
      if (b.type === "kv") { const c = h("div", "card", out); c.dataset.role = "pfe-numbers"; h("h4", "", c, b.title); Q.simpleTable(c, [{ label: "Quantity", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => (typeof x[1] === "number" ? num(x[1]) : x[1] === null ? "n/a" : String(x[1])) }], b.items); if (b.note) h("p", "hint", c, b.note); }
      else if (b.type === "table") { const c = h("div", "card", out); c.dataset.role = "pfe-table"; h("h4", "", c, b.title); Q.simpleTable(c, b.columns.map((lab, j) => ({ label: lab, num: b.rows.some((row) => typeof row[j] === "number"), get: (row) => (typeof row[j] === "number" ? num(row[j]) : row[j] === null || row[j] === undefined ? "n/a" : String(row[j])) })), b.rows); if (b.note) h("p", "hint", c, b.note); }
      else if (b.type === "line") lineCard(out, b);
      else if (b.type === "bars") { const c = Q.chartCard(out, b.title, b.note || "", { draw: (box) => C.hbars(box, { rows: b.labels.map((l, i) => ({ label: l, value: b.values[i] === null ? 0 : b.values[i] })), format: (v) => num(v, 4) }), table: (box) => Q.simpleTable(box, [{ label: "Item", get: (i) => b.labels[i] }, { label: "Value", num: true, get: (i) => num(b.values[i], 5) }], b.labels.map((_, i) => i)) }); c.dataset.role = "pfe-bars"; }
      else if (b.type === "text") h("div", "banner" + (b.level === "warn" ? " err" : ""), out, b.text).dataset.role = "pfe-note";
      else if (Q.drawBlock) Q.drawBlock(out, b, "pfe");
    }
    for (const n of r.notes || []) h("p", "hint", out, n);
    if (r.handoff_check && Q.handoffCheckCard) Q.handoffCheckCard(out, r.handoff_check, "pfe-handoff-check");
    if (r.contracts && r.contracts.decision) contractsCard(out, r.contracts);
  }
  function contractsCard(out, c) {
    const card = h("div", "card", out); card.dataset.role = "pfe-contracts"; h("h4", "", card, "What the allocation consumed and produced (research contracts)");
    Q.simpleTable(card, [{ label: "Item", get: (x) => x[0] }, { label: "Value", get: (x) => x[1] }], [["asset order", c.asset_order.join(", ")], ["horizon (trading days)", String(c.horizon_days)], ["decision date (data observed through)", c.as_of], ["model version", c.model_version], ["dataset", `${c.dataset.source}: ${c.dataset.key} (hash ${c.dataset.content_hash})`],
      ["units", `${c.units.returns}; weights: ${c.units.weights}`], ["currency", c.currency || "none (dimensionless returns)"], ["distribution forecasts", `${c.distribution_forecasts.length}, one per asset, quantiles ${c.distribution_forecasts[0].levels.join(", ")}`], ["portfolio return quantiles in the scenarios", Object.entries(c.uncertainty.portfolio_return_quantiles).map(([k, v]) => `${k}: ${num(v, 4)}`).join(", ")]]);
  }

  function draw(card) {
    card.replaceChildren();
    h("h3", "", card, "Portfolio construction and decision engine");
    h("p", "note", card, "Allocation methods under one constraint model: every optimiser solves the same constrained problem and reports an optimality certificate, shadow prices and the constraint check of the book it returns; heuristic allocators are checked against the same limits. "
      + "Multi-period plans, regime and distributional inputs, marginal contributions, sensitivities, capacity and an out-of-sample comparison with multiple-testing control. Simulated results have a known truth and say nothing about markets; historical results use development data only and are not evidence of alpha.");
    if (ST.catError) { h("div", "banner err", card, ST.catError).dataset.role = "pfe-error"; return; }
    if (!ST.cat) { h("p", "hint", card, "Loading…"); return; }
    if (!ST.tab) ST.tab = Object.keys(ST.cat.tabs)[0];
    const ho = Q.handoff && Q.handoff.take("Portfolio Construction Lab");                      // settings handed over by another workspace (Q.handoff in workspaces.js)
    if (ho) {
      const prevVals = valsOf(kindOf()[1]), tgt = ho.target || { tab: "construct", kind: null }, applied = [], refused = [];          // the receiver's own settings, read before the view changes
      if (ST.cat.tabs[tgt.tab]) ST.tab = tgt.tab;
      const list = ST.cat.tabs[ST.tab], kd = list.find((k) => k.id === (tgt.kind || ST.kinds[ST.tab])) || list.find((k) => k.id === ST.kinds[ST.tab]) || list[0];
      ST.kinds[ST.tab] = kd.id;
      const vv = valsOf(kd.id);
      for (const f of kd.fields) if (!(f.key in vv) && f.key in prevVals && !(f.key in ho.fields)) vv[f.key] = prevVals[f.key];            // settings the user already made carry over to the new view; nothing is reset
      Q.applyHandoffFields(kd, vv, ho.fields, applied, refused);
      ST.handoff = { ho, applied, refused };
    }
    if (ST.handoff) Q.handoffBanner(card, ST.handoff.ho, ST.handoff.applied, ST.handoff.refused, "pfe-handoff");
    const tabs = h("div", "pfe-tabs", card); tabs.setAttribute("role", "group"); tabs.setAttribute("aria-label", "Portfolio engine views");
    for (const t of Object.keys(ST.cat.tabs)) { const b = h("button", "", tabs, t.charAt(0).toUpperCase() + t.slice(1)); b.type = "button"; b.dataset.tab = t; if (ST.tab === t) b.setAttribute("aria-current", "true"); b.addEventListener("click", () => { ST.tab = t; draw(card); }); }
    const [kind, kid] = kindOf();
    const f = h("div", "stack", card); f.dataset.role = "pfe-form";
    const row = h("div", "params", f);
    const sel = h("label", "f wide", row, "Analysis"); const s = h("select", "", sel); s.dataset.key = "kind";
    for (const k of ST.cat.tabs[ST.tab]) { const op = h("option", "", s, k.label); op.value = k.id; if (k.id === kid) op.selected = true; }
    s.addEventListener("change", () => { ST.kinds[ST.tab] = s.value; draw(card); });
    h("p", "hint", f, `${kind.summary}  (${kind.rows.join(", ")})`);
    const v = valsOf(kid);
    for (const fd of kind.fields) if (visible(fd, v)) control(row, fd, v, () => draw(card));
    const run = h("button", "btn primary", f, ST.busy ? "Running…" : "Run"); run.type = "button"; run.dataset.role = "pfe-run"; run.disabled = ST.busy;
    const status = h("span", "hint", f, ""); status.dataset.role = "pfe-status";
    const key = ST.tab + ":" + kid;
    run.addEventListener("click", async () => {
      ST.errors[key] = null; ST.results[key] = null; status.textContent = "Computing…"; run.disabled = true; ST.busy = true;
      const shown = card.querySelector("[data-role=pfe-results]"); if (shown) shown.replaceChildren();
      try {
        const b = body(kind, v), hp = handoffFor(kind); if (hp) b.handoff = hp;
        let r = await api(`/api/pfengine/${ST.tab}`, b);
        if (r && r.job) { status.textContent = "A longer request: running it as a background job…"; r = await Q.waitJob(r.job, (j) => { status.textContent = `${j.message || "running"} (${Math.round(j.elapsed || 0)} s)`; }, 1000); }
        ST.results[key] = r;
      } catch (e) { ST.errors[key] = e.message; ST.results[key] = null; }
      ST.busy = false; draw(card);
    });
    const res = h("div", "stack", card); res.dataset.role = "pfe-results"; res.setAttribute("aria-live", "polite");
    if (ST.errors[key]) h("div", "banner err", res, ST.errors[key]).dataset.role = "pfe-error";
    else if (ST.results[key]) { try { show(res, ST.results[key]); } catch (e) { h("div", "banner err", res, "The result could not be drawn: " + e.message).dataset.role = "pfe-error"; } }
    else h("p", "hint", res, "Nothing run yet: set the inputs and press Run.");
    const det = h("details", "", card); det.dataset.role = "pfe-limits"; h("summary", "", det, "Limitations and references");
    for (const l of ST.cat.limitations || []) h("p", "hint", det, l);
    for (const r of Object.values(ST.cat.references || {})) h("p", "hint", det, `${r.ref} — ${r.status}`);
  }
  function mount() {
    const root = document.querySelector("#alphalab"); if (!root || root.querySelector("[data-role=pfe-card]")) return;
    style();
    const card = h("div", "card", root); card.dataset.role = "pfe-card";
    ST.card = card; if (!ST.listening) { ST.listening = true; window.addEventListener("ql-handoff", (e) => { if (e.detail && e.detail.to === "Portfolio Construction Lab" && ST.card && ST.card.isConnected) draw(ST.card); }); } card.style.marginTop = "20px"; card.style.gridColumn = "1 / -1";
    if (!ST.cat && !ST.catError && !ST.loading) { ST.loading = true; api("/api/pfengine/catalog").then((c) => { ST.cat = c; ST.loading = false; draw(card); }, (e) => { ST.loading = false; ST.catError = `The portfolio engine service is not available: ${e.message} (restart the app if it was just updated)`; draw(card); }); }
    draw(card);
  }
  const arm = () => {
    const root = document.querySelector("#alphalab"); if (!root) return false;
    mount();
    new MutationObserver(() => { if (!root.querySelector("[data-role=pfe-card]")) mount(); }).observe(root, { childList: true });
    return true;
  };
  if (!arm()) document.addEventListener("DOMContentLoaded", arm);
})();
