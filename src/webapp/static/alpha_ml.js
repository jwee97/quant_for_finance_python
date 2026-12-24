/* Alpha Lab expansion (MASTER_SPEC 13) and Machine Learning Lab expansion (MASTER_SPEC 14): two cards built from the SAME catalogue the server publishes (/api/alphaexp/catalog and /api/mllab/catalog).

   Every control is generated from a field declaration the server also validates against, so the form and the validation cannot drift apart. Every result is a list of blocks (key-value tables, tables, line charts,
   bar charts, notes) that the server builds; this file adds no estimator. The cards are mounted under the Alpha & Portfolio Lab page (#alphalab) and the Machine learning page (#ml) without changing those pages'
   scripts: a MutationObserver puts the card back whenever a page redraw removes it, and the card's own state (tab, inputs, last results) survives the redraws.
   Sources are always shown: SIMULATED worlds have a known truth and say nothing about any market; HISTORICAL results use the platform's bundled prices (train and validation segments only: the protected
   test and forward segments are never read). Server text goes in with textContent. */
(() => {
  "use strict";
  const Q = window.QL;
  if (!Q || !Q.h) return;
  const { h, api } = Q, C = Q.C;
  const num = (v, d = 4) => (v === null || v === undefined ? "n/a" : typeof v !== "number" ? String(v) : !isFinite(v) ? "n/a" : Math.abs(v) >= 1e7 || (v !== 0 && Math.abs(v) < 1e-4) ? v.toExponential(2) : Q.num(v, d));
  const LABS = {
    alpha: { lab: "alphaexp", mount: "#alphalab", id: "aml-alpha", title: "Alpha Lab expansion", sub: "Information coefficients and their uncertainty, orthogonalisation and neutralisation, marginal contribution and redundancy, interactions, factor timing and crowding, turnover, break-even costs and capacity, combination (Bayesian and regime-conditioned), deterioration monitoring, multiple-testing-adjusted discovery, prospective validation, promotion and retirement, and a comparative dashboard. Simulated worlds have a known truth; platform results are historical, on the train and validation segments only." },
    ml: { lab: "mllab", mount: "#ml", id: "aml-ml", title: "Machine Learning Lab expansion", sub: "Feature and model ablation, complexity frontiers, benchmark ladders, transfer and domain adaptation, distribution shift, regime-conditioned and economic evaluation, calibration, disagreement and diversity, stability, sensitivity and adversarial robustness, hyperparameter search with a selection report, nested temporal validation, online and continual learning, decay detection, prospective evaluation and leakage audits. Simulated panels have a known truth; platform results are historical, on the train and validation segments only." },
  };
  const S = {};
  const STYLE_ID = "aml-style";
  function style() {
    if (document.getElementById(STYLE_ID)) return;
    const st = document.createElement("style"); st.id = STYLE_ID;
    st.textContent = "[data-role=aml-card] .params > label { min-width: 0; } [data-role=aml-card] .params input, [data-role=aml-card] .params select { width: 100%; min-width: 0; box-sizing: border-box; }"
      + " [data-role=aml-card] .aml-tabs { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 8px; } [data-role=aml-card] .aml-tabs button { background: none; border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; cursor: pointer; font-size: 12px; color: var(--ink-2); }"
      + " [data-role=aml-card] .aml-tabs button[aria-current=true] { background: var(--ghost); color: var(--ink); border-color: var(--axis); font-weight: 600; } [data-role=aml-card] table { max-width: 100%; display: block; overflow-x: auto; } [data-role=aml-card] .card { min-width: 0; }"
      + " [data-role=aml-card] details > summary { cursor: pointer; } @media (max-width: 480px) { [data-role=aml-card] .params { grid-template-columns: 1fr; } }";
    document.head.appendChild(st);
  }
  const SRC = { simulated: "SIMULATED: a seeded synthetic world with a known truth; not a market", platform: "HISTORICAL: the platform's bundled daily prices, train and validation segments only", user_file: "Numbers you typed" };

  function state(key) { return (S[key] = S[key] || { cat: null, catError: null, tab: null, kinds: {}, vals: {}, results: {}, errors: {}, busy: false }); }
  const fieldsOf = (st, key) => { const tab = st.cat.tabs[st.tab]; const kid = st.kinds[st.tab] || tab[0].id; return [tab.find((k) => k.id === kid) || tab[0], kid]; };
  const valsOf = (st, kid) => (st.vals[st.tab + ":" + kid] = st.vals[st.tab + ":" + kid] || {});

  function visible(f, v) { return !f.show || (f.show[1] || []).map(String).includes(String(v[f.show[0]])); }
  function control(parent, f, v, redraw) {
    if (!(f.key in v)) v[f.key] = f.type === "nums" ? (f.default || []).join(", ") : f.default;
    const l = h("label", "f" + (f.type === "text" && (f.hi || 0) > 60 ? " wide" : ""), parent, f.label); if (f.help) l.title = f.help;
    if (f.type === "select") { const s = h("select", "", l); s.dataset.key = f.key; for (const o of f.options) { const op = h("option", "", s, o); op.value = o; if (String(v[f.key]) === String(o)) op.selected = true; } s.addEventListener("change", () => { v[f.key] = s.value; redraw(); }); return; }
    if (f.type === "check") { const i = h("input", "", l); i.type = "checkbox"; i.dataset.key = f.key; i.checked = !!v[f.key]; i.addEventListener("change", () => { v[f.key] = i.checked; redraw(); }); return; }
    const i = h("input", "", l); i.dataset.key = f.key; i.type = f.type === "number" || f.type === "int" ? "number" : "text"; if (i.type === "number") { i.step = f.type === "int" ? "1" : "any"; if (f.lo !== undefined && f.lo !== null) i.min = String(f.lo); if (f.hi !== undefined && f.hi !== null) i.max = String(f.hi); } i.value = v[f.key];
    i.addEventListener("input", () => { v[f.key] = i.value; });
  }
  function body(kind, v) {
    const b = { kind: kind.id };
    for (const f of kind.fields) {
      if (!visible(f, v)) continue;
      const x = v[f.key];
      if (f.type === "select") b[f.key] = String(x);
      else if (f.type === "check") b[f.key] = !!x;
      else if (f.type === "text") b[f.key] = String(x);
      else if (f.type === "nums") { const a = String(x).split(/[\s,;]+/).filter(Boolean).map(Number); if (!a.length || a.some((n) => !isFinite(n))) throw new Error(`${f.label} must be a list of numbers`); b[f.key] = a; }
      else { const n = Number(x); if (x === "" || x === null || x === undefined || !isFinite(n)) throw new Error(`${f.label} must be a number`); b[f.key] = n; }
    }
    return b;
  }

  // ------------------------------------------------------------------------------------------------------------------------ results
  const lineCard = (out, b) => {
    const xs0 = b.x || []; const numeric = xs0.length && xs0.every((x) => typeof x === "number");
    const xs = numeric ? xs0 : xs0.map((_, i) => i);
    const series = (b.series || []).map((s, i) => ({ name: s.name, color: Q.css(`--s${(i % 8) + 1}`) || ["#2a6fdb", "#d98a1c", "#2f9e6b", "#a04bd0"][i % 4], values: s.values.map((v) => (v === null ? NaN : v)) }));
    const c = Q.chartCard(out, b.title, b.note || "", { wide: true, draw: (box) => C.line(box, { xs, xFormat: numeric ? (v) => num(v, 3) : (v) => String(xs0[Math.max(0, Math.min(xs0.length - 1, Math.round(v)))] ?? ""), xLabel: b.xlabel || "", series }),
      table: (box) => Q.simpleTable(box, [{ label: b.xlabel || "x", get: (i) => (numeric ? num(xs0[i], 4) : String(xs0[i])) }, ...series.map((s) => ({ label: s.name, num: true, get: (i) => num(s.values[i], 5) }))], xs0.map((_, i) => i).filter((i) => i % Math.max(1, Math.floor(xs0.length / 40)) === 0)) });
    c.dataset.role = "aml-chart"; return c;
  };
  function show(out, r) {
    window.QL.declareOrigin(out, r);
    const p = h("p", "note", out, r.source_text || SRC[r.source] || r.source); p.dataset.role = "aml-source"; p.dataset.source = r.source;
    if (r.description) h("p", "hint", out, r.description);
    for (const w of r.warnings || []) h("div", "banner", out, w).dataset.role = "aml-warning";
    if (r.reading) { const rd = h("p", "", out, r.reading); rd.dataset.role = "aml-reading"; }
    for (const b of r.blocks || []) {
      if (b.type === "kv") { const c = h("div", "card", out); c.dataset.role = "aml-numbers"; h("h4", "", c, b.title); Q.simpleTable(c, [{ label: "Quantity", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => (typeof x[1] === "number" ? num(x[1]) : x[1] === null ? "n/a" : String(x[1])) }], b.items); if (b.note) h("p", "hint", c, b.note); }
      else if (b.type === "table") { const c = h("div", "card", out); c.dataset.role = "aml-table"; h("h4", "", c, b.title); Q.simpleTable(c, b.columns.map((lab, j) => ({ label: lab, num: b.rows.some((row) => typeof row[j] === "number"), get: (row) => (typeof row[j] === "number" ? num(row[j]) : row[j] === null || row[j] === undefined ? "n/a" : String(row[j])) })), b.rows); if (b.note) h("p", "hint", c, b.note); if (b.truncated) h("p", "hint", c, "Only the first rows are shown."); }
      else if (b.type === "line") lineCard(out, b);
      else if (b.type === "bars") { const c = Q.chartCard(out, b.title, b.note || "", { draw: (box) => C.hbars(box, { rows: b.labels.map((l, i) => ({ label: l, value: b.values[i] === null ? 0 : b.values[i] })), format: (v) => num(v, 4) }), table: (box) => Q.simpleTable(box, [{ label: "Item", get: (i) => b.labels[i] }, { label: "Value", num: true, get: (i) => num(b.values[i], 5) }], b.labels.map((_, i) => i)) }); c.dataset.role = "aml-chart"; }
      else if (b.type === "text") h("div", "banner" + (b.level === "warn" ? " err" : ""), out, b.text).dataset.role = "aml-note";
      else if (Q.drawBlock) Q.drawBlock(out, b, "aml");
    }
    for (const n of r.notes || []) h("p", "hint", out, n);
    if (r.handoff_check && Q.handoffCheckCard) Q.handoffCheckCard(out, r.handoff_check, "aml-handoff-check");
    if (r.manifest) { const d = h("details", "", out); h("summary", "", d, "Run manifest (reproducibility)"); h("p", "hint", d, `request ${r.manifest.request_hash || "n/a"}, data ${r.manifest.data_hash || "n/a"}, seed ${r.manifest.seed ?? "n/a"}; ${r.manifest.reading || ""}`); }
  }

  /* Hand-off to the Portfolio Construction Lab: the latest cross-section of the signal as z-scores, dated, as the expected-return input of a mean-variance book. Only a signal computed from the platform's prices is
     accepted there (a simulated alpha world has assets the portfolio does not have). The IC that scales the z-scores is set here, shown next to the one measured, and is an assumption of the book. */
  function portfolioHandoff(out, r, kind, v) {
    const hnd = r.handoff; if (!Q.handoffRow || !hnd || !hnd.z) return;
    const box = h("div", "card", out); box.dataset.role = "aml-handoff-card"; h("h4", "", box, "Use this signal in portfolio construction");
    h("p", "hint", box, `${hnd.signal} on ${hnd.as_of}: ${Object.keys(hnd.z).length} assets, standardised on that date (${hnd.source}). Measured mean rank IC ${hnd.rank_ic_mean === null ? "n/a" : num(hnd.rank_ic_mean, 4)}: an in-sample association, not a forecast; the book's IC is an assumption you set.`);
    let ic;
    Q.handoffRow(box, { id: "alpha_to_pfe", label: "Use as the expected-return input in Portfolio construction",
      controls: (row) => { const l = h("label", "f", row, "IC assumed in the book"); ic = h("input", "", l); ic.type = "number"; ic.step = "any"; ic.min = "0"; ic.max = "0.5"; ic.value = "0.02"; ic.dataset.handoffKey = "ic"; },
      build: () => {
        const x = Number(ic.value); if (ic.value === "" || !isFinite(x) || x < 0 || x > 0.5) throw new Error("the IC must be a number from 0 to 0.5");
        let names = Object.keys(hnd.z), txt = "", tick = []; for (const n of names) { if (tick.join(", ").length + n.length + 2 > 190 || tick.length >= 30) break; tick.push(n); }
        txt = tick.map((n) => `${n}:${hnd.z[n].toFixed(4)}`).join(", ");
        const req = body(kind, v), h2 = Number(req.horizon);
        return { fields: { source: "platform", tickers: tick.join(", "), mu_method: "external", alpha_text: txt, alpha_asof: hnd.as_of, alpha_ic: x, alpha_origin: hnd.source === "platform" ? "historical" : hnd.source === "simulated" ? "simulated" : "typed", alpha_ref: Q.handoff.fingerprint(req), ...(h2 >= 1 && h2 <= 63 ? { horizon: Math.round(h2) } : {}) }, provenance: hnd.source, request: req, expect: { ...(h2 >= 1 && h2 <= 63 ? { horizon_days: Math.round(h2) } : {}), assets: tick, currency: "USD" }, label: `${hnd.signal} as of ${hnd.as_of}` };
      } });
  }

  /* the hand-off the receiving API is asked to check (server-side): only when the Alpha Lab card was filled by one, for the analysis it targeted, claiming only the settings still sent */
  function handoffFor(kind) {
    const st = state("aml-alpha"), hd = st.handoff; if (!hd || !Q.handoffPayload) return null;
    const t = hd.ho.target || {};
    if ((t.tab && t.tab !== st.tab) || (t.kind && t.kind !== kind.id)) return null;
    const sent = new Set(kind.fields.map((f) => f.key));
    return Q.handoffPayload(hd.ho, hd.applied.filter(([k]) => sent.has(k)));
  }
  // ------------------------------------------------------------------------------------------------------------------------ card
  function draw(cfg, card) {
    const st = state(cfg.id);
    card.replaceChildren();
    h("h3", "", card, cfg.title);
    h("p", "note", card, cfg.sub);
    if (st.catError) { h("div", "banner err", card, st.catError).dataset.role = "aml-error"; return; }
    if (!st.cat) { h("p", "hint", card, "Loading…"); return; }
    if (!st.tab) st.tab = Object.keys(st.cat.tabs)[0];
    const ho = cfg.id === "aml-alpha" && Q.handoff && Q.handoff.take("Alpha Lab");                        // settings handed over by another workspace (Q.handoff in workspaces.js)
    if (ho) {
      const prevTab = st.tab, prevVals = valsOf(st, fieldsOf(st)[1]), tgt = ho.target || {}, applied = [], refused = [];
      if (st.cat.tabs[tgt.tab]) st.tab = tgt.tab;
      const list = st.cat.tabs[st.tab], kd = list.find((k) => k.id === tgt.kind) || list[0];
      st.kinds[st.tab] = kd.id;
      const vv = valsOf(st, kd.id);
      for (const f of kd.fields) if (!(f.key in vv) && f.key in prevVals && !(f.key in ho.fields)) vv[f.key] = prevVals[f.key];
      Q.applyHandoffFields(kd, vv, ho.fields, applied, refused);
      st.handoff = { ho, applied, refused };
    }
    if (st.handoff && cfg.id === "aml-alpha") Q.handoffBanner(card, st.handoff.ho, st.handoff.applied, st.handoff.refused, "aml-handoff");
    const tabs = h("div", "aml-tabs", card); tabs.setAttribute("role", "group"); tabs.setAttribute("aria-label", cfg.title + " views");
    for (const t of Object.keys(st.cat.tabs)) { const b = h("button", "", tabs, t.charAt(0).toUpperCase() + t.slice(1)); b.type = "button"; b.dataset.tab = t; if (st.tab === t) b.setAttribute("aria-current", "true"); b.addEventListener("click", () => { st.tab = t; draw(cfg, card); }); }
    const [kind, kid] = fieldsOf(st);
    const f = h("div", "stack", card); f.dataset.role = "aml-form";
    const row = h("div", "params", f);
    const sel = h("label", "f wide", row, "Analysis"); const s = h("select", "", sel); s.dataset.key = "kind";
    for (const k of st.cat.tabs[st.tab]) { const op = h("option", "", s, k.label); op.value = k.id; if (k.id === kid) op.selected = true; }
    s.addEventListener("change", () => { st.kinds[st.tab] = s.value; draw(cfg, card); });
    h("p", "hint", f, `${kind.summary}  (${kind.rows.join(", ")})`);
    const v = valsOf(st, kid);
    for (const fd of kind.fields) if (visible(fd, v)) control(row, fd, v, () => draw(cfg, card));
    const run = h("button", "btn primary", f, st.busy ? "Running…" : "Run"); run.type = "button"; run.dataset.role = "aml-run"; run.disabled = st.busy;
    const status = h("span", "hint", f, ""); status.dataset.role = "aml-status";
    const key = st.tab + ":" + kid;
    run.addEventListener("click", async () => {
      st.errors[key] = null; st.results[key] = null; status.textContent = "Computing…"; run.disabled = true; st.busy = true;
      const shown = card.querySelector("[data-role=aml-results]"); if (shown) shown.replaceChildren();
      try {
        const b = body(kind, v), hp = cfg.id === "aml-alpha" ? handoffFor(kind) : null; if (hp) b.handoff = hp;
        let r = await api(`/api/${cfg.lab}/${st.tab}`, b);
        if (r && r.job) { status.textContent = "A longer request: running it as a background job…"; r = await Q.waitJob(r.job, (j) => { status.textContent = `${j.message || "running"} (${Math.round(j.elapsed || 0)} s)`; }, 1000); }
        st.results[key] = r;
      } catch (e) { st.errors[key] = e.message; st.results[key] = null; }
      st.busy = false; draw(cfg, card);
    });
    const res = h("div", "stack", card); res.dataset.role = "aml-results"; res.setAttribute("aria-live", "polite");
    if (st.errors[key]) h("div", "banner err", res, st.errors[key]).dataset.role = "aml-error";
    else if (st.results[key]) { try { show(res, st.results[key]); if (window.LabAuth) window.LabAuth.annotate(res, st.results[key]); if (cfg.id === "aml-alpha") portfolioHandoff(res, st.results[key], kind, v); } catch (e) { h("div", "banner err", res, "The result could not be drawn: " + e.message).dataset.role = "aml-error"; } }
    else h("p", "hint", res, "Nothing run yet: set the inputs and press Run.");
    const det = h("details", "", card); det.dataset.role = "aml-limits"; h("summary", "", det, "Limitations and references");
    for (const l of st.cat.limitations || []) h("p", "hint", det, l);
    const refs = h("div", "", det); for (const [k, r] of Object.entries(st.cat.references || {})) { h("p", "hint", refs, `${r.ref} — ${r.status}`); }
  }
  function mount(cfg) {
    const root = document.querySelector(cfg.mount); if (!root || root.querySelector(`[data-role=aml-card][data-lab=${cfg.id}]`)) return;
    style();
    const card = h("div", "card", root); card.dataset.role = "aml-card"; card.dataset.lab = cfg.id; card.style.marginTop = "20px"; card.style.gridColumn = "1 / -1";
    const st = state(cfg.id);
    if (cfg.id === "aml-alpha" && !st.listening) { st.listening = true; window.addEventListener("ql-handoff", (e) => { const c = document.querySelector(`[data-role=aml-card][data-lab=${cfg.id}]`); if (e.detail && e.detail.to === "Alpha Lab" && c) draw(cfg, c); }); }
    if (!st.cat && !st.catError && !st.loading) { st.loading = true; api(`/api/${cfg.lab}/catalog`).then((c) => { st.cat = c; st.loading = false; draw(cfg, card); }, (e) => { st.loading = false; st.catError = `The ${cfg.title} service is not available: ${e.message} (restart the app if it was just updated)`; draw(cfg, card); }); }
    draw(cfg, card);
  }
  function watch(cfg) {
    const arm = () => {
      const root = document.querySelector(cfg.mount); if (!root) return false;
      mount(cfg);
      new MutationObserver(() => { if (!root.querySelector(`[data-role=aml-card][data-lab=${cfg.id}]`)) mount(cfg); }).observe(root, { childList: true });
      return true;
    };
    if (!arm()) document.addEventListener("DOMContentLoaded", arm);
  }
  for (const cfg of Object.values(LABS)) watch(cfg);
})();
