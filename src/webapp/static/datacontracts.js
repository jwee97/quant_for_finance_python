/* Research data contracts card (MASTER_SPEC section 5). Mounted on the Data health page under the data-layer card (data_layer.js calls ``Q.dataContractsCard(root)``).

   Calculators over the rows you type, served by /api/datacontracts/*: validate a research contract (the backend refuses a record that breaks its rules), historical universe membership (bitemporal, with
   completeness per period), currency valuation with a stated stale-rate policy, return units, exchange calendars, content hashes, and the integrity checks with their planted-defect controls. Nothing is stored.
   Whatever the server sends goes in with textContent. */
(() => {
  "use strict";
  const Q = window.QL, { h, api } = Q;
  const rowsOf = (t) => String(t || "").split(/\n/).map((l) => l.trim()).filter(Boolean).map((l) => l.split(/[,;\t]/).map((c) => c.trim()));
  const num = (s) => { const v = Number(s); if (s === "" || s === undefined || !Number.isFinite(v)) throw new Error(`"${s}" is not a number`); return v; };
  const nums = (t) => String(t).split(/[\s,;]+/).filter(Boolean).map(num);
  const PROV = { source: "platform", content_hash: "abc123", observed_through: "2030-02-27", available_through: "2030-02-28" };
  const SAMPLES = {
    DataSnapshot: { snapshot_id: "snap-1", as_of: "2030-03-01", universe: ["A", "B"], fields: ["close"], provenance: PROV },
    FeatureSet: { feature_set_id: "fs-1", snapshot_id: "snap-1", as_of: "2030-03-01", known_at: { ret_5: "2030-02-28" } },
    MarketState: { as_of: "2030-03-01", regime_probabilities: { calm: 0.7, stress: 0.3 }, probability_kind: "filtered" },
    AlphaForecast: { asset: "A", as_of: "2030-03-01", horizon_days: 5, value: 0.01, unit: "simple_return", model_version: "m1", provenance: PROV, uncertainty_sd: 0.02, scale: "decimal", assumptions: ["forecast error is roughly Gaussian with the stated sd", "return is simple, decimal, over the horizon"] },
    DistributionForecast: { asset: "A", as_of: "2030-03-01", horizon_days: 5, model_version: "m1", provenance: PROV, levels: [0.1, 0.5, 0.9], values: [-0.02, 0.01, 0.04], assumptions: ["quantiles of a fixed illustrative density", "return is simple, decimal, over the horizon"] },
    RiskForecast: { as_of: "2030-03-01", horizon_days: 1, volatility: 0.012, model_version: "r1", provenance: PROV, var: { "0.95": 0.02 }, es: { "0.95": 0.027 }, assumptions: ["conditionally normal innovations", "VaR and ES are losses, decimal, over the horizon"] },
    ResearchEvidence: { claim: "Rank IC above zero", kind: "historical", method: "betting_e_process", statistic: { final_e: 3.2 }, assumptions: ["bounded outcomes"], n_observations: 250, as_of: "2030-03-01", provenance: PROV },
    PortfolioDecision: { decision_id: "d1", as_of: "2030-03-01", weights: { A: 0.6, B: 0.4 }, objective: "min_variance", solver_status: "optimal", constraints: { long_only: true, fully_invested: true }, currency: "USD", notional: 1000000 },
    ExecutionPlan: { plan_id: "p1", decision_id: "d1", decision_time: "2030-03-01T16:00:00Z", first_fill_time: "2030-03-04T16:00:00Z", fill_convention: "next_close", orders: [], currency: "USD" },
    RealisedOutcome: { outcome_id: "o1", subject_id: "d1", realised_at: "2030-03-08", outcomes: { return: 0.004 } },
    ModelArtifact: { artifact_id: "m-1", kind: "ridge", version: "ridge-1", fit_cutoff: "2030-02-28", config_hash: "abc" },
    ExperimentManifest: { experiment_id: "e1", config_hash: "abc", dataset_key: "ds", created: "2030-03-01", evidence_kind: "historical", provenance: PROV },
  };
  const bdays = (n, start = "2020-01-01") => { const out = []; const d = new Date(start + "T00:00:00Z"); while (out.length < n) { if (d.getUTCDay() % 6) out.push(d.toISOString().slice(0, 10)); d.setUTCDate(d.getUTCDate() + 1); } return out; };
  const TOOLS = [
    { id: "validate", title: "Validate a research contract", route: "validate",
      fields: [{ k: "contract", label: "Contract", select: Object.keys(SAMPLES).map((n) => [n, n]), v: "AlphaForecast", onchange: (vals) => { vals.record = JSON.stringify(SAMPLES[vals.contract], null, 1); } },
        { k: "record", label: "Record (JSON)", area: true, rows: 9, v: JSON.stringify(SAMPLES.AlphaForecast, null, 1) }],
      body: (f) => { let r; try { r = JSON.parse(f.record); } catch (e) { throw new Error("the record is not valid JSON: " + e.message); } return { contract: f.contract, record: r }; } },
    { id: "universe", title: "Historical universe membership", route: "universe",
      fields: [{ k: "events", label: "Events: security, add|remove|delist, effective, known (optional)", area: true, v: "AAA,add,2019-01-01\nBBB,add,2019-01-01\nCCC,add,2019-01-01\nBBB,remove,2020-06-30,2020-07-01\nCCC,delist,2021-03-01" },
        { k: "coverage", label: "Coverage: effective, complete|incomplete|unavailable, known (optional)", area: true, v: "2019-01-01,complete" },
        { k: "dates", label: "Dates (one per line)", area: true, v: "2020-06-15\n2020-08-01\n2021-04-01" }, { k: "securities", label: "Securities (comma separated)", v: "AAA,BBB,CCC,ZZZ" },
        { k: "known_at", label: "Research knew only up to (optional; a time of day needs a zone: Z or +00:00)", v: "" }, { k: "as_known", label: "Reading", select: [["final", "All knowledge up to the limit"], ["decision", "Only what was known on each date"]], v: "final" },
        { k: "strict", label: "Strict", select: [["false", "Flag incomplete history"], ["true", "Refuse incomplete history"]], v: "false" }],
      body: (f) => { const b = { events: rowsOf(f.events).map((r) => ({ security: r[0], kind: r[1], effective: r[2], ...(r[3] ? { known: r[3] } : {}) })), coverage: rowsOf(f.coverage).map((r) => ({ effective: r[0], status: r[1], ...(r[2] ? { known: r[2] } : {}) })),
          query: { dates: rowsOf(f.dates).map((r) => r[0]), securities: String(f.securities).split(/[\s,;]+/).filter(Boolean), as_known: f.as_known, strict: f.strict === "true" } }; if (f.known_at) b.query.known_at = f.known_at; return b; } },
    { id: "fx", title: "Currency valuation", route: "fx",
      fields: [{ k: "rates", label: "Rates: currency, valid_time, base per unit, available_at (optional; a time of day needs a zone: 2024-01-02T17:00:00Z)", area: true, v: "EUR,2024-01-02,1.10,2024-01-02T17:00:00Z\nJPY,2024-01-02,0.0066667,2024-01-02T17:00:00Z" },
        { k: "positions", label: "Positions: symbol, quantity, price, currency, multiplier (optional)", area: true, v: "SAP,10,100,EUR\nES,1,5000,USD,50" }, { k: "cash", label: "Cash: amount, currency", area: true, v: "1000000,JPY" },
        { k: "base", label: "Base currency", v: "USD" }, { k: "at", label: "Value at (ISO with a zone: Z or +00:00)", v: "2024-01-03T09:00:00Z" },
        { k: "mode", label: "Stale policy", select: [["carry_forward", "Carry forward and flag"], ["refuse", "Refuse a stale rate"]], v: "carry_forward" }, { k: "fresh", label: "Fresh within (hours)", v: "24" }, { k: "max_age", label: "Maximum age (hours)", v: "120" }],
      body: (f) => ({ base: f.base, at: f.at, rates: rowsOf(f.rates).map((r) => ({ currency: r[0], valid_time: r[1], base_per_unit: num(r[2]), ...(r[3] ? { available_at: r[3] } : {}) })),
        positions: rowsOf(f.positions).map((r) => ({ symbol: r[0], quantity: num(r[1]), price: num(r[2]), currency: r[3], ...(r[4] ? { multiplier: num(r[4]) } : {}) })), cash: rowsOf(f.cash).map((r) => ({ amount: num(r[0]), currency: r[1] })),
        policy: { mode: f.mode, fresh_within_hours: num(f.fresh), max_age_hours: num(f.max_age) } }) },
    { id: "units", title: "Return units", route: "units",
      fields: [{ k: "value", label: "Value", v: "150" }, { k: "from", label: "From", select: [["bps", "basis points"], ["percent", "percent"], ["decimal", "decimal"]], v: "bps" }, { k: "to", label: "To", select: [["decimal", "decimal"], ["percent", "percent"], ["bps", "basis points"]], v: "percent" }],
      body: (f) => ({ value: num(f.value), from: f.from, to: f.to }) },
    { id: "calendar", title: "Exchange calendar", route: "calendar",
      fields: [{ k: "calendar", label: "Calendar", select: [["US", "US"], ["TARGET", "TARGET"], ["GBLO", "GB London"], ["24x7", "24x7"], ["WEEKDAY", "Weekdays"], ["US+TARGET", "US + TARGET"]], v: "US" }, { k: "start", label: "From", v: "2020-11-16" }, { k: "end", label: "To", v: "2020-12-31" },
        { k: "dates", label: "Check dates (one per line)", area: true, v: "2020-11-26\n2020-12-25" }],
      body: (f) => ({ calendar: f.calendar, start: f.start, end: f.end, check_dates: rowsOf(f.dates).map((r) => r[0]) }) },
    { id: "provenance", title: "Content hash and comparison", route: "provenance",
      fields: [{ k: "a", label: "A: date, value", area: true, v: "2020-01-02,1\n2020-01-03,2\n2020-01-06,3" }, { k: "b", label: "B (optional): date, value", area: true, v: "2020-01-02,1\n2020-01-03,2.000001\n2020-01-06,3" }],
      body: (f) => { const mk = (t) => { const r = rowsOf(t); return { index: r.map((x) => x[0]), columns: { value: r.map((x) => (x[1] === "" ? null : num(x[1]))) } }; }; const b = { a: mk(f.a) }; if (String(f.b).trim()) b.b = mk(f.b); return b; } },
    { id: "integrity", title: "Integrity check", route: "integrity",
      fields: [{ k: "check", label: "Check", select: [["truncation_invariance", "Look-ahead in features (truncation)"], ["stale_prices", "Stale prices"], ["closed_market", "Observations on closed days"], ["missing_data", "Missing data"], ["overlapping_labels", "Overlapping labels"], ["corporate_actions", "Split discontinuities"], ["delisting", "Delisting treatment"]], v: "stale_prices" },
        { k: "close", label: "Close prices (comma or newline separated)", area: true, v: "" }, { k: "builder", label: "Look-ahead builder", select: [["forward_return_planted", "Forward return as a feature (planted defect)"], ["fullsample_zscore_planted", "Full-sample z-score (planted defect)"], ["trailing_features", "Trailing features (clean)"], ["expanding_zscore", "Expanding z-score (clean)"]], v: "forward_return_planted" },
        { k: "calendar", label: "Calendar (closed days)", v: "US" }, { k: "split", label: "Recorded split: date, ratio (optional)", v: "" }, { k: "delist", label: "Delisting date / terminal return recorded (true|false)", v: "2020-03-20,false" },
        { k: "labels", label: "Labels: lag, horizon, train start, train end, test start, test end, embargo", v: "1,10,0,199,200,259,0" }],
      body: (f) => {
        const c = f.check;
        if (c === "overlapping_labels") { const a = nums(f.labels); return { check: c, lag: a[0], horizon: a[1], train_start: a[2], train_end: a[3], test_start: a[4], test_end: a[5], embargo: a[6] }; }
        const close = nums(f.close); const dates = bdays(close.length);
        if (c === "truncation_invariance") return { check: c, dates, close, builder: f.builder };
        if (c === "stale_prices") return { check: c, dates, close };
        if (c === "missing_data") return { check: c, columns: { close: String(f.close).split(/[\s,;]+/).filter(Boolean).map((x) => (x === "null" || x === "nan" ? null : num(x))) } };
        if (c === "closed_market") return { check: c, dates: bdays(close.length).concat(["2020-11-28"]), calendar: f.calendar };
        if (c === "corporate_actions") { const b = { check: c, dates, close }; const s = String(f.split).split(","); if (s[0].trim()) b.splits = [{ date: s[0].trim(), ratio: num(s[1]) }]; return b; }
        const d = String(f.delist).split(","); return { check: c, dates, close, delist_date: d[0].trim(), terminal_return_recorded: d[1].trim() === "true" };
      } },
  ];
  const demoClose = (kind) => { const out = []; let p = 100; for (let i = 0; i < 120; i++) { p *= 1 + 0.01 * Math.sin(i * 1.7) + 0.002; out.push(Math.round(p * 1e4) / 1e4); } if (kind === "stale") for (let i = 50; i < 60; i++) out[i] = out[50]; return out; };
  TOOLS[6].fields[1].v = demoClose("stale").join(", ");

  Q.dataContractsCard = (root) => {
    const card = h("div", "card", root); card.dataset.role = "datacontracts-card";
    h("h3", "", card, "Research contracts and integrity");
    h("p", "note", card, "Typed contracts for every stage from data to outcome are validated by the backend; membership history carries both the date a change took effect and the date it was known, with its completeness; money is converted with the rate public at the "
      + "instant and an explicit stale policy; the integrity checks come with planted defects they must catch. Calculators over the rows you type: nothing is stored. Passing a check certifies only what its scope says.");
    let tool = TOOLS[0]; const vals = {};
    const form = h("div", "params", card), out = h("div", "stack", card); out.dataset.role = "datacontracts-out"; out.style.minWidth = "0"; out.style.maxWidth = "100%"; out.setAttribute("aria-live", "polite");
    const render = () => {
      form.replaceChildren(); form.style.gridTemplateColumns = "repeat(auto-fit, minmax(min(100%, 220px), 1fr))";
      const l = h("label", "f", form, "Tool"), s = h("select", "", l); s.dataset.key = "tool";
      for (const t of TOOLS) { const o = h("option", "", s, t.title); o.value = t.id; if (t.id === tool.id) o.selected = true; }
      s.addEventListener("change", () => { seq++; tool = TOOLS.find((t) => t.id === s.value); out.replaceChildren(); render(); });
      const cur = vals[tool.id] || (vals[tool.id] = {});
      for (const f of tool.fields) {
        if (cur[f.k] === undefined) cur[f.k] = f.v;
        const lab = h("label", "f" + (f.area ? " wide" : ""), form, f.label);
        let el;
        if (f.select) { el = h("select", "", lab); for (const [v, t] of f.select) { const o = h("option", "", el, t); o.value = v; if (v === cur[f.k]) o.selected = true; } }
        else if (f.area) { el = h("textarea", "", lab); el.rows = f.rows || 4; el.value = cur[f.k]; } else { el = h("input", "", lab); el.value = cur[f.k]; }
        el.dataset.key = f.k; el.style.maxWidth = "100%"; el.style.boxSizing = "border-box"; lab.style.minWidth = "0";
        el.addEventListener("input", () => { cur[f.k] = el.value; });
        el.addEventListener("change", () => { cur[f.k] = el.value; if (f.onchange) { f.onchange(cur); render(); } });
      }
      const b = h("button", "btn primary", form, "Run"); b.type = "button"; b.dataset.role = "datacontracts-run"; b.addEventListener("click", run);
      const c = h("button", "btn", form, "Run the integrity controls"); c.type = "button"; c.dataset.role = "datacontracts-controls"; c.addEventListener("click", controls);
    };
    let seq = 0;                                                                                       // request sequencing: only the latest request may write to ``out`` (a slow earlier response is dropped)
    async function call(path, body) {
      const mine = ++seq;
      out.replaceChildren(); Q.loading(out, "Working…");
      try { const r = await api(path, body); if (mine !== seq) return; out.replaceChildren(); show(r); for (const n of r.notes || []) h("p", "hint", out, n); }
      catch (e) { if (mine !== seq) return; out.replaceChildren(); h("div", "banner err", out, e.message || String(e)); }
    }
    function run() {
      let body; try { body = tool.body(vals[tool.id]); } catch (e) { out.replaceChildren(); h("div", "banner err", out, e.message); return; }
      call("/api/datacontracts/" + tool.route, body);
    }
    function controls() { call("/api/datacontracts/controls"); }
    function table(rows, host) {
      if (!Array.isArray(rows) || !rows.length || typeof rows[0] !== "object") return;
      const cols = Object.keys(rows[0]).slice(0, 12);
      const wrap = h("div", "card", host); wrap.style.overflowX = "auto"; wrap.style.maxWidth = "100%";
      Q.simpleTable(wrap, cols.map((c) => ({ label: c, num: typeof rows[0][c] === "number", get: (r) => (r[c] === null || r[c] === undefined ? "n/a" : typeof r[c] === "number" ? String(Math.round(r[c] * 1e8) / 1e8) : typeof r[c] === "object" ? JSON.stringify(r[c]) : String(r[c])) })), rows);
    }
    function show(d) {
      if (d.passed === true) h("div", "banner ok", out, "Passed: no defect of this kind found.");
      else if (d.passed === false) h("div", "banner err", out, `Defect found: ${d.n_findings} finding(s).`);
      if (d.valid === true) h("div", "banner ok", out, `${d.contract} is valid.`);
      if (d.all_caught_as_designed !== undefined) h("div", "banner " + (d.all_caught_as_designed ? "ok" : "err"), out, `Planted defects caught ${d.planted_caught}/${d.planted}; clean controls passed ${d.clean_passed}/${d.clean}.`);
      const val = d.valuation;
      if (val) { h("div", "banner " + (val.reconciliation.ok ? "ok" : "err"), out, `Value in ${val.base_currency}: ${Math.round(val.total * 100) / 100}; reconciles: ${val.reconciliation.ok}` + (val.any_stale ? "; a stale rate was carried forward" : "")); table(val.parts, out); }
      for (const k of ["rows", "findings", "differences", "forecasts", "checks", "sessions_first_10", "values_as_known"]) table(d[k], out);
      const kv = h("div", "card", out), ul = h("ul", "", kv); kv.style.maxWidth = "100%"; kv.style.minWidth = "0"; kv.style.boxSizing = "border-box"; ul.style.cssText = "max-width:100%;min-width:0;padding-left:1.1em;overflow-wrap:anywhere;word-break:break-word;white-space:pre-wrap";
      const META = ["kind", "source", "sources", "warnings", "notes", "as_of", "provenance", "rows", "findings", "differences", "forecasts", "checks", "sessions_first_10", "values_as_known", "valuation"];
      for (const [k, v] of Object.entries(d)) { if (META.includes(k)) continue; h("li", "", ul, `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`); }
    }
    render();
  };
})();
