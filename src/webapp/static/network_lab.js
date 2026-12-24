/* Network statistical-arbitrage card (MASTER_SPEC section 7). Mounted on the Signals page by signals.js (``Q.networkLab(root)``).

   Every number comes from /api/network/* (src/network/*.py through src/webapp/network_api.py). The card builds point-in-time factor residuals, residual / partial-correlation / lead-lag / cointegration networks,
   measures how stable they are over time, turns them into relative-value, centrality and contagion scores, compares network strategies with linear-factor, PCA-residual, pairs and non-graph ML benchmarks
   through the platform backtest, recovers planted networks from simulations, shows graph neural layers on a simulated task, and audits every construction for look-ahead.
   Each result says where its data came from (SIMULATED / platform / yours) and what it assumes. Nothing here is a claim of alpha: a simulated result shows recovery of a planted structure, a historical
   backtest is a historical backtest, and an edge is an association, not a cause. */
(() => {
  "use strict";
  const Q = window.QL, { h, api, css } = Q, C = Q.C;
  const num = (v, d = 3) => (v === null || v === undefined || !isFinite(v) ? "n/a" : Q.num(v, d));
  const pct = (v) => (v === null || v === undefined || !isFinite(v) ? "n/a" : (100 * v).toFixed(1) + "%");
  const iv = (o) => (o && o.lower !== null && o.lower !== undefined ? `${num(o.mean, 3)} [${num(o.lower, 3)}, ${num(o.upper, 3)}]` : o ? num(o.mean, 3) : "n/a");
  const SCEN = [["network", "Planted network, no predictability (null world)"], ["spillover", "Planted network + neighbour spillover"], ["reversion", "Planted network + graph mean reversion"], ["leadlag", "Planted lead-lag links"], ["cointegration", "Planted cointegrated pairs"]];
  const GRAPHS = [["partial_ols", "Partial correlation (OLS, exact t tests, FDR)"], ["correlation", "Correlation (Fisher z, FDR)"], ["partial_lw", "Partial correlation (Ledoit-Wolf)"], ["glasso", "Graphical lasso"], ["glasso_stable", "Graphical lasso with stability selection"]];
  const RES = [["ts", "Time-series factor model (market, leave-one-out)"], ["pca", "PCA residuals (rank deficient: use glasso)"], ["cs", "Cross-sectional on rolling betas"], ["none", "None: data are already residuals"]];

  // field: [key, label, kind, default, options|null, help]
  const SRC_FIELDS = (scen) => [["source", "Data", "select", "simulated", [["simulated", "Simulated (synthetic, known truth)"], ["platform", "Platform daily ETF prices (historical)"], ["user", "My own returns (pasted)"]], ""],
    ["scenario", "Simulated world", "select", scen, SCEN, "What is planted in the simulation"], ["n_obs", "Days", "number", scen === "leadlag" || scen === "cointegration" ? "900" : "1200", null, ""], ["n_assets", "Assets", "number", scen === "cointegration" ? "10" : "16", null, ""],
    ["kappa", "Strength of the planted effect (blank = world default)", "number", "", null, "Spillover / reversion coefficient"], ["seed", "Seed", "number", "0", null, ""],
    ["factor_set", "Factors of the time-series model", "select", "market", [["market", "Market only (equal-weight, leave-one-out)"], ["true", "The TRUE simulated factors (an oracle)"]], "On platform data the factors are always the market or the tickers named below"],
    ["text", "Returns: one row per date (oldest first), numbers separated by commas or spaces", "area", "", null, ""], ["tickers", "Platform tickers (blank = all)", "text", "", null, ""], ["factor_tickers", "Platform factor tickers (removed from the test assets)", "text", "", null, ""], ["rows", "Platform rows", "number", "2500", null, ""]];
  const RES_FIELDS = (model) => [["residual_model", "Residual model", "select", model, RES, ""], ["ts_window", "Residual window (days)", "number", "252", null, "Betas / loadings come from this many days BEFORE each block"], ["ts_step", "Refit every (days)", "number", "21", null, ""],
    ["pca_k", "PCA components (number, bai_ng or mp)", "text", "3", null, ""]];
  const TABS = {
    residuals: { label: "Residuals", path: "residuals", scen: "network", fields: [...RES_FIELDS("ts"), ["estimator", "Beta estimator", "select", "ols", [["ols", "OLS"], ["ridge", "Ridge"], ["shrink", "Shrink to cross-sectional mean"], ["vasicek", "Vasicek (Bayesian)"]], "Shrinkage cannot be combined with the leave-one-out market"], ["audit", "Run the point-in-time audit", "check", true, null, ""]] },
    graph: { label: "Network at a date", path: "graph", scen: "network", fields: [["type", "Network", "select", "partial_ols", GRAPHS, ""], ["window", "Window (days)", "number", "150", null, ""], ["as_of", "As of (row number or date; blank = last)", "text", "", null, ""], ["q", "FDR level q", "number", "0.05", null, ""], ["fdr", "FDR rule", "select", "bh", [["bh", "Benjamini-Hochberg"], ["by", "Benjamini-Yekutieli (any dependence)"]], ""], ["min_abs", "Minimum |correlation|", "number", "0.05", null, ""], ["alpha", "Glasso penalty (blank = default)", "number", "", null, ""], ...RES_FIELDS("ts")] },
    dynamic: { label: "Over time", path: "dynamic", scen: "network", fields: [["type", "Network", "select", "partial_ols", [...GRAPHS.filter((g) => g[0] !== "glasso_stable"), ["tvgl_filtered", "Time-varying graphical lasso (filtered, point in time)"]], ""], ["window", "Window (days)", "number", "150", null, ""], ["step", "New graph every (days)", "number", "20", null, ""], ["block", "TVGL block (days)", "number", "60", null, ""], ["lam", "TVGL sparsity", "number", "0.08", null, ""], ["beta", "TVGL temporal fusion", "number", "0.3", null, "0 = independent graphs per block"], ["bootstrap", "Block-bootstrap the last window", "check", false, null, ""], ...RES_FIELDS("ts")] },
    leadlag: { label: "Lead-lag", path: "leadlag", scen: "leadlag", fields: [["method", "Method", "select", "lagged_correlation", [["lagged_correlation", "Lagged cross-correlation"], ["granger", "Pairwise Granger F test"]], ""], ["max_lag", "Largest lag (days)", "number", "3", null, ""], ["p", "Granger lags", "number", "1", null, ""], ["q", "FDR level q", "number", "0.05", null, ""], ["fdr", "FDR rule", "select", "by", [["by", "Benjamini-Yekutieli"], ["bh", "Benjamini-Hochberg"]], ""], ...RES_FIELDS("none")] },
    asynchronous: { label: "Asynchronous ticks", path: "asynchronous", scen: "network", noSource: true, fields: [["theta", "Planted lead of X over Y (time units)", "number", "0.04", null, ""], ["rho", "True correlation", "number", "0.6", null, ""], ["n_ticks", "Ticks per series", "number", "1500", null, ""], ["n_rep", "Replications", "number", "15", null, ""], ["seed", "Seed", "number", "0", null, ""]] },
    cointegration: { label: "Cointegration", path: "cointegration", scen: "cointegration", fields: [["window", "Window (days)", "number", "300", null, ""], ["q", "FDR level q", "number", "0.05", null, ""], ["fdr", "FDR rule", "select", "bh", [["bh", "Benjamini-Hochberg"], ["by", "Benjamini-Yekutieli"]], ""], ["johansen", "Johansen confirmation of each pair", "check", true, null, ""], ["as_of", "As of (blank = last)", "text", "", null, ""], ...RES_FIELDS("none")] },
    signals: { label: "Signals", path: "signals", scen: "spillover", fields: [["type", "Network", "select", "partial_ols", [["partial_ols", "Partial correlation (OLS)"], ["partial_lw", "Partial correlation (Ledoit-Wolf)"], ["glasso", "Graphical lasso"], ["correlation", "Correlation"]], ""], ["window", "Graph window", "number", "120", null, ""], ["horizon", "State horizon (days)", "number", "5", null, ""], ["lam", "Laplacian smoothing lambda", "number", "1", null, ""], ["contagion_alpha", "Contagion decay", "number", "0.5", null, ""], ["hops", "Contagion hops", "number", "3", null, ""], ["asset", "Asset for the history chart", "text", "", null, ""], ["history", "History (days)", "number", "250", null, ""], ...RES_FIELDS("ts")] },
    compare: { label: "Compare strategies", path: "compare", scen: "spillover", fields: [["strategies", "Strategies", "multi", "", null, "Benchmarks and network candidates"], ["network_residuals", "Residuals the networks are built on", "select", "pca", [["pca", "PCA"], ["ts", "Time-series factor model"]], "With the 'ts' model the factor choice matters: see the finding in the documentation"], ["cost_bps", "Cost (bp per unit of turnover)", "number", "5", null, ""], ["signal_lag", "Execution lag (days)", "select", "1", [["1", "1: trade the close after the signal (platform default)"], ["0", "0: trade the signal's own close"], ["2", "2"]], ""], ["window", "Graph window", "number", "120", null, ""], ["step", "Graph refit (days)", "number", "5", null, ""], ["horizon", "State horizon", "number", "5", null, ""], ["n_boot", "Bootstrap draws", "number", "300", null, ""], ["include_gbm", "Add the boosted-tree ML benchmark (slower)", "check", false, null, ""]] },
    recovery: { label: "Planted-truth recovery", path: "recovery", scen: "network", noSource: true, fields: [["kind", "What is planted", "select", "partial", [["partial", "Partial-correlation network"], ["leadlag", "Lead-lag links"], ["cointegration", "Cointegrated pairs"]], ""], ["method", "Method (partial networks)", "select", "ols", [["ols", "OLS + FDR"], ["correlation", "Marginal correlation (for contrast)"], ["ledoit_wolf", "Ledoit-Wolf"], ["glasso", "Graphical lasso"], ["glasso_stable", "Glasso + stability selection"]], ""], ["n_obs", "Days", "number", "800", null, ""], ["n_assets", "Assets", "number", "12", null, ""], ["density", "Planted edge density", "number", "0.2", null, ""], ["strength", "Planted strength", "number", "0.6", null, ""], ["tails", "Tails", "select", "gaussian", [["gaussian", "Gaussian"], ["student", "Student t"]], ""], ["n_rep", "Replications", "number", "10", null, ""], ["seed", "Seed", "number", "0", null, ""]] },
    similarity: { label: "Sector, fundamentals, supply chain", path: "similarity", scen: "network", noSource: true, fields: [["kind", "Network", "select", "labels", [["labels", "Sector / industry / group labels"], ["fundamental", "Fundamental similarity"], ["supply_chain", "Supply chain"]], ""], ["source", "Labels from", "select", "platform", [["platform", "Platform ETF groups and asset classes"], ["user", "My labels (JSON)"], ["simulated", "Simulated fundamentals (fundamental similarity)"]], ""], ["levels", "My labels: {\"level\": {\"asset\": \"label\"}}, finest first", "area", "", null, ""], ["table", "My fundamentals: {\"asset\": {\"metric\": value}}", "area", "", null, ""], ["relations", "My supply-chain relations: [{\"source\", \"target\", \"disclosed_at\", \"weight\"}]", "area", "", null, ""], ["k", "Nearest neighbours", "number", "4", null, ""], ["n_assets", "Simulated assets", "number", "30", null, ""]] },
    gnn: { label: "Graph neural networks", path: "gnn", scen: "network", noSource: true, fields: [["n_dates", "Dates", "number", "600", null, ""], ["n_assets", "Assets", "number", "14", null, ""], ["epochs", "Epochs", "number", "80", null, ""], ["hidden", "Hidden units", "number", "16", null, ""], ["noise", "Noise", "number", "0.5", null, ""], ["seed", "Seed", "number", "0", null, ""], ["research_mode", "Research mode", "select", "formal", [["formal", "Formal: benchmarked inline (default)"], ["exploratory", "Exploratory: UNVALIDATED output"]], "A neural model needs its task benchmark (baselines run on the same data). Exploratory is an explicit opt-in; its output is labelled unvalidated and is not promotion-eligible."]] },
    audit: { label: "Point-in-time audit", path: "audit", scen: "network", fields: [["construction", "Construction", "select", "relative_value", [["residuals", "Factor residuals"], ["correlation_graph", "Correlation graphs"], ["partial_graph", "Partial-correlation graphs"], ["relative_value", "Relative-value scores"], ["ou_scores", "Ornstein-Uhlenbeck scores"], ["leadlag_forecast", "Lead-lag forecasts"], ["strategy_scores", "Strategy scores (benchmarks and networks)"]], ""], ["cut", "Cut at this share of the sample", "number", "0.7", null, ""], ["window", "Graph window", "number", "100", null, ""], ["ts_window", "Residual window", "number", "126", null, ""]] },
  };
  const ORDER = ["residuals", "graph", "dynamic", "leadlag", "asynchronous", "cointegration", "signals", "compare", "recovery", "similarity", "gnn", "audit"];
  const S = { tab: "residuals", cat: null, catError: "", results: {}, errors: {}, vals: {}, strat: null };

  Q.networkLab = (lab) => {
    const host = lab && lab.parentElement;                                                       // the Signals page's root is a two-column grid with a sticky setup panel: the card goes below it, in the page section
    if (!host || host.querySelector("[data-role=net-card]")) return;
    const card = h("div", "card", host); card.dataset.role = "net-card"; card.style.marginTop = "20px";
    h("h3", "", card, "Residual network statistical arbitrage");
    h("p", "note", card, "Point-in-time factor residuals, the networks of their dependence (correlation, partial correlation, lead-lag, cointegration), how stable those networks are, the scores they give, and a comparison with linear-factor, PCA-residual, pairs and non-graph ML "
      + "benchmarks through the platform's backtest. Every graph at a date uses only information up to that date; the audit tab proves it by rewriting the future. Simulated results are labelled synthetic and show recovery of a planted structure, not performance on markets; an edge is an association, not a cause.");
    const tabs = h("div", "tabsmall", card); tabs.setAttribute("role", "tablist"); tabs.setAttribute("aria-label", "Network research views");
    const body = h("div", "stack", card); body.dataset.role = "net-body";
    const draw = () => {
      tabs.replaceChildren();
      for (const k of ORDER) { const b = h("button", "", tabs, TABS[k].label); b.type = "button"; b.dataset.tab = k; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", String(S.tab === k)); b.addEventListener("click", () => { S.tab = k; draw(); }); }
      body.replaceChildren();
      if (S.catError) { h("div", "banner err", body, S.catError); return; }
      if (!S.cat) { Q.loading ? Q.loading(body, "Loading the network tools…") : h("p", "hint", body, "Loading the network tools…"); return; }
      form(body, draw);
      const res = h("div", "stack", body); res.dataset.role = "net-results"; res.setAttribute("aria-live", "polite");
      if (S.errors[S.tab]) h("div", "banner err", res, S.errors[S.tab]);
      else if (S.results[S.tab]) { SHOW[S.tab](res, S.results[S.tab]); Q.benchmarkBadge(res, S.results[S.tab]); }
      else h("p", "hint", res, "Nothing run yet: choose the data and press Run.");
    };
    if (!S.cat && !S.catError) api("/api/network/catalog").then((c) => { S.cat = c; S.strat = new Set(["linear_factor", "pca_residual", "pairs", "ml_ridge", "net_partial_neighbour", "net_partial_conditional", "net_spillover", "net_leadlag"]); draw(); }, (e) => { S.catError = "The network service is not available: " + e.message + " (restart the app if it was just updated)."; draw(); });
    draw();
  };

  // ------------------------------------------------------------------------------------------------------------------------ form
  const val = (tab, key, def) => { const v = (S.vals[tab] = S.vals[tab] || {}); if (!(key in v)) v[key] = def; return v; };
  function control(parent, tab, f) {
    const [key, label, kind, def, opts, help] = f, v = val(tab, key, def), l = h("label", "f" + (kind === "area" || kind === "multi" ? " wide" : ""), parent, label); if (help) l.title = help;
    if (kind === "select") { const s = h("select", "", l); s.dataset.key = key; for (const [o, t] of opts) { const op = h("option", "", s, t); op.value = o; if (String(v[key]) === String(o)) op.selected = true; } s.addEventListener("change", () => { v[key] = s.value; if (key === "source" || key === "residual_model" || key === "kind") draw2(); }); return; }
    if (kind === "check") { const i = h("input", "", l); i.type = "checkbox"; i.dataset.key = key; i.checked = !!v[key]; i.addEventListener("change", () => { v[key] = i.checked; }); return; }
    if (kind === "area") { const t = h("textarea", "", l); t.dataset.key = key; t.rows = 3; t.value = v[key]; t.addEventListener("input", () => { v[key] = t.value; }); return; }
    if (kind === "multi") { const box = h("div", "chips", l); box.dataset.key = key; for (const s of S.cat.strategies) { const lab = h("label", "inline", box), cb = h("input", "", lab); cb.type = "checkbox"; cb.value = s.name; cb.checked = S.strat.has(s.name); cb.addEventListener("change", () => { if (cb.checked) S.strat.add(s.name); else S.strat.delete(s.name); }); lab.appendChild(document.createTextNode(" " + s.label + (s.family === "network" ? " *" : ""))); } return; }
    const i = h("input", "", l); i.dataset.key = key; i.type = kind === "number" ? "number" : "text"; if (kind === "number") i.step = "any"; i.value = v[key]; i.addEventListener("input", () => { v[key] = i.value; });
  }
  let draw2 = () => {};
  function form(parent, redraw) {
    draw2 = redraw;
    const t = TABS[S.tab], f = h("div", "stack", parent), row = h("div", "params", f); f.dataset.role = "net-form";
    const fields = [...(t.noSource ? [] : SRC_FIELDS(t.scen)), ...t.fields];
    const src = (S.vals[S.tab] || {}).source || "simulated", model = (S.vals[S.tab] || {}).residual_model;
    for (const fd of fields) {
      const k = fd[0];
      if (!t.noSource) {
        const sim = src === "simulated", plat = src === "platform";
        if (["scenario", "n_obs", "n_assets", "kappa", "seed", "factor_set"].includes(k) && !sim) continue;
        if (["tickers", "factor_tickers", "rows"].includes(k) && !plat) continue;
        if (k === "text" && src !== "user") continue;
      }
      if (S.tab === "similarity" && k === "source" && false) continue;
      if (S.tab === "similarity") { const kind = (S.vals.similarity || {}).kind || "labels"; if (["levels"].includes(k) && !(kind === "labels" && (S.vals.similarity || {}).source === "user")) continue; if (k === "table" && !(kind === "fundamental" && (S.vals.similarity || {}).source === "user")) continue; if (k === "relations" && kind !== "supply_chain") continue; if (["k", "n_assets"].includes(k) && kind !== "fundamental") continue; if (k === "source" && kind === "supply_chain") continue; }
      if (k === "pca_k" && model && model !== "pca") continue;
      if (k === "estimator" && model && model !== "ts") continue;
      control(row, S.tab, fd);
    }
    if (S.tab === "residuals" || S.tab === "compare") h("p", "hint", f, S.tab === "compare" ? "* network candidates. Strategies are scored on information up to each date and run through the platform backtest (dollar neutral, unit gross, linear costs)." : "Betas use only rows before each block; the audit rewrites the future to prove it.");
    const run = h("button", "btn primary", f, "Run"); run.type = "button"; run.dataset.role = "net-run"; const status = h("span", "hint", f, ""); status.dataset.role = "net-status";
    run.addEventListener("click", async () => {
      S.errors[S.tab] = null; status.textContent = "Computing…"; run.disabled = true;
      try {
        let r = await api("/api/network/" + t.path, request(t, fields));
        if (r && r.job) { status.textContent = "This is a longer request: running it as a background job…"; r = await Q.waitJob(r.job, (v) => { status.textContent = `${v.message || "running"} (${Math.round(v.elapsed || 0)} s)`; }, 1000); }      // the server answers a long request with a job to poll
        S.results[S.tab] = r;
      } catch (e) { S.errors[S.tab] = e.message; S.results[S.tab] = null; }
      redraw();
    });
  }
  function request(t, fields) {
    const v = S.vals[S.tab] || {}, body = {}, src = v.source || "simulated";
    for (const [key, , kind, def] of fields) {
      let x = key in v ? v[key] : def;
      if (!t.noSource) { if (["scenario", "n_obs", "n_assets", "kappa", "seed", "factor_set"].includes(key) && src !== "simulated") continue; if (["tickers", "factor_tickers", "rows"].includes(key) && src !== "platform") continue; }
      if (key === "text") continue;
      if (kind === "multi") { if (!S.strat.size) throw new Error("Choose at least one strategy"); body.strategies = [...S.strat]; continue; }
      if (kind === "check") { body[key] = !!x; continue; }
      if (x === "" || x === undefined) continue;
      if (key === "tickers" || key === "factor_tickers") { const a = String(x).split(/[\s,;]+/).filter(Boolean); if (a.length) body[key] = a; continue; }
      if (key === "pca_k") { body[key] = /^\d+$/.test(String(x).trim()) ? Number(x) : String(x).trim(); continue; }
      if (key === "as_of") { body[key] = /^-?\d+$/.test(String(x).trim()) ? Number(x) : String(x).trim(); continue; }
      if (["levels", "table", "relations"].includes(key)) { try { body[key] = JSON.parse(x); } catch (e) { throw new Error(`${key} is not valid JSON`); } continue; }
      if (kind === "number" || ["signal_lag"].includes(key)) { const n = Number(x); if (!isFinite(n)) throw new Error(`${key} must be a number`); body[key] = n; continue; }
      body[key] = x;
    }
    if (S.tab === "similarity" && body.kind === "supply_chain" && !body.relations) delete body.relations;
    if (src === "user" && !t.noSource) { const rows = (S.vals[S.tab].text || "").split(/\n/).map((x) => x.trim()).filter(Boolean).map((ln) => ln.split(/[\s,;\t]+/).filter(Boolean).map(Number)); if (rows.length) body.returns = rows; }
    return body;
  }

  // ------------------------------------------------------------------------------------------------------------------------ shared drawing
  function provenance(out, r) {
    window.QL.declareOrigin(out, r);
    const label = { simulated: "SIMULATED (synthetic): a planted structure, not a market", platform: "Historical: the platform's bundled daily ETF prices", user_file: "Your data" }[r.source] || r.source;
    const p = h("p", "note", out, `${label}. ${r.source_description}.`); p.dataset.role = "net-source"; p.dataset.source = r.source;
    for (const w of r.warnings || []) { const b = h("div", "banner", out, w); b.dataset.role = "net-warning"; }
  }
  const foot = (out, r) => { for (const n of r.notes || []) h("p", "hint", out, n); };
  function drawGraph(parent, title, nodes, edges, opts = {}) {
    Q.chartCard(parent, title, opts.note || "Nodes on a circle; line width is the size of the association, blue positive and red negative" + (opts.directed ? "; arrows point from the leading asset to the lagging one" : "") + ". The Table view lists the edges.", {
      wide: true,
      draw: (b) => {
        b.replaceChildren();
        const W = Math.max(320, Math.min(720, b.getBoundingClientRect().width || 600)), R = W / 2 - 52, cx = W / 2, cy = W / 2 - 10, n = nodes.length, ns = "http://www.w3.org/2000/svg";
        const svg = document.createElementNS(ns, "svg"); svg.setAttribute("viewBox", `0 0 ${W} ${W - 20}`); svg.setAttribute("class", "chart netgraph"); svg.setAttribute("role", "img"); svg.setAttribute("aria-label", title); b.appendChild(svg);
        const pos = nodes.map((_, i) => [cx + R * Math.cos((2 * Math.PI * i) / n - Math.PI / 2), cy + R * Math.sin((2 * Math.PI * i) / n - Math.PI / 2)]), at = new Map(nodes.map((x, i) => [x, i]));
        const mx = Math.max(1e-9, ...edges.map((e) => Math.abs(e.weight)));
        const mk = (tag, attrs, text) => { const e = document.createElementNS(ns, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (text !== undefined) e.textContent = text; svg.appendChild(e); return e; };
        if (opts.directed) { const d = mk("defs", {}); const m = document.createElementNS(ns, "marker"); m.setAttribute("id", "netarrow"); m.setAttribute("viewBox", "0 0 8 8"); m.setAttribute("refX", "7"); m.setAttribute("refY", "4"); m.setAttribute("markerWidth", "6"); m.setAttribute("markerHeight", "6"); m.setAttribute("orient", "auto-start-reverse"); const p = document.createElementNS(ns, "path"); p.setAttribute("d", "M0,0 L8,4 L0,8 z"); p.setAttribute("fill", css("--muted") || "#667"); m.appendChild(p); d.appendChild(m); }
        for (const e of edges) {
          const a = at.get(e.source), c = at.get(e.target); if (a === undefined || c === undefined) continue;
          const l = mk("line", { x1: pos[a][0], y1: pos[a][1], x2: pos[c][0], y2: pos[c][1], stroke: e.weight >= 0 ? css("--s1") || "#2a6fdb" : css("--neg") || "#d33", "stroke-width": 0.8 + 3.2 * Math.abs(e.weight) / mx, opacity: 0.75 });
          if (opts.directed) l.setAttribute("marker-end", "url(#netarrow)");
          const t = document.createElementNS(ns, "title"); t.textContent = `${e.source} - ${e.target}: ${num(e.weight, 3)}`; l.appendChild(t);
        }
        nodes.forEach((x, i) => { mk("circle", { cx: pos[i][0], cy: pos[i][1], r: 5, fill: css("--text") || "#222" }); mk("text", { x: pos[i][0] + (pos[i][0] >= cx ? 8 : -8), y: pos[i][1] + 4, "text-anchor": pos[i][0] >= cx ? "start" : "end", "font-size": 11, fill: css("--text") || "#222" }, x); });
      },
      table: (b) => Q.simpleTable(b, [{ label: "From", get: (e) => e.source }, { label: "To", get: (e) => e.target }, ...(opts.directed ? [{ label: "Lag (days)", num: true, get: (e) => String(e.lag) }] : []), { label: "Association", num: true, get: (e) => num(e.weight, 3) }, { label: "p-value", num: true, get: (e) => (e.p_value === null || e.p_value === undefined ? "n/a" : num(e.p_value, 4)) }], edges),
    });
  }
  const matrixCard = (out, title, note, names, values) => Q.chartCard(out, title, note, {
    draw: (b) => C.matrix(b, { rows: names, cols: names, values, diverging: true, min: -1, max: 1, format: (v) => v.toFixed(2), label: title, cellHeight: Math.max(10, Math.min(22, Math.round(380 / names.length))) }),
    table: (b) => Q.simpleTable(b, [{ label: "", get: (i) => names[i] }, ...names.map((n, j) => ({ label: n, num: true, get: (i) => num(values[i][j], 2) }))], names.map((_, i) => i)) });
  const lineCard = (out, title, note, dates, series, fmt = (v) => num(v, 2)) => { const xs = dates.map((_, i) => i); return Q.chartCard(out, title, note, { wide: true, draw: (b) => C.line(b, { xs, xFormat: (v) => String(dates[Math.round(v)] || ""), series: series.map((s, k) => ({ name: s.name, color: css(`--s${(k % 6) + 1}`), dash: s.dash, values: s.values })), yFormat: fmt, height: 240, label: title }), table: (b) => Q.simpleTable(b, [{ label: "Date", get: (i) => String(dates[i]) }, ...series.map((s) => ({ label: s.name, num: true, get: (i) => num(s.values[i], 3) }))], xs.filter((i) => i % Math.max(1, Math.floor(xs.length / 60)) === 0)) }); };
  const recovery = (out, rec, title) => { if (!rec) return; const c = h("div", "card", out); c.dataset.role = "net-recovery"; h("h4", "", c, title || "Recovery against the planted truth (simulation)"); Q.simpleTable(c, [{ label: "Quantity", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => x[1] }], [["True edges", String(rec.n_true)], ["Found correctly (TP)", String(rec.tp)], ["False edges (FP)", String(rec.fp)], ["Missed (FN)", String(rec.fn)], ["Precision", num(rec.precision, 3)], ["Recall", num(rec.recall, 3)], ["F1", num(rec.f1, 3)], ["AUC of the edge score", num(rec.auc, 3)]]); };
  const centTable = (out, cen) => { const c = h("div", "card", out); c.dataset.role = "net-centrality"; h("h4", "", c, "Centrality (characteristics of the network, not forecasts)"); Q.simpleTable(c, [{ label: "Asset", get: (x) => x.asset }, { label: "Degree", num: true, get: (x) => num(x.degree, 0) }, { label: "Strength", num: true, get: (x) => num(x.strength, 3) }, { label: "Eigenvector", num: true, get: (x) => num(x.eigenvector, 3) }, { label: "PageRank", num: true, get: (x) => num(x.pagerank, 3) }], cen); };

  // ------------------------------------------------------------------------------------------------------------------------ results
  function showResiduals(out, r) {
    provenance(out, r);
    h("p", "hint", out, `Residual model: ${r.model}${r.details.estimator ? " (" + r.details.estimator + ")" : ""}; first residual on ${r.first_residual_date || "n/a"}; ${r.n_residual_rows} rows. On average the model removes ${pct(r.mean_variance_removed)} of each asset's variance; the mean absolute pairwise correlation falls from ${num(r.mean_abs_correlation_returns, 3)} to ${num(r.mean_abs_correlation_residuals, 3)}.`);
    if (r.pit_audit) { const b = h("div", "banner " + (r.pit_audit.passed ? "ok" : "err"), out, r.pit_audit.passed ? `Point-in-time audit passed: rewriting every row after ${r.pit_audit.cut} changed no residual on or before it (largest difference ${r.pit_audit.max_abs_diff.toExponential(1)}; ${r.pit_audit.n_compared} values compared).` : "Point-in-time audit FAILED: " + (r.pit_audit.reason || "")); b.dataset.role = "net-audit"; }
    Q.chartCard(out, "Share of variance removed by the factor model", "One minus the residual variance over the return variance, per asset (rows with a residual only).", { draw: (b) => C.hbars(b, { rows: r.assets.map((a) => ({ label: a, value: r.variance_removed[a] })), format: (v) => (100 * v).toFixed(0) + "%", label: "Variance removed" }), table: (b) => Q.simpleTable(b, [{ label: "Asset", get: (a) => a }, { label: "Share removed", num: true, get: (a) => pct(r.variance_removed[a]) }], r.assets) });
    const s = r.residual_tail; const keys = Object.keys(s.series);
    if (keys.length) lineCard(out, "Latest residual returns", "The last rows of the first assets' residual returns.", s.dates, keys.map((k) => ({ name: k, values: s.series[k] })), (v) => num(v, 4));
    if (r.latest_betas) { const bt = r.latest_betas, c = h("div", "card", out); c.dataset.role = "net-betas"; h("h4", "", c, "Betas in force at the last date"); Q.simpleTable(c, [{ label: "Asset", get: (i) => bt.rows[i] }, ...bt.columns.map((n, j) => ({ label: n, num: true, get: (i) => num(bt.values[i][j], 3) }))], bt.rows.map((_, i) => i)); }
    foot(out, r);
  }
  function showGraph(out, r) {
    provenance(out, r);
    h("p", "hint", out, `${r.method}: ${r.n_edges} edges among ${r.nodes.length} assets (density ${pct(r.density)}), window ${r.window_start} to ${r.window_end} (${r.n_obs} rows). Residuals: ${r.residuals.model}.`);
    drawGraph(out, "Network", r.nodes, r.edges);
    recovery(out, r.recovery);
    matrixCard(out, "Association matrix", "Correlation or partial correlation on the edges, zero elsewhere.", r.nodes, r.adjacency);
    centTable(out, r.centrality); foot(out, r);
  }
  function showDynamic(out, r) {
    provenance(out, r);
    h("p", "hint", out, `${r.n_graphs} graphs, one every step, each stamped with the date of the last row it used. Mean Jaccard similarity of consecutive graphs ${num(r.mean_jaccard, 3)} against ${num(r.mean_random_jaccard, 3)} for independent random graphs of the same density (excess ${num(r.excess_over_random, 3)}).`);
    lineCard(out, "Graph density over time", "Share of possible edges present.", r.dates, [{ name: "Density", values: r.density }], (v) => pct(v));
    lineCard(out, "Edge-set persistence", "Jaccard similarity of consecutive graphs (solid) against what two independent random graphs of the same density would give (dashed).", r.jaccard.dates, [{ name: "Jaccard", values: r.jaccard.values }, { name: "Random-graph expectation", dash: true, values: r.jaccard.random_expectation }]);
    lineCard(out, "Spectral stability", "Overlap of the three leading eigenvector subspaces of consecutive graphs (1 = identical) and the spectral radius.", r.spectral.dates, [{ name: "Subspace overlap", values: r.spectral.overlap }, { name: "Spectral radius", dash: true, values: r.spectral.spectral_radius }]);
    const c = h("div", "card", out); c.dataset.role = "net-persistence"; h("h4", "", c, "Most persistent edges");
    Q.simpleTable(c, [{ label: "Edge", get: (e) => `${e.source} - ${e.target}` }, { label: "Share of graphs containing it", num: true, get: (e) => pct(e.frequency) }], r.top_persistent_edges);
    h("p", "hint", c, `Edges ever present: ${r.persistence.n_edges_ever}; always present: ${r.persistence.n_edges_always}; share present in more than half the graphs: ${pct(r.persistence.share_edges_in_over_half)}. Break flags (${r.break_rule}): ${r.break_dates.length ? r.break_dates.join(", ") : "none"}.`);
    if (r.bootstrap) h("p", "hint", c, `Block bootstrap of the last window (${r.bootstrap.n_boot_used} resamples): the edges found in the window are re-selected ${pct(r.bootstrap.mean_frequency_of_base_edges)} of the time on average; ${pct(r.bootstrap["share_base_edges_above_0.8"])} of them in at least 80% of resamples.`);
    if (r.recovery_of_last_graph) recovery(out, r.recovery_of_last_graph, "Last graph against the planted network");
    foot(out, r);
  }
  function showLeadlag(out, r) {
    provenance(out, r);
    h("p", "hint", out, `${r.method}: ${r.n_edges} directed edges among ${r.nodes.length} assets (${r.n_obs} rows). An arrow from i to j says the past of i helps to predict j; a common driver gives the same arrow.`);
    drawGraph(out, "Lead-lag network", r.nodes, r.edges, { directed: true });
    recovery(out, r.recovery);
    const c = h("div", "card", out); c.dataset.role = "net-leaders"; h("h4", "", c, "Leaders and laggers (out-strength minus in-strength)");
    Q.simpleTable(c, [{ label: "Asset", get: (x) => x[0] }, { label: "Score", num: true, get: (x) => num(x[1], 3) }], Object.entries(r.leader_score).sort((a, b) => b[1] - a[1]));
    foot(out, r);
  }
  function showAsync(out, r) {
    provenance(out, r);
    const t = r.truth;
    const c = h("div", "card", out); c.dataset.role = "net-async";
    Q.simpleTable(c, [{ label: "Estimator", get: (x) => x[0] }, { label: `Mean over ${r.n_rep} runs (true ${t.covariance})`, num: true, get: (x) => x[1] }, { label: "Sd", num: true, get: (x) => x[2] }],
      [["Hayashi-Yoshida (no synchronisation)", num(r.hayashi_yoshida.mean, 4), num(r.hayashi_yoshida.sd, 4)], ["Previous-tick sampling on a fine grid", num(r.previous_tick.mean, 4), num(r.previous_tick.sd, 4)]]);
    h("p", "hint", c, `Lead-lag estimate (true ${t.lead_lag}): mean ${num(r.lead_lag.mean, 4)}; within 0.011 of the truth in ${pct(r.lead_lag["share_within_0.011"])} of runs.`);
    lineCard(out, "Lead-lag contrast over shifts", "Normalised Hayashi-Yoshida covariation of X and Y after moving Y's clock by each shift; its peak is the lead-lag estimate.", r.contrast.shifts.map((s) => s.toFixed(3)), [{ name: "|contrast|", values: r.contrast.values }]);
    foot(out, r);
  }
  function showCoint(out, r) {
    provenance(out, r);
    h("p", "hint", out, `${r.n_edges} cointegrated pairs of ${r.n_pairs_tested} tested (window ${r.window_start} to ${r.window_end}). Engle-Granger critical values here: 1% ${num(r.engle_granger_critical_values["1%"], 2)}, 5% ${num(r.engle_granger_critical_values["5%"], 2)}, 10% ${num(r.engle_granger_critical_values["10%"], 2)}.`);
    const c = h("div", "card", out); c.dataset.role = "net-coint-table"; h("h4", "", c, "Cointegrated pairs");
    Q.simpleTable(c, [{ label: "Pair", get: (e) => `${e.source} - ${e.target}` }, { label: "Dependent", get: (e) => e.dependent }, { label: "p (x2 orientations)", num: true, get: (e) => num(e.p_value, 4) }, { label: "Hedge ratio", num: true, get: (e) => num(e.hedge, 3) }, { label: "Half-life (days)", num: true, get: (e) => num(e.half_life, 1) },
      { label: "Johansen rank (95%)", num: true, get: (e) => (e.johansen_rank_95 === undefined ? "n/a" : String(e.johansen_rank_95)) }], r.edges);
    recovery(out, r.recovery); foot(out, r);
  }
  function showSignals(out, r) {
    provenance(out, r);
    h("p", "hint", out, `As of ${r.as_of}. ${r.convention}. Graph density ${pct(r.graph_density)}.`);
    const c = h("div", "card", out); c.dataset.role = "net-signal-table"; h("h4", "", c, "Scores on the last date");
    Q.simpleTable(c, [{ label: "Asset", get: (x) => x.asset }, { label: "State (z)", num: true, get: (x) => num(x.state, 2) }, ...r.modes.map((m) => ({ label: "Score: " + m, num: true, get: (x) => num(x["score_" + m], 2) })), { label: "OU s-score", num: true, get: (x) => num(x.ou_s_score, 2) }, { label: "OU half-life", num: true, get: (x) => num(x.ou_half_life, 1) },
      { label: "Contagion", num: true, get: (x) => num(x.contagion, 2) }, { label: "Strength", num: true, get: (x) => num(x.strength, 2) }, { label: "PageRank", num: true, get: (x) => num(x.pagerank, 3) }], r.table);
    lineCard(out, `${r.asset}: state and scores`, "The asset's drift from its factor-implied path (state) and what the network says it should do (score > 0: expected to rise).", r.history.dates, [{ name: "State", values: r.history.state }, ...r.modes.map((m) => ({ name: m, values: r.history["score_" + m] }))]);
    foot(out, r);
  }
  function showCompare(out, r) {
    provenance(out, r);
    for (const v of r.verdict || []) { const p = h("p", "note", out, v); p.dataset.role = "net-verdict"; }
    h("p", "hint", out, r.execution + ".");
    const rows = r.rows, c = h("div", "card", out); c.dataset.role = "net-compare-table"; h("h4", "", c, "Benchmarks and network candidates after costs");
    Q.simpleTable(c, [{ label: "Strategy", get: (x) => x.label }, { label: "Family", get: (x) => x.family }, { label: "Net Sharpe", num: true, get: (x) => num(x.net_sharpe, 2) }, { label: "Gross Sharpe", num: true, get: (x) => num(x.gross_sharpe, 2) }, { label: "Net Sharpe, lag 0", num: true, get: (x) => num(x.net_sharpe_lag0, 2) },
      { label: "Turnover (per year)", num: true, get: (x) => num(x.annual_turnover, 0) }, { label: "Cost drag (per year)", num: true, get: (x) => pct(x.cost_drag_ann) }, { label: "Rank IC [t]", num: true, get: (x) => `${num(x.ic, 3)} [${num(x.ic_t, 1)}]` }, { label: "Max drawdown", num: true, get: (x) => pct(x.max_drawdown) },
      { label: "Alpha vs benchmarks (ann., t)", num: true, get: (x) => (x.alpha_vs_benchmarks === null || x.alpha_vs_benchmarks === undefined ? "" : `${pct(x.alpha_vs_benchmarks)} (${num(x.alpha_t, 1)})`), title: "Network streams regressed on the four benchmark streams, Newey-West standard errors" },
      { label: "Book beta |.|", num: true, get: (x) => num(x.mean_abs_book_beta, 3) }, { label: "Capacity", num: true, get: (x) => (typeof x.capacity === "number" ? "$" + Q.num(x.capacity, 0) : String(x.capacity)) }], rows);
    h("p", "hint", c, "Capacity: " + (rows[0] && rows[0].capacity_note));
    const cv = r.curves; Q.chartCard(out, "Cumulative net return", "Growth of 1 in each strategy's net return stream (dollar neutral, unit gross). Past performance of a configuration chosen here is not evidence of skill.", { wide: true,
      draw: (b) => C.line(b, { xs: cv.dates.map((_, i) => i), xFormat: (v) => String(cv.dates[Math.round(v)] || ""), series: Object.keys(cv.series).map((k, i) => ({ name: k, color: css(`--s${(i % 6) + 1}`), dash: i >= 6, values: cv.series[k] })), yFormat: (v) => num(v, 2), height: 280, label: "Cumulative net return" }),
      table: (b) => Q.simpleTable(b, [{ label: "Date", get: (i) => cv.dates[i] }, ...Object.keys(cv.series).map((k) => ({ label: k, num: true, get: (i) => num(cv.series[k][i], 3) }))], cv.dates.map((_, i) => i).filter((i) => i % Math.max(1, Math.floor(cv.dates.length / 40)) === 0)) });
    const ev = r.evidence; if (ev) { const e = h("div", "card", out); e.dataset.role = "net-evidence"; h("h4", "", e, "Evidence over all candidates (selection accounted for)");
      Q.simpleTable(e, [{ label: "Strategy", get: (x) => x.name }, { label: "Mean daily net return", num: true, get: (x) => num(x.mean, 5) }, { label: "HAC t", num: true, get: (x) => num(x.hac_t, 2) }, { label: "log10 e-value", num: true, get: (x) => num(x.log10_e, 2) }, { label: "e-BH rejects", get: (x) => (x.e_bh_rejected ? "yes" : "no") }, { label: "BH rejects", get: (x) => (x.bh_rejected ? "yes" : "no") }], ev.rows);
      const fs = ev.fixed_sample; h("p", "hint", e, `White reality check p = ${num(fs.white_reality_check && fs.white_reality_check.p_value, 3)}; Hansen SPA p = ${num(fs.hansen_spa && fs.hansen_spa.p_value, 3)}; ${ev.n_aligned_obs} aligned days. ` + (ev.notes || []).join(" ")); }
    foot(out, r);
  }
  function showRecovery(out, r) {
    provenance(out, r);
    h("p", "hint", out, `${r.what}: ${r.n_rep} replications.`);
    const c = h("div", "card", out); c.dataset.role = "net-recovery";
    Q.simpleTable(c, [{ label: "Metric", get: (x) => x[0] }, { label: "Mean over replications [95% t-interval]", num: true, get: (x) => x[1] }], [["Precision", iv(r.precision)], ["Recall", iv(r.recall)], ["F1", iv(r.f1)], ["AUC of the edge score", iv(r.auc)],
      ["Pooled precision [Wilson]", `${num(r.pooled_precision.value, 3)} [${num(r.pooled_precision.wilson[0], 3)}, ${num(r.pooled_precision.wilson[1], 3)}]`], ["Pooled recall [Wilson]", `${num(r.pooled_recall.value, 3)} [${num(r.pooled_recall.wilson[0], 3)}, ${num(r.pooled_recall.wilson[1], 3)}]`]]);
    foot(out, r);
  }
  function showSimilarity(out, r) {
    provenance(out, r);
    if (r.blocked) { const b = h("div", "banner", out, "BLOCKED: " + r.requirement); b.dataset.role = "net-blocked"; b.dataset.status = "blocked"; foot(out, r); return; }                // BLOCKED is not an application error (the data are missing), so it is not drawn with the error class
    h("p", "hint", out, `${r.kind}: ${r.n_edges} edges among ${r.nodes.length} assets (density ${pct(r.density)}).` + (r.planted_cluster_precision !== undefined ? ` Share of edges inside a planted cluster: ${pct(r.planted_cluster_precision)}.` : "") + (r.labels ? " Labels: " + r.labels + "." : ""));
    drawGraph(out, "Network", r.nodes, r.edges);
    centTable(out, r.centrality); foot(out, r);
  }
  function showGnn(out, r) {
    provenance(out, r);
    h("p", "hint", out, `${r.task}. Mechanism: ${r.mechanism}. Test dates: ${r.n_test_dates}.`);
    const c = h("div", "card", out); c.dataset.role = "net-gnn-table"; Q.simpleTable(c, [{ label: "Model", get: (x) => x.model }, { label: "Test R2", num: true, get: (x) => num(x.test_r2, 3) }, { label: "Final training loss", num: true, get: (x) => num(x.final_train_loss, 3) }], r.rows);
    const n = Math.min(...r.rows.map((x) => x.loss_curve.length)); lineCard(out, "Training loss", "Mean squared error per epoch (thinned).", Array.from({ length: n }, (_, i) => String(i + 1)), r.rows.map((x) => ({ name: x.model, values: x.loss_curve.slice(0, n) })), (v) => num(v, 2));
    foot(out, r);
  }
  function showAudit(out, r) {
    provenance(out, r);
    const a = r.audit, b = h("div", "banner " + (a.passed ? "ok" : "err"), out, a.passed ? `PASS (${r.construction}): rewriting every row after ${r.cut} changed no output on or before it (largest difference ${a.max_abs_diff.toExponential(1)}; ${a.n_compared} values compared; the rewrite did change the outputs at the cut).` : `FAIL (${r.construction}): ${a.reason}`);
    b.dataset.role = "net-audit"; foot(out, r);
  }
  const SHOW = { residuals: showResiduals, graph: showGraph, dynamic: showDynamic, leadlag: showLeadlag, asynchronous: showAsync, cointegration: showCoint, signals: showSignals, compare: showCompare, recovery: showRecovery, similarity: showSimilarity, gnn: showGnn, audit: showAudit };
})();
