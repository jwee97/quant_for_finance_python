/* Liquidity contagion and systemic risk card (MASTER_SPEC section 12). Mounted under the results of the Scenarios page by scenarios.js (``Q.systemicRisk(root)``).

   Every number comes from /api/systemic/* (src/systemic/*.py through src/webapp/systemic_api.py). Tabs: risk measures (CoVaR, MES, long-run MES, SRISK), liquidity (liquidity-adjusted VaR / ES and the
   liquidation horizon), stress (reverse stress test, correlation under stress, copula tails), fire sales (overlap networks, amplification, margin spirals, endogenous impact, funding vs market liquidity),
   interbank clearing (Eisenberg-Noe, Glasserman-Young check, Furfine, DebtRank-style), the multi-agent liquidation simulation, collateral and cash-flow stress, and the integration scenario in which every
   parameter is labelled CALIBRATED (with evidence) or HYPOTHETICAL. A simulated cascade illustrates a mechanism; it is never a prediction. Server text goes in with textContent. */
(() => {
  "use strict";
  const Q = window.QL, { h, api } = Q, C = Q.C;
  const num = (v, d = 4) => (v === null || v === undefined || typeof v !== "number" || !isFinite(v) ? (v === null || v === undefined ? "n/a" : String(v)) : Math.abs(v) >= 1e7 || (v !== 0 && Math.abs(v) < 1e-4) ? v.toExponential(2) : Q.num(v, d));
  const SRC = { simulated: "SIMULATED: a generated world or network with assumed parameters; not a market", platform: "HISTORICAL: the platform's bundled daily prices", user_file: "Numbers you typed" };
  const list = (s) => String(s).split(/[\s,;]+/).filter(Boolean).map(Number);
  // field: [key, label, kind, default, options|null, help, showIf]
  const SIMFIELDS = [["source", "Data", "select", "simulated", [["simulated", "Simulated bivariate world (closed forms known)"], ["platform", "Platform's bundled prices (historical)"], ["user", "Series I type"]], "Simulated worlds report their closed-form truth beside the estimate"],
    ["family", "Simulated family", "select", "normal", [["normal", "Bivariate normal"], ["student", "Bivariate Student t"]], "", (v) => v.source === "simulated"], ["rho", "Correlation", "number", "0.6", null, "", (v) => v.source === "simulated"],
    ["sd_x", "sd of x", "number", "0.01", null, "", (v) => v.source === "simulated"], ["sd_y", "sd of y", "number", "0.015", null, "", (v) => v.source === "simulated"], ["nu", "Degrees of freedom", "number", "5", null, "", (v) => v.source === "simulated" && v.family === "student"],
    ["n_obs", "Observations", "number", "1500", null, "At most 5000", (v) => v.source === "simulated"], ["seed", "Seed", "number", "0", null, ""],
    ["x_ticker", "x: ticker or EW", "text", "EW", null, "EW = equal-weighted average of the other bundled tickers", (v) => v.source === "platform"], ["y_ticker", "y: ticker or EW", "text", "A00", null, "", (v) => v.source === "platform"],
    ["x", "x series (numbers)", "text", "", null, "At least 50 numbers", (v) => v.source === "user"], ["y", "y series (numbers)", "text", "", null, "Same length as x", (v) => v.source === "user"]];
  const TABS = {
    measures: { label: "Risk measures", path: "measure", fields: [["kind", "Measure", "select", "covar", [["covar", "CoVaR / DeltaCoVaR"], ["mes", "Marginal Expected Shortfall"], ["rolling_covar", "Rolling CoVaR (point in time)"], ["lrmes", "Long-run MES"], ["srisk", "SRISK"]], "Statistical associations in the tail, not causal effects"],
      ...SIMFIELDS.map((f) => [f[0], f[1], f[2], f[3], f[4], f[5], (v) => ["covar", "mes", "rolling_covar"].includes(v.kind) && (f[6] ? f[6](v) : true)]),
      ["q", "Tail probability q", "number", "0.05", null, "", (v) => ["covar", "mes", "rolling_covar"].includes(v.kind)], ["method", "Estimator", "select", "all", [["all", "All"], ["quantreg", "Quantile regression"], ["empirical_band", "Empirical, X near VaR"], ["empirical_exceed", "Empirical, X beyond VaR"]], "", (v) => v.kind === "covar"],
      ["n_boot", "Bootstrap resamples", "number", "0", null, "0 to 200; the pairs are resampled jointly", (v) => ["covar", "mes"].includes(v.kind)], ["window", "Window", "number", "250", null, "", (v) => v.kind === "rolling_covar"], ["step", "Step", "number", "5", null, "", (v) => v.kind === "rolling_covar"],
      ["sd_m", "Market daily sd", "number", "0.015", null, "", (v) => ["lrmes", "srisk"].includes(v.kind)], ["sd_i", "Firm daily sd", "number", "0.02", null, "", (v) => v.kind === "lrmes"], ["rho", "Correlation", "number", "0.7", null, "", (v) => v.kind === "lrmes"],
      ["h", "Horizon (days)", "number", "126", null, "", (v) => ["lrmes", "srisk"].includes(v.kind)], ["decline", "Market decline C", "number", "0.4", null, "A regulatory convention (ASSUMED)", (v) => ["lrmes", "srisk"].includes(v.kind)],
      ["k", "Prudential ratio k", "number", "0.08", null, "A regulatory convention (ASSUMED)", (v) => v.kind === "srisk"],
      ["firms", "Firms: JSON [{name, equity, debt, lrmes}] (equity = market capitalisation)", "area", "[{\"name\": \"A\", \"equity\": 100, \"debt\": 1800, \"lrmes\": 0.55}, {\"name\": \"B\", \"equity\": 400, \"debt\": 600, \"lrmes\": 0.35}]", null, "USER-SUPPLIED inputs: the platform holds no market-capitalisation feed", (v) => v.kind === "srisk"]] },
    liquidity: { label: "Liquidity: LVaR and horizon", path: "liquidity", fields: [["kind", "Analysis", "select", "lvar", [["lvar", "Liquidity-adjusted VaR / ES"], ["horizon", "Portfolio liquidation horizon"]], ""],
      ["mode", "Liquidity cost", "select", "exogenous", [["exogenous", "Exogenous spread cost (Bangia et al.)"], ["endogenous", "Endogenous: impact of my own selling"]], "", (v) => v.kind === "lvar"],
      ["values", "Positions in dollars (comma separated; negative = short)", "text", "1000000, 2000000, -500000", null, ""], ["vols", "Daily volatilities", "text", "0.01, 0.02, 0.015", null, "", (v) => v.kind === "lvar"], ["correlation", "Correlation", "number", "0.3", null, "", (v) => v.kind === "lvar"],
      ["alpha", "Confidence", "number", "0.99", null, "", (v) => v.kind === "lvar"], ["spread_mean", "Mean relative spread", "number", "0.001", null, "ASSUMED: no bid/ask history on the platform", (v) => v.kind === "lvar" && v.mode === "exogenous"],
      ["spread_sd", "Sd of relative spread", "number", "0.0005", null, "", (v) => v.kind === "lvar" && v.mode === "exogenous"], ["adv", "Average daily dollar volume of each", "text", "1000000, 5000000, 2000000", null, "", (v) => v.kind === "horizon" || v.mode === "endogenous"],
      ["participation", "Participation limit", "number", "0.1", null, "", (v) => v.kind === "horizon" || v.mode === "endogenous"], ["adv_haircut", "Stress: fall in traded volume", "number", "0", null, "A stress ASSUMPTION", (v) => v.kind === "horizon" || v.mode === "endogenous"],
      ["cost_budget_bps", "Impact budget (bp, blank = none)", "number", "", null, "Caps participation so that spread plus temporary impact stay within it", (v) => v.kind === "horizon"], ["sigma_daily", "Daily volatilities (with a budget)", "text", "0.01, 0.02, 0.015", null, "", (v) => v.kind === "horizon"]] },
    stress: { label: "Stress and correlation", path: "stress", fields: [["kind", "Analysis", "select", "reverse", [["reverse", "Reverse stress test"], ["correlation", "Correlation under stress"], ["copula", "Copula tails: Gaussian vs Student t"], ["mixture", "Regime-mixture correlation"], ["forbes_rigobon", "Forbes-Rigobon adjustment"]], ""],
      ["mode", "Loss function", "select", "linear", [["linear", "Linear (closed form)"], ["quadratic", "Delta-gamma (secular equation + solver)"]], "", (v) => v.kind === "reverse"],
      ["exposures", "Exposures (P&L per unit shock, one per factor)", "text", "1000000, -200000, 300000", null, "", (v) => v.kind === "reverse"], ["vols", "Factor volatilities", "text", "0.01, 0.02, 0.015", null, "", (v) => v.kind === "reverse"],
      ["correlation", "Factor correlation", "number", "0.3", null, "", (v) => v.kind === "reverse"], ["loss", "Loss to reach", "number", "50000", null, "", (v) => v.kind === "reverse"], ["gamma", "Gamma matrix JSON", "area", "[[10000000,0,0],[0,10000000,0],[0,0,10000000]]", null, "", (v) => v.kind === "reverse" && v.mode === "quadratic"],
      ...SIMFIELDS.map((f) => [f[0], f[1], f[2], f[3], f[4], f[5], (v) => v.kind === "correlation" && (f[6] ? f[6](v) : true)]), ["q", "Tail probability", "number", "0.05", null, "", (v) => v.kind === "correlation"],
      ["rho", "Correlation (copula / adjust)", "number", "0.5", null, "", (v) => ["copula"].includes(v.kind)], ["nu", "Student t degrees of freedom", "number", "4", null, "", (v) => v.kind === "copula"],
      ["weights", "Regime weights", "text", "0.8, 0.2", null, "", (v) => v.kind === "mixture"], ["regimes", "Regimes JSON [{vols, correlation}]", "area", "[{\"vols\": [0.01, 0.01], \"correlation\": 0.2}, {\"vols\": [0.03, 0.03], \"correlation\": 0.7}]", null, "HYPOTHETICAL regimes", (v) => v.kind === "mixture"],
      ["rho_conditional", "Correlation in the high-volatility window", "number", "0.6", null, "", (v) => v.kind === "forbes_rigobon"], ["variance_ratio", "Variance ratio (high / low)", "number", "3", null, "", (v) => v.kind === "forbes_rigobon"]] },
    firesale: { label: "Fire sales and spirals", path: "firesale", fields: [["kind", "Analysis", "select", "linear", [["linear", "Linear amplification (first round and fixed point)"], ["equilibrium", "Nonlinear equilibrium"], ["overlap", "Portfolio overlap network"], ["spiral", "Margin spiral (homogeneous, closed form)"], ["endogenous", "Endogenous impact and tipping point"], ["funding_market", "Funding vs market liquidity"]], ""],
      ["sys_n_agents", "Institutions", "number", "40", null, "", (v) => ["linear", "equilibrium", "overlap"].includes(v.kind)], ["sys_n_assets", "Assets", "number", "4", null, "", (v) => ["linear", "equilibrium", "overlap"].includes(v.kind)], ["sys_seed", "Seed", "number", "0", null, "", (v) => ["linear", "equilibrium", "overlap"].includes(v.kind)],
      ["sys_depth_total", "Total market depth (dollars of selling that move the price 100%)", "number", "40000", null, "HYPOTHETICAL", (v) => ["linear", "equilibrium", "overlap"].includes(v.kind)], ["sys_concentration", "Portfolio concentration (large = overlapping)", "number", "2", null, "", (v) => ["linear", "equilibrium", "overlap"].includes(v.kind)],
      ["shock_first", "Shock to asset 1", "number", "-0.05", null, "", (v) => ["linear", "equilibrium", "overlap"].includes(v.kind)], ["margin_sensitivity", "Margin rise per unit of portfolio drop", "number", "0", null, "The funding-liquidity channel", (v) => v.kind === "equilibrium"],
      ["n_agents", "Identical holders", "number", "10", null, "", (v) => ["spiral", "funding_market"].includes(v.kind)], ["position", "Position per holder", "number", "100", null, "", (v) => ["spiral", "funding_market"].includes(v.kind)], ["margin", "Margin (equity / assets)", "number", "0.25", null, "", (v) => ["spiral", "funding_market"].includes(v.kind)],
      ["depth", "Depth", "number", "4000", null, "", (v) => ["spiral", "funding_market"].includes(v.kind)], ["shock", "Price shock", "number", "-0.05", null, "", (v) => ["spiral", "funding_market"].includes(v.kind)], ["spiral_sens", "Margin sensitivity", "number", "0", null, "", (v) => v.kind === "spiral"],
      ["margin_increase", "Margin increase (funding shock)", "number", "0.05", null, "", (v) => v.kind === "funding_market"], ["depth_factor", "Depth multiplier (market shock)", "number", "0.5", null, "", (v) => v.kind === "funding_market"],
      ["B0", "Amplification B0", "number", "0.5", null, "", (v) => v.kind === "endogenous"], ["phi", "Depth thinning phi", "number", "2", null, "", (v) => v.kind === "endogenous"], ["x0", "Initial drop", "number", "0.05", null, "", (v) => v.kind === "endogenous"]] },
    clearing: { label: "Interbank network", path: "clearing", fields: [["kind", "Analysis", "select", "clearing", [["clearing", "Eisenberg-Noe / Rogers-Veraart clearing"], ["uniqueness", "Uniqueness of the clearing vector"], ["gy", "Glasserman-Young contagion check"], ["furfine", "Furfine cascade"], ["debtrank", "DebtRank-style propagation"]], ""],
      ["net_n", "Nodes", "number", "10", null, "", (v) => ["clearing", "uniqueness", "gy"].includes(v.kind)], ["net_density", "Density of obligations", "number", "0.4", null, "", (v) => ["clearing", "uniqueness", "gy"].includes(v.kind)], ["net_seed", "Seed", "number", "1", null, "", (v) => ["clearing", "uniqueness", "gy"].includes(v.kind)],
      ["net_cover", "Outside assets / liabilities", "number", "1.0", null, "Raised where needed so that every node starts solvent", (v) => ["clearing", "uniqueness", "gy"].includes(v.kind)], ["node", "Shocked node", "number", "0", null, "", (v) => ["clearing", "uniqueness", "gy"].includes(v.kind)],
      ["shock", "Loss of that node's outside assets", "number", "8", null, "", (v) => ["clearing", "uniqueness", "gy"].includes(v.kind)], ["alpha", "Bankruptcy cost alpha (1 = none)", "number", "1", null, "Rogers-Veraart: value of external assets of a defaulter", (v) => v.kind === "clearing"], ["beta", "Bankruptcy cost beta (1 = none)", "number", "1", null, "", (v) => v.kind === "clearing"],
      ["exposures", "Exposures JSON (row i = what node i loses if node j fails)", "area", "[[0,0,0],[3,0,0],[0,3,0]]", null, "", (v) => ["furfine", "debtrank"].includes(v.kind)], ["capital", "Capital of each node", "text", "2, 2, 2", null, "", (v) => ["furfine", "debtrank"].includes(v.kind)],
      ["initial_failures", "Initially failed nodes (indices)", "text", "0", null, "", (v) => v.kind === "furfine"], ["distress", "Initial distress in [0, 1] per node", "text", "1, 0, 0", null, "", (v) => v.kind === "debtrank"]] },
    agents: { label: "Agent-based liquidation", path: "agents", fields: [["n_agents", "Agents", "number", "40", null, "At most 2000"], ["n_assets", "Assets", "number", "4", null, "At most 20"], ["seed", "Seed", "number", "0", null, ""], ["depth_total", "Total depth", "number", "40000", null, "HYPOTHETICAL"], ["shock", "Shock to asset 1", "number", "-0.05", null, ""],
      ["mode", "Timing", "select", "clearing", [["clearing", "Clearing: one price, one execution"], ["sequential", "Sequential: rounds at the prevailing price"]], ""], ["rounds", "Rounds", "number", "60", null, ""], ["margin_low", "Lowest initial margin", "number", "0.15", null, ""], ["margin_high", "Highest initial margin", "number", "0.30", null, ""],
      ["maintenance_gap", "Maintenance margin below initial by", "number", "0", null, "A call only below the maintenance level"], ["size_sigma", "Size dispersion", "number", "0.5", null, ""], ["concentration", "Portfolio concentration", "number", "2", null, ""]] },
    collateral: { label: "Collateral and cash flow", path: "collateral", fields: [["kind", "Analysis", "select", "forced", [["forced", "Forced liquidation"], ["margin_call", "Margin-call price"], ["state", "Collateral constraint"], ["cashflow", "Cash-flow waterfall"], ["redemption", "Redemption event (platform cost model)"]], ""],
      ["value", "Collateral value", "number", "100", null, "", (v) => v.kind === "forced"], ["debt", "Debt", "number", "90", null, "", (v) => ["forced", "margin_call", "state"].includes(v.kind)], ["haircut", "Haircut", "number", "0.2", null, "", (v) => ["forced", "margin_call"].includes(v.kind)], ["penalty", "Forced-sale penalty", "number", "0.05", null, "", (v) => v.kind === "forced"],
      ["units", "Units held", "number", "10", null, "", (v) => v.kind === "margin_call"], ["values", "Collateral values", "text", "100, 50", null, "", (v) => ["state", "cashflow"].includes(v.kind)], ["haircuts", "Haircuts", "text", "0.2, 0.3", null, "", (v) => v.kind === "state"],
      ["adv", "Average daily dollar volume", "text", "1000000, 5000000", null, "", (v) => ["cashflow", "redemption"].includes(v.kind)], ["sigma", "Daily volatilities", "text", "0.01, 0.02", null, "", (v) => ["cashflow", "redemption"].includes(v.kind)], ["demands", "Daily payments", "text", "500000, 500000, 500000", null, "", (v) => v.kind === "cashflow"],
      ["cash", "Cash", "number", "100000", null, "", (v) => v.kind === "cashflow"], ["policy", "Sale policy", "select", "pro_rata", [["pro_rata", "Pro rata"], ["liquid_first", "Most liquid first"]], "", (v) => v.kind === "cashflow"], ["adv_haircut", "Stress: fall in traded volume", "number", "0", null, "", (v) => v.kind === "cashflow"],
      ["weights", "Fund weights", "text", "0.5, 0.5", null, "", (v) => v.kind === "redemption"], ["aum", "Fund size", "number", "10000000", null, "", (v) => v.kind === "redemption"], ["redemption", "Redemption (share of the fund)", "number", "0.1", null, "", (v) => v.kind === "redemption"]] },
    scenario: { label: "Integration scenario", path: "scenario", fields: [] },
  };
  const ORDER = ["measures", "liquidity", "stress", "firesale", "clearing", "agents", "collateral", "scenario"];
  const S = { tab: "measures", cat: null, catError: "", results: {}, errors: {}, vals: {}, scen: { values: {}, evidence: "", calibrate: false } };

  Q.systemicRisk = (root) => {
    if (!root || root.querySelector("[data-role=sys-card]")) return;
    const card = h("div", "card", root); card.dataset.role = "sys-card"; card.style.marginTop = "20px"; card.style.gridColumn = "1 / -1";           // the lab page is a two-column grid: the card spans both
    const pn = root.querySelector(":scope > .panel"); if (pn) { pn.style.position = "static"; pn.style.maxHeight = "none"; }                          // a sticky setup panel would slide over the card below it
    h("h3", "", card, "Liquidity contagion and systemic risk");
    h("p", "note", card, "Systemic-risk measures (CoVaR, MES, SRISK), liquidity-adjusted risk and the liquidation horizon, reverse stress tests, fire sales, margin spirals, interbank clearing, an agent-based liquidation simulation, collateral and cash-flow stress, "
      + "and an integration scenario that labels every parameter calibrated or hypothetical. A simulated cascade illustrates a mechanism; it is not a prediction, and a scenario with hypothetical parameters is never a forecast.");
    const tabs = h("div", "tabsmall", card); tabs.setAttribute("role", "tablist"); tabs.setAttribute("aria-label", "Systemic risk views");
    const body = h("div", "stack", card); body.dataset.role = "sys-body";
    const draw = () => {
      tabs.replaceChildren();
      for (const k of ORDER) { const b = h("button", "", tabs, TABS[k].label); b.type = "button"; b.dataset.tab = k; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", String(S.tab === k)); b.addEventListener("click", () => { S.tab = k; draw(); }); }
      body.replaceChildren();
      if (S.catError) { h("div", "banner err", body, S.catError).dataset.role = "sys-error"; return; }
      if (!S.cat) { h("p", "hint", body, "Loading the systemic-risk tools…"); return; }
      form(body, draw);
      const res = h("div", "stack", body); res.dataset.role = "sys-results"; res.setAttribute("aria-live", "polite");
      if (S.errors[S.tab]) h("div", "banner err", res, S.errors[S.tab]).dataset.role = "sys-error";
      else if (S.results[S.tab]) { try { show(res, S.results[S.tab]); } catch (e) { h("div", "banner err", res, "The result could not be drawn: " + e.message).dataset.role = "sys-error"; } }
      else h("p", "hint", res, "Nothing run yet: set the inputs and press Run.");
      if (Q.refsBox) Q.refsBox(body, () => S.cat);
    };
    if (!S.cat && !S.catError) api("/api/systemic/catalog").then((c) => { S.cat = c; draw(); }, (e) => { S.catError = "The systemic-risk service is not available: " + e.message + " (restart the app if it was just updated)"; draw(); });
    draw();
  };

  // ------------------------------------------------------------------------------------------------------------------------ forms
  const val = (tab) => (S.vals[tab] = S.vals[tab] || {});
  function control(parent, tab, f, redraw) {
    const [key, label, kind, def, opts, help] = f, v = val(tab); if (!(key in v)) v[key] = def;
    const l = h("label", "f" + (kind === "area" ? " wide" : ""), parent, label); if (help) l.title = help;
    if (kind === "select") { const s = h("select", "", l); s.dataset.key = key; for (const [o, t] of opts) { const op = h("option", "", s, t); op.value = o; if (String(v[key]) === String(o)) op.selected = true; } s.addEventListener("change", () => { v[key] = s.value; redraw(); }); return; }
    if (kind === "check") { const i = h("input", "", l); i.type = "checkbox"; i.dataset.key = key; i.checked = !!v[key]; i.addEventListener("change", () => { v[key] = i.checked; }); return; }
    if (kind === "area") { const t = h("textarea", "", l); t.dataset.key = key; t.rows = 3; t.value = v[key]; t.addEventListener("input", () => { v[key] = t.value; }); return; }
    const i = h("input", "", l); i.dataset.key = key; i.type = kind === "number" ? "number" : "text"; if (kind === "number") i.step = "any"; i.value = v[key]; i.addEventListener("input", () => { v[key] = i.value; });
  }
  function form(parent, redraw) {
    const t = TABS[S.tab], f = h("div", "stack", parent); f.dataset.role = "sys-form";
    const row = h("div", "params", f), v = val(S.tab);
    if (S.tab === "scenario") scenarioForm(row, redraw); else for (const fd of t.fields) { if (!(fd[0] in v)) v[fd[0]] = fd[3]; if (fd[6] && !fd[6](v)) continue; control(row, S.tab, fd, redraw); }
    const run = h("button", "btn primary", f, "Run"); run.type = "button"; run.dataset.role = "sys-run"; const status = h("span", "hint", f, ""); status.dataset.role = "sys-status";
    run.addEventListener("click", async () => {
      S.errors[S.tab] = null; status.textContent = "Computing…"; run.disabled = true;
      try {
        const [path, req] = request();
        let r = await api("/api/systemic/" + path, req);
        if (r && r.job) { status.textContent = "This is a longer request: running it as a background job…"; r = await Q.waitJob(r.job, (j) => { status.textContent = `${j.message || "running"} (${Math.round(j.elapsed || 0)} s)`; }, 1000); }
        S.results[S.tab] = r;
      } catch (e) { S.errors[S.tab] = e.message; S.results[S.tab] = null; }
      redraw();
    });
  }
  function scenarioForm(row, redraw) {
    const sc = S.scen, params = S.cat.parameters;
    const grid = h("div", "params", row); grid.dataset.role = "sys-params"; grid.classList.add("wide");
    let last = S.results.scenario && S.results.scenario.parameters ? Object.fromEntries(S.results.scenario.parameters.map((p) => [p.name, p])) : {};
    for (const p of params) {
      const l = h("label", "f", grid, `${p.label} [${p.unit}]`); l.title = `${p.component}; allowed range ${p.low} to ${p.high}`;
      const i = h("input", "", l); i.dataset.key = "p_" + p.name; i.type = "number"; i.step = "any"; i.value = sc.values[p.name] !== undefined ? sc.values[p.name] : p.default; i.addEventListener("input", () => { sc.values[p.name] = i.value; });
      if (last[p.name]) { const b = h("span", "hint", l, ` ${last[p.name].status.toUpperCase()}`); b.dataset.role = "sys-status-badge"; b.dataset.status = last[p.name].status; }
    }
    control(row, "scenario", ["_evidence", "Calibration evidence JSON {parameter: {source, data_window, method, error}}", "area", sc.evidence || "", null, "A parameter is CALIBRATED only with all four evidence fields; otherwise it stays hypothetical"], redraw);
    const cb = h("label", "f", row, "Calibrate volatility and correlation from the bundled prices (historical)"); const c = h("input", "", cb); c.type = "checkbox"; c.dataset.key = "calibrate"; c.checked = !!sc.calibrate; c.addEventListener("change", () => { sc.calibrate = c.checked; });
    const eg = h("label", "f", row, "Include the event-engine margin cross-check"); const e = h("input", "", eg); e.type = "checkbox"; e.dataset.key = "engine"; e.checked = sc.engine !== false; e.addEventListener("change", () => { sc.engine = e.checked; });
  }
  function request() {
    const v = val(S.tab), t = TABS[S.tab];
    const numv = (k) => { const n = Number(v[k]); if (v[k] === "" || v[k] === undefined || !isFinite(n)) throw new Error(`${k} must be a number`); return n; };
    const nums = (k) => { const a = list(v[k]); if (!a.length || a.some((x) => !isFinite(x))) throw new Error(`${k} must be a list of numbers`); return a; };
    const json = (k) => { try { return JSON.parse(v[k]); } catch (e) { throw new Error(`${k} is not valid JSON`); } };
    const opt = (k) => (String(v[k] ?? "") === "" ? undefined : numv(k));
    if (S.tab === "scenario") {
      const sc = S.scen, values = {}; for (const [k, x] of Object.entries(sc.values)) { if (x === "" || x === undefined) continue; const n = Number(x); if (!isFinite(n)) throw new Error(`${k} must be a number`); values[k] = n; }
      let ev = {}; const raw = String(v._evidence ?? sc.evidence ?? "").trim(); sc.evidence = raw; if (raw) { try { ev = JSON.parse(raw); } catch (e) { throw new Error("the evidence is not valid JSON"); } }
      return ["scenario", { values, evidence: ev, calibrate_from_platform: !!sc.calibrate, include_engine: sc.engine !== false }];
    }
    const kind = v.kind, b = {};
    if (kind) b.kind = kind;
    const pick = (keys, nums_ = []) => { for (const k of keys) b[k] = nums_.includes(k) ? nums(k) : numv(k); };
    if (S.tab === "measures") {
      if (["covar", "mes", "rolling_covar"].includes(kind)) {
        b.source = v.source; b.q = numv("q"); b.seed = numv("seed");
        if (v.source === "simulated") { b.family = v.family; for (const k of ["rho", "sd_x", "sd_y", "n_obs"]) b[k] = numv(k); if (v.family === "student") b.nu = numv("nu"); }
        else if (v.source === "platform") { b.x_ticker = v.x_ticker; b.y_ticker = v.y_ticker; } else { b.x = nums("x"); b.y = nums("y"); }
        if (kind === "covar") { b.method = v.method; b.n_boot = numv("n_boot"); } if (kind === "mes") b.n_boot = numv("n_boot"); if (kind === "rolling_covar") { b.window = numv("window"); b.step = numv("step"); }
      } else if (kind === "lrmes") { for (const k of ["sd_m", "sd_i", "rho", "h", "decline"]) b[k] = numv(k); b.seed = numv("seed"); }
      else { for (const k of ["sd_m", "h", "decline", "k"]) b[k] = numv(k); b.firms = json("firms"); }
      return [t.path, b];
    }
    if (S.tab === "liquidity") {
      b.values = nums("values");
      if (kind === "lvar") { b.vols = nums("vols"); b.correlation = numv("correlation"); b.alpha = numv("alpha"); b.mode = v.mode; if (v.mode === "exogenous") { b.spread_mean = numv("spread_mean"); b.spread_sd = numv("spread_sd"); } }
      if (kind === "horizon" || v.mode === "endogenous") { b.adv = nums("adv"); b.participation = numv("participation"); b.adv_haircut = numv("adv_haircut"); }
      if (kind === "horizon") { const c = opt("cost_budget_bps"); if (c !== undefined) { b.cost_budget_bps = c; b.sigma_daily = nums("sigma_daily"); } }
      return [t.path, b];
    }
    if (S.tab === "stress") {
      if (kind === "reverse") { b.exposures = nums("exposures"); b.vols = nums("vols"); b.correlation = numv("correlation"); b.loss = numv("loss"); b.mode = v.mode; if (v.mode === "quadratic") b.gamma = json("gamma"); }
      else if (kind === "correlation") { b.source = v.source; b.q = numv("q"); b.seed = numv("seed"); if (v.source === "simulated") { b.family = v.family; for (const k of ["rho", "sd_x", "sd_y", "n_obs"]) b[k] = numv(k); if (v.family === "student") b.nu = numv("nu"); } else if (v.source === "platform") { b.x_ticker = v.x_ticker; b.y_ticker = v.y_ticker; } else { b.x = nums("x"); b.y = nums("y"); } }
      else if (kind === "copula") { b.rho = numv("rho"); b.nu = numv("nu"); }
      else if (kind === "mixture") { b.weights = nums("weights"); b.regimes = json("regimes"); }
      else { b.rho_conditional = numv("rho_conditional"); b.variance_ratio = numv("variance_ratio"); }
      return [t.path, b];
    }
    if (S.tab === "firesale") {
      if (["linear", "equilibrium", "overlap"].includes(kind)) {
        b.system = { n_agents: numv("sys_n_agents"), n_assets: numv("sys_n_assets"), seed: numv("sys_seed"), depth_total: numv("sys_depth_total"), concentration: numv("sys_concentration") }; b.shock_first = numv("shock_first"); if (kind === "equilibrium") b.margin_sensitivity = numv("margin_sensitivity");
      } else if (kind === "spiral") { pick(["n_agents", "position", "margin", "depth", "shock"]); b.margin_sensitivity = numv("spiral_sens"); }
      else if (kind === "funding_market") pick(["n_agents", "position", "margin", "depth", "shock", "margin_increase", "depth_factor"]);
      else pick(["B0", "phi", "x0"]);
      return [t.path, b];
    }
    if (S.tab === "clearing") {
      if (["clearing", "uniqueness", "gy"].includes(kind)) { b.network = { n: numv("net_n"), density: numv("net_density"), seed: numv("net_seed"), asset_cover: numv("net_cover") }; b.node = numv("node"); b.shock = numv("shock"); if (kind === "clearing") { b.alpha = numv("alpha"); b.beta = numv("beta"); } }
      else { b.exposures = json("exposures"); b.capital = nums("capital"); if (kind === "furfine") b.initial_failures = nums("initial_failures"); else b.distress = nums("distress"); }
      return [t.path, b];
    }
    if (S.tab === "agents") { for (const k of ["n_agents", "n_assets", "seed", "depth_total", "shock", "rounds", "margin_low", "margin_high", "maintenance_gap", "size_sigma", "concentration"]) b[k] = numv(k); b.mode = v.mode; return [t.path, b]; }
    if (S.tab === "collateral") {
      if (kind === "forced") { pick(["value", "debt", "haircut", "penalty"]); } else if (kind === "margin_call") pick(["units", "debt", "haircut"]);
      else if (kind === "state") { b.values = nums("values"); b.haircuts = nums("haircuts"); b.debt = numv("debt"); }
      else if (kind === "cashflow") { b.values = nums("values"); b.adv = nums("adv"); b.sigma = nums("sigma"); b.demands = nums("demands"); b.cash = numv("cash"); b.policy = v.policy; b.adv_haircut = numv("adv_haircut"); }
      else { b.weights = nums("weights"); b.adv = nums("adv"); b.sigma = nums("sigma"); b.aum = numv("aum"); b.redemption = numv("redemption"); }
      return [t.path, b];
    }
    throw new Error("unknown view");
  }

  // ------------------------------------------------------------------------------------------------------------------------ results
  function flat(o, prefix = "", depth = 0, out = []) {
    if (o === null || o === undefined) return out;
    if (Array.isArray(o)) { if (o.length && o.length <= 8 && o.every((x) => typeof x === "number")) out.push([prefix, o.map((x) => num(x, 4)).join(", ")]); else if (o.length && o.length <= 8 && typeof o[0] === "string") out.push([prefix, o.join(", ")]); return out; }
    if (typeof o === "object") { if (depth < 3) for (const [k, v] of Object.entries(o)) { if (["history", "days", "positions", "rows", "network", "parameters"].includes(k) && depth > 0) continue; flat(v, prefix ? `${prefix} / ${k.replace(/_/g, " ")}` : k.replace(/_/g, " "), depth + 1, out); } return out; }
    out.push([prefix, typeof o === "number" ? num(o) : String(o)]); return out;
  }
  function keyTable(out, title, obj, skip = []) {
    const rows = flat(obj).filter(([k]) => !skip.some((s) => k.startsWith(s))).slice(0, 80); if (!rows.length) return;
    const c = h("div", "card", out); c.dataset.role = "sys-numbers"; h("h4", "", c, title); Q.simpleTable(c, [{ label: "Quantity", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => x[1] }], rows);
  }
  function provenance(out, r) {
    window.QL.declareOrigin(out, r);
    const p = h("p", "note", out, SRC[r.source] || r.source); p.dataset.role = "sys-source"; p.dataset.source = r.source;
    for (const w of r.warnings || []) { const b = h("div", "banner", out, w); b.dataset.role = "sys-warning"; }
  }
  const lineCard = (out, title, note, xs, series, xLabel) => Q.chartCard(out, title, note, { wide: true, draw: (b) => C.line(b, { xs, xFormat: (v) => num(v, 2), xLabel, series: series.map((s, i) => ({ name: s[0], color: Q.css(`--s${i + 1}`) || ["#2a6fdb", "#d98a1c", "#2f9e6b"][i], values: s[1] })) }),
    table: (b) => Q.simpleTable(b, [{ label: xLabel || "x", num: true, get: (i) => num(xs[i], 3) }, ...series.map((s) => ({ label: s[0], num: true, get: (i) => num(s[1][i], 5) }))], xs.map((_, i) => i)) });
  const barCard = (out, title, note, labels, values, fmt) => Q.chartCard(out, title, note, { draw: (b) => C.hbars(b, { rows: labels.map((l, i) => ({ label: l, value: values[i] })), format: fmt || ((v) => num(v, 4)) }), table: (b) => Q.simpleTable(b, [{ label: "Item", get: (i) => labels[i] }, { label: "Value", num: true, get: (i) => num(values[i], 5) }], labels.map((_, i) => i)) });
  function show(out, r) {
    provenance(out, r);
    const view = r.view;
    if (Q.integration && Q.integration.systemic && ["covar", "rolling_covar", "mes", "srisk"].includes(view)) Q.integration.systemic(out, r);                // hand-off of exposure caps to the Portfolio Construction Lab
    if (r.kind === "systemic_scenario") return showScenario(out, r);
    if (view === "covar") {
      const rows = Object.entries(r.estimates).filter(([k]) => k !== "bootstrap").map(([k, e]) => [k.replace("_", " "), num(e.covar, 5), num(e.delta_covar, 5), num(r.estimates.bootstrap && r.estimates.bootstrap[k] ? r.estimates.bootstrap[k].delta_covar[0] : null, 5) + (r.estimates.bootstrap && r.estimates.bootstrap[k] ? " to " + num(r.estimates.bootstrap[k].delta_covar[1], 5) : "")]);
      if (r.truth) rows.push(["TRUTH (closed form, " + r.truth.family + ")", num(r.truth.covar, 5), num(r.truth.delta_covar, 5), ""]);
      const c = h("div", "card", out); c.dataset.role = "sys-covar"; h("h4", "", c, "CoVaR and DeltaCoVaR (returns: a negative number is a loss)");
      Q.simpleTable(c, [{ label: "Estimator", get: (x) => x[0] }, { label: "CoVaR", num: true, get: (x) => x[1] }, { label: "DeltaCoVaR", num: true, get: (x) => x[2] }, { label: "Bootstrap interval of DeltaCoVaR", num: true, get: (x) => x[3] }], rows);
      h("p", "hint", c, r.convention); h("p", "hint", c, r.description);
    } else if (view === "rolling_covar") {
      const x = r.result; lineCard(out, "Rolling CoVaR (point in time)", "Each value uses only the window that ends at its date. Neighbouring windows overlap, so the points are strongly dependent.", x.index, [["CoVaR", x.covar], ["DeltaCoVaR", x.delta_covar]], "Observation index"); h("p", "hint", out, r.description);
    } else if (view === "mes") { keyTable(out, "Marginal Expected Shortfall", { result: r.result, truth: r.truth }); h("p", "hint", out, r.convention); }
    else if (view === "srisk") {
      const c = h("div", "card", out); c.dataset.role = "sys-srisk"; h("h4", "", c, `SRISK (k = ${r.result.k}); aggregate shortfall ${num(r.result.aggregate_srisk, 2)}`);
      Q.simpleTable(c, [{ label: "Firm", get: (x) => x.name }, { label: "Equity", num: true, get: (x) => num(x.equity, 2) }, { label: "Debt", num: true, get: (x) => num(x.debt, 2) }, { label: "LRMES", num: true, get: (x) => num(x.lrmes, 3) }, { label: "SRISK", num: true, get: (x) => num(x.srisk, 2) }, { label: "Share", num: true, get: (x) => num(x.share, 3) }], r.result.rows);
      h("p", "hint", c, r.inputs_status);
    } else if (view === "reverse") {
      const x = r.result, n = x.shock.length; barCard(out, "The most plausible shock that produces the loss", "Minimum-Mahalanobis shock by factor (a negative number is a fall).", x.shock.map((_, i) => `Factor ${i + 1}`), x.shock);
      keyTable(out, "Reverse stress test", { mahalanobis_distance: x.mahalanobis, loss_achieved: x.loss_achieved, plausibility_radius: x.plausibility_radius, plausibility_direction: x.plausibility_direction, numeric_check: x.numeric_check, secular: x.secular ? { mahalanobis: x.secular.mahalanobis, stationary_points: x.secular.n_stationary_points } : undefined, solver: x.numeric ? { mahalanobis: x.numeric.mahalanobis, bounds_active: x.numeric.bounds_active } : undefined, agreement: x.agreement });
      h("p", "hint", out, r.assumption);
    } else if (view === "correlation") {
      keyTable(out, "Correlation: overall and in the tail", { result: r.result, constant_correlation_truth: r.truth });
    } else if (view === "copula") {
      const c = h("div", "card", out); h("h4", "", c, `Joint lower-tail probability, rho = ${r.result.rho}, nu = ${r.result.nu}`); Q.simpleTable(c, [{ label: "q", num: true, get: (x) => String(x.q) }, { label: "Gaussian", num: true, get: (x) => num(x.gaussian, 6) }, { label: "Student t", num: true, get: (x) => num(x.student, 6) }, { label: "Ratio", num: true, get: (x) => num(x.ratio, 3) }, { label: "Independent q^2", num: true, get: (x) => num(x.independent, 6) }], r.result.rows);
      h("p", "hint", c, `Student t lower tail dependence ${num(r.result.student_lower_tail_dependence, 4)}; Gaussian 0.`);
    } else if (view === "linear") {
      const m = r.shock.length; barCard(out, "Returns by asset: exogenous, first round, total", `Spectral radius of the amplification matrix ${num(r.spectral_radius, 4)} (${r.regime}). Total = limit of the rounds when the radius is below 1.`, r.shock.map((_, i) => `Asset ${i + 1} first round`), r.first_round);
      keyTable(out, "Fire-sale amplification", { spectral_radius: r.spectral_radius, regime: r.regime, shock: r.shock, first_round: r.first_round, total: r.total, amplification: r.amplification, eigenvalues: r.eigenvalues });
    } else if (view === "equilibrium") { barCard(out, "Clearing returns by asset (nonlinear)", `Status: ${r.status}; ${r.n_defaulted} institutions insolvent.`, r.returns.map((_, i) => `Asset ${i + 1}`), r.returns); keyTable(out, "Nonlinear equilibrium against the linear theory", r); }
    else if (view === "overlap") keyTable(out, "Overlap network", { mean_min_overlap: r.mean_min_overlap, spectral_radius: r.spectral_radius, regime: r.regime, holder_concentration: r.holder_concentration, eigenvalues: r.eigenvalues });
    else if (view === "spiral") { const x = r.result; lineCard(out, "Margin spiral: price after each round", "P_{k+1} = P_shocked (1 - sales(P_k)/depth). Converges when B < 1.", x.path.map((_, i) => i), [["Price", x.path]], "Round"); keyTable(out, "Spiral", { B: x.B, stable_linear: x.stable_linear, status: x.status, equilibrium_price: x.equilibrium_price, closed_form: x.closed_form, amplification: x.amplification }); }
    else if (view === "agents") {
      const hs = r.history; lineCard(out, "Price of asset 1 by round", `Mode: ${r.mode}. ${r.rounds} rounds of selling.`, hs.price.map((_, i) => i), [["Price of asset 1", hs.price]], "Round");
      lineCard(out, "Dollars sold by round", "Forced sales at each round.", hs.sold_dollars.map((_, i) => i), [["Dollars sold", hs.sold_dollars]], "Round");
      keyTable(out, "Agent-based liquidation", { returns: r.returns, n_insolvent: r.n_insolvent, lender_loss: r.lender_loss, total_equity_loss_share: r.total_equity_loss_share, conservation: r.conservation, market_maker: r.market_maker, other_mode: r.other_mode, aggregate_solver: r.aggregate_solver, linear_theory: { spectral_radius: r.linear_theory && r.linear_theory.spectral_radius, regime: r.linear_theory && r.linear_theory.regime } });
    } else if (view === "clearing") {
      barCard(out, "Shortfall by node", `${r.n_defaulted} nodes default in ${r.waves} waves; primary defaults ${r.primary_defaults.join(", ") || "none"}, contagion defaults ${r.contagion_defaults.join(", ") || "none"}.`, r.shortfall.map((_, i) => `Node ${i}`), r.shortfall);
      keyTable(out, "Clearing", { total_shortfall: r.total_shortfall, iteration_check: r.iteration_check, singular_system: r.singular_system });
    } else if (view === "furfine") { keyTable(out, "Furfine cascade", { n_failed: r.result.n_failed, rounds: r.result.rounds, cascade_failures: r.result.cascade_failures, failed: r.result.failed, single_failures_max_cascade: r.single_failures && r.single_failures.max_cascade }); }
    else if (view === "debtrank") keyTable(out, "DebtRank-style propagation", { distress: r.result.distress, added_by_network: r.result.added_by_network, debtrank: r.result.debtrank, rounds: r.result.rounds });
    else if (view === "horizon") {
      const x = r.with_limits; const c = h("div", "card", out); c.dataset.role = "sys-horizon"; h("h4", "", c, "Days to raise each share of the gross value"); Q.simpleTable(c, [{ label: "Share", num: true, get: (k) => k }, { label: "Days", num: true, get: (k) => num(x.horizon_days[k], 3) }], Object.keys(x.horizon_days));
      Q.simpleTable(c, [{ label: "Position", get: (p) => String(p.position + 1) }, { label: "Value", num: true, get: (p) => num(p.value, 0) }, { label: "Participation used", num: true, get: (p) => num(p.participation_used, 4) }, { label: "Binding", get: (p) => p.binding.replace(/_/g, " ") }, { label: "Days", num: true, get: (p) => num(p.days, 3) }], x.positions);
      if (r.verification) h("p", "hint", c, `The platform's existing bisection differs from the exact inverse by at most ${num(r.verification.max_relative_gap, 3)} (relative).`);
    } else if (view === "lvar") keyTable(out, "Liquidity-adjusted risk", r.result, ["by asset"]);
    else if (view === "lrmes") keyTable(out, "Long-run MES", r.result);
    else if (view === "cashflow") {
      const d = r.result.days; lineCard(out, "Cash and assets left by day", `Survived: ${r.result.survived}. Total shortfall ${num(r.result.total_shortfall, 2)}; total sale cost ${num(r.result.total_cost, 2)}.`, d.map((x) => x.day), [["Cash", d.map((x) => x.cash_end)], ["Assets", d.map((x) => x.assets_end)]], "Day"); keyTable(out, "Identities (absolute errors)", r.result.identities);
    } else keyTable(out, "Result", r.result || r, ["parameters"]);
    for (const n of r.notes || []) h("p", "hint", out, n);
  }
  function showScenario(out, r) {
    const pr = r.presentation, b = h("div", "banner " + (pr.claim_level === "hypothetical" ? "warn" : "ok"), out, pr.statement); b.dataset.role = "sys-claim"; b.dataset.level = pr.claim_level;
    const c = h("div", "card", out); c.dataset.role = "sys-param-table"; h("h4", "", c, "Every parameter: calibrated or hypothetical");
    Q.simpleTable(c, [{ label: "Parameter", get: (p) => p.label }, { label: "Value", num: true, get: (p) => num(p.value, 5) }, { label: "Status", get: (p) => p.status.toUpperCase() }, { label: "Evidence / note", get: (p) => (p.evidence ? `${p.evidence.method}; ${p.evidence.data_window}; ${p.evidence.error}` : p.note) }], r.parameters);
    const fsale = r.fire_sale;
    barCard(out, "Asset returns after the shock: first-round (linear) vs nonlinear equilibrium", `Regime ${fsale.regime}, spectral radius ${num(fsale.spectral_radius, 4)}.`, fsale.nonlinear_returns.map((_, i) => `Asset ${i + 1}`), fsale.nonlinear_returns);
    keyTable(out, "Components", { fire_sale: { status: fsale.status, n_defaulted: fsale.n_defaulted, equity_loss_share: fsale.equity_loss_share, mean_overlap: fsale.overlap_mean }, agents: r.agents && { clearing_returns: r.agents.clearing_returns, sequential_returns: r.agents.sequential_returns, conservation: r.agents.conservation, agrees_with_aggregate_solver: r.agents.agrees_with_aggregate_solver },
      collateral: r.collateral && r.collateral.forced_liquidation, liquidity: r.liquidity, cashflow: r.cashflow && { survived: r.cashflow.survived, total_shortfall: r.cashflow.total_shortfall, total_cost: r.cashflow.total_cost }, engine_crosscheck: r.engine_crosscheck && { engine_p_star: r.engine_crosscheck.engine_p_star, closed_form_p_star: r.engine_crosscheck.closed_form_p_star, abs_difference: r.engine_crosscheck.abs_difference, engine_checks_ok: r.engine_crosscheck.engine_checks_ok } });
    for (const n of r.caveats || []) h("p", "hint", out, n);
  }
})();
