/* Distributional forecasting card (MASTER_SPEC section 10). Mounted on the Forecast page by forecast.js (``Q.distributionalLab(root)``).

   Every number comes from /api/distribution/* (src/distributional/*.py through src/webapp/distributional_api.py). The card scores forecast DISTRIBUTIONS with proper rules (CRPS, log score, pinball, energy),
   checks their calibration (PIT, coverage, Mincer-Zarnowitz), fits quantile / density / neural / Bayesian models against a simulated truth and on return series point in time, wraps forecasts in conformal
   intervals, compares ways of combining forecasts, forecasts tails, joint return-volatility and multivariate returns, turns distributions into portfolio decisions and audits the pipeline for look-ahead.
   Each result says where its data came from (SIMULATED / platform / yours) and what it assumes. A simulated result shows a method behaving when its assumptions hold; a historical walk-forward is a
   historical walk-forward; nothing here is a claim of alpha. */
(() => {
  "use strict";
  const Q = window.QL, { h, api, css } = Q, C = Q.C;
  const num = (v, d = 3) => (v === null || v === undefined || !isFinite(v) ? "n/a" : Q.num(v, d));
  const pct = (v, d = 1) => (v === null || v === undefined || !isFinite(v) ? "n/a" : (100 * v).toFixed(d) + "%");
  const pv = (v) => (v === null || v === undefined || !isFinite(v) ? "n/a" : v < 0.001 ? "<0.001" : v.toFixed(3));
  const WORLDS = [["hetero", "Heteroskedastic normal (mean and scale move with the features)"], ["student", "Heavy tails (Student t, moving scale)"], ["bimodal", "Two modes (a mixture; the mean sits in the gap)"], ["regime", "Mixture whose weights move with a feature"], ["noise", "Pure noise (the null world)"]];
  const SOURCE = [["simulated", "Simulated (synthetic, known truth)"], ["platform", "Platform daily prices (historical)"], ["user", "My own returns (pasted)"]];
  const WF_MODELS = [["constant_normal", "Unconditional normal"], ["constant_student_t", "Unconditional Student t (benchmark baseline)"], ["historical", "Historical quantiles"], ["vol_scaled_normal", "Volatility-scaled normal (baseline)"], ["linear_qr", "Linear quantile regression"], ["quantile_gbm", "Quantile boosting"], ["cde_kde", "Conditional kernel density"], ["dboost_normal", "Distributional boosting (normal)"], ["dboost_t", "Distributional boosting (Student t)"], ["mdn", "Mixture density network"], ["pnn_normal", "Probabilistic NN (normal)"], ["pnn_t", "Probabilistic NN (Student t)"], ["bayes_linear", "Bayesian linear"]];
  const WORLD_MODELS = WF_MODELS.filter((m) => !["historical", "vol_scaled_normal"].includes(m[0]));
  const isSim = (v) => (v.source || "simulated") === "simulated";
  const NP_MODELS = [["constant_normal", "Unconditional normal"], ["vol_scaled_normal", "Volatility-scaled normal"], ["bayes_linear", "Bayesian linear (Student t)"], ["dboost_normal", "Distributional boosting (normal)"], ["dboost_t", "Distributional boosting (Student t)"]];
  const NP_RULES = [["mv", "Mean-variance on the forecast moments"], ["cvar", "CVaR on scenarios of the whole distribution"], ["invvol", "Inverse forecast volatility"]];
  // field: [key, label, kind, default, options|null, help, visible(vals)]
  const TABS = {
    score: { label: "Scores and calibration", path: "score", fields: [
      ["source", "Forecast and outcomes", "select", "simulated", [["simulated", "Simulated truth with a forecast of my choice"], ["user", "My own outcomes and forecasts"]], ""],
      ["world", "Simulated world", "select", "hetero", WORLDS, "The true conditional distribution is known", (v) => isSim(v)], ["forecast", "Forecast to score", "select", "oracle", [["oracle", "The true distribution (the best possible)"], ["too_narrow", "Too narrow (intervals 40% too tight)"], ["too_wide", "Too wide"], ["biased", "Biased (shifted by half a standard deviation)"], ["unconditional_normal", "Unconditional normal (ignores the features)"]], "", (v) => isSim(v)],
      ["n", "Forecasts", "number", "1500", null, "", (v) => isSim(v)], ["seed", "Seed", "number", "0", null, "", (v) => isSim(v)],
      ["y", "Outcomes y (numbers separated by commas, spaces or lines)", "list", "", null, "", (v) => !isSim(v)], ["mu", "Forecast means", "list", "", null, "", (v) => !isSim(v)], ["sigma", "Forecast scales (standard deviations)", "list", "", null, "", (v) => !isSim(v)],
      ["family", "Family", "select", "normal", [["normal", "Normal"], ["student_t", "Student t (sigma is the scale)"]], "", (v) => !isSim(v)], ["nu", "Student t degrees of freedom", "number", "5", null, "", (v) => !isSim(v) && v.family === "student_t"],
      ["stride", "Keep one forecast in", "number", "1", null, "Use the horizon for overlapping forecasts: the tests assume independent forecasts"]] },
    propriety: { label: "Is the score proper?", path: "propriety", noSource: true, fields: [["score", "Score", "select", "crps", [["crps", "CRPS"], ["log", "Log score"], ["pinball05", "Pinball loss at 5%"], ["interval90", "Interval score, 90%"], ["squared_error_of_sigma", "(s - |y|)^2: an IMPROPER rule, for contrast"]], ""], ["truth", "True distribution", "select", "normal", [["normal", "Normal"], ["student_t", "Student t (unit variance)"]], ""], ["n", "Draws", "number", "40000", null, ""], ["seed", "Seed", "number", "0", null, ""]] },
    worlds: { label: "Models against a known truth", path: "worlds", noSource: true, fields: [["world", "Simulated world", "select", "hetero", WORLDS, ""], ["models", "Models", "multi", ["constant_normal", "linear_qr", "dboost_normal", "bayes_linear"], WORLD_MODELS, ""], ["n_train", "Training rows", "number", "2000", null, ""], ["n_test", "Test rows", "number", "2000", null, ""], ["seed", "Seed", "number", "0", null, ""]] },
    walkforward: { label: "Walk-forward on returns", path: "walkforward", fields: [
      ["source", "Data", "select", "simulated", SOURCE, ""], ["n_obs", "Simulated days", "number", "2400", null, "", (v) => isSim(v)], ["nu", "Innovation degrees of freedom", "number", "6", null, "", (v) => isSim(v)], ["seed", "Seed", "number", "0", null, ""],
      ["ticker", "Platform ticker (blank = first)", "text", "", null, "", (v) => v.source === "platform"], ["rows", "Platform days", "number", "2400", null, "", (v) => v.source === "platform"], ["returns", "Daily log returns, oldest first", "list", "", null, "", (v) => v.source === "user"],
      ["horizon", "Horizon (days)", "number", "5", null, "The forecast is the cumulative return over this many days"], ["models", "Models", "multi", ["constant_normal", "vol_scaled_normal", "linear_qr", "dboost_normal", "bayes_linear"], WF_MODELS, ""],
      ["min_train", "First training window (days)", "number", "750", null, ""], ["refit_every", "Refit every (origins)", "number", "25", null, ""], ["evidence", "Sequential evidence against the baseline", "check", true, null, ""],
      ["research_mode", "Research mode", "select", "formal", [["formal", "Formal: benchmarked inline (default)"], ["exploratory", "Exploratory: UNVALIDATED output"]], "A neural model needs its task benchmark (baselines run on the same data). Exploratory is an explicit opt-in; its output is labelled unvalidated and is not promotion-eligible."]] },
    conformal: { label: "Conformal intervals", path: "conformal", fields: [
      ["source", "Data", "select", "simulated", [["simulated", "Simulated variance shift"], ["user", "My outcomes and point forecasts"]], ""], ["n_obs", "Days", "number", "3000", null, "", (v) => isSim(v)], ["shift_at", "Shift at day", "number", "", null, "Blank: the middle", (v) => isSim(v)], ["scale_before", "Scale before", "number", "1", null, "", (v) => isSim(v)], ["scale_after", "Scale after", "number", "3", null, "", (v) => isSim(v)], ["seed", "Seed", "number", "0", null, "", (v) => isSim(v)],
      ["y", "Outcomes", "list", "", null, "", (v) => !isSim(v)], ["mid", "Point forecasts", "list", "", null, "", (v) => !isSim(v)],
      ["methods", "Methods", "multi", ["split", "weighted", "aci"], [["split", "Rolling split conformal"], ["weighted", "Weighted (decay) conformal"], ["aci", "Adaptive conformal inference"]], ""], ["alpha", "Miscoverage alpha", "number", "0.1", null, ""], ["window", "Calibration window", "number", "500", null, ""], ["delay", "Delay (periods before an outcome is known)", "number", "1", null, ""], ["gamma", "ACI step gamma", "number", "0.01", null, ""], ["decay", "Weighted decay", "number", "0.99", null, ""]] },
    ensemble: { label: "Ensembles and uncertainty", path: "ensemble", noSource: true, fields: [["kind", "Study", "select", "pooling", [["pooling", "Linear pool vs quantile average (simulated truth)"], ["uncertainty", "Aleatoric vs epistemic uncertainty (neural ensemble, known noise)"]], ""], ["n", "Forecasts", "number", "6000", null, "", (v) => (v.kind || "pooling") === "pooling"], ["n_train", "Training rows", "number", "1000", null, "", (v) => v.kind === "uncertainty"], ["n_members", "Members", "number", "6", null, "", (v) => v.kind === "uncertainty"], ["epochs", "Epochs", "number", "80", null, "", (v) => v.kind === "uncertainty"], ["seed", "Seed", "number", "0", null, ""]] },
    tail: { label: "Tails", path: "tail", fields: [["source", "Data", "select", "simulated", SOURCE, ""], ["nu", "Student t degrees of freedom", "number", "4", null, "", (v) => isSim(v)], ["n_train", "Training residuals", "number", "4000", null, "", (v) => isSim(v)], ["n_test", "Test residuals", "number", "20000", null, "", (v) => isSim(v)], ["seed", "Seed", "number", "0", null, ""], ["tail_fraction", "Tail share used for the generalised Pareto", "number", "0.1", null, ""], ["ticker", "Platform ticker (blank = first)", "text", "", null, "", (v) => v.source === "platform"], ["returns", "Daily log returns", "list", "", null, "", (v) => v.source === "user"]] },
    joint: { label: "Joint return-volatility", path: "joint", fields: [["source", "Data", "select", "simulated", SOURCE.slice(0, 2), ""], ["n_obs", "Simulated days", "number", "2600", null, "", (v) => isSim(v)], ["leverage", "Leverage (GJR gamma)", "number", "0.12", null, "", (v) => isSim(v)], ["nu", "Innovation degrees of freedom", "number", "8", null, "", (v) => isSim(v)], ["horizon", "Horizon (days)", "number", "10", null, ""], ["n_origins", "Origins", "number", "16", null, ""], ["n_paths", "Paths per forecast", "number", "1500", null, ""], ["window", "Fitting window", "number", "750", null, ""], ["seed", "Seed", "number", "0", null, ""], ["ticker", "Platform ticker (blank = first)", "text", "", null, "", (v) => v.source === "platform"]] },
    multivariate: { label: "Multivariate returns", path: "multivariate", fields: [["source", "Data", "select", "simulated", SOURCE.slice(0, 2), ""], ["dimension", "Assets", "number", "10", null, "", (v) => isSim(v)], ["nu", "Degrees of freedom", "number", "4", null, "", (v) => isSim(v)], ["rho", "Equicorrelation", "number", "0.5", null, "", (v) => isSim(v)], ["window", "Estimation window", "number", "120", null, ""], ["max_origins", "Origins scored", "number", "300", null, ""], ["seed", "Seed", "number", "0", null, ""]] },
    bayes: { label: "Bayesian predictive", path: "bayes", noSource: true, fields: [["kind", "Check", "select", "sbc", [["sbc", "Simulation-based calibration of the posterior"], ["ppc", "Posterior-predictive checks"], ["decompose", "Variance decomposition"]], ""], ["n_rep", "Replications", "number", "300", null, "", (v) => (v.kind || "sbc") === "sbc"], ["n", "Rows", "number", "300", null, ""], ["p", "Features", "number", "2", null, ""], ["misfit", "Planted misfit", "select", "none", [["none", "None (the model is right)"], ["heteroskedastic", "Heteroskedastic noise"], ["heavy_tails", "Heavy-tailed noise"]], "", (v) => v.kind === "ppc"], ["seed", "Seed", "number", "0", null, ""]] },
    portfolio: { label: "Portfolio decisions", path: "portfolio", noSource: true, fields: [["kind", "Study", "select", "study", [["study", "Point forecast vs whole distribution (simulated truth)"], ["decision", "Books for forecast distributions I give"], ["net", "Net-of-cost walk-forward books on platform prices (historical)"]], ""],
      ["tickers", "Tickers (2 to 12, commas)", "text", "SPY, TLT, GLD, EFA, IWM, LQD", null, "", (v) => v.kind === "net"], ["horizon", "Horizon and decision interval (days)", "number", "21", null, "", (v) => v.kind === "net"],
      ["models", "Forecast models", "multi", ["constant_normal", "vol_scaled_normal", "bayes_linear"], NP_MODELS, "", (v) => v.kind === "net"], ["rules", "Decision rules", "multi", ["mv", "cvar", "invvol"], NP_RULES, "", (v) => v.kind === "net"],
      ["cost_bps", "Cost per unit of turnover (bps)", "number", "5", null, "", (v) => v.kind === "net"], ["max_weight", "Largest weight", "number", "0.35", null, "", (v) => v.kind === "net"], ["rows", "Daily returns used", "number", "2400", null, "", (v) => v.kind === "net"],
      ["min_train", "First training window (days)", "number", "750", null, "", (v) => v.kind === "net"], ["refit_every", "Refit every (decisions)", "number", "8", null, "", (v) => v.kind === "net"], ["n_scenarios", "Scenarios per CVaR decision", "number", "1500", null, "", (v) => v.kind === "net"], ["world", "Simulated world", "select", "skew", [["gaussian", "Gaussian (the null)"], ["mild_skew", "Mild crash asset (2% x -20%)"], ["skew", "Severe crash asset (1% x -45%)"]], "", (v) => (v.kind || "study") === "study"], ["n_train", "Training observations", "number", "3000", null, "", (v) => (v.kind || "study") === "study"], ["n_rep", "Replications", "number", "10", null, "", (v) => (v.kind || "study") === "study"], ["include_cvar", "Also the CVaR book", "check", false, null, "", (v) => (v.kind || "study") === "study"],
      ["margins", "Margins (JSON: a list of {family: normal|student_t|crash, mean, sd, nu, crash})", "json", '[{"family":"normal","mean":0.012,"sd":0.05},{"family":"crash","crash":"skew"},{"family":"normal","mean":0.006,"sd":0.03}]', null, "", (v) => v.kind === "decision"], ["rho", "Equicorrelation of the copula (blank: independent)", "number", "", null, "", (v) => v.kind === "decision"], ["risk_aversion", "Risk aversion (CRRA)", "number", "5", null, ""], ["seed", "Seed", "number", "0", null, ""]] },
    audit: { label: "Point-in-time audit", path: "audit", fields: [["source", "Data", "select", "simulated", SOURCE, ""], ["n_obs", "Simulated days", "number", "2000", null, "", (v) => isSim(v)], ["horizon", "Horizon (days)", "number", "5", null, ""], ["models", "Models", "multi", ["constant_normal", "vol_scaled_normal", "linear_qr", "dboost_normal", "bayes_linear"], WF_MODELS, ""], ["min_train", "First training window", "number", "750", null, ""], ["refit_every", "Refit every (origins)", "number", "40", null, ""], ["cut", "Rewrite everything after day", "number", "", null, "Blank: 70% of the series"], ["ticker", "Platform ticker (blank = first)", "text", "", null, "", (v) => v.source === "platform"], ["returns", "Daily log returns", "list", "", null, "", (v) => v.source === "user"], ["seed", "Seed", "number", "0", null, ""]] },
    evidence: { label: "Sequential evidence", path: "evidence", noSource: true, required: ["score_a", "score_b"], fields: [["score_a", "Scores of forecaster A (lower is better), one per forecast", "list", "", null, ""], ["score_b", "Scores of forecaster B on the same targets", "list", "", null, ""], ["bound", "Declared bound on |A - B| (blank: from the data, NOT anytime-valid)", "number", "", null, ""], ["alpha", "Level", "number", "0.05", null, ""]] },
  };
  const ORDER = ["score", "propriety", "worlds", "walkforward", "conformal", "ensemble", "tail", "joint", "multivariate", "bayes", "portfolio", "audit", "evidence"];
  const S = { tab: "score", cat: null, catError: "", results: {}, errors: {}, vals: {}, lastReq: {} };

  Q.distributionalLab = (root) => {
    if (!root || root.querySelector("[data-role=dist-card]")) return;
    const card = h("div", "card", root); card.dataset.role = "dist-card"; card.style.marginTop = "20px";
    h("h3", "", card, "Distributional forecasting");
    h("p", "note", card, "Forecasts as distributions, not numbers: proper scores (CRPS, log score, pinball, energy), calibration (PIT, coverage, Mincer-Zarnowitz), quantile, density, neural and Bayesian models, conformal intervals, ensembles, tails, joint and "
      + "multivariate forecasts, and the decisions a distribution changes. Every forecast at a date uses only information up to that date; the audit tab proves it by rewriting the future. Simulated results are labelled synthetic and show a method "
      + "behaving when its assumptions hold, not performance on markets; a good score is prediction, not causation, and not evidence of alpha.");
    const tabs = h("div", "tabsmall", card); tabs.setAttribute("role", "tablist"); tabs.setAttribute("aria-label", "Distributional forecasting views");
    const body = h("div", "stack", card); body.dataset.role = "dist-body";
    const draw = () => {
      tabs.replaceChildren();
      for (const k of ORDER) { const b = h("button", "", tabs, TABS[k].label); b.type = "button"; b.dataset.tab = k; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", String(S.tab === k)); b.addEventListener("click", () => { S.tab = k; draw(); }); }
      body.replaceChildren();
      if (S.catError) { h("div", "banner err", body, S.catError); return; }
      if (!S.cat) { Q.loading ? Q.loading(body, "Loading the distributional tools…") : h("p", "hint", body, "Loading the distributional tools…"); return; }
      form(body, draw);
      const res = h("div", "stack", body); res.dataset.role = "dist-results"; res.setAttribute("aria-live", "polite");
      if (S.errors[S.tab]) h("div", "banner err", res, S.errors[S.tab]);
      else if (S.results[S.tab]) { SHOW[S.tab](res, S.results[S.tab]); Q.benchmarkBadge(res, S.results[S.tab]); }
      else h("p", "hint", res, "Nothing run yet: choose the settings and press Run.");
    };
    if (!S.cat && !S.catError) api("/api/distribution/catalog").then((c) => { S.cat = c; draw(); }, (e) => { S.catError = "The distributional service is not available: " + e.message + " (restart the app if it was just updated)."; draw(); });
    draw();
  };

  // ------------------------------------------------------------------------------------------------------------------------ form
  const val = (tab, key, def) => { const v = (S.vals[tab] = S.vals[tab] || {}); if (!(key in v)) v[key] = def; return v; };
  let redraw = () => {};
  function control(parent, tab, f) {
    const [key, label, kind, def, opts, help] = f, v = val(tab, key, def), l = h("label", "f" + (kind === "list" || kind === "multi" || kind === "json" ? " wide" : ""), parent, label); if (help) l.title = help;
    if (kind === "select") { const s = h("select", "", l); s.dataset.key = key; for (const [o, t] of opts) { const op = h("option", "", s, t); op.value = o; if (String(v[key]) === String(o)) op.selected = true; } s.addEventListener("change", () => { v[key] = s.value; redraw(); }); return; }
    if (kind === "check") { const i = h("input", "", l); i.type = "checkbox"; i.dataset.key = key; i.checked = !!v[key]; i.addEventListener("change", () => { v[key] = i.checked; }); return; }
    if (kind === "list" || kind === "json") { const t = h("textarea", "", l); t.dataset.key = key; t.rows = 3; t.value = v[key]; t.addEventListener("input", () => { v[key] = t.value; }); return; }
    if (kind === "multi") { const box = h("div", "chips", l); box.dataset.key = key; for (const [id, name] of opts) { const lab = h("label", "inline", box), cb = h("input", "", lab); cb.type = "checkbox"; cb.value = id; cb.checked = (v[key] || []).includes(id); cb.addEventListener("change", () => { const s = new Set(v[key] || []); if (cb.checked) s.add(id); else s.delete(id); v[key] = [...s]; }); lab.appendChild(document.createTextNode(" " + name)); } return; }
    const i = h("input", "", l); i.dataset.key = key; i.type = kind === "number" ? "number" : "text"; if (kind === "number") i.step = "any"; i.value = v[key]; i.addEventListener("input", () => { v[key] = i.value; });
  }
  function form(parent, rd) {
    redraw = rd;
    const t = TABS[S.tab], f = h("div", "stack", parent), row = h("div", "params", f); f.dataset.role = "dist-form";
    for (const fd of t.fields) { const vals = S.vals[S.tab] || {}; const merged = {}; for (const x of t.fields) merged[x[0]] = x[0] in vals ? vals[x[0]] : x[3]; if (fd[6] && !fd[6](merged)) continue; control(row, S.tab, fd); }
    const run = h("button", "btn primary", f, "Run"); run.type = "button"; run.dataset.role = "dist-run"; const status = h("span", "hint", f, ""); status.dataset.role = "dist-status";
    run.addEventListener("click", async () => {
      S.errors[S.tab] = null; status.textContent = "Computing…"; run.disabled = true;
      try {
        const req = request(t); S.lastReq[S.tab] = req;
        let r = await api("/api/distribution/" + t.path, req);
        if (r && r.job) { status.textContent = "This is a longer request: running it as a background job…"; r = await Q.waitJob(r.job, (v) => { status.textContent = `${v.message || "running"} (${Math.round(v.elapsed || 0)} s)`; }, 1000); }
        S.results[S.tab] = r;
      } catch (e) { S.errors[S.tab] = e.message; S.results[S.tab] = null; }
      rd();
    });
  }
  function request(t) {
    const vals = S.vals[S.tab] || {}, body = {}, merged = {};
    for (const x of t.fields) merged[x[0]] = x[0] in vals ? vals[x[0]] : x[3];
    for (const fd of t.fields) {
      const [key, , kind] = fd; if (fd[6] && !fd[6](merged)) continue;
      const x = merged[key];
      if (kind === "multi") { if (!x || !x.length) throw new Error("Choose at least one model or method"); body[key] = [...x]; continue; }
      if (kind === "check") { body[key] = !!x; continue; }
      if (x === "" || x === undefined) continue;
      if (kind === "list") { const a = String(x).split(/[\s,;]+/).filter(Boolean).map(Number); if (a.some((n) => !isFinite(n))) throw new Error(`${key} must contain numbers only`); body[key] = a; continue; }
      if (kind === "json") { try { body[key] = JSON.parse(x); } catch (e) { throw new Error(`${key} is not valid JSON`); } continue; }
      if (kind === "number") { const n = Number(x); if (!isFinite(n)) throw new Error(`${key} must be a number`); body[key] = n; continue; }
      body[key] = x;
    }
    for (const k of t.required || []) if (!(k in body)) throw new Error(`${k} is required: paste one score per forecast (nothing was sent)`);   // refused here, so an empty form is not a failed request in the console
    return body;
  }

  // ------------------------------------------------------------------------------------------------------------------------ shared drawing
  function provenance(out, r) {
    window.QL.declareOrigin(out, r);
    const label = { simulated: "SIMULATED (synthetic): a world with a known truth, not a market", platform: "Historical: the platform's bundled daily prices", user_file: "Your data" }[r.source] || r.source;
    const p = h("p", "note", out, `${label}. ${r.source_description || ""}`); p.dataset.role = "dist-source"; p.dataset.source = r.source;
    for (const w of r.warnings || []) { const b = h("div", "banner", out, w); b.dataset.role = "dist-warning"; }
  }
  /* Hand-off to the Portfolio Construction Lab: the density model of this comparison (best mean CRPS among the models the portfolio engine can use) as the scenario generator of its distributional allocation. Settings only. */
  const PFE_DENSITY = ["constant_normal", "vol_scaled_normal", "bayes_linear", "historical", "linear_qr", "dboost_normal"];
  function handoffToPortfolio(out, r) {
    if (!Q.handoffRow) return;
    const usable = Object.keys(r.models).filter((m) => PFE_DENSITY.includes(m) && typeof r.models[m].crps === "number").sort((a, b) => r.models[a].crps - r.models[b].crps);
    const box = h("div", "card", out); box.dataset.role = "dist-handoff"; h("h4", "", box, "Use this forecast in portfolio construction");
    if (!usable.length) { h("p", "hint", box, "None of the models compared here is a density model the Portfolio Construction Lab can use as a scenario generator (it offers " + PFE_DENSITY.join(", ") + ")."); return; }
    let pick, keep;
    Q.handoffRow(box, { id: "dist_to_pfe", label: "Use this density model in Portfolio construction",
      controls: (row) => { const l = h("label", "f", row, "Density model (best mean CRPS first)"); pick = h("select", "", l); pick.dataset.handoffKey = "model"; for (const m of usable) h("option", "", pick, m).value = m;
        const c = h("label", "inline", row, " Keep the density's own mean"); keep = h("input", "", c); keep.type = "checkbox"; keep.checked = true; keep.dataset.handoffKey = "center"; },
      build: () => ({ fields: { scenarios: "density_forecast", density_model: pick.value, center: keep.checked ? "sample" : "inputs", ...(r.horizon >= 1 && r.horizon <= 63 ? { horizon: r.horizon } : {}), source: r.source }, provenance: r.source, request: S.lastReq.walkforward || { model: pick.value },
        expect: { ...(r.horizon >= 1 && r.horizon <= 63 ? { horizon_days: r.horizon } : {}), model_version: pick.value, currency: r.source === "platform" ? "USD" : "" }, label: `${pick.value}, ${r.source}` }) });
    h("p", "hint", box, "Carries the model choice, the horizon and the data source (" + r.source + "); the portfolio draws its own scenarios from that model fitted on ITS window. Nothing computed here is passed on as a result.");
  }
  const foot = (out, r) => { for (const n of r.notes || []) h("p", "hint", out, n); };
  const table = (out, title, cols, rows, role) => { const c = h("div", "card", out); if (role) c.dataset.role = role; if (title) h("h4", "", c, title); Q.simpleTable(c, cols, rows); return c; };
  const hist = (out, title, note, share, edges, lo, hi) => Q.chartCard(out, title, note, { draw: (b) => C.columns(b, { labels: share.map((_, i) => (edges ? edges[i].toFixed(2) : String(i + 1))), values: share, yFormat: (v) => (100 * v).toFixed(0) + "%", label: title, height: 200 }),
    table: (b) => Q.simpleTable(b, [{ label: "Bin", get: (i) => `${num(edges[i], 2)} to ${num(edges[i + 1], 2)}` }, { label: "Share", num: true, get: (i) => pct(share[i]) }, ...(lo ? [{ label: "95% band", num: true, get: (i) => `${pct(lo[i])} to ${pct(hi[i])}` }] : [])], share.map((_, i) => i)) });
  const lines = (out, title, note, xs, series, fmt = (v) => num(v, 3), xfmt) => Q.chartCard(out, title, note, { wide: true, draw: (b) => C.line(b, { xs, xFormat: xfmt || ((v) => String(Math.round(v))), series: series.map((s, k) => ({ name: s.name, color: css(`--s${(k % 6) + 1}`), dash: s.dash, values: s.values })), yFormat: fmt, height: 240, label: title }),
    table: (b) => Q.simpleTable(b, [{ label: "x", get: (i) => String(xs[i]) }, ...series.map((s) => ({ label: s.name, num: true, get: (i) => num(s.values[i], 3) }))], xs.map((_, i) => i).filter((i) => i % Math.max(1, Math.floor(xs.length / 60)) === 0)) });
  const sbTable = (out, sb, title) => {
    const c90 = sb.coverage["0.9"], c50 = sb.coverage["0.5"], mz = sb.mincer_zarnowitz_mean;
    return table(out, title || "Scores and calibration", [{ label: "Quantity", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => x[1] }, { label: "Reading", get: (x) => x[2] }], [
      ["CRPS (lower is better)", num(sb.crps, 4), "mean continuous ranked probability score"], ["Log score", sb.log_score === null ? "n/a (no density)" : num(sb.log_score, 4), "negative log predictive density"],
      ["Coverage of the 90% interval", `${pct(c90.coverage)} [${pct(c90.coverage_interval[0])}, ${pct(c90.coverage_interval[1])}]`, c90.kupiec ? `Kupiec p ${pv(c90.kupiec.p_value)}; independence p ${pv(c90.christoffersen.p_value)}; conditional coverage p ${pv(c90.conditional_coverage.p_value)}` : "too few forecasts for the tests"],
      ["Coverage of the 50% interval", `${pct(c50.coverage)} [${pct(c50.coverage_interval[0])}, ${pct(c50.coverage_interval[1])}]`, c50.kupiec ? `Kupiec p ${pv(c50.kupiec.p_value)}` : ""],
      ["PIT uniformity", sb.pit.ks ? `KS p ${pv(sb.pit.ks.p_value)}` : "n/a", sb.pit.berkowitz ? `Berkowitz p ${pv(sb.pit.berkowitz.p_value)}; ${sb.pit.shape.reading}` : sb.pit.shape.reading],
      ["Mincer-Zarnowitz slope of y on the forecast mean", mz && mz.slope !== undefined ? num(mz.slope, 3) : "n/a", mz && mz.slope !== undefined ? `intercept ${num(mz.intercept, 4)}; Wald p ${pv(mz.p_value)}; 1 means calibrated` : "constant or absent forecast mean"],
      ["Mean width of the 90% interval", num(sb.sharpness.mean_width_90, 4), "sharpness: narrower is better only if calibrated"]], "dist-scoreboard");
  };

  // ------------------------------------------------------------------------------------------------------------------------ results
  const SHOW = {
    score(out, r) {
      provenance(out, r);
      for (const x of r.reading) h("p", "", out, x);
      sbTable(out, r.scoreboard);
      if (r.oracle) h("p", "hint", out, `For reference the TRUE distribution scores CRPS ${num(r.oracle.crps, 4)} and log score ${r.oracle.log_score === null ? "n/a" : num(r.oracle.log_score, 4)}: no forecast can beat it in expectation.`);
      const hs = r.scoreboard.pit.histogram; hist(out, "PIT histogram", "Where the outcomes fell in the forecast distributions; flat = calibrated, U = too narrow, hump = too wide, slope = biased. The band is the 95% Wilson interval of one bin under uniformity.", hs.share, hs.edges, hs.lower, hs.upper);
      foot(out, r);
    },
    propriety(out, r) {
      provenance(out, r); h("p", "", out, r.reading);
      lines(out, "Expected score against the forecast scale s", "A proper rule is minimised where the forecast scale equals the true scale (s = 1).", r.grid, [{ name: "Expected score", values: r.mean }], (v) => num(v, 3), (v) => Number(v).toFixed(2));
      table(out, null, [{ label: "Quantity", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => x[1] }], [["Minimiser", num(r.argmin, 3)], ["True scale", "1"], ["Proper rule", r.proper ? "yes" : "no"], ["Draws", String(r.n)]]); foot(out, r);
    },
    worlds(out, r) {
      provenance(out, r);
      const names = Object.keys(r.models);
      table(out, `Out-of-sample scores against the oracle (${r.n_train} training and ${r.n_test} test rows)`, [{ label: "Model", get: (m) => m }, { label: "CRPS", num: true, get: (m) => (r.models[m].crps === undefined ? "n/a" : num(r.models[m].crps, 4)) }, { label: "Excess over oracle", num: true, get: (m) => (r.models[m].crps_excess_over_oracle === undefined ? r.models[m].note || "n/a" : pct(r.models[m].crps_excess_over_oracle)) }, { label: "Log score", num: true, get: (m) => (r.models[m].log_score === null || r.models[m].log_score === undefined ? "n/a" : num(r.models[m].log_score, 3)) }, { label: "90% coverage", num: true, get: (m) => (r.models[m].coverage ? pct(r.models[m].coverage["0.9"].coverage) : "n/a") }, { label: "PIT KS p", num: true, get: (m) => (r.models[m].pit && r.models[m].pit.ks ? pv(r.models[m].pit.ks.p_value) : "n/a") }, { label: "Fit (s)", num: true, get: (m) => num(r.models[m].fit_seconds, 1) }], names, "dist-models");
      h("p", "hint", out, `Oracle (the true law): CRPS ${num(r.oracle.crps, 4)}, log score ${num(r.oracle.log_score, 4)}, 90% coverage ${pct(r.oracle.coverage["0.9"].coverage)}. Quantile-only models have no log score; their CRPS is approximated from their levels and compared with the oracle's CRPS computed the same way.`);
      Q.chartCard(out, "CRPS excess over the oracle", "How much worse than the true distribution each model is (smaller is better).", { draw: (b) => C.hbars(b, { rows: names.filter((m) => r.models[m].crps_excess_over_oracle !== undefined).map((m) => ({ label: m, value: r.models[m].crps_excess_over_oracle })), format: (v) => (100 * v).toFixed(1) + "%", label: "CRPS excess", labelWidth: 120 }) });
      foot(out, r);
    },
    walkforward(out, r) {
      provenance(out, r);
      h("p", "hint", out, `${r.n_origins} forecast origins from day ${r.first_origin} to ${r.last_origin}, horizon ${r.horizon} days, one origin every ${r.stride}; refitted every ${r.refit_every} origins; training only on rows whose label had ended.`);
      const ev = r.evidence_vs_baseline ? r.evidence_vs_baseline.models : {}, names = Object.keys(r.models);
      table(out, `Scores (the baseline is ${r.baseline})`, [{ label: "Model", get: (m) => m }, { label: "CRPS", num: true, get: (m) => (r.models[m].crps === undefined ? r.models[m].note : num(r.models[m].crps, 5)) }, { label: "Skill vs baseline", num: true, get: (m) => (r.models[m].crps_skill_vs_baseline === undefined ? "n/a" : pct(r.models[m].crps_skill_vs_baseline, 2)) }, { label: "DM p", num: true, get: (m) => (r.models[m].dm_vs_baseline ? pv(r.models[m].dm_vs_baseline.p_value) : "n/a") },
        { label: "90% coverage", num: true, get: (m) => (r.models[m].coverage_90 === undefined ? "n/a" : pct(r.models[m].coverage_90)) }, { label: "PIT KS p", num: true, get: (m) => (r.models[m].pit_ks_p === null || r.models[m].pit_ks_p === undefined ? "n/a" : pv(r.models[m].pit_ks_p)) }, { label: "Sequential verdict", get: (m) => (ev[m] ? ev[m].verdict : "") }], names, "dist-models");
      if (r.evidence_vs_baseline) h("p", "hint", out, `Sequential evidence: bound ${num(r.evidence_vs_baseline.bound, 4)} (${r.evidence_vs_baseline.bound_rule}). ${r.evidence_vs_baseline.reading}`);
      const base = r.per_origin_crps[r.baseline], xs = base.map((_, i) => i + 1);
      const series = Object.keys(r.per_origin_crps).filter((m) => m !== r.baseline).map((m) => { let a = 0; return { name: m, values: r.per_origin_crps[m].map((v, i) => (a += base[i] - v)) }; });
      if (series.length) lines(out, "Cumulative CRPS gain over the baseline", "Sum of (baseline CRPS - model CRPS) over the origins: rising means the model beats the baseline; flat or falling means it does not.", xs, series, (v) => num(v, 4));
      const pit = r.pit[names.find((m) => r.pit[m] && m !== r.baseline) || r.baseline]; if (pit) { const bins = 10, c = new Array(bins).fill(0); for (const p of pit) c[Math.min(bins - 1, Math.floor(p * bins))]++; hist(out, "PIT histogram of the first model", "Share of the PITs in each tenth.", c.map((x) => x / pit.length), Array.from({ length: bins + 1 }, (_, i) => i / bins)); }
      handoffToPortfolio(out, r);
      foot(out, r);
    },
    conformal(out, r) {
      provenance(out, r);
      const ms = Object.keys(r.methods);
      table(out, "Coverage", [{ label: "Method", get: (m) => m }, { label: "Coverage", num: true, get: (m) => pct(r.methods[m].coverage) }, { label: "95% interval", num: true, get: (m) => `${pct(r.methods[m].coverage_interval[0])} to ${pct(r.methods[m].coverage_interval[1])}` }, { label: "Mean width", num: true, get: (m) => num(r.methods[m].mean_width, 3) }, { label: "Misses in the first 50 days after the shift", num: true, get: (m) => (r.methods[m].miss_rate_first_50_after_shift === undefined ? "n/a" : pct(r.methods[m].miss_rate_first_50_after_shift)) }, { label: "ACI bound", get: (m) => (r.methods[m].aci_bound === undefined ? "none" : `gap ${num(r.methods[m].aci_gap, 4)} <= ${num(r.methods[m].aci_bound, 4)}: ${r.methods[m].aci_bound_met ? "met" : "NOT met"}`) }], ms, "dist-coverage");
      for (const m of ms) h("p", "hint", out, `${m}: ${r.methods[m].guarantee}`);
      lines(out, `Rolling coverage (last ${r.rolling_window} days) against the nominal ${pct(r.nominal, 0)}`, "A shift shows as a dip; the guarantee of adaptive conformal inference concerns the long-run average, not each stretch.", r.x, [...ms.map((m) => ({ name: m, values: r.series[m].rolling_coverage })), { name: "nominal", dash: true, values: r.x.map(() => r.nominal) }], (v) => pct(v, 0));
      foot(out, r);
    },
    ensemble(out, r) {
      provenance(out, r); for (const x of r.reading || []) h("p", "", out, x);
      if (r.method_kind === "pooling") {
        const names = Object.keys(r.forecasters);
        table(out, "Members, pools and the ideal forecaster (second half of the sample)", [{ label: "Forecaster", get: (m) => m }, { label: "CRPS", num: true, get: (m) => num(r.forecasters[m].crps, 4) }, { label: "Log score", num: true, get: (m) => (r.forecasters[m].log_score === null ? "n/a" : num(r.forecasters[m].log_score, 3)) }, { label: "PIT variance (uniform: 0.0833)", num: true, get: (m) => num(r.forecasters[m].pit_variance, 4) }, { label: "PIT KS p", num: true, get: (m) => pv(r.forecasters[m].pit_ks_p) }, { label: "90% coverage", num: true, get: (m) => pct(r.forecasters[m].coverage_90) }], names, "dist-pools");
        h("p", "hint", out, `Beta-transformed pool parameters: a = ${num(r.blp.a, 2)}, b = ${num(r.blp.b, 2)} (above 1: sharpening the over-dispersed pool).`);
      } else {
        lines(out, "Variance of the forecast along x", "Aleatoric (what the members think the noise is), epistemic (their disagreement) and the true noise variance; the training data cover x in [-2, 2].", r.grid, [{ name: "Aleatoric", values: r.aleatoric }, { name: "Epistemic", values: r.epistemic }, { name: "True noise variance", dash: true, values: r.true_noise_variance }], (v) => num(v, 3), (v) => Number(v).toFixed(2));
        table(out, null, [{ label: "Quantity", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => x[1] }], [["Aleatoric inside the data", num(r.summary.aleatoric_inside, 4)], ["True noise inside the data", num(r.summary.true_noise_inside, 4)], ["Epistemic inside the data", num(r.summary.epistemic_inside, 5)], ["Epistemic outside the data", num(r.summary.epistemic_outside, 5)]]);
      }
      foot(out, r);
    },
    tail(out, r) {
      provenance(out, r);
      table(out, "Extreme standardised quantiles", [{ label: "Level", get: (x) => String(x.level) }, { label: "EVT (generalised Pareto)", num: true, get: (x) => num(x.evt, 3) }, { label: "Gaussian", num: true, get: (x) => num(x.gaussian, 3) }, { label: "Empirical", num: true, get: (x) => num(x.empirical, 3) }, { label: "Truth", num: true, get: (x) => (x.truth === undefined ? "unknown" : num(x.truth, 3)) }], r.quantiles, "dist-tail-quantiles");
      const rows = []; for (const k of Object.keys(r.backtest)) for (const lv of Object.keys(r.backtest[k])) rows.push({ method: k, level: lv, ...r.backtest[k][lv] });
      table(out, "Out-of-sample exceedances", [{ label: "Method", get: (x) => x.method }, { label: "Level", get: (x) => x.level }, { label: "Exceedance rate", num: true, get: (x) => pct(x.rate, 2) }, { label: "Count", num: true, get: (x) => String(x.exceedances) }, { label: "Kupiec p", num: true, get: (x) => pv(x.kupiec_p) }, { label: "Shortfall test p", num: true, get: (x) => (x.es_test_p_two_sided === undefined ? "" : pv(x.es_test_p_two_sided)) }], rows, "dist-tail-backtest");
      h("p", "hint", out, `Generalised Pareto fit: lower tail xi ${num(r.evt.lower.xi, 2)} (se ${num(r.evt.lower.xi_se, 2)}) from ${r.evt.lower.n_exceedances} exceedances; ${r.evt.note}`); foot(out, r);
    },
    joint(out, r) {
      provenance(out, r);
      const e = r.energy_score; table(out, `Energy score on (return, log volatility), ${r.n_origins} origins, horizon ${r.horizon}`, [{ label: "Forecast", get: (k) => k }, { label: "Energy score", num: true, get: (k) => num(e[k], 4) }, { label: "CRPS of the return", num: true, get: (k) => num(r.crps_R[k], 5) }, { label: "CRPS of log volatility", num: true, get: (k) => num(r.crps_logV[k], 4) }], Object.keys(e), "dist-joint");
      const s = r.summary_latest; h("p", "hint", out, `Latest joint forecast: correlation of return and log volatility ${num(s.corr_R_logV, 3)} (Spearman ${num(s.spearman_R_logV, 3)}); inside the worst 10% of returns ${num(s.corr_R_logV_worst10pct, 3)}. Negative means falls come with higher volatility (the leverage effect).`);
      Q.chartCard(out, "Joint forecast of return and volatility", "500 simulated (cumulative return, log realised volatility) pairs from the latest state.", { draw: (b) => C.scatter(b, { points: r.scatter.map((p) => ({ x: p[0], y: p[1], r: 2, color: css("--s1") })), xFormat: (v) => (100 * v).toFixed(1) + "%", yFormat: (v) => v.toFixed(2), xLabel: "Cumulative return", yLabel: "log realised volatility", height: 280, label: "Joint return and volatility" }) });
      foot(out, r);
    },
    multivariate(out, r) {
      provenance(out, r); const names = Object.keys(r.models);
      table(out, `One-step-ahead scores, ${r.n_origins} origins, ${r.dimension} assets (lower is better)`, [{ label: "Model", get: (m) => m }, { label: "Log score", num: true, get: (m) => (r.models[m].log_score === undefined ? "n/a" : num(r.models[m].log_score, 3)) }, { label: "Energy score", num: true, get: (m) => (r.models[m].energy_score === undefined ? "n/a" : num(r.models[m].energy_score, 5)) }, { label: "Variogram score", num: true, get: (m) => (r.models[m].variogram_score === undefined ? "n/a" : num(r.models[m].variogram_score, 6)) }, { label: "Mahalanobis PIT KS p", num: true, get: (m) => (r.models[m].mahalanobis_pit_ks_p === undefined ? "n/a" : pv(r.models[m].mahalanobis_pit_ks_p)) }], names, "dist-mv");
      foot(out, r);
    },
    bayes(out, r) {
      provenance(out, r); h("p", "", out, r.reading || "");
      if (r.method_kind === "sbc") table(out, `Rank uniformity of the true parameters (${r.n_rep} replications)`, [{ label: "Parameter", get: (k) => k }, { label: "Chi-square", num: true, get: (k) => num(r.parameters[k].chi2, 2) }, { label: "p", num: true, get: (k) => pv(r.parameters[k].p_value) }], Object.keys(r.parameters), "dist-sbc");
      else if (r.method_kind === "ppc") table(out, `Posterior-predictive checks (planted misfit: ${r.misfit_planted})`, [{ label: "Statistic", get: (k) => k }, { label: "Observed", num: true, get: (k) => num(r.statistics[k].observed, 4) }, { label: "Replicated mean", num: true, get: (k) => num(r.statistics[k].replicated_mean, 4) }, { label: "Bayesian p", num: true, get: (k) => num(r.statistics[k].p_value, 3) }, { label: "Flag", get: (k) => (r.statistics[k].flag ? "MISFIT" : "") }], Object.keys(r.statistics), "dist-ppc");
      else table(out, "Predictive variance by distance from the data", [{ label: "Point", get: (i) => ["at the centre", "3 sd out", "6 sd out"][i] }, { label: "Aleatoric", num: true, get: (i) => num(r.aleatoric[i], 4) }, { label: "Epistemic", num: true, get: (i) => num(r.epistemic[i], 4) }], [0, 1, 2], "dist-decompose");
      foot(out, r);
    },
    portfolio(out, r) {
      provenance(out, r); for (const x of r.reading || []) h("p", "", out, x);
      if (r.method_kind === "net") {
        const names = Object.keys(r.rows).sort((a, b) => (r.rows[b].net_sharpe ?? -9) - (r.rows[a].net_sharpe ?? -9));
        table(out, `Net-of-cost books (${r.n_decisions} decisions, ${r.evaluation_first_day} to ${r.evaluation_last_day}, ${num(r.cost_bps, 1)} bps)`, [{ label: "Book", get: (k) => k }, { label: "Family", get: (k) => (r.rows[k].family.startsWith("baseline") ? "no forecaster" : "forecast distribution") },
          { label: "Net Sharpe", num: true, get: (k) => num(r.rows[k].net_sharpe, 2) }, { label: "Net return / yr", num: true, get: (k) => pct(r.rows[k].net_ann_return, 1) }, { label: "Vol / yr", num: true, get: (k) => pct(r.rows[k].net_ann_vol, 1) },
          { label: "Turnover / yr", num: true, get: (k) => num(r.rows[k].annual_turnover, 2) }, { label: "Cost bps / yr", num: true, get: (k) => num(r.rows[k].cost_drag_bps_per_year, 1) }, { label: "Net Sharpe at 25 bps", num: true, get: (k) => num((r.rows[k].net_sharpe_by_cost_bps || {})["25"], 2) },
          { label: "Sharpe minus equal weight (Holm p)", num: true, get: (k) => { const t = r.rows[k].sharpe_vs_equal_weight; return t ? `${num(t.difference, 2)} (${num(t.holm_p, 3)})` : "reference"; } }], names, "dist-net-books");
        const pairs = Object.keys(r.sharpe_tests.pairs).filter((k) => !k.endsWith("vs equal_weight"));
        if (pairs.length) table(out, `What the distribution adds: paired Sharpe differences (Holm-adjusted over ${r.sharpe_tests.family_size} tests)`, [{ label: "Contrast", get: (k) => k }, { label: "Sharpe difference", num: true, get: (k) => num(r.sharpe_tests.pairs[k].difference, 2) },
          { label: "90% interval", num: true, get: (k) => `${num(r.sharpe_tests.pairs[k].ci_lower_5pct, 2)} to ${num(r.sharpe_tests.pairs[k].ci_upper_95pct, 2)}` }, { label: "Holm p", num: true, get: (k) => num(r.sharpe_tests.pairs[k].holm_p, 3) }], pairs, "dist-net-contrasts");
        const sm = r.summary;
        h("p", "hint", out, `Multiple testing over ${sm.n_candidates_tested} candidates: e-BH rejections ${sm.e_bh_rejections}, HAC with Benjamini-Hochberg ${sm.hac_bh_rejections}, White reality check p ${sm.reality_check_p === null ? "n/a" : num(sm.reality_check_p, 2)}; Holm-significant Sharpe differences ${sm.sharpe_tests_holm_significant} of ${sm.sharpe_family_size}. ${sm.n_distributional_above_equal_weight} of ${sm.n_distributional} distribution-driven books have a higher net Sharpe than equal weight on this path, ${sm.n_distributional_above_best_baseline} beat the best book with no forecaster.`);
      } else if (r.method_kind === "study") {
        const bk = Object.keys(r.books);
        table(out, `Books evaluated on the TRUE law (${r.n_rep} replications of ${r.n_train} observations)`, [{ label: "Book", get: (k) => k }, { label: "Mean", num: true, get: (k) => num(r.books[k].mean, 4) }, { label: "Std", num: true, get: (k) => num(r.books[k].std, 4) }, { label: "CVaR 95% of loss", num: true, get: (k) => num(r.books[k].cvar, 4) }, { label: "Worst 0.1%", num: true, get: (k) => num(r.books[k]["worst_0.1pct"], 3) }, { label: "CRRA certainty equivalent", num: true, get: (k) => num(r.books[k].crra_certainty_equivalent, 5) }, { label: "Mean weights", get: (k) => r.books[k].mean_weights.map((w) => w.toFixed(2)).join(" / ") }], bk, "dist-books");
        const d = r.utility_minus_point_ce; h("p", "hint", out, `Utility book minus point-forecast book, certainty equivalent: ${num(d.mean, 6)} (standard error ${num(d.se, 6)}; the utility book was better in ${pct(d.share_replications_utility_better, 0)} of replications). A difference within a couple of standard errors is not an established gain.`);
      } else {
        table(out, "Books for your forecast distributions", [{ label: "Asset", get: (i) => `asset ${i}` }, { label: "Mean-variance (point)", num: true, get: (i) => pct(r.books.mean_variance[i]) }, { label: "CRRA utility (distribution)", num: true, get: (i) => pct(r.books.utility[i]) }, { label: "CVaR (a different preference)", num: true, get: (i) => pct(r.books.cvar[i]) }, { label: "Scenario skew", num: true, get: (i) => num(r.scenario_moments.skew[i], 2) }], r.books.utility.map((_, i) => i), "dist-books");
        h("p", "", out, r.decision_differs_from_point_forecast ? "The distribution CHANGES the decision relative to a point forecast." : "The distribution does not change the decision: the point-forecast book is (nearly) the same.");
      }
      foot(out, r);
    },
    audit(out, r) {
      provenance(out, r);
      const b = h("div", "banner " + (r.passed ? "ok" : "err"), out, r.passed ? `Point-in-time audit passed: rewriting every return after day ${(r.cuts_checked || [r.cut_effective]).join(" and after day ")} changed no forecast issued up to the cut (${r.origins_compared} origins compared, largest difference ${r.max_abs_difference}).` : `Point-in-time audit FAILED: largest difference ${r.max_abs_difference} over ${r.origins_compared} origins.`); b.dataset.role = "dist-audit"; foot(out, r);
    },
    evidence(out, r) {
      provenance(out, r);
      table(out, null, [{ label: "Quantity", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => x[1] }], [["Verdict", r.verdict], ["Mean score difference (A - B)", num(r.mean_score_difference, 5)], ["Anytime-valid", r.anytime_valid ? "yes" : "NO: the bound came from the data"], ["Bound", num(r.bound, 4)], ["Clipped differences", String(r.clipped_differences)], ["Diebold-Mariano p", pv(r.diebold_mariano.p_value)]], "dist-evidence");
      lines(out, "Log e-values", "Evidence against the null that the forecasters are equally good: A better and B better (log scale; the threshold is log(2/alpha)).", r.log_e_a_better.map((_, i) => i + 1), [{ name: "A better", values: r.log_e_a_better }, { name: "B better", values: r.log_e_b_better }], (v) => num(v, 2)); foot(out, r);
    },
  };
})();
