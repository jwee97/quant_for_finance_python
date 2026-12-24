/* Bayesian regimes and changepoints, mounted on the Market Regime Lab by regime.js (``Q.regimeBayes(root)``).

   Every number comes from /api/regimes/bayes/* (src/models/regime_bayes.py, regime_hmm.py, regime_smc.py, regime_breaks.py, regime_policy.py, regime_sim.py). Each chart says whether its probabilities are FILTERED (row t uses data up to t:
   real-time) or SMOOTHED (the whole sample: retrospective, never tradeable); a filter whose parameters were fitted on the whole sample is called out as such. Only the train and validation segments of a saved experiment are offered. The
   simulation studies are synthetic and are labelled as such; the historical illustration reports what the detectors say and scores nothing. */
(() => {
  "use strict";
  const Q = window.QL, { h, api, css } = Q, C = Q.C;
  const MODES = [["bocpd", "Bayesian online changepoint detection"], ["hmm", "Hidden Markov / sticky / semi-Markov / time-varying transitions"], ["hierarchical", "Hierarchical Bayesian regimes (Gibbs sampler)"], ["switching", "Switching state space (GPB1, GPB2, IMM)"],
    ["smc", "Particle filter (stochastic volatility, regimes)"], ["breaks", "Structural breaks"], ["policy", "Retraining, risk and execution recommendations"], ["simulate", "Studies on simulated regimes (synthetic truth)"], ["illustration", "Historical illustration (nothing scored)"]];
  const STUDIES = [["detection", "Changepoint detection: delay, false alarms, F1"], ["hazard", "Hazard recovery"], ["hmm_recovery", "HMM / HSMM parameter recovery"], ["calibration", "Calibration of filtered probabilities"], ["smoothing_bias", "Bias of trading on smoothed probabilities"]];
  const S = { mode: "bocpd", catalog: null, runs: null, form: { source: "ticker", ticker: "SPY", start: "2015-01-01", end: "", exp: "", segment: "validation", values: "", model: "student_t", hazard: "constant", meanRun: "100", shape: "1.5", scale: "100", burn: "30", shortRun: "5", threshold: "0.5",
    hmmModel: "sticky", states: "2", kappa: "20", maxDur: "30", fitFraction: "0.6", L: "4", alpha: "5", gammaH: "2", iters: "200", method: "gpb2", qLow: "0.01", qHigh: "0.5", rObs: "0.5", smcModel: "sv", smcMethod: "bootstrap", particles: "1000", repeats: "1",
    tests: new Set(["supf", "cusum", "bai_perron", "page"]), maxBreaks: "4", budgets: "1.0, 0.4", side: "derisk", study: "detection", nSims: "10", illTicker: "SPY", illStart: "2006-01-01", illEnd: "" } };
  const simpleTable = (parent, cols, rows) => { Q.simpleTable(parent, cols, rows); return parent.lastElementChild; };
  const num = (v, d = 3) => (v === null || v === undefined || !isFinite(v) ? "n/a" : Q.num(v, d));
  const pct = (v, d = 0) => (v === null || v === undefined || !isFinite(v) ? "n/a" : (100 * v).toFixed(d) + "%");

  Q.regimeBayes = (root) => {
    const card = h("div", "card", root); card.dataset.role = "regime-bayes-card";
    h("h3", "", card, "Bayesian changepoints and regime models");
    h("p", "note", card, "Online changepoint detection, Markov and semi-Markov regime models, particle filters and structural-break tests. Every probability is labelled FILTERED (uses data up to its date: real-time) or SMOOTHED (uses the whole sample: "
      + "retrospective, never tradeable). A series can be an offline ticker, a saved experiment's train or validation returns, or numbers you type. Studies on simulated data are marked synthetic; the historical illustration scores nothing.");
    const f = S.form, row = h("div", "params", card), out = h("div", "stack", card); out.dataset.role = "rb-results"; out.setAttribute("aria-live", "polite");
    { const hint = h("p", "hint", out, "Nothing run yet: set the inputs and press Run."); hint.dataset.role = "empty-hint"; new MutationObserver(() => { if (out.children.length > 1 && hint.parentNode === out) hint.remove(); }).observe(out, { childList: true }); }
    if (Q.refsBox) Q.refsBox(card, () => S.catalog);
    const status = h("span", "hint", card, "");
    const sel = (label, key, options, on) => { const l = h("label", "f", row, label), s = h("select", "", l); s.dataset.key = key; for (const [v, t] of options) { const o = h("option", "", s, t); o.value = v; if (String(f[key]) === String(v)) o.selected = true; } s.addEventListener("change", () => { f[key] = s.value; if (on) on(); }); return s; };
    const inp = (label, key, type = "number", step = "any") => { const l = h("label", "f", row, label), i = h("input", "", l); i.dataset.key = key; i.type = type; if (step && type === "number") i.step = step; i.value = f[key]; i.addEventListener("input", () => { f[key] = i.value; }); return i; };
    const expOptions = () => (S.runs || []).slice(0, 80).map((r) => [r.id, `${r.name || r.id} · ${r.model || ""}`]);
    const sourceControls = () => {
      sel("Series", "source", [["ticker", "A ticker from the offline price store (historical)"], ["experiment", "A saved experiment's daily returns"], ["values", "Numbers I type"]], mk);
      if (f.source === "ticker") { sel("Ticker", "ticker", ((S.catalog && S.catalog.tickers) || ["SPY"]).map((t) => [t, t])); inp("First day", "start", "date"); inp("Last day (optional)", "end", "date"); }
      else if (f.source === "experiment") { if (!expOptions().length) h("p", "note", row, "No saved experiment yet: train one in the Machine Learning Lab."); sel("Experiment", "exp", expOptions()); sel("Segment", "segment", [["validation", "Validation"], ["train", "Training (in-sample)"]]); }
      else { const l = h("label", "f wide", row, "Values (one per line or comma separated)"), t = h("textarea", "", l); t.dataset.key = "values"; t.rows = 3; t.value = f.values; t.addEventListener("input", () => { f.values = t.value; }); }
    };
    const srcBody = () => {
      if (f.source === "ticker") { if (!f.ticker) throw new Error("Choose a ticker"); const b = { ticker: f.ticker }; if (f.start) b.start = f.start; if (f.end) b.end = f.end; return b; }
      if (f.source === "experiment") { if (!f.exp) throw new Error("Choose a saved experiment"); return { experiment: f.exp, segment: f.segment }; }
      const v = f.values.split(/[\s,;]+/).filter(Boolean).map(Number); if (v.length < 30 || v.some((x) => !isFinite(x))) throw new Error("Enter at least 30 numbers"); return { values: v };
    };
    const N = (key, label) => { const v = Number(f[key]); if (!isFinite(v)) throw new Error(`${label} must be a number`); return v; };
    const mk = () => {
      row.replaceChildren();
      sel("Analysis", "mode", MODES, () => { S.mode = f.mode; mk(); out.replaceChildren(); }); f.mode = S.mode;
      const m = S.mode;
      if (!["simulate", "illustration"].includes(m)) sourceControls();
      if (m === "bocpd") {
        sel("Predictive model", "model", [["student_t", "Student-t (unknown mean and variance)"], ["gaussian", "Gaussian (known variance)"], ["multivariate", "Multivariate Student-t (SPY, TLT and GLD returns)"]]);
        sel("Hazard", "hazard", [["constant", "Constant (mean run length)"], ["weibull", "Weibull: run-length dependent"], ["learned_constant", "Learned by marginal likelihood (constant)"], ["learned_weibull", "Learned by marginal likelihood (Weibull)"]], mk);
        if (f.hazard === "constant" || f.hazard === "weibull") inp("Mean run length (days)", "meanRun");
        if (f.hazard === "weibull") { inp("Weibull shape", "shape"); inp("Weibull scale", "scale"); }
        inp("Burn-in observations for the prior", "burn"); inp("Short run window s: P(run length ≤ s)", "shortRun"); inp("Alarm threshold on that mass", "threshold");
      }
      if (m === "hmm") {
        sel("Model", "hmmModel", [["hmm", "Hidden Markov model"], ["sticky", "Sticky HMM (Dirichlet prior on staying)"], ["hsmm", "Hidden semi-Markov (explicit durations)"], ["tvtp", "Time-varying transition probabilities (trailing volatility)"]], mk);
        sel("States", "states", [["2", "2 (calm, stressed)"], ["3", "3 (calm, middle, stressed)"]]);
        if (f.hmmModel === "sticky") inp("Stickiness kappa (pseudo-counts on staying)", "kappa");
        if (f.hmmModel === "hsmm") inp("Longest duration modelled (days)", "maxDur");
        sel("Fit the model on", "fitFraction", [["1", "The whole series (a description: parameters see the future)"], ["0.6", "The first 60%, filter the rest (out of sample)"], ["0.4", "The first 40%, filter the rest (out of sample)"]]);
      }
      if (m === "hierarchical") { inp("States in the truncation (L)", "L"); inp("Concentration alpha", "alpha"); inp("Stickiness kappa", "kappa"); inp("Global concentration gamma", "gammaH"); inp("Iterations (the first 40% are burn-in; 60 to 400)", "iters"); }
      if (m === "switching") { sel("Filter shown", "method", [["gpb2", "GPB2 (Kim filter)"], ["gpb1", "GPB1"], ["imm", "IMM"]]); inp("Calm state-noise variance (× series variance)", "qLow"); inp("Stressed state-noise variance (× series variance)", "qHigh"); inp("Observation-noise variance (× series variance)", "rObs"); }
      if (m === "smc") { sel("Model", "smcModel", [["sv", "Stochastic volatility"], ["regime_sv", "Regime-switching stochastic volatility"]]); sel("Filter", "smcMethod", [["bootstrap", "Bootstrap"], ["auxiliary", "Auxiliary"]]); inp("Particles", "particles"); inp("Independent repeats (Monte Carlo error)", "repeats"); }
      if (m === "breaks") {
        const l = h("label", "f wide", row, "Tests"), box = h("div", "chips", l); box.dataset.key = "tests";
        for (const [v, t] of [["chow", "Chow at the middle"], ["supf", "sup-F (unknown date)"], ["cusum", "OLS-CUSUM"], ["page", "Page CUSUM (online)"], ["bai_perron", "Bai-Perron-style segmentation"]]) { const lab = h("label", "inline", box), cb = h("input", "", lab); cb.type = "checkbox"; cb.value = v; cb.checked = f.tests.has(v); cb.addEventListener("change", () => { if (cb.checked) f.tests.add(v); else f.tests.delete(v); }); lab.appendChild(document.createTextNode(" " + t)); }
        inp("Most breaks searched", "maxBreaks");
      }
      if (m === "policy") { inp("Risk multipliers: calm, stressed", "budgets", "text", null); sel("The trade to execute is", "side", [["derisk", "Risk-reducing"], ["add_risk", "Risk-adding"], ["neutral", "Neutral"]]); inp("Alarm threshold", "threshold"); }
      if (m === "simulate") { sel("Study", "study", STUDIES); inp("Simulations (capped per study)", "nSims"); }
      if (m === "illustration") { sel("Ticker", "illTicker", ((S.catalog && S.catalog.tickers) || ["SPY"]).map((t) => [t, t])); inp("First day", "illStart", "date"); inp("Last day (optional)", "illEnd", "date"); }
      const go = h("button", "btn primary", row, "Run"); go.type = "button"; go.dataset.role = "rb-run"; go.addEventListener("click", () => run(go));
    };
    const SHOW = { bocpd: showBocpd, hmm: showHmm, hierarchical: showHier, switching: showSwitching, smc: showSmc, breaks: showBreaks, policy: showPolicy, simulate: showStudy, illustration: showIllustration };
    const present = (out, m, res) => {
      if (res && res.notes) for (const n of res.notes) h("p", "hint", out, n);
      if (res && ["bocpd", "hmm", "hierarchical", "switching", "smc", "breaks"].includes(m)) regimeHandoffs(out, f, m, res);
    };
    const run = async (go) => {
      out.replaceChildren(); status.textContent = "Computing…"; go.disabled = true;
      try {
        const m = S.mode, P = "/api/regimes/bayes/"; let res;
        const call = (path, body) => { S.posted = { path, body }; return api(path, body); };                  // the exact request that produced the result: it is what a hand-off fingerprints
        if (m === "bocpd") {
          const body = { ...(f.model === "multivariate" ? { tickers: ["SPY", "TLT", "GLD"], start: f.source === "ticker" ? f.start || undefined : undefined, end: f.end || undefined } : srcBody()), model: f.model, hazard: f.hazard, burn_in: N("burn", "Burn-in"), short_run: N("shortRun", "Short run window"), threshold: N("threshold", "Threshold") };
          if (f.hazard === "constant" || f.hazard === "weibull") body.mean_run = N("meanRun", "Mean run length");
          if (f.hazard === "weibull") Object.assign(body, { shape: N("shape", "Shape"), scale: N("scale", "Scale") });
          res = await call(P + "bocpd", body); showBocpd(out, res);
        } else if (m === "hmm") {
          res = await call(P + "hmm", { ...srcBody(), model: f.hmmModel, n_states: +f.states, kappa: N("kappa", "Kappa"), max_duration: N("maxDur", "Longest duration"), fit_fraction: +f.fitFraction }); showHmm(out, res);
        } else if (m === "hierarchical") {
          res = await call(P + "hierarchical", { ...srcBody(), L: N("L", "L"), alpha: N("alpha", "Alpha"), kappa: N("kappa", "Kappa"), gamma: N("gammaH", "Gamma"), n_iter: N("iters", "Iterations") }); showHier(out, res);
        } else if (m === "switching") {
          res = await call(P + "switching", { ...srcBody(), method: f.method, q_low: N("qLow", "Calm variance"), q_high: N("qHigh", "Stressed variance"), r: N("rObs", "Observation variance") }); showSwitching(out, res);
        } else if (m === "smc") {
          res = await call(P + "smc", { ...srcBody(), model: f.smcModel, method: f.smcMethod, n_particles: N("particles", "Particles"), repeats: N("repeats", "Repeats") }); showSmc(out, res);
        } else if (m === "breaks") {
          if (!f.tests.size) throw new Error("Choose at least one test");
          res = await call(P + "breaks", { ...srcBody(), tests: [...f.tests], max_breaks: N("maxBreaks", "Most breaks"), h: 8.0 }); showBreaks(out, res);
        } else if (m === "policy") {
          const b = f.budgets.split(/[\s,;]+/).filter(Boolean).map(Number); if (b.length !== 2 || b.some((x) => !isFinite(x))) throw new Error("Give two risk multipliers: calm, stressed");
          res = await call(P + "policy", { ...srcBody(), budgets: b, side: f.side, threshold: N("threshold", "Threshold") }); showPolicy(out, res);
        } else if (m === "simulate") {
          res = await call(P + "simulate", { study: f.study, n_sims: N("nSims", "Simulations") }); showStudy(out, res);
        } else {
          res = await call(P + "illustration", { ticker: f.illTicker, start: f.illStart || undefined, end: f.illEnd || undefined }); showIllustration(out, res);
        }
        S.last = { mode: m, res, posted: S.posted };                                                              // kept when the page is left and opened again (the form already is)
        present(out, m, res);
      } catch (e) { const b = h("div", "banner err", out, e.message); b.dataset.role = "rb-error"; b.setAttribute("role", "alert"); b.scrollIntoView && b.scrollIntoView({ block: "nearest" }); }
      status.textContent = ""; go.disabled = false;
    };
    if (S.last && S.last.mode === S.mode && SHOW[S.last.mode]) { try { SHOW[S.last.mode](out, S.last.res); present(out, S.last.mode, S.last.res); } catch (e) { out.replaceChildren(); S.last = null; } }
    if (S.catalog === null) { S.catalog = false; api("/api/regimes/bayes/catalog").then((c) => { S.catalog = c; mk(); }, () => { S.catalog = {}; mk(); }); }
    if (S.runs === null) { S.runs = []; api("/api/ml/experiments").then((d) => { S.runs = d.rows || []; if (!f.exp && S.runs.length) f.exp = S.runs[0].id; mk(); }, () => mk()); }
    if (!f.exp && (S.runs || []).length) f.exp = S.runs[0].id;
    mk();
  };

  /* Hand-offs from the regime study to the other workspaces that use regimes. Settings only: the filtered regime path is NOT passed on (the portfolio engine and the alpha lab fit their own models on their own
     windows; there is no point-in-time field for an external regime path), and a series of numbers typed here is refused by the receivers. */
  function regimeHandoffs(out, f, mode, res) {
    if (!Q.handoffRow) return;
    const prov = f.source === "values" ? "user_file" : "platform", box = h("div", "card", out); box.dataset.role = "rb-handoffs";
    h("h4", "", box, "Use regimes in other workspaces");
    let allocation, means;
    const posted = () => (S.last && S.last.posted) || S.posted || null;                                    // the sender fingerprint covers {path, body} of the request that was posted, not a summary
    const path = mode === "hmm" && res && res.handoff_path && res.handoff_path.available ? res.handoff_path : null;                      // only REAL-TIME filtered rows (after the fitting window) are ever offered
    const pathFields = () => (path ? { regime_path_text: path.text, regime_path_kind: path.kind, regime_path_ref: `${f.hmmModel} ${f.ticker || f.source} fit ${f.fitFraction}`.slice(0, 60) } : {});
    Q.handoffRow(box, { id: "regime_to_pfe", label: "Regime-conditioned allocation in Portfolio construction",
      controls: (row) => { const l = h("label", "f", row, "Allocation"); allocation = h("select", "", l); allocation.dataset.handoffKey = "mode"; for (const [v, t] of [["mixture", "Mixture of regime books"], ["blend", "Blend"], ["current", "Current regime"]]) h("option", "", allocation, t).value = v;
        const c = h("label", "inline", row, " Regime-conditional means"); means = h("input", "", c); means.type = "checkbox"; means.dataset.handoffKey = "use_means"; },
      build: () => ({ fields: { mode: allocation.value, n_states: path ? path.n_states : Math.min(3, Math.max(2, Math.round(+f.states || 2))), use_means: !!means.checked, source: "platform", ...pathFields() }, provenance: prov,
        request: posted(), label: `${f.source} series, ${mode}${path ? ", filtered path to " + path.last : ""}` }) });
    Q.handoffRow(box, { id: "regime_to_alpha", label: "Regime-conditioned alpha weighting in the Alpha Lab", build: () => ({ fields: { source: "platform", ...pathFields() }, provenance: prov, request: posted(), label: "regime-conditioned alpha weighting" }) });
    Q.handoffRow(box, { id: "regime_to_alpha_adaptive", label: "Adaptive (Bayesian) alpha combination in the Alpha Lab", build: () => ({ fields: { source: "platform" }, provenance: prov, request: posted(), label: "adaptive alpha combination" }) });
    h("p", "hint", box, path ? `These carry the settings, the data source (${prov}) and the ${path.rows} real-time FILTERED probability rows ${path.first} to ${path.last} (rows after the fitting window only): the receiver checks them against its own window and refuses a path dated after it.`
      : "These carry settings and the data source (" + prov + ") only. " + (mode === "hmm" && res && res.handoff_path ? "The probability path is not offered: " + res.handoff_path.reason : "Only a hidden-Markov study fitted on part of a platform series offers its real-time filtered path; every receiver otherwise fits its own model on its own window."));
  }
  /* ------------------------------------------------------------------ chart helpers */
  const badge = (card, kind) => { const b = h("span", "ev " + (kind === "filtered" ? "wf" : "is"), card._extra || card, kind === "filtered" ? "Filtered (real-time)" : kind === "filtered_partial" ? "Filtered: real-time only from the out-of-sample start" : kind === "filtered_insample" ? "Filtered with parameters fitted on the whole series (not real-time)" : kind === "smoothed" ? "Smoothed (retrospective)" : kind === "simulated" ? "Synthetic" : kind); b.dataset.role = "kind-" + kind; };
  const sampleIdx = (n, k = 60) => Array.from({ length: n }, (_, i) => i).filter((i) => i % Math.max(1, Math.ceil(n / k)) === 0);
  function lineCard(out, title, sub, r, series, o = {}) {
    const n = (series[0].values || []).length, dates = r.dates && r.dates.length === n ? r.dates : null, xs = dates ? null : (r.index && r.index.length === n ? r.index : Array.from({ length: n }, (_, i) => i));
    const card = Q.chartCard(out, title, sub, { wide: true,
      draw: (b) => C.line(b, { ...(dates ? { dates } : { xs, xFormat: (v) => String(Math.round(v)), xLabel: "Observation" }), series, yFormat: o.yFormat || ((v) => (+v).toPrecision(3)), tipFormat: o.tipFormat, ylim: o.ylim, vlines: o.vlines, regions: o.regions, baseline: o.baseline, height: o.height || 220, label: title }),
      table: (b) => Q.simpleTable(b, [{ label: dates ? "Date" : "Observation", get: (i) => (dates ? dates[i] : String(xs[i])) }, ...series.map((s) => ({ label: s.name, num: true, get: (i) => num(s.values[i], 3) }))], sampleIdx(n)) });
    if (o.kind) badge(card, o.kind);
    return card;
  }
  const alarmLines = (r, alarms) => (alarms || []).map((a) => (r.dates ? { x: a.date || r.dates[0], label: "" } : { x: a.index, label: "" })).filter((v) => v.x !== undefined && v.x !== null);
  const kv = (out, rows, role) => { const t = simpleTable(out, [{ label: "Measure", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => x[1] }], rows); if (role && t) t.dataset.role = role; return t; };
  const srcLine = (out, r) => { window.QL.declareOrigin(out, r); return h("p", "hint", out, `Source: ${r.source_description || r.source}. ${r.units ? "Units: " + r.units + "." : ""}`); };

  function heat(out, r, role) {
    const hm = r.heatmap, rows = hm.rows, edges = hm.bin_edges, nb = edges.length;
    const labels = edges.map((lo, i) => (i === nb - 1 ? `${lo}+` : edges[i + 1] - lo === 1 ? `${lo}` : `${lo}-${edges[i + 1] - 1}`));
    const card = Q.chartCard(out, "Run-length posterior (filtered)", "Each column is one date; each row a range of run lengths (days since the last change). A change shows as mass dropping to the short-run rows and then climbing back, one day at a time.", { wide: true,
      draw: (b) => {
        const cv = document.createElement("canvas"), W = Math.max(300, b.clientWidth || 600), Hh = 22 * nb + 24; cv.width = W; cv.height = Hh; cv.style.width = "100%"; cv.style.height = Hh + "px"; cv.setAttribute("role", "img"); cv.setAttribute("aria-label", "Run-length posterior heat map (filtered)"); b.appendChild(cv);
        const g = cv.getContext("2d"), col = css("--s1") || "#2a6fdb", cw = (W - 60) / rows.length; g.font = "11px sans-serif"; g.fillStyle = css("--ink-2") || "#555";
        for (let j = 0; j < nb; j++) { g.fillText(labels[j], 2, 18 + j * 22 + 12); }
        for (let i = 0; i < rows.length; i++) for (let j = 0; j < nb; j++) { const v = Math.min(1, Math.max(0, rows[i][j])); g.globalAlpha = Math.pow(v, 0.6); g.fillStyle = col; g.fillRect(52 + i * cw, 18 + j * 22, Math.ceil(cw) + 0.5, 20); }
        g.globalAlpha = 1; cv.dataset.cells = String(rows.length * nb);
      },
      table: (b) => Q.simpleTable(b, [{ label: "Date", get: (i) => (hm.dates ? hm.dates[i] : String(i)) }, ...labels.map((lb, j) => ({ label: "run " + lb, num: true, get: (i) => num(rows[i][j], 3) }))], sampleIdx(rows.length, 40)) });
    card.dataset.role = role || "rb-heatmap"; badge(card, "filtered");
  }

  /* ------------------------------------------------------------------ result renderers */
  function showBocpd(out, r) {
    srcLine(out, r);
    h("p", "note", out, `${r.reading} Predictive: ${r.model.predictive}. Hazard: ${r.hazard.family}${r.hazard.mean_run_length ? ` (mean run ${r.hazard.mean_run_length})` : r.hazard.shape ? ` (shape ${r.hazard.shape}, scale ${r.hazard.scale})` : ""}. ${r.alarms.length} alarm(s) at P(run ≤ ${r.short_run}) ≥ ${r.threshold}.`);
    const vl = alarmLines(r, r.alarms);
    lineCard(out, "Series with alarms", "Dashed lines mark the first date at which the filtered changepoint mass crossed the threshold (each used only data up to that date).", r, [{ name: "Series", color: css("--s1"), values: r.series }], { vlines: vl, kind: "filtered" }).dataset.role = "rb-series";
    lineCard(out, "Changepoint probability (filtered)", r.informative_change_probability ? "P(run length = 0) varies because the hazard depends on the age of the run." : "With a constant hazard P(run length = 0) is the hazard itself; the mass on short runs is what carries the evidence.", r,
      [{ name: "P(run length = 0)", color: css("--s2"), values: r.change_probability }, { name: `P(run length ≤ ${r.short_run})`, color: css("--s1"), values: r.short_run_mass }, { name: "Threshold", color: css("--neg"), dash: true, values: r.short_run_mass.map(() => r.threshold) }], { ylim: [0, 1], yFormat: (v) => pct(v), kind: "filtered" }).dataset.role = "rb-changeprob";
    heat(out, r);
    lineCard(out, "Expected run length (filtered)", "The posterior mean number of days since the last change.", r, [{ name: "E[run length]", color: css("--s1"), values: r.expected_run_length }, { name: "Most probable run length", color: css("--s2"), dash: true, values: r.map_run_length }], { kind: "filtered", yFormat: (v) => Math.round(v) }).dataset.role = "rb-runlength";
    const rec = r.retrain_recommendation; kv(out, [["Retraining recommendation (proposal only)", rec.action], ["Reason", rec.reason], ["Log marginal likelihood", num(r.log_marginal_likelihood, 2)], ["Posterior mass pruned", num(r.pruned_mass, 4)]], "rb-recommendation");
    if (r.hazard_learning) { const L = r.hazard_learning; h("p", "hint", out, L.note); simpleTable(out, [{ label: "Hazard", get: (x) => x.n }, { label: "Log marginal likelihood", num: true, get: (x) => num(x.l, 2) }, { label: "Weight at the end", num: true, get: (x) => num(x.w, 3) }], L.grid.map((g, i) => ({ n: g.family === "constant" ? `mean run ${g.mean_run_length}` : `Weibull shape ${g.shape}, scale ${g.scale}`, l: L.log_marginal[i], w: L.weights_final[i] }))).dataset.role = "rb-hazard-table"; }
  }

  /* The filtered line is split where the model stops seeing its own future: rows inside the fitting window were filtered with parameters fitted on them (not real-time); the rest are real-time. */
  function filteredSeries(f, values, r, colors) {
    if (f.realtime_from === null || f.realtime_from === undefined) return [{ name: "Filtered, parameters fitted on the whole series (not real-time)", color: colors[0], values }];
    const cut = Math.ceil(f.realtime_from / (r.stride || 1));
    return [{ name: "Filtered, inside the fitting window (not real-time)", color: colors[2], values: values.map((v, i) => (i <= cut ? v : null)) }, { name: "Filtered (real-time)", color: colors[0], values: values.map((v, i) => (i >= cut ? v : null)) }];
  }

  function probCharts(out, r) {
    const names = r.names, colors = [css("--s1"), css("--s2"), css("--s4")], hi = names.length - 1, f = r.filtered, s = r.smoothed;
    const col = (m, k) => m.map((p) => p[k]);
    const note = f.parameters === "estimated_full_sample" ? "The filter is causal but its parameters were fitted on the whole series: not tradeable as it stands. Fit on the first part to get real-time rows." : `Parameters fitted on rows 0 to ${r.fit_window.last}; rows from ${r.fit_window.out_of_sample_from} are out of sample.`;
    lineCard(out, `Probability of ${names[hi]}: filtered against smoothed`, `${note} The smoothed line uses later days and cannot be traded on; where they disagree the filtered line is what was knowable.`, r,
      filteredSeries(f, col(f.probabilities, hi), r, colors).concat([{ name: "Smoothed (retrospective, not tradeable)", color: colors[1], dash: true, values: col(s.probabilities, hi) }]), { ylim: [0, 1], yFormat: (v) => pct(v), kind: f.realtime_from === null ? "filtered_insample" : "filtered_partial", regions: r.fit_window.out_of_sample_from ? [{ from: r.dates ? r.dates[Math.min(r.dates.length - 1, Math.floor(r.fit_window.out_of_sample_from / r.stride))] : Math.floor(r.fit_window.out_of_sample_from / r.stride), to: r.dates ? r.dates[r.dates.length - 1] : r.series.length - 1, name: "out of sample" }] : [] }).dataset.role = "rb-filtered-smoothed";
    lineCard(out, "Regime uncertainty and probability of a change (filtered)", "Normalised entropy of the filtered regime probabilities (0 = certain, 1 = indifferent) and the probability that the regime changed today, given data up to today.", r,
      [{ name: "Entropy (normalised)", color: css("--s1"), values: f.entropy }, { name: "P(regime changed today)", color: css("--s2"), values: f.p_change }], { ylim: [0, 1], yFormat: (v) => pct(v), kind: "filtered" }).dataset.role = "rb-uncertainty";
  }

  function durationCard(out, r) {
    const d = r.durations, k = d.filtered_labels.states.concat([]);
    const card = h("div", "card", out); card.dataset.role = "rb-durations"; h("h3", "", card, "How long regimes last");
    h("p", "sub", card, "Empirical spells of the hard labels (the first spell is excluded as left-censored; the open last spell counts as censored), Kaplan-Meier survival, and censored geometric / Weibull fits. A Weibull shape above 1 means a rising hazard: regimes that have lasted are more likely to end.");
    for (const [title, sec] of [["Filtered labels", d.filtered_labels], ["Smoothed labels (retrospective)", d.smoothed_labels]]) {
      h("h4", "", card, title);
      Q.simpleTable(card, [{ label: "State", get: (x) => r.names[x.state] }, { label: "Spells", num: true, get: (x) => String(x.n_spells) }, { label: "Censored", num: true, get: (x) => String(x.n_censored) }, { label: "Mean (days)", num: true, get: (x) => num(x.mean_observed, 1) }, { label: "Median (KM)", num: true, get: (x) => (x.median_km === null || x.median_km === undefined ? "n/a" : String(x.median_km)) },
        { label: "Geometric mean duration", num: true, get: (x) => (x.geometric ? num(x.geometric.mean_duration, 1) : "n/a") }, { label: "Weibull shape (hazard)", num: true, get: (x) => (x.weibull ? `${num(x.weibull.shape, 2)} (${x.weibull.hazard_is})` : "n/a") }], sec.states);
    }
    if (d.model) {
      const grid = Array.from({ length: d.model.states[0].pmf.length }, (_, i) => i + 1);
      Q.chartCard(card, "Fitted duration distributions (semi-Markov)", "The model's probability of a segment lasting exactly d days, by regime (the tail is lumped at the longest duration).", { wide: true,
        draw: (b) => C.line(b, { xs: grid, xFormat: (v) => String(Math.round(v)), xLabel: "Duration (days)", series: d.model.states.map((s, i) => ({ name: r.names[i], color: [css("--s1"), css("--s2"), css("--s4")][i % 3], values: s.pmf })), yFormat: (v) => pct(v, 1), height: 200, label: "Duration distributions" }),
        table: (b) => Q.simpleTable(b, [{ label: "State", get: (x) => r.names[x.state] }, { label: "Mean duration", num: true, get: (x) => num(x.mean, 1) }, { label: "Median", num: true, get: (x) => String(x.median) }], d.model.states) }).dataset.role = "rb-duration-pmf";
    }
  }

  function showHmm(out, r) {
    srcLine(out, r);
    h("p", "note", out, `${r.model.toUpperCase()}: ${r.n} observations, ${r.n_states} states. Filtered and smoothed labels agree on ${pct(r.agreement_filtered_smoothed)} of days; ${pct(r.uncertain_share)} of days have no state above 60% (filtered).`);
    probCharts(out, r); durationCard(out, r);
    const p = r.parameters_fitted;
    simpleTable(out, [{ label: "State", get: (x) => x.n }, { label: "Mean", num: true, get: (x) => num(x.m, 4) }, { label: "Volatility (sd)", num: true, get: (x) => num(x.s, 4) }, { label: "Self-transition", num: true, get: (x) => (x.p === null ? "n/a" : num(x.p, 4)) }, { label: "Mean duration", num: true, get: (x) => (x.d === null ? "n/a" : num(x.d, 1)) }],
      r.names.map((n, i) => ({ n, m: p.means[i], s: p.sigma[i], p: p.stay ? p.stay[i] : null, d: p.mean_durations ? p.mean_durations[i] : (p.stay ? 1 / (1 - p.stay[i]) : null) }))).dataset.role = "rb-params";
    if (p.duration_note) h("p", "hint", out, p.duration_note);
  }

  function showHier(out, r) {
    srcLine(out, r);
    const act = Object.entries(r.n_active_states).map(([k, v]) => `${k} state(s): ${pct(v)}`).join("; ");
    h("p", "note", out, `Posterior over the number of occupied states: ${act}. Mean self-transition ${num(r.mean_self_transition.mean, 3)} (90% interval ${num(r.mean_self_transition.q05_q95[0], 3)} to ${num(r.mean_self_transition.q05_q95[1], 3)}). ${r.note}`);
    const K = r.probability_by_variance_rank[0].length, series = [];
    for (let k = 0; k < K; k++) series.push({ name: `State of variance rank ${k + 1}`, color: [css("--s1"), css("--s2"), css("--s4"), css("--s3")][k % 4], values: r.probability_by_variance_rank.map((p) => p[k]) });
    lineCard(out, "Posterior state membership (smoothed)", "The posterior probability that each day belongs to the state of each variance rank, over the Gibbs draws; it conditions on the whole sample.", r, series, { ylim: [0, 1], yFormat: (v) => pct(v), kind: "smoothed" }).dataset.role = "rb-hier-states";
    lineCard(out, "Posterior probability of a change today (smoothed)", "Share of draws in which today's state differs from yesterday's.", r, [{ name: "P(change)", color: css("--s2"), values: r.change_probability }], { ylim: [0, 1], yFormat: (v) => pct(v), kind: "smoothed" });
  }

  function showSwitching(out, r) {
    srcLine(out, r); h("p", "note", out, `${r.method.toUpperCase()}: ${r.approximation}. ${r.model.note}`); h("p", "hint", out, r.calibration.note);
    lineCard(out, "Probability of the high state-noise regime (filtered)", "Real-time: each value uses observations up to its date.", r, [{ name: r.method.toUpperCase(), color: css("--s1"), values: r.high_state_probability }], { ylim: [0, 1], yFormat: (v) => pct(v), kind: "filtered" }).dataset.role = "rb-switching";
    simpleTable(out, [{ label: "Method", get: (x) => x.m }, { label: "Log-likelihood (approximate)", num: true, get: (x) => num(x.l, 2) }, { label: "Largest probability difference from GPB2", num: true, get: (x) => num(x.d, 4) }], Object.keys(r.loglik_by_method).map((m) => ({ m: m.toUpperCase(), l: r.loglik_by_method[m], d: r.max_probability_difference_vs_gpb2[m] }))).dataset.role = "rb-switching-compare";
  }

  function showSmc(out, r) {
    srcLine(out, r); h("p", "hint", out, r.calibration.note);
    h("p", "note", out, `${r.method} particle filter, ${r.n_particles} particles, ${r.scheme} resampling. Log-likelihood ${r.loglik.map((v) => num(v, 1)).join(", ")}${r.loglik_mc_se !== null ? ` (Monte Carlo s.e. ${num(r.loglik_mc_se, 2)})` : " (run repeats > 1 to see the Monte Carlo error)"}; minimum ESS ${num(r.min_ess, 0)}; resampled on ${pct(r.resampled_share)} of days.`);
    lineCard(out, "Filtered volatility", "exp(h/2) at the filtered mean of the log-volatility h, against the absolute return.", r, [{ name: "Filtered volatility", color: css("--s1"), values: r.volatility }, { name: "|series|", color: css("--s2"), dash: true, values: r.series.map(Math.abs) }], { kind: "filtered" }).dataset.role = "rb-smc-vol";
    if (r.regime_probabilities) lineCard(out, "Probability of the high-volatility regime (filtered)", "Weighted share of particles in the high regime.", r, [{ name: "P(high regime)", color: css("--s1"), values: r.regime_probabilities }], { ylim: [0, 1], yFormat: (v) => pct(v), kind: "filtered" });
    lineCard(out, "Effective sample size", "Low values mean the weights have collapsed onto few particles; resampling restores them.", r, [{ name: "ESS", color: css("--s1"), values: r.ess }], { yFormat: (v) => Math.round(v) });
  }

  function showBreaks(out, r) {
    srcLine(out, r); h("p", "note", out, r.note);
    const R = r.results, rows = [];
    if (R.chow) rows.push(["Chow at the middle", `F = ${num(R.chow.F, 2)}, p = ${num(R.chow.p_value, 4)}`, "retrospective"]);
    if (R.supf) rows.push(["sup-F (unknown date)", `${num(R.supf.sup_f, 2)} at ${R.supf.date || "observation " + R.supf.break_index}; 5% critical value ${num(R.supf.critical_5pct_finite_sample, 2)} (simulated for this n), asymptotic Wald ${num(R.supf.critical_5pct_asymptotic_wald, 2)} → ${R.supf.reject_5pct ? "reject constancy" : "do not reject"}`, "retrospective"]);
    if (R.cusum) rows.push(["OLS-CUSUM", `${num(R.cusum.statistic, 2)} (5% critical ${num(R.cusum.critical_5pct, 3)}), p = ${num(R.cusum.p_value, 4)}, largest at ${R.cusum.date || "observation " + R.cusum.argmax}`, "retrospective"]);
    if (R.page) rows.push(["Page CUSUM", R.page.alarm_index === null ? "no alarm" : `${R.page.direction} shift alarm at ${R.page.alarm_date || "observation " + R.page.alarm_index}; change estimated near ${R.page.estimated_change_index}`, "online"]);
    if (R.bai_perron) { const bp = R.bai_perron; rows.push(["Segmentation (dynamic programming)", `BIC picks ${bp.selected.bic} break(s)${bp.selected.lwz !== null ? `, LWZ picks ${bp.selected.lwz}` : ""}: ${bp.segments.map((s) => `${s.start_date || s.start}–${s.end_date || s.end - 1} mean ${num(s.coef[0], 3)}`).join("; ")}`, "retrospective"]); }
    simpleTable(out, [{ label: "Test", get: (x) => x[0] }, { label: "Result", get: (x) => x[1] }, { label: "Information set", get: (x) => x[2] }], rows).dataset.role = "rb-break-table";
    const vl = [];
    if (R.bai_perron) for (const b of R.bai_perron.segments.slice(1)) vl.push({ x: r.dates ? b.start_date : b.start, label: "" });
    if (R.page && R.page.alarm_index !== null) vl.push({ x: r.dates ? R.page.alarm_date : R.page.alarm_index, label: "" });
    if (!r.dates) { /* numeric axis: indices are thinned by the stride */ }
    const card = lineCard(out, "Series with detected breaks", "Dashed lines: the selected Bai-Perron-style break dates (retrospective) and, if run, the first Page-CUSUM alarm (online).", Object.assign({}, r, { index: r.dates ? undefined : r.series.map((_, i) => i * r.stride) }), [{ name: "Series", color: css("--s1"), values: r.series }], { vlines: vl });
    card.dataset.role = "rb-break-series";
    if (R.supf) lineCard(out, "F statistic at each candidate break date", "The largest value is the sup-F statistic; compare it with the simulated critical value, not with an F table (the maximum over dates is not F distributed).", Object.assign({}, r, { dates: undefined, index: R.supf.path_index }),
      [{ name: "F at each date", color: css("--s1"), values: R.supf.f_path }, { name: "5% critical value (simulated)", color: css("--neg"), dash: true, values: R.supf.f_path.map(() => R.supf.critical_5pct_finite_sample) }], { yFormat: (v) => (+v).toFixed(1) }).dataset.role = "rb-supf";
  }

  function showPolicy(out, r) {
    srcLine(out, r); h("p", "note", out, r.claim);
    const p = r.regime_probabilities_now, u = r.regime_uncertainty_now;
    kv(out, [["As of", r.as_of || ("observation " + r.as_of_index)], ["Regime probabilities now (filtered)", Object.entries(p).map(([k, v]) => `${k} ${pct(v)}`).join(", ")], ["Normalised entropy / margin", `${num(u.normalised_entropy, 2)} / ${num(u.margin, 2)}`], ["Changepoint mass P(run ≤ 5)", pct(r.changepoint_short_run_mass_now)],
      ["Retraining (proposal only)", `${r.retrain.action}: ${r.retrain.reason}`], ["Risk scale", `${num(r.risk_scale.scale, 3)} (${r.risk_scale.reason})`], ["Execution urgency", `${num(r.execution_urgency.multiplier, 3)} (${r.execution_urgency.reason})`],
      ["Volatility-target scale (unit weight)", `${num(r.volatility_target.scale, 3)}${r.volatility_target.clipped ? " (bounded)" : ""}; mixture volatility ${pct(r.mixture_volatility_annualised_unit_weight, 1)} a year`], ["Parameters", r.parameters]], "rb-policy");
  }

  function showStudy(out, r) {
    h("p", "note", out, `Synthetic data with known regimes: ${r.study.replace("_", " ")}, ${r.n_sims} simulations${r.T ? " of " + r.T + " observations" : ""}. ${r.note || ""}`);
    const ms = (o) => (o && o.mean !== null && o.mean !== undefined ? `${num(o.mean, 3)} ± ${num(o.se, 3)}` : "n/a"), rows = [];
    if (r.study === "detection") rows.push(["Detection delay (days)", `${ms(r.delay)}, median ${num(r.delay.median, 1)}`], ["Precision / recall / F1 within " + r.margin + " days", `${ms(r.precision)} / ${ms(r.recall)} / ${ms(r.f1)}`], ["False alarms per 1000 days, with changes", ms(r.false_alarms_per_1000_under_change)], ["False alarms per 1000 days, no change", ms(r.false_alarms_per_1000_null)], ["True changes detected", `${r.detected_changes} of ${r.n_true_changes}`]);
    if (r.study === "hazard_recovery") rows.push(["True mean run length", String(r.true_mean_run)], ["Selected by marginal likelihood", r.selected.join(", ")], ["Within a factor of 2 of the truth", pct(r.share_within_factor_2)]);
    if (r.study === "hmm_recovery") rows.push(["Self-transition: mean abs. error", r.stay_abs_error.mean.map((v) => num(v, 4)).join(", ")], ["Volatility: mean abs. error", r.sigma_abs_error.mean.map((v) => num(v, 3)).join(", ")], ...(r.hsmm_mean_duration_relative_error ? [["HSMM mean duration: relative error", r.hsmm_mean_duration_relative_error.mean.map((v) => pct(v)).join(", ")]] : []));
    if (r.study === "smoothing_bias") rows.push(["Sharpe, filtered (implementable)", ms(r.annualised_sharpe.filtered)], ["Sharpe, smoothed (look-ahead)", ms(r.annualised_sharpe.smoothed)], ["Sharpe, knowing the true regimes", ms(r.annualised_sharpe.oracle)], ["Sharpe, buy and hold", ms(r.annualised_sharpe.buy_and_hold)], ["Smoothed minus filtered", ms(r.smoothed_minus_filtered)], ["Simulations where smoothed looks better", pct(r.share_of_sims_smoothed_better)]);
    if (rows.length) kv(out, rows, "rb-study-table");
    if (r.study === "calibration") {
      for (const k of ["filtered_true_parameters", "filtered_fitted_out_of_sample", "smoothed_true_parameters"]) {
        const c = r[k], card = Q.chartCard(out, `Reliability: ${k.replaceAll("_", " ")} (${c.probability_kind})`, `Expected calibration error ${num(c.ece, 4)}, Brier ${num(c.brier, 4)}, accuracy at 0.5 ${pct(c.accuracy_at_0_5)}. On the diagonal is calibrated.`, { wide: false,
          draw: (b) => C.line(b, { xs: c.reliability.map((x) => x.mean_probability), xFormat: (v) => pct(v), xLabel: "Mean predicted probability of the high regime", series: [{ name: "Observed frequency", color: css("--s1"), values: c.reliability.map((x) => x.frequency) }, { name: "Perfect calibration", color: css("--s2"), dash: true, values: c.reliability.map((x) => x.mean_probability) }], yFormat: (v) => pct(v), height: 200, label: "Reliability" }),
          table: (b) => Q.simpleTable(b, [{ label: "Bin", get: (x) => String(x.bin) }, { label: "n", num: true, get: (x) => String(x.n) }, { label: "Mean probability", num: true, get: (x) => num(x.mean_probability, 3) }, { label: "Frequency", num: true, get: (x) => num(x.frequency, 3) }, { label: "Wilson low", num: true, get: (x) => num(x.wilson_low, 3) }, { label: "Wilson high", num: true, get: (x) => num(x.wilson_high, 3) }], c.reliability) });
        badge(card, c.probability_kind);
      }
    }
  }

  function showIllustration(out, r) {
    h("p", "note", out, `${r.ticker}, ${r.first} to ${r.last} (${r.n} days). HISTORICAL ILLUSTRATION: ${r.note}`);
    const b = r.bocpd, hm = r.hmm;
    lineCard(out, "Changepoint mass P(run length ≤ " + b.short_run + ") (filtered)", `Alarms (first crossing of ${b.alarm_threshold}): ${b.alarm_dates.join(", ") || "none"}. Event dates are not used to score anything.`, { dates: b.dates }, [{ name: "Short-run mass", color: css("--s1"), values: b.short_run_mass }], { ylim: [0, 1], yFormat: (v) => pct(v), kind: "filtered", vlines: b.alarm_dates.map((d) => ({ x: d, label: "" })) }).dataset.role = "rb-ill-bocpd";
    lineCard(out, "Probability of the high-volatility state: filtered against smoothed", `Filtered: parameters fitted through ${hm.filtered_high_vol.fit_through}, out of sample from ${hm.filtered_high_vol.out_of_sample_from}. Smoothed: full-sample fit, retrospective.`, { dates: hm.dates },
      [{ name: "Filtered (real-time)", color: css("--s1"), values: hm.filtered_high_vol.values }, { name: "Smoothed (retrospective, not tradeable)", color: css("--s2"), dash: true, values: hm.smoothed_high_vol.values }], { ylim: [0, 1], yFormat: (v) => pct(v), kind: "filtered" }).dataset.role = "rb-ill-hmm";
  }
})();
