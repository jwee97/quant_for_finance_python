/* Covariance research card (MASTER_SPEC section 8). Mounted on the Stock Universe Explorer page by universe.js (``Q.covarianceResearch(root)``).

   Every number comes from /api/covariance/* (src/portfolio/cov_advanced.py, cov_compare.py, cov_spd.py, cov_realised.py, src/probability/dynamic_copula.py). The card shows, for one estimator, the eigenvalue spectrum before and after cleaning, the
   correlation matrix, the shrinkage intensities and the positive-definiteness check; compares estimators out of sample with paired HAC intervals; runs simulations with a known truth; and shows SPD geometry, regime mixtures,
   time-varying dependence and realised kernels. Each result says where its data came from (SIMULATED / platform / yours) and what the estimator assumes. Nothing here says that an estimator is better on markets without an interval. */
(() => {
  "use strict";
  const Q = window.QL, { h, api, css } = Q, C = Q.C;
  const num = (v, d = 3) => (v === null || v === undefined || !isFinite(v) ? "n/a" : Q.num(v, d));
  const sci = (v) => (v === null || v === undefined || !isFinite(v) ? "n/a" : Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5 ? Number(v).toExponential(2) : Q.num(v, 4));
  const TABS = [["estimate", "Estimator"], ["compare", "Compare out of sample"], ["study", "Simulation with a known truth"], ["geometry", "Geometry of the estimates"], ["mixture", "Regime mixture"], ["dependence", "Tail dependence over time"], ["realised", "Realised kernels (intraday)"]];
  const S = { tab: "estimate", cat: null, catError: "", busy: false, results: {}, errors: {},
    src: { source: "simulated", n_obs: "750", n_assets: "20", n_factors: "3", tails: "gaussian", nu: "5", seed: "0", sparse_pairs: false, tickers: "", rows: "1500", text: "" },
    est: { method: "nonlinear_shrinkage", window: "", params: {} }, cmp: { methods: new Set(["sample", "lw_constant_correlation", "nonlinear_shrinkage", "rmt_clipping"]), window: "252", step: "21", max_dates: "60", perturb: "0", long_only: false, baseline: "sample" },
    study: { methods: new Set(["sample", "lw_identity", "nonlinear_shrinkage", "rmt_clipping", "poet"]), n_assets: "30", n_obs: "90", n_rep: "12", tails: "gaussian", sparse_pairs: false },
    geo: { methods: new Set(["sample", "lw_constant_correlation", "rmt_clipping", "tyler"]), between: "sample|rmt_clipping" }, mix: { probs: "", kind: "arithmetic" },
    dep: { pair: "", window: "500", step: "63", q: "0.05", evaluate: true, min_train: "750" }, rl: { simulate: true, text: "", n: "23400", n_days: "2", noise_sd: "0.0002", daily_vol: "0.01", correlation: "0.5", kernel: "parzen" } };

  Q.covarianceResearch = (root) => {
    const card = h("div", "card", root); card.dataset.role = "cov-card";
    h("h3", "", card, "Covariance research");
    h("p", "note", card, "How the covariance matrix behind a portfolio is estimated, and how much the choice matters. Estimators range from shrinkage and random-matrix cleaning to factor, robust and Bayesian ones; a comparison out of sample with intervals tells how they behave on a "
      + "sample. Simulations with a known truth are labelled synthetic and show recovery of a known structure, not performance on markets. Realised kernels need intraday data, which the platform does not hold.");
    const tabs = h("div", "tabsmall", card); tabs.setAttribute("role", "tablist"); tabs.setAttribute("aria-label", "Covariance research views");
    const body = h("div", "stack", card); body.dataset.role = "cov-body";
    const draw = () => {
      tabs.replaceChildren();
      for (const [k, t] of TABS) { const b = h("button", "", tabs, t); b.type = "button"; b.dataset.tab = k; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", String(S.tab === k)); b.addEventListener("click", () => { S.tab = k; draw(); }); }
      body.replaceChildren();
      if (S.catError) { h("div", "banner err", body, S.catError); return; }
      if (!S.cat) { Q.loading ? Q.loading(body, "Loading the estimators…") : h("p", "hint", body, "Loading the estimators…"); return; }
      form(body, draw);
      const res = h("div", "stack", body); res.dataset.role = "cov-results"; res.setAttribute("aria-live", "polite");
      if (S.errors[S.tab]) h("div", "banner err", res, S.errors[S.tab]);
      else if (S.results[S.tab]) { try { SHOW[S.tab](res, S.results[S.tab]); } catch (e) { res.replaceChildren(); h("div", "banner err", res, "The result could not be drawn (the answer lacks a field this view needs): " + e.message).dataset.role = "cov-error"; } }
      else h("p", "hint", res, "Nothing run yet: choose the data and press Run.");
    };
    if (!S.cat && !S.catError) api("/api/covariance/catalog").then((c) => { S.cat = c; draw(); }, (e) => { S.catError = "The covariance service is not available: " + e.message + " (restart the app if it was just updated)."; draw(); });
    draw();
  };

  // ------------------------------------------------------------------------------------------------------------------------ the form
  const field = (parent, label, key, obj, opts = {}) => {
    const l = h("label", "f" + (opts.wide ? " wide" : ""), parent, label); if (opts.help) l.title = opts.help;
    if (opts.options) { const s = h("select", "", l); s.dataset.key = key; for (const [v, t] of opts.options) { const o = h("option", "", s, t); o.value = v; if (String(obj[key]) === String(v)) o.selected = true; } s.addEventListener("change", () => { obj[key] = s.value; if (opts.redraw) opts.redraw(); }); return s; }
    if (opts.check) { const i = h("input", "", l); i.type = "checkbox"; i.dataset.key = key; i.checked = !!obj[key]; i.addEventListener("change", () => { obj[key] = i.checked; }); return i; }
    if (opts.area) { const t = h("textarea", "", l); t.dataset.key = key; t.rows = opts.rows || 4; t.value = obj[key]; t.addEventListener("input", () => { obj[key] = t.value; }); return t; }
    const i = h("input", "", l); i.dataset.key = key; i.type = opts.type || "number"; if (opts.step) i.step = opts.step; i.value = obj[key]; i.addEventListener("input", () => { obj[key] = i.value; }); return i;
  };
  const picker = (parent, label, set, names, keyRole) => {
    const l = h("div", "f wide", parent); h("div", "hint", l, label); const box = h("div", "chips", l); box.dataset.key = keyRole;
    for (const m of names) { const lab = h("label", "inline", box), cb = h("input", "", lab); cb.type = "checkbox"; cb.value = m.name; cb.checked = set.has(m.name); cb.title = m.assumptions.join(" · "); cb.addEventListener("change", () => { if (cb.checked) set.add(m.name); else set.delete(m.name); }); lab.appendChild(document.createTextNode(" " + m.label)); }
  };
  function sourceForm(parent, redraw, needs) {
    const s = S.src, row = h("div", "params", parent);
    field(row, "Data", "source", s, { options: [["simulated", "Simulated factor model (synthetic, known truth)"], ["platform", "Platform daily prices (bundled files, historical)"], ["user", "My own returns (pasted)"]], redraw, wide: true });
    if (s.source === "simulated") {
      field(row, "Days", "n_obs", s); field(row, "Assets", "n_assets", s); field(row, "Factors", "n_factors", s); field(row, "Tails", "tails", s, { options: [["gaussian", "Gaussian"], ["student", "Student t"]], redraw });
      if (s.tails === "student") field(row, "Degrees of freedom", "nu", s, { step: "any" });
      field(row, "Seed", "seed", s); field(row, "Correlated residual pairs", "sparse_pairs", s, { check: true });
    } else if (s.source === "platform") {
      const names = (S.cat.platform_tickers || []).join(", ");
      field(row, `Tickers (blank = all: ${names || "none bundled"})`, "tickers", s, { type: "text", wide: true }); field(row, "Last rows", "rows", s);
    } else field(row, "Returns: one row per date (oldest first), numbers separated by commas, spaces or tabs; an optional first line of names", "text", s, { area: true, rows: 5, wide: true });
  }
  function sourceBody() {
    const s = S.src;
    if (s.source === "simulated") return { source: "simulated", n_obs: Number(s.n_obs), n_assets: Number(s.n_assets), n_factors: Number(s.n_factors), tails: s.tails, nu: Number(s.nu), seed: Number(s.seed), sparse_pairs: !!s.sparse_pairs };
    if (s.source === "platform") { const t = s.tickers.split(/[\s,;]+/).filter(Boolean); return { source: "platform", tickers: t.length ? t : undefined, rows: Number(s.rows) }; }
    const lines = s.text.split(/\n/).map((x) => x.trim()).filter(Boolean); if (!lines.length) throw new Error("Paste at least 30 rows of returns");
    const parse = (ln) => ln.split(/[\s,;\t]+/).filter(Boolean); let cols = null;
    if (parse(lines[0]).some((x) => !isFinite(Number(x)))) { cols = parse(lines[0]); lines.shift(); }
    const rows = lines.map((ln) => parse(ln).map(Number)); if (rows.some((r) => r.some((v) => !isFinite(v)))) throw new Error("The returns contain something that is not a number");
    return { source: "user", returns: rows, columns: cols || undefined };
  }
  const checks = (set) => [...set];

  function form(parent, redraw) {
    const f = h("div", "stack", parent), row = h("div", "params", f); f.dataset.role = "cov-form";
    const run = h("button", "btn primary", f, "Run"); run.type = "button"; run.dataset.role = "cov-run"; const status = h("span", "hint", f, ""); status.dataset.role = "cov-status";
    const names = S.cat.estimators;
    if (S.tab === "estimate") {
      const e = S.est, m = names.find((x) => x.name === e.method) || names[0];
      field(row, "Estimator", "method", e, { options: names.map((x) => [x.name, `${x.label}${x.family === "existing" ? " (existing)" : ""}`]), redraw: () => { e.params = {}; redraw(); }, wide: true });   // a method change drops the previous method's parameters
      sourceForm(row, redraw); field(row, "Use the last rows only (blank = all)", "window", e);
      for (const [k, p] of Object.entries(m.params)) { if (p.kind === "choice") { e.params[k] = e.params[k] || p.default; field(row, k, k, e.params, { options: p.options.map((o) => [o, o]) }); } else { field(row, `${k}${p.default !== null ? ` (default ${p.default})` : ""}`, k, e.params, { step: "any" }); } }
      const info = h("div", "hint", f, `Assumes: ${m.assumptions.join("; ")}. Reference: ${m.reference}.`); info.dataset.role = "cov-assumptions";
    } else if (S.tab === "compare") {
      const c = S.cmp; sourceForm(row, redraw); picker(row, "Estimators to compare (hover for what each assumes)", c.methods, names, "methods");
      field(row, "Window (days of history per fit)", "window", c); field(row, "Decision every (days)", "step", c); field(row, "Most recent decision dates", "max_dates", c); field(row, "Bootstrap replicates for the sensitivity columns (0 = skip)", "perturb", c);
      field(row, "Baseline for the paired intervals", "baseline", c, { options: [...c.methods].map((m) => [m, m]) }); field(row, "Long-only minimum-variance portfolio", "long_only", c, { check: true });
    } else if (S.tab === "study") {
      const c = S.study; picker(row, "Estimators", c.methods, names, "methods");
      field(row, "Assets", "n_assets", c); field(row, "Days per sample", "n_obs", c); field(row, "Replications", "n_rep", c); field(row, "Tails", "tails", c, { options: [["gaussian", "Gaussian"], ["student", "Student t (5)"]] }); field(row, "Correlated residual pairs", "sparse_pairs", c, { check: true });
    } else if (S.tab === "geometry") {
      const g = S.geo; sourceForm(row, redraw); picker(row, "Estimators (two or more)", g.methods, names, "methods");
      field(row, "Geodesic between", "between", g, { options: (() => { const a = [...g.methods], o = []; for (let i = 0; i < a.length; i++) for (let j = i + 1; j < a.length; j++) o.push([`${a[i]}|${a[j]}`, `${a[i]} and ${a[j]}`]); return o; })() });
    } else if (S.tab === "mixture") {
      sourceForm(row, redraw);
      field(row, "Filtered regime probabilities: one row per return row, one column per regime (from the regime lab; filtered, not smoothed)", "probs", S.mix, { area: true, rows: 4, wide: true });
      field(row, "Mixture", "kind", S.mix, { options: [["arithmetic", "Arithmetic (covariance of the mixture)"], ["log_euclidean", "Log-Euclidean mean"], ["affine_invariant", "Affine-invariant (Frechet) mean"]] });
      h("p", "hint", f, "The regime probabilities are an input: this card does not estimate regimes. Smoothed probabilities look ahead; use filtered ones.");
    } else if (S.tab === "dependence") {
      const d = S.dep; sourceForm(row, redraw); field(row, "Pair (two asset names, comma separated; blank = the first two)", "pair", d, { type: "text", wide: true }); field(row, "Window (days)", "window", d); field(row, "Step (days)", "step", d); field(row, "Tail level q", "q", d, { step: "any" });
      field(row, "Dynamic copula evaluation out of sample", "evaluate", d, { check: true }); field(row, "Minimum training days", "min_train", d);
    } else {
      const r = S.rl; field(row, "Intraday data", "simulate", r, { options: [[true, "Simulate with microstructure noise (synthetic)"], [false, "Paste my own intraday returns"]], redraw, wide: true });
      if (String(r.simulate) === "true") { field(row, "Ticks per day", "n", r); field(row, "Days", "n_days", r); field(row, "Noise standard deviation", "noise_sd", r, { step: "any" }); field(row, "Daily volatility", "daily_vol", r, { step: "any" }); field(row, "True correlation", "correlation", r, { step: "any" }); }
      else field(row, "Intraday returns: one row per interval (synchronised), one column per asset", "text", r, { area: true, rows: 5, wide: true });
      field(row, "Weight function", "kernel", r, { options: [["parzen", "Parzen"], ["quadratic_spectral", "Quadratic spectral"], ["bartlett", "Bartlett (not consistent here)"]] });
      h("p", "hint", f, "Daily OHLCV cannot support realised kernels, and the platform holds no intraday data: they run on arrays you supply or on this simulation only. No empirical validation is claimed.");
    }
    run.addEventListener("click", async () => {
      S.errors[S.tab] = null; status.textContent = "Computing…"; run.disabled = true;
      try { const [path, body] = request(); S.lastBody = body; S.results[S.tab] = await api(path, body); }
      catch (e) { S.errors[S.tab] = e.message; S.results[S.tab] = null; }
      redraw();
    });
  }
  const PATHS = { estimate: "estimate", compare: "compare", study: "study", geometry: "geometry", mixture: "mixture", dependence: "dependence", realised: "realised" };
  function request() {
    const t = S.tab, p = "/api/covariance/" + PATHS[t];
    if (t === "estimate") { const e = S.est, body = { ...sourceBody(), method: e.method }; if (String(e.window).trim()) body.window = Number(e.window); const prm = {}; for (const [k, v] of Object.entries(e.params)) if (String(v).trim() !== "") prm[k] = isNaN(Number(v)) ? v : Number(v); if (Object.keys(prm).length) body.params = prm; return [p, body]; }
    if (t === "compare") { const c = S.cmp; if (!c.methods.size) throw new Error("Choose at least one estimator"); return [p, { ...sourceBody(), methods: checks(c.methods), window: Number(c.window), step: Number(c.step), max_dates: Number(c.max_dates), perturb: Number(c.perturb), long_only: c.long_only, baseline: c.methods.has(c.baseline) ? c.baseline : undefined }]; }
    if (t === "study") { const c = S.study; if (!c.methods.size) throw new Error("Choose at least one estimator"); return [p, { methods: checks(c.methods), n_assets: Number(c.n_assets), n_obs: Number(c.n_obs), n_rep: Number(c.n_rep), tails: c.tails, sparse_pairs: c.sparse_pairs }]; }
    if (t === "geometry") { const g = S.geo; if (g.methods.size < 2) throw new Error("Choose at least two estimators"); return [p, { ...sourceBody(), methods: checks(g.methods), between: g.between.split("|") }]; }
    if (t === "mixture") { const rows = S.mix.probs.split(/\n/).map((x) => x.trim()).filter(Boolean).map((ln) => ln.split(/[\s,;\t]+/).filter(Boolean).map(Number)); if (!rows.length || rows.some((r) => r.some((v) => !isFinite(v)))) throw new Error("Enter the regime probabilities as numbers, one row per return row"); return [p, { ...sourceBody(), probabilities: rows, kind: S.mix.kind }]; }
    if (t === "dependence") { const d = S.dep, body = { ...sourceBody(), window: Number(d.window), step: Number(d.step), q: Number(d.q), evaluate: d.evaluate, min_train: Number(d.min_train) }; const pr = d.pair.split(/[\s,;]+/).filter(Boolean); if (pr.length) body.pair = pr.map((x) => (S.src.source === "platform" ? x.toUpperCase() : x)); return [p, body]; }
    const r = S.rl; if (String(r.simulate) === "true") return [p, { simulate: true, n: Number(r.n), n_days: Number(r.n_days), noise_sd: Number(r.noise_sd), daily_vol: Number(r.daily_vol), correlation: Number(r.correlation), kernel: r.kernel }];
    const rows = r.text.split(/\n/).map((x) => x.trim()).filter(Boolean).map((ln) => ln.split(/[\s,;\t]+/).filter(Boolean).map(Number)); if (rows.length < 60 || rows.some((q) => q.some((v) => !isFinite(v)))) throw new Error("Paste at least 60 intraday returns as numbers"); return [p, { returns: rows, kernel: r.kernel }];
  }

  // ------------------------------------------------------------------------------------------------------------------------ results
  function provenance(out, r) {
    window.QL.declareOrigin(out, r);
    const label = { simulated: "SIMULATED (synthetic): a known covariance, not a market", platform: "Historical: the platform's bundled daily prices", user_file: "Your data" }[r.source] || r.source;
    const p = h("p", "note", out, `${label}. ${r.source_description}.`); p.dataset.role = "cov-source"; p.dataset.source = r.source;
    for (const w of r.warnings || []) { const b = h("div", "banner", out, w); b.dataset.role = "cov-warning"; }
  }
  const matrixChart = (parent, title, note, names, values, extra = {}) => Q.chartCard(parent, title, note, {
    draw: (b) => C.matrix(b, { rows: names, cols: names, values, diverging: true, min: -1, max: 1, format: (v) => v.toFixed(2), label: title, cellHeight: Math.max(10, Math.min(22, Math.round(380 / names.length))), ...extra }),
    table: (b) => Q.simpleTable(b, [{ label: "", get: (i) => names[i] }, ...names.map((n, j) => ({ label: n, num: true, get: (i) => num(values[i][j], 2) }))], names.map((_, i) => i)) });

  function showEstimate(out, r) {
    provenance(out, r);
    if (Q.handoff && r.method) {                                                                // hand-off to Portfolio construction: the estimator and the data source, with the request's fingerprint; typed numbers are refused there
      const row = h("p", "hint", out), btn = h("button", "btn", row, "Use this estimator in Portfolio construction"); btn.type = "button"; btn.dataset.role = "cov-handoff";
      btn.title = "Opens the Portfolio construction card with this covariance method and data source selected (settings only; nothing is computed for you)";
      btn.addEventListener("click", () => { Q.handoff.send({ id: "cov_to_pfe", fields: { cov_method: r.method, source: r.source }, provenance: r.source, request: S.lastBody || { method: r.method, source: r.source }, label: r.label }); });
    }
    h("p", "hint", out, `${r.label} (${r.family === "existing" ? "an estimator the platform already had" : "added for section 8"}): ${r.n_obs} days, ${r.n_assets} assets, q = N/T = ${num(r.q, 2)}. Units: ${r.units}.`);
    const sp = r.spectrum, xs = sp.sample.map((_, i) => i + 1), q = r.q;
    Q.chartCard(out, "Eigenvalue spectrum before and after", `Sample eigenvalues against those of the ${r.label.toLowerCase()} estimate, largest first (log scale in the table view's units). The dashed line is the upper edge of the Marchenko-Pastur bulk of pure noise at the fitted noise variance ${sci(sp.noise_variance)}; ${sp.n_above_mp} sample eigenvalue(s) lie above it.`, {
      wide: true, draw: (b) => C.line(b, { xs, xFormat: (v) => String(Math.round(v)), xLabel: "Rank", series: [{ name: "Sample", color: css("--s2"), values: sp.sample }, { name: "Estimate", color: css("--s1"), values: sp.estimate }, ...(r.loss_vs_truth ? [{ name: "True", color: css("--ink"), dash: true, values: r.loss_vs_truth.true_spectrum }] : []),
        { name: "MP upper edge", color: css("--neg"), dash: true, values: xs.map(() => sp.mp_upper) }], yFormat: (v) => sci(v), height: 260, label: "Eigenvalue spectrum" }),
      table: (b) => Q.simpleTable(b, [{ label: "Rank", get: (i) => String(i + 1) }, { label: "Sample", num: true, get: (i) => sci(sp.sample[i]) }, { label: "Estimate", num: true, get: (i) => sci(sp.estimate[i]) }], xs.map((_, i) => i)) });
    matrixChart(out, "Correlation matrix of the estimate", "Correlations implied by the estimate; the sample correlations are in the Table view of the next card.", r.assets, r.correlation);
    matrixChart(out, "Sample correlation matrix", "For comparison.", r.assets, r.sample_correlation);
    const c = r.check, rows = [["Positive definite", c.psd ? "yes" : "no"], ["Smallest eigenvalue (as produced)", sci(c.min_eigenvalue_raw)], ["Condition number (as produced)", c.condition_raw === null ? "infinite" : sci(c.condition_raw)], ["Repair needed", c.repaired ? `yes: relative change ${sci(c.repair_relative_change)}` : "no"],
      ["Condition number (used)", c.condition === null ? "infinite" : sci(c.condition)], ["Symmetry error", sci(c.symmetric_error)], ["Distance from the sample (relative Frobenius)", num(r.distance_from_sample.frobenius_relative, 3)]];
    const ck = h("div", "card", out); ck.dataset.role = "cov-check"; h("h4", "", ck, "Validity of the matrix"); Q.simpleTable(ck, [{ label: "Check", get: (x) => x[0] }, { label: "Result", get: (x) => x[1] }], rows);
    const info = Object.entries(r.info || {}).filter(([k, v]) => v !== null && !Array.isArray(v) && typeof v !== "object").map(([k, v]) => [k, typeof v === "number" ? sci(v) : String(v)]);
    if (info.length) { const ic = h("div", "card", out); ic.dataset.role = "cov-info"; h("h4", "", ic, "What the estimator reports (intensities, counts, constants)"); Q.simpleTable(ic, [{ label: "Quantity", get: (x) => x[0] }, { label: "Value", get: (x) => x[1] }], info); }
    if (r.loss_vs_truth) { const l = r.loss_vs_truth, lc = h("div", "card", out); lc.dataset.role = "cov-loss"; h("h4", "", lc, "Loss against the true covariance (simulated data only)");
      Q.simpleTable(lc, [{ label: "", get: (x) => x[0] }, { label: "Frobenius (relative)", num: true, get: (x) => num(x[1].frobenius, 4) }, { label: "Stein", num: true, get: (x) => num(x[1].stein, 4) }, { label: "Minimum-variance", num: true, get: (x) => sci(x[1].min_variance) }], [["This estimate", l.estimate], ...(l.sample ? [["Sample covariance", l.sample]] : [])]);
      h("p", "hint", lc, `Oracle (sample eigenvectors, true eigenvalues along them): Frobenius loss ${num(l.oracle_frobenius_relative, 4)}.`); }
    assumptionsBlock(out, r);
  }
  function assumptionsBlock(out, r) { const d = h("details", "card"); d.dataset.role = "cov-assumptions-block"; h("summary", "", d, "What this relies on"); const ul = h("ul", "", d); for (const a of r.assumptions || []) h("li", "", ul, a); h("p", "hint", d, `Reference: ${r.reference}. Implemented from the formulas, not replicated.`); out.appendChild(d); }

  function showCompare(out, r) {
    provenance(out, r);
    h("p", "hint", out, `${r.portfolio}, rebuilt every ${r.step} days from the last ${r.window} days (held for ${r.hold}); ${r.n_dates} decision dates; each fit sees only the days before the decision. Baseline: ${r.baseline || "none"}.`);
    const names = Object.keys(r.methods), pc = r.paired_vs_baseline || {};
    const pct = (v) => (v === null || v === undefined ? "n/a" : (100 * v).toFixed(1) + "%"), iv = (o) => (o && o.lower !== null && o.lower !== undefined ? `${num(o.mean, 3)} [${num(o.lower, 3)}, ${num(o.upper, 3)}]` : "n/a");
    const tbl = h("div", "card", out); tbl.dataset.role = "cov-compare-table"; h("h4", "", tbl, "Out-of-sample minimum-variance portfolio, per estimator");
    Q.simpleTable(tbl, [{ label: "Estimator", get: (m) => m }, { label: "Fits (failed)", num: true, get: (m) => `${r.methods[m].n_dates} (${r.methods[m].failed_dates})`, title: "A method that cannot be fitted is counted, not hidden" },
      { label: "Realised vol (ann.)", num: true, get: (m) => pct(r.methods[m].oos_vol_annualised) }, { label: "Calibration: ln(realised / forecast variance) [interval]", num: true, get: (m) => (r.methods[m].log_calibration ? iv(r.methods[m].log_calibration) : "n/a"), title: "Zero = the forecast risk was right on average; positive = risk was under-forecast" },
      { label: "Turnover (one way)", num: true, get: (m) => num(r.methods[m].turnover_one_way, 2) }, { label: "Effective bets", num: true, get: (m) => num(r.methods[m].effective_bets, 1) }, { label: "Diversification ratio", num: true, get: (m) => num(r.methods[m].diversification_ratio, 2) },
      { label: "CVaR 95% (daily)", num: true, get: (m) => (r.methods[m].cvar95_daily ? pct(r.methods[m].cvar95_daily.cvar) : "n/a") }, { label: "Condition (mean)", num: true, get: (m) => sci(r.methods[m].condition_mean) }, { label: "PD repairs", num: true, get: (m) => pct(r.methods[m].repair_rate) },
      ...(names.some((m) => r.methods[m].loss) ? [{ label: "Frobenius loss (truth known)", num: true, get: (m) => num(r.methods[m].loss && r.methods[m].loss.frobenius, 4) }, { label: "vs oracle", num: true, get: (m) => num(r.methods[m].loss && r.methods[m].loss.vs_oracle, 2) }] : []),
      ...(names.some((m) => r.methods[m].sensitivity) ? [{ label: "Weight change under resampling", num: true, get: (m) => num(r.methods[m].sensitivity && r.methods[m].sensitivity.weight_change_half_l1, 3) }] : []),
      { label: `Paired difference of squared returns vs ${r.baseline} [interval]`, num: true, get: (m) => (m === r.baseline ? "baseline" : pc[m] ? iv(pc[m]) : "n/a"), title: "Mean of (method squared return - baseline squared return); negative = lower realised variance; Newey-West interval" },
      { label: "Holm p", num: true, get: (m) => (pc[m] && pc[m].p_value_holm !== undefined ? num(pc[m].p_value_holm, 3) : "") }], names);
    for (const m of names) if (r.methods[m].failure_reason) h("p", "hint", tbl, `${m}: ${r.methods[m].n_dates === 0 ? "could not be fitted at any date" : "failed at some dates"}: ${r.methods[m].failure_reason}`);
    const ser = r.series, any = Object.keys(ser)[0];
    if (any) { const dates = ser[any].dates, idx = dates.map((_, i) => i);
      Q.chartCard(out, "Realised and forecast volatility of the held portfolio", "Annualised volatility over each holding period (solid: realised; dashed: the estimator's own forecast). A forecast that sits below the realised line is risk that was under-stated.", { wide: true,
        draw: (b) => C.line(b, { xs: idx, xFormat: (v) => String(dates[Math.round(v)] || ""), series: Object.keys(ser).flatMap((m, k) => [{ name: `${m} realised`, color: css(`--s${(k % 6) + 1}`), values: ser[m].realised_vol }, { name: `${m} forecast`, color: css(`--s${(k % 6) + 1}`), dash: true, values: ser[m].forecast_vol }]), yFormat: (v) => (100 * v).toFixed(0) + "%", height: 260, label: "Realised and forecast volatility" }),
        table: (b) => Q.simpleTable(b, [{ label: "Decision", get: (i) => String(dates[i]) }, ...Object.keys(ser).flatMap((m) => [{ label: `${m} realised`, num: true, get: (i) => pct(ser[m].realised_vol[i]) }, { label: `${m} forecast`, num: true, get: (i) => pct(ser[m].forecast_vol[i]) }])], idx.filter((i) => i % Math.max(1, Math.floor(idx.length / 25)) === 0)) }); }
    for (const n of r.notes || []) h("p", "hint", out, n);
  }

  function showStudy(out, r) {
    provenance(out, r);
    h("p", "hint", out, `${r.n_rep} samples of ${r.n_obs} days of ${r.n_assets} assets (q = ${num(r.q, 2)}), ${r.n_factors} factors, ${r.tails} tails. Mean loss against the true covariance with 95% t-intervals over the replications; lower is better. Paired differences use the same samples.`);
    const names = Object.keys(r.methods), box = h("div", "card", out); box.dataset.role = "cov-study-table";
    const cell = (o) => (o && o.mean !== null && o.lower !== null ? `${num(o.mean, 4)} [${num(o.lower, 4)}, ${num(o.upper, 4)}]` : o && o.mean !== null ? num(o.mean, 4) : "n/a");
    Q.simpleTable(box, [{ label: "Estimator", get: (m) => m }, { label: "Frobenius (relative)", num: true, get: (m) => cell(r.methods[m].frobenius) }, { label: "Stein", num: true, get: (m) => cell(r.methods[m].stein) }, { label: "Minimum-variance loss", num: true, get: (m) => cell(r.methods[m].min_variance) },
      { label: "Frobenius / oracle", num: true, get: (m) => num(r.methods[m].vs_oracle && r.methods[m].vs_oracle.mean, 2) }, { label: `Frobenius vs ${r.baseline} [paired]`, num: true, get: (m) => (r.methods[m].paired_vs_baseline ? cell(r.methods[m].paired_vs_baseline.frobenius) : "baseline") },
      { label: "Failed", num: true, get: (m) => String(r.methods[m].failed) }], names);
    for (const m of names) if (r.methods[m].failure_reason) h("p", "hint", box, `${m}: ${r.methods[m].failure_reason}`);
    for (const n of r.notes || []) h("p", "hint", out, n);
  }

  function showGeometry(out, r) {
    provenance(out, r);
    const mt = r.methods, A = r.affine_invariant_distance;
    Q.chartCard(out, "Affine-invariant distance between the estimates", "Square root of the sum of squared logs of the generalised eigenvalues of each pair: unchanged by any change of units or basis of the assets. Zero on the diagonal.", { draw: (b) => C.matrix(b, { rows: mt, cols: mt, values: A, format: (v) => v.toFixed(2), label: "Affine-invariant distance", cellHeight: 34 }),
      table: (b) => Q.simpleTable(b, [{ label: "", get: (i) => mt[i] }, ...mt.map((n, j) => ({ label: n, num: true, get: (i) => num(A[i][j], 3) }))], mt.map((_, i) => i)) });
    const fm = r.frechet_mean_affine_invariant, fl = r.frechet_mean_log_euclidean, g = r.geodesic, xs = g.t;
    const c = h("div", "card", out); c.dataset.role = "cov-frechet"; h("h4", "", c, "Frechet (Karcher) mean of the estimates");
    Q.simpleTable(c, [{ label: "", get: (x) => x[0] }, { label: "Affine-invariant", num: true, get: (x) => x[1] }, { label: "Log-Euclidean", num: true, get: (x) => x[2] }], [["Condition number", sci(fm.condition), sci(fl.condition)], ["Log-determinant", num(fm.logdet, 3), num(fl.logdet, 3)], ["Converged (gradient norm)", `${fm.converged ? "yes" : "no"} (${sci(fm.gradient_norm)})`, "closed form"]]);
    Q.chartCard(out, `Geodesic between ${g.between[0]} and ${g.between[1]}`, "Log-determinant along the straight line between the two matrices (dashed) and along the affine-invariant geodesic (solid): the geodesic's is linear in the parameter and below the chord's, which swells the volume.", {
      draw: (b) => C.line(b, { xs, xFormat: (v) => v.toFixed(2), xLabel: "Position from the first to the second estimate", series: [{ name: "Geodesic", color: css("--s1"), values: g.logdet_geodesic }, { name: "Straight line", color: css("--s2"), dash: true, values: g.logdet_chord }], yFormat: (v) => v.toFixed(2), height: 220, label: "Log-determinant along the path" }),
      table: (b) => Q.simpleTable(b, [{ label: "t", num: true, get: (i) => num(xs[i], 2) }, { label: "log det geodesic", num: true, get: (i) => num(g.logdet_geodesic[i], 4) }, { label: "log det chord", num: true, get: (i) => num(g.logdet_chord[i], 4) }, { label: "distance from the first", num: true, get: (i) => num(g.distance_from_a[i], 3) }], xs.map((_, i) => i)) });
    for (const [k, v] of Object.entries(r.failed || {})) h("p", "hint", out, `${k} could not be fitted: ${v}`);
    for (const n of r.notes || []) h("p", "hint", out, n);
  }

  function showMixture(out, r) {
    provenance(out, r);
    h("p", "hint", out, `Mixture type: ${r.kind}. Regime weights used (last row of the filtered probabilities): ${r.probabilities_used.map((v) => num(v, 3)).join(", ")}. Effective sample sizes: ${r.regime_effective_sizes.map((v) => num(v, 0)).join(", ")}.`);
    const rows = r.regime_covariances.map((c, i) => ({ name: `Regime ${i + 1}`, trace: c.reduce((a, row, k) => a + row[k], 0), d: r.distances.regime_to_mixture_affine_invariant[i] }));
    const box = h("div", "card", out); box.dataset.role = "cov-mixture-table";
    Q.simpleTable(box, [{ label: "", get: (x) => x.name }, { label: "Total variance (trace)", num: true, get: (x) => sci(x.trace) }, { label: "Affine-invariant distance to the mixture", num: true, get: (x) => num(x.d, 3) }], rows);
    Q.simpleTable(box, [{ label: "Mixture type", get: (x) => x[0] }, { label: "Log-determinant", num: true, get: (x) => num(x[1].logdet, 3) }, { label: "Condition", num: true, get: (x) => sci(x[1].condition) }], Object.entries(r.alternatives));
    for (const n of r.notes || []) h("p", "hint", out, n);
  }

  function showDependence(out, r) {
    provenance(out, r);
    const ro = r.rolling, xs = ro.dates.map((_, i) => i), lab = (v) => String(ro.dates[Math.round(v)] || "");
    h("p", "hint", out, `Pair: ${r.pair.join(" and ")}; ${r.n_obs} days. ${ro.note}.`);
    Q.chartCard(out, `Tail dependence over time (level q = ${ro.q}, window ${ro.window} days)`, "Share of days both series are in their worst (lower) or best (upper) q fraction, given that one is: empirical, from the trailing window. The dashed line is the tail dependence implied by a Student copula fitted in the same window.", { wide: true,
      draw: (b) => C.line(b, { xs, xFormat: lab, series: [{ name: "Lower tail (empirical)", color: css("--neg"), values: ro.lower_tail }, { name: "Upper tail (empirical)", color: css("--pos"), values: ro.upper_tail }, { name: "Student-implied", color: css("--s3"), dash: true, values: ro.student_tail }], yFormat: (v) => v.toFixed(2), height: 240, label: "Tail dependence" }),
      table: (b) => Q.simpleTable(b, [{ label: "Window ends", get: (i) => String(ro.dates[i]) }, { label: "Correlation (from tau)", num: true, get: (i) => num(ro.rho[i], 2) }, { label: "Lower", num: true, get: (i) => num(ro.lower_tail[i], 2) }, { label: "Upper", num: true, get: (i) => num(ro.upper_tail[i], 2) }, { label: "Student df", num: true, get: (i) => num(ro.student_df[i], 1) }], xs) });
    if (r.dcc) { const d = r.dcc, dx = d.dates.map((_, i) => i);
      Q.chartCard(out, "Dynamic copula: filtered correlation and implied tail dependence", `A DCC recursion on the copula scores, parameters refitted before each block. ${d.approximation}.`, { wide: true,
        draw: (b) => C.line(b, { xs: dx, xFormat: (v) => String(d.dates[Math.round(v)] || ""), series: [{ name: "Correlation", color: css("--s1"), values: d.rho }, { name: "Student tail dependence", color: css("--s3"), dash: true, values: d.tail }], yFormat: (v) => v.toFixed(2), height: 220, label: "Dynamic copula" }),
        table: (b) => Q.simpleTable(b, [{ label: "Date", get: (i) => String(d.dates[i]) }, { label: "Correlation", num: true, get: (i) => num(d.rho[i], 3) }, { label: "Tail dependence", num: true, get: (i) => num(d.tail[i], 3) }], dx.filter((i) => i % Math.max(1, Math.floor(dx.length / 30)) === 0)) }); }
    if (r.evaluation) { const ev = r.evaluation, box = h("div", "card", out); box.dataset.role = "cov-copula-eval"; h("h4", "", box, "Out-of-sample log score of the copula models (one pair)");
      const names = Object.keys(ev.models), iv = (o) => (o && o.lower !== null ? `${num(o.mean, 4)} [${num(o.lower, 4)}, ${num(o.upper, 4)}]` : "n/a");
      Q.simpleTable(box, [{ label: "Model", get: (m) => m }, { label: "Mean log score", num: true, get: (m) => num(ev.models[m].mean_log_score, 4) }, { label: "Difference from the static Gaussian [HAC interval]", num: true, get: (m) => (ev.models[m].versus_static_gaussian ? iv(ev.models[m].versus_static_gaussian) : "baseline") }], names);
      h("p", "hint", box, `${ev.n_oos} out-of-sample days. ${ev.claim}.`); }
    for (const n of r.notes || []) h("p", "hint", out, n);
  }

  function showRealised(out, r) {
    provenance(out, r);
    const d = r.days[0], truth = r.truth, m = r.mean;
    const rows = [["Realised covariance, finest grid", m.realised_covariance_dense], ["Realised covariance, sparse", m.realised_covariance_sparse], ["Realised covariance, sparse and subsampled", m.realised_covariance_subsampled], ["Realised kernel", m.realised_kernel]];
    const box = h("div", "card", out); box.dataset.role = "cov-realised-table"; h("h4", "", box, `Mean over ${r.days.length} day(s); kernel ${r.kernel}, bandwidth ${d.bandwidth}; ${d.n_returns} returns per day`);
    Q.simpleTable(box, [{ label: "Estimator", get: (x) => x[0] }, { label: "Variance of asset 1", num: true, get: (x) => sci(x[1][0][0]) }, ...(m.realised_kernel.length > 1 ? [{ label: "Covariance", num: true, get: (x) => sci(x[1][0][1]) }, { label: "Variance of asset 2", num: true, get: (x) => sci(x[1][1][1]) }] : [])].concat(truth ? [{ label: "Truth (variance 1 / cov / variance 2)", num: true, get: (x) => `${sci(truth[0][0])} / ${sci(truth[0][1])} / ${sci(truth[1][1])}` }] : []), rows);
    h("p", "hint", box, `Smallest eigenvalue of the kernel on the first day: ${sci(d.min_eigenvalue_kernel)} (the Parzen kernel is positive semi-definite by construction).`);
    for (const n of r.notes || []) h("p", "hint", out, n);
  }
  const SHOW = { estimate: showEstimate, compare: showCompare, study: showStudy, geometry: showGeometry, mixture: showMixture, dependence: showDependence, realised: showRealised };
})();
