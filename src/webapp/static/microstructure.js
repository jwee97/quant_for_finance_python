/* Market microstructure: Hawkes processes. Mounted under the Execution lab by app.js (``Q.microstructure(root)`` at the end of renderLab for the exec tab).

   Every number comes from /api/microstructure/* (src/microstructure/hawkes*.py). The events are SIMULATED unless you paste your own: the platform holds no timestamped trades, quotes or order-book messages, so the
   "my events" mode explains what data it needs and fits only what you supply. Excitation is an association between event times, not a causal effect. */
(() => {
  "use strict";
  const Q = window.QL, { h, api, css } = Q, C = Q.C;
  const num = (v, d = 3) => (v === null || v === undefined || !isFinite(v) ? "n/a" : Q.num(v, d));
  const VIEWS = [["fit", "Fit, intensity and branching ratio"], ["gof", "Goodness of fit (time-rescaling)"], ["forecast", "Forecasts and liquidity shocks"], ["spurious", "Spurious cross-excitation from a common factor"],
    ["network", "Excitation networks (cross-asset, order book)"], ["cancel", "Queue-dependent cancellation"], ["mm", "Market making (intensity-aware quotes)"], ["exec", "Execution timing"], ["lob", "Order-flow, VPIN, Kyle lambda adapters (limit-order-book model)"],
    ["recovery", "Parameter recovery study"], ["studies", "Larger precomputed studies"]];
  const S = { view: "fit", source: "simulated", csv: "", statecsv: "", T: "", catalog: null,
    f: { model: "hawkes", D: "2", T: "200", seed: "1", mu: "0.5", self: "0.4", cross: "0.15", beta: "6", kernel: "exp", eta: "2.5", c: "0.5", gamma: "0", method: "cluster", tie: "shared", marked: false, factor: false, useState: false, statePeriod: "0", stateScale: "3", l1: "0", l2: "0", maxb: "0.99",
      split: "0.7", horizon: "", n: "2500", rep: "3", trueCross: "0", netKind: "cross_asset", nAssets: "3", paths: "60", iota: "0.1", dep: "1", bootstrap: false } };

  Q.microstructure = (root) => {
    const card = h("div", "card", root); card.dataset.role = "micro-card"; card.style.gridColumn = "1 / -1"; const pn = root.querySelector(":scope > .panel"); if (pn) { pn.style.position = "static"; pn.style.maxHeight = "none"; }  /* a sticky setup panel would slide over the card below it */           // the lab page is a two-column grid: the card spans both
    h("h3", "", card, "Market microstructure: Hawkes processes");
    h("p", "note", card, "Self- and cross-excitation of order-flow events, estimated by exact maximum likelihood, with the branching ratio, goodness of fit by time-rescaling, forecasts and applications to market making and execution. "
      + "The events are simulated (synthetic) unless you supply your own: the platform has no timestamped trade, quote or order-book data, and daily bars cannot calibrate an event-level model.");
    const f = S.f, row = h("div", "params", card), out = h("div", "stack", card); out.dataset.role = "micro-results"; out.setAttribute("aria-live", "polite");
    { const hint = h("p", "hint", out, "Nothing run yet: set the inputs and press Run."); hint.dataset.role = "empty-hint"; new MutationObserver(() => { if (out.children.length > 1 && hint.parentNode === out) hint.remove(); }).observe(out, { childList: true }); }
    if (Q.refsBox) Q.refsBox(card, () => S.catalog);
    const status = h("span", "hint", card, "");
    const sel = (label, key, options, on) => { const l = h("label", "f", row, label), s = h("select", "", l); s.dataset.key = key; for (const [v, t] of options) { const o = h("option", "", s, t); o.value = v; if (String(f[key]) === String(v)) o.selected = true; } s.addEventListener("change", () => { f[key] = s.value; if (on) on(); }); return s; };
    const inp = (label, key, step) => { const l = h("label", "f", row, label), i = h("input", "", l); i.dataset.key = key; i.type = "number"; if (step) i.step = step; i.value = f[key]; i.addEventListener("input", () => { f[key] = i.value; }); return i; };
    const chk = (label, key) => { const l = h("label", "f inline", row), cb = h("input", "", l); cb.type = "checkbox"; cb.checked = !!f[key]; cb.dataset.key = key; cb.addEventListener("change", () => { f[key] = cb.checked; }); l.appendChild(document.createTextNode(" " + label)); };
    const need = () => h("div", "banner warn", out, "No event-level data is available on the platform. A real calibration needs: " + ((S.catalog && S.catalog.event_data.needed) || []).join("; ") + ". " + ((S.catalog && S.catalog.event_data.not_sufficient) || ""));

    const mk = () => {
      row.replaceChildren();
      sel("Analysis", "view", VIEWS.map(([v, t]) => [v, t]), null).value = S.view;
      row.querySelector("select[data-key=view]").addEventListener("change", (e) => { S.view = e.target.value; out.replaceChildren(); mk(); });
      const v = S.view, usesEvents = ["fit", "gof", "forecast"].includes(v);
      if (usesEvents) {
        const l = h("label", "f", row, "Events"), s = h("select", "", l); s.dataset.key = "source";
        for (const [a, b] of [["simulated", "Simulated scenario (synthetic)"], ["user_file", "My events (pasted below)"]]) { const o = h("option", "", s, b); o.value = a; if (S.source === a) o.selected = true; }
        s.addEventListener("change", () => { S.source = s.value; mk(); });
        if (S.source === "user_file") {
          const l2 = h("label", "f", row, "Events: one per line, time,type[,size] (types 0..5 or names)"), t = h("textarea", "", l2); t.dataset.key = "csv"; t.rows = 4; t.value = S.csv; t.addEventListener("input", () => { S.csv = t.value; });
          const l4 = h("label", "f", row, "Regime path (optional): one line per regime, start_time,state (state 0 to 3; needs T)"), t4 = h("textarea", "", l4); t4.dataset.key = "statecsv"; t4.rows = 2; t4.value = S.statecsv; t4.addEventListener("input", () => { S.statecsv = t4.value; });
          const l3 = h("label", "f", row, "End of the observation window T (optional)"), i = h("input", "", l3); i.dataset.key = "T"; i.type = "number"; i.step = "any"; i.value = S.T; i.addEventListener("input", () => { S.T = i.value; });
        } else {
          sel("Process", "model", [["hawkes", "Hawkes (self- and cross-exciting)"], ["cox_loggaussian", "Cox: log-Gaussian common factor"], ["cox_shotnoise", "Cox: shot-noise common factor"], ["book", "Order-book event stream (six types)"]], mk);
          inp("Observation window T", "T", "any"); inp("Seed", "seed");
          if (f.model === "hawkes") { sel("Components", "D", [["1", "1"], ["2", "2"], ["3", "3"]], null); inp("Baseline mu", "mu", "any"); inp("Self-excitation alpha_ii", "self", "any"); inp("Cross-excitation alpha_ij", "cross", "any"); inp("Decay rate beta", "beta", "any");
            sel("Kernel of the data", "kernel", [["exp", "Exponential"], ["power", "Power law"]], mk); if (f.kernel === "power") { inp("Exponent eta", "eta", "any"); inp("Offset c", "c", "any"); }
            inp("Mark exponent gamma (0 = unmarked)", "gamma", "any"); inp("Alternating regimes: period (0 = none)", "statePeriod", "any"); inp("Excitation multiplier in regime 1 (used when the period is above 0)", "stateScale", "any"); sel("Simulator", "method", [["cluster", "Branching representation"], ["thinning", "Ogata thinning"]]); }
          else if (f.model !== "book") sel("Components", "D", [["2", "2"], ["3", "3"]], null);
        }
        sel("Fitted kernel", "fkernel", [["exp", "Exponential"], ["power", "Power law (O(n^2), at most 2500 events)"]]); f.fkernel = f.fkernel || "exp";
        sel("Decay rates", "tie", [["shared", "One shared"], ["source", "One per source type"], ["pair", "One per pair (at most 3 components)"]]);
        chk("Estimate mark exponents (marked Hawkes)", "marked"); chk("Common factor in the baseline (factor-adjusted / Cox)", "factor"); chk("State-dependent: regime-specific baseline and excitation (needs a regime path)", "useState");
        inp("Elastic-net L1 penalty on alpha (0 = unpenalised)", "l1", "any"); inp("L2 penalty", "l2", "any"); inp("Largest branching ratio allowed in the fit", "maxb", "0.01");
      }
      if (v === "gof") chk("Parametric bootstrap p-value (8 refits)", "bootstrap");
      if (v === "forecast") { inp("Share of the sample used to fit (the rest is out of sample)", "split", "0.05"); inp("Forecast horizon (blank = T / 100)", "horizon", "any"); }
      if (v === "spurious") { sel("Components", "D", [["2", "2"], ["3", "3"]]); inp("Window T (at most 700)", "T", "any"); inp("Replications (at most 5)", "rep"); inp("True cross-excitation 0 to 1 (0 = none at all)", "trueCross", "0.05"); inp("Seed", "seed"); }
      if (v === "network") { sel("Network", "netKind", [["cross_asset", "Cross-asset trade arrivals"], ["order_book", "Order-book event types"]], mk); if (f.netKind === "cross_asset") sel("Assets", "nAssets", [["2", "2"], ["3", "3"], ["4", "4"]]); inp("Window T", "T", "any"); inp("Seed", "seed"); }
      if (v === "cancel") { inp("Window T (at most 250)", "T", "any"); inp("Seed", "seed"); }
      if (["mm", "exec"].includes(v)) { inp("Simulated paths", "paths"); inp("Impact of one market order on the mid (iota; 0 = flow carries no information)", "iota", "any"); inp("Seed", "seed"); if (v === "exec") inp("Depletion: extra impact cost when the book is hit faster than usual", "dep", "any"); }
      if (v === "lob") inp("Events in the simulated book", "n", "1");
      if (v === "recovery") { inp("Replications per size (at most 12)", "rep"); inp("Seed", "seed"); }
      if (v === "studies") h("p", "hint", row, "Shows the larger studies written by scripts/run_microstructure_studies.py.");
      const go = h("button", "btn primary", row, "Run"); go.type = "button"; go.dataset.role = "micro-run"; go.addEventListener("click", () => run(go));
    };

    const scenario = () => {
      const N = (k, lab) => { const x = String(f[k]).trim() === "" ? NaN : Number(f[k]); if (!isFinite(x)) throw new Error(`${lab} must be a number`); return x; };
      const D = f.model === "book" ? 6 : Number(f.D), sc = { model: f.model, T: N("T", "T"), seed: N("seed", "Seed") };
      if (f.model === "hawkes") {
        const a = []; for (let i = 0; i < D; i++) { a.push([]); for (let j = 0; j < D; j++) a[i].push(i === j ? N("self", "alpha_ii") : N("cross", "alpha_ij")); }
        Object.assign(sc, { D, mu: Array(D).fill(N("mu", "mu")), alpha: a, beta: N("beta", "beta"), kernel: f.kernel, method: f.method, gamma: N("gamma", "gamma") });
        if (N("statePeriod", "Regime period") > 0) Object.assign(sc, { state_period: N("statePeriod", "Regime period"), state_alpha_scale: N("stateScale", "Regime multiplier") });
        if (f.kernel === "power") Object.assign(sc, { eta: N("eta", "eta"), c: N("c", "c") });
      } else if (f.model !== "book") { Object.assign(sc, { D, mu: Array(D).fill(1.0), loadings: Array(D).fill(1.0) }); }
      return sc;
    };
    const events = () => {
      const lines = S.csv.split(/\n/).map((l) => l.trim()).filter(Boolean), names = [], times = [], types = [], marks = []; let hasMark = false;
      for (const ln of lines) {
        const p = ln.split(/[\s,;]+/); const t = Number(p[0]); if (!isFinite(t) || p.length < 2) throw new Error(`cannot read the line "${ln}": expected time,type[,size]`);
        let k = names.indexOf(p[1]); if (k < 0) { if (/^\d+$/.test(p[1])) { k = Number(p[1]); while (names.length <= k) names.push("type" + names.length); } else { names.push(p[1]); k = names.length - 1; } }
        times.push(t); types.push(k); if (p[2] !== undefined) { hasMark = true; marks.push(Number(p[2])); } else marks.push(1);
      }
      if (times.length < 10) throw new Error("Enter at least ten events");
      const e = { times, types, names }; if (hasMark) e.marks = marks; if (S.T !== "") e.T = Number(S.T);
      const sl = S.statecsv.split(/\n/).map((l) => l.trim()).filter(Boolean);
      if (sl.length) {
        if (S.T === "" || !isFinite(Number(S.T))) throw new Error("A regime path needs the end of the observation window T");
        const pieces = sl.map((l) => { const p = l.split(/[\s,;]+/).map(Number); if (p.length < 2 || p.some((x) => !isFinite(x))) throw new Error(`cannot read the regime line "${l}": expected start_time,state`); return p; }).sort((a, b) => a[0] - b[0]);
        if (pieces[0][0] !== 0) throw new Error("The first regime must start at time 0");
        e.state = { edges: pieces.map((p) => p[0]).concat([Number(S.T)]), values: pieces.map((p) => p[1]) };
      }
      return e;
    };
    const source = () => (S.source === "user_file" ? { source: "user_file", events: events() } : { source: "simulated", scenario: scenario() });
    const opts = () => { const b = { kernel: f.fkernel || "exp", tie: f.tie, marked: !!f.marked, use_factor: !!f.factor, use_state: !!f.useState, l1: Number(f.l1), l2: Number(f.l2), max_branching: Number(f.maxb) }; for (const k of ["l1", "l2", "max_branching"]) if (!isFinite(b[k])) throw new Error("Penalties and the branching limit must be numbers"); return b; };
    const job = async (path, body) => { const r = await api(path, body); if (r && r.job) return await Q.waitJob(r.job, (v) => { status.textContent = `${v.message} (${Math.round(v.elapsed)} s)`; }, 800); return r; };

    const run = async (go) => {
      out.replaceChildren(); status.textContent = "Computing…"; go.disabled = true;
      try {
        const v = S.view, N = (k, lab) => { const x = String(f[k]).trim() === "" ? NaN : Number(f[k]); if (!isFinite(x)) throw new Error(`${lab} must be a number`); return x; };
        if (["fit", "gof", "forecast"].includes(v) && S.source === "user_file" && !S.csv.trim()) { need(); status.textContent = ""; go.disabled = false; return; }
        let r;
        if (v === "fit") { r = await api("/api/microstructure/fit", { ...source(), ...opts() }); showFit(out, r); }
        else if (v === "gof") { r = await api("/api/microstructure/diagnostics", { ...source(), ...opts(), bootstrap: !!f.bootstrap, n_boot: 8 }); showGof(out, r); }
        else if (v === "forecast") { const b = { ...source(), ...opts(), split: N("split", "Share") }; if (String(f.horizon).trim() !== "") b.horizon = N("horizon", "Horizon"); r = await api("/api/microstructure/forecast", b); showForecast(out, r); }
        else if (v === "spurious") { r = await job("/api/microstructure/spurious", { D: Number(f.D), T: N("T", "T"), n_rep: N("rep", "Replications"), true_cross: N("trueCross", "Cross-excitation"), seed: N("seed", "Seed") }); showSpurious(out, r); }
        else if (v === "network") { r = await job("/api/microstructure/network", { kind: f.netKind, n_assets: Number(f.nAssets), T: N("T", "T"), seed: N("seed", "Seed") }); showNetwork(out, r); }
        else if (v === "cancel") { r = await job("/api/microstructure/cancellation", { T: N("T", "T"), seed: N("seed", "Seed") }); showCancel(out, r); }
        else if (v === "mm") { r = await job("/api/microstructure/market_making", { n_paths: N("paths", "Paths"), iota: N("iota", "iota"), seed: N("seed", "Seed") }); showMM(out, r); }
        else if (v === "exec") { r = await job("/api/microstructure/execution", { n_paths: N("paths", "Paths"), iota: N("iota", "iota"), depletion: N("dep", "Depletion"), seed: N("seed", "Seed") }); showExec(out, r); }
        else if (v === "lob") { r = await job("/api/microstructure/lob", { n_events: N("n", "Events") }); showLob(out, r); }
        else if (v === "recovery") { r = await job("/api/microstructure/recovery", { horizons: [100, 400], n_rep: N("rep", "Replications"), seed: N("seed", "Seed") }); showRecovery(out, r); }
        else { r = await api("/api/microstructure/studies"); showStudies(out, r); }
        if (r && r.notes) for (const n of r.notes.slice(1)) h("p", "hint", out, n);
      } catch (e) { h("div", "banner err", out, e.message); }
      status.textContent = ""; go.disabled = false;
    };
    if (!S.catalog) api("/api/microstructure/catalog").then((c) => { S.catalog = c; }, () => {});
    mk();
  };

  function tag(out, r) {
    window.QL.declareOrigin(out, r); h("div", "banner warn", out, r.event_source === "user_file" ? "Events supplied by you (user_file). Excitation is association between event times, not causation." : "SIMULATED events (synthetic): this shows how the method behaves under stated assumptions, not how any market behaves."); }
  function tile(out, k, v, sub) { let box = out.querySelector(".tiles"); if (!box) box = h("div", "tiles", out); const t = h("div", "tile", box); h("div", "k", t, k); h("div", "v", t, v); if (sub) h("div", "s", t, sub); return t; }
  const heat = (b, names, M, title) => C.matrix(b, { rows: names, cols: names, values: M, format: (v) => v.toFixed(2), min: 0, name: title || "Phi", label: "kernel-integral matrix", rowTitle: "target i (rows) <- source j (columns)", cellHeight: 28 });

  function showFit(out, r) {
    tag(out, r);
    const st = r.stability, rho = st.branching_ratio;
    tile(out, "Branching ratio", num(rho, 3), st.stable ? (st.near_critical ? "stable but near-critical" : "stable (below 1)") : "NOT stable (at least 1)");
    tile(out, "Log-likelihood", num(r.loglik, 1), `AIC ${num(r.aic, 1)} · BIC ${num(r.bic, 1)}`); tile(out, "Events", String(r.n_events), Object.entries(r.counts).map(([k, v]) => `${k} ${v}`).join(", "));
    if (r.truth && r.truth.branching_ratio !== undefined) tile(out, "True branching ratio (simulation)", num(r.truth.branching_ratio, 3), "known because the events are simulated");
    if (st.constraint_binding) h("div", "banner warn", out, st.non_stationarity_warning);
    for (const n of st.notes.filter((x) => x !== st.non_stationarity_warning).concat(r.fit_notes || [])) h("p", "hint", out, n);
    if (r.states) { h("p", "note", out, `State-dependent fit: ${r.states.Z} regimes (occupancy ${(r.states.occupancy || []).map((v) => num(v, 2)).join(" / ")}); branching ratio by regime ${st.per_state_branching_ratio.map((v) => num(v, 3)).join(" / ")}; the headline ratio is occupancy-weighted and a switching system is only screened for stability.`); }
    if (r.truth && r.truth.mean_mark_weight && Math.abs(r.truth.mean_mark_weight - 1) > 1e-9) h("p", "hint", out, `True branching ratio includes the mean mark weight E[w] = ${num(r.truth.mean_mark_weight, 3)}.`);
    if (!r.converged) h("div", "banner warn", out, "The optimiser did not report convergence: " + r.message);
    const g = r.intensity;
    Q.chartCard(out, "Conditional intensity", "The fitted intensity of each component at each time, computed from earlier events only (filtered, not smoothed), against the event rate in time bins.", { wide: true,
      draw: (b) => C.line(b, { xs: g.t, xFormat: (v) => num(v, 1), xLabel: "Time", series: r.names.flatMap((n, i) => [{ name: n + " fitted", color: css("--s" + ((i % 5) + 1)), values: g.fitted[i] }]).concat(r.names.map((n, i) => ({ name: n + " rate in bins", color: css("--s" + ((i % 5) + 1)), dash: true, values: g.t.map((t) => { const k = g.empirical_t.findIndex((x, m) => t <= x || m === g.empirical_t.length - 1); return g.empirical[i][k]; }) }))), yFormat: (v) => v.toFixed(2), height: 260, include: 0 }),
      table: (b) => Q.simpleTable(b, [{ label: "Time", num: true, get: (i) => num(g.t[i], 2) }, ...r.names.map((n, k) => ({ label: n, num: true, get: (i) => num(g.fitted[k][i], 3) }))], g.t.map((_, i) => i).filter((i) => i % 15 === 0)) });
    if (r.kernels.length) Q.chartCard(out, "Excitation kernels", "phi_ij(t): the extra intensity of the target at a lag t after one event of the source. Its integral is alpha_ij.", {
      draw: (b) => C.line(b, { xs: r.kernel_lags, xFormat: (v) => num(v, 2), xLabel: "Lag", series: r.kernels.slice(0, 8).map((k, i) => ({ name: `${k.source} -> ${k.target}${k.state === null || k.state === undefined ? "" : " (regime " + k.state + ")"}`, color: css("--s" + ((i % 5) + 1)), values: k.values })), yFormat: (v) => v.toFixed(2), height: 240, include: 0 }),
      table: (b) => Q.simpleTable(b, [{ label: "Source -> target", get: (k) => `${k.source} -> ${k.target}` }, { label: "alpha", num: true, get: (k) => num(k.alpha, 3) }], r.kernels) });
    Q.chartCard(out, "Self- and cross-excitation (kernel-integral matrix)", "Diagonal: self-excitation. Off-diagonal: cross-excitation, from the source in the column to the target in the row. The branching ratio is the spectral radius.", {
      draw: (b) => heat(b, r.names, st.kernel_integral_matrix), table: (b) => Q.simpleTable(b, [{ label: "Target", get: (x) => x[0] }, ...r.names.map((n, j) => ({ label: n, num: true, get: (x) => num(x[1][j], 3) }))], r.names.map((n, i) => [n, st.kernel_integral_matrix[i]])) });
    const se = r.standard_errors && r.standard_errors.available ? r.standard_errors : null, P = r.params;
    Q.simpleTable(out, [{ label: "Component", get: (x) => x[0] }, { label: "mu", num: true, get: (x) => x[1] }, { label: "alpha row (effect of each source)", get: (x) => x[2] }], r.names.map((n, i) => [n, num(P.mu[0][i], 4) + (se ? ` ± ${num(se.mu[0][i], 4)}` : ""), P.alpha[0][i].map((a, j) => num(a, 3) + (se && se.alpha[0][i][j] !== null ? `±${num(se.alpha[0][i][j], 3)}` : "")).join("  ")]));
    if (P.beta) h("p", "hint", out, "Decay rates beta: " + P.beta.map((row) => row.map((b) => num(b, 2)).join(" / ")).join(" | ")); else h("p", "hint", out, `Power law: eta = ${num(P.eta, 3)}, c = ${num(P.c, 3)} (strongly correlated: read the kernel plot rather than either alone).`);
    netTable(out, r.network);
    h("p", "hint", out, "Assumptions: events strictly before t only; empty history before 0; excitatory kernels; stationary below branching ratio 1. See docs/hawkes_microstructure.md.");
  }

  function netTable(out, n) {
    h("h4", "", out, "Excitation network");
    Q.simpleTable(out, [{ label: "Node", get: (x) => x.name }, { label: "Self", num: true, get: (x) => num(x.self_excitation, 3) }, { label: "In strength", num: true, get: (x) => num(x.in_strength, 3) }, { label: "Out strength", num: true, get: (x) => num(x.out_strength, 3) }, { label: "Perron share", num: true, get: (x) => num(x.perron_share, 3) }], n.nodes);
    const e = n.edges.filter((x) => x.detected).sort((a, b) => b.weight - a.weight);
    Q.simpleTable(out, [{ label: "Edge (source -> target)", get: (x) => `${x.source} -> ${x.target}` }, { label: "Weight", num: true, get: (x) => num(x.weight, 3) }, { label: "z", num: true, get: (x) => (x.z === undefined ? "" : num(x.z, 1)) }], e.length ? e : [{ source: "none above the threshold", target: "", weight: 0 }]);
    if (n.edge_recovery) h("p", "hint", out, `Against the known generating network: precision ${num(n.edge_recovery.precision, 2)}, recall ${num(n.edge_recovery.recall, 2)} (${n.edge_recovery.true_positive} true, ${n.edge_recovery.false_positive} false edges).`);
  }

  function showGof(out, r) {
    tag(out, r); const tr = r.time_rescaling;
    h("p", "note", out, `${tr.reject_ks ? "The KS test rejects exponential rescaled times for at least one component" : "No component rejects exponential rescaled times (KS)"}; ${tr.reject_independence ? "the Ljung-Box test finds dependence in the rescaled times" : "no dependence found in the rescaled times (Ljung-Box)"} (each test at ${num(tr.alpha_per_test, 4)} per component).`);
    Q.simpleTable(out, [{ label: "Component", get: (c) => c.name }, { label: "n", num: true, get: (c) => String(c.n) }, { label: "Mean of rescaled times (1)", num: true, get: (c) => num(c.mean_tau, 3) }, { label: "Variance (1)", num: true, get: (c) => num(c.var_tau, 3) }, { label: "KS distance", num: true, get: (c) => num(c.ks_statistic, 3) },
      { label: "KS p", num: true, get: (c) => num(c.ks_p_value, 4) }, { label: "Ljung-Box p", num: true, get: (c) => (c.ljung_box ? num(c.ljung_box.p_value, 4) : "n/a") }], tr.components);
    for (const c of tr.components.filter((x) => x.qq)) Q.chartCard(out, `Q-Q plot of rescaled times: ${c.name}`, "Empirical against Exp(1) quantiles; the diagonal is a perfect fit.", {
      draw: (b) => C.scatter(b, { points: c.qq.theoretical.map((x, i) => ({ x, y: c.qq.empirical[i] })), lines: [{ x1: 0, y1: 0, x2: Math.max(...c.qq.theoretical), y2: Math.max(...c.qq.theoretical), name: "perfect fit", dash: true }], xLabel: "Exp(1) quantile", yLabel: "Empirical quantile", height: 260, labels: "none" }),
      table: (b) => Q.simpleTable(b, [{ label: "Theoretical", num: true, get: (i) => num(c.qq.theoretical[i], 3) }, { label: "Empirical", num: true, get: (i) => num(c.qq.empirical[i], 3) }], c.qq.theoretical.map((_, i) => i).filter((i) => i % 10 === 0)) });
    if (r.bootstrap) h("p", "note", out, `Parametric-bootstrap p-value of the maximum KS distance: ${num(r.bootstrap.p_value, 3)} (${r.bootstrap.n_boot} refits; the plain KS p-value is conservative because the parameters were estimated from the same events).`);
    for (const n of tr.notes) h("p", "hint", out, n);
  }

  function showForecast(out, r) {
    tag(out, r); const ps = r.predictive_scores, rows = Object.entries(ps.models);
    h("p", "note", out, `Fitted on events before ${num(r.t_split, 1)}; scored on ${ps.n_test_events} later events. The score is the log predictive likelihood of the whole later event path given its past (higher is better), as a gain over the homogeneous Poisson model.`);
    Q.simpleTable(out, [{ label: "Model", get: (x) => x[0] }, { label: "Log predictive likelihood", num: true, get: (x) => num(x[1].loglik, 1) }, { label: "Gain per event vs Poisson", num: true, get: (x) => num(x[1].gain_per_event, 4) }, { label: "± (blocks)", num: true, get: (x) => (x[1].gain_per_event_se === null ? "" : num(x[1].gain_per_event_se, 4)) }, { label: "Blocks better", num: true, get: (x) => `${x[1].blocks_better} of ${x[1].n_blocks}` }], rows);
    const fc = r.forecast, s = fc.s.map((v) => fc.t0 + v);
    Q.chartCard(out, "Forecast of the intensity after the split", "Expected intensity E[lambda(t0 + s) | past] decaying towards the stationary level; baselines and states are held at their values at t0.", { draw: (b) => C.line(b, { xs: s, xFormat: (v) => num(v, 2), xLabel: "Time", series: r.names.map((n, i) => ({ name: n, color: css("--s" + ((i % 5) + 1)), values: fc.mean_intensity.map((m) => m[i]) })), yFormat: (v) => v.toFixed(2), height: 220, include: 0 }) });
    const cf = r.count_forecast; Q.simpleTable(out, [{ label: "Component", get: (x) => x[0] }, { label: "RMSE Hawkes", num: true, get: (x) => num(x[1].rmse_hawkes, 3) }, { label: "RMSE Poisson", num: true, get: (x) => num(x[1].rmse_poisson, 3) }, { label: "Squared-error ratio", num: true, get: (x) => num(x[1].mse_ratio_hawkes_to_poisson, 3) }], Object.entries(cf.metrics));
    const sh = r.liquidity_shock; h("p", "note", out, `Liquidity shock: a burst is ${sh.count_threshold}+ events in a window of ${num(sh.horizon, 3)} (the ${num(sh.quantile * 100, 0)}th percentile of training windows). ${sh.n_origins} out-of-sample origins; realised frequency ${num(sh.realised_frequency, 3)}.`);
    Q.simpleTable(out, [{ label: "Forecast", get: (x) => x[0] }, { label: "Brier score", num: true, get: (x) => num(x[1], 4) }], Object.entries(sh.brier));
    h("p", "hint", out, `Brier difference to climatology (Hawkes minus base rate): ${num(sh.brier_difference_vs_climatology.mean, 4)} ± ${num(sh.brier_difference_vs_climatology.se, 4)}. ${sh.note}`);
  }

  function showSpurious(out, r) {
    tag(out, r); h("p", "note", out, r.design);
    const s = r.specifications, rows = Object.entries(s);
    Q.simpleTable(out, [{ label: "Fitted model", get: (x) => ({ plain: "Plain multivariate Hawkes (no factor)", adjusted_oracle: "Factor-adjusted (true factor observed)", adjusted_proxy: "Factor-adjusted (causal proxy of the factor)" })[x[0]] || x[0] },
      { label: "Mean off-diagonal branching", num: true, get: (x) => num(x[1].mean_offdiag_branching.mean, 3) }, { label: "Mean self-excitation", num: true, get: (x) => num(x[1].mean_diag_branching, 3) }, { label: "Branching ratio", num: true, get: (x) => num(x[1].mean_branching_ratio, 3) },
      { label: "Rejects 'no cross-excitation' (LR, 5%)", num: true, get: (x) => `${num(100 * x[1].cross_excitation_lr_rejection.rate, 0)}% [${num(100 * x[1].cross_excitation_lr_rejection.wilson95[0], 0)}, ${num(100 * x[1].cross_excitation_lr_rejection.wilson95[1], 0)}]` }, { label: "BIC", num: true, get: (x) => num(x[1].mean_bic, 1) }], rows);
    const cb = r.cox_benchmark; h("p", "note", out, `Cox benchmark (factor, no excitation): mean BIC ${num(cb.mean_bic, 1)} against ${num(cb.factor_adjusted_hawkes_mean_bic, 1)} for the factor-adjusted Hawkes model. ${cb.reading}`);
    if (r.poisson_control) h("p", "hint", out, `Control: homogeneous Poisson events fitted by the plain model: mean off-diagonal branching ${num(r.poisson_control.mean_offdiag_branching, 3)}, LR rejection ${num(100 * r.poisson_control.cross_excitation_lr_rejection.rate, 0)}%.`);
    const cols = rows.map(([k, v]) => ({ k, v: v.mean_offdiag_branching.mean })), top = Math.max(0.05, ...cols.map((c) => c.v));
    const bars = h("div", "stack", out); bars.dataset.role = "spurious-bars"; h("h4", "", bars, "Mean off-diagonal branching attributed to the data (the data contain no excitation unless a true edge was requested)");
    for (const c of cols) { const line = h("div", "", bars); line.style.cssText = "display:grid;grid-template-columns:minmax(120px,220px) 1fr 60px;gap:8px;align-items:center;margin:4px 0"; h("span", "", line, c.k.replace(/_/g, " ")); const track = h("span", "", line); track.style.cssText = "background:var(--ghost);border-radius:4px;height:14px;display:block"; const bar = h("span", "", track); bar.style.cssText = `display:block;height:14px;border-radius:4px;background:${css("--s1")};width:${Math.max(1, 100 * c.v / top)}%`; h("span", "num", line, num(c.v, 3)); }
    for (const n of r.method_notes || []) h("p", "hint", out, n);
  }

  function showNetwork(out, r) {
    tag(out, r);
    if (r.specifications) for (const [k, n] of Object.entries(r.specifications)) { h("h4", "", out, k === "plain" ? "Plain multivariate Hawkes" : "Factor-adjusted (true factor observed)"); h("p", "hint", out, `Fitted branching ratio ${num(n.branching_ratio_fit, 3)}.`); netTable(out, n);
      Q.chartCard(out, "Excitation heat map", "Kernel-integral matrix of this fit.", { draw: (b) => heat(b, n.names, n.phi), table: (b) => Q.simpleTable(b, [{ label: "Target", get: (x) => x[0] }, ...n.names.map((nm, j) => ({ label: nm, num: true, get: (x) => num(x[1][j], 3) }))], n.names.map((nm, i) => [nm, n.phi[i]])) }); }
    else { netTable(out, r); Q.chartCard(out, "Order-book event excitation heat map", "Kernel-integral matrix among limit, market and cancel events on each side.", { draw: (b) => heat(b, r.names, r.phi), table: (b) => Q.simpleTable(b, [{ label: "Target", get: (x) => x[0] }, ...r.names.map((nm, j) => ({ label: nm, num: true, get: (x) => num(x[1][j], 3) }))], r.names.map((nm, i) => [nm, r.phi[i]])) }); }
  }

  function showCancel(out, r) {
    tag(out, r); const e = r.estimated;
    h("p", "note", out, `Queue-dependent cancellation: kappa (1 = proportional to the number of resting orders) is ${num(e.kappa_bid, 2)} on the bid and ${num(e.kappa_ask, 2)} on the ask (true value ${r.true.kappa}); the likelihood-ratio test against a queue-independent rate gives p = ${num(r.lr_queue_dependence.p_value, 6)}. Market-order size exponent: sell ${num(e.gamma_market_sell, 2)}, buy ${num(e.gamma_market_buy, 2)} (true ${r.true.gamma_size}).`);
    Q.simpleTable(out, [{ label: "Event type", get: (x) => x[0] }, { label: "Events", num: true, get: (x) => String(x[1]) }], Object.entries(r.counts)); h("p", "hint", out, r.note);
  }

  function showMM(out, r) {
    tag(out, r); const p = r.policies;
    Q.simpleTable(out, [{ label: "Quoting rule", get: (x) => x[0] }, { label: "Mean wealth", num: true, get: (x) => `${num(x[1].mean_wealth, 2)} ± ${num(x[1].mean_wealth_se, 2)}` }, { label: "Std of wealth", num: true, get: (x) => num(x[1].sd_wealth, 2) }, { label: "Mean |inventory|", num: true, get: (x) => num(x[1].mean_abs_inventory, 3) }, { label: "Max |inventory|", num: true, get: (x) => num(x[1].mean_max_abs_inventory, 2) }, { label: "Fills", num: true, get: (x) => num(x[1].mean_fills, 1) }], Object.entries(p));
    Q.simpleTable(out, [{ label: "Paired difference (common random numbers)", get: (x) => x[0].replace(/_/g, " ") }, { label: "Mean", num: true, get: (x) => num(x[1].mean, 4) }, { label: "Std error", num: true, get: (x) => num(x[1].se, 4) }], Object.entries(r.paired_differences));
    h("p", "hint", out, `Flow fitted by maximum likelihood on an independent simulated sample: branching ratio ${num(r.fitted_flow.branching_ratio, 3)} (true ${num(r.fitted_flow.true_branching_ratio, 3)}). Synthetic comparison of quoting rules; no profit claim.`);
  }

  function showExec(out, r) {
    tag(out, r);
    const rows = Object.entries(r.scenarios).map(([k, v]) => [k, v]);
    Q.simpleTable(out, [{ label: "Scenario", get: (x) => x[0].replace(/_/g, " ") }, { label: "TWAP shortfall", num: true, get: (x) => num(x[1].twap.mean_shortfall, 4) }, { label: "Avoid intensity minus TWAP", num: true, get: (x) => `${num(x[1].avoid_intensity.minus_twap.mean, 4)} ± ${num(x[1].avoid_intensity.minus_twap.se, 4)}` },
      { label: "Accelerate into adverse flow minus TWAP", num: true, get: (x) => `${num(x[1].accelerate_adverse.minus_twap.mean, 4)} ± ${num(x[1].accelerate_adverse.minus_twap.se, 4)}` },
      { label: "Discrete Almgren-Chriss minus TWAP", num: true, get: (x) => (x[1].ac_discrete ? `${num(x[1].ac_discrete.minus_twap.mean, 4)} ± ${num(x[1].ac_discrete.minus_twap.se, 4)}` : "n/a") }], rows);
    h("p", "hint", out, "Shortfall in price units per share; negative differences favour the rule. The placebo scenario carries no information in the flow: a rule that gains there is exploiting noise.");
  }

  function showLob(out, r) {
    tag(out, r); h("p", "note", out, r.note); heatBox(out, r);
    const t = r.flow_table; Q.simpleTable(out, [{ label: "Quantity", get: (x) => x[0] }, { label: "Spearman with causal intensity", num: true, get: (x) => num(x[1].spearman, 3) }, { label: "p", num: true, get: (x) => num(x[1].p_value, 3) }], Object.entries(t.correlations_with_causal_intensity));
    if (t.kyle_lambda) h("p", "hint", out, `Kyle lambda (existing estimator, per bin): ${num(t.kyle_lambda.lambda, 5)} (t = ${num(t.kyle_lambda.t, 2)}); ${t.n_bins} bins. ${t.note}`);
  }
  function heatBox(out, r) { Q.chartCard(out, "Excitation among limit-order-book event types", "Fitted kernel-integral matrix of the zero-intelligence book.", { draw: (b) => heat(b, r.names, r.phi), table: (b) => Q.simpleTable(b, [{ label: "Target", get: (x) => x[0] }, ...r.names.map((n, j) => ({ label: n, num: true, get: (x) => num(x[1][j], 3) }))], r.names.map((n, i) => [n, r.phi[i]])) }); }

  function showRecovery(out, r) {
    tag(out, r); h("p", "note", out, `True branching ratio ${num(r.true_branching_ratio, 3)}. Bias, spread and RMSE of the maximum-likelihood estimates against the observation window.`);
    Q.simpleTable(out, [{ label: "T", num: true, get: (x) => num(x.T, 0) }, { label: "Replications", num: true, get: (x) => String(x.n_rep) }, { label: "alpha bias", num: true, get: (x) => num(x.alpha[0][0].bias, 3) }, { label: "alpha RMSE", num: true, get: (x) => num(x.alpha[0][0].rmse, 3) }, { label: "Branching-ratio bias", num: true, get: (x) => num(x.branching_ratio.bias, 3) },
      { label: "Branching-ratio RMSE", num: true, get: (x) => num(x.branching_ratio.rmse, 3) }, { label: "Wald coverage of alpha (Wilson 95%)", num: true, get: (x) => `${num(100 * x.alpha_wald_coverage.rate, 0)}% [${num(100 * x.alpha_wald_coverage.wilson95[0], 0)}, ${num(100 * x.alpha_wald_coverage.wilson95[1], 0)}]` }], r.rows);
    for (const n of (r.method_notes || []).slice(0, 2)) h("p", "hint", out, n);
  }

  function showStudies(out, r) {
    if (!r.available) { h("div", "banner warn", out, r.reason); return; }
    h("div", "banner warn", out, `Precomputed SYNTHETIC studies (${r.command || "script"}, seed ${r.seed ?? "n/a"}, ${r.seconds ?? "?"} s). None is calibrated to a market.`);
    for (const [k, v] of Object.entries(r.studies || {})) {
      h("h4", "", out, k.replace(/_/g, " "));
      const lab = { ...v, event_source: "simulated", method_notes: v.notes || [] };
      if (v.specifications) showSpurious(out, lab); else if (v.rows) showRecovery(out, lab); else if (v.scenarios) showExec(out, lab); else if (v.policies) showMM(out, lab);
      else { const rows = []; const walk = (o, p) => { for (const [k, x] of Object.entries(o)) { if (Array.isArray(x) && x.length > 6) continue; if (x && typeof x === "object" && !Array.isArray(x)) walk(x, p + k + "."); else if (typeof x === "number") rows.push([p + k, num(x, 3)]); else if (Array.isArray(x)) rows.push([p + k, x.map((y) => (typeof y === "number" ? num(y, 3) : String(y))).join(", ")]); } }; walk(v, "");
        Q.simpleTable(out, [{ label: "Quantity", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => x[1] }], rows); }
    }
  }
})();
