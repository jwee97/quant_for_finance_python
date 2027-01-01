/* Statistical inference foundations card (PHASE II Wave 3). Mounted on the Research Evidence page by evidence.js (``Q.inferenceFoundations(root)``), under the Sequential Evidence card.

   Runs the fixed-sample tests of src/validation (Diebold-Mariano with the Harvey-Leybourne-Newbold correction, Clark-West, Giacomini-White, the Model Confidence Set, dependence-aware intervals, the single
   multiple-testing front door, the selection-leakage controls) through /api/inference/*. Every result shows an evidence badge (theorem / simulation / empirical), a data-source badge (your numbers / synthetic),
   and the assumptions panel of the registry entry (conditions, failure modes, valid and invalid regimes, references with their verification level). Whatever the server sends goes in with textContent. */
(() => {
  "use strict";
  const Q = window.QL, { h, api } = Q;
  const MODES = [["dm", "Forecast comparison: Diebold-Mariano (HLN)"], ["clark_west", "Nested models: Clark-West"], ["giacomini_white", "Conditional ability: Giacomini-White"], ["mcs", "Model confidence set"],
    ["interval", "Interval for a dependent series"], ["testing", "Multiple testing (one front door)"], ["panel", "Panel mean: cluster-robust interval"], ["leakage", "Selection-leakage controls (synthetic)"]];
  const CLASS = { theorem: "theorem", simulation: "simulation", empirical: "empirical", asymptotic: "asymptotic only (finite-sample size below nominal)" };
  const S = { mode: "dm", reg: null }, loaded = {};                       // loaded[mode]: the form as the "Load a synthetic example" button left it, to tell an unedited example from numbers the user typed or changed
  const f = { a: "", b: "", actual: "", restricted: "", unrestricted: "", horizon: "1", kernel: "rectangular", hln: true, inst: "", losses: "", alpha: "0.10", stat: "T_R", series: "", method: "hac", statistic: "mean",
    tmethod: "bh", pvals: "", control: "leaky_screen", seed: "7", pvalues: "", pent: "", ptime: "", cluster: "two_way" };
  const nums = (t) => String(t).split(/[\s,;]+/).filter((x) => x !== "").map(Number);
  const fmt = (v, d = 4) => (v === null || v === undefined || (typeof v === "number" && !isFinite(v)) ? "n/a" : typeof v === "number" ? Q.num(v, d) : String(v));
  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function gauss(r) { return Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); }
  const join = (a) => a.map((x) => x.toFixed(4)).join(", ");
  function example(mode) {
    const r = rng(11), n = 120;
    if (mode === "dm") { const e1 = Array.from({ length: n }, () => gauss(r)), e2 = Array.from({ length: n }, () => 1.1 * gauss(r)); f.a = join(e1.map((x) => x * x)); f.b = join(e2.map((x) => x * x)); }
    if (mode === "clark_west") { const x = Array.from({ length: n }, () => gauss(r)), y = x.map((v) => 0.3 * v + gauss(r)); f.actual = join(y); f.restricted = join(y.map(() => 0)); f.unrestricted = join(x.map((v) => 0.3 * v)); }
    if (mode === "giacomini_white") { const x = Array.from({ length: n }, () => (r() < 0.5 ? -1 : 1)); f.a = join(x.map((v) => 0.4 * v + gauss(r))); f.b = join(x.map(() => 0)); f.inst = x.map((v) => `1, ${v}`).join("\n"); }
    if (mode === "mcs") { f.losses = Array.from({ length: 200 }, () => [0, 1, 2, 3].map((j) => (gauss(r) ** 2 + (j === 3 ? 0.6 : 0)).toFixed(4)).join(", ")).join("\n"); }
    if (mode === "interval") { let v = 0; f.series = join(Array.from({ length: 250 }, () => { v = 0.6 * v + gauss(r); return v; })); }
    if (mode === "panel") { const N = 12, T = 10, a = Array.from({ length: N }, () => gauss(r)), c = Array.from({ length: T }, () => gauss(r)), v = [], en = [], ti = []; for (let t = 0; t < T; t++) for (let i = 0; i < N; i++) { v.push(0.1 + a[i] + 0.7 * c[t] + gauss(r)); en.push("e" + i); ti.push("t" + t); } f.pvalues = join(v); f.pent = en.join(", "); f.ptime = ti.join(", "); }
    if (mode === "testing") f.pvals = "0.0004, 0.003, 0.012, 0.03, 0.2, 0.45, 0.6, 0.81";
  }
  function badge(parent, text, kind) { const b = h("span", "badge " + (kind || ""), parent, text); b.dataset.role = "inference-badge"; b.style.cssText = "display:inline-block;padding:2px 8px;border-radius:10px;border:1px solid currentColor;margin-right:6px;font-size:12px"; return b; }
  function assumptions(parent, id) {
    const e = S.reg && S.reg.methods.find((m) => m.method_id === id);
    const box = h("div", "assumptions", parent); box.dataset.role = "inference-assumptions";
    if (!e) { h("p", "hint", box, "No registry entry for this method: its assumptions are not stated, so treat the result as unqualified."); return; }
    h("h4", "", box, "What this result assumes");
    h("p", "", box, "Guarantee: " + e.theorem_guarantee);
    const ul = h("ul", "", box); for (const c of e.conditions) h("li", "", ul, "Needs: " + c); for (const c of e.failure_modes) h("li", "", ul, "Fails when: " + c);
    h("p", "hint", box, "Valid: " + e.valid_regimes + ". Not valid: " + e.invalid_regimes + ".");
    h("p", "hint", box, "References: " + e.references.map((r) => `${r.citation} [${r.label}]`).join("; "));
    if (e.observed && Object.keys(e.observed).length) h("p", "hint", box, "Observed in simulation (synthetic): " + JSON.stringify(e.observed).slice(0, 400));
  }
  function show(out, res, id, unedited) {
    out.replaceChildren();
    const top = h("div", "", out);
    badge(top, "Evidence: " + (CLASS[(res.evidence_class || "").split(/[ (]/)[0]] || "unclassified"), "ev"); badge(top, res.source === "synthetic" ? "Synthetic data" : unedited ? "Synthetic example (unedited)" : "Your numbers", "src");
    if (res.evidence_class) h("p", "hint", out, res.evidence_class);
    const rows = Object.entries(res).filter(([k, v]) => typeof v !== "object" && !["source", "evidence_class", "registry_id", "assumptions"].includes(k));
    Q.simpleTable(out, [{ label: "Quantity", get: (x) => x[0].replace(/_/g, " ") }, { label: "Value", get: (x) => fmt(x[1]) }], rows);
    for (const k of ["steps", "extras"]) if (Array.isArray(res[k]) && res[k].length) Q.simpleTable(out, Object.keys(res[k][0]).map((c) => ({ label: c.replace(/_/g, " "), get: (x) => fmt(x[c]) })), res[k]);
    if (res.coverage_label && res.coverage_label.claim) h("p", "hint", out, "Coverage: " + res.coverage_label.claim + ".");
    if (res.members) h("p", "", out, "Models in the confidence set: " + res.members.join(", ") + ". Eliminated, in order: " + (res.eliminated_order.join(", ") || "none") + ".");
    if (res.rejected) h("p", "", out, "Rejected: " + res.rejected.map((r, i) => (r ? "#" + (i + 1) : null)).filter(Boolean).join(", ") + " (" + res.n_rejected + " of " + res.n_tests + "). Controls " + res.error_rate + "; needs: " + res.dependence_assumption + ".");
    if (res.status) h("p", "", out, "Selection-leakage test: " + res.status + ". " + res.reason + " (expected for this control: " + res.expected + ")");
    if (res.status && res.changed_by && Object.keys(res.changed_by).length) h("p", "hint", out, "Changes by transformation of the later rows: " + Object.entries(res.changed_by).map(([k, v]) => k.replace(/_/g, " ") + " " + v).join("; ") + ". p-value " + fmt(res.p_value) + " (" + res.test + ").");
    if (res.status && Array.isArray(res.violations) && res.violations.length) h("p", "", out, "Fits outside the training window: " + res.violations.join("; ") + ".");
    if (res.status === "inconclusive") h("p", "hint", out, "Inconclusive is not a pass: the test could not establish that it would have seen a leak.");
    if (res.status && Array.isArray(res.cannot_detect)) h("p", "hint", out, "This check cannot see: " + res.cannot_detect.join("; ") + ".");
    if (res.reason && res.degenerate) h("p", "hint", out, res.reason);
    assumptions(out, res.registry_id || id);
  }
  Q.inferenceFoundations = async (root) => {
    const card = h("div", "card", root); card.dataset.role = "inference-card";
    h("h3", "", card, "Statistical inference foundations");
    h("p", "note", card, "Fixed-sample tests that account for dependence, small samples, nesting and the size of a search, each with what it assumes beside the result. The guarantees are asymptotic: the simulations that measure them are on synthetic data and say nothing about real markets.");
    try { S.reg = await api("/api/inference/registry"); } catch (e) { S.reg = null; }
    const row = h("div", "params", card), out = h("div", "stack", card); out.dataset.role = "inference-results"; out.setAttribute("aria-live", "polite");
    h("p", "hint", out, "Nothing run yet: choose an analysis, enter numbers (or load the synthetic example) and press Run.");
    const status = h("span", "hint", card, "");
    const mk = () => {
      row.replaceChildren();
      const sel = (label, key, opts, rebuild) => { const l = h("label", "f", row, label), s = h("select", "", l); s.dataset.key = key; for (const [v, t] of opts) { const o = h("option", "", s, t); o.value = v; if (String(f[key]) === v) o.selected = true; } s.addEventListener("change", () => { f[key] = s.value; if (rebuild) mk(); }); };
      const inp = (label, key) => { const l = h("label", "f", row, label), i = h("input", "", l); i.dataset.key = key; i.value = f[key]; i.addEventListener("input", () => { f[key] = i.value; }); };
      const area = (label, key) => { const l = h("label", "f", row, label), t = h("textarea", "", l); t.dataset.key = key; t.rows = 3; t.value = f[key]; t.addEventListener("input", () => { f[key] = t.value; }); };
      const m = S.mode;
      const l0 = h("label", "f", row, "Analysis"), s0 = h("select", "", l0); s0.dataset.key = "mode"; for (const [v, t] of MODES) { const o = h("option", "", s0, t); o.value = v; if (v === m) o.selected = true; }
      s0.addEventListener("change", () => { S.mode = s0.value; mk(); out.replaceChildren(); });
      if (m === "dm") { area("Loss of forecaster A (one per observation)", "a"); area("Loss of forecaster B (same targets)", "b"); inp("Forecast horizon h (steps ahead)", "horizon"); sel("Variance kernel", "kernel", [["rectangular", "Rectangular, lag h-1"], ["bartlett", "Bartlett (Newey-West)"], ["parzen", "Parzen"], ["qs", "Quadratic spectral"]]); sel("Small-sample correction", "hln", [["true", "Harvey-Leybourne-Newbold (once)"], ["false", "None"]]); }
      if (m === "clark_west") { area("Actual values", "actual"); area("Restricted (small) model forecasts", "restricted"); area("Unrestricted (large) model forecasts", "unrestricted"); inp("Forecast horizon h", "horizon"); }
      if (m === "giacomini_white") { area("Loss of A", "a"); area("Loss of B", "b"); area("Instruments known at the forecast origin (one row per observation, comma separated; empty = constant only)", "inst"); inp("Forecast horizon h", "horizon"); }
      if (m === "mcs") { area("Losses: one row per time, one column per model", "losses"); inp("Level alpha", "alpha"); sel("Statistic", "stat", [["T_R", "T_R (range)"], ["T_max", "T_max"]]); inp("Seed", "seed"); }
      if (m === "interval") { area("Series (returns, IC, ...)", "series"); sel("Statistic", "statistic", [["mean", "Mean"], ["std", "Standard deviation"], ["sharpe", "Sharpe ratio (per period)"]]); sel("Method", "method", [["hac", "HAC (Newey-West), mean only"], ["studentised", "Studentised stationary bootstrap (HAC pivot), mean only"], ["stationary", "Stationary bootstrap (percentile; under-covers)"], ["moving", "Moving-block bootstrap"], ["circular", "Circular-block bootstrap"], ["subsampling", "Subsampling"], ["iid", "i.i.d. bootstrap (refused if the series is serially correlated)"]]); inp("Seed", "seed"); }
      if (m === "testing") { sel("Procedure", "tmethod", [["bonferroni", "Bonferroni (FWER, any dependence)"], ["holm", "Holm (FWER, any dependence)"], ["bh", "Benjamini-Hochberg (FDR, independence or PRDS)"], ["by", "Benjamini-Yekutieli (FDR, any dependence)"], ["storey", "Storey q-values (asymptotic)"]]); area("p-values", "pvals"); inp("Level alpha", "alpha"); }
      if (m === "panel") { area("Observations (one per entity and period)", "pvalues"); area("Entity label of each observation", "pent"); area("Period label of each observation", "ptime"); sel("Clustering", "cluster", [["two_way", "Two-way: entity and period"], ["entity", "Entity (serial dependence within an entity)"], ["time", "Period (cross-sectional dependence)"], ["none", "None (i.i.d., for comparison only)"]]); }
      if (m === "leakage") { sel("Pipeline (planted control)", "control", [["clean_screen", "Clean screen (negative control)"], ["leaky_screen", "Whole-sample screen (planted leak)"], ["clean_tuning", "Tuning inside the training window"], ["leaky_tuning", "Tuning on the evaluation window (planted leak)"], ["structural_clean", "Fit ledger: every fit inside the training window"], ["structural_leaky", "Fit ledger: whole-sample fit (planted leak)"]]); inp("Seed", "seed"); }
      const ex = h("button", "btn", row, m === "leakage" ? "Seed data are always synthetic" : "Load a synthetic example"); ex.dataset.role = "inference-example"; ex.type = "button"; ex.disabled = m === "leakage";
      ex.addEventListener("click", () => { example(m); loaded[m] = JSON.stringify(f); mk(); });
      const run = h("button", "btn primary", row, "Run"); run.dataset.role = "inference-run"; run.type = "button";
      run.addEventListener("click", async () => {
        status.textContent = "Running..."; run.disabled = true;
        try {
          let res;
          const horizon = Number(f.horizon);
          if (m === "dm") res = await api("/api/inference/forecast_comparison", { test: "dm", loss_a: nums(f.a), loss_b: nums(f.b), horizon, kernel: f.kernel, hln: String(f.hln) === "true" });
          if (m === "clark_west") res = await api("/api/inference/forecast_comparison", { test: "clark_west", actual: nums(f.actual), restricted: nums(f.restricted), unrestricted: nums(f.unrestricted), horizon });
          if (m === "giacomini_white") { const body = { test: "giacomini_white", loss_a: nums(f.a), loss_b: nums(f.b), horizon }; const rows = f.inst.split("\n").filter((x) => x.trim()); if (rows.length) body.instruments = rows.map(nums); res = await api("/api/inference/forecast_comparison", body); }
          if (m === "mcs") res = await api("/api/inference/mcs", { losses: f.losses.split("\n").filter((x) => x.trim()).map(nums), alpha: Number(f.alpha), statistic: f.stat, seed: Number(f.seed) });
          if (m === "interval") res = await api("/api/inference/interval", { series: nums(f.series), statistic: f.statistic, method: f.method, seed: Number(f.seed) });
          if (m === "testing") res = await api("/api/inference/multiple_testing", { method: f.tmethod, p: nums(f.pvals), alpha: Number(f.alpha) });
          if (m === "panel") res = await api("/api/inference/panel_interval", { values: nums(f.pvalues), entity: f.pent.split(/[\s,;]+/).filter((x) => x), period: f.ptime.split(/[\s,;]+/).filter((x) => x), cluster: f.cluster });
          if (m === "leakage") res = await api("/api/inference/leakage_demo", { control: f.control, seed: Number(f.seed) });
          show(out, res, m, loaded[m] !== undefined && loaded[m] === JSON.stringify(f)); status.textContent = "";
        } catch (e) { out.replaceChildren(); const p = h("p", "error", out, "Refused or failed: " + e.message); p.dataset.role = "inference-error"; status.textContent = ""; }
        run.disabled = false;
      });
    };
    mk();
  };
})();
