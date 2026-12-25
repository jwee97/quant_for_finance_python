/* Statistical Evidence Lab, part one: sequential (anytime-valid) evidence. Mounted on the Research Evidence page by evidence.js (``Q.evidenceSequential(root)``).

   Every number comes from /api/evidence/sequential/* (src/validation/sequential.py): the e-process is the capital of a gambler betting against the null, and "enough evidence" is a capital of 1/alpha, which
   holds however often the series was looked at. The page shows what each method assumes next to its result, offers only the train and validation segments of a saved experiment (the protected
   segments are read through an evaluation plan), and labels the simulations as synthetic. */
(() => {
  "use strict";
  const Q = window.QL, { h, api, css } = Q, C = Q.C;
  const MODES = [["series", "Monitor a series (returns of an experiment, or your own numbers)"], ["compare", "Compare two experiments"], ["risk", "Backtest VaR and Expected Shortfall"],
    ["candidates", "Candidates: e-values against the Reality Check"], ["decay", "Alpha decay monitor (e-detector)"], ["ledger", "Prospective ledger of a strategy version"],
    ["fdr", "Online false discovery rate (p-values or e-values)"], ["sprt", "Sequential probability ratio test"], ["simulate", "Simulations of the methods (synthetic data)"]];
  const SIMS = [["peeking", "Peeking: false positives under continuous monitoring"], ["power", "Power and stopping time"], ["violations", "What happens when an assumption fails"], ["fdr", "Online false discovery rate"], ["var_es", "VaR / ES backtests"]];
  const S = { mode: "series", runs: null, form: { exp: "", exp2: "", segment: "validation", column: "net", bound: "0.2", nullMean: "0", alpha: "0.05", side: "greater", source: "experiment", values: "", level: "0.975", sharpe: false, refDays: "250", delta: "0.0005", decayAlpha: "0.001", procedure: "lord_pp", stream: "", mu0: "0", mu1: "0.001", sigma: "0.01", beta: "0.2", strategy: "", horizon: "1", refIc: "", lam: "0.5", window: "250", sim: "peeking", nSims: "200", picked: new Set() } };
  const num = (v, d = 3) => (v === null || v === undefined || !isFinite(v) ? "n/a" : Q.num(v, d));

  Q.evidenceSequential = (root) => {
    const card = h("div", "card", root); card.dataset.role = "sequential-card";
    h("h3", "", card, "Sequential evidence");
    h("p", "note", card, "How much evidence has accumulated so far, in a form that stays valid however often you look and whenever you stop. A p-value checked after every observation and stopped at the first 0.05 rejects far too often; an e-process "
      + "does not. The price is that each method names what it needs: bounded observations, a null about the conditional mean, and (for the online FDR rules) independence. Those are shown with every result.");
    const f = S.form, row = h("div", "params", card);
    const sel = (label, key, options, on) => { const l = h("label", "f", row, label), s = h("select", "", l); s.dataset.key = key; for (const [v, t] of options) { const o = h("option", "", s, t); o.value = v; if (String(f[key]) === String(v)) o.selected = true; } s.addEventListener("change", () => { f[key] = s.value; if (on) on(); }); return s; };
    const inp = (label, key, opts) => { const l = h("label", "f", row, label), i = h("input", "", l); i.dataset.key = key; i.value = f[key]; if (opts && opts.type) i.type = opts.type; if (opts && opts.step) i.step = opts.step; i.addEventListener("input", () => { f[key] = i.value; }); return i; };
    const out = h("div", "stack", card); out.dataset.role = "seq-results"; out.setAttribute("aria-live", "polite");
    { const hint = h("p", "hint", out, "Nothing run yet: set the inputs and press Run."); hint.dataset.role = "empty-hint"; new MutationObserver(() => { if (out.children.length > 1 && hint.parentNode === out) hint.remove(); }).observe(out, { childList: true }); }
    const runs = () => S.runs || [];
    const expOptions = () => runs().slice(0, 80).map((r) => [r.id, `${r.name || r.id} · ${r.model || ""} · Sharpe ${num(r["oos.sharpe"], 2)}${r.validation_status === "unvalidated" ? " · Unvalidated" : (r.validation_status && r.validation_status !== "not_applicable" ? " · " + r.validation_status : "")}`]);
    const apiS = (path, body) => api(path, f.ack ? { ...body, acknowledge_unvalidated: true } : body);                    // S14.0.27: an unvalidated experiment is refused unless the person ticks the exploratory box
    f.mode = S.mode;
    const status = h("span", "hint", card, "");
    const mk = () => {
      row.replaceChildren();
      sel("Analysis", "mode", MODES, () => { S.mode = f.mode; mk(); out.replaceChildren(); });
      const mode = S.mode;
      const needExp = ["series", "compare", "risk", "candidates"].includes(mode);
      if (needExp && !runs().length && S.runs !== null) { h("p", "note", row, "No saved experiment yet: train one in the Machine Learning Lab. (A series of your own numbers can still be analysed.)"); }
      if (mode === "series") {
        sel("Series", "source", [["experiment", "A saved experiment's daily returns"], ["values", "Numbers I type (one per line or comma separated)"]], mk);
        if (f.source === "experiment") { sel("Experiment", "exp", expOptions()); sel("Return", "column", [["net", "Net of costs"], ["gross", "Gross"], ["excess", "Net minus the benchmark"]], null); }
        else { const l = h("label", "f", row, "Values"), t = h("textarea", "", l); t.dataset.key = "values"; t.rows = 3; t.value = f.values; t.addEventListener("input", () => { f.values = t.value; }); }
        inp("Null mean (is the true mean above this?)", "nullMean", { type: "number", step: "any" });
        sel("Direction", "side", [["greater", "Test for a mean ABOVE the null"], ["less", "Test for a mean BELOW the null"]]);
      }
      if (mode === "series") { const l = h("label", "f inline", row), cb = h("input", "", l); cb.type = "checkbox"; cb.checked = !!f.sharpe; cb.dataset.key = "sharpe"; cb.addEventListener("change", () => { f.sharpe = cb.checked; }); l.appendChild(document.createTextNode(" Also bound the Sharpe ratio")); }
      if (mode === "decay") { sel("Experiment", "exp", expOptions()); inp("Days that fix the reference level", "refDays", { type: "number" }); inp("Smallest fall in the mean per day worth detecting (delta)", "delta", { type: "number", step: "any" }); inp("Error rate (1 / average run length)", "decayAlpha", { type: "number", step: "any" }); }
      if (mode === "ledger") { inp("Strategy version (the ledger to read)", "strategy", {}); inp("Decision horizon in days (decisions are thinned to non-overlapping windows)", "horizon", { type: "number" }); inp("Reference rank IC for the decay monitor (optional)", "refIc", { type: "number", step: "any" }); }
      if (mode === "fdr") {
        sel("Procedure", "procedure", [["lord_pp", "LORD++ (p-values, independent)"], ["saffron", "SAFFRON (p-values, independent)"], ["e_lond", "e-LOND (e-values, any dependence, fully online)"], ["online_e_bh", "Online e-BH (e-values, any dependence; may reject a hypothesis after it arrived)"], ["e_bh", "e-BH (e-values, any dependence, batch)"], ["e_bonferroni", "e-Bonferroni (e-values)"]]);
        const l = h("label", "f", row, "Values in the order they arrived (p-values for LORD++ and SAFFRON, e-values for the others)"), t = h("textarea", "", l); t.dataset.key = "stream"; t.rows = 3; t.value = f.stream; t.addEventListener("input", () => { f.stream = t.value; });
        inp("SAFFRON candidate threshold lambda", "lam", { type: "number", step: "any" });
      }
      if (mode === "sprt") { sel("Series", "source", [["experiment", "A saved experiment's daily returns"], ["values", "Numbers I type"]], mk); if (f.source === "experiment") sel("Experiment", "exp", expOptions()); else { const l = h("label", "f", row, "Values"), t = h("textarea", "", l); t.dataset.key = "values"; t.rows = 3; t.value = f.values; t.addEventListener("input", () => { f.values = t.value; }); }
        inp("Null mean mu0", "mu0", { type: "number", step: "any" }); inp("Alternative mean mu1", "mu1", { type: "number", step: "any" }); inp("Standard deviation sigma (declared)", "sigma", { type: "number", step: "any" }); inp("Type I error alpha", "alpha", { type: "number", step: "any" }); inp("Type II error beta", "beta", { type: "number", step: "any" }); }
      if (mode === "compare") { sel("Experiment A", "exp", expOptions()); sel("Experiment B", "exp2", expOptions()); }
      if (mode === "risk") { sel("Experiment", "exp", expOptions()); inp("VaR / ES level", "level", { type: "number", step: "0.005" }); inp("Rolling window for the forecasts (days)", "window", { type: "number" }); }
      if (mode === "candidates") {
        const l = h("label", "f", row, "Candidates (choose at least two experiments)"), box = h("div", "chips", l); box.dataset.key = "picked";
        for (const [id, t] of expOptions()) { const lab = h("label", "inline", box), cb = h("input", "", lab); cb.type = "checkbox"; cb.value = id; cb.checked = f.picked.has(id); cb.addEventListener("change", () => { if (cb.checked) f.picked.add(id); else f.picked.delete(id); }); lab.appendChild(document.createTextNode(" " + t)); }
      }
      if (["series", "compare", "risk", "candidates", "decay", "sprt"].includes(mode)) { const al = h("label", "inline", row), ak = h("input", "", al); ak.type = "checkbox"; ak.checked = !!f.ack; ak.dataset.key = "ack"; ak.addEventListener("change", () => { f.ack = ak.checked; }); al.appendChild(document.createTextNode(" Allow an UNVALIDATED experiment (the result is then labelled exploratory)")); }
      if (mode === "simulate") { sel("Study", "sim", SIMS); inp("Simulations", "nSims", { type: "number" }); }
      if (["series", "compare", "candidates", "decay", "sprt"].includes(mode) && !((mode === "series" || mode === "sprt") && f.source === "values")) sel("Segment", "segment", [["validation", "Validation"], ["train", "Training (in-sample)"]]);
      if (["series", "compare", "candidates", "decay"].includes(mode)) { inp("Largest absolute value an observation can take (declared in advance)", "bound", { type: "number", step: "any" }); }
      if (["series", "compare", "risk", "candidates", "ledger", "fdr"].includes(mode)) inp("Error rate alpha", "alpha", { type: "number", step: "any" });
      const go = h("button", "btn primary", row, "Run"); go.type = "button"; go.dataset.role = "seq-run";
      go.addEventListener("click", () => run(go));
    };
    const run = async (go) => {
      out.replaceChildren(); status.textContent = "Computing…"; go.disabled = true;
      try {
        const num2 = (k, label) => { const v = Number(f[k]); if (!isFinite(v)) throw new Error(`${label} must be a number`); return v; };
        const needsBound = ["series", "compare", "candidates", "decay"].includes(S.mode);
        const alpha = ["simulate", "sprt", "decay"].includes(S.mode) ? Number(f.alpha) : num2("alpha", "Alpha"), bound = needsBound ? num2("bound", "The bound") : 0.2, seg = f.segment;
        let res, kind = S.mode;
        if (kind === "series") {
          const body = { alpha, bound, null_mean: num2("nullMean", "The null mean"), side: f.side, sharpe: !!f.sharpe };
          if (f.source === "experiment") { if (!f.exp) throw new Error("Choose an experiment"); Object.assign(body, { experiment: f.exp, segment: seg, column: f.column }); }
          else { const v = f.values.split(/[\s,;]+/).filter(Boolean).map(Number); if (v.length < 5 || v.some((x) => !isFinite(x))) throw new Error("Enter at least five numbers"); body.values = v; }
          res = await apiS("/api/evidence/sequential/series", body); showSeries(out, res, alpha);
        } else if (kind === "compare") {
          if (!f.exp || !f.exp2) throw new Error("Choose two experiments");
          res = await apiS("/api/evidence/sequential/compare", { experiment_a: f.exp, experiment_b: f.exp2, segment: seg, bound, alpha }); showCompare(out, res, alpha);
        } else if (kind === "risk") {
          if (!f.exp) throw new Error("Choose an experiment");
          res = await apiS("/api/evidence/sequential/risk", { experiment: f.exp, segment: "validation", level: num2("level", "Level"), window: num2("window", "Window"), alpha }); showRisk(out, res, alpha);
        } else if (kind === "candidates") {
          if (f.picked.size < 2) throw new Error("Choose at least two experiments");
          res = await apiS("/api/evidence/sequential/candidates", { experiments: [...f.picked], segment: seg, bound, alpha }); showCandidates(out, res, alpha);
        } else if (kind === "decay") {
          if (!f.exp) throw new Error("Choose an experiment");
          res = await apiS("/api/evidence/sequential/decay", { experiment: f.exp, segment: seg, reference_days: num2("refDays", "Reference days"), delta: num2("delta", "Delta"), alpha: num2("decayAlpha", "Error rate"), bound }); showDecay(out, res);
        } else if (kind === "ledger") {
          if (!f.strategy.trim()) throw new Error("Name the strategy version whose ledger to read");
          const body = { strategy_version: f.strategy.trim(), horizon: num2("horizon", "Horizon"), alpha }; if (String(f.refIc).trim() !== "") body.reference_ic = num2("refIc", "Reference IC");
          res = await apiS("/api/evidence/sequential/ledger", body); showLedger(out, res, alpha);
        } else if (kind === "fdr") {
          const v = f.stream.split(/[\s,;]+/).filter(Boolean).map(Number); if (v.length < 5 || v.some((x) => !isFinite(x))) throw new Error("Enter at least five numbers");
          res = await apiS("/api/evidence/sequential/fdr", { procedure: f.procedure, values: v, alpha, lam: num2("lam", "Lambda") }); showFdr(out, res);
        } else if (kind === "sprt") {
          const body = { mu0: num2("mu0", "mu0"), mu1: num2("mu1", "mu1"), sigma: num2("sigma", "Sigma"), alpha: num2("alpha", "Alpha"), beta: num2("beta", "Beta") };
          if (f.source === "experiment") { if (!f.exp) throw new Error("Choose an experiment"); Object.assign(body, { experiment: f.exp, segment: seg }); } else { const v = f.values.split(/[\s,;]+/).filter(Boolean).map(Number); if (v.length < 5 || v.some((x) => !isFinite(x))) throw new Error("Enter at least five numbers"); body.values = v; }
          res = await apiS("/api/evidence/sequential/sprt", body); showSprt(out, res);
        } else { res = await apiS("/api/evidence/sequential/simulate", { study: f.sim, n_sims: num2("nSims", "Simulations") }); showSim(out, res); }
        if (res && res.validation_status) { const vb = h("div", res.validation && res.validation.exploratory ? "banner err" : "note", out); vb.dataset.role = "validation-status"; vb.textContent = res.validation && res.validation.exploratory ? "EXPLORATORY: an UNVALIDATED experiment took part (weakest status: " + res.validation_status + "). This is not formal evidence." : "Benchmark status: " + res.validation_status; }
        if (res && res.method_notes) for (const n of res.method_notes) h("p", "hint", out, n);
      } catch (e) { h("div", "banner err", out, e.message); }
      status.textContent = ""; go.disabled = false;
    };
    if (S.runs === null) {
      S.runs = [];
      api("/api/ml/experiments").then((d) => { S.runs = d.rows || []; if (!f.exp && S.runs.length) f.exp = S.runs[0].id; if (!f.exp2 && S.runs.length > 1) f.exp2 = S.runs[1].id; mk(); }, () => { mk(); });
    }
    if (!f.exp && runs().length) f.exp = runs()[0].id;
    if (!f.exp2 && runs().length > 1) f.exp2 = runs()[1].id;
    mk();
  };

  function assumptions(parent, defs) {
    const d = h("details", "card"); d.dataset.role = "seq-assumptions";
    h("summary", "", d, "What this relies on");
    for (const [k, m] of Object.entries(defs || {})) {
      const b = h("div", "stack", d);
      h("h4", "", b, m.label || k);
      Q.simpleTable(b, [{ label: "", get: (r) => r[0] }, { label: "", get: (r) => r[1] }], [["Guarantee", m.guarantee], ["Null", m.null], ["Bounded observations", m.bounded], ["Dependence", m.dependence], ["Moments", m.moments], ["Reference", m.reference]]);
    }
    parent.appendChild(d);
  }

  const L10 = (a) => a.map((v) => (v === null ? null : v / Math.LN10));
  function showSeries(out, r, alpha) {
    window.QL.declareOrigin(out, r);
    h("p", "note", out, r.reading); h("p", "hint", out, `Source: ${r.source_description}. Bounds declared: [${num(r.bounds[0])}, ${num(r.bounds[1])}].`);
    const thr = Math.log10(1 / alpha), xs = r.log_e_index;
    Q.chartCard(out, "Evidence against the null (log10 of the e-process)", `The gambler's capital on a log scale. Above the dashed line (${(1 / alpha).toFixed(0)}×, alpha = ${alpha}) the null is rejected, and stays rejected: the running maximum is what counts.`, {
      draw: (b) => C.line(b, { xs, xFormat: (v) => String(Math.round(v)), xLabel: "Observations", series: [{ name: "Mixture of bets", color: css("--s1"), values: L10(r.log_e_mixture) }, { name: "Plug-in bet (aGRAPA)", color: css("--s2"), values: L10(r.log_e_agrapa) },
        { name: `Reject at ${alpha}`, color: css("--neg"), dash: true, values: xs.map(() => thr) }], baseline: 0, yFormat: (v) => v.toFixed(1), height: 240 }),
      table: (b) => Q.simpleTable(b, [{ label: "Observations", num: true, get: (i) => String(xs[i]) }, { label: "log10 e (mixture)", num: true, get: (i) => num(r.log_e_mixture[i] / Math.LN10, 2) }], xs.map((_, i) => i).filter((i) => i % Math.max(1, Math.floor(xs.length / 30)) === 0)) });
    const cs = r.confidence_sequence;
    Q.chartCard(out, `Where the true mean can be (${Math.round(100 * (1 - alpha))}% confidence sequence)`, "Valid at every time at once, so the band may be read after every observation, provided the conditional mean is constant (i.i.d. or stationary). A mean that changes over time is NOT covered.", {
      draw: (b) => C.line(b, { xs: cs.times, xFormat: (v) => String(Math.round(v)), xLabel: "Observations", series: [{ name: "Running mean", color: css("--s1"), values: cs.estimate }, { name: "Lower", color: css("--s2"), dash: true, values: cs.lower }, { name: "Upper", color: css("--s2"), dash: true, values: cs.upper },
        { name: "Null", color: css("--neg"), dash: true, values: cs.times.map(() => r.null_mean) }], yFormat: (v) => v.toPrecision(2), height: 240 }),
      table: (b) => Q.simpleTable(b, [{ label: "Observations", num: true, get: (i) => String(cs.times[i]) }, { label: "Lower", num: true, get: (i) => num(cs.lower[i], 4) }, { label: "Mean", num: true, get: (i) => num(cs.estimate[i], 4) }, { label: "Upper", num: true, get: (i) => num(cs.upper[i], 4) }],
        cs.times.map((_, i) => i).filter((i) => i % Math.max(1, Math.floor(cs.times.length / 25)) === 0)) });
    if (r.sharpe_bounds) { const sb = r.sharpe_bounds;
      Q.chartCard(out, `Sharpe ratio bounds, per period (${Math.round(100 * (1 - alpha))}%)`, "An exact transformation: bounds on rho = mean / sqrt(second moment) mapped through S = rho / sqrt(1 - rho^2). Needs a constant mean and second moment (i.i.d. or stationary). Per day, not annualised; an unbounded upper edge means the data cannot yet exclude any large Sharpe ratio.", {
        draw: (b) => C.line(b, { xs: sb.times, xFormat: (v) => String(Math.round(v)), xLabel: "Observations", series: [{ name: "Estimate", color: css("--s1"), values: sb.estimate }, { name: "Lower", color: css("--s2"), dash: true, values: sb.lower }, { name: "Upper", color: css("--s2"), dash: true, values: sb.upper }], baseline: 0, yFormat: (v) => v.toFixed(2), height: 220 }),
        table: (b) => Q.simpleTable(b, [{ label: "Observations", num: true, get: (i) => String(sb.times[i]) }, { label: "Lower", num: true, get: (i) => num(sb.lower[i], 3) }, { label: "Estimate", num: true, get: (i) => num(sb.estimate[i], 3) }, { label: "Upper", num: true, get: (i) => num(sb.upper[i], 3) }], sb.times.map((_, i) => i).filter((i) => i % Math.max(1, Math.floor(sb.times.length / 20)) === 0)) }); }
    const m = r.mixture, a = r.agrapa, fs = r.fixed_sample_reference;
    Q.simpleTable(out, [{ label: "Measure", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => x[1] }],
      [["Observations", String(r.n)], ["Final e-value (mixture)", num(m.final_e, 3)], ["Anytime-valid p (1 / running maximum)", num(m.anytime_valid_p, 4)], ["First observation at which evidence reached 1/alpha", m.rejections[String(alpha)].first_index === null ? "never" : String(m.rejections[String(alpha)].first_index + 1)],
        ["Final e-value (plug-in bet)", num(a.final_e, 3)], ["Mean", num(fs.mean, 5)], ["Ordinary t statistic (one look only, no autocorrelation correction)", num(fs.t_statistic, 2)]]);
    assumptions(out, r.assumptions);
  }

  function showCompare(out, r, alpha) {
    window.QL.declareOrigin(out, r);
    h("p", "note", out, `Verdict: ${r.verdict}. Mean loss difference (A minus B) ${num(r.mean_loss_difference, 6)} over ${r.n} days.${r.anytime_valid ? "" : " The bound was estimated from the data, so this is NOT anytime-valid."}`); h("p", "hint", out, `Source: ${r.source_description}.`);
    const thr = Math.log10(2 / alpha), xs = r.log_e_index;
    Q.chartCard(out, "Evidence that one beats the other (log10 e)", "A better = A's loss is smaller. Two one-sided tests, each at alpha/2.", { draw: (b) => C.line(b, { xs, xFormat: (v) => String(Math.round(v)), xLabel: "Days", series: [{ name: "A better", color: css("--s1"), values: L10(r.log_e_a_better) }, { name: "B better", color: css("--s2"), values: L10(r.log_e_b_better) }, { name: "Threshold", color: css("--neg"), dash: true, values: xs.map(() => thr) }], baseline: 0, yFormat: (v) => v.toFixed(1), height: 240 }) });
    const cs = r.confidence_sequence;
    Q.chartCard(out, "Average loss difference (confidence sequence)", "Below zero favours A.", { draw: (b) => C.line(b, { xs: cs.times, xFormat: (v) => String(Math.round(v)), xLabel: "Days", series: [{ name: "Mean difference", color: css("--s1"), values: cs.estimate }, { name: "Lower", color: css("--s2"), dash: true, values: cs.lower }, { name: "Upper", color: css("--s2"), dash: true, values: cs.upper }], baseline: 0, yFormat: (v) => v.toPrecision(2), height: 240 }) });
    assumptions(out, { compare_forecasters: r.assumptions });
  }

  function showRisk(out, r, alpha) {
    window.QL.declareOrigin(out, r);
    const ex = r.exceedances, q = 1 - r.level;
    h("p", "note", out, `${ex} exceedance(s) in ${r.n} days against ${(q * r.n).toFixed(1)} expected at the ${(100 * r.level).toFixed(1)}% level.`); h("p", "hint", out, `Source: ${r.source_description}.`);
    const thr = Math.log10(1 / alpha), xs = r.log_e_index, series = [{ name: "VaR (exceedance betting)", color: css("--s1"), values: L10(r.log_e_var) }];
    if (r.log_e_es) series.push({ name: "Expected Shortfall", color: css("--s2"), values: L10(r.log_e_es) }, { name: "Joint VaR and ES", color: css("--s3"), values: L10(r.log_e_joint) });
    series.push({ name: "Reject", color: css("--neg"), dash: true, values: xs.map(() => thr) });
    Q.chartCard(out, "Evidence that the risk forecast is too low (log10 e)", "The capital of a gambler betting on breaches (VaR) or on losses beyond the VaR relative to the forecast ES. Above the dashed line the forecast is rejected.", { draw: (b) => C.line(b, { xs, xFormat: (v) => String(Math.round(v)), xLabel: "Days", series, baseline: 0, yFormat: (v) => v.toFixed(1), height: 240 }) });
    const rows = [["VaR", r.var]].concat(r.es ? [["Expected Shortfall", r.es], ["Joint", r.joint]] : []);
    Q.simpleTable(out, [{ label: "Test", get: (x) => x[0] }, { label: "Final e-value", num: true, get: (x) => num(x[1].final_e, 3) }, { label: "Rejected at alpha", get: (x) => (x[1].rejections[String(alpha)].rejected ? "yes, from day " + (x[1].rejections[String(alpha)].first_index + 1) : "no") }], rows);
    assumptions(out, r.assumptions);
  }

  function showCandidates(out, r, alpha) {
    window.QL.declareOrigin(out, r);
    const fs = r.fixed_sample, rc = fs.white_reality_check, spa = fs.hansen_spa, pbo = fs.pbo_cscv, dsr = fs.deflated_sharpe_best;
    h("p", "note", out, `${r.n_candidates} candidates over ${r.n} days. Sequential: e-BH rejects ${r.sequential.e_bh.n_rejected}, e-Bonferroni ${r.sequential.e_bonferroni.n_rejected}. Fixed sample: Reality Check p = ${num(rc.p_value, 3)}`
      + (spa ? `, SPA p = ${num(spa.p_consistent, 3)}` : "") + `, HAC t-tests with BH reject ${fs.hac_t_bh.n_rejected}` + (pbo ? `, probability of backtest overfitting ${num(pbo.pbo, 2)}` : "") + (dsr ? `, deflated Sharpe of the best ${num(dsr.probability, 2)}` : "")
      + (fs.permutation_max_t ? `, block sign-flip permutation test of the best candidate p = ${num(fs.permutation_max_t.p_value, 3)}` : "") + ".");
    const cp = fs.cpcv_selection;
    if (cp && !cp.unavailable) h("p", "note", out, `Combinatorial purged cross-validation of "pick the in-sample best": over ${cp.n_splits} splits its out-of-sample Sharpe averages ${num(cp.oos_sharpe_selected.mean, 2)} (5th to 95th percentile ${num(cp.oos_sharpe_selected.p05, 2)} to ${num(cp.oos_sharpe_selected.p95, 2)}), at or below zero in ${(100 * cp.oos_sharpe_selected.share_at_or_below_zero).toFixed(0)}% of splits; an average candidate scores ${num(cp.oos_sharpe_average_candidate, 2)} out of sample, so selection gained ${num(cp.selection_gain, 2)}.`);
    else if (cp && cp.unavailable) h("p", "hint", out, "CPCV not available: " + cp.unavailable);
    h("p", "hint", out, `Source: ${r.source_description}. They answer different questions: the sequential results hold at any look, the fixed-sample ones only at the end.`);
    Q.simpleTable(out, [{ label: "Candidate", get: (x) => x.name }, { label: "Mean / day", num: true, get: (x) => num(x.mean, 5) }, { label: "HAC t", num: true, get: (x) => num(x.hac_t, 2) }, { label: "log10 e", num: true, get: (x) => num(x.log10_e, 2) },
      { label: "e-BH", get: (x) => (x.e_bh_rejected ? "rejected" : "—") }, { label: "e-Bonferroni", get: (x) => (x.e_bonferroni_rejected ? "rejected" : "—") }, { label: "BH (HAC t)", get: (x) => (x.bh_rejected ? "rejected" : "—") }, { label: "First day e ≥ 1/alpha", num: true, get: (x) => (x.first_e_crossing_index === null ? "never" : String(x.first_e_crossing_index + 1)) }], r.rows);
    const names = Object.keys(r.log_e_paths), cols = [css("--s1"), css("--s2"), css("--s3"), css("--s4"), css("--s5")];
    Q.chartCard(out, "Evidence of each candidate (log10 e)", "Each line is one candidate's e-process against 'mean excess return ≤ 0'. The best-looking line after the fact is not a fair test of itself: e-BH and the Reality Check are the corrected statements.", { wide: true,
      draw: (b) => C.line(b, { xs: r.log_e_index, xFormat: (v) => String(Math.round(v)), xLabel: "Days", series: names.slice(0, 12).map((n, i) => ({ name: n, color: cols[i % cols.length], values: L10(r.log_e_paths[n]) })).concat([{ name: "Reject (single test)", color: css("--neg"), dash: true, values: r.log_e_index.map(() => Math.log10(1 / alpha)) }]), baseline: 0, yFormat: (v) => v.toFixed(1), height: 260 }) });
    assumptions(out, r.assumptions);
  }

  function showDecay(out, r) {
    window.QL.declareOrigin(out, r);
    h("p", "note", out, r.reading); h("p", "hint", out, `Source: ${r.source_description}. ${r.guarantee}.`);
    const xs = r.statistic_index;
    Q.chartCard(out, "Evidence of a persistent fall (log10 of the detector)", "The Shiryaev-Roberts-type e-detector: it restarts from zero evidence at every possible change date and sums them, so it rises after a real fall and decays after a fluctuation. The alarm is the dashed line.", {
      draw: (b) => C.line(b, { xs, xFormat: (v) => String(Math.round(v)), xLabel: "Monitored days", series: [{ name: "Detector", color: css("--s1"), values: r.statistic }, { name: "Alarm", color: css("--neg"), dash: true, values: xs.map(() => r.threshold_log10) }], yFormat: (v) => v.toFixed(1), height: 240 }) });
    assumptions(out, r.assumptions);
  }

  function showLedger(out, r, alpha) {
    window.QL.declareOrigin(out, r);
    if (r.eligibility !== "ok") { h("div", "banner warn", out, r.reason); return; }
    h("p", "note", out, `${r.n_used} non-overlapping settled prospective decision(s) of ${r.n_settled} (thinning every ${r.thinning}). Replays are never counted.`);
    const a = r.analysis, cs = a.confidence_sequence, xs = a.log_e_mixture.map((_, i) => i + 1);
    h("p", "note", out, a.reading);
    Q.chartCard(out, "Evidence that the forecasts have skill (log10 of the e-process)", "The rank IC of each settled decision is bounded in [-1, 1], which the betting e-process needs; decisions are thinned so outcome windows do not overlap.", {
      draw: (b) => C.line(b, { xs, xFormat: (v) => String(Math.round(v)), xLabel: "Settled decisions", series: [{ name: "Mixture of bets", color: css("--s1"), values: L10(a.log_e_mixture) }, { name: `Reject at ${alpha}`, color: css("--neg"), dash: true, values: xs.map(() => Math.log10(1 / alpha)) }], baseline: 0, yFormat: (v) => v.toFixed(1), height: 220 }) });
    Q.chartCard(out, "Mean rank IC (confidence sequence)", "Valid at every decision at once.", { draw: (b) => C.line(b, { xs: cs.times, xFormat: (v) => String(Math.round(v)), xLabel: "Settled decisions", series: [{ name: "Mean IC", color: css("--s1"), values: cs.estimate }, { name: "Lower", color: css("--s2"), dash: true, values: cs.lower }, { name: "Upper", color: css("--s2"), dash: true, values: cs.upper }], baseline: 0, yFormat: (v) => v.toFixed(2), height: 220 }) });
    if (r.decay_monitor) { const d = r.decay_monitor; h("p", "note", out, d.alarm_index === null ? `Decay monitor (reference IC ${d.reference_ic}): no alarm.` : `Decay monitor (reference IC ${d.reference_ic}): ALARM at decision ${d.alarm_index + 1}; the fall began about decision ${d.estimated_change_index + 1}. ${d.guarantee}.`); }
    assumptions(out, a.assumptions);
  }

  function showFdr(out, r) {
    window.QL.declareOrigin(out, r);
    for (const w of r.warnings || []) h("div", "banner warn", out, w);
    h("p", "note", out, `${r.procedure.replace(/_/g, " ")} rejected ${r.n_rejected} of ${r.n} hypotheses at alpha ${r.alpha}. ${r.guarantee}.`);
    const online = r.procedure === "online_e_bh";
    if (online) h("p", "hint", out, `${r.n_late_rejections} rejection(s) came AFTER the hypothesis arrived (accept-to-reject). Rejections are never retracted.`);
    const rows = r.rejected.map((x, i) => [i + 1, x ? "rejected" : "—", r.levels ? r.levels[i] : null, online ? r.rejection_time[i] : null]);
    const cols = [{ label: "Hypothesis (arrival order)", num: true, get: (x) => String(x[0]) }, { label: "Decision", get: (x) => x[1] }, { label: online ? "Level at the end (alpha gamma k*)" : "Level it was tested at", num: true, get: (x) => (x[2] === null ? "n/a (batch)" : num(x[2], 5)) }];
    if (online) cols.push({ label: "Rejected at step", num: true, get: (x) => (x[3] === null ? "—" : String(x[3])) });
    Q.simpleTable(out, cols, rows.slice(0, 200));
    if (rows.length > 200) h("p", "hint", out, `Showing the first 200 of ${rows.length}.`);
    assumptions(out, r.assumptions);
  }

  function showSprt(out, r) {
    window.QL.declareOrigin(out, r);
    h("p", "note", out, r.reading); h("p", "hint", out, `Source: ${r.source_description}. ${r.n_used === null ? "Boundary not reached after " + r.n + " observations." : "Stopped after " + r.n_used + " observations."}`);
    Q.chartCard(out, "Log likelihood ratio against the two boundaries", "Cross the upper line to accept the alternative mean, the lower line to accept the null mean; in between, keep observing.", {
      draw: (b) => C.line(b, { xs: r.llr_index, xFormat: (v) => String(Math.round(v)), xLabel: "Observations", series: [{ name: "Log likelihood ratio", color: css("--s1"), values: r.llr }, { name: "Accept H1", color: css("--pos"), dash: true, values: r.llr_index.map(() => r.upper_boundary) }, { name: "Accept H0", color: css("--neg"), dash: true, values: r.llr_index.map(() => r.lower_boundary) }], baseline: 0, yFormat: (v) => v.toFixed(1), height: 240 }) });
    assumptions(out, r.assumptions);
  }

  function showSim(out, r) {
    window.QL.declareOrigin(out, r);
    h("div", "banner warn", out, "Synthetic data: these simulations show how the methods behave under stated assumptions, not how any market behaves.");
    const rate = (x) => (x && x.rate !== undefined ? `${(100 * x.rate).toFixed(1)}%  [${(100 * x.ci95[0]).toFixed(1)}, ${(100 * x.ci95[1]).toFixed(1)}]` : "n/a");
    const rowsOf = (obj, keys) => keys.filter((k) => obj[k] !== undefined).map((k) => [k.replace(/_/g, " "), rate(obj[k])]);
    if (r.study === "peeking") Q.simpleTable(out, [{ label: `False-positive rate at alpha = ${r.alpha} (95% interval)`, get: (x) => x[0] }, { label: "Rate", num: true, get: (x) => x[1] }], rowsOf(r, ["fixed_sample_t_test_read_once", "t_test_with_peeking", "betting_e_process", "normal_mixture_confidence_sequence"]));
    else if (r.study === "violations") Q.simpleTable(out, [{ label: `Rejection rate of a TRUE null, alpha = ${r.alpha}`, get: (x) => x[0] }, { label: "Rate", num: true, get: (x) => x[1] }], rowsOf(r, ["iid_bounded", "volatility_clustering", "ar1_positive", "heavy_tails_clipped", "negative_skew_clipped"]));
    else if (r.study === "power") Q.simpleTable(out, [{ label: "True mean", num: true, get: (x) => num(x.effect, 3) }, { label: "Power of the e-process", num: true, get: (x) => rate(x.power_e_process) }, { label: "Median stopping time", num: true, get: (x) => (x.median_stopping_time === null ? "never" : String(x.median_stopping_time)) }, { label: "Power of a fixed-n t-test at the horizon", num: true, get: (x) => num(x.power_fixed_t_test_at_n_max, 2) }], r.rows);
    else if (r.study === "fdr") { for (const k of ["independent", "correlated"]) { h("h4", "", out, `${k === "independent" ? "Independent" : "Equicorrelated (0.5)"} z-scores, alpha = ${r[k].alpha}`); Q.simpleTable(out, [{ label: "Procedure", get: (x) => x[0] }, { label: "FDR", num: true, get: (x) => num(x[1].fdr, 3) }, { label: "Power", num: true, get: (x) => num(x[1].power, 3) }], Object.entries(r[k].procedures)); } }
    else if (r.study === "var_es") { const rows = []; for (const k of ["correct", "vol_understated_20pct", "vol_understated_35pct"]) if (r[k]) rows.push([k.replace(/_/g, " "), rate(r[k].var), rate(r[k].es), rate(r[k].joint)]); Q.simpleTable(out, [{ label: "Forecast", get: (x) => x[0] }, { label: "VaR test rejects", num: true, get: (x) => x[1] }, { label: "ES test rejects", num: true, get: (x) => x[2] }, { label: "Joint rejects", num: true, get: (x) => x[3] }], rows);
      const c = r.clustered_breaches_correct_rate; if (c) h("p", "hint", out, `Clustered breaches with a correct long-run rate (level ${c.level}, ${c.n} days): default bettor rejects ${rate(c.default_bettor)}, previous-breach bettor ${rate(c.by_previous_breach)}.`); }
    if (r.reading) h("p", "note", out, r.reading);
    h("p", "hint", out, `Seed ${r.seed}: rerunning with the same seed gives the same numbers.`);
  }
})();
