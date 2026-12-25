/* Time-series research foundation card (PHASE II Wave 4: P29.1.01-03, P29.2.05, P29.10.02). Mounted on the Forecast page by forecast.js (``Q.tsResearch(root)``).

   Four analyses over /api/tsresearch/*: the common protocol cards of every forecaster; the FAIR benchmark protocol with its comparison report (Diebold-Mariano with the HLN correction, Giacomini-White,
   model confidence set, Holm) on a SIMULATED history; the scramble-future causality harness (with its negative control, which must fail); and the time-series test battery on a simulated series.
   Every result carries its origin class (QL.declareOrigin reads the payload's own source: simulated), the evidence class and the assumptions. Nothing here is a statement about real markets.
   Whatever the server sends goes in with textContent. */
(() => {
  "use strict";
  const Q = window.QL, { h, api } = Q;
  const MODES = [["compare", "Fair comparison of forecasters"], ["causality", "Causality harness (scramble the future)"], ["diagnostics", "Time-series tests"], ["protocol", "Protocol cards"]];
  const S = { plan: null }, f = { mode: "compare", dgp: "random_walk", phi: "0.0", horizon: "5", tier: "formal", metric: "crps", methods: ["riskmetrics", "hull_white"], model: "var", seed: "0" };
  const fmt = (v, d = 4) => (v === null || v === undefined || (typeof v === "number" && !isFinite(v)) ? "n/a" : typeof v === "number" ? Q.num(v, d) : String(v));
  const pv = (v) => (v === null || v === undefined ? "n/a" : v < 0.001 ? "<0.001" : v.toFixed(3));
  function badge(parent, text, role) { const b = h("span", "badge", parent, text); b.dataset.role = role; b.style.cssText = "display:inline-block;padding:2px 8px;border-radius:10px;border:1px solid currentColor;margin-right:6px;font-size:12px"; return b; }
  function head(out, res) {
    const top = h("div", "", out);
    badge(top, "Data: simulated (not real prices)", "ts-source"); badge(top, "Evidence: " + String(res.evidence_class || "unclassified").split(" (")[0], "ts-evidence");
    if (res.status && res.status.validation_status) badge(top, "Status: " + res.status.validation_status.replace(/_/g, " "), "ts-status");
    if (res.evidence_class) h("p", "hint", out, res.evidence_class);
    Q.declareOrigin(out, res);
  }
  function renderCompare(out, res) {
    head(out, res);
    h("p", "", out, `${res.models.length} models on ${res.n_origins} identical rolling origins at horizon ${res.horizon} days; primary metric ${res.primary_metric} (pre-declared); tuning budget equal for all (${JSON.stringify(res.tuning_budget[res.models[0]])}).`);
    if (res.status) h("p", "hint", out, res.status.label + (res.status.promotion_blockers.length ? " Promotion blockers: " + res.status.promotion_blockers.join("; ") : ""));
    const rows = res.models.map((m) => ({ m, role: res.baselines.includes(m) ? "baseline" : "candidate", crps: res.mean_loss[m], fail: res.failures[m] }));
    Q.simpleTable(out, [{ label: "Model", get: (x) => x.m }, { label: "Role", get: (x) => x.role }, { label: "Mean " + res.primary_metric, num: true, get: (x) => fmt(x.crps, 5) }, { label: "Failed fits", num: true, get: (x) => String(x.fail) }], rows);
    if (res.overlap_note) h("p", "hint", out, res.overlap_note);
    const rep = res.report;
    if (rep) {
      h("h4", "", out, "Comparison against " + rep.benchmark);
      h("p", "hint", out, `Models compared: ${rep.models_compared}; candidates: ${rep.candidates_compared}; hypotheses tested: ${rep.hypotheses_tested}; search size declared: ${rep.search_size}; origin spacing: ${rep.step} days (horizon ${rep.horizon}); origins used: ${rep.n_origins_used}. ${rep.multiplicity}`);
      Q.simpleTable(out, [{ label: "Model", get: (x) => x.model }, { label: "Skill vs benchmark (positive = lower loss)", num: true, get: (x) => fmt(x.skill, 3) }, { label: "Loss difference (benchmark - model)", num: true, get: (x) => fmt(x.loss_difference, 5) }, { label: "DM-HLN p (one-sided)", num: true, get: (x) => pv(x.dm_p_one_sided) },
        { label: "Holm-adjusted p", num: true, get: (x) => pv(x.dm_p_holm) }, { label: "Search-adjusted p", num: true, get: (x) => pv(x.dm_p_search_adjusted) }, { label: "GW p", num: true, get: (x) => pv(x.gw_p) }, { label: "Beats benchmark (Holm 5%)", get: (x) => (x.beats_benchmark_holm_5pct ? "yes" : "no") }], rep.comparisons);
      h("p", "", out, "Model confidence set (alpha " + rep.model_confidence_set.alpha + "): " + rep.model_confidence_set.members.join(", ") + ".");
      h("p", "hint", out, rep.negative_results);
    }
    h("p", "hint", out, "No outperformance threshold is applied. A model that does not beat the baselines is reported as such; on a random-walk DGP none should.");
  }
  function renderCausality(out, res) {
    head(out, res);
    const ok = res.passed;
    h("p", "", out, `${res.model}: ${ok ? "PASSED" : "FAILED"} (expected ${res.expected}). Largest forecast change when everything after ${res.origin} is replaced by noise: ${fmt(res.max_abs_diff, 6)}; after contamination by a later origin: ${res.contamination_checked ? fmt(res.contaminated_diff, 6) : "not checked"}.`);
    if (res.negative_control) h("p", "hint", out, "This is the negative control: a centred smoother reads the future, so the harness must fail it. A pass here would mean the harness is broken.");
  }
  function renderDiag(out, res) {
    head(out, res);
    h("p", "", out, "True process: " + res.truth + ".");
    Q.simpleTable(out, [{ label: "Test", get: (x) => x.test }, { label: "Statistic", num: true, get: (x) => fmt(x.statistic, 3) }, { label: "p-value", num: true, get: (x) => pv(x.p_value) }, { label: "Rejects at 5%", get: (x) => (x.reject_5pct ? "yes" : "no") }], res.tests);
    h("p", "hint", out, res.note);
  }
  function renderPlan(out) {
    const p = S.plan; if (!p) { h("p", "hint", out, "The plan could not be loaded."); return; }
    h("p", "hint", out, p.policy.note);
    Q.simpleTable(out, [{ label: "Model", get: (x) => x.model_id }, { label: "Output", get: (x) => x.output_kind }, { label: "Min history (days)", num: true, get: (x) => String(x.min_history) }, { label: "Information set", get: (x) => x.information_set },
      { label: "Causality harness", get: (x) => (p.causality_registered.includes(x.model_id) ? "registered" : "NOT registered") }], p.protocol_cards);
    h("p", "hint", out, "Required baselines (formal tier): " + p.required_baselines.join(", ") + ". Seasonal naive: " + p.seasonal_naive + ".");
  }
  Q.tsResearch = async (root) => {
    const card = h("div", "card", root); card.dataset.role = "ts-research-card";
    h("h3", "", card, "Time-series research foundation");
    h("p", "note", card, "The common forecasting protocol, the fair benchmark protocol with a dependence-aware comparison report, the scramble-the-future causality check and the time-series tests. All runs here use simulated data with a stated generating process: they test the machinery, they say nothing about real markets.");
    try { S.plan = await api("/api/tsresearch/plan"); } catch (e) { S.plan = null; }
    const row = h("div", "params", card), out = h("div", "stack", card); out.dataset.role = "ts-results"; out.setAttribute("aria-live", "polite");
    h("p", "hint", out, "Nothing run yet: choose an analysis and press Run.");
    const mk = () => {
      row.replaceChildren();
      const sel = (label, key, opts, rebuild) => { const l = h("label", "f", row, label), s = h("select", "", l); s.dataset.key = key; for (const [v, t] of opts) { const o = h("option", "", s, t); o.value = v; if (String(f[key]) === v) o.selected = true; } s.addEventListener("change", () => { f[key] = s.value; if (rebuild) mk(); }); };
      const inp = (label, key) => { const l = h("label", "f", row, label), i = h("input", "", l); i.dataset.key = key; i.value = f[key]; i.addEventListener("input", () => { f[key] = i.value; }); };
      sel("Analysis", "mode", MODES, true);
      const dgps = ((S.plan && S.plan.dgps) || ["random_walk"]).map((d) => [d, d.replace(/_/g, " ")]);
      if (f.mode === "compare") { sel("Simulated process", "dgp", dgps); inp("AR(1) coefficient of returns (ar1 returns only)", "phi"); inp("Horizon (days)", "horizon"); sel("Tier", "tier", [["formal", "Formal (baselines required)"], ["exploratory", "Exploratory (unvalidated)"]]); sel("Pre-declared primary loss", "metric", [["crps", "CRPS (distribution)"], ["qlike", "QLIKE (variance)"], ["pinball", "Pinball (quantiles)"], ["squared_error", "Squared error (mean)"]]); inp("Seed", "seed");
        const l = h("div", "f", row); h("span", "", l, "Candidates"); for (const m of (S.plan && S.plan.candidates) || []) { const c = h("label", "", l); const i = h("input", "", c); i.type = "checkbox"; i.dataset.method = m; i.checked = f.methods.includes(m); h("span", "", c, " " + m); i.addEventListener("change", () => { f.methods = f.methods.filter((x) => x !== m); if (i.checked) f.methods.push(m); }); } }
      if (f.mode === "causality") { sel("Model", "model", ((S.plan && S.plan.causality_models) || ["var"]).map((m) => [m, m === "leaky_centred_smoother" ? "leaky_centred_smoother (negative control)" : m])); inp("Seed", "seed"); }
      if (f.mode === "diagnostics") { sel("Simulated process", "dgp", dgps); inp("AR(1) coefficient of returns (ar1 returns only)", "phi"); inp("Seed", "seed"); }
      if (f.mode === "protocol") { out.replaceChildren(); renderPlan(out); return; }
      const run = h("button", "primary", row, "Run"); run.type = "button"; run.dataset.role = "ts-run";
      run.addEventListener("click", async () => {
        run.disabled = true; out.replaceChildren(); h("p", "hint", out, "Running...");
        try {
          let res;
          if (f.mode === "compare") res = await api("/api/tsresearch/compare", { dgp: f.dgp, phi: Number(f.phi), horizon: Number(f.horizon), tier: f.tier, metric: f.metric, methods: f.methods, seed: Number(f.seed) });
          if (f.mode === "causality") res = await api("/api/tsresearch/causality", { model: f.model, seed: Number(f.seed) });
          if (f.mode === "diagnostics") res = await api("/api/tsresearch/diagnostics", { dgp: f.dgp, phi: Number(f.phi), seed: Number(f.seed) });
          out.replaceChildren();
          if (f.mode === "compare") renderCompare(out, res); if (f.mode === "causality") renderCausality(out, res); if (f.mode === "diagnostics") renderDiag(out, res);
        } catch (e) { out.replaceChildren(); const p = h("p", "error", out, "Could not run: " + (e && e.message ? e.message : e)); p.setAttribute("role", "alert"); }
        run.disabled = false;
      });
    };
    mk();
  };
})();
