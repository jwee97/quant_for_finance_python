/* Time-series research foundation card (PHASE II Wave 4: P29.1.01-03, P29.2.05, P29.10.02). Mounted on the Forecast page by forecast.js (``Q.tsResearch(root)``).

   Four analyses over /api/tsresearch/*: the common protocol cards of every forecaster; the FAIR benchmark protocol with its comparison report (Diebold-Mariano with the HLN correction, Giacomini-White,
   model confidence set, Holm) on a SIMULATED history; the scramble-future causality harness (with its negative control, which must fail); and the time-series test battery on a simulated series.
   Every result carries its origin class (QL.declareOrigin reads the payload's own source: simulated), the evidence class and the assumptions. Nothing here is a statement about real markets.
   Whatever the server sends goes in with textContent. */
(() => {
  "use strict";
  const Q = window.QL, { h, api } = Q;
  const MODES = [["compare", "Fair comparison of forecasters"], ["causality", "Causality harness (scramble the future)"], ["diagnostics", "Time-series tests"], ["var", "VAR: impulse responses and variance decomposition"], ["johansen", "Johansen cointegration test"], ["vecm", "Vector error-correction model"], ["bvar", "Bayesian VAR (Minnesota prior)"], ["arima", "ARIMA / ARMA (exact likelihood)"], ["statespace", "State space / Kalman (local level, trend, time-varying regression, hedge ratio)"], ["dfm", "Dynamic factor model (Bai-Ng, nowcast)"], ["protocol", "Protocol cards"]];
  const S = { plan: null }, f = { mode: "compare", dgp: "random_walk", phi: "0.0", horizon: "5", tier: "formal", metric: "crps", methods: ["riskmetrics", "hull_white"], model: "var", seed: "0",
    mdgp: "var1", n: "400", k: "2", p: "1", steps: "12", level: "0.9", n_boot: "99", bias_correct: "true", orthogonal: "true", k_ar_diff: "1", det_order: "0", drift: "auto", rank: "1", deterministic: "ci",
    lam: "0.2", theta: "1", decay: "1", sum_coef_mu: "0", co_persistence: "0", random_walk_mean: "1", scale: "legacy", irf_resp: "0", irf_shock: "0",
    adgp: "arma", aphi: "0.6", atheta: "0.3", ap: "1", ad: "0", aq: "1", atrend: "c", asteps: "10", aalpha: "0.05", alags: "10", amissing: "none",
    smodel: "local_level", scausal: "true", sn: "300", sshift: "0", ssteps: "5", sq: "", smissing: "none", dN: "60", dn: "200", dr: "3", drho: "0.5", dkmax: "8", dcrit: "ic2", dk: "", dfo: "1", dmiss: "0.1", dh: "3", drep: "0" };
  const fmt = (v, d = 4) => (v === null || v === undefined || (typeof v === "number" && !isFinite(v)) ? "n/a" : typeof v === "number" ? Q.num(v, d) : String(v));
  const pv = (v) => (v === null || v === undefined ? "n/a" : v < 0.001 ? "<0.001" : v.toFixed(3));
  function sendNum(v) { const t = String(v).trim(); const n = Number(t); return t !== "" && Number.isFinite(n) ? n : t; }                  // a non-numeric entry is sent as typed (never NaN, which JSON.stringify turns into null); the server refuses it with a 400 and the page shows the error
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

  // ---- multivariate analyses (VAR / Johansen / VECM / BVAR): every figure shown below is read from the payload of the route that computed it; nothing is recomputed in the page ----
  const matRows = (A) => A.map((row, i) => ({ i, row }));
  function matTable(out, title, names, M, d = 4) {
    h("h4", "", out, title);
    Q.simpleTable(out, [{ label: "", get: (x) => names[x.i] }, ...names.map((nm, j) => ({ label: nm, num: true, get: (x) => fmt(x.row[j], d) }))], matRows(M));
  }
  function warnings(out, res) { for (const w of res.warnings || []) { const p = h("p", "hint", out, "Warning: " + w); p.dataset.role = "ts-warning"; } }
  function truthLine(out, res) { h("p", "hint", out, "Generating process: " + res.truth.dgp + (res.truth.rank === null || res.truth.rank === undefined ? "." : "; true cointegration rank " + res.truth.rank + ".") + " Seed " + res.seed + ", " + res.n_obs_panel + " observations."); }
  function renderVar(out, res) {
    head(out, res); truthLine(out, res); warnings(out, res);
    h("p", "", out, `VAR(${res.p}) on ${res.names.join(", ")}: ${res.nobs} usable observations, AIC ${fmt(res.aic, 3)}, BIC ${fmt(res.bic, 3)}, HQ ${fmt(res.hqic, 3)}; ${res.stable ? "stable" : "NOT stable"}.`);
    res.coefs.forEach((A, l) => matTable(out, "Coefficient matrix A" + (l + 1) + " (rows = equation)", res.names, A));
    if (res.truth.A1 && res.p === 1) matTable(out, "True A1 of the generating process", res.names, res.truth.A1);
    const bandNote = `${Math.round(res.level * 100)}% ${res.irf_method}; ${res.n_boot} draws, seed ${res.seed}; ${res.unstable_draws} unstable draws; bias shrink delta ${fmt(res.bias_shrink_delta, 3)}. ${res.note}`;
    h("h4", "", out, "Impulse response (" + (res.orthogonal ? "orthogonalised, Cholesky in the order shown" : "reduced form") + ")"); h("p", "hint", out, bandNote);
    const sel = h("div", "params", out);
    const mkSel = (label, key) => { const l = h("label", "f", sel, label), s = h("select", "", l); s.dataset.key = key; res.names.forEach((nm, i) => { const o = h("option", "", s, nm); o.value = String(i); if (String(f[key]) === String(i)) o.selected = true; }); s.addEventListener("change", () => { f[key] = s.value; draw(); }); };
    mkSel("Response", "irf_resp"); mkSel("Shock", "irf_shock");
    const box = h("div", "", out); box.dataset.role = "ts-irf-table";
    const draw = () => {
      box.replaceChildren(); const r = Number(f.irf_resp), c = Number(f.irf_shock);
      Q.simpleTable(box, [{ label: "Horizon", get: (x) => String(x) }, { label: `Response of ${res.names[r]} to ${res.names[c]}`, num: true, get: (x) => fmt(res.irf[x][r][c], 5) }, { label: "Lower", num: true, get: (x) => fmt(res.irf_lower[x][r][c], 5) }, { label: "Upper", num: true, get: (x) => fmt(res.irf_upper[x][r][c], 5) }], res.irf.map((_, x) => x));
    };
    draw();
    const last = res.fevd[res.fevd.length - 1];
    h("h4", "", out, "Forecast-error variance decomposition at horizon " + res.fevd.length + " (share of each variable's variance due to each shock)");
    Q.simpleTable(out, [{ label: "Variable", get: (x) => res.names[x.i] }, ...res.names.map((nm, j) => ({ label: "Shock " + nm, num: true, get: (x) => fmt(x.row[j], 4) }))], matRows(last));
    h("h4", "", out, "Granger causality (Wald F test)");
    Q.simpleTable(out, [{ label: "Caused", get: (x) => x.caused }, { label: "Causing", get: (x) => x.causing }, { label: "F", num: true, get: (x) => fmt(x.F, 3) }, { label: "F p-value", num: true, get: (x) => pv(x.F_pvalue) }], res.granger);
    h("h4", "", out, "Lag-order criteria (same sample)");
    const cols = Object.keys(res.order_criteria[0]).filter((c) => c !== "lag");
    Q.simpleTable(out, [{ label: "Lags", get: (x) => String(x.lag) }, ...cols.map((c) => ({ label: c, num: true, get: (x) => fmt(x[c], 3) }))], res.order_criteria);
  }
  function renderJohansen(out, res) {
    head(out, res); truthLine(out, res); warnings(out, res);
    h("p", "", out, `Selected rank at 5% (sequential trace test): ${res.rank}; ${res.n_obs} observations, ${res.k_ar_diff} lagged differences. Drift option ${res.drift_option}; critical values assume ${res.drift_assumed === null || res.drift_assumed === undefined ? "no constant" : "drift " + res.drift_assumed}${res.drift_test_p === null || res.drift_test_p === undefined ? "" : " (zero-drift test p " + pv(res.drift_test_p) + ")"}.`);
    h("p", "hint", out, "Critical values: " + res.critical_value_source + ". " + res.rank_rule + ".");
    Q.simpleTable(out, [{ label: "Null: rank <=", get: (x) => String(x.null_rank_le) }, { label: "Eigenvalue", num: true, get: (x) => fmt(x.eigenvalue, 4) }, { label: "Trace", num: true, get: (x) => fmt(x.trace, 3) }, { label: "Trace 90%", num: true, get: (x) => fmt(x.trace_cv_90, 3) },
      { label: "Trace 95%", num: true, get: (x) => fmt(x.trace_cv_95, 3) }, { label: "Trace 99%", num: true, get: (x) => fmt(x.trace_cv_99, 3) }, { label: "Max-eigenvalue", num: true, get: (x) => fmt(x.max_eig, 3) }, { label: "Max-eig 95%", num: true, get: (x) => fmt(x.max_eig_cv_95, 3) }, { label: "Reject (trace, 5%)", get: (x) => (x.reject_trace_5pct ? "yes" : "no") }], res.rows);
    if (res.trace_cv_95_nodrift_table && res.trace_cv_95_drift_table) h("p", "hint", out, "Trace 95% value of the first row: drift table " + fmt(res.trace_cv_95_drift_table[0], 3) + ", driftless table " + fmt(res.trace_cv_95_nodrift_table[0], 3) + ".");
  }
  function renderVecm(out, res) {
    head(out, res); truthLine(out, res); warnings(out, res);
    h("p", "", out, `VECM with rank ${res.rank}, ${res.k_ar_diff} lagged differences, deterministic term "${res.deterministic}"; log-likelihood ${fmt(res.loglik, 3)}.`);
    const bn = Object.keys(res.beta[0]).filter((c) => c !== "name"), an = Object.keys(res.alpha[0]).filter((c) => c !== "name");
    h("h4", "", out, "Adjustment speeds alpha"); Q.simpleTable(out, [{ label: "", get: (x) => x.name }, ...an.map((c) => ({ label: c, num: true, get: (x) => fmt(x[c], 4) }))], res.alpha);
    h("h4", "", out, "Cointegrating vectors beta"); Q.simpleTable(out, [{ label: "", get: (x) => x.name }, ...bn.map((c) => ({ label: c, num: true, get: (x) => fmt(x[c], 4) }))], res.beta);
    h("p", "", out, `Error-correction term: mean ${fmt(res.ect_mean, 5)}, standard deviation ${fmt(res.ect_std, 5)}, first autocorrelation ${fmt(res.ect_first_autocorr, 3)}, ADF statistic ${fmt(res.ect_adf_statistic, 3)} (p ${pv(res.ect_adf_p)}).`);
    h("p", "hint", out, res.ect_note);
  }
  function renderBvar(out, res) {
    head(out, res); truthLine(out, res); warnings(out, res);
    h("p", "", out, `BVAR(${res.p}) on ${res.names.join(", ")}: lambda ${fmt(res.hyper.lam, 3)}, theta ${fmt(res.hyper.theta, 3)}, decay ${fmt(res.hyper.decay, 3)}, sum-of-coefficients ${fmt(res.hyper.sum_coef_mu, 3)}, co-persistence ${fmt(res.hyper.co_persistence, 3)}, prior scale ${res.hyper.scale}; ${res.stable ? "stable" : "NOT stable"}; relative distance of the coefficients from OLS ${fmt(res.shrinkage_relative_norm, 4)}.`);
    res.coefs.forEach((A, l) => matTable(out, "Posterior-mean coefficients A" + (l + 1), res.names, A));
    res.ols_coefs.forEach((A, l) => matTable(out, "OLS coefficients A" + (l + 1) + " (for comparison)", res.names, A));
    h("h4", "", out, "Forecast of the levels");
    Q.simpleTable(out, [{ label: "Step", get: (x) => String(x.step) }, ...res.names.map((nm) => ({ label: nm, num: true, get: (x) => fmt(x[nm], 5) }))], res.forecast);
    h("p", "hint", out, res.posterior_note);
  }
  function renderArima(out, res) {
    head(out, res); warnings(out, res);
    h("p", "hint", out, "Generating process: " + res.truth.dgp + ". True phi " + fmt(res.truth.phi, 3) + ", theta " + fmt(res.truth.theta, 3) + ", variance " + fmt(res.truth.sigma2, 3) + ", differencing d " + res.truth.d + ". Seed " + res.seed + ", " + res.n_series + " observations.");
    h("p", "", out, `ARIMA(${res.order.join(", ")}) with ${res.trend === "c" ? "a mean" : "no mean"}: ${res.nobs} observations used (${res.n_trimmed_missing} missing edge values trimmed); log-likelihood ${fmt(res.loglik, 3)}, AIC ${fmt(res.aic, 3)}, BIC ${fmt(res.bic, 3)}.`);
    h("p", "hint", out, res.loglik_method + ". " + res.missing_data_rule + ". Seasonal terms: " + res.seasonal + ".");
    Q.simpleTable(out, [{ label: "Parameter", get: (x) => x.name }, { label: "Estimate", num: true, get: (x) => fmt(x.value, 4) }], res.params);
    h("p", "", out, `Residual Ljung-Box (${res.ljung_box.lags} lags, ${res.ljung_box.model_df} fitted ARMA terms removed): statistic ${fmt(res.ljung_box.statistic, 3)}, p-value ${pv(res.ljung_box.pvalue)}.`);
    h("h4", "", out, "Forecast with " + Math.round((1 - res.alpha) * 100) + "% intervals (last observed value " + fmt(res.last_observed, 4) + ")");
    Q.simpleTable(out, [{ label: "Step", get: (x) => String(x.step) }, { label: "Mean", num: true, get: (x) => fmt(x.mean, 4) }, { label: "Lower", num: true, get: (x) => fmt(x.lower, 4) }, { label: "Upper", num: true, get: (x) => fmt(x.upper, 4) }, { label: "Standard error", num: true, get: (x) => fmt(x.se, 4) }], res.forecast);
  }
  function causalLine(out, res) {
    const c = res.causal || {};
    if (c.prior_used) h("p", "hint", out, "Prior: " + c.prior_used + ".");
    h("p", "hint", out, "Causality: filtered " + (c.filtered ? "causal" : "NOT causal") + "; smoothed " + (c.smoothed ? "causal" : "NOT causal (description only)") + "; parameters estimated on the whole sample: " + (c.parameters_estimated_on_full_sample ? "yes (hyper-parameter leak: refit on the prefix for a point-in-time series)" : "no (fixed q)") + ".");
  }
  function renderStateSpace(out, res) {
    head(out, res); warnings(out, res); causalLine(out, res);
    h("p", "hint", out, "Generating process: " + res.truth.process + ". Seed " + res.truth.seed + ", " + res.n_series + " observations, missing values: " + res.missing + ".");
    if (res.params) h("p", "", out, "Estimated variances " + Object.keys(res.params).map((k) => k + " " + fmt(res.params[k], 4)).join(", ") + "; log-likelihood " + fmt(res.loglik, 3) + "; level RMSE against the truth: filtered " + fmt(res.rmse_filtered_level_vs_truth, 4) + ", smoothed " + fmt(res.rmse_smoothed_level_vs_truth, 4) + ".");
    else h("p", "", out, "Signal-to-noise q " + fmt(res.q, 4) + (res.q_fixed ? " (fixed by the request)" : " (estimated on the whole sample)") + ", observation variance " + fmt(res.sigma2, 4) + (res.loglik !== undefined ? ", log-likelihood " + fmt(res.loglik, 3) : "") + ".");
    const tail = res.filtered_tail || res.tail, cols = Object.keys(tail[0]).filter((c) => c !== "date");
    h("h4", "", out, "Last dates (filtered)");
    Q.simpleTable(out, [{ label: "Date", get: (x) => x.date }, ...cols.map((c) => ({ label: c, num: true, get: (x) => fmt(x[c], 4) }))], tail);
    if (res.forecast) { h("h4", "", out, "Forecast"); Q.simpleTable(out, [{ label: "Step", get: (x) => String(x.step) }, { label: "Mean", num: true, get: (x) => fmt(x.mean, 4) }], res.forecast); h("p", "hint", out, res.forecast_note); }
    if (res.shift_note) h("p", "hint", out, res.shift_note);
  }
  function renderDfm(out, res) {
    head(out, res); warnings(out, res); causalLine(out, res);
    h("p", "hint", out, "Generating process: " + res.truth.process + ". Seed " + res.truth.seed + ", " + res.n_series_panel + " series, " + res.n_obs + " observations.");
    h("p", "", out, `Bai-Ng selects IC1 ${res.selected.ic1}, IC2 ${res.selected.ic2}, IC3 ${res.selected.ic3} factors (planted ${res.truth.r_true}); fitted ${res.n_factors_fitted} (criterion ${res.criterion} selected ${res.n_factors_selected_by_criterion}).`);
    h("p", "hint", out, res.ic_note);
    Q.simpleTable(out, [{ label: "k", get: (x) => String(x.k) }, { label: "IC1", num: true, get: (x) => fmt(x.ic1, 4) }, { label: "IC2", num: true, get: (x) => fmt(x.ic2, 4) }, { label: "IC3", num: true, get: (x) => fmt(x.ic3, 4) }, { label: "Variance share", num: true, get: (x) => fmt(x.variance_share, 4) }], res.bai_ng);
    h("p", "", out, `Largest principal angle between the estimated and the true factor space: ${fmt(res.max_principal_angle_degrees_missing_panel, 2)} degrees on the panel with ${res.missing_cells} removed cells, ${fmt(res.max_principal_angle_degrees_dense_panel, 2)} on the dense panel. Log-likelihood ${fmt(res.loglik, 2)}.`);
    const nc = res.nowcast;
    if (nc.h) { h("h4", "", out, "Ragged-edge nowcast of " + nc.series); Q.simpleTable(out, [{ label: "Date", get: (x) => x.date }, { label: "Nowcast", num: true, get: (x) => fmt(x.nowcast, 4) }, { label: "Removed value", num: true, get: (x) => fmt(x.truth, 4) }], nc.values);
      h("p", "", out, `Nowcast RMSE ${fmt(nc.rmse, 4)} against ${fmt(nc.rmse_unconditional_mean_benchmark, 4)} for the unconditional-mean benchmark.`); }
    if (res.selection_rates) { const sr = res.selection_rates; h("p", "", out, `Measured selection rates over ${sr.replications} replications (N ${sr.n_series}, T ${sr.n_obs}, r ${sr.r_true}): IC1 ${fmt(sr.rates.ic1, 3)}, IC2 ${fmt(sr.rates.ic2, 3)}, IC3 ${fmt(sr.rates.ic3, 3)}.`); h("p", "hint", out, sr.note); }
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
      const MULTI = ["var", "johansen", "vecm", "bvar"];
      if (MULTI.includes(f.mode)) {
        sel("Simulated process", "mdgp", [["var1", "stationary VAR(1)"], ["cointegrated", "cointegrated (one common trend)"], ["independent_walks", "independent random walks"]]);
        inp("Observations", "n"); inp("Series (2-4)", "k"); inp("Seed", "seed");
        if (f.mode === "var") { inp("Lags p (1-4)", "p"); inp("IRF horizon", "steps"); inp("Band level", "level"); inp("Bootstrap draws (50-300)", "n_boot"); sel("Bias-corrected bands", "bias_correct", [["true", "yes (default)"], ["false", "no (plain percentile)"]]); sel("Shocks", "orthogonal", [["true", "orthogonalised (Cholesky)"], ["false", "reduced form"]]); }
        if (f.mode === "johansen") { inp("Lagged differences", "k_ar_diff"); sel("Deterministic term", "det_order", [["0", "unrestricted constant"], ["-1", "none"]]); sel("Critical values", "drift", [["auto", "auto (pre-test for drift)"], ["present", "drift table (statsmodels)"], ["absent", "driftless table (own simulation)"]]); }
        if (f.mode === "vecm") { inp("Cointegration rank", "rank"); inp("Lagged differences", "k_ar_diff"); sel("Deterministic term", "deterministic", [["ci", "constant in the relation"], ["co", "unrestricted constant"], ["n", "none"]]); }
        if (f.mode === "bvar") { inp("Lags p (1-4)", "p"); inp("Overall tightness lambda", "lam"); inp("Cross-variable tightness theta", "theta"); inp("Lag decay", "decay"); inp("Sum-of-coefficients weight", "sum_coef_mu"); inp("Co-persistence weight", "co_persistence"); inp("Prior mean of own lag 1", "random_walk_mean"); sel("Prior scale", "scale", [["legacy", "legacy (not BGR)"], ["ar_residual", "AR residual (BGR)"]]); inp("Forecast steps", "steps"); }
      }
      if (f.mode === "arima") {
        sel("Simulated process", "adgp", [["arma", "stationary ARMA(1,1)"], ["integrated", "integrated (ARIMA(1,1,1))"], ["white_noise", "white noise"]]);
        inp("Observations", "n"); inp("True AR coefficient phi", "aphi"); inp("True MA coefficient theta", "atheta"); inp("Fitted p (0-3)", "ap"); inp("Fitted d (0-2)", "ad"); inp("Fitted q (0-3)", "aq");
        sel("Mean", "atrend", [["c", "include a mean"], ["n", "no mean"]]); inp("Forecast steps", "asteps"); inp("Interval alpha", "aalpha"); inp("Ljung-Box lags", "alags");
        sel("Missing values", "amissing", [["none", "none"], ["edges", "at the start and end (trimmed)"], ["interior", "inside the sample (refused)"]]); inp("Seed", "seed");
      }
      if (f.mode === "statespace") {
        sel("Model", "smodel", [["local_level", "local level"], ["local_linear_trend", "local linear trend"], ["time_varying_regression", "time-varying regression"], ["kalman_hedge_ratio", "Kalman hedge ratio"]]);
        inp("Observations", "sn"); inp("Shift of the series in standard deviations (local level / trend)", "sshift"); inp("Forecast steps", "ssteps"); inp("Fixed q (regression / hedge ratio; empty = estimate)", "sq"); sel("Prior (local level / trend)", "scausal", [["true", "causal: first observation, variance in observation units"], ["false", "whole-sample centring (not strictly causal)"]]);
        sel("Missing values", "smissing", [["none", "none"], ["edges", "at the start and end (trimmed)"], ["interior", "inside the sample (marginalised)"]]); inp("Seed", "seed");
      }
      if (f.mode === "dfm") {
        inp("Series N", "dN"); inp("Observations T", "dn"); inp("True number of factors", "dr"); inp("Factor persistence rho", "drho"); inp("Largest k tried (below the smaller of N and T)", "dkmax");
        sel("Criterion choosing the fitted number", "dcrit", [["ic1", "IC1"], ["ic2", "IC2 (recommended)"], ["ic3", "IC3 (weak penalty)"]]); inp("Fitted factors (empty = chosen by the criterion)", "dk"); inp("Factor VAR order", "dfo");
        inp("Share of cells missing at random", "dmiss"); inp("Nowcast: last values of series 0 removed", "dh"); inp("Replications for measured selection rates (0-50)", "drep"); inp("Seed", "seed");
      }
      if (f.mode === "protocol") { out.replaceChildren(); renderPlan(out); return; }
      const run = h("button", "primary", row, "Run"); run.type = "button"; run.dataset.role = "ts-run";
      run.addEventListener("click", async () => {
        run.disabled = true; out.replaceChildren(); h("p", "hint", out, "Running...");
        try {
          let res;
          if (f.mode === "compare") res = await api("/api/tsresearch/compare", { dgp: f.dgp, phi: Number(f.phi), horizon: Number(f.horizon), tier: f.tier, metric: f.metric, methods: f.methods, seed: Number(f.seed) });
          if (f.mode === "causality") res = await api("/api/tsresearch/causality", { model: f.model, seed: Number(f.seed) });
          if (f.mode === "diagnostics") res = await api("/api/tsresearch/diagnostics", { dgp: f.dgp, phi: Number(f.phi), seed: Number(f.seed) });
          if (MULTI.includes(f.mode)) {
            const b = { dgp: f.mdgp, n: Number(f.n), k: Number(f.k), seed: Number(f.seed) };
            if (f.mode === "var") Object.assign(b, { p: Number(f.p), steps: Number(f.steps), level: Number(f.level), n_boot: Number(f.n_boot), bias_correct: f.bias_correct === "true", orthogonal: f.orthogonal === "true" });
            if (f.mode === "johansen") Object.assign(b, { k_ar_diff: Number(f.k_ar_diff), det_order: Number(f.det_order), drift: f.drift });
            if (f.mode === "vecm") Object.assign(b, { rank: Number(f.rank), k_ar_diff: Number(f.k_ar_diff), deterministic: f.deterministic });
            if (f.mode === "bvar") Object.assign(b, { p: Number(f.p), lam: Number(f.lam), theta: Number(f.theta), decay: Number(f.decay), sum_coef_mu: Number(f.sum_coef_mu), co_persistence: Number(f.co_persistence), random_walk_mean: Number(f.random_walk_mean), scale: f.scale, steps: Number(f.steps) });
            res = await api("/api/tsresearch/" + f.mode, b);
          }
          if (f.mode === "arima") res = await api("/api/tsresearch/arima", { dgp: f.adgp, n: Number(f.n), phi: Number(f.aphi), theta: Number(f.atheta), p: Number(f.ap), d: Number(f.ad), q: Number(f.aq), trend: f.atrend, steps: Number(f.asteps), alpha: Number(f.aalpha), lags: Number(f.alags), missing: f.amissing, seed: Number(f.seed) });
          if (f.mode === "statespace") { const b = { model: f.smodel, n: Number(f.sn), shift: Number(f.sshift), steps: Number(f.ssteps), missing: f.smissing, seed: Number(f.seed) }; if (String(f.sq).trim() !== "") b.q = sendNum(f.sq); if (f.smodel === "local_level" || f.smodel === "local_linear_trend") b.causal = f.scausal === "true"; res = await api("/api/tsresearch/statespace", b); }
          if (f.mode === "dfm") { const b = { n_series: Number(f.dN), n: Number(f.dn), r_true: Number(f.dr), rho: Number(f.drho), kmax: Number(f.dkmax), criterion: f.dcrit, factor_order: Number(f.dfo), missing_frac: Number(f.dmiss), nowcast_h: Number(f.dh), replications: Number(f.drep), seed: Number(f.seed) }; if (String(f.dk).trim() !== "") b.n_factors = sendNum(f.dk); res = await api("/api/tsresearch/dfm", b); }
          out.replaceChildren();
          if (f.mode === "statespace") renderStateSpace(out, res); if (f.mode === "dfm") renderDfm(out, res);
          if (f.mode === "arima") renderArima(out, res);
          if (f.mode === "var") renderVar(out, res); if (f.mode === "johansen") renderJohansen(out, res); if (f.mode === "vecm") renderVecm(out, res); if (f.mode === "bvar") renderBvar(out, res);
          if (f.mode === "compare") renderCompare(out, res); if (f.mode === "causality") renderCausality(out, res); if (f.mode === "diagnostics") renderDiag(out, res);
        } catch (e) { out.replaceChildren(); const p = h("p", "error", out, "Could not run: " + (e && e.message ? e.message : e)); p.setAttribute("role", "alert"); }
        run.disabled = false;
      });
    };
    mk();
  };
})();
