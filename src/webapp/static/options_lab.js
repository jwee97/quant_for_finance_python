/* Options and Volatility Lab card (MASTER_SPEC section 16). Mounted under the results of the Options page by options.js (``Q.optionsVolLab(root)``).

   Every number comes from /api/optionslab/* (src/derivatives/{arbfree,roughvol,volstrat,hedging,modelrisk,pricing_validation}.py through src/webapp/options_lab_api.py). Tabs: surface (arbitrage-constrained
   SVI, eSSVI, arbitrage diagnostics, Dupire local volatility, risk-neutral density), rough volatility (forward variance, rough Bergomi, rough Heston, vol-of-vol, Hurst), volatility strategies (swaps,
   replication, variance risk premium, skew / term-structure signals, dispersion, cross-asset volatility), hedging (delta-gamma-vega, costs, reinforcement learning, deep hedging), model risk (calibration
   stability, pricing disagreement, joint scenarios, martingale optimal transport bounds, P&L attribution) and the pricing validation suite. Option data are SIMULATED (a seeded synthetic market or numbers
   you type): the platform holds no option quotes. Server text goes in with textContent. */
(() => {
  "use strict";
  const Q = window.QL, { h, api } = Q, C = Q.C;
  if (!Q || !h) return;
  const num = (v, d = 4) => (v === null || v === undefined ? "n/a" : typeof v !== "number" || !isFinite(v) ? String(v) : Math.abs(v) >= 1e7 || (v !== 0 && Math.abs(v) < 1e-4) ? v.toExponential(2) : Q.num(v, d));
  const SRC = { simulated: "SIMULATED: a generated model world with assumed parameters (and a premium or skew built in); not a market", platform: "HISTORICAL: the platform's bundled daily prices (realised measures only; no option quotes)", user_file: "Numbers you typed" };
  const nums = (s) => String(s).split(/[\s,;]+/).filter(Boolean).map(Number);
  const SEED = ["seed", "Seed", "number", "0", null, ""];
  // field: [key, label, kind, default, options|null, help, showIf]; kinds: number, text, nums (list of numbers), json, select, check
  const S_ = (key, label, def, help) => [key, label, "number", def, null, help || ""];
  const FIELDS = {
    surface: {
      label: "Surface",
      kinds: [["svi", "Arbitrage-constrained SVI"], ["essvi", "eSSVI"], ["diagnose", "Calendar and butterfly diagnostics (SSVI)"], ["localvol", "Local volatility (Dupire PDE check)"], ["density", "Risk-neutral density"]],
      svi: [["source", "Data", "select", "vogt", [["vogt", "Gatheral-Jacquier example 3.1 (a smile with negative density)"], ["simulated", "A simulated SVI smile (parameters below)"], ["user", "Quotes I type"]], "Simulated smiles are generated; nothing here is a market"],
        S_("a", "a", "0.02"), S_("b", "b", "0.08"), S_("rho", "rho", "-0.5"), S_("m", "m", "0"), S_("s", "s", "0.25"), S_("T", "Expiry T (years)", "0.5"), S_("n_points", "Quotes", "41"), S_("noise", "Volatility noise", "0"), S_("n_starts", "Starts (1 to 8)", "3"), SEED,
        ["k", "k = ln(K/F) (numbers)", "nums", "-0.4, -0.2, -0.1, 0, 0.1, 0.2, 0.4", null, "At least 5", (v) => v.source === "user"], ["iv", "Implied volatilities (numbers)", "nums", "0.3, 0.26, 0.24, 0.23, 0.235, 0.25, 0.28", null, "Same length as k", (v) => v.source === "user"]],
      essvi: [["expiries", "Expiries (years)", "nums", "0.1, 0.25, 0.5, 1", null, "Increasing, 2 to 8"], S_("rho", "rho of the simulated world", "-0.6"), S_("eta", "eta", "0.9"), S_("gamma", "gamma", "0.45"), S_("theta_scale", "ATM variance scale", "0.2"), S_("noise", "Volatility noise", "0.002"),
        S_("n_pairs", "Random slice pairs for the condition check", "1500"), SEED],
      diagnose: [["expiries", "Expiries (years)", "nums", "0.1, 0.25, 0.5, 1", null, "Increasing"], S_("rho", "rho", "-0.6"), S_("eta", "eta", "0.8"), S_("gamma", "gamma", "0.5"), S_("theta_scale", "theta(T) = scale x T", "0.2")],
      localvol: [S_("rho", "rho", "-0.6"), S_("eta", "eta", "1.0"), S_("gamma", "gamma", "0.5"), S_("theta_scale", "theta(T) = scale x T", "0.08"), S_("T", "Expiry T", "0.5"), S_("n_space", "Space nodes", "701"), S_("n_time", "Time steps", "200")],
      density: [["source", "Smile", "select", "ssvi", [["ssvi", "An SSVI slice (parameters below)"], ["vogt", "Gatheral-Jacquier example 3.1"]], ""], S_("rho", "rho", "-0.6", ""), S_("eta", "eta", "0.8"), S_("gamma", "gamma", "0.5"), S_("theta_scale", "theta(T) = scale x T", "0.12"), S_("T", "Expiry T", "0.5"),
        S_("noise", "Noise on call prices (for Breeden-Litzenberger)", "0.0002"), SEED],
    },
    rough: {
      label: "Rough volatility",
      kinds: [["forward_variance", "Forward variance curve"], ["rbergomi", "Rough Bergomi"], ["rough_heston", "Rough Heston"], ["vol_of_vol", "Volatility of volatility"], ["hurst", "Hurst exponent estimation"]],
      forward_variance: [["source", "Data", "select", "ssvi", [["ssvi", "Model-free variance of a simulated SSVI surface"], ["user", "Total variances I type"]], ""], ["expiries", "Expiries (years)", "nums", "0.1, 0.25, 0.5, 1, 2", null, "Increasing"],
        ["total_variance", "Model-free total variances", "nums", "0.004, 0.011, 0.024, 0.052, 0.11", null, "One per expiry", (v) => v.source === "user"], S_("theta_scale", "theta(T) = scale x T^alpha", "0.04", ""), S_("alpha", "alpha (below 1: falling forward variance)", "1"),
        S_("rho", "rho", "-0.6"), S_("eta_s", "eta", "0.8"), S_("gamma_s", "gamma", "0.5")],
      rbergomi: [S_("H", "Hurst H", "0.1"), S_("eta", "eta (vol of vol)", "1.5"), S_("rho", "rho", "-0.7"), S_("xi0", "Flat forward variance xi0", "0.04"), S_("T", "Maturity T", "0.5"), S_("n_steps", "Dates (10 to 200)", "60"), S_("n_paths", "Paths (1000 to 200000)", "30000"),
        ["k", "Log-moneyness k (numbers)", "nums", "-0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2", null, ""], ["skew_term", "ATM skew term structure", "check", true, null, ""], SEED],
      rough_heston: [S_("H", "Hurst H (0 to 0.5)", "0.1"), S_("v0", "v0", "0.04"), S_("lam", "Mean reversion lambda", "1.5"), S_("theta", "theta", "0.06"), S_("nu", "nu (vol of vol)", "0.4"), S_("rho", "rho", "-0.7"), S_("T", "Maturity T", "0.5"),
        S_("n_steps", "Scheme steps", "200"), S_("n_u", "Fourier nodes", "160"), S_("u_max", "Fourier upper limit", "120"), ["k", "Log-moneyness k (numbers)", "nums", "-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3", null, ""], ["compare_heston", "Compare with Heston", "check", true, null, ""]],
      vol_of_vol: [["source", "Data", "select", "heston_smile", [["heston_smile", "Implied: a short-maturity Heston smile"], ["simulated_ou", "Realised: simulated lognormal volatility (true value known)"], ["platform", "Realised: the platform's bundled prices (historical)"], ["user", "Implied: a smile I type"]], ""],
        S_("v0", "v0", "0.04", ""), S_("kappa", "kappa", "2"), S_("theta", "theta", "0.05"), S_("xi", "xi", "0.5"), S_("rho", "rho", "-0.7"), S_("T", "Maturity (years)", "0.05"),
        S_("nu", "True vol-of-vol of log volatility", "1.2"), S_("n", "Days", "10080"), S_("window", "Realised window (days)", "21"), S_("n_boot", "Bootstrap", "100"), ["ticker", "Ticker", "text", "A00", null, "A bundled ticker"], SEED,
        ["k", "k (numbers)", "nums", "-0.1, -0.05, -0.02, 0, 0.02, 0.05, 0.1", null, "", (v) => v.source === "user"], ["iv", "Implied volatilities", "nums", "0.24, 0.22, 0.21, 0.2, 0.195, 0.19, 0.19", null, "", (v) => v.source === "user"]],
      hurst: [S_("H", "True Hurst H", "0.3"), S_("n", "Observations", "1500"), S_("noise", "Measurement noise sd (log-volatility proxy)", "2"), SEED],
    },
    volstrat: {
      label: "Volatility strategies",
      kinds: [["heston_swaps", "Variance and volatility swaps (Heston)"], ["replication", "Model-free implied variance"], ["swap_value", "Seasoned variance swap value"], ["vrp", "Variance risk premium"], ["signals", "Skew and term-structure signals"],
        ["dispersion", "Dispersion"], ["crossasset", "Cross-asset volatility"]],
      heston_swaps: [S_("T", "Maturity T", "0.5"), S_("v0", "v0", "0.04"), S_("kappa", "kappa", "2"), S_("theta", "theta", "0.05"), S_("xi", "xi", "0.6"), S_("n_paths", "Monte Carlo paths (0 = none)", "20000"), SEED],
      replication: [["source", "Data", "select", "flat_bs", [["flat_bs", "Flat Black-Scholes world"], ["merton", "Merton jump diffusion"], ["user", "Out-of-the-money prices I type"]], ""], S_("F", "Forward F", "100", ""), S_("T", "Maturity T", "0.5"), S_("r", "Rate r", "0.02"),
        S_("sigma", "Volatility", "0.25"), S_("lo", "Lowest strike / F", "0.3"), S_("hi", "Highest strike / F", "3"), S_("n_strikes", "Strikes", "200"),
        ["strikes", "Strikes (numbers)", "nums", "60, 80, 90, 95, 100, 105, 110, 120, 140", null, "", (v) => v.source === "user"], ["prices", "OTM prices (puts below F, calls above)", "nums", "0.1, 0.6, 1.5, 2.5, 4.0, 2.4, 1.3, 0.4, 0.05", null, "", (v) => v.source === "user"]],
      swap_value: [S_("T", "Maturity T", "1"), S_("t", "Time elapsed t", "0.5"), S_("realised_var", "Realised variance so far", "0.04"), S_("forward_var", "Fair forward variance now", "0.05"), S_("strike_var", "Strike (variance)", "0.045"), S_("notional", "Variance notional", "1"), S_("r", "Rate", "0")],
      vrp: [S_("n_days", "Days", "1500"), S_("horizon", "Horizon (days)", "21"), S_("premium", "Premium put in (variance units)", "0.01", "The implied variance is the exact conditional expectation plus this"), S_("n_boot", "Bootstrap", "100"), SEED],
      signals: [S_("market_days", "Days (120 to 400)", "160"), S_("every", "Quote every k days", "4"), S_("premium", "Built-in variance premium", "0.25"), S_("horizon", "Forward horizon (dates)", "10"), ["backtest", "Also backtest timed vs untimed strategies", "check", false, null, "Slower: runs the platform's option backtester"], SEED],
      dispersion: [S_("n_worlds", "Simulated worlds", "8"), S_("n_assets", "Components", "10"), S_("n_days", "Days per world", "1050"), S_("corr_premium", "Implied-correlation premium", "0.1"), S_("cost", "Cost (volatility points)", "0.5"), S_("true_corr", "Realised correlation", "0.35"), SEED],
      crossasset: [["source", "Data", "select", "simulated", [["simulated", "Simulated VAR of log volatilities (truth known)"], ["platform", "The platform's bundled prices (historical)"]], ""], ["tickers", "Tickers (platform)", "text", "A00, A01, A02", null, "2 to 8 bundled names", (v) => v.source === "platform"],
        S_("window", "Realised window (days)", "21", ""), S_("p", "VAR lags", "1"), S_("H", "Forecast horizon", "10"), S_("n_boot", "Bootstrap", "40"), ["pair", "Lead-lag pair", "text", "A, B", null, "Two names from the list"], S_("max_lag", "Lags", "10"), S_("n_obs", "Days (simulated)", "1500", ""), SEED],
    },
    hedging: {
      label: "Hedging",
      kinds: [["static", "Static delta-gamma-vega hedge errors"], ["dynamic", "Dynamic hedging with volatility moves and costs"], ["costs", "Transaction-cost-aware hedging (Leland, Whalley-Wilmott)"], ["rl", "Reinforcement learning vs dynamic programming"], ["deep", "Deep hedging (job)"]],
      static: [S_("K", "Strike of the sold option", "100"), S_("T", "Expiry T", "0.25"), S_("S", "Spot", "100"), S_("sigma", "Volatility", "0.2"), S_("r", "Rate", "0.02"), ["shocks", "Spot shocks (relative)", "nums", "0.0025, 0.005, 0.01, 0.02", null, "Increasing"],
        S_("vol_shock_ratio", "Volatility shock per unit of spot shock", "0"), S_("hedge1_K", "Hedge option 1: strike", "100"), S_("hedge1_T", "expiry", "0.5"), S_("hedge2_K", "Hedge option 2: strike", "110"), S_("hedge2_T", "expiry", "1")],
      dynamic: [S_("K", "Strike of the sold option", "100"), S_("T", "Expiry T", "0.25"), S_("horizon", "Hedging horizon (years)", "0.0833"), S_("steps", "Dates", "21"), S_("n_paths", "Paths", "3000"), S_("nu", "Vol of implied volatility", "0.8"), S_("rho", "Spot-volatility correlation", "-0.6"),
        S_("kappa", "Mean reversion of volatility", "3"), S_("cost_bps", "Cost: shares (bp); options 5x", "0"), S_("tolerance", "No-trade tolerance (share of the option's Greek)", "0"), ["levels", "Hedges", "text", "delta, delta_gamma, delta_gamma_vega", null, "Names from delta, delta_gamma, delta_gamma_vega"], SEED],
      costs: [S_("K", "Strike", "100"), S_("T", "Expiry T", "0.25"), S_("sigma", "Volatility", "0.2"), S_("cost_bps", "Cost (bp of value traded)", "10"), S_("steps", "Dates", "21"), S_("n_paths", "Paths", "5000"), S_("risk_aversion", "Risk aversion (premium units)", "1"), SEED, ["research_mode", "Research mode", "select", "formal", [["formal", "Formal: benchmarked inline (default)"], ["exploratory", "Exploratory: UNVALIDATED output"]], "A neural model needs its task benchmark (baselines run on the same data). Exploratory is an explicit opt-in; its output is labelled unvalidated and is not promotion-eligible."]],
      rl: [S_("K", "Strike", "100"), S_("T", "Expiry T", "0.25"), S_("sigma", "Volatility", "0.2"), S_("cost_bps", "Cost (bp)", "20"), S_("n_dates", "Decision dates", "8"), S_("n_nodes", "Spot nodes", "33"), S_("n_hold", "Holding levels", "9"), S_("risk_aversion", "Risk aversion (premium units)", "1"),
        S_("n_rounds", "Q-learning rounds per date", "200"), S_("batch", "Samples per round", "2000"), SEED],
      deep: [S_("K", "Strike", "100"), S_("T", "Expiry T", "0.25"), S_("sigma", "Volatility", "0.2"), S_("cost_bps", "Cost (bp)", "20"), S_("steps", "Dates (5 to 42)", "21"), S_("iterations", "Training iterations (10 to 120)", "40"), S_("batch", "Paths per iteration", "1024"), S_("risk_aversion", "Risk aversion (premium units)", "1"), SEED],
    },
    modelrisk: {
      label: "Model risk",
      kinds: [["stability", "Calibration stability"], ["disagreement", "Pricing model disagreement"], ["scenarios", "Joint spot-volatility-rates scenarios"], ["mot", "Martingale optimal transport bounds"], ["attribution", "P&L attribution"]],
      stability: [["model", "Model", "select", "merton", [["merton", "Merton"], ["kou", "Kou"], ["vg", "Variance gamma"], ["nig", "NIG"], ["heston", "Heston (slow)"]], "Quotes are simulated from the model with known parameters"], S_("noise", "Quote noise (volatility)", "0.002"),
        S_("n_boot", "Bootstrap re-calibrations", "12"), S_("n_starts", "Random starts", "0"), S_("extrapolate_k", "Extrapolation strike k", "0.45"), SEED],
      disagreement: [["product", "Product", "select", "barrier", [["vanilla", "Vanilla"], ["digital", "Digital"], ["barrier", "Barrier"], ["asian", "Asian"]], ""], ["models", "Models (2 to 5 of merton, kou, vg, nig, heston)", "text", "merton, heston, vg", null, ""],
        ["barrier_kind", "Barrier kind", "select", "down-out", [["down-out", "down-and-out"], ["up-out", "up-and-out"], ["down-in", "down-and-in"], ["up-in", "up-and-in"]], "", (v) => v.product === "barrier"], S_("dte", "Days to expiry", "90"), S_("strike_pct", "Strike (% of spot)", "100"),
        S_("paths", "Monte Carlo paths", "10000"), S_("market_days", "Days of the synthetic market", "6"), SEED],
      scenarios: [["legs", "Legs: JSON [{K, T, qty, call}]", "json", "[{\"K\": 100, \"T\": 0.25, \"qty\": -10, \"call\": true}, {\"K\": 90, \"T\": 0.25, \"qty\": -10, \"call\": false}]", null, "A negative qty is short"], S_("S", "Spot", "100"), S_("sigma", "At-the-money volatility", "0.2"),
        S_("r", "Rate", "0.02"), ["rule", "Volatility rule", "select", "sticky_strike", [["sticky_strike", "Sticky strike"], ["sticky_delta", "Sticky delta"]], ""], S_("skew", "Skew (volatility per unit log-moneyness)", "-0.1"), S_("days", "Days passing", "0"),
        S_("mc_n", "Monte Carlo draws (0 = none)", "3000"), S_("mc_horizon", "Horizon (days)", "10"), S_("mc_vol_spot", "Annual vol of spot (HYPOTHETICAL)", "0.18"), S_("mc_vol_vol", "Annual vol of ATM volatility (HYPOTHETICAL)", "0.6"), S_("mc_vol_rate", "Annual vol of the rate (HYPOTHETICAL)", "0.01"),
        ["mc_corr", "Correlation (spot, volatility, rate) 3x3 JSON", "json", "[[1, -0.7, 0.1], [-0.7, 1, -0.05], [0.1, -0.05, 1]]", null, "HYPOTHETICAL unless you estimated it"], SEED],
      mot: [["payoff", "Payoff of (X, Y)", "select", "forward_start_call", [["forward_start_call", "Forward-start call (Y/X - 1)+"], ["abs_return", "|Y/X - 1|"], ["squared_increment", "(Y - X)^2"], ["second_date_call", "Call on Y"], ["up_down_range", "|Y - X| if X > 1"]], ""],
        S_("sigma1", "Volatility to T1", "0.2"), S_("T1", "T1", "0.25"), S_("sigma2", "Volatility to T2", "0.25"), S_("T2", "T2", "1"), S_("n", "Grid nodes (11 to 101)", "41")],
      attribution: [["legs", "Legs: JSON [{K, T, qty, call}]", "json", "[{\"K\": 100, \"T\": 0.25, \"qty\": -1, \"call\": true}, {\"K\": 95, \"T\": 0.25, \"qty\": 2, \"call\": false}]", null, ""], ["simulate", "Simulate a delta-hedged path instead of one step", "check", false, null, ""],
        S_("S0", "Spot at start", "100", ""), S_("S1", "Spot at end", "104"), S_("r0", "Rate at start", "0.02"), S_("r1", "Rate at end", "0.023"), S_("dt_days", "Calendar days", "6"), ["sigma0", "Volatility at start (one number or one per leg)", "nums", "0.2, 0.22", null, ""],
        ["sigma1_", "Volatility at end", "nums", "0.23, 0.25", null, ""], S_("shares", "Shares held", "0.4"), S_("costs", "Costs paid", "0"), S_("steps", "Days (simulated path)", "21"), SEED],
    },
  };
  const TABS = ["surface", "rough", "volstrat", "hedging", "modelrisk", "validation"];
  const S = { tab: "surface", kinds: {}, cat: null, catError: "", results: {}, errors: {}, vals: {}, groups: new Set(["analytical", "no-arbitrage", "limiting", "convergence"]) };
  const kindOf = (tab) => (tab === "validation" ? "validation" : S.kinds[tab] || FIELDS[tab].kinds[0][0]);
  const vals = (tab, kind) => { const key = tab + ":" + kind; return (S.vals[key] = S.vals[key] || {}); };

  function style() {
    if (document.getElementById("ovl-style")) return;
    const st = document.createElement("style"); st.id = "ovl-style";
    st.textContent = "[data-role=ovl-card] .params > label { min-width: 0; } [data-role=ovl-card] .params input, [data-role=ovl-card] .params select, [data-role=ovl-card] .params textarea { width: 100%; min-width: 0; box-sizing: border-box; }"
      + " [data-role=ovl-card] .ovl-tabs { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 8px; } [data-role=ovl-card] .ovl-tabs button { background: none; border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; cursor: pointer; font-size: 12px; color: var(--ink-2); }"
      + " [data-role=ovl-card] .ovl-tabs button[aria-current=true] { background: var(--ghost); color: var(--ink); border-color: var(--axis); font-weight: 600; } [data-role=ovl-card] table { max-width: 100%; display: block; overflow-x: auto; } [data-role=ovl-card] .card { min-width: 0; }"
      + " @media (max-width: 480px) { [data-role=ovl-card] .params { grid-template-columns: 1fr; } }";
    document.head.appendChild(st);
  }

  Q.optionsVolLab = (root) => {
    if (!root || root.querySelector("[data-role=ovl-card]")) return;
    style();
    const card = h("div", "card", root); card.dataset.role = "ovl-card"; card.style.marginTop = "20px"; card.style.gridColumn = "1 / -1";
    const pn = root.querySelector(":scope > .panel"); if (pn) { pn.style.position = "static"; pn.style.maxHeight = "none"; }                          // a sticky setup panel would slide over the card below it
    h("h3", "", card, "Options and volatility lab");
    h("p", "note", card, "Arbitrage-constrained SVI, eSSVI and static-arbitrage diagnostics, local volatility, rough Bergomi and rough Heston, forward variance and vol-of-vol, variance and volatility swaps, the variance risk premium, skew, term-structure and dispersion "
      + "strategies, cross-asset volatility, delta-gamma-vega, cost-aware, reinforcement-learning and deep hedging, calibration stability, pricing-model disagreement, joint scenarios, martingale optimal transport bounds, P&L attribution and a pricing validation suite. "
      + "The platform holds no option quotes: option results here come from a seeded SIMULATED market or from numbers you type, with a premium or skew built in; they show whether the code recovers what was put in and say nothing about any market.");
    const tabs = h("div", "ovl-tabs", card); tabs.setAttribute("role", "group"); tabs.setAttribute("aria-label", "Options lab views");          // not .tabsmall / aria-selected: the page's own tests and styles key on those
    const body = h("div", "stack", card); body.dataset.role = "ovl-body";
    const draw = () => {
      tabs.replaceChildren();
      for (const k of TABS) { const b = h("button", "", tabs, k === "validation" ? "Validation" : FIELDS[k].label); b.type = "button"; b.dataset.tab = k; if (S.tab === k) b.setAttribute("aria-current", "true"); b.addEventListener("click", () => { S.tab = k; draw(); }); }
      body.replaceChildren();
      if (S.catError) { h("div", "banner err", body, S.catError).dataset.role = "ovl-error"; return; }
      if (!S.cat) { h("p", "hint", body, "Loading the options lab…"); return; }
      form(body, draw);
      const res = h("div", "stack", body); res.dataset.role = "ovl-results"; res.setAttribute("aria-live", "polite");
      const key = S.tab + ":" + kindOf(S.tab);
      if (S.errors[key]) h("div", "banner err", res, S.errors[key]).dataset.role = "ovl-error";
      else if (S.results[key]) { try { show(res, S.results[key]); Q.benchmarkBadge(res, S.results[key]); } catch (e) { h("div", "banner err", res, "The result could not be drawn: " + e.message).dataset.role = "ovl-error"; } }
      else h("p", "hint", res, "Nothing run yet: set the inputs and press Run.");
      if (Q.refsBox) Q.refsBox(body, () => S.cat);
    };
    if (!S.cat && !S.catError) api("/api/optionslab/catalog").then((c) => { S.cat = c; draw(); }, (e) => { S.catError = "The options lab service is not available: " + e.message + " (restart the app if it was just updated)"; draw(); });
    draw();
  };

  // ------------------------------------------------------------------------------------------------------------------------ forms
  function control(parent, v, f, redraw) {
    const [key, label, kind, def, opts, help] = f; if (!(key in v)) v[key] = def;
    const l = h("label", "f" + (kind === "json" ? " wide" : ""), parent, label); if (help) l.title = help;
    if (kind === "select") { const s = h("select", "", l); s.dataset.key = key; for (const [o, t] of opts) { const op = h("option", "", s, t); op.value = o; if (String(v[key]) === String(o)) op.selected = true; } s.addEventListener("change", () => { v[key] = s.value; redraw(); }); return; }
    if (kind === "check") { const i = h("input", "", l); i.type = "checkbox"; i.dataset.key = key; i.checked = !!v[key]; i.addEventListener("change", () => { v[key] = i.checked; }); return; }
    if (kind === "json") { const t = h("textarea", "", l); t.dataset.key = key; t.rows = 3; t.value = v[key]; t.addEventListener("input", () => { v[key] = t.value; }); return; }
    const i = h("input", "", l); i.dataset.key = key; i.type = kind === "number" ? "number" : "text"; if (kind === "number") i.step = "any"; i.value = v[key]; i.addEventListener("input", () => { v[key] = i.value; });
  }
  function form(parent, redraw) {
    const f = h("div", "stack", parent); f.dataset.role = "ovl-form";
    const row = h("div", "params", f);
    if (S.tab === "validation") {
      for (const g of ["analytical", "no-arbitrage", "limiting", "convergence"]) {
        const l = h("label", "f", row, g); const c = h("input", "", l); c.type = "checkbox"; c.dataset.key = "group_" + g; c.checked = S.groups.has(g); c.addEventListener("change", () => { if (c.checked) S.groups.add(g); else S.groups.delete(g); });
      }
    } else {
      const tab = FIELDS[S.tab], kind = kindOf(S.tab);
      const sel = h("label", "f wide", row, "Analysis"); const s = h("select", "", sel); s.dataset.key = "kind";
      for (const [k, t] of tab.kinds) { const op = h("option", "", s, t); op.value = k; if (k === kind) op.selected = true; }
      s.addEventListener("change", () => { S.kinds[S.tab] = s.value; redraw(); });
      const v = vals(S.tab, kind);
      for (const fd of tab[kind]) { if (!(fd[0] in v)) v[fd[0]] = fd[3]; if (fd[6] && !fd[6](v)) continue; control(row, v, fd, redraw); }
    }
    const run = h("button", "btn primary", f, "Run"); run.type = "button"; run.dataset.role = "ovl-run"; const status = h("span", "hint", f, ""); status.dataset.role = "ovl-status";
    run.addEventListener("click", async () => {
      const key = S.tab + ":" + kindOf(S.tab);
      S.errors[key] = null; S.results[key] = null; status.textContent = "Computing…"; run.disabled = true;
      const shown = parent.querySelector("[data-role=ovl-results]"); if (shown) shown.replaceChildren();                      // the previous result and error go at once: a stale banner must not pass for the new answer
      try {
        const [path, req] = request();
        let r = await api("/api/optionslab/" + path, req);
        if (r && r.job) { status.textContent = "This is a longer request: running it as a background job…"; r = await Q.waitJob(r.job, (j) => { status.textContent = `${j.message || "running"} (${Math.round(j.elapsed || 0)} s)`; }, 1000); }
        S.results[key] = r;
      } catch (e) { S.errors[key] = e.message; S.results[key] = null; }
      redraw();
    });
  }
  function request() {
    if (S.tab === "validation") { if (!S.groups.size) throw new Error("choose at least one group of checks"); return ["validation", { groups: [...S.groups] }]; }
    const tab = FIELDS[S.tab], kind = kindOf(S.tab), v = vals(S.tab, kind), b = { kind };
    const MC = { mc_n: "n", mc_horizon: "horizon_days", mc_vol_spot: "vol_spot", mc_vol_vol: "vol_vol", mc_vol_rate: "vol_rate" };
    for (const fd of tab[kind]) {
      const [key, , type] = fd; if (fd[6] && !fd[6](v)) continue;
      let x = v[key];
      if (type === "select") b[key] = x;
      else if (type === "check") b[key] = !!x;
      else if (type === "text") { if (["levels", "models", "tickers", "pair"].includes(key)) b[key] = String(x).split(/[\s,;]+/).filter(Boolean); else b[key] = String(x); }
      else if (type === "nums") { const a = nums(x); if (!a.length || a.some((n) => !isFinite(n))) throw new Error(`${fd[1]} must be a list of numbers`); b[key] = (key === "sigma0" || key === "sigma1_") && a.length === 1 ? a[0] : a; }
      else if (type === "json") { try { b[key] = JSON.parse(x); } catch (e) { throw new Error(`${fd[1]} is not valid JSON`); } }
      else { const n = Number(x); if (x === "" || x === undefined || !isFinite(n)) throw new Error(`${fd[1]} must be a number`); b[key] = n; }
    }
    if (S.tab === "modelrisk" && kind === "scenarios") {
      const mc = {}; for (const [ui, api_] of Object.entries(MC)) { mc[api_] = b[ui]; delete b[ui]; } mc.corr = b.mc_corr; delete b.mc_corr; mc.seed = b.seed; mc.source = "hypothetical";
      if (mc.n > 0) b.mc = mc;
    }
    if (S.tab === "modelrisk" && kind === "attribution" && !b.simulate) { delete b.steps; delete b.seed; }
    if (S.tab === "volstrat" && kind === "crossasset" && v.source === "simulated") { b.pair = ["A", "B"]; delete b.tickers; }
    if (S.tab === "volstrat" && kind === "crossasset" && v.source === "platform") { /* tickers and the pair come from the text fields */ }
    if (S.tab === "volstrat" && kind === "heston_swaps" && !b.n_paths) delete b.n_paths;
    return [S.tab, b];
  }

  // ------------------------------------------------------------------------------------------------------------------------ results
  function flat(o, prefix = "", depth = 0, out = []) {
    if (o === null || o === undefined) return out;
    if (Array.isArray(o)) { if (o.length && o.length <= 8 && o.every((x) => typeof x === "number")) out.push([prefix, o.map((x) => num(x, 4)).join(", ")]); else if (o.length && o.length <= 8 && typeof o[0] === "string") out.push([prefix, o.join(", ")]); return out; }
    if (typeof o === "object") { if (depth < 3) for (const [k, v] of Object.entries(o)) flat(v, prefix ? `${prefix} / ${k.replace(/_/g, " ")}` : k.replace(/_/g, " "), depth + 1, out); return out; }
    out.push([prefix, typeof o === "number" ? num(o) : String(o)]); return out;
  }
  function keyTable(out, title, obj, skip = []) {
    const rows = flat(obj).filter(([k]) => !skip.some((s) => k.startsWith(s))).slice(0, 90); if (!rows.length) return;
    const c = h("div", "card", out); c.dataset.role = "ovl-numbers"; h("h4", "", c, title); Q.simpleTable(c, [{ label: "Quantity", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => x[1] }], rows);
  }
  function provenance(out, r) {
    window.QL.declareOrigin(out, r);
    const p = h("p", "note", out, SRC[r.source] || r.source); p.dataset.role = "ovl-source"; p.dataset.source = r.source;
    if (r.description) h("p", "hint", out, r.description);
    for (const w of r.warnings || []) { const b = h("div", "banner", out, w); b.dataset.role = "ovl-warning"; }
  }
  const color = (i) => Q.css(`--s${i + 1}`) || ["#2a6fdb", "#d98a1c", "#2f9e6b", "#a04bd0"][i % 4];
  const lineCard = (out, title, note, xs, series, xLabel) => Q.chartCard(out, title, note, { wide: true, draw: (b) => C.line(b, { xs, xFormat: (v) => num(v, 3), xLabel, series: series.map((s, i) => ({ name: s[0], color: color(i), values: s[1] })) }),
    table: (b) => Q.simpleTable(b, [{ label: xLabel || "x", num: true, get: (i) => num(xs[i], 4) }, ...series.map((s) => ({ label: s[0], num: true, get: (i) => num(s[1][i], 5) }))], xs.map((_, i) => i).filter((i) => i % Math.max(1, Math.floor(xs.length / 40)) === 0)) });
  const barCard = (out, title, note, labels, values) => Q.chartCard(out, title, note, { draw: (b) => C.hbars(b, { rows: labels.map((l, i) => ({ label: l, value: values[i] })), format: (v) => num(v, 4) }),
    table: (b) => Q.simpleTable(b, [{ label: "Item", get: (i) => labels[i] }, { label: "Value", num: true, get: (i) => num(values[i], 5) }], labels.map((_, i) => i)) });
  const table = (out, title, cols, rows, note) => { const c = h("div", "card", out); c.dataset.role = "ovl-table"; h("h4", "", c, title); Q.simpleTable(c, cols, rows); if (note) h("p", "hint", c, note); return c; };

  function show(out, r) {
    provenance(out, r);
    const view = r.view || r.kind;
    if (view === "svi") {
      const g = r.grid; lineCard(out, "Implied volatility: market, constrained fit, penalty fit", `T = ${r.T}. The constrained fit meets g >= 0: ${r.constrained.constraints_met ? "yes" : "NO"} (active: ${r.constrained.active.join(", ") || "none"}).`, g,
        [["Constrained SVI", r.constrained.iv], ["Penalty fit (surface.py)", r.penalty_fit.iv]], "k = ln(K/F)");
      lineCard(out, "Butterfly density g(k): negative means arbitrage", "g(k) >= 0 everywhere is necessary and, for a slice, sufficient for no butterfly arbitrage.", g, [["g, constrained", r.constrained.g], ["g, penalty fit", r.penalty_fit.g]], "k");
      keyTable(out, "Fits", { constrained: { params: r.constrained.params, rmse_vol_points: r.constrained.rmse_vol * 100, min_g_dense_grid: r.constrained.diagnostics.min_g, wing_slopes: r.constrained.diagnostics.wing_slopes },
        penalty_fit: { params: r.penalty_fit.params, rmse_vol_points: r.penalty_fit.rmse_vol * 100, min_g_on_a_dense_grid: r.penalty_fit.min_g_dense } });
    } else if (view === "essvi") {
      table(out, "eSSVI parameters by expiry", [{ label: "T", num: true, get: (p) => num(p.T, 3) }, { label: "theta", num: true, get: (p) => num(p.theta, 5) }, { label: "rho", num: true, get: (p) => num(p.rho, 3) }, { label: "psi", num: true, get: (p) => num(p.psi, 3) }], r.params);
      keyTable(out, "Conditions and diagnosis", { fit_error_vol_points: r.rmse_vol_per_slice.map((x) => x * 100), conditions: r.conditions, diagnosis: r.diagnosis, infeasible_expiries: r.infeasible_expiries, condition_check_against_brute_force: r.condition_check });
      lineCard(out, "Fitted total variance by expiry", "Total variance must not fall with maturity at any k (calendar arbitrage).", r.grid, r.slices.map((s) => [`T ${num(s.T, 2)}`, s.w]), "k");
    } else if (view === "diagnose") {
      table(out, "Per expiry", [{ label: "T", num: true, get: (p) => num(p.T, 3) }, { label: "min g", num: true, get: (p) => num(p.min_g, 4) }, { label: "g < 0 at", num: true, get: (p) => num(p.argmin_g_k, 2) }, { label: "price convex", get: (p) => (p.price_convex ? "yes" : "NO") },
        { label: "calendar (variance)", get: (p) => (p.calendar_free === undefined ? "n/a" : p.calendar_free ? "free" : "VIOLATED") }, { label: "min dw", num: true, get: (p) => num(p.calendar_min_dw, 5) }], r.diagnosis.per_expiry);
      keyTable(out, "Verdicts", { grid_diagnosis: { butterfly_free: r.diagnosis.butterfly_free_on_grid, calendar_free: r.diagnosis.calendar_free_on_grid }, theorem_4_1_gatheral_jacquier: r.theorem_4_1, the_existing_check_in_surface_py: r.existing_check_surface_py, sufficient_butterfly_conditions: r.sufficient_butterfly });
      h("p", "hint", out, r.reading);
    } else if (view === "localvol") {
      lineCard(out, "Forward call price: Dupire PDE against the surface's Black-Scholes price", `Largest price error for |ln K/F| <= 1.5: ${num(r.max_abs_error, 3)}; ${r.n_nan_local_vol} undefined local-volatility points.`, r.y, [["PDE", r.pde], ["Black-Scholes at the surface's vol", r.black_scholes]], "ln K");
      lineCard(out, "Local volatility and implied volatility at the expiry", "Local volatility is NaN (a gap) where the surface admits butterfly arbitrage.", r.local_vol.k, [["Local", r.local_vol.sigma], ["Implied", r.local_vol.implied]], "k"); h("p", "hint", out, r.reading);
    } else if (view === "density") {
      lineCard(out, "Risk-neutral density of ln(S_T/F)", `Mass ${num(r.mass, 4)}, mean of S_T/F ${num(r.forward_mean, 4)}, ${r.n_negative} negative values of the surface density.`, r.k, [["Surface density", r.surface_density]], "k");
      lineCard(out, "Breeden-Litzenberger from noisy call prices", `Noise ${num(r.breeden_litzenberger.noise, 5)}: ${r.breeden_litzenberger.n_negative} negative 'probabilities', minimum ${num(r.breeden_litzenberger.min_density, 3)}.`, r.breeden_litzenberger.strikes, [["Second difference", r.breeden_litzenberger.density]], "strike / F"); h("p", "hint", out, r.reading);
    } else if (view === "forward_variance") {
      lineCard(out, "Forward variance curve xi_0(t)", r.repaired ? "Total variance falls between two expiries: calendar arbitrage in the input; the curve shown is repaired by a running maximum." : "Derivative of the model-free total variance.", r.t, [["xi_0(t)", r.xi0]], "t (years)");
      table(out, "Between expiries", [{ label: "From", num: true, get: (x) => num(x.from, 3) }, { label: "To", num: true, get: (x) => num(x.to, 3) }, { label: "Forward variance", num: true, get: (x) => num(x.forward_variance, 5) }], r.forward_between_expiries);
    } else if (view === "rbergomi") {
      lineCard(out, "Implied volatility smile (Monte Carlo)", "Standard errors in the table; conditional Monte Carlo on exact Gaussian paths.", r.k, [["Implied volatility", r.iv]], "k");
      table(out, "Smile", [{ label: "k", num: true, get: (i) => num(r.k[i], 3) }, { label: "IV", num: true, get: (i) => num(r.iv[i], 5) }, { label: "IV s.e.", num: true, get: (i) => num(r.iv_se[i], 5) }, { label: "Price", num: true, get: (i) => num(r.price[i], 5) }], r.k.map((_, i) => i));
      if (r.skew_term_structure) { const s = r.skew_term_structure; lineCard(out, "ATM skew by maturity", `Log-log slope ${num(s.loglog_slope, 3)} against the theoretical H - 1/2 = ${num(s.theory_slope, 3)}.`, s.T, [["|skew|", s.skew]], "T"); }
    } else if (view === "rough_heston") {
      lineCard(out, "Implied volatility smile", `Fractional Riccati (${r.n_steps} steps) and Lewis integral. ${r.heston_note || ""}`, r.k, [["Rough Heston", r.iv], ...(r.heston_iv ? [["Heston (H = 1/2)", r.heston_iv]] : [])], "k");
      lineCard(out, "Mean variance E V_t (Mittag-Leffler)", "The model's forward variance curve.", r.mean_variance.t, [["E V_t", r.mean_variance.m]], "t");
    } else if (view === "vol_of_vol_implied") keyTable(out, "Implied vol-of-vol of the smile", r.result), h("p", "hint", out, "The lognormal stochastic-volatility model that reproduces the smile's skew and curvature; model dependent, not a market quantity.");
    else if (view === "vol_of_vol_realised") { keyTable(out, "Realised vol-of-vol of log variance (annualised)", r.result); keyTable(out, "Hurst estimate of the noisy daily proxy", r.hurst_of_daily_proxy); h("p", "hint", out, r.reading); }
    else if (view === "hurst") keyTable(out, `Hurst estimates (true H = ${r.true_H})`, { clean: r.clean, with_noise: r.noisy, noise_sd: r.noise });
    else if (view === "heston_swaps") {
      keyTable(out, "Swap strikes", { variance_strike: r.variance_strike, variance_strike_vol: r.variance_strike_vol, volatility_swap_strike: r.volatility_swap_strike, convexity_gap: r.convexity_gap, brockhaus_long_approximation: r.brockhaus_long, approximation_error: r.approximation_error, variance_of_rv: r.variance_of_rv, monte_carlo: r.monte_carlo });
      barCard(out, "Volatility swap convexity gap by vol-of-vol", "sqrt(variance strike) minus the volatility swap strike.", r.xi_grid.map((x) => `xi ${x.xi}`), r.xi_grid.map((x) => x.convexity_gap));
    } else if (view === "replication") { keyTable(out, "Replication", { result: r.result, truth: r.truth, existing_function: r.existing_function, fair_volatility: r.fair_vol }); h("p", "hint", out, r.reading); }
    else if (view === "swap_value") keyTable(out, "Seasoned variance swap", r);
    else if (view === "vrp") {
      lineCard(out, "Implied variance, forward realised variance and the HAR forecast", "Annualised variance. The forward realised variance is known only after its window ends.", r.series.implied.map((_, i) => i), [["Implied", r.series.implied], ["Realised (forward)", r.series.realised_forward], ["HAR forecast", r.series.har]], "Date index");
      keyTable(out, `Variance risk premium (true premium put in: ${r.true_premium})`, r.estimates); h("p", "hint", out, r.reading);
    } else if (view === "signals") {
      lineCard(out, "Risk reversal and term slope from each date's chain", "Skew is negative by construction (rho = -0.7). Each value uses only that date's quotes.", r.series.rr.map((_, i) => i), [["Risk reversal", r.series.rr], ["Term slope", r.series.term_slope]], "Quote date index");
      keyTable(out, "Does the signal's z-score predict its own change? (HAC)", r.predictiveness); if (r.backtest) { table(out, "Simulated backtests", [{ label: "Strategy", get: (x) => x[0].replace(/_/g, " ") }, { label: "Total return", num: true, get: (x) => num(x[1].total_return, 5) }, { label: "Sharpe", num: true, get: (x) => num(x[1].sharpe, 2) }, { label: "Trades", num: true, get: (x) => num(x[1].n_trades, 0) }, { label: "Costs", num: true, get: (x) => num(x[1].costs_total, 1) }], Object.entries(r.backtest.rows), r.backtest.note); } h("p", "hint", out, r.reading);
    } else if (view === "dispersion") { keyTable(out, "Dispersion study", { ...r.result, worlds: undefined }); h("p", "hint", out, r.reading); }
    else if (view === "crossasset") {
      table(out, "Correlation of volatility changes", [{ label: "", get: (i) => r.names[i] }, ...r.names.map((n, j) => ({ label: n, num: true, get: (i) => num(r.volatility_correlation_of_changes[i][j], 3) }))], r.names.map((_, i) => i));
      keyTable(out, "Connectedness (Diebold-Yilmaz, generalised FEVD)", { total: r.connectedness.total, total_ci95: r.connectedness.total_ci95, from_others: r.connectedness.from_others, to_others: r.connectedness.to_others, net: r.connectedness.net });
      lineCard(out, `Lead-lag: ${r.lead_lag.pair.join(" vs ")} (positive lag: first leads)`, `Peak at lag ${r.lead_lag.peak_lag}${r.lead_lag.significant_lags ? "; outside the bootstrap band at " + (r.lead_lag.significant_lags.join(", ") || "no lag") : ""}.`, r.lead_lag.lags, [["Correlation", r.lead_lag.corr], ...(r.lead_lag.band_low ? [["Band low", r.lead_lag.band_low], ["Band high", r.lead_lag.band_high]] : [])], "lag"); h("p", "hint", out, r.reading);
    } else if (view === "static") {
      const lv = r.result.levels, names = Object.keys(lv);
      table(out, "Worst full-revaluation hedge error by shock size", [{ label: "Hedge", get: (n) => n.replace(/_/g, " ") }, ...r.result.shocks.map((s, i) => ({ label: `shock ${num(s, 4)}`, num: true, get: (n) => num(lv[n].errors[i], 6) })), { label: "order", num: true, get: (n) => num(lv[n].order, 2) }, { label: "cond.", num: true, get: (n) => num(lv[n].condition, 1) }], names, r.reading);
    } else if (view === "dynamic") {
      const lv = r.levels, names = Object.keys(lv);
      table(out, "Hedging error (units of the option's initial price)", [{ label: "Hedge", get: (n) => n.replace(/_/g, " ") }, { label: "Mean", num: true, get: (n) => num(lv[n].mean, 4) }, { label: "Std", num: true, get: (n) => num(lv[n].std, 4) }, { label: "5%", num: true, get: (n) => num(lv[n].q05, 4) }, { label: "95%", num: true, get: (n) => num(lv[n].q95, 4) }, { label: "Worst", num: true, get: (n) => num(lv[n].worst, 4) }, { label: "Cost paid", num: true, get: (n) => num(lv[n].cost_mean, 4) }], names, r.reading);
      const e = r.hist[names[0]].edges, mid = e.slice(0, -1).map((x, i) => 0.5 * (x + e[i + 1]));
      lineCard(out, "Distribution of the hedging error", "Histogram counts by hedge (errors beyond +-0.8 are clipped into the end bins).", mid, names.map((n) => [n.replace(/_/g, " "), r.hist[n].counts]), "error / option price");
    } else if (view === "costs") {
      table(out, "Hedging an option with proportional costs", [{ label: "Rule", get: (x) => x.strategy }, { label: "Mean P&L", num: true, get: (x) => num(x.mean, 4) }, { label: "Std", num: true, get: (x) => num(x.std, 4) }, { label: "Cost paid", num: true, get: (x) => num(x.cost, 4) }, { label: "Trades", num: true, get: (x) => num(x.trades, 1) }], r.rows, `Black-Scholes price ${num(r.bs_price, 4)}; Leland number ${num(r.leland_number, 3)}; Leland price ${num(r.leland_price, 4)}. ${r.reading}`);
      lineCard(out, "Whalley-Wilmott no-trade band (half-width around the delta)", "The band the hedger leaves alone.", r.band.spot, [["Delta", r.band.delta], ["Upper", r.band.delta.map((d, i) => d + r.band.half_width[i])], ["Lower", r.band.delta.map((d, i) => d - r.band.half_width[i])]], "spot");
    } else if (view === "rl") {
      const x = r.result; table(out, "Policies on continuous paths (per unit of the premium)", [{ label: "Rule", get: (n) => n.replace(/_/g, " ") }, { label: "Mean", num: true, get: (n) => num(x.rules[n].mean, 4) }, { label: "Std", num: true, get: (n) => num(x.rules[n].std, 4) }, { label: "Certainty equivalent", num: true, get: (n) => num(x.rules[n].certainty_equivalent, 4) }, { label: "Cost", num: true, get: (n) => num(x.rules[n].cost, 4) }], Object.keys(x.rules));
      keyTable(out, "Learner against the exact optimum of the same MDP", { value_dp: x.value_dp, value_q_learning: x.value_q_learning, value_error: x.value_error, policy_agreement_all_states: x.policy_agreement_all_states, grid: x.grid, q_updates: x.q_updates }); h("p", "hint", out, r.reading);
    } else if (view === "deep") {
      if (r.benchmark_policy) { const b = h("div", "banner", out, `Benchmark policy ${r.benchmark_policy.policy} (${r.benchmark_policy.tier}): ${r.validation_status}. ${r.benchmark_label || ""}`); b.dataset.role = "ovl-benchmark-policy"; b.dataset.status = r.validation_status; }
      table(out, "Rules on common test paths", [{ label: "Rule", get: (n) => n }, { label: "Mean", num: true, get: (n) => num(r.rows[n].mean, 4) }, { label: "Std", num: true, get: (n) => num(r.rows[n].std, 4) }, { label: "Certainty equivalent", num: true, get: (n) => num(r.rows[n].certainty_equivalent, 4) }, { label: "Cost", num: true, get: (n) => num(r.rows[n].cost, 4) }], Object.keys(r.rows), r.reading);
      lineCard(out, "Training: certainty equivalent per iteration", "Fresh paths each iteration.", r.training_curve.map((_, i) => i), [["Certainty equivalent", r.training_curve]], "iteration");
    } else if (view === "stability") {
      const x = r.result, names = x.param_names;
      table(out, `Calibration of ${x.model}: truth, fit and bootstrap`, [{ label: "Parameter", get: (n) => n }, { label: "True", num: true, get: (n) => num(x.true_params[n], 5) }, { label: "Fitted", num: true, get: (n) => num(x.base.params[n], 5) }, { label: "Std. error (LS)", num: true, get: (n) => num(x.base.std_errors[n], 5) },
        { label: "Bootstrap sd", num: true, get: (n) => num(x.bootstrap && x.bootstrap.sd[n], 5) }, { label: "CV", num: true, get: (n) => num(x.bootstrap && x.bootstrap.cv[n], 3) }], names, x.description);
      keyTable(out, "Conditioning and extrapolation", { condition: x.reading.condition, ill_conditioned: x.reading.ill_conditioned, at_bounds: x.reading.at_bounds, noise_sd: x.noise, extrapolated_price: x.bootstrap && x.bootstrap.extrapolated_price, multi_start: x.multi_start });
    } else if (view === "disagreement") {
      const x = r.result; table(out, `${x.product}: price under each calibrated model`, [{ label: "Model", get: (n) => n }, { label: "Price", num: true, get: (n) => num(x.prices[n], 5) }, { label: "s.e.", num: true, get: (n) => num(x.se[n], 5) }, { label: "Fit error (vol)", num: true, get: (n) => num(x.fit_error[n], 4) }], Object.keys(x.prices));
      keyTable(out, "Model risk", { range: x.range, reserve_half_range: x.reserve_half_range, range_share_of_black_scholes: x.range_share_of_bs, vanilla_range_share_same_models: x.vanilla_range_share, excess_over_vanilla: x.excess_over_vanilla, black_scholes_price: x.bs_price, mc_standard_error_of_range: x.mc_se_of_range, range_over_mc_standard_error: x.range_over_mc_se, range_distinguishable_from_mc_noise: x.range_distinguishable_from_mc_noise });
    } else if (view === "scenarios") {
      const x = r.result; table(out, `P&L (spot shock down, volatility shock across; ${x.rule.replace("_", " ")}; no rate shock)`, [{ label: "Spot", num: true, get: (i) => num(x.spot_shocks[i], 3) }, ...x.vol_shocks.map((v, j) => ({ label: `vol ${v >= 0 ? "+" : ""}${num(v, 3)}`, num: true, get: (i) => num(x.spot_vol[i][j], 2) }))], x.spot_shocks.map((_, i) => i), `Book value ${num(x.base_value, 3)}; worst cell ${num(x.worst, 2)}; best ${num(x.best, 2)}. ${x.description}`);
      if (x.monte_carlo) { const m = x.monte_carlo; table(out, `Joint Monte Carlo over ${num(m.horizon_days, 0)} days: loss measures (positive = loss)`, [{ label: "Method", get: (n) => n[0] }, { label: "VaR 95%", num: true, get: (n) => num(n[1].p95.var, 2) }, { label: "ES 95%", num: true, get: (n) => num(n[1].p95.es, 2) }, { label: "VaR 99%", num: true, get: (n) => num(n[1].p99.var, 2) }, { label: "ES 99%", num: true, get: (n) => num(n[1].p99.es, 2) }],
        [["Full revaluation", m.full_revaluation], ["Delta-gamma-vega-rho-theta", m.taylor_gamma], ["Delta-normal (linear)", m.delta_normal]], m.label); }
    } else if (view === "mot") {
      keyTable(out, `Model-independent bounds on E[${r.payoff}]`, { lower: r.lower, upper: r.upper, independent_increment_model_value: r.independent_increment_model_value, dual_value_lower: r.lower_dual, dual_value_upper: r.upper_dual, largest_dual_violation: r.dual_violation, relaxed_solve: r.relaxed, feasibility_slack: r.feasibility_slack, identity_check: r.identity_check, nodes: r.n });
      lineCard(out, "The two marginals (discretised)", "Masses on the common grid of S / F.", r.marginals.x, [["First date", r.marginals.mu1], ["Second date", r.marginals.mu2]], "S / F"); h("p", "hint", out, r.reading);
    } else if (view === "attribution") {
      const c = r.result.components; barCard(out, `One-step P&L: actual ${num(r.result.actual, 5)}, unexplained ${num(r.result.unexplained, 5)} (${num(100 * r.result.residual_share, 2)}% of the components)`, "Taylor attribution; the residual is not forced to zero.", [...Object.keys(c), "unexplained"], [...Object.values(c), r.result.unexplained]); h("p", "hint", out, r.reading);
    } else if (view === "attribution_path") {
      const t = r.totals; barCard(out, `Daily-hedged book, summed over ${r.daily.length} days: actual ${num(t.actual, 4)}, unexplained ${num(t.unexplained, 4)} (${num(100 * r.residual_share, 2)}%)`, "Sum of the daily attributions.", Object.keys(t).filter((k) => k !== "actual"), Object.keys(t).filter((k) => k !== "actual").map((k) => t[k]));
      lineCard(out, "Daily actual P&L and unexplained residual", "", r.daily.map((d) => d.day), [["Actual", r.daily.map((d) => d.actual)], ["Unexplained", r.daily.map((d) => d.unexplained)]], "Day");
    } else if (view === "validation") {
      const x = r.result, b = h("div", "banner " + (x.failed ? "err" : "ok"), out, `${x.passed} of ${x.n} checks passed${x.failed ? `; ${x.failed} FAILED` : ""} in ${num(x.seconds, 1)} s`); b.dataset.role = "ovl-verdict";
      table(out, "Checks", [{ label: "Group", get: (c) => c.group }, { label: "Check", get: (c) => c.name.replace(/_/g, " ") }, { label: "Value", num: true, get: (c) => num(c.value, 6) }, { label: "Reference", num: true, get: (c) => num(c.reference, 6) }, { label: "Passed", get: (c) => (c.passed ? "yes" : "NO") }, { label: "Note", get: (c) => c.note || "" }], x.checks);
    } else keyTable(out, "Result", r);
    for (const n of r.notes || []) h("p", "hint", out, n);
  }
})();
