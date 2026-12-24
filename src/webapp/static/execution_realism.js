/* Execution and backtesting realism card (MASTER_SPEC section 19). Mounted on the ML Strategy Explorer page by strategy.js (``Q.executionRealism(root)``), the page that shows what a strategy earned after costs.

   Every number comes from /api/execsim/* (src/execution_sim/*.py through src/webapp/execution_api.py). The first tab is the one that matters most: it says which fill convention a study used, which of its
   frictions are SIMULATED assumptions and which are calibrated or read from data, and it refuses to call a same-close fill realistic. The other tabs check the platform's own accounting and engines against
   closed forms, run Monte-Carlo studies in a simulated limit order book (queue position, latency, partial fills), the Almgren-Chriss / Obizhaeva-Wang / Kyle impact models, an implementation shortfall that
   adds up exactly, exchange rules, settlement and participation limits. Everything simulated is labelled SIMULATED; nothing here is calibrated to a market or a claim of alpha. */
(() => {
  "use strict";
  const Q = window.QL, { h, api } = Q, C = Q.C;
  const num = (v, d = 3) => (v === null || v === undefined || !isFinite(v) ? "n/a" : Q.num(v, d));
  const ci = (o, d = 3) => (o && o.lower !== null && o.lower !== undefined ? `${num(o.mean, d)} [${num(o.lower, d)}, ${num(o.upper, d)}]` : o ? num(o.mean, d) : "n/a");
  const SRC = [["declared", "Declare a study's assumptions"], ["vectorized", "The platform's vectorised backtest (lag, linear cost)"], ["adapter", "The realistic adapter of the ML pipeline"], ["event_engine", "The event-driven engine"]];
  const STATUS = [["not_modelled", "Not modelled"], ["assumed", "Assumed (simulated)"], ["data", "From data"], ["calibrated", "Calibrated"]];
  // field: [key, label, kind, default, options|null, help]
  const TABS = {
    audit: { label: "Assumption audit", path: "audit", fields: [] },
    scenario: { label: "Benchmark scenarios", path: "scenario", fields: [] },
    book: { label: "Order book: queue and latency", path: "book", fields: [["study", "Study", "select", "passive", [["passive", "Passive limit order: fill probability and queue"], ["market", "Market order: cost and latency"], ["latency", "Cost dispersion across latencies"], ["queue", "Queue-position estimators vs the exact queue"], ["parent", "A parent order sliced in time: shortfall"]], ""],
      ["n_rep", "Replications", "number", "100", null, "Each is one simulated book"], ["size", "Order size (units)", "number", "1", null, ""], ["horizon", "Horizon before cancel", "number", "20", null, "Simulation time units (about 12 book events per unit)"], ["latency_data", "Data latency", "number", "0", null, "You see the book this long ago"],
      ["latency_submit", "Submit latency", "number", "0", null, "The order reaches the venue this long after the decision"], ["latency_cancel", "Cancel latency", "number", "0", null, ""], ["latency_jitter", "Latency jitter (mean)", "number", "0", null, ""], ["quantity", "Parent quantity (parent study)", "number", "60", null, ""],
      ["n_slices", "Child orders (parent study)", "number", "6", null, ""], ["interval", "Interval between children", "number", "5", null, ""], ["seed", "Seed", "number", "0", null, ""]] },
    impact: { label: "Market impact", path: "impact", fields: [["model", "Model", "select", "ac", [["ac", "Almgren-Chriss (exact discrete, temporary + permanent)"], ["ow", "Obizhaeva-Wang (transient impact, resilience)"], ["kyle", "Kyle's lambda (simulated equilibrium)"], ["sqrt", "Square-root law"]], ""],
      ["X", "Shares", "number", "100000", null, ""], ["T", "Horizon T", "number", "5", null, ""], ["N", "Steps N", "number", "20", null, ""], ["sigma", "Volatility (price per sqrt time)", "number", "0.3", null, ""], ["gamma", "Permanent impact gamma", "number", "0.00000025", null, "Price per share sold"],
      ["eta", "Temporary impact eta", "number", "0.0000025", null, "Price per share per unit trading rate"], ["eps", "Fixed cost eps (half spread)", "number", "0.0625", null, ""], ["lam", "Risk aversion lambda", "number", "0.000001", null, ""], ["n_paths", "Simulated paths", "number", "20000", null, ""],
      ["q", "OW depth q", "number", "1000000", null, ""], ["rho", "OW resilience rho", "number", "5", null, ""], ["seed", "Seed", "number", "0", null, ""]] },
    shortfall: { label: "Execution quality", path: "shortfall", fields: [["mode", "Of", "select", "fills", [["fills", "Fills I supply"], ["simulate", "A simulated parent order in the book"]], ""], ["side", "Side", "select", "1", [["1", "Buy"], ["-1", "Sell"]], ""],
      ["quantity", "Intended quantity", "number", "100", null, ""], ["decision_price", "Decision price", "number", "100", null, ""], ["arrival_price", "Arrival price", "number", "100.10", null, "The mid when the order reached the market"], ["end_price", "End price", "number", "101", null, ""],
      ["fees", "Fees", "number", "2", null, ""], ["fills", "Fills: JSON [{\"size\", \"price\", \"mid\"}]", "area", "[{\"size\": 40, \"price\": 100.30, \"mid\": 100.25}, {\"size\": 30, \"price\": 100.60, \"mid\": 100.50}]", null, "The mid just before each fill"],
      ["n_rep", "Replications (simulated)", "number", "30", null, ""], ["n_slices", "Child orders (simulated)", "number", "6", null, ""], ["seed", "Seed", "number", "0", null, ""]] },
    rules: { label: "Exchange rules and settlement", path: "rules", fields: [["template", "Rules", "select", "us_equity_base", [["us_equity_base", "US equity (base ticks; the rest illustrative)"], ["tick_0_05_lot_100", "Generic: 0.05 tick, lots of 100, shorts banned"], ["crypto_perp", "Generic perpetual"]], ""],
      ["side", "Side", "select", "1", [["1", "Buy"], ["-1", "Sell"]], ""], ["quantity", "Quantity", "number", "10", null, ""], ["price", "Limit price", "number", "10.234", null, ""], ["ref_price", "Reference price", "number", "10", null, "For the band"], ["ts", "Time (UTC)", "text", "2024-07-05 15:00", null, ""],
      ["asset_class", "Settlement: asset class", "select", "us_equity", [["us_equity", "US equity"], ["us_treasury", "US Treasury"], ["fx_spot", "FX spot"], ["futures", "Futures"], ["crypto", "Crypto"]], ""], ["trade_date", "Trade date", "text", "2024-07-03", null, ""]] },
    participation: { label: "Participation and volume limits", path: "participation", fields: [["quantity", "Parent quantity", "number", "1000", null, ""], ["volumes", "Interval volumes (comma separated)", "text", "500, 800, 1200, 300", null, ""], ["rate", "Participation rate", "number", "0.1", null, ""],
      ["lot", "Lot", "number", "10", null, ""], ["share", "Rate of", "select", "total", [["total", "Total volume (including ours)"], ["others", "Others' volume"]], ""], ["basis", "Volume used", "select", "concurrent", [["concurrent", "Concurrent (as it prints)"], ["prior", "Previous interval"]], ""],
      ["max_adv_share", "Session limit (share of ADV, blank = none)", "number", "", null, ""], ["adv", "ADV (with the limit)", "number", "", null, ""]] },
  };
  const ORDER = ["audit", "scenario", "book", "impact", "shortfall", "rules", "participation"];
  const S = { tab: "audit", cat: null, catError: "", results: {}, errors: {}, vals: {}, scen: "engine_equivalence", sc: {}, lastReq: {}, lastPath: {} };

  Q.executionRealism = (root) => {
    const host = root;
    if (!host || host.querySelector("[data-role=exec-card]")) return;
    const card = h("div", "card", host); card.dataset.role = "exec-card"; card.style.marginTop = "20px";
    h("h3", "", card, "Execution and backtesting realism");
    h("p", "note", card, "Which fill convention a study used and which of its frictions are SIMULATED assumptions rather than calibrated, checks of the platform's accounting and engines against closed forms, and simulated studies of queue position, latency, impact and execution quality. "
      + "A same-close fill is an optimistic assumption and is never presented as realistic. Everything simulated is labelled; nothing here is calibrated to a market or a claim of alpha.");
    const tabs = h("div", "tabsmall", card); tabs.setAttribute("role", "tablist"); tabs.setAttribute("aria-label", "Execution realism views");
    const body = h("div", "stack", card); body.dataset.role = "exec-body";
    const draw = () => {
      tabs.replaceChildren();
      for (const k of ORDER) { const b = h("button", "", tabs, TABS[k].label); b.type = "button"; b.dataset.tab = k; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", String(S.tab === k)); b.addEventListener("click", () => { S.tab = k; draw(); }); }
      body.replaceChildren();
      if (S.catError) { h("div", "banner err", body, S.catError).dataset.role = "exec-error"; return; }
      if (!S.cat) { h("p", "hint", body, "Loading the execution tools…"); return; }
      form(body, draw);
      const res = h("div", "stack", body); res.dataset.role = "exec-results"; res.setAttribute("aria-live", "polite");
      if (S.errors[S.tab]) h("div", "banner err", res, S.errors[S.tab]).dataset.role = "exec-error";
      else if (S.results[S.tab]) { SHOW[S.tab](res, S.results[S.tab]); portfolioHandoff(res); }
      else h("p", "hint", res, "Nothing run yet: set the inputs and press Run.");
    };
    if (!S.cat && !S.catError) api("/api/execsim/catalog").then((c) => { S.cat = c; draw(); }, (e) => { S.catError = "The execution-realism service is not available: " + e.message + " (restart the app if it was just updated)"; draw(); });
    draw();
  };

  /* Hand-off to the Portfolio Construction Lab (constrained allocation): execution assumptions the last run used, as portfolio constraints. Participation: the session limit (share of ADV) is the largest trade as a share
     of one day's volume. Short carry: the borrow fee is the borrow cost. Margin liquidation: a leverage L is a margin rate 1/L against the whole capital. Assumptions, not results; the provenance is the study's own label. */
  function portfolioHandoff(parent) {
    if (!Q.handoffRow) return;
    const tab = S.tab, req = S.lastReq[tab], r = S.results[tab]; if (!req || !r) return;
    const param = (name) => { const p = (req.params || {})[name]; if (p !== undefined) return p; const spec = ((S.cat.scenarios || {})[req.name] || {})[name]; return spec ? Number(spec.default) : undefined; };
    let fields = null, what = "";
    if (tab === "participation" && typeof req.max_adv_share === "number") { fields = { use_liquidity: true, max_participation: req.max_adv_share }; what = `session limit ${req.max_adv_share} of ADV as the largest trade share`; }
    else if (tab === "scenario" && req.name === "short_carry" && typeof param("borrow_fee") === "number") { fields = { use_borrow: true, borrow_bps: Math.round(param("borrow_fee") * 1e6) / 100 }; what = `borrow fee ${param("borrow_fee")} a year as ${fields.borrow_bps} bp`; }
    else if (tab === "scenario" && req.name === "margin_liquidation" && typeof param("leverage") === "number" && param("leverage") > 0) { fields = { use_margin: true, margin_rate: Math.round(1e4 / param("leverage")) / 1e4, margin_budget: 1 }; what = `leverage ${param("leverage")} as a margin rate of ${fields.margin_rate} against all capital`; }
    if (!fields) return;
    const box = h("div", "card", parent); box.dataset.role = "exec-handoff"; h("h4", "", box, "Use these limits in portfolio construction");
    Q.handoffRow(box, { id: "exec_to_pfe", label: "Use as constraints in Portfolio construction", build: () => ({ fields, provenance: r.source || "simulated", request: { path: "/api/execsim/" + S.lastPath[tab], body: req }, label: what }) });
    h("p", "hint", box, "Carries " + what + " into the constrained allocation (other constraints are kept as they are). An assumption of this study, not a measured limit of any venue or lender.");
  }

  // ------------------------------------------------------------------------------------------------------------------------ forms
  const val = (tab) => (S.vals[tab] = S.vals[tab] || {});
  function control(parent, tab, f) {
    const [key, label, kind, def, opts, help] = f, v = val(tab); if (!(key in v)) v[key] = def;
    const l = h("label", "f" + (kind === "area" ? " wide" : ""), parent, label); if (help) l.title = help;
    if (kind === "select") { const s = h("select", "", l); s.dataset.key = key; for (const [o, t] of opts) { const op = h("option", "", s, t); op.value = o; if (String(v[key]) === String(o)) op.selected = true; } s.addEventListener("change", () => { v[key] = s.value; if (["study", "model", "mode", "source", "name"].includes(key)) draw0(); }); return; }
    if (kind === "check") { const i = h("input", "", l); i.type = "checkbox"; i.dataset.key = key; i.checked = !!v[key]; i.addEventListener("change", () => { v[key] = i.checked; }); return; }
    if (kind === "area") { const t = h("textarea", "", l); t.dataset.key = key; t.rows = 3; t.value = v[key]; t.addEventListener("input", () => { v[key] = t.value; }); return; }
    const i = h("input", "", l); i.dataset.key = key; i.type = kind === "number" ? "number" : "text"; if (kind === "number") i.step = "any"; i.value = v[key]; i.addEventListener("input", () => { v[key] = i.value; });
  }
  let draw0 = () => {};
  const hidden = (tab, k, v) => {
    if (tab === "book") { const st = v.study || "passive"; if (["horizon"].includes(k)) return !["passive", "queue"].includes(st); if (["quantity", "n_slices", "interval"].includes(k)) return st !== "parent"; if (k === "size") return st === "queue" || st === "parent"; }
    if (tab === "impact") { const m = v.model || "ac"; if (["X", "T", "N", "sigma", "gamma", "eta", "eps", "lam", "n_paths"].includes(k)) return m !== "ac" && !(m === "ow" && ["X", "T"].includes(k)); if (["q", "rho"].includes(k)) return m !== "ow"; }
    if (tab === "shortfall") { const m = v.mode || "fills"; if (["side", "decision_price", "arrival_price", "end_price", "fees", "fills", "quantity"].includes(k)) return m === "simulate" && !["quantity"].includes(k); if (["n_rep", "n_slices"].includes(k)) return m !== "simulate"; }
    return false;
  };
  function form(parent, redraw) {
    draw0 = redraw;
    const t = TABS[S.tab], f = h("div", "stack", parent); f.dataset.role = "exec-form";
    const row = h("div", "params", f), v = val(S.tab);
    if (S.tab === "audit") auditForm(row, v); else if (S.tab === "scenario") scenarioForm(row, v);
    else for (const fd of t.fields) if (!hidden(S.tab, fd[0], v)) control(row, S.tab, fd);
    const run = h("button", "btn primary", f, "Run"); run.type = "button"; run.dataset.role = "exec-run"; const status = h("span", "hint", f, ""); status.dataset.role = "exec-status";
    run.addEventListener("click", async () => {
      S.errors[S.tab] = null; status.textContent = "Computing…"; run.disabled = true;
      try {
        const [path, req, extra] = request(); S.lastReq[S.tab] = req; S.lastPath[S.tab] = path;
        let r = await api("/api/execsim/" + path, req);
        if (r && r.job) { status.textContent = "This is a longer request: running it as a background job…"; r = await Q.waitJob(r.job, (j) => { status.textContent = `${j.message || "running"} (${Math.round(j.elapsed || 0)} s)`; }, 1000); }
        if (extra) r.settlement = await api("/api/execsim/settlement", extra);                                  // the rules tab also asks when the trade would settle
        S.results[S.tab] = r;
      } catch (e) { S.errors[S.tab] = e.message; S.results[S.tab] = null; }
      redraw();
    });
  }
  function auditForm(row, v) {
    control(row, "audit", ["source", "Study to audit", "select", "declared", SRC, "Read the platform's own engines as configured, or declare a study's assumptions"]);
    const src = v.source || "declared";
    if (src === "declared") {
      control(row, "audit", ["fill_convention", "Fill convention", "select", "next_close", S.cat.conventions.map((c) => [c.id, c.label]), "When and at which price a decision becomes a position"]);
      control(row, "audit", ["lag_sessions", "Lag (sessions between decision and fill)", "number", "1", null, "A lag of 0 under a later-fill convention is read as a same-close fill"]);
      const box = h("div", "wide", row); h("h4", "", box, "Frictions: how is each one known?");
      const grid = h("div", "params", box); grid.dataset.role = "exec-components";
      const defaults = { spread: "assumed", fees: "assumed", impact: "assumed", slippage: "assumed", participation: "assumed" };
      for (const c of S.cat.components) control(grid, "audit", ["c_" + c.id, c.label + " (" + c.row + ")", "select", defaults[c.id] || "not_modelled", STATUS, "Needs, to calibrate: " + c.needs]);
      control(row, "audit", ["evidence", "Evidence for the components marked From data or Calibrated, as JSON: {\"source\", \"date\"} for data; {\"sample\", \"date\", \"method\", \"error\"} for calibrated", "area", "", null, "Without meaningful evidence such a component is reported as an ASSUMPTION"]);
      for (const [k, lab] of [["has_shorts", "The book holds shorts"], ["has_leverage", "It uses leverage"], ["has_futures", "It trades futures"], ["has_options", "It trades options"], ["has_perpetuals", "It trades perpetuals"], ["multi_currency", "It holds several currencies"], ["has_dividends_or_splits", "It holds names with dividends or splits"]]) control(row, "audit", ["x_" + k, lab, "check", false, null, ""]);
    } else if (src === "vectorized") { control(row, "audit", ["signal_lag", "Signal lag (sessions)", "number", "1", null, "0 = the decision trades at the close that produced it"]); control(row, "audit", ["cost_bps", "Linear cost (bp one way)", "number", "10", null, ""]); control(row, "audit", ["has_shorts", "The book holds shorts", "check", false, null, ""]); }
    else if (src === "adapter") {
      for (const f of [["convention", "Convention", "select", "next_close", [["next_close", "Next close"], ["next_open", "Next open"], ["same_close_auction", "Same close (auction)"]], ""], ["delay", "Delay (sessions)", "number", "1", null, ""], ["half_spread_bps", "Half spread (bp)", "number", "2", null, ""],
        ["commission_bps", "Commission (bp)", "number", "1", null, ""], ["slippage_bps", "Slippage (bp)", "number", "1", null, ""], ["max_participation", "Participation limit (blank = none)", "number", "0.1", null, ""], ["has_volume", "Volume data available", "check", true, null, ""]]) control(row, "audit", f);
    } else { for (const f of [["fill_policy", "Fill policy", "select", "next_event", [["next_event", "Next event (first data after the decision)"], ["latency", "Latency (the market as then known)"]], ""], ["latency", "Latency (e.g. 0s, 30min, 1D)", "text", "0s", null, "A latency shorter than a bar fills at the decision close"], ["commission_bps", "Commission (bp)", "number", "0", null, ""], ["half_spread_bps", "Fallback spread (bp)", "number", "1", null, ""], ["slippage_bps", "Slippage (bp)", "number", "0", null, ""], ["impact_kind", "Impact", "select", "none", [["none", "None"], ["sqrt", "Square root"], ["linear", "Linear"]], ""], ["max_participation_engine", "Participation limit (blank = none)", "number", "", null, ""]]) control(row, "audit", f); }
    control(row, "audit", ["data_status", "Data status (e.g. synthetic)", "text", "", null, ""]);
  }
  function scenarioForm(row, v) {
    const names = Object.keys(S.cat.scenarios);
    control(row, "scenario", ["name", "Scenario", "select", S.scen, names.map((n) => [n, n.replace(/_/g, " ")]), ""]);
    S.scen = v.name || S.scen;
    for (const [p, spec] of Object.entries(S.cat.scenarios[S.scen] || {})) {
      const f = [`p_${S.scen}_${p}`, p.replace(/_/g, " "), spec.type === "choice" ? "select" : "number", String(spec.default), spec.type === "choice" ? spec.range.map((o) => [String(o), String(o)]) : null, spec.type === "choice" ? "" : `between ${spec.range[0]} and ${spec.range[1]}`];
      control(row, "scenario", f);
    }
  }
  function request() {
    const v = val(S.tab), t = TABS[S.tab];
    const numv = (k) => { const n = Number(v[k]); if (v[k] === "" || !isFinite(n)) throw new Error(`${k.replace(/^[a-z]_/, "")} must be a number`); return n; };
    if (S.tab === "audit") {
      const src = v.source || "declared", body = { source: src };
      if (v.data_status) body.data_status = v.data_status;
      if (src === "declared") {
        body.fill_convention = v.fill_convention || "next_close"; body.lag_sessions = numv("lag_sessions");
        let ev = null; if (String(v.evidence || "").trim()) { try { ev = JSON.parse(v.evidence); } catch (e) { throw new Error("evidence is not valid JSON"); } }
        body.components = S.cat.components.map((c) => ({ component: c.id, status: v["c_" + c.id] || "not_modelled" })).filter((c) => c.status !== "not_modelled").map((c) => (ev && ["data", "calibrated"].includes(c.status) ? { ...c, evidence: ev } : c));
        body.context = {}; for (const k of Object.keys(S.cat.required.context)) body.context[k] = !!v["x_" + k];
      } else if (src === "vectorized") { body.signal_lag = numv("signal_lag"); body.cost_bps = numv("cost_bps"); body.has_shorts = !!v.has_shorts; }
      else if (src === "adapter") { for (const k of ["delay", "half_spread_bps", "commission_bps", "slippage_bps"]) body[k] = numv(k); body.convention = v.convention || "next_close"; body.has_volume = v.has_volume !== false; if (String(v.max_participation ?? "0.1") !== "") body.max_participation = numv("max_participation"); else body.max_participation = null; }
      else { for (const k of ["commission_bps", "half_spread_bps", "slippage_bps"]) body[k] = numv(k); body.fill_policy = v.fill_policy || "next_event"; body.latency = String(v.latency || "0s"); body.impact_kind = v.impact_kind || "none"; if (String(v.max_participation_engine ?? "") !== "") body.max_participation_engine = numv("max_participation_engine"); }
      return ["audit", body];
    }
    if (S.tab === "scenario") {
      const params = {}; for (const [p, spec] of Object.entries(S.cat.scenarios[S.scen] || {})) { const raw = v[`p_${S.scen}_${p}`]; if (raw === undefined || raw === "") continue; params[p] = spec.type === "choice" ? (typeof spec.range[0] === "number" ? Number(raw) : raw) : numv(`p_${S.scen}_${p}`); }
      return ["scenario", { name: S.scen, params }];
    }
    if (S.tab === "rules") {
      const o = { side: Number(v.side), quantity: numv("quantity"), price: numv("price"), ref_price: numv("ref_price"), order_type: "limit" }; if (v.ts) o.ts = v.ts;
      return ["rules", { template: v.template, order: o, round: { price: numv("price"), direction: Number(v.side) === 1 ? "down" : "up" } }, { asset_class: v.asset_class, trade_date: v.trade_date }];
    }
    if (S.tab === "participation") {
      const vols = String(v.volumes).split(/[\s,;]+/).filter(Boolean).map(Number); if (!vols.length || vols.some((x) => !isFinite(x))) throw new Error("volumes must be numbers");
      const body = { quantity: numv("quantity"), volumes: vols, rate: numv("rate"), lot: numv("lot"), share: v.share, basis: v.basis };
      if (String(v.max_adv_share ?? "") !== "") { body.max_adv_share = numv("max_adv_share"); body.adv = numv("adv"); }
      return ["participation", body];
    }
    const body = {};
    for (const [key, , kind] of t.fields) {
      if (hidden(S.tab, key, v)) continue; const x = v[key]; if (x === "" || x === undefined) continue;
      if (key === "fills") { try { body.fills = JSON.parse(x); } catch (e) { throw new Error("fills is not valid JSON"); } continue; }
      if (kind === "number" || key === "side") { const n = Number(x); if (!isFinite(n)) throw new Error(`${key} must be a number`); body[key] = n; continue; }
      body[key] = x;
    }
    if (S.tab === "book" && body.study === "latency") body.latencies = [0, 5, 20, 60];
    return [t.path, body];
  }

  // ------------------------------------------------------------------------------------------------------------------------ results
  function provenance(out, r, text) {
    out.dataset.originClass = r.source === "simulated" ? "synthetic_simulation" : r.source === "user_file" ? "user_supplied" : "numerical";      // platform: the platform's own components run at the stated configuration (no stored data)
    const label = { simulated: "SIMULATED: a generated path or the simulated book, with assumed parameters; not a market", platform: "The platform's own components, read as configured", user_file: "Numbers you typed" }[r.source] || r.source;
    const p = h("p", "note", out, `${label}.${text ? " " + text : ""}`); p.dataset.role = "exec-source"; p.dataset.source = r.source;
    for (const w of r.warnings || []) { const b = h("div", "banner", out, w); b.dataset.role = "exec-warning"; }
  }
  const foot = (out, r) => { for (const n of r.notes || []) h("p", "hint", out, n); };
  const tbl = (out, cols, rows) => Q.simpleTable(out, cols.map(([label, get, isnum]) => ({ label, num: !!isnum, get })), rows);
  function showAudit(out, r) {
    provenance(out, r);
    const b = h("div", "banner " + (r.claim_level === "optimistic" ? "err" : r.claim_level === "simplified" ? "warn" : "ok"), out, `${r.label}. ${r.statement}`); b.dataset.role = "exec-verdict"; b.dataset.level = r.claim_level;
    h("p", "hint", out, r.refused_as_realistic ? "This study may NOT be presented as realistic." : "A realism claim is allowed, qualified by the assumptions below.");
    if (r.missing_required.length) h("p", "", out, "Required frictions that are absent: " + r.missing_required.join(", "));
    const c = h("div", "card", out); c.dataset.role = "exec-components-table"; h("h4", "", c, "Every friction: how it is known");
    tbl(c, [["Row", (x) => x.row], ["Component", (x) => x.label], ["Status", (x) => x.status.replace("_", " ")], ["Value", (x) => (x.value === null || x.value === undefined ? "" : String(x.value))], ["To calibrate it you need", (x) => x.needs_for_calibration]], r.components);
    const s = h("div", "card", out); s.dataset.role = "exec-simulated"; h("h4", "", s, "Simulated assumptions (not calibrated)"); const ul = h("ul", "", s); for (const x of r.simulated_assumptions) h("li", "", ul, x);
    if (r.plan_preview) { const p = h("div", "card", out); p.dataset.role = "exec-plan"; h("h4", "", p, "The ExecutionPlan this study would carry"); h("p", "hint", p, r.plan_preview.error ? r.plan_preview.error : `fill_convention = ${r.plan_preview.fill_convention}; ${r.plan_preview.simulated_assumptions.length} simulated assumptions listed.`); }
    foot(out, r);
  }
  function showScenario(out, r) {
    provenance(out, r, `${r.row}. Reuses: ${r.reuses.join("; ")}.`);
    h("div", "banner " + (r.ok ? "ok" : "err"), out, r.ok ? "Every check passed." : "At least one check FAILED.").dataset.role = "exec-ok";
    const c = h("div", "card", out); c.dataset.role = "exec-checks"; h("h4", "", c, r.name.replace(/_/g, " "));
    tbl(c, [["Check", (x) => x.name], ["Expected (closed form)", (x) => num(x.expected, 6), true], ["Observed (platform)", (x) => num(x.observed, 6), true], ["|difference|", (x) => x.abs_error.toExponential(1), true], ["Tolerance", (x) => String(x.tolerance), true], ["", (x) => (x.ok ? "ok" : "FAIL")]], r.checks);
    const a = h("div", "card", out); h("h4", "", a, "Assumptions of this scenario"); const ul = h("ul", "", a); for (const x of r.assumptions) h("li", "", ul, x);
    foot(out, r);
  }
  function showBook(out, r) {
    provenance(out, r);
    const x = r.result, c = h("div", "card", out); c.dataset.role = "exec-book"; h("h4", "", c, r.study);
    h("p", "hint", c, x.label || "SIMULATED");
    if (r.study === "passive") tbl(c, [["Quantity", (a) => a[0]], ["Value [95% interval]", (a) => a[1], false]], [["Fill probability", ci({ mean: x.fill_probability.p, lower: x.fill_probability.lower, upper: x.fill_probability.upper }, 3)], ["Full-fill probability", ci({ mean: x.full_fill_probability.p, lower: x.full_fill_probability.lower, upper: x.full_fill_probability.upper }, 3)],
      ["Time to first fill", ci(x.time_to_first_fill, 2)], ["Queue ahead on arrival", ci(x.queue_ahead_on_arrival, 2)], ["Mid after the fill minus fill price (ticks)", ci(x.mid_after_minus_fill_price_ticks, 3)]]);
    else if (r.study === "market") tbl(c, [["Quantity (ticks per share)", (a) => a[0]], ["Value [95% interval]", (a) => a[1]]], [["Cost against the arrival mid", ci(x.cost_vs_arrival_mid_ticks)], ["Cost against the mid the strategy saw", ci(x.cost_vs_seen_mid_ticks)], ["Market move before the order arrived", ci(x.market_move_before_arrival_ticks)], ["Paid at the book (spread + levels walked)", ci(x.paid_at_the_book_ticks)], ["Share not fully filled", num(x.share_not_fully_filled, 3)]]);
    else if (r.study === "latency") {
      tbl(c, [["Latency", (a) => String(a.latency), true], ["Mean cost (ticks)", (a) => ci(a.mean_cost_vs_arrival), true], ["Std of cost", (a) => num(a.std_cost_vs_arrival, 3), true], ["Market move before arrival", (a) => ci(a.market_move_before_arrival), true]], x.sweep);
      Q.chartCard(out, "Dispersion of the cost against latency", "The standard deviation of a market order's cost grows with latency; its mean stays about the cost of crossing (the simulated mid has no drift).", { draw: (b) => C.hbars(b, { rows: x.sweep.map((s) => ({ label: `latency ${s.latency}`, value: s.std_cost_vs_arrival })), format: (v) => num(v, 3) }), table: (b) => Q.simpleTable(b, [{ label: "Latency", get: (s) => String(s.latency) }, { label: "Std of cost", num: true, get: (s) => num(s.std_cost_vs_arrival, 3) }], x.sweep) });
    } else if (r.study === "queue") {
      tbl(c, [["Assumption about cancellations", (a) => a[0]], ["Bias: estimate minus truth [95%]", (a) => a[1]], ["RMSE", (a) => a[2]]], Object.entries(x.bias_estimate_minus_truth).map(([k, m]) => [k.replace("_", " "), ci(m, 3), num(m.rmse, 3)]));
      h("p", "hint", c, `${x.n_used} of ${x.n_rep} runs kept the order unfilled at the same price until the end. Pro-rata is unbiased under uniform cancellation; all-ahead is optimistic, all-behind conservative.`);
    } else {
      tbl(c, [["Part of the shortfall (tick-units)", (a) => a[0]], ["Mean [95%]", (a) => a[1]]], [["Total", ci(x.total_ticks, 2)], ...Object.entries(x.parts_ticks).map(([k, m]) => [k.replace("_", " "), ci(m, 2)])]);
      h("p", "hint", c, `Largest gap between the total and the sum of its parts: ${x.max_identity_gap.toExponential(1)}. ${r.result.units || ""}`);
    }
    foot(out, r);
  }
  function showImpact(out, r) {
    provenance(out, r);
    if (r.model === "ac") {
      const o = r.schedules.optimal, w = r.schedules.twap, xs = o.holdings.map((_, i) => i);
      Q.chartCard(out, "Holdings: optimal schedule against TWAP", "Shares still to sell after each step (Almgren-Chriss, exact discrete solution; a larger risk aversion front-loads).", { wide: true,
        draw: (b) => C.line(b, { xs, xFormat: (v) => String(Math.round(v)), series: [{ name: "Optimal", color: Q.css("--s1") || "#2a6fdb", values: o.holdings }, { name: "TWAP", color: Q.css("--s2") || "#d98a1c", values: w.holdings }], yFormat: (v) => num(v, 0) }),
        table: (b) => Q.simpleTable(b, [{ label: "Step", get: (i) => String(i) }, { label: "Optimal", num: true, get: (i) => num(o.holdings[i], 0) }, { label: "TWAP", num: true, get: (i) => num(w.holdings[i], 0) }], xs) });
      const c = h("div", "card", out); c.dataset.role = "exec-ac"; h("h4", "", c, "Expected cost and its split (price x shares)");
      tbl(c, [["Schedule", (a) => a[0]], ["Permanent", (a) => a[1], true], ["Temporary: fixed", (a) => a[2], true], ["Temporary: linear", (a) => a[3], true], ["Expected cost", (a) => a[4], true], ["Std", (a) => a[5], true], ["Simulated mean (z)", (a) => a[6], true]],
        [["optimal", o], ["twap", w]].map(([n, s]) => [n, num(s.exact.permanent, 1), num(s.exact.temporary_fixed, 1), num(s.exact.temporary_linear, 1), num(s.exact.expected_cost, 1), num(s.exact.std, 0), `${num(s.simulated_mean, 1)} (z = ${num(s.z, 2)})`]));
      h("p", "hint", c, `The closed-form schedule equals an independent linear solve to ${r.closed_form_vs_linear_solve_max_gap.toExponential(1)} of the shares; the simulated mean of each schedule is within its standard error of the formula (z above); the pathwise identity gap is ${o.pathwise_identity_gap.toExponential(1)}.`);
    } else if (r.model === "ow") {
      const c = h("div", "card", out); c.dataset.role = "exec-ow"; h("h4", "", c, "Obizhaeva-Wang block book: cost of buying");
      tbl(c, [["Program", (a) => a[0]], ["Cost (price x shares)", (a) => a[1], true]], [["Optimal (block at the start and end, constant rate between)", num(r.cost, 1)], ["Continuous-time closed form", num(r.continuous.cost, 1)], ["Even slices", num(r.cost_even_slices, 1)], ["One block", num(r.cost_single_block, 1)]]);
      Q.chartCard(out, "Optimal shares by date", "Blocks at both ends and a constant rate in between.", { draw: (b) => C.line(b, { xs: r.times, xFormat: (v) => num(v, 2), series: [{ name: "Shares", color: Q.css("--s1") || "#2a6fdb", values: r.optimal_shares }] }), table: (b) => Q.simpleTable(b, [{ label: "Date", num: true, get: (i) => num(r.times[i], 3) }, { label: "Shares", num: true, get: (i) => num(r.optimal_shares[i], 1) }], r.times.map((_, i) => i)) });
    } else if (r.model === "kyle") {
      const c = h("div", "card", out); c.dataset.role = "exec-kyle"; h("h4", "", c, "Kyle (1985) one-period equilibrium, simulated");
      tbl(c, [["Quantity", (a) => a[0]], ["Value", (a) => a[1], true]], [["lambda = sigma_v / (2 sigma_u)", num(r.lambda, 4)], ["Regression slope of value on order flow", `${num(r.slope, 4)} (se ${num(r.se, 4)})`], ["Insider profit, simulated", num(r.insider_profit, 4)], ["Insider profit, theory", num(r.insider_profit_theory, 4)]]);
    } else h("div", "banner", out, `Square-root impact: ${num(r.impact_bps, 2)} basis points of price.`).dataset.role = "exec-sqrt";
    for (const a of (r.assumptions || [])) h("p", "hint", out, a);
    foot(out, r);
  }
  function showShortfall(out, r) {
    if (r.kind === "execsim_shortfall" && r.result) return showBook(out, { ...r, study: "parent" });
    provenance(out, r);
    h("div", "banner " + (Math.abs(r.gap) < 1e-6 ? "ok" : "err"), out, `Total shortfall ${num(r.total, 4)} (a positive number is a cost). The five parts add up to ${num(r.sum_of_parts, 4)}; the gap is ${r.gap.toExponential(1)}.`).dataset.role = "exec-sf-total";
    Q.chartCard(out, "Where the shortfall came from", "Delay (decision to arrival), market move (arrival to each fill: drift and the order's own impact), execution (spread and slippage against the mid at the fill), opportunity (the unfilled part) and fees.", {
      draw: (b) => C.hbars(b, { rows: Object.entries(r.parts).map(([k, v]) => ({ label: k.replace("_", " "), value: v })), format: (v) => num(v, 3) }), table: (b) => Q.simpleTable(b, [{ label: "Part", get: ([k]) => k.replace("_", " ") }, { label: "Amount", num: true, get: ([, v]) => num(v, 4) }, { label: "bp of decision notional", num: true, get: ([k]) => num(r.bps_of_decision_notional[k], 2) }], Object.entries(r.parts)) });
    h("p", "hint", out, `Paper P&L ${num(r.paper_pnl, 2)}; actual P&L ${num(r.actual_pnl, 2)}; fill rate ${num(r.fill_rate, 3)}.${r.arrival_slippage ? ` Slippage against arrival: ${num(r.arrival_slippage.bps, 2)} bp.` : ""}`);
    foot(out, r);
  }
  function showRules(out, r) {
    provenance(out, r);
    const c = h("div", "card", out); c.dataset.role = "exec-rules"; h("h4", "", c, r.rules.name); h("p", "hint", c, "Source of the rules: " + r.rules.source);
    if (r.round) h("p", "", c, `Price ${r.round.price} rounded ${r.round.direction} to the ${r.round.tick} grid: ${r.round.rounded} (${r.round.on_tick ? "it was on the grid" : "it was off the grid"}).`);
    if (r.order) { h("div", "banner " + (r.order.ok ? "ok" : "warn"), c, r.order.ok ? "The order is valid under these rules." : "The order breaks a rule.").dataset.role = "exec-order-check"; tbl(c, [["Rule", (x) => x.code], ["What", (x) => x.text]], r.order.rejections); }
    if (r.settlement) { const s = h("div", "card", out); s.dataset.role = "exec-settlement"; h("h4", "", s, "Settlement"); h("p", "", s, `A ${r.settlement.asset_class.replace("_", " ")} trade on ${r.settlement.trade_date} settles T+${r.settlement.lag_business_days} on ${r.settlement.settlement_date}. ${r.settlement.cycle_source}.`); }
    foot(out, r);
  }
  function showParticipation(out, r) {
    provenance(out, r);
    Q.chartCard(out, "Child orders against the cap of each interval", "Our children never exceed the participation cap; the part that does not fit is unfilled, not assumed done.", { wide: true,
      draw: (b) => C.line(b, { xs: r.children.map((_, i) => i), xFormat: (v) => String(Math.round(v)), series: [{ name: "Child order", color: Q.css("--s1") || "#2a6fdb", values: r.children }, { name: "Cap", color: Q.css("--s2") || "#d98a1c", values: r.caps }] }),
      table: (b) => Q.simpleTable(b, [{ label: "Interval", get: (i) => String(i) }, { label: "Cap", num: true, get: (i) => num(r.caps[i], 1) }, { label: "Child", num: true, get: (i) => num(r.children[i], 1) }, { label: "Binding", get: (i) => r.binding[i] }], r.children.map((_, i) => i)) });
    h("p", "hint", out, `Filled ${num(100 * r.fill_rate, 1)}% of the parent order; unfilled ${num(r.unfilled, 1)}${r.completed_at !== null ? `; complete in interval ${r.completed_at}` : "; not complete within the intervals given"}.`);
    foot(out, r);
  }
  const SHOW = { audit: showAudit, scenario: showScenario, book: showBook, impact: showImpact, shortfall: showShortfall, rules: showRules, participation: showParticipation };

})();
