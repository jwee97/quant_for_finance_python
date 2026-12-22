/* Fundamentals tab: the "Data and research lab" view (MASTER_SPEC section 15): the data infrastructure checks (identities, provenance, confidence, fiscal alignment, accounting standards, currency, segments,
   corporate actions, jurisdictions) and the fundamental research tools (anomalies, Beneish, accruals, earnings quality, surprises, factors, valuation, event studies, text change, knowledge graphs).
   Every number comes from /api/fundlab/*. The data source is always shown (SIMULATED, HISTORICAL, typed by you); simulated worlds and planted effects are mechanism checks, never market evidence.
   Whatever the server sends goes in with textContent. The view registers itself on the Fundamentals tab when the page has loaded (this file is loaded before fundamentals.js). */
(function () {
  "use strict";
  const num = (v, d = 4) => (v === null || v === undefined ? "n/a" : typeof v !== "number" ? String(v) : !isFinite(v) ? "n/a" : Math.abs(v) >= 1e7 || (v !== 0 && Math.abs(v) < 1e-4) ? v.toExponential(2) : v.toFixed(d));
  const SRC = { simulated: "SIMULATED: a generated world with planted effects (a mechanism check, not a market)", platform: "HISTORICAL or platform data: real statements the platform holds", user_file: "Numbers and records you typed", mixed: "Mixed sources" };
  const SRCF = [
    { k: "source", l: "Data", t: "select", d: "simulated", o: [["simulated", "Simulated world (identities exact)"], ["sec_fixtures", "Real SEC filings (historical, 3 companies)"], ["user", "Records I type (JSON)"], ["store", "The platform's fundamentals database"]], h: "Simulated worlds show a mechanism; they say nothing about a market." },
    { k: "n_firms", l: "Companies", t: "number", d: "40", show: (v) => v.source === "simulated", h: "At most 120" }, { k: "n_years", l: "Years", t: "number", d: "8", show: (v) => v.source === "simulated", h: "At most 15" },
    { k: "seed", l: "Seed", t: "number", d: "0", show: (v) => v.source === "simulated" }, { k: "manipulators", l: "Planted manipulators", t: "number", d: "0", show: (v) => v.source === "simulated", h: "Companies that add fictitious credit sales from year 4" },
    { k: "tickers", l: "Tickers (AAPL, WMT, JPM)", t: "list", d: "AAPL, WMT", show: (v) => v.source === "sec_fixtures", str: true },
    { k: "records", l: "Records JSON [{ticker, period_end, metric, value, filed}]", t: "json", d: "", show: (v) => v.source === "user" },
    { k: "db", l: "Database", t: "select", d: "real", o: [["real", "Real"], ["demo", "Demo (simulated)"]], show: (v) => v.source === "store" },
    { k: "day", l: "Look as of (blank = latest public)", t: "text", d: "", opt: true, h: "Only figures public by this day are used" }];
  const NEED_SRC = (a) => a.concat(SRCF.map((f) => ({ ...f, show: f.show })));
  // Deterministic example inputs for the typed controls (a mechanism example to be replaced by the user's own series, not data).
  const lcg = (seed) => { let x = seed >>> 0; return () => { x = (Math.imul(x, 1664525) + 1013904223) >>> 0; return x / 4294967296 - 0.5; }; };
  const typedNowcast = () => { const r = lcg(7), n = 60, y = [], ind = []; let li = 0, ly = 0; for (let i = 0; i < n; i++) { const g = 0.02 * r(); li += g + 0.01; ind.push(+(100 * Math.exp(li)).toFixed(3)); ly += 0.8 * g + 0.01 + 0.004 * r(); y.push(+(100 * Math.exp(ly)).toFixed(3)); } return { y: JSON.stringify(y), indicator: JSON.stringify(ind) }; };
  const typedReturns = () => { const r = lcg(11), nd = 60, cust = ["C1", "C2", "C3"], sup = [1, 2, 3, 4, 5, 6, 7, 8].map((i) => "S" + i), series = {}, d0 = Date.UTC(2021, 2, 1), dates = [];
    for (let i = 0; i < nd; i++) dates.push(new Date(d0 + i * 86400000).toISOString().slice(0, 10));
    cust.forEach((c) => { series[c] = []; for (let i = 0; i < nd; i++) series[c].push(+(0.02 * r()).toFixed(4)); });
    sup.forEach((s) => { series[s] = []; for (let i = 0; i < nd; i++) { const own = { S1: ["C1", "C2"], S2: ["S1"] }[s] || ["C" + ((+s.slice(1) % 3) + 1)]; const prev = i ? own.reduce((t, c) => t + series[c][i - 1], 0) / own.length : 0; series[s].push(+(1.0 * prev + 0.01 * r()).toFixed(4)); } });
    return JSON.stringify({ dates, series }); };
  const TN = typedNowcast();
  const T = (k, l, d, o, h, show) => ({ k, l, t: o ? "select" : "number", d, o, h, show });
  const A = [
    { id: "identities", g: "Data", label: "Accounting identities", path: "infra", fixed: { kind: "identities" }, fields: NEED_SRC([]) },
    { id: "confidence", g: "Data", label: "Confidence in extracted values", path: "infra", fixed: { kind: "confidence" }, fields: NEED_SRC([]) },
    { id: "provenance", g: "Data", label: "Source of each figure", path: "infra", fixed: { kind: "provenance" }, fields: NEED_SRC([{ k: "ticker", l: "Company (S000 in a simulated world; AAPL, WMT, JPM in the SEC files)", t: "text", d: "S000" }]) },
    { id: "fiscal", g: "Data", label: "Fiscal periods and interim reports", path: "infra", fixed: { kind: "fiscal" }, fields: NEED_SRC([{ k: "op", l: "Tool", t: "select", d: "frequency", o: [["frequency", "Reporting frequency"], ["calendarize", "Calendar-year view"], ["quarters", "Standalone quarters and TTM"], ["align", "Align a period end"]] },
      { k: "ticker", l: "Company (S000 in a simulated world)", t: "text", d: "S000", show: (v) => v.op !== "align" }, { k: "metric", l: "Metric", t: "text", d: "revenue", show: (v) => ["calendarize", "quarters"].includes(v.op) },
      { k: "period_end", l: "Period end", t: "text", d: "2020-09-26", show: (v) => v.op === "align" }, { k: "year_end_month", l: "Fiscal year end month", t: "number", d: "9", opt: true, show: (v) => v.op === "align" }]) },
    { id: "jurisdictions", g: "Data", label: "Markets: US, Singapore, Japan, Korea, China", path: "infra", fixed: { kind: "jurisdictions" }, nosrc: true, fields: [{ k: "op", l: "View", t: "select", d: "matrix", o: [["matrix", "Support matrix"], ["plan", "Ingestion plan"]] },
      { k: "country", l: "Country", t: "select", d: "JP", o: [["US", "US"], ["JP", "Japan"], ["KR", "Korea"], ["SG", "Singapore"], ["CN", "China"]], show: (v) => v.op === "plan" }, { k: "kind2", l: "Report", t: "select", d: "annual", o: [["annual", "Annual"], ["interim", "Interim"], ["quarterly", "Quarterly"]], show: (v) => v.op === "plan" }] },
    { id: "standards", g: "Data", label: "Accounting standards and adjustments", path: "adjust", fixed: { kind: "standards" }, nosrc: true, fields: [{ k: "op", l: "Tool", t: "select", d: "differences", o: [["differences", "Differences table"], ["lifo", "LIFO to FIFO"], ["development", "Capitalised development"], ["lease", "Operating leases"], ["cashflow", "Cash-flow classification"]] },
      { k: "values", l: "Inputs JSON", t: "json", d: "{\"inventory\": 500, \"cost_of_revenue\": 2000, \"pretax_income\": 300, \"equity\": 900, \"lifo_reserve\": 80, \"lifo_reserve_prior\": 50, \"tax_rate\": 0.25}", show: (v) => v.op !== "differences" }] },
    { id: "currency", g: "Data", label: "Currency effects and book conversion", path: "adjust", fixed: { kind: "currency" }, nosrc: true, fields: [{ k: "op", l: "Tool", t: "select", d: "convert", o: [["convert", "Convert a book of statements"], ["growth", "Growth: local vs currency effect"], ["translation", "Translation adjustment"]] },
      { k: "book_records", l: "Statements JSON [{ticker, period_end, metric, value, filed, currency}]", t: "json", d: "[{\"ticker\": \"E\", \"period_end\": \"2020-12-31\", \"metric\": \"revenue\", \"value\": 500, \"filed\": \"2021-02-15\", \"currency\": \"EUR\"}, {\"ticker\": \"E\", \"period_end\": \"2020-12-31\", \"metric\": \"total_assets\", \"value\": 1000, \"filed\": \"2021-02-15\", \"currency\": \"EUR\"}]", show: (v) => v.op === "convert" },
      { k: "rates", l: "Rates JSON [{date, currency, per_usd}] (units of currency per US dollar)", t: "json", d: "[" + [...Array(12).keys()].map((m) => `{\"date\": \"2020-${String(m + 1).padStart(2, "0")}-15\", \"currency\": \"EUR\", \"per_usd\": ${(0.9 + 0.01 * m).toFixed(2)}}`).join(", ") + "]", show: (v) => v.op === "convert" },
      { k: "target", l: "Target currency", t: "text", d: "USD", show: (v) => v.op === "convert" }, { k: "day", l: "Convert what was public by (blank = latest)", t: "text", d: "", opt: true, show: (v) => v.op === "convert" },
      T("v0", "Amount last year (local)", "100", null, "", (v) => v.op === "growth"), T("v1", "Amount this year (local)", "110", null, "", (v) => v.op === "growth"), T("rate0", "Rate last year (presentation per local)", "1.10", null, "", (v) => v.op === "growth"), T("rate1", "Rate this year", "1.21", null, "", (v) => v.op === "growth"),
      T("ni", "Net income (local)", "50", null, "", (v) => v.op === "translation"), T("change_in_equity", "Closing equity (local)", "450", null, "", (v) => v.op === "translation"), T("avg", "Average rate (per USD)", "0.9", null, "", (v) => v.op === "translation"),
      T("opening", "Opening rate", "0.88", null, "", (v) => v.op === "translation"), T("closing", "Closing rate", "0.95", null, "", (v) => v.op === "translation")] },
    { id: "segments", g: "Data", label: "Segments and customers", path: "adjust", fixed: { kind: "segments" }, nosrc: true, fields: [{ k: "op", l: "Tool", t: "select", d: "concentration", o: [["concentration", "Segment concentration"], ["growth", "Segment growth (as reported and recast)"], ["reconcile", "Reconcile to the consolidated statements"], ["customers", "Customer concentration"]] },
      { k: "customers", l: "Customers JSON [{customer, share}]", t: "json", d: "[{\"customer\": \"X\", \"share\": 0.2}, {\"customer\": \"Y\", \"share\": 0.12}]", show: (v) => v.op === "customers" },
      { k: "records", l: "Segment records JSON [{ticker, period_end, segment, metric, value, filed, kind?, vintage?}]", t: "json", d: "[" + [["Cloud", 600, 540, 500], ["Devices", 300, 270, 270], ["Services", 100, 90, 90]].map(([n, a, b, r]) => `{\"ticker\": \"G\", \"period_end\": \"2020-12-31\", \"segment\": \"${n}\", \"metric\": \"revenue\", \"value\": ${a}, \"filed\": \"2021-02-20\"}, {\"ticker\": \"G\", \"period_end\": \"2019-12-31\", \"segment\": \"${n}\", \"metric\": \"revenue\", \"value\": ${b}, \"filed\": \"2020-02-20\"}` + (n === "Cloud" ? `, {\"ticker\": \"G\", \"period_end\": \"2019-12-31\", \"segment\": \"Cloud\", \"metric\": \"revenue\", \"value\": ${r}, \"filed\": \"2021-02-20\", \"vintage\": 1}` : "")).join(", ") + "]", show: (v) => v.op !== "customers" },
      { k: "ticker", l: "Company", t: "text", d: "G", show: (v) => v.op !== "customers" }, { k: "segment", l: "Segment", t: "text", d: "Cloud", show: (v) => v.op === "growth" },
      { k: "metric", l: "Metric", t: "select", d: "revenue", o: ["revenue", "operating_income", "total_assets", "capital_expenditure", "depreciation_amortization"].map((x) => [x, x.replace(/_/g, " ")]), show: (v) => v.op !== "customers" },
      { k: "period_end", l: "Period end (blank = latest)", t: "text", d: "", opt: true, show: (v) => ["concentration", "reconcile"].includes(v.op) }, { k: "day", l: "As public on (blank = latest)", t: "text", d: "", opt: true, show: (v) => v.op !== "customers" },
      { k: "book_records", l: "Consolidated statements JSON [{ticker, period_end, metric, value, filed}]", t: "json", d: "[{\"ticker\": \"G\", \"period_end\": \"2020-12-31\", \"metric\": \"revenue\", \"value\": 1000, \"filed\": \"2021-02-20\"}]", show: (v) => v.op === "reconcile" }] },
    { id: "actions", g: "Data", label: "Splits, share counts and per-share figures", path: "adjust", fixed: { kind: "actions" }, nosrc: true, fields: [{ k: "op", l: "Tool", t: "select", d: "adjust", o: [["adjust", "Restate a per-share figure"], ["market_cap", "Market capitalisation"], ["reconcile_shares", "Reconcile share counts with splits"], ["eps_check", "Check EPS against income and shares"]] },
      { k: "splits", l: "Splits JSON [{date, ratio}]", t: "json", d: "[{\"date\": \"2021-06-01\", \"ratio\": 4}]" }, T("price", "Per-share figure or price", "8", null, "", (v) => ["adjust", "market_cap"].includes(v.op)), { k: "period_end", l: "Period end of the figure", t: "text", d: "2020-12-31", show: (v) => v.op === "adjust" },
      { k: "day", l: "Restate to the basis of (day)", t: "text", d: "2022-01-01", show: (v) => v.op === "adjust" }, { k: "price_day", l: "Price day", t: "text", d: "2021-12-31", show: (v) => v.op === "market_cap" },
      T("shares", "Shares in the filing", "100", null, "", (v) => v.op === "market_cap"), { k: "shares_period_end", l: "Filing period end", t: "text", d: "2020-12-31", show: (v) => v.op === "market_cap" },
      { k: "source", l: "Statements", t: "select", d: "sec_fixtures", o: [["sec_fixtures", "Real SEC filings (historical)"], ["user", "Records I type (JSON)"], ["store", "The platform's fundamentals database"]], show: (v) => ["reconcile_shares", "eps_check"].includes(v.op) },
      { k: "tickers", l: "Tickers (AAPL, WMT, JPM)", t: "list", d: "AAPL", str: true, show: (v) => ["reconcile_shares", "eps_check"].includes(v.op) && v.source === "sec_fixtures" },
      { k: "records", l: "Records JSON [{ticker, period_end, metric, value, filed}]", t: "json", d: "", show: (v) => ["reconcile_shares", "eps_check"].includes(v.op) && v.source === "user" },
      { k: "db", l: "Database", t: "select", d: "real", o: [["real", "Real"], ["demo", "Demo (simulated)"]], show: (v) => ["reconcile_shares", "eps_check"].includes(v.op) && v.source === "store" },
      { k: "ticker", l: "Company", t: "text", d: "AAPL", show: (v) => ["reconcile_shares", "eps_check"].includes(v.op) }, T("drift_tolerance", "Share drift treated as buybacks and issuance", "0.10", null, "", (v) => v.op === "reconcile_shares")] },
    { id: "benford", g: "Accounting quality", label: "Benford and ratio anomalies", path: "earnings", fixed: {}, fields: NEED_SRC([{ k: "kind", l: "Screen", t: "select", d: "anomalies", o: [["anomalies", "Ratio outliers (false-discovery controlled)"], ["benford", "Benford leading digits"]] },
      T("fdr", "False-discovery rate", "0.10", null, "", (v) => v.kind === "anomalies"), T("digits", "Digits", "1", null, "1 or 2", (v) => v.kind === "benford")]) },
    { id: "beneish", g: "Accounting quality", label: "Beneish M-score", path: "earnings", fixed: { kind: "beneish" }, fields: NEED_SRC([{ k: "tata_method", l: "Accruals form", t: "select", d: "cashflow", o: [["cashflow", "Cash-flow (default)"], ["balance_sheet", "Balance-sheet"]] }]) },
    { id: "accruals", g: "Accounting quality", label: "Accruals and earnings quality", path: "earnings", fixed: {}, fields: NEED_SRC([{ k: "kind", l: "Measure", t: "select", d: "accruals", o: [["accruals", "Accruals"], ["dechow_dichev", "Accrual quality (Dechow-Dichev)"], ["quality", "Earnings quality panel"]] },
      { k: "method", l: "Accruals", t: "select", d: "modified_jones", o: [["modified_jones", "Modified Jones (discretionary)"], ["cashflow", "Cash-flow"], ["balance_sheet", "Balance-sheet"]], show: (v) => v.kind === "accruals" },
      { k: "ticker", l: "Company", t: "text", d: "S000", show: (v) => v.kind === "dechow_dichev" }, T("min_obs", "Minimum years", "5", null, "", (v) => v.kind === "dechow_dichev")]) },
    { id: "surprise", g: "Signals", label: "Surprises, momentum, financing", path: "signals", fixed: {}, fields: NEED_SRC([{ k: "kind", l: "Signal", t: "select", d: "surprise", o: [["surprise", "Revenue, margin and cash-flow surprise"], ["financing", "Financing and its surprise"], ["momentum", "Fundamental momentum (F-score)"]] },
      { k: "metric", l: "Metric", t: "select", d: "revenue", o: ["revenue", "gross_margin", "operating_margin", "operating_cash_flow", "free_cash_flow", "net_income"].map((x) => [x, x.replace(/_/g, " ")]), show: (v) => v.kind === "surprise" }]) },
    { id: "nowcast", g: "Signals", label: "Nowcasting and revisions", path: "signals", fixed: {}, nosrc: true, fields: [{ k: "kind", l: "Tool", t: "select", d: "nowcast", o: [["nowcast", "Nowcast (simulated or typed indicator)"], ["revisions", "Estimate revisions (typed)"]] },
      { k: "mode", l: "Indicator", t: "select", d: "simulated", o: [["simulated", "Simulated indicator (planted loading)"], ["typed", "My own series (JSON)"]], local: true, show: (v) => v.kind === "nowcast" },
      T("coef", "True loading of the indicator", "0.9", null, "SIMULATED", (v) => v.kind === "nowcast" && v.mode !== "typed"), T("n_quarters", "Quarters", "80", null, "", (v) => v.kind === "nowcast" && v.mode !== "typed"),
      { k: "y", l: "Quarterly level of the target, 20 to 400 numbers (JSON; the example is an invented series: replace it)", t: "json", d: TN.y, show: (v) => v.kind === "nowcast" && v.mode === "typed" },
      { k: "indicator", l: "Quarterly level of your indicator, same length (JSON)", t: "json", d: TN.indicator, show: (v) => v.kind === "nowcast" && v.mode === "typed" },
      { k: "estimates", l: "Estimates JSON [{ticker, target_period_end, estimate_date, consensus}]", t: "json", d: "[{\"ticker\": \"A\", \"target_period_end\": \"2022-12-31\", \"estimate_date\": \"2022-01-10\", \"consensus\": 2.0}, {\"ticker\": \"A\", \"target_period_end\": \"2022-12-31\", \"estimate_date\": \"2022-07-01\", \"consensus\": 2.4}]", show: (v) => v.kind === "revisions" },
      { k: "day", l: "Day", t: "text", d: "2022-07-15", show: (v) => v.kind === "revisions" }] },
    { id: "factors", g: "Factors", label: "Factor lab (planted-effect control)", path: "factors", fixed: {}, fields: NEED_SRC([{ k: "kind", l: "Study", t: "select", d: "evaluate", o: [["evaluate", "Evaluate with multiple-testing control"], ["orthogonalise", "Orthogonalise"], ["decay", "Event-time decay"], ["capacity", "Capacity"], ["handoff", "Hand-off dry run"]] },
      T("gamma", "Planted effect on the first factor", "0.01", null, "0 = a null world"), T("sigma", "Return noise", "0.05", null, "")]) },
    { id: "valuation", g: "Valuation", label: "Reverse DCF, WACC, SOTP, economic profit", path: "valuation", fixed: {}, fields: [{ k: "kind", l: "Tool", t: "select", d: "reverse_dcf", o: [["reverse_dcf", "Reverse DCF"], ["wacc", "WACC"], ["sotp", "Sum of the parts"], ["segments", "Segment valuation"], ["peers", "Peer-relative"], ["economic_profit", "Economic profit (simulated world)"]] },
      T("enterprise_value", "Enterprise value", "1000", null, "", (v) => v.kind === "reverse_dcf"), T("fcf0", "Free cash flow now", "50", null, "", (v) => v.kind === "reverse_dcf"), T("rate", "Discount rate", "0.09", null, "", (v) => v.kind === "reverse_dcf"), T("years", "Explicit years", "10", null, "", (v) => v.kind === "reverse_dcf"),
      T("g_terminal", "Terminal growth", "0.02", null, "", (v) => v.kind === "reverse_dcf"), T("equity_value", "Equity value", "600", null, "", (v) => v.kind === "wacc"), T("debt_value", "Debt", "400", null, "", (v) => v.kind === "wacc"), T("cost_of_equity", "Cost of equity", "0.10", null, "", (v) => v.kind === "wacc"),
      T("cost_of_debt", "Cost of debt (pre-tax)", "0.05", null, "", (v) => v.kind === "wacc"), T("tax_rate", "Tax rate", "0.25", null, "", (v) => v.kind === "wacc"),
      { k: "segments", l: "Segments JSON", t: "json", d: "[{\"name\": \"A\", \"metric\": 100, \"low\": 6, \"mid\": 8, \"high\": 10}, {\"name\": \"B\", \"metric\": 50, \"low\": 10, \"mid\": 12, \"high\": 14}]", show: (v) => v.kind === "sotp" },
      T("net_debt", "Net debt", "300", null, "", (v) => v.kind === "sotp"), T("market_ev", "Market EV (optional)", "1000", null, "", (v) => v.kind === "sotp"),
      { k: "peers", l: "Peers JSON [{ticker, multiple, growth, margin}]", t: "json", d: "[{\"multiple\": 8}, {\"multiple\": 10}, {\"multiple\": 12}, {\"multiple\": 9}]", show: (v) => v.kind === "peers" },
      { k: "target", l: "Target JSON {metric, multiple}", t: "json", d: "{\"metric\": 10, \"multiple\": 11}", show: (v) => v.kind === "peers" },
      { k: "n_firms", l: "Companies", t: "number", d: "30", show: (v) => v.kind === "economic_profit" }, { k: "n_years", l: "Years", t: "number", d: "6", show: (v) => v.kind === "economic_profit" }, T("wacc", "WACC", "0.08", null, "", (v) => v.kind === "economic_profit")] },
    { id: "events", g: "Events and text", label: "Filing event study (simulated)", path: "events", fixed: { kind: "event_study" }, nosrc: true, fields: [T("n_firms", "Events (one per firm)", "150", null, "10 to 600"), T("event_effect", "Planted abnormal return on day 0", "0.01", null, "0 = no effect"),
      T("event_variance_mult", "Event-day variance multiple", "1", null, "9 breaks Patell's Z"), T("seed", "Seed", "0")] },
    { id: "text", g: "Events and text", label: "Text change and MD&A", path: "events", fixed: {}, nosrc: true, fields: [{ k: "kind", l: "Tool", t: "select", d: "text_change", o: [["text_change", "Change between two reports"], ["mdna", "MD&A tone and readability"]] },
      { k: "old", l: "Last year's text", t: "area", d: "", show: (v) => v.kind === "text_change" }, { k: "new", l: "This year's text", t: "area", d: "", show: (v) => v.kind === "text_change" },
      { k: "text", l: "Report text (with an Item 7 or MD&A heading)", t: "area", d: "", show: (v) => v.kind === "mdna" }, { k: "previous", l: "Last year's report (optional)", t: "area", d: "", opt: true, show: (v) => v.kind === "mdna" }] },
    { id: "graph", g: "Events and text", label: "Supplier and customer graph", path: "events", fixed: { kind: "graph" }, nosrc: true, fields: [{ k: "mode", l: "Graph", t: "select", d: "simulated", o: [["simulated", "Simulated supply chain (planted loading)"], ["typed", "Relations I type (JSON)"]], local: true },
      T("kappa", "Planted customer-to-supplier loading", "0.3", null, "SIMULATED; 0 = none", (v) => v.mode === "simulated"), T("n_suppliers", "Suppliers", "40", null, "", (v) => v.mode === "simulated"), T("n_customers", "Customers", "15", null, "", (v) => v.mode === "simulated"), T("seed", "Seed", "0", null, "", (v) => v.mode === "simulated"),
      { k: "edges", l: "Relations JSON [{src, dst, relation, weight, valid_from, known_from, valid_to?, version?}]", t: "json", d: "[{\"src\": \"S1\", \"dst\": \"C1\", \"relation\": \"supplies_to\", \"weight\": 0.3, \"valid_from\": \"2020-12-31\", \"known_from\": \"2021-02-20\"}, {\"src\": \"S1\", \"dst\": \"C2\", \"relation\": \"supplies_to\", \"weight\": 0.2, \"valid_from\": \"2020-12-31\", \"known_from\": \"2021-02-20\"}, {\"src\": \"S2\", \"dst\": \"S1\", \"relation\": \"supplies_to\", \"weight\": 0.5, \"valid_from\": \"2020-12-31\", \"known_from\": \"2021-02-20\"}" + [3, 4, 5, 6, 7, 8].map((i) => `, {\"src\": \"S${i}\", \"dst\": \"C${(i % 3) + 1}\", \"relation\": \"supplies_to\", \"weight\": 0.3, \"valid_from\": \"2020-12-31\", \"known_from\": \"2021-02-20\"}`).join("") + "]", show: (v) => v.mode === "typed" },
      { k: "op", l: "Query", t: "select", d: "customers", o: [["customers", "Customers of an entity"], ["suppliers", "Suppliers of an entity"], ["concentration", "Customer concentration"], ["neighbours", "Neighbours within a depth"], ["propagate", "Propagate a customer shock"], ["customer_momentum", "Customer momentum signal against my returns (TYPED)"]], show: (v) => v.mode === "typed" },
      { k: "returns", l: "Returns JSON {dates: [...], series: {ticker: [simple returns]}} (20 to 600 dates; the example is invented: replace it)", t: "json", d: typedReturns(), show: (v) => v.mode === "typed" && v.op === "customer_momentum" },
      T("lookback", "Lookback (periods of customer returns)", "1", null, "", (v) => v.mode === "typed" && v.op === "customer_momentum"),
      { k: "entity", l: "Entity", t: "text", d: "S1", show: (v) => v.mode === "typed" && !["propagate", "customer_momentum"].includes(v.op) }, { k: "day", l: "Graph as known on (blank = latest)", t: "text", d: "", opt: true, show: (v) => v.mode === "typed" },
      T("depth", "Depth", "2", null, "", (v) => v.mode === "typed" && v.op === "neighbours"), { k: "shock", l: "Shock JSON {entity: shock}", t: "json", d: "{\"C1\": -0.2, \"C2\": -0.1}", show: (v) => v.mode === "typed" && v.op === "propagate" }, T("hops", "Hops", "3", null, "", (v) => v.mode === "typed" && v.op === "propagate")] },
  ];
  const BY = Object.fromEntries(A.map((a) => [a.id, a]));
  const S = { id: "identities", vals: {}, out: null, error: "" };
  const val = (id) => (S.vals[id] = S.vals[id] || {});

  function register() {
    const FD = window.FD, Q = window.QL, W = window.WS;
    if (!FD || !Q || !FD.views || FD.views.lab15) return;
    const h = Q.h, api = Q.api, V = (FD.views.lab15 = {});
    FD.modes.push(["lab15", "Data and research lab"]);
    FD.runLabel.lab15 = "Run"; FD.blurb.lab15 = "Section 15 tools: identities, provenance, fiscal and currency checks, anomaly and manipulation screens, surprises, factors with multiple-testing control, valuation, event studies, text and graphs. Simulated worlds are mechanism checks.";
    V.check = () => "";
    function field(parent, a, f) {
      const v = val(a.id); if (!(f.k in v)) v[f.k] = f.d;
      const l = h("label", "f", parent, f.l); if (f.h) l.title = f.h; l.style.minWidth = "0";
      let el;
      if (f.t === "select") { el = h("select", "", l); for (const [o, t] of f.o) { const op = h("option", "", el, t); op.value = o; if (String(v[f.k]) === String(o)) op.selected = true; } el.addEventListener("change", () => { v[f.k] = el.value; Q.renderLab(FD); }); }
      else if (f.t === "area" || f.t === "json") { el = h("textarea", "", l); el.rows = f.t === "json" ? 4 : 6; el.value = v[f.k]; el.addEventListener("input", () => { v[f.k] = el.value; }); }
      else { el = h("input", "", l); el.type = f.t === "number" ? "number" : "text"; if (f.t === "number") el.step = "any"; el.value = v[f.k]; el.addEventListener("input", () => { v[f.k] = el.value; }); }
      el.dataset.key = f.k; el.style.width = "100%"; el.style.minWidth = "0"; el.style.boxSizing = "border-box";
    }
    V.sections = (panel) => {
      const b = FD.sec(panel, "Analysis"); b.dataset.role = "lab15-inputs";
      const sel = h("select", "", h("label", "f", b, "What to run")); sel.dataset.key = "analysis"; sel.style.width = "100%"; sel.style.minWidth = "0";
      let group = null, og = null;
      for (const a of A) { if (a.g !== group) { group = a.g; og = h("optgroup", "", sel); og.label = group; } const o = h("option", "", og, a.label); o.value = a.id; if (a.id === S.id) o.selected = true; }
      sel.addEventListener("change", () => { S.id = sel.value; S.out = null; S.error = ""; Q.renderLab(FD); });
      const a = BY[S.id], v = val(a.id);
      const fields = a.nosrc ? a.fields : [...a.fields.filter((f) => !f.k.startsWith("_")), ...SRCF.filter((f) => !a.fields.some((x) => x.k === f.k))];
      for (const f of fields) { if (!(f.k in v)) v[f.k] = f.d; if (f.show && !f.show(v)) continue; field(b, a, f); }
      h("p", "hint", b, "Each request is checked on the server; a number out of range or of the wrong kind is refused with a message, never silently changed.");
      if (Q.refsBox) { if (!S.cat && !S.catLoading) { S.catLoading = true; api("/api/fundlab/catalog").then((c) => { S.cat = c; }, () => { S.cat = {}; }); } Q.refsBox(b, () => S.cat); }
    };
    function body() {
      const a = BY[S.id], v = val(a.id), out = { ...a.fixed };
      for (const f of (a.nosrc ? a.fields : [...a.fields, ...SRCF.filter((s) => !a.fields.some((x) => x.k === s.k))])) {
        if ((f.show && !f.show(v)) || f.local) continue;
        const raw = v[f.k] === undefined ? f.d : v[f.k];
        if (f.t === "number") { if (String(raw).trim() === "") { if (f.opt) continue; throw new Error(`${f.l} must be a number`); } const n = Number(raw); if (!isFinite(n)) throw new Error(`${f.l} must be a number`); out[f.k] = n; }
        else if (f.t === "json") { if (String(raw).trim() === "") { if (f.opt) continue; throw new Error(`${f.l} is empty`); } try { out[f.k] = JSON.parse(raw); } catch (e) { throw new Error(`${f.l} is not valid JSON`); } }
        else if (f.t === "list") out[f.k] = String(raw).split(/[\s,;]+/).filter(Boolean).map((x) => (f.str ? x.toUpperCase() : Number(x)));
        else { if (String(raw).trim() === "") { if (f.opt) continue; if (f.t === "area") throw new Error(`${f.l} is empty`); } if (!(String(raw).trim() === "" && f.opt)) out[f.k] = raw; }
      }
      return out;
    }
    V.run = () => FD.act("lab15", "Computing…", async () => {
      S.error = "";
      try {
        let r = await api("/api/fundlab/" + BY[S.id].path, body());
        if (r && r.job) r = await Q.waitJob(r.job, () => {}, 1000);
        S.out = { id: S.id, data: r };
      } catch (e) { S.out = null; S.error = e.message; }
      return { kind: "lab15" };
    });
    V.empty = (root) => { if (S.error) { h("div", "banner err", root, S.error).dataset.role = "lab15-error"; } FD.emptyCard(root, "Data and research lab", ["Choose an analysis on the left and press Run. Simulated worlds are labelled as such on every result."], { label: "Run", fn: V.run }); };
    const flat = (o, prefix = "", depth = 0, out = []) => {
      if (o === null || o === undefined) return out;
      if (Array.isArray(o)) { if (o.length && o.length <= 12 && o.every((x) => typeof x !== "object")) out.push([prefix, o.map((x) => (typeof x === "number" ? num(x, 4) : String(x))).join(", ")]); return out; }
      if (typeof o === "object") { if (depth < 3) for (const [k, x] of Object.entries(o)) flat(x, prefix ? `${prefix} / ${k.replace(/_/g, " ")}` : k.replace(/_/g, " "), depth + 1, out); return out; }
      out.push([prefix, typeof o === "number" ? num(o) : String(o)]); return out;
    };
    const SKIP = new Set(["kind", "source", "sources", "warnings", "notes", "provenance", "data_provenance", "public_on", "description", "view"]);
    V.build = (root) => {
      if (S.error) { h("div", "banner err", root, S.error).dataset.role = "lab15-error"; }
      const o = S.out; if (!o) { if (!S.error) V.empty(root); return; }
      const r = o.data;
      Q.labHead(root, BY[o.id].label, r.view || "");
      const p = h("p", "note", root, SRC[r.source] || r.source); p.dataset.role = "lab15-source"; p.dataset.source = r.source;
      if (r.description) h("p", "hint", root, r.description).dataset.role = "lab15-description";
      for (const w of r.warnings || []) h("div", "banner", root, w).dataset.role = "lab15-warning";
      const scalars = {}, arrays = [];
      for (const [k, x] of Object.entries(r)) {
        if (SKIP.has(k) || x === null || x === undefined) continue;
        if (Array.isArray(x) && x.length && typeof x[0] === "object" && x[0] !== null && !Array.isArray(x[0])) arrays.push([k, x]); else scalars[k] = x;
      }
      if (r.mean_ar_by_day) { const xs = r.mean_ar_by_day.map((_, i) => i + (r.windows ? r.windows.event[0] : 0)); Q.chartCard(root, "Mean abnormal return by day (day 0 is the first trading day after the filing)", "Event window of the study.", { wide: true, draw: (b) => window.QL.C.line(b, { xs, xFormat: (v) => String(v), xLabel: "Trading day", series: [{ name: "Mean abnormal return", color: Q.css("--s1") || "#2a6fdb", values: r.mean_ar_by_day }] }), table: (b) => Q.simpleTable(b, [{ label: "Day", num: true, get: (i) => String(xs[i]) }, { label: "Mean AR", num: true, get: (i) => num(r.mean_ar_by_day[i], 5) }], xs.map((_, i) => i)) }); }
      if (r.curve && typeof r.curve === "object") { const ks = Object.keys(r.curve); Q.chartCard(root, "Information decay: rank IC by months after the release", "Event time, from the day each filing became public.", { wide: true, draw: (b) => window.QL.C.line(b, { xs: ks.map(Number), xFormat: (v) => String(v), xLabel: "Months", series: [{ name: "IC", color: Q.css("--s1") || "#2a6fdb", values: ks.map((k) => r.curve[k].ic) }] }), table: (b) => Q.simpleTable(b, [{ label: "Month", num: true, get: (k) => k }, { label: "IC", num: true, get: (k) => num(r.curve[k].ic, 4) }], ks) }); }
      if (r.actual && r.nowcast) { const xs = r.actual.map((_, i) => i); Q.chartCard(root, "Year-on-year log growth: actual, own-history model, nowcast", "Pseudo-real-time: every point uses only earlier quarters.", { wide: true, draw: (b) => window.QL.C.line(b, { xs, xFormat: (v) => String(v), xLabel: "Quarter", series: [{ name: "Actual", color: Q.css("--s1") || "#2a6fdb", values: r.actual }, { name: "Own history", color: Q.css("--s2") || "#d98a1c", values: r.own_history }, { name: "Nowcast", color: Q.css("--s3") || "#2f9e6b", values: r.nowcast }] }), table: (b) => Q.simpleTable(b, [{ label: "Quarter", num: true, get: (i) => String(i) }, { label: "Actual", num: true, get: (i) => num(r.actual[i], 4) }, { label: "Nowcast", num: true, get: (i) => num(r.nowcast[i], 4) }], xs) }); }
      const keys = Object.entries(scalars).filter(([k]) => !["curve", "mean_ar_by_day", "actual", "nowcast", "own_history", "index", "drift", "signal_panel"].includes(k));
      const rows = flat(Object.fromEntries(keys)).slice(0, 90);
      if (rows.length) { const c = h("div", "card", root); c.dataset.role = "lab15-numbers"; h("h4", "", c, "Numbers"); Q.simpleTable(c, [{ label: "Quantity", get: (x) => x[0] }, { label: "Value", num: true, get: (x) => x[1] }], rows); }
      for (const [k, list] of arrays.slice(0, 4)) {
        const cols = Object.keys(list[0]).filter((c) => typeof list[0][c] !== "object" || list[0][c] === null).slice(0, 10);
        const c = h("div", "card", root); c.dataset.role = "lab15-table"; h("h4", "", c, `${k.replace(/_/g, " ")} (${list.length})`);
        const sc = h("div", "scroll", c); Q.simpleTable(sc, cols.map((n) => ({ label: n.replace(/_/g, " "), num: typeof list[0][n] === "number", get: (x) => (typeof x[n] === "number" ? num(x[n], 4) : x[n] === null || x[n] === undefined ? "" : String(x[n])) })), list.slice(0, 120));
      }
      if (r.signal_panel && Q.integration && Q.integration.fundamentals) Q.integration.fundamentals(root, r);                      // hand-off of the factor panel to the Alpha Lab
      for (const n of r.notes || []) h("p", "hint", root, n);
    };
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", register); else register();
})();
