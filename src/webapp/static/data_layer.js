/* Research data layer card (MASTER_SPEC section 5.1). Mounted on the Data health page by health.js (``Q.dataLayerCard(root)``).

   Five calculators over the rows you type (src/research/datalayer.py via /api/data/layer/*): what was known when (bitemporal), point-in-time corporate-action adjustment, delisting treatment, availability-based
   alignment of several markets, and the data-quality score. Nothing is stored. Whatever the server sends goes in with textContent. */
(() => {
  "use strict";
  const Q = window.QL, { h, api } = Q;
  const rowsOf = (text) => String(text || "").split(/\n/).map((l) => l.trim()).filter(Boolean).map((l) => l.split(/[,;\t]/).map((c) => c.trim()));
  const num = (s) => { const v = Number(s); if (s === "" || !Number.isFinite(v)) throw new Error(`"${s}" is not a number`); return v; };
  const TOOLS = [
    { id: "bitemporal", title: "What was known when", route: "bitemporal",
      fields: [{ k: "records", label: "Rows: entity, valid_time, known_time, value", area: true, v: "US,2020-03-31,2020-04-30,100\nUS,2020-03-31,2020-05-30,102\nUS,2020-03-31,2020-06-25,104" },
        { k: "kind", label: "Question", select: [["as_of", "Values known at…"], ["history", "Every revision of one value"], ["snapshot", "Hash of what was known at…"]], v: "as_of" },
        { k: "known_at", label: "Known at (a date, or a time of day with a zone: 2020-05-31T12:00:00Z)", v: "2020-05-31" }, { k: "entity", label: "Entity (history)", v: "US" }, { k: "valid_time", label: "Valid time (history)", v: "2020-03-31" }],
      body: (f) => ({ records: rowsOf(f.records).map((r) => ({ entity: r[0], valid_time: r[1], known_time: r[2], value: r[3] === "" || r[3] === undefined ? null : num(r[3]) })), query: { kind: f.kind, known_at: f.known_at, entity: f.entity, valid_time: f.valid_time } }) },
    { id: "adjust", title: "Corporate-action adjustment", route: "adjust",
      fields: [{ k: "prices", label: "Unadjusted close: date, close", area: true, v: "2020-01-02,100\n2020-01-03,101\n2020-01-06,51\n2020-01-07,51.5" },
        { k: "actions", label: "Actions: ex_date, kind (split|dividend), value", area: true, v: "2020-01-06,split,2" }, { k: "known_at", label: "Adjust as known at (optional; a time of day needs a zone: Z or +00:00)", v: "" }],
      body: (f) => { const p = rowsOf(f.prices); const b = { dates: p.map((r) => r[0]), close: p.map((r) => num(r[1])), actions: rowsOf(f.actions).map((r) => ({ ex_date: r[0], kind: r[1], value: num(r[2]) })) }; if (f.known_at) b.known_at = f.known_at; return b; } },
    { id: "delisting", title: "Delisting treatment", route: "delisting",
      fields: [{ k: "returns", label: "Returns: date, return", area: true, v: "2020-01-02,0.01\n2020-01-03,-0.02\n2020-01-06,0.0" },
        { k: "delist_date", label: "Delisting date", v: "2020-01-06" },
        { k: "policy", label: "Policy", select: [["supplied", "Supplied return"], ["zero_optimistic", "Zero (optimistic, flagged)"], ["performance_loss", "-30% convention (assumption)"]], v: "supplied" }, { k: "delist_return", label: "Delisting return (supplied)", v: "-0.4" }],
      body: (f) => { const r = rowsOf(f.returns); const b = { dates: r.map((x) => x[0]), returns: r.map((x) => num(x[1])), delist_date: f.delist_date, policy: f.policy }; if (f.policy === "supplied") b.delist_return = num(f.delist_return); return b; } },
    { id: "align", title: "Multi-market alignment", route: "align",
      fields: [{ k: "series", label: "Rows: market, available_at (ISO with a zone: Z or +00:00), value", area: true, v: "us,2020-01-02T21:00:00Z,1\nus,2020-01-03T21:00:00Z,2\njp,2020-01-03T06:00:00Z,10" },
        { k: "times", label: "Decision times (one per line, ISO with a zone: Z or +00:00)", area: true, v: "2020-01-03T08:00:00Z\n2020-01-03T22:00:00Z" }, { k: "max_age", label: "Max age, hours (optional)", v: "" }],
      body: (f) => { const s = {}; for (const r of rowsOf(f.series)) (s[r[0]] = s[r[0]] || []).push({ available_at: r[1], value: num(r[2]) }); const b = { series: s, decision_times: rowsOf(f.times).map((r) => r[0]) }; if (f.max_age) b.max_age_hours = num(f.max_age); return b; } },
    { id: "pipeline", title: "Research pipeline check", route: "pipeline",
      fields: [{ k: "records", label: "Stages: stage, artifact_id, as_of, parents (space-separated), recorded_at (a time of day needs a zone: 2030-01-01T12:00:00Z)", area: true, v: "data,d,2030-01-01,,\nfeatures,f,2030-01-01T12:00:00Z,d,\nforecasts,p,2030-01-02,f,\noutcomes,o,2030-01-09,p," },
        { k: "decision", label: "Decision time (a date, or a time of day with a zone: 2030-01-02T12:00:00Z)", v: "2030-01-02" }, { k: "mode", label: "Mode", select: [["batch", "Batch (historical replay)"], ["prospective", "Prospective (recorded before outcomes)"]], v: "batch" }],
      body: (f) => ({ decision_time: f.decision, mode: f.mode, records: rowsOf(f.records).map((r) => { const o = { stage: r[0], artifact_id: r[1], as_of: r[2], parents: (r[3] || "").split(/\s+/).filter(Boolean) }; if (r[4]) o.recorded_at = r[4]; return o; }) }) },
    { id: "stream", title: "Incremental evidence", route: "stream",
      fields: [{ k: "values", label: "Outcomes in order (comma or newline separated)", area: true, v: "0.02, 0.05, -0.01, 0.04, 0.03, 0.06, 0.01, 0.05, 0.04, 0.02, 0.07, 0.03" }, { k: "lower", label: "Lower bound", v: "-0.2" }, { k: "upper", label: "Upper bound", v: "0.2" }],
      body: (f) => ({ values: String(f.values).split(/[\s,;]+/).filter(Boolean).map(num), lower: num(f.lower), upper: num(f.upper) }) },
    { id: "quality", title: "Data-quality score", route: "quality",
      fields: [{ k: "prices", label: "Close: date, close", area: true, v: "" }, { k: "asset_class", label: "Asset class", select: [["equity", "Equity"], ["crypto", "Crypto (every day)"], ["fx", "FX"], ["futures", "Futures"], ["index", "Index"]], v: "equity" }],
      body: (f) => { const p = rowsOf(f.prices); return { dates: p.map((r) => r[0]), close: p.map((r) => num(r[1])), asset_class: f.asset_class }; } },
  ];

  Q.dataLayerCard = (root) => {
    const card = h("div", "card", root); card.dataset.role = "datalayer-card";
    h("h3", "", card, "Research data layer");
    h("p", "note", card, "Point-in-time tools over rows you type: nothing is stored or fetched. A value has the time it describes and the time it could first be used; an adjustment uses only the actions known on its date; a delisting needs an explicit treatment; "
      + "markets are joined by availability, not by calendar day. The quality score is a stated heuristic, not a calibrated measure.");
    let tool = TOOLS[0]; const vals = {};
    const form = h("div", "params", card), out = h("div", "stack", card); out.dataset.role = "datalayer-out"; out.style.minWidth = "0"; out.style.maxWidth = "100%"; out.setAttribute("aria-live", "polite");
    const render = () => {
      form.replaceChildren();
      const l = h("label", "f", form, "Tool"), s = h("select", "", l); s.dataset.key = "tool";
      for (const t of TOOLS) { const o = h("option", "", s, t.title); o.value = t.id; if (t.id === tool.id) o.selected = true; }
      s.addEventListener("change", () => { seq++; tool = TOOLS.find((t) => t.id === s.value); out.replaceChildren(); render(); });
      const cur = vals[tool.id] || (vals[tool.id] = {});
      for (const f of tool.fields) {
        if (cur[f.k] === undefined) cur[f.k] = f.v;
        const lab = h("label", "f" + (f.area ? " wide" : ""), form, f.label);
        let el;
        if (f.select) { el = h("select", "", lab); for (const [v, t] of f.select) { const o = h("option", "", el, t); o.value = v; if (v === cur[f.k]) o.selected = true; } }
        else if (f.area) { el = h("textarea", "", lab); el.rows = 4; el.value = cur[f.k]; } else { el = h("input", "", lab); el.value = cur[f.k]; }
        el.dataset.key = f.k; el.addEventListener("input", () => { cur[f.k] = el.value; }); el.addEventListener("change", () => { cur[f.k] = el.value; });
      }
      const b = h("button", "btn primary", form, "Run"); b.type = "button"; b.dataset.role = "datalayer-run"; b.addEventListener("click", run);
    };
    let seq = 0;                                                                                       // request sequencing: only the latest request may write to ``out``
    async function run() {
      const mine = ++seq;
      out.replaceChildren(); let body;
      try { body = tool.body(vals[tool.id]); } catch (e) { h("div", "banner err", out, e.message); return; }
      Q.loading(out, "Working…");
      try {
        const r = await api("/api/data/layer/" + tool.route, body);
        if (mine !== seq) return;
        out.replaceChildren(); show(r);
        for (const n of r.notes || []) h("p", "hint", out, n);
      } catch (e) { if (mine !== seq) return; out.replaceChildren(); h("div", "banner err", out, e.message || String(e)); }
    }
    function show(d) {
      const rows = d.rows || d.revisions || d.returns || d.records || d.path;
      if (Array.isArray(rows) && rows.length) {
        const cols = Object.keys(rows[0]);
        Q.simpleTable(h("div", "card", out), cols.map((c) => ({ label: c, num: typeof rows[0][c] === "number", get: (r) => (r[c] === null || r[c] === undefined ? "n/a" : typeof r[c] === "number" ? String(Math.round(r[c] * 1e8) / 1e8) : String(r[c])) })), rows);
      }
      const kv = h("div", "card", out), ul = h("ul", "", kv); kv.style.maxWidth = "100%"; kv.style.minWidth = "0"; kv.style.boxSizing = "border-box"; ul.style.cssText = "max-width:100%;min-width:0;padding-left:1.1em;overflow-wrap:anywhere;word-break:break-word;white-space:pre-wrap";
      const META = ["kind", "source", "sources", "warnings", "notes", "as_of", "provenance"];
      for (const [k, v] of Object.entries(d)) { if (META.includes(k) || (Array.isArray(v) && v.length && typeof v[0] === "object")) continue; h("li", "", ul, `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`); }
    }
    render();
    if (Q.dataContractsCard) Q.dataContractsCard(root);
  };
})();
