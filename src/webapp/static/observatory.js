/* Quantitative Research Observatory (MASTER_SPEC sections 20 and 23): a card on the Research Evidence page (#evidence).

   Papers: the per-paper registry built from RESEARCH_REGISTRY.md (search, filters, sort, one record with all 20 fields; a field the registry does not state reads NOT RECORDED).
   Coverage: which fields the registry records, the specification's priority topics and foundational authors with the rows that match.
   Verification: the coverage matrices computed from the repository's own tests (15 test categories, 11 techniques, 11 empirical-strategy requirements) per code family, with the measured precision of the
   tagging rules. A count of tagged tests is never shown as a verdict: only independently verified tracker rows say a family is verified.

   The card is mounted under the Research Evidence page without changing that page's script: a MutationObserver puts it back when the page redraws; its state survives redraws.
   Every string from the server goes in with textContent. */
(() => {
  "use strict";
  const Q = window.QL;
  if (!Q || !Q.h) return;
  const { h, api } = Q;
  const ROOT_SEL = "#evidence";
  const P = "/api/observatory/";
  const ST = { tab: "papers", cat: null, catError: null, loading: false, f: { q: "", reading_depth: "", maturity: "", publication_status: "", replication_status: "", topic: "", section: "", has_implementation: "", has_tests: "", sort: "id", order: "asc" },
    offset: 0, limit: 25, res: null, resError: null, busy: false, sel: null, rec: null, recError: null, cov: null, covError: null, ver: null, verError: null, matrix: "categories", kind: "model", fam: null, famData: null, timer: null };
  const NR = "NOT RECORDED";
  const STYLE_ID = "obs-style";
  const css = () => {
    if (document.getElementById(STYLE_ID)) return;
    const st = document.createElement("style"); st.id = STYLE_ID;
    st.textContent = [
      "[data-role=obs-card] { min-width: 0; max-width: 100%; box-sizing: border-box; }",
      "[data-role=obs-card] .obs-tabs { display: flex; flex-wrap: wrap; gap: 4px; margin: 8px 0; }",
      "[data-role=obs-card] .obs-tabs button, [data-role=obs-card] .obs-pager button { background: none; border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; cursor: pointer; font-size: 12px; color: var(--ink-2); }",
      "[data-role=obs-card] .obs-tabs button[aria-selected=true] { background: var(--ghost); color: var(--ink); border-color: var(--axis); font-weight: 600; }",
      "[data-role=obs-card] .obs-filters { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; margin-bottom: 8px; }",
      "[data-role=obs-card] .obs-filters label { display: flex; flex-direction: column; gap: 2px; font-size: 12px; color: var(--ink-2); min-width: 0; }",
      "[data-role=obs-card] .obs-filters input, [data-role=obs-card] .obs-filters select { width: 100%; min-width: 0; box-sizing: border-box; }",
      "[data-role=obs-card] .obs-row { display: block; width: 100%; text-align: left; background: none; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; margin-bottom: 6px; cursor: pointer; color: var(--ink); font: inherit; }",
      "[data-role=obs-card] .obs-row[aria-current=true] { border-color: var(--accent); background: var(--ghost); }",
      "[data-role=obs-card] .obs-ref { display: block; margin-top: 3px; font-size: 12.5px; color: var(--ink-2); overflow-wrap: anywhere; }",
      "[data-role=obs-card] .obs-badge { display: inline-block; font-size: 11px; border: 1px solid var(--axis); border-radius: 999px; padding: 0 7px; margin: 0 4px 2px 0; color: var(--ink-2); white-space: normal; max-width: 100%; overflow-wrap: anywhere; box-sizing: border-box; }",
      "[data-role=obs-card] .obs-badge.warn { color: var(--warn); border-color: var(--warn); } [data-role=obs-card] .obs-badge.good { color: var(--good-text); border-color: var(--good-text); }",
      "[data-role=obs-card] .obs-field { border-top: 1px solid var(--border); padding: 6px 0; } [data-role=obs-card] .obs-field h5 { margin: 0 0 2px; font-size: 12px; color: var(--ink-2); font-weight: 600; }",
      "[data-role=obs-card] .obs-field p, [data-role=obs-card] .obs-field li { margin: 0; overflow-wrap: anywhere; font-size: 13px; } [data-role=obs-card] .obs-field ul { margin: 0; padding-left: 18px; }",
      "[data-role=obs-card] .obs-nr { color: var(--warn); font-weight: 600; }",
      "[data-role=obs-card] .obs-scroll { max-width: 100%; overflow-x: auto; } [data-role=obs-card] table { border-collapse: collapse; font-size: 12px; } [data-role=obs-card] th, [data-role=obs-card] td { padding: 3px 6px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }",
      "[data-role=obs-card] th:first-child, [data-role=obs-card] td:first-child { text-align: left; position: sticky; left: 0; background: var(--surface); }",
      "[data-role=obs-card] td.obs-h0 { background: color-mix(in srgb, var(--warn) 22%, transparent); } [data-role=obs-card] td.obs-h1 { background: color-mix(in srgb, var(--accent) 10%, transparent); }",
      "[data-role=obs-card] td.obs-h2 { background: color-mix(in srgb, var(--accent) 22%, transparent); } [data-role=obs-card] td.obs-h3 { background: color-mix(in srgb, var(--accent) 36%, transparent); }",
      "[data-role=obs-card] .obs-bar { display: block; height: 8px; background: var(--ghost); border-radius: 4px; min-width: 60px; } [data-role=obs-card] .obs-bar i { display: block; height: 8px; background: var(--accent); border-radius: 4px; }",
      "[data-role=obs-card] .obs-pager { display: flex; gap: 8px; align-items: center; margin: 8px 0; flex-wrap: wrap; }",
      "[data-role=obs-card] details { margin: 6px 0; } [data-role=obs-card] summary { cursor: pointer; }",
    ].join("\n");
    document.head.appendChild(st);
  };
  const num = (v) => (v === null || v === undefined ? NR : String(v));
  const pct = (v) => (v === null || v === undefined ? NR : (100 * v).toFixed(0) + "%");
  const lab = (s) => String(s || "").replace(/_/g, " ");
  const badge = (parent, text, kind) => { const b = h("span", "obs-badge" + (kind ? " " + kind : ""), parent, text); return b; };
  const stop = () => { if (ST.timer) { clearTimeout(ST.timer); ST.timer = null; } };
  const reading = { read_in_full: "good", read_in_part: "good", abstract_only: "", bibliographic_only: "", not_read: "warn", mixed: "warn", not_recorded: "warn" };

  function note(parent, text, cls) { return h("p", cls || "hint", parent, text); }
  function err(parent, text) { const d = h("div", "banner err", parent, text); d.dataset.role = "obs-error"; return d; }

  async function loadCatalog(card) {
    if (ST.cat || ST.loading) return;
    ST.loading = true;
    try { ST.cat = await api(P + "catalog"); ST.catError = null; } catch (e) { ST.catError = "The Observatory service is not available: " + e.message; }
    ST.loading = false; draw(card);
    if (ST.cat && ST.tab === "papers" && !ST.res && !ST.busy) search(card);
  }

  // ------------------------------------------------------------------------------------------------------------------------------ papers
  function query() {
    const p = new URLSearchParams();
    for (const [k, v] of Object.entries(ST.f)) { if (v !== "" && v !== null && !(k === "sort" && v === "id") && !(k === "order" && v === "asc")) p.set(k, v); }
    if (ST.f.sort !== "id") p.set("sort", ST.f.sort);
    if (ST.f.order !== "asc") p.set("order", ST.f.order);
    p.set("limit", String(ST.limit)); if (ST.offset) p.set("offset", String(ST.offset));
    return p.toString();
  }
  async function search(card) {
    ST.busy = true; ST.resError = null; draw(card);
    try { ST.res = await api(P + "papers?" + query()); } catch (e) { ST.resError = e.message; ST.res = null; }
    ST.busy = false; draw(card);
  }
  async function openPaper(card, id) {
    ST.sel = id; ST.rec = null; ST.recError = null; draw(card);
    try { ST.rec = (await api(P + "paper?id=" + encodeURIComponent(id))).record; } catch (e) { ST.recError = e.message; }
    draw(card);
    const d = card.querySelector("[data-role=obs-detail]"); if (d && d.scrollIntoView) d.scrollIntoView({ block: "nearest" });
  }
  function select(parent, label, key, options, texts) {
    const l = h("label", "", parent, label), s = h("select", "", l); s.dataset.key = key;
    const any = h("option", "", s, "any"); any.value = "";
    for (const o of options) { const op = h("option", "", s, texts ? texts(o) : lab(o)); op.value = String(o); }
    s.value = String(ST.f[key]); return s;
  }
  function filters(card, parent) {
    const box = h("div", "obs-filters", parent); box.dataset.role = "obs-filters";
    const l = h("label", "", box, "Search (id, reference, hypothesis, files)"), i = h("input", "", l); i.type = "search"; i.dataset.key = "q"; i.maxLength = 200; i.value = ST.f.q;
    i.addEventListener("keydown", (e) => { if (e.key === "Enter") { ST.f.q = i.value; ST.offset = 0; search(card); } });
    i.addEventListener("input", () => { ST.f.q = i.value; });
    const fc = ST.cat.facets;
    const on = (el, key) => el.addEventListener("change", () => { ST.f[key] = el.value; ST.offset = 0; search(card); });
    on(select(box, "Reading depth", "reading_depth", Object.keys(fc.reading_depth), (o) => `${lab(o)} (${fc.reading_depth[o]})`), "reading_depth");
    on(select(box, "Maturity of the record", "maturity", Object.keys(fc.maturity), (o) => `${o} (${fc.maturity[o]})`), "maturity");
    on(select(box, "Publication", "publication_status", Object.keys(fc.publication_status), (o) => `${lab(o)} (${fc.publication_status[o]})`), "publication_status");
    on(select(box, "Replication", "replication_status", Object.keys(fc.replication_status), (o) => `${lab(o)} (${fc.replication_status[o]})`), "replication_status");
    on(select(box, "Topic", "topic", Object.keys(fc.topics), (o) => `${o} (${fc.topics[o]})`), "topic");
    on(select(box, "Specification section", "section", Object.keys(fc.spec_sections), (o) => `section ${o} (${fc.spec_sections[o]})`), "section");
    on(select(box, "Implementation recorded", "has_implementation", ["true", "false"], (o) => (o === "true" ? "yes" : "no")), "has_implementation");
    on(select(box, "Tests recorded", "has_tests", ["true", "false"], (o) => (o === "true" ? "yes" : "no")), "has_tests");
    const so = select(box, "Sort by", "sort", ST.cat.sorts, lab); so.querySelector("option[value='']").remove(); on(so, "sort");
    const od = select(box, "Order", "order", ["asc", "desc"], (o) => (o === "asc" ? "ascending" : "descending")); od.querySelector("option[value='']").remove(); on(od, "order");
    const go = h("button", "btn small", parent, "Search"); go.type = "button"; go.dataset.role = "obs-search"; go.addEventListener("click", () => { ST.offset = 0; search(card); });
    const reset = h("button", "btn small", parent, "Reset"); reset.type = "button"; reset.style.marginLeft = "6px";
    reset.addEventListener("click", () => { Object.assign(ST.f, { q: "", reading_depth: "", maturity: "", publication_status: "", replication_status: "", topic: "", section: "", has_implementation: "", has_tests: "", sort: "id", order: "asc" }); ST.offset = 0; search(card); });
  }
  function papers(card, parent) {
    filters(card, parent);
    const out = h("div", "", parent); out.dataset.role = "obs-results";
    if (ST.busy) { note(out, "Searching…"); return; }
    if (ST.resError) { err(out, ST.resError); return; }
    if (!ST.res) { note(out, "Press Search to list the registry's papers."); return; }
    const r = ST.res;
    h("p", "note", out, `${r.total} record${r.total === 1 ? "" : "s"} · showing ${r.rows.length ? r.offset + 1 : 0}–${r.offset + r.rows.length}`).dataset.role = "obs-count";
    if (!r.rows.length) note(out, "No registry row matches these filters.");
    for (const p of r.rows) {
      const b = h("button", "obs-row", out); b.type = "button"; b.dataset.id = p.id; b.setAttribute("aria-current", String(ST.sel === p.id));
      const top = h("span", "", b); h("b", "", top, p.id + "  "); badge(top, lab(p.reading_depth), reading[p.reading_depth]); badge(top, p.maturity, p.maturity === "established" ? "good" : "warn");
      badge(top, lab(p.replication_status)); if (p.year) badge(top, String(p.year)); if (p.bundled_references > 1) badge(top, `${p.bundled_references} references in one row`, "warn");
      h("span", "obs-ref", b, p.reference);
      h("span", "hint", b, `${p.recorded_fields} of 20 fields recorded · ${p.partial_fields} partial · section ${p.spec_sections.join(", ") || NR} · tracker ${p.tracker_rows.length ? p.tracker_rows.join(", ") : "none"}`);
      b.addEventListener("click", () => openPaper(card, p.id));
    }
    const pg = h("div", "obs-pager", out);
    const prev = h("button", "", pg, "Previous"); prev.type = "button"; prev.disabled = r.offset === 0; prev.addEventListener("click", () => { ST.offset = Math.max(0, ST.offset - ST.limit); search(card); });
    const next = h("button", "", pg, "Next"); next.type = "button"; next.disabled = r.offset + r.rows.length >= r.total; next.addEventListener("click", () => { ST.offset += ST.limit; search(card); });
    if (ST.sel) detail(card, parent);
  }
  function fieldValue(parent, f) {
    if (f.status === "not_recorded") { h("p", "obs-nr", parent, NR); return; }
    const v = f.value;
    if (Array.isArray(v)) { if (!v.length) h("p", "obs-nr", parent, NR); else { const ul = h("ul", "", parent); for (const x of v) h("li", "", ul, String(x)); } } else h("p", "", parent, String(v));
    if (f.status === "partial") badge(parent, "partial: " + (f.note || "a related statement, not a complete record"), "warn");
    else if (f.note) h("p", "hint", parent, f.note);
  }
  function detail(card, parent) {
    const d = h("div", "card", parent); d.dataset.role = "obs-detail"; d.style.marginTop = "10px";
    if (ST.recError) { err(d, ST.recError); return; }
    if (!ST.rec) { note(d, "Loading the record…"); return; }
    const r = ST.rec;
    h("h4", "", d, `${r.id}: per-paper record`);
    const bs = h("div", "", d); badge(bs, "reading depth: " + lab(r.reading_depth), reading[r.reading_depth]); badge(bs, "maturity: " + r.maturity, r.maturity === "established" ? "good" : "warn"); badge(bs, "publication: " + lab(r.publication_status)); badge(bs, "replication: " + lab(r.replication_status));
    note(d, `Registry group: ${r.registry_group} · RESEARCH_REGISTRY.md line ${r.registry_line} · topics: ${r.topics.join(", ") || NR} · year: ${r.year === null ? `${NR} (${r.year_note})` : r.year}`);
    for (const f of ST.cat.fields) {
      const fld = r.fields[f.key], box = h("div", "obs-field", d); box.dataset.field = f.key;
      h("h5", "", box, f.label + (fld.status === "partial" ? "  (partial)" : ""));
      fieldValue(box, fld);
      if (fld.source) h("p", "hint", box, "Source: " + fld.source);
    }
    const tr = h("div", "obs-field", d); h("h5", "", tr, "Tracker rows that cite this paper (status of the implementing requirement, not of the paper)");
    if (!r.tracker_rows.length) h("p", "obs-nr", tr, NR); else { const ul = h("ul", "", tr); for (const t of r.tracker_rows) h("li", "", ul, `${t.id} · ${t.status} · ${t.text}`); }
    if (Q.loadWorkspaces && (r.spec_sections || []).length) {                                // navigation only: open the workspace of each specification section that cites the paper (workspaces.js)
      const ow = h("div", "obs-field", d); ow.dataset.role = "obs-workspaces"; h("h5", "", ow, "Open the workspace that implements it (navigation only)");
      Q.loadWorkspaces().then(() => { for (const sec of r.spec_sections) { const w = Q.workspaceForSection(sec); if (!w) { h("span", "hint", ow, `section ${sec}: no workspace page `); continue; } const b = h("button", "btn", ow, `${w.name} (section ${sec})`); b.type = "button"; b.dataset.role = "obs-open-workspace"; b.addEventListener("click", () => Q.openWorkspace(w.name)); } }, (e) => h("span", "hint", ow, e.message));
    }
    const dp = h("div", "obs-field", d); h("h5", "", dp, "Documentation that mentions this paper"); if (!r.documentation_pointers.length) h("p", "obs-nr", dp, NR); else { const ul = h("ul", "", dp); for (const x of r.documentation_pointers) h("li", "", ul, x); }
    note(d, r.limitations_notice);
  }

  // --------------------------------------------------------------------------------------------------------------------------------- coverage
  async function loadCoverage(card) {
    if (ST.cov) return;
    try { ST.cov = await api(P + "coverage"); ST.covError = null; } catch (e) { ST.covError = e.message; }
    draw(card);
  }
  function coverage(card, parent) {
    if (ST.covError) { err(parent, ST.covError); return; }
    if (!ST.cov) { note(parent, "Loading the coverage report…"); loadCoverage(card); return; }
    const c = ST.cov;
    note(parent, c.reading, "note");
    h("h4", "", parent, `Fields recorded across ${c.records} registry rows`);
    const sc = h("div", "obs-scroll", parent), t = h("table", "", sc), hd = h("tr", "", h("thead", "", t));
    for (const x of ["Field", "Recorded", "Partial", "Not recorded", "Share recorded"]) h("th", "", hd, x);
    const tb = h("tbody", "", t);
    for (const f of c.field_coverage) { const tr = h("tr", "", tb); h("td", "", tr, f.label); h("td", "", tr, String(f.recorded)); h("td", "", tr, String(f.partial)); h("td", "", tr, String(f.not_recorded)); const td = h("td", "", tr); const b = h("span", "obs-bar", td); h("i", "", b).style.width = Math.round(100 * f.recorded_share) + "%"; h("span", "", td, " " + pct(f.recorded_share)); }
    h("h4", "", parent, "Specification priority list");
    note(parent, "A match is a keyword match in a registry row: it says the row mentions the topic, not that it is the paper the specification has in mind (the specification cites none).");
    const sp = h("div", "obs-scroll", parent), pt = h("table", "", sp), ph = h("tr", "", h("thead", "", pt));
    for (const x of ["Topic", "Rows", "Deepest reading among rows", "Matching registry rows"]) h("th", "", ph, x);
    const pb = h("tbody", "", pt);
    for (const p of c.priority) { const tr = h("tr", "", pb); tr.dataset.priority = p.id; h("td", "", tr, p.label); h("td", "", tr, String(p.n_rows)); h("td", "", tr, p.has_row ? lab(p.deepest_reading_among_rows) : "MISSING"); h("td", "", tr, p.matched_rows.slice(0, 12).join(", ") + (p.matched_rows.length > 12 ? " …" : "")); }
    h("h4", "", parent, "Foundational authors");
    const sf = h("div", "obs-scroll", parent), ft = h("table", "", sf), fh = h("tr", "", h("thead", "", ft));
    for (const x of ["Authors", "Rows", "Readings in those rows", "Registry rows"]) h("th", "", fh, x);
    const fb = h("tbody", "", ft);
    for (const p of c.foundational) { const tr = h("tr", "", fb); tr.dataset.author = p.id; h("td", "", tr, p.label); h("td", "", tr, String(p.n_rows)); h("td", "", tr, p.has_row ? p.readings.map(lab).join(", ") : "MISSING"); h("td", "", tr, p.matched_rows.slice(0, 10).join(", ")); }
    const li = c.link_integrity;
    note(parent, `Link integrity: ${li.code_tokens} implementation tokens named, ${li.code_tokens_unresolved_or_ambiguous} not resolved to one file; ${li.symbols_checked} symbols looked up in their files, ${li.symbols_not_found.length} not found; ${c.records_without_implementation.length} rows name no implementation, ${c.records_without_tests.length} name no tests; ${c.bundled_rows.length} rows bundle several references.`);
  }

  // ------------------------------------------------------------------------------------------------------------------------------ verification
  async function loadVerification(card) {
    stop();
    try { ST.ver = await api(P + "verification"); ST.verError = null; } catch (e) { ST.verError = e.message; ST.ver = null; draw(card); return; }
    if (ST.ver.state === "computing") { ST.timer = setTimeout(() => { if (document.body.contains(card)) loadVerification(card); }, 2000); }
    draw(card);
  }
  const bucket = (n) => (n === 0 ? "obs-h0" : n < 5 ? "obs-h1" : n < 20 ? "obs-h2" : "obs-h3");
  function verification(card, parent) {
    if (ST.verError) { err(parent, ST.verError); return; }
    if (!ST.ver) { note(parent, "Loading…"); loadVerification(card); return; }
    if (ST.ver.state === "computing") { const pr = ST.ver.progress || {}, p = note(parent, `Scanning the repository's tests${pr.files_total ? `: ${pr.files_done} of ${pr.files_total} files (${pr.tests_found} tests so far)` : ""}. This takes several seconds the first time.`, "note"); p.dataset.role = "obs-computing"; return; }
    if (ST.ver.state === "error") { err(parent, "The scan failed: " + ST.ver.error); return; }
    const v = ST.ver, t = v.totals;
    note(parent, v.reading, "note");
    const row = h("div", "obs-pager", parent);
    for (const [k, l] of [["categories", "15 test categories"], ["techniques", "Techniques where applicable"], ["empirical", "Empirical-strategy requirements"]]) { const b = h("button", "", row, l); b.type = "button"; b.dataset.matrix = k; b.setAttribute("aria-selected", String(ST.matrix === k)); b.style.fontWeight = ST.matrix === k ? "700" : "400"; b.addEventListener("click", () => { ST.matrix = k; draw(card); }); }
    const ks = h("label", "", row, "Families "), sel = h("select", "", ks); sel.dataset.key = "kind"; for (const [k, l] of [["model", "model families"], ["infrastructure", "infrastructure families"], ["all", "all"]]) { const o = h("option", "", sel, l); o.value = k; }
    sel.value = ST.kind; sel.addEventListener("change", () => { ST.kind = sel.value; draw(card); });
    note(parent, `${t.tests_scanned} tests in ${t.test_files} files; ${t.tests_with_any_family} reach a code family; ${t.tests_with_no_category_tag} carry no category tag. Model families: ${t.model_cells_with_a_tagged_test} of ${t.model_cells_total} family × category cells have at least one tagged test (${t.model_cells_thin} of them only 1-2, which can be false positives alone: hints, not coverage; ${t.model_cells_supported} have 3 or more); model families with no direct test: ${t.model_families_with_no_direct_test.length ? t.model_families_with_no_direct_test.join(", ") : "none"}. Property-based (hypothesis) tests: ${t.property_based_tests}.`);
    const cols = v[ST.matrix === "categories" ? "categories" : ST.matrix === "techniques" ? "techniques" : "empirical_requirements"];
    const fams = v.families.filter((f) => (ST.kind === "all" || f.kind === ST.kind) && (ST.matrix !== "empirical" || f.empirical_family));
    const sc = h("div", "obs-scroll", parent); sc.dataset.role = "obs-matrix";
    const tb = h("table", "", sc), hd = h("tr", "", h("thead", "", tb));
    h("th", "", hd, "Family"); h("th", "", hd, "Tests"); for (const c of cols) { const th = h("th", "", hd, c.label); th.title = c.key; }
    h("th", "", hd, "Tracker rows (verified)");
    const body = h("tbody", "", tb);
    const mpg = v.measured_precision && v.measured_precision[ST.matrix] && v.measured_precision[ST.matrix].per_tag;
    if (mpg) { const tr = h("tr", "", body); tr.dataset.role = "obs-tag-precision"; h("td", "", tr, "Tag precision (correct / judged)"); h("td", "", tr, ""); for (const c of cols) { const x = mpg[c.key]; h("td", "", tr, x ? `${x[0]}/${x[1]}` : "not judged"); } h("td", "", tr, ""); }
    for (const f of fams) {
      const tr = h("tr", "", body); tr.dataset.family = f.family;
      const nm = h("td", "", tr); const lk = h("button", "", nm, f.family); lk.type = "button"; lk.style.cssText = "background:none;border:0;cursor:pointer;color:var(--accent);padding:0;font:inherit"; lk.addEventListener("click", () => openFamily(card, f.family));
      h("td", "", tr, String(f.tests_direct));
      for (const c of cols) { const n = f[ST.matrix][c.key]; h("td", bucket(n), tr, String(n)); }
      h("td", "", tr, `${f.tracker.rows} (${f.tracker_verified_rows})`);
    }
    if (!fams.length) note(parent, "No family of this kind has the requirement list (the empirical-strategy list applies to strategy-bearing families only).");
    note(parent, "Shading: orange = no tagged test found (a gap, or a miss of the tagging rules); blue = 1-4, 5-19, 20 or more tagged tests. Counts are numbers of tests, not a measure of adequacy.");
    const mp = v.measured_precision;
    if (mp) { const d = h("details", "", parent); d.dataset.role = "obs-precision"; h("summary", "", d, "How reliable are the tags?"); const l = [`Test categories: ${mp.categories.correct} of ${mp.categories.judged} judged tags correct (precision ${mp.categories.precision}).`, `Techniques: ${mp.techniques.correct} of ${mp.techniques.judged} (precision ${mp.techniques.precision}).`, `Empirical requirements: ${mp.empirical.correct} of ${mp.empirical.judged} (precision ${mp.empirical.precision}).`];
      if (mp.category_recall) l.push(`Category recall on a random sample of ${mp.category_recall.tests} tests: ${mp.category_recall.found} of ${mp.category_recall.true_tags} tags a reader would assign were found (${mp.category_recall.recall}).`);
      l.push(mp.note); for (const x of l) h("p", "hint", d, x); }
    if (ST.fam) familyPanel(card, parent);
  }
  async function openFamily(card, name) {
    ST.fam = name; ST.famData = null; draw(card);
    try { const r = await api(P + "verification/family?name=" + encodeURIComponent(name)); ST.famData = r.family_detail || null; } catch (e) { ST.famData = { error: e.message }; }
    draw(card);
  }
  function familyPanel(card, parent) {
    const d = h("div", "card", parent); d.dataset.role = "obs-family"; d.style.marginTop = "10px";
    const f = ST.famData; if (!f) { note(d, "Loading…"); return; } if (f.error) { err(d, f.error); return; }
    h("h4", "", d, `${f.family} (${f.kind})`);
    note(d, `${f.tests_direct} tests reach this family directly; ${f.tests_file_level_only} more are in files that import it without a test reaching it (not counted). ${f.modules} modules, ${f.modules_without_direct_test.length} without a direct test. Tracker: ${f.tracker.rows} rows (${Object.entries(f.tracker.status).map(([k, n]) => `${k}: ${n}`).join("; ") || "none"}). Tagged tests do not make a family verified; only the tracker's independently verified rows do.`);
    if (f.modules_without_direct_test.length) { const dt = h("details", "", d); h("summary", "", dt, "Modules with no test that reaches them"); h("p", "hint", dt, f.modules_without_direct_test.join(", ")); }
    const ex = h("details", "", d); h("summary", "", ex, "Example tests per category"); for (const [k, list] of Object.entries(f.examples)) { if (!list.length) continue; h("h5", "", ex, lab(k)); const ul = h("ul", "", ex); for (const x of list) h("li", "hint", ul, `${x.file}::${x.name}`); }
    const gaps = f.category_gaps; note(d, gaps.length ? `No tagged test found for: ${gaps.map(lab).join(", ")}.` : "Every category has at least one tagged test.");
  }

  // ------------------------------------------------------------------------------------------------------------------------------------ shell
  function draw(card) {
    card = document.querySelector("[data-role=obs-card]") || card;                           // the page may have redrawn and mounted a fresh card: always draw into the live one
    if (!card.isConnected) return;
    const keep = document.activeElement && document.activeElement.dataset && document.activeElement.dataset.key === "q" ? document.activeElement : null;
    card.replaceChildren();
    h("h3", "", card, "Research Observatory");
    note(card, "A structured, searchable record of the papers behind the implementation, built from RESEARCH_REGISTRY.md, and a coverage matrix of the repository's own tests. Nothing here is fetched or invented: a field the registry does not state reads NOT RECORDED, and a tagged test is not a verified model.");
    if (ST.catError) { err(card, ST.catError); return; }
    if (!ST.cat) { note(card, "Loading…"); return; }
    const tabs = h("div", "obs-tabs", card); tabs.setAttribute("role", "tablist");
    for (const [k, l] of [["papers", "Papers"], ["coverage", "Registry coverage"], ["verification", "Verification coverage"]]) { const b = h("button", "", tabs, l); b.type = "button"; b.dataset.tab = k; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", String(ST.tab === k)); b.addEventListener("click", () => { ST.tab = k; if (k !== "verification") stop(); if (k === "papers" && !ST.res) search(card); else draw(card); }); }
    const body = h("div", "", card); body.dataset.role = "obs-body";
    if (ST.tab === "papers") papers(card, body); else if (ST.tab === "coverage") coverage(card, body); else verification(card, body);
    if (keep) { const i = card.querySelector("input[data-key=q]"); if (i) i.focus(); }
  }
  function mount() {
    const root = document.querySelector(ROOT_SEL); if (!root || root.querySelector("[data-role=obs-card]")) return;
    css();
    const card = h("div", "card", root); card.dataset.role = "obs-card"; card.style.marginTop = "20px"; card.style.gridColumn = "1 / -1";
    draw(card); loadCatalog(card);
  }
  const arm = () => {
    const root = document.querySelector(ROOT_SEL); if (!root) return false;
    mount();
    new MutationObserver(() => { if (!root.querySelector("[data-role=obs-card]")) mount(); }).observe(root, { childList: true });
    return true;
  };
  if (!arm()) document.addEventListener("DOMContentLoaded", arm);
})();
