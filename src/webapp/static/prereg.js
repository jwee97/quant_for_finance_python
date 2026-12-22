/* Prospective-holdout pre-registration status (owner decision 4): a read-only card on the Research Evidence page (#evidence), next to the Research Observatory.

   Shows the plan's state (draft / awaiting owner approval / frozen / consumed), the headline design, the recomputed hash and rule checks, the consumed-holdout classification and the blockers, and lets you
   ask whether a use of an asset and period is allowed for a purpose (the backend refuses confirmatory use of the consumed NVDA/MU holdout). Nothing here freezes, approves or opens a holdout.
   Mounted without touching the page script: a MutationObserver puts the card back when the page redraws. Every string from the server goes in with textContent. */
(() => {
  "use strict";
  const Q = window.QL;
  if (!Q || !Q.h) return;
  const { h, api } = Q;
  const ROOT_SEL = "#evidence";
  const ST = { data: null, error: null, busy: false, use: { assets: "NVDA, MU", start: "2020-01-02", end: "2021-12-31", purpose: "confirmatory" }, useRes: null, useErr: null, useBusy: false };
  let seq = 0;
  const STYLE_ID = "prereg-style";
  const css = () => {
    if (document.getElementById(STYLE_ID)) return;
    const st = document.createElement("style"); st.id = STYLE_ID;
    st.textContent = [
      "[data-role=prereg-card] { min-width: 0; max-width: 100%; box-sizing: border-box; }",
      "[data-role=prereg-card] .pr-badge { display: inline-block; font-size: 12px; border: 1px solid var(--axis); border-radius: 999px; padding: 1px 9px; margin-right: 6px; }",
      "[data-role=prereg-card] .pr-badge.warn { color: var(--warn); border-color: var(--warn); } [data-role=prereg-card] .pr-badge.good { color: var(--good-text); border-color: var(--good-text); }",
      "[data-role=prereg-card] .pr-scroll { max-width: 100%; overflow-x: auto; } [data-role=prereg-card] table { border-collapse: collapse; font-size: 12px; } [data-role=prereg-card] th, [data-role=prereg-card] td { border-bottom: 1px solid var(--border); padding: 3px 8px; text-align: left; overflow-wrap: anywhere; }",
      "[data-role=prereg-card] .pr-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; margin: 8px 0; } [data-role=prereg-card] .pr-grid label { display: flex; flex-direction: column; gap: 2px; font-size: 12px; min-width: 0; }",
      "[data-role=prereg-card] .pr-grid input, [data-role=prereg-card] .pr-grid select { width: 100%; min-width: 0; box-sizing: border-box; }",
      "[data-role=prereg-card] p, [data-role=prereg-card] li { overflow-wrap: anywhere; }",
    ].join("\n");
    document.head.appendChild(st);
  };
  const note = (p, t) => h("p", "hint", p, t);
  const err = (p, t) => h("div", "banner err", p, t);
  const badge = (p, t, cls) => { const b = h("span", "pr-badge" + (cls ? " " + cls : ""), p, t); return b; };

  async function load(card) {
    const mine = ++seq; ST.busy = true; ST.error = null; draw(card);
    try { const r = await api("/api/prereg/status"); if (mine !== seq) return; ST.data = r; }
    catch (e) { if (mine !== seq) return; ST.error = e.message || String(e); }
    ST.busy = false; draw(card);
  }
  async function classify(card) {
    ST.useBusy = true; ST.useErr = null; ST.useRes = null; draw(card);
    try {
      const u = ST.use;
      ST.useRes = await api("/api/prereg/classify", { assets: u.assets.split(/[\s,;]+/).filter(Boolean), start: u.start, end: u.end, purpose: u.purpose });
    } catch (e) { ST.useErr = e.message || String(e); }
    ST.useBusy = false; draw(card);
  }
  function table(parent, head, rows) {
    const wrap = h("div", "pr-scroll", parent), t = h("table", "", wrap), tr = h("tr", "", h("thead", "", t));
    for (const c of head) h("th", "", tr, c);
    const body = h("tbody", "", t);
    for (const r of rows) { const row = h("tr", "", body); for (const c of r) h("td", "", row, String(c)); }
  }
  function draw(card) {
    card.replaceChildren();
    h("h3", "", card, "Prospective holdout pre-registration");
    note(card, "Read-only status of the pre-registered plan for a prospective test on a point-in-time semiconductor universe. A draft plan is a proposal, not evidence: the holdout it describes does not exist until after the freeze. This card never freezes, approves or opens a holdout.");
    if (ST.error) { err(card, ST.error); const b = h("button", "", card, "Retry"); b.type = "button"; b.addEventListener("click", () => load(card)); return; }
    if (!ST.data) { note(card, "Loading…"); return; }
    const d = ST.data, top = h("p", "", card); top.dataset.role = "prereg-state";
    badge(top, d.status_label, d.status === "frozen" ? "good" : "warn");
    badge(top, d.frozen ? "freeze record present" : "no freeze record", d.frozen ? "good" : "warn");
    badge(top, d.verified ? "hash and rule checks pass" : "verification FAILED", d.verified ? "good" : "warn");
    badge(top, d.evidence_kind);
    h("p", "", card, `${d.plan_id} v${d.version}. ${d.status_note || ""}`);
    h("h4", "", card, "Blockers");
    const bl = h("ul", "", card); bl.dataset.role = "prereg-blockers";
    for (const b of d.blockers) h("li", "", bl, b);
    h("p", "", card, "Empirical requirement: " + d.empirical_requirement);
    h("h4", "", card, "Design (headline)");
    const g = d.design, ul = h("ul", "", card);
    for (const [k, v] of [["Hypothesis", g.hypothesis], ["Claim rule", g.claim_rule], ["Primary endpoints", g.primary_endpoints.join(" | ")], ["Universe rule", g.universe_rule], ["Minimum names", g.universe_minimum_names],
      ["Separately reported subgroup", g.subgroup.join(", ")], ["Holdout start rule", g.holdout_start_rule], ["Holdout length (decisions)", g.holdout_length_decisions], ["Power", g.power_note], ["Stopping", g.stopping], ["On breach", g.consumption]]) h("li", "", ul, `${k}: ${v}`);
    h("h4", "", card, "Consumed holdouts (permanently unavailable for confirmatory testing)");
    const ch = h("div", "", card); ch.dataset.role = "prereg-consumed";
    if (!d.consumed_classification_readable) err(ch, "The consumed-holdout classification cannot be read: every confirmatory use is refused.");
    table(ch, ["id", "status", "confirmatory use", "permitted", "assets", "covers"], d.consumed_holdouts.map((c) => [c.holdout_id, c.status, c.confirmatory_use, c.permitted_use.join(", "), c.assets.join(", "), `${c.covers_from} to ${c.covers_through}`]));
    for (const c of d.consumed_holdouts) note(ch, c.covers_note);
    h("h4", "", card, "Hash and rule verification (recomputed now)");
    const vh = h("div", "", card); vh.dataset.role = "prereg-checks";
    table(vh, ["check", "result", "detail"], d.checks.map((c) => [c.check, c.ok ? "pass" : "FAIL", c.detail]));
    h("p", "", card, `Plan text sha256: ${d.text_sha256 || "n/a"}`);
    h("p", "", card, `Plan content sha256: ${d.plan_content_sha256}`);
    if (d.freeze_record) h("p", "", card, `Freeze record sha256: ${d.freeze_record.record_sha256}; frozen at ${d.freeze_record.frozen_at}; holdout starts ${d.freeze_record.holdout_start}`);
    h("h4", "", card, "May this use be made?");
    const grid = h("div", "pr-grid", card);
    for (const [k, label] of [["assets", "Assets (comma separated)"], ["start", "From"], ["end", "To"]]) {
      const l = h("label", "", grid, label), i = h("input", "", l); i.type = "text"; i.value = ST.use[k]; i.dataset.key = k; i.addEventListener("input", () => { ST.use[k] = i.value; });
    }
    const pl = h("label", "", grid, "Purpose"), ps = h("select", "", pl); ps.dataset.key = "purpose";
    for (const [v, t] of [["confirmatory", "confirmatory"], ["prospective_confirmatory", "prospective confirmatory"], ["retrospective", "retrospective (labelled)"], ["exploratory", "exploratory (labelled)"]]) { const o = h("option", "", ps, t); o.value = v; if (ST.use.purpose === v) o.selected = true; }
    ps.addEventListener("change", () => { ST.use.purpose = ps.value; });
    const run = h("button", "", card, ST.useBusy ? "Checking…" : "Check"); run.type = "button"; run.dataset.role = "prereg-check"; run.disabled = ST.useBusy; run.addEventListener("click", () => classify(card));
    const out = h("div", "", card); out.dataset.role = "prereg-use-out";
    if (ST.useErr) err(out, ST.useErr);
    else if (ST.useRes) {
      const r = ST.useRes;
      if (r.allowed) { h("div", "banner ok", out, r.required_label ? `Allowed only with this label: ${r.required_label}` : "Allowed: no consumed holdout overlaps."); }
      else err(out, `Refused: ${r.refusal}`);
    }
    const rf = h("button", "", card, "Refresh status"); rf.type = "button"; rf.addEventListener("click", () => load(card));
  }
  function mount() {
    const root = document.querySelector(ROOT_SEL); if (!root || root.querySelector("[data-role=prereg-card]")) return;
    css();
    const card = h("div", "card", root); card.dataset.role = "prereg-card"; card.style.marginTop = "20px"; card.style.gridColumn = "1 / -1";
    if (ST.data) draw(card); else load(card);
  }
  const arm = () => {
    const root = document.querySelector(ROOT_SEL); if (!root) return false;
    mount();
    new MutationObserver(() => { if (!root.querySelector("[data-role=prereg-card]")) mount(); }).observe(root, { childList: true });
    return true;
  };
  if (!arm()) document.addEventListener("DOMContentLoaded", arm);
})();
