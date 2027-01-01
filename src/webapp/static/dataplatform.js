/* Research data infrastructure cards (PHASE_II section 24). Mounted on the Data health page by health.js (``Q.dataPlatformCard(root, dataset)``).

   Three cards, all drawn from server answers (src/webapp/dataplatform_api.py): the licence gate (every export and writer path, rights by dataset with reviewer and clause, the shadow log; provenance labelled), the provider registry (one row per provider and dataset: origin class, licence and rights with unknown = denied, quarantine, capability
   evidence) and the data-quality dimension x check matrix of the chosen dataset. No composite score is shown; the legacy quality score is labelled an uncalibrated heuristic. Whatever the server sends goes in
   with textContent. Nothing here fetches from a provider, deletes or repairs data. */
(() => {
  "use strict";
  const Q = window.QL, { h, api } = Q;
  const CAP = { verified_live: "Verified live", verified_recorded: "Verified from a recorded response", mock_tested: "Mock tested only", subscription_blocked: "Subscription blocked", unsupported: "Unsupported", not_tested: "Not tested" };
  const ORIGIN = { historical: "Historical", live_observation: "Live observation", user_provided: "User provided", synthetic: "Synthetic" };

  async function registryCard(root) {
    const card = h("div", "card", root); card.dataset.role = "dataplatform-registry"; h("h3", "", card, "Provider registry and licences");
    h("p", "sub", card, "One row per provider and dataset. A right that is unknown is denied; a dataset whose redistribution is not confirmed is quarantined from publication and export. This is an engineering record, not legal advice.");
    let r; try { r = await api("/api/dataplatform/registry"); } catch (e) { h("p", "hint", card, "Could not be read: " + e.message); return; }
    const k = h("div", "kpis", card);
    Q.tile(k, "Rows", String(r.licence_summary.rows)); Q.tile(k, "Terms verified", String(r.licence_summary.verified)); Q.tile(k, "Redistribution confirmed", String(r.licence_summary.redistribution_yes));
    Q.tile(k, "Quarantined", String(r.licence_summary.quarantined), { dir: r.licence_summary.quarantined ? "down" : "" });
    Q.simpleTable(card, [{ label: "Provider", get: (x) => x.provider }, { label: "Dataset", get: (x) => x.dataset }, { label: "Origin", get: (x) => ORIGIN[x.origin] || x.origin },
      { label: "Capability", get: (x) => CAP[x.capability_status] + (x.evidence.stale ? " (downgraded: older than 30 days)" : "") },
      { label: "Block observed", get: (x) => (x.evidence.observed_block ? `${x.evidence.observed_block.outcome}${x.evidence.observed_block.http_status ? " HTTP " + x.evidence.observed_block.http_status : ""} on ${x.evidence.observed_block.probed_at}` : "") },
      { label: "Terms", get: (x) => (x.licence.verified ? "read " + x.licence.terms_read_on : "NOT VERIFIED") }, { label: "Redistribution", get: (x) => x.licence.redistribution },
      { label: "Quarantined", get: (x) => (x.quarantined ? "yes" : "no") }, { label: "PIT", get: (x) => x.pit_capability }], r.rows);
    for (const n of r.notes) h("p", "hint", card, n);
  }

  async function qualityCard(root, dataset) {
    const card = h("div", "card", root); card.dataset.role = "dataplatform-quality"; h("h3", "", card, "Data quality by dimension");
    h("p", "sub", card, "Counts per check on six dimensions. There is no composite score, and nothing is deleted or repaired. The older single quality score, where it is shown, is an uncalibrated heuristic.");
    let r; try { r = await api("/api/dataplatform/quality?dataset=" + encodeURIComponent(dataset || "platform")); } catch (e) { h("p", "hint", card, "Could not be read: " + e.message); return; }
    const rows = [];
    if (r.empty) { h("p", "empty-note", card, "This dataset holds no series yet, so there is nothing to check."); h("p", "hint", card, r.score_note); return; }
    for (const d of r.dimensions) for (const [chk, v] of Object.entries(r.matrix[d])) rows.push({ d, chk, ...v });
    Q.simpleTable(card, [{ label: "Dimension", get: (x) => x.d }, { label: "Check", get: (x) => x.chk.replace(/_/g, " ") }, { label: "Series checked", num: true, get: (x) => String(x.series_applicable) },
      { label: "Series flagged", num: true, get: (x) => String(x.series_flagged) }, { label: "Observations flagged", num: true, get: (x) => String(x.n_flagged) }, { label: "Worst", get: (x) => x.worst_severity }], rows);
    h("p", "hint", card, r.score_note);
  }

  async function gateCard(root) {
    const card = h("div", "card", root); card.dataset.role = "dataplatform-gate"; h("h3", "", card, "Licence gate: export and publication paths");
    h("p", "sub", card, "Where data can leave the working tree, the operation each place performs, and what the licence gate would refuse. Unknown is denied. In shadow mode (the default) nothing is refused and no response changes; the date enforcement becomes the default is an owner decision. Not legal advice.");
    let r; try { r = await api("/api/dataplatform/gate"); } catch (e) { h("p", "hint", card, "Could not be read: " + e.message); return; }
    const k = h("div", "kpis", card), sm = r.summary;
    Q.tile(k, "Mode", r.mode.mode + " (" + r.mode.source + ")"); Q.tile(k, "Paths", String(sm.paths)); Q.tile(k, "Would refuse", String(sm.paths_would_refuse), { dir: sm.paths_would_refuse ? "down" : "" });
    Q.tile(k, "Already wired", String(sm.paths_wired)); Q.tile(k, "Rows quarantined", sm.rows_quarantined + " of " + sm.rows); Q.tile(k, "Unrouted paths found", r.scan.unrouted ? String(r.scan.unrouted.length) : "scan pending", { dir: r.scan.unrouted && r.scan.unrouted.length ? "down" : "" });
    h("p", "hint", card, "Paths (" + r.provenance.paths + "). Decisions: " + r.provenance.decisions + ".");
    Q.simpleTable(card, [{ label: "Path", get: (x) => x.id }, { label: "Kind", get: (x) => x.kind }, { label: "Operation", get: (x) => (x.operations.length ? x.operations.join(", ") : "none") },
      { label: "Datasets declared", get: (x) => (x.datasets.length ? x.datasets.join(", ") : "none: scope unknown") }, { label: "Calls the gate", get: (x) => (x.wired ? "yes" : "no") },
      { label: "Gate would", get: (x) => (x.decision.would_refuse ? "refuse" : "allow") }, { label: "Provenance", get: () => "evaluated" }], r.paths);
    h("p", "hint", card, "Rights by dataset (" + r.provenance.rows + ").");
    Q.simpleTable(card, [{ label: "Dataset", get: (x) => x.key }, { label: "Terms", get: (x) => (x.verified ? "read " + x.reviewed_on : "UNREAD") }, { label: "Reviewer", get: (x) => x.reviewer || "none" },
      { label: "Clause", get: (x) => x.clause_ref || "none" }, ...r.operations.filter((o) => o !== "attribution").map((o) => ({ label: o.replace(/_/g, " "), get: (x) => (x.ops[o] ? "yes" : "denied") })),
      { label: "Quarantined", get: (x) => (x.quarantined ? "yes" : "no") }], r.rows);
    h("p", "hint", card, "Shadow log (" + r.provenance.log + ").");
    if (!r.log.length) { h("p", "empty-note", card, "No guarded call has been recorded in this process."); return; }
    Q.simpleTable(card, [{ label: "At (UTC)", get: (x) => x.at }, { label: "Path", get: (x) => x.path_id }, { label: "Mode", get: (x) => x.mode }, { label: "Would refuse", get: (x) => (x.would_refuse ? "yes" : "no") },
      { label: "Reason", get: (x) => (x.refusals[0] ? x.refusals[0].reason : "") }, { label: "Provenance", get: (x) => x.provenance }], r.log);
  }

  Q.dataPlatformCard = async (root, dataset) => { await registryCard(root); await gateCard(root); await qualityCard(root, dataset); };
})();
