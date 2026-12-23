/* Research data infrastructure cards (PHASE_II section 24). Mounted on the Data health page by health.js (``Q.dataPlatformCard(root, dataset)``).

   Two cards, both drawn from server answers (src/webapp/dataplatform_api.py): the provider registry (one row per provider and dataset: origin class, licence and rights with unknown = denied, quarantine, capability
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

  Q.dataPlatformCard = async (root, dataset) => { await registryCard(root); await qualityCard(root, dataset); };
})();
