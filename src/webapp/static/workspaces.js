/* The research-workspace overview page and the hand-offs between workspaces (MASTER_SPEC section 22: workspaces behave as one product).

   * The page "Research workspaces" lists every workspace, where it lives (a link to its page, a deep link that survives reload and the back button) and the status of the requirements it implements EXACTLY as
     the project tracker records them (GET /api/workspaces/status: counts by status, the reason of every Blocked row). Read-only; nothing is computed or inferred here.
   * Q.handoff carries SETTINGS from one workspace to another (never a result passed off as the receiver's own): the sender names the receiver, the provenance of what it carries and a fingerprint of the request that
     produced it; the table GET /api/workspaces/handoffs says which provenance each receiver accepts, and a hand-off with another one is REFUSED with the reason. The receiver applies what it can use, shows a banner
     saying where it came from, and refuses (visibly) a value it does not offer. Nothing handed over is simulated-as-real: the labels travel with it.
   * Q.openWorkspace(name | section) opens the page of a workspace (the Research Observatory uses it to open the workspace that implements a paper's specification section).
   Server text goes in with textContent only. */
(() => {
  "use strict";
  const Q = window.QL;
  if (!Q || !Q.h || !Q.registerPage) return;
  const { h, api } = Q;
  let STATUS = null, HANDOFFS = null, LOADING = null;

  const load = () => LOADING || (LOADING = Promise.all([api("/api/workspaces/status"), api("/api/workspaces/handoffs")]).then(([s, t]) => { STATUS = s; HANDOFFS = t.handoffs; return s; }, (e) => { LOADING = null; throw e; }));
  const byName = (n) => STATUS && STATUS.workspaces.find((w) => w.name === n);

  /* a 53-bit fingerprint (cyrb53) of the canonical JSON of a request: it identifies WHICH request produced the carried settings; it is not a security hash */
  function fingerprint(obj) {
    const canon = (v) => (Array.isArray(v) ? v.map(canon) : v && typeof v === "object" ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, canon(v[k])])) : v);
    const s = JSON.stringify(canon(obj)); let a = 0xdeadbeef, b = 0x41c6ce57;
    for (let i = 0; i < s.length; i++) { const c = s.charCodeAt(i); a = Math.imul(a ^ c, 2654435761); b = Math.imul(b ^ c, 1597334677); }
    a = Math.imul(a ^ (a >>> 16), 2246822507) ^ Math.imul(b ^ (b >>> 13), 3266489909); b = Math.imul(b ^ (b >>> 16), 2246822507) ^ Math.imul(a ^ (a >>> 13), 3266489909);
    return (4294967296 * (2097151 & b) + (a >>> 0)).toString(16).padStart(14, "0");
  }

  /* SHA-256 of a text (UTF-8), synchronous: a long carried value travels as '#sha256:<hex>:<characters>' so the receiver compares CONTENT, not length */
  function sha256(text) {
    const K = new Uint32Array(64), H = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
    for (let i = 0, n = 2; i < 64; n++) { let p = true; for (let d = 2; d * d <= n; d++) if (n % d === 0) { p = false; break; } if (p) { K[i++] = Math.floor((Math.cbrt(n) % 1) * 4294967296); } }
    const bytes = new TextEncoder().encode(text), len = bytes.length, padded = new Uint8Array(((len + 9 + 63) >> 6) << 6); padded.set(bytes); padded[len] = 0x80;
    const dv = new DataView(padded.buffer); dv.setUint32(padded.length - 8, Math.floor((len * 8) / 4294967296)); dv.setUint32(padded.length - 4, (len * 8) >>> 0);
    const W = new Uint32Array(64), rr = (x, n) => (x >>> n) | (x << (32 - n));
    for (let o = 0; o < padded.length; o += 64) {
      for (let i = 0; i < 16; i++) W[i] = dv.getUint32(o + 4 * i);
      for (let i = 16; i < 64; i++) { const a = W[i - 15], b = W[i - 2]; W[i] = (W[i - 16] + (rr(a, 7) ^ rr(a, 18) ^ (a >>> 3)) + W[i - 7] + (rr(b, 17) ^ rr(b, 19) ^ (b >>> 10))) >>> 0; }
      let [a, b, c, d, e, f, g, hh] = H;
      for (let i = 0; i < 64; i++) {
        const t1 = (hh + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + W[i]) >>> 0, t2 = ((rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) >>> 0;
        hh = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
      }
      H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += hh;
    }
    return [...H].map((x) => x.toString(16).padStart(8, "0")).join("");
  }
  /* the length the server counts: Python str length is in code points, JS .length in UTF-16 units */
  const codePoints = (t) => { let n = 0; for (const _ of t) n++; return n; };

  let PENDING = null;
  const handoff = {
    fingerprint, sha256,
    /* send({ id, to, fields, provenance, request, label }): checks the table, stores the payload, opens the receiver's page. Returns { ok, reason }. */
    async send(msg) {
      let rule;
      try { await load(); rule = HANDOFFS.find((x) => x.id === msg.id); } catch (e) { return { ok: false, reason: "the hand-off table could not be read: " + e.message }; }
      if (!rule) return { ok: false, reason: "unknown hand-off " + msg.id };
      if (!rule.accepts.includes("any") && !rule.accepts.includes(msg.provenance)) { const reason = `${rule.to} does not accept ${msg.provenance} data from ${rule.from}` + (rule.why_refused ? ` (${rule.why_refused})` : ""); Q.toast(reason); return { ok: false, reason }; }
      const extra = Object.keys(msg.fields || {}).filter((k) => !rule.fields.includes(k));
      if (extra.length) { const reason = `${msg.id} does not carry ${extra.join(", ")}`; Q.toast(reason); return { ok: false, reason }; }
      PENDING = { id: msg.id, from: rule.from, to: rule.to, fields: { ...msg.fields }, expect: msg.expect || null, provenance: msg.provenance, fingerprint: msg.request ? fingerprint(msg.request) : null, label: msg.label || "", target: rule.target || null, note: msg.note || rule.carries || "" };
      const ws = byName(rule.to); if (ws) Q.showTab(ws.page);
      setTimeout(() => window.dispatchEvent(new CustomEvent("ql-handoff", { detail: { to: rule.to } })), 0);                 // the receiving card redraws and takes it
      return { ok: true, reason: "" };
    },
    /* take(receiverName): the pending hand-off for this receiver (once), or null */
    take(receiver) { if (PENDING && PENDING.to === receiver) { const p = PENDING; PENDING = null; return p; } return null; },
    pending: () => PENDING,
  };
  /* applyHandoffFields(kind, vals, fields, applied, refused): write each handed setting into the receiver's values IF the kind has such a control and the value fits it (option, range, type, length); anything else is
     listed in `refused` with the reason. Settings the hand-off does not name are left exactly as they are. */
  Q.applyHandoffFields = (kd, vv, fields, applied, refused) => {
    for (const [k, val] of Object.entries(fields)) {
      const f = kd.fields.find((x) => x.key === k);
      if (!f) refused.push([k, val, "this analysis has no such setting"]);
      else if (f.type === "select" && !f.options.includes(val)) refused.push([k, val, "not an option here"]);
      else if ((f.type === "number" || f.type === "int") && (typeof val !== "number" || !isFinite(val) || (f.lo !== undefined && f.lo !== null && val < f.lo) || (f.hi !== undefined && f.hi !== null && val > f.hi) || (f.type === "int" && !Number.isInteger(val)))) refused.push([k, val, `outside ${f.lo ?? "-inf"} to ${f.hi ?? "inf"}`]);
      else if (f.type === "check" && typeof val !== "boolean") refused.push([k, val, "not a yes/no setting"]);
      else if (f.type === "text" && (typeof val !== "string" || val.length > (f.hi || 200))) refused.push([k, String(val).slice(0, 40), "too long for this setting"]);
      else { vv[k] = val; applied.push([k, typeof val === "string" && val.length > 40 ? val.slice(0, 37) + "..." : val]); }
    }
  };
  /* handoffPayload(ho, applied): the `handoff` object the receiving API checks against the table (server-side enforcement; the checks above are a convenience). `applied` is the list of [key, value] the receiver really
     applied: only those are claimed as carried. A long text value is represented by its SHA-256 and length (the server compares content), so a path or a panel is not sent twice. */
  Q.handoffPayload = (ho, applied) => {
    const fields = {}; for (const [k, v] of applied || []) { const full = ho.fields[k]; fields[k] = typeof full === "string" && full.length > 200 ? `#sha256:${sha256(full)}:${codePoints(full)}` : full; }
    const b = { id: ho.id, provenance: ho.provenance, fields, label: String(ho.label || "").slice(0, 160).replace(/[^\x20-\x7e]/g, " ") };
    if (ho.fingerprint) b.sender_fingerprint = ho.fingerprint;
    if (ho.expect && Object.keys(ho.expect).length) b.expect = ho.expect;
    return b;
  };
  /* handoffCheckCard(parent, rec, role): what the receiving API recorded about an accepted hand-off (fingerprint of the exact request, the checks made, carried values changed afterwards) */
  Q.handoffCheckCard = (parent, rec, role) => {
    const c = h("div", "card", parent); c.dataset.role = role || "handoff-check"; h("h4", "", c, `Hand-off ${rec.id} accepted by the receiving API`);
    h("p", "hint", c, `${rec.from} to ${rec.to}; provenance ${rec.provenance}; request fingerprint ${rec.request_fingerprint}${rec.sender_fingerprint ? "; sender fingerprint " + rec.sender_fingerprint : ""}.`);
    if (rec.fields_modified_after_hand_off && rec.fields_modified_after_hand_off.length) h("div", "banner", c, "Changed after the hand-off: " + rec.fields_modified_after_hand_off.join(", ")).dataset.role = "handoff-modified";
    const ul = h("ul", "", c); for (const x of rec.checks || []) h("li", "", ul, x);
    if (rec.note) h("p", "hint", c, rec.note);
    return c;
  };
  Q.handoff = handoff;
  /* handoffRow(parent, { id, label, build, controls }): one row with a button that sends a hand-off. build() returns { fields, provenance, request, label } or throws an Error that is shown beside the button;
     a hand-off the table refuses shows its reason there as well (and in a toast), so a refusal is never silent. */
  Q.handoffRow = (parent, spec) => {
    const row = h("div", "handoff-row", parent); row.dataset.role = "handoff-row"; row.dataset.handoff = spec.id; row.style.cssText = "display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0";
    if (spec.controls) spec.controls(row);
    const btn = h("button", "btn", row, spec.label); btn.type = "button"; btn.dataset.role = "handoff-send"; btn.dataset.handoff = spec.id;
    const why = h("span", "hint", row, ""); why.dataset.role = "handoff-reason"; why.setAttribute("role", "status");
    btn.addEventListener("click", async () => {
      why.textContent = "";
      try { const msg = await spec.build(); const r = await handoff.send({ id: spec.id, ...msg }); if (!r.ok) why.textContent = "Not sent: " + r.reason; }
      catch (e) { why.textContent = "Not sent: " + e.message; }
    });
    return row;
  };
  /* a banner for the receiver's card: where the settings came from, with which provenance and fingerprint, and what was applied or refused */
  Q.handoffBanner = (parent, p, applied, refused, role) => {
    const b = h("div", "banner", parent); b.dataset.role = role || "handoff-banner";
    b.textContent = `Received from ${p.from} (${p.provenance}; request ${p.fingerprint || "n/a"}): ` + (applied.length ? "applied " + applied.map(([k, v]) => `${k} = ${v}`).join(", ") : "nothing could be applied") + (refused.length ? `; refused ${refused.map(([k, v, why]) => `${k} = ${v} (${why})`).join(", ")}` : "") + ". Settings only: nothing was computed for you." + (p.note ? " " + p.note : "");
    const back = h("button", "btn", b, "Open " + p.from); back.type = "button"; back.dataset.role = "handoff-back"; back.style.marginLeft = "8px"; back.addEventListener("click", () => { Q.openWorkspace(p.from); });
    return b;
  };

  Q.openWorkspace = async (what, args) => {
    try { await load(); } catch (e) { Q.toast(e.message); return false; }
    const ws = typeof what === "string" && what.match(/^S?\d+$/) ? STATUS.workspaces.find((w) => w.sections.includes("S" + String(what).replace(/^S/, "").padStart(2, "0"))) : byName(what);
    if (!ws) { Q.toast("No workspace for " + what); return false; }
    Q.showTab(ws.page, args);
    return true;
  };
  Q.workspaceForSection = (n) => (STATUS ? STATUS.workspaces.find((w) => w.sections.includes("S" + String(n).padStart(2, "0"))) || null : null);
  Q.loadWorkspaces = load;

  // ----------------------------------------------------------------------------------------------------------------------------- the page
  const LABEL = { "Verified": "verified", "Existing — verified": "existing, verified", "Implemented — unverified": "implemented, not independently verified", "Existing — unverified": "existing, unverified", "In progress": "in progress", "Blocked": "blocked", "Failed verification": "failed verification", "Not started": "not started" };
  async function render() {
    const root = Q.$("#workspaces"); root.replaceChildren();
    h("h2", "", root, "Research workspaces");
    h("p", "note", root, "Every workspace of the platform, where it lives, and the status of the requirements it implements as the project tracker records them. A status is about the software requirement, never about a market, a strategy or alpha.");
    const body = h("div", "stack", root); body.dataset.role = "ws-body"; body.setAttribute("aria-live", "polite");
    h("p", "hint", body, "Loading the workspaces…");
    let s;
    try { s = await load(); } catch (e) { body.replaceChildren(); h("div", "banner err", body, "The workspace overview is not available: " + e.message).dataset.role = "ws-error"; return; }
    body.replaceChildren();
    for (const w of s.warnings || []) h("div", "banner", body, w).dataset.role = "ws-warning";
    const wrap = h("div", "scroll", body), t = h("table", "data", wrap), hd = h("tr", "", h("thead", "", t));
    for (const c of ["Workspace", "Page", "Requirements", "Verified", "Status counts", "Documentation"]) h("th", "", hd, c);
    const tb = h("tbody", "", t);
    for (const w of s.workspaces) {
      const tr = h("tr", "", tb); tr.dataset.workspace = w.name; tr.dataset.listed = String(w.listed_in_section_22);
      const a = h("a", "", h("td", "", tr), w.name); a.href = "#/" + w.page; a.dataset.role = "ws-open"; a.title = "Open the page of this workspace";
      h("td", "", tr, w.page + (w.card ? " · " + w.card : ""));
      h("td", "num", tr, w.total === null ? "n/a" : String(w.total)); h("td", "num", tr, w.verified === null ? "n/a" : `${w.verified}`);
      h("td", "", tr, Object.entries(w.counts).map(([k, v]) => `${v} ${LABEL[k] || k}`).join(" · ") || "no tracker rows");
      h("td", "", tr, w.documentation || "none");
    }
    const blocked = s.workspaces.flatMap((w) => w.blocked.map((b) => ({ ...b, ws: w.name })));
    if (blocked.length) { const d = h("details", "", body); d.open = true; h("summary", "", d, `Blocked requirements (${blocked.length}) and why`); for (const b of blocked) h("p", "hint", d, `${b.id} (${b.ws}): ${b.text} — ${b.reason || "no reason recorded"}`); }
    const failed = s.workspaces.flatMap((w) => w.failed.map((f) => ({ ...f, ws: w.name })));
    if (failed.length) { const d = h("details", "", body); d.open = true; h("summary", "", d, `Failed verification (${failed.length})`); for (const f of failed) h("p", "hint", d, `${f.id} (${f.ws}): ${f.text}`); }
    const hd2 = h("details", "", body); h("summary", "", hd2, "Hand-offs between workspaces (what travels, which provenance is accepted)");
    for (const x of HANDOFFS) h("p", "hint", hd2, `${x.from} → ${x.to}: carries ${x.carries}; accepts ${x.accepts.join(", ")}${x.refuses.length ? "; refuses " + x.refuses.join(", ") + (x.why_refused ? " (" + x.why_refused + ")" : "") : ""}.`);
    h("p", "hint", body, `${s.reading} Tracker file fingerprint ${s.tracker_digest || "n/a"}, ${s.tracker_rows ?? "n/a"} rows.`);
  }
  Q.registerPage("workspaces", { render });
})();
