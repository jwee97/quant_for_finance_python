/* Operator key for the privileged Alpha Lab / ML Lab actions (src/webapp/labauth.py). One shared control.
   The key lives in a closure variable of this file: memory only. It is never put in localStorage, a URL, a DOM attribute, an exported file, a log line or an error message. Only if the user ticks
   "Remember for this tab" is it also kept in sessionStorage (gone when the tab closes); that box is off by default. It is sent only as ``Authorization: Bearer <key>`` on the privileged requests
   listed in PRIVILEGED below, never on any other request. Text from the server is inserted with textContent. */
(function () {
  "use strict";
  const SS_KEY = "ql.operatorKey.tab";
  const PRIVILEGED = [
    (path, body) => path === "/api/trials/reset" ? "trials.reset" : null,
    (path, body) => path === "/api/ml/delete" ? "ml.delete" : null,
    (path, body) => path === "/api/ml/promote" && body && (body.stage === "staging" || body.stage === "production") ? "ml.promote" : null,
    (path, body) => path === "/api/ml/champion/commit" ? "ml.champion.commit" : null,
    (path, body) => path === "/api/ml/governance/action" && body && body.action === "approve" ? "ml.governance.approve" : null,
    (path, body) => path === "/api/ml/governance/action" && body && body.action === "rollback" ? "ml.governance.rollback" : null,
    (path, body) => path === "/api/ml/governance/action" && body && body.action === "resume" ? "ml.governance.resume" : null,
    (path, body) => path === "/api/ml/champion/look" ? "ml.champion.look" : null,
    (path, body) => path === "/api/ml/evaluate" ? "ml.evaluate" : null,
    (path, body) => path === "/api/ml/evaluation-plan/freeze" ? "ml.evaluation_plan.freeze" : null,
    (path, body) => /^\/api\/(alphaexp|mllab)\/[A-Za-z_]+$/.test(path) && body && body.kind === "prospective" && (body.action === "commit" || body.action === "settle_due") ? "ledger" : null,
  ];
  const WHAT = { "trials.reset": "reset the recorded trial counts", "ml.delete": "delete a saved experiment", "ml.promote": "promote a model to staging or production", "ledger": "commit or settle a record in the prospective ledger", "ml.champion.commit": "commit a champion and challenger forecast pair to the prospective ledger", "ml.governance.approve": "record a deployment approval", "ml.governance.rollback": "roll a version back (irreversible)", "ml.governance.resume": "lift a safety halt", "ml.champion.look": "spend a predeclared look of a champion comparison", "ml.evaluate": "evaluate a frozen plan (consumes its reserved holdout)", "ml.evaluation_plan.freeze": "freeze an evaluation plan" };
  let key = "";                                   // memory only
  let remember = false;
  let statusPromise = null, statusValue = null;
  let pending = null;                             // one dialog at a time: concurrent privileged calls share its answer
  try { const s = sessionStorage.getItem(SS_KEY); if (s) { key = s; remember = true; } } catch (e) { /* storage blocked: memory only */ }

  const el = (tag, cls, parent, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; if (parent) parent.appendChild(e); return e; };
  function setKey(k) { key = String(k || ""); try { if (remember && key) sessionStorage.setItem(SS_KEY, key); else sessionStorage.removeItem(SS_KEY); } catch (e) { /* ignore */ } changed(); }
  function clearKey() { key = ""; try { sessionStorage.removeItem(SS_KEY); } catch (e) { /* ignore */ } changed(); }
  function setRemember(on) { remember = !!on; try { if (remember && key) sessionStorage.setItem(SS_KEY, key); else sessionStorage.removeItem(SS_KEY); } catch (e) { /* ignore */ } }
  function changed() { for (const f of document.querySelectorAll("[data-role=operator-key-state]")) f.textContent = stateText(); }
  const stateText = () => key ? "An operator key is set for this tab (it is not shown)." : "No operator key is set.";

  function status(force) {
    if (force) { statusPromise = null; statusValue = null; }
    if (!statusPromise) {
      const tok = document.querySelector("meta[name=token]");
      statusPromise = fetch("/api/lab/auth/status", { headers: { "X-Token": tok ? tok.content : "" } }).then((r) => r.ok ? r.json() : { policy: "unknown", configured: false }, () => ({ policy: "unknown", configured: false })).then((v) => { statusValue = v; return v; });
    }
    return statusPromise;
  }
  const policyText = (s) => !s ? "unknown" : s.policy === "operator" ? "operator (privileged actions need an operator key)" : s.policy === "local_dev" ? "local_dev_unauthenticated (privileged actions run on the page token alone: a developer machine only)" : s.policy === "invalid" ? "invalid policy value (privileged actions are refused until it is fixed)" : "unknown";

  /* The privileged action behind a request, or null. */
  function privilegedAction(path, body) { const p = String(path).split("?")[0]; for (const f of PRIVILEGED) { const a = f(p, body); if (a) return a; } return null; }

  /* Ask for the key in a modal dialog. Resolves with the key, or "" if the person cancels. The input is emptied and the dialog removed as soon as it is answered. */
  function ask(action, note) {
    if (pending) return pending;
    pending = new Promise((resolve) => {
      const dlg = el("dialog", "", document.body); dlg.dataset.role = "operator-key-dialog";
      const form = el("form", "stack", dlg); form.method = "dialog"; form.style.padding = "16px";
      el("h3", "", form, "Operator key needed").id = "opkey-title"; dlg.setAttribute("aria-labelledby", "opkey-title");
      el("p", "", form, `This action is privileged: it would ${WHAT[action] || "change an authoritative record"}. It needs an operator key, which the page token alone does not give.`).dataset.role = "operator-key-why";
      if (note) { const n = el("p", "banner err", form, note); n.dataset.role = "operator-key-note"; n.setAttribute("role", "alert"); }
      const lab = el("label", "f wide", form, "Operator key"); const inp = el("input", "", lab); inp.type = "password"; inp.autocomplete = "off"; inp.spellcheck = false; inp.dataset.role = "operator-key-input";
      const rem = el("label", "f inline", form); const cb = el("input", "", rem); cb.type = "checkbox"; cb.checked = remember; cb.dataset.role = "operator-key-remember"; rem.appendChild(document.createTextNode(" Remember for this tab (session storage, off by default)"));
      el("p", "hint", form, "Held in this tab's memory only and sent only with privileged requests. It is never written to a page, export or log.");
      const row = el("div", "row", form); const ok = el("button", "btn primary", row, "Use key"); ok.type = "submit"; ok.dataset.role = "operator-key-submit"; const no = el("button", "btn", row, "Cancel"); no.type = "button"; no.dataset.role = "operator-key-cancel";
      let done = false;
      const finish = (v) => { if (done) return; done = true; inp.value = ""; remember = cb.checked; try { dlg.close(); } catch (e) { /* ignore */ } dlg.remove(); pending = null; resolve(v); };
      form.addEventListener("submit", (e) => { e.preventDefault(); finish(inp.value.trim()); });
      no.addEventListener("click", () => finish(""));
      dlg.addEventListener("cancel", () => finish(""));
      if (typeof dlg.showModal === "function") dlg.showModal(); else dlg.setAttribute("open", "");
      inp.focus();
    });
    return pending;
  }

  /* Used by api() in app.js: ``run(path, body, send)`` where send(extraHeaders) -> Promise<{res, data}> is api()'s own fetch, so only api() ever sends a request. Returns {res, data}; throws an Error
     (status 401, ``operatorKey`` = the reason) for a refusal it has explained, after which no action was taken. */
  async function run(path, body, send) {
    const action = privilegedAction(path, body);
    if (!action) return send({});
    let st = statusValue || await status();
    if (st.policy === "local_dev") return send({});                                   // the labelled local-dev path: no operator key exists to ask for
    if (st.policy === "invalid") throw refusal("The server's ledger policy value is invalid, so privileged actions are refused until it is fixed.", "policy");
    let note = "";
    for (;;) {
      if (!key) {
        const k = await ask(action, note);
        if (!k) throw refusal(`Not done: this action is privileged (it would ${WHAT[action]}) and needs an operator key. Add one under Settings, or try again and enter it when asked.`, "needs_key");
        setKey(k);
      }
      const { res, data } = await send({ Authorization: "Bearer " + key });
      if (res.ok) return { res, data };
      const code = data && data.code;
      if (res.status === 401 && (code === "bad_credential" || code === "no_credential")) {
        clearKey(); throw refusal("The operator key was not accepted, so it was cleared. Nothing was changed. Check the key and try again.", "bad_key");
      }
      if (res.status === 403 && code === "role") { clearKey(); throw refusal("That operator key does not have a role that may do this (operator or admin is needed). It was cleared; nothing was changed.", "role"); }
      if (res.status === 403 && code === "not_configured") throw refusal("Operator keys are not set up on this server (no operators file), so this privileged action is refused. Nothing was changed.", "not_configured");
      return { res, data };
    }
  }
  function refusal(message, code) { const e = new Error(message); e.status = 401; e.operatorKey = code; return e; }

  /* A visible label for a result that records how an action was authorised (the server puts authority / actor in the result of a privileged action). */
  function findAuthority(o, depth) {
    if (!o || typeof o !== "object" || depth > 7) return null;
    if (o.type === "kv" && Array.isArray(o.items)) {                                    // a key/value block: rows of [label, value] (alpha_ml_common.kv)
      const m = {}; for (const r of o.items) if (Array.isArray(r) && typeof r[0] === "string") m[r[0]] = r[1];
      if (m.authority === "operator" || m.authority === "local_dev_unauthenticated") return { authority: m.authority, actor: m.actor };
    }
    if (typeof o.authority === "string" && (o.authority === "operator" || o.authority === "local_dev_unauthenticated")) return o;
    for (const v of Array.isArray(o) ? o : Object.values(o)) { const f = findAuthority(v, depth + 1); if (f) return f; }
    return null;
  }
  function annotate(root, result) {
    for (const old of root.querySelectorAll("[data-role=authority-label]")) old.remove();
    const a = findAuthority(result, 0); if (!a) return;
    const local = a.authority === "local_dev_unauthenticated";
    const b = el("p", local ? "banner err" : "hint", null, local ? "Committed under the local-dev policy: not authenticated by an operator. Do not treat this record as authoritative evidence." : `Committed by ${String(a.actor || "operator")} (authenticated operator).`);
    b.dataset.role = "authority-label"; b.dataset.authority = a.authority; root.insertBefore(b, root.firstChild);
  }

  /* The Settings card. */
  function settingsCard(root) {
    const card = el("div", "card", root); card.dataset.role = "operator-key-card"; el("h3", "", card, "Operator key");
    el("p", "hint", card, "Needed only for privileged lab actions: committing or settling the prospective ledger, promoting a model to staging or production, deleting a saved experiment and resetting the trial counts. Exploratory runs need no key. The key stays in this tab's memory and is sent only with those requests.");
    const pol = el("p", "", card, "Server policy: checking…"); pol.dataset.role = "operator-key-policy";
    status(true).then((s) => { pol.textContent = `Server policy: ${policyText(s)}.${s.policy === "operator" ? (s.configured ? " Operators are configured." : " No usable operators file: privileged actions will be refused.") : ""}`; });
    const row = el("div", "row", card); const lab = el("label", "f", row, "Operator key"); const inp = el("input", "", lab); inp.type = "password"; inp.autocomplete = "off"; inp.spellcheck = false; inp.dataset.role = "operator-key-settings-input";
    const set = el("button", "btn", row, "Use key"); set.type = "button"; set.dataset.role = "operator-key-settings-set";
    const forget = el("button", "btn", row, "Forget key"); forget.type = "button"; forget.dataset.role = "operator-key-settings-forget";
    const st = el("p", "hint", card, stateText()); st.dataset.role = "operator-key-state";
    const rl = el("label", "f inline", card); const cb = el("input", "", rl); cb.type = "checkbox"; cb.checked = remember; cb.dataset.role = "operator-key-settings-remember"; rl.appendChild(document.createTextNode(" Remember for this tab (session storage, off by default)"));
    set.addEventListener("click", () => { const v = inp.value.trim(); inp.value = ""; if (v) setKey(v); });
    forget.addEventListener("click", () => { inp.value = ""; clearKey(); });
    cb.addEventListener("change", () => setRemember(cb.checked));
  }

  window.LabAuth = { run, status, settingsCard, annotate, privilegedAction, clear: clearKey, hasKey: () => !!key };
})();
