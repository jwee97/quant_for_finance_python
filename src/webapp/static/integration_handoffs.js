/* Two hand-offs whose payload is computed or checked on the server before it travels (MASTER_SPEC sections 12, 15 and 18). The receiving APIs enforce the hand-off table themselves; this file only builds the senders.

   * Systemic Risk Lab -> Portfolio Construction Lab (`systemic_to_pfe`): POST /api/integration/systemic_caps turns a systemic measure (MES of each asset of the receiving book, computed on its own window, or values
     you computed) into per-asset exposure caps by a stated rule; the portfolio engine enforces them as hard bounds on the weights and reports which bind.
   * Fundamentals Lab -> Alpha Lab (`fund_to_alpha`): the factor panel of the fundamentals lab's hand-off view (values public by their dates) becomes the 'external' signal of the Alpha Lab's rank-IC analysis on the
     platform's sealed book. A signal dated after the book, naming an asset the book does not hold, or built from a simulated or typed world is refused there; nothing is committed to the prospective ledger.

   Hooks: `Q.integration.systemic(out, result)` is called by systemic.js and `Q.integration.fundamentals(root, result)` by fundamentals_expansion.js. Server text goes in with textContent only. */
(() => {
  "use strict";
  const Q = window.QL;
  if (!Q || !Q.h || !Q.handoffRow) return;
  const { h, api } = Q;
  const integration = (Q.integration = Q.integration || {});

  /* a numeric control inside a hand-off row */
  const numberBox = (row, label, key, value, lo, hi, step) => {
    const l = h("label", "f", row, label), i = h("input", "", l); i.type = "number"; i.step = step || "any"; i.min = String(lo); i.max = String(hi); i.value = String(value); i.dataset.handoffKey = key; return i;
  };
  const num = (el, label) => { const x = Number(el.value); if (el.value === "" || !isFinite(x)) throw new Error(`${label} must be a number`); return x; };

  integration.systemic = (out, r) => {
    const box = h("div", "card", out); box.dataset.role = "sys-handoff"; h("h4", "", box, "Use systemic risk as exposure caps in portfolio construction");
    h("p", "hint", box, "Caps are computed from the marginal expected shortfall of each asset of the receiving book against its equal-weighted market, on the window ending at the decision date, by the stated rule cap = max(floor, base x (1 - strength x MES / max MES)). "
      + "A cap is a risk policy built on an association-based measure: it is not a forecast and not a causal statement. The portfolio engine enforces the caps as hard bounds.");
    let src, base, strength, floor, tickers, nAssets;
    Q.handoffRow(box, { id: "systemic_to_pfe", label: "Cap exposures in Portfolio construction",
      controls: (row) => {
        const l = h("label", "f", row, "Book data"); src = h("select", "", l); src.dataset.handoffKey = "source"; for (const [v, t] of [["platform", "Bundled ETFs (historical)"], ["simulated", "Simulated world"]]) h("option", "", src, t).value = v;
        const lt = h("label", "f", row, "Tickers (blank = the default ETFs)"); tickers = h("input", "", lt); tickers.type = "text"; tickers.dataset.handoffKey = "tickers";
        nAssets = numberBox(row, "Assets (simulated)", "n_assets", 10, 3, 30, "1");
        base = numberBox(row, "Cap with no systemic loading", "base_cap", 0.3, 0.01, 1);
        strength = numberBox(row, "Strength (0 to 1)", "strength", 0.7, 0, 1);
        floor = numberBox(row, "Smallest cap", "floor_cap", 0.02, 0, 1);
      },
      build: async () => {
        const body = { measure: "mes", source: src.value, base_cap: num(base, "the base cap"), strength: num(strength, "the strength"), floor_cap: num(floor, "the smallest cap") };
        if (src.value === "platform" && tickers.value.trim()) body.tickers = tickers.value.trim();
        if (src.value === "simulated") body.n_assets = Math.round(num(nAssets, "the number of assets"));
        const c = await api("/api/integration/systemic_caps", body);
        const fields = { source: src.value, use_systemic: true, systemic_caps_text: c.caps_text, systemic_origin: "mes", systemic_ref: `MES ${c.decision_date}`.slice(0, 60) };
        if (src.value === "platform") fields.tickers = c.assets.join(", "); else fields.n_assets = c.assets.length;
        return { fields, provenance: src.value, request: body, expect: { assets: c.assets, currency: src.value === "platform" ? "USD" : "" }, label: `systemic caps from MES, ${c.decision_date}` };
      } });
  };


  /* The signed-authorisation route (S15.2.28): register a platform-sealed Fundamentals panel, then commit it to the prospective ledger. The page only DRIVES the server's checks (operator credential in an
     Authorization header, a recorded dry run, the confirmation phrase, a single-use signed token that the server verifies and consumes); none of them is decided here. The operator key lives in this closure only. */
  const routeFlow = (box, title, intro, getBody, onDone) => {
    const card = h("div", "card", box); card.dataset.role = "route-flow"; h("h5", "", card, title); h("p", "hint", card, intro);
    const status = h("p", "", card, ""); status.dataset.role = "route-status";
    const view = h("pre", "", card, ""); view.dataset.role = "route-dry-run"; view.hidden = true;
    const btns = h("div", "row", card);
    const dry = h("button", "", btns, "1. Dry run (changes nothing)"), auth = h("button", "", btns, "2. Confirm and authorise"), run = h("button", "", btns, "3. Execute once");
    dry.dataset.role = "route-dry"; auth.dataset.role = "route-authorise"; run.dataset.role = "route-execute"; auth.disabled = true; run.disabled = true;
    let body = null, dryOut = null, token = null;
    const say = (t, kind) => { status.textContent = t; status.dataset.state = kind; };
    const headers = () => { const k = box.dataset.operatorKey || ""; return k ? { Authorization: "Bearer " + k } : {}; };
    say("Not started. Enter your operator key above, then run the dry run.", "idle");
    dry.onclick = async () => {
      try { body = getBody(); } catch (e) { say("Not possible: " + e.message, "refused"); return; }
      auth.disabled = true; run.disabled = true; token = null; say("Dry run in progress...", "working");
      try {
        dryOut = await api("/api/signalroute/dryrun", body, headers());
        view.hidden = false; view.textContent = JSON.stringify({ operation: dryOut.operation, resources: dryOut.resources, binding: dryOut.binding, preview: dryOut.preview, dry_run_sha256: dryOut.dry_run_sha256 }, null, 1);
        say(`Dry run done for ${dryOut.operator}. Review the result above. To authorise you confirm with the phrase "${dryOut.confirmation_phrase}" (the button sends it; the SERVER checks it). Valid ${dryOut.valid_for_seconds} s.`, "dry-run-done");
        auth.disabled = false;
      } catch (e) { say("REFUSED by the server: " + e.message, "refused"); }
    };
    auth.onclick = async () => {
      auth.disabled = true; say("Asking the server for a single-use authorisation...", "working");
      try {
        const out = await api("/api/signalroute/authorise", Object.assign({}, body, { dry_run_sha256: dryOut.dry_run_sha256, confirm: dryOut.confirmation_phrase }), headers());
        token = out.token; run.disabled = false; say(`Authorised until ${out.expires_at} (UTC), single use, bound to you and to exactly what the dry run showed. Press Execute once.`, "authorised");
      } catch (e) { say("REFUSED by the server: " + e.message + " Run the dry run again.", "refused"); }
    };
    run.onclick = async () => {
      run.disabled = true; auth.disabled = true; say("Executing...", "working");
      try {
        const out = await api("/api/signalroute/execute", Object.assign({}, body, { token }), headers());
        token = null; say("EXECUTED. Result: " + JSON.stringify(out.result) + ". Recorded in the audit log.", "executed"); if (onDone) onDone(out.result);
      } catch (e) { token = null; say("REFUSED or failed: " + e.message + " The authorisation is used up or void: start again with a dry run.", "refused"); }
    };
  };

  const signalRoute = (box, sp, r) => {
    const card = h("div", "card", box); card.dataset.role = "signal-route"; h("h4", "", card, "Register this panel and commit it to the prospective ledger (operator authorisation required)");
    h("p", "hint", card, "This changes stored state, so it needs a named operator, a dry run, your explicit confirmation and a short-lived single-use signed authorisation that the SERVER verifies. Only a platform-sealed 'historical' panel can be registered; "
      + "a panel dated inside the bundled history is committed as a REPLAY (it can never count as prospective evidence). ML datasets do not consume registered panels: that is not implemented.");
    const lk = h("label", "f", card, "Operator key"); const key = h("input", "", lk); key.type = "password"; key.autocomplete = "off"; key.dataset.role = "route-key";
    const st = h("p", "hint", card, ""); st.dataset.role = "route-config";
    const check = async () => {
      card.dataset.operatorKey = key.value;
      try { const s = await api("/api/signalroute/status", null, key.value ? { Authorization: "Bearer " + key.value } : {});
        st.textContent = !s.configured ? "The route is CLOSED: " + (s.problems || []).join("; ") : (s.operator ? `Signed in as ${s.operator} (${s.role}). Audit log: ${s.audit.entries} entries, head ${String(s.audit.head).slice(0, 12)} (startup check ${s.audit.startup_chain_ok === false ? "FAILED" : "ok or not yet run"}).` : "The route is configured; enter a valid operator key.");
      } catch (e) { st.textContent = "Status unavailable: " + e.message; }
    };
    key.onchange = check; key.oninput = () => { card.dataset.operatorKey = key.value; }; check();
    let registered = null;
    routeFlow(card, "Step A. Register the panel", "Verifies the panel token again on the server and stores a sealed record.",
      () => ({ operation: "panel.register", params: { panel_text: sp.text, panel_token: sp.token || "" } }), (res) => { registered = res.panel_id; pid.value = registered; });
    const lp = h("label", "f", card, "Registered panel id"); const pid = h("input", "", lp); pid.type = "text"; pid.dataset.role = "route-panel-id";
    const ln = h("label", "f", card, "Alpha name"); const nm = h("input", "", ln); nm.type = "text"; nm.value = `fund_${sp.factor}`.replace(/[^A-Za-z0-9_.-]/g, "_").slice(0, 50); nm.dataset.role = "route-name";
    const lh = h("label", "f", card, "Horizon (trading days)"); const hz = h("input", "", lh); hz.type = "number"; hz.value = "21"; hz.dataset.role = "route-horizon";
    routeFlow(card, "Step B. Commit to the prospective ledger", "Commits the panel's last date (assets of the platform book only, at least five) as you.",
      () => ({ operation: "ledger.commit_panel", params: { panel_id: pid.value.trim(), name: nm.value.trim(), version: "1", horizon: Math.round(Number(hz.value)) } }));
  };

  integration.fundamentals = (root, r) => {
    const sp = r.signal_panel, box = h("div", "card", root); box.dataset.role = "fund-handoff"; h("h4", "", box, "Use this factor as an external signal in the Alpha Lab");
    if (!sp || !sp.available) { h("p", "hint", box, "Not offered: " + ((sp && sp.reason) || "no panel")); return; }
    h("p", "hint", box, `${sp.factor}: ${sp.dates} date(s) ${sp.first} to ${sp.last} on ${sp.assets} assets, built from ${sp.origin} data (book source ${sp.book_source}). The panel is signed by the Fundamentals Lab and the Alpha Lab verifies the signature server-side: only a signed 'historical' origin is passed on to the portfolio; a typed or simulated panel is scored, labelled as such, and never passed on as historical. `
      + "The Alpha Lab scores only the assets of its sealed platform book; a signal dated after the book's last day or naming an asset the book does not hold is refused. Scoring changes nothing; committing to the prospective ledger is a separate, operator-authorised step (below). A rank IC is an association, not evidence of alpha.");
    if (!sp.scorable_in_alpha_lab) { const b = h("div", "banner", box, "The Alpha Lab will refuse this panel: " + sp.universe_reason); b.dataset.role = "fund-universe-mismatch"; }
    Q.handoffRow(box, { id: "fund_to_alpha", label: "Score this factor in the Alpha Lab",
      build: () => ({ fields: { source: "platform", signal: "external", horizon: 21, ext_signal_text: sp.text, ext_signal_origin: sp.origin, ext_signal_token: sp.token || "", ext_signal_ref: `fundamentals ${sp.factor}`.slice(0, 60) }, provenance: r.source === "user_file" ? "user_file" : r.source,
        request: { path: "/api/fundlab/factors", factor: sp.factor, panel_sha256: Q.handoff.sha256(sp.text), token: sp.token || "" }, label: `fundamentals factor ${sp.factor}` }) });
    if (sp.origin === "historical" && sp.token) signalRoute(box, sp, r);
    else h("p", "hint", box, "Registering this panel and committing it to the ledger is not offered: only a platform-sealed 'historical' panel with a token can be.");
  };
})();
