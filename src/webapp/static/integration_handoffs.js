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

  integration.fundamentals = (root, r) => {
    const sp = r.signal_panel, box = h("div", "card", root); box.dataset.role = "fund-handoff"; h("h4", "", box, "Use this factor as an external signal in the Alpha Lab");
    if (!sp || !sp.available) { h("p", "hint", box, "Not offered: " + ((sp && sp.reason) || "no panel")); return; }
    h("p", "hint", box, `${sp.factor}: ${sp.dates} date(s) ${sp.first} to ${sp.last} on ${sp.assets} assets, built from ${sp.origin} data (book source ${sp.book_source}). The panel is signed by the Fundamentals Lab and the Alpha Lab verifies the signature server-side: only a signed 'historical' origin is passed on to the portfolio; a typed or simulated panel is scored, labelled as such, and never passed on as historical. `
      + "The Alpha Lab scores only the assets of its sealed platform book; a signal dated after the book's last day or naming an asset the book does not hold is refused. Nothing is committed to the prospective ledger. A rank IC is an association, not evidence of alpha.");
    if (!sp.scorable_in_alpha_lab) { const b = h("div", "banner", box, "The Alpha Lab will refuse this panel: " + sp.universe_reason); b.dataset.role = "fund-universe-mismatch"; }
    Q.handoffRow(box, { id: "fund_to_alpha", label: "Score this factor in the Alpha Lab",
      build: () => ({ fields: { source: "platform", signal: "external", horizon: 21, ext_signal_text: sp.text, ext_signal_origin: sp.origin, ext_signal_token: sp.token || "", ext_signal_ref: `fundamentals ${sp.factor}`.slice(0, 60) }, provenance: r.source === "user_file" ? "user_file" : r.source,
        request: { path: "/api/fundlab/factors", factor: sp.factor, panel_sha256: Q.handoff.sha256(sp.text), token: sp.token || "" }, label: `fundamentals factor ${sp.factor}` }) });
  };
})();
