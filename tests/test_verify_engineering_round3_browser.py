"""Round-3 browser verification of the hand-offs: table-driven refusals, receivers change exactly the named fields and keep the rest, invalid values refused field by field with reasons, fingerprints, back button,
light/dark at 390 px, no console errors, and the new data-handoff-key attribute causes no selector collision and no duplicate card."""

from __future__ import annotations

import json

import pytest

from tests import ux_probe as ux
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _start

PFE = "[data-role=pfe-card]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    run = _start(tmp_path_factory, "r3b")
    yield run
    run.stop()


def table(pg):
    return {h["id"]: h for h in pg.evaluate("fetch('/api/workspaces/handoffs', {headers: {'X-Token': window.__token || ''}}).then(r => r.json())")["data"]["handoffs"]} if False else None


def handoffs(live):
    import urllib.request
    req = urllib.request.Request(live.url.rstrip("/") + "/api/workspaces/handoffs", headers={"X-Token": live.token})
    d = json.loads(urllib.request.urlopen(req).read())
    return {h["id"]: h for h in d.get("data", d)["handoffs"]}


def test_every_handoff_refuses_each_provenance_its_table_refuses_and_a_field_it_does_not_carry_and_moves_nothing(browser, live):  # noqa: F811
    hs = handoffs(live)
    pg = ux.new_page(browser, live.url + "#/alphalab")
    try:
        pg.wait_for_selector(f"{PFE} [data-role=pfe-run]", timeout=60000)
        before = pg.evaluate("location.hash")
        checked = 0
        for hid, h in hs.items():
            if hid == "observatory_to_workspace":
                continue
            for prov in ("simulated", "platform", "user_file", "mixed", "forged"):
                msg = {"id": hid, "fields": {k: None for k in h["fields"][:1]} if False else {}, "provenance": prov, "request": {"a": 1}}
                r = pg.evaluate("(m) => QL.handoff.send(m)", msg)
                allowed = prov in h["accepts"]
                if not allowed:
                    assert r["ok"] is False and prov in r["reason"] and len(r["reason"]) > 30, (hid, prov, r)
                    assert pg.evaluate("QL.handoff.pending()") is None, "a refused hand-off left a pending payload"
                    assert pg.evaluate("location.hash") == before, (hid, prov)
                    checked += 1
                else:
                    pg.evaluate("QL.handoff.take(" + json.dumps(h["to"]) + ")")                        # accepted: clear it
                    pg.evaluate("window.QL.showTab('alphalab')")
            r = pg.evaluate("(m) => QL.handoff.send(m)", {"id": hid, "fields": {"not_a_carried_field": 1}, "provenance": h["accepts"][0], "request": {}})
            assert r["ok"] is False and "does not carry" in r["reason"], (hid, r)
            checked += 1
        print("refusals checked:", checked)
        assert checked >= 20
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()


def _preset(pg, **vals):
    for k, v in vals.items():
        pg.fill(f"{PFE} [data-key={k}]", str(v))


CASES = {
    "dist_to_pfe": {"fields": {"scenarios": "density_forecast", "density_model": "historical", "horizon": 7, "source": "simulated"}, "kind": "distributional", "prov": "simulated"},
    "exec_to_pfe": {"fields": {"use_liquidity": True, "max_participation": 0.04, "use_borrow": True, "borrow_bps": 150, "use_margin": True, "margin_rate": 0.5, "margin_budget": 1}, "kind": "constrained", "prov": "simulated"},
    "regime_to_pfe": {"fields": {"mode": "blend", "n_states": 3, "use_means": True, "source": "platform"}, "kind": "regime", "prov": "platform"},
    "alpha_to_pfe": {"fields": {"source": "platform", "tickers": "SPY, TLT, GLD", "mu_method": "external", "alpha_text": "SPY:1.0, TLT:-0.5, GLD:0.1", "alpha_asof": "2020-06-01", "alpha_ic": 0.03, "alpha_origin": "historical", "alpha_ref": "abc"}, "kind": "mean_variance", "prov": "platform"},
}


@pytest.mark.parametrize("hid", list(CASES))
@pytest.mark.parametrize("theme,width", [("light", 1400), ("dark", 390)])
def test_the_receiver_changes_exactly_the_named_fields_and_keeps_every_other_setting(browser, live, hid, theme, width):  # noqa: F811
    case = CASES[hid]
    pg = ux.new_page(browser, live.url + "#/alphalab", width=width, height=900)
    try:
        pg.evaluate("(t) => QL.setTheme(t)", theme)
        pg.wait_for_selector(f"{PFE} [data-key=risk_aversion]", timeout=60000)
        # distinctive settings of the receiver that the hand-off does not name (present in every kind it can land on)
        _preset(pg, risk_aversion=7, cost_bps=13, max_weight=0.31)
        snapshot_before = pg.evaluate("(r) => Object.fromEntries([...document.querySelector(r).querySelectorAll('[data-key]')].map((e) => [e.dataset.key, e.type === 'checkbox' ? e.checked : e.value]))", PFE)
        ok = pg.evaluate("(m) => QL.handoff.send(m)", {"id": hid, "fields": case["fields"], "provenance": case["prov"], "request": {"seed": 1, "pad": [1, 2]}, "label": "t"})
        assert ok["ok"] is True, ok
        pg.wait_for_selector(f"{PFE} [data-role=pfe-handoff]", timeout=30000)
        banner = pg.inner_text(f"{PFE} [data-role=pfe-handoff]")
        fp = pg.evaluate("QL.handoff.fingerprint({seed: 1, pad: [1, 2]})")
        assert f"request {fp}" in banner and case["prov"] in banner and "Settings only" in banner
        after = pg.evaluate("(r) => Object.fromEntries([...document.querySelector(r).querySelectorAll('[data-key]')].filter((e) => e.offsetParent !== null).map((e) => [e.dataset.key, e.type === 'checkbox' ? e.checked : e.value]))", PFE)
        assert after["kind"] == case["kind"]
        for k, v in case["fields"].items():
            if k in after:
                assert str(after[k]).lower() == str(v).lower() or (isinstance(v, bool) and after[k] is v) or (isinstance(v, float) and float(after[k]) == v), (hid, k, after[k], v)
        for k in ("risk_aversion", "cost_bps", "max_weight"):
            if k in after and k not in case["fields"]:
                assert str(after[k]) == str(snapshot_before[k]), (hid, k, after[k], snapshot_before[k])
        # the settings the user had before that the new kind also has and the hand-off did not name stay the same
        unnamed_changed = {k: (snapshot_before[k], after[k]) for k in after if k in snapshot_before and k not in case["fields"] and k != "kind" and str(after[k]) != str(snapshot_before[k])}
        print(hid, theme, width, "unnamed fields that changed:", unnamed_changed)
        assert not unnamed_changed, unnamed_changed
        assert pg.evaluate("document.documentElement.scrollWidth") <= 392 + (1400 - 392) * (width > 400)
        back = pg.locator(f"{PFE} [data-role=handoff-back]")
        assert back.count() == 1
        back.click()
        if hid != "alpha_to_pfe":                                                   # Alpha Lab and Portfolio construction share the page #/alphalab: the back button stays on it
            pg.wait_for_function("() => !location.hash.startsWith('#/alphalab')", timeout=20000)
        else:
            assert pg.evaluate("location.hash").startswith("#/alphalab")
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()


def test_the_receiver_applies_only_valid_values_and_lists_each_refusal_with_its_reason(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url + "#/alphalab")
    try:
        pg.wait_for_selector(f"{PFE} [data-key=risk_aversion]", timeout=60000)
        pg.fill(f"{PFE} [data-key=risk_aversion]", "6")
        bad = {"source": "platform", "tickers": "SPY, TLT, GLD", "mu_method": "bogus", "alpha_text": "x" * 5000, "alpha_asof": "2020-06-01", "alpha_ic": 9, "alpha_origin": "forged", "alpha_ref": "r" * 99, "horizon": 1.5}
        assert pg.evaluate("(m) => QL.handoff.send(m)", {"id": "alpha_to_pfe", "fields": bad, "provenance": "platform", "request": {}})["ok"]
        pg.wait_for_selector(f"{PFE} [data-role=pfe-handoff]", timeout=30000)
        text = pg.inner_text(f"{PFE} [data-role=pfe-handoff]")
        print(text)
        for k in ("mu_method", "alpha_text", "alpha_ic", "alpha_origin", "alpha_ref"):
            assert f"{k} = " in text.split("refused")[1], (k, text)
        assert "alpha_asof = 2020-06-01" in text.split("refused")[0]
        assert pg.input_value(f"{PFE} [data-key=risk_aversion]") == "6"
        assert pg.input_value(f"{PFE} select[data-key=mu_method]") != "bogus"
    finally:
        pg.close()


def test_handoff_keys_do_not_collide_with_data_keys_and_every_card_still_mounts_once(browser, live):  # noqa: F811
    from tests.test_verify_engineering_round2_browser import DUP
    pg = ux.new_page(browser, live.url + "#/alphalab")
    try:
        pg.wait_for_selector(f"{PFE} [data-key=risk_aversion]", timeout=60000)
        r = pg.evaluate(DUP)
        assert not r["dupIds"] and not r["dupCards"] and not r["dupWithinCard"], r
        # sender cards on their pages: handoff controls use data-handoff-key only
        for page, sel in (("forecast", "[data-role=dist-card]"), ("strategy", "[data-role=exec-card]"), ("regime", "[data-role=regime-bayes-card]")):
            pg.goto(live.url + f"#/{page}")
            pg.wait_for_selector(sel, timeout=60000)
            pg.wait_for_timeout(1500)
            assert pg.locator(sel).count() == 1, page
            both = pg.evaluate("(s) => [...document.querySelectorAll(s + ' [data-handoff-key][data-key]')].length", sel)
            assert both == 0, (page, "an element carries both data-key and data-handoff-key")
            assert pg.evaluate(DUP)["dupCards"] == []
        # the selectors the existing tests use are still unique inside the receiver card
        pg.goto(live.url + "#/alphalab")
        pg.wait_for_selector(f"{PFE} [data-key=risk_aversion]", timeout=60000)
        assert pg.locator("#alphalab input[data-key=cost_bps]").count() >= 1
        assert pg.locator(f"{PFE} [data-key=risk_aversion]").count() == 1
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()
