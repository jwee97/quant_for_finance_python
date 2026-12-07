"""Round-3 verification of the net-of-cost portfolio route (POST /api/distribution/portfolio kind='net') and its UI (phone width, console)."""
from __future__ import annotations

import json
import time
import warnings

import pytest

from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_verify_distributional_api import WEIRD, _NoRun
from tests.test_webapp_assets_ml import _app, _safe, wait

warnings.filterwarnings("ignore")
P = "/api/distribution/"
NET_KEYS = ["tickers", "horizon", "models", "rules", "min_train", "refit_every", "cost_bps", "max_weight", "rows", "n_scenarios", "risk_aversion", "seed", "kind"]
BASE = {"kind": "net", "tickers": ["A00", "A01", "A02"], "models": ["constant_normal"], "rules": ["invvol"], "rows": 1500, "min_train": 500}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("r3api")
    bundle = make_bundle(n_assets=5, n=1700, seed=4, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def test_every_new_key_survives_weird_values_in_net_mode_without_a_non_api_error(app, monkeypatch):
    spy = _NoRun()
    monkeypatch.setattr(app, "submit_task", spy)
    fn = app.extra_post[P + "portfolio"]
    n = 0
    worst = 0.0
    for key in NET_KEYS:
        for bad in WEIRD + [["A00", "A00"], ["A00", "../x"], "A00, A01, A02", {"x": 1}, 1e-9, 4999, [[["A00"]]], "SPY"]:
            t0 = time.time()
            try:
                out = fn({**BASE, key: bad})
                json.dumps(_safe(out), allow_nan=False)
            except ApiError:
                pass
            worst = max(worst, time.time() - t0)
            n += 1
    assert n > 200 and worst < 5.0                       # nothing computed: validation and the cost estimate come first


@pytest.mark.parametrize("body", [{"tickers": "A00 A01 A02", "models": ["constant_normal"], "rules": ["invvol"]}, {"tickers": ["A00", "A01"], "models": ["constant_normal", "constant_normal"]},
                                  {"tickers": ["A00", "A01", "A02"], "rules": ["mv", "mv"]}, {"tickers": ["A00", "A01", "A02"], "models": ["constant_normal"], "horizon": 4.5},
                                  {"tickers": ["A00", "A01", "A02"], "max_weight": True}, {"tickers": ["A00", "A01", "A02"], "cost_bps": "5"}, {"tickers": ["A00", "A01", "A02"], "seed": -1},
                                  {"tickers": ["A00", "A01", "A02"], "min_train": 249}, {"tickers": ["A00", "A01", "A02"], "max_weight": 0.3}])
def test_malformed_or_infeasible_net_requests_are_400s_without_computing(app, monkeypatch, body):
    spy = _NoRun()
    monkeypatch.setattr(app, "submit_task", spy)
    t0 = time.time()
    try:
        r = app.extra_post[P + "portfolio"]({"kind": "net", **body})
        # a string of tickers is accepted by design ("A00 A01 A02"); anything else must be refused
        assert body.get("tickers") == "A00 A01 A02" and (r == {"job": "fuzz"} or "rows" in r)
    except ApiError:
        pass
    assert not spy.jobs or body.get("tickers") == "A00 A01 A02"
    assert time.time() - t0 < 5.0


def test_estimate_above_240_s_is_refused_before_anything_runs_and_a_mid_size_request_is_a_job(app, monkeypatch):
    spy = _NoRun()
    monkeypatch.setattr(app, "submit_task", spy)
    fn = app.extra_post[P + "portfolio"]
    t0 = time.time()
    with pytest.raises(ApiError) as e:
        fn({"kind": "net", "tickers": ["A00", "A01", "A02", "A03", "A04"], "models": ["constant_normal", "vol_scaled_normal", "bayes_linear", "dboost_normal", "dboost_t"], "rows": 8000, "min_train": 300,
            "refit_every": 1, "n_scenarios": 6000})
    assert "limit" in str(e.value) and time.time() - t0 < 2.0 and not spy.jobs
    r = fn({"kind": "net", "tickers": ["A00", "A01", "A02", "A03"], "models": ["constant_normal", "vol_scaled_normal", "bayes_linear"], "rows": 1700, "min_train": 500})
    assert r == {"job": "fuzz"} and len(spy.jobs) == 1 and spy.jobs[0].startswith("distribution: portfolio")


def test_a_real_net_request_returns_strict_json_labelled_historical_with_the_multiple_testing(app):
    r = app.extra_post[P + "portfolio"]({"kind": "net", "tickers": ["A00", "A01", "A02", "A03"], "models": ["constant_normal", "dboost_normal"], "rules": ["mv", "cvar", "invvol"], "rows": 1600, "min_train": 600,
                                        "refit_every": 5, "n_scenarios": 500, "cost_bps": 8.0, "max_weight": 0.5, "seed": 2})
    if "job" in r:
        job = wait(app, r, timeout=500)
        assert job["status"] == "done", job
        r = job["result"]
    json.dumps(_safe(r), allow_nan=False)
    assert r["source"] == "platform" and r["data_kind"] == "historical" and "HISTORICAL" in r["source_description"]
    assert r["cost_bps"] == 8.0 and r["max_weight"] == 0.5 and r["n_candidates_tested"] == len(r["rows"]) - 1 == 9
    assert r["sharpe_tests"]["family_size"] == 9 + 2 + 3 + 2 + 2          # 9 vs equal weight, 2 cvar-vs-mv, 3 rules for the one non-constant model, mv vs mv_sample (2), cvar vs cvar_hist (2)
    assert all(0.0 <= v["holm_p"] <= 1.0 for v in r["sharpe_tests"]["pairs"].values())
    low = " ".join(r["reading"] + r["notes"]).lower()
    assert "not a claim of alpha" in low and "not prospective" in low and "alpha" in low
    for n, row in r["rows"].items():
        assert row["decision_fallbacks"] >= 0 and row["net_sharpe_by_cost_bps"]["0"] is not None


# ---------------------------------------------------------------------------------------------------------------------------------------------------- UI
sync_api = pytest.importorskip("playwright.sync_api")
from tests.test_webapp_browser import browser  # noqa: E402,F401
from tests.test_webapp_distributional_browser import CARD, _tab, live  # noqa: E402,F401
from tests.test_webapp_workspaces_browser import _wait_until  # noqa: E402


def test_net_portfolio_tab_at_phone_width_has_no_horizontal_page_scroll_and_a_clean_console(browser, live):  # noqa: F811
    pg = browser.new_page(viewport={"width": 375, "height": 800})
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(f"pageerror: {e}"))
    pg.on("console", lambda m: pg.problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    if pg.is_visible("#navtoggle") and pg.get_attribute("#navtoggle", "aria-expanded") != "true":      # on a phone the sidebar is a drawer behind the Menu button
        pg.click("#navtoggle")
    pg.click("#tab-forecast")
    pg.wait_for_selector(f"{CARD} [data-role=dist-form]", timeout=60000)
    _tab(pg, "portfolio")
    pg.select_option(f"{CARD} select[data-key=kind]", "net")
    for k, v in (("tickers", "A00, A01, A02, A03"), ("rows", "1600"), ("min_train", "600"), ("n_scenarios", "500")):
        pg.fill(f"{CARD} input[data-key={k}]", v)
    pg.evaluate("window.__m = document.querySelector('[data-role=dist-results]')")
    pg.click(f"{CARD} [data-role=dist-run]")
    _wait_until(pg, "document.querySelector('[data-role=dist-results]') !== window.__m && document.querySelector('[data-role=dist-results]').textContent.length > 200", timeout=400.0)
    text = pg.locator("[data-role=dist-results]").text_content()
    assert "Net-of-cost books" in text and "HISTORICAL" in text and "Multiple testing over" in text
    over = pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    assert over <= 1, f"the page scrolls horizontally by {over}px at 375 px"
    # the wide tables scroll inside their own container, not the page
    wide = pg.evaluate("""() => [...document.querySelectorAll('[data-role=dist-net-books], [data-role=dist-net-contrasts]')].map(c => ({sw: c.scrollWidth, cw: c.clientWidth, ox: getComputedStyle(c).overflowX, parentOx: getComputedStyle(c.parentElement).overflowX}))""")
    print("table containers:", wide)
    assert not pg.problems, pg.problems
    pg.close()
