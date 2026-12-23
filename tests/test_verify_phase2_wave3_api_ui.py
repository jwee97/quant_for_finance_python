"""Independent API and browser tests of the /api/inference routes and the inference card (verifier-written)."""
from __future__ import annotations

import json
import math
import urllib.error
import urllib.request

import numpy as np
import pytest

from src.validation import dm_tests as dm
from src.webapp import server
from src.webapp.api import ApiError
from tests.test_data_health import app  # noqa: F401

R = np.random.default_rng(0)
A, B = (R.standard_normal(60) ** 2).tolist(), (R.standard_normal(60) ** 2).tolist()
NAN, INF = float("nan"), float("inf")
ROUTES = ["forecast_comparison", "mcs", "interval", "multiple_testing", "leakage_demo"]


def post(app, route, body):  # noqa: F811
    return app.extra_post[f"/api/inference/{route}"](body)


BAD = {
    "forecast_comparison": [{"zzz": 1}, {"test": "dm", "loss_a": A, "loss_b": B[:-1]}, {"test": "dm", "loss_a": A, "loss_b": B, "horizon": True}, {"test": "dm", "loss_a": A, "loss_b": B, "horizon": -1},
                            {"test": "dm", "loss_a": A, "loss_b": B, "horizon": 1.5}, {"test": "dm", "loss_a": A, "loss_b": B, "horizon": 10 ** 400}, {"test": "dm", "loss_a": A[:7], "loss_b": B[:7]},
                            {"test": "dm", "loss_a": A + [NAN], "loss_b": B + [1.0]}, {"test": "dm", "loss_a": A + [INF], "loss_b": B + [1.0]}, {"test": "dm", "loss_a": A, "loss_b": B, "lag": -3},
                            {"test": "dm", "loss_a": A, "loss_b": B, "lag": True}, {"test": "dm", "loss_a": A, "loss_b": B, "lag": 10 ** 9}, {"test": "dm", "loss_a": A, "loss_b": B, "lag": "bogus"},
                            {"test": "dm", "loss_a": A, "loss_b": B, "hln": "yes"}, {"test": "dm", "loss_a": A, "loss_b": B, "kernel": "rectangular", "lag": "andrews"},
                            {"test": "giacomini_white", "loss_a": A, "loss_b": B, "instruments": [[1.0]] * 59}, {"test": "giacomini_white", "loss_a": A, "loss_b": B, "instruments": [[1.0, "a"]] * 60},
                            {"test": "giacomini_white", "loss_a": A, "loss_b": B, "instruments": [[1.0] * 30] * 60}, {"test": "giacomini_white", "loss_a": A, "loss_b": B, "instruments": "x"},
                            {"test": "clark_west", "actual": A, "restricted": B, "unrestricted": B[:-1]}, {"test": "clark_west", "loss_a": A, "loss_b": B}, {"test": "nope"}, {"test": "dm", "loss_a": [True] * 60, "loss_b": B},
                            {"test": "dm", "loss_a": A * 400, "loss_b": B * 400}],
    "mcs": [{"losses": [[1.0, 2.0]] * 5}, {"losses": [[1.0, 2.0]] * 30, "n_boot": True}, {"losses": [[1.0, 2.0]] * 30, "n_boot": -5}, {"losses": [[1.0, 2.0]] * 30, "n_boot": 10 ** 9}, {"losses": [[1.0, 2.0], [1.0]] * 20},
            {"losses": [[1.0, NAN]] * 30}, {"losses": [[1.0, 2.0]] * 30, "alpha": 0}, {"losses": [[1.0, 2.0]] * 30, "alpha": True}, {"losses": [[1.0, 2.0]] * 30, "names": ["a", "a"]}, {"losses": [[1.0, 2.0]] * 30, "names": ["a"]},
            {"losses": [[1.0, 2.0]] * 30, "mean_block": 0}, {"losses": [[1.0, 2.0]] * 30, "seed": -1}, {"losses": [[1.0, 2.0]] * 30, "seed": 2 ** 40}, {"losses": [[1.0, 2.0]] * 30, "statistic": "x"}, {"losses": "abc"},
            {"losses": [[1, 2, 3]] * 10}, {"losses": [[1.0, 2.0]] * 30, "extra": 1}, {"losses": [[1.0] * 31] * 30}],
    "interval": [{"series": A * 2, "method": "x"}, {"series": [1.0] * 40}, {"series": A * 2, "level": 1.0}, {"series": A * 2, "level": True}, {"series": A * 2, "method": "subsampling", "n_boot": True},
                 {"series": A * 2, "statistic": "sharpe", "method": "hac"}, {"series": A * 2, "statistic": "median"}, {"series": [NAN] * 40}, {"series": "abc"}, {"series": A * 2, "nope": 1}, {"series": A * 2, "n_boot": 10 ** 9}],
    "multiple_testing": [{"method": "bh", "p": [0.1, 0.2], "alpha": 0}, {"method": "bh", "p": [1.5]}, {"method": "bh"}, {"method": "bh", "p": [0.1], "e": [1.0]}, {"method": "romano_wolf", "p": [0.1]}, {"method": "e_bh", "e": [-1.0]},
                         {"method": "e_bh", "e": [1.0] * 5, "p": [0.1]}, {"method": "e_lond", "e": [2.0] * 20000}, {"method": "knockoff_selection", "selection": [True, 1]},
                         {"method": "bh", "p": [0.1], "lam": 0.5}, {"method": "bh", "p": [0.5] * 10001}, {"method": "bh", "p": [True]}, {"method": "bh", "p": [NAN]}],
    "leakage_demo": [{"control": "x"}, {"control": "leaky_screen", "seed": -1}, {"control": "leaky_screen", "seed": True}, {"control": "leaky_screen", "seed": 10 ** 30}, {"control": "clean_tuning", "q": 1}],
}


@pytest.mark.parametrize("route", ROUTES)
def test_malformed_bodies_are_refused_with_apierror_and_nothing_else(app, route):  # noqa: F811
    for body in BAD[route]:
        with pytest.raises(ApiError):
            post(app, route, body)


def test_get_routes_take_no_parameters_and_all_seven_routes_are_mounted(app):  # noqa: F811
    for g in ("registry", "simulations"):
        assert f"/api/inference/{g}" in app.extra_get
        with pytest.raises(ApiError):
            app.extra_get[f"/api/inference/{g}"]({"x": "1"})
    for p in ROUTES:
        assert f"/api/inference/{p}" in app.extra_post


def test_http_layer_refuses_duplicate_keys_and_nan_literal_and_oversize(app):  # noqa: F811
    run = server.start(app, "127.0.0.1", 0)
    try:
        def call(raw: bytes):
            req = urllib.request.Request(run.url + "api/inference/forecast_comparison", data=raw, method="POST", headers={"Content-Type": "application/json", "X-Token": run.token})
            try:
                return urllib.request.urlopen(req, timeout=20).status
            except urllib.error.HTTPError as e:
                return e.code
            except urllib.error.URLError:
                return 400                                           # the server closed the connection on an oversize body

        ok = json.dumps({"test": "dm", "loss_a": A, "loss_b": B}).encode()
        assert call(ok) == 200
        assert call(b'{"test":"dm","test":"dm","loss_a":[1],"loss_b":[1]}') == 400
        assert call(b'{"test":"dm","loss_a":[NaN,1,2,3,4,5,6,7,8],"loss_b":[1,2,3,4,5,6,7,8,9]}') == 400
        assert call(b"[1,2]") == 400
        assert call(b"{" * 100000) == 400
        assert call(b'{"test":"dm","loss_a":' + b"[1.0]," * 3_000_000 + b'[1.0]}') in (400, 413)
    finally:
        run.stop()


def test_numbers_in_replies_equal_the_python_api_to_full_precision(app):  # noqa: F811
    r = post(app, "forecast_comparison", {"test": "dm", "loss_a": A, "loss_b": B, "horizon": 4, "kernel": "bartlett", "lag": 5, "alternative": "greater"})
    ref = dm.diebold_mariano(A, B, horizon=4, lag=5, kernel="bartlett", alternative="greater")
    for k in ("statistic", "p_value", "long_run_variance", "hln_factor", "statistic_unadjusted"):
        assert r[k] == ref[k]
    assert r["source"] == "user_provided" and r["registry_id"] == "diebold_mariano" and "theorem" in r["evidence_class"]
    leak = post(app, "leakage_demo", {"control": "leaky_screen", "seed": 3})
    assert leak["source"] == "synthetic" and leak["expected"] == "leak_detected" and "simulation" in leak["evidence_class"]


def test_every_route_reply_is_labelled_with_source(app):  # noqa: F811
    assert post(app, "mcs", {"losses": (R.standard_normal((40, 3)) ** 2).tolist(), "n_boot": 99})["source"] == "user_provided"
    assert post(app, "interval", {"series": R.standard_normal(60).tolist()})["source"] == "user_provided"
    assert post(app, "multiple_testing", {"method": "bh", "p": [0.01, 0.2]})["source"] == "user_provided"


@pytest.mark.xfail(strict=True, reason="D3: Storey with lam=1.0 returns HTTP 200 with null q-values and nothing rejected instead of a refusal")
def test_pin_api_storey_lambda_one_refused(app):  # noqa: F811
    with pytest.raises(ApiError):
        post(app, "multiple_testing", {"method": "storey", "p": [0.1, 0.9], "lam": 1.0})


@pytest.mark.xfail(strict=True, reason="D1: kernel='qs' with the default lag at h=1 returns a 'degenerate: constant loss differential' diagnosis for non-constant data")
def test_pin_api_qs_kernel_default_lag(app):  # noqa: F811
    r = post(app, "forecast_comparison", {"test": "dm", "loss_a": A, "loss_b": B, "kernel": "qs"})
    assert not r.get("degenerate") and r["statistic"] is not None


@pytest.mark.xfail(strict=True, reason="D2: the MCS route eliminates one of two identical models (p-value 0.0)")
def test_pin_api_mcs_identical_models_all_kept(app):  # noqa: F811
    r = post(app, "mcs", {"losses": [[1.0, 1.0]] * 30, "n_boot": 99})
    assert len(r["members"]) == 2


@pytest.mark.xfail(strict=True, reason="D10: /api/inference/multiple_testing sends no evidence_class, so the card cannot label Storey (asymptotic/simulation) differently from theorem-backed BH")
def test_pin_multiple_testing_reply_carries_an_evidence_class(app):  # noqa: F811
    assert "evidence_class" in post(app, "multiple_testing", {"method": "storey", "p": [0.001, 0.01, 0.5, 0.7, 0.9]})


def test_a_constant_series_interval_is_reported_with_null_estimate_not_a_refusal(app):  # noqa: F811
    r = post(app, "interval", {"series": [0.0] * 40, "method": "stationary", "statistic": "sharpe"})
    assert r["estimate"] is None                                         # documented limitation: nan rendered as null (the card shows n/a)


# ------------------------------------------------------------------------------------------------------------------ browser
pw = pytest.importorskip("playwright.sync_api")
from tests.test_inference_browser import live_inf  # noqa: E402,F401
from tests.test_webapp_browser import browser  # noqa: E402,F401
from tests.test_webapp_research_browser import _open  # noqa: E402
from tests.test_webapp_workspaces_browser import _wait_until  # noqa: E402


def _card(browser, live, width=1400, dark=False):  # noqa: F811
    pg = _open(browser, live, width=width)
    pg.evaluate(f"document.documentElement.setAttribute('data-theme','{'dark' if dark else 'light'}')")
    from tests.test_webapp_browser import open_tab

    open_tab(pg, "evidence")
    pg.wait_for_selector("[data-role=inference-card]", timeout=60000)
    return pg


def _table(pg):
    return {r.split("\t")[0].strip(): r.split("\t")[1].strip() for r in pg.locator("[data-role=inference-results] table tr").all_inner_texts() if "\t" in r}


def test_displayed_dm_numbers_equal_the_python_result_for_the_numbers_in_the_boxes(browser, live_inf):  # noqa: F811
    pg = _card(browser, live_inf)
    pg.click("[data-role=inference-example]")
    a = pg.input_value("[data-role=inference-card] textarea[data-key=a]")
    b = pg.input_value("[data-role=inference-card] textarea[data-key=b]")
    pg.click("[data-role=inference-run]")
    _wait_until(pg, "document.querySelector('[data-role=inference-results]').textContent.includes('What this result assumes')", timeout=60.0)
    t = _table(pg)
    ref = dm.diebold_mariano([float(x) for x in a.split(",")], [float(x) for x in b.split(",")], horizon=1)
    assert float(t["statistic"]) == pytest.approx(ref["statistic"], abs=6e-5) and float(t["p value"]) == pytest.approx(ref["p_value"], abs=6e-5)
    assert not pg.problems, pg.problems
    pg.close()


def test_empty_loading_and_error_states(browser, live_inf):  # noqa: F811
    pg = _card(browser, live_inf)
    assert "Nothing run yet" in pg.locator("[data-role=inference-results]").inner_text()
    pg.click("[data-role=inference-run]")                                  # empty boxes: refused, shown on the page
    pg.wait_for_selector("[data-role=inference-error]", timeout=30000)
    assert "Refused or failed" in pg.locator("[data-role=inference-error]").inner_text()
    pg.problems.clear()
    pg.click("[data-role=inference-example]")
    pg.route("**/api/inference/forecast_comparison", lambda route: (pg.wait_for_timeout(1500), route.continue_()))
    pg.click("[data-role=inference-run]")
    assert pg.locator("[data-role=inference-run]").is_disabled()           # loading state: the button is disabled while running
    _wait_until(pg, "document.querySelector('[data-role=inference-results]').textContent.includes('statistic')", timeout=60.0)
    assert pg.locator("[data-role=inference-run]").is_enabled()
    pg.close()


@pytest.mark.parametrize("dark", [False, True])
def test_card_text_is_readable_in_both_themes_and_nothing_overflows_at_390px(browser, live_inf, dark):  # noqa: F811
    pg = _card(browser, live_inf, width=390, dark=dark)
    pg.click("[data-role=inference-example]")
    pg.click("[data-role=inference-run]")
    _wait_until(pg, "document.querySelector('[data-role=inference-results]').textContent.includes('What this result assumes')", timeout=60.0)
    info = pg.evaluate("""() => {
        const rgb = (c) => c.match(/[\\d.]+/g).slice(0,3).map(Number);
        const lum = (c) => { const [r,g,b] = rgb(c).map(v => { v/=255; return v<=0.03928? v/12.92 : Math.pow((v+0.055)/1.055,2.4); }); return 0.2126*r+0.7152*g+0.0722*b; };
        const bg = (el) => { while (el) { const c = getComputedStyle(el).backgroundColor; const a = c.match(/[\\d.]+/g); if (a && !(a.length==4 && Number(a[3])==0) && c!=='rgba(0, 0, 0, 0)') return c; el = el.parentElement; } return 'rgb(255,255,255)'; };
        const out = [];
        for (const el of document.querySelectorAll('[data-role=inference-results] p, [data-role=inference-results] li, [data-role=inference-results] td')) {
          const fg = getComputedStyle(el).color, b = bg(el), l1 = lum(fg), l2 = lum(b);
          out.push((Math.max(l1,l2)+0.05)/(Math.min(l1,l2)+0.05));
        }
        const card = document.querySelector('[data-role=inference-card]').getBoundingClientRect();
        return {min: Math.min(...out), n: out.length, overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth, cardRight: card.right, vw: window.innerWidth};
    }""")
    assert info["n"] > 5 and info["min"] >= 4.5, info
    assert info["overflow"] <= 1 and info["cardRight"] <= info["vw"] + 1, info
    pg.close()


@pytest.mark.xfail(strict=True, reason="D10: the Storey result is shown with the badge 'Evidence: theorem' (the card defaults to theorem when the reply has no evidence_class) although the registry classes Storey as simulation/asymptotic")
def test_pin_storey_badge_is_not_theorem(browser, live_inf):  # noqa: F811
    pg = _card(browser, live_inf)
    pg.select_option("[data-role=inference-card] select[data-key=mode]", "testing")
    pg.click("[data-role=inference-example]")
    pg.select_option("[data-role=inference-card] select[data-key=tmethod]", "storey")
    pg.click("[data-role=inference-run]")
    _wait_until(pg, "document.querySelector('[data-role=inference-results]').textContent.includes('Evidence:')", timeout=60.0)
    badge = pg.locator("[data-role=inference-badge]").first.inner_text()
    pg.problems.clear()
    pg.close()
    assert "theorem" not in badge.lower(), badge
